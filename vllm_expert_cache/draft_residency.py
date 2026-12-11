"""Keep native AMD V4.1 DSpark parameters on the local device during serving."""

from __future__ import annotations

import ctypes
import os
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from threading import Lock

import torch

from .config import settings

_draft_load = ContextVar("expert_cache_resident_dspark_load", default=False)
_hook_lock = Lock()


def _install_uva_bypass(cls):
    """Only the active native draft loader skips UVA. Parallel target loads retain it."""
    with _hook_lock:
        original = cls.wrap_modules
        if getattr(original, "_dspark_resident_hook", False):
            return

        @wraps(original)
        def wrap_modules(self, modules_generator, prefix=""):
            if _draft_load.get():
                return list(modules_generator)
            return original(self, modules_generator, prefix)

        wrap_modules._dspark_resident_hook = True
        cls.wrap_modules = wrap_modules


def _extract_hip_library_paths(maps_text: str) -> set[str]:
    """Extract normalized real paths for loaded libamdhip64 shared libraries."""
    paths = set()
    for line in maps_text.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6:
            raw_path = fields[5].removesuffix(" (deleted)").strip()
            if Path(raw_path).match("libamdhip64*.so*"):
                paths.add(os.path.realpath(raw_path))
    return paths


def _select_hip_library_path(paths: set[str], torch_root: Path | None = None) -> str:
    """Select the active libamdhip64 path cleanly even in containers with both system ROCm & PyTorch-bundled copies."""
    if len(paths) == 1:
        return next(iter(paths))
    if not paths:
        raise RuntimeError("No loaded ROCm libamdhip64 found in /proc/self/maps for DSpark audit")
    root = torch_root if torch_root is not None else Path(torch.__file__).resolve().parent
    root_str = os.path.realpath(str(root))
    in_torch = sorted(p for p in paths if os.path.realpath(p).startswith(root_str + os.sep))
    if len(in_torch) == 1:
        return in_torch[0]
    # Next prefer system /opt/rocm* if unique
    in_opt = sorted(p for p in paths if os.path.realpath(p).startswith("/opt/rocm"))
    if len(in_opt) == 1:
        return in_opt[0]
    raise RuntimeError(
        f"Ambiguous loaded ROCm libamdhip64 libraries for DSpark audit: {sorted(paths)}"
    )


def _hip_reader():
    # Use the same HIP runtime that PyTorch has already loaded, including wheels
    # with a private library directory. No separate HIP Python binding required.
    paths = _extract_hip_library_paths(Path("/proc/self/maps").read_text())
    hip = ctypes.CDLL(_select_hip_library_path(paths))
    query = hip.hipPointerGetAttribute
    query.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    query.restype = ctypes.c_int

    def read(ptr, attribute):
        value = ctypes.c_int()
        status = query(ctypes.byref(value), attribute, ctypes.c_void_p(ptr))
        if status:
            raise RuntimeError(f"hipPointerGetAttribute({attribute}) returned {status}")
        return value.value

    # Derive the runtime's device-memory enum from hipMalloc itself. This
    # stays independent of PyTorch allocator overrides and HIP enum revisions.
    hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    hip.hipFree.argtypes = [ctypes.c_void_p]
    probe = ctypes.c_void_p()
    status = hip.hipMalloc(ctypes.byref(probe), 1)
    if status:
        raise RuntimeError(f"Cannot allocate DSpark HIP residency probe: {status}")
    try:
        device_type = read(probe.value, 2)
    finally:
        status = hip.hipFree(probe)
        if status:
            raise RuntimeError(f"Cannot release DSpark HIP residency probe: {status}")
    return read, device_type


def _weight_tensors(model):
    yield from model.named_parameters()
    # Some quantizers keep checkpoint scales or other weights in buffers.
    # Nonpersistent buffers include forward workspaces and host metadata.
    for prefix, module in model.named_modules():
        for name, buf in module.named_buffers(recurse=False):
            if name not in module._non_persistent_buffers_set:
                yield f"{prefix}.{name}" if prefix else name, buf


def audit_parameters(model, device_index, read_attr, device_memory_type):
    count = 0
    seen = set()
    for name, param in _weight_tensors(model):
        if not param.numel():
            continue
        if param.device.type != "cuda" or param.device.index != device_index:
            raise RuntimeError(
                f"DSpark weight {name} is on {param.device}, expected GPU {device_index}"
            )
        if getattr(param, "_vllm_is_uva_offloaded", False):
            raise RuntimeError(
                f"DSpark weight {name} is a vLLM UVA mapping; narrow target offloading"
            )
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        try:
            placement = (read_attr(ptr, 2), read_attr(ptr, 8), read_attr(ptr, 9))
        except RuntimeError as exc:
            raise RuntimeError(
                f"Cannot verify ROCm allocation for DSpark weight {name}"
            ) from exc
        if placement != (device_memory_type, 0, device_index):
            raise RuntimeError(
                f"DSpark weight {name} is not in local VRAM on GPU {device_index}: "
                f"(memory type, managed, device)={placement}. Limit target CPU "
                "offloading to routed-expert parameters and restart."
            )
        seen.add(ptr)
        count += 1
    if not count:
        raise RuntimeError("DSpark model has no materialized weights to verify")
    return count


def load_resident_draft(load, target_model, config, logger):
    from vllm.model_executor.offloader import NoopOffloader, UVAOffloader, get_offloader

    sleep_enabled = getattr(config.model_config, "enable_sleep_mode", False)
    offloader = get_offloader()
    supported_offloader = isinstance(offloader, (UVAOffloader, NoopOffloader))
    if settings.disabled and (sleep_enabled or not supported_offloader):
        # When expert caching is disabled, do not block non-UVA or sleep-mode
        # stock configurations from loading DSpark normally.
        return load(target_model, config)
    if sleep_enabled:
        raise ValueError("Resident DSpark weights require sleep mode to be disabled")
    if isinstance(offloader, UVAOffloader):
        _install_uva_bypass(UVAOffloader)
    elif not isinstance(offloader, NoopOffloader):
        raise ValueError(
            "Resident DSpark weights support the no-op or UVA target offloader"
        )
    index = torch.cuda.current_device()
    token = _draft_load.set(True)
    try:
        model = load(target_model, config)
    finally:
        _draft_load.reset(token)
    # The native loader has now tied the embedding and LM head and finalized all
    # quantized parameters. Check their actual storage before the caller captures.
    count = audit_parameters(model, index, *_hip_reader())
    logger.info(
        "expert-cache: DSpark resident in local VRAM, GPU %d, %d distinct weight pointers",
        index,
        count,
    )
    return model
