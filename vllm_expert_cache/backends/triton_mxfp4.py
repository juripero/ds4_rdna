"""gfx1201 adapter for finalized OAI Triton MXFP4 MoE methods.

The global loader calls arm() once, after normal vLLM finalization. Both the
torch parameters and the Triton weight/scale wrappers are bound transactionally.
Graph replay is guarded at the source-pinned vLLM capture/replay entry points.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from ..config import settings
from .paged_waves import expert_waves, should_use_expert_waves, token_waves
from .triton_mxfp4_cache import TritonSlotCache
from .triton_mxfp4_layout import (
    clone_precision,
    expert_slab,
    scale_field,
    set_tensor,
    validate_precision,
    wrap_like,
)

ADAPTER_API = 4
BACKENDS = {"TRITON", "TRITON_UNFUSED"}
WEIGHTS = ("w13_weight", "w2_weight")
SCALES = ("w13_weight_scale", "w2_weight_scale")
PRECISIONS = ("w13_precision_config", "w2_precision_config")
BIASES = ("w13_bias", "w2_bias")


def matches(method) -> bool:
    return getattr(getattr(method, "mxfp4_backend", None), "name", None) in BACKENDS


def has_triton_storage(layer, method) -> bool:
    return any(
        getattr(layer, name + "_triton", None) is not None for name in WEIGHTS
    ) or any(getattr(method, name, None) is not None for name in PRECISIONS)


def _try_rdna4_slot_executor(cache, layer, rows, weights, mapped):
    """Full Fusion: optionally run Wave32 MXFP4/FP8 HIP decode directly on GPU slot VRAM."""
    try:
        from vllm.models.deepseek_v41.amd.rdna4.rocm_adapter import (
            try_rdna4_paged_slot_moe_decode,
        )
    except Exception:
        return None
    return try_rdna4_paged_slot_moe_decode(cache, layer, rows, weights, mapped)


def _runtime_graph_mode_is_none() -> bool:
    try:
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )
    except Exception:
        return False
    if not is_forward_context_available():
        return False
    ctx = get_forward_context()
    mode = getattr(getattr(ctx, "cudagraph_runtime_mode", None), "name", None)
    return mode == "NONE"


def _is_reviewed_triton_kernels_version(version: object) -> bool:
    if not isinstance(version, str):
        return False
    v = version.strip()
    if v in {"3.5.1", "3.6", "3.7", "3.8", "3.9"}:
        return True
    parts = v.split(".")
    if len(parts) >= 2 and parts[0] == "3" and parts[1].isdigit():
        minor = int(parts[1])
        return 5 <= minor <= 9
    return False


def _runtime_check(device):
    from vllm.utils.import_utils import get_triton_kernels_version

    if not torch.version.hip or device.type != "cuda":
        raise RuntimeError(
            "The Triton MXFP4 adapter requires ROCm accelerator/UVA tensors"
        )
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    if arch != "gfx1201":
        raise RuntimeError(f"This adapter was designed for gfx1201, got {arch}")
    tk_version = get_triton_kernels_version()
    if not _is_reviewed_triton_kernels_version(tk_version):
        if not settings.allow_unreviewed_triton:
            raise RuntimeError(
                f"Unreviewed triton_kernels API {tk_version!r}; expected 3.5.x-3.9.x "
                "(set EXPERT_CACHE_ALLOW_UNREVIEWED_TRITON=1 to bypass after testing)"
            )


def validate_layout(layer, method) -> list[str]:
    """Validate metadata after quantization, without allocation or cache arming."""
    if not matches(method):
        raise NotImplementedError("Expected the OAI TRITON or TRITON_UNFUSED backend")
    kernel = getattr(method, "moe_kernel", None)
    experts = getattr(kernel, "fused_experts", None)
    if method.is_monolithic or experts is None:
        raise NotImplementedError("A finalized modular MoE kernel is required")
    if type(experts).__name__ not in {"OAITritonExperts", "UnfusedOAITritonExperts"}:
        raise NotImplementedError("Unsupported experts implementation for this adapter")
    prepare = getattr(kernel, "prepare_finalize", None)
    if (
        type(prepare).__name__ != "MoEPrepareAndFinalizeNoDPEPModular"
        or prepare.supports_async()
    ):
        raise NotImplementedError(
            "Paged waves require the synchronous local NoDPEP modular runner"
        )
    if getattr(layer, "apply_router_weight_on_input", False):
        raise NotImplementedError(
            "DeepSeek paged waves require output-side routing weights"
        )
    if layer.expert_map is not None:
        raise NotImplementedError("EP expert maps are not supported")
    if getattr(experts, "_lora_context", None) is not None:
        raise NotImplementedError("Slot remapping cannot be combined with expert LoRA")
    count = layer.global_num_experts
    local_count = getattr(layer, "local_num_experts", count)
    if local_count != count:
        raise NotImplementedError(
            f"Local expert count ({local_count}) differs from global ({count}); EP is unsupported"
        )
    names = [*WEIGHTS, *SCALES]
    names += [name for name in BIASES if getattr(layer, name, None) is not None]
    device = getattr(layer, WEIGHTS[0]).device
    _runtime_check(device)
    for name in names:
        tensor = getattr(layer, name, None)
        expert_slab(tensor, count)
        if tensor.device != device:
            raise ValueError(
                "All mirrored tensors must be accelerator-readable on one device"
            )
    for weight, scale, precision_name in zip(WEIGHTS, SCALES, PRECISIONS):
        wrapper = getattr(layer, weight + "_triton", None)
        if wrapper is None:
            raise ValueError(f"Missing {weight}_triton after quantization")
        precision = getattr(method, precision_name)
        validate_precision(precision)
        scale_wrapper = getattr(precision, scale_field(precision))
        for template, name in ((wrapper, weight), (scale_wrapper, scale)):
            data = getattr(layer, name)
            if template.shape[0] != count:
                raise ValueError(
                    "Triton logical expert dimension disagrees with the layer"
                )
            if tuple(template.storage.data.shape) != tuple(data.shape):
                raise ValueError(
                    "Registered parameter and Triton storage shapes disagree"
                )
            if tuple(template.storage.data.stride()) != tuple(data.stride()):
                raise ValueError(
                    "Offloading changed the physical layout of Triton storage"
                )
            if template.storage.data.dtype != data.dtype or data.element_size() != 1:
                raise ValueError("Expected byte-packed MXFP4 weights and E8M0 scales")
            wrap_like(template, data)
    # Unknown auxiliary scales must not stay indexed by global IDs during slot use.
    cfg = method.moe_quant_config
    for desc_name in ("_a1", "_a2", "_w1", "_w2"):
        desc = getattr(cfg, desc_name, None)
        for field in ("scale", "alpha_or_gscale", "zp", "bias"):
            value = getattr(desc, field, None)
            if value is None:
                continue
            if desc_name in ("_w1", "_w2") and field in ("scale", "bias"):
                continue
            if not isinstance(value, (int, float, bool)):
                raise NotImplementedError(
                    f"Unmapped quantization field {desc_name}.{field}"
                )
    return names


class Binding:
    """Two complete parameter/wrapper/config sets, sharing only immutable metadata."""

    def __init__(self, layer, method, cache):
        self.layer, self.method, self.cache = layer, method, cache
        self.experts = method.moe_kernel.fused_experts
        self._has_local_num_experts = hasattr(layer, "local_num_experts")
        self.full_wrappers, self.slot_wrappers = {}, {}
        self.full_precisions, self.slot_precisions = {}, {}
        self.slot_params = {
            name: torch.nn.Parameter(value, requires_grad=False)
            if name in layer._parameters
            else value
            for name, value in cache.slots.items()
        }
        self.signatures = {
            name: self._signature(getattr(layer, name)) for name in cache.names
        }
        self.is_trimmed = getattr(cache, "trimmed_spec", None) is not None
        for weight, scale, precision_name in zip(WEIGHTS, SCALES, PRECISIONS):
            template = getattr(layer, weight + "_triton")
            self.full_wrappers[weight + "_triton"] = wrap_like(
                template, getattr(layer, weight)
            )
            precision = getattr(method, precision_name)
            template_scale = getattr(precision, scale_field(precision))
            self.full_precisions[precision_name] = clone_precision(
                precision, wrap_like(template_scale, getattr(layer, scale))
            )
            if not self.is_trimmed:
                self.slot_wrappers[weight + "_triton"] = wrap_like(
                    template, cache.slots[weight]
                )
                self.slot_precisions[precision_name] = clone_precision(
                    precision, wrap_like(template_scale, cache.slots[scale])
                )
        with self._objects(self.full_wrappers, self.full_precisions, {}):
            self.full_cfg = method.get_fused_moe_quant_config(layer)
        self._check_config(self.full_cfg, self.full_precisions, False)
        if not self.is_trimmed:
            with self._objects(self.slot_wrappers, self.slot_precisions, self.slot_params):
                self.slot_cfg = method.get_fused_moe_quant_config(layer)
            self._check_config(self.slot_cfg, self.slot_precisions, True)
        else:
            self.slot_cfg = None

    @staticmethod
    def _signature(tensor):
        return (
            tensor.data_ptr(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor.device,
        )

    def _check_config(self, cfg, precisions, slot):
        if cfg is None:
            raise ValueError("MXFP4 quantization config cannot be None")
        for index, precision_name in enumerate(PRECISIONS, 1):
            if getattr(cfg, f"w{index}_precision") is not precisions[precision_name]:
                raise ValueError(
                    "Quantization factory did not use the rebound PrecisionConfig"
                )
            bias_name = BIASES[index - 1]
            expected = (
                self.slot_params.get(bias_name)
                if slot
                else getattr(self.layer, bias_name, None)
            )
            actual = getattr(cfg, f"w{index}_bias")
            if actual is not expected:
                raise ValueError(
                    "Quantization factory did not use the rebound expert bias"
                )

    @contextmanager
    def _objects(self, wrappers, precisions, params):
        saved_params = {name: getattr(self.layer, name) for name in params}
        saved_wrappers = {name: getattr(self.layer, name) for name in wrappers}
        saved_precisions = {name: getattr(self.method, name) for name in precisions}
        try:
            for name, value in params.items():
                set_tensor(self.layer, name, value)
            for name, value in wrappers.items():
                setattr(self.layer, name, value)
            for name, value in precisions.items():
                setattr(self.method, name, value)
            yield
        finally:
            for name, value in saved_params.items():
                set_tensor(self.layer, name, value)
            for name, value in saved_wrappers.items():
                setattr(self.layer, name, value)
            for name, value in saved_precisions.items():
                setattr(self.method, name, value)

    def install_full(self):
        for name, value in self.full_wrappers.items():
            setattr(self.layer, name, value)
        for name, value in self.full_precisions.items():
            setattr(self.method, name, value)
        self.method.moe_quant_config = self.full_cfg
        self.experts.quant_config = self.full_cfg

    def sync_sources(self):
        for name in self.cache.names:
            tensor = getattr(self.layer, name)
            signature = self._signature(tensor)
            previous = self.signatures[name]
            if signature == previous:
                continue
            if self.cache.started or signature[1:] != previous[1:]:
                raise RuntimeError(
                    "Expert storage changed after setup; restart the worker/cache"
                )
            # Initial UVA relocation is allowed before the first forward. Update
            # the wrapper objects already held by the full quantization config.
            if name in WEIGHTS:
                self.full_wrappers[name + "_triton"].storage.data = tensor
            elif name in SCALES:
                precision = self.full_precisions[PRECISIONS[SCALES.index(name)]]
                getattr(precision, scale_field(precision)).storage.data = tensor
            else:
                raise RuntimeError(
                    "Bias relocation after arming requires reloading the worker"
                )
            self.signatures[name] = signature

    def graph_tensors(self):
        tensors = [
            ("slot-param:" + name, value) for name, value in self.slot_params.items()
        ]
        for label, wrappers in (
            ("full-wrapper:", self.full_wrappers),
            ("slot-wrapper:", self.slot_wrappers),
        ):
            tensors += [
                (label + name, wrapper.storage.data)
                for name, wrapper in wrappers.items()
            ]
        for label, precisions in (
            ("full-scale:", self.full_precisions),
            ("slot-scale:", self.slot_precisions),
        ):
            tensors += [
                (label + name, getattr(precision, scale_field(precision)).storage.data)
                for name, precision in precisions.items()
            ]
        return tensors

    @contextmanager
    def slots_bound(self):
        if getattr(self, "is_trimmed", False):
            raise RuntimeError(
                "Trimmed 288-column MXFP4 slots require the native RDNA4 slot executor "
                "(set EXPERT_CACHE_TRIM_ZERO_PAD=0 to fall back to OAI Triton)."
            )
        saved_global = self.layer.global_num_experts
        saved_local = (
            self.layer.local_num_experts if self._has_local_num_experts else None
        )
        saved_method_cfg = self.method.moe_quant_config
        saved_experts_cfg = self.experts.quant_config
        try:
            self.layer.global_num_experts = self.cache.S
            if self._has_local_num_experts:
                self.layer.local_num_experts = self.cache.S
            self.method.moe_quant_config = self.slot_cfg
            self.experts.quant_config = self.slot_cfg
            with self._objects(
                self.slot_wrappers, self.slot_precisions, self.slot_params
            ):
                yield
        finally:
            self.layer.global_num_experts = saved_global
            if self._has_local_num_experts:
                self.layer.local_num_experts = saved_local
            self.method.moe_quant_config = saved_method_cfg
            self.experts.quant_config = saved_experts_cfg


def arm(layer, method, logger, *, log_summary: bool = True) -> bool:
    if settings.disabled:
        return False
    existing = getattr(layer, "_expert_cache", None)
    if existing is not None:
        if (
            getattr(existing, "adapter_api", None) == ADAPTER_API
            and existing.owner is layer
        ):
            return True
        raise RuntimeError("Another cache already owns this layer")
    experts = layer.global_num_experts
    role = getattr(layer, "_expert_cache_role", "target")
    slots = settings.slots_for(experts, role=role)
    if slots >= experts:
        return False
    if not getattr(layer, "_expert_cache_triton_preflight", False):
        raise RuntimeError(
            "Install the accompanying model.py; model preflight has not run"
        )
    names = validate_layout(layer, method)
    sources = (*WEIGHTS, *SCALES)
    mapped = [
        name
        for name in sources
        if getattr(getattr(layer, name), "_vllm_is_uva_offloaded", False)
    ]
    if settings.require_uva and len(mapped) != len(sources):
        missing = sorted(set(sources) - set(mapped))
        raise RuntimeError(
            f"Missing vLLM UVA offload markers: {missing}. Check per-rank offload budget and filters"
        )
    trimmed_spec = None
    if settings.trim_zero_pad and set(names) == set(sources):
        try:
            try:
                from vllm.models.deepseek_v41.amd.rdna4.hip_ops import (
                    try_prepare_rdna4_trimmed_mxfp4_spec,
                )
            except ImportError:
                from amd.rdna4.hip_ops import try_prepare_rdna4_trimmed_mxfp4_spec

            trimmed_spec = try_prepare_rdna4_trimmed_mxfp4_spec(
                layer,
                inter_real_hint=getattr(layer, "_rdna4_moe_inter_hint", None),
                slots=slots,
            )
        except Exception:
            trimmed_spec = None

    with torch.cuda.device(getattr(layer, names[0]).device):
        cache = TritonSlotCache(layer, names, experts, slots, trimmed_spec=trimmed_spec)
        binding = Binding(layer, method, cache)
    slot_bytes = sum(t.numel() * t.element_size() for t in cache.slots.values())
    cache.slot_bytes = slot_bytes
    # Fix #1 (v0.6.6): Eagerly build the zero-copy RDNA4 slot descriptor outside capture
    # so trimmed 288-col (and standard) layers never hit lazy capture-time descriptor failure.
    try:
        try:
            from vllm.models.deepseek_v41.amd.rdna4.hip_ops import (
                inspect_rdna4_paged_slot_moe,
            )
        except ImportError:
            from amd.rdna4.hip_ops import inspect_rdna4_paged_slot_moe

        slot_desc = inspect_rdna4_paged_slot_moe(
            cache, layer, inter_real_hint=getattr(layer, "_rdna4_moe_inter_hint", None)
        )
        if slot_desc is not None:
            cache._rdna4_slot_moe_desc = slot_desc
    except Exception:
        pass
    cache.uva_marked_count = len(mapped)
    cache.uva_total_count = len(sources)
    cache.role = role
    if getattr(layer, "_expert_cache_graph_enabled", False):
        from .triton_mxfp4_graph import install_vllm_hooks

        install_vllm_hooks(logger)
    original = method.apply
    row_limit = getattr(layer, "_expert_cache_graph_row_limit", None)
    graph_mode = getattr(layer, "_expert_cache_graph_mode", None)
    route_chunk = settings.prefill_route_chunk
    logged_wide = set()

    def apply(
        layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None
    ):
        # Validate caller inputs and pre-launch preconditions BEFORE entering
        # cache.invocation() so misuse never poisons cache.failed.
        if cache.failed:
            raise RuntimeError("Expert cache failed or was invalidated; restart worker")
        if layer is not cache.owner:
            raise RuntimeError("A cached quantization method was shared across layers")
        if x.device != cache.table.device:
            raise ValueError("Input and expert cache are on different devices")
        if (
            topk_ids.ndim != 2
            or topk_ids.shape != topk_weights.shape
            or x.ndim != 2
            or x.shape[0] != topk_ids.shape[0]
            or not 0 < topk_ids.shape[1] <= cache.S
            or topk_ids.dtype not in (torch.int32, torch.int64)
            or topk_ids.device != x.device
            or topk_weights.device != x.device
        ):
            raise ValueError(
                "Expected [tokens, hidden] and aligned [tokens, top_k] routes"
            )
        if not x.shape[0]:
            return torch.empty_like(x)
        fits_one_wave = cache.fits(topk_ids)
        if not fits_one_wave and (
            shared_experts is not None or shared_experts_input is not None
        ):
            raise NotImplementedError(
                "Paged wide waves do not accept an internal shared_experts callback; "
                "run shared experts in the outer runner."
            )
        capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
        if capturing:
            if fits_one_wave:
                req_keys = [(tuple(topk_ids.shape), topk_ids.dtype)]
            else:
                # Fix #3 (v0.6.6): Validate EVERY token_waves slice (including trailing tail!)
                # BEFORE entering cache.invocation() so unwarmed captures never poison cache.failed.
                wave_rows = cache.S // int(topk_ids.shape[1])
                if wave_rows < 1:
                    raise ValueError("The slot budget must cover the top-k of one token")
                req_keys = [
                    ((min(wave_rows, int(x.shape[0]) - start), int(topk_ids.shape[1])), topk_ids.dtype)
                    for start in range(0, int(x.shape[0]), wave_rows)
                ]
            missing_keys = [k for k in req_keys if k not in cache._warm_keys]
            if missing_keys:
                raise RuntimeError(
                    f"Warm up the exact MoE routing shape(s) {missing_keys} once before capture; "
                    "set cudagraph_num_of_warmups=1 for wrapper-based capture."
                )

        with cache.invocation():
            binding.sync_sources()
            if fits_one_wave:
                mapped = cache.refresh(topk_ids)
                if shared_experts is None and shared_experts_input is None:
                    rdna4_out = _try_rdna4_slot_executor(
                        cache, layer, x, topk_weights, mapped
                    )
                    if rdna4_out is not None:
                        return rdna4_out
                with binding.slots_bound():
                    return original(
                        layer,
                        x,
                        topk_weights,
                        mapped,
                        shared_experts,
                        shared_experts_input,
                    )

            # NoDPEP's synchronous finalize has no internal shared-expert
            # callback. The enclosing vLLM runner owns it once per full batch.
            def run(rows, weights, mapped):
                rdna4_out = _try_rdna4_slot_executor(cache, layer, rows, weights, mapped)
                if rdna4_out is not None:
                    return rdna4_out
                with binding.slots_bound():
                    return original(layer, rows, weights, mapped, None, None)

            eager = should_use_expert_waves(
                x.shape[0],
                row_limit,
                graph_mode=graph_mode,
                in_capture_scope=cache.execution_lane.in_capture_flow(),
                runtime_graph_mode_none=_runtime_graph_mode_is_none(),
            )
            schedule = "expert" if eager else "token"
            if schedule not in logged_wide:
                logger.info(
                    "expert-cache: paged wide schedule=%s rows=%d slots=%d",
                    schedule,
                    x.shape[0],
                    cache.S,
                )
                logged_wide.add(schedule)
            if eager:
                return expert_waves(cache, run, x, topk_weights, topk_ids, route_chunk)
            return token_waves(cache, run, x, topk_weights, topk_ids)

    binding.install_full()
    cache.adapter_api = ADAPTER_API
    cache.binding = binding
    method.apply = apply
    layer._expert_cache = cache
    log_fn = logger.info if log_summary else logger.debug
    log_fn(
        "expert-cache: per-layer slot bytes=%d, vLLM UVA-marked routed tensors=%d/%d",
        slot_bytes,
        len(mapped),
        len(sources),
    )
    log_fn(
        "expert-cache: gfx1201 Triton MXFP4 adapter, %d/%d experts, policy=%s, role=%s, graph-capable",
        slots,
        experts,
        settings.policy,
        role,
    )
    return True
