"""Post-load plugin entry point. Only target layers marked by the AMD integration are armed."""

import sys
from functools import wraps

from ..config import settings
from . import triton_mxfp4

_installed = False


def arm(layer, method, logger, *, log_summary: bool = True):
    if settings.disabled:
        return False
    if not triton_mxfp4.matches(method):
        raise NotImplementedError("No cache adapter for this MoE backend")
    return triton_mxfp4.arm(layer, method, logger, log_summary=log_summary)


def arm_target_layers(model, logger):
    methods = set()
    armed_caches = []
    for module in model.modules():
        if not getattr(module, "_expert_cache_triton_preflight", False):
            continue
        method = module.quant_method
        if id(method) in methods:
            raise RuntimeError("Quantization method shared between paged expert layers")
        methods.add(id(method))
        if not arm(module, method, logger, log_summary=False):
            raise RuntimeError("Requested DeepSeek paged expert layer did not arm")
        armed_caches.append(module._expert_cache)
    if armed_caches:
        count = len(armed_caches)
        first = armed_caches[0]
        total_slot_bytes = sum(getattr(c, "slot_bytes", 0) for c in armed_caches)
        min_uva = min(getattr(c, "uva_marked_count", 0) for c in armed_caches)
        total_uva = getattr(first, "uva_total_count", 4)
        trim_note = (
            f", trimmed={first.trimmed_inter_real}/{first.trimmed_inter_stride} (-25% slot VRAM)"
            if getattr(first, "trimmed_inter_real", None) is not None
            else ""
        )
        logger.info(
            "expert-cache: armed %d DeepSeek paged target layers on this worker "
            "(gfx1201 Triton MXFP4 adapter, %d/%d experts, policy=%s, role=%s%s, "
            "per-layer slot bytes=%d, total slot bytes=%d, "
            "vLLM UVA-marked routed tensors=%d/%d, graph-capable)",
            count,
            first.S,
            first.E,
            settings.policy,
            getattr(first, "role", "target"),
            trim_note,
            getattr(first, "slot_bytes", 0),
            total_slot_bytes,
            min_uva,
            total_uva,
        )


def install(logger):
    global _installed
    if _installed:
        return True
    from vllm.model_executor.model_loader import utils as loader_utils

    original = loader_utils.process_weights_after_loading

    @wraps(original)
    def process_weights_after_loading(model, model_config, target_device):
        caches = [getattr(m, "_expert_cache", None) for m in model.modules()]
        if any(c is not None for c in caches):
            for cache in caches:
                if cache is not None:
                    cache.failed = True
            for module in model.modules():
                if getattr(module, "_expert_cache_requested", False):
                    module._expert_cache_invalid = True
            raise RuntimeError(
                "Weight reload with paged experts requires a worker restart"
            )
        result = original(model, model_config, target_device)
        if not settings.disabled:
            # Release fragmented caching-allocator blocks from layer-by-layer quantization
            # before allocating 40 x S VRAM expert slots (e.g. 22.4 GiB at S=256).
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            arm_target_layers(model, logger)
        return result

    # base_loader and third-party loaders can already hold the imported function.
    for module in list(sys.modules.values()):
        if (
            module is not None
            and getattr(module, "process_weights_after_loading", None) is original
        ):
            module.process_weights_after_loading = process_weights_after_loading
    loader_utils.process_weights_after_loading = process_weights_after_loading
    _installed = True
    return True
