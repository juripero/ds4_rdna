"""Device-side expert cache for vLLM MoE models.

Keeps a bounded set of experts resident in VRAM and reads missing expert bytes
from the configured backing tensors. This fork adds a graph-capable gfx1201 OAI
Triton MXFP4 adapter with wave32 metadata management, fused vectorized gathers,
and locality-ordered eager prefill waves.

Install the model and DSpark loader integrations too. vLLM discovers the plugin
through the `vllm.general_plugins` entry point. Set `EXPERT_CACHE_DISABLE=1` to
turn it off without uninstalling.
"""

from __future__ import annotations

from .config import settings

__all__ = ["install", "settings"]
__version__ = "0.7.1+gfx1201.rdna4.fused"


def install() -> None:
    """Install the post-load hooks for DeepSeek routed experts."""
    try:
        from vllm.logger import init_logger
        logger = init_logger("vllm.expert_cache")
    except Exception:  # pragma: no cover - vLLM always provides this in practice
        import logging
        logger = logging.getLogger("vllm.expert_cache")

    from .backends import triton_mxfp4_offload

    # Keep the uncached UVA baseline correct too. This hook never arms caches.
    triton_mxfp4_offload.install(logger)

    if settings.disabled:
        logger.info("expert-cache: disabled by EXPERT_CACHE_DISABLE")
        return

    from .backends import generic

    generic.install(logger)
