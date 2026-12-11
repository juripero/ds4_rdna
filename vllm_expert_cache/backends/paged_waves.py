"""Rank-local paged execution for DeepSeek's finalized modular MXFP4 experts."""

from __future__ import annotations

import torch


def graph_mode_name(config) -> str | None:
    """Return the configured CUDAGraphMode name, or 'NONE' under enforce_eager."""
    if getattr(getattr(config, "model_config", None), "enforce_eager", False):
        return "NONE"
    compilation = getattr(config, "compilation_config", None)
    mode = getattr(getattr(compilation, "cudagraph_mode", None), "name", None)
    return mode if isinstance(mode, str) else None


def graph_row_limit(config):
    """Shapes potentially captured must use the same schedule during warmup.

    Supports both vLLM v0.34 (`max_cudagraph_capture_size`) and vLLM v0.35 split
    decode/prefill capture configs (`decode_cudagraph_capture_max_tokens`,
    `decode_cudagraph_capture_request_sizes`, `prefill_cudagraph_capture_token_sizes`).
    """
    mode = graph_mode_name(config)
    if mode == "NONE":
        return 0
    if mode == "FULL_DECODE_ONLY":
        compilation = getattr(config, "compilation_config", None)
        bounds: list[int] = []
        maximum = getattr(compilation, "max_cudagraph_capture_size", None)
        if isinstance(maximum, int) and maximum > 0:
            bounds.append(maximum)
        # vLLM v0.35.0+: decode_cudagraph_capture_max_tokens helper (if present)
        try:
            from vllm.config.compilation import decode_cudagraph_capture_max_tokens

            dec_max = decode_cudagraph_capture_max_tokens(compilation)
            if isinstance(dec_max, int) and dec_max > 0:
                bounds.append(dec_max)
        except Exception:
            pass
        # Explicit decode request sizes x (1 + num_speculative_tokens) fallback
        dec_reqs = getattr(compilation, "decode_cudagraph_capture_request_sizes", None)
        if dec_reqs:
            spec = getattr(config, "speculative_config", None)
            n_spec = int(getattr(spec, "num_speculative_tokens", 0) or 0)
            max_req = max((int(r) for r in dec_reqs if isinstance(r, int) and r > 0), default=0)
            if max_req > 0:
                bounds.append(max_req * (1 + max(n_spec, 0)))
        if bounds:
            return max(bounds)
    # Unknown bounds, piecewise captures, and any other graph configuration.
    return None


def should_use_expert_waves(
    rows: int,
    row_limit: int | None,
    *,
    graph_mode: str | None = None,
    in_capture_scope: bool = False,
    runtime_graph_mode_none: bool = False,
) -> bool:
    """Select expert-grouped waves for eager prefills without breaking warmup/capture.

    Under FULL_DECODE_ONLY, vLLM defaults max_cudagraph_capture_size to 512.
    Using only `rows > row_limit` would mis-schedule every <=512-token eager
    prefill onto token_waves (repeatedly evicting/refetching over PCIe).
    When we are outside any batch/capture scope and the active forward context
    reports CUDAGraphMode.NONE, the step is guaranteed to be an eager runtime
    forward (not a graph warmup or capture) and safely takes expert_waves.
    """
    if in_capture_scope:
        return False
    if row_limit == 0:
        return True
    if row_limit is not None and rows > row_limit:
        return True
    if graph_mode == "FULL_DECODE_ONLY" and runtime_graph_mode_none:
        return True
    return False


def expert_groups(counts, resident, capacity):
    """Consume all current hits first, then misses in ascending-frequency order.

    Putting the highest-frequency misses into the final wave leaves the hottest
    prompt experts resident in the GPU slot bank with the freshest LRU scores
    when decode begins, while never evicting a hit before it is consumed.
    """
    if capacity < 1:
        raise ValueError("Positive expert slot capacity required")
    hits, misses = [], []
    resident = set(resident)
    for expert, n in enumerate(counts):
        if n:
            (hits if expert in resident else misses).append(expert)
    misses.sort(key=lambda e: (counts[e], e))
    order = hits + misses
    return [order[i : i + capacity] for i in range(0, len(order), capacity)]


def token_waves(cache, run, x, weights, ids):
    """A fixed number of launches per descriptor; each token is combined once."""
    rows = cache.S // ids.shape[1]
    if not rows:
        raise ValueError("The slot budget must cover the top-k of one token")
    out = torch.empty_like(x)
    for start in range(0, x.shape[0], rows):
        span = slice(start, start + rows)
        mapped = cache.refresh(ids[span])
        out[span].copy_(run(x[span], weights[span], mapped))
    return out


def expert_waves(cache, run, x, weights, ids, route_chunk):
    """Eager prefill: group active experts, run valid (token,expert) pairs once.

    Sorting by (wave, expert) keeps every expert's assignments contiguous across
    route chunks so each compacted projection touches only a few distinct
    experts in VRAM instead of re-reading all S slots on every chunk.
    """
    if ids.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Host-planned expert waves cannot run during graph capture")
    experts, topk = cache.E, ids.shape[1]
    flat = ids.reshape(-1).long()
    safe = torch.where((flat >= 0) & (flat < experts), flat, experts)
    counts = torch.zeros(experts + 1, device=x.device, dtype=torch.int32)
    counts.scatter_add_(0, safe, torch.ones_like(safe, dtype=counts.dtype))
    # One D2H planning read (including the cache state left by graph replay).
    info = torch.cat((counts[:experts], cache.slot_expert)).tolist()
    groups = expert_groups(info[:experts], info[experts:], cache.S)
    acc = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    if not groups:
        return acc.to(x.dtype)
    wave_of = [len(groups)] * (experts + 1)
    for wave, group in enumerate(groups):
        for expert in group:
            wave_of[expert] = wave
    stride = experts + 1
    use_i32 = (len(groups) + 1) * stride < (1 << 31)
    key_dtype = torch.int32 if use_i32 else torch.int64
    device_wave = torch.tensor(wave_of, dtype=key_dtype, device=x.device)
    sort_key = device_wave[safe] * stride + safe.to(key_dtype)
    positions = torch.argsort(sort_key, stable=True)
    # Single H2D transfer for all wave refresh lists instead of one per wave.
    flat_groups = [expert for group in groups for expert in group]
    device_groups = torch.tensor(flat_groups, device=x.device, dtype=ids.dtype)
    flat_weights = weights.reshape(-1)
    begin = 0
    group_offset = 0
    for group in groups:
        # Only the resident slot table is consulted after this refresh. Every
        # expert in the wave is protected through the last chunk on this stream.
        g_len = len(group)
        request = device_groups[group_offset : group_offset + g_len].view(1, g_len)
        group_offset += g_len
        cache.refresh(request)
        end = begin + sum(info[e] for e in group)
        for start in range(begin, end, route_chunk):
            pos = positions[start : min(start + route_chunk, end)]
            tokens = pos // topk
            mapped = cache.table[safe[pos]].to(ids.dtype).reshape(-1, 1)
            local = run(x.index_select(0, tokens), flat_weights[pos, None], mapped)
            acc.index_add_(0, tokens, local.float())
        begin = end
    return acc.to(x.dtype)
