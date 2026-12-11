"""Python/Triton cache kernels for gfx1201. No libexpertcache.so or HIP extension required."""

import triton
import triton.language as tl


def manage_num_warps(block_size: int) -> int:
    """Use a single wave32 on gfx1201 for B <= 128 to keep reductions in-wave."""
    return 1 if block_size <= 128 else 4


@triton.jit
def manage(
    IDS,
    OUT,
    TABLE,
    EXPERTS,
    SCORES,
    CLOCK,
    MISS,
    N_MISS,
    MISS_SLOTS,
    E: tl.constexpr,
    S: tl.constexpr,
    R,
    B: tl.constexpr,
    POLICY: tl.constexpr,
    DECAY: tl.constexpr,
):
    # One CTA owns all metadata. R is a runtime int32 so variable-length
    # prefill waves reuse a single compiled binary per slot geometry.
    # Protect every expert needed by this invocation before selecting victims,
    # including hits appearing late in the ID list.
    s = tl.arange(0, B)
    live = s < S
    experts = tl.load(EXPERTS + s, live, -1)
    scores = tl.load(SCORES + s, live, 0)
    clock = tl.load(CLOCK) + 1
    if POLICY == 1 and DECAY > 0:
        scores = tl.where(clock % DECAY == 0, scores // 2, scores)
    needed = tl.full((B,), False, tl.int1)
    for i in range(R):
        e = tl.load(IDS + i).to(tl.int32)
        valid = (e >= 0) & (e < E)
        needed = needed | (live & valid & (experts == e))
    if POLICY == 0:
        scores = tl.where(needed, clock, scores)
    else:
        scores = tl.where(needed, scores + 1, scores)
    misses = tl.full((B,), -1, tl.int32)
    n_miss = tl.full((), 0, tl.int32)
    neg_one64 = tl.full((), -1, tl.int64)
    one64 = tl.full((), 1, tl.int64)
    inf64 = tl.full((), 0x7FFFFFFFFFFFFFFF, tl.int64)
    for i in range(R):
        e = tl.load(IDS + i).to(tl.int32)
        valid = (e >= 0) & (e < E)
        present = tl.sum((live & (experts == e)).to(tl.int32), 0) > 0
        if valid & ~present:
            # Empty slots first; minimum index breaks all ties deterministically.
            priority = tl.where(experts < 0, neg_one64, scores)
            candidate = live & ~needed
            best = tl.min(tl.where(candidate, priority, inf64), 0)
            victim = tl.min(tl.where(candidate & (priority == best), s, B), 0)
            old = tl.sum(tl.where(s == victim, experts, 0), 0)
            tl.store(TABLE + tl.maximum(old, 0), -1, old >= 0)
            tl.store(TABLE + e, victim)
            chosen = s == victim
            experts = tl.where(chosen, e, experts)
            scores = tl.where(chosen, clock if POLICY == 0 else one64, scores)
            needed = needed | chosen
            misses = tl.where(chosen, e, misses)
            tl.store(MISS_SLOTS + n_miss, victim)
            n_miss = n_miss + 1
        match = live & valid & (experts == e)
        slot = tl.max(tl.where(match, s, -1), 0)
        tl.store(OUT + i, slot)
    tl.store(EXPERTS + s, experts, live)
    tl.store(SCORES + s, scores, live)
    tl.store(MISS + s, misses, live)
    tl.store(N_MISS, n_miss)
    tl.store(CLOCK, clock)


@triton.jit
def gather(SRC, DST, MISS, N_MISS, MISS_SLOTS, SLAB: tl.constexpr, BLOCK: tl.constexpr):
    # Fixed grid for graph replay. Works with both *i32 (16B-aligned vectorized)
    # and *u8 (byte-tail fallback). Uses evict_first on host UVA SRC reads to
    # avoid polluting RDNA 4's Infinity Cache (MALL).
    tiles = tl.cdiv(SLAB, BLOCK)
    end = tl.load(N_MISS) * tiles
    work = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    while work < end:
        slot = tl.load(MISS_SLOTS + work // tiles)
        expert = tl.load(MISS + slot)
        offset = (work % tiles) * BLOCK + offs
        mask = offset < SLAB
        value = tl.load(
            SRC + expert.to(tl.int64) * SLAB + offset,
            mask=mask,
            other=0,
            eviction_policy="evict_first",
        )
        tl.store(DST + slot.to(tl.int64) * SLAB + offset, value, mask=mask)
        work += tl.num_programs(0)


@triton.jit
def gather_fused4(
    SRC0,
    DST0,
    SRC1,
    DST1,
    SRC2,
    DST2,
    SRC3,
    DST3,
    MISS,
    N_MISS,
    MISS_SLOTS,
    SLAB0: tl.constexpr,
    SLAB1: tl.constexpr,
    SLAB2: tl.constexpr,
    SLAB3: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Single persistent launch for W13, W2, W13_scale, and W2_scale.
    # Cuts per-layer launches from 5 to 2 (manage + gather_fused4) and eliminates
    # drain bubbles between weight and scale copies.
    t0 = tl.cdiv(SLAB0, BLOCK)
    t1 = tl.cdiv(SLAB1, BLOCK)
    t2 = tl.cdiv(SLAB2, BLOCK)
    t3 = tl.cdiv(SLAB3, BLOCK)
    t01 = t0 + t1
    t012 = t01 + t2
    total_tiles = t012 + t3
    end = tl.load(N_MISS) * total_tiles
    work = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    while work < end:
        miss_idx = work // total_tiles
        local_tile = work % total_tiles
        slot = tl.load(MISS_SLOTS + miss_idx)
        expert = tl.load(MISS + slot)
        e64 = expert.to(tl.int64)
        s64 = slot.to(tl.int64)
        if local_tile < t0:
            offset = local_tile * BLOCK + offs
            mask = offset < SLAB0
            val = tl.load(
                SRC0 + e64 * SLAB0 + offset,
                mask=mask,
                other=0,
                eviction_policy="evict_first",
            )
            tl.store(DST0 + s64 * SLAB0 + offset, val, mask=mask)
        elif local_tile < t01:
            offset = (local_tile - t0) * BLOCK + offs
            mask = offset < SLAB1
            val = tl.load(
                SRC1 + e64 * SLAB1 + offset,
                mask=mask,
                other=0,
                eviction_policy="evict_first",
            )
            tl.store(DST1 + s64 * SLAB1 + offset, val, mask=mask)
        elif local_tile < t012:
            offset = (local_tile - t01) * BLOCK + offs
            mask = offset < SLAB2
            val = tl.load(
                SRC2 + e64 * SLAB2 + offset,
                mask=mask,
                other=0,
                eviction_policy="evict_first",
            )
            tl.store(DST2 + s64 * SLAB2 + offset, val, mask=mask)
        else:
            offset = (local_tile - t012) * BLOCK + offs
            mask = offset < SLAB3
            val = tl.load(
                SRC3 + e64 * SLAB3 + offset,
                mask=mask,
                other=0,
                eviction_policy="evict_first",
            )
            tl.store(DST3 + s64 * SLAB3 + offset, val, mask=mask)
        work += tl.num_programs(0)
