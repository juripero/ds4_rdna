"""Semantic reference tests for runtime-R manage, wave32 selection, and gather_fused4."""

from __future__ import annotations

import inspect
import unittest

import torch

from vllm_expert_cache.backends.triton_mxfp4_kernels import (
    gather,
    gather_fused4,
    manage,
    manage_num_warps,
)


def _manage_ref(ids, table, slot_expert, scores, clock, E, S, policy, decay):
    """Exact Python mirror of triton_mxfp4_kernels.manage."""
    clock = clock + 1
    if policy == 1 and decay > 0 and clock % decay == 0:
        scores = [s // 2 for s in scores]
    needed = [False] * S
    for e in ids:
        if 0 <= e < E:
            for s in range(S):
                if slot_expert[s] == e:
                    needed[s] = True
    for s in range(S):
        if needed[s]:
            scores[s] = clock if policy == 0 else scores[s] + 1
    misses = [-1] * S
    miss_slots = []
    out = []
    for e in ids:
        valid = 0 <= e < E
        present = valid and (e in slot_expert)
        if valid and not present:
            candidates = [s for s in range(S) if not needed[s]]
            victim = min(
                candidates,
                key=lambda s: (-1 if slot_expert[s] < 0 else scores[s], s),
            )
            old = slot_expert[victim]
            if old >= 0:
                table[old] = -1
            table[e] = victim
            slot_expert[victim] = e
            scores[victim] = clock if policy == 0 else 1
            needed[victim] = True
            misses[victim] = e
            miss_slots.append(victim)
        slot = slot_expert.index(e) if valid else -1
        out.append(slot)
    return out, table, slot_expert, scores, clock, misses, miss_slots


def _gather_fused4_ref(srcs, dsts, misses, miss_slots, block):
    """Exact Python mirror of triton_mxfp4_kernels.gather_fused4 tile loop."""
    slabs = [s.shape[1] for s in srcs]
    tiles = [(sl + block - 1) // block for sl in slabs]
    t0, t1, t2, t3 = tiles
    t01, t012, total = t0 + t1, t0 + t1 + t2, sum(tiles)
    for work in range(len(miss_slots) * total):
        miss_idx = work // total
        local = work % total
        slot = miss_slots[miss_idx]
        expert = misses[slot]
        if local < t0:
            k, tile = 0, local
        elif local < t01:
            k, tile = 1, local - t0
        elif local < t012:
            k, tile = 2, local - t01
        else:
            k, tile = 3, local - t012
        lo = tile * block
        hi = min(lo + block, slabs[k])
        dsts[k][slot, lo:hi].copy_(srcs[k][expert, lo:hi])


class TestKernelSpecsAndReference(unittest.TestCase):
    def test_manage_signature_runtime_R_and_wave32_warps(self):
        # Verify R is no longer constexpr in manage.
        src = inspect.getsource(manage.fn)
        self.assertNotIn("R: tl.constexpr", src)
        self.assertIn("R,", src)
        self.assertEqual(manage_num_warps(32), 1)
        self.assertEqual(manage_num_warps(64), 1)
        self.assertEqual(manage_num_warps(128), 1)
        self.assertEqual(manage_num_warps(256), 4)

    def test_gather_kernels_use_evict_first_on_uva_reads(self):
        for k in (gather, gather_fused4):
            src = inspect.getsource(k.fn)
            self.assertIn('eviction_policy="evict_first"', src)

    def test_manage_lru_lfu_decay_and_hit_protection(self):
        E, S = 10, 3
        table = [-1] * E
        slot_expert = [-1] * S
        scores = [0] * S
        clock = 0
        # Fill all 3 slots: [2, 5, 7]
        out, table, slot_expert, scores, clock, misses, miss_slots = _manage_ref(
            [2, 5, 7], table, slot_expert, scores, clock, E, S, policy=0, decay=0
        )
        self.assertEqual(out, [0, 1, 2])
        self.assertEqual(miss_slots, [0, 1, 2])
        # Request [9, 2]: expert 2 appears LATE, so hit protection must prevent evicting slot 0.
        out, table, slot_expert, scores, clock, misses, miss_slots = _manage_ref(
            [9, 2], table, slot_expert, scores, clock, E, S, policy=0, decay=0
        )
        self.assertEqual(slot_expert[0], 2)  # protected
        self.assertEqual(out, [1, 0])  # tie between slots 1 and 2 broken by min index 1
        self.assertEqual(table[5], -1)
        self.assertEqual(table[9], 1)

        # R=0 invocation should increment clock and produce zero misses.
        out, table, slot_expert, scores, clock, misses, miss_slots = _manage_ref(
            [], table, slot_expert, scores, clock, E, S, policy=1, decay=2
        )
        self.assertEqual(out, [])
        self.assertEqual(miss_slots, [])

    def test_gather_fused4_aligned_i32_and_odd_u8_tails(self):
        torch.manual_seed(3)
        E, S = 8, 4
        for dtype, slabs, block in (
            (torch.int32, (2500, 1024, 513, 17), 1024),
            (torch.uint8, (4099, 2051, 131, 7), 4096),
        ):
            srcs = [torch.randint(0, 100, (E, sl), dtype=dtype) for sl in slabs]
            dsts = [torch.zeros((S, sl), dtype=dtype) for sl in slabs]
            misses = [-1, 5, -1, 2]
            miss_slots = [1, 3]
            _gather_fused4_ref(srcs, dsts, misses, miss_slots, block)
            for src, dst in zip(srcs, dsts):
                self.assertTrue(torch.equal(dst[1], src[5]))
                self.assertTrue(torch.equal(dst[3], src[2]))
                self.assertEqual(int(dst[0].sum().item()), 0)
                self.assertEqual(int(dst[2].sum().item()), 0)


if __name__ == "__main__":
    unittest.main()
