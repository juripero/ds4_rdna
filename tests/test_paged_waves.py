"""Tests for wide scheduling, locality ordering, and TP numerical parity."""

from __future__ import annotations

import types
import unittest

import torch

from vllm_expert_cache.backends.paged_waves import (
    expert_groups,
    expert_waves,
    graph_mode_name,
    graph_row_limit,
    should_use_expert_waves,
    token_waves,
)


class _DummySlotCache:
    """CPU reference slot cache for testing paged_waves without a GPU."""

    def __init__(self, weights_w13: torch.Tensor, weights_w2: torch.Tensor, slots: int):
        self.E = weights_w13.shape[0]
        self.S = slots
        self.w13_src = weights_w13
        self.w2_src = weights_w2
        self.w13_slot = torch.zeros((slots, *weights_w13.shape[1:]), dtype=weights_w13.dtype)
        self.w2_slot = torch.zeros((slots, *weights_w2.shape[1:]), dtype=weights_w2.dtype)
        self.table = torch.full((self.E,), -1, dtype=torch.int32)
        self.slot_expert = torch.full((slots,), -1, dtype=torch.int32)
        self.scores = [0] * slots
        self.clock = 0
        self.refresh_calls = 0
        self.fetches = 0

    def refresh(self, ids: torch.Tensor) -> torch.Tensor:
        self.refresh_calls += 1
        self.clock += 1
        flat = ids.reshape(-1).tolist()
        needed = set()
        for e in flat:
            if 0 <= e < self.E and self.table[e].item() >= 0:
                s = self.table[e].item()
                needed.add(s)
                self.scores[s] = self.clock
        out = []
        for e in flat:
            if not (0 <= e < self.E):
                out.append(-1)
                continue
            s = self.table[e].item()
            if s < 0:
                candidates = [i for i in range(self.S) if i not in needed]
                assert candidates, "slot bank overflow"
                victim = min(
                    candidates,
                    key=lambda i: (-1 if self.slot_expert[i].item() < 0 else self.scores[i], i),
                )
                old = self.slot_expert[victim].item()
                if old >= 0:
                    self.table[old] = -1
                self.table[e] = victim
                self.slot_expert[victim] = e
                self.scores[victim] = self.clock
                needed.add(victim)
                self.w13_slot[victim].copy_(self.w13_src[e])
                self.w2_slot[victim].copy_(self.w2_src[e])
                self.fetches += 1
                s = victim
            out.append(s)
        return torch.tensor(out, dtype=ids.dtype).view(ids.shape)


def _reference_moe(x, weights, ids, w13, w2):
    out = torch.zeros_like(x, dtype=torch.float32)
    E = w13.shape[0]
    inter = w2.shape[2]
    for t in range(x.shape[0]):
        for k in range(ids.shape[1]):
            e = int(ids[t, k].item())
            if not (0 <= e < E):
                continue
            h = x[t].float()
            gate_up = torch.mv(w13[e].float(), h)
            act = torch.nn.functional.silu(gate_up[:inter]) * gate_up[inter:]
            out[t] += weights[t, k].float() * torch.mv(w2[e].float(), act)
    return out.to(x.dtype)


class TestPagedWaves(unittest.TestCase):
    def test_schedule_selection_full_decode_only(self):
        cfg = types.SimpleNamespace(
            model_config=types.SimpleNamespace(enforce_eager=False),
            compilation_config=types.SimpleNamespace(
                cudagraph_mode=types.SimpleNamespace(name="FULL_DECODE_ONLY"),
                max_cudagraph_capture_size=512,
            ),
        )
        self.assertEqual(graph_mode_name(cfg), "FULL_DECODE_ONLY")
        self.assertEqual(graph_row_limit(cfg), 512)
        # Eager prefill <= 512 must take expert_waves when forward_context mode is NONE.
        self.assertTrue(
            should_use_expert_waves(
                128, 512, graph_mode="FULL_DECODE_ONLY", in_capture_scope=False, runtime_graph_mode_none=True
            )
        )
        # Warmup/capture inside CudaGraphManager must stay on token_waves.
        self.assertFalse(
            should_use_expert_waves(
                128, 512, graph_mode="FULL_DECODE_ONLY", in_capture_scope=True, runtime_graph_mode_none=True
            )
        )
        # Non-NONE runtime graph mode <= 512 must stay on token_waves.
        self.assertFalse(
            should_use_expert_waves(
                128, 512, graph_mode="FULL_DECODE_ONLY", in_capture_scope=False, runtime_graph_mode_none=False
            )
        )
        # Rows > 512 always take expert_waves outside capture.
        self.assertTrue(
            should_use_expert_waves(
                600, 512, graph_mode="FULL_DECODE_ONLY", in_capture_scope=False, runtime_graph_mode_none=False
            )
        )
        # PIECEWISE stays on token_waves conservatively.
        self.assertFalse(
            should_use_expert_waves(
                128, None, graph_mode="PIECEWISE", in_capture_scope=False, runtime_graph_mode_none=True
            )
        )
        # enforce_eager / NONE always takes expert_waves outside capture.
        self.assertTrue(
            should_use_expert_waves(
                16, 0, graph_mode="NONE", in_capture_scope=False, runtime_graph_mode_none=False
            )
        )

    def test_expert_groups_hits_first_and_hot_misses_last(self):
        # Counts for experts 0..7; experts 1 and 5 are resident hits.
        counts = [10, 2, 50, 5, 0, 1, 20, 30]
        resident = [5, 1, -1, -1]
        groups = expert_groups(counts, resident, capacity=4)
        # Group 0: hits [1, 5] then coldest misses [3 (5), 0 (10)]
        # Group 1: hottest misses [6 (20), 7 (30), 2 (50)] -> stays resident for decode
        self.assertEqual(groups, [[1, 5, 3, 0], [6, 7, 2]])

    def test_expert_waves_chunk_locality_and_single_fetch(self):
        torch.manual_seed(7)
        E, S, T, topk, H, inter = 16, 4, 64, 4, 8, 6
        w13 = torch.randn(E, 2 * inter, H)
        w2 = torch.randn(E, H, inter)
        cache = _DummySlotCache(w13, w2, slots=S)
        x = torch.randn(T, H)
        ids = torch.randint(0, E, (T, topk), dtype=torch.int32)
        # Inject invalid/padded IDs and noncontiguous router weights.
        ids[0, 0] = -1
        ids[5, 2] = E + 3
        weights = torch.randn(topk, T).t()  # noncontiguous

        distinct_per_chunk = []

        def run(rows, w, mapped):
            distinct_per_chunk.append(len(set(mapped.reshape(-1).tolist())))
            return _reference_moe(rows, w, mapped, cache.w13_slot, cache.w2_slot)

        out = expert_waves(cache, run, x, weights, ids, route_chunk=16)
        ref = _reference_moe(x, weights, ids, w13, w2)
        self.assertTrue(torch.allclose(out, ref, atol=1e-4, rtol=1e-4))
        # Every touched valid expert is fetched at most once in an eager prefill.
        valid_experts = {e for e in ids.reshape(-1).tolist() if 0 <= e < E}
        self.assertEqual(cache.fetches, len(valid_experts))
        # With (wave, expert) sorting and ~16 assignments per expert, most chunks touch <=2 experts
        # instead of all S=4 slots.
        self.assertLess(sum(distinct_per_chunk) / len(distinct_per_chunk), 2.5)

    def test_tp_sharded_parity_both_schedules(self):
        torch.manual_seed(11)
        E, S, T, topk, H, full_inter = 12, 6, 18, 3, 8, 16
        w13_full = torch.randn(E, 2 * full_inter, H)
        w2_full = torch.randn(E, H, full_inter)
        x = torch.randn(T, H)
        ids = torch.randint(0, E, (T, topk), dtype=torch.int64)
        weights = torch.softmax(torch.randn(T, topk), dim=-1)
        ref = _reference_moe(x, weights, ids, w13_full, w2_full)

        for tp in (1, 2, 4, 8):
            shard = full_inter // tp
            for schedule in ("expert", "token"):
                partial_sum = torch.zeros_like(ref)
                for rank in range(tp):
                    lo, hi = rank * shard, (rank + 1) * shard
                    w1 = w13_full[:, lo:hi, :]
                    w3 = w13_full[:, full_inter + lo : full_inter + hi, :]
                    w13_r = torch.cat([w1, w3], dim=1).contiguous()
                    w2_r = w2_full[:, :, lo:hi].contiguous()
                    cache = _DummySlotCache(w13_r, w2_r, slots=S)

                    def run(rows, w, mapped, c=cache):
                        return _reference_moe(rows, w, mapped, c.w13_slot, c.w2_slot)

                    if schedule == "expert":
                        partial_sum += expert_waves(cache, run, x, weights, ids, route_chunk=12)
                    else:
                        partial_sum += token_waves(cache, run, x, weights, ids)
                self.assertTrue(
                    torch.allclose(partial_sum, ref, atol=1e-4, rtol=1e-4),
                    f"Mismatch for tp={tp} schedule={schedule}",
                )


if __name__ == "__main__":
    unittest.main()
