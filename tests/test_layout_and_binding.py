"""Tests for physical slab alignment, transposed axes, and Binding.slots_bound."""

from __future__ import annotations

import types
import unittest
from dataclasses import dataclass

import torch

from vllm_expert_cache.backends.triton_mxfp4 import Binding
from vllm_expert_cache.backends.triton_mxfp4_layout import (
    empty_slots,
    expert_slab,
    is_vec16_aligned,
    physical_bytes,
    physical_i32,
)


@dataclass
class _FakePrecision:
    b_mx_scale: object


class _FakeStorage:
    def __init__(self, data):
        self.data = data
        self.layout = object()


class _FakeWrapped:
    def __init__(self, data):
        self.storage = _FakeStorage(data)
        self.shape = list(data.shape)
        self.shape_max = list(data.shape)
        self.dtype = "fp4"


class TestLayoutAndBinding(unittest.TestCase):
    def test_slab_alignment_and_transposed_inner_axes(self):
        # 16-byte aligned contiguous tensor
        t = torch.arange(4 * 8 * 16, dtype=torch.uint8).view(4, 8, 16)
        self.assertEqual(expert_slab(t, 4), 128)
        self.assertTrue(is_vec16_aligned(t))
        self.assertEqual(physical_i32(t).numel(), (4 * 128) // 4)

        # Transposed inner axes preserve dense physical slab
        t_trans = t.transpose(1, 2)
        self.assertEqual(expert_slab(t_trans, 4), 128)
        self.assertTrue(is_vec16_aligned(t_trans))
        slots = empty_slots(t_trans, 4, 2)
        self.assertEqual(slots.stride(), t_trans.stride())
        self.assertTrue(torch.equal(physical_bytes(t_trans), physical_bytes(t)))

        # Odd slab size rejects physical_i32 and falls back to uint8
        odd = torch.zeros((4, 3, 5), dtype=torch.uint8)
        self.assertEqual(expert_slab(odd, 4), 15)
        self.assertFalse(is_vec16_aligned(odd))
        with self.assertRaises(ValueError):
            physical_i32(odd)

        # Holes in inner axes rejected
        holed = t[:, ::2, :]
        with self.assertRaises(ValueError):
            expert_slab(holed, 4)

    def test_slots_bound_rebinds_and_restores_global_and_local_counts(self):
        E, S = 8, 3
        layer = torch.nn.Module()
        layer.global_num_experts = E
        layer.local_num_experts = E
        layer.register_parameter("w13_weight", torch.nn.Parameter(torch.zeros((E, 4, 4), dtype=torch.uint8), requires_grad=False))
        layer.register_parameter("w2_weight", torch.nn.Parameter(torch.zeros((E, 4, 4), dtype=torch.uint8), requires_grad=False))
        layer.register_parameter("w13_weight_scale", torch.nn.Parameter(torch.zeros((E, 4, 4), dtype=torch.uint8), requires_grad=False))
        layer.register_parameter("w2_weight_scale", torch.nn.Parameter(torch.zeros((E, 4, 4), dtype=torch.uint8), requires_grad=False))

        cache = types.SimpleNamespace(
            S=S,
            E=E,
            names=["w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"],
            slots={
                n: torch.zeros((S, 4, 4), dtype=torch.uint8)
                for n in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
            },
            started=False,
        )
        full_cfg = types.SimpleNamespace(tag="full")
        slot_cfg = types.SimpleNamespace(tag="slot")
        experts = types.SimpleNamespace(quant_config=full_cfg)
        method = types.SimpleNamespace(
            moe_kernel=types.SimpleNamespace(fused_experts=experts),
            moe_quant_config=full_cfg,
            w13_precision_config=_FakePrecision(_FakeWrapped(layer.w13_weight_scale)),
            w2_precision_config=_FakePrecision(_FakeWrapped(layer.w2_weight_scale)),
        )
        layer.w13_weight_triton = _FakeWrapped(layer.w13_weight)
        layer.w2_weight_triton = _FakeWrapped(layer.w2_weight)

        # Build Binding bypassing triton_kernels import by populating attributes directly.
        binding = object.__new__(Binding)
        binding.layer = layer
        binding.method = method
        binding.cache = cache
        binding.experts = experts
        binding._has_local_num_experts = True
        binding.full_wrappers = {"w13_weight_triton": layer.w13_weight_triton, "w2_weight_triton": layer.w2_weight_triton}
        binding.slot_wrappers = {
            "w13_weight_triton": _FakeWrapped(cache.slots["w13_weight"]),
            "w2_weight_triton": _FakeWrapped(cache.slots["w2_weight"]),
        }
        binding.full_precisions = {
            "w13_precision_config": method.w13_precision_config,
            "w2_precision_config": method.w2_precision_config,
        }
        binding.slot_precisions = {
            "w13_precision_config": _FakePrecision(_FakeWrapped(cache.slots["w13_weight_scale"])),
            "w2_precision_config": _FakePrecision(_FakeWrapped(cache.slots["w2_weight_scale"])),
        }
        binding.slot_params = {
            n: torch.nn.Parameter(v, requires_grad=False) for n, v in cache.slots.items()
        }
        binding.full_cfg = full_cfg
        binding.slot_cfg = slot_cfg
        binding.signatures = {n: binding._signature(getattr(layer, n)) for n in cache.names}

        with self.assertRaises(RuntimeError):
            with binding.slots_bound():
                self.assertEqual(layer.global_num_experts, S)
                self.assertEqual(layer.local_num_experts, S)
                self.assertIs(method.moe_quant_config, slot_cfg)
                self.assertIs(experts.quant_config, slot_cfg)
                self.assertEqual(layer.w13_weight.shape[0], S)
                raise RuntimeError("boom")

        # All state must be restored cleanly after exception.
        self.assertEqual(layer.global_num_experts, E)
        self.assertEqual(layer.local_num_experts, E)
        self.assertIs(method.moe_quant_config, full_cfg)
        self.assertIs(experts.quant_config, full_cfg)
        self.assertEqual(layer.w13_weight.shape[0], E)


if __name__ == "__main__":
    unittest.main()
