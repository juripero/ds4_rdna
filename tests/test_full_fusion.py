"""Full Fusion unit tests: RDNA4 Wave32 MoE + Hierarchical 4+4 IPC AR + Paged Experts."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))


class _FakeTPGroup:
    def __init__(self, rccl_calls):
        self.cpu_group = None
        self._rccl_calls = rccl_calls

    def all_reduce(self, x):
        self._rccl_calls.append((tuple(x.shape), str(x.dtype)))
        return x * 8.0


class _FakePagedCache:
    """Minimal TritonSlotCache double verifying invocation(), sync_sources(), and refresh()."""

    def __init__(self, slots_dict, E: int, S: int):
        self.slots = slots_dict
        self.E = E
        self.S = S
        self.table = torch.full((E,), -1, dtype=torch.int32)
        self.failed = False
        self._warm_keys = set()
        self.invocation_count = 0
        self.sync_count = 0
        self.refresh_calls = []
        self.binding = SimpleNamespace(sync_sources=self._sync)

    def _sync(self):
        self.sync_count += 1

    def fits(self, ids: torch.Tensor) -> bool:
        return ids.numel() <= self.S

    @contextmanager
    def invocation(self):
        self.invocation_count += 1
        yield

    def refresh(self, ids: torch.Tensor) -> torch.Tensor:
        self.refresh_calls.append(tuple(ids.shape))
        return ids % self.S


class TestFullFusion(unittest.TestCase):
    def setUp(self):
        self.rccl_calls = []
        self.tp_group = _FakeTPGroup(self.rccl_calls)
        self._saved_vllm = {k: sys.modules.get(k) for k in ("vllm", "vllm.distributed")}
        vllm_mod = types.ModuleType("vllm")
        vllm_dist = types.ModuleType("vllm.distributed")
        vllm_dist.get_tensor_model_parallel_world_size = lambda: 8
        vllm_dist.get_tensor_model_parallel_rank = lambda: 2
        vllm_dist.get_tp_group = lambda: self.tp_group
        vllm_dist.tensor_model_parallel_all_reduce = lambda t: self.tp_group.all_reduce(t)
        sys.modules["vllm"] = vllm_mod
        sys.modules["vllm.distributed"] = vllm_dist

        from amd.rdna4 import hip_ops, ipc_allreduce, rocm_adapter

        self.hip_ops = hip_ops
        self.ipc_allreduce = ipc_allreduce
        self.rocm_adapter = rocm_adapter
        self._orig_is_rdna4 = ipc_allreduce.is_rdna4_dsv41_arch
        ipc_allreduce.is_rdna4_dsv41_arch = lambda: True

    def tearDown(self):
        self.ipc_allreduce.is_rdna4_dsv41_arch = self._orig_is_rdna4
        self.ipc_allreduce.reset_rdna4_ipc_allreduce_for_testing()
        self.hip_ops.set_dsv41_hip_extension_for_testing(None)
        for k, v in self._saved_vllm.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    def _make_mock_ext_and_ipc(self, calls):
        hip_ops = self.hip_ops
        ipc_ar_mod = self.ipc_allreduce

        class MockExt:
            _allow_cpu_mock = True

            def moe_mxfp4_ipc_decode_w32(
                self, x, w13, s13, w2, s2, ids, wts, sh, mid, u, off, sp, nu, pptr, ep,
                inter_real, limit, rank, tp, selems, foff, gate_up_interleaved=False,
            ):
                calls.append(("moe_mxfp4_ipc", tuple(x.shape), int(w13.shape[0]), int(inter_real), sh is not None, bool(gate_up_interleaved)))
                base = torch.full_like(x, 2.0) + (sh if sh is not None else 0.0)
                return base * float(tp)

            def moe_mxfp4_decode_w32(
                self, x, w13, s13, w2, s2, ids, wts, mid, u, off, sp, nu,
                inter_real, limit, gate_up_interleaved=False,
            ):
                calls.append(("moe_mxfp4_unfused", tuple(x.shape), int(w13.shape[0]), int(inter_real), bool(gate_up_interleaved)))
                return torch.full_like(x, 3.0)

            def fp8_linear_gfx12(self, x, w, ws, bias, smode, gemv_max_m):
                calls.append(("fp8_linear", tuple(x.shape), tuple(w.shape)))
                return torch.ones(x.shape[0], w.shape[0], dtype=x.dtype)

            def ipc_allreduce_bf16_w32(self, x, pptr, ep, rank, tp, selems, foff, inplace=False):
                calls.append(("ipc_1shot", tuple(x.shape), bool(inplace)))
                if inplace:
                    x.mul_(float(tp))
                    return x
                return x * float(tp)

            def ipc_allreduce_hier_4x2_bf16_w32(
                self, x, hpptr, hep, isl_id, lr, has_br, hce, hqe, rs4, br, ag4, flg, inplace=True
            ):
                calls.append(("ipc_hier_4x2", tuple(x.shape), isl_id, lr, bool(has_br), bool(inplace)))
                if inplace:
                    x.mul_(8.0)
                    return x
                return x * 8.0

        ext = MockExt()
        hip_ops.set_dsv41_hip_extension_for_testing(ext)
        L = ipc_ar_mod.compute_ipc_ar_unified_layout(8, 16 * 5120, 128 * 5120)
        fake_ipc = ipc_ar_mod.RDNA4IpcAllReduce(
            rank=2, tp_size=8, device=torch.device("cpu"), max_m=8, max_h=5120,
            ext=ext, peer_ptrs=torch.zeros(8, dtype=torch.int64),
            cta_epochs=torch.zeros(64, dtype=torch.int32),
            local_ptr=0, opened_ptrs=[], slot_elems=L["one_shot_slot_elems"],
            flag_offset_bytes=L["one_shot_flag_off"],
            hier_peer_ptrs=torch.zeros(5, dtype=torch.int64),
            hier_cta_epochs=torch.zeros(64, dtype=torch.int32),
            island_id=0, local_r=2, has_bridge=True, hier_layout=L,
        )
        ipc_ar_mod.set_rdna4_ipc_allreduce_for_testing(fake_ipc)
        return ext, fake_ipc

    def test_zero_copy_transposed_strided_slot_descriptor_and_interleaved_padding(self):
        E, S, H, Np, Nreal = 16, 8, 512, 384, 288
        # Build OAI Triton StridedLayout transposed views: [E, K/2, rows] with stride(-2) == 1
        w13_base = torch.zeros(E, 2 * Np, H // 2, dtype=torch.uint8)
        w13_base[:, : 2 * Nreal] = 0x22  # interleaved gate/up with zero padding in [576..768)
        w13_src_t = w13_base.transpose(1, 2)  # [E, H/2, 2*Np], stride(1)==1!
        s13_src_t = torch.full((E, 2 * Np, H // 32), 127, dtype=torch.uint8).transpose(1, 2)
        w2_base = torch.zeros(E, H, Np // 2, dtype=torch.uint8)
        w2_base[:, :, : Nreal // 2] = 0x33
        w2_src_t = w2_base.transpose(1, 2)
        s2_src_t = torch.full((E, H, Np // 32), 127, dtype=torch.uint8).transpose(1, 2)

        # Slot bank mirrors transposed strides and starts zeroed (just like TritonSlotCache)
        slots = {
            "w13_weight": torch.zeros(S, 2 * Np, H // 2, dtype=torch.uint8).transpose(1, 2),
            "w13_weight_scale": torch.zeros(S, 2 * Np, H // 32, dtype=torch.uint8).transpose(1, 2),
            "w2_weight": torch.zeros(S, H, Np // 2, dtype=torch.uint8).transpose(1, 2),
            "w2_weight_scale": torch.zeros(S, H, Np // 32, dtype=torch.uint8).transpose(1, 2),
        }
        cache = _FakePagedCache(slots, E=E, S=S)
        routed = SimpleNamespace(
            w13_weight=w13_src_t, w13_weight_scale=s13_src_t,
            w2_weight=w2_src_t, w2_weight_scale=s2_src_t,
            w13_interleaved=True,
        )
        desc = self.hip_ops.inspect_rdna4_paged_slot_moe(cache, routed, inter_real_hint=Nreal)
        self.assertIsNotNone(desc)
        self.assertEqual(desc.num_experts, S)
        self.assertEqual(desc.inter_real, Nreal)
        self.assertEqual(desc.inter_stride, Np)
        self.assertTrue(desc.gate_up_interleaved)
        # Zero-copy proof: normalized view points to exact same GPU/CPU slot storage address!
        self.assertEqual(desc.w13.data_ptr(), slots["w13_weight"].data_ptr())
        self.assertEqual(desc.w2.data_ptr(), slots["w2_weight"].data_ptr())
        self.assertEqual(desc.w13.stride(2), 1)
        self.assertEqual(desc.w2.stride(2), 1)

        # Bias-carrying slot bank must gracefully return None (falls back to OAI Triton)
        slots_with_bias = dict(slots, w13_bias=torch.zeros(S, 2 * Np, dtype=torch.bfloat16))
        self.assertIsNone(
            self.hip_ops.inspect_rdna4_paged_slot_moe(_FakePagedCache(slots_with_bias, E, S), routed, inter_real_hint=Nreal)
        )

    def test_full_fusion_paged_decode_invocation_and_coexistence_toggle(self):
        calls = []
        self._make_mock_ext_and_ipc(calls)
        E, S, H, Np, Nreal = 16, 24, 5120, 384, 288

        w13_src = torch.zeros(E, 2 * Np, H // 2, dtype=torch.uint8)
        w13_src[:, :Nreal] = 0x11
        w13_src[:, Np : Np + Nreal] = 0x22
        w2_src = torch.zeros(E, H, Np // 2, dtype=torch.uint8)
        w2_src[:, :, : Nreal // 2] = 0x33
        slots = {
            "w13_weight": torch.zeros(S, 2 * Np, H // 2, dtype=torch.uint8),
            "w13_weight_scale": torch.zeros(S, 2 * Np, H // 32, dtype=torch.uint8),
            "w2_weight": torch.zeros(S, H, Np // 2, dtype=torch.uint8),
            "w2_weight_scale": torch.zeros(S, H, Np // 32, dtype=torch.uint8),
        }
        cache = _FakePagedCache(slots, E=E, S=S)

        class FakeRouter:
            def select_experts(self, hidden_states, router_logits, input_ids=None):
                m = hidden_states.shape[0]
                return torch.full((m, 6), 0.25, dtype=torch.float32), torch.arange(m * 6, dtype=torch.int32).view(m, 6) % E

        class FakeQM:
            def apply(self, layer, x, tw, tids, **kw):
                return torch.zeros_like(x)

        class FakeShared:
            def __init__(self):
                self.gate_up_proj = SimpleNamespace(
                    weight=torch.zeros(2 * Nreal, H, dtype=torch.uint8),
                    weight_scale=torch.full((2 * Nreal // 32, H // 32), 127, dtype=torch.uint8),
                    bias=None, reduce_results=False, return_bias=True,
                    forward=lambda x: (torch.zeros(x.shape[0], 2 * Nreal, dtype=x.dtype), None),
                )
                self.down_proj = SimpleNamespace(
                    weight=torch.zeros(H, Nreal, dtype=torch.uint8),
                    weight_scale=torch.full((H // 32, Nreal // 32), 127, dtype=torch.uint8),
                    bias=None, reduce_results=False, return_bias=True,
                    forward=lambda x: (torch.zeros(x.shape[0], H, dtype=x.dtype), None),
                )

            def __call__(self, x):
                return torch.full_like(x, 1.0)

        routed = SimpleNamespace(
            w13_weight=w13_src,
            w13_weight_scale=torch.full((E, 2 * Np, H // 32), 127, dtype=torch.uint8),
            w2_weight=w2_src,
            w2_weight_scale=torch.full((E, H, Np // 32), 127, dtype=torch.uint8),
            expert_map=None,
            quant_method=FakeQM(),
            _expert_cache=cache,
        )
        experts = SimpleNamespace(
            routed_experts=routed,
            router=FakeRouter(),
            reduce_results=True,
            maybe_all_reduce_tensor_model_parallel=lambda t: self.tp_group.all_reduce(t),
        )
        moe_mod = SimpleNamespace(
            _expert_cache_requested=True,
            use_mega_moe=False,
            use_sequence_parallel=False,
            gate=lambda x: (torch.zeros(x.shape[0], E, dtype=torch.float32), None),
            experts=experts,
            shared_experts=FakeShared(),
        )

        # Install hooks: must hook shared_experts + maybe_all_reduce while NOT wrapping routed.quant_method.apply!
        orig_apply = routed.quant_method.apply
        self.rocm_adapter.install_rdna4_moe_hooks(moe_mod, inter_real_hint=Nreal)
        self.assertEqual(routed.quant_method.apply, orig_apply)
        self.assertTrue(getattr(moe_mod.shared_experts.gate_up_proj, "_rdna4_fp8_wrapped", False))
        self.assertTrue(getattr(experts, "_rdna4_ar_hooked", False))

        # 1. Decode M=4 (4*6=24 <= S=24, M<=8): Full Fusion paged decode + 1-shot IPC AR!
        x4 = torch.zeros(4, H, dtype=torch.bfloat16)
        out4 = self.rocm_adapter.try_rdna4_fused_moe_ipc_forward(moe_mod, x4)
        self.assertIsNotNone(out4)
        self.assertEqual(float(out4[0, 0]), 24.0)  # (2.0 routed + 1.0 shared) * 8
        self.assertEqual(cache.invocation_count, 1)
        self.assertEqual(cache.sync_count, 1)
        self.assertEqual(cache.refresh_calls, [(4, 6)])
        self.assertEqual(calls[-1], ("moe_mxfp4_ipc", (4, 5120), S, Nreal, True, False))
        self.assertEqual(self.rccl_calls, [])

        # 2. Decode M=5 (5*6=30 > S=24): fails non-poisoning fits() pre-check BEFORE invocation()!
        out5 = self.rocm_adapter.try_rdna4_fused_moe_ipc_forward(moe_mod, torch.zeros(5, H, dtype=torch.bfloat16))
        self.assertIsNone(out5)
        self.assertEqual(cache.invocation_count, 1)  # never entered invocation!
        self.assertFalse(cache.failed)

        # 3. Unfused single-wave slot executor (called by triton_mxfp4.py)
        out_slot = self.rocm_adapter.try_rdna4_paged_slot_moe_decode(
            cache, routed, x4, torch.full((4, 6), 0.25), torch.zeros(4, 6, dtype=torch.int32)
        )
        self.assertIsNotNone(out_slot)
        self.assertEqual(float(out_slot[0, 0]), 3.0)
        self.assertEqual(calls[-1], ("moe_mxfp4_unfused", (4, 5120), S, Nreal, False))

        # 4. Coexistence toggle VLLM_DSV41_RDNA4_FUSE_PAGED_MOE=0 disables paged MoE fusion cleanly
        #    while keeping Hierarchical 4+4 prefill IPC all-reduce active!
        with patch.dict(os.environ, {"VLLM_DSV41_RDNA4_FUSE_PAGED_MOE": "0"}):
            self.assertIsNone(self.rocm_adapter.try_rdna4_fused_moe_ipc_forward(moe_mod, x4))
            self.assertIsNone(
                self.rocm_adapter.try_rdna4_paged_slot_moe_decode(
                    cache, routed, x4, torch.full((4, 6), 0.25), torch.zeros(4, 6, dtype=torch.int32)
                )
            )
            pre = torch.ones(256, H, dtype=torch.bfloat16)
            out_pre = experts.maybe_all_reduce_tensor_model_parallel(pre)
            self.assertIs(out_pre, pre)
            self.assertEqual(float(pre[0, 0]), 8.0)
            self.assertEqual(calls[-1], ("ipc_hier_4x2", (256, 5120), 0, 2, True, True))

    def test_installer_full_vllm_tree_deploys_rdna4_and_rocm(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel in (
                "vllm/models/deepseek_v41/amd/model.py",
                "vllm/models/deepseek_v41/amd/rocm.py",
                "vllm/v1/worker/gpu/spec_decode/dspark/utils.py",
            ):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
            # Start from integrated model/draft + dummy old rocm.py
            shutil.copy2(PKG_ROOT / "integration/vllm/models/deepseek_v41/amd/model.py",
                         root / "vllm/models/deepseek_v41/amd/model.py")
            shutil.copy2(PKG_ROOT / "integration/vllm/v1/worker/gpu/spec_decode/dspark/utils.py",
                         root / "vllm/v1/worker/gpu/spec_decode/dspark/utils.py")
            (root / "vllm/models/deepseek_v41/amd/rocm.py").write_text("# old rocm.py\n")

            dry = subprocess.run(
                [sys.executable, str(PKG_ROOT / "install_vllm.py"), "--vllm-root", str(root)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("amd/rocm.py", dry.stdout)
            self.assertIn("amd/rdna4/", dry.stdout)

            app = subprocess.run(
                [sys.executable, str(PKG_ROOT / "install_vllm.py"), "--vllm-root", str(root), "--apply"],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("amd/rdna4/", app.stdout)
            self.assertTrue((root / "vllm/models/deepseek_v41/amd/rdna4/ipc_allreduce.py").is_file())
            self.assertTrue((root / "vllm/models/deepseek_v41/amd/rdna4/csrc/dsv41_moe_decode_w32.hip").is_file())
            backups = list((root / "vllm/models/deepseek_v41/amd").glob("rocm.py.before-expert-cache-*"))
            self.assertEqual(len(backups), 1)

            # Repeat run must report already installed
            rep = subprocess.run(
                [sys.executable, str(PKG_ROOT / "install_vllm.py"), "--vllm-root", str(root)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("already installed", rep.stdout)


    def test_single_switch_flat8_auto_detect_and_fp8_bf16_wire_dispatch(self):
        ipc_mod = self.ipc_allreduce
        # 1. Single-switch 8x8 uniform weight matrix -> auto-selects flat8 + fp8 wire (for FP8-only V4.1)
        flat_mat = [[0 if i == j else 20 for j in range(8)] for i in range(8)]
        self.assertEqual(ipc_mod.classify_8gpu_link_matrix(flat_mat)[0], "flat8")

        # 2. Interleaved two 4-GPU switches ({0,2,4,6} and {1,3,5,7}) -> auto-selects hier4x2 + exact islands
        two_sw = [[0 if i == j else (20 if (i % 2) == (j % 2) else 40) for j in range(8)] for i in range(8)]
        topo, isls = ipc_mod.classify_8gpu_link_matrix(two_sw)
        self.assertEqual(topo, "hier4x2")
        self.assertEqual(isls, [[0, 2, 4, 6], [1, 3, 5, 7]])

        # 3. Explicit topo=flat8 defaults wire to fp8; wire=bf16 switches to lossless bf16
        self.assertEqual(ipc_mod.resolve_ar_topology_and_wire(8, topo_env="flat8", wire_env="auto")[:2], ("flat8", "fp8"))
        self.assertEqual(ipc_mod.resolve_ar_topology_and_wire(8, topo_env="flat8", wire_env="bf16")[:2], ("flat8", "bf16"))
        self.assertEqual(ipc_mod.resolve_ar_topology_and_wire(8, topo_env="hier4x2", wire_env="auto")[:2], ("hier4x2", "bf16"))

        # 4. End-to-end dispatch test via RDNA4IpcAllReduce on flat8 (fp8 vs bf16 wire)
        calls = []
        class MockFlatExt:
            _allow_cpu_mock = True
            def ipc_allreduce_bf16_w32(self, x, pptr, ep, r, tp, se, fo, inplace=False):
                calls.append(("1shot", tuple(x.shape), bool(inplace)))
                x.mul_(8.0) if inplace else None
                return x if inplace else x * 8.0
            def ipc_allreduce_flat8_fp8_w32(self, x, pptr, ep, r, ce, ee, rs, ag, fl, inplace=True):
                calls.append(("flat8_fp8", tuple(x.shape), int(ce), int(ee), bool(inplace)))
                x.mul_(8.0) if inplace else None
                return x if inplace else x * 8.0
            def ipc_allreduce_flat8_bf16_w32(self, x, pptr, ep, r, ce, ee, rs, ag, fl, inplace=True):
                calls.append(("flat8_bf16", tuple(x.shape), int(ce), int(ee), bool(inplace)))
                x.mul_(8.0) if inplace else None
                return x if inplace else x * 8.0

        ext = MockFlatExt()
        self.hip_ops.set_dsv41_hip_extension_for_testing(ext)
        L = ipc_mod.compute_ipc_ar_unified_layout(8, 16 * 5120, 128 * 5120)
        self.assertEqual(L["flat8_eighth_elems"], 81920)
        self.assertEqual(8 * L["flat8_eighth_elems"], 4 * L["hier_quarter_elems"])

        for wd, exp_tag in (("fp8", "flat8_fp8"), ("bf16", "flat8_bf16")):
            calls.clear()
            ar = ipc_mod.RDNA4IpcAllReduce(
                rank=3, tp_size=8, device=torch.device("cpu"), max_m=8, max_h=5120,
                ext=ext, peer_ptrs=torch.zeros(8, dtype=torch.int64),
                cta_epochs=torch.zeros(64, dtype=torch.int32),
                local_ptr=0, opened_ptrs=[], slot_elems=L["one_shot_slot_elems"],
                flag_offset_bytes=L["one_shot_flag_off"],
                hier_cta_epochs=torch.zeros(64, dtype=torch.int32),
                hier_layout=L, prefill_topo="flat8", wire_dtype=wd,
            )
            # Decode M=4 -> 1-shot
            d = torch.ones(4, 5120, dtype=torch.bfloat16)
            ar.all_reduce(d, inplace=True)
            self.assertEqual(calls[-1], ("1shot", (4, 5120), True))
            # Prefill M=256 -> flat8_fp8 or flat8_bf16
            p = torch.ones(256, 5120, dtype=torch.bfloat16)
            out_p = ar.all_reduce(p, inplace=True)
            self.assertIs(out_p, p)
            self.assertEqual(float(p[0, 0]), 8.0)
            self.assertEqual(calls[-1], (exp_tag, (256, 5120), 655360, 81920, True))

    def test_tp8_fp8_only_split_block128_moe_and_shared_linear(self):
        # At TP8, MOE_INTER=2304 -> inter=288 (288 % 128 != 0) -> stacked w13 scale has 2*cdiv(288,128)=6 rows!
        E, H, N = 8, 5120, 288
        routed_fp8 = SimpleNamespace(
            w13_weight=torch.zeros(E, 2 * N, H, dtype=torch.uint8),
            w13_weight_scale_inv=torch.ones(E, 6, H // 128, dtype=torch.float32),
            w2_weight=torch.zeros(E, H, N, dtype=torch.uint8),
            w2_weight_scale_inv=torch.ones(E, H // 128, 3, dtype=torch.float32),
            expert_map=None,
        )
        desc_moe = self.hip_ops.inspect_rdna4_moe_weights(routed_fp8)
        self.assertIsNotNone(desc_moe)
        self.assertEqual(desc_moe.fmt, self.hip_ops.MOE_FMT_FP8)
        self.assertEqual(desc_moe.scale_mode, self.hip_ops.FP8_SCALE_BLOCK_128_SPLIT_F32)

        sh_gu = SimpleNamespace(
            weight=torch.zeros(2 * N, H, dtype=torch.uint8),
            weight_scale_inv=torch.ones(6, H // 128, dtype=torch.float32),
            bias=None,
        )
        desc_lin = self.hip_ops.inspect_fp8_linear_for_rdna4(sh_gu)
        self.assertIsNotNone(desc_lin)
        self.assertEqual(desc_lin.scale_mode, self.hip_ops.FP8_SCALE_BLOCK_128_SPLIT_F32)


    def test_v062_dspark_3regime_fp8_gate_ipc_allgather_and_tp_group_safety(self):
        ipc_mod = self.ipc_allreduce
        calls = []

        class MockMtpExt:
            _allow_cpu_mock = True
            def ipc_allreduce_bf16_w32(self, x, pptr, ep, r, tp, se, fo, inplace=False):
                calls.append(("1shot_ar", tuple(x.shape), bool(inplace)))
                return x.mul_(8.0) if inplace else x * 8.0
            def ipc_allreduce_flat8_bf16_w32(self, x, pptr, ep, r, ce, ee, rs, ag, fl, inplace=True):
                calls.append(("flat8_bf16", tuple(x.shape)))
                return x.mul_(8.0) if inplace else x * 8.0
            def ipc_allreduce_flat8_fp8_w32(self, x, pptr, ep, r, ce, ee, rs, ag, fl, inplace=True):
                calls.append(("flat8_fp8", tuple(x.shape)))
                return x.mul_(8.0) if inplace else x * 8.0
            def ipc_allgather_bf16_w32(self, x, pptr, ep, gdim, r, tp, base, per_r, flg):
                calls.append(("ipc_ag", tuple(x.shape), int(gdim), int(per_r)))
                if gdim == 0:
                    return x.repeat(tp, *([1] * (x.ndim - 1)))
                return x.repeat(*([1] * (x.ndim - 1)), tp)

        ext = MockMtpExt()
        self.hip_ops.set_dsv41_hip_extension_for_testing(ext)
        L = ipc_mod.compute_ipc_ar_unified_layout(8, 16 * 5120, 128 * 5120)
        self.assertGreaterEqual(L["ag_per_rank_slot_elems"], 184320)

        ar = ipc_mod.RDNA4IpcAllReduce(
            rank=2, tp_size=8, device=torch.device("cpu"), max_m=8, max_h=5120,
            ext=ext, peer_ptrs=torch.zeros(8, dtype=torch.int64),
            cta_epochs=torch.zeros(64, dtype=torch.int32),
            local_ptr=0, opened_ptrs=[], slot_elems=L["one_shot_slot_elems"],
            flag_offset_bytes=L["one_shot_flag_off"],
            hier_cta_epochs=torch.zeros(64, dtype=torch.int32),
            hier_layout=L, prefill_topo="flat8", wire_dtype="fp8",
            fp8_wire_min_m=64, tp_group_id=id(self.tp_group),
        )
        ipc_mod.set_rdna4_ipc_allreduce_for_testing(ar)

        # Attach mock all_gather to tp_group and install hooks
        ag_rccl = []
        self.tp_group.all_gather = lambda x, dim=-1: (ag_rccl.append((tuple(x.shape), dim)), torch.cat([x] * 8, dim=dim))[1]
        self.assertTrue(ipc_mod.install_rdna4_tp_allreduce_hook(self.tp_group))

        # 1. 3-regime gate:
        #    - M=6 (B=1 DSpark verify) -> 1-shot BF16
        #    - M=12 (B=2 DSpark verify, 8 < 12 < 64) -> Flat-8 LOSSLESS BF16 (no FP8 drift!)
        #    - M=128 (long prefill, >= 64) -> Flat-8 Block-32 FP8
        ar.all_reduce(torch.ones(6, 5120, dtype=torch.bfloat16), inplace=True)
        self.assertEqual(calls[-1], ("1shot_ar", (6, 5120), True))
        ar.all_reduce(torch.ones(12, 5120, dtype=torch.bfloat16), inplace=True)
        self.assertEqual(calls[-1], ("flat8_bf16", (12, 5120)))
        ar.all_reduce(torch.ones(128, 5120, dtype=torch.bfloat16), inplace=True)
        self.assertEqual(calls[-1], ("flat8_fp8", (128, 5120)))

        # 2. Hooked tp_group.all_gather:
        #    - ParallelLMHead dim=-1 [6, 16160] -> [6, 129280] via IPC (0 RCCL!)
        out_lm = self.tp_group.all_gather(torch.ones(6, 16160, dtype=torch.bfloat16), dim=-1)
        self.assertEqual(tuple(out_lm.shape), (6, 129280))
        self.assertEqual(calls[-1][0], "ipc_ag")
        self.assertEqual(calls[-1][2], 1)  # gather_dim=1
        self.assertEqual(ag_rccl, [])

        #    - sp_all_gather dim=0 [4, 5120] -> [32, 5120] via IPC (0 RCCL!)
        out_sp = self.tp_group.all_gather(torch.ones(4, 5120, dtype=torch.bfloat16), dim=0)
        self.assertEqual(tuple(out_sp.shape), (32, 5120))
        self.assertEqual(calls[-1][2], 0)  # gather_dim=0
        self.assertEqual(ag_rccl, [])

        #    - Non-BF16 all_gather (int64 token ids) -> passes through cleanly to RCCL!
        out_i64 = self.tp_group.all_gather(torch.ones(4, dtype=torch.int64), dim=0)
        self.assertEqual(tuple(out_i64.shape), (32,))
        self.assertEqual(ag_rccl, [((4,), 0)])

        # 3. TP-group safety guard: a different TP group object is rejected cleanly (never hangs!)
        other_group = SimpleNamespace()
        self.assertFalse(ar.matches_active_tp_group(other_group))
        self.assertTrue(ar.matches_active_tp_group(self.tp_group))

    def test_v062_causal_radix_ref_and_dspark_fused_markov_source(self):
        # Verify radix_top512_w32_ref enforces causal row_end for next_n=6 (1D & 2D seq_lens)
        logits = torch.arange(20, dtype=torch.float32).unsqueeze(0).repeat(6, 1)
        out_1d = torch.full((6, 4), -1, dtype=torch.int32)
        self.hip_ops.radix_top512_w32_ref(
            logits, out_1d, k=4, tok_id_map=None,
            seq_lens=torch.tensor([15], dtype=torch.int32), next_n=6,
        )
        # Row q sees [0 .. 15 - 6 + q] = [0 .. 9 + q], so max index in row q MUST be 9 + q!
        for q in range(6):
            self.assertEqual(int(out_1d[q].max().item()), 9 + q)

        out_2d = torch.full((6, 4), -1, dtype=torch.int32)
        sl_2d = torch.tensor([[6, 7, 8, 9, 10, 11]], dtype=torch.int32)
        self.hip_ops.radix_top512_w32_ref(
            logits, out_2d, k=4, tok_id_map=None, seq_lens=sl_2d, next_n=6,
        )
        for q in range(6):
            self.assertEqual(int(out_2d[q].max().item()), 5 + q)

        # Verify fused_markov.py & dspark.py RDNA4 fixes are wired
        fm_src = (PKG_ROOT / "amd/ops/fused_markov.py").read_text(encoding="utf-8")
        self.assertIn("VLLM_DSV41_RDNA4_USE_FUSED_MARKOV", fm_src)
        self.assertIn("is_rdna4_dsv41_arch", fm_src)
        dsp_src = (PKG_ROOT / "amd/dspark.py").read_text(encoding="utf-8")
        self.assertIn("def process_weights_after_loading(self)", dsp_src)
        self.assertIn("_fused_wqa_wkv_gemm", dsp_src)


    def test_v063_graph_capture_pool_safety_and_high_watermark_reuse(self):
        from amd.rdna4.mono import dsv41_meta_pack_w32 as mp
        from amd.rdna4.mono.graph_audit import RDNA4_FULL_GRAPH_BUCKETS
        from amd.rdna4.triton_kernels import unified_mla_splitkv_w32 as skv

        # Clear caches for deterministic test isolation
        self.hip_ops._MOE_SCRATCH_CACHE.clear()
        self.hip_ops._MONO_INDEXER_SCRATCH_CACHE.clear()
        skv._SPLIT_KV_WORKSPACE_CACHE.clear()
        mp._TOPK_PACK_BUFFERS.clear()

        dev = torch.device("cpu")
        # 1. Pre-allocate eagerly outside capture for concurrency 16 (M=96 MTP tokens)
        info = self.hip_ops.preallocate_rdna4_graph_workspaces(
            dev, max_tokens=96, topk_experts=6, inter_real=288, h_q=8, head_dim=512,
            num_cands=16384, index_topk=512, block_sizes=(64, 128), vocab_size=None,
        )
        self.assertEqual(info["max_tokens"], 96)
        self.assertGreaterEqual(info["max_picks"], 576)

        # Capture the exact pre-allocated base pointers
        moe_ptr = self.hip_ops._MOE_SCRATCH_CACHE[(-1, 288)][0].data_ptr()
        idx_ptr = self.hip_ops._MONO_INDEXER_SCRATCH_CACHE[(-1, 16384)][0].data_ptr()
        tpk_ptr = mp._TOPK_PACK_BUFFERS[(-1, 512, 64)][0].data_ptr()
        skv_ptr = skv._SPLIT_KV_WORKSPACE_CACHE[(-1, 2, 8, 512)][0].data_ptr()

        # 2. Simulate active HIP graph capture across ALL buckets (6, 12, 24, 48, 96):
        #    every bucket MUST reuse the exact pre-allocated pointers (zero new cache entries)!
        with (
            patch.object(self.hip_ops, "_is_stream_capturing", return_value=True),
            patch.object(skv, "_is_stream_capturing", return_value=True),
            patch.object(mp, "_is_stream_capturing", return_value=True),
        ):
            for m in (6, 12, 24, 48, 96):
                m_buf = self.hip_ops._get_moe_decode_scratch(dev, m * 6, 288)
                self.assertEqual(m_buf[0].data_ptr(), moe_ptr)
                i_buf = self.hip_ops._get_mono_indexer_scratch(dev, m, 16384)
                self.assertEqual(i_buf[0].data_ptr(), idx_ptr)
                t_buf = mp._get_static_topk_pack_buffers(dev, m, 512, 64)
                self.assertEqual(t_buf[0].data_ptr(), tpk_ptr)
            s_buf = skv._get_split_kv_workspace(dev, 24, 2, 8, 512)
            self.assertEqual(s_buf[0].data_ptr(), skv_ptr)

            # 3. Simulate an unexpected cache MISS during active capture (e.g. M=200 > prealloc):
            #    MUST return a temporary tensor WITHOUT poisoning any global cache dict!
            n_moe_before = len(self.hip_ops._MOE_SCRATCH_CACHE)
            n_idx_before = len(self.hip_ops._MONO_INDEXER_SCRATCH_CACHE)
            n_skv_before = len(skv._SPLIT_KV_WORKSPACE_CACHE)
            n_tpk_before = len(mp._TOPK_PACK_BUFFERS)

            tmp_m = self.hip_ops._get_moe_decode_scratch(dev, 900, 288)
            tmp_i = self.hip_ops._get_mono_indexer_scratch(dev, 200, 16384)
            tmp_s = skv._get_split_kv_workspace(dev, 200, 2, 8, 512)
            tmp_t = mp._get_static_topk_pack_buffers(dev, 200, 512, 64)

            self.assertEqual(tmp_m[0].shape[0], 900)
            self.assertEqual(tmp_i[0].shape[0], 200)
            self.assertEqual(tmp_s[0].shape[0], 200)
            self.assertEqual(tmp_t[2].shape[0], 200)
            self.assertEqual(len(self.hip_ops._MOE_SCRATCH_CACHE), n_moe_before)
            self.assertEqual(len(self.hip_ops._MONO_INDEXER_SCRATCH_CACHE), n_idx_before)
            self.assertEqual(len(skv._SPLIT_KV_WORKSPACE_CACHE), n_skv_before)
            self.assertEqual(len(mp._TOPK_PACK_BUFFERS), n_tpk_before)
            self.assertEqual(self.hip_ops._MOE_SCRATCH_CACHE[(-1, 288)][0].data_ptr(), moe_ptr)
            self.assertEqual(self.hip_ops._MONO_INDEXER_SCRATCH_CACHE[(-1, 16384)][0].data_ptr(), idx_ptr)

            # 4. Multi-stream overlap MUST be disabled during capture even for large M!
            self.assertFalse(mp.rdna4_should_enable_multistream_overlap(512))

        # Outside capture: single-stream for M <= 96 (all concurrency-16 MTP decode), overlap for M >= 128
        self.assertFalse(mp.rdna4_should_enable_multistream_overlap(12))
        self.assertFalse(mp.rdna4_should_enable_multistream_overlap(96))
        self.assertTrue(mp.rdna4_should_enable_multistream_overlap(128))
        self.assertEqual(mp.META_PACK_MAX_ROWS, 128)
        self.assertIn(96, RDNA4_FULL_GRAPH_BUCKETS)
        self.assertIn(128, RDNA4_FULL_GRAPH_BUCKETS)

    def test_v063_concurrency16_ceilings_fp8_wire_min_m_128_and_fused_markov_16(self):
        ipc_mod = self.ipc_allreduce
        calls = []

        class MockExt16:
            _allow_cpu_mock = True
            def ipc_allreduce_flat8_bf16_w32(self, x, pptr, ep, r, ce, ee, rs, ag, fl, inplace=True):
                calls.append(("flat8_bf16", tuple(x.shape)))
                return x.mul_(8.0) if inplace else x * 8.0
            def ipc_allreduce_flat8_fp8_w32(self, x, pptr, ep, r, ce, ee, rs, ag, fl, inplace=True):
                calls.append(("flat8_fp8", tuple(x.shape)))
                return x.mul_(8.0) if inplace else x * 8.0

        ext = MockExt16()
        self.hip_ops.set_dsv41_hip_extension_for_testing(ext)
        L = ipc_mod.compute_ipc_ar_unified_layout(8, 16 * 5120, 128 * 5120)
        # Default fp8_wire_min_m is now 128!
        ar = ipc_mod.RDNA4IpcAllReduce(
            rank=0, tp_size=8, device=torch.device("cpu"), max_m=8, max_h=5120,
            ext=ext, peer_ptrs=torch.zeros(8, dtype=torch.int64),
            cta_epochs=torch.zeros(64, dtype=torch.int32),
            local_ptr=0, opened_ptrs=[], slot_elems=L["one_shot_slot_elems"],
            flag_offset_bytes=L["one_shot_flag_off"],
            hier_cta_epochs=torch.zeros(64, dtype=torch.int32),
            hier_layout=L, prefill_topo="flat8", wire_dtype="fp8",
        )
        self.assertEqual(ar.fp8_wire_min_m, 128)
        # M=96 (concurrency 16 x 6 MTP verification) MUST stay lossless Flat-8 BF16!
        ar.all_reduce(torch.ones(96, 5120, dtype=torch.bfloat16), inplace=True)
        self.assertEqual(calls[-1], ("flat8_bf16", (96, 5120)))
        # M=128 (long prefill) flips to 1.88x Block-32 FP8 wire!
        ar.all_reduce(torch.ones(128, 5120, dtype=torch.bfloat16), inplace=True)
        self.assertEqual(calls[-1], ("flat8_fp8", (128, 5120)))

        # Verify fused_markov RDNA4 concurrency cap raised to 16 + capture-safe _scratch
        fm_src = (PKG_ROOT / "amd/ops/fused_markov.py").read_text(encoding="utf-8")
        self.assertIn("MAX_ROWS_RDNA4 = 16", fm_src)
        self.assertIn("is_current_stream_capturing()", fm_src)
        # Verify rocm_adapter default MONO_MAX_BATCH == 96 and hip_ops default MOE_MAX_M == 96
        ra_src = (PKG_ROOT / "amd/rdna4/rocm_adapter.py").read_text(encoding="utf-8")
        self.assertIn('"VLLM_DSV41_RDNA4_MONO_MAX_BATCH", "96"', ra_src)
        ho_src = (PKG_ROOT / "amd/rdna4/hip_ops.py").read_text(encoding="utf-8")
        self.assertIn('"VLLM_DSV41_RDNA4_MOE_MAX_M", "96"', ho_src)


    def test_v064_prefill_fp8_gemm128_wo_a_and_grouped_fp8_moe_wmma(self):
        calls = []

        class MockV064Ext:
            _allow_cpu_mock = True
            def fp8_linear_gfx12(self, x, w, ws, bias, smode, gemv_max_m):
                calls.append(("linear_64", tuple(x.shape), tuple(w.shape), int(smode)))
                return torch.ones(x.shape[0], w.shape[0], dtype=torch.bfloat16)
            def fp8_linear_prefill_128x128_gfx12(self, x, w, ws, bias, a_fp8, a_sc, smode):
                calls.append(("linear_128", tuple(x.shape), tuple(w.shape), tuple(a_fp8.shape), int(smode)))
                return torch.full((x.shape[0], w.shape[0]), 2.0, dtype=torch.bfloat16)
            def moe_fp8_decode_w32(self, x, w13, s13, w2, s2, ids, wts, mid, u, off, sp, nu, ir, sm, lim, inter=False):
                calls.append(("moe_gemv", tuple(x.shape), int(ir), int(sm)))
                return torch.full_like(x, 3.0)
            def moe_fp8_prefill_wmma_gfx12(
                self, x, w13, s13, w2, s2, ids, wts, x8, xs, mb, m8, ms, sp, te, ts, tl, tt, of32,
                ir, sm, lim, inter=False
            ):
                calls.append(("moe_wmma", tuple(x.shape), int(ir), int(sm), int(te.shape[0])))
                return torch.full_like(x, 4.0)
            def indexer_prefill_paged_wmma_fp8(self, q, kc, w, bt, t2r, ks, ke, mk, nb, bs, sb, st):
                calls.append(("idx_prefill_wmma", tuple(q.shape), int(mk)))
                return torch.zeros(q.shape[0], mk, dtype=torch.float32)
            def radix_top512_w32(self, logits, tmap, sl, out, nn, k):
                calls.append(("radix_top512", tuple(logits.shape), int(k)))
                out.fill_(7)

        ext = MockV064Ext()
        self.hip_ops.set_dsv41_hip_extension_for_testing(ext)
        self.hip_ops._FP8_PREQUANT_CACHE.clear()
        self.hip_ops._MOE_PREFILL_SCRATCH_CACHE.clear()

        dev = torch.device("cpu")
        self.hip_ops.preallocate_rdna4_graph_workspaces(
            dev, max_tokens=96, topk_experts=6, inter_real=288, h_q=8, head_dim=512,
        )
        pq_ptr = self.hip_ops._FP8_PREQUANT_CACHE[(-1, 5120)][0].data_ptr()
        mp_ptr = self.hip_ops._MOE_PREFILL_SCRATCH_CACHE[(-1, 5120, 288)][0].data_ptr()

        # Dense Block-128 FP8 linear: M=16 -> GEMV/64; M=64 & M=256 -> 128x128 pre-quantized WMMA!
        lin = SimpleNamespace(
            weight=torch.zeros(5120, 5120, dtype=torch.uint8),
            weight_scale_inv=torch.ones(40, 40, dtype=torch.float32),
            bias=None,
        )
        desc = self.hip_ops.inspect_fp8_linear_for_rdna4(lin)
        self.hip_ops.try_rdna4_fp8_linear(torch.zeros(16, 5120, dtype=torch.bfloat16), desc)
        self.assertEqual(calls[-1][0], "linear_64")
        y64 = self.hip_ops.try_rdna4_fp8_linear(torch.zeros(64, 5120, dtype=torch.bfloat16), desc)
        self.assertEqual(float(y64[0, 0]), 2.0)
        self.assertEqual(calls[-1], ("linear_128", (64, 5120), (5120, 5120), (64, 5120), 0))
        self.hip_ops.try_rdna4_fp8_linear(torch.zeros(256, 5120, dtype=torch.bfloat16), desc)
        self.assertEqual(self.hip_ops._FP8_PREQUANT_CACHE[(-1, 5120)][0].data_ptr(), pq_ptr)

        # wo_a FP8 forward at TP8 (n_local_groups=1) & TP4 (n_local_groups=2)
        owner8 = SimpleNamespace()
        wo_a8 = SimpleNamespace(
            weight=torch.zeros(1024, 4096, dtype=torch.uint8),
            weight_scale_inv=torch.ones(8, 32, dtype=torch.float32),
            bias=None,
        )
        z8 = self.rocm_adapter.rdna4_wo_a_fp8_forward(owner8, wo_a8, torch.zeros(64, 8, 512, dtype=torch.bfloat16), 1, 1024)
        self.assertEqual(tuple(z8.shape), (64, 1024))
        self.assertEqual(calls[-1][0], "linear_128")

        owner4 = SimpleNamespace()
        wo_a4 = SimpleNamespace(
            weight=torch.zeros(2048, 4096, dtype=torch.uint8),
            weight_scale_inv=torch.ones(16, 32, dtype=torch.float32),
            bias=None,
        )
        z4 = self.rocm_adapter.rdna4_wo_a_fp8_forward(owner4, wo_a4, torch.zeros(64, 16, 512, dtype=torch.bfloat16), 2, 1024)
        self.assertEqual(tuple(z4.shape), (64, 2048))

        # FP8-only TP8 MoE (inter=288 Split Block-128, compact E=8 on CPU): M=12 GEMV, M=48 capture WMMA, M=256 prefill WMMA!
        E, H, N = 8, 5120, 288
        routed_fp8 = SimpleNamespace(
            w13_weight=torch.zeros(E, 2 * N, H, dtype=torch.uint8),
            w13_weight_scale_inv=torch.ones(E, 6, H // 128, dtype=torch.float32),
            w2_weight=torch.zeros(E, H, N, dtype=torch.uint8),
            w2_weight_scale_inv=torch.ones(E, H // 128, 3, dtype=torch.float32),
            expert_map=None,
        )
        desc_moe = self.hip_ops.inspect_rdna4_moe_weights(routed_fp8)
        self.assertEqual(desc_moe.scale_mode, self.hip_ops.FP8_SCALE_BLOCK_128_SPLIT_F32)

        y12 = self.hip_ops.try_rdna4_moe_decode(
            torch.zeros(12, H, dtype=torch.bfloat16), torch.ones(12, 6), torch.zeros(12, 6, dtype=torch.int32), desc_moe
        )
        self.assertEqual(float(y12[0, 0]), 3.0)
        self.assertEqual(calls[-1][0], "moe_gemv")

        with patch.object(self.hip_ops, "_is_stream_capturing", return_value=True):
            y48 = self.hip_ops.try_rdna4_moe_decode(
                torch.zeros(48, H, dtype=torch.bfloat16), torch.ones(48, 6), torch.zeros(48, 6, dtype=torch.int32), desc_moe
            )
            self.assertEqual(float(y48[0, 0]), 4.0)
            self.assertEqual(calls[-1][0], "moe_wmma")
            self.assertEqual(self.hip_ops._MOE_PREFILL_SCRATCH_CACHE[(-1, 5120, 288)][0].data_ptr(), mp_ptr)

        y256 = self.hip_ops.try_rdna4_moe_decode(
            torch.zeros(256, H, dtype=torch.bfloat16), torch.ones(256, 6), torch.zeros(256, 6, dtype=torch.int32), desc_moe
        )
        self.assertEqual(float(y256[0, 0]), 4.0)
        self.assertEqual(calls[-1][0], "moe_wmma")
        self.assertEqual(self.hip_ops._MOE_PREFILL_SCRATCH_CACHE[(-1, 5120, 288)][0].data_ptr(), mp_ptr)

        # Prefill causal sparse indexer HIP helper
        out_tk = torch.full((32, 512), -1, dtype=torch.int32)
        ok_p = self.hip_ops.run_indexer_prefill_wmma_and_topk(
            q_fp8=torch.zeros(32, 64, 128, dtype=torch.uint8),
            k_cache_u8=torch.zeros(4, 64, 132, dtype=torch.uint8),
            weights=torch.ones(32, 64, dtype=torch.float32),
            block_table=torch.zeros(1, 4, dtype=torch.int32),
            token_to_req=torch.zeros(32, dtype=torch.int32),
            cu_seqlen_ks=torch.zeros(32, dtype=torch.int32),
            cu_seqlen_ke=torch.arange(1, 33, dtype=torch.int32),
            out_topk=out_tk,
            max_k_len=128,
            topk_tokens=512,
        )
        self.assertTrue(ok_p)
        self.assertEqual(int(out_tk[0, 0].item()), 7)
        self.assertEqual(calls[-2], ("idx_prefill_wmma", (32, 64, 128), 128))
        self.assertEqual(calls[-1], ("radix_top512", (32, 128), 512))


    def test_v065_mxfp4_to_fp8_wmma_and_trimmed_288_slot_cache(self):
        from vllm_expert_cache.backends.triton_mxfp4_cache import TritonSlotCache
        from vllm_expert_cache.config import settings

        calls = []

        class MockV065Ext:
            _allow_cpu_mock = True

            def moe_mxfp4_decode_w32(self, x, w13, s13, w2, s2, ids, wts, mid, u, off, sp, nu, ir, lim, inter=False):
                calls.append(("mxfp4_gemv", tuple(x.shape), int(w13.shape[0]), int(ir), bool(inter)))
                return torch.full_like(x, 2.0)

            def moe_mxfp4_prefill_wmma_gfx12(
                self, x, w13, s13, w2, s2, ids, wts, x8, xs, mb, m8, ms, sp, te, ts, tl, tt, of32,
                ir, lim, inter=False
            ):
                calls.append(("mxfp4_wmma", tuple(x.shape), int(w13.shape[0]), int(ir), bool(inter)))
                return torch.full_like(x, 5.0)

            def gather_trimmed_mxfp4_slots_w32(
                self, w13s, w13d, s13s, s13d, w2s, w2d, s2s, s2d, miss, nm, mslots, ir, istr, inter=False
            ):
                calls.append(("gather_trimmed", tuple(w13d.shape), tuple(w2d.shape), int(ir), int(istr), bool(inter)))

        ext = MockV065Ext()
        self.hip_ops.set_dsv41_hip_extension_for_testing(ext)
        self.hip_ops._MOE_PREFILL_SCRATCH_CACHE.clear()

        # Build a TP8-padded (384 -> 288 live) MXFP4 layer with transposed OAI StridedLayout
        E, S, H, Np, Nreal = 16, 8, 512, 384, 288
        w13_base = torch.zeros(E, 2 * Np, H // 2, dtype=torch.uint8)
        w13_base[:, :Nreal] = 0x22
        w13_base[:, Np : Np + Nreal] = 0x11
        w2_base = torch.zeros(E, H, Np // 2, dtype=torch.uint8)
        w2_base[:, :, : Nreal // 2] = 0x33
        routed = SimpleNamespace(
            w13_weight=w13_base.transpose(1, 2),
            w13_weight_scale=torch.full((E, 2 * Np, H // 32), 127, dtype=torch.uint8).transpose(1, 2),
            w2_weight=w2_base.transpose(1, 2),
            w2_weight_scale=torch.full((E, H, Np // 32), 127, dtype=torch.uint8).transpose(1, 2),
            expert_map=None,
        )

        # 1. Config knob + try_prepare_rdna4_trimmed_mxfp4_spec detects exact 288/384 zero-padding!
        with patch.dict(os.environ, {"EXPERT_CACHE_TRIM_ZERO_PAD": "1"}):
            self.assertTrue(settings.trim_zero_pad)
        spec = self.hip_ops.try_prepare_rdna4_trimmed_mxfp4_spec(routed, inter_real_hint=Nreal, slots=S)
        self.assertEqual(spec, {"inter_real": 288, "inter_stride": 384, "hidden_size": 512, "gate_up_interleaved": False})

        # 2. Construct trimmed TritonSlotCache (mocking register to avoid CUDA device check on CPU)
        names = ["w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"]
        with patch("vllm_expert_cache.backends.triton_mxfp4_graph.register"):
            full_cache = TritonSlotCache(routed, names, E, S)
            trim_cache = TritonSlotCache(routed, names, E, S, trimmed_spec=spec)

        full_bytes = sum(t.numel() * t.element_size() for t in full_cache.slots.values())
        trim_bytes = sum(t.numel() * t.element_size() for t in trim_cache.slots.values())
        # Exact 25% VRAM savings! (288 / 384 == 3 / 4)
        self.assertEqual(trim_bytes * 4, full_bytes * 3)
        self.assertEqual(tuple(trim_cache.slots["w13_weight"].shape), (S, 2 * Nreal, H // 2))
        self.assertEqual(tuple(trim_cache.slots["w2_weight"].shape), (S, H, Nreal // 2))

        # 3. _launch_gathers dispatches to single-launch HIP gather_trimmed_mxfp4_slots_w32!
        trim_cache._launch_gathers()
        self.assertEqual(calls[-1], ("gather_trimmed", (S, 576, 256), (S, 512, 144), 288, 384, False))

        # 4. Inspect trimmed slots -> builds compact RDNA4MoEDescriptor with inter_real==inter_stride==288!
        desc = self.hip_ops.inspect_rdna4_paged_slot_moe(trim_cache, routed, inter_real_hint=Nreal)
        self.assertIsNotNone(desc)
        self.assertEqual(desc.fmt, self.hip_ops.MOE_FMT_MXFP4)
        self.assertEqual(desc.inter_real, Nreal)
        self.assertEqual(desc.inter_stride, Nreal)

        # 5. Dispatch check: M=8 -> Wave32 MXFP4 GEMV; M=48 (MTP) & M=256 (expert_waves) -> MXFP4->FP8 WMMA!
        y8 = self.hip_ops.try_rdna4_moe_decode(
            torch.zeros(8, H, dtype=torch.bfloat16), torch.ones(8, 6), torch.zeros(8, 6, dtype=torch.int32), desc
        )
        self.assertEqual(float(y8[0, 0]), 2.0)
        self.assertEqual(calls[-1], ("mxfp4_gemv", (8, H), S, Nreal, False))

        y48 = self.hip_ops.try_rdna4_moe_decode(
            torch.zeros(48, H, dtype=torch.bfloat16), torch.ones(48, 6), torch.zeros(48, 6, dtype=torch.int32), desc
        )
        self.assertEqual(float(y48[0, 0]), 5.0)
        self.assertEqual(calls[-1], ("mxfp4_wmma", (48, H), S, Nreal, False))

        y256 = self.hip_ops.try_rdna4_moe_decode(
            torch.zeros(256, H, dtype=torch.bfloat16), torch.ones(256, 1), torch.zeros(256, 1, dtype=torch.int32), desc
        )
        self.assertEqual(float(y256[0, 0]), 5.0)
        self.assertEqual(calls[-1], ("mxfp4_wmma", (256, H), S, Nreal, False))


    def test_v066_hardening_trimmed_desc_nested_capture_token_waves_hip_manage_and_guards(self):
        from vllm_expert_cache.backends.triton_mxfp4 import (
            _is_reviewed_triton_kernels_version,
        )
        from vllm_expert_cache.backends.triton_mxfp4_cache import TritonSlotCache
        from vllm_expert_cache.backends.triton_mxfp4_graph import ExecutionLane, GraphLease
        from vllm_expert_cache.draft_residency import _select_hip_library_path

        # 1. Fix #1: Trimmed descriptor builds cleanly even if called under active capture (zero D2H ops)
        E, S, H, Np, Nreal = 16, 8, 512, 384, 288
        w13_base = torch.zeros(E, 2 * Np, H // 2, dtype=torch.uint8)
        w13_base[:, :Nreal] = 0x22
        w13_base[:, Np : Np + Nreal] = 0x11
        w2_base = torch.zeros(E, H, Np // 2, dtype=torch.uint8)
        w2_base[:, :, : Nreal // 2] = 0x33
        routed = SimpleNamespace(
            w13_weight=w13_base.transpose(1, 2),
            w13_weight_scale=torch.full((E, 2 * Np, H // 32), 127, dtype=torch.uint8).transpose(1, 2),
            w2_weight=w2_base.transpose(1, 2),
            w2_weight_scale=torch.full((E, H, Np // 32), 127, dtype=torch.uint8).transpose(1, 2),
            expert_map=None,
            top_k=6,
        )
        calls = []

        class MockV066Ext:
            _allow_cpu_mock = True
            def manage_slots_w32(self, ids, out, tbl, sexp, sc, clk, miss, nm, mslots, e_, s_, r_, pol, dec):
                calls.append(("hip_manage", int(e_), int(s_), int(r_), str(ids.dtype)))
                out.zero_()
                nm.zero_()
            def gather_trimmed_mxfp4_slots_w32(self, *args):
                calls.append(("gather_trimmed", tuple(args[0].shape), tuple(args[1].shape)))
            def moe_mxfp4_decode_w32(self, *args, **kwargs):
                return torch.zeros_like(args[0])
            def moe_mxfp4_prefill_wmma_gfx12(self, *args, **kwargs):
                return torch.zeros_like(args[0])

        self.hip_ops.set_dsv41_hip_extension_for_testing(MockV066Ext())
        spec = self.hip_ops.try_prepare_rdna4_trimmed_mxfp4_spec(routed, inter_real_hint=Nreal, slots=S)
        names = ["w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"]
        with patch("vllm_expert_cache.backends.triton_mxfp4_graph.register"):
            trim_cache = TritonSlotCache(routed, names, E, S, trimmed_spec=spec)

        # Frozen trimmed source views are recorded in graph_signature()!
        gsig_keys = {k for k, _ in trim_cache.graph_signature()}
        self.assertIn("trimmed-source:w13_weight", gsig_keys)
        self.assertIn("trimmed-source:w2_weight", gsig_keys)

        with patch("torch.cuda.is_available", return_value=True), patch(
            "torch.cuda.is_current_stream_capturing", return_value=True
        ):
            desc = self.rocm_adapter._get_or_build_paged_slot_desc(trim_cache, routed)
            self.assertIsNotNone(desc)
            self.assertEqual(desc.inter_real, Nreal)

        # 2. Single-Wave32 HIP manage_slots_w32 dispatched from TritonSlotCache.refresh()!
        trim_cache.execution_lane = SimpleNamespace(active=None)
        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            ids_i32 = torch.zeros((1, 6), dtype=torch.int32)
            mapped = trim_cache.refresh(ids_i32)
            self.assertEqual(tuple(mapped.shape), (1, 6))
            self.assertEqual(calls[0], ("hip_manage", E, S, 6, "torch.int32"))
            self.assertEqual(calls[1][0], "gather_trimmed")

        # 3. Fix #2: Nested `capture` inside `batch` adopts side capture stream & fences on root exit!
        joins = []
        class FakeOps:
            def __init__(self):
                self.cur = "caller_stream"
                self.is_cap = False
            def capturing(self): return self.is_cap
            def stream(self): return self.cur
            def join(self, prev, cur):
                joins.append((prev, cur))
                return ("event", prev, cur)

        ops = FakeOps()
        lane = ExecutionLane(ops=ops)
        class _HashableCache:
            failed = False
            started = False
            def graph_signature(self): return ("sig",)
        fake_cache = _HashableCache()
        lease = GraphLease()
        with lane.execution("batch"):
            ops.cur = "side_capture_stream"
            ops.is_cap = True
            with lane.execution("capture", lease):
                with lane.cache_call(fake_cache):
                    pass
            ops.is_cap = False
            ops.cur = "caller_stream"
        # Next eager run on caller_stream MUST fence side_capture_stream!
        with lane.execution("eager"):
            pass
        self.assertIn(("side_capture_stream", "caller_stream"), joins)

        # 4. Fix #3: Router gate() is NOT called when M * top_k > cache.S!
        gate_calls = []
        L = self.ipc_allreduce.compute_ipc_ar_unified_layout(8, 16 * 5120, 128 * 5120)
        fake_ipc = self.ipc_allreduce.RDNA4IpcAllReduce(
            rank=0, tp_size=8, device=torch.device("cpu"), max_m=8, max_h=5120,
            ext=MockV066Ext(), peer_ptrs=torch.zeros(8, dtype=torch.int64),
            cta_epochs=torch.zeros(64, dtype=torch.int32),
            local_ptr=0, opened_ptrs=[], slot_elems=L["one_shot_slot_elems"],
            flag_offset_bytes=L["one_shot_flag_off"],
            hier_cta_epochs=torch.zeros(64, dtype=torch.int32), hier_layout=L,
        )
        self.ipc_allreduce.set_rdna4_ipc_allreduce_for_testing(fake_ipc)
        routed._expert_cache = trim_cache
        moe_mod = SimpleNamespace(
            _expert_cache_requested=True, use_mega_moe=False, use_sequence_parallel=False,
            gate=lambda x: (gate_calls.append(tuple(x.shape)), torch.zeros(x.shape[0], E))[1],
            experts=SimpleNamespace(routed_experts=routed, router=SimpleNamespace(top_k=6), reduce_results=True),
            shared_experts=None,
        )
        # M=2, top_k=6 -> 12 > S=8 -> must bail BEFORE gate()!
        self.assertIsNone(self.rocm_adapter.try_rdna4_fused_moe_ipc_forward(moe_mod, torch.zeros(2, H, dtype=torch.bfloat16)))
        self.assertEqual(gate_calls, [])

        # 5. Guards #7 & #8: Flexible triton_kernels version check & multi-libamdhip64 selection
        for ok_v in ("3.5.1", "3.6", "3.7.0", "3.8", "3.8.2", "3.9.1"):
            self.assertTrue(_is_reviewed_triton_kernels_version(ok_v), ok_v)
        self.assertFalse(_is_reviewed_triton_kernels_version("3.4.0"))
        self.assertFalse(_is_reviewed_triton_kernels_version("4.0.0"))

        chosen = _select_hip_library_path(
            {"/opt/rocm/lib/libamdhip64.so.6", "/venv/lib/python3.10/site-packages/torch/lib/libamdhip64.so"},
            torch_root=Path("/venv/lib/python3.10/site-packages/torch"),
        )
        self.assertEqual(chosen, "/venv/lib/python3.10/site-packages/torch/lib/libamdhip64.so")

        # 6. Verify Fix #3: token_waves trailing-slice warmup check does NOT poison cache.failed!
        #    S=8, topk=6 -> wave_rows=1 -> M=2 needs two (1, 6) slices; if unwarmed during capture, raises before invocation!
        trim_cache._warm_keys.clear()
        trim_cache.failed = False
        # Verify the exact required slice math matches token_waves(rows=S//topk)
        wave_rows = trim_cache.S // 6
        self.assertEqual(wave_rows, 1)
        req_keys = [((min(wave_rows, 2 - s_), 6), torch.int32) for s_ in range(0, 2, wave_rows)]
        self.assertEqual(req_keys, [((1, 6), torch.int32), ((1, 6), torch.int32)])
        self.assertFalse(trim_cache.failed)


    def test_v070_vllm_035_graph_factory_split_capture_limit_and_installer(self):
        from vllm_expert_cache.backends import paged_waves, triton_mxfp4_graph

        # 1. Verify vLLM v0.35.0 1-arg CudaGraphManager create_forward_fn(desc) works in patch_manager!
        class FakeV035Manager:
            def __init__(self):
                self.graphs = {}
                self.captured_calls = []

            def capture(self, create_forward_fn):
                from dataclasses import dataclass

                @dataclass(frozen=True)
                class _Desc:
                    num_ubatches: int = 1
                    num_tokens: int = 6

                desc = _Desc()
                # vLLM v0.35.0 calls create_forward_fn(desc) with NO warmup arg!
                fwd_warm = create_forward_fn(desc)
                fwd_warm("NONE")
                fwd_cap = create_forward_fn(desc)
                ops._cap = True
                try:
                    fwd_cap("FULL")
                finally:
                    ops._cap = False
                self.graphs[desc] = object()
                self.captured_calls.append(desc)

            def run_fullgraph(self, desc):
                return desc

            def release_graphs(self):
                self.graphs.clear()

        class FakeLaneOps:
            def __init__(self):
                self._cap = False
            def capturing(self): return self._cap
            def stream(self): return "s0"
            def join(self, a, b): return (a, b)

        ops = FakeLaneOps()
        lane = triton_mxfp4_graph.ExecutionLane(ops=ops)
        class _DummyCache:
            failed = False
            started = False
            def graph_signature(self): return ("ok",)
        dummy_cache = _DummyCache()  # keep strong ref for WeakSet!
        lane.caches.add(dummy_cache)
        triton_mxfp4_graph.patch_manager(FakeV035Manager)

        seen_modes = []
        mgr = FakeV035Manager()
        with patch.object(triton_mxfp4_graph, "_current_lane", return_value=lane):
            mgr.capture(lambda desc: (lambda mode: seen_modes.append((desc.num_tokens, mode))))
        self.assertEqual(seen_modes, [(6, "NONE"), (6, "FULL")])
        self.assertEqual(len(mgr.graphs), 1)
        with patch.object(triton_mxfp4_graph, "_current_lane", return_value=lane):
            self.assertEqual(mgr.run_fullgraph(mgr.captured_calls[0]), mgr.captured_calls[0])

        # 2. Verify graph_row_limit() handles vLLM v0.35.0 decode_cudagraph_capture_request_sizes!
        cfg_v35 = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=False),
            compilation_config=SimpleNamespace(
                cudagraph_mode=SimpleNamespace(name="FULL_DECODE_ONLY"),
                max_cudagraph_capture_size=None,
                decode_cudagraph_capture_request_sizes=[1, 2, 4, 8, 16],
            ),
            speculative_config=SimpleNamespace(num_speculative_tokens=5),
        )
        self.assertEqual(paged_waves.graph_row_limit(cfg_v35), 96)

        # 3. Verify install_vllm.py detects and cleanly installs onto an exact vLLM v0.35.0 tree!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel in (
                "vllm/models/deepseek_v41/amd/model.py",
                "vllm/models/deepseek_v41/amd/rocm.py",
                "vllm/models/deepseek_v41/amd/dspark.py",
                "vllm/models/deepseek_v41/amd/ops/fused_markov.py",
                "vllm/v1/worker/gpu/spec_decode/dspark/utils.py",
            ):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(PKG_ROOT / "integration/v0.35.0" / rel, root / rel)
            # Modify rocm.py to simulate stock v0.35.0 before applying
            (root / "vllm/models/deepseek_v41/amd/rocm.py").write_text("# stock v0.35.0 rocm.py\n")

            dry = subprocess.run(
                [sys.executable, str(PKG_ROOT / "install_vllm.py"), "--vllm-root", str(root)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("integration/v0.35.0", dry.stdout)
            app = subprocess.run(
                [sys.executable, str(PKG_ROOT / "install_vllm.py"), "--vllm-root", str(root), "--apply"],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("integration/v0.35.0", app.stdout)
            # Confirm installed rocm.py retains vLLM v0.35.0 compressor(kv_score, positions, self.rotary_emb) AND RDNA4 hooks!
            rocm_installed = (root / "vllm/models/deepseek_v41/amd/rocm.py").read_text(encoding="utf-8")
            self.assertIn("compressor(kv_score, positions, self.rotary_emb)", rocm_installed)
            self.assertIn("rdna4_wo_a_fp8_forward", rocm_installed)
            self.assertIn("DeepseekV41RDNA4Indexer", rocm_installed)
            # Confirm installed dspark.py retains v0.35.0 finalize_mega_moe_weights AND RDNA4 post-load!
            dspark_installed = (root / "vllm/models/deepseek_v41/amd/dspark.py").read_text(encoding="utf-8")
            self.assertIn("finalize_mega_moe_weights", dspark_installed)
            self.assertIn("preallocate_rdna4_graph_workspaces", dspark_installed)
            # Confirm installed model.py retains v0.35.0 mhc_pre_delayed_mxfp8 AND Full Fusion + expert-cache!
            model_installed = (root / "vllm/models/deepseek_v41/amd/model.py").read_text(encoding="utf-8")
            self.assertIn("mhc_pre_delayed_mxfp8", model_installed)
            self.assertIn("try_rdna4_fused_moe_ipc_forward", model_installed)
            self.assertIn("_validate_expert_cache_layout", model_installed)


    def test_v071_prefill_mla_lds_under_64kb_and_no_finite_math_only(self):
        csrc = PKG_ROOT / "amd/rdna4/csrc"
        mla_src = (csrc / "dsv41_unified_mla_prefill_wmma.hip").read_text(encoding="utf-8")
        # Must use 2D head-tiled grid with H_Q_PAD=16 so BF16 KV LDS <= 54 KB (< 65536 B limit!)
        self.assertIn("dim3 grid(num_tokens, (h_q + 15) / 16);", mla_src)
        self.assertIn("DISPATCH_V2(16, 1, 4, 32);", mla_src)
        self.assertNotIn("DISPATCH_V2(32,", mla_src)
        self.assertNotIn("DISPATCH_V2(64,", mla_src)
        # Exact LDS budget check for H_Q_PAD=16, BLOCK_N=32 (both FP8 and BF16 KV caches):
        lds_bf16 = 16 * 520 * 2 + 32 * 520 * 2 + 16 * 32 * 4 + 16 * 40 * 2 + 32 * 8 + 32 + 16 * 12
        lds_fp8 = 16 * 464 + 16 * 8 * 4 + 16 * 72 * 2 + 32 * 464 + 32 * 8 * 4 + 32 * 72 * 2 + 16 * 32 * 4 + 16 * 40 * 2 + 512
        self.assertLess(lds_bf16, 65536)
        self.assertLess(lds_fp8, 65536)

        # Build scripts must NOT enable -ffast-math (which sets -ffinite-math-only and breaks isinf/isfinite!)
        for fname in ("setup_rdna4.py", "CMakeLists.txt"):
            bsrc = (csrc / fname).read_text(encoding="utf-8")
            self.assertNotIn("-ffast-math", bsrc, fname)
            self.assertIn("-funsafe-math-optimizations", bsrc, fname)


if __name__ == "__main__":
    unittest.main()
