# Changelog

## `0.7.1+gfx1201.rdna4.fused`

### Build Fix: `gfx1201` 64 KB LDS Limit & IEEE Infinity/NaN Soundness
* **Fix `ld.lld` LDS overflow in `dsv41_unified_mla_prefill_wmma.hip`:** Tiled head groups of 16 across `grid.y = (h_q + 15) / 16` with universal `H_Q_PAD = 16, WAVES_M = 1, WAVES_D = 4, BLOCK_N = 32` across all TP sizes (`TP1/2/4/8`). Reduces worst-case BF16-KV LDS from `73,968 B` (`H=32`) / `91,360 B` (`H=64`) down to **`~53.7 KB`** (`~34.5 KB` for `fp8_ds_mla`), well under `gfx1201`'s `65,536 B` hardware limit, while cutting template instantiations 3x (`24 -> 8`) for faster compilation.
* **Fix `-ffast-math` / `-Wnan-infinity-disabled` compiler flags (`setup_rdna4.py`, `CMakeLists.txt`):** Replaced `-ffast-math` (which implies `-ffinite-math-only` and makes `-INFINITY`, `isinf()`, and `isfinite()` undefined behavior in attention softmax and Radix Top-512) with `-funsafe-math-optimizations -fno-math-errno -fno-trapping-math -ffp-contract=fast`, eliminating all 132 `-Wnan-infinity-disabled` warnings and ensuring exact `isinf()`/`isfinite()` evaluation.

---

## `0.7.0+gfx1201.rdna4.fused`

### Full vLLM `v0.35.0` Rebase & MRV2 CUDA Graph Compatibility
* **Rebased `integration/v0.35.0/` (and top-level `amd/`) onto stock vLLM `v0.35.0`:** Preserves every upstream `v0.35.0` DeepSeek-V4.1 & DSpark improvement—including `mhc_seam` / `mhc_pre_delayed_mxfp8`, `supports_eplb`, `kv_connector_may_load_foreign_kv`, fused `compressor(kv_score, positions, self.rotary_emb)`, `_pack_topk_ragged_from_lens`, `supports_pcp`, `_plain_fp8_kv`, and `dspark.py` `finalize_mega_moe_weights` + `link_layers`—while cleanly re-layering all `v0.6.6` RDNA4 HIP kernels, Full Fusion MXFP4->FP8 WMMA, 288-col trimmed slots, and `vllm_expert_cache` hooks. Guards `_indexer_shardq_enabled()` off on RDNA4 so `DeepseekV41RDNA4Indexer` always receives full query rows.
* **vLLM `v0.35.0` `CudaGraphManager.capture()` Compatibility (`triton_mxfp4_graph.py`):** Fixed `patch_manager` `factory(desc, *fargs, **fkwargs)` so `v0.35.0`'s 1-argument `create_forward_fn(desc)` (warmup argument removed in `v0.35.0`) and `v0.34.0`'s 2-argument `create_forward_fn(desc, warmup=warmup)` both execute without `TypeError`.
* **Split Decode/Prefill Capture-Size Awareness (`paged_waves.py`):** Updated `graph_row_limit()` to inspect `decode_cudagraph_capture_max_tokens(compilation_config)` and `decode_cudagraph_capture_request_sizes * (1 + num_speculative_tokens)` in addition to `max_cudagraph_capture_size`.
* **Revision-Aware `install_vllm.py`:** Added `integration/v0.35.0` SHA-256 base digests (keeping `integration/` for `9a6032d` and `integration/v0.34.0/` intact) and updated `EXTRA_AMD_FILES` (`rocm.py`, `dspark.py`, `ops/fused_markov.py`) to deploy from the matched revision tree automatically.

---

## `0.6.6+gfx1201.rdna4.fused`

### Production Hardening for `vllm_expert_cache` + `S = 256` Trimmed MXFP4 Slots
* **Fix 1 — Trimmed-Slot Capture Safety (`triton_mxfp4.py`, `rocm_adapter.py`):** Eagerly builds and attaches `cache._rdna4_slot_moe_desc` inside `triton_mxfp4.arm()` outside capture, and bypasses capture-time deferral in `_get_or_build_paged_slot_desc()` when `cache.trimmed_inter_real` is set (zero D2H ops), eliminating capture-time fallback into `slots_bound()` that previously latched `cache.failed = True`.
* **Fix 2 — Nested Side-Stream Capture Under `CudaGraphManager.capture` (`triton_mxfp4_graph.py`):** Updated `ExecutionLane.execution()` so nested `mode="capture"` inside `parent.mode="batch"` adopts `torch.cuda.graph()`'s internal side capture stream and propagates it to the root scope for clean exit fencing.
* **Fix 3 — Non-Poisoning `token_waves` Warmup Check & Zero Duplicate Routing (`triton_mxfp4.py`, `rocm_adapter.py`):** Pre-validates every `token_waves` slice shape (including trailing remainder slices) against `cache._warm_keys` before entering `cache.invocation()`, and checks `M * top_k <= cache.S` before invoking `gate()` / `router.select_experts()` in `try_rdna4_fused_moe_ipc_forward()`.
* **Fix 4 — Single 128-Bit Vector Nontemporal UVA Load & Frozen Trimmed Source Views (`dsv41_moe_prefill_fp8_wmma_gfx12.hip`, `triton_mxfp4_cache.py`):** Upgraded `dsv41_copy_row_nt()` from 4×32-bit scalar loads to a single 128-bit vector `__builtin_nontemporal_load` (`global_load_b128 NT`), and froze normalized trimmed source views in `_prepare_sources()` + `graph_signature()`.
* **Single-Wave32 Zero-Barrier HIP Slot Manager (`manage_slots_w32`, `dsv41_moe_prefill_fp8_wmma_gfx12.hip`, `triton_mxfp4_cache.py`):** Replaces 4-warp Triton `manage` (480–1,280 cross-warp LDS barriers/layer at `S = 256`) with a 1-Wave32 (32-thread, 0 cross-warp barriers, O(1) `table[e]` lookup, VGPR-resident) HIP kernel supporting `S <= 512`, both `int32`/`int64` IDs, and bit-identical LRU / decaying-LFU victim selection (`EXPERT_CACHE_USE_HIP_MANAGE=1`).
* **Operational Hardening (`generic.py`, `triton_mxfp4.py`, `draft_residency.py`):** Calls `torch.cuda.empty_cache()` right before `arm_target_layers()` to avoid fragmentation OOMs at `S = 224..256`; expands `triton_kernels` version check to `3.5.x–3.9.x` plus `EXPERT_CACHE_ALLOW_UNREVIEWED_TRITON=1`; selects the PyTorch-bundled `libamdhip64` cleanly in containers loading multiple HIP runtimes.

---

## `0.6.5+gfx1201.rdna4.fused`

### MXFP4 Routed-Expert Throughput & 32 GiB VRAM Capacity Upgrades (`8x R9700`, TP8)
* **Upgrade 1 — Grouped `gfx12` MXFP4 -> Bit-Exact OCP FP8 WMMA Prefill / MTP / Paged MoE (`dsv41_e8m0_3d_loader.cuh`, `dsv41_moe_prefill_fp8_wmma_gfx12.hip`, `dsv41_rdna4_bindings.cpp`, `hip_ops.py`):** Added bit-exact OCP FP4 E2M1 -> OCP FP8 E4M3FN lookup conversion (`fp4_e2m1_to_fp8_e4m3fn`, `0.0f` rounding error across all 16 values) and grouped `BM=16` Stage-1 + Stage-2 MXFP4 -> FP8 WMMA kernels (`moe_mxfp4_prefill_wmma_gfx12`), unlocking RDNA4's **383 TFLOPS native FP8 WMMA** (2x peak vs. OAI Triton's 191 TFLOPS BF16 WMMA) for all `M >= 17` across resident layers, concurrency-16 MTP verification (`M = 18..96`), `token_waves`, AND `expert_waves` prefill chunks (`top_k = 1`).
* **Upgrade 2 — Unpadded `288`-Column Trimmed MXFP4 Slot Slabs (`EXPERT_CACHE_TRIM_ZERO_PAD=1`, `dsv41_moe_prefill_fp8_wmma_gfx12.hip`, `triton_mxfp4_cache.py`, `triton_mxfp4.py`, `config.py`, `generic.py`):** Added persistent 64-CTA nontemporal UVA gather kernel (`gather_trimmed_mxfp4_slots_w32`) that copies ONLY live `inter_real = 288` columns from `384`-padded host UVA sources into compact contiguous `[S, 2*288, H/2]` / `[S, H, 144]` GPU VRAM slots (supporting both row-major and transposed `StridedLayout` sources, and both split and interleaved `w13`). Cuts slot VRAM and PCIe miss transfer bytes by **25.0%** (`3.13 MB` -> `2.35 MB/expert`), enabling **`EXPERT_CACHE_SLOTS=256` (`66.7%` of all 384 experts resident in `22.4 GiB/GPU`)** on 32 GiB R9700 cards.

---

## `0.6.4+gfx1201.rdna4.fused`

### Prefill & High-Concurrency Compute Acceleration (FP8-Only DeepSeek-V4.1 on `gfx1201`)
* **Priority 1A — Grouped `gfx12` FP8 WMMA Prefill & High-Concurrency MTP MoE (`dsv41_moe_prefill_fp8_wmma_gfx12.hip`, `hip_ops.py`):** Added a 0-host-sync, 100% HIP-graph-safe grouped FP8 WMMA MoE pipeline (`M >= 17`, covering BOTH concurrency-16 MTP verification `M = 18..96` AND arbitrary prefill `M = 128..8192+` with zero Triton fallback). Pre-quantizes `x` once per layer, builds `BM=16` expert CSR tiles on GPU (`E <= 512`), runs FP8 WMMA Stage-1 (32 gate + 32 up rows sharing `s_A`, TP8 `288/384` zero-pad skip, Split Block-128 + all 6 FP8 scale modes, fused SwiGLU-clamp) and Grouped FP8 WMMA Stage-2 (reads `w2[e]` once per 16-pick tile -> 16x less `w2` traffic). Capture scratch (`M <= 96`) is pre-allocated eagerly outside capture in `preallocate_rdna4_graph_workspaces()`.
* **Priority 1B — Native `gfx12` Causal Prefill Sparse Indexer (`dsv41_indexer_wmma_gfx12.hip`, `rocm_adapter.py`, `hip_ops.py`):** Added `dsv41_indexer_prefill_paged_wmma_fp8_kernel` scoring causal `[cu_seqlen_ks, cu_seqlen_ke)` key spans directly in FP8 WMMA over 3D strided `k_cache_u8` + `radix_top512_w32`, eliminating `fp8_paged_mqa_logits_torch` PyTorch fallbacks on all 8 index layers during prefill and mixed batches.
* **Priority 2 — Pre-Quantized `128x128x128` Dense FP8 WMMA GEMM + `ds_read_b64` + `wo_a` FP8 Hook (`dsv41_fp8_linear_gfx12.hip`, `dsv41_rdna4_wmma.cuh`, `rocm_adapter.py`, `rocm.py`):** Upgraded `load_wmma_a_fp8_gfx12` / `load_wmma_a_bf16_gfx12` to single `ds_read_b64` (`uint2`) / `ds_read_b128` (`uint4`) LDS loads with padded `BK_PAD = 144` strides across all FP8 WMMA kernels; added `dsv41_quant_bf16_to_fp8_128_w32_kernel` + `dsv41_fp8_gemm_wmma_128x128_gfx12_kernel` (8 accumulators/wave, single per-128 rescale); added `rdna4_wo_a_fp8_forward()` in `amd/rocm.py:_o_proj` replacing BF16 `rocm_inv_rope_einsum`.
* **Priority 3 — Single-Pass LDS + FP8-NoPE Prefill Unified MLA Attention (`dsv41_unified_mla_prefill_wmma.hip`):** Eliminated the 2x KV GDDR6 reload and 50% wave idle stall by keeping the entire 512-dim KV block resident in padded LDS, running native FP8 WMMA (~325 TFLOP/s) on all 448 NoPE `QK^T` dims + BF16 WMMA on 64 RoPE dims, boosting TP4/TP8 (`h_q <= 16`) from 2 to 4 Wave32 waves/CTA (`1M x 4D`), and unioning epilogue `out_rope` with main-loop LDS.

---

## `0.6.3+gfx1201.rdna4.fused`

### High-Concurrency (`max_concurrency = 16`, up to `M = 96` MTP Tokens) HIP Graph Safety & Ceiling Upgrades
* **Graph-Private Memory Pool Poisoning Fix (All 5 Scratch Caches):** Upgraded `_MOE_SCRATCH_CACHE`, `_MONO_INDEXER_SCRATCH_CACHE`, `_SPLIT_KV_WORKSPACE_CACHE`, `_TOPK_PACK_BUFFERS`, and `fused_markov._buffers` to high-water-mark reuse keyed without bucket size, and strictly refused to cache any allocation occurring inside `torch.cuda.is_current_stream_capturing()`. Added `preallocate_rdna4_graph_workspaces()` (~15 MiB/GPU total) called eagerly in both `DeepseekV41LLMForCausalLM.process_weights_after_loading()` and `DSparkDeepseekV4ForCausalLM.process_weights_after_loading()` so every capture bucket `1..96` reuses the exact same pre-allocated device pointers with zero lazy allocations during capture.
* **Single-Stream Capture Safety (`dsv41_meta_pack_w32.py`):** Updated `rdna4_should_enable_multistream_overlap()` to always return `False` inside HIP graph capture and raised default `VLLM_DSV41_RDNA4_MULTISTREAM_MIN_TOKENS` from `8` -> `128`, eliminating 16+ side-stream HIP event barriers/forward in captured decode graphs and preventing `ExecutionLane.cache_call` side-stream violations.
* **O(P + E) High-Concurrency MoE Grouping (`dsv41_moe_decode_w32.hip`):** Raised `DSV41_MOE_GROUP_MAX_PICKS` from `256` -> `640` (covers `96 * 6 = 576` MTP picks) and replaced single-thread O(P^2) deduplication with parallel LDS histogram + prefix-sum + CSR scatter for `E <= 512` (target `384`, draft `128`, paged `S <= 512`). Raised default `VLLM_DSV41_RDNA4_MOE_MAX_M` from `32` -> `96`.
* **Raised Decode & MTP Ceilings for Concurrency 16:**
  - `DSV41_META_PACK_MAX_ROWS`: `64` -> `128` (`dsv41_mono_decode.cuh`, `dsv41_meta_pack_w32.py`).
  - `VLLM_DSV41_RDNA4_MONO_MAX_BATCH`: `16` -> `96` (`rocm_adapter.py`, `hip_ops.py`).
  - `fused_markov.py`: `MAX_ROWS_RDNA4`: `8` -> `16` concurrent requests.
  - `VLLM_DSV41_RDNA4_FP8_WIRE_MIN_M`: `64` -> `128` (`ipc_allreduce.py`), keeping all concurrency `1..16` MTP verification steps (`M <= 96`) lossless Flat-8 BF16 while long prefills (`M >= 128`) stay on 1.88x Block-32 FP8 wire.
  - Extended `RDNA4_FULL_GRAPH_BUCKETS` up to `96, 128` and updated `install_vllm.py` with `v0.6.0-v0.6.2` upgrade digests.

---

## `0.6.2+gfx1201.rdna4.fused`

### DSpark / MTP Speculative Decoding Correctness, RCCL Elimination & Performance
* **Fix 1 — Causal `row_end` & 2D `seq_lens` for `next_n > 1` (`dsv41_indexer_wmma_gfx12.hip`, `dsv41_mono_indexer_decode_w32.hip`, `dsv41_radix_top512_w32.hip`, `dsv41_rdna4_bindings.cpp`, `hip_ops.py`):** Added `dsv41_indexer_row_end()` matching AMD's `topk512_gfx942.cu:rowEndOf` (`seq_lens_is_2d ? max(0, seq_lens[row]) : max(0, seq_lens[row/next_n] - next_n + row%next_n + 1)`), eliminating future-token causal leakage and 2D `seq_lens` mis-indexing during DSpark verification (`next_n = 1 + n_spec`). Auto-detected from `seq_lens.dim() == 2` in C++ bindings with zero Python API breakage.
* **Fix 2 — 3-Regime `VLLM_DSV41_RDNA4_FP8_WIRE_MIN_M=64` (`ipc_allreduce.py`):** Prevents lossy FP8 wire drift on `B = 2..10` DSpark verification batches (`8 < M < 64`) on single-switch `flat8` rigs by routing `M <= 8` to fused 1-shot BF16, `8 < M < 64` to **Flat-8 lossless BF16**, and `M >= 64` (long prefill) to **Flat-8 Block-32 FP8** (1.88x BW).
* **Fix 3 — Zero-VRAM Persistent 64-CTA 1-Shot Staggered IPC All-Gather (`ipc_allgather_bf16_w32`) + `tp_group.all_gather` Hook (`dsv41_ipc_allreduce_w32.hip`, `ipc_allreduce.py`):** Overlays Region B (`184,320` BF16/rank/slot at TP8 -> fits `B=1..2` `ParallelLMHead` `[10, 16160]` in ONE hop with zero extra VRAM) and intercepts both `dim=-1` (`ParallelLMHead`, target + draft logits) and `dim=0` (`sp_all_gather`) BF16 gathers. Added `matches_active_tp_group()` safety guard to prevent hangs if draft TP differs from target TP.
* **Fix 4 — Unlocked `amd/ops/fused_markov.py` on RDNA4 (`gfx1200`/`gfx1201`):** Collapses ~45 sequential DSpark Markov sampling launches + 5x `markov_bias` GEMV/RCCL calls (and `wvSplitK` regressions on `8.27 MiB` `markov_w2` shards) into 6 pure-Triton launches (`VLLM_DSV41_RDNA4_USE_FUSED_MARKOV=1`).
* **Fix 5 — Draft Graph-Capture Safety & Context-KV FP8 Acceleration (`amd/dspark.py`, `hip_ops.py`, `install_vllm.py`):** Added `DSparkDeepseekV4ForCausalLM.process_weights_after_loading()` to pre-build draft FP8 linear & resident MoE descriptors eagerly before capture, guarded `_verify_zero_padded_inter()` against active stream capture, routed `precompute_and_store_context_kv()` through `attn._fused_wqa_wkv_gemm(main_x)`, and updated `install_vllm.py` to deploy `amd/dspark.py` and `amd/ops/fused_markov.py` automatically with backups.

---

## `0.6.1+gfx1201.rdna4.fused`

### Single-Switch 8-GPU Flat-8 Pipelined IPC All-Reduce & FP8-Only DeepSeek-V4.1 Optimizations
* **2-Stage Chunk-Pipelined Flat 8-Way Staggered 2-Shot (`RS8 + AG8`) Prefill IPC (`dsv41_ipc_allreduce_w32.hip`):** Added `dsv41_ipc_allreduce_flat8_fp8_w32_kernel` (Block-32 OCP FP8 E4M3FN + BF16 ceil-scale on the wire: `34 B / 64 B` = **1.88x PCIe bandwidth reduction**, ~`0.93 N` effective BF16 traffic, bit-identical across all 8 GPUs) and `dsv41_ipc_allreduce_flat8_bf16_w32_kernel` (lossless BF16, `1.75 N`, 2 sync hops, 1 rounding). Reuses Region B in-place (`16.27 MiB/GPU`, zero extra data VRAM) and overlaps chunk `c`'s Phase-1 RS8 posted writes with chunk `c-1`'s AG8 wait & local copy.
* **Staggered 1-Shot Push Fix:** Rotated peer push order in all 4 decode 1-shot kernels (`p = (rank + (idx % tp_size)) % tp_size`) to eliminate 7:1 port-0 switch incast on single-switch 8x R9700 rigs.
* **Automatic PCIe Switch Topology Detection (`VLLM_DSV41_RDNA4_AR_TOPO=auto|flat8|hier4x2`):** Probes Linux KFD `io_links` weights on Rank 0 and broadcasts consensus across all TP ranks, automatically selecting `flat8` (with `VLLM_DSV41_RDNA4_AR_WIRE_DTYPE=fp8` default for FP8-only V4.1) on single-switch 8-GPU boxes and `hier4x2` (with exact island permutation) on two 4-GPU switch boxes.
* **TP8 FP8-Only Split Block-128 Scale Support (`DSV41_FP8_SCALE_BLOCK_128_SPLIT_F32 = 5`):** Added exact split-half Block-128×128 FP32 scale indexing for TP8 `inter = 288` (`288 % 128 != 0` -> stacked `w13` / `shared_experts.gate_up_proj` scale shape `[E, 6, K/128]` / `[6, K/128]`), unlocking native `gfx12` FP8 MoE & FP8 GEMV/WMMA on FP8-only TP8 checkpoints without falling back to Triton.

---

## `0.6.0+gfx1201.rdna4.fused`

### Full Fusion: RDNA4 Native Stack + Paged Experts (`v0.5.2`)
* **Unified `ADAPTER_API == 4` model integrations:** Rebuilt both `integration/vllm/models/deepseek_v41/amd/model.py` (vLLM `9a6032d`), `integration/v0.34.0/vllm/models/deepseek_v41/amd/model.py`, and `amd/model.py` directly on `v0.5.2`'s reviewed `model.py` (preserving intact `load_weights`, DSpark `role="draft"` residency, `FULL_DECODE_ONLY` graph-mode scheduling, and `validate_speculation`) while wiring all RDNA4 hooks cleanly on top.
* **Zero-copy Wave32 MXFP4/FP8 paged slot execution:** Added `_normalize_expert_3d_zero_copy()` (zero-copy `.transpose(1, 2)` for OAI Triton `StridedLayout` transposed views), `inspect_rdna4_paged_slot_moe()` (verifying TP8 `288/384` zero-padding once on backing sources outside capture while binding `TritonSlotCache.slots`), and `bool gate_up_interleaved` across all 4 MoE HIP kernels (`dsv41_moe_decode_w32.hip`, `dsv41_ipc_allreduce_w32.hip`, `dsv41_rdna4_bindings.cpp`).
* **Fused paged decode + 1-shot IPC epilogue:** Upgraded `try_rdna4_fused_moe_ipc_forward()` to execute paged decode layers inside `with cache.invocation():` (`binding.sync_sources()` -> `cache.refresh(topk_ids)` -> Stage-1 + persistent 64-CTA Stage-2 `routed + shared_out` + 1-shot IPC AR) with non-poisoning pre-checks preserving `ExecutionLane` and `GraphLease` invariants. Added `_try_rdna4_slot_executor()` in `vllm_expert_cache/backends/triton_mxfp4.py` for non-fused single-wave and `token_waves` calls, with instant `VLLM_DSV41_RDNA4_FUSE_PAGED_MOE=0` fallback to OAI Triton.
* **2-Level Hierarchical (4+4) Prefill IPC All-Reduce + Universal Hook:** Included the complete `amd/rdna4/` stack (Phase 2A/2B/3 Wave32 MLA & Indexer, Item 1 K-insert, Item 2 MoE, Item 3 FP8 linear, Design A 1-shot decode IPC, and Chunked Hierarchical 4+4 Push-Based 2-Shot prefill IPC with `tp_group.all_reduce` interception).
* **Unified installer & test suite:** Upgraded `install_vllm.py` with `v0.5.2` in-place upgrade digests, automatic `amd/rocm.py` + `amd/rdna4/` deployment on full vLLM trees, `--build-hip`, and `--force`. Added `tests/test_full_fusion.py` and interleaved gate/up C++17 `host_verify.cpp` checks.

---

## `0.5.2+gfx1201.paged`

### Correctness & Graph-Safety Fixes
* **Eager prefill scheduling under `FULL_DECODE_ONLY`:** Added `graph_mode_name()` and `should_use_expert_waves()` in `paged_waves.py`, wired `_expert_cache_graph_mode` in both `model.py` integrations, and checked `ExecutionLane.in_capture_flow()` plus `forward_context.cudagraph_runtime_mode == NONE`. Eager prefills with `rows <= max_cudagraph_capture_size` (vLLM default 512) now execute `expert_waves` instead of falling into thrashing `token_waves`, while warmup and graph capture still stay on `token_waves`.
* **Wrapper capture stream adoption & lease guards:** Updated `ExecutionLane.cache_call()` in `triton_mxfp4_graph.py` to adopt the single internal side capture stream created by `torch.cuda.graph()` inside `CUDAGraphWrapper` / `BreakableCUDAGraphWrapper` captures (fencing it on root scope exit) while still rejecting any second unjoined auxiliary stream. Guarded lease registration against warmup-only calls where `entry.cudagraph` / `entry.capture` is `None`.
* **Explicit `shared_experts` guard on wide waves:** `triton_mxfp4.py` now raises `NotImplementedError` if a non-`None` `shared_experts` or `shared_experts_input` is passed into a multi-wave (`expert_waves` / `token_waves`) call instead of silently dropping it.
* **Non-poisoning pre-launch validation:** Moved input device/shape/dtype checks, empty-batch handling, wide-wave `shared_experts` checks, and missing-warmup checks ahead of `cache.invocation()` so caller validation errors never latch `cache.failed = True`.
* **Complete slot expert-count rebinding:** `validate_layout()` verifies `local_num_experts == global_num_experts`, and `Binding.slots_bound()` temporarily rebinds and restores both `layer.global_num_experts` and `layer.local_num_experts` to `S`.
* **Graceful DSpark & offloader fallback:** Wrapped `vllm_expert_cache` import in both `dspark/utils.py` integrations with a `ModuleNotFoundError` guard matching `model.py`, and allowed `load_resident_draft()` to pass through when `EXPERT_CACHE_DISABLE=1` and sleep mode or a non-UVA/non-Noop offloader is active.

### `gfx1201` Performance Optimizations
* **Prefill chunk locality:** `expert_waves()` now sorts valid route positions by `(wave, expert)` instead of `wave` alone so each `route_chunk` hits only a small contiguous subset of experts, drastically reducing repeated VRAM weight reads per wave.
* **Post-prefill decode residency:** `expert_groups()` sorts active misses by ascending `(token_count, expert_id)` so the hottest prompt experts land in the final wave and remain resident with the freshest LRU scores when decode starts.
* **Single H2D wave-list upload:** `expert_waves()` transfers all wave refresh expert lists in a single host-to-device tensor copy instead of one small transfer per wave.
* **Wave32 runtime-`R` `manage` kernel:** Made `R` a runtime `int32` parameter (eliminating per-wave-length Triton JIT compile stalls) and added `manage_num_warps(B)` selecting `num_warps=1` (single `gfx1201` wave32) for `B <= 128` to keep reductions in-wave without cross-wave LDS `s_barrier` overhead.
* **Fused vectorized `gather_fused4` kernel:** Fused `w13_weight`, `w2_weight`, `w13_weight_scale`, and `w2_weight_scale` into a single persistent grid launch (2 launches/layer instead of 5), added 16-byte-aligned `int32` slab views (`is_vec16_aligned()` / `physical_i32()`) with automatic `uint8` tail fallback, and set `eviction_policy="evict_first"` on host UVA source loads to avoid polluting RDNA 4's 64 MB Infinity Cache (MALL).

### Operational & Tooling Improvements
* Zeroed all `S` slots at initialization (`tensor.zero_()`) in `TritonSlotCache`.
* Aggregated per-worker startup logs into one `INFO` summary in `arm_target_layers()`, moving per-layer details to `DEBUG`.
* Normalized `/proc/self/maps` paths via `os.path.realpath` (stripping `" (deleted)"`) in `draft_residency._extract_hip_library_paths()`.
* Included actual `triton_kernels` version string in `_runtime_check()` error messages.
* Added v0.5.1 integration SHA-256 digests to `install_vllm.py` for clean in-place upgrades, updated `compile_gfx1201.py` for runtime-`R` `manage` and `gather_fused4`, documented Engram co-residency and `max_cudagraph_capture_size`, and shipped a standalone `tests/` unit-test suite.
