# DeepSeek-V4.1-Flash Full Fusion for AMD RDNA4 (`gfx1201`)

Version **`0.7.1+gfx1201.rdna4.fused`**. Unifies:

1. **Host-Backed Paged Expert Cache (`vllm_expert_cache` v0.5.2 base)** — UVA-backed routed-expert paging, wave32 GPU slot manager (`manage` with runtime `R`), fused vectorized 128-bit transfers (`gather_fused4` with `evict_first`), locality-ordered eager prefill (`expert_waves`), graph-safe `token_waves`, `ExecutionLane` / `GraphLease` guards, and resident DSpark speculative draft loading.
2. **Native `gfx1201` RDNA4 Acceleration Stack (`amd/rdna4/`)** — Phase 2A/2B/3 Wave32 Sparse MLA + Indexer MonoKernels, Item 1 zero-copy 3D strided FP8 indexer K-cache insert, Item 2 Wave32 fused MXFP4/FP8 MoE decode (skipping TP8 padded columns `288..384`), Item 3 block-scaled FP8/MXFP8 dense linear GEMV/WMMA (`wo_b`, `wq_b`, `fused_wqa_wkv`, `shared_experts`), and Design A 1-shot decode + **2-Level Hierarchical (4+4) Chunked Push-Based 2-Shot Prefill IPC All-Reduce** tuned for two 4-GPU PCIe switches (`8x Radeon AI PRO R9700`).
3. **Full Fusion Bridge (v0.6.0)** — Zero-copy Wave32 MXFP4/FP8 execution + fused 64-CTA 1-shot IPC epilogue reading directly from `TritonSlotCache.slots` inside `cache.invocation()`, supporting transposed OAI Triton `StridedLayout` views and both split/interleaved `w13` gate/up layouts with automatic fallback to OAI Triton.

See [CHANGELOG.md](CHANGELOG.md), [DESIGN.md](DESIGN.md), [amd/rdna4/README.md](amd/rdna4/README.md), and [VALIDATION.md](VALIDATION.md).

---

## Install & Build (8x R9700 `gfx1201`)

Extract the zip and run the unified installer from its top directory with your vLLM serving environment active:

```bash
VLLM_ROOT="$(python3 -c 'from pathlib import Path; import vllm; print(Path(vllm.__file__).resolve().parents[1])')"

# 1. Dry-run compatibility check (supports stock v0.34.0 / 9a6032d, v0.5.1, and v0.5.2)
python3 install_vllm.py --vllm-root "$VLLM_ROOT"

# 2. Install the vllm-expert-cache plugin entry point
python3 -m pip install --no-deps .

# 3. Apply model.py, dspark/utils.py, amd/rocm.py, amd/rdna4/, AND compile _dsv41_rdna4_hip
PYTORCH_ROCM_ARCH="gfx1201" python3 install_vllm.py --vllm-root "$VLLM_ROOT" --apply --build-hip
```

*(If your local `model.py` has custom edits, pass `--force --revision integration` or `--force --revision integration/v0.34.0`; digest-named backups are always saved before replacing files.)*

---

## Serve on 8x R9700 TP8 (Two 4-GPU Switches + Paged Experts)

```bash
export MODEL=/path/to/DeepSeek-V4.1-Flash-MXFP4
: "${CPU_OFFLOAD_GIB:?Set the per-rank UVA offload budget in GiB}"

# Paged expert cache
export EXPERT_CACHE_DISABLE=0
export EXPERT_CACHE_SLOTS=64
export EXPERT_CACHE_POLICY=lru
export EXPERT_CACHE_REQUIRE_UVA=1
export VLLM_ROCM_USE_AITER=0
export VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0

# RDNA4 Full Fusion + Hierarchical 4+4 Prefill IPC All-Reduce
export VLLM_DSV41_RDNA4_FUSE_PAGED_MOE=1
export VLLM_DSV41_RDNA4_SWITCH_ISLANDS="0,1,2,3;4,5,6,7"   # match rocm-smi --showtopo
export VLLM_DSV41_RDNA4_AR_MAX_M=8                         # M<=8: fused 1-shot; M>8: Hier 4+4
export VLLM_DSV41_RDNA4_PREFILL_AR_CHUNK_TOKENS=128        # 1.28 MiB/chunk (~16.3 MiB/GPU)

vllm serve "$MODEL" \
  --tensor-parallel-size 8 \
  --attention-backend ROCM_FLASHMLA_SPARSE_DSV41 \
  --kernel-config '{"moe_backend":"triton_unfused"}' \
  --offload-backend uva --cpu-offload-gb "$CPU_OFFLOAD_GIB" \
  --cpu-offload-params w13_weight w2_weight w13_weight_scale w2_weight_scale \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":64}'
```

To enable the native DSpark speculative drafter (kept fully resident in VRAM), append `--speculative-config '{"method":"dspark"}'`.
To run uncached with all RDNA4 kernels still active, set `EXPERT_CACHE_DISABLE=1` and omit the `--offload-backend` flags.

---

## Execution Matrix

| Regime | Paged Target Layer (`EXPERT_CACHE_DISABLE=0`) | Resident Layer (DSpark Draft / `EXPERT_CACHE_DISABLE=1`) | TP8 All-Reduce |
| :--- | :--- | :--- | :--- |
| **Decode (`M <= 8`, `M * topk <= S`)** | Router -> FP8 `shared_experts` -> `cache.invocation()` -> `manage` + `gather_fused4` -> Wave32 MXFP4 Stage-1 (`inter_real=288`, zero-copy `cache.slots`) -> Persistent 64-CTA Stage-2 (`routed + shared_out`) | Wave32 MXFP4/FP8 Stage-1 -> Persistent 64-CTA Stage-2 (`routed + shared_out`) | **Fused 64-CTA 1-Shot IPC** (0 extra launches, 0 RCCL) |
| **Mid-Wave (`8 < M <= floor(S/topk)` or `FUSE_AR_EPILOGUE=0`)** | `triton_mxfp4.apply()` -> `manage` + `gather_fused4` -> Wave32 MXFP4 slot executor (falls back to OAI Triton if biases/unsupported layout) | Wave32 MXFP4/FP8 via `quant_method.apply` | `tp_group.all_reduce`: 1-Shot (`M <= 8`) / **Hierarchical 4+4** (`M > 8`) |
| **Wide Eager Prefill (`M * topk > S`)** | `triton_mxfp4.apply()` -> locality-ordered `expert_waves` (hottest prompt experts left resident for decode) | Stock vLLM prefill MoE | **Chunked Hierarchical 4+4 IPC** (`0.25 N` cross-switch, `1.75 N` total, in-place) |
| **Wide Captured Graph** | Fixed-shape `token_waves` (`<= floor(S/topk)` rows/wave) -> Wave32 slot executor per wave | Wave32 or stock MoE | **1-Shot / Hierarchical 4+4 IPC** |
| **Attention & Indexer** | Phase 2A/2B/3A/3B Wave32 MLA + Item 1 K-insert + Item 3 FP8 GEMV/WMMA | Identical | `wo_b`: **Fused 1-Shot** (`M <= 8`) / **Hierarchical 4+4** (`M > 8`) |

---

## Key Configuration Knobs

| Variable | Default | Purpose |
| :--- | :---: | :--- |
| `VLLM_DSV41_RDNA4_FUSE_PAGED_MOE` | `1` | `1` runs Wave32 MXFP4 + fused IPC directly on `TritonSlotCache.slots`; `0` drops to clean coexistence (OAI Triton runs paged MoE while RDNA4 runs MLA/indexer/FP8 linears/IPC AR). |
| `VLLM_DSV41_RDNA4_MOE_GATE_UP_INTERLEAVED` | `auto` | `auto` inspects layer metadata; `0` forces split `[gate..., up...]`, `1` forces interleaved `[g0, u0, ...]`. |
| `VLLM_DSV41_RDNA4_SWITCH_ISLANDS` | `0,1,2,3;4,5,6,7` | Physical 4+4 PCIe switch rank grouping for Hierarchical 4+4 prefill all-reduce. |
| `VLLM_DSV41_RDNA4_AR_MAX_M` | `8` | Crossover batch size between 1-shot fused decode (`<= 8`) and Hierarchical 4+4 (`> 8`). |
| `VLLM_DSV41_RDNA4_USE_IPC_AR` | `1` | Master toggle for custom HIP IPC all-reduce (`0` reverts all collectives to RCCL). |
| `VLLM_DSV41_RDNA4_USE_PREFILL_IPC_AR` | `1` | Toggle for Hierarchical 4+4 prefill all-reduce (`0` keeps 1-shot decode only). |
| `VLLM_DSV41_RDNA4_FUSE_AR_EPILOGUE` | `1` | Toggle for Design A fused epilogues (`0` runs unfused kernels + standalone IPC AR). |
| `EXPERT_CACHE_DISABLE` / `EXPERT_CACHE_SLOTS` / `EXPERT_CACHE_POLICY` | `1` / `0.5*E` / `lru` | Standard paged-expert cache settings (see `DESIGN.md`). |

See [amd/rdna4/README.md](amd/rdna4/README.md) for the complete RDNA4 kernel & environment-variable reference.

---

## Single 8-GPU PCIe Switch & FP8-Only DeepSeek-V4.1 (`0.6.1`)

When all 8× R9700 GPUs sit behind a **single non-blocking PCIe Gen 5 switch**, set (or let `auto` detect via KFD `io_links`):

```bash
export VLLM_DSV41_RDNA4_AR_TOPO=flat8          # auto | flat8 | hier4x2
export VLLM_DSV41_RDNA4_AR_WIRE_DTYPE=fp8      # auto | fp8 (1.88x BW, default on flat8) | bf16 (lossless)
export VLLM_DSV41_RDNA4_AR_MAX_M=8             # M<=8: staggered fused 1-shot; M>8: pipelined flat8
```

* **`flat8` + `fp8` wire:** 2-stage chunk-pipelined 8-way staggered RS8 + AG8 using per-32 OCP FP8 E4M3FN + BF16 ceil-scale (`~0.93 N` effective BF16 PCIe traffic vs `1.75 N` BF16, **bit-identical** across all 8 GPUs, zero extra VRAM).
* **`flat8` + `bf16` wire:** Lossless 2-stage chunk-pipelined BF16 (`1.75 N`, 2 sync hops, 1 BF16 rounding) for exact A/B parity verification.
* **FP8-only TP8 `inter=288` checkpoints:** `DSV41_FP8_SCALE_BLOCK_128_SPLIT_F32` automatically handles stacked `w13` (`[E, 6, K/128]`) and `shared_experts.gate_up_proj` (`[6, K/128]`) Block-128×128 FP8 scale layouts natively in `gfx12` HIP.

---

## DSpark / MTP Speculative Decoding Optimizations (`0.6.2`)

* **`VLLM_DSV41_RDNA4_FP8_WIRE_MIN_M=64`** — Keeps `B = 2..10` DSpark verification steps (`8 < M < 64`) on lossless Flat-8 BF16 while keeping long prefills (`M >= 64`) on 1.88x Block-32 FP8 wire compression.
* **`VLLM_DSV41_RDNA4_USE_IPC_AG=1`** — Accelerates `ParallelLMHead` (`dim=-1`) and `sp_all_gather` (`dim=0`) via zero-VRAM persistent 64-CTA 1-shot staggered IPC all-gather (`VLLM_DSV41_RDNA4_IPC_AG_MAX_ELEMS=4194304`).
* **`VLLM_DSV41_RDNA4_USE_FUSED_MARKOV=1`** — Unlocks `amd/ops/fused_markov.py` on RDNA4 (`gfx1200`/`gfx1201`), replacing 5x sequential Markov `all_gather`/GEMV loops with 6 Triton launches.
* **Causal `next_n > 1` Indexer & Draft Post-Load Safety** — Enforces exact causal `rowEndOf` for 1D & 2D `seq_lens` across all RDNA4 indexer/radix HIP kernels, routes draft `precompute_and_store_context_kv` through Item 3 FP8 linear, and eagerly builds draft descriptors in `DSparkDeepseekV4ForCausalLM.process_weights_after_loading()`.

---

## High-Concurrency (`max_concurrency = 16`) HIP Graph Config (`0.6.3`)

* **With DSpark MTP (`n_spec = 5, next_n = 6`, up to `M = 96` verification tokens):**
  ```json
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":96,"cudagraph_capture_sizes":[6,12,18,24,36,48,60,72,84,96]}'
  ```
  *(If using paged experts at concurrency 16, set `EXPERT_CACHE_SLOTS=96` or `128` to minimize `token_waves` inside captured graphs.)*
* **Without MTP (`next_n = 1`, up to `M = 16` decode tokens):**
  ```json
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":16,"cudagraph_capture_sizes":[1,2,4,8,12,16]}'
  ```
* All 5 RDNA4 static scratch caches (`_MOE_SCRATCH_CACHE`, `_MONO_INDEXER_SCRATCH_CACHE`, `_SPLIT_KV_WORKSPACE_CACHE`, `_TOPK_PACK_BUFFERS`, `fused_markov._buffers`) are eagerly pre-allocated at post-load (~15 MiB/GPU via `VLLM_DSV41_RDNA4_PREALLOC_MAX_TOKENS=96`) and guarded against graph-private pool caching.

---

## Prefill Compute Acceleration (`0.6.4`)

* **`VLLM_DSV41_RDNA4_USE_MOE_PREFILL_WMMA=1`** (`VLLM_DSV41_RDNA4_MOE_WMMA_MIN_M=17`) — Routes FP8-only MoE for `M >= 17` (concurrency-16 MTP `18..96` AND arbitrary prefill `M`) to grouped `gfx12` FP8 WMMA Stage-1 + Stage-2.
* **`VLLM_DSV41_RDNA4_USE_HIP_PREFILL_INDEXER=1`** — Routes causal prefill sparse indexing on all 8 index layers to `dsv41_indexer_prefill_paged_wmma_fp8` + `radix_top512_w32`.
* **`VLLM_DSV41_RDNA4_USE_FP8_GEMM128=1`** (`VLLM_DSV41_RDNA4_FP8_GEMM128_MIN_M=32`) — Runs pre-quantized `128x128x128` 8-accumulator/wave FP8 WMMA with `ds_read_b64` and single per-128 rescaling on `wq_b`, `wo_b`, `wo_a`, `fused_wqa_wkv`, and `shared_experts`.
* **`VLLM_DSV41_RDNA4_USE_WO_A_FP8=1`** — Replaces BF16 `rocm_inv_rope_einsum` on `wo_a` with native `gfx12` FP8 GEMV/WMMA (zero-copy single-group at TP8).
* **Single-pass FP8-NoPE Prefill MLA (`dsv41_unified_mla_prefill_wmma.hip`)** — 1x KV load kept in padded LDS, FP8 WMMA on 448 NoPE `QK^T`, 4 waves/CTA at TP4/TP8, 0% wave idle in `P*V`.

---

## MXFP4 Routed-Expert Acceleration & 288-Column Slot Trimming (`0.6.5`)

* **Grouped MXFP4 -> Bit-Exact OCP FP8 WMMA (`moe_mxfp4_prefill_wmma_gfx12`)** — Automatically accelerates `MOE_FMT_MXFP4` for `M >= 17` (concurrency-16 MTP, `token_waves`, and `expert_waves` prefill chunks) on RDNA4's 383 TFLOPS FP8 WMMA (`VLLM_DSV41_RDNA4_USE_MOE_PREFILL_WMMA=1`).
* **`EXPERT_CACHE_TRIM_ZERO_PAD=1`** — Compacts TP8 padded `384`-column MXFP4 slots down to `288` live columns in VRAM and during UVA misses via `gather_trimmed_mxfp4_slots_w32` (`-25%` slot VRAM & `-25%` PCIe miss bytes), enabling **`EXPERT_CACHE_SLOTS=256`** (`66.7%` residency in `22.4 GiB/GPU`) on 32 GiB R9700s.

---

## `vllm_expert_cache` Production Hardening (`0.6.6`)

* **`EXPERT_CACHE_USE_HIP_MANAGE=1`** — Runs native single-Wave32 HIP `manage_slots_w32` (`S <= 512`, 0 cross-warp barriers, O(1) table lookup, bit-identical LRU/LFU semantics to Triton `manage`).
* **`EXPERT_CACHE_ALLOW_UNREVIEWED_TRITON=0`** — Set to `1` to bypass the `triton_kernels` `3.5.x–3.9.x` allowlist on newer vLLM/ROCm container builds.
* Includes eager post-arm descriptor setup for trimmed `288`-col slots, nested `CudaGraphManager` side-stream capture adoption, non-poisoning `token_waves` warmup validation, true 128-bit `global_load_b128 NT` UVA gathers, pre-arm `torch.cuda.empty_cache()`, and container-safe `libamdhip64` resolution in `draft_residency.py`.

---

## vLLM `v0.35.0` Support (`0.7.0`)

* Dedicated `integration/v0.35.0/` tree rebased cleanly onto stock vLLM `v0.35.0` (`triton_kernels 3.8`, MRV2-only runner, extensible KV cache, split decode/prefill capture sizes).
* `install_vllm.py` auto-detects stock `v0.35.0` via SHA-256 and deploys the matching `v0.35.0` `model.py`, `rocm.py`, `dspark.py`, `ops/fused_markov.py`, `dspark/utils.py`, and `amd/rdna4/` (preserving `integration/v0.34.0/` and `9a6032d` support).
* Under `v0.35.0`'s extensible KV cache (`gpu_memory_utilization` defaults to `1.0`), `arm_target_layers()` runs `torch.cuda.empty_cache()` and allocates `EXPERT_CACHE_SLOTS` before KV sizing.
* Recommended `v0.35.0` compilation config for `max_concurrency = 16`:
  * Without MTP: `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,12,16]}'`
  * With DSpark MTP (`n_spec = 5`): `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":96,"decode_cudagraph_capture_request_sizes":[1,2,3,4,6,8,10,12,14,16]}'`
