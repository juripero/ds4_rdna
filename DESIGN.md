# Expert residency and execution

## What is ported

SGLang uses a complete host expert store, a smaller GPU slot bank, route remapping, a device-managed decode path, and distinct-expert waves for batches larger than the bank. This vLLM implementation uses vLLM's existing UVA loader as the host store and its MXFP4 Triton method as the expert executor. There is no SGLang runtime dependency. It reuses storage binding, graph lifecycle and DSpark residency infrastructure from the earlier DeepSeek vLLM adapter.

| Stage | Work and transfer |
|---|---|
| Load | vLLM performs checkpoint loading and quantization. Final expert-major parameter views and nested Triton weight/precision views are reconciled after conversion. The plugin allocates `S` local GPU slots for `W13`, `W2`, both scales, and any supported biases, zero-initializing all `S` slots. |
| One wave | For `rows * top_k <= S`, one wave32 GPU manager (`manage`, `num_warps=1` for `B <= 128`, runtime `R`) protects all needed hits, selects victims, emits compact miss destinations, and maps global IDs to slot IDs. A single fused persistent kernel (`gather_fused4`) copies 16-byte-aligned (`int32`) physical slabs for `W13`, `W2`, `W13_scale`, and `W2_scale` (falling back to `uint8` on odd byte tails) using `eviction_policy="evict_first"` on host UVA source loads. Optional biases use `gather`. The stock expert method consumes the mapped IDs. |
| Wide eager prefill | One histogram/residency readback determines the touched experts. Residents run first; missing experts are sorted by ascending `(token_count, expert_id)` so the hottest prompt experts land in the final wave and remain resident with the freshest LRU timestamps when decode starts. Route positions are sorted by `(wave, expert)` on the GPU so each `route_chunk` touches only a small contiguous subset of experts. All wave refresh lists upload in a single H2D transfer. Each group pages once and runs compact `top_k=1` projections with the original gate weight per pair, accumulating in FP32 by original token before casting to the hidden-state dtype. Padding produces zero contribution. |
| Wide graph-shaped call | Fixed contiguous token waves contain at most `floor(S / top_k)` rows. Each token retains its full top-k and original ordering. The shape determines the captured launch sequence. On replay the actual route IDs still choose the experts and misses on the GPU. Reuse distances spanning token waves can cause refetches. |
| TP | Every worker pages its own intermediate-dimension shards. vLLM's outer runner computes shared experts once for the original batch and performs the normal TP combine. The pager adds zero peer collectives. |

The eager path reads one small vector of `E` counts and `S` resident IDs per wide layer invocation. Position sorting, activation gathers and output accumulation run on the GPU. Compacted calls may select different GEMM shapes, round individual routed contributions, and accumulate FP32 values in a different order from stock. Compare with numeric tolerances and a checkpoint-level greedy test. The guarantee on fetching each missing expert once applies to a single eager expert-grouped call. It does not extend across scheduler chunks, layers or graph token waves.

## How the schedule is chosen

For example, `S=64` and `top_k=6` allow ten complete token rows in one wave. A captured 12-row descriptor takes two token waves of ten and two. An eager 512-row prompt touching 140 distinct experts takes three residency groups. Each group can use several projection launches according to `EXPERT_CACHE_PREFILL_ROUTE_CHUNK` and the number of assignments.

Schedule routing is controlled by `should_use_expert_waves()`:

* **Enforce-eager or graph mode `NONE` (`row_limit == 0`):** Wide calls always use `expert_waves`.
* **`FULL_DECODE_ONLY`:** Warmup and capture runs inside `CudaGraphManager.capture()` (`ExecutionLane.in_capture_flow() == True`) or wrapper capture scopes always use `token_waves` so warmed shapes match captured descriptors. Runtime eager prefills execute outside capture scopes with `forward_context.cudagraph_runtime_mode == CUDAGraphMode.NONE`, so they take `expert_waves` even when `rows <= max_cudagraph_capture_size` (which defaults to 512 in vLLM V1). Wide calls strictly above `max_cudagraph_capture_size` also take `expert_waves`.
* **`PIECEWISE`, `FULL_AND_PIECEWISE`, or unknown bounds:** Conservatively use `token_waves` for all wide calls to keep captured descriptors fixed-shape. The eager host planner raises if invoked inside an active GPU capture.

## gfx1201 kernel and transfer design

* **Wave32 metadata manager (`manage`):** `R` is passed as a runtime `int32` rather than `tl.constexpr`, eliminating Triton JIT compile stalls on variable trailing wave sizes during prefill. When `B = next_power_of_2(S) <= 128`, `manage_num_warps(B)` selects `num_warps=1` (a single `gfx1201` wave32), keeping all five per-iteration reductions in-wave without cross-wave LDS `s_barrier` round-trips.
* **Fused vectorized gather (`gather_fused4`):** Combines `w13_weight`, `w2_weight`, `w13_weight_scale`, and `w2_weight_scale` into one persistent grid launch (`min(128, S * total_tiles)`, `num_warps=4`), reducing per-layer cache kernel launches from 5 to 2 (zero drain bubbles between weight and scale copies). When all four sources and slot buffers have 16-byte-aligned base pointers and per-expert slab sizes (`is_vec16_aligned()`), physical views use `torch.int32` (`BLOCK=1024`, 4,096 B/tile) for 128-bit memory transactions; otherwise the gather falls back automatically to `uint8` (`BLOCK=4096`). Host UVA reads pass `eviction_policy="evict_first"` so cold host transfers stream past RDNA 4's 64 MB Infinity Cache (MALL) while destination VRAM writes warm L2/MALL for the immediately following MXFP4 GEMM.

## Weight bindings and synchronization

The paging unit holds the physical expert-major bytes of the finalized local `W13` and `W2` and their matching scales. Dense within-expert transposes preserve their original strides. Swizzled or overlapping layouts and unrecognized auxiliary quantization fields are rejected. `Binding.slots_bound()` temporarily rebinds both `layer.global_num_experts` and `layer.local_num_experts` to `S`, along with the layer's registered parameters, both Triton weight wrappers, both precision descriptors, the method quant config, and the fused-experts quant config. The binding is restored on exceptions. Pre-launch input validation (device, shape, dtype, non-`None` `shared_experts` on wide waves, missing warmup key during capture) executes before entering `cache.invocation()` so caller misuse never poisons `cache.failed`. Source and slot addresses stay stable for graph replay.

All page-in work and its consumer run in order on the current device stream. The device manager reserves hits before selecting victims and assigns one miss destination per previously absent valid expert. Gather programs walk only the tiles of the compacted miss list. A zero-miss call still launches `manage` and `gather_fused4` and performs zero expert payload copies. A per-device submission lock (`ExecutionLane`), stream events, and capture/replay leases order reusable buffers across calls. During wrapper-driven captures (`CUDAGraphWrapper`, `BreakableCUDAGraphWrapper`), `ExecutionLane.cache_call()` adopts the single internal side capture stream created by `torch.cuda.graph()` and fences it on scope exit while rejecting any second unjoined auxiliary stream. Reloading weights requires worker restart.

DeepSeek's shared-expert callback may be attached to the outer runner. The adapter validates the synchronous local `NoDPEP` prepare/finalize implementation and output-side routing weights before arming. For multiple waves it explicitly raises `NotImplementedError` if a non-`None` `shared_experts` callback is passed into `method.apply`. Shared computation, routing decisions, output scaling external to the stock method, TP communication, and speculative acceptance remain owned by vLLM.

## Capacity, Engram co-residency, and performance

For layer `l` on rank `r`, let `B` be the sum of the actual per-expert byte spans of its local packed weights, scales and mirrored biases. Its GPU slot storage is `S * B`; a cold eager prefill missing `M` distinct experts transfers `M * B` from backing storage when all those sources are host-backed. A full host bank holds `E * B`.

When budgeting node RAM and PCIe bandwidth on DeepSeek-V4.1-Flash, account for all co-resident memory tiers:

* **Routed expert host bank:** `layers * ranks * E * B` in pinned/UVA host RAM.
* **Engram memory tables:** DeepSeek-V4.1-Flash's host-resident Engram tables share host DRAM capacity and PCIe Gen5 root-complex/switch bandwidth with UVA-backed paged experts during both prefill and decode.
* **GPU VRAM:** `layers * S * B` for paged slots per rank, plus non-routed weights, the complete rank-local DSpark draft (if enabled), KV cache, graph pools, projection workspaces, and upstream loader conversion peaks.
* **Eager prefill scratch:** An FP32 `[tokens, hidden]` accumulator, route indices, and the active `route_chunk` projection workspace.

Under `FULL_DECODE_ONLY`, set `max_cudagraph_capture_size` explicitly (for example `64`) to match your maximum decode batch times speculative verification width rather than leaving vLLM's default `512`, reducing graph pool VRAM and warmup latency. Tuning `EXPERT_CACHE_SLOTS` trades GPU memory for fewer misses. With shared PCIe or host memory channels across TP ranks, simultaneous expert misses and Engram gathers can compete for bandwidth. Measure prefill and decode separately; the package includes no hardware throughput claim.
