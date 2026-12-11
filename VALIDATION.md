# Validation

## Results for `0.5.2+gfx1201.paged`

| Check | Result |
|---|---|
| Automated unit test suite (`tests/`) | Executed locally with `python -m unittest discover -s tests -v` (also compatible with `pytest`). Covers wide-schedule routing under `FULL_DECODE_ONLY`, `(wave, expert)` locality sorting, ascending-frequency miss ordering, simulated TP1/2/4/8 numerical parity, 16-byte layout alignment, `slots_bound` exception restoration, `ExecutionLane` wrapper capture-stream adoption, non-poisoning pre-launch validation, `manage` + `gather_fused4` reference semantics, DSpark fallback & `/proc/self/maps` normalization, `install_vllm.py` upgrade/rollback, and aggregated rank logging. |
| Syntax & packaging | All Python files pass `py_compile`; `SHA256SUMS` covers every shipped file. |
| AMDGPU cross-compilation | Re-run `python compile_gfx1201.py > gfx1201_compile_report.json` on Triton >= 3.5.1 (ROCm stack) to record fresh `gfx1201` HSACO artifacts for runtime-`R` wave32 `manage` and `gather_fused4`. |
| Hardware status | A live `gfx1201` ROCm device and DeepSeek-V4.1-Flash checkpoint were not attached during packaging. Actual MXFP4 GEMMs, HIP graph replay, UVA PCIe bandwidth, distributed TP collectives, and DSpark generation require on-target qualification using the commands below. |

## Repeat the tests

In the serving environment (with `pytest` or standard `unittest`):

```bash
# CPU-only logic & Triton-interpreter qualification (Triton >= 3.5.1)
TRITON_INTERPRET=1 python -m pytest -q -rs tests
# Or without pytest installed:
python -m unittest discover -s tests -v

# Cross-compile gfx1201 HSACO kernels (requires Triton >= 3.5.1 with HIP backend)
python compile_gfx1201.py > gfx1201_compile_report.json
```

On a live `gfx1201` host, run again with native Triton to exercise mapped-host `gather_fused4`, wave32 `manage`, eager expert-grouped prefills, graph replay with route changes, and DSpark HIP pointer audits:

```bash
unset TRITON_INTERPRET
python -m pytest -q -rs tests
```

## Compare generations using an actual checkpoint

Use the same checkpoint, offload budget, and parameter filters for baseline and paged cases. Set `EXPERT_CACHE_REQUIRE_UVA=1` to confirm placement in this capacity test:

```bash
export EXPERT_CACHE_REQUIRE_UVA=1
ENGINE_ARGS="$(python -c 'import json,sys; print(json.dumps(dict(max_model_len=2048,max_num_seqs=1,enable_prefix_caching=False,seed=17,offload_backend="uva",cpu_offload_gb=float(sys.argv[1]),cpu_offload_params=["w13_weight","w2_weight","w13_weight_scale","w2_weight_scale"])))' "$CPU_OFFLOAD_GIB")"
python validate_vllm.py --model "$MODEL" --tp 4 --slots 64 --engine-json "$ENGINE_ARGS"
python validate_vllm.py --model "$MODEL" --tp 4 --slots 64 --engine-json "$ENGINE_ARGS"   --speculative-config '{"method":"dspark"}' --results-dir validation-dspark-tp4
```

For eight `gfx1201` devices use the same baseline and paging flags with `--tp 8`:

```bash
python validate_vllm.py --model "$MODEL" --tp 8 --slots 64 --engine-json "$ENGINE_ARGS" --results-dir validation-tp8
```

The harness starts fresh vLLM processes for uncached eager, paged eager, and paged graph runs (adding a target-only run for DSpark). It checks exact greedy token IDs, finite chosen-token logprobs within `--logprob-atol` (default `0.03`), expert-grouped wide prefill activation, guarded slot-using graph replay, and DSpark VRAM residency confirmation.

For serving performance benchmarks, compare identical prompt/concurrency workloads under UVA-only, paged (`0.5.2`), and fully resident (where feasible) configurations. Record peak VRAM, pinned host RAM (including Engram tables), TTFT, ITL (cold and warm cache), and PCIe utilization alongside throughput.
