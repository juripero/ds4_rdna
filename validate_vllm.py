"""Compare uncached eager, cached eager and cached graph vLLM generations.

Use --tp 1, 2, 4, or 8 for the corresponding GPU configuration. This is a
qualification test, not a performance benchmark or a model-quality evaluation.
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path


def worker(args):
    from vllm import LLM, SamplingParams

    extras = json.loads(args.engine_json)
    forbidden = {
        "model",
        "tensor_parallel_size",
        "enforce_eager",
        "kernel_config",
        "compilation_config",
        "disable_log_stats",
    } & extras.keys()
    if forbidden:
        raise ValueError(f"These validation settings cannot be overridden: {forbidden}")
    spec = (
        json.loads(args.speculative_config)
        if args.speculative_config
        else extras.pop("speculative_config", None)
    )
    if "speculative_config" in extras:
        raise ValueError("Set speculative_config only once")
    requested_spec = spec
    if args.case == "target-only":
        spec = None
    llm = LLM(
        disable_log_stats=False,
        speculative_config=spec,
        model=args.model,
        tensor_parallel_size=args.tp,
        enforce_eager=args.case != "cached-graph",
        kernel_config={"moe_backend": "triton_unfused"},
        compilation_config={
            "cudagraph_mode": args.graph_mode if args.case == "cached-graph" else "NONE",
            "cudagraph_num_of_warmups": 1,
        },
        **extras,
    )
    prompts = [
        "Explain why matrix multiplication is useful in machine learning.",
        "Write a Python function that computes a running mean.",
        "What is the difference between a cache hit and a cache miss?",
        "The following proof uses induction on the number of vertices:",
    ]
    # Force a wide prefill in the default qualification workload.
    prompts.append("Compare the two matrix projections in this example. " * 40)
    if args.prompts:
        prompts = json.loads(args.prompts.read_text())
    if requested_spec is not None and requested_spec.get("method") in {
        "ngram",
        "ngram_gpu",
        "suffix",
    }:
        # Repetition gives lookup proposers an opportunity to propose real tokens.
        prompts.append(
            "Repeat the following sequence exactly ten times: A B C A B C A B C"
        )
    before = spec_counters(llm) if spec else {}
    records = []
    params = SamplingParams(temperature=0, max_tokens=args.tokens, logprobs=1, seed=17)
    # Sequential requests ensure small decode batches fit the cache. Repeat the
    # set to cover warm hits and longer-lived replacement state across requests.
    for prompt in prompts * 2:
        output = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
        records.append(
            {
                "token_ids": list(output.token_ids),
                "logprobs": [
                    entry[token].logprob
                    for entry, token in zip(output.logprobs, output.token_ids)
                ],
            }
        )
    counts = {}
    if spec:
        after = spec_counters(llm)
        counts = {k: v - before.get(k, 0) for k, v in after.items()}
        if counts.get("num_draft_tokens", 0) <= 0:
            raise RuntimeError("No draft tokens reported during generation")
    args.output.write_text(
        json.dumps({"records": records, "speculation": counts}, indent=2)
    )


def spec_counters(llm):
    names = {"num_drafts", "num_draft_tokens", "num_accepted_tokens"}
    result = {}
    for metric in llm.get_metrics():
        name = metric.name.removeprefix("vllm:spec_decode_").removesuffix("_total")
        if name in names:
            result[name] = result.get(name, 0) + metric.value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp", type=int, choices=[1, 2, 4, 8], default=1)
    parser.add_argument("--slots", type=int, default=64)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--logprob-atol", type=float, default=0.03)
    parser.add_argument(
        "--graph-mode",
        choices=["FULL_DECODE_ONLY", "PIECEWISE", "FULL_AND_PIECEWISE"],
        default="FULL_DECODE_ONLY",
    )
    parser.add_argument(
        "--engine-json",
        default='{"max_model_len":2048,"max_num_seqs":1,"enable_prefix_caching":false,"seed":17}',
    )
    parser.add_argument(
        "--speculative-config", help="Same vLLM speculative JSON as serve"
    )
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--results-dir", type=Path, default=Path("validation-results"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    args.results_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    spec = (
        json.loads(args.speculative_config)
        if args.speculative_config
        else json.loads(args.engine_json).get("speculative_config")
    )
    cases = (["target-only"] if spec else []) + [
        "baseline",
        "cached-eager",
        "cached-graph",
    ]
    for label in cases:
        disabled = label in {"target-only", "baseline"}
        path = args.results_dir / f"tp{args.tp}-{label}.json"
        log = path.with_suffix(".log")
        env = dict(os.environ)
        env["EXPERT_CACHE_DISABLE"] = "1" if disabled else "0"
        env["EXPERT_CACHE_SLOTS"] = str(args.slots)
        env["VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS"] = "0"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--case",
            label,
            "--graph-mode",
            args.graph_mode,
            "--model",
            args.model,
            "--tp",
            str(args.tp),
            "--tokens",
            str(args.tokens),
            "--engine-json",
            args.engine_json,
            "--output",
            str(path.resolve()),
        ]
        if args.speculative_config:
            command += ["--speculative-config", args.speculative_config]
        if args.prompts:
            command += ["--prompts", str(args.prompts.resolve())]
        with log.open("w") as stream:
            subprocess.run(
                command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True
            )
        if not disabled and "gfx1201 Triton MXFP4 adapter" not in log.read_text():
            raise RuntimeError(
                f"No adapter activation evidence in {log}; this would be a vacuous comparison"
            )
        if label == "cached-eager" and "paged wide schedule=expert" not in log.read_text():
            raise RuntimeError(f"No wide expert-paged prefill observed in {log}; supply a longer prompt")
        if label == "cached-graph" and (
            "guarded Triton MXFP4 graph replay active" not in log.read_text()
        ):
            raise RuntimeError(
                f"No graph replay containing cached MoE observed in {log}; "
                "eager fallback is not evidence of graph qualification"
            )
        if (
            spec
            and label == "cached-graph"
            and "guarded slot replay role=target" not in log.read_text()
        ):
            raise RuntimeError(
                "No target slot-cache replay observed; check slots vs padded verification size"
            )
        if (
            spec
            and spec.get("method") == "dspark"
            and label != "target-only"
            and "DSpark resident in local VRAM" not in log.read_text()
        ):
            raise RuntimeError(f"Missing DSpark VRAM residency confirmation in {log}")
        paths.append(path)
    runs = {label: json.loads(path.read_text()) for label, path in zip(cases, paths)}
    baseline = runs["baseline"]["records"]
    comparisons = {
        label: compare(baseline, run["records"], args.logprob_atol)
        for label, run in runs.items()
        if label != "baseline"
    }
    result = {
        "tp": args.tp,
        "graph_mode": args.graph_mode,
        "requests": len(baseline),
        "max_logprob_error": comparisons,
        "speculative_config": spec,
        "speculation": {label: run["speculation"] for label, run in runs.items()},
        "passed": True,
        "scope": "greedy tokens and chosen-token logprobs; not a performance benchmark",
    }
    (args.results_dir / f"tp{args.tp}-report.json").write_text(
        json.dumps(result, indent=2)
    )
    print(json.dumps(result, indent=2))


def compare(baseline, cached, tolerance):
    if len(baseline) != len(cached):
        raise AssertionError("Different request counts")
    maximum = 0.0
    for index, (a, b) in enumerate(zip(baseline, cached)):
        if a["token_ids"] != b["token_ids"]:
            raise AssertionError(
                f"Greedy token mismatch at request {index}; inspect logits before use"
            )
        if len(a["logprobs"]) != len(b["logprobs"]):
            raise AssertionError("Different logprob counts")
        if not all(math.isfinite(x) for x in [*a["logprobs"], *b["logprobs"]]):
            raise AssertionError("Non-finite chosen-token logprob")
        maximum = max(
            maximum,
            max(
                (abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"])), default=0.0
            ),
        )
    if maximum > tolerance:
        raise AssertionError(
            f"Maximum chosen-token logprob error {maximum} exceeds {tolerance}"
        )
    return maximum


if __name__ == "__main__":
    main()
