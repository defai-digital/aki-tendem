#!/usr/bin/env python3
"""Task quality of a served route: HumanEval, MBPP and GSM8K scored against direct decoding.

The fast speculative routes on the NVFP4 target do not reproduce direct decoding token for token, so a
drafter is accepted on task quality: the answers a route gives must pass the task checks as often as
the target's own. This driver serves one lane (`ar`, the direct lane of the upstream benchmark, or the
lattice tree `BLOCKxNODES` with a drafter), answers every task prompt greedily with thinking off until
the stop token, and scores the answers with the checks of ax-engine-sglang's
`benchmarks/baselines/eval_quality.py`. At `--concurrency 1` the per-request times also give the
route's speed on answers of natural length.

    python benchmarks/sglang/tendem_quality.py run --source SRC --models M --out OUT --lane ar
    python benchmarks/sglang/tendem_quality.py run --source SRC --models M --out OUT --lane 16x32 \\
        [--draft DIR --tag NAME-]
    python benchmarks/sglang/tendem_quality.py compare --out OUT --scope "..." [--between LANE LANE]

WARNING: the checks execute model-written Python in subprocesses. Run on a disposable pod.
`run` replaces the lane's samples of the tasks it is given. `compare` writes OUT/quality.json: per lane
and task the pass count and, against direct decoding, the pairs that differ (passed by one and not the
other), an exact two-sided sign test, the pass-rate difference with a one-sided 95% lower bound, and
identical answers; the same pooled over the tasks; and tokens per second at one request. It refuses a
lane whose items, prompts, token limit or concurrency differ from the direct lane's, or whose task has
no single launch record. `--between A B` adds the pairs that differ between two lanes, for the same
drafter served twice. It reports; it does not decide.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from math import comb, sqrt
from pathlib import Path
import sys
import time
from types import SimpleNamespace

TASKS = ("humaneval", "mbpp", "gsm8k")


def run(args):
    sys.path[:0] = [str(args.source / "benchmarks/sglang"), str(args.source / "benchmarks/baselines")]
    import ab_adaptive_width as ab
    import bench_27b_nvfp4 as bench
    import eval_quality
    import tendem_block_study as block_study
    import tendem_onpolicy as onpolicy
    import tendem_quant_check as quant_check
    import tree_width_study as study

    tokenizer, _ = onpolicy.tokenizer_of(args.models)
    out = args.out / f"lane-{'' if args.lane == 'ar' else args.tag}{args.lane}"
    out.mkdir(parents=True, exist_ok=True)
    if args.lane == "ar":
        options = SimpleNamespace(
            target=args.models / "27b-nvfp4", draft=None, port=args.port, slots=args.slots, context_length=8192,
            kv_tokens=args.kv_tokens, verified_profile=False, verify_parity=False, mem_fraction_static=0.90)
        command, flags, algorithm = bench.launch_config(options, "ar")
        extra = args.server_args.split()   # direct decoding on the FP4 backend the tree lanes are given
        if "--fp4-gemm-backend" in extra and "--fp4-gemm-backend" in command:
            command[command.index("--fp4-gemm-backend") + 1] = extra[extra.index("--fp4-gemm-backend") + 1]
    else:
        block, nodes = (int(part) for part in args.lane.split("x"))
        args.server_env = {}
        options, command, flags = block_study.launch(args, ab, block, nodes, {})
        algorithm = "FC1_DFLASH_TREE"
    (args.out / "quality.json").unlink(missing_ok=True)
    for task in args.tasks:      # a failed rerun must not leave the previous run's answers under this launch
        (out / f"samples-{task}.jsonl").unlink(missing_ok=True)
    bench.write_json(out / f"launch-{'-'.join(args.tasks)}.json",
                     {"command": command, "flags": flags, "draft": str(options.draft) if options.draft else None,
                      "concurrency": args.concurrency, "max_tokens": args.max_tokens})
    log = out / f"server-{'-'.join(args.tasks)}.log"
    process, _ = study.serve(bench, command, flags, algorithm, options.target, args.port, log)
    address = f"127.0.0.1:{args.port}"
    try:
        if algorithm is not None:
            quant_check.check_lane(log, options.draft, flags)
        warm = onpolicy.prompt_ids(tokenizer, [{"role": "user", "content": "Say hello."}])
        onpolicy.plain_generate(address, warm, 32)
        for task in args.tasks:
            items = eval_quality.load_task(task, args.limit.get(task))
            prompts = [onpolicy.prompt_ids(tokenizer, [{"role": "user", "content": item["prompt"]}]) for item in items]

            def answer(ids):
                start = time.perf_counter()
                output, meta = onpolicy.plain_generate(address, ids, args.max_tokens)
                return output, meta, time.perf_counter() - start

            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                answers = list(pool.map(answer, prompts))
            wall = time.perf_counter() - start
            texts = [tokenizer.decode(output, skip_special_tokens=True) for output, _, _ in answers]
            with ThreadPoolExecutor(max_workers=16) as pool:
                passed = list(pool.map(lambda pair: bool(pair[0]["check"](pair[1])), zip(items, texts)))
            with (out / f"samples-{task}.jsonl").open("w") as handle:
                for item, ids, (output, meta, seconds), text, ok in zip(items, prompts, answers, texts, passed):
                    handle.write(json.dumps({
                        "id": item["id"], "passed": ok, "output_ids": output, "wall_s": seconds,
                        "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                        "finish_reason": onpolicy.finish_type(meta), "spec_verify_ct": meta.get("spec_verify_ct"),
                        "output": text}, ensure_ascii=False) + "\n")
            tokens = sum(len(output) for output, _, _ in answers)
            print(f"{out.name} {task}: {sum(passed)}/{len(items)} passed, {tokens} tokens, "
                  f"{tokens / wall:.1f} tok/s at concurrency {args.concurrency}", flush=True)
    finally:
        bench.stop_server(process)


def sign_test(a, b):
    """Exact two-sided p-value that discordant pairs split evenly."""
    n, k = a + b, min(a, b)
    return 1.0 if not n else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(reference, rows):
    """Pass counts of two lanes over the same items: the pairs that differ and what they bound."""
    worse = sum(d["passed"] and not r["passed"] for d, r in zip(reference, rows))
    better = sum(r["passed"] and not d["passed"] for d, r in zip(reference, rows))
    n = len(rows)
    difference = (better - worse) / n
    # normal approximation for a difference of paired proportions; coarse when few pairs differ
    error = sqrt(max(better + worse - (better - worse) ** 2 / n, 0)) / n
    return {"n": n, "only_reference_passed": worse, "only_lane_passed": better,
            "sign_test_p": round(sign_test(worse, better), 4),
            "pass_rate_difference": round(difference, 5),
            "difference_lower_bound_95_one_sided": round(difference - 1.6449 * error, 5),
            "identical_answers": sum(d["output_ids"] == r["output_ids"] for d, r in zip(reference, rows))}


def compare(args):
    (args.out / "quality.json").unlink(missing_ok=True)

    def samples(lane, task):
        path = lane / f"samples-{task}.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else None

    def launch_of(lane, task):
        records = [json.loads(path.read_text()) for path in sorted(lane.glob("launch-*.json"))
                   if task in path.stem.split("-")[1:]]
        if len(records) != 1:
            raise SystemExit(f"{lane.name} {task}: {len(records)} launch records, one is needed")
        return records[0]

    def matched(name, task, rows, reference, launch, reference_launch):
        if len({r["id"] for r in rows}) != len(rows):
            raise SystemExit(f"{name} {task}: an item id repeats")
        if [r["id"] for r in rows] != [r["id"] for r in reference]:
            raise SystemExit(f"{name} {task}: other items than the lane it is compared with")
        if any(a.get("prompt_sha256") != b.get("prompt_sha256") for a, b in zip(rows, reference)
               if "prompt_sha256" in a and "prompt_sha256" in b):
            raise SystemExit(f"{name} {task}: other prompts than the lane it is compared with")
        for key in ("max_tokens", "concurrency"):
            if launch[key] != reference_launch[key]:
                raise SystemExit(f"{name} {task}: {key} {launch[key]}, the lane it is compared with has "
                                 f"{reference_launch[key]}")

    direct, lanes = args.out / "lane-ar", {}
    for lane in sorted(path for path in args.out.glob("lane-*") if path.is_dir()):
        tasks, pooled, pooled_reference = {}, [], []
        for task in TASKS:
            rows = samples(lane, task)
            if rows is None:
                continue
            if not rows:
                raise SystemExit(f"{lane.name} {task}: no samples")
            launch = launch_of(lane, task)
            tokens, seconds = sum(len(r["output_ids"]) for r in rows), sum(r["wall_s"] for r in rows)
            rounds = [r["spec_verify_ct"] for r in rows]
            entry = {"n": len(rows), "passed": sum(r["passed"] for r in rows),
                     "cut_at_token_limit": sum(r["finish_reason"] == "length" for r in rows),
                     "output_tokens": tokens, "draft": launch["draft"], "concurrency": launch["concurrency"],
                     "max_tokens": launch["max_tokens"],
                     # summed request times overlap above one request, so the rate is given at one only
                     "tok_s_per_request": round(tokens / seconds, 2) if launch["concurrency"] == 1 else None,
                     "tokens_per_verify": round(tokens / sum(rounds), 3)
                     if all(r is not None for r in rounds) and sum(rounds) else None}
            if lane != direct:
                reference = samples(direct, task)
                if reference is None:
                    raise SystemExit(f"{lane.name} {task}: lane-ar has no samples of this task")
                matched(lane.name, task, rows, reference, launch, launch_of(direct, task))
                entry["against_direct"] = {"direct_passed": sum(d["passed"] for d in reference),
                                           **paired(reference, rows)}
                pooled += rows
                pooled_reference += reference
            tasks[task] = entry
            print(f"{lane.name} {task}: {entry['passed']}/{entry['n']}, {entry['tok_s_per_request']} tok/s"
                  + (f", against direct {entry['against_direct']}" if "against_direct" in entry else ""), flush=True)
        lanes[lane.name] = {"tasks": tasks}
        if pooled:
            lanes[lane.name]["all_tasks_against_direct"] = {
                "passed": sum(r["passed"] for r in pooled),
                "direct_passed": sum(d["passed"] for d in pooled_reference), **paired(pooled_reference, pooled)}
            print(f"{lane.name} all: {lanes[lane.name]['all_tasks_against_direct']}", flush=True)
    between = []
    for first, second in args.between:
        for task in TASKS:
            a, b = samples(args.out / first, task), samples(args.out / second, task)
            if a is None or b is None:
                raise SystemExit(f"--between {first} {second}: no samples of {task}")
            matched(f"{second} against {first}", task, b, a, launch_of(args.out / second, task),
                    launch_of(args.out / first, task))
            between.append({"reference": first, "lane": second, "task": task, **paired(a, b)})
            print(f"{second} against {first} {task}: {between[-1]}", flush=True)
    report = {"scope": args.scope, "reference": "lane-ar (direct decoding)",
              "note": "tok_s_per_request is output tokens over summed request times at one request; comparable "
                      "between lanes only on the same GPU. difference_lower_bound_95_one_sided is a normal "
                      "approximation for paired pass rates (lane minus reference)",
              "lanes": lanes, "between_lanes": between}
    (args.out / "quality.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {args.out / 'quality.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("run", "compare"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="run: ax-engine-sglang checkout")
    parser.add_argument("--models", type=Path, help="run: directory with 27b-nvfp4 and 27b-dflash2")
    parser.add_argument("--lane", help="run: ar, or BLOCKxNODES for the lattice tree")
    parser.add_argument("--draft", type=Path, help="run: drafter directory (default MODELS/27b-dflash2)")
    parser.add_argument("--tag", default="", help="run: prefix of the speculative lane directory")
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    parser.add_argument("--limit", nargs="*", default=["gsm8k=500"], metavar="TASK=N", help="run: items per task")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--port", type=int, default=30560)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--kv-tokens", type=int, default=32768)
    parser.add_argument("--mem-fraction", type=float, default=0.82)
    parser.add_argument("--server-args", default="--disable-radix-cache "
                        "--attention-backend flashinfer --fp4-gemm-backend flashinfer_cutlass")
    parser.add_argument("--scope", help="compare: device, target, and what the measurement does not show")
    parser.add_argument("--between", nargs=2, action="append", default=[], metavar="LANE",
                        help="compare: also pair two lane directories (lane-...), the first as the reference")
    args = parser.parse_args()
    if args.mode == "run":
        if not (args.source and args.models and args.lane):
            parser.error("run needs --source, --models and --lane")
        args.limit = {task: int(count) for task, count in (item.split("=", 1) for item in args.limit)}
        return run(args)
    if not args.scope:
        parser.error("compare needs --scope")
    return compare(args)


if __name__ == "__main__":
    sys.exit(main())
