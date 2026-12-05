#!/usr/bin/env python3
"""One-request DFlash2 tree with draft blocks longer than 16: speed lanes and lattice traces.

The measured tree route drafts a 16-token block. On an RTX PRO 6000 a third of the code rounds of
a 32-node tree accept the whole block, so the block length caps them. This driver serves the lattice
tree with `--speculative-num-draft-tokens BLOCK` and `FC1_TREE_N NODES` for each `BLOCKxNODES` lane.

    python benchmarks/sglang/tendem_block_study.py speed --source SRC --models M --ids ids200.json \\
        --out OUT --lanes 16x32 24x32 32x32 16x64 24x64 32x64
    python benchmarks/sglang/tendem_block_study.py trace --source SRC --models M --ids ids200.json \\
        --out OUT --lanes 32x64

`speed` runs every prompt at one request, `--passes` times, and saves the output ids
(`lane-<tag><name>/passes.json`). `--draft DIR --tag NAME-` serves another drafter under its own name.
`trace` adds `AX_LATTICE_TRACE` and renames the recording per prompt family; its rate is diagnostic.
Greedy outputs can differ between lanes on NVFP4 near-ties, as in the tree-width study.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from tendem_prompts import digest
import tendem_quant_check as quant_check


def launch(args, ab, block, nodes, extra_env):
    import tree_width_study as study
    env = {**study.BTREE_ENV, "FC1_DRAFT_BLOCK": str(block), "FC1_TREE_N": str(nodes), **args.server_env, **extra_env}
    widths = [w for w in (16, 8) if w <= block]
    options = SimpleNamespace(
        target=args.models / "27b-nvfp4", draft=args.draft or args.models / "27b-dflash2", port=args.port,
        slots=args.slots,
        kv_tokens=args.kv_tokens, mem_fraction_static=args.mem_fraction, widths=widths, table="1:16,4:8",
        schedule="16x31,8x1", adaptive_env={}, server_args=args.server_args.split(), env=env)
    command, flags = ab.launch(options, f"w{widths[0]}")      # the chain width cannot exceed the block
    command[command.index("--speculative-num-draft-tokens") + 1] = str(block)
    return options, command, flags


def identified_pass(bench, url, prompts, length):
    """Bind the digest to the same input and response at dispatch, outside request timing."""
    requests = [(ids, digest(ids)) for ids in prompts]

    def generate(request):
        ids, prompt_id = request
        row = bench.generate(url, ids, length, True)
        return {**row, "prompt_id": prompt_id}

    with ThreadPoolExecutor(max_workers=1) as pool:
        start = time.perf_counter()
        rows = list(pool.map(generate, requests))
        elapsed = time.perf_counter() - start
    return bench.summarize_pass(rows, elapsed, 1, length, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("speed", "trace"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lanes", nargs="+", required=True, metavar="BLOCKxNODES")
    parser.add_argument("--draft", type=Path, help="drafter directory (default MODELS/27b-dflash2)")
    parser.add_argument("--tag", default="", help="prefix of the lane directories, to keep drafters apart")
    parser.add_argument("--passes", type=int, default=1, help="speed: timed passes over the prompts per lane")
    parser.add_argument("--port", type=int, default=30540)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--kv-tokens", type=int, default=32768)
    parser.add_argument("--mem-fraction", type=float, default=0.82)
    parser.add_argument("--output-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=200, help="maximum prompts per family in each pass")
    parser.add_argument("--server-env", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--server-args", default="--disable-radix-cache "
                        "--attention-backend flashinfer --fp4-gemm-backend flashinfer_cutlass")
    args = parser.parse_args()
    if min(args.passes, args.limit, args.output_tokens) < 1:
        parser.error("passes, limit and output tokens must be positive")
    args.server_env = dict(item.split("=", 1) for item in args.server_env)
    sys.path.insert(0, str(args.source / "benchmarks/sglang"))
    import ab_adaptive_width as ab
    import bench_27b_nvfp4 as bench
    import tree_width_study as study

    prompt_ids = json.loads(args.ids.read_text())
    prompt_sha = digest(prompt_ids)
    groups = study.families(prompt_ids, args.models / "27b-nvfp4")
    family_prompt_ids = {f: [digest(ids) for ids in rows[:args.limit]] for f, rows in groups.items()}
    if len(set(map(tuple, prompt_ids))) != len(prompt_ids):
        parser.error("duplicate tokenized prompts in the input panel")
    args.out.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}"
    for lane in args.lanes:
        block, nodes = (int(part) for part in lane.split("x"))
        out = args.out / f"{'trace' if args.mode == 'trace' else 'lane'}-{args.tag}{lane}"
        out.mkdir(parents=True, exist_ok=False)
        live = out / "live.jsonl"
        extra = {"AX_LATTICE_TRACE": str(live)} if args.mode == "trace" else {}
        options, command, flags = launch(args, ab, block, nodes, extra)
        bench.write_json(out / "launch.json", {"command": command, "flags": flags, "block": block, "nodes": nodes,
                                               "draft": str(options.draft), "prompt_sha256": prompt_sha,
                                               "family_counts": {f: len(rows[:args.limit]) for f, rows in groups.items()},
                                               "family_prompt_ids": family_prompt_ids,
                                               "passes": args.passes if args.mode == "speed" else 1,
                                               "output_tokens": args.output_tokens, "mode": args.mode})
        process, _ = study.serve(bench, command, flags, "FC1_DFLASH_TREE", options.target, args.port, out / "server.log")
        try:
            if quant_check.expected(args.server_env):
                quant_check.require(out / "server.log")
            bench.run_pass(url, groups["chat"][-8:], min(8, args.slots), 32, True)
            live.unlink(missing_ok=True)
            passes = []
            for repeat in range(1 if args.mode == "trace" else args.passes):
                for family, prompts in groups.items():
                    result = identified_pass(bench, url, prompts[:args.limit], args.output_tokens)
                    if args.mode == "trace":
                        live.rename(out / f"c1-{family}.jsonl")
                    passes.append({**result, "family": family, "repeat": repeat})
                    bench.write_json(out / "passes.json", passes)
                    note = " (diagnostic, synchronized)" if args.mode == "trace" else ""
                    print(f"{args.mode} {args.tag}{lane} {family} #{repeat}: "
                          f"{result['output_tokens'] / result['wall_s']:.1f} tok/s, "
                          f"{result['tokens_per_verify']:.2f} tokens/verify{note}", flush=True)
                done = [p for p in passes if p["repeat"] == repeat]
                rate = sum(p["output_tokens"] for p in done) / sum(p["wall_s"] for p in done)
                print(f"{args.mode} {args.tag}{lane} all #{repeat}: {rate:.1f} tok/s", flush=True)
        finally:
            bench.stop_server(process)


if __name__ == "__main__":
    main()
