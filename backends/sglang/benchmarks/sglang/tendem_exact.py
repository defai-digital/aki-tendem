#!/usr/bin/env python3
"""Exact-output gate: does a served route emit the token stream of direct decoding?

The speed lanes of `tree_width_study.py` make no exact-output claim (13 to 21 of 200 requests equal
direct decoding on NVFP4). ax-engine-sglang's parity path does: `AX_NVFP4_VERIFY_PARITY=1` runs
row-count-invariant kernels, and `AX_QUALITY_PROFILE=verified` starts that path only on a GPU with a
recorded measurement (RTX PRO 6000, ten distinct prompts). This driver serves direct decoding (`ar`)
and the width-eight DFlash2 chain (`chain8`) on that path, sends the same tokenized prompts at each
concurrency, and counts the requests whose ids equal direct decoding alone (`ar`, first pass at concurrency 1).

    python benchmarks/sglang/tendem_exact.py run --source SRC --models M --ids ids200.json --out OUT \\
        --profile verified --lanes ar chain8 --concurrency 1 8 --output-tokens 256
    python benchmarks/sglang/tendem_exact.py compare --out OUT --scope "..."

`--max-prefill-tokens 1` makes the server prefill one prompt per batch: on RTX PRO 6000 the streams that
differed at concurrency 8 all had prompts above 128 tokens and most requests there were prefilled several
to a batch. `--profile parity` sets AX_NVFP4_VERIFY_PARITY=1 without the qualification check, to measure a GPU
that has no row yet. `--draft DIR --tag NAME-` serves another drafter under its own lane name; the
reference stays `lane-ar`. `compare` writes OUT/exact.json and exits 1 unless every request of every
lane and pass equals the reference; it refuses to report when a lane named by `--require` has no pass
at one of the `--concurrency` values.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def run(args):
    sys.path.insert(0, str(args.source / "benchmarks/sglang"))
    import bench_27b_nvfp4 as bench
    import tendem_quant_check as quant_check
    import tree_width_study as study

    prompts = json.loads(args.ids.read_text())[:args.limit]
    if not prompts or min(args.output_tokens, args.repeat, args.limit, *args.concurrency) < 1:
        raise ValueError("exact run needs prompts and positive token, repeat, limit and concurrency counts")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "exact.json").unlink(missing_ok=True)
    url = f"http://127.0.0.1:{args.port}"
    lanes = {lane: args.out / f"lane-{'' if lane == 'ar' else args.tag}{lane}" for lane in args.lanes}
    for out in lanes.values():
        (out / "passes.json").unlink(missing_ok=True)
    for lane, out in lanes.items():
        out.mkdir(parents=True, exist_ok=True)
        options = SimpleNamespace(
            target=args.models / "27b-nvfp4", draft=args.draft or args.models / "27b-dflash2", port=args.port,
            slots=args.slots, context_length=args.context_length, kv_tokens=args.kv_tokens,
            verified_profile=args.profile == "verified", verify_parity=args.profile == "parity",
            mem_fraction_static=args.mem_fraction)
        command, flags, algorithm = bench.launch_config(options, lane)
        if args.max_prefill_tokens is not None:
            command = [*command, "--max-prefill-tokens", str(args.max_prefill_tokens)]
        bench.write_json(out / "launch.json", {"command": command, "flags": flags, "profile": args.profile,
                                               "max_prefill_tokens": args.max_prefill_tokens,
                                               "draft": str(options.draft) if algorithm else None})
        process, _ = study.serve(bench, command, flags, algorithm, options.target, args.port, out / "server.log")
        try:
            if algorithm is not None:
                quant_check.check_lane(out / "server.log", options.draft, flags)
            bench.run_pass(url, prompts[-8:], min(8, args.slots), 32, algorithm is not None)
            passes = []
            for concurrency in args.concurrency:
                for repeat in range(args.repeat):
                    result = study.strip(bench.run_pass(url, prompts, concurrency, args.output_tokens,
                                                        algorithm is not None))
                    passes.append({**result, "repeat": repeat})
                    verify = f", {result['tokens_per_verify']:.2f} tokens/verify" if result["tokens_per_verify"] else ""
                    print(f"{out.name} C{concurrency} #{repeat}: "
                          f"{result['output_tokens'] / result['wall_s']:.1f} tok/s{verify}", flush=True)
            bench.write_json(out / "passes.json", passes)
        finally:
            bench.stop_server(process)


def first_difference(a, b):
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    return None if len(a) == len(b) else min(len(a), len(b))


def families(args):
    """The family of each prompt, by the rule of `tree_width_study.families`."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.models / "27b-nvfp4")
    texts = [tokenizer.decode(ids) for ids in json.loads(args.ids.read_text())[:args.limit]]
    return ["code" if "Complete the following Python function" in text
            else "math" if "Solve the problem step by step" in text else "chat" for text in texts]


def compare(args):
    (args.out / "exact.json").unlink(missing_ok=True)
    reference_passes = [entry for entry in json.loads((args.out / "lane-ar" / "passes.json").read_text())
                        if entry["concurrency"] == 1]
    if not reference_passes:
        raise SystemExit("lane-ar has no pass at concurrency 1 to serve as the reference")
    reference = [row["output_ids"] for row in reference_passes[0]["rows"]]
    if not reference or not all(reference):
        raise SystemExit("the reference holds an empty stream")
    lanes, failed = {}, False
    for name in args.require:
        path = args.out / f"lane-{name}" / "passes.json"
        measured = {entry["concurrency"] for entry in json.loads(path.read_text())} if path.exists() else set()
        if not set(args.concurrency) <= measured:
            raise SystemExit(f"lane-{name}: no pass at concurrency {sorted(set(args.concurrency) - measured)}")
    for lane in sorted(p for p in args.out.glob("lane-*") if (p / "passes.json").exists()):
        rows = []
        for entry in json.loads((lane / "passes.json").read_text()):
            ids = [row["output_ids"] for row in entry["rows"]]
            if len(ids) != len(reference):
                raise SystemExit(f"{lane.name}: {len(ids)} requests, the reference has {len(reference)}")
            differences = {i: first_difference(a, b) for i, (a, b) in enumerate(zip(ids, reference)) if a != b}
            failed |= bool(differences)
            rows.append({
                "concurrency": entry["concurrency"], "repeat": entry.get("repeat", 0),
                "exact": f"{len(ids) - len(differences)}/{len(ids)}",
                "first_difference_by_request": differences,
                "tok_s": round(entry["output_tokens"] / entry["wall_s"], 2),
                "tokens_per_verify": entry.get("tokens_per_verify"),
                # with equal streams the rounds a drafter needs are a count, free of timing noise
                "verify_rounds_by_request": [row.get("spec_verify_ct") for row in entry["rows"]],
                "output_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()})
            print(f"{lane.name} C{entry['concurrency']} #{entry.get('repeat', 0)}: exact {rows[-1]['exact']}, "
                  f"{rows[-1]['tok_s']} tok/s", flush=True)
        launch = json.loads((lane / "launch.json").read_text())
        lanes[lane.name] = {"profile": launch.get("profile"), "draft": launch.get("draft"),
                            "max_prefill_tokens": launch.get("max_prefill_tokens"), "passes": rows}
    report = {"scope": args.scope, "reference": "lane-ar, first pass at concurrency 1",
              "requests": len(reference),
              **({"family_by_request": families(args)} if args.ids and args.models else {}), "output_tokens": sorted({len(ids) for ids in reference}),
              "reference_output_ids_sha256": hashlib.sha256(json.dumps(reference).encode()).hexdigest(),
              "all_exact": not failed, "lanes": lanes}
    (args.out / "exact.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {args.out / 'exact.json'}: all_exact={not failed}")
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("run", "compare"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="run: ax-engine-sglang checkout")
    parser.add_argument("--models", type=Path, help="run: directory with 27b-nvfp4 and 27b-dflash2; "
                        "compare: with --ids, records each prompt's family")
    parser.add_argument("--ids", type=Path, help="run: tokenized prompts")
    parser.add_argument("--profile", choices=("verified", "parity"), default="verified")
    parser.add_argument("--lanes", nargs="+", default=["ar", "chain8"], choices=("ar", "chain8"))
    parser.add_argument("--draft", type=Path, help="run: drafter directory (default MODELS/27b-dflash2)")
    parser.add_argument("--tag", default="", help="run: prefix of the speculative lane directories")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--repeat", type=int, default=1, help="run: passes per concurrency")
    parser.add_argument("--output-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--kv-tokens", type=int, default=32768)
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--mem-fraction", type=float, default=0.90)
    parser.add_argument("--max-prefill-tokens", type=int,
                        help="run: server prefill budget; 1 admits one prompt per prefill batch")
    parser.add_argument("--port", type=int, default=30550)
    parser.add_argument("--require", nargs="+", default=["ar", "chain8"],
                        help="compare: lanes that must hold a pass at every --concurrency")
    parser.add_argument("--scope", help="compare: device, target, and what the measurement does not show")
    args = parser.parse_args()
    if args.mode == "run":
        if not (args.source and args.models and args.ids):
            parser.error("run needs --source, --models and --ids")
        return run(args)
    if not args.scope:
        parser.error("compare needs --scope")
    return compare(args)


if __name__ == "__main__":
    sys.exit(main())
