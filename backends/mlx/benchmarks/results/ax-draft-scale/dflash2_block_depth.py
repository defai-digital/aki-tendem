#!/usr/bin/env python3
"""What a DFlash2 round commits at a block of 8 and of 16, from dense candidate traces and from served lanes.

    dflash2_block_depth.py replay --prompts P.jsonl --simulator scripts/simulate_dflash2_tree.py \\
        --trace NAME=TRACE.jsonl [--trace ...] --work DIR --output replay.json
    dflash2_block_depth.py served --lane NAME=DIR [--lane ...] [--direct DIR] \\
        [--contrast LANE BASE ...] --output served.json

`replay` reads traces recorded by `compare_dflash2.py adaptive --dflash2-candidate-trace T
--dflash2-trace-every-position` (a draft at every output position). The measured requests are the last
len(prompts) request ids below 2**40 (the server's own warm-up uses larger ids, the harness's comes first).
Each trace is split by prompt family into --work and replayed by the engine's simulator in exact mode; the
per-position profile is counted here. For draft position p (1 is the token after the anchor), over every
draft that has ground truth there:

    chain_alive  the drafter's chain is right at positions 1..p
    cover_alive  the target's token is among the candidates at positions 1..p
    top1_given   the chain is right at p, given right at 1..p-1
    cover_given  the target's token is among the candidates at p, given covered at 1..p-1

`served` reads the harness's adaptive.jsonl of each lane: tokens and verify rounds by family, streams equal
to the first lane and to direct, and for each contrast the ratio of tokens per round with a prompt bootstrap
(10,000 resamples, seed 20261202). Two routes can write different text for a prompt (a near-tie in the
target's scores falls the other way), and then their rounds are not rounds for the same tokens: the ratio
over the prompts where both lanes wrote the same stream is given next to the ratio over all.
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

FAMILIES = ("code", "math", "chat")


def named(specs):
    return dict(spec.split("=", 1) for spec in specs)


def family(prompt):
    return prompt.get("family") or prompt["id"].split("-")[0]


def split_trace(path, prompts, work, name):
    """Write the measured requests of a trace to one file per family; return the files."""
    order = []
    with open(path) as lines:
        for line in lines:
            head = line[:80]
            if '"kind":"request_start"' in head or '"kind":"commit"' in head:
                request = json.loads(line)["request"]
                if request not in order:
                    order.append(request)
    measured = sorted(request for request in order if request < 1 << 40)[-len(prompts):]
    if len(measured) != len(prompts):
        raise SystemExit(f"{name}: {len(measured)} measured requests for {len(prompts)} prompts")
    of = {request: family(prompt) for request, prompt in zip(measured, prompts)}
    parts = {fam: work / f"{name}.{fam}.jsonl" for fam in FAMILIES}
    handles = {fam: part.open("w") for fam, part in parts.items()}
    with open(path) as lines:
        for line in lines:
            start = line.index('"request":') + 10
            end = min(at for at in (line.find(",", start), line.find("}", start)) if at > 0)
            fam = of.get(int(line[start:end]))
            if fam:
                handles[fam].write(line)
    for handle in handles.values():
        handle.close()
    return parts


def positions(part):
    """Per-position counts of one family file."""
    requests = {}
    for line in open(part):
        record = json.loads(line)
        request = requests.setdefault(record["request"], {"drafts": [], "tokens": []})
        if record["kind"] == "draft":
            request["drafts"].append((len(request["tokens"]), record["candidates"], record["chain"]))
        elif record["kind"] == "commit":
            request["tokens"] += record["tokens"]
    depth = max(len(chain) for request in requests.values() for _, _, chain in request["drafts"])
    keys = ("drafts", "chain_alive", "cover_alive", "chain_before", "top1", "cover_before", "cover")
    counts = {key: [0] * depth for key in keys}
    for request in requests.values():
        for at, candidates, chain in request["drafts"]:
            chain_ok = cover_ok = True
            for p, token in enumerate(request["tokens"][at:at + depth]):
                hit, inside = chain[p] == token, token in candidates[p]
                counts["drafts"][p] += 1
                counts["chain_before"][p] += chain_ok
                counts["top1"][p] += chain_ok and hit
                counts["cover_before"][p] += cover_ok
                counts["cover"][p] += cover_ok and inside
                chain_ok, cover_ok = chain_ok and hit, cover_ok and inside
                counts["chain_alive"][p] += chain_ok
                counts["cover_alive"][p] += cover_ok
    return counts


def rates(counts):
    share = lambda num, den: [round(n / d, 4) if d else None for n, d in zip(counts[num], counts[den])]  # noqa: E731
    return {
        "drafts": counts["drafts"][0],
        "chain_alive": share("chain_alive", "drafts"),
        "cover_alive": share("cover_alive", "drafts"),
        "top1_given": share("top1", "chain_before"),
        "cover_given": share("cover", "cover_before"),
    }


def replay(args):
    prompts = [json.loads(line) for line in open(args.prompts)]
    args.work.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, trace in named(args.trace).items():
        parts = split_trace(trace, prompts, args.work, name)
        counts = {fam: positions(part) for fam, part in parts.items()}
        counts["all"] = {key: [sum(column) for column in zip(*(counts[fam][key] for fam in FAMILIES))] for key in counts["code"]}
        report[name] = {}
        for fam in (*FAMILIES, "all"):
            files = [parts[fam]] if fam != "all" else list(parts.values())
            out = subprocess.run(
                [sys.executable, args.simulator, *map(str, files), "--mode", "exact", "--rows", *map(str, args.rows),
                 "--children", *map(str, args.children), "--est", "q", "--json"],
                capture_output=True, text=True)
            if out.returncode:
                raise SystemExit(out.stderr[-2000:])
            sim = json.loads(out.stdout)
            policies = {p["policy"]: {"rounds": p["rounds"], "tokens_per_round": round(p["tokens_per_round"], 4)}
                        for p in sim["exact"]["policies"]}
            report[name][fam] = {
                "requests": sim["requests"], "tokens": sim["tokens"], "engine_check": sim["engine_check"],
                "policies": policies, "positions": rates(counts[fam]),
            }
            shown = ("chain(8)", "chain(16)", "tree(8,c4,q)", "tree(16,c4,q)", "tree(32,c4,q)", "oracle")
            print(name, fam, " ".join(f"{k}={policies[k]['tokens_per_round']:.2f}" for k in shown if k in policies), flush=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n")


def lane_rows(folder, lane="adaptive"):
    return {row["id"]: row for row in map(json.loads, open(Path(folder) / f"{lane}.jsonl"))}


def tokens_per_round(rows, ids):
    return (sum(rows[i]["performance"]["generation_token_count"] for i in ids)
            / sum(rows[i]["performance"]["mtp"]["decode_steps"] for i in ids))


def served(args):
    lanes = {name: lane_rows(folder) for name, folder in named(args.lane).items()}
    first = next(iter(lanes.values()))
    direct = lane_rows(args.direct, "direct") if args.direct else None
    report = {"lanes": {}, "contrasts": {}}
    for name, rows in lanes.items():
        report["lanes"][name] = {}
        for fam in (*FAMILIES, "all"):
            ids = [i for i in rows if fam == "all" or i.startswith(fam)]
            tokens = sum(rows[i]["performance"]["generation_token_count"] for i in ids)
            rounds = sum(rows[i]["performance"]["mtp"]["decode_steps"] for i in ids)
            entry = {
                "prompts": len(ids), "tokens": tokens, "rounds": rounds, "tokens_per_round": round(tokens / rounds, 4),
                "tok_per_s": round(tokens / sum(rows[i]["decode_seconds"] for i in ids), 2),
                "proposed": sum(rows[i]["dflash2_proposed_tokens"] for i in ids),
                "accepted": sum(rows[i]["dflash2_accepted_tokens"] for i in ids),
                "streams_equal_to_first_lane": sum(rows[i]["tokens"] == first[i]["tokens"] for i in ids),
            }
            if direct:
                entry["streams_equal_to_direct"] = sum(rows[i]["tokens"] == direct[i]["tokens"] for i in ids)
            report["lanes"][name][fam] = entry
        print(name, " | ".join(f"{fam} {e['tokens_per_round']:.2f}" for fam, e in report["lanes"][name].items()))
    if direct:
        ids = list(direct)
        report["direct"] = {"prompts": len(ids), "tok_per_s": round(
            sum(direct[i]["performance"]["generation_token_count"] for i in ids) / sum(direct[i]["decode_seconds"] for i in ids), 2)}
    for lane, base in args.contrast:
        out = report["contrasts"][f"{lane} over {base}"] = {}
        for fam in (*FAMILIES, "all"):
            ids = sorted(i for i in lanes[lane] if fam == "all" or i.startswith(fam))
            ratio = lambda chosen: tokens_per_round(lanes[lane], chosen) / tokens_per_round(lanes[base], chosen)  # noqa: E731
            rng = random.Random(20261202)
            boots = sorted(ratio([rng.choice(ids) for _ in ids]) for _ in range(10000))
            steps = lambda rows, i: rows[i]["performance"]["mtp"]["decode_steps"]  # noqa: E731
            same = [i for i in ids if lanes[lane][i]["tokens"] == lanes[base][i]["tokens"]]
            out[fam] = {
                "tokens_per_round_ratio": round(ratio(ids), 4), "interval_95": [round(boots[250], 4), round(boots[9749], 4)],
                "prompts_same_stream": len(same), "ratio_on_same_stream": round(ratio(same), 4) if same else None,
                "prompts_fewer_rounds": sum(steps(lanes[lane], i) < steps(lanes[base], i) for i in ids),
                "prompts_more_rounds": sum(steps(lanes[lane], i) > steps(lanes[base], i) for i in ids),
                "prompts": len(ids),
            }
        print(f"{lane} over {base}", " | ".join(
            f"{fam} x{e['tokens_per_round_ratio']:.3f} ({e['interval_95'][0]:.3f}-{e['interval_95'][1]:.3f}), "
            f"same stream x{e['ratio_on_same_stream']:.3f} on {e['prompts_same_stream']}" for fam, e in out.items()))
    args.output.write_text(json.dumps(report, indent=1) + "\n")


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
commands = parser.add_subparsers(dest="command", required=True)
sub = commands.add_parser("replay")
sub.add_argument("--prompts", type=Path, required=True)
sub.add_argument("--simulator", type=Path, required=True)
sub.add_argument("--trace", action="append", required=True, metavar="NAME=TRACE")
sub.add_argument("--work", type=Path, required=True, help="directory for the per-family trace files")
sub.add_argument("--rows", type=int, nargs="+", default=[8, 12, 16, 24, 32])
sub.add_argument("--children", type=int, nargs="+", default=[4, 16])
sub.add_argument("--output", type=Path, required=True)
sub.set_defaults(run=replay)
sub = commands.add_parser("served")
sub.add_argument("--lane", action="append", required=True, metavar="NAME=DIR")
sub.add_argument("--direct", type=Path)
sub.add_argument("--contrast", nargs=2, action="append", default=[], metavar=("LANE", "BASE"))
sub.add_argument("--output", type=Path, required=True)
sub.set_defaults(run=served)
args = parser.parse_args()
args.run(args)
