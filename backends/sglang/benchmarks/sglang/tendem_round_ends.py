#!/usr/bin/env python3
"""Where the rounds of a DFlash2 lattice tree end, by drafter and prompt family.

A round stops at the first draft position the tree does not carry the target's token for. That is one
of three things: the token is not among the drafter's top-k candidates of that position (coverage), it
is a candidate and the tree of `--nodes` rows did not select its path (selection), or every position
was accepted and the block ran out. A drafter can only be trained to move the first two, and they ask
for different training, so this counts them from `AX_LATTICE_TRACE` recordings
(`tendem_block_study.py trace`), one group of trace files per drafter.

    python benchmarks/sglang/tendem_round_ends.py --drafter public OUT/trace-stock-16x32/c*-*.jsonl \\
        --drafter tuned OUT/trace-tuned-16x32/c*-*.jsonl --nodes 32 --requests 200 --scope "..." \\
        --out round-ends.json

The tree is rebuilt offline as `tendem_scorer.tree_accept` builds it, from the plugin's score rule at
`--temp`, on the anchors each traced route visited. `oracle_tokens_per_round` is what a selector that
always took the true candidate would accept from the same candidates. Rounds cut by the end of the
output are dropped. Counts are of rounds, not of time; drafters on different text visit different
anchors, so shares compare and single rounds do not. `--requests N` refuses a drafter whose traces hold
another number of requests: a recording on a network volume can lose part of a file.
"""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tendem_scorer as scorer  # noqa: E402

NAMES = (*scorer.FAMILIES, "all")


def round_ends(paths, nodes, temp, device, position_profile=False):
    data = scorer.load(paths)
    tidx = data["tidx"]
    positions = tidx.shape[1]
    accepted = scorer.accepts(data, lambda lat, tail, history: scorer.plugin_table(lat, tail, temp),
                              [nodes], device)[0]
    oracle = scorer.oracle_accept(tidx, nodes)
    full = accepted >= positions
    failed = tidx.gather(1, accepted.clamp(max=positions - 1)[:, None])[:, 0]
    out = {}
    for index, name in enumerate(NAMES):
        rows = torch.ones_like(full) if name == "all" else data["family"] == index
        count = int(rows.sum())
        if not count:
            continue
        share = lambda mask: round(float((mask & rows).sum()) / count, 4)   # noqa: E731
        out[name] = {
            "rounds": count, "requests": int(data["request"][rows].unique().numel()),
            # a round commits its accepted drafts and the target's next token
            "tokens_per_round": round(float(accepted[rows].float().mean()) + 1, 3),
            "oracle_tokens_per_round": round(float(oracle[rows].float().mean()) + 1, 3),
            "ends_outside_candidates": share(~full & (failed < 0)),
            # Denominator remains all scorable rounds in this family, including full blocks.
            "ends_outside_candidates_first_three": share(~full & (accepted < 3) & (failed < 0)),
            "ends_candidate_not_selected": share(~full & (failed >= 0)),
            "ends_block_exhausted": share(full),
            "first_position_outside_candidates": share(tidx[:, 0] < 0),
            "recorded_tokens_per_round": round(float(data["accept"][rows].float().mean()) + 1, 3)}
        if position_profile:
            # Depth d (1-based) is reached if the preceding d-1 drafts were accepted.
            lengths = accepted[rows]
            misses = failed[rows] < 0
            out[name]["position_profile"] = {
                "rounds_reaching": [int((lengths >= i).sum()) for i in range(positions)],
                "first_rejection_outside_candidates": [int(((lengths == i) & misses).sum())
                                                       for i in range(positions)],
            }
    return {"positions": positions, "families": out}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drafter", nargs="+", action="append", required=True, metavar=("NAME", "TRACE"),
                        help="a name, then that drafter's trace files; repeat per drafter")
    parser.add_argument("--position-profile", action="store_true", help="count rounds reaching and missing each draft position")
    parser.add_argument("--nodes", type=int, default=32)
    parser.add_argument("--temp", type=float, default=1.55, help="the plugin's score temperature at launch")
    parser.add_argument("--requests", type=int, help="requests every drafter's traces must hold")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--scope", required=True, help="device, target pack and what this does not show")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    drafters = {}
    for name, *paths in args.drafter:
        if not paths:
            parser.error(f"--drafter {name} names no trace file")
        drafters[name] = {"trace_sha256": scorer.sha256(paths),
                          **round_ends(paths, args.nodes, args.temp, args.device, args.position_profile)}
        for family, row in drafters[name]["families"].items():
            print(name, family, row, flush=True)
        traced = drafters[name]["families"]["all"]["requests"]
        if args.requests is not None and traced != args.requests:
            raise SystemExit(f"{name}: traces hold {traced} requests, not {args.requests}")
    args.out.write_text(json.dumps({"scope": args.scope, "nodes": args.nodes, "temperature": args.temp,
                                    "drafters": drafters}, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
