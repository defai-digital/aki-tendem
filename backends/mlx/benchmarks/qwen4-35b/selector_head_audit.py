"""Compare ranked-head rejections with the public full head at matched round positions."""

import argparse
import json
from collections import Counter
from pathlib import Path

from calibrate import PARENT, digest
from fit_evolution_selector import HERE, aligned_run, check_artifacts, trace
from fit_ranked_head import check_parent
from panel import shadow_top32
from selector_ablation import checked_runs
from selector_gap import panel_items, request_digest, tokenize_panel
from selector_scale import HOLDOUT, HOLDOUT_SHA, SOURCES_SHA
from shortlist_results import jsonl


def capture(args, requests):
    check_parent(args.public)
    args.output.mkdir()
    receipt = {
        "split_sha256": HOLDOUT_SHA,
        "engine_sha256": digest(args.engine),
        "requests_sha256": request_digest(requests),
        "draft_sha256": PARENT,
        "stock": trace(args, "stock", requests, args.public),
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def matched_counts(released, public):
    counts = Counter(
        public_reached=len(public),
        public_only_reached=len(public.keys() - released.keys()),
        released_only_reached=len(released.keys() - public.keys()),
        public_misses=sum(r["proposal"] != r["gold"] for r in public.values()),
    )
    for key, r in released.items():
        top = shadow_top32(r)
        miss = r["proposal"] != r["gold"]
        outside = r["gold"] not in top
        counts["released_reached"] += 1
        counts["released_misses"] += miss
        counts["released_accepted_over_unary"] += not miss and top[0] != r["gold"]
        counts["released_rejected_unary_winner"] += miss and top[0] == r["gold"]
        counts["released_outside32"] += outside
        if key not in public:
            continue
        p = public[key]
        if r["gold"] != p["gold"] or r["transition"] != p["transition"]:
            raise ValueError("target or selector transition differs at a common slot")
        full = shadow_top32(p)
        counts["matched_reached"] += 1
        counts["matched_misses"] += miss
        counts["matched_outside32"] += outside
        counts["outside32_in_public16"] += outside and r["gold"] in full[:16]
        counts["outside32_in_public17_32"] += outside and r["gold"] in full[16:]
        counts["outside32_in_neither"] += outside and r["gold"] not in full
        counts["matched_misses_accepted_by_public"] += (
            miss and p["gold"] == p["proposal"]
        )
        counts["matched_correct_lost_by_public"] += (
            not miss and p["gold"] != p["proposal"]
        )
    return counts


def compare(args, requests):
    released, rec = checked_runs(args.scale, {"holdout": requests}, SOURCES_SHA)
    reference = json.loads((HERE / "selector-scale-results.json").read_text())
    stock, other = checked_runs(args.stock, {"stock": requests}, HOLDOUT_SHA)
    if (
        rec != reference["receipts"][-1]
        or rec["requests_sha256"]["holdout"] != request_digest(requests)
        or other["requests_sha256"] != request_digest(requests)
        or other["engine_sha256"] != rec["engine_sha256"]
        or other["draft_sha256"] != PARENT
    ):
        raise ValueError("unmatched capture identities")
    domains = json.loads(HOLDOUT.read_text())
    totals = {k: Counter() for k in domains}
    cases = []
    for (domain, i, _), req, r, p, r_out, p_out in zip(
        panel_items(domains),
        requests,
        released["holdout"],
        stock["stock"],
        jsonl(args.scale / "holdout.jsonl"),
        jsonl(args.stock / "stock.jsonl"),
        strict=True,
    ):
        tokens = r_out["token_ids"]
        if tokens != p_out["token_ids"]:
            raise ValueError("target streams differ")
        counts = matched_counts(
            *(aligned_run(run, tokens, req["max_new_tokens"]) for run in (r, p))
        )
        totals[domain].update(counts)
        cases.append({"domain": domain, "index": i, "counts": counts})
    result = {
        "scope": "Matched verified round anchors and slots on the 24-prompt selector-scale holdout on M2 Ultra.",
        "released_capture": rec,
        "public_capture": other,
        "by_domain": totals,
        "prompts": cases,
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, fields in (
        ("capture", ("engine", "public")),
        ("compare", ("scale", "stock")),
    ):
        sub = commands.add_parser(command)
        for field in ("target", "base", "output", *fields):
            sub.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args()
    check_artifacts(args)
    requests = tokenize_panel(args.target, HOLDOUT, HOLDOUT_SHA)
    {"capture": capture, "compare": compare}[args.command](args, requests)
