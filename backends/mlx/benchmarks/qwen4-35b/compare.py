"""Compare three greedy holdout runs on identical tokenized prompts and target index."""

import argparse
import json
import math
from pathlib import Path

from calibrate import PARENT, digest
from panel import split_prompts


def counts(run):
    rows = run["decisions"]
    misses = [r for r in rows if r["proposal"] != r["gold"]]
    selector_saved = sum(
        r["gold"] == r["proposal"] and r["gold"] != r["ids"][0] for r in rows
    )
    selector_lost = sum(r["gold"] == r["ids"][0] for r in misses)
    second = 0
    for row in misses:
        if row["gold"] in row["ids"]:
            scores = [u + e for u, e in zip(row["unary"], row["edge"], strict=True)]
            gold_score = scores[row["ids"].index(row["gold"])]
            second += sum(s > gold_score for s in scores) == 1
    return {
        "selector_saved_on_observed_path": selector_saved,
        "selector_lost_on_observed_path": selector_lost,
        "covered_gold_rank_two": second,
        "early_rejections": sum(r["slot"] < 3 for r in misses),
        "tokens": len(run["token_ids"]),
        "rounds": run["dflash2"]["rounds"],
        "compared": len(rows),
        "accepted": len(rows) - len(misses),
        "missing_top16": sum(r["gold"] not in r["ids"] for r in misses),
        "missed_in_top16": sum(r["gold"] in r["ids"] for r in misses),
    }


def first_slot_error(parent, candidate, scale):
    # The prompt, initial target anchor and predecessor coincide before either draft makes a choice.
    if not parent["decisions"] or not candidate["decisions"]:
        return None
    p, c = parent["decisions"][0], candidate["decisions"][0]
    if p["slot"] != 0 or c["slot"] != 0 or p["gold"] != c["gold"]:
        raise ValueError("initial target decision differs")
    if p["ids"] != c["ids"] or p["unary"] != c["unary"]:
        raise ValueError("selector calibration changed initial unary candidates")
    expected = [
        (scale if isinstance(scale, (int, float)) else scale[token]) * edge
        for token, edge in zip(p["ids"], p["edge"], strict=True)
    ]
    delta = math.dist(c["edge"], expected)
    denom = math.hypot(*expected)
    return {"edge_l2_error": delta, "scaled_parent_edge_l2": denom}


def compare(parent, candidate, direct, receipt, *, split="holdout", token_scales=None):
    panels = (parent, candidate, direct)
    if {p["split"] for p in panels} != {split} or len(
        {p["target_index_sha256"] for p in panels}
    ) != 1:
        raise ValueError("expected the same holdout target")
    if len({p["engine_sha256"] for p in panels}) != 1:
        raise ValueError("expected the same holdout engine")
    if [p["draft_sha256"] for p in panels] != [
        PARENT,
        receipt["candidate_sha256"],
        None,
    ]:
        raise ValueError("wrong holdout checkpoint")
    prompts = split_prompts(
        json.loads(Path(__file__).with_name("prompts.json").read_text()), split
    )
    cases = []
    for prompt, p, c, d in zip(prompts, *(x["runs"] for x in panels), strict=True):
        if not (
            prompt == p["prompt"] == c["prompt"] == d["prompt"]
            and p["prompt_ids"] == c["prompt_ids"] == d["prompt_ids"]
        ):
            raise ValueError("prompt mismatch")
        cases.append(
            {
                "prompt": prompt,
                "parent": counts(p),
                "candidate": counts(c),
                "first_slot": first_slot_error(
                    p, c, receipt["scale"] if token_scales is None else token_scales
                ),
                "parent_matches_direct": p["token_ids"] == d["token_ids"],
                "candidate_matches_direct": c["token_ids"] == d["token_ids"],
            }
        )
    totals = {
        lane: {k: sum(r[lane][k] for r in cases) for k in cases[0][lane]}
        for lane in ("parent", "candidate")
    }
    return {
        "cases": cases,
        "totals": totals,
        "target_index_sha256": direct["target_index_sha256"],
        "engine_sha256": direct["engine_sha256"],
        "calibration": receipt,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "candidate", "direct", "receipt"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = vars(parser.parse_args())
    result = compare(**{k: json.loads(v.read_text()) for k, v in args.items()})
    result["input_sha256"] = {k: digest(v) for k, v in args.items()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
