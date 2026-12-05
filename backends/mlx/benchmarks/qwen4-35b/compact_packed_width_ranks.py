"""Attribute native MTP rejections to the two deployed expert widths."""

import argparse
import json
from collections import Counter
from pathlib import Path

from compact_handoff import counts
from compact_mtp import HERE, digest, validate_target
from compact_prefix_attribution import replay
from compact_prepack import ORIGINAL_PACKED
from compact_prepacked_study import DISK_WEIGHT, archived
from compact_rank_budget import oracle_rounds
from compact_width_attribution import attempted
from native_pair import invoke, write

WIDTHS = ("384", "512")


def paired_case(rows, direct, counters, cap):
    anchors = {k: rows[k]["anchors"] for k in WIDTHS}
    positions = {}
    for k in WIDTHS:
        if replay(rows[k], direct, cap) != counters[k]:
            raise ValueError(f"width {k} disagrees with its live schedule")
        positions[k] = set(attempted(anchors[k], cap))
    small, full = anchors.values()
    if rows["384"]["first"] != rows["512"]["first"] or any(
        a[:2] != b[:2] for a, b in zip(small, full, strict=True)
    ):
        raise ValueError("target histories differ between widths")

    groups = {
        **positions,
        "both_attempted": positions["384"] & positions["512"],
    }
    transitions = {}
    for name, offsets in groups.items():
        totals = Counter()
        for i in offsets:
            a, b = small[i], full[i]
            if a[3] == 1 and b[3] == 1:
                totals["both_correct"] += 1
            elif a[3] == 1:
                totals["only_384_correct"] += 1
            elif b[3] == 1:
                totals["only_512_correct"] += 1
            else:
                totals["same_wrong" if a[2] == b[2] else "different_wrong"] += 1
                if min(a[3], b[3]) <= 2:
                    totals["shared_miss_in_either_top2"] += 1
                if min(a[3], b[3]) <= 4:
                    totals["shared_miss_in_either_top4"] += 1
        transitions[name] = dict(totals)

    first = {}
    for k in WIDTHS:
        i = next((i for i in sorted(positions[k]) if anchors[k][i][3] > 1), None)
        first[k] = (
            None
            if i is None
            else {
                "anchor_offset": i,
                "expected": small[i][1],
                "attempted_by_both": i in groups["both_attempted"],
                "draft": {w: anchors[w][i][2] for w in WIDTHS},
                "rank": {w: anchors[w][i][3] for w in WIDTHS},
            }
        )

    # A free selector can accept either head's top-one proposal at each newly
    # reached anchor. Recompute the next anchor after every oracle decision.
    union = [a if a[3] <= b[3] else b for a, b in zip(small, full, strict=True)]
    rounds = {k: counters[k][0] for k in WIDTHS}
    rounds["ideal_union"] = oracle_rounds(union, cap, 1)
    return {"first_rejection": first, "transitions": transitions, "rounds": rounds}


def run(engine, target, fitted, original, reference, output):
    validate_target(target)
    provenance = json.loads(
        (HERE / "compact-diagonal-readout-results.json").read_bytes()
    )["distinct"]["raw_sha256"]

    def read(name):
        return archived(reference / name, provenance[name])

    cases = read("plan.json")
    direct = read("0-direct.json")
    live = {
        "384": read("1-compact-width384-prepacked.json"),
        "512": read("2-original512-prepacked.json"),
    }
    weights = {
        k: digest(p / "mtp.safetensors")
        for k, p in zip(WIDTHS, (fitted, original), strict=True)
    }
    if weights != {"384": DISK_WEIGHT, "512": ORIGINAL_PACKED}:
        raise ValueError("unexpected packed MTP")
    output.mkdir(parents=True, exist_ok=False)
    batches = {}
    for k, p in zip(WIDTHS, (fitted, original), strict=True):
        batches[k] = invoke(
            engine,
            target,
            [f"prepacked{k}-affine4", p],
            [c["request"] for c in cases],
            True,
        )
        write(output / f"ranks-{k}.json", batches[k])
    results = {}
    for case, ref, a, b, x, y in zip(
        cases, direct, *batches.values(), *live.values(), strict=True
    ):
        if x["token_ids"] != ref["token_ids"] or y["token_ids"] != ref["token_ids"]:
            raise ValueError("archived or replayed target tokens differ")
        results[case["id"]] = paired_case(
            {"384": a, "512": b},
            ref["token_ids"],
            {"384": counts(x), "512": counts(y)},
            case["request"]["max_new_tokens"],
        )
    totals = {}
    for group in ("384", "512", "both_attempted"):
        total = Counter()
        for result in results.values():
            total.update(result["transitions"][group])
        totals[group] = dict(total)
    write(
        output / "summary.json",
        {
            "scorer_sha256": digest(engine),
            "weights": weights,
            "ranks_sha256": {k: digest(output / f"ranks-{k}.json") for k in WIDTHS},
            "reference": {
                n: provenance[n]
                for n in (
                    "plan.json",
                    "0-direct.json",
                    "1-compact-width384-prepacked.json",
                    "2-original512-prepacked.json",
                )
            },
            "cases": results,
            "transitions": totals,
            "rounds": {
                k: sum(r["rounds"][k] for r in results.values())
                for k in (*WIDTHS, "ideal_union")
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "target", "fitted", "original", "reference", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    run(**vars(parser.parse_args()))
