"""Locate the target decisions lost or recovered by four-bit routed experts."""

import argparse
import json
from collections import Counter
from pathlib import Path

from compact_handoff import counts
from compact_mtp import HERE, digest, validate_target
from compact_prefix_attribution import replay
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from compact_rank_budget import oracle_rounds
from compact_width_attribution import attempted
from native_pair import invoke, write


def recovered_rounds(eight, four, cap, limit):
    # Keep every existing four-bit success. Correct just its specified near
    # misses when the original eight-bit draft supplies the target token.
    corrected = [
        old if old[3] == 1 and new[3] <= limit else new
        for old, new in zip(eight, four, strict=True)
    ]
    return oracle_rounds(corrected, cap, 1)


def run(engine, target, bundle, serving, rejections, output):
    validate_target(target)
    if digest(bundle / "mtp.safetensors") != ORIGINAL_PACKED_Q4:
        raise ValueError("expected original affine4 bundle")
    hashes = json.loads((HERE / "original512-affine4-results.json").read_bytes())[
        "serving"
    ]["raw_sha256"]

    def read(name):
        return archived(serving / name, hashes[name])

    plan = read("plan.json")
    direct = read("0-direct.json")
    eight = read("2-original512-prepacked.json")
    four = read("3-original512-affine4.json")
    ranks = json.loads((HERE / "compact-packed-width-ranks-results.json").read_bytes())[
        "ranks_sha256"
    ]
    q8 = archived(rejections / "ranks-512.json", ranks["512"])
    fitted = archived(rejections / "ranks-384.json", ranks["384"])
    output.mkdir(parents=True, exist_ok=False)
    q4 = invoke(
        engine, target, ["four-bit-512", bundle], [c["request"] for c in plan], True
    )
    stats = summarize(plan, direct, eight, four, q8, q4, fitted)
    write(output / "ranks-512-affine4.json", q4)
    write(
        output / "summary.json",
        {
            "scorer": digest(engine),
            "ranks_sha256": digest(output / "ranks-512-affine4.json"),
            **stats,
        },
    )


def summarize(plan, direct, eight, four, q8, q4, fitted):
    summaries = []
    for case, ref, old, new, a, b, c in zip(
        plan, direct, eight, four, q8, q4, fitted, strict=True
    ):
        cap = case["request"]["max_new_tokens"]
        for row, live in ((a, old), (b, new)):
            if replay(row, ref["token_ids"], cap) != counts(live):
                raise ValueError("precision replay differs from archived run")
        replay(c, ref["token_ids"], cap)
        x, y, z = a["anchors"], b["anchors"], c["anchors"]
        if any(
            i[:2] != j[:2] or j[:2] != k[:2] for i, j, k in zip(x, y, z, strict=True)
        ):
            raise ValueError("target prefixes differ")
        totals = Counter()
        for i in set(attempted(x, cap)) & set(attempted(y, cap)):
            old_hit, new_hit = x[i][3] == 1, y[i][3] == 1
            key = {
                (True, True): "both_correct",
                (False, True): "four_only",
                (True, False): "eight_only",
                (False, False): "both_wrong",
            }[old_hit, new_hit]
            totals[key] += 1
            if old_hit and not new_hit:
                totals["lost_in_four_top2"] += int(y[i][3] <= 2)
                totals["lost_in_four_top4"] += int(y[i][3] <= 4)
                totals["lost_also_missed_by_fitted"] += int(z[i][3] != 1)
        budgets = {"observed": counts(new)[0]}
        for limit in (2, 4, 248320):
            budgets[str(limit)] = recovered_rounds(x, y, cap, limit)
        summaries.append(
            {"id": case["id"], "counts": dict(totals), "ideal_rounds": budgets}
        )
    total = Counter()
    for s in summaries:
        total.update(s["counts"])
    return {
        "counts": dict(total),
        "ideal_rounds": {
            key: sum(s["ideal_rounds"][key] for s in summaries)
            for key in ("observed", "2", "4", "248320")
        },
        "cases": summaries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "target", "bundle", "serving", "rejections", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
