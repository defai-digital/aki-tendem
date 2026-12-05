"""Screen fitted affine4 experts on target equivalence and actual verifier rounds."""

import argparse
from pathlib import Path

from compact_handoff import counts
from compact_mtp import digest, requests, validate_target
from compact_pair import validate
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import DISK
from feature_distill import multilingual
from native_pair import invoke, write
from original512_affine4 import Q4

RECOVERED = "2c5b8fa09dae747604b92bc24c3473cd7f198a9b78cfa24dfcc92634a475763f"


WEIGHT_RECOVERY = "1e95b31e7d63b6e125526b38b85e5dc6361e8dd82d90262bb06d2ecef567dab2"


def screen(engine, target, bundle, fitted, output, weight_only=False):
    validate_target(target)
    for path, expected in (
        (bundle, ORIGINAL_PACKED_Q4),
        (fitted, WEIGHT_RECOVERY if weight_only else RECOVERED),
    ):
        if digest(path / "mtp.safetensors") != expected:
            raise ValueError("unexpected affine4 weights")
    panels = {
        "train": requests("train"),
        "original": requests("validation"),
        "multilingual": multilingual(),
    }
    plan = [r for group in panels.values() for r in group]
    if len(plan) != 72 or len({tuple(r["token_ids"]) for r in plan}) != len(plan):
        raise ValueError("overlapping or incomplete recovery panel")
    output.mkdir(parents=True, exist_ok=False)
    batches = {}
    for arm, args in {
        "direct": ["direct"],
        "control": [Q4, bundle],
        "recovered": [
            "weight512-affine4" if weight_only else "recovered512-affine4",
            fitted,
        ],
    }.items():
        rows = invoke(engine, target, args, plan, arm != "direct")
        if len(rows) != len(plan):
            raise ValueError("incomplete recovery response")
        for i, (request, row) in enumerate(zip(plan, rows, strict=True)):
            validate(
                row, "direct" if arm == "direct" else DISK, request["max_new_tokens"]
            )
            if (
                arm != "direct"
                and row["token_ids"] != batches["direct"][i]["token_ids"]
            ):
                raise ValueError(f"target disagreement on {arm} request {i}")
        write(output / (arm + ".json"), rows)
        batches[arm] = rows
        print(arm, flush=True)
    subsets = {}
    offset = 0
    for group, reqs in panels.items():
        by_arm = {}
        for arm in ("control", "recovered"):
            part = batches[arm][offset : offset + len(reqs)]
            by_arm[arm] = [
                sum(c) for c in zip(*(counts(row) for row in part), strict=True)
            ]
        subsets[group] = by_arm
        offset += len(reqs)
    deltas = [
        subsets[k]["control"][0] - subsets[k]["recovered"][0]
        for k in ("original", "multilingual")
    ]
    total = sum(subsets[k]["control"][0] for k in ("original", "multilingual"))
    write(
        output / "summary.json",
        {
            "engine": digest(engine),
            "subsets": subsets,
            "rounds_saved": deltas,
            "passed": min(deltas) >= 0 and 100 * sum(deltas) >= total,
            "raw_sha256": {p.name: digest(p) for p in sorted(output.glob("*.json"))},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "target", "bundle", "fitted", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--weight-only", action="store_true")
    screen(**vars(parser.parse_args()))
