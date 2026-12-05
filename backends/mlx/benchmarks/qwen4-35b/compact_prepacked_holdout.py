"""Validate the published prepacked native MTP against direct and archived startup packing."""

import argparse
import json
from pathlib import Path

from compact_mtp import HERE, digest, validate_target
from compact_prepacked_study import DISK, DISK_WEIGHT, archived
from compact_readout import stage
from compact_width_holdout import compare_topics, holdout_inputs
from native_pair import write


def run(engine, target, bundle, direct, reference, output):
    validate_target(target)
    if digest(bundle / "mtp.safetensors") != DISK_WEIGHT:
        raise ValueError("expected the v0.3.9 checkpoint")
    rows, ids, source = holdout_inputs(direct)
    golden = archived(
        reference, "1959888110b83531e6b3d4bb222aa85f6fb98a12ddd6ed385bff86b3ccb1d762"
    )
    output.mkdir(parents=True, exist_ok=True)
    routes = ("direct", DISK)
    serving = stage(
        engine,
        target,
        bundle,
        output / "serving",
        rows,
        routes,
        {DISK: bundle},
        ids,
        digest(HERE / "compact-prepacked-holdout.md"),
    )
    totals = []
    for i in (1, 2):
        batch = json.loads((output / "serving" / f"{i}-{DISK}.json").read_bytes())
        for actual, expected, stream in zip(batch, golden, ids, strict=True):
            if expected["token_ids"] != stream or any(
                actual["stats"][k] != expected["stats"][k]
                for k in ("rounds", "accepted", "proposed")
            ):
                raise ValueError(
                    "downloaded model diverged from the startup packing reference"
                )
        totals.append(
            {
                "request_ms": sum(r["elapsed_ns"] for r in batch) / 1e6,
                "draft_ms": sum(r["stats"]["draft_us"] for r in batch) / 1e3,
                "verify_ms": sum(r["stats"]["verify_us"] for r in batch) / 1e3,
            }
        )
    topics = compare_topics(output, routes, rows, ids, "direct", DISK)
    write(
        output / "summary.json",
        {
            "weight": DISK_WEIGHT,
            "direct_reference": source["direct"],
            "reference_sha256": digest(reference),
            "topics": topics,
            "timed_phases_by_launch": totals,
            "serving": serving,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "target", "bundle", "direct", "reference", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    run(**vars(parser.parse_args()))
