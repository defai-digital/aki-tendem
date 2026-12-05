"""Measure the full-width Qwen MTP at two expert precisions on identical requests."""

import argparse
import json
import math
from pathlib import Path

from compact_mtp import HERE, digest, validate_target
from compact_prepack import DISK_WEIGHT, ORIGINAL_PACKED, ORIGINAL_PACKED_Q4
from compact_prepacked_study import DISK, archived
from original512_prepacked import ORIGINAL, measure

Q4 = "original512-affine4"


def qualifies(report):
    p = report["panels"]["distinct"]["comparisons"]
    footprint = report["peak_footprint_bytes"]
    gains = [p[Q4 + "_vs_" + arm]["pct"] for arm in (DISK, ORIGINAL)]
    return (
        all(math.isfinite(x) for x in gains)
        and gains[0] > 0
        and gains[1] >= -2
        and max(footprint[Q4]) < max(footprint[DISK])
    )


def run(engine, target, fitted, original, four_bit, reference, output, screen=None):
    validate_target(target)
    for path, sha in (
        (fitted, DISK_WEIGHT),
        (original, ORIGINAL_PACKED),
        (four_bit, ORIGINAL_PACKED_Q4),
    ):
        if digest(path / "mtp.safetensors") != sha:
            raise ValueError("unexpected native MTP sidecar")
    if screen is None:
        checks = json.loads(
            (HERE / "compact-diagonal-readout-results.json").read_bytes()
        )["distinct"]["raw_sha256"]
    else:
        report = json.loads(screen.read_bytes())
        if report["engine"] != digest(engine) or not qualifies(report):
            raise ValueError("different engine or failed precision screen")
        checks = archived(
            reference / "summary.json",
            "8cd9a49542a4f6edd2754ca33d89906cd8a8d5df357581dcc9c7048e45922ee6",
        )["raw_sha256"]

    def read(name):
        return archived(reference / name, checks[name])

    commands = {
        "direct": ["direct"],
        DISK: [DISK, fitted],
        ORIGINAL: [ORIGINAL, original],
        Q4: [Q4, four_bit],
    }
    plan = read("plan.json")
    direct = read("0-direct.json")
    controls = {
        DISK: read("1-compact-width384-prepacked.json"),
        ORIGINAL: read("2-original512-prepacked.json"),
    }
    if screen is not None:
        selected = [i for i, c in enumerate(plan) if c["panel"] == "workflow"]
        if len(selected) != 18:
            raise ValueError("expected 18 workflow requests")
        plan = [plan[i] for i in selected]
        direct = [direct[i] for i in selected]
        controls = {arm: [rows[i] for i in selected] for arm, rows in controls.items()}
    measure(
        engine,
        target,
        plan,
        direct,
        None,
        tuple(commands),
        commands,
        [(Q4, ORIGINAL), (Q4, DISK), (Q4, "direct")],
        output,
        counts_by_arm=controls,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "engine",
        "target",
        "fitted",
        "original",
        "four-bit",
        "reference",
        "output",
    ):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument(
        "--screen",
        type=Path,
        help="passed distinct-topic summary for workflow replication",
    )
    run(**vars(parser.parse_args()))
