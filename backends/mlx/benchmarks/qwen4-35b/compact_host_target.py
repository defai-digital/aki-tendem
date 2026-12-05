"""Compare host and device correction-token readout on the same native MTP schedule."""

import argparse
import json
from pathlib import Path

from compact_anchor_dispatch import compare_schedules
from compact_mtp import HERE, digest, validate_target
from compact_prepack import ORIGINAL_PACKED
from compact_prepacked_study import DISK, DISK_WEIGHT, archived
from native_pair import write
from original512_prepacked import ORIGINAL, measure


def run(control, candidate, target, bundle, reference, output):
    validate_target(target)
    if digest(bundle / "mtp.safetensors") != DISK_WEIGHT:
        raise ValueError("expected the released 384-channel prepacked checkpoint")
    output.mkdir(parents=True, exist_ok=False)
    result = compare_schedules(
        control, candidate, [DISK, bundle], target, bundle, reference, "short", output
    )
    result["hashes"] = {
        "control": digest(control),
        "candidate": digest(candidate),
        "overlay": digest(HERE / "compact-host-target.patch"),
    }
    write(output / "summary.json", result)


def confirm(control, candidate, target, bundle, reference, output, short):
    screen = json.loads(short.read_bytes())
    if screen["hashes"] != {
        "control": digest(control),
        "candidate": digest(candidate),
        "overlay": digest(HERE / "compact-host-target.patch"),
    }:
        raise ValueError("short screen used different executables")
    key = "candidate_vs_control"
    if screen["overall"]["comparisons"][key]["paired_95_pct"][0] <= 0 or any(
        p["comparisons"][key]["pct"] <= 0 for p in screen["panels"].values()
    ):
        raise ValueError("short screen did not qualify for confirmation")
    validate_target(target)
    if digest(bundle / "mtp.safetensors") != ORIGINAL_PACKED:
        raise ValueError("expected the full-width affine8 sidecar")
    provenance = json.loads(
        (HERE / "compact-diagonal-readout-results.json").read_bytes()
    )["distinct"]["raw_sha256"]

    def inputs(name):
        return archived(reference / name, provenance[name])

    cases = inputs("plan.json")
    direct = inputs("0-direct.json")
    native = inputs("2-original512-prepacked.json")
    commands = {
        "direct": ["direct"],
        "control": [ORIGINAL, bundle],
        "candidate": [ORIGINAL, bundle],
    }
    measure(
        control,
        target,
        cases,
        direct,
        native,
        tuple(commands),
        commands,
        [("candidate", "control"), ("candidate", "direct")],
        output,
        candidates={"candidate": candidate},
        same_counts=("control", "candidate"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "candidate", "target", "bundle", "reference", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--short",
        type=Path,
        help="passed short-screen report for a full-width confirmation",
    )
    opts = vars(parser.parse_args())
    short = opts.pop("short")
    if short is None:
        run(**opts)
    else:
        confirm(**opts, short=short)
