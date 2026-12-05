"""Compare CPU and Metal proposal margins at an identical frozen verifier threshold."""

import argparse
import json
from pathlib import Path

from compact_anchor_dispatch import compare_schedules
from compact_margin_verify import capture, load_threshold
from compact_mtp import HERE, digest, requests
from compact_prepacked_study import DISK_WEIGHT
from native_pair import write


def run(control, candidate, target, bundle, reference, selection, output):
    meta = {
        "engine": digest(control),
        "weight": digest(bundle / "mtp.safetensors"),
        "patch": digest(HERE / "compact-margin-verify.patch"),
    }
    if meta["weight"] != DISK_WEIGHT:
        raise ValueError("expected the released checkpoint")
    threshold = load_threshold(selection, meta)
    output.mkdir(exist_ok=False, parents=True)
    # The threshold-zero run observes the same proposal histories and margins:
    # changing the verification order must preserve all target decisions.
    old = json.loads((selection.parent / "calibration-0.json").read_bytes())
    rows, events = capture(candidate, target, bundle, requests("validation"), threshold)
    for row, truth, trace, expected in zip(
        rows, old["rows"], events, old["events"], strict=True
    ):
        if row["token_ids"] != truth["token_ids"] or any(
            a[:5] != tuple(b[:5]) for a, b in zip(trace, expected, strict=True)
        ):
            raise ValueError(
                "host readout changed a proposal, margin or serving decision"
            )
    write(output / "audit.json", {"rows": rows, "events": events})
    args = ["margin-verify", bundle, str(threshold)]
    report = compare_schedules(
        control,
        candidate,
        args,
        target,
        bundle,
        reference,
        "short",
        output,
        control_args=args,
    )
    report["meta"] = {
        **meta,
        "candidate": digest(candidate),
        "overlay": digest(HERE / "compact-host-margin.patch"),
        "threshold": threshold,
    }
    write(output / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "control",
        "candidate",
        "target",
        "bundle",
        "reference",
        "selection",
        "output",
    ):
        parser.add_argument("--" + key, required=True, type=Path)
    run(**vars(parser.parse_args()))
