"""Compare startup and on-disk affine8 MTP packing on the same M2 Ultra workload."""

import argparse
import json
from pathlib import Path

from compact_expert_precision import PACKED, WEIGHT
from compact_mtp import HERE, digest, validate_target
from compact_pair import measure_peak, plan
from compact_prepack import DISK_WEIGHT
from compact_readout import stage
from native_pair import write

DISK = "compact-width384-prepacked"


def archived(path, sha):
    if digest(path) != sha:
        raise ValueError(f"expected v0.3.8 reference {path.name}")
    return json.loads(path.read_bytes())


def run(engine, target, bf16, packed, reference, memory_reference, output):
    validate_target(target)
    if (
        digest(bf16 / "mtp.safetensors") != WEIGHT
        or digest(packed / "mtp.safetensors") != DISK_WEIGHT
    ):
        raise ValueError("unexpected fitted or prepacked weights")
    rows = archived(
        reference / "protocol.json",
        "b68907c13e89a20d9577e6539c74d6d81eb21b12db9e48a5203e8bda47ca9b43",
    )["plan"]
    direct = archived(
        reference / "0-direct.json",
        "392247ecba7b798205e1d7037c6512ecb04cfa6e656e30847222a3721f0410c7",
    )
    golden = archived(
        reference / f"3-{PACKED}.json",
        "69640875d35afa70b002baffe23ac37632ddba25293a8973c13b31c696ceafbb",
    )
    output.mkdir(parents=True, exist_ok=True)
    report = stage(
        engine,
        target,
        bf16,
        output / "serving",
        rows,
        ("direct", PACKED, DISK),
        {PACKED: bf16, DISK: packed},
        [r["token_ids"] for r in direct],
        digest(HERE / "compact-prepacked-protocol.md"),
    )
    for i, arm in enumerate(("direct", PACKED, DISK, DISK, PACKED, "direct")):
        if arm == "direct":
            continue
        launch = json.loads((output / "serving" / f"{i}-{arm}.json").read_bytes())
        for observed, expected in zip(launch, golden, strict=True):
            if any(
                observed["stats"][k] != expected["stats"][k]
                for k in ("rounds", "accepted", "proposed")
            ):
                raise ValueError(
                    f"{arm} diverged from the archived startup packing schedule"
                )
    write(output / "serving/summary.json", report)
    # Select capped and naturally stopped requests from the released 88-request plan.
    full = plan()
    ref_file = "0-direct.json"
    release = json.loads((HERE / "compact-prompt-cache-results.json").read_bytes())
    refs = archived(
        memory_reference / ref_file, release["serving"]["timed_raw_sha256"][ref_file]
    )
    footprint = measure_peak(
        engine,
        target,
        bf16,
        full,
        [r["token_ids"] for r in refs],
        PACKED,
        DISK,
        candidate_bundle=packed,
    )
    peaks = [v["process_peak_bytes"] for v in footprint["launches"]]
    write(
        output / "summary.json",
        {
            "lower_peak_both": peaks[1] < peaks[0] and peaks[2] < peaks[3],
            "checkpoint_bytes": (packed / "mtp.safetensors").stat().st_size,
            "serving": report,
            "footprint": footprint,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "bf16", "packed", "reference", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--memory-reference", type=Path, required=True)
    run(**vars(parser.parse_args()))
