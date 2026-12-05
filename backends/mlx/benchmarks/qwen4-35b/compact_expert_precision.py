"""Screen 8-bit resident experts for the fitted 384-channel native MTP."""

import argparse
import json
import subprocess
from pathlib import Path

from compact_handoff import RELEASED
from compact_mixed_fit import screen
from compact_mtp import HERE, digest, serving_env
from compact_pair import measure_peak, plan, validate_bundle
from compact_width import CANDIDATE as WIDE
from native_pair import write

PACKED = "compact-width384-affine8"
WEIGHT = "574815000fc611617d98d27225afd7d3a809c3c14ac93c24adb42c3ce635bb6c"


def run(engine, target, bundle, candidate, reference, output):
    validate_bundle(target, bundle)
    if digest(candidate / "mtp.safetensors") != WEIGHT:
        raise ValueError("unexpected 384-wide fitted checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [engine, target, PACKED, candidate],
        input="[]",
        text=True,
        capture_output=True,
        env=dict(serving_env(), AX_FLASH_NEXT_MTP_VERIFIER="batched"),
        check=True,
    )
    marker = "draft_expert_bytes bf16=1207959552 affine8=641728512"
    if proc.stdout.strip() or proc.stderr.splitlines().count(marker) != 1:
        raise ValueError("missing or ambiguous resident expert conversion")
    record, _ = screen(
        engine,
        target,
        bundle,
        reference,
        output / "serving",
        ("direct", RELEASED, WIDE, PACKED),
        {WIDE: candidate, PACKED: candidate},
        PACKED,
        digest(HERE / "compact-expert-precision-protocol.md"),
    )
    panels = record["panels"]
    multi = panels["multilingual"]
    new, old = (multi["arms"][a]["tps_by_launch"] for a in (PACKED, RELEASED))
    rel = f"{PACKED}_vs_{RELEASED}"
    wide = f"{PACKED}_vs_{WIDE}"
    passed = (
        all(x > y for x, y in zip(new, old, strict=True))
        and multi["comparisons"][rel]["paired_95_pct"][0] > 0
        and panels["confirmation"]["comparisons"][rel]["pct"] >= -1
        and all(p["comparisons"][wide]["pct"] >= -1 for p in panels.values())
    )
    report = {
        "passed": passed,
        "weight": WEIGHT,
        "conversion_marker": marker,
        "serving": record,
    }
    write(output / "summary.json", report)
    direct = json.loads((reference / "0-direct.json").read_bytes())
    footprint = measure_peak(
        engine,
        target,
        bundle,
        plan(),
        [r["token_ids"] for r in direct],
        RELEASED,
        PACKED,
        candidate_bundle=candidate,
    )
    write(output / "footprint.json", footprint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "bundle", "candidate", "reference", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    run(**vars(parser.parse_args()))
