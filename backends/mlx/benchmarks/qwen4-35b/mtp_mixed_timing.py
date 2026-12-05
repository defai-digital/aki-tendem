"""Check whether the smaller mixed-precision MTP improves workflow serving."""

import argparse
import json
from pathlib import Path

from compact_mtp import HERE, digest, validate_target
from compact_prepack import ORIGINAL_PACKED, ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from mtp_mixed_experts import DOWN8
from original512_affine4 import Q4
from original512_prepacked import ORIGINAL, measure


def run(engine, target, down, four, eight, screen, reference, output):
    validate_target(target)
    for p, sha in ((down, DOWN8), (four, ORIGINAL_PACKED_Q4), (eight, ORIGINAL_PACKED)):
        if digest(p / "mtp.safetensors") != sha:
            raise ValueError("unexpected expert precision")
    s = json.loads(screen.read_bytes())
    if (
        s["engine"] != digest(engine)
        or not s["advance_down8"]
        or s["rounds"]["mixed-down8"] > 699
    ):
        raise ValueError("screen did not pass on this executable")
    checks = json.loads((HERE / "original512-affine4-results.json").read_bytes())[
        "workflow"
    ]["raw_sha256"]

    def read(n):
        return archived(reference / n, checks[n])

    commands = {
        "direct": ["direct"],
        Q4: [Q4, four],
        "mixed-down8": ["mixed-down8", down],
        ORIGINAL: [ORIGINAL, eight],
    }
    measure(
        engine,
        target,
        read("plan.json"),
        read("0-direct.json"),
        None,
        tuple(commands),
        commands,
        [("mixed-down8", k) for k in (Q4, ORIGINAL, "direct")],
        output,
        counts_by_arm={
            Q4: read("3-original512-affine4.json"),
            ORIGINAL: read("2-original512-prepacked.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "engine",
        "target",
        "down",
        "four",
        "eight",
        "screen",
        "reference",
        "output",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    run(**vars(p.parse_args()))
