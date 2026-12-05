"""Screen a 384-channel fit against released compact and full MTP at the same precision."""

import argparse
import json
from pathlib import Path

from compact_handoff import RELEASED
from compact_mixed_fit import screen
from compact_mtp import HERE, PLAN, digest
from compact_pair import validate_bundle
from native_pair import write

CANDIDATE = "compact-width384"
FULL = "full-q4-shared-prompt"
CAPTURES = {
    "train": "118a6b6db99bb66100d3be6eea0bfd44c3b3c26ad7101566b9e58b1348938303",
    "validation": "52bdb4e56e669b32a01040207a727660538a896a4e40a41230310c4d45cc2a08",
}


def run(engine, target, bundle, students, capture, reference, output):
    validate_bundle(target, bundle)
    for split, expected in CAPTURES.items():
        receipt = json.loads((capture / f"{split}.json").read_bytes())
        if (
            receipt["plan"] != PLAN
            or receipt["sha256"] != expected
            or digest(capture / f"{split}.bin") != expected
        ):
            raise ValueError("width comparison needs the two original captures")
    candidate = students / "fitted"
    meta = json.loads((candidate / "compact-mtp.json").read_bytes())
    fit = json.loads((students / "fit-results.json").read_bytes())
    if fit["capture_sha256"] != CAPTURES:
        raise ValueError("fit receipt differs from reference capture bytes")
    if (
        meta["fit"],
        meta["ranked_channels"],
        fit["train_plan"],
        fit["validation_plan"],
    ) != ("fitted", 384, PLAN, PLAN):
        raise ValueError("unexpected alternate fit or geometry")
    if (
        fit["checkpoints"]["fitted"] != meta["sha256"]
        or digest(candidate / "mtp.safetensors") != meta["sha256"]
    ):
        raise ValueError("wrong width candidate")
    output.mkdir(parents=True, exist_ok=True)
    serving, passed = screen(
        engine,
        target,
        bundle,
        reference,
        output / "serving",
        ("direct", RELEASED, CANDIDATE, FULL),
        {CANDIDATE: candidate},
        CANDIDATE,
        digest(HERE / "compact-width-protocol.md"),
    )
    write(
        output / "summary.json",
        {
            "passed": passed,
            "fit": fit,
            "mtp_verifier": "conditional12",
            "mtp_readout": "affine4 group 64",
            "mtp_initial_prompt_cache": "shared",
            "serving": serving,
            "checkpoint_bytes": {
                arm: (path / "mtp.safetensors").stat().st_size
                for arm, path in (
                    (RELEASED, bundle),
                    (CANDIDATE, candidate),
                    (FULL, target),
                )
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in (
        "engine",
        "target",
        "bundle",
        "students",
        "capture",
        "reference",
        "output",
    ):
        parser.add_argument("--" + k, type=Path, required=True)
    run(**vars(parser.parse_args()))
