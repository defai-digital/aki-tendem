"""Evaluate a passing channel-prior fit against the original 384-channel native MTP."""

import argparse
import json
from pathlib import Path

from compact_expert_precision import WEIGHT, WIDE
from compact_handoff import counts
from compact_mtp import HERE, digest, validate_target
from compact_prepacked_study import archived
from compact_readout import stage
from compact_width import CAPTURES
from native_pair import write

PRIOR = "compact-width384-prior"


def run(engine, target, control, candidate, repeated, reference, output):
    validate_target(target)
    fits = [
        json.loads((root / "fit-results.json").read_bytes())
        for root in (control, candidate, repeated)
    ]
    base, new, repeat = fits
    for root, fit, rows in zip(
        (control, candidate, repeated), fits, (0, 8, 8), strict=True
    ):
        if (
            fit["capture_sha256"] != CAPTURES
            or fit["channel_prior_rows"] != rows
            or fit["checkpoints"]["fitted"] != digest(root / "fitted/mtp.safetensors")
        ):
            raise ValueError(
                "channel prior input, recipe or weights differ from fit receipt"
            )
    if (
        new != repeat
        or base["checkpoints"]["fitted"] != WEIGHT
        or new["relative_squared_error"]["fitted"]
        > 0.98 * base["relative_squared_error"]["fitted"]
        or new["fitted_error_by_train_count"]["1-8"]
        >= base["fitted_error_by_train_count"]["1-8"]
    ):
        raise ValueError("require reproducible candidate and passing offline errors")
    rows = archived(
        reference / "protocol.json",
        "b68907c13e89a20d9577e6539c74d6d81eb21b12db9e48a5203e8bda47ca9b43",
    )["plan"]
    ids = archived(
        reference / "0-direct.json",
        "392247ecba7b798205e1d7037c6512ecb04cfa6e656e30847222a3721f0410c7",
    )
    baseline = archived(
        reference / f"2-{WIDE}.json",
        "4a037aaf12d01ab58ab548885cd26f4eb6da9d2096f7fd40ccc635abc04db219",
    )
    output.mkdir(parents=True, exist_ok=True)
    serving = stage(
        engine,
        target,
        control / "fitted",
        output / "serving",
        rows,
        ("direct", WIDE, PRIOR),
        {WIDE: control / "fitted", PRIOR: candidate / "fitted"},
        [r["token_ids"] for r in ids],
        digest(HERE / "compact-channel-prior.md"),
    )
    for i in (1, 4):
        raw = json.loads((output / "serving" / f"{i}-{WIDE}.json").read_bytes())
        if [counts(r) for r in raw] != [counts(r) for r in baseline]:
            raise ValueError("control acceptance differs from v0.3.8")
    multilingual = serving["panels"]["multilingual"]
    confirmation = serving["panels"]["confirmation"]
    metric = f"{PRIOR}_vs_{WIDE}"
    x, y = (multilingual["arms"][a]["tps_by_launch"] for a in (PRIOR, WIDE))
    write(
        output / "summary.json",
        {
            "passed": all(a > b for a, b in zip(x, y, strict=True))
            and multilingual["comparisons"][metric]["paired_95_pct"][0] > 0
            and confirmation["comparisons"][metric]["pct"] >= -1,
            "fit_receipts": [
                digest(root / "fit-results.json")
                for root in (control, candidate, repeated)
            ],
            "serving": serving,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "engine",
        "target",
        "control",
        "candidate",
        "repeated",
        "reference",
        "output",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
