"""Compare the original and equal-budget mixed-language compact MTP fits."""

import argparse
import json
from pathlib import Path

from compact_handoff import PANELS, RELEASED, counts
from compact_mtp import HERE, MIXED_PLAN, PLAN, digest, requests
from compact_pair import FITTED, plan, validate_bundle
from compact_readout import stage
from native_pair import write

MIXED = "compact-q4-shared-prompt-mixed"


def run(engine, target, bundle, students, reference, output):
    validate_bundle(target, bundle)
    fit = json.loads((students / "fit-results.json").read_bytes())
    candidate = students / "fitted"
    weight = digest(candidate / "mtp.safetensors")
    if (fit["train_plan"], fit["validation_plan"], fit["checkpoints"]["fitted"]) != (
        MIXED_PLAN,
        PLAN,
        weight,
    ) or weight == FITTED:
        raise ValueError("expected the independently fitted mixed-training artifact")
    if json.loads((candidate / "compact-mtp.json").read_bytes())["sha256"] != weight:
        raise ValueError("candidate metadata differs from its bytes")
    output.mkdir(parents=True, exist_ok=True)
    parent = digest(HERE / "compact-mixed-fit-protocol.md")
    routes = ("direct", RELEASED, MIXED)
    alternate = {MIXED: candidate}
    valid = [
        {"id": i, "domain": "validation", "panel": "validation", "request": request}
        for i, request in enumerate(requests("validation"))
    ]
    validation = stage(
        engine,
        target,
        bundle,
        output / "validation",
        valid,
        routes,
        alternate,
        parent=parent,
    )
    write(output / "validation/summary.json", validation)
    serving, passed = screen(
        engine,
        target,
        bundle,
        reference,
        output / "serving",
        routes,
        alternate,
        MIXED,
        digest(output / "validation/summary.json"),
    )
    write(
        output / "summary.json",
        {"passed": passed, "fit": fit, "validation": validation, "serving": serving},
    )


def screen(
    engine, target, bundle, reference, directory, routes, alternate, candidate, parent
):
    full = plan()
    selected = [i for i, c in enumerate(full) if c["panel"] in PANELS]
    rows = [full[i] for i in selected]
    release = json.loads((HERE / "compact-prompt-cache-results.json").read_bytes())[
        "serving"
    ]
    refs = {}
    for arm, filename in (
        ("direct", "0-direct.json"),
        (RELEASED, f"2-{RELEASED}.json"),
    ):
        if digest(reference / filename) != release["timed_raw_sha256"][filename]:
            raise ValueError("archived reference differed")
        batch = json.loads((reference / filename).read_bytes())
        refs[arm] = [batch[i] for i in selected]
    serving = stage(
        engine,
        target,
        bundle,
        directory,
        rows,
        routes,
        alternate,
        [r["token_ids"] for r in refs["direct"]],
        parent,
    )
    for i in (1, 2 * len(routes) - 2):
        batch = json.loads((directory / f"{i}-{RELEASED}.json").read_bytes())
        if [counts(r) for r in batch] != [counts(r) for r in refs[RELEASED]]:
            raise ValueError("original serving acceptance changed")
    write(directory / "summary.json", serving)
    multi = serving["panels"]["multilingual"]
    metric = f"{candidate}_vs_{RELEASED}"
    a, b = (multi["arms"][arm] for arm in (candidate, RELEASED))
    passed = (
        a["counts_by_launch"]["accepted"][0] > b["counts_by_launch"]["accepted"][0]
        and all(
            x > y for x, y in zip(a["tps_by_launch"], b["tps_by_launch"], strict=True)
        )
        and multi["comparisons"][metric]["paired_95_pct"][0] > 0
        and serving["panels"]["confirmation"]["comparisons"][metric]["pct"] >= -1
    )
    return serving, passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "target", "bundle", "students", "reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
