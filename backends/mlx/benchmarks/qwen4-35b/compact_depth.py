"""Select a speculative verifier depth and evaluate it on the frozen serving panel."""

import argparse
import json
from pathlib import Path

from compact_conditional import audit_states
from compact_mtp import HERE, digest, requests
from compact_pair import plan, validate_bundle
from compact_readout import released_control, stage
from native_pair import invoke, validate_reference, write


RELEASED = "compact-q4-conditional"
MODES = {
    RELEASED: "conditional12",
    "compact-prefix0": "prefix0",
    "compact-prefix12": "prefix12",
    "compact-prefix24": "prefix24",
}


def schedule(batch):
    return [
        tuple(row["stats"][k] for k in ("rounds", "proposed", "accepted"))
        for row in batch
    ]


def validate_times(stats):
    parts = [stats[k] for k in ("accepted_verify_us", "rejected_verify_us")]
    if (
        any(type(n) is not int or n < 0 for n in parts)
        or sum(parts) > stats["verify_us"]
    ):
        raise ValueError("invalid verification phase attribution")


def validate_launches(directory, result, expected):
    for filename, checksum in result["raw_sha256"].items():
        path = directory / filename
        if digest(path) != checksum:
            raise ValueError("timed launch digest mismatch")
        if filename.endswith("-direct.json"):
            continue
        batch = json.loads(path.read_bytes())
        if schedule(batch) != expected:
            raise ValueError(f"proposal schedule changed in {filename}")
        for row in batch:
            validate_times(row["stats"])


def select(validation):
    arms = validation["all_requests"]["arms"]
    # Dictionary order gives the released schedule precedence on an exact tie.
    return max(MODES, key=lambda name: arms[name]["tokens_per_second"])


def run(engine, audit, canonical, target, bundle, reference, output):
    validate_bundle(target, bundle)
    output.mkdir(parents=True, exist_ok=True)
    prompts = requests("validation")
    probes = [dict(q, max_new_tokens=10) for q in prompts]
    direct = invoke(canonical, target, ["direct"], probes, False)
    verified = {}
    for mode in MODES.values():
        raw = invoke(audit, target, ["audit", mode], probes, True)
        validate_reference(raw, direct, [10] * len(probes))
        metrics = audit_states(raw)
        if metrics["probes"] != 48:
            raise ValueError("incomplete depth audit")
        path = output / f"{mode}-audit.json"
        write(path, raw)
        verified[mode] = dict(metrics, raw_sha256=digest(path))
    receipt = output / "audit.json"
    write(
        receipt,
        dict(
            modes=verified,
            canonical=digest(canonical),
            audit=digest(audit),
            protocol=digest(HERE / "conditional-depth-protocol.md"),
        ),
    )
    rows = [
        dict(
            id=str(i),
            panel="validation",
            domain="validation",
            request=dict(q, max_new_tokens=32),
        )
        for i, q in enumerate(prompts)
    ]
    validation = output / "validation"
    result = stage(
        engine,
        target,
        bundle,
        validation,
        rows,
        ("direct", *MODES),
        {},
        parent=digest(receipt),
    )
    control = json.loads((validation / f"1-{RELEASED}.json").read_bytes())
    validate_launches(validation, result, schedule(control))
    winner = select(result)
    selection = output / "selection.json"
    write(selection, dict(winner=winner, validation=result))
    routes = tuple(dict.fromkeys(("direct", RELEASED, winner)))
    serving = output / "serving"
    ids = [r["token_ids"] for r in released_control(reference, "direct")]
    held = stage(
        engine, target, bundle, serving, plan(), routes, {}, ids, digest(selection)
    )
    validate_launches(
        serving, held, schedule(released_control(reference, "compact-q4"))
    )
    write(output / "serving-summary.json", held)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "engine",
        "audit",
        "canonical",
        "target",
        "bundle",
        "reference",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
