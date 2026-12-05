"""Select the compact MTP draft projection precision on separate validation requests."""

import argparse
import json
from pathlib import Path

from calibrate import CONFIG, PARENT
from compact_mtp import HERE, INDEX, digest, requests
from compact_pair import (
    aggregate,
    checked,
    launches,
    load_runs,
    measure_peak,
    panel_metrics,
    plan,
    scoring,
    stream_digest,
    validate_bundle,
)
from feature_student import HEAD
from fit_ranked_head import AFFINE_CONFIG, RELEASE_ARTIFACT
from native_pair import write


def released_control(directory, arm):
    """Check the frozen behaviour of a released arm, allowing fresh timing samples."""
    filename = {"direct": "0-direct.json", "compact-q4": "4-compact-q4.json"}[arm]
    summary = json.loads((directory / "summary.json").read_bytes())
    protocol = json.loads((directory / "protocol.json").read_bytes())
    if (
        protocol["plan"] != plan()
        or summary["protocol_sha256"] != digest(directory / "protocol.json")
        or summary["raw_sha256"][filename] != digest(directory / filename)
    ):
        raise ValueError("unbound compact readout control")
    batch = json.loads((directory / filename).read_bytes())
    checked(batch, arm, protocol["plan"])
    released = json.loads((HERE / "compact-pair-results.json").read_bytes())[
        "readout_serving"
    ]
    if (
        stream_digest([r["token_ids"] for r in batch])
        != released["all_requests"]["direct_stream_sha256"]
    ):
        raise ValueError("reference outputs differ from the released benchmark")
    if arm == "compact-q4":
        counts = [
            [r["stats"][k] for k in ("rounds", "proposed", "accepted")] for r in batch
        ]
        if (
            stream_digest(counts)
            != "2f07da07441fec0281e785a06cf3a25fbc510e464e715dd3e0deb716bc079152"
        ):
            raise ValueError(
                "reference proposal schedule differs from the released benchmark"
            )
    return batch


def stage(
    engine, target, bundle, output, rows, routes, drafters, reference=None, parent=None
):
    order = (*routes, *reversed(routes))
    protocol = {
        "engine": digest(engine),
        "target_index": INDEX,
        "compact": digest(bundle / "mtp.safetensors"),
        "mode": "tiles12",
        "group_size": 64,
        "order": order,
        "plan": rows,
        "validation_sha256": parent,
        "comparator_weights": {
            a: digest(
                path
                / (
                    "mtp.safetensors"
                    if a.startswith("compact")
                    else "model.safetensors"
                )
            )
            for a, path in drafters.items()
        },
    }
    launches(engine, target, bundle, drafters, output, protocol)
    arms = {a: [] for a in routes}
    hashes = {}
    for i, arm in enumerate(order):
        p = output / f"{i}-{arm}.json"
        batch = json.loads(p.read_bytes())
        checked(batch, arm, rows)
        arms[arm].append(batch)
        hashes[p.name] = digest(p)
    ids = [r["token_ids"] for r in arms["direct"][0]]
    if reference is not None and ids != reference:
        raise ValueError("direct outputs differ from frozen independent study")
    for arm, batches in arms.items():
        if arm not in ("public", "tendem") and any(
            [r["token_ids"] for r in batch] != ids for batch in batches
        ):
            raise ValueError(f"{arm} differs from greedy direct")
        if arm != "direct":
            counts = [
                [
                    tuple(
                        r["stats"][k]
                        for k in (
                            "rounds",
                            "compared" if arm in ("public", "tendem") else "proposed",
                            "accepted",
                        )
                    )
                    for r in batch
                ]
                for batch in batches
            ]
            if counts[0] != counts[1]:
                raise ValueError(f"{arm} schedule failed to repeat")
    keys, decode = (
        scoring(target / "tokenizer.json") if reference is not None else ({}, None)
    )
    panels = {}
    controls = [
        a for a in ("direct", "compact-pair", "public", "tendem") if a in routes
    ]
    comparisons = [(a, b) for a in routes if a not in controls for b in controls]
    if "compact-q4-conditional" in routes and "compact-q4" in routes:
        comparisons.append(("compact-q4-conditional", "compact-q4"))
    if "compact-q4-conditional" in routes:
        comparisons.extend(
            (a, "compact-q4-conditional")
            for a in routes
            if a.startswith("compact-prefix") or a == "compact-q4-shared-prompt"
        )
    if "compact-q4-shared-prompt" in routes:
        comparisons.extend(
            (arm, "compact-q4-shared-prompt")
            for arm in (
                "compact-q4-shared-prompt-mixed",
                "compact-width384",
                "compact-width384-affine8",
                "full-q4-shared-prompt",
            )
            if arm in routes
        )
    if "compact-width384-affine8" in routes and "compact-width384" in routes:
        comparisons.append(("compact-width384-affine8", "compact-width384"))
    if "compact-width384-prepacked" in routes and "compact-width384-affine8" in routes:
        comparisons.append(("compact-width384-prepacked", "compact-width384-affine8"))
    if "compact-width384-prior" in routes and "compact-width384" in routes:
        comparisons.append(("compact-width384-prior", "compact-width384"))
    if not comparisons and "tendem" in routes:
        comparisons = [("compact-pair", b) for b in ("direct", "public", "tendem")]
    for panel in dict.fromkeys(r["panel"] for r in rows):
        idx = [i for i, r in enumerate(rows) if r["panel"] == panel]
        subset = {
            a: [[batch[i] for i in idx] for batch in batches]
            for a, batches in arms.items()
        }
        cases = [rows[i] for i in idx]
        expected = (
            [keys[panel][c["domain"], c["id"]] for c in cases]
            if panel in keys
            else None
        )
        panels[panel] = panel_metrics(cases, subset, expected, decode, comparisons)
    return {
        "protocol_sha256": digest(output / "protocol.json"),
        "engine": protocol["engine"],
        "raw_sha256": hashes,
        "panels": panels,
        "all_requests": aggregate(rows, arms, comparisons),
    }


def select(result):
    rates = result["panels"]["validation"]["arms"]
    # BF16 is eligible to win. Speed includes natural stops, prefill and verification.
    return max(
        ("compact-pair", "compact-q8", "compact-q4"),
        key=lambda a: rates[a]["tokens_per_second"],
    )


def run(engine, target, bundle, output, reference, public, tendem):
    validate_bundle(target, bundle)
    index = json.loads((target / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    if digest(target / index["language_model.lm_head.weight"]) != HEAD:
        raise ValueError("unexpected source for the draft vocabulary projection")
    for root, config, weight in (
        (public, CONFIG, PARENT),
        (tendem, AFFINE_CONFIG, RELEASE_ARTIFACT["weights"]),
    ):
        if (
            digest(root / "config.json") != config
            or digest(root / "model.safetensors") != weight
        ):
            raise ValueError("unexpected DFlash2 or released AX Tendem comparator")
    output.mkdir(exist_ok=True)
    rows = [
        {
            "id": str(i),
            "panel": "validation",
            "domain": "validation",
            "request": dict(r, max_new_tokens=32),
        }
        for i, r in enumerate(requests("validation"))
    ]
    valid = stage(
        engine,
        target,
        bundle,
        output / "validation",
        rows,
        ("direct", "compact-pair", "compact-q8", "compact-q4"),
        {},
    )
    winner = select(valid)
    valid["selected"] = winner
    validation = output / "validation" / "summary.json"
    write(validation, valid)
    held = plan()
    # The reference includes the 12 extra cap-128 requests. Verify its plan before using it.

    protocol, arms, _ = load_runs(reference)
    if protocol["plan"] != held:
        raise ValueError("reference plan differs")
    ids = [r["token_ids"] for r in arms["direct"][0]]
    report = stage(
        engine,
        target,
        bundle,
        output / "serving",
        held,
        tuple(dict.fromkeys(("direct", "public", "tendem", "compact-pair", winner))),
        {"public": public, "tendem": tendem},
        ids,
        digest(validation),
    )
    if winner != "compact-pair":
        report["footprint"] = measure_peak(
            engine, target, bundle, held, ids, "compact-pair", winner
        )
    write(output / "serving" / "summary.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "engine",
        "target",
        "bundle",
        "output",
        "reference",
        "public",
        "tendem",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    run(**vars(p.parse_args()))
