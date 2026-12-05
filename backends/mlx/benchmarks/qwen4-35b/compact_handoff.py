"""Test an eight-proposal handoff against the v0.3.6 compact MTP and direct."""

import argparse
import json
from pathlib import Path

from compact_mtp import HERE, INDEX, digest
from compact_pair import (
    FITTED,
    launches,
    panel_metrics,
    plan,
    validate,
    validate_bundle,
)
from native_pair import invoke, write

RELEASED = "compact-q4-shared-prompt"
CANDIDATE = "compact-handoff"
ROUTES = ("direct", RELEASED, CANDIDATE)
PANELS = ("confirmation", "multilingual")


def counts(row):
    return tuple(row["stats"][k] for k in ("rounds", "proposed", "accepted"))


def check_handoff(row, control, cap):
    rounds, proposed, accepted = counts(row)
    tail = row["stats"]["direct_tail_steps"]
    if type(tail) is not int or tail < 0:
        raise ValueError("invalid singleton tail length")
    if tail:
        if (rounds, proposed) != (8, 8) or accepted >= 5:
            raise ValueError("handoff violates the registered acceptance threshold")
        predicted = 1 + rounds + accepted + tail
        if predicted != len(row["token_ids"]) + int(len(row["token_ids"]) < cap):
            raise ValueError(
                "singleton tail, EOS or output cap does not account for emitted IDs"
            )
    elif counts(row) != counts(control):
        raise ValueError("speculative counts differ without a singleton tail")
    return tail


def run(engine, target, bundle, reference, output):
    validate_bundle(target, bundle)
    release = json.loads((HERE / "compact-prompt-cache-results.json").read_bytes())[
        "serving"
    ]
    full = plan()
    archived = {}
    for arm, filename in (
        ("direct", "0-direct.json"),
        (RELEASED, f"2-{RELEASED}.json"),
    ):
        if digest(reference / filename) != release["timed_raw_sha256"][filename]:
            raise ValueError("reference differs from the published launch")
        archived[arm] = json.loads((reference / filename).read_bytes())
        if len(archived[arm]) != len(full):
            raise ValueError("incomplete reference")
    idx = [i for i, c in enumerate(full) if c["panel"] in PANELS]
    rows = [full[i] for i in idx]
    receipt = {
        "engine": digest(engine),
        "target_index": INDEX,
        "compact": FITTED,
        "registered": digest(HERE / "compact-handoff-protocol.md"),
        "plan": rows,
        "order": (*ROUTES, *reversed(ROUTES)),
    }
    launches(engine, target, bundle, {}, output, receipt)
    runs = {arm: [] for arm in ROUTES}
    hashes = {}
    for i, arm in enumerate(receipt["order"]):
        f = output / f"{i}-{arm}.json"
        batch = json.loads(f.read_bytes())
        hashes[f.name] = digest(f)
        for r, j in zip(batch, idx, strict=True):
            if r["token_ids"] != archived["direct"][j]["token_ids"]:
                raise ValueError(f"{arm} differs from archived direct at {j}")
            if arm == RELEASED and (
                counts(r) != counts(archived[arm][j]) or r["stats"]["direct_tail_steps"]
            ):
                raise ValueError("released compact schedule differs")
        runs[arm].append(batch)
    traces = []
    for i, (case, j) in enumerate(zip(rows, idx, strict=True)):
        trace = []
        for batch in runs[CANDIDATE]:
            row = batch[i]
            tail = check_handoff(
                row, archived[RELEASED][j], case["request"]["max_new_tokens"]
            )
            trace.append((*counts(row), tail))
        if trace[0] != trace[1]:
            raise ValueError("handoff schedule did not repeat")
        traces.append(
            {
                "panel": case["panel"],
                "id": case["id"],
                "domain": case["domain"],
                "rounds": trace[0][0],
                "proposed": trace[0][1],
                "accepted": trace[0][2],
                "tail": trace[0][3],
            }
        )
    panels = {}
    for name in PANELS:
        select = [i for i, c in enumerate(rows) if c["panel"] == name]
        subset = {
            a: [[batch[i] for i in select] for batch in batches]
            for a, batches in runs.items()
        }
        panels[name] = panel_metrics(
            [rows[i] for i in select],
            subset,
            None,
            None,
            [(CANDIDATE, RELEASED), (CANDIDATE, "direct"), (RELEASED, "direct")],
        )
    comp = f"{CANDIDATE}_vs_{RELEASED}"
    multi = panels["multilingual"]
    a, b = (multi["arms"][arm]["tps_by_launch"] for arm in (CANDIDATE, RELEASED))
    passed = (
        all(x > y for x, y in zip(a, b, strict=True))
        and multi["comparisons"][comp]["paired_95_pct"][0] > 0
        and panels["confirmation"]["comparisons"][comp]["pct"] >= -1
    )
    result = {
        "engine": receipt["engine"],
        "protocol_sha256": digest(output / "protocol.json"),
        "raw_sha256": hashes,
        "panels": panels,
        "handoffs": traces,
        "passed": passed,
    }
    write(output / "summary.json", result)
    return result


def check_edges(engine, target, bundle, output):
    """Compare the first singleton and the EOS/cap boundary against fresh direct."""
    validate_bundle(target, bundle)
    result = json.loads((output / "summary.json").read_bytes())
    protocol = json.loads((output / "protocol.json").read_bytes())
    if result["engine"] != digest(engine) or result["protocol_sha256"] != digest(
        output / "protocol.json"
    ):
        raise ValueError("handoff screen differs")
    cases = []
    for record, trace in zip(protocol["plan"], result["handoffs"], strict=True):
        if not trace["tail"]:
            cases.append(
                {
                    "id": record["id"],
                    "panel": record["panel"],
                    "boundary": None,
                    "request": dict(record["request"], max_new_tokens=15),
                }
            )
            continue
        boundary = 1 + trace["rounds"] + trace["accepted"]
        for cap in (boundary - 1, boundary, boundary + 1, 128):
            cases.append(
                {
                    "id": record["id"],
                    "panel": record["panel"],
                    "boundary": boundary,
                    "request": dict(record["request"], max_new_tokens=cap),
                }
            )
    if not cases:
        raise ValueError("no switch exercised")
    probes = [c["request"] for c in cases]
    batches = {
        arm: invoke(
            engine,
            target,
            [arm] if arm == "direct" else [arm, bundle],
            probes,
            arm != "direct",
        )
        for arm in ROUTES
    }
    evidence = []
    for case, direct, original, candidate in zip(
        cases, *(batches[a] for a in ROUTES), strict=True
    ):
        cap = case["request"]["max_new_tokens"]
        ids = direct["token_ids"]
        for arm, row in zip(ROUTES, (direct, original, candidate), strict=True):
            validate(row, arm, cap)
            if row["token_ids"] != ids:
                raise ValueError("direct stream diverged at a handoff boundary")
        tail = check_handoff(candidate, original, cap)
        boundary = case["boundary"]
        if boundary is None:
            if tail:
                raise ValueError("unexpected handoff for an unchanged prefix")
        elif cap <= boundary:
            if tail:
                raise ValueError("handoff ran beyond the output cap")
        elif len(ids) >= boundary and not tail:
            raise ValueError("missing tail after the registered handoff")
        evidence.append(
            {
                "id": case["id"],
                "panel": case["panel"],
                "cap": cap,
                "boundary": case["boundary"],
                "ids": ids,
                "tail": tail,
                "proposed": candidate["stats"]["proposed"],
                "accepted": candidate["stats"]["accepted"],
            }
        )
    exactly_five = sum(
        r["proposed"] == 8
        and r["accepted"] == 5
        and not r["tail"]
        and len(r["ids"]) == 15
        for r in evidence
    )
    write(
        output / "edges.json",
        {
            "engine": result["engine"],
            "exactly_five_stayed": exactly_five,
            "cases": evidence,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "target", "bundle", "reference", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--edges",
        action="store_true",
        help="replay cap and EOS boundaries from the completed screen",
    )
    options = vars(parser.parse_args())
    if options.pop("edges"):
        options.pop("reference")
        check_edges(**options)
    else:
        run(**options)
