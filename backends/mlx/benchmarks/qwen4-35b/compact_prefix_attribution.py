"""Measure next-token rank and changes in correctness on the same target states."""

import argparse
import json
from pathlib import Path

from compact_handoff import PANELS, RELEASED, counts
from compact_mixed_fit import MIXED
from compact_mtp import HERE, digest
from compact_pair import EOS, FITTED, plan, validate_bundle
from native_pair import invoke, write


def replay(row, direct, cap):
    """Reconstruct greedy output and pair counters, including stop and cap edges."""
    first, anchors = row["first"], row["anchors"]
    if type(first) is not int or not 0 <= first <= 248076:
        raise ValueError("invalid first target token")
    if first in EOS:
        if direct or anchors:
            raise ValueError("extra output after initial stop")
        return (0, 0, 0)
    ids = [first]
    for primary, gold, best, rank, ties in anchors:
        if any(type(n) is not int for n in (primary, gold, best, rank, ties)) or not (
            0 <= gold <= 248076 and 0 <= best <= 248076
        ):
            raise ValueError("invalid token or rank type")
        if (
            primary != ids[-1]
            or not (1 <= rank <= 248320 and 1 <= ties <= 248320)
            or (gold == best) != (rank == 1)
        ):
            raise ValueError("invalid matched prefix or ranked token")
        ids.append(gold)
    if (
        len(ids) > cap
        or any(v in EOS for v in ids[:-1])
        or (ids[-1] not in EOS and len(ids) != cap)
    ):
        raise ValueError("invalid cap or stop boundary")
    emitted = ids[:-1] if ids[-1] in EOS else ids
    if emitted != direct:
        raise ValueError("singleton target differs from measured direct")
    i = rounds = proposals = accepted = 0
    while i < len(anchors):
        _, gold, best, _, _ = anchors[i]
        rounds += 1
        attempts = cap - (i + 1) > 1
        proposals += int(attempts)
        hit = attempts and gold == best and gold not in EOS
        accepted += int(hit)
        i += 1 + int(hit)
    return rounds, proposals, accepted


def run(engine, target, bundle, students, serving, output):
    validate_bundle(target, bundle)
    candidate = students / "fitted"
    weight = digest(candidate / "mtp.safetensors")
    if (
        json.loads((students / "fit-results.json").read_bytes())["checkpoints"][
            "fitted"
        ]
        != weight
        or weight == FITTED
    ):
        raise ValueError("unexpected alternate checkpoint")
    rows = [c for c in plan() if c["panel"] in PANELS]
    protocol = json.loads((serving / "protocol.json").read_bytes())
    summary = json.loads((serving / "summary.json").read_bytes())
    if (
        protocol["plan"] != rows
        or protocol["compact"] != FITTED
        or protocol["comparator_weights"].get(MIXED) != weight
        or summary["protocol_sha256"] != digest(serving / "protocol.json")
    ):
        raise ValueError("wrong serving reference")
    real = {}
    for arm, filename in (
        ("direct", "0-direct.json"),
        ("compact-q4", f"1-{RELEASED}.json"),
        ("mixed-q4", f"2-{MIXED}.json"),
    ):
        if digest(serving / filename) != summary["raw_sha256"][filename]:
            raise ValueError("serving reference digest mismatch")
        real[arm] = json.loads((serving / filename).read_bytes())
    panels = {}
    args = {
        "full-bf16": ["bf16"],
        "full-q4": ["affine4"],
        "compact-bf16": ["bf16", bundle],
        "compact-q4": ["affine4", bundle],
        "mixed-q4": ["affine4", candidate],
    }
    hashes = {}
    scored = {}
    disagreements = {}
    output.mkdir()
    for arm, flags in args.items():
        batch = invoke(engine, target, flags, [r["request"] for r in rows], True)
        path = output / f"{arm}.json"
        write(path, batch)
        hashes[path.name] = digest(path)
        missed = []
        for i, (record, row, reference) in enumerate(
            zip(rows, batch, real["direct"], strict=True)
        ):
            simulated = replay(
                row, reference["token_ids"], record["request"]["max_new_tokens"]
            )
            if arm in real and simulated != counts(real[arm][i]):
                missed.append(
                    {
                        "panel": record["panel"],
                        "id": record["id"],
                        "simulated": simulated,
                        "live": counts(real[arm][i]),
                    }
                )
        if arm in real:
            disagreements[arm] = missed
        scored[arm] = batch
    for panel in PANELS:
        selected = [i for i, c in enumerate(rows) if c["panel"] == panel]
        # The direct reference fixes every anchor. Exclude target stop rows from recall.
        scores = {
            a: [v for i in selected for v in batches[i]["anchors"] if v[1] not in EOS]
            for a, batches in scored.items()
        }
        reference = [r[:2] for r in scores["full-bf16"]]
        if any([r[:2] for r in values] != reference for values in scores.values()):
            raise ValueError("drafts were scored on different histories")
        results = {
            a: {
                "top1": sum(r[3] == 1 for r in v),
                "top8": sum(r[3] <= 8 for r in v),
                "gold_logit_tied": sum(r[4] > 1 for r in v),
            }
            for a, v in scores.items()
        }
        transitions = {}
        for a, b in (
            ("full-bf16", "full-q4"),
            ("full-bf16", "compact-bf16"),
            ("compact-bf16", "compact-q4"),
            ("compact-q4", "mixed-q4"),
            ("compact-q4", "full-bf16"),
        ):
            pairs = [
                (x[3] == 1, y[3] == 1)
                for x, y in zip(scores[a], scores[b], strict=True)
            ]
            transitions[a + "_to_" + b] = {
                "both_correct": pairs.count((True, True)),
                "lost": pairs.count((True, False)),
                "recovered": pairs.count((False, True)),
                "both_wrong": pairs.count((False, False)),
            }
        panels[panel] = {
            "nonterminal_anchors": len(reference),
            "heads": results,
            "transitions": transitions,
        }
    write(
        output / "summary.json",
        {
            "engine": digest(engine),
            "registered": digest(HERE / "compact-prefix-attribution.md"),
            "serving_reference": digest(serving / "summary.json"),
            "mixed_weight": weight,
            "raw_sha256": hashes,
            "schedule_disagreements": disagreements,
            "panels": panels,
        },
    )


def check_stops(engine, serving_engine, target, bundle, reference, output):
    """Replay natural stops with one or two known output tokens left in the prompt."""
    release = json.loads((HERE / "compact-prompt-cache-results.json").read_bytes())[
        "serving"
    ]
    originals = []
    for filename in ("0-direct.json", f"2-{RELEASED}.json"):
        if digest(reference / filename) != release["timed_raw_sha256"][filename]:
            raise ValueError("reference differs from released serving evidence")
        originals.append(json.loads((reference / filename).read_bytes()))
    frozen = plan()
    cases = [frozen[0]["request"]]
    for case, archived in zip(frozen, originals[0], strict=True):
        ids = archived["token_ids"]
        if 2 <= len(ids) < case["request"]["max_new_tokens"]:
            for rest in (1, 2):
                cases.append(
                    {
                        "token_ids": case["request"]["token_ids"] + ids[:-rest],
                        "max_new_tokens": 8,
                    }
                )
    cases.extend(dict(cases[1], max_new_tokens=n) for n in (1, 2))
    direct = invoke(serving_engine, target, ["direct"], cases, False)
    live = invoke(serving_engine, target, [RELEASED, bundle], cases, True)
    trace = invoke(engine, target, ["affine4", bundle], cases, True)
    if direct[0]["token_ids"] != originals[0][0]["token_ids"] or counts(
        live[0]
    ) != counts(originals[1][0]):
        raise ValueError("fresh control differs from released output or schedule")
    records = []
    for req, d, c, r in zip(cases, direct, live, trace, strict=True):
        if d["token_ids"] != c["token_ids"]:
            raise ValueError("stop control differs from direct")
        reconstructed = replay(r, d["token_ids"], req["max_new_tokens"])
        if reconstructed != counts(c):
            raise ValueError("stop-boundary serving counters disagree")
        records.append(
            {
                "request": req,
                "direct": d["token_ids"],
                "counts": reconstructed,
                "trace": r,
            }
        )
    matched_eos = sum(
        any(a[1] in EOS and a[1] == a[2] for a in r["trace"]["anchors"])
        for r in records
    )
    if not matched_eos:
        raise ValueError("did not exercise an EOS prediction matching the target")
    write(
        output / "stop-edges.json",
        {
            "engine": digest(engine),
            "serving_engine": digest(serving_engine),
            "matched_eos": matched_eos,
            "records": records,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "target", "bundle", "students", "serving", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--stop-reference",
        type=Path,
        help="v0.3.6 serving evidence for an additional natural-stop check",
    )
    parser.add_argument(
        "--serving-engine",
        type=Path,
        help="v0.3.6 timing executable for the natural-stop check",
    )
    options = vars(parser.parse_args())
    reference, timing = options.pop("stop_reference"), options.pop("serving_engine")
    if (reference is None) != (timing is None):
        parser.error("stop-reference and serving-engine are required together")
    run(**options)
    if reference is not None:
        check_stops(
            options["engine"],
            timing,
            options["target"],
            options["bundle"],
            reference,
            options["output"],
        )
