"""Replicate a primary width-screen win across four topics and twelve languages."""

import argparse
import json
from pathlib import Path

from compact_handoff import RELEASED
from compact_mtp import HERE, digest, requests
from compact_pair import measure_peak, plan, validate_bundle
from compact_readout import stage
from compact_width import CANDIDATE, FULL
from multilingual_results import topic_sensitivity
from native_pair import write


def holdout_inputs(direct):
    study = json.loads((HERE / "multilingual-stock-results.json").read_bytes())[
        "raw_sha256"
    ]
    frozen = HERE / "multilingual-holdout.json"
    if digest(frozen) != study["plan"] or digest(direct) != study["direct"]:
        raise ValueError("unexpected multilingual holdout or direct responses")
    rows = [
        dict(c, panel="multilingual-48")
        for c in json.loads(frozen.read_bytes())["cases"]
    ]
    ids = [json.loads(line)["token_ids"] for line in direct.read_text().splitlines()]
    seen = {tuple(c["request"]["token_ids"]) for c in plan()}
    seen.update(
        tuple(req["token_ids"])
        for split in ("train", "validation")
        for req in requests(split)
    )
    holdout = {tuple(c["request"]["token_ids"]) for c in rows}
    if len(holdout) != 48 or not seen.isdisjoint(holdout):
        raise ValueError("holdout overlaps model fitting or screening")
    return rows, ids, study


def compare_topics(output, routes, rows, ids, baseline, candidate):
    observations = [
        {
            "domain": row["domain"],
            "id": row["id"],
            "tokens": [len(v), len(v)],
            "ns_by_pass_then_lane": [[], []],
        }
        for row, v in zip(rows, ids, strict=True)
    ]
    for arm in (baseline, candidate):
        launches = [i for i, a in enumerate((*routes, *reversed(routes))) if a == arm]
        for rep, i in enumerate(launches):
            timed = json.loads((output / "serving" / f"{i}-{arm}.json").read_bytes())
            for obs, row in zip(observations, timed, strict=True):
                obs["ns_by_pass_then_lane"][rep].append(row["elapsed_ns"])
    return topic_sensitivity(observations)


def run(engine, target, bundle, candidate, screen, direct, output):
    validate_bundle(target, bundle)
    result = json.loads((screen / "summary.json").read_bytes())
    protocol = json.loads((screen / "serving/protocol.json").read_bytes())
    weight = digest(candidate / "mtp.safetensors")
    if (
        not result["passed"]
        or result["fit"]["checkpoints"]["fitted"] != weight
        or protocol["comparator_weights"].get(CANDIDATE) != weight
        or result["serving"]["protocol_sha256"]
        != digest(screen / "serving/protocol.json")
    ):
        raise ValueError("missing eligible 384-width screening result")
    rows, ids, study = holdout_inputs(direct)
    output.mkdir(exist_ok=True, parents=True)
    routes = ("direct", RELEASED, CANDIDATE, FULL)
    report = stage(
        engine,
        target,
        bundle,
        output / "serving",
        rows,
        routes,
        {CANDIDATE: candidate},
        ids,
        digest(HERE / "compact-width-holdout.md"),
    )
    sensitivity = compare_topics(output, routes, rows, ids, RELEASED, CANDIDATE)
    panel = report["panels"]["multilingual-48"]
    x, y = (panel["arms"][a]["tps_by_launch"] for a in (CANDIDATE, RELEASED))
    replicated = (
        all(a > b for a, b in zip(x, y, strict=True))
        and panel["comparisons"][f"{CANDIDATE}_vs_{RELEASED}"]["paired_95_pct"][0] > 0
        and sensitivity["topic_bootstrap_95_pct"][0] > 0
    )
    write(output / "serving/summary.json", report)
    write(
        output / "summary.json",
        {
            "replicated": replicated,
            "screen": digest(screen / "summary.json"),
            "heldout_plan": study["plan"],
            "direct": study["direct"],
            "topic_sensitivity": sensitivity,
            "serving": report,
        },
    )


def memory(engine, target, bundle, candidate, reference, output):
    release = json.loads((HERE / "compact-prompt-cache-results.json").read_bytes())[
        "serving"
    ]
    responses = reference / "0-direct.json"
    holdout = json.loads((output / "serving/protocol.json").read_bytes())
    if (
        digest(responses) != release["timed_raw_sha256"][responses.name]
        or holdout["engine"] != digest(engine)
        or holdout["comparator_weights"][CANDIDATE]
        != digest(candidate / "mtp.safetensors")
    ):
        raise ValueError("invalid memory comparison reference or model")
    validate_bundle(target, bundle)
    refs = [row["token_ids"] for row in json.loads(responses.read_bytes())]
    result = measure_peak(
        engine,
        target,
        bundle,
        plan(),
        refs,
        RELEASED,
        CANDIDATE,
        candidate_bundle=candidate,
    )
    write(output / "footprint.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "bundle", "candidate", "screen", "direct", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument(
        "--memory-reference",
        type=Path,
        help="measure peak process footprint after serving, using v0.3.6 reference requests",
    )
    options = vars(parser.parse_args())
    reference = options.pop("memory_reference")
    run(**options)
    if reference:
        memory(
            options["engine"],
            options["target"],
            options["bundle"],
            options["candidate"],
            reference,
            options["output"],
        )
