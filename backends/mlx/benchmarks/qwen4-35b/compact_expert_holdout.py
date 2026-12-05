"""Replicate a passing affine8 expert screen on the frozen multilingual requests."""

import argparse
import json
from pathlib import Path

from compact_expert_precision import PACKED, WEIGHT, WIDE
from compact_handoff import RELEASED
from compact_mtp import HERE, digest
from compact_pair import validate_bundle
from compact_readout import stage
from compact_width_holdout import compare_topics, holdout_inputs
from native_pair import write


def run(engine, target, bundle, candidate, screen, direct, output):
    validate_bundle(target, bundle)
    prior = json.loads((screen / "summary.json").read_bytes())
    protocol = screen / "serving/protocol.json"
    spec = json.loads(protocol.read_bytes())
    if (
        not prior["passed"]
        or prior["weight"] != WEIGHT
        or digest(candidate / "mtp.safetensors") != WEIGHT
        or digest(protocol) != prior["serving"]["protocol_sha256"]
        or spec["engine"] != digest(engine)
        or spec["comparator_weights"] != {WIDE: WEIGHT, PACKED: WEIGHT}
    ):
        raise ValueError(
            "expected the eligible expert precision screen and same engine"
        )
    rows, ids, source = holdout_inputs(direct)
    output.mkdir(parents=True, exist_ok=True)
    routes = ("direct", RELEASED, WIDE, PACKED)
    report = stage(
        engine,
        target,
        bundle,
        output / "serving",
        rows,
        routes,
        {WIDE: candidate, PACKED: candidate},
        ids,
        digest(HERE / "compact-expert-replication.md"),
    )
    topics = {
        arm: compare_topics(output, routes, rows, ids, arm, PACKED)
        for arm in (RELEASED, WIDE)
    }
    panel = report["panels"]["multilingual-48"]
    new, old = (panel["arms"][arm]["tps_by_launch"] for arm in (PACKED, RELEASED))
    rel = panel["comparisons"][f"{PACKED}_vs_{RELEASED}"]
    wide = panel["comparisons"][f"{PACKED}_vs_{WIDE}"]
    write(
        output / "summary.json",
        {
            "replicated_vs_256": all(a > b for a, b in zip(new, old, strict=True))
            and rel["paired_95_pct"][0] > 0
            and topics[RELEASED]["topic_bootstrap_95_pct"][0] > 0,
            "within_one_percent_of_bf16_384": wide["pct"] >= -1,
            "screen": digest(screen / "summary.json"),
            "heldout_plan": source["plan"],
            "direct": source["direct"],
            "topic_sensitivity": topics,
            "serving": report,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "engine",
        "target",
        "bundle",
        "candidate",
        "screen",
        "direct",
        "output",
    ):
        parser.add_argument("--" + key, required=True, type=Path)
    run(**vars(parser.parse_args()))
