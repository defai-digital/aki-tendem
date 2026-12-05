"""Replay both mixed precision MTPs on the exact reference trajectories."""

import argparse
import json
from collections import Counter
from pathlib import Path

from compact_handoff import counts
from compact_mtp import HERE, digest, validate_target
from compact_pair import validate
from compact_prefix_attribution import replay
from compact_prepacked_study import DISK, archived
from compact_width_attribution import attempted
from mtp_mixed_experts import DOWN8, GATE8
from native_pair import invoke, write


def run(engine, scorer, target, down, gate, serving, rejections, four_ranks, output):
    validate_target(target)
    if (
        digest(down / "mtp.safetensors") != DOWN8
        or digest(gate / "mtp.safetensors") != GATE8
    ):
        raise ValueError("unexpected mixed expert bundle")
    checks = json.loads((HERE / "original512-affine4-results.json").read_bytes())[
        "serving"
    ]["raw_sha256"]

    def read(n):
        return archived(serving / n, checks[n])

    plan = read("plan.json")
    reqs = [c["request"] for c in plan]
    direct = read("0-direct.json")
    sha4 = json.loads((HERE / "original512-affine4-rank-results.json").read_bytes())[
        "ranks_sha256"
    ]
    sha8 = json.loads((HERE / "compact-packed-width-ranks-results.json").read_bytes())[
        "ranks_sha256"
    ]["512"]
    ranks = {
        "four": archived(four_ranks, sha4),
        "eight": archived(rejections / "ranks-512.json", sha8),
    }
    live = {
        "four": read("3-original512-affine4.json"),
        "eight": read("2-original512-prepacked.json"),
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, bundle in (("mixed-down8", down), ("mixed-gate8", gate)):
        live[name] = invoke(engine, target, [name, bundle], reqs, True)
        write(output / (name + "-serving.json"), live[name])
        ranks[name] = invoke(scorer, target, [name, bundle], reqs, True)
        write(output / (name + "-ranks.json"), ranks[name])
        print(name, flush=True)
    groups = {
        "eight_only": Counter(),
        "four_only": Counter(),
        "both_wrong": Counter(),
        "both_correct": Counter(),
    }
    rounds = Counter()
    for i, (req, ref) in enumerate(zip(reqs, direct, strict=True)):
        cap = req["max_new_tokens"]
        hist = {}
        for name, records in ranks.items():
            if len(live[name]) != len(reqs) or len(records) != len(reqs):
                raise ValueError("incomplete matched runs")
            row = live[name][i]
            validate(row, DISK, cap)
            sr = records[i]
            check = replay(sr, ref["token_ids"], cap)
            if check != counts(row) or row["token_ids"] != ref["token_ids"]:
                raise ValueError("replay schedule or emitted tokens differ")
            hist[name] = sr["anchors"]
            rounds[name] += check[0]
        gold = [a[:2] for a in hist["four"]]
        if any([a[:2] for a in v] != gold for v in hist.values()):
            raise ValueError("target histories differ across precision arms")
        for pos in set(attempted(hist["four"], cap)) & set(
            attempted(hist["eight"], cap)
        ):
            four, eight, d, g = [
                hist[n][pos][3] == 1
                for n in ("four", "eight", "mixed-down8", "mixed-gate8")
            ]
            group = {
                (False, True): "eight_only",
                (True, False): "four_only",
                (False, False): "both_wrong",
                (True, True): "both_correct",
            }[four, eight]
            outcome = {
                (False, False): "neither",
                (True, True): "both",
                (True, False): "down8_only",
                (False, True): "gate8_only",
            }[d, g]
            groups[group][outcome] += 1
    expected = {
        "eight_only": 15,
        "four_only": 6,
        "both_wrong": 227,
        "both_correct": 418,
    }
    if (
        any(sum(g.values()) != expected[n] for n, g in groups.items())
        or rounds["four"] != 703
        or rounds["eight"] != 695
    ):
        raise ValueError("reference comparison differs from v0.3.16")
    write(
        output / "summary.json",
        {
            "engine": digest(engine),
            "scorer": digest(scorer),
            "groups": groups,
            "rounds": rounds,
            "advance_down8": rounds["mixed-down8"] <= 699,
            "raw_sha256": {p.name: digest(p) for p in sorted(output.glob("*.json"))},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in (
        "engine",
        "scorer",
        "target",
        "down",
        "gate",
        "serving",
        "rejections",
        "four-ranks",
        "output",
    ):
        parser.add_argument("--" + k, type=Path, required=True)
    run(**vars(parser.parse_args()))
