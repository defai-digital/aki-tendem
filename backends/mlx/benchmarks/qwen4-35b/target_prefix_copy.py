"""Measure a target-only copy proposer with singleton fallback on uncovered prefixes."""

import argparse
import itertools
import json
from pathlib import Path

from compact_mtp import HERE, digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from direct_features import EOS, prompts, read
from feature_basis import extra_plans
from feature_prefix_copy import copy_candidate
from feature_prefix_live import feature_policy, heldout
from native_pair import write
from original512_affine4 import Q4
from original512_prepacked import measure


def observations(prompt, tokens, *, nominate=copy_candidate):
    history = list(prompt)
    steps = []
    for anchor, gold in itertools.pairwise(tokens):
        history.append(anchor)
        token, bucket = nominate(history)
        steps.append((gold, token, bucket))
    return steps


def schedule(trace, mask, cap):
    pos = rounds = attempts = hits = 0
    while pos < len(trace):
        gold, token, bucket = trace[pos]
        rounds += 1
        tried = pos + 2 < cap and bucket is not None and (mask >> bucket) & 1
        matched = bool(tried and gold == token and gold not in EOS)
        attempts += int(tried)
        hits += int(matched)
        pos += 1 + int(matched)
    return rounds, attempts, hits


def fit_policy(rows, extra):
    traces = []
    for folder, split, plan in (
        (rows, "train", prompts("train")),
        (extra, "extra_train", extra_plans()["extra_train"]),
    ):
        groups = read(folder, split, plan)
        traces.extend(
            (p["max_new_tokens"], observations(p["token_ids"], g["token"].tolist()))
            for p, g in zip(plan, groups, strict=True)
        )

    def read_json(name):
        return json.loads((HERE / name).read_bytes())

    single = (
        read_json("native-pair-results.json")["interleaved_calibration"]["metrics"][
            "tiles12"
        ]["two_singleton_ms"]
        / 2
    )
    pair = read_json("conditional-depth-results.json")["validation"]["arms"][
        "compact-q4-conditional"
    ]
    accepted, rejected = pair["accepted_verify_ms"], pair["rejected_verify_ms"]

    def estimate(mask):
        stats = [schedule(t, mask, cap) for cap, t in traces]
        r, a, h = map(sum, zip(*stats, strict=True))
        cost = (r - a) * single + h * accepted + (a - h) * rejected
        return cost, a, mask.bit_count(), mask

    mask = min(range(256), key=estimate)
    return {
        "mask": mask,
        "ms_per_step": {"single": single, "accepted": accepted, "rejected": rejected},
        "training_requests": len(traces),
        "estimated_training_ms": estimate(mask)[0],
        "singleton_training_ms": estimate(0)[0],
    }


def run(engine, target, four, rows, extra, evidence, feature_fit, output):
    validate_target(target)
    if digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4:
        raise ValueError("unexpected native comparison pack")
    fit = fit_policy(rows, extra)
    cases, refs = heldout(evidence)
    transferred = json.loads(feature_fit.read_bytes())
    feature_policy(transferred)
    fit["transferred_mask"] = transferred["mask"]
    commands = {
        "direct": ["direct"],
        "cost-policy": ["target-copy", str(fit["mask"])],
        Q4: [Q4, four],
        "copy-only": ["target-copy", str(fit["transferred_mask"])],
    }
    measure(
        engine,
        target,
        cases,
        refs,
        None,
        tuple(commands),
        commands,
        [("copy-only", a) for a in ("direct", "cost-policy", Q4)],
        output,
    )
    summary = json.loads((output / "summary.json").read_bytes())
    for i, arm in enumerate(summary["launch_order"]):
        if arm not in ("cost-policy", "copy-only"):
            continue
        mask = fit["transferred_mask"] if arm == "copy-only" else fit["mask"]
        name = f"{i}-{arm}.json"
        result = archived(output / name, summary["raw_sha256"][name])
        for c, r in zip(cases, result, strict=True):
            req = c["request"]
            ids = r["token_ids"]
            # A naturally stopped answer requires one target EOS decision (either terminal ID).
            trajectory = observations(
                req["token_ids"],
                ids + ([EOS[0]] if len(ids) < req["max_new_tokens"] else []),
            )
            actual = r["stats"]
            if (
                schedule(trajectory, mask, req["max_new_tokens"])
                != tuple(actual[k] for k in ("rounds", "proposed", "accepted"))
                or actual["copied"] != actual["proposed"]
            ):
                raise ValueError(f"unreproducible copy schedule on {arm} {c['id']}")
    write(output / "policy.json", fit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "engine",
        "target",
        "four",
        "rows",
        "extra",
        "evidence",
        "feature-fit",
        "output",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    run(**vars(p.parse_args()))
