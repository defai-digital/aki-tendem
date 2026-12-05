"""Train a request-local suffix copy decision for the independent feature drafter."""

import argparse
import json
from pathlib import Path

import numpy as np
from compact_mtp import HERE, digest
from direct_features import EOS, prompts, read
from feature_basis import extra_plans, inputs
from feature_distill import multilingual
from feature_student import (
    RANK,
    SEED,
    features,
    fit,
    norm,
    pairs,
    predict,
    select,
    target_basis,
    tensor,
    token_fit,
)
from native_pair import write
from safetensors.torch import load_file

PARENT = "9f12228d6b4e5139e60afe5f54421267225117ce9a3b66f6b273d4b1b54cbbb8"


def copy_candidate(history):
    for width in range(min(4, len(history)), 0, -1):
        suffix = history[-width:]
        successors = [
            history[start + width]
            for start in range(len(history) - width)
            if history[start : start + width] == suffix
        ]
        if successors:
            unanimous = len(set(successors)) == 1
            return successors[-1], 2 * (width - 1) + int(unanimous)
    return None, None


def trajectories(groups, requests, model, head):
    before, _ = pairs(groups)
    predicted = select(predict(features(before, "joint"), model), head)
    offsets = np.cumsum([len(g) - 1 for g in groups])[:-1]
    out = []
    for group, plan, ids in zip(
        groups, requests, np.split(predicted, offsets), strict=True
    ):
        history = plan["token_ids"].copy()
        transitions = []
        for anchor, target, base in zip(
            group["token"][:-1], group["token"][1:], ids, strict=True
        ):
            history.append(int(anchor))
            proposal, bucket = copy_candidate(history)
            transitions.append((int(target), int(base), proposal, bucket))
        out.append((plan["max_new_tokens"], transitions))
    return out


def replay(traces, mask):
    totals = {
        "rounds": 0,
        "proposed": 0,
        "accepted": 0,
        "copied": 0,
        "copy_accepted": 0,
    }
    for cap, trace in traces:
        if len(trace) >= cap:
            raise ValueError("too many transitions for request cap")
        pos = 0
        while pos < len(trace):
            target, base, copy, bucket = trace[pos]
            can_propose = cap - pos - 1 > 1
            use_copy = can_propose and bucket is not None and bool(mask & (1 << bucket))
            hit = (
                can_propose
                and target not in EOS
                and target == (copy if use_copy else base)
            )
            totals["rounds"] += 1
            totals["proposed"] += int(can_propose)
            totals["accepted"] += int(hit)
            totals["copied"] += int(use_copy)
            totals["copy_accepted"] += int(use_copy and hit)
            pos += 1 + int(hit)
    return totals


def run(rows, extra, fresh, target, parent, output):
    weights = parent / "token_fit.safetensors"
    if output.exists():
        raise FileExistsError(output)
    if digest(weights) != PARENT:
        raise ValueError("unexpected feature checkpoint")
    data, receipts, shard, key, head = inputs(rows, extra, target)
    data["multilingual"] = read(fresh, "multilingual", multilingual())
    receipts["multilingual"] = json.loads((fresh / "multilingual.json").read_bytes())
    requests = {
        s: prompts(s)
        for s in ("train", "validation", "evolution-panel", "ranked-head-holdout")
    }
    requests.update(extra_plans(), multilingual=multilingual())
    model = load_file(weights)
    traces = {
        s: trajectories(groups, requests[s], model, head) for s, groups in data.items()
    }
    train = traces["train"] + traces["extra_train"]

    out_of_fold = []
    for source, held_out in (("train", "extra_train"), ("extra_train", "train")):
        before, after = pairs(data[source])
        x, y = features(before, "joint"), tensor(after, "hidden")
        initial = fit(x, target_basis(norm(y), RANK, SEED))
        fold = token_fit(x, y, after["token"], initial, head, shard, key, steps=144)
        out_of_fold.extend(trajectories(data[held_out], requests[held_out], fold, head))

    def best_mask(training):
        def objective(mask):
            perf = replay(training, mask)
            return perf["rounds"], perf["copied"], mask.bit_count(), mask

        return min(range(256), key=objective)

    fitted_mask, mask = best_mask(train), best_mask(out_of_fold)
    baseline = json.loads((HERE / "feature-basis-results.json").read_bytes())["fit"][
        "arms"
    ]["expanded-frozen"]
    result = {}
    for s, trace in traces.items():
        control = replay(trace, 0)
        if (
            s in baseline
            and [control[k] for k in ("rounds", "proposed", "accepted")]
            != baseline[s]["totals"][2:]
        ):
            raise ValueError(f"parent replay differs on {s}")
        result[s] = {
            k: replay(trace, m)
            for k, m in (
                ("control", 0),
                ("in_sample", fitted_mask),
                ("learned", mask),
                ("always_copy", 255),
            )
        }
    write(
        output,
        {
            "mask": mask,
            "in_sample_mask": fitted_mask,
            "validation_requests": {
                name: [replay([t], arm_mask) for t in traces["validation"]]
                for name, arm_mask in (("control", 0), ("learned", mask))
            },
            "fold_totals": {str(m): replay(out_of_fold, m) for m in (0, mask, 255)},
            "weights": PARENT,
            "captures": {s: r["sha256"] for s, r in receipts.items()},
            "splits": result,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("rows", "extra", "fresh", "target", "parent", "output"):
        parser.add_argument("--" + k, required=True, type=Path)
    run(**vars(parser.parse_args()))
