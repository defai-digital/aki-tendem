"""Estimate the target time available to pay for a margin-gated two-token verifier."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from compact_mtp import HERE, digest
from direct_features import EOS, read
from feature_basis import inputs
from feature_distill import multilingual
from feature_streams import load_streams, prefix_features
from feature_student import pairs, predict
from safetensors.torch import load_file


def proposals(groups, layout, model, head):
    before, _ = pairs(groups)
    scores = []
    ids = []
    for x in prefix_features(before, layout).split(32):
        h = mx.array(predict(x, model).numpy()).astype(mx.bfloat16)
        logits = h @ head.T
        # Resolve greedy ties by the same argmax rule as the direct feature study.
        top = mx.partition(logits, kth=logits.shape[1] - 2, axis=1)[:, -2:].astype(
            mx.float32
        )
        ids.extend(mx.argmax(logits, axis=1).tolist())
        scores.extend(mx.abs(top[:, 1] - top[:, 0]).tolist())
    ends = np.cumsum([len(g) - 1 for g in groups])[:-1]
    return list(
        zip(
            np.split(np.array(ids), ends), np.split(np.array(scores), ends), strict=True
        )
    )


def budget(groups, predictions, threshold, single, pair):
    rounds = attempts = paired = accepted = 0
    for g, (ids, margins) in zip(groups, predictions, strict=True):
        tokens = g["token"]
        if len(ids) != len(tokens) - 1 or len(margins) != len(ids):
            raise ValueError("inconsistent candidate trajectory")
        pos = 0
        while pos + 1 < len(tokens):
            rounds += 1
            draft = 32 - pos - 1 > 1
            attempts += int(draft)
            take = draft and margins[pos] >= threshold
            paired += int(take)
            hit = take and ids[pos] == tokens[pos + 1] and tokens[pos + 1] not in EOS
            accepted += int(hit)
            pos += 1 + int(hit)
    forwards = sum(len(g) - 1 for g in groups)
    if rounds + accepted != forwards:
        raise ValueError("incorrect target advancement")
    saved = single * accepted - (pair - single) * paired
    return {
        "direct_singleton_steps": forwards,
        "rounds": rounds,
        "draft_attempts": attempts,
        "two_token_rounds": paired,
        "two_token_accepted": accepted,
        "target_ms_saved": saved,
        "target_only_saving_pct": 100 * saved / (single * forwards)
        if forwards
        else 0.0,
        "break_even_ms_per_attempt": saved / attempts if attempts else 0.0,
    }


def run(rows, extra, fresh, streams, target, models, live, output):
    originals, _, _, _, head = inputs(rows, extra, target)
    originals["multilingual"] = read(fresh, "multilingual", multilingual())
    data, meta = load_streams(streams, originals)
    fit = json.loads((models / "results.json").read_bytes())
    measured = json.loads((live / "summary.json").read_bytes())
    if fit["stream_capture"] != meta["sha256"] or measured["fits_sha256"] != digest(
        models / "results.json"
    ):
        raise ValueError("different training, capture or serving results")
    name = fit["selected_on_validation"]
    arm = fit["arms"][name]
    path = models / name / "token_fit.safetensors"
    if digest(path) != arm["bundle"]["weights"]["token_fit"]:
        raise ValueError("changed candidate")
    model = load_file(path)
    perf_path = HERE / "native-pair-results.json"
    rates = json.loads(perf_path.read_bytes())["interleaved_calibration"]["metrics"][
        "tiles12"
    ]
    single = rates["two_singleton_ms"] / 2
    pair = rates["two_row_ms"]
    panels = ("confirmation", "evolution-panel", "ranked-head-holdout", "multilingual")
    validation = data["validation"]
    pred = proposals(validation, arm["bundle"]["prefix_input"], model, head)
    # Include never pairing. Ties prefer the higher threshold, reducing speculative work.
    candidates = [
        np.inf,
        *sorted(set(np.concatenate([m for _, m in pred])), reverse=True),
    ]
    threshold = max(
        candidates,
        key=lambda t: budget(validation, pred, t, single, pair)["target_ms_saved"],
    )
    report = {
        "selected_threshold": None if np.isinf(threshold) else float(threshold),
        "calibration_sha256": digest(perf_path),
        "single_ms": single,
        "pair_ms": pair,
        "validation": budget(validation, pred, threshold, single, pair),
        "panels": {},
    }
    phases = {p: [] for p in panels}
    for i, lane in enumerate(measured["order"]):
        if lane != "selected":
            continue
        trace = live / f"{i}-{lane}.json"
        if digest(trace) != measured["raw_sha256"][trace.name]:
            raise ValueError("timing trace changed")
        records = json.loads(trace.read_bytes())
        for p in panels:
            n = len(data[p])
            part, records = records[:n], records[n:]
            phases[p].append(
                sum(x["mtp"]["draft_us"] for x in part)
                / 1000
                / sum(x["mtp"]["proposed"] for x in part)
            )
        if records:
            raise ValueError("unexpected extra timing rows")
    for p in panels:
        pred = proposals(data[p], arm["bundle"]["prefix_input"], model, head)
        always = budget(data[p], pred, 0.0, single, pair)
        expected = arm[p]["totals"][2:]
        if [
            always[k] for k in ("rounds", "two_token_rounds", "two_token_accepted")
        ] != expected:
            raise ValueError("all-pair trajectory differs from checked live replay")
        gated = budget(data[p], pred, threshold, single, pair)
        gated["observed_singleton_draft_ms_per_attempt"] = phases[p]
        report["panels"][p] = gated
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "rows",
        "extra",
        "fresh",
        "streams",
        "target",
        "models",
        "live",
        "output",
    ):
        p.add_argument("--" + flag, type=Path, required=True)
    run(**vars(p.parse_args()))
