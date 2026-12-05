"""Compare training size and rejection weight on the pinned Qwen4 width-16 traces."""

import argparse
import json
from pathlib import Path

import torch
from calibrate import digest
from fit_evolution_selector import (
    HERE,
    SPLIT_SHA,
    check,
    check_artifacts,
    fit_weights,
    plans,
    reached,
    trace,
)
from fit_projection import evaluate, examples, solve
from safetensors import safe_open

PANEL_SHA = "aaa7a1a2b7c48ec821af0fd4d980594de6285a9d04f70ecf340a2ab66dea818a"


def extra_splits():
    splits, previous_test = plans()
    path = HERE / "selector-ablation-panel.json"
    check(path, PANEL_SHA)
    extra = {
        k: [c["request"] for c in cases]
        for k, cases in json.loads(path.read_text()).items()
    }
    all_requests = [
        *splits["train"],
        *splits["validation"],
        *extra["extra_train"],
        *extra["confirmation"],
        *(c["request"] for c in previous_test),
    ]
    if len({tuple(r["token_ids"]) for r in all_requests}) != len(all_requests):
        raise ValueError("overlapping ablation requests")
    return extra


def capture_extra(args):
    extra = extra_splits()
    args.output.mkdir()
    receipt = {"engine_sha256": digest(args.engine), "split_sha256": PANEL_SHA}
    for k, requests in extra.items():
        receipt[k] = trace(args, k, requests, args.base)
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def checked_runs(directory, plan, sha):
    receipt = json.loads((directory / "receipt.json").read_text())
    if receipt["split_sha256"] != sha:
        raise ValueError("wrong capture split")
    runs = {}
    for k, requests in plan.items():
        for ext, h in zip(("trace", "jsonl"), receipt[k], strict=True):
            check(directory / f"{k}.{ext}", h)
        runs[k] = reached(directory, k, requests)
    return runs, receipt


def compare(args):
    splits, _ = plans()
    base, first = checked_runs(
        args.capture, {k: splits[k] for k in ("train", "validation")}, SPLIT_SHA
    )
    extra, second = checked_runs(args.extra, extra_splits(), PANEL_SHA)
    if first["engine_sha256"] != second["engine_sha256"]:
        raise ValueError("capture both training sizes with the same selector binary")
    with safe_open(args.base / "model.safetensors", framework="pt") as f:
        book = f.get_tensor("candidate_selector.successor_codebook")
    evaluations = {
        k: examples(runs, book)
        for k, runs in (
            ("validation", base["validation"]),
            ("confirmation", extra["confirmation"]),
        )
    }
    zero = torch.zeros(book.shape[1])
    baseline = {k: evaluate(v, zero) for k, v in evaluations.items()}
    arms = []
    for runs in (base["train"], base["train"] + extra["extra_train"]):
        train = examples(runs, book)
        for weight in (1, 2):
            delta = solve((*train[:3], fit_weights(runs, weight), train[-1]), 1.0)
            scores = {k: evaluate(v, delta) for k, v in evaluations.items()}
            qualifies = all(
                v["recovered"] > v["lost"]
                and v["conditional_nll"] < baseline[k]["conditional_nll"]
                for k, v in scores.items()
            )
            arms.append(
                {
                    "training_prompts": len(runs),
                    "miss_weight": weight,
                    "training": evaluate(train, delta),
                    "evaluation": scores,
                    "qualifies": qualifies,
                }
            )
    winner = min(
        (a for a in arms if a["qualifies"]),
        key=lambda a: (
            -min(v["recovered"] - v["lost"] for v in a["evaluation"].values()),
            sum(v["conditional_nll"] for v in a["evaluation"].values()),
        ),
        default=None,
    )
    report = {
        "scope": "Qwen4-35B M2 Ultra MLX released width-16 trajectories, FP32 fixed-path replay.",
        "original_capture": first,
        "additional_capture": second,
        "baseline": baseline,
        "arms": arms,
        "advance": None
        if winner is None
        else [winner["training_prompts"], winner["miss_weight"]],
    }
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command", required=True)
    for cmd, fields in (("capture", ("engine",)), ("compare", ("capture", "extra"))):
        sub = cmds.add_parser(cmd)
        for field in ("base", "target", "output", *fields):
            sub.add_argument("--" + field, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    check_artifacts(args)
    {"capture": capture_extra, "compare": compare}[args.command](args)
