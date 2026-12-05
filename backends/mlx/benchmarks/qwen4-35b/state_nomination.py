"""Fit a multilingual state-to-codebook readout and evaluate fixed-width coverage."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from calibrate import digest
from continuation_nomination import (
    ANSWERS_SHA,
    PANEL,
    PANEL_SHA,
    plans,
    record_membership,
)
from fit_evolution_selector import HERE, check, check_artifacts, trace
from fit_shortlist import TRAIN_PLAN
from panel import shadow_top32
from safetensors import safe_open
from selector_ablation import checked_runs
from selector_gap import panel_items, request_digest, tokenize_panel
from shortlist_results import jsonl
from torch.nn import functional as F

NEW_PANEL = HERE / "state-nomination-prompts.json"
NEW_SHA = "58e6478a292be4309d0a0100e2b11f830b6cc37cbe74b564da090599612e5736"


def states(run):
    x = torch.tensor([r["transition"] for r in run["decisions"]], dtype=torch.float64)
    if x.ndim != 2 or not torch.isfinite(x).all():
        raise ValueError("invalid transition states")
    return F.normalize(x)


def fit(runs, book):
    features, labels, shifted, weights = [], [], [], []
    seen = set()
    for run in runs:
        x = states(run)
        ids = [r["gold"] for r in run["decisions"]]
        y = book[ids].double()
        seen.update(ids)
        features.append(x)
        labels.append(y)
        shifted.append(y.roll(1, dims=0))
        weights.append(
            torch.full((len(x),), 1 / (len(runs) * len(x)), dtype=torch.float64)
        )
    x, w, y = torch.cat(features), torch.cat(weights), torch.cat(labels)
    center, mean = w @ x, w @ y
    x = x - center
    xtw = x.T * w
    reg = torch.eye(x.shape[1], dtype=x.dtype) / 256
    chol = torch.linalg.cholesky(xtw @ x + reg)
    fits = {
        name: torch.cholesky_solve(xtw @ (targets - mean), chol).float()
        for name, targets in (("matched", y), ("shifted", torch.cat(shifted)))
    }
    return center.float(), mean.float(), fits, seen


def top_two(query, book):
    scores = F.normalize(query) @ book.T
    if not torch.isfinite(scores).all():
        raise ValueError("invalid codebook score")
    first = scores.argmax(1, keepdim=True)
    scores.scatter_(1, first, -float("inf"))
    return torch.cat((first, scores.argmax(1, keepdim=True)), dim=1).tolist()


def evaluate(runs, labels, model, ordinary):
    center, mean, fits, seen = model
    constant = top_two(mean[None], ordinary)[0]
    cases, total = [], Counter()
    for (lang, i), run in zip(labels, runs, strict=True):
        rows = run["decisions"]
        x = states(run).float() - center
        counts = Counter(reached=len(rows))
        pairs = {
            name: top_two(x @ coef + mean, ordinary) for name, coef in fits.items()
        }
        pairs["constant"] = [constant] * len(rows)
        for irow, row in enumerate(rows):
            top, gold = shadow_top32(row), row["gold"]
            counts["accepted"] += gold == row["proposal"]
            for k in (16, 32):
                counts[f"covered{k}"] += gold in top[:k]
                counts[f"unseen_outside{k}"] += gold not in seen and gold not in top[:k]
            for name, predictions in pairs.items():
                counts[f"{name}_new_to_top32"] += sum(
                    t not in top for t in predictions[irow]
                )
                ranked = record_membership(
                    counts, name, top, predictions[irow], gold, row["proposal"]
                )
                for k in (16, 32):
                    counts[f"{name}_unseen_recovered{k}"] += (
                        gold not in seen and gold in ranked[:k] and gold not in top[:k]
                    )
        total.update(counts)
        cases.append({"language": lang, "index": i, "counts": counts})
    return {"totals": total, "cases": cases}


def comparison_inputs(args, train, earlier, requests):
    check(args.answers, ANSWERS_SHA)
    all_runs, receipt = checked_runs(args.capture, {"combined": requests}, NEW_SHA)
    prior, previous = checked_runs(args.prior, {"confirmation": earlier}, PANEL_SHA)
    previous_ref = json.loads(
        (HERE / "continuation-nomination-results.json").read_text()
    )["new_capture"]
    if (
        previous != previous_ref
        or previous["requests_sha256"] != request_digest(earlier)
        or receipt["engine_sha256"] != previous["engine_sha256"]
        or receipt["requests_sha256"] != request_digest(requests)
    ):
        raise ValueError("unmatched capture identities")
    outputs = jsonl(args.capture / "combined.jsonl")
    if [x["token_ids"] for x in outputs[: len(train)]] != [
        x["token_ids"] for x in jsonl(args.answers)
    ]:
        raise ValueError("training outputs differ from the pinned direct continuations")
    ordinary_ids = json.loads((args.target / "tokenizer.json").read_text())["model"][
        "vocab"
    ].values()
    if sorted(ordinary_ids) != list(range(len(ordinary_ids))):
        raise ValueError("ordinary vocabulary is not a contiguous prefix")
    with safe_open(args.base / "model.safetensors", framework="pt") as f:
        book = F.normalize(
            f.get_tensor("candidate_selector.successor_codebook").float()
        )
    return (
        all_runs["combined"],
        prior["confirmation"],
        book,
        len(ordinary_ids),
        receipt,
        previous,
    )


def main(args):
    check_artifacts(args)
    train, old, earlier = plans(args.target)
    new = tokenize_panel(args.target, NEW_PANEL, NEW_SHA, train + old + earlier)
    requests = train + new
    if args.command == "capture":
        args.output.mkdir()
        receipt = {
            "split_sha256": NEW_SHA,
            "requests_sha256": request_digest(requests),
            "engine_sha256": digest(args.engine),
            "combined": trace(args, "combined", requests, args.base),
        }
        (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        return
    runs, prior_runs, book, ordinary_count, receipt, previous = comparison_inputs(
        args, train, earlier, requests
    )
    model = fit(runs[: len(train)], book)
    ordinary = book[:ordinary_count]
    panels = {
        k: evaluate(
            rs,
            [(lang, i) for lang, i, _ in panel_items(json.loads(path.read_text()))],
            model,
            ordinary,
        )
        for k, rs, path in (
            ("diagnostic", prior_runs, PANEL),
            ("confirmation", runs[len(train) :], NEW_PANEL),
        )
    }
    confirmation = panels["confirmation"]["totals"]
    advance = all(
        p["totals"][f"matched_net{k}"] > 0
        and p["totals"]["matched_accepted_displaced"] == 0
        for p in panels.values()
        for k in (16, 32)
    ) and all(
        confirmation[f"matched_net{k}"] > confirmation[f"{n}_net{k}"]
        for n in ("constant", "shifted")
        for k in (16, 32)
    )
    report = {
        "scope": "State-conditioned FP32 offline candidate coverage on released MLX paths.",
        "training_plan_sha256": TRAIN_PLAN,
        "training_answers_sha256": ANSWERS_SHA,
        "combined_capture": receipt,
        "prior_capture": previous,
        "training_prompts": len(train),
        "training_reached": sum(len(r["decisions"]) for r in runs[: len(train)]),
        "training_totals": evaluate(
            runs[: len(train)],
            [
                (case["domain"], i)
                for i, case in enumerate(
                    json.loads((HERE / "multilingual-train.json").read_text())["cases"]
                )
            ],
            model,
            ordinary,
        )["totals"],
        "unique_training_labels": len(model[-1]),
        "ordinary_vocabulary": len(ordinary),
        "ordinary_zero_rows": int((ordinary.norm(dim=1) == 0).sum()),
        **panels,
        "advance": advance,
    }
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command", required=True)
    for cmd, fields in (
        ("capture", ("engine",)),
        ("compare", ("answers", "capture", "prior")),
    ):
        sub = cmds.add_parser(cmd)
        for field in ("base", "target", "output", *fields):
            sub.add_argument("--" + field, type=Path, required=True)
    torch.set_num_threads(4)
    main(p.parse_args())
