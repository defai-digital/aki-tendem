"""Fit and replay context-conditioned gains on verified width-16 decisions."""

import argparse
import json
from pathlib import Path

import torch
from calibrate import digest
from fit_evolution_selector import HERE, check_artifacts, trace
from fit_projection import examples, solve
from safetensors import safe_open
from selector_ablation import checked_runs
from selector_gap import (
    fresh_requests,
    matched_captures,
    request_digest,
    tokenize_panel,
)
from torch.nn import functional as F

NEW_SHA = "23d8be365dca45e76f303877f631726f833b46c33c1bfc9183a063c36b50818c"


def new_requests(target):
    return tokenize_panel(
        target,
        HERE / "selector-conditioned-prompts.json",
        NEW_SHA,
        fresh_requests(target),
    )


def capture(args):
    requests = new_requests(args.target)
    args.output.mkdir()
    receipt = {
        "split_sha256": NEW_SHA,
        "engine_sha256": digest(args.engine),
        "requests_sha256": request_digest(requests),
        "new16": trace(args, "new16", requests, args.base),
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def dataset(runs, book):
    data = examples(runs, book)
    states = torch.tensor(
        [
            r["transition"]
            for run in runs
            for r in run["decisions"]
            if r["gold"] in r["ids"]
        ]
    )
    if states.shape != (len(data[2]), book.shape[1]) or not states.isfinite().all():
        raise ValueError("invalid covered transition states")
    return data, states


def pca_basis(states, weights, rank=8):
    # Each prompt contributes equally to the covariance, as it does to the loss.
    w = weights.double() / weights.double().sum()
    x = states.double()
    mean = w @ x
    x = x - mean
    eigenvalues, eigenvectors = torch.linalg.eigh(x.T @ (w[:, None] * x))
    variances = eigenvalues[-rank:]
    if not (variances > 1e-12).all():
        raise ValueError("insufficient training variance for the requested rank")
    return mean.float(), (eigenvectors[:, -rank:] / variances.sqrt()).float()


def coordinates(states, basis):
    mean, projection = basis
    return ((states - mean) @ projection).tanh()


def correction(features, coords, bias, mixing):
    gains = 0.4 * (bias + coords @ mixing).tanh()
    return torch.bmm(features, gains.unsqueeze(-1)).squeeze(-1), gains


def train(data, coords, penalty=1.0, telemetry=None):
    features, logits, gold, weights, _ = data
    bias = torch.zeros(features.shape[-1], requires_grad=True)
    mixing = torch.zeros(coords.shape[-1], features.shape[-1], requires_grad=True)
    opt = torch.optim.LBFGS([bias, mixing], max_iter=65, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        update, gains = correction(features, coords, bias, mixing)
        objective = weights @ (
            F.cross_entropy(logits + update, gold, reduction="none")
            + penalty * gains.square().mean(-1)
        )
        objective.backward()
        return objective

    opt.step(closure)
    if telemetry is not None:
        state = opt.state[bias]
        telemetry.update(
            n_iter=int(state["n_iter"]), func_evals=int(state["func_evals"])
        )
    return bias.detach(), mixing.detach()


def metrics(data, scores):
    _, base, gold, weights, _ = data
    if not scores.isfinite().all():
        raise ValueError("invalid replay scores")
    before, after = base.argmax(-1) == gold, scores.argmax(-1) == gold
    gaps = base.amax(-1) - base.gather(1, gold[:, None]).flatten()
    recovered, lost = (~before) & after, before & (~after)
    return {
        "covered": len(gold),
        "conditional_nll": float(
            weights @ F.cross_entropy(scores, gold, reduction="none")
        ),
        "parent_accepted": int(before.sum()),
        "recovered": int(recovered.sum()),
        "lost": int(lost.sum()),
        "net": int(recovered.sum() - lost.sum()),
        "high_gap_misses": int((gaps > 1).sum()),
        "high_gap_recovered": int((recovered & (gaps > 1)).sum()),
    }


def replay(data, coords, static, params):
    features, base, *_ = data
    return {
        "released": metrics(data, base),
        "static": metrics(data, base + features @ static),
        "zero_context": metrics(
            data, base + correction(features, torch.zeros_like(coords), *params)[0]
        ),
        "conditioned": metrics(data, base + correction(features, coords, *params)[0]),
    }


def advances(panel):
    new = panel["conditioned"]
    return (
        new["high_gap_recovered"] > 0
        and new["net"] > max(0, panel["static"]["net"], panel["zero_context"]["net"])
        and new["conditional_nll"] < panel["released"]["conditional_nll"]
    )


def cross_validate(train_runs, book):
    folds = []
    for fold in range(4):
        training = [r for i, r in enumerate(train_runs) if i % 4 != fold]
        validation = [r for i, r in enumerate(train_runs) if i % 4 == fold]
        fit, states = dataset(training, book)
        basis = pca_basis(states, fit[3])
        coords = coordinates(states, basis)
        val, held_states = dataset(validation, book)
        held_coords = coordinates(held_states, basis)
        features, base, *_ = val
        scores = {
            "fold": fold,
            "validation_prompts": len(validation),
            "released": metrics(val, base),
        }
        optimizer = {}
        for penalty in (1, 10):
            telemetry = {}
            static = solve(fit, penalty, telemetry)
            scores[f"static_penalty_{penalty}"] = metrics(val, base + features @ static)
            optimizer[f"static_{penalty}"] = telemetry
        scores["static"] = scores["static_penalty_1"]
        for penalty in (1, 10):
            telemetry = {}
            params = train(fit, coords, penalty, telemetry)
            update, _ = correction(features, held_coords, *params)
            scores[f"penalty_{penalty}"] = metrics(val, base + update)
            optimizer[f"conditioned_{penalty}"] = telemetry
        scores["optimizer"] = optimizer
        folds.append(scores)
    return folds


def compare(args):
    train_runs, panels, receipts = matched_captures(args)
    requests = new_requests(args.target)
    new, receipt = checked_runs(args.new, {"new16": requests}, NEW_SHA)
    if receipt["engine_sha256"] != receipts[0]["engine_sha256"] or receipt[
        "requests_sha256"
    ] != request_digest(requests):
        raise ValueError("new capture uses a different engine or requests")
    panels.update(new)
    with safe_open(args.base / "model.safetensors", framework="pt") as f:
        book = f.get_tensor("candidate_selector.successor_codebook")
    fit, states = dataset(train_runs, book)
    basis = pca_basis(states, fit[3])
    coords = coordinates(states, basis)
    optimizer = {"static": {}, "conditioned": {}}
    static = solve(fit, 1.0, optimizer["static"])
    params = train(fit, coords, 1.0, optimizer["conditioned"])
    scores = {}
    for name, runs in panels.items():
        data, states = dataset(runs, book)
        scores[name] = replay(data, coordinates(states, basis), static, params)
    result = {
        "scope": "Qwen4 width-16 FP32 replay, single M2 Ultra, covered decisions on the released verifier paths.",
        "receipts": [*receipts, receipt],
        "training": replay(fit, coords, static, params),
        "optimizer": optimizer,
        "panels": scores,
        "advance": all(advances(v) for v in scores.values()),
        "training_only_cross_validation": cross_validate(train_runs, book),
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command", required=True)
    for cmd, fields in (
        ("capture", ("engine",)),
        ("compare", ("original", "extra", "replication", "fresh", "new")),
    ):
        sub = cmds.add_parser(cmd)
        for arg in ("base", "target", "output", *fields):
            sub.add_argument("--" + arg, required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    check_artifacts(args)
    {"capture": capture, "compare": compare}[args.command](args)
