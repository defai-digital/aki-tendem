"""Learn bounded per-channel gains on the public selector's served transition features."""

import argparse
import json
from pathlib import Path

import torch
from calibrate import PARENT, PROJECTION, digest, export_scaled_weights
from panel import split_prompts
from safetensors import safe_open
from torch.nn import functional as F


def examples(runs, book):
    rows = []
    weights = []
    for run in runs:
        reached = run["decisions"]
        covered = [r for r in reached if r["gold"] in r["ids"]]
        if not covered:
            raise ValueError("no covered target for a prompt")
        rows.extend(covered)
        weights.extend([1 / (len(runs) * len(covered))] * len(covered))
    ids = torch.tensor([r["ids"] for r in rows])
    transition = torch.tensor([r["transition"] for r in rows])
    features = book[ids].float() * transition[:, None, :]
    edges = torch.tensor([r["edge"] for r in rows])
    rel_error = float((features.sum(-1) - edges).norm() / edges.norm())
    if not 0 <= rel_error < 0.01:
        raise ValueError(f"served transition replay disagrees: {rel_error}")
    logits = edges + torch.tensor([r["unary"] for r in rows])
    gold = torch.tensor([r["ids"].index(r["gold"]) for r in rows])
    served = torch.tensor([r["ids"].index(r["proposal"]) for r in rows])
    if not torch.equal(logits.argmax(-1), served):
        raise ValueError("zero update must reproduce every served parent choice")
    return features, logits, gold, torch.tensor(weights), rel_error


def evaluate(examples, delta):
    features, logits, gold, weights, _ = examples
    scores = logits + features @ delta
    correct = scores.argmax(-1) == gold
    original = logits.argmax(-1) == gold
    return {
        "covered_decisions": len(gold),
        "conditional_nll": float(
            weights @ F.cross_entropy(scores, gold, reduction="none")
        ),
        "recovered": int((correct & ~original).sum()),
        "lost": int((~correct & original).sum()),
        "relative_edge_reconstruction_error": examples[-1],
    }


def solve(examples, penalty, telemetry=None):
    features, logits, gold, weights, _ = examples
    raw = torch.zeros(features.shape[-1], requires_grad=True)
    # Center at the public projection. The bounded residual folds into its rows.
    optimizer = torch.optim.LBFGS([raw], max_iter=65, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        delta = 0.4 * raw.tanh()
        losses = F.cross_entropy(logits + features @ delta, gold, reduction="none")
        objective = weights @ losses + penalty * delta.square().mean()
        objective.backward()
        return objective

    optimizer.step(closure)
    if telemetry is not None:
        state = optimizer.state[raw]
        telemetry.update(
            n_iter=int(state["n_iter"]), func_evals=int(state["func_evals"])
        )
    return 0.4 * raw.detach().tanh()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "coding", "chat", "selector_test", "out"):
        parser.add_argument("--" + key.replace("_", "-"), required=True, type=Path)
    args = parser.parse_args()
    if digest(args.parent / "model.safetensors") != PARENT:
        raise ValueError("expected the public Qwen4 drafter")
    panels = {
        k: json.loads(getattr(args, k).read_text())
        for k in ("coding", "chat", "selector_test")
    }
    manifest = json.loads(Path(__file__).with_name("prompts.json").read_text())
    for split, panel in panels.items():
        if (
            panel["split"] != split
            or panel["draft_sha256"] != PARENT
            or [r["prompt"] for r in panel["runs"]] != split_prompts(manifest, split)
        ):
            raise ValueError(f"wrong trace for {split}")
    for key in ("engine_sha256", "target_index_sha256"):
        if len({p[key] for p in panels.values()}) != 1:
            raise ValueError(f"inconsistent {key}")
    with safe_open(args.parent / "model.safetensors", framework="pt") as weights:
        book = weights.get_tensor("candidate_selector.successor_codebook")
    train = examples(panels["coding"]["runs"] + panels["chat"]["runs"], book)
    dev = examples(panels["selector_test"]["runs"], book)
    choices = {"parent": torch.zeros(256)}
    choices.update({str(p): solve(train, p) for p in (0.05, 0.25, 1.0)})
    scores = {
        k: {"training": evaluate(train, v), "development": evaluate(dev, v)}
        for k, v in choices.items()
    }
    best = min(choices, key=lambda k: scores[k]["development"]["conditional_nll"])
    delta = choices[best]
    record = {
        "selected": best,
        "scores": scores,
        "gains": (1 + delta).tolist(),
        "trace_sha256": {k: digest(getattr(args, k)) for k in panels},
        "target_index_sha256": panels["coding"]["target_index_sha256"],
    }
    export_scaled_weights(
        args.parent, args.out, PROJECTION, (256, 2048), (1 + delta)[:, None], record
    )
    print(json.dumps({"selected": best, "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
