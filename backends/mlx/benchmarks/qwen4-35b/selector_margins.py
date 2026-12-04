"""Report first-choice switches by public score margin on the fitted projection's development panel."""

import argparse
import json
from pathlib import Path

import torch
from calibrate import digest
from fit_projection import examples
from safetensors import safe_open


def margin_table(batch, delta):
    features, logits, gold, _, _ = batch
    best = logits.topk(2, dim=1).values
    margins = best[:, 0] - best[:, 1]
    original = logits.argmax(-1) == gold
    fitted = (logits + features @ delta).argmax(-1) == gold
    stats = []
    lower = 0
    for upper in (0.25, 1.0, 2.0, float("inf")):
        group = (margins >= lower) & (margins < upper)
        stats.append(
            {
                "lower": lower,
                "upper": upper if upper < float("inf") else None,
                "covered": int(group.sum()),
                "public_correct": int((group & original).sum()),
                "candidate_correct": int((group & fitted).sum()),
                "recovered": int((group & ~original & fitted).sum()),
                "lost": int((group & original & ~fitted).sum()),
            }
        )
        lower = upper
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("development", "parent", "receipt"):
        p.add_argument("--" + flag, required=True, type=Path)
    args = p.parse_args()
    fit = json.loads(args.receipt.read_text())
    panel = json.loads(args.development.read_text())
    if (
        digest(args.development) != fit["trace_sha256"]["selector_test"]
        or digest(args.parent / "model.safetensors") != fit["parent_sha256"]
    ):
        raise ValueError("wrong projection fit inputs")
    with safe_open(args.parent / "model.safetensors", framework="pt") as weights:
        batch = examples(
            panel["runs"], weights.get_tensor("candidate_selector.successor_codebook")
        )
    gains = torch.tensor(fit["gains"])
    table = margin_table(batch, gains - 1)
    print(
        json.dumps(
            {
                "development_sha256": digest(args.development),
                "candidate_sha256": fit["candidate_sha256"],
                "gain_range": [float(gains.min()), float(gains.max())],
                "near_bound": int(((gains - 1).abs() > 0.39).sum()),
                "by_public_margin": table,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
