"""Fit separate transition scales for punctuation/whitespace and other successor IDs."""

import argparse
import json
import string
from pathlib import Path

import numpy as np
from calibrate import PARENT, digest, export_scaled_weights

SYMBOLS = frozenset(string.punctuation + string.whitespace)
VOCAB_SIZE = 248320
TOKENIZER_SHA = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
SPLITS = ("coding", "chat")


def symbol_ids(target):
    from tokenizers import Tokenizer

    path = target / "tokenizer.json"
    if digest(path) != TOKENIZER_SHA:
        raise ValueError("expected the pinned Qwen4 tokenizer")
    tokenizer = Tokenizer.from_file(str(path))
    groups = np.zeros(VOCAB_SIZE, dtype=bool)
    for token in tokenizer.get_vocab(with_added_tokens=False).values():
        text = tokenizer.decode([token], skip_special_tokens=False)
        groups[token] = bool(text) and set(text) <= SYMBOLS
    return groups


def checked_runs(panel, split, target_index, engine, prompts):
    if (
        panel["split"] != split
        or panel["draft_sha256"] != PARENT
        or panel["target_index_sha256"] != target_index
        or panel["engine_sha256"] != engine
        or [r["prompt"] for r in panel["runs"]] != prompts[split]
    ):
        raise ValueError(f"invalid parent traces for {split}")
    return panel["runs"]


def fit(runs, symbols):
    unary, edges, groups, gold, weights = [], [], [], [], []
    for run in runs:
        rows = [r for r in run["decisions"] if r["gold"] in r["ids"]]
        if not rows:
            raise ValueError("each calibration prompt needs a covered decision")
        for row in rows:
            unary.append(row["unary"])
            edges.append(row["edge"])
            groups.append(symbols[row["ids"]])
            gold.append(row["ids"].index(row["gold"]))
            weights.append(1 / (len(runs) * len(rows)))
    unary, edges, groups = map(np.asarray, (unary, edges, groups))
    idx = np.arange(len(gold))

    def nll(other, symbol):
        scores = unary + np.where(groups, symbol, other) * edges
        scores -= scores.max(axis=1, keepdims=True)
        return float(
            np.dot(weights, np.log(np.exp(scores).sum(axis=1)) - scores[idx, gold])
        )

    # Prompt-balanced conditional NLL, quadratic shrinkage to the unmodified codebook.
    def objective(pair):
        other, symbol = pair
        distance = (other - 1) ** 2 + (symbol - 1) ** 2
        return nll(other, symbol) + 0.02 * distance, distance

    grid = [i / 40 for i in range(20, 61)]
    other, symbol = min(((a, b) for a in grid for b in grid), key=objective)
    return {
        "other": other,
        "symbol": symbol,
        "covered_decisions": len(gold),
        "parent_nll": nll(1, 1),
        "candidate_nll": nll(other, symbol),
    }


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("coding", "chat", "parent", "target", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    index = digest(args.target / "model.safetensors.index.json")
    prompts = json.loads(Path(__file__).with_name("prompts.json").read_text())
    panels = {split: json.loads(getattr(args, split).read_text()) for split in SPLITS}
    engine = panels["coding"]["engine_sha256"]
    runs = [
        run
        for split in SPLITS
        for run in checked_runs(panels[split], split, index, engine, prompts)
    ]
    symbols = symbol_ids(args.target)
    fit_record = fit(runs, symbols)
    multipliers = torch.from_numpy(
        np.where(symbols, fit_record["symbol"], fit_record["other"]).astype("float32")
    )
    receipt = export_scaled_weights(
        args.parent,
        args.out,
        "candidate_selector.successor_codebook",
        (VOCAB_SIZE, 256),
        multipliers[:, None],
        {
            "group_fit": fit_record,
            "target_index_sha256": index,
            "tokenizer_sha256": TOKENIZER_SHA,
            "fit_traces": {s: digest(getattr(args, s)) for s in SPLITS},
        },
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
