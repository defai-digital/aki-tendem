"""Explain changed top-16 choices for the frozen 96-prompt equal-weight selector."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

import torch
from calibrate import digest
from fit_evolution_selector import (
    HERE,
    SPLIT_SHA,
    check,
    check_artifacts,
    fit_weights,
    plans,
    trace,
)
from fit_projection import examples, solve
from safetensors import safe_open
from selector_ablation import PANEL_SHA, checked_runs, extra_splits

REPLICATION_SHA = "acf9e788230755b2f9461269918b5f589bf18ae556955bf363bc82fd4efdf062"


def replication_cases():
    source = HERE / "ranked-head-holdout.json"
    check(source, REPLICATION_SHA)
    cases = json.loads(source.read_text())["cases"]
    splits, timing = plans()
    used = {tuple(r["token_ids"]) for r in splits["train"] + splits["validation"]}
    used.update(tuple(c["request"]["token_ids"]) for c in timing)
    used.update(
        tuple(r["token_ids"]) for requests in extra_splits().values() for r in requests
    )
    for c in cases:
        ids = tuple(c["request"]["token_ids"])
        if ids in used:
            raise ValueError("duplicate replication request")
        used.add(ids)
        c["request"] = dict(c["request"], max_new_tokens=56)
    return cases


def capture(args):
    cases = replication_cases()
    args.output.mkdir()
    hashes = trace(args, "replication", [c["request"] for c in cases], args.base)
    receipt = {
        "engine_sha256": digest(args.engine),
        "split_sha256": REPLICATION_SHA,
        "replication": hashes,
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def compare_run(rows, book, delta, half_deltas=()):
    # Keep the served BF16 edge as the baseline. Rebuild only the FP32 update.
    ids = torch.tensor([r["ids"] for r in rows])
    unary = torch.tensor([r["unary"] for r in rows], dtype=torch.float32)
    edge = torch.tensor([r["edge"] for r in rows], dtype=torch.float32)
    trans = torch.tensor([r["transition"] for r in rows], dtype=torch.float32)
    before = unary + edge
    features = book[ids].float() * trans[:, None, :]
    logits = [before + features @ gains for gains in (delta, *half_deltas)]
    if any(not scores.isfinite().all() for scores in logits):
        raise ValueError("non-finite fitted selector score")
    after = logits[0]
    halves = [scores.argmax(-1).tolist() for scores in logits[1:]]
    old = before.argmax(-1).tolist()
    new = after.argmax(-1).tolist()
    events = []
    miss_gaps = []
    accepted = covered = 0
    for i, (r, a, b) in enumerate(zip(rows, old, new, strict=True)):
        parent, fitted = r["ids"][a], r["ids"][b]
        if parent != r["proposal"]:
            raise ValueError("served choice disagrees with replay")
        gold = r["gold"]
        accepted += gold == parent
        covered += gold in r["ids"]
        if gold != parent and gold in r["ids"]:
            miss_gaps.append(float(before[i, a] - before[i, r["ids"].index(gold)]))
        if a == b:
            continue
        events.append(
            {
                "reached_index": i,
                "slot": r["slot"],
                "gold": gold,
                "parent": parent,
                "fitted": fitted,
                "parent_unary_rank": a + 1,
                "fitted_unary_rank": b + 1,
                "gold_covered": gold in r["ids"],
                "half_fit_choices": [r["ids"][h[i]] for h in halves],
                "outcome": "lost"
                if gold == parent
                else "recovered"
                if gold == fitted
                else "both_wrong",
                "parent_minus_fitted_before": float(before[i, a] - before[i, b]),
                "parent_minus_fitted_after": float(after[i, a] - after[i, b]),
                "unary_parent_minus_fitted": float(unary[i, a] - unary[i, b]),
            }
        )
    return events, accepted, covered, miss_gaps


def summarize(runs, cases, book, delta, tokenizer, halves):
    events = []
    counts = Counter()
    miss_gaps = []
    for i, (run, c) in enumerate(zip(runs, cases, strict=True)):
        rows = run["decisions"]
        counts["reached"] += len(rows)
        if not rows:
            continue
        flips, accepted, covered, gaps = compare_run(rows, book, delta, halves)
        miss_gaps.extend(gaps)
        counts["parent_accepted"] += accepted
        counts["covered"] += covered
        for flip in flips:
            counts[flip["outcome"]] += 1
            pieces = {
                k: tokenizer.decode([flip[k]], clean_up_tokenization_spaces=False)
                for k in ("parent", "fitted", "gold")
            }
            events.append(
                {"prompt_index": i, "domain": c["domain"], "pieces": pieces, **flip}
            )
    return {
        "prompts": len(cases),
        "counts": dict(counts),
        "covered_miss_parent_gold_gap": {
            "total": len(miss_gaps),
            "median": median(miss_gaps) if miss_gaps else None,
            "at_most_0_25": sum(gap <= 0.25 for gap in miss_gaps),
            "above_1": sum(gap > 1 for gap in miss_gaps),
        },
        "events": events,
    }


def analyze(args):
    from transformers import AutoTokenizer

    reference = json.loads((HERE / "selector-ablation-results.json").read_text())
    splits, _ = plans()
    base, receipt = checked_runs(
        args.original, {k: splits[k] for k in ("train", "validation")}, SPLIT_SHA
    )
    extra, extra_receipt = checked_runs(args.extra, extra_splits(), PANEL_SHA)
    for capture_receipt, label, names in (
        (receipt, "original_capture", ("train", "validation")),
        (extra_receipt, "additional_capture", ("extra_train", "confirmation")),
    ):
        if any(capture_receipt[k] != reference[label][k] for k in names):
            raise ValueError(
                "input traces differ from the recorded four-arm comparison"
            )
    cases = replication_cases()
    replay, rep_receipt = checked_runs(
        args.replication,
        {"replication": [c["request"] for c in cases]},
        REPLICATION_SHA,
    )
    if len({r["engine_sha256"] for r in (receipt, extra_receipt, rep_receipt)}) != 1:
        raise ValueError("replication requires the same trace binary")
    with safe_open(args.base / "model.safetensors", framework="pt") as f:
        book = f.get_tensor("candidate_selector.successor_codebook")
    train_runs = base["train"] + extra["extra_train"]
    data = examples(train_runs, book)
    delta = solve((*data[:3], fit_weights(train_runs, 1), data[-1]), 1.0)
    halves = []
    for subset in (base["train"], extra["extra_train"]):
        half = examples(subset, book)
        halves.append(solve((*half[:3], fit_weights(subset, 1), half[-1]), 1.0))
    tok = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    confirm_cases = json.loads((HERE / "selector-ablation-panel.json").read_text())[
        "confirmation"
    ]
    confirm = summarize(extra["confirmation"], confirm_cases, book, delta, tok, halves)
    arm = next(
        a
        for a in reference["arms"]
        if (a["training_prompts"], a["miss_weight"]) == (96, 1)
    )
    for k in ("lost", "recovered"):
        if confirm["counts"].get(k, 0) != arm["evaluation"]["confirmation"][k]:
            raise ValueError("confirmation differs from the original replay")
    result = {
        "scope": "M2 Ultra released width-16 verifier trajectories. Fixed-path FP32 choices from the 96-prompt equal-weight fit.",
        "ablation_results_sha256": digest(HERE / "selector-ablation-results.json"),
        "replication_capture": rep_receipt,
        "confirmation": confirm,
        "replication": summarize(
            replay["replication"], cases, book, delta, tok, halves
        ),
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, fields in (
        ("capture", ("engine",)),
        ("analyze", ("original", "extra", "replication")),
    ):
        sub = commands.add_parser(command)
        for field in ("target", "base", "output", *fields):
            sub.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    check_artifacts(args)
    {"capture": capture, "analyze": analyze}[args.command](args)
