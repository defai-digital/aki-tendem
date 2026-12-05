"""Compare ordinary and high-gap miss sampling on matched width-16 training rows."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from fit_evolution_selector import HERE, SPLIT_SHA, check, check_artifacts, plans, trace
from fit_projection import evaluate, examples, solve
from selector_ablation import PANEL_SHA, checked_runs, extra_splits
from selector_switches import REPLICATION_SHA, replication_cases

PROMPTS_SHA = "56ef597971af8089cd487ff00a3a3f0f3fd1f4261e0df626d5d06fde710eeb20"
SEEDS = (17, 29, 43)


def tokenize_panel(target, path, expected_sha, previous_requests=()):
    check(path, expected_sha)
    return tokenize_domains(target, json.loads(path.read_text()), previous_requests)


def panel_items(domains):
    for index, group in enumerate(zip(*domains.values(), strict=True)):
        for domain, prompt in zip(domains, group, strict=True):
            yield domain, index, prompt


def tokenize_domains(target, domains, previous_requests=()):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(target, local_files_only=True)
    splits, timing = plans()
    used = {
        tuple(r["token_ids"])
        for rs in (splits["train"], splits["validation"], *extra_splits().values())
        for r in rs
    }
    used.update(tuple(c["request"]["token_ids"]) for c in timing + replication_cases())
    used.update(tuple(r["token_ids"]) for r in previous_requests)
    requests = []
    for _, _, prompt in panel_items(domains):
        ids = tuple(
            tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
                enable_thinking=False,
            )
        )
        if ids in used:
            raise ValueError("repeated tokenized prompt")
        used.add(ids)
        requests.append({"token_ids": list(ids), "max_new_tokens": 56})
    return requests


def fresh_requests(target):
    return tokenize_panel(target, HERE / "selector-gap-prompts.json", PROMPTS_SHA)


def request_digest(requests):
    return hashlib.sha256(
        json.dumps(requests, separators=(",", ":")).encode()
    ).hexdigest()


def capture(args):
    from calibrate import digest

    req = fresh_requests(args.target)
    args.output.mkdir()
    receipt = {
        "engine_sha256": digest(args.engine),
        "split_sha256": PROMPTS_SHA,
        "requests_sha256": request_digest(req),
        "fresh": trace(args, "fresh", req, args.base),
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def matched_samples(runs, seed):
    rng = random.Random(seed)
    arms = {"uniform": [], "high_gap": []}
    counts = {"accepted": 0, "misses": 0, "uniform_high": 0, "high_gap_high": 0}
    for run in runs:
        accepted, misses = [], []
        hard = set()
        rows = run["decisions"]
        for i, row in enumerate(rows):
            gold = row["gold"]
            if gold == row["proposal"]:
                accepted.append(i)
            elif gold in row["ids"]:
                misses.append(i)
                a, b = (row["ids"].index(token) for token in (row["proposal"], gold))
                if (row["unary"][a] + row["edge"][a]) - (
                    row["unary"][b] + row["edge"][b]
                ) > 1:
                    hard.add(i)
        rng.shuffle(accepted)
        rng.shuffle(misses)
        shared = accepted[: (len(accepted) + 1) // 2]
        quota = (len(misses) + 1) // 2
        if not shared and not quota:
            raise ValueError("training prompt has no covered decisions")
        counts["accepted"] += len(shared)
        counts["misses"] += quota
        for name, ordered in (
            ("uniform", misses),
            ("high_gap", sorted(misses, key=lambda i: i not in hard)),
        ):
            selected = ordered[:quota]
            counts[name + "_high"] += len(hard.intersection(selected))
            arms[name].append(
                {"decisions": [rows[i] for i in sorted(shared + selected)]}
            )
    return arms, counts


def score(data, delta):
    features, logits, gold, _, _ = data
    gaps = logits.max(dim=1).values - logits.gather(1, gold[:, None]).flatten()
    recovered = (logits.argmax(-1) != gold) & (
        (logits + features @ delta).argmax(-1) == gold
    )
    metrics = evaluate(data, delta)
    metrics.update(
        high_gap_misses=int((gaps > 1).sum()),
        high_gap_recovered=int((recovered & (gaps > 1)).sum()),
        net=metrics["recovered"] - metrics["lost"],
    )
    return metrics


def matched_captures(args):
    plans_base, _ = plans()
    base, first = checked_runs(args.original, {"train": plans_base["train"]}, SPLIT_SHA)
    extra, second = checked_runs(
        args.extra, {"extra_train": extra_splits()["extra_train"]}, PANEL_SHA
    )
    prior, third = checked_runs(
        args.replication,
        {"replication": [c["request"] for c in replication_cases()]},
        REPLICATION_SHA,
    )
    req = fresh_requests(args.target)
    fresh, fourth = checked_runs(args.fresh, {"fresh": req}, PROMPTS_SHA)
    ref = json.loads((HERE / "selector-ablation-results.json").read_text())
    prev = json.loads((HERE / "selector-switch-results.json").read_text())
    if (
        first["train"] != ref["original_capture"]["train"]
        or second["extra_train"] != ref["additional_capture"]["extra_train"]
        or third["replication"] != prev["replication_capture"]["replication"]
        or fourth["requests_sha256"] != request_digest(req)
        or len({r["engine_sha256"] for r in (first, second, third, fourth)}) != 1
    ):
        raise ValueError("unmatched capture inputs")
    return (
        base["train"] + extra["extra_train"],
        {"prior36": prior["replication"], "fresh24": fresh["fresh"]},
        [first, second, third, fourth],
    )


def compare(args):
    train_runs, panels, receipts = matched_captures(args)
    with safe_open(args.base / "model.safetensors", framework="pt") as f:
        book = f.get_tensor("candidate_selector.successor_codebook")
    evaluations = {k: examples(runs, book) for k, runs in panels.items()}
    trials = []
    for seed in SEEDS:
        arms, counts = matched_samples(train_runs, seed)
        trial = {"seed": seed, "training": counts}
        for name, runs in arms.items():
            delta = solve(examples(runs, book), 1.0)
            trial[name] = {k: score(d, delta) for k, d in evaluations.items()}
        trials.append(trial)
    medians = {}
    for panel in evaluations:
        enriched = [t["high_gap"][panel] for t in trials]
        medians[panel] = {
            "paired_net_over_uniform": median(
                t["high_gap"][panel]["net"] - t["uniform"][panel]["net"] for t in trials
            ),
            "net_over_released": median(v["net"] for v in enriched),
            "high_gap_recovered": median(v["high_gap_recovered"] for v in enriched),
        }
    report = {
        "scope": "M2 Ultra width-16 released paths. Six FP32 bounded selector fits on matched training rows.",
        "receipts": receipts,
        "baseline": {
            k: score(d, torch.zeros(book.shape[1])) for k, d in evaluations.items()
        },
        "trials": trials,
        "medians": medians,
        "advance": all(v > 0 for m in medians.values() for v in m.values()),
    }
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for cmd, fields in (
        ("capture", ("engine",)),
        ("compare", ("original", "extra", "replication", "fresh")),
    ):
        sub = commands.add_parser(cmd)
        for field in ("base", "target", "output", *fields):
            sub.add_argument("--" + field, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    check_artifacts(args)
    {"capture": capture, "compare": compare}[args.command](args)
