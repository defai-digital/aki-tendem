"""Evaluate a continuation-trained next-token table on fixed multilingual draft paths."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from calibrate import digest
from fit_evolution_selector import HERE, aligned_run, check, check_artifacts, trace
from fit_shortlist import TRAIN_PLAN
from panel import shadow_top32, valid_token_id
from selector_ablation import checked_runs
from selector_gap import panel_items, request_digest, tokenize_panel
from selector_scale import HOLDOUT, HOLDOUT_SHA, SOURCES_SHA
from shortlist_results import jsonl

PANEL = HERE / "nomination-prompts.json"
PANEL_SHA = "7172996cf50781c457e97346d9340b862a814972228b3767123f5f1e1c74041e"
ANSWERS_SHA = "2330d3cee2e0d7462864a39d9396ee5293354a13445ea790449778c8959bd2d3"


def plans(target):
    manifest = HERE / "multilingual-train.json"
    check(manifest, TRAIN_PLAN)
    training = [c["request"] for c in json.loads(manifest.read_text())["cases"]]
    previous = tokenize_panel(target, HOLDOUT, HOLDOUT_SHA, training)
    confirmation = tokenize_panel(target, PANEL, PANEL_SHA, training + previous)
    return training, previous, confirmation


def fit(requests, answers):
    support, occurrences, frequency = Counter(), Counter(), Counter()
    seen = set()
    for req, answer in zip(requests, answers, strict=True):
        ids = answer["token_ids"]
        if not 0 < len(ids) <= req["max_new_tokens"] or not all(
            map(valid_token_id, ids)
        ):
            raise ValueError("invalid training continuation")
        seen.update(ids)
        pairs = set()
        for pos in range(1, len(ids)):
            successor = ids[pos]
            frequency[successor] += 1
            for length in range(1, min(2, pos) + 1):
                pair = (tuple(ids[pos - length : pos]), successor)
                occurrences[pair] += 1
                pairs.add(pair)
        support.update(pairs)
    table = defaultdict(list)
    for key, token in sorted(
        support, key=lambda p: (-support[p], -occurrences[p], p[1])
    ):
        if support[key, token] >= 2 and len(table[key]) < 2:
            table[key].append(token)
    popular = sorted(frequency, key=lambda t: (-frequency[t], t))[:2]
    return dict(table), popular, seen, support


def nominate(table, history):
    return table.get(tuple(history[-2:])) or table.get(tuple(history[-1:]), [])


def insert(top, suggestions):
    return list(dict.fromkeys([*top[:14], *suggestions, *top[14:]]))[:32]


def record_membership(counts, name, top, additions, gold, proposal):
    ranked = insert(top, additions)
    for k in (16, 32):
        before, after = gold in top[:k], gold in ranked[:k]
        counts[f"{name}_recovered{k}"] += after and not before
        counts[f"{name}_lost{k}"] += before and not after
        counts[f"{name}_net{k}"] += int(after) - int(before)
    counts[f"{name}_accepted_displaced"] += gold == proposal and gold not in ranked[:16]
    return ranked


def evaluate_prompt(run, tokens, limit, model):
    table, popular, seen, support = model
    counts = Counter()
    for (anchor, slot), row in aligned_run(run, tokens, limit).items():
        pos = anchor + slot + 1
        history = tokens[max(0, pos - 2) : pos]
        suggestions = nominate(table, history)
        top = shadow_top32(row)
        gold = row["gold"]
        counts["reached"] += 1
        counts["accepted"] += row["proposal"] == gold
        counts["triggered"] += bool(suggestions)
        counts["outside32_seen_in_training"] += gold not in top and gold in seen
        counts["outside32_seen_after_predecessor"] += (
            gold not in top and ((history[-1],), gold) in support
        )
        for k in (16, 32):
            counts[f"covered{k}"] += gold in top[:k]
        for name, additions in (
            ("context", suggestions),
            ("frequency", popular[: len(suggestions)]),
        ):
            record_membership(counts, name, top, additions, gold, row["proposal"])
    return counts


def panel_result(path, name, requests, runs, prompts, model, *, diagnostic=False):
    totals, languages, cases = Counter(), defaultdict(Counter), []
    for (lang, index, _), req, run, output in zip(
        panel_items(prompts), requests, runs, jsonl(path / f"{name}.jsonl"), strict=True
    ):
        if diagnostic:
            if lang != "multilingual":
                continue
            lang = ("zh-TW", "fr", "ja", "es", "de", "yue")[index]
        counts = evaluate_prompt(run, output["token_ids"], req["max_new_tokens"], model)
        cases.append({"language": lang, "index": index, "counts": counts})
        totals.update(counts)
        languages[lang].update(counts)
    return {"totals": totals, "languages": languages, "cases": cases}


def advances(diagnostic, confirmation):
    return all(
        t["context_net16"] > 0
        and t["context_net32"] > 0
        and t["context_accepted_displaced"] == 0
        for t in (diagnostic, confirmation)
    ) and all(
        confirmation[f"context_net{k}"] > confirmation[f"frequency_net{k}"]
        for k in (16, 32)
    )


def main(args):
    check_artifacts(args)
    training, previous, requests = plans(args.target)
    if args.command == "capture":
        args.output.mkdir()
        receipt = {
            "split_sha256": PANEL_SHA,
            "requests_sha256": request_digest(requests),
            "engine_sha256": digest(args.engine),
            "confirmation": trace(args, "confirmation", requests, args.base),
        }
        (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        return
    check(args.answers, ANSWERS_SHA)
    model = fit(training, jsonl(args.answers))
    prior, original = checked_runs(args.scale, {"holdout": previous}, SOURCES_SHA)
    new, receipt = checked_runs(args.capture, {"confirmation": requests}, PANEL_SHA)
    reference = json.loads((HERE / "selector-scale-results.json").read_text())[
        "receipts"
    ][-1]
    if (
        original != reference
        or original["requests_sha256"]["holdout"] != request_digest(previous)
        or receipt["requests_sha256"] != request_digest(requests)
        or receipt["engine_sha256"] != original["engine_sha256"]
    ):
        raise ValueError("capture identities do not match")
    diagnostic = panel_result(
        args.scale,
        "holdout",
        previous,
        prior["holdout"],
        json.loads(HOLDOUT.read_text()),
        model,
        diagnostic=True,
    )
    confirmation = panel_result(
        args.capture,
        "confirmation",
        requests,
        new["confirmation"],
        json.loads(PANEL.read_text()),
        model,
    )
    result = {
        "scope": "Offline candidate membership on released width-16 paths; M2 Ultra, 56-token cap.",
        "training_plan_sha256": TRAIN_PLAN,
        "training_answers_sha256": ANSWERS_SHA,
        "training_prompts": len(training),
        "table_size_by_suffix_length": dict(Counter(map(len, model[0]))),
        "frequency_control_ids": model[1],
        "original_capture": original,
        "new_capture": receipt,
        "diagnostic": diagnostic,
        "confirmation": confirmation,
        "advance": advances(diagnostic["totals"], confirmation["totals"]),
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fields in (
        ("capture", ("engine",)),
        ("compare", ("answers", "scale", "capture")),
    ):
        p = commands.add_parser(name)
        for field in ("target", "base", "output", *fields):
            p.add_argument("--" + field, required=True, type=Path)
    main(parser.parse_args())
