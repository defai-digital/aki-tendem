"""Isolate data coverage and token-aware decoder training at fixed serving cost."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np
import torch
from compact_mtp import HERE, INDEX, digest
from direct_features import SPLITS, capture, prompts, read
from feature_student import (
    HEAD,
    RANK,
    SEED,
    features,
    fit,
    norm,
    pairs,
    predict,
    replay_singletons,
    select,
    target_basis,
    tensor,
    token_fit,
)
from safetensors.torch import load_file, save_file

EXTRA = "aaa7a1a2b7c48ec821af0fd4d980594de6285a9d04f70ecf340a2ab66dea818a"


def extra_plans():
    path = HERE / "selector-ablation-panel.json"
    if digest(path) != EXTRA:
        raise ValueError("unexpected extra prompt plan")
    panels = json.loads(path.read_bytes())
    extra = {
        s: [dict(c["request"], max_new_tokens=32) for c in panels[s]]
        for s in ("extra_train", "confirmation")
    }
    requests = [r for s in SPLITS for r in prompts(s)] + [
        r for panel in extra.values() for r in panel
    ]
    if len({tuple(r["token_ids"]) for r in requests}) != len(requests):
        raise ValueError("overlapping training or evaluation requests")
    return extra


def score(groups, model, head, vocabularies=None):
    before, _ = pairs(groups)
    pred = select(predict(features(before, "joint"), model), head)
    return score_predictions(groups, pred, vocabularies)


def score_predictions(groups, pred, vocabularies=None):
    if len(pred) != sum(len(g) - 1 for g in groups):
        raise ValueError("one proposal required per adjacent verified token pair")
    chunks = np.split(pred, np.cumsum([len(g) - 1 for g in groups])[:-1])
    per_request = []
    for g, ids in zip(groups, chunks, strict=True):
        rounds, proposed, accepted = replay_singletons(g, ids, 32).tolist()
        per_request.append(
            [len(ids), int(np.sum(ids == g["token"][1:])), rounds, proposed, accepted]
        )
    result = {
        "totals": np.sum(per_request, axis=0).tolist(),
        "per_request": per_request,
    }
    if vocabularies is not None:
        gold = np.concatenate([g["token"][1:] for g in groups])
        result["gold_exposure"] = exposure_counts(gold, pred, *vocabularies)
    return result


def exposure_counts(gold, predicted, original, extra):
    old = np.isin(gold, original)
    novel = ~old & np.isin(gold, extra)
    return {
        name: [int(mask.sum()), int(np.count_nonzero(mask & (predicted == gold)))]
        for name, mask in (
            ("original", old),
            ("only_extra", novel),
            ("neither", ~(old | novel)),
        )
    }


def inputs(rows, extra, target):
    plans = extra_plans()
    splits = {s: read(rows, s) for s in SPLITS}
    splits.update({s: read(extra, s, plan) for s, plan in plans.items()})
    receipts = {
        s: json.loads(((extra if s in plans else rows) / (s + ".json")).read_bytes())
        for s in splits
    }
    if len({rec["engine"] for rec in receipts.values()}) != 1:
        raise ValueError("different capture binaries")
    index = target / "model.safetensors.index.json"
    if digest(index) != INDEX:
        raise ValueError("unexpected target index")
    key = "language_model.lm_head.weight"
    shard = target / json.loads(index.read_bytes())["weight_map"][key]
    if digest(shard) != HEAD:
        raise ValueError("unexpected target readout")
    head = mx.load(str(shard))[key]
    for split in plans:
        _, after = pairs(splits[split])
        if not np.array_equal(select(tensor(after, "hidden"), head), after["token"]):
            raise ValueError(f"full target head did not reproduce {split}")
    return splits, receipts, shard, key, head


def validation_winner(results):
    # Iteration order breaks exact ties in favor of the smaller corpus, then the frozen basis.
    return min(
        results,
        key=lambda k: (
            results[k]["validation"]["totals"][2],
            -results[k]["validation"]["totals"][1],
        ),
    )


def train(rows, extra, target, output):
    if output.exists():
        raise FileExistsError(output)
    splits, receipts, shard, key, head = inputs(rows, extra, target)
    old = splits["train"]
    steps = 6 * ((sum(len(g) - 1 for g in old) + 63) // 64)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "fit"
        work.mkdir()
        results = {}
        weights = {}
        for name, train_rows in (
            ("original", old),
            ("expanded", old + splits["extra_train"]),
        ):
            a, b = pairs(train_rows)
            x, y = features(a, "joint"), tensor(b, "hidden")
            base = fit(x, target_basis(norm(y), RANK, SEED))
            for learn in (False, True):
                arm = name + ("-learned" if learn else "-frozen")
                model = token_fit(
                    x,
                    y,
                    b["token"],
                    base,
                    head,
                    shard,
                    key,
                    train_decoder=learn,
                    steps=steps,
                )
                folder = work / arm
                folder.mkdir()
                path = folder / "token_fit.safetensors"
                save_file(model, path)
                weights[arm] = load_file(path)
                meta = {
                    "schema": "ax-tendem.feature-student.v1",
                    "target_index": INDEX,
                    "head_shard": HEAD,
                    "rank": RANK,
                    "weights": {"token_fit": digest(path)},
                    "training_requests": len(train_rows),
                    "training_transitions": len(b),
                    "steps": steps,
                    "seed": SEED,
                    "train_decoder": learn,
                    "training_captures": {
                        s: receipts[s]["sha256"]
                        for s in (
                            ("train", "extra_train")
                            if name == "expanded"
                            else ("train",)
                        )
                    },
                }
                (folder / "student.json").write_text(json.dumps(meta, indent=2) + "\n")
                results[arm] = {
                    "bundle": meta,
                    "validation": score(splits["validation"], weights[arm], head),
                }
                print(arm, results[arm]["validation"]["totals"], flush=True)
        selected = validation_winner(results)
        for arm, model in weights.items():
            for s in ("confirmation", "evolution-panel", "ranked-head-holdout"):
                results[arm][s] = score(splits[s], model, head)
        report = {
            "columns": ["transitions", "correct", "rounds", "proposed", "accepted"],
            "selected_on_validation": selected,
            "extra_plan_sha256": EXTRA,
            "capture_engine": receipts["train"]["engine"],
            "captures": {s: rec["sha256"] for s, rec in receipts.items()},
            "arms": results,
        }
        (work / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        work.rename(output)


def coverage(rows, extra, target, output, models):
    splits, _, _, _, head = inputs(rows, extra, target)
    fitted = json.loads((models / "results.json").read_bytes())
    vocabularies = [
        np.unique(np.concatenate([g["token"][1:] for g in splits[k]]))
        for k in ("train", "extra_train")
    ]
    report = {}
    for arm in ("original-frozen", fitted["selected_on_validation"]):
        path = models / arm / "token_fit.safetensors"
        if digest(path) != fitted["arms"][arm]["bundle"]["weights"]["token_fit"]:
            raise ValueError("unexpected student checkpoint")
        model = load_file(path)
        report[arm] = {}
        for split in ("validation", "confirmation", *SPLITS[2:]):
            rec = score(splits[split], model, head, vocabularies)
            if rec["per_request"] != fitted["arms"][arm][split]["per_request"]:
                raise ValueError(
                    "coverage replay changed measured predictions or rounds"
                )
            report[arm][split] = rec["gold_exposure"]
    with output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


def controls(rows, extra, target, output):
    """Use only validation to diagnose initialization, update budget and order effects."""
    if output.exists():
        raise FileExistsError(output)
    splits, receipts, shard, key, head = inputs(rows, extra, target)
    old = splits["train"]
    valid = splits["validation"]
    initial = {}
    data = {}
    for name, train_rows in (
        ("original", old),
        ("expanded", old + splits["extra_train"]),
    ):
        a, b = pairs(train_rows)
        x, y = features(a, "joint"), tensor(b, "hidden")
        initial[name] = fit(x, target_basis(norm(y), RANK, SEED))
        data[name] = x, y, b["token"]
    budgets = {k: 6 * ((len(v[0]) + 63) // 64) for k, v in data.items()}
    report = {
        "capture_engine": receipts["train"]["engine"],
        "validation_capture": receipts["validation"]["sha256"],
        "prefit": {k: score(valid, v, head)["totals"] for k, v in initial.items()},
        "comparisons": [],
    }
    for corpus, (x, y, labels) in data.items():
        for learn in (False, True):
            configs = [
                ("original", budgets["original"], seed)
                for seed in (SEED, SEED + 1, SEED + 2)
            ]
            if corpus == "expanded":
                configs.append(("expanded", budgets["expanded"], SEED))
            for init, steps, seed in configs:
                model = token_fit(
                    x,
                    y,
                    labels,
                    initial[init],
                    head,
                    shard,
                    key,
                    steps=steps,
                    seed=seed,
                    train_decoder=learn,
                )
                report["comparisons"].append(
                    {
                        "prefit": init,
                        "corpus": corpus,
                        "steps": steps,
                        "shuffle_seed": seed,
                        "train_decoder": learn,
                        "validation": score(valid, model, head)["totals"],
                    }
                )

    with output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, flags in (
        ("capture", ("engine", "target", "output")),
        ("fit", ("rows", "extra", "target", "output")),
        ("controls", ("rows", "extra", "target", "output")),
        ("coverage", ("rows", "extra", "target", "output", "models")),
    ):
        command = sub.add_parser(name)
        for flag in flags:
            command.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    action = vars(args).pop("action")
    if action == "capture":
        capture(args.engine, args.target, args.output, extra_plans())
    else:
        torch.set_num_threads(4)
        {"fit": train, "controls": controls, "coverage": coverage}[action](**vars(args))
