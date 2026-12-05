"""Fit native MTP readout column gains to the deployed target's greedy token choices."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from compact_handoff import counts
from compact_mtp import digest, requests, validate_target
from compact_pair import EOS, validate
from compact_prefix_attribution import replay
from compact_prepacked_study import DISK, DISK_WEIGHT
from compact_width_attribution import attempted
from feature_distill import multilingual
from feature_student import HEAD
from native_pair import invoke, write
from safetensors import safe_open

ROW = np.dtype(
    [
        ("anchor", "<u4"),
        ("gold", "<u4"),
        ("rival", "<u4"),
        ("gold_logit", "<f4"),
        ("rival_logit", "<f4"),
        ("hidden", "<f4", 2048),
    ]
)
SCALED = "scaled384-prepacked"


def panels():
    original = requests("train")
    seen = {tuple(r["token_ids"]) for r in original}
    train = original + [
        r
        for r in requests("train", mixed_train=True)
        if tuple(r["token_ids"]) not in seen
    ]
    groups = {
        "train": train,
        "validation": requests("validation"),
        "multilingual": multilingual(),
    }
    ids = [tuple(r["token_ids"]) for rows in groups.values() for r in rows]
    if list(map(len, groups.values())) != [72, 12, 12] or len(set(ids)) != len(ids):
        raise ValueError("unexpected or overlapping calibration requests")
    return groups


def capture(engine, scorer, target, bundle, out):
    validate_target(target)
    if digest(bundle / "mtp.safetensors") != DISK_WEIGHT:
        raise ValueError("unexpected fitted MTP")
    out.mkdir(parents=True, exist_ok=False)
    reqs = panels()["train"]
    rows = invoke(
        scorer, target, ["readout-capture", bundle, out / "train.bin"], reqs, True
    )
    direct = invoke(engine, target, ["direct"], reqs, False)
    baseline = invoke(engine, target, [DISK, bundle], reqs, True)
    for c, r, ref, b in zip(reqs, rows, direct, baseline, strict=True):
        cap = c["max_new_tokens"]
        validate(ref, "direct", cap)
        validate(b, DISK, cap)
        if b["token_ids"] != ref["token_ids"] or replay(
            r, ref["token_ids"], cap
        ) != counts(b):
            raise ValueError("training replay differs from live MTP")
    write(out / "train.json", rows)
    write(
        out / "capture.json",
        {
            "scorer": digest(scorer),
            "engine": digest(engine),
            "binary": digest(out / "train.bin"),
            "rows": digest(out / "train.json"),
            "weight": DISK_WEIGHT,
        },
    )


def features(target, directory):
    receipt = json.loads((directory / "capture.json").read_bytes())
    if (
        digest(directory / "train.bin") != receipt["binary"]
        or digest(directory / "train.json") != receipt["rows"]
    ):
        raise ValueError("changed calibration capture")
    records = np.memmap(directory / "train.bin", dtype=ROW, mode="r")
    cases = json.loads((directory / "train.json").read_bytes())
    rows, weights = [], []
    offset = 0
    for case, req in zip(cases, panels()["train"], strict=True):
        anchors = case["anchors"]
        rs = records[offset : offset + len(anchors)]
        offset += len(anchors)
        for row, (primary, gold, best, _, _) in zip(rs, anchors, strict=True):
            rival = int(row["rival"])
            margin = float(row["gold_logit"] - row["rival_logit"])
            if (
                int(row["anchor"]) != primary
                or int(row["gold"]) != gold
                or not 0 <= rival < 248320
                or rival == gold
                or (best != gold and rival != best)
                or not np.isfinite(margin)
                or (best == gold) != (margin > 0 or (margin == 0 and gold < rival))
            ):
                raise ValueError("invalid pairwise target or competitor")
        indices = attempted(anchors, req["max_new_tokens"])
        rows.extend(rs[indices])
        weights.extend([1 / len(indices)] * len(indices) if indices else [])
    if len(records) != offset or not rows:
        raise ValueError("capture row count differs from traced positions")
    batch = np.array(rows, dtype=ROW)
    x = torch.from_numpy(batch["hidden"].copy())
    if not torch.isfinite(x).all() or np.isin(batch["gold"], list(EOS)).any():
        raise ValueError("invalid training features")
    key = "language_model.lm_head.weight"
    shard = (
        target
        / json.loads((target / "model.safetensors.index.json").read_bytes())[
            "weight_map"
        ][key]
    )
    if digest(shard) != HEAD:
        raise ValueError("unexpected shared BF16 vocabulary projection")
    with safe_open(str(shard), framework="pt") as f:
        ids, inverse = np.unique(
            np.stack([batch["gold"], batch["rival"]]), return_inverse=True
        )
        indices = torch.from_numpy(inverse.reshape(2, -1).astype(np.int64))
        table = f.get_tensor(key)[ids.astype(np.int64)].float()
    margin = torch.from_numpy((batch["gold_logit"] - batch["rival_logit"]).copy())
    return x, table, indices, margin, torch.tensor(weights)


def rounded_table(table, gain):
    folded = (table * mx.array(gain.detach().numpy())).astype(mx.bfloat16)
    weights, scales, biases = mx.quantize(folded, group_size=64, bits=4)
    dense = mx.dequantize(weights, scales, biases, group_size=64, bits=4)
    return torch.from_numpy(np.array(dense.astype(mx.float32)))


def fit(target, out):
    torch.set_num_threads(2)
    hidden, table, (gold, rival), margin, w = features(target, out)
    x = hidden * (table[gold] - table[rival])
    source = mx.array(table.numpy())
    identity = rounded_table(source, torch.ones(x.shape[1]))
    stats = {}
    for name in ("linear", "aware"):
        delta = torch.nn.Parameter(torch.zeros(x.shape[1]))
        opt = torch.optim.Adam([delta], lr=0.01)
        for step in range(81):
            change = x @ delta
            if name == "aware":
                diff = rounded_table(source, 1 + delta) - identity
                actual = (hidden * (diff[gold] - diff[rival])).sum(1)
                change = actual + (change - change.detach())
            adjusted = margin + change
            if step == 80:
                break
            loss = (
                torch.nn.functional.softplus(-adjusted) * w
            ).sum() / w.sum() + 4 * delta.square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                delta.clamp_(-0.125, 0.125)
        gain = 1 + delta.detach()
        path = out / (name + "-gain.json")
        write(path, gain.tolist())
        stats[name] = {
            "positions": len(x),
            "unique_vocab_rows": len(table),
            "before_pairwise_positive": int((margin > 0).sum()),
            "after_pairwise_positive": int((adjusted > 0).sum()),
            "gain_min": float(gain.min()),
            "gain_max": float(gain.max()),
            "gain_sha256": digest(path),
        }
    write(out / "fit.json", stats)


def screen(engine, target, bundle, out):
    receipt = json.loads((out / "capture.json").read_bytes())
    if (
        digest(engine) != receipt["engine"]
        or digest(bundle / "mtp.safetensors") != receipt["weight"]
        or any(
            digest(out / (arm + "-gain.json"))
            != json.loads((out / "fit.json").read_bytes())[arm]["gain_sha256"]
            for arm in ("linear", "aware")
        )
    ):
        raise ValueError("screen engine, weights or gains changed")
    groups = panels()
    reqs = groups["validation"] + groups["multilingual"]
    write(out / "identity.json", [1.0] * 2048)
    arms = {}
    for arm, args in (
        ("direct", ["direct"]),
        ("control", [DISK, bundle]),
        ("identity", [SCALED, bundle, out / "identity.json"]),
        ("linear", [SCALED, bundle, out / "linear-gain.json"]),
        ("aware", [SCALED, bundle, out / "aware-gain.json"]),
    ):
        batch = invoke(engine, target, args, reqs, arm != "direct")
        for i, row in enumerate(batch):
            validate(
                row, "direct" if arm == "direct" else DISK, reqs[i]["max_new_tokens"]
            )
            if arm != "direct" and row["token_ids"] != arms["direct"][i]["token_ids"]:
                raise ValueError("target token mismatch on " + arm)
            if arm == "identity" and counts(row) != counts(arms["control"][i]):
                raise ValueError("identity folding changed the verification schedule")
        arms[arm] = batch
        write(out / (arm + "-screen.json"), batch)
    report = {}
    for name, indices in (("validation", range(12)), ("multilingual", range(12, 24))):
        report[name] = {
            a: list(map(sum, zip(*(counts(arms[a][i]) for i in indices), strict=True)))
            for a in ("control", "linear", "aware")
        }
    total = sum(p["control"][0] for p in report.values())
    results = {}
    for arm in ("linear", "aware"):
        saved = [p["control"][0] - p[arm][0] for p in report.values()]
        results[arm] = {
            "passed": min(saved) >= 0 and sum(saved) / total >= 0.01,
            "rounds_saved": sum(saved),
        }
    write(
        out / "screen.json",
        {"panels": report, "candidates": results, "control_rounds": total},
    )


def audit_training(engine, target, bundle, out):
    rows = json.loads((out / "train.json").read_bytes())
    receipt = json.loads((out / "capture.json").read_bytes())
    if (
        digest(out / "train.json") != receipt["rows"]
        or digest(bundle / "mtp.safetensors") != receipt["weight"]
    ):
        raise ValueError("training replay reference changed")
    reqs = panels()["train"]
    totals = {}
    for arm in ("identity", "linear", "aware"):
        path = out / ("identity.json" if arm == "identity" else arm + "-gain.json")
        batch = invoke(engine, target, [SCALED, bundle, path], reqs, True)
        for request, baseline, row in zip(reqs, rows, batch, strict=True):
            cap = request["max_new_tokens"]
            validate(row, DISK, cap)
            reference = replay(baseline, row["token_ids"], cap)
            if arm == "identity" and counts(row) != reference:
                raise ValueError("identity gain changed the training schedule")
        write(out / (arm + "-train.json"), batch)
        totals[arm] = [
            sum(z) for z in zip(*(counts(row) for row in batch), strict=True)
        ]
    write(
        out / "train-audit.json",
        {"engine": digest(engine), "rounds_proposed_accepted": totals},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "scorer", "target", "bundle", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    capture(**vars(args))
    fit(args.target, args.out)
    screen(args.engine, args.target, args.bundle, args.out)
    audit_training(args.engine, args.target, args.bundle, args.out)
