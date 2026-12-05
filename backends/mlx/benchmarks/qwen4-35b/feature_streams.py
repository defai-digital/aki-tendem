"""Compare target residual streams and token-directed coordinates for the fixed AX readout."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np
import torch
from compact_mtp import HERE, INDEX, digest, serving_env
from direct_features import ROW, SPLITS, groups, prompts, read
from feature_basis import extra_plans, inputs, score_predictions, validation_winner
from feature_distill import multilingual
from feature_student import (
    features,
    norm,
    pairs,
    predict,
    select,
    tensor,
    token_fit,
)
from feature_witness import bounded, check
from safetensors.torch import load_file, save_file

STREAM_ROW = np.dtype([*ROW.descr, ("streams", "<f4", (4, 2048))])


def plans():
    return {
        **{s: prompts(s) for s in SPLITS},
        **extra_plans(),
        "multilingual": multilingual(),
    }


def checked_groups(raw, values, requests):
    if any(v.get("mtp") is not None for v in values):
        raise ValueError("capture must use direct decoding")
    for k in ("hidden", "embedding", "streams"):
        if not np.isfinite(raw[k]).all():
            raise ValueError("non-finite prefix features")
    return groups(raw, [v["token_ids"] for v in values], requests)


def capture(engine, target, output):
    if output.exists():
        raise FileExistsError(output)
    if digest(target / "model.safetensors.index.json") != INDEX:
        raise ValueError("unexpected target")
    panels = plans()
    plan = [r for rs in panels.values() for r in rs]
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "stream"
        work.mkdir()
        path = work / "stream.bin"
        path.touch()
        proc = subprocess.run(
            [engine, target, "direct"],
            check=False,
            input=json.dumps(plan),
            text=True,
            capture_output=True,
            env=dict(serving_env(), AX_TENDEM_STREAM_FEATURES=str(path.resolve())),
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr[-1800:])
        values = [json.loads(line) for line in proc.stdout.splitlines()]
        raw = np.memmap(path, dtype=STREAM_ROW, mode="r")
        runs = checked_groups(raw, values, plan)
        start = 0
        meta = {
            "engine": digest(engine),
            "target": INDEX,
            "sha256": digest(path),
            "sets": {},
        }
        for name, rs in panels.items():
            stop = start + len(rs)
            meta["sets"][name] = {
                "requests": rs,
                "output_ids": [r["token_ids"] for r in values[start:stop]],
                "records": sum(map(len, runs[start:stop])),
            }
            start = stop
        (work / "capture.json").write_text(json.dumps(meta) + "\n")
        work.rename(output)


def load_streams(path, original):
    meta = json.loads((path / "capture.json").read_bytes())
    if meta["target"] != INDEX or digest(path / "stream.bin") != meta["sha256"]:
        raise ValueError("unexpected stream capture")
    raw = np.memmap(path / "stream.bin", dtype=STREAM_ROW, mode="r")
    result = {}
    start = 0
    for name, rs in plans().items():
        rec = meta["sets"][name]
        if rec["requests"] != rs:
            raise ValueError("stream capture request mismatch")
        end = start + rec["records"]
        result[name] = checked_groups(
            raw[start:end],
            [{"mtp": None, "token_ids": ids} for ids in rec["output_ids"]],
            rs,
        )
        for before, after in zip(original[name], result[name], strict=True):
            if any(not np.array_equal(before[f], after[f]) for f in ROW.names):
                raise ValueError(
                    f"stream capture changed canonical feature or token on {name}"
                )
        start = end
    if start != len(raw):
        raise ValueError("trailing stream records")
    return result, meta


def prefix_features(rows, layout):
    if layout == "mixed":
        return features(rows, "joint")
    streams = tensor(rows, "streams")
    if layout == "all":
        hidden = 0.5 * norm(streams.flatten(1))
    elif layout == "first":
        hidden = norm(streams[:, 0])
    else:
        raise ValueError("unknown prefix feature layout")
    return torch.cat([hidden, norm(tensor(rows, "embedding"))], dim=1)


def correct_coordinates(nearest, labels, decoder, bias, head, radius):
    # Training examples only. Keep the starting coordinate for any failure.
    projected = head.astype(mx.float32) @ decoder.T
    offset = head.astype(mx.float32) @ bias
    gold = np.asarray(labels, dtype=np.int32)
    desired = nearest.detach().numpy().copy()
    original = solved = 0
    for start in range(0, len(gold), 32):
        ids = mx.array(gold[start : start + 32])
        initial = mx.array(desired[start : start + len(ids)])
        z = initial
        found = check(z, decoder, bias, head) == ids
        original += int(found.sum().item())
        for _ in range(24):
            pred = check(z, decoder, bias, head)
            direction = projected[ids] - projected[pred]
            margin = (direction * z).sum(1) + offset[ids] - offset[pred]
            length = (direction**2).sum(1)
            change = (
                direction
                * (mx.maximum(1.0 - margin, 0.01) / mx.maximum(length, 1e-12))[:, None]
            )
            z = mx.where(
                found[:, None], z, initial + bounded(z + change - initial, radius)
            )
            found = found | (check(z, decoder, bias, head) == ids)
            mx.eval(z, found)
            if mx.all(found).item():
                break
        desired[start : start + len(ids)] = np.asarray(
            mx.where(found[:, None], z, initial)
        )
        solved += int(found.sum().item())
    return torch.from_numpy(desired), {
        "positions": len(gold),
        "initially_correct": original,
        "finally_correct": solved,
        "max_displacement": radius,
    }


def ridge(x, coords):
    gram = x @ x.T
    gram.diagonal().add_(0.1 * gram.diagonal().mean().clamp_min(1e-12))
    return (x.T @ torch.linalg.solve(gram, coords)).bfloat16().contiguous()


def evaluate(data, model, layout, head, vocabs):
    before, _ = pairs(data)
    pred = select(predict(prefix_features(before, layout), model), head)
    return score_predictions(data, pred, vocabs)


def shift_within_step(steps):
    # Each request contributes at most one row at a given step.
    ids = np.arange(len(steps))
    for pos in np.unique(steps):
        group = np.flatnonzero(steps == pos)
        ids[group] = np.roll(group, 1)
    return ids


def signed_sketch(x, width=2048):
    blocks = x[:, :-width].reshape(len(x), 4, width)
    rng = np.random.default_rng(7351)
    parts = [
        blocks[:, i, rng.permutation(width)]
        * torch.from_numpy(rng.choice(np.array([-1, 1], dtype=np.float32), width))
        for i in range(4)
    ]
    return torch.cat((torch.stack(parts).sum(0), x[:, -width:]), 1)


def train(rows, extra, fresh, streams, target, parent, output, controls=False):
    if output.exists():
        raise FileExistsError(output)
    originals, _, shard, key, head = inputs(rows, extra, target)
    originals["multilingual"] = read(fresh, "multilingual", multilingual())
    data, meta = load_streams(streams, originals)
    release = json.loads((HERE / "feature-basis-results.json").read_bytes())["fit"][
        "arms"
    ]["expanded-frozen"]["bundle"]
    weight = parent / "token_fit.safetensors"
    if (
        digest(weight) != release["weights"]["token_fit"]
        or json.loads((parent / "student.json").read_bytes()) != release
    ):
        raise ValueError("unexpected released comparator")
    model = load_file(weight)
    a, b = pairs(data["train"] + data["extra_train"])
    y = tensor(b, "hidden")
    decoder, bias = model["decoder"].float(), model["bias"].float()
    nearest = (norm(y) - bias) @ torch.linalg.pinv(decoder)
    mixed = prefix_features(a, "mixed")
    negative = predict(mixed, model)
    radius = (
        float(
            torch.linalg.vector_norm(mixed @ model["encoder"].float(), dim=1).quantile(
                0.95
            )
        )
        / 2
    )
    corrected, oracle = correct_coordinates(
        nearest,
        b["token"],
        mx.array(decoder.numpy()),
        mx.array(bias.numpy()),
        head,
        radius,
    )
    vocabs = [np.unique(pairs(data[s])[1]["token"]) for s in ("train", "extra_train")]

    def fit_pair(x, coords):
        base = {**model, "encoder": ridge(x, coords)}
        tuned = token_fit(
            x,
            y,
            b["token"],
            base,
            head,
            shard,
            key,
            steps=144,
            negative_hidden=negative,
        )
        return base, tuned

    if controls:
        valid = data["validation"]
        va, _ = pairs(valid)
        xa = prefix_features(a, "all")
        xv = prefix_features(va, "all")
        donor = shift_within_step(a["step"])

        def repeated(m):
            return torch.cat([m[:, :2048].repeat(1, 4) * 0.5, m[:, 2048:]], 1)

        comparisons = {}
        for name, x, vx, coords in (
            (
                "repeat-mixed",
                repeated(mixed),
                repeated(prefix_features(va, "mixed")),
                nearest,
            ),
            ("signed-sketch", signed_sketch(xa), signed_sketch(xv), nearest),
            (
                "shuffled-prefix",
                torch.cat([xa[donor, :-2048], xa[:, -2048:]], 1),
                xv,
                nearest,
            ),
            ("shuffled-correction", xa, xv, nearest + (corrected - nearest)[donor]),
        ):
            base, tuned = fit_pair(x, coords)
            comparisons[name] = {
                label: score_predictions(valid, select(predict(vx, w), head), vocabs)
                for label, w in (("ridge", base), ("tuned", tuned))
            }
        with output.open("x") as f:
            json.dump(
                {
                    "stream_capture": meta["sha256"],
                    "donors_changed": int(np.sum(donor != np.arange(len(donor)))),
                    "training_rows": len(donor),
                    "validation": comparisons,
                },
                f,
                indent=2,
            )
            f.write("\n")
        return
    panels = (
        "validation",
        "confirmation",
        "evolution-panel",
        "ranked-head-holdout",
        "multilingual",
    )
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "models"
        work.mkdir()
        results = {}
        weights = {}
        for layout in ("mixed", "first", "all"):
            x = prefix_features(a, layout)
            for objective, coords in (("nearest", nearest), ("corrected", corrected)):
                name = layout + "-" + objective
                base, tuned = fit_pair(x, coords)
                folder = work / name
                folder.mkdir()
                path = folder / "token_fit.safetensors"
                save_file(tuned, path)
                bundle = {
                    **release,
                    "schema": "ax-tendem.feature-student.v2",
                    "prefix_input": layout,
                    "coordinate_target": objective,
                    "weights": {"token_fit": digest(path)},
                }
                (folder / "student.json").write_text(
                    json.dumps(bundle, indent=2) + "\n"
                )
                weights[name] = load_file(path)
                results[name] = {
                    "bundle": bundle,
                    "validation_ridge": evaluate(
                        data["validation"], base, layout, head, vocabs
                    ),
                    "validation": evaluate(
                        data["validation"], weights[name], layout, head, vocabs
                    ),
                }
                print(name, results[name]["validation"]["totals"], flush=True)
        winner = validation_winner(results)
        baseline = work / "released"
        baseline.mkdir()
        save_file(model, baseline / "token_fit.safetensors")
        (baseline / "student.json").write_text(json.dumps(release, indent=2) + "\n")
        results["released"] = {"bundle": release}
        weights["released"] = model
        for name in (winner, "released"):
            layout = results[name]["bundle"].get("prefix_input", "mixed")
            for panel in panels:
                results[name][panel] = evaluate(
                    data[panel], weights[name], layout, head, vocabs
                )
        report = {
            "selected_on_validation": winner,
            "parent": "released",
            "columns": ["transitions", "correct", "rounds", "proposed", "accepted"],
            "oracle_training": oracle,
            "capture_binary": meta["engine"],
            "stream_capture": meta["sha256"],
            "captures": {
                s: digest(root / (s + ".bin"))
                for root, sets in (
                    (rows, SPLITS),
                    (extra, extra_plans()),
                    (fresh, ["multilingual"]),
                )
                for s in sets
            },
            "arms": results,
        }
        (work / "results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        work.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action, flags in (
        ("capture", ("engine", "target", "output")),
        ("fit", ("rows", "extra", "fresh", "streams", "target", "parent", "output")),
        (
            "controls",
            ("rows", "extra", "fresh", "streams", "target", "parent", "output"),
        ),
    ):
        sc = sub.add_parser(action)
        for flag in flags:
            sc.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    action = vars(args).pop("action")
    torch.set_num_threads(4)
    if action == "capture":
        capture(**vars(args))
    else:
        train(**vars(args), controls=action == "controls")
