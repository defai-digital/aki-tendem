"""Compare full-vocabulary hard and soft targets for a frozen Qwen4 feature readout."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np
import torch
from compact_mtp import HERE, digest
from direct_features import SPLITS, capture, prompts, read
from feature_basis import extra_plans, inputs, score
from feature_student import (
    RANK,
    SEED,
    features,
    fit,
    norm,
    pairs,
    predict,
    select,
    target_basis,
    tensor,
)
from safetensors.torch import load_file, save_file

MULTILINGUAL = "508da1e60fb1a2cfc0d96ccf96555c31a3677635df66631a16a790da99fcfc10"


def multilingual():
    path = HERE / "mlp-multilingual-calibration.json"
    if digest(path) != MULTILINGUAL:
        raise ValueError("unexpected multilingual panel")
    plan = [
        dict(r, max_new_tokens=32) for r in json.loads(path.read_bytes())["validation"]
    ]
    all_requests = [
        r
        for rs in [*extra_plans().values(), *(prompts(s) for s in SPLITS), plan]
        for r in rs
    ]
    if len({tuple(r["token_ids"]) for r in all_requests}) != len(all_requests):
        raise ValueError("overlapping multilingual panel")
    return plan


def moments(logits, projected, offset):
    probabilities = mx.softmax(logits.astype(mx.float32), axis=-1, precise=True)
    return probabilities @ projected, probabilities @ offset


def objective(
    encoder, x, init_coord, projected, offset, expected, expected_bias, temperature=1.0
):
    coord = x @ encoder
    logits = coord @ projected.T + offset
    return (
        temperature**2 * mx.logsumexp(logits / temperature, axis=1)
        - temperature * ((coord * expected).sum(1) + expected_bias)
    ).mean() + 0.1 * mx.square(coord - init_coord).mean()


def teacher_targets(y, labels, head, projected, offset, temperature=1.0):
    exp_rows, exp_bias, mass, entropy, exact = [], [], [], [], []
    for start in range(0, len(y), 32):
        batch = y[start : start + 32]
        logits = (mx.array(batch.numpy()).astype(mx.bfloat16) @ head.T).astype(
            mx.float32
        )
        logits = logits / temperature
        mean, bias = moments(logits, projected, offset)
        lp = logits - mx.logsumexp(logits, axis=1, keepdims=True)
        e = -(mx.exp(lp) * lp).sum(1)
        top = mx.exp(lp.max(1))
        ids = mx.argmax(logits, 1)
        mx.eval(mean, bias, e, top, ids)
        exp_rows.append(mean)
        exp_bias.append(bias)
        entropy.extend(e.tolist())
        mass.extend(top.tolist())
        exact.extend(ids.tolist())
    if not np.array_equal(exact, labels):
        raise ValueError(
            "teacher readout did not reproduce the direct training targets"
        )
    return (
        mx.concatenate(exp_rows),
        mx.concatenate(exp_bias),
        {
            "positions": len(exact),
            "mean_top1_probability": float(np.mean(mass)),
            "mean_entropy_nats": float(np.mean(entropy)),
        },
    )


def optimize(x, base, gradient_for_batch, seed=SEED):
    # Use PyTorch AdamW and the same minibatch permutation as the sampled baseline.
    encoder = torch.nn.Parameter(base["encoder"].float().clone())
    optim = torch.optim.AdamW([encoder], lr=2e-4, weight_decay=0)
    xs = mx.array(x.numpy())
    initial = xs @ mx.array(encoder.detach().numpy())
    mx.eval(initial)
    rng = torch.Generator().manual_seed(seed)
    steps = 0
    while steps < 144:
        for idx in torch.randperm(len(x), generator=rng).split(64):
            i = mx.array(idx.numpy().astype(np.int32))
            g = gradient_for_batch(
                mx.array(encoder.detach().numpy()), xs[i], initial[i], i
            )
            encoder.grad = torch.from_numpy(np.array(g))
            optim.step()
            steps += 1
            if steps == 144:
                break
    return {**base, "encoder": encoder.detach().bfloat16().contiguous()}


def fit_projected(x, base, projected, offset, expected, expected_bias, temperature=1.0):
    grad = mx.grad(objective)

    def gradient(enc, xb, initial, idx):
        return grad(
            enc,
            xb,
            initial,
            projected,
            offset,
            expected[idx],
            expected_bias[idx],
            temperature,
        )

    return optimize(x, base, gradient)


def exact_ce(encoder, x, initial, decoder, bias, head, targets, soft):
    coord = x @ encoder
    logits = ((coord @ decoder + bias).astype(mx.bfloat16) @ head.T).astype(mx.float32)
    if soft:
        gold = (
            mx.softmax((targets @ head.T).astype(mx.float32), axis=1, precise=True)
            * logits
        ).sum(1)
    else:
        gold = mx.take_along_axis(logits, targets[:, None], axis=1).squeeze(1)
    return (mx.logsumexp(logits, axis=1) - gold).mean() + 0.1 * mx.square(
        coord - initial
    ).mean()


def fit_deployed(x, base, head, targets, soft):
    decoder = mx.array(base["decoder"].float().numpy())
    bias = mx.array(base["bias"].float().numpy())
    grad = mx.grad(exact_ce)

    def gradient(enc, xb, initial, idx):
        return grad(enc, xb, initial, decoder, bias, head, targets[idx], soft)

    return optimize(x, base, gradient)


def train(rows, extra, fresh, target, previous, output, controls=False):
    if output.exists():
        raise FileExistsError(output)
    splits, receipts, _, _, head = inputs(rows, extra, target)
    splits["multilingual"] = read(fresh, "multilingual", multilingual())
    receipts["multilingual"] = json.loads((fresh / "multilingual.json").read_bytes())
    if receipts["multilingual"]["engine"] != receipts["train"]["engine"]:
        raise ValueError("inconsistent capture binary")
    a, b = pairs(splits["train"] + splits["extra_train"])
    x, y = features(a, "joint"), tensor(b, "hidden")
    base = fit(x, target_basis(norm(y), RANK, SEED))
    decoder = mx.array(base["decoder"].float().numpy())
    bias = mx.array(base["bias"].float().numpy())
    # Materialize once. Applying softmax in vocabulary space preserves tail mass.
    projected = head.astype(mx.float32) @ decoder.T
    offset = head.astype(mx.float32) @ bias
    mx.eval(projected, offset)
    labels = b["token"]
    ids = mx.array(labels.astype(np.int32))
    soft, soft_bias, teacher = teacher_targets(y, labels, head, projected, offset)
    vocabs = [
        np.unique(np.concatenate([g["token"][1:] for g in splits[s]]))
        for s in ("train", "extra_train")
    ]
    parent = previous / "expanded-frozen"
    parent_meta = json.loads((parent / "student.json").read_bytes())
    parent_path = parent / "token_fit.safetensors"
    published = json.loads((HERE / "feature-basis-results.json").read_bytes())["fit"][
        "arms"
    ]["expanded-frozen"]["bundle"]
    if parent_meta != published or parent_meta["weights"]["token_fit"] != digest(
        parent_path
    ):
        raise ValueError("unexpected original 96-request student")
    if parent_meta["training_captures"] != {
        s: receipts[s]["sha256"] for s in ("train", "extra_train")
    }:
        raise ValueError("changed training captures")
    if controls:
        validation = {}
        for temperature in (2.0, 4.0):
            exp, eb, probabilities = teacher_targets(
                y, labels, head, projected, offset, temperature
            )
            scores = {}
            for name, e, bias_term in (
                ("hard", projected[ids], offset[ids]),
                ("soft", exp, eb),
            ):
                model = fit_projected(
                    x, base, projected, offset, e, bias_term, temperature
                )
                scores[name] = score(splits["validation"], model, head, vocabs)
            validation[str(temperature)] = {"teacher": probabilities, "scores": scores}
        deployed = {}
        for name, supervision in (
            ("hard", ids),
            ("soft", mx.array(y.numpy()).astype(mx.bfloat16)),
        ):
            model = fit_deployed(x, base, head, supervision, name == "soft")
            deployed[name] = score(splits["validation"], model, head, vocabs)
        with output.open("x") as f:
            json.dump(
                {
                    "higher_temperatures": validation,
                    "deployed_bf16_t1": deployed,
                    "validation_capture": receipts["validation"]["sha256"],
                    "steps": 144,
                    "seed": SEED,
                },
                f,
                indent=2,
            )
            f.write("\n")
        return
    results = {}
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "fit"
        work.mkdir()
        for name in ("sampled", "hard", "soft"):
            if name == "sampled":
                model = load_file(parent_path)
                if any(not torch.equal(model[k], base[k]) for k in ("decoder", "bias")):
                    raise ValueError(
                        "published student does not share the fitted readout"
                    )
            else:
                means, biases = (
                    (soft, soft_bias)
                    if name == "soft"
                    else (projected[ids], offset[ids])
                )
                model = fit_projected(x, base, projected, offset, means, biases)
            dest = work / name
            dest.mkdir()
            path = dest / "token_fit.safetensors"
            save_file(model, path)
            model = load_file(path)
            meta = {
                **parent_meta,
                "weights": {"token_fit": digest(path)},
                "objective": name,
            }
            (dest / "student.json").write_text(json.dumps(meta, indent=2) + "\n")
            results[name] = {"bundle": meta}
            for s in (
                "validation",
                "confirmation",
                "evolution-panel",
                "ranked-head-holdout",
                "multilingual",
            ):
                results[name][s] = score(splits[s], model, head, vocabs)
            # Record whether FP32 factorization preserves the actual serving head's greedy decisions.
            val, _ = pairs(splits["validation"])
            vx = features(val, "joint")
            coord = mx.array(vx.numpy()) @ mx.array(model["encoder"].float().numpy())
            approx = mx.argmax(coord @ projected.T + offset, axis=1)
            actual = select(predict(vx, model), head)
            results[name]["factorized_validation_matches"] = int(
                np.count_nonzero(np.asarray(approx) == actual)
            )
            print(name, results[name]["validation"]["totals"], flush=True)
        report = {
            "columns": ["transitions", "correct", "rounds", "proposed", "accepted"],
            "parent": "hard",
            "candidate": "soft",
            "temperature": 1,
            "seed": SEED,
            "steps": 144,
            "teacher": teacher,
            "vocabulary_width": head.shape[0],
            "multilingual_plan": MULTILINGUAL,
            "captures": {s: r["sha256"] for s, r in receipts.items()},
            "engine": receipts["train"]["engine"],
            "arms": results,
        }
        (work / "results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        work.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, flags in (
        ("capture", ("engine", "target", "output")),
        ("fit", ("rows", "extra", "fresh", "target", "previous", "output")),
        ("controls", ("rows", "extra", "fresh", "target", "previous", "output")),
    ):
        p = sub.add_parser(name)
        for f in flags:
            p.add_argument("--" + f, type=Path, required=True)
    args = parser.parse_args()
    action = vars(args).pop("action")
    if action == "capture":
        capture(args.engine, args.target, args.output, {"multilingual": multilingual()})
    else:
        torch.set_num_threads(4)
        train(**vars(args), controls=action == "controls")
