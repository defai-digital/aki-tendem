"""Fit a narrower MTP draft FFN to target-generated coding continuations."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from probe_resident_mtp_tail import MtpTail

parser = argparse.ArgumentParser(description=__doc__)
for name in ("rollouts", "target", "output"):
    parser.add_argument("--" + name, type=Path, required=True)
parser.add_argument("--widths", type=int, nargs="+", default=[8192, 12288, 15360])
parser.add_argument("--solver", choices=["sketch", "reduced-rank"], default="sketch")
args = parser.parse_args()
widths = sorted(set(args.widths))
if not widths or any(w < 256 or w >= 17408 or w % 256 for w in widths):
    parser.error("inner widths must be multiples of 256 below 17408")
out = args.output
out.mkdir(parents=True, exist_ok=False)
pack = args.target
lm = load(str(pack))[0].language_model
mtp = MtpTail(lm, pack / "mtp.safetensors")
w = mtp.weights
down = w["layers.0.mlp.down_proj"]
d2 = np.asarray((down.astype(mx.float32) ** 2).sum(0))
side = mx.load(str(pack / "mtp.safetensors"))
# Matrices are trained against real target-generated continuations; no DFlash2 model participates.
all_rows = {}
meta = {}
for split in ("fit", "cal"):
    root = args.rollouts / split
    for m in json.loads((root / "manifest.json").read_text()):
        name = m["symbol"]
        if name in all_rows:
            raise ValueError(f"duplicate training symbol {name}")
        with np.load(root / m["file"]) as f:
            s = m["anchor_start"]
            tokens = f["tokens"].tolist()
            n = min(len(f["h"]), len(tokens) - s - 1, 100)
            if s < 1 or n < 1:
                raise ValueError(f"empty prompt or continuation in {name}")
            h = mx.array(f["h"][:n])
            prompt = mx.array([tokens[:s]], mx.int32)
            pref = lm.model(prompt)[0, :-1].astype(mx.float16)
            hid = mx.concatenate([pref, h], 0)[None]
            current = mx.array([tokens[1 : s + n]], mx.int32)
            resid, gate, q, k, v = mtp.project(hid, current, 0)
            batch, length, _ = resid.shape
            a = (
                mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=mtp.args.head_dim**-0.5, mask="causal"
                )
                .transpose(0, 2, 1, 3)
                .reshape(batch, length, -1)
            )
            residual = (resid + mtp.linear(a * mx.sigmoid(gate), "layers.0.self_attn.o_proj"))[
                0, s - 1 :
            ]
            x = mtp.norm(residual, "layers.0.post_attention_layernorm")
            act = nn.silu(mtp.linear(x, "layers.0.mlp.gate_proj")) * mtp.linear(
                x, "layers.0.mlp.up_proj"
            )
            assert len(act) == n
            all_rows[name] = (
                np.asarray(act.astype(mx.float16)),
                np.asarray(residual.astype(mx.float16)),
                np.array(tokens[s + 1 : s + n + 1], np.int32),
            )
            meta[name] = split
        if len(all_rows) % 25 == 0:
            print("capture", len(all_rows), flush=True)
names = sorted(k for k, v in meta.items() if v == "fit")
names.sort(key=lambda s: hashlib.sha256(("draft-ffn/" + s).encode()).digest())
dev = names[:18]
fit = names[18:]
held = sorted(k for k, v in meta.items() if v == "cal")


def stack(ix, j):
    return np.concatenate([all_rows[k][j] for k in ix])


A = mx.array(stack(fit, 0))
importance = np.asarray((A.astype(mx.float32) ** 2).mean(0)) * d2
head = lm.model.embed_tokens.as_linear if lm.args.tie_word_embeddings else lm.lm_head


def teacher_pred(x):
    return np.concatenate(
        [np.asarray(mx.argmax(head(x[i : i + 24]), -1)) for i in range(0, len(x), 24)]
    )


def collect(ix):
    a = mx.array(stack(ix, 0))
    res = mx.array(stack(ix, 1))
    y = stack(ix, 2)
    teacher = a @ down.T
    gold = teacher_pred(mtp.norm(res + teacher, "norm"))
    return a, res, y, gold, teacher


devset = collect(dev)
heldset = collect(held)


def assess(dataset, idx, W):
    a, res, y, pred, teacher = dataset
    sub = a[:, idx] @ W.T
    h = mtp.norm(res + sub, "norm")
    actual = teacher_pred(h)
    err = np.asarray(mx.mean((teacher.astype(mx.float32) - sub) ** 2)).item()
    return dict(
        positions=len(y),
        teacher_top=int(np.sum(actual == pred)),
        target_top=int(np.sum(actual == y)),
        original_target_top=int(np.sum(pred == y)),
        mse=err,
    )


reports = []
best = None
for width in widths:
    idx = np.sort(np.argpartition(-importance, width - 1)[:width])
    ix = mx.array(idx)
    selected = A[:, ix]
    base = down[:, ix]
    # Fit a rank-128 correction to the discarded FFN channels. Combining it into the down
    # projection adds no inference operation.
    residual = (A @ down.T - selected @ base.T).astype(mx.float32)
    rng = np.random.default_rng(2931 + width)
    if args.solver == "sketch":
        R = mx.array(rng.normal(0, 1 / np.sqrt(width), (width, 128)).astype(np.float32))
        z = selected.astype(mx.float32) @ R
        gram = z.T @ z
        cross = z.T @ residual
        G = np.asarray(gram)
        C = np.asarray(cross)
        ridge = 0.02 * np.trace(G) / len(G)
        coef = mx.array(np.linalg.solve(G + np.eye(len(G)) * ridge, C).astype(np.float32))
        correction = R @ coef
    else:
        # Range-find the dominant discarded output directions. Fit those directions to every
        # retained channel.
        projection = mx.array(rng.normal(0, 1, (residual.shape[0], 96)).astype(np.float32))
        basis = np.linalg.qr(np.asarray(residual.T @ projection), mode="reduced")[0]
        basis = mx.array(basis)
        _, _, v = np.linalg.svd(np.asarray(residual @ basis), full_matrices=False)
        basis = basis @ mx.array(v[:64].T.copy())
        x = selected.astype(mx.float32)
        std = mx.maximum(mx.sqrt(mx.mean(x * x, axis=0)), 1e-4)
        x = x / std
        b = x.T @ (residual @ basis)
        ridge = 0.02 * len(x)
        # Conjugate gradient solves independent ridge systems without a width-squared Gram matrix.
        z = mx.zeros_like(b)
        residual_grad = b
        direction = b
        norms = (b * b).sum(0)
        for _ in range(20):
            action = x.T @ (x @ direction) + ridge * direction
            alpha = norms / mx.maximum((direction * action).sum(0), 1e-12)
            z = z + direction * alpha
            residual_grad = residual_grad - action * alpha
            updated = (residual_grad * residual_grad).sum(0)
            direction = residual_grad + direction * (updated / mx.maximum(norms, 1e-12))
            norms = updated
            mx.eval(z, direction, residual_grad, norms)
        correction = (z / std[:, None]) @ basis.T
    fitted = (base.astype(mx.float32) + correction.T).astype(mx.bfloat16).astype(mx.float16)
    mx.eval(fitted)
    metrics = assess(devset, ix, fitted)
    raw = assess(devset, ix, base)
    reports.append(dict(width=width, dev=metrics, pruned=raw))
    print("fit", width, metrics, raw, flush=True)
    # Preserve the first-step teacher top token on at least 95%, then prefer the narrower
    # architecture.
    if (
        metrics["teacher_top"] >= 0.95 * metrics["positions"]
        and (
            args.solver == "sketch"
            or metrics["target_top"]
            >= metrics["original_target_top"] - 0.025 * metrics["positions"]
        )
        and (best is None or width < best[0])
    ):
        best = (width, idx, np.asarray(fitted))
    if width == widths[-1] and best is None:
        best = (width, idx, np.asarray(fitted))
    del residual, selected, z, base, fitted, correction
    mx.clear_cache()
width, idx, W = best
ix = mx.array(idx)
final = assess(heldset, ix, mx.array(W))
save = dict(side)
for family in ("gate_proj", "up_proj"):
    key = "mtp.layers.0.mlp." + family + ".weight"
    save[key] = side[key][ix]
save["mtp.layers.0.mlp.down_proj.weight"] = mx.array(W).astype(
    side["mtp.layers.0.mlp.down_proj.weight"].dtype
)
mx.save_safetensors(
    str(out / "ax-draft.safetensors"),
    save,
    metadata={"format": "mlx", "kind": "AX distilled target-block drafter"},
)
metrics = dict(
    solver=args.solver,
    hidden_size=5120,
    teacher_inner=17408,
    selected_inner=width,
    fit=fit,
    selection=dev,
    held=held,
    development=reports,
    held_quality=final,
    checkpoint_bytes=(out / "ax-draft.safetensors").stat().st_size,
    parent_sha256=hashlib.sha256((pack / "mtp.safetensors").read_bytes()).hexdigest(),
)
(out / "results.json").write_text(json.dumps(metrics, indent=2) + "\n")
print("frozen", width, final, flush=True)

manifest = dict(
    format_version=1,
    target_sha256=hashlib.sha256((pack / "axquant_manifest.json").read_bytes()).hexdigest(),
    teacher_sha256=metrics["parent_sha256"],
    student_sha256=hashlib.sha256((out / "ax-draft.safetensors").read_bytes()).hexdigest(),
    inner_size=width,
)
(out / "ax-draft.json").write_text(json.dumps(manifest, indent=2) + "\n")
