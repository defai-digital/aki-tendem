"""Fit a compact single-proposal student on consecutive verified target states."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np
import torch
from compact_mtp import INDEX, digest
from direct_features import EOS, SPLITS, prompts, read
from safetensors import safe_open
from safetensors.torch import load_file, save_file

HEAD = "a96513da886db131a3d2b89d5bf7f047c92aa2e2cb3c6795ba40b2d6f356f821"
INPUTS = {
    "hidden": ("hidden",),
    "anchor": ("embedding",),
    "joint": ("hidden", "embedding"),
}
RANK = 128
SEED = 7351


def pairs(groups):
    # Shift within each request. The next hidden and token are supervision only.
    before = np.concatenate([g[:-1] for g in groups])
    after = np.concatenate([g[1:] for g in groups])
    return before, after


def tensor(rows, key):
    return torch.from_numpy(rows[key].copy()).float()


def norm(x):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)


def features(before, arm):
    return torch.cat([norm(tensor(before, k)) for k in INPUTS[arm]], dim=1)


def target_basis(y, rank, seed):
    center = y.mean(0)
    centered = y - center
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        _, _, vectors = torch.pca_lowrank(centered, q=rank + 16, center=False, niter=4)
    basis = vectors[:, :rank]
    return centered @ basis, basis.T.contiguous(), center


def fit(x, projection):
    coords, decoder, bias = projection
    mean = x.mean(0)
    centered = x - mean
    gram = centered @ centered.T
    gram.diagonal().add_(0.1 * gram.diagonal().mean().clamp_min(1e-12))
    encoder = centered.T @ torch.linalg.solve(gram, coords)
    return {
        k: v.to(torch.bfloat16).contiguous()
        for k, v in {
            "encoder": encoder,
            "decoder": decoder,
            "bias": bias - ((mean @ encoder) @ decoder),
        }.items()
    }


def predict(x, weights):
    return (x @ weights["encoder"].float()) @ weights["decoder"].float() + weights[
        "bias"
    ].float()


def select(hidden, head):
    ids = []
    for x in hidden.split(32):
        values = mx.array(x.numpy()).astype(mx.bfloat16)
        ids.extend(mx.argmax(values @ head.T, axis=1).tolist())
    return np.asarray(ids)


def shortlist(hidden, head):
    # These negatives are training-only. Evaluation always uses the full target head.
    result = []
    for x in hidden.split(32):
        logits = mx.array(x.numpy()).astype(mx.bfloat16) @ head.T
        result.extend(mx.argpartition(-logits, kth=7, axis=1)[:, :8].tolist())
    return torch.tensor(result)


def token_fit(
    x,
    y,
    label,
    base,
    head,
    shard,
    key,
    *,
    train_decoder=False,
    steps=None,
    seed=SEED,
    negative_hidden=None,
):
    original = base["encoder"].float()
    decoder, bias = base["decoder"].float(), base["bias"].float()
    gold = torch.from_numpy(label.astype(np.int64))
    candidates = torch.cat(
        (
            gold[:, None],
            shortlist(y, head),
            shortlist(
                predict(x, base) if negative_hidden is None else negative_hidden, head
            ),
        ),
        dim=1,
    )
    # Keep a single instance of each class, including when the gold is already mined.
    keep = ~torch.tril(
        candidates[:, :, None] == candidates[:, None, :], diagonal=-1
    ).any(2)
    unique, slots = candidates.unique(sorted=True, return_inverse=True)
    with safe_open(shard, framework="pt") as sf:
        table = sf.get_tensor(key)[unique].float()
    rows = (table @ decoder.T)[slots]
    offsets = (table @ bias)[slots]
    encoder = torch.nn.Parameter(original.clone())
    delta = torch.nn.Parameter(torch.zeros_like(decoder)) if train_decoder else None
    params = [encoder] if delta is None else [encoder, delta]
    optim = torch.optim.AdamW(params, lr=2e-4, weight_decay=0)
    rng = torch.Generator().manual_seed(seed)
    batches = (len(x) + 63) // 64
    remaining = 6 * batches if steps is None else steps
    if remaining <= 0:
        raise ValueError("expected positive training step count")
    while remaining:
        for idx in torch.randperm(len(x), generator=rng).split(64):
            coord = x[idx] @ encoder
            scores = (coord[:, None, :] * rows[idx]).sum(-1) + offsets[idx]
            if delta is not None:
                # The frozen and trainable arms share the same base logits, negatives
                # and minibatches. Only this arm can rotate the output basis.
                residual = coord @ delta
                scores = scores + torch.bmm(
                    table[slots[idx]], residual.unsqueeze(2)
                ).squeeze(2)
            loss = torch.nn.functional.cross_entropy(
                scores.masked_fill(~keep[idx], -torch.inf),
                torch.zeros(len(idx), dtype=torch.long),
            )
            loss = loss + 0.1 * (coord - x[idx] @ original).square().mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
            remaining -= 1
            if remaining == 0:
                break
    result = {**base, "encoder": encoder.detach().bfloat16().contiguous()}
    if delta is not None:
        result["decoder"] = (decoder + delta.detach()).bfloat16().contiguous()
    return result


def replay_singletons(group, proposals, cap):
    """Walk verified direct prefixes using the released singleton scheduling rule."""
    if len(group) > cap or len(proposals) != len(group) - 1:
        raise ValueError("incompatible proposals or output cap")
    token = group["token"]
    pos = rounds = drafted = accepted = 0
    while pos + 1 < len(token):
        rounds += 1
        can_draft = cap - pos - 1 > 1
        drafted += int(can_draft)
        match = (
            can_draft and token[pos + 1] not in EOS and proposals[pos] == token[pos + 1]
        )
        accepted += int(match)
        pos += 1 + int(match)
    return np.array([rounds, drafted, accepted], dtype=np.int64)


def evaluate(data, heads, head, projection):
    before, after = pairs(data)
    truth = after["token"]
    audit = select(tensor(after, "hidden"), head)
    _, basis, center = projection
    target = norm(tensor(after, "hidden"))
    within_basis = ((target - center) @ basis.T) @ basis + center
    out = {
        "requests": len(data),
        "transitions": len(after),
        "readout_matches": int((audit == truth).sum()),
        "copy_hidden_matches": int(
            (select(tensor(before, "hidden"), head) == truth).sum()
        ),
        "repeat_anchor_matches": int((before["token"] == truth).sum()),
        "projected_actual_next_hidden_matches": int(
            (select(within_basis, head) == truth).sum()
        ),
        "arms": {},
    }
    for name, weights in heads.items():
        arm = "joint" if name == "token_fit" else name
        proposal = select(predict(features(before, arm), weights), head)
        match = proposal == truth
        ends = np.cumsum([len(g) - 1 for g in data])
        walks = [
            replay_singletons(g, pred, 32)
            for g, pred in zip(data, np.split(proposal, ends[:-1]), strict=True)
        ]
        out["arms"][name] = {
            "replayed_rounds_proposed_accepted": np.sum(walks, axis=0).tolist(),
            "correct": int(match.sum()),
            "per_request": [int(v.sum()) for v in np.split(match, ends[:-1])],
        }
    return out


def data_curve(train, validation, head):
    """Change training prompt count while holding rank, objective and validation fixed."""
    x, y = pairs(validation)
    held = features(x, "joint")
    results = []
    for seed in (7, 17, 27):
        order = np.random.default_rng(seed).permutation(len(train))
        for count in (12, 24):
            selected = order[:count].tolist()
            a, b = pairs([train[i] for i in selected])
            projection = target_basis(norm(tensor(b, "hidden")), RANK, SEED)
            model = fit(features(a, "joint"), projection)
            pred = select(predict(held, model), head)
            results.append(
                {
                    "seed": seed,
                    "prompts": selected,
                    "train_transitions": len(b),
                    "correct": int((pred == y["token"]).sum()),
                    "validation_transitions": len(y),
                }
            )
    return results


def run(rows, target, output):
    if output.exists():
        raise FileExistsError(output)
    index = target / "model.safetensors.index.json"
    if digest(index) != INDEX:
        raise ValueError("unexpected target index")
    key = "language_model.lm_head.weight"
    shard = target / json.loads(index.read_bytes())["weight_map"][key]
    if digest(shard) != HEAD:
        raise ValueError("unexpected target head shard")
    head = mx.load(str(shard))[key]
    engines = {json.loads((rows / f"{s}.json").read_bytes())["engine"] for s in SPLITS}
    all_prompts = [tuple(req["token_ids"]) for s in SPLITS for req in prompts(s)]
    if len(engines) != 1 or len(all_prompts) != len(set(all_prompts)):
        raise ValueError("inconsistent capture engine or overlapping prompt splits")
    train = read(rows, "train")
    before, after = pairs(train)
    projection = target_basis(norm(tensor(after, "hidden")), RANK, SEED)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "student"
        work.mkdir()
        models = {}
        for arm in INPUTS:
            weights = fit(features(before, arm), projection)
            path = work / (arm + ".safetensors")
            save_file(weights, path)
            models[arm] = load_file(path)
        tuned = token_fit(
            features(before, "joint"),
            tensor(after, "hidden"),
            after["token"],
            models["joint"],
            head,
            shard,
            key,
        )
        save_file(tuned, work / "token_fit.safetensors")
        models["token_fit"] = load_file(work / "token_fit.safetensors")
        receipt = {
            "schema": "ax-tendem.feature-student.v1",
            "rank": RANK,
            "target_index": INDEX,
            "head_shard": HEAD,
            "seed": SEED,
            "ridge_scale": 0.1,
            "train_transitions": len(after),
            "token_fit": {
                "epochs": 6,
                "lr": 2e-4,
                "batch_size": 64,
                "coordinate_penalty": 0.1,
                "top_negatives_per_source": 8,
            },
            "weights": {k: digest(work / (k + ".safetensors")) for k in models},
            "capture_sha256": {s: digest(rows / (s + ".bin")) for s in SPLITS},
        }
        (work / "student.json").write_text(json.dumps(receipt, indent=2) + "\n")
        results = {
            s: evaluate(
                train if s == "train" else read(rows, s), models, head, projection
            )
            for s in SPLITS
        }
        curve = data_curve(train, read(rows, "validation"), head)
        (work / "data-curve.json").write_text(json.dumps(curve, indent=2) + "\n")
        (work / "offline.json").write_text(json.dumps(results, indent=2) + "\n")
        work.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("rows", "target", "output"):
        p.add_argument("--" + flag, required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    run(args.rows, args.target, args.output)
