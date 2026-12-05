"""Fit and replay width-16 boundary decisions on the verified Qwen4-35B paths."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from calibrate import digest
from continuation_nomination import plans
from fit_evolution_selector import HERE, check, check_artifacts, reached, trace
from nomination_boundary import capture, released_readout, trace_hashes
from panel import shadow_top32
from selector_gap import request_digest, tokenize_panel
from shortlist_results import jsonl
from state_nomination import NEW_PANEL, NEW_SHA

PANEL = HERE / "pairwise-boundary-prompts.json"
PANEL_SHA = "26dbb03b53536ae384296353b964f60cbccac501996d3d35082d7dbabe3611cc"


def requests_by_split(target):
    train, old, prior = plans(target)
    seen = train + old + prior
    previous = tokenize_panel(target, NEW_PANEL, NEW_SHA, seen)
    new = tokenize_panel(target, PANEL, PANEL_SHA, seen + previous)
    return {
        "training": train,
        "diagnostic24": prior,
        "diagnostic12": previous,
        "fresh12": new,
    }


def verified_paths(args, splits):
    reference = json.loads((HERE / "nomination-boundary-results.json").read_text())
    hidden = json.loads((args.hidden / "receipt.json").read_text())
    requests = [request for group in splits.values() for request in group]
    engine = reference["combined_capture"]["engine_sha256"]
    if (
        hidden["requests_sha256"] != request_digest(requests)
        or hidden["engine_sha256"] != engine
    ):
        raise ValueError("feature collection uses other requests or engine")
    check(args.hidden / "outputs.jsonl", hidden["outputs_sha256"])
    fresh = json.loads((args.fresh_trace / "receipt.json").read_text())
    if fresh["engine"] != engine or fresh["requests"] != request_digest(
        splits["fresh12"]
    ):
        raise ValueError("fresh trace uses other requests or engine")
    combined = splits["training"] + splits["diagnostic12"]
    sources = {}
    for name, directory, plan, hashes in (
        (
            "combined",
            args.state_capture,
            combined,
            reference["combined_capture"]["combined"],
        ),
        (
            "confirmation",
            args.prior_capture,
            splits["diagnostic24"],
            reference["prior_capture"]["confirmation"],
        ),
        ("fresh12", args.fresh_trace, splits["fresh12"], fresh["files"]),
    ):
        raw = directory / (name + ".trace")
        out = directory / (name + ".jsonl")
        check(raw, hashes[0])
        check(out, hashes[1])
        sources[name] = list(
            zip(
                reached(directory, name, plan),
                trace_hashes(raw),
                jsonl(out),
                strict=True,
            )
        )
    n = len(splits["training"])
    expected = (
        sources["combined"][:n]
        + sources["confirmation"]
        + sources["combined"][n:]
        + sources["fresh12"]
    )
    verified = []
    for i, ((run, trace_sha, original), case, output) in enumerate(
        zip(
            expected, hidden["cases"], jsonl(args.hidden / "outputs.jsonl"), strict=True
        )
    ):
        path = args.hidden / f"hidden-{i}.bf16"
        if trace_sha != case["trace_sha256"] or original != output:
            raise ValueError(f"verification path changed for request {i}")
        check(path, case["hidden_sha256"])
        verified.append((run["decisions"], path))
    return verified


def group_products(hidden, weights):
    # Keep every candidate's score paired with its own 2,048-channel output row.
    return (
        (hidden[:, None, :] * weights)
        .reshape(len(hidden), weights.shape[1], 32, 64)
        .sum(-1)
    )


def features(rows, path, head, readout, ordinary, training):
    import mlx.core as mx

    hidden = np.fromfile(path, dtype="<u2").reshape(-1, 7, 2048)
    starts = [i for i, r in enumerate(rows) if r["slot"] == 0]
    if not starts or starts[0] != 0 or len(starts) != len(hidden):
        raise ValueError("mismatched hidden states and verified rounds")
    ids, logits, states = [], [], []
    for bits, start, end in zip(hidden, starts, starts[1:] + [len(rows)], strict=True):
        x = (bits.astype("uint32") << 16).view("float32")
        pool, scores = readout(mx.array(x).astype(mx.bfloat16))
        for slot, row in enumerate(rows[start:end]):
            top = shadow_top32(row)
            if (
                slot != row["slot"]
                or pool[slot][:32] != top
                or scores[slot][:16] != row["unary"]
            ):
                raise ValueError(
                    "ranked pool does not reproduce the released selector trace"
                )
            ids.append(top)
            logits.append(scores[slot][14:32])
            states.append(x[slot])
    ids = torch.tensor(ids)
    tail = ids[:, 14:]
    states = torch.from_numpy(np.stack(states))
    weights = torch.from_numpy(
        np.array(head[mx.array(tail.numpy())].astype(mx.float32))
    )
    matched = group_products(states, weights)
    shifted = group_products(states.roll(1, 0), weights) if training else None
    unary = torch.tensor(logits)
    if not (
        torch.isfinite(unary).all()
        and torch.isfinite(matched).all()
        and (shifted is None or torch.isfinite(shifted).all())
    ):
        raise ValueError("nonfinite boundary scores or features")
    return {
        "ids": ids,
        "unary": unary,
        "matched": matched,
        "shifted": shifted,
        "ordinary": tail < ordinary,
        "gold": torch.tensor([row["gold"] for row in rows]),
        "proposal": torch.tensor([row["proposal"] for row in rows]),
    }


def fit(cases, arm):
    differences, offsets, weights = [], [], []
    for case in cases:
        mask = case["ordinary"]
        positive = case["ids"][:, 14:] == case["gold"][:, None]
        eligible = mask[:, :2].all(1) & (positive & mask).any(1)
        if not eligible.any():
            continue
        positive = positive[eligible]
        negative = mask[eligible] & ~positive
        idx = positive.int().argmax(1)
        x, y = case[arm][eligible], case["unary"][eligible]
        row = torch.arange(len(idx))
        differences.append((x - x[row, idx][:, None])[negative])
        offsets.append((y - y[row, idx][:, None])[negative])
        # Equal prompt weight, then equal verified slot weight, then equal competitor weight.
        weights.append((negative / negative.sum(1, keepdim=True) / len(idx))[negative])
    if not weights:
        raise ValueError("no eligible training comparisons")
    x, offset, w = (
        torch.cat(differences),
        torch.cat(offsets),
        torch.cat(weights) / len(weights),
    )
    raw = torch.zeros(32, requires_grad=True)
    opt = torch.optim.LBFGS([raw], max_iter=65, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        gains = 0.4 * raw.tanh()
        loss = (
            w @ torch.nn.functional.softplus(offset + x @ gains) + gains.square().mean()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return (0.4 * raw.detach().tanh()), {
        "prompts": len(weights),
        "pairs": len(w),
        "iterations": opt.state[raw]["n_iter"],
    }


def coverage(case, gains):
    ids, mask, gold = case["ids"], case["ordinary"], case["gold"]
    base = ids[:, :16]
    if not (base == case["proposal"][:, None]).any(1).all():
        raise ValueError("released proposal missing from its width-16 candidates")
    scores = case["unary"] + case["matched"] @ gains
    order = torch.argsort(
        scores.masked_fill(~mask, -torch.inf), dim=1, descending=True, stable=True
    )[:, :2]
    replacements = ids[:, 14:].gather(1, order)
    chosen = torch.where(mask[:, :2].all(1)[:, None], replacements, base[:, 14:])
    before = (base == gold[:, None]).any(1)
    after = (base[:, :14] == gold[:, None]).any(1) | (chosen == gold[:, None]).any(1)
    accepted = case["proposal"] == gold
    eligible = ((ids[:, 14:] == gold[:, None]) & mask).any(1) & mask[:, :2].all(1)
    return {
        "reached": len(gold),
        "covered": int(before.sum()),
        "accepted": int(accepted.sum()),
        "eligible": int(eligible.sum()),
        "recoverable": int((~before & eligible).sum()),
        "changed": int(
            (chosen.sort(1).values != base[:, 14:].sort(1).values).any(1).sum()
        ),
        "recovered": int((~before & after).sum()),
        "lost": int((before & ~after).sum()),
        "net": int(after.sum() - before.sum()),
        "accepted_displaced": int((accepted & ~after).sum()),
    }


def compare(args, splits):
    import mlx.core as mx

    verified = iter(verified_paths(args, splits))
    reference = json.loads((HERE / "nomination-boundary-results.json").read_text())
    key = "language_model.lm_head.weight"
    index = json.loads((args.target / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    shard = args.target / index[key]
    check(shard, reference["head_shard_sha256"])
    head = mx.load(str(shard))[key]
    ordinary = len(
        json.loads((args.target / "tokenizer.json").read_text())["model"]["vocab"]
    )
    readout = released_readout(args.base, head)
    panels, gains, fits = {}, {"released": torch.zeros(32)}, {}
    for split, requests in splits.items():
        cases = [
            features(*next(verified), head, readout, ordinary, split == "training")
            for _ in requests
        ]
        if split == "training":
            for arm in ("matched", "shifted"):
                gains[arm], fits[arm] = fit(cases, arm)
        per_prompt = [
            {arm: coverage(case, delta) for arm, delta in gains.items()}
            for case in cases
        ]
        totals = {
            arm: {k: sum(row[arm][k] for row in per_prompt) for k in per_prompt[0][arm]}
            for arm in gains
        }
        if totals["released"]["changed"] or totals["released"]["accepted_displaced"]:
            raise ValueError("zero gains changed the released membership")
        panels[split] = {
            "prompts": len(cases),
            "totals": totals,
            "requests_sha256": request_digest(requests),
        }
        if split != "training":
            panels[split]["per_prompt"] = per_prompt
    advance = all(
        p["totals"]["matched"]["net"] > 0
        and not p["totals"]["matched"]["accepted_displaced"]
        for name, p in panels.items()
        if name != "training"
    )
    fresh = panels["fresh12"]["totals"]
    result = {
        "scope": "Width-16 candidate membership on verified M2 Ultra MLX paths, one fit and one fresh panel.",
        "hidden_receipt_sha256": digest(args.hidden / "receipt.json"),
        "fresh_trace_sha256": digest(args.fresh_trace / "fresh12.trace"),
        "fits": fits,
        "gains": {a: g.tolist() for a, g in gains.items() if a != "released"},
        "panels": panels,
        "advance": advance and fresh["matched"]["net"] > fresh["shifted"]["net"],
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command, fields in (
        ("capture", ("engine",)),
        ("compare", ("hidden", "fresh_trace", "state_capture", "prior_capture")),
        ("trace", ("engine",)),
    ):
        cmd = sub.add_parser(command)
        for field in ("target", "base", "output", *fields):
            cmd.add_argument(
                "--" + field.replace("_", "-"), dest=field, type=Path, required=True
            )
    args = parser.parse_args()
    torch.set_num_threads(4)
    check_artifacts(args)
    splits = requests_by_split(args.target)
    if args.command == "capture":
        capture(args, [request for group in splits.values() for request in group])
    elif args.command == "trace":
        args.output.mkdir()
        ids = splits["fresh12"]
        receipts = trace(args, "fresh12", ids, args.base)
        (args.output / "receipt.json").write_text(
            json.dumps(
                {
                    "engine": digest(args.engine),
                    "requests": request_digest(ids),
                    "files": receipts,
                }
            )
        )
    else:
        compare(args, splits)


if __name__ == "__main__":
    main()
