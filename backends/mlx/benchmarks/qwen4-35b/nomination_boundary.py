"""Audit state-nomination scores and unary admission at released shortlist boundaries."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from calibrate import digest
from continuation_nomination import PANEL, insert, plans
from fit_evolution_selector import HERE, check, check_artifacts, environment
from panel import shadow_top32
from selector_gap import panel_items, request_digest, tokenize_panel
from shortlist_results import jsonl
from state_nomination import NEW_PANEL, NEW_SHA, comparison_inputs, fit, states, top_two
from torch.nn import functional as F


def panel_requests(target):
    train, old, prior = plans(target)
    new = tokenize_panel(target, NEW_PANEL, NEW_SHA, train + old + prior)
    return train, prior, new


def trace_hashes(path):
    """Hash selector and verification events in order, independently for each request."""
    hashes = []
    with path.open("rb") as f:
        for line in f:
            if line.startswith(b"TENDEM_CASE "):
                if int(line.split()[1]) != len(hashes):
                    raise ValueError("capture case order differs")
                hashes.append(hashlib.sha256())
            elif line.startswith((b"TENDEM_SLOT ", b"TENDEM_VERIFY ")):
                hashes[-1].update(line)
    return [h.hexdigest() for h in hashes]


def capture(args, requests):
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        out = Path(tmp) / "capture"
        out.mkdir()
        inp = Path(tmp) / "requests.json"
        inp.write_text(json.dumps(requests))
        rows = []
        with inp.open("rb") as source, (out / "outputs.jsonl").open("wb") as dest:
            proc = subprocess.Popen(
                [args.engine, args.target, "--dflash2", args.base],
                stdin=source,
                stdout=dest,
                stderr=subprocess.PIPE,
                env=dict(
                    environment(),
                    AX_TENDEM_FEATURE_TRACE="1",
                    AX_TENDEM_SELECTOR_TRACE="1",
                    AX_TENDEM_PROJECTION_TRACE="1",
                ),
            )
            try:
                with proc.stderr as stream, ExitStack() as files:
                    for line in stream:
                        if line.startswith(b"TENDEM_CASE "):
                            files.close()
                            idx = int(line.split()[1])
                            if idx != len(rows):
                                raise ValueError("unexpected case order")
                            h = hashlib.sha256()
                            raw = files.enter_context(
                                (out / f"hidden-{idx}.bf16").open("xb")
                            )
                            rows.append(h)
                        elif line.startswith((b"TENDEM_SLOT ", b"TENDEM_VERIFY ")):
                            h.update(line)
                        elif (
                            line.startswith(b"TENDEM_FEATURE ")
                            and b'"name":"draft_hidden"' in line
                        ):
                            row = json.loads(line.removeprefix(b"TENDEM_FEATURE "))
                            if row["name"] != "draft_hidden" or row["shape"] != [
                                1,
                                7,
                                2048,
                            ]:
                                raise ValueError("unexpected feature dimensions")
                            values = np.asarray(row["data"], dtype="<f4")
                            bits = values.view("<u4")
                            if (
                                values.shape != (7 * 2048,)
                                or not np.isfinite(values).all()
                                or np.any(bits & 65535)
                            ):
                                raise ValueError("invalid BF16 hidden values")
                            raw.write((bits >> 16).astype("<u2").tobytes())
                if proc.wait():
                    raise RuntimeError(
                        f"capture engine exited with status {proc.returncode}"
                    )
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        if len(rows) != len(requests):
            raise ValueError("incomplete capture")
        outputs = [
            json.loads(s) for s in (out / "outputs.jsonl").read_text().splitlines()
        ]
        cases = []
        for i, (h, output) in enumerate(zip(rows, outputs, strict=True)):
            path = out / f"hidden-{i}.bf16"
            if path.stat().st_size != 2 * 7 * 2048 * output["dflash2"]["rounds"]:
                raise ValueError("hidden capture round count differs")
            cases.append({"trace_sha256": h.hexdigest(), "hidden_sha256": digest(path)})
        receipt = {
            "engine_sha256": digest(args.engine),
            "requests_sha256": request_digest(requests),
            "outputs_sha256": digest(out / "outputs.jsonl"),
            "cases": cases,
        }
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        out.rename(args.output)


def rank_and_pair(scores, gold, boundary):
    """One-based ordinary-vocabulary rank, counting lower IDs first at exact ties."""
    if gold >= len(scores):
        return None, None
    value = scores[gold]
    rank = 1 + int((scores > value).sum()) + int((scores[:gold] == value).sum())
    if boundary >= len(scores):
        return rank, None
    other = scores[boundary]
    return rank, "win" if value > other else "loss" if value < other else "tie"


def admit(incumbents, suggestions, unary):
    # Python's stable sort preserves the incumbent order on ties.
    pool = list(dict.fromkeys([*incumbents, *suggestions]))
    return sorted(pool, key=unary.__getitem__, reverse=True)[: len(incumbents)]


def released_readout(base, head):
    import mlx.core as mx

    basis = mx.load(str(base / "model.safetensors"))["tendem.readout_basis"]
    packed, scales, biases = mx.quantize(head @ basis, group_size=64, bits=8)

    def readout(x):
        approx = mx.quantized_matmul(
            x @ basis, packed, scales, biases, transpose=True, group_size=64, bits=8
        )
        pool = mx.sort(
            mx.argpartition(-approx.astype(mx.float32), kth=1023, axis=1)[
                :, :1024
            ].flatten()
        )
        keep = mx.concatenate((mx.ones((1,), dtype=mx.bool_), pool[1:] != pool[:-1]))
        logits = mx.where(
            keep[None, :], (x @ head[pool].T).astype(mx.float32), -float("inf")
        )
        order = mx.argsort(-logits, axis=1)[:, :128]
        return pool[order].tolist(), mx.take_along_axis(logits, order, axis=1).tolist()

    return readout


def unary_rows(hidden_path, rows, suggestions, head, readout):
    import mlx.core as mx

    hidden = np.fromfile(hidden_path, dtype="<u2").reshape(-1, 7, 2048)
    starts = [i for i, r in enumerate(rows) if r["slot"] == 0]
    if not starts or starts[0] != 0 or len(starts) != len(hidden):
        raise ValueError("hidden-state and reached-round alignment differs")
    result = []
    for h, start, end in zip(hidden, starts, starts[1:] + [len(rows)], strict=True):
        ids = set()
        for i in range(start, end):
            row = rows[i]
            ids.update(shadow_top32(row))
            ids.add(row["gold"])
            for pairs in suggestions.values():
                ids.update(pairs[i])
        ids = sorted(ids)
        x = mx.array((h.astype("uint32") << 16).view("float32")).astype(mx.bfloat16)
        reference_ids, reference_scores = readout(x)
        # Preserve the served GEMM geometry; smaller gathers can select another
        # MLX reduction kernel and change BF16 results near the boundary.
        width = 7 * 1024
        gather = mx.array(ids + [ids[-1]] * (width - len(ids)))
        vals = np.array((x @ head[gather].T)[:, : len(ids)].astype(mx.float32))
        for slot, row in enumerate(rows[start:end]):
            if row["slot"] != slot:
                raise ValueError("noncontiguous reached slots in a round")
            unary = dict(zip(ids, vals[slot].tolist(), strict=True))
            top = shadow_top32(row)
            if not np.isfinite(vals[slot]).all():
                raise ValueError("non-finite replayed unary")
            scores = [unary[t] for t in top]
            if (
                top != reference_ids[slot][:32]
                or scores != reference_scores[slot][:32]
                or scores[:16] != row["unary"]
            ):
                raise ValueError(
                    f"replayed draft unary scores differ at row {start + slot}"
                )
            result.append((unary, reference_ids[slot]))
    return result


def bounded_admission(pool, k, scores):
    incumbents = pool[k - 2 : k]
    if any(t >= len(scores) for t in incumbents):
        return pool[:k]
    challengers = sorted(t for t in pool[k:] if t < len(scores))
    eligible = incumbents + challengers
    # The stable sort puts incumbents first at equal scores.
    tail = sorted(
        zip(eligible, scores[eligible].tolist(), strict=True),
        key=lambda pair: pair[1],
        reverse=True,
    )[:2]
    return pool[: k - 2] + [t for t, _ in tail]


def describe(values):
    if not values:
        return {"count": 0, "median": None}
    return {"count": len(values), "median": float(np.median(values))}


def score_panel(runs, labels, paths, model, ordinary, head, readout, reference):
    center, mean, fits, _ = model
    totals, counts, ranks, margins = (
        Counter(),
        defaultdict(Counter),
        defaultdict(list),
        defaultdict(list),
    )
    cases = []
    for run, (lang, index, _), path in zip(runs, labels, paths, strict=True):
        rows = run["decisions"]
        x = states(run).float() - center
        queries = {name: x @ coef + mean for name, coef in fits.items()}
        queries["constant"] = mean[None]
        scores = {name: F.normalize(q) @ ordinary.T for name, q in queries.items()}
        suggestions = {name: top_two(q, ordinary) for name, q in queries.items()}
        suggestions["constant"] *= len(rows)
        logits = unary_rows(path, rows, suggestions, head, readout)
        local = defaultdict(Counter)
        for i, (row, (unary, pool)) in enumerate(zip(rows, logits, strict=True)):
            gold, top = row["gold"], shadow_top32(row)
            for k in (16, 32):
                before = gold in top[:k]
                totals[f"reached{k}"] += 1
                totals[f"missed{k}"] += not before
                totals[f"outside{k}_in_pool128"] += not before and gold in pool
                if not before:
                    totals[f"special_gold{k}"] += gold >= len(ordinary)
                    totals[f"ordinary_gold_special_boundary{k}"] += (
                        gold < len(ordinary) <= top[k - 1]
                    )
                    gap = unary[gold] - unary[top[k - 1]]
                    margins[k].append(gap)
                    totals[
                        f"unary_{'win' if gap > 0 else 'loss' if gap < 0 else 'tie'}{k}"
                    ] += 1
                for arm, predictions in suggestions.items():
                    c = local[arm]
                    pair = predictions[i]
                    fixed = insert(top, pair)[:k]
                    admitted = admit(top[:k], pair, unary)
                    state_scores = scores[arm][0 if arm == "constant" else i]
                    bounded = bounded_admission(pool, k, state_scores)
                    if not before:
                        rank, outcome = rank_and_pair(state_scores, gold, top[k - 1])
                        c[f"pair_{outcome or 'unscorable'}{k}"] += 1
                        if rank is not None:
                            ranks[arm, k].append(rank)
                            if (rank <= 2) != (gold in pair):
                                raise ValueError(
                                    "full-vocabulary rank and nominations differ"
                                )
                        c[f"nominated_gold{k}"] += gold in pair
                    for name, candidates in (
                        ("fixed", fixed),
                        ("admitted", admitted),
                        ("bounded128", bounded),
                    ):
                        c[f"{name}_new_ids{k}"] += len(
                            set(candidates).difference(top[:k])
                        )
                        after = gold in candidates
                        c[f"{name}_recovered{k}"] += after and not before
                        c[f"{name}_lost{k}"] += before and not after
                        c[f"{name}_accepted_displaced{k}"] += (
                            row["proposal"] == gold and not after
                        )
        for arm in suggestions:
            counts[arm].update(local[arm])
        cases.append({"language": lang, "index": index, "matched": local["matched"]})
    for arm, c in counts.items():
        for k in (16, 32):
            for key in ("recovered", "lost"):
                if c[f"fixed_{key}{k}"] != reference[f"{arm}_{key}{k}"]:
                    raise ValueError("fixed insertion differs from previous result")
            if (
                c[f"admitted_recovered{k}"] > c[f"nominated_gold{k}"]
                or c[f"nominated_gold{k}"] != c[f"fixed_recovered{k}"]
            ):
                raise ValueError(
                    "oracle admission ceiling disagrees with fixed recoveries"
                )
        if c["fixed_accepted_displaced16"] != reference[f"{arm}_accepted_displaced"]:
            raise ValueError("fixed acceptance losses differ from previous result")
    return {
        "released": totals,
        "released_gold_minus_boundary": {k: describe(v) for k, v in margins.items()},
        "arms": {
            arm: {
                "counts": c,
                "missed_gold_vocab_rank": {
                    k: describe(ranks[arm, k]) for k in (16, 32)
                },
            }
            for arm, c in counts.items()
        },
        "cases": cases,
    }


def compare(args, train, earlier, new):
    import mlx.core as mx

    runs, prior, book, size, receipt, previous = comparison_inputs(
        args, train, earlier, train + new
    )
    reference = json.loads((HERE / "state-nomination-results.json").read_text())
    if (receipt, previous) != (
        reference["combined_capture"],
        reference["prior_capture"],
    ):
        raise ValueError("need the original state-nomination captures")
    meta = json.loads((args.hidden / "receipt.json").read_text())
    check(args.hidden / "outputs.jsonl", meta["outputs_sha256"])
    hashes = (
        trace_hashes(args.prior / "confirmation.trace")
        + trace_hashes(args.capture / "combined.trace")[len(train) :]
    )
    originals = (
        jsonl(args.prior / "confirmation.jsonl")
        + jsonl(args.capture / "combined.jsonl")[len(train) :]
    )
    if (
        meta["engine_sha256"] != receipt["engine_sha256"]
        or meta["requests_sha256"] != request_digest(earlier + new)
        or hashes != [c["trace_sha256"] for c in meta["cases"]]
        or originals != jsonl(args.hidden / "outputs.jsonl")
    ):
        raise ValueError(
            "feature capture did not reproduce the original decision paths"
        )
    paths = []
    for i, case in enumerate(meta["cases"]):
        path = args.hidden / f"hidden-{i}.bf16"
        check(path, case["hidden_sha256"])
        paths.append(path)
    index = json.loads((args.target / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    key = "language_model.lm_head.weight"
    shard = args.target / index[key]
    head = mx.load(str(shard))[key]
    if head.dtype != mx.bfloat16 or head.shape != (len(book), 2048):
        raise ValueError("unexpected draft unary readout")
    readout = released_readout(args.base, head)
    model = fit(runs[: len(train)], book)
    panels = {}
    for name, split, plan, raw in (
        ("diagnostic", prior, PANEL, paths[: len(earlier)]),
        ("confirmation", runs[len(train) :], NEW_PANEL, paths[len(earlier) :]),
    ):
        panels[name] = score_panel(
            split,
            panel_items(json.loads(plan.read_text())),
            raw,
            model,
            book[:size],
            head,
            readout,
            reference[name]["totals"],
        )
    matched = [panel["arms"]["matched"]["counts"] for panel in panels.values()]
    result = {
        "scope": "Retrospective frozen state-nomination score and admission audit on verified released paths.",
        "prior_capture": previous,
        "combined_capture": receipt,
        "feature_receipt_sha256": digest(args.hidden / "receipt.json"),
        "head_shard_sha256": digest(shard),
        "advance_bounded128": all(
            c[f"bounded128_recovered{k}"] > c[f"bounded128_lost{k}"]
            and c[f"bounded128_accepted_displaced{k}"] == 0
            for c in matched
            for k in (16, 32)
        ),
        **panels,
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command", required=True)
    for cmd, fields in (
        ("capture", ("engine",)),
        ("compare", ("answers", "capture", "prior", "hidden")),
    ):
        sub = cmds.add_parser(cmd)
        for field in ("target", "base", "output", *fields):
            sub.add_argument("--" + field, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    check_artifacts(args)
    train, prior, new = panel_requests(args.target)
    if args.command == "capture":
        capture(args, prior + new)
    else:
        compare(args, train, prior, new)
