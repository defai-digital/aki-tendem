"""Fit and measure a bounded selector update on the released MLX affine readout."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from calibrate import CONFIG, PARENT, PROJECTION, digest
from evolution_study import mlx_rows, summarize
from fit_projection import evaluate, examples, solve
from fit_ranked_head import AFFINE_CONFIG, RELEASE_ARTIFACT
from panel import decisions, valid_token_id
from safetensors.torch import load_file, save_file
from shortlist_results import jsonl

HERE = Path(__file__).resolve().parent
LANES = ("direct", "public", "released16", "fitted16")
SPLIT_SHA = "e3586109ec7c012c2d289983bd10f1a246d8ef722d3ad647d4197f0a0008928b"
TEST_SHA = "85d27957e216b1d9bf57fcbf8b4a8adcedde46d969be61a8f07100bb826a2926"


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"unexpected digest for {path}")


def plans():
    train = HERE / "mlp-calibration.json"
    test = HERE / "selector-evolution-panel.json"
    check(train, SPLIT_SHA)
    check(test, TEST_SHA)
    splits, holdout = (json.loads(p.read_text()) for p in (train, test))
    requests = (
        splits["train"]
        + splits["validation"]
        + [c["request"] for c in holdout["cases"]]
    )
    if len({tuple(r["token_ids"]) for r in requests}) != len(requests):
        raise ValueError("duplicate request within or across splits")
    return splits, holdout["cases"]


def check_artifacts(args):
    split, _ = plans()
    for name, sha in (
        ("tokenizer.json", split["tokenizer_sha256"]),
        ("model.safetensors.index.json", split["target_index_sha256"]),
    ):
        check(args.target / name, sha)
    check(args.base / "model.safetensors", RELEASE_ARTIFACT["weights"])
    check(args.base / "config.json", AFFINE_CONFIG)


def environment():
    return {k: v for k, v in os.environ.items() if not k.startswith("AX_TENDEM_")}


def trace(args, split, requests, draft):
    raw = args.output / (split + ".trace")
    out = args.output / (split + ".jsonl")
    with raw.open("x") as err, out.open("x") as stdout:
        subprocess.run(
            [args.engine, args.target, "--dflash2", draft],
            input=json.dumps(requests),
            text=True,
            check=True,
            env=dict(
                environment(),
                AX_TENDEM_SELECTOR_TRACE="1",
                AX_TENDEM_PROJECTION_TRACE="1",
            ),
            stdout=stdout,
            stderr=err,
        )
    return [digest(raw), digest(out)]


def capture(args):
    splits, _ = plans()
    check_artifacts(args)
    args.output.mkdir()
    meta = {"engine_sha256": digest(args.engine), "split_sha256": SPLIT_SHA}
    for split in ("train", "validation"):
        meta[split] = trace(args, split, splits[split], args.base)
    (args.output / "receipt.json").write_text(json.dumps(meta, indent=2) + "\n")


def reached(directory, split, requests):
    chunks = (directory / (split + ".trace")).read_text().split("TENDEM_CASE ")[1:]
    outputs = jsonl(directory / (split + ".jsonl"))
    if len(chunks) != len(requests):
        raise ValueError("trace count differs from input panel")
    runs = []
    for i, (chunk, result, request) in enumerate(
        zip(chunks, outputs, requests, strict=True)
    ):
        idx, _, raw = chunk.partition("\n")
        rows = decisions(raw)
        counters = result["dflash2"]
        if int(idx) != i or (
            len(rows),
            sum(r["slot"] == 0 for r in rows),
            sum(r["proposal"] == r["gold"] for r in rows),
        ) != (counters["compared"], counters["rounds"], counters["accepted"]):
            raise ValueError("trace order or verification counters disagree")
        run = {"decisions": rows}
        aligned_run(run, result["token_ids"], request["max_new_tokens"])
        runs.append(run)
    return runs


def fit_weights(runs, miss_weight=2):
    parts = []
    for run in runs:
        rows = [r for r in run["decisions"] if r["gold"] in r["ids"]]
        if not rows:
            raise ValueError("each training prompt needs a covered verifier decision")
        factors = torch.tensor(
            [1.0 if r["proposal"] == r["gold"] else float(miss_weight) for r in rows]
        )
        parts.append(factors / (len(runs) * factors.sum()))
    if not parts:
        raise ValueError("empty training set")
    return torch.cat(parts)


def fit(args):
    splits, _ = plans()
    check_artifacts(args)
    if args.output.exists():
        raise FileExistsError(args.output)
    receipt = json.loads((args.capture / "receipt.json").read_text())
    if receipt["split_sha256"] != SPLIT_SHA:
        raise ValueError("capture used another training split")
    state = load_file(args.base / "model.safetensors")
    original = state[PROJECTION]
    if original.shape != (256, 2048) or original.dtype != torch.bfloat16:
        raise ValueError("unexpected projection shape or precision")
    scores = {}
    for split in ("train", "validation"):
        for ext, sha in zip(("trace", "jsonl"), receipt[split], strict=True):
            check(args.capture / f"{split}.{ext}", sha)
        runs = reached(args.capture, split, splits[split])
        data = examples(runs, state["candidate_selector.successor_codebook"])
        if split == "train":
            weighted = (*data[:3], fit_weights(runs), data[-1])
            delta = solve(weighted, 1.0)
        scores[split] = {
            "verified": sum(len(r["decisions"]) for r in runs),
            "baseline": evaluate(data, torch.zeros_like(delta)),
            "fitted_replay": evaluate(data, delta),
        }
    state[PROJECTION] = (original.float() * (1 + delta)[:, None]).bfloat16()
    changed = int((state[PROJECTION] != original).sum())
    if not changed:
        raise ValueError("update vanished after BF16 folding")
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        model = Path(tmp) / "student"
        model.mkdir()
        shutil.copyfile(args.base / "config.json", model / "config.json")
        dest = model / "model.safetensors"
        save_file(state, dest)
        actual = load_file(dest)
        if actual.keys() != state.keys() or any(
            not torch.equal(t, actual[k]) for k, t in state.items()
        ):
            raise ValueError("exported selector did not round trip")
        record = {
            "capture": receipt,
            "parent_weights": RELEASE_ARTIFACT["weights"],
            "weights": digest(dest),
            "config": AFFINE_CONFIG,
            "scores": scores,
            "changed_bf16_elements": changed,
            "gains": (1 + delta).tolist(),
        }
        (model / "fit.json").write_text(json.dumps(record, indent=2) + "\n")
        model.rename(args.output)


def benchmark(args):
    from transformers import AutoTokenizer

    check_artifacts(args)
    _, cases = plans()
    check(args.public / "model.safetensors", PARENT)
    check(args.public / "config.json", CONFIG)
    fit = json.loads((args.fitted / "fit.json").read_text())
    check(args.fitted / "model.safetensors", fit["weights"])
    check(args.fitted / "config.json", AFFINE_CONFIG)
    args.output.mkdir()
    requests = [c["request"] for c in cases]
    with (args.output / "four.jsonl").open("x") as out:
        subprocess.run(
            [args.engine, "--ranked", args.target, args.public, args.base, args.fitted],
            input=json.dumps([dict(requests[0], max_new_tokens=16), *requests]),
            text=True,
            stdout=out,
            check=True,
            env=environment(),
        )
    rows = mlx_rows(args.output, cases, LANES)
    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    summary = summarize(
        rows,
        cases,
        LANES,
        4,
        lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
    )
    parent, fitted = (summary["metrics"][k] for k in LANES[2:])
    summary["advance_selector"] = (
        fitted["rounds"] < parent["rounds"]
        and fitted["matches_to_direct"] == fitted["requests"]
        and summary["comparisons"]["fitted16"]["released16"]["ci95_pct"][0] > 0
    )
    summary.update(
        scope="Apple M2 Ultra, four resident MLX sessions, short single requests. CUDA, M5 and concurrent serving require separate measurements.",
        panel_sha256=TEST_SHA,
        engine_sha256=digest(args.engine),
        raw_timing_sha256=digest(args.output / "four.jsonl"),
        fit={k: v for k, v in fit.items() if k != "gains"},
    )
    summary["observations"] = [
        {
            "index": i,
            "pass_index": p,
            "lane": lane,
            "tokens": len(ids),
            "elapsed_ns": ns,
            "rounds": rounds,
            "matches_direct": ids == rows[i, p, "direct"][0],
        }
        for (i, p, lane), (ids, ns, rounds) in sorted(rows.items())
    ]
    (args.output / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


def aligned_run(run, tokens, limit):
    """Replay the Rust singleton verifier's reached slots against its committed output."""
    eos = (248044, 248046)
    if not 0 <= len(tokens) <= limit or any(
        not valid_token_id(t) or t in eos for t in tokens
    ):
        raise ValueError("invalid committed stream length or EOS")
    result = {}
    anchor = slot = 0
    stopped = False
    for row in run["decisions"]:
        if stopped or row["slot"] != slot or anchor >= len(tokens):
            raise ValueError("unexpected verification after stop or at wrong slot")
        position = anchor + slot + 1
        gold = row["gold"]
        if position < len(tokens):
            if gold != tokens[position]:
                raise ValueError("verifier label disagrees with committed stream")
        elif position != len(tokens) or gold not in eos or position == limit:
            raise ValueError("unexpected verification past the committed stream")
        result[anchor, slot] = row
        stopped = gold in eos
        if row["proposal"] != gold:
            anchor, slot = position, 0
        elif slot == 6:
            # After seven matches the target supplies an untraced bonus anchor.
            anchor, slot = position + 1, 0
        else:
            slot += 1

    if not stopped:
        # A full block may finish at an untraced bonus EOS. Otherwise only the
        # request cap can end a partial block or the subsequent anchor emission.
        if slot == 0 and anchor == len(tokens):
            return result
        if len(tokens) != limit or anchor + slot + 1 != len(tokens):
            raise ValueError("trace ends before the committed stream or stop")
    return result


def audit(args):
    from safetensors import safe_open

    splits, _ = plans()
    check_artifacts(args)
    fit = json.loads((args.fitted / "fit.json").read_text())
    check(args.fitted / "config.json", AFFINE_CONFIG)
    check(args.fitted / "model.safetensors", fit["weights"])
    args.output.mkdir()
    with safe_open(args.base / "model.safetensors", framework="pt") as f:
        book = f.get_tensor("candidate_selector.successor_codebook")
    delta = torch.tensor(fit["gains"]) - 1
    data = {}
    for lane, draft in (("released", args.base), ("fitted", args.fitted)):
        trace(args, lane, splits["validation"], draft)
        runs = reached(args.output, lane, splits["validation"])
        data[lane] = [
            (
                aligned_run(run, output["token_ids"], request["max_new_tokens"]),
                output["token_ids"],
                output["dflash2"],
            )
            for run, output, request in zip(
                runs,
                jsonl(args.output / (lane + ".jsonl")),
                splits["validation"],
                strict=True,
            )
        ]
    common = recovered = lost = different = changes = 0
    positions = {"compared_by_both": 0, "recovered": 0, "lost": 0}
    counts = {
        lane: {
            k: sum(t[2][k] for t in traces) for k in ("compared", "accepted", "rounds")
        }
        for lane, traces in data.items()
    }
    for (a, ta, _), (b, tb, _) in zip(data["released"], data["fitted"], strict=True):
        if ta != tb:
            raise ValueError("validation token streams differ")
        left, right = [
            {
                anchor + slot + 1: row["gold"] == row["proposal"]
                for (anchor, slot), row in lane.items()
            }
            for lane in (a, b)
        ]
        for position in left.keys() & right.keys():
            positions["compared_by_both"] += 1
            positions["recovered"] += int(right[position] and not left[position])
            positions["lost"] += int(left[position] and not right[position])
        for key in a.keys() & b.keys():
            old, new = a[key], b[key]
            if any(old[k] != new[k] for k in ("ids", "unary", "gold")):
                raise ValueError("matched prefixes disagree on candidates or label")
            gold = old["gold"]
            common += 1
            recovered += int(old["proposal"] != gold and new["proposal"] == gold)
            lost += int(old["proposal"] == gold and new["proposal"] != gold)
            changes += int(old["proposal"] != new["proposal"])
            scores = torch.tensor(old["unary"]) + torch.tensor(old["edge"])
            features = book[old["ids"]].float() * torch.tensor(old["transition"])
            replay = old["ids"][int((scores + features @ delta).argmax())]
            different += int(replay != new["proposal"])
    result = {
        "trace_engine_sha256": digest(args.engine),
        "validation_prompts": len(data["released"]),
        "matched_committed_positions": positions,
        "common_decisions": common,
        "changed_choices": changes,
        "recovered": recovered,
        "lost": lost,
        "folded_vs_fp32_replay_disagreements": different,
        "live": counts,
    }
    (args.output / "audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action, extra in (
        ("capture", ("engine",)),
        ("fit", ("capture",)),
        ("benchmark", ("engine", "public", "fitted")),
        ("audit", ("engine", "fitted")),
    ):
        cmd = commands.add_parser(action)
        for key in ("target", "base", "output", *extra):
            cmd.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    {"capture": capture, "fit": fit, "audit": audit, "benchmark": benchmark}[
        args.command
    ](args)
