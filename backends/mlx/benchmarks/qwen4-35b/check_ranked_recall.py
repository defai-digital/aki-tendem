"""Replay the shared learned readout on held-out, publicly verified draft blocks."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from calibrate import PARENT, digest
from fit_ranked_head import HIDDEN, POOL, SLOTS


def read_rounds(lines):
    cases = []
    for line in lines:
        if line.startswith("TENDEM_CASE "):
            if int(line.split()[1]) != len(cases):
                raise ValueError("capture case order differs")
            cases.append([])
        elif line.startswith("TENDEM_SLOT "):
            row = json.loads(line.split(" ", 1)[1])
            if row["slot"] == 0:
                cases[-1].append({"ids": [], "accepted": []})
            block = cases[-1][-1]
            if row["slot"] != len(block["ids"]) or len(row["ids"]) != 16:
                raise ValueError("unexpected slot or candidate count")
            block["ids"].append(row["ids"])
        elif line.startswith("TENDEM_VERIFY "):
            _, prop, gold = line.split()
            if prop == gold:
                cases[-1][-1]["accepted"].append(int(gold))
    return cases


def score(hidden, head, basis, coarse):
    logits = (hidden @ basis) @ coarse.T
    pool = mx.argpartition(-logits.astype(mx.float32), kth=POOL - 1, axis=1)[:, :POOL]
    ids = mx.sort(pool.flatten())
    keep = mx.concatenate([mx.ones((1,), dtype=mx.bool_), ids[1:] != ids[:-1]])
    exact = (hidden @ head[ids].T).astype(mx.float32)
    ranked = mx.argsort(-mx.where(keep[None, :], exact, -float("inf")), axis=1)[:, :16]
    return ids[ranked]


def replay(target, fit, capture, plan):
    rec = json.loads((capture / "receipt.json").read_text())
    for key, name in (
        ("target_index_sha256", "model.safetensors.index.json"),
        ("tokenizer_sha256", "tokenizer.json"),
    ):
        if digest(target / name) != plan[key] or rec[key] != plan[key]:
            raise ValueError(f"wrong target or capture {key}")
    raw = capture / "hidden.bf16"
    if (
        rec["parent_sha256"] != PARENT
        or rec["requests"] != plan["validation"]
        or digest(raw) != rec["sha256"]
    ):
        raise ValueError("capture differs from the fixed validation panel")
    student = fit / "student/model.safetensors"
    index = json.loads((target / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    name = "language_model.lm_head.weight"
    if (
        digest(student)
        != json.loads((fit / "fit.json").read_text())["artifacts"]["student"]["weights"]
    ):
        raise ValueError("unexpected student")
    head = mx.load(str(target / index[name]))[name]
    basis = mx.load(str(student))["tendem.readout_basis"]
    coarse = head @ basis
    mx.eval(coarse)
    states = np.fromfile(raw, dtype="<u2").reshape(-1, SLOTS, HIDDEN)
    with (capture / "trace.log").open() as src:
        trace = read_rounds(src)
    if (
        len(states) != sum(rec["rounds"])
        or [len(case) for case in trace] != rec["rounds"]
    ):
        raise ValueError("incomplete verified block capture")
    offset = 0
    prompts = []
    for case in trace:
        kept = []
        lost = []
        for j in np.linspace(0, len(case) - 1, min(8, len(case)), dtype=int):
            data = (states[offset + j].astype("uint32") << 16).view("float32")
            ids = np.array(
                score(mx.array(data).astype(mx.bfloat16), head, basis, coarse)
            )
            gold = np.array(case[j]["ids"])
            if gold.shape != (SLOTS, 16):
                raise ValueError("missing public top-16 rows")
            kept.append((ids[:, :, None] == gold[:, None, :]).any(1).sum(1))
            prefix = case[j]["accepted"]
            first = next(
                (i for i, tok in enumerate(prefix) if tok not in ids[i]), len(prefix)
            )
            lost.append(len(prefix) - first)
        kept = np.stack(kept)
        prompts.append(
            [
                float(kept.mean() / 16),
                float((kept == 16).all(1).mean()),
                float(np.mean(lost)),
            ]
        )
        offset += len(case)
    arr = np.array(prompts)
    boot = np.random.default_rng(718).choice(arr[:, 2], size=(20000, len(arr))).mean(1)
    return {
        "prompts": len(trace),
        "mean_slot_recall": arr[:, 0].mean(),
        "mean_all_seven_exact": arr[:, 1].mean(),
        "mean_lost_accepted_prefix_per_round": arr[:, 2].mean(),
        "upper95_lost_prefix_per_round": np.quantile(boot, 0.95),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("target", "fit", "capture", "plan"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = vars(parser.parse_args())
    args["plan"] = json.loads(args["plan"].read_text())
    print(json.dumps(replay(**args), indent=2))
