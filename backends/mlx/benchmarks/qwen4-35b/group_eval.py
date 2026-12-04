"""Evaluate the frozen Qwen4 successor scaling on the independent 12+12 panel."""

import argparse
import json
from pathlib import Path

import numpy as np
from calibrate import PARENT, digest
from compare import compare
from group_calibration import TOKENIZER_SHA, symbol_ids


def replay_switches(run, scales):
    """Re-score reached parent decisions with float32 logits, before BF16 weight rounding."""
    recovered = lost = 0
    covered_losses = []
    for row in run["decisions"]:
        ids = row["ids"]
        edges = np.asarray(row["edge"], dtype=np.float32)
        unary = np.asarray(row["unary"], dtype=np.float32)
        parent_scores = unary + edges
        if ids[int(parent_scores.argmax())] != row["proposal"]:
            raise ValueError("identity replay differs from the parent proposal")
        scores = unary + scales[ids] * edges
        if row["gold"] in ids:
            gold = ids.index(row["gold"])
            covered_losses.append(
                [
                    float(np.logaddexp.reduce(s.astype(np.float64) - float(s[gold])))
                    for s in (parent_scores, scores)
                ]
            )
        picked = ids[int(scores.argmax())]
        recovered += picked == row["gold"] and row["proposal"] != picked
        lost += row["proposal"] == row["gold"] and picked != row["gold"]
    return {
        "recovered": recovered,
        "lost": lost,
        "covered_mean_nll": dict(
            zip(
                ("parent", "candidate"),
                np.mean(covered_losses, axis=0).tolist(),
                strict=True,
            )
        )
        if covered_losses
        else None,
    }


def study(cases):
    strata = {
        domain: np.array([i for i, r in enumerate(cases) if r["domain"] == domain])
        for domain in ("coding", "chat")
    }
    if len(cases) != 24 or any(len(s) != 12 for s in strata.values()):
        raise ValueError("expected 12 coding and 12 chat prompts")
    parent = np.array([r["parent"]["rounds"] for r in cases])
    candidate = np.array([r["candidate"]["rounds"] for r in cases])
    net = np.array([r["replay"]["recovered"] - r["replay"]["lost"] for r in cases])
    rng = np.random.default_rng(42)
    sample = np.concatenate(
        [rng.choice(idx, size=(10000, len(idx))) for idx in strata.values()], axis=1
    )

    def interval(values):
        return np.percentile(values, [2.5, 97.5]).tolist()

    matches = {
        lane: sum(r[lane + "_matches_direct"] for r in cases)
        for lane in ("parent", "candidate")
    }
    losses = [
        r["replay"]["covered_mean_nll"]
        for r in cases
        if r["replay"]["covered_mean_nll"] is not None
    ]
    comparable = all(n == len(cases) for n in matches.values())
    return {
        "output_tokens_per_round": {
            lane: sum(r[lane]["tokens"] for r in cases)
            / sum(r[lane]["rounds"] for r in cases)
            for lane in ("parent", "candidate")
        },
        "round_change_pct": float(100 * (candidate.sum() / parent.sum() - 1))
        if comparable
        else None,
        "round_change_pct_ci95": interval(
            100 * (candidate[sample].sum(1) / parent[sample].sum(1) - 1)
        )
        if comparable
        else None,
        "fewer_equal_more_rounds": [
            int((candidate < parent).sum()),
            int((candidate == parent).sum()),
            int((candidate > parent).sum()),
        ],
        "rounds_by_domain": {
            name: {"parent": int(parent[s].sum()), "candidate": int(candidate[s].sum())}
            for name, s in strata.items()
        },
        "parent_path_replay": {
            k: sum(r["replay"][k] for r in cases) for k in ("recovered", "lost")
        },
        "parent_path_prompts_with_covered_gold": len(losses),
        "parent_path_covered_mean_nll": {
            lane: sum(row[lane] for row in losses) / len(losses)
            for lane in ("parent", "candidate")
        }
        if losses
        else None,
        "parent_path_replay_net_ci95": interval(net[sample].sum(1)),
        "matches_direct": matches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "candidate", "direct", "receipt", "target"):
        parser.add_argument("--" + key, type=Path, required=True)
    paths = vars(parser.parse_args())
    target = paths.pop("target")
    inputs = {k: json.loads(v.read_text()) for k, v in paths.items()}
    receipt = inputs["receipt"]
    if (
        receipt["tokenizer_sha256"] != TOKENIZER_SHA
        or receipt["parent_sha256"] != PARENT
        or digest(target / "model.safetensors.index.json")
        != receipt["target_index_sha256"]
        or receipt["target_index_sha256"] != inputs["parent"]["target_index_sha256"]
    ):
        raise ValueError("calibration and evaluation identities differ")
    fit = receipt["group_fit"]
    scales = np.where(symbol_ids(target), fit["symbol"], fit["other"]).astype(
        np.float32
    )
    result = compare(**inputs, split="selector_test", token_scales=scales)
    manifest = json.loads(Path(__file__).with_name("prompts.json").read_text())
    domains = {
        prompt: domain
        for domain, texts in manifest["selector_test"].items()
        for prompt in texts
    }
    for case, run in zip(result["cases"], inputs["parent"]["runs"], strict=True):
        case["domain"] = domains[case["prompt"]]
        case["replay"] = replay_switches(run, scales)
    result["study"] = study(result["cases"])
    result["input_sha256"] = {k: digest(v) for k, v in paths.items()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
