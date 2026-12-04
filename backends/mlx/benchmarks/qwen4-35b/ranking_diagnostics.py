"""Summarize first rejections and selector margins on the fixed 35B coding and chat panels."""

import argparse
import json
import statistics
import string
from pathlib import Path

from calibrate import PARENT, digest
from compare import counts


def summarize(panel, prompts, tokenizer):
    rows = [d for run in panel["runs"] for d in run["decisions"]]
    if not rows or [r["prompt"] for r in panel["runs"]] != prompts:
        raise ValueError("unexpected or empty panel")
    runs = [counts(run) for run in panel["runs"]]
    totals = {key: sum(run[key] for run in runs) for key in runs[0]}
    groups = {}
    symbols = frozenset(string.whitespace + string.punctuation)
    for row in rows:
        token = tokenizer.decode(
            [row["gold"]], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        name = (
            "ascii_punctuation_or_space" if token and set(token) <= symbols else "other"
        )
        group = groups.setdefault(
            name, {"verified": 0, "outside": 0, "accepted": [], "rejected": []}
        )
        group["verified"] += 1
        if row["gold"] not in row["ids"]:
            group["outside"] += 1
            continue
        scores = [a + b for a, b in zip(row["unary"], row["edge"], strict=True)]
        gold = row["ids"].index(row["gold"])
        margin = scores[gold] - max(scores[:gold] + scores[gold + 1 :])
        group["accepted" if row["gold"] == row["proposal"] else "rejected"].append(
            margin
        )
    for group in groups.values():
        for name in ("accepted", "rejected"):
            margins = group.pop(name)
            group[name + "_covered"] = len(margins)
            group[name + "_median_margin"] = (
                statistics.median(margins) if margins else None
            )
    return {"prompts": len(runs), "totals": totals, "by_target_token": groups}


def main():
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("target", "coding", "chat"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    prompts = json.loads(Path(__file__).with_name("prompts.json").read_text())
    index = digest(args.target / "model.safetensors.index.json")
    report = {"target_index_sha256": index, "draft_sha256": PARENT}
    for split in ("coding", "chat"):
        path = getattr(args, split)
        panel = json.loads(path.read_text())
        if (
            panel["split"] != split
            or panel["draft_sha256"] != PARENT
            or panel["target_index_sha256"] != index
            or panel["engine_sha256"]
            != report.setdefault("engine_sha256", panel["engine_sha256"])
        ):
            raise ValueError("split, target, draft or engine mismatch")
        report[split] = {
            "trace_sha256": digest(path),
            **summarize(panel, prompts[split], tokenizer),
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
