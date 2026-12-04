"""Freeze a small native-drafter diagnostic panel outside the release gate and both training corpora."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from tendem_prompts import CODE, MATH, digest


def shingles(text):
    words = re.findall(r"\w+", text.removeprefix(CODE).removeprefix(MATH).casefold())
    return {tuple(words[i:i + 5]) for i in range(max(1, len(words) - 4))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pool", "gate", "target", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--training", type=Path, nargs="+", required=True)
    parser.add_argument("--per-family", type=int, default=8)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    pool = json.loads(args.pool.read_text())
    meta = json.loads(args.pool.with_suffix(".meta.json").read_text())
    if digest(pool) != meta["sha256"] or len(pool) != len(meta["families"]):
        parser.error("pool and metadata differ")
    gate = json.loads(args.gate.read_text())
    if args.per_family < 1:
        parser.error("per-family must be positive")
    if len({path.resolve() for path in args.training}) != len(args.training):
        parser.error("duplicate training file")
    excluded = {tuple(ids) for ids in gate}
    candidates, sizes = [], []
    index = defaultdict(list)
    for ids, family in zip(pool, meta["families"]):
        if tuple(ids) in excluded:
            continue
        excluded.add(tuple(ids))
        text = tokenizer.decode(ids).split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0].strip()
        grams = shingles(text)
        for gram in grams:
            index[gram].append(len(candidates))
        candidates.append((ids, family))
        sizes.append(len(grams))
    blocked = set()
    sources = {}
    for path in args.training:
        sha = hashlib.sha256()
        with path.open("rb") as rows:
            for line in rows:
                sha.update(line)
                for turn in json.loads(line)["conversations"]:
                    if turn["role"] == "user":
                        shared = Counter(i for g in shingles(turn["content"]) for i in index.get(g, ()))
                        blocked.update(i for i, count in shared.items() if 2 * count >= sizes[i])
        sources[path.name] = sha.hexdigest()
    panel, counts = [], Counter()
    for i, (ids, family) in enumerate(candidates):
        if i not in blocked and counts[family] < args.per_family:
            panel.append(ids)
            counts[family] += 1
    if counts != dict.fromkeys(("chat", "code", "math"), args.per_family):
        parser.error(f"insufficient eligible prompts: {dict(counts)}")
    args.out.write_text(json.dumps(panel) + "\n")
    args.out.with_suffix(".meta.json").write_text(json.dumps({
        "sha256": digest(panel), "gate_sha256": digest(gate), "pool_sha256": digest(pool),
        "counts": counts, "training_sha256": sources, "excluded_training_overlap": len(blocked)
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
