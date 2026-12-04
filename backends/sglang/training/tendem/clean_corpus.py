#!/usr/bin/env python3
"""Training text whose every prompt source carries a permissive licence: the prompts to answer, then the corpus.

`release_corpus.py` left CodeAlpaca-20k out of the published drafter's text. Magicoder-Evol-Instruct-110K,
which it kept, is tagged Apache-2.0 but is a decontaminated copy of evol-codealpaca-v1, itself an
augmentation of CodeAlpaca-20k (CC BY-NC 4.0 data licence). This tool builds text from the sources in
SOURCES only and refuses any other id prefix in a request. Only the user turns come from a source; the
served target writes every answer (`regen-large.sh`).

    # prompts not answered yet, without near copies of benchmark prompts
    clean_corpus.py prompts --pool regen2-input.jsonl \\
        --export self-oss-instruct-sc2=self-oss.jsonl:instruction tulu3-persona-if=tulu.jsonl:prompt \\
        --answered regen-all.jsonl --avoid avoid.jsonl --chat-turns 2 \\
        --take ultrachat=21506 gsm8k=2493 self-oss-instruct-sc2=16000 tulu3-persona-if=3000 --out input.jsonl

    # the corpus: answered rows by source, earlier files first
    clean_corpus.py assemble --rows regen-release.jsonl regen-all.jsonl clean60.jsonl \\
        --take ultrachat=34000 self-oss-instruct-sc2=16000 gsm8k=7000 tulu3-persona-if=3000 --out clean-60k.jsonl

`--pool` files hold rows in the trainer's format (`id` is `source:key`, `conversations`); `--export` files
are JSONL exports of a dataset with the prompt in the named field. `--avoid` is JSONL with a `text` field
(benchmark and holdout prompts): a prompt is dropped when it equals one of them after whitespace and case
folding, or when half or more of its five-word runs occur in them. Both commands write `<out>.manifest.json`
with the counts, the licence of each source and the SHA-256 of every input and of the output.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

SOURCES = {
    "ultrachat": {"dataset": "HuggingFaceH4/ultrachat_200k", "split": "train_sft", "licence": "MIT"},
    "gsm8k": {"dataset": "openai/gsm8k", "split": "train", "licence": "MIT"},
    "self-oss-instruct-sc2": {"dataset": "bigcode/self-oss-instruct-sc2-exec-filter-50k", "split": "train",
                              "licence": "ODC-BY 1.0"},
    "tulu3-persona-if": {"dataset": "allenai/tulu-3-sft-personas-instruction-following", "split": "train",
                         "licence": "ODC-BY 1.0"},
}
SCOPE = ("Selection of prompts and rows only. The licence of a source is the tag on its dataset card on the day of the "
         "run, not legal advice; the answers are written by the served target and are not checked here.")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    with Path(path).open("rb") as handle:      # bytes: a row may hold U+2028, which str.splitlines would break at
        return [json.loads(line) for line in handle if line.strip()]


def source(row):
    return row["id"].split(":", 1)[0]


def fold(text):
    return " ".join(text.lower().split())


def runs(text, width=5):
    words = fold(text).split()
    return {" ".join(words[i:i + width]) for i in range(len(words) - width + 1)}


class Avoid:
    """Texts a training prompt must not repeat: exact after folding, or half of its five-word runs."""

    def __init__(self, texts):
        self.exact = {fold(text) for text in texts}
        self.runs = set().union(*(runs(text) for text in texts)) if texts else set()

    def hits(self, text):
        if fold(text) in self.exact:
            return True
        mine = runs(text)
        return bool(mine) and 2 * len(mine & self.runs) >= len(mine)


def quotas(items):
    take = {}
    for item in items:
        name, count = item.rsplit("=", 1)
        if name not in SOURCES:
            raise SystemExit(f"{name}: not a source of this corpus ({', '.join(SOURCES)})")
        take[name] = int(count)
    return take


def cut_turns(conversations, turns):
    """The conversation up to and including its `turns`-th user turn (and that turn's answer, if any)."""
    kept, users = [], 0
    for message in conversations:
        if message["role"] == "user":
            if users == turns:
                break
            users += 1
        kept.append(message)
    return kept


def select_prompts(candidates, take, answered, avoid, seed):
    """`take[name]` prompts per source in seeded order, without answered ids, repeats and avoided texts."""
    order = sorted(candidates, key=lambda row: row["id"])
    random.Random(seed).shuffle(order)
    kept, seen, dropped = [], set(answered), collections.Counter()
    counts = collections.Counter()
    for row in order:
        name = source(row)
        if name not in take or counts[name] == take[name] or row["id"] in seen:
            continue
        seen.add(row["id"])
        text = "\n".join(message["content"] for message in row["conversations"] if message["role"] == "user")
        if not text.strip() or avoid.hits(text):
            dropped[name] += 1
            continue
        counts[name] += 1
        kept.append(row)
    short = {name: (counts[name], count) for name, count in take.items() if counts[name] != count}
    if short:
        raise SystemExit(f"not enough prompts (have, asked): {short}")
    return kept, dict(dropped)


def select_rows(files, take, seed, allow_short=False):
    """`take[name]` answered rows per source, earlier files first, then a seeded shuffle of the whole.

    A source with fewer rows than asked is an error unless `allow_short`, which keeps what there is."""
    kept, seen, counts = [], set(), collections.Counter()
    for rows in files:
        for row in rows:
            name = source(row)
            if name not in take or counts[name] == take[name] or row["id"] in seen or row.get("status", "success") != "success":
                continue
            seen.add(row["id"])
            counts[name] += 1
            kept.append(row)
    short = {name: (counts[name], count) for name, count in take.items() if counts[name] != count}
    if short and not allow_short:
        raise SystemExit(f"not enough rows (have, asked): {short}")
    random.Random(seed).shuffle(kept)
    return kept


def write(out, rows, manifest):
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = collections.Counter(source(row) for row in rows)
    manifest = {"scope": SCOPE, **manifest,
                "sources": {name: {**SOURCES[name], "rows": counts[name]} for name in SOURCES if counts[name]},
                "out": {"path": str(out), "sha256": sha256(out), "rows": len(rows),
                        "distinct_ids": len({row["id"] for row in rows})}}
    Path(str(out) + ".manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({"rows": len(rows), "sources": dict(counts), "sha256": manifest["out"]["sha256"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    prompts = commands.add_parser("prompts", help="prompts to answer")
    prompts.add_argument("--pool", type=Path, nargs="*", default=[], help="prompt rows in the trainer's format")
    prompts.add_argument("--export", nargs="*", default=[], metavar="SOURCE=FILE:FIELD", help="dataset exports")
    prompts.add_argument("--answered", type=Path, nargs="*", default=[], help="row files whose ids are left out")
    prompts.add_argument("--avoid", type=Path, nargs="*", default=[], help="JSONL of texts not to repeat")
    prompts.add_argument("--chat-turns", type=int, help="keep this many user turns of a conversation")
    rows = commands.add_parser("assemble", help="the corpus from answered rows")
    rows.add_argument("--rows", type=Path, nargs="+", required=True, help="answered row files, earlier first")
    rows.add_argument("--allow-short", action="store_true", help="keep a source that has fewer rows than asked")
    for command in (prompts, rows):
        command.add_argument("--take", nargs="+", required=True, metavar="SOURCE=ROWS")
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    take = quotas(args.take)
    record = lambda paths: [{"path": str(path), "sha256": sha256(path)} for path in paths]  # noqa: E731

    if args.command == "assemble":
        write(args.out, select_rows([read(path) for path in args.rows], take, args.seed, args.allow_short),
              {"inputs": record(args.rows), "take": take, "seed": args.seed, "allow_short": args.allow_short})
        return

    candidates, exports = [], []
    for path in args.pool:
        candidates += [{"id": row["id"], "conversations": row["conversations"]} for row in read(path)]
    for item in args.export:
        name, rest = item.split("=", 1)
        path, field = rest.rsplit(":", 1)
        if name not in SOURCES:
            raise SystemExit(f"{name}: not a source of this corpus")
        exports.append(Path(path))
        for row in read(path):
            text = row[field]
            candidates.append({"id": f"{name}:{hashlib.md5(text.encode()).hexdigest()}",
                               "conversations": [{"role": "user", "content": text}]})
    if args.chat_turns:
        for row in candidates:
            row["conversations"] = cut_turns(row["conversations"], args.chat_turns)
    answered = {row["id"] for path in args.answered for row in read(path)}
    avoid = Avoid([row["text"] for path in args.avoid for row in read(path)])
    kept, dropped = select_prompts(candidates, take, answered, avoid, args.seed)
    write(args.out, kept, {"inputs": record([*args.pool, *exports, *args.answered, *args.avoid]), "take": take,
                           "seed": args.seed, "chat_turns": args.chat_turns, "answered_ids": len(answered),
                           "dropped_as_benchmark_copies": dropped})


if __name__ == "__main__":
    main()
