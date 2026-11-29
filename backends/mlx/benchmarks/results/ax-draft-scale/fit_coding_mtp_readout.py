"""Fit a compact draft vocabulary from Python source and target-generated training text."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rollouts", "split", "stdlib", "tokenizer", "parent", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    groups = json.loads(args.split.read_text())
    ids = {k: set(groups[k]) for k in ("fit", "selection", "held")}
    if sum(map(len, ids.values())) != len(set.union(*ids.values())):
        raise ValueError("Overlapping training and evaluation task IDs")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    source = Counter()
    used_files = []
    for path in sorted(args.stdlib.rglob("*.py")):
        name = path.relative_to(args.stdlib)
        if set(name.parts) & {
            "site-packages",
            "test",
            "tests",
            "ensurepip",
            "idlelib",
            "venv",
            "turtledemo",
        }:
            continue
        raw = path.read_bytes()
        try:
            tokens = tokenizer.encode(raw.decode("utf-8"), add_special_tokens=False).ids
        except UnicodeDecodeError:
            continue
        source.update(tokens)
        used_files.append((str(name), hashlib.sha256(raw).hexdigest()))
    counts = {k: Counter() for k in ids}
    seen = set()
    for line in args.rollouts.read_text().splitlines():
        row = json.loads(line)
        name = row["id"]
        if name in seen:
            raise ValueError(f"Duplicate generated sequence {name}")
        seen.add(name)
        for group, names in ids.items():
            if name in names:
                counts[group].update(row["tokens"])
    if not set.union(*ids.values()) <= seen:
        raise ValueError("Missing generated sequences")
    parent = json.loads(args.parent.read_text())
    bias = dict(zip(parent["tokens"], parent["bias"], strict=True))
    # Prefer subwords repeatedly observed in code over equally common general-language tokens.
    # Retain all observed teacher-fit labels, byte-level fallbacks, and EOS.
    fixed = set(range(512)) | {248044, 248046} | counts["fit"].keys()
    fixed.update(k for k, v in bias.items() if v)
    rank = sorted(source, key=lambda k: (-source[k], k))
    order = rank + list(range(248320))
    trials = []
    chosen = None
    for size in (8192, 16384, 24576, 32768):
        tokens = set(fixed)
        for k in order:
            if len(tokens) >= size:
                break
            tokens.add(k)
        hits = sum(n for k, n in counts["selection"].items() if k in tokens)
        trials.append(
            {"rows": len(tokens), "dev_hits": hits, "dev_tokens": counts["selection"].total()}
        )
        if chosen is None and (hits >= 0.995 * counts["selection"].total() or size == 32768):
            chosen = sorted(tokens)
    out = dict(schema=parent["schema"], tokens=chosen, bias=[bias.get(k, 0.0) for k in chosen])
    args.out.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    held = counts["held"]
    receipt = dict(
        trials=trials,
        rows=len(chosen),
        mandatory=len(fixed),
        held_hits=sum(held[k] for k in chosen),
        held_tokens=held.total(),
        source_tokens=source.total(),
        source_files=used_files,
        readout_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
    )
    args.out.with_suffix(".fit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print({k: v for k, v in receipt.items() if k != "source_files"})


if __name__ == "__main__":
    main()
