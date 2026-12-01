#!/usr/bin/env python3
"""Training text for a drafter that is published: the recorded rows without one prompt source.

The stock-route text (`regen-pilot.jsonl`, 18,000 rows) takes 4,006 of its prompts from CodeAlpaca-20k,
whose source repository carries a CC BY-NC 4.0 data licence (its Hugging Face mirror says CC BY 4.0).
A drafter published under Apache-2.0 is trained without them. This keeps every other row of the base
file and fills up to the same row count from a second file of the same generator, in file order:
all of its remaining code rows, then math, then chat.

    python release_corpus.py --base regen-pilot.jsonl --more regen2-dedup.jsonl \\
        --drop codealpaca-20k --out regen-release.jsonl

Rows keep their bytes. Writes `<out>.manifest.json` with the counts per source and the SHA-256 of the
inputs and the output.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

ORDER = ("magicoder-evol-instruct", "gsm8k", "ultrachat")


def source(line):
    return json.loads(line)["id"].split(":", 1)[0]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def select(base, more, drop, rows):
    """Lines of the corpus: `base` without the dropped sources, then `more` by ORDER up to `rows`."""
    kept = [line for line in base if source(line) not in drop]
    seen = {json.loads(line)["id"] for line in kept}      # the base file may repeat an id; its rows are kept as recorded
    for name in ORDER:
        for line in more:
            if len(kept) == rows:
                return kept
            row_id = json.loads(line)["id"]
            if source(line) == name and name not in drop and row_id not in seen:
                seen.add(row_id)
                kept.append(line)
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--more", type=Path, required=True)
    parser.add_argument("--drop", nargs="+", required=True, help="prompt sources to leave out (the id prefix)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, help="rows of the output (default: the rows of the base file)")
    args = parser.parse_args()

    with args.base.open("rb") as handle:      # bytes: a row may hold U+2028, which str.splitlines would break at
        base = handle.readlines()
    with args.more.open("rb") as handle:
        more = handle.readlines()
    kept = select(base, more, set(args.drop), args.rows or len(base))
    if len(kept) != (args.rows or len(base)):
        raise SystemExit(f"only {len(kept)} rows available")
    args.out.write_bytes(b"".join(kept))
    count = lambda lines: dict(collections.Counter(source(line) for line in lines).most_common())  # noqa: E731
    manifest = {"scope": "Row selection only: which recorded rows a published drafter is trained on. Says nothing about "
                         "the text of the rows, which the target wrote on the serving route named in the base file's record.",
                "base": {"path": str(args.base), "sha256": sha256(args.base), "rows": len(base), "sources": count(base)},
                "more": {"path": str(args.more), "sha256": sha256(args.more), "rows": len(more), "sources": count(more)},
                "dropped_sources": sorted(args.drop), "fill_order": list(ORDER),
                "out": {"path": str(args.out), "sha256": sha256(args.out), "rows": len(kept), "sources": count(kept),
                        "rows_from_base": sum(source(line) not in args.drop for line in base),
                        "distinct_ids": len({json.loads(line)["id"] for line in kept})}}
    Path(str(args.out) + ".manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest["out"]))


if __name__ == "__main__":
    main()
