"""Prepare source- and length-matched seen/fresh arms for continuing a single native checkpoint.

Both arms are drawn from target-answered rows. Newness means the ID and all normalized user turns
are absent from the parent's training text. Matching uses source, turn count and a log2 bin of
conversation characters; token counts and semantic duplication are not controlled by this match.
"""
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from clean_corpus import fold, read, sha256, source


def fields(row):
    turns = row["conversations"]
    users = tuple(fold(m["content"]) for m in turns if m["role"] == "user")
    chars = sum(len(m["content"]) for m in turns)
    return (source(row), len(users), chars.bit_length()), users


def pair(seen, pool, quotas, seed):
    parent_ids = {row["id"] for row in seen}
    parent_text = {u for row in seen for u in fields(row)[1]}
    rng = random.Random(seed)
    groups = []
    for rows, fresh in ((seen, False), (pool, True)):
        buckets = defaultdict(list)
        used_ids, used_text = set(), set()
        rows = list(rows)
        rng.shuffle(rows)
        for row in rows:
            if row.get("status", "success") != "success" or source(row) not in quotas:
                continue
            key, users = fields(row)
            if not users or not all(users) or row["id"] in used_ids or not used_text.isdisjoint(users):
                continue
            if fresh and (row["id"] in parent_ids or not parent_text.isdisjoint(users)):
                continue
            buckets[key].append(row)
            used_ids.add(row["id"])
            used_text.update(users)
        groups.append(buckets)

    old, new = groups
    pairs = []
    for name, count in quotas.items():
        matches = [match for key in sorted(old) if key[0] == name for match in zip(old[key], new.get(key, []))]
        if len(matches) < count:
            raise ValueError(f"{name}: only {len(matches)} eligible pairs for {count} requested")
        pairs.extend(rng.sample(matches, count))
    rng.shuffle(pairs)
    return pairs


def replay_revision(pairs, seen, pool, revision):
    """Apply the published pair replacement by stable source IDs in the original corpora."""
    index = revision["row_index"]
    if type(index) is not int or not 0 <= index < len(pairs):
        raise ValueError("invalid recorded pair index")
    old, fresh = pairs[index]
    if (old["id"], fresh["id"]) != (revision["seen_original"], revision["removed"]):
        raise ValueError("selected pair differs from the recorded revision")
    def lookup(rows, key):
        matches = [row for row in rows if row["id"] == key]
        if len(matches) != 1:
            raise ValueError(f"expected one row with id {key}")
        return matches[0]
    replacement = lookup(seen, revision["seen_replacement"]), lookup(pool, revision["added"])
    if fields(replacement[0])[0] != fields(replacement[1])[0]:
        raise ValueError("replacement pair has different strata")
    pairs[index] = replacement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("seen", "pool", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replay-manifest", type=Path, help="rebuild the recorded continuation pair revision")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a new output directory")
    quotas = {"ultrachat": 1536, "gsm8k": 512}
    seen, pool = read(args.seen), read(args.pool)
    pairs = pair(seen, pool, quotas, args.seed)
    reference = json.loads(args.replay_manifest.read_text()) if args.replay_manifest else None
    if reference is not None:
        replay_revision(pairs, seen, pool, reference["revision"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "pairs"
        stage.mkdir()
        manifest = {"parent_data_sha256": sha256(args.seen), "pool_sha256": sha256(args.pool),
                    "seed": args.seed, "sources_per_arm": quotas, "rows_per_arm": len(pairs),
                    "matched_bins": dict(Counter(str(fields(a)[0]) for a, b in pairs)), "files": {}}
        for i, name in enumerate(("seen", "fresh")):
            path = stage / f"{name}.jsonl"
            with path.open("w") as f:
                for pair_rows in pairs:
                    f.write(json.dumps(pair_rows[i], ensure_ascii=False) + "\n")
            manifest["files"][name] = sha256(path)
        if reference is not None:
            manifest["revision"] = reference["revision"]
            if manifest != reference:
                raise ValueError("rebuilt rows or input digests differ from the recorded manifest")
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(args.out)


if __name__ == "__main__":
    main()
