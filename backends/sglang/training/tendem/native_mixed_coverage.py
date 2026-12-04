"""Build ordinary and 25%-targeted training masks on the frozen early-miss answers."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from clean_corpus import read, sha256, source
from native_early_coverage import BLOCK, FAMILIES, WINDOW

REPORT = Path(__file__).resolve().parents[2] / "results/rtx_pro_6000_tendem_native"
ARMS = ("ordinary", "mixed25")


def sample_row(mask, forced_count, rng):
    """Couple the uniform samples so that forcing a known miss changes only necessary slots."""
    start = next((i for i, value in enumerate(mask) if value), len(mask))
    eligible = list(range(start, len(mask) - BLOCK + 1))
    misses = [i for i, value in enumerate(mask) if value == 2]
    if (not misses or any(x not in (1, 2) for x in mask[start:]) or
            misses[-1] > len(mask) - BLOCK or not 0 <= forced_count <= len(misses)):
        raise ValueError("invalid answer mask, block horizon or targeted quota")
    rng.shuffle(eligible)
    forced = set(rng.sample(misses, forced_count))
    ordinary = set(eligible[:len(misses)])
    remaining = [i for i in eligible if i not in forced]
    mixed = forced.union(remaining[:len(misses) - forced_count])
    return {"ordinary": ordinary, "mixed25": mixed}


def build(rows, capture, work):
    slots = defaultdict(list)
    counts = Counter()
    for row in rows:
        family = FAMILIES[source(row)]
        mask = row["loss_mask"]
        if len(mask) != len(row["input_ids"]) or len(mask) > WINDOW:
            raise ValueError("token and mask lengths must match within the training window")
        counts[family] += 1
        slots[family].extend([row["id"]] * mask.count(2))
    if counts != capture["counts"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("unexpected family counts or duplicate training IDs")
    # Draw slots within each family before training. Small rows can receive a forced
    # slot and training order does not decide which rows receive a rounding remainder.
    quota = Counter()
    for family, ids in slots.items():
        rng = random.Random(f"42:mixed25:quota:{family}")
        quota.update(rng.sample(ids, (len(ids) + 2) // 4))
    stats = defaultdict(Counter)
    positions = {family: {arm: [0] * 4 for arm in ARMS} for family in counts}
    with (work / "ordinary.jsonl").open("x") as control, (work / "mixed25.jsonl").open("x") as treatment:
        for row in rows:
            name, mask = row["id"], row["loss_mask"]
            family = FAMILIES[source(row)]
            marks = sample_row(mask, quota[name], random.Random(f"42:mixed25:anchors:{name}"))
            s = stats[family]
            s["anchors_per_arm"] += len(marks["ordinary"])
            s["forced_miss_slots"] += quota[name]
            s["changed_slots"] += len(marks["mixed25"] - marks["ordinary"])
            first = next(i for i, x in enumerate(mask) if x)
            width = len(mask) - BLOCK + 1 - first
            for arm, stream in zip(ARMS, (control, treatment)):
                selected = marks[arm]
                s[f"{arm}_known_miss_slots"] += sum(mask[i] == 2 for i in selected)
                for i in selected:
                    positions[family][arm][4 * (i - first) // width] += 1
                new_mask = [2 if i in selected else min(x, 1) for i, x in enumerate(mask)]
                print(json.dumps({**row, "loss_mask": new_mask}), file=stream)
    return {"sampling_seed": 42, "forced_fraction": 0.25, "block": BLOCK, "counts": dict(counts),
            "parent_sha256": capture["parent_sha256"], "source_absent_sha256": capture["files"]["absent"],
            "anchors_by_family": dict(stats), "answer_start_quartiles": positions,
            "files": {arm: sha256(work / f"{arm}.jsonl") for arm in ARMS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--absent", type=Path, required=True, help="absent.jsonl from the frozen capture")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    capture = json.loads((REPORT / "early-coverage-corpus.json").read_text())
    if sha256(args.absent) != capture["files"]["absent"]:
        parser.error("expected the archived early-miss training answers")
    if args.out.exists():
        parser.error("choose a new output directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        work = Path(tmp) / "corpus"
        work.mkdir()
        manifest = build(read(args.absent), capture, work)
        if sha256(args.absent) != manifest["source_absent_sha256"]:
            raise ValueError("source corpus changed during sampling")
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        work.rename(args.out)


if __name__ == "__main__":
    main()
