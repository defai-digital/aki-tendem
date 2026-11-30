#!/usr/bin/env python3
"""Start and end of a drafter's training metrics, from the `train-metrics.txt` of its package.

SpecForge logs the metrics of the batch it is about to learn from every ten steps, so with one epoch
over rows it has not seen the log is a teacher-forced measurement on unseen text. This script averages
the first and the last logged steps of each arm and writes one report. The first window is close to
the parent drafter but already holds some training (15 logged steps are 150 updates), and the two
windows are different batches, so the difference understates the gain and carries batch noise.

    python train_curve.py --arms NAME=DIR [NAME=DIR ...] --scope "..." --out training-curves.json

Teacher-forced: every draft block starts from the target's own text, so the numbers say what the
drafter learned on its training distribution, not how fast a served route is.
"""
import argparse
import ast
import json
from pathlib import Path
import re

LENGTH = "dflash2/selector/greedy_accepted_length"
TOP1 = "position_{}/hard_label/unary_top1_accuracy"
POSITIONS = (1, 4, 8, 12, 15)


def logged(path):
    rows = []
    for line in path.read_text().splitlines():
        match = re.match(r"step (\d+): (\{.*\})", line)
        if match:
            rows.append((int(match.group(1)), ast.literal_eval(match.group(2))))
    if any(later <= earlier for (earlier, _), (later, _) in zip(rows, rows[1:])):
        raise SystemExit(f"{path}: steps are not increasing; the log holds more than one run")
    return rows


def mean(rows, key):
    values = [metrics[key] for _, metrics in rows if key in metrics]
    return round(sum(values) / len(values), 4) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", nargs="+", required=True, metavar="NAME=DIR")
    parser.add_argument("--first", type=int, default=15, help="logged steps averaged at the start")
    parser.add_argument("--last", type=int, default=30, help="logged steps averaged at the end")
    parser.add_argument("--scope", required=True, help="device, data, and what the numbers do not show")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    arms = {}
    for item in args.arms:
        name, directory = item.split("=", 1)
        rows = logged(Path(directory) / "train-metrics.txt")
        if len(rows) < args.first + args.last:
            raise SystemExit(f"{name}: {len(rows)} logged steps, fewer than --first plus --last")
        start, end = rows[:args.first], rows[-args.last:]
        arms[name] = {
            "logged_steps": len(rows), "last_step": rows[-1][0],
            "greedy_accepted_length": {"start": mean(start, LENGTH), "end": mean(end, LENGTH)},
            "top1_accuracy_by_position": {
                str(p): {"start": mean(start, TOP1.format(p)), "end": mean(end, TOP1.format(p))}
                for p in POSITIONS}}
        print(name, arms[name]["greedy_accepted_length"], flush=True)
    args.out.write_text(json.dumps({
        "scope": args.scope, "start": f"mean of the first {args.first} logged steps",
        "end": f"mean of the last {args.last} logged steps", "length_metric": LENGTH,
        "accuracy_metric": TOP1.format("K"), "arms": arms}, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
