"""Test whether longer left context resolves conflicting copy proposals."""

import argparse
import json
from pathlib import Path

from compact_prepacked_study import archived
from direct_features import EOS
from feature_prefix_copy import copy_candidate
from native_pair import write
from target_prefix_copy import observations, schedule


def longer_context(history):
    token, bucket = copy_candidate(history)
    if bucket != 6:
        return token, bucket
    # Only conflicting four-token suffixes reach this branch. Prefer recency on ties.
    width = 4
    suffix = history[-width:]
    best = width
    for pos in reversed(range(len(history) - width)):
        if history[pos : pos + width] != suffix:
            continue
        length = width
        while (
            length < 32
            and pos + width > length
            and history[pos + width - length - 1] == history[-length - 1]
        ):
            length += 1
        if length > best:
            token, best = history[pos + width], length
    return token, bucket


def compare(root, hashes):
    cases = archived(root / "plan.json", hashes["plan.json"])
    launches = [
        archived(root / name, sha)
        for name, sha in hashes.items()
        if name.endswith("-copy-only.json")
    ]
    if len(launches) != 2:
        raise ValueError("expected two target-copy launches")
    report = []
    for case, row, repeated in zip(cases, *launches, strict=True):
        cap = case["request"]["max_new_tokens"]
        ids = row["token_ids"]
        if repeated["token_ids"] != ids:
            raise ValueError("copy streams differ across launches")
        tokens = ids + ([EOS[0]] if len(ids) < cap else [])
        result = {"panel": case["panel"], "id": case["id"]}
        for name, nominate in (("recent", copy_candidate), ("longer", longer_context)):
            trace = observations(case["request"]["token_ids"], tokens, nominate=nominate)
            keys = ("rounds", "proposed", "accepted")
            result[name] = dict(zip(keys, schedule(trace, 234, cap), strict=True))
            if name == "recent" and any(
                result[name] != {k: r["stats"][k] for k in keys}
                for r in (row, repeated)
            ):
                raise ValueError("replay differs from measured copy counters")
        report.append(result)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hashes = json.loads((args.measurements / "summary.json").read_bytes())["raw_sha256"]
    write(args.output, compare(args.measurements, hashes))
