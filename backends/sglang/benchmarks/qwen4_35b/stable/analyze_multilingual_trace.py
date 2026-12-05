"""Validate CUDA draft traces against published runs and compare same-prefix probes."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_request(events, row):
    output = row["output"]
    n = row["rounds"]
    if not output or n < 1 or len(events) not in (n, n + 1):
        raise ValueError("incomplete trace")
    reconstructed = [events[0]["draft"][0]]
    hist = Counter()
    reached = Counter()
    for event in events[:n]:
        draft, pool, k, bonus = (
            event[key] for key in ("draft", "pool", "accepted", "bonus")
        )
        if (
            len(draft) != 8
            or len(pool) != 7
            or not 0 <= bonus < 248320
            or not 0 <= k <= 7
            or draft[0] != reconstructed[-1]
            or len(reconstructed) >= len(output)
        ):
            raise ValueError("inconsistent draft anchor or acceptance")
        for t, ids in zip(draft[1:], pool, strict=True):
            if (
                len(ids) != 16
                or len(set(ids)) != 16
                or t not in ids
                or min(ids) < 0
                or max(ids) >= 248320
            ):
                raise ValueError("invalid top-16 or selected path")
        if k < 7 and bonus == draft[1 + k]:
            raise ValueError("first rejection agrees with chosen proposal")
        slots_left = len(output) - len(reconstructed)
        reached["accepted"] += min(k, slots_left)
        if k < 7 and k < slots_left:
            reached[
                "miss_outside_pool" if bonus not in pool[k] else "miss_inside_pool"
            ] += 1
        reconstructed.extend([*draft[1 : 1 + k], bonus])
        hist[k] += 1
    if reconstructed[: len(output)] != output:
        raise ValueError("rounds did not reproduce returned tokens")
    if hist != Counter({i: v for i, v in enumerate(row["histogram"]) if v}):
        raise ValueError("acceptance histogram mismatch")
    # The scheduler can launch one more graph before it sees the stop.
    if len(events) > n and events[n]["draft"][0] != reconstructed[-1]:
        raise ValueError("unexpected trailing graph anchor")
    reached["discarded_graphs"] = len(events) - n
    return reached


def analyze(directory, archived, direct_dir):
    evidence = load(HERE / "combined-host-results.json")
    direct_path = direct_dir / "direct-0-stable.json"
    if digest(direct_path) != evidence["direct_control_sha256"][direct_path.stem]:
        raise ValueError("direct reference changed")
    direct = {
        (r["panel"], r["id"]): r["token_ids"]
        for r in load(direct_path)
        if r["domain"] == "multilingual" and r["mode"] == "natural"
    }
    expected = {
        (*key, offset)
        for key, ids in direct.items()
        for offset in [-1, *range(0, min(48, len(ids) - 1), 4)]
    }
    probes = defaultdict(dict)
    natural = defaultdict(dict)
    hashes = {}
    for lane, launches in (("stock", (1, 2)), ("ranked", (0, 3))):
        events = defaultdict(list)
        log = directory / f"{lane}.log"
        for line in log.read_text().splitlines():
            if line.startswith("TENDEM_CUDA_ROUND "):
                evt = json.loads(line.split(" ", 1)[1])
                events[evt["rid"]].append(evt)
        controls = []
        for number in launches:
            name = f"{lane}-{number}-combined"
            path = archived / (name + ".json")
            if digest(path) != evidence["combined_launches"][name]["rows_sha256"]:
                raise ValueError("archived response digest mismatch")
            controls.append(
                {
                    (r["panel"], r["id"]): r
                    for r in load(path)
                    if r["domain"] == "multilingual" and r["mode"] == "natural"
                }
            )
        path = directory / f"{lane}.json"
        hashes[lane] = {"rows": digest(path), "log": digest(log)}
        remaining = expected.copy()
        for row in load(path):
            key = (row["panel"], row["id"])
            offset = row["offset"]
            remaining.remove((*key, offset))
            sequence = events.pop(row["rid"])
            counts = validate_request(sequence, row)
            if offset == -1:
                for control in controls:
                    prev = control[key]
                    if (
                        row["output"] != prev["token_ids"]
                        or row["rounds"] != prev["meta"]["spec_verify_ct"]
                        or row["histogram"]
                        != prev["meta"]["spec_correct_drafts_histogram"]
                    ):
                        raise ValueError(
                            "instrumentation changed the natural generation"
                        )
                natural[key][lane] = {
                    "tokens": len(row["output"]),
                    "rounds": row["rounds"],
                    **counts,
                }
            else:
                if len(row["output"]) != 2 or row["rounds"] != 1:
                    raise ValueError(
                        "expected two output tokens and a single probe round"
                    )
                event = sequence[0]
                gold = row["output"][1]
                probes[(*key, offset)][lane] = (
                    row["output"],
                    gold in event["pool"][0],
                    event["draft"][1] == gold,
                )
        if remaining or events:
            raise ValueError("incomplete or extra traced requests")
    per_panel = defaultdict(Counter)
    outcomes = {
        (True, True): "both",
        (True, False): "public_only",
        (False, True): "combined_only",
        (False, False): "neither",
    }
    for (panel, idx, offset), pair in probes.items():
        s, r = pair["stock"], pair["ranked"]
        tally = per_panel[panel]
        tally["attempted"] += 1
        if s[0] != r[0]:
            tally["route_disagreement"] += 1
            continue
        if s[0] != direct[panel, idx][offset : offset + 2]:
            tally["both_differ_from_direct"] += 1
            continue
        tally["matched_direct"] += 1
        for i, metric in ((1, "pool"), (2, "selected")):
            tally[f"{metric}_{outcomes[s[i], r[i]]}"] += 1
    decomposition = defaultdict(Counter)
    for (panel, _), arms in natural.items():
        stock, ranked = arms["stock"], arms["ranked"]
        # Rounds = tokens * (rounds/token). Split their product difference
        # symmetrically at each prompt, then add the signed contributions.
        t0, t1 = stock["tokens"], ranked["tokens"]
        c0, c1 = stock["rounds"] / t0, ranked["rounds"] / t1
        decomposition[panel]["round_delta"] += ranked["rounds"] - stock["rounds"]
        decomposition[panel]["length_component"] += (t1 - t0) * (c1 + c0) / 2
        decomposition[panel]["rounds_per_token_component"] += (c1 - c0) * (t1 + t0) / 2
    return {
        "input_hashes": hashes,
        "natural_round_decomposition_per_launch": decomposition,
        "matched_prefix_first_slots": per_panel,
        "natural_by_request": [
            {"panel": p, "id": idx, **v} for (p, idx), v in sorted(natural.items())
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("directory", "archived", "direct"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory, args.archived, args.direct), indent=2))
