"""Choose a pre-verification margin threshold on matched, timed proposal histories."""

import argparse
import json
import subprocess
from pathlib import Path

from compact_anchor_dispatch import REFERENCES, compare_schedules
from compact_mtp import HERE, digest, requests, serving_env
from compact_pair import validate
from compact_prepacked_study import DISK, DISK_WEIGHT, archived
from native_pair import invoke, write

THRESHOLDS = (0, 0.5, 1, 2, 4, 8)


def validate_history(request, row, events):
    """Bind every logged proposal to the emitted greedy prefix for this request."""
    tokens = row["token_ids"]
    consumed = 0
    for pos, anchor, draft, _, accepted, _ in events:
        if (
            consumed >= len(tokens)
            or pos != len(request["token_ids"]) + consumed
            or anchor != tokens[consumed]
            or bool(accepted)
            != (consumed + 1 < len(tokens) and draft == tokens[consumed + 1])
        ):
            raise ValueError("proposal trace diverged from the committed token history")
        consumed += 1 + accepted


def validate_trace(request, row, events):
    validate(row, DISK, request["max_new_tokens"])
    for event in events:
        if len(event) != 6:
            raise ValueError("invalid timed proposal trace")
        pos, anchor, draft, margin, accepted, us = event
        if (
            any(type(n) is not int for n in (pos, anchor, draft, accepted, us))
            or not 0 <= draft <= 248076
            or type(margin) not in (int, float)
            or not 0 <= margin < 1e30
            or accepted not in (0, 1)
            or us <= 0
        ):
            raise ValueError("invalid timed proposal trace")
    if (
        len(events) != row["stats"]["proposed"]
        or sum(v[4] for v in events) != row["stats"]["accepted"]
    ):
        raise ValueError("trace and serving counters disagree")
    length = len(row["token_ids"])
    cap = request["max_new_tokens"]
    rounds = row["stats"]["rounds"]
    accepted = row["stats"]["accepted"]
    # Prefill supplies the first token. Below the cap, the stream also contains
    # one terminal token that the serving API excludes from token_ids.
    advances = length - int(length == cap)
    singleton = rounds - len(events)
    if rounds + accepted != advances or not (
        singleton == 0
        or (singleton == 1 and length >= cap - 1 and len(events) + accepted == cap - 2)
    ):
        raise ValueError("proposal trace does not cover the serving trajectory")
    validate_history(request, row, events)
    if events and events[-1][0] - len(request["token_ids"]) >= cap - 2:
        raise ValueError("unexpected proposal at the final singleton")


def capture(engine, target, bundle, prompts, threshold):
    env = serving_env()
    env["AX_FLASH_NEXT_MTP_VERIFIER"] = "batched"
    warmup = dict(prompts[0], max_new_tokens=4)
    proc = subprocess.run(
        [engine, target, "margin-trace", bundle, str(threshold)],
        input=json.dumps([warmup, *prompts]),
        text=True,
        env=env,
        capture_output=True,
        check=True,
    )
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    events = []
    for line in proc.stderr.splitlines():
        if line.startswith("MARGIN_VERIFY "):
            _, pos, anchor, draft, margin, accepted, us = line.split()
            events.append(
                (
                    int(pos),
                    int(anchor),
                    int(draft),
                    float(margin),
                    int(accepted),
                    int(us),
                )
            )
    offset = 0
    traces = []
    for row, request in zip(rows, [warmup, *prompts], strict=True):
        count = row["stats"]["proposed"]
        chunk = events[offset : offset + count]
        validate_trace(request, row, chunk)
        offset += count
        traces.append(chunk)
    if offset != len(events):
        raise ValueError("unclaimed trace events")
    return rows[1:], traces[1:]


def calibrate(engine, target, bundle, output):
    prompts = requests("validation")
    direct = invoke(engine, target, ["direct"], prompts, False)
    runs = []
    for i, serial in enumerate((False, True, True, False)):
        reversed_order = i >= 2
        rows, traces = capture(
            engine,
            target,
            bundle,
            prompts[::-1] if reversed_order else prompts,
            1e30 if serial else 0,
        )
        if reversed_order:
            rows.reverse()
            traces.reverse()
        for row, ref in zip(rows, direct, strict=True):
            if row["token_ids"] != ref["token_ids"]:
                raise ValueError("calibration diverged from direct")
        write(output / f"calibration-{i}.json", {"rows": rows, "events": traces})
        runs.append(traces)
    return select_threshold(runs)


def select_threshold(runs):
    if len(runs) != 4 or not any(runs[0]):
        raise ValueError("expected four calibration runs with observed proposals")
    costs = {t: 0 for t in THRESHOLDS}
    count = {t: {"total": 0, "accepted": 0} for t in THRESHOLDS}
    for aligned in zip(*runs, strict=True):
        for pair1, serial1, serial2, pair2 in zip(*aligned, strict=True):
            if any(row[:5] != pair1[:5] for row in (serial1, serial2, pair2)):
                raise ValueError("mismatched proposal history, margin or acceptance")
            for threshold in THRESHOLDS:
                route_serial = pair1[3] < threshold
                costs[threshold] += (
                    (serial1[5] + serial2[5]) if route_serial else (pair1[5] + pair2[5])
                )
                if route_serial:
                    count[threshold]["total"] += 1
                    count[threshold]["accepted"] += pair1[4]
    selected = min(THRESHOLDS, key=costs.__getitem__)
    return {
        "selected": selected,
        "verifier_us_across_two_passes": costs,
        "serial_proposals_per_pass": count,
    }


def load_threshold(path, meta):
    selection = json.loads(path.read_bytes())
    if selection["meta"] != meta:
        raise ValueError("calibration engine, checkpoint or patch differs")
    prompts = requests("validation")
    runs = []
    for i in range(4):
        batch = json.loads((path.parent / f"calibration-{i}.json").read_bytes())
        for request, row, events in zip(
            prompts, batch["rows"], batch["events"], strict=True
        ):
            validate_trace(request, row, events)
        runs.append(batch["events"])
    # JSON turns the numeric threshold keys in the summaries into strings.
    result = json.loads(json.dumps(select_threshold(runs)))
    if selection["result"] != result:
        raise ValueError("calibration selection differs from the recorded timings")
    if result["selected"] == 0:
        raise ValueError(
            "the released pair schedule won calibration; skip the timed trial"
        )
    return result["selected"]


def check_route_mix(engine, target, bundle, reference, panel, threshold, output):
    protocol, direct_hash, native_name, native_hash = REFERENCES[panel]
    cases = archived(reference / "protocol.json", protocol)["plan"]
    direct = archived(reference / "0-direct.json", direct_hash)
    native = archived(reference / native_name, native_hash)
    rows, traces = capture(
        engine, target, bundle, [c["request"] for c in cases], threshold
    )
    mix = {}
    for case, row, trace, ref, old in zip(
        cases, rows, traces, direct, native, strict=True
    ):
        if row["token_ids"] != ref["token_ids"] or any(
            row["stats"][key] != old["stats"][key]
            for key in ("rounds", "proposed", "accepted")
        ):
            raise ValueError("diagnostic rerun changed the serving trajectory")
        for _, _, _, margin, accepted, _ in trace:
            key = ("sequential" if margin < threshold else "pair") + (
                "_accepted" if accepted else "_rejected"
            )
            totals = mix.setdefault(case["panel"], {})
            totals[key] = totals.get(key, 0) + 1
    write(output / "rows.json", rows)
    write(output / "traces.json", traces)
    return mix


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "bundle", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--panel", choices=("calibration", *REFERENCES), required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument(
        "--trace-panel",
        action="store_true",
        help="Report route counts in a separate diagnostic launch",
    )
    args = parser.parse_args()
    meta = {
        "engine": digest(args.engine),
        "weight": digest(args.bundle / "mtp.safetensors"),
        "patch": digest(HERE / "compact-margin-verify.patch"),
    }
    if meta["weight"] != DISK_WEIGHT:
        raise ValueError("expected the released prepacked MTP")
    if args.panel == "calibration":
        args.output.mkdir(parents=True, exist_ok=False)
        result = calibrate(args.engine, args.target, args.bundle, args.output)
    else:
        if args.selection is None or args.reference is None:
            parser.error("timed panels require --selection and --reference")
        threshold = load_threshold(args.selection, meta)
        args.output.mkdir(parents=True, exist_ok=False)
        if args.trace_panel:
            result = check_route_mix(
                args.engine,
                args.target,
                args.bundle,
                args.reference,
                args.panel,
                threshold,
                args.output,
            )
        else:
            result = compare_schedules(
                args.engine,
                args.engine,
                ["margin-verify", args.bundle, str(threshold)],
                args.target,
                args.bundle,
                args.reference,
                args.panel,
                args.output,
            )
    write(args.output / "summary.json", {"meta": meta, "result": result})
