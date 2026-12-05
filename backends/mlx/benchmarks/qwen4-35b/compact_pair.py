"""Compare fitted and full Qwen MTP on identical target schedules and public controls."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from time import perf_counter_ns

from calibrate import CONFIG as PUBLIC_CONFIG
from calibrate import PARENT as PUBLIC_WEIGHT
from compact_mtp import (
    HERE,
    INDEX,
    PARENT,
    digest,
    requests,
    serving_env,
    validate_target,
)
from compact_mtp_bench import PANELS, cases
from direct_features import EOS
from feature_basis import extra_plans
from feature_distill import multilingual
from native_pair import invoke, write

ARMS = (
    "direct",
    "public",
    "full-single",
    "compact-single",
    "full-pair",
    "compact-pair",
)
ORDER = (*ARMS, *reversed(ARMS))
PAIR_ARMS = (
    "compact-pair",
    "full-pair",
    "compact-q4",
    "compact-q8",
    "compact-q4-conditional",
    "compact-q4-shared-prompt",
    "compact-handoff",
    "compact-q4-shared-prompt-mixed",
    "compact-width384",
    "compact-width384-affine8",
    "compact-width384-prepacked",
    "compact-width384-prior",
    "full-q4-shared-prompt",
    "compact-prefix0",
    "compact-prefix12",
    "compact-prefix24",
)
FITTED = "8f07e0c4e9fcc5b0997ec643e8856a640e6f27c5685b179d6b8286f3f74a9bf2"
LONG_PANEL = "85d27957e216b1d9bf57fcbf8b4a8adcedde46d969be61a8f07100bb826a2926"


def plan():
    base = cases()
    confirmation = extra_plans()["confirmation"]
    domains = [
        c["domain"]
        for c in json.loads((HERE / "selector-ablation-panel.json").read_bytes())[
            "confirmation"
        ]
    ]
    rows = [
        {"panel": "confirmation", "domain": d, "id": str(i), "request": r}
        for i, (d, r) in enumerate(zip(domains, confirmation, strict=True))
    ]
    rows.extend({k: c[k] for k in ("panel", "domain", "id", "request")} for c in base)
    rows.extend(
        {"panel": "multilingual", "domain": "multilingual", "id": str(i), "request": r}
        for i, r in enumerate(multilingual())
    )
    path = HERE / "selector-evolution-panel.json"
    if digest(path) != LONG_PANEL:
        raise ValueError("changed extended decode panel")
    for c in json.loads(path.read_bytes())["cases"]:
        rows.append(
            {
                "panel": "extended",
                "domain": c["domain"],
                "id": c["id"],
                "request": dict(c["request"], max_new_tokens=128),
            }
        )
    ids = [tuple(c["request"]["token_ids"]) for c in rows]
    reserved = {
        tuple(r["token_ids"]) for s in ("train", "validation") for r in requests(s)
    }
    if (
        len(set(ids)) != len(ids)
        or set(ids) & reserved
        or any(
            len(c["request"]["token_ids"]) + c["request"]["max_new_tokens"] > 512
            for c in rows
        )
    ):
        raise ValueError("overlapping or oversized requests")
    return rows


def validate(row, arm, cap):
    ids = row["token_ids"]
    stats = row["stats"]
    if (
        row["elapsed_ns"] <= 0
        or type(row["elapsed_ns"]) is not int
        or len(ids) > cap
        or any(type(i) is not int or not 0 <= i <= 248076 or i in EOS for i in ids)
    ):
        raise ValueError("invalid token stream or timing")
    if arm == "direct":
        if stats is not None:
            raise ValueError("direct returned draft statistics")
        return
    keys = (
        "rounds",
        "accepted",
        "compared" if arm in ("public", "tendem") else "proposed",
    )
    if any(type(stats[k]) is not int or stats[k] < 0 for k in keys):
        raise ValueError("invalid draft counters")
    if stats["accepted"] > stats[keys[-1]] or (
        arm not in ("public", "tendem") and stats["proposed"] > stats["rounds"]
    ):
        raise ValueError("inconsistent speculative counts")
    if arm not in ("public", "tendem") and (
        stats["rounds"] > cap
        or any(
            type(stats[k]) is not int or stats[k] < 0
            for k in ("draft_us", "verify_us", "rejection_us")
        )
    ):
        raise ValueError("invalid verifier timing or round count")
    if arm in PAIR_ARMS and stats["rejection_us"] != 0:
        raise ValueError("recoverable verifier unexpectedly replayed a rejection")


def validate_bundle(target, bundle):
    validate_target(target)
    meta = json.loads((bundle / "compact-mtp.json").read_bytes())
    if (
        meta["parent_sha256"],
        meta["target_index_sha256"],
        meta["fit"],
        meta["ranked_channels"],
        meta["sha256"],
    ) != (PARENT, INDEX, "fitted", 256, FITTED) or digest(
        bundle / "mtp.safetensors"
    ) != FITTED:
        raise ValueError("expected the published fitted half-width study checkpoint")


def run(engine, target, bundle, public, output):
    validate_bundle(target, bundle)
    if (
        digest(public / "model.safetensors") != PUBLIC_WEIGHT
        or digest(public / "config.json") != PUBLIC_CONFIG
    ):
        raise ValueError("unexpected public DFlash2 checkpoint")
    rows = plan()
    receipt = {
        "order": ORDER,
        "engine": digest(engine),
        "target_index": INDEX,
        "compact": FITTED,
        "full": PARENT,
        "public": PUBLIC_WEIGHT,
        "mode": "tiles12",
        "plan": rows,
    }
    launches(engine, target, bundle, {"public": public}, output, receipt)


def launches(engine, target, bundle, drafters, output, receipt):
    output.mkdir(exist_ok=True)
    fd = os.open(output, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("this benchmark directory has an active runner") from exc
        run_order(engine, target, bundle, drafters, output, receipt)
    finally:
        os.close(fd)


def run_order(engine, target, bundle, drafters, output, receipt):
    rows = receipt["plan"]
    order = receipt["order"]
    # Finished launches are immutable and reusable if a later process fails.
    conf = output / "protocol.json"
    if conf.exists():
        if json.loads(conf.read_bytes()) != json.loads(json.dumps(receipt)):
            raise ValueError("incompatible existing study")
    else:
        tmp = conf.with_suffix(".tmp")
        if any(path != tmp for path in output.iterdir()):
            raise ValueError("pre-existing unbound files")
        write(tmp, receipt)
        tmp.replace(conf)
    for i, arm in enumerate(order):
        dest = output / f"{i}-{arm}.json"
        if dest.exists():
            checked(json.loads(dest.read_bytes()), arm, rows)
            continue
        rev = i >= len(order) // 2
        panel = rows[::-1] if rev else rows
        args = [arm]
        if arm == "compact-q4-shared-prompt-mixed":
            # Both fits run the identical released projection and verifier code.
            args = ["compact-q4-shared-prompt", drafters[arm]]
        elif arm == "compact-width384-prior":
            args = ["compact-width384", drafters[arm]]
        elif arm in (
            "compact-width384",
            "compact-width384-affine8",
            "compact-width384-prepacked",
        ):
            args.append(drafters[arm])
        elif arm.startswith("compact"):
            args.append(bundle)
        elif arm in ("public", "tendem"):
            args.append(drafters[arm])
        result = invoke(
            engine,
            target,
            args,
            [
                dict(rows[0]["request"], max_new_tokens=4),
                *[c["request"] for c in panel],
            ],
            args[0] in PAIR_ARMS,
        )[1:]
        if rev:
            result.reverse()
        checked(result, arm, rows)
        tmp = dest.with_suffix(".tmp")
        write(tmp, result)
        tmp.replace(dest)
        print(i, arm, flush=True)


def checked(result, arm, rows):
    for r, c in zip(result, rows, strict=True):
        validate(r, arm, c["request"]["max_new_tokens"])


def stream_digest(streams):
    return hashlib.sha256(
        json.dumps(streams, separators=(",", ":")).encode()
    ).hexdigest()


def load_runs(directory):
    rows = plan()
    protocol = json.loads((directory / "protocol.json").read_bytes())
    if (
        tuple(protocol["order"]),
        protocol["mode"],
        protocol["compact"],
        protocol["full"],
        protocol["target_index"],
        protocol["public"],
        protocol["plan"],
    ) != (ORDER, "tiles12", FITTED, PARENT, INDEX, PUBLIC_WEIGHT, rows):
        raise ValueError("unexpected study inputs")
    arms = {arm: [] for arm in ARMS}
    hashes = {}
    for i, arm in enumerate(ORDER):
        path = directory / f"{i}-{arm}.json"
        batch = json.loads(path.read_bytes())
        checked(batch, arm, rows)
        arms[arm].append(batch)
        hashes[path.name] = digest(path)
    ref = [r["token_ids"] for r in arms["direct"][0]]
    if (
        stream_digest(ref[:76])
        != "e05ab4038529e0cdac54090f003cd9894263484854b82e275223f5e362f99773"
    ):
        raise ValueError("direct differs from independent frozen 76-prompt reference")
    for arm in ARMS:
        if arm == "public":
            continue
        for batch in arms[arm]:
            if [r["token_ids"] for r in batch] != ref:
                raise ValueError(f"{arm} differs from direct")
    for model in ("compact", "full"):
        reference = None
        for route in ("single", "pair"):
            for batch in arms[f"{model}-{route}"]:
                counts = [
                    tuple(r["stats"][k] for k in ("rounds", "proposed", "accepted"))
                    for r in batch
                ]
                if reference is not None and counts != reference:
                    raise ValueError(
                        f"{model} changed scheduling on identical prefixes"
                    )
                reference = counts
    return protocol, arms, hashes


def panel_metrics(cases, arms, expected, decode, comparisons=None, *, direct_ids=None):
    import numpy as np

    if direct_ids is None and "direct" not in arms:
        raise ValueError("a measured or archived direct stream is required")
    ref = (
        direct_ids
        if direct_ids is not None
        else [r["token_ids"] for r in arms["direct"][0]]
    )
    if len(ref) != len(cases):
        raise ValueError("direct stream count differs from request count")
    labels = np.array([r["domain"] for r in cases])
    rng = np.random.default_rng(1701)
    strata = [np.flatnonzero(labels == label) for label in sorted(set(labels))]
    draws = np.column_stack([rng.choice(s, (10000, len(s))) for s in strata])
    rates = {}
    boot = {}
    metrics = {}
    for arm, batches in arms.items():
        times = np.array([[r["elapsed_ns"] for r in batch] for batch in batches])
        tokens = np.array([[len(r["token_ids"]) for r in batch] for batch in batches])
        per_prompt_ns = times.sum(axis=0)
        per_prompt_tokens = tokens.sum(axis=0)
        rates[arm] = float(1e9 * tokens.sum() / times.sum())
        boot[arm] = per_prompt_tokens[draws].sum(axis=1) / per_prompt_ns[draws].sum(
            axis=1
        )
        item = {
            "tokens_per_second": rates[arm],
            "tps_by_launch": (1e9 * tokens.sum(axis=1) / times.sum(axis=1)).tolist(),
            "tokens_by_launch": tokens.sum(axis=1).tolist(),
            "p50_p95_request_ms": np.percentile(times / 1e6, [50, 95]).tolist(),
            "exact_direct": [
                sum(r["token_ids"] == ids for r, ids in zip(batch, ref, strict=True))
                for batch in batches
            ],
            "at_cap": [
                sum(
                    len(r["token_ids"]) == c["request"]["max_new_tokens"]
                    for c, r in zip(cases, batch, strict=True)
                )
                for batch in batches
            ],
        }
        if expected is not None:
            from evolution_study import correct

            item["correct_by_launch"] = [
                sum(
                    correct(decode(r["token_ids"]), answer)
                    for r, answer in zip(batch, expected, strict=True)
                )
                for batch in batches
            ]
        if arm != "direct":
            item["counts_by_launch"] = {
                key: [sum(r["stats"][key] for r in batch) for batch in batches]
                for key in batches[0][0]["stats"]
            }
        metrics[arm] = item
    ratios = {}
    if comparisons is None:
        comparisons = (
            ("compact-pair", "direct"),
            ("compact-pair", "public"),
            ("compact-pair", "full-pair"),
            ("compact-pair", "compact-single"),
            ("full-pair", "full-single"),
        )
    for a, b in comparisons:
        values = 100 * (boot[a] / boot[b] - 1)
        ratios[a + "_vs_" + b] = {
            "pct": 100 * (rates[a] / rates[b] - 1),
            "paired_95_pct": np.percentile(values, [2.5, 97.5]).tolist(),
        }
    return {
        "prompts": len(cases),
        "direct_stream_sha256": stream_digest(ref),
        "arms": metrics,
        "comparisons": ratios,
    }


def aggregate(cases, arms, comparisons=None, *, direct_ids=None):
    # Resample within both panel and domain to preserve the measured request mix.
    strata = [dict(c, domain=(c["panel"] + "/" + c["domain"])) for c in cases]
    return panel_metrics(strata, arms, None, None, comparisons, direct_ids=direct_ids)


def scoring(tokenizer):
    from tokenizers import Tokenizer

    sources = {
        "evolution-panel": HERE / "evolution-panel.json",
        "extended": HERE / "selector-evolution-panel.json",
    }
    keys = {}
    for name, path in sources.items():
        contents = json.loads(path.read_bytes())
        if digest(tokenizer) != contents["tokenizer_sha256"]:
            raise ValueError("unexpected scoring tokenizer")
        keys[name] = {(c["domain"], c["id"]): c["expected"] for c in contents["cases"]}
    decode = Tokenizer.from_file(str(tokenizer)).decode
    return keys, decode


def summarize(directory, tokenizer):
    protocol, arms, hashes = load_runs(directory)
    rows = protocol["plan"]
    keys, decode = scoring(tokenizer)
    prior = json.loads((HERE / "compact-mtp-results.json").read_bytes())
    panels = {}
    for name in dict.fromkeys(r["panel"] for r in rows):
        idx = [i for i, r in enumerate(rows) if r["panel"] == name]
        subset = [rows[i] for i in idx]
        expected = (
            [keys[name][c["domain"], c["id"]] for c in subset] if name in keys else None
        )
        subset_arms = {
            a: [[batch[i] for i in idx] for batch in batches]
            for a, batches in arms.items()
        }
        result = panel_metrics(subset, subset_arms, expected, decode)
        if name in PANELS:
            for arm, old in (("compact-pair", "fitted"), ("full-pair", "native")):
                for k in ("rounds", "proposed", "accepted"):
                    if (
                        result["arms"][arm]["counts_by_launch"][k]
                        != prior["panels"][name][old][k]
                    ):
                        raise ValueError(
                            f"{arm} counters differ from independent compact study"
                        )
        panels[name] = result
    return {
        "device": "M2 Ultra",
        "engine": protocol["engine"],
        "target_index": INDEX,
        "full": PARENT,
        "compact": FITTED,
        "public": PUBLIC_WEIGHT,
        "order": ORDER,
        "plan_sha256": digest(directory / "protocol.json"),
        "raw_sha256": hashes,
        "panels": panels,
        "all_requests": aggregate(rows, arms),
    }


def footprint(directory, engine, target, bundle):
    """Darwin per-process peak measured separately from all timed launches."""
    protocol, arms, _ = load_runs(directory)
    validate_target(target)
    if (
        digest(engine) != protocol["engine"]
        or digest(bundle / "mtp.safetensors") != FITTED
    ):
        raise ValueError("memory measurement uses different binary or weights")
    refs = [r["token_ids"] for r in arms["direct"][0]]
    return measure_peak(
        engine, target, bundle, protocol["plan"], refs, "full-pair", "compact-pair"
    )


def measure_peak(
    engine, target, bundle, rows, refs, baseline, candidate, *, candidate_bundle=None
):
    capped = next(
        i for i, c in enumerate(rows) if len(refs[i]) == c["request"]["max_new_tokens"]
    )
    stopped = next(
        i
        for i, c in enumerate(rows)
        if c["panel"] == "extended" and len(refs[i]) < c["request"]["max_new_tokens"]
    )
    indices = [capped, stopped]
    reqs = [rows[i]["request"] for i in indices]
    env = serving_env()
    env["AX_FLASH_NEXT_MTP_VERIFIER"] = "batched"
    measurements = []
    for arm in (baseline, candidate, candidate, baseline):
        args = [engine, target, arm]
        if arm.startswith("compact"):
            args.append(
                candidate_bundle
                if candidate_bundle is not None and arm == candidate
                else bundle
            )
        started = perf_counter_ns()
        empty = subprocess.run(
            args, input="[]", text=True, capture_output=True, check=True, env=env
        )
        open_exit_ns = perf_counter_ns() - started
        if empty.stdout.strip():
            raise ValueError("empty panel returned output")
        proc = subprocess.run(
            ["/usr/bin/time", "-l", *args],
            input=json.dumps(reqs),
            env=env,
            text=True,
            capture_output=True,
            check=True,
        )
        batch = [json.loads(line) for line in proc.stdout.splitlines()]
        for row, i in zip(batch, indices, strict=True):
            validate(row, arm, rows[i]["request"]["max_new_tokens"])
            if row["token_ids"] != refs[i]:
                raise ValueError("memory measurement produced different tokens")
        peak = re.findall(
            r"^\s*(\d+)\s+peak memory footprint\s*$", proc.stderr, re.MULTILINE
        )
        if len(peak) != 1 or int(peak[0]) <= 0:
            raise ValueError("Darwin process peak is missing")
        measurements.append(
            {
                "arm": arm,
                "process_peak_bytes": int(peak[0]),
                "empty_open_exit_ns": open_exit_ns,
            }
        )
    return {
        "engine": digest(engine),
        "plan_indices": indices,
        "launches": measurements,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    runner = sub.add_parser("run")
    for flag in ("engine", "target", "bundle", "public", "output"):
        runner.add_argument("--" + flag, type=Path, required=True)
    summary = sub.add_parser("summarize")
    summary.add_argument("directory", type=Path)
    summary.add_argument("--tokenizer", type=Path, required=True)
    mem = sub.add_parser("footprint")
    mem.add_argument("directory", type=Path)
    for flag in ("engine", "target", "bundle"):
        mem.add_argument("--" + flag, type=Path, required=True)
    args = vars(p.parse_args())
    cmd = args.pop("cmd")
    if cmd == "run":
        run(**args)
    elif cmd == "summarize":
        write(args["directory"] / "summary.json", summarize(**args))
    else:
        write(args["directory"] / "footprint.json", footprint(**args))
