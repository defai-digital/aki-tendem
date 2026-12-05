"""Time the locked feature student against its parent and direct singleton decoding."""

import argparse
import json
from pathlib import Path

import numpy as np
from compact_mtp import HERE, digest
from compact_mtp_bench import PANELS, cases, validate_row
from direct_features import read
from feature_basis import extra_plans, validation_winner
from native_pair import invoke

ORDER = ("direct", "parent", "selected", "selected", "parent", "direct")


def verify(row, arm, expected_ids, offline):
    validate_row(row, arm)
    if row["token_ids"] != expected_ids:
        raise ValueError("live output differs from the direct capture")
    if (
        arm != "direct"
        and [row["mtp"][k] for k in ("rounds", "proposed", "accepted")] != offline[2:]
    ):
        raise ValueError("live proposal counts differ from offline replay")


def timing(times, tokens, domains):
    rng = np.random.default_rng(1701)
    labels = np.array(domains)
    strata = [np.flatnonzero(labels == d) for d in sorted(set(domains))]
    samples = np.column_stack([rng.choice(s, (10000, len(s))) for s in strata])
    totals = {arm: np.sum(ns, axis=0) for arm, ns in times.items()}
    rates = {arm: 2e9 * sum(tokens) / sum(ns) for arm, ns in totals.items()}
    ratios = {}
    for ref in (arm for arm in times if arm != "selected"):
        # Every arm emitted exactly the same tokens on every request.
        intervals = 100 * (
            totals[ref][samples].sum(1) / totals["selected"][samples].sum(1) - 1
        )
        ratios[ref] = {
            "pct": 100 * (rates["selected"] / rates[ref] - 1),
            "paired_95_pct": np.percentile(intervals, [2.5, 97.5]).tolist(),
        }
    return {"tokens_per_second": rates, "selected_vs": ratios, "request_ns": times}


def run(engine, target, models, rows, extra, output, fresh=None):
    report = json.loads((models / "results.json").read_bytes())
    if fresh is None:
        selected = report["selected_on_validation"]
        if selected != validation_winner(report["arms"]):
            raise ValueError("selected checkpoint differs from validation decision")
        arms = {"parent": "original-frozen", "selected": selected}
        order = ORDER
    elif report.get("parent") == "released" and "stream_capture" in report:
        challengers = {k: v for k, v in report["arms"].items() if k != "released"}
        selected = validation_winner(challengers)
        if selected != report["selected_on_validation"]:
            raise ValueError("stream input differs from locked validation decision")
        arms = {"parent": "released", "selected": selected}
        order = ORDER
    else:
        if (report["parent"], report["candidate"]) != ("hard", "soft"):
            raise ValueError("unexpected fixed distillation comparison")
        arms = {"parent": "hard", "selected": "soft", "sampled": "sampled"}
        order = (
            "direct",
            "sampled",
            "parent",
            "selected",
            "selected",
            "parent",
            "sampled",
            "direct",
        )
    fixed = extra_plans()["confirmation"]
    metadata = json.loads((HERE / "selector-ablation-panel.json").read_bytes())[
        "confirmation"
    ]
    panels = {
        "confirmation": [
            {"request": r, "domain": c["domain"]}
            for r, c in zip(fixed, metadata, strict=True)
        ]
    }
    for name in PANELS:
        panels[name] = [c for c in cases() if c["panel"] == name]
    if fresh is not None:
        from feature_distill import multilingual

        panels["multilingual"] = [
            {"request": r, "domain": "multilingual"} for r in multilingual()
        ]
    plan, labels, refs = [], [], []
    for name, panel in panels.items():
        root = {"confirmation": extra, "multilingual": fresh}.get(name, rows)
        meta = json.loads((root / (name + ".json")).read_bytes())
        ids = meta["output_ids"]
        panel_requests = [c["request"] for c in panel]
        if meta["sha256"] != report["captures"][name]:
            raise ValueError("reference recording differs from training receipt")
        read(root, name, panel_requests)
        plan.extend(panel_requests)
        refs.extend(ids)
        labels.extend((name, i) for i in range(len(panel)))
    for name in arms.values():
        if (
            digest(models / name / "token_fit.safetensors")
            != report["arms"][name]["bundle"]["weights"]["token_fit"]
        ):
            raise ValueError("wrong measured checkpoint")
    output.mkdir()
    times = {s: {arm: [] for arm in order} for s in panels}
    for i, arm in enumerate(order):
        params = (
            ["direct"] if arm == "direct" else ["feature-token", models / arms[arm]]
        )
        rev = i >= len(order) // 2
        measurements = invoke(
            engine,
            target,
            params,
            [dict(plan[0], max_new_tokens=4), *(plan[::-1] if rev else plan)],
            False,
        )[1:]
        if rev:
            measurements.reverse()
        for (s, j), row, reference in zip(labels, measurements, refs, strict=True):
            offline = (
                None
                if arm == "direct"
                else report["arms"][arms[arm]][s]["per_request"][j]
            )
            verify(row, arm, reference, offline)
        for s in panels:
            times[s][arm].append(
                [
                    r["elapsed_ns"]
                    for r, (name, _) in zip(measurements, labels, strict=True)
                    if s == name
                ]
            )
        (output / f"{i}-{arm}.json").write_text(json.dumps(measurements) + "\n")
        print(i, arm, flush=True)
    result = {
        "order": order,
        "engine": digest(engine),
        "fits_sha256": digest(models / "results.json"),
        "arms": arms,
        "raw_sha256": {p.name: digest(p) for p in sorted(output.glob("*.json"))},
        "panels": {},
    }
    for s, panel in panels.items():
        tokens = [
            len(ids) for ids, (name, _) in zip(refs, labels, strict=True) if name == s
        ]
        result["panels"][s] = {
            "matching_requests_per_arm_per_pass": len(panel),
            "output_tokens": tokens,
            **timing(times[s], tokens, [c["domain"] for c in panel]),
        }
    (output / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("engine", "target", "models", "rows", "extra", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument(
        "--fresh",
        type=Path,
        help="include the additional multilingual capture for the fixed study design",
    )
    run(**vars(parser.parse_args()))
