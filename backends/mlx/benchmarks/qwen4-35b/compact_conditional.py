"""Audit and benchmark the conditional final proposal tile against its eager control."""

import argparse
import json
from pathlib import Path

from compact_mtp import digest, requests
from compact_pair import plan, validate_bundle
from compact_readout import released_control, stage
from native_pair import invoke, summarize_probes, validate_reference, write


def audit_states(raw):
    metrics = summarize_probes(raw, tiles=True)
    for label in ("row0", "row1", "resumed", "rejected_resume"):
        if (
            metrics[label]["max_abs_logits"] != 0
            or metrics[label]["matching_ids"] != metrics[label]["rows"]
        ):
            raise ValueError(f"conditional verifier logits differ at {label}")
    for label in ("accepted_state", "rollback_state"):
        states = [row[label] for batch in raw for row in batch]
        if any(
            not s["same_layout"]
            or not s["same_text_history"]
            or s["unequal_arrays"] != 0
            or s["arrays"] <= 0
            for s in states
        ):
            raise ValueError(f"conditional verifier state differs at {label}")
        metrics[label + "_arrays"] = sum(s["arrays"] for s in states)
    # Microtimings in the diagnostic include decision checks and forced success.
    return {
        k: v
        for k, v in metrics.items()
        if k not in ("pair_over_serial", "two_singleton_ms", "two_row_ms")
    }


def run(engine, audit, canonical, target, bundle, reference, output):
    validate_bundle(target, bundle)
    output.mkdir(exist_ok=True)
    probes = [dict(r, max_new_tokens=10) for r in requests("validation")]
    direct = invoke(canonical, target, ["direct"], probes, False)
    raw = invoke(audit, target, ["audit", "conditional12"], probes, True)
    validate_reference(raw, direct, [10] * len(probes))
    verified = audit_states(raw)
    write(output / "audit.json", raw)
    verified.update(
        binary=digest(audit),
        canonical=digest(canonical),
        raw_sha256=digest(output / "audit.json"),
    )
    write(output / "audit-summary.json", verified)
    rows = plan()
    baseline = released_control(reference, "compact-q4")
    ids = [r["token_ids"] for r in released_control(reference, "direct")]
    routes = ("direct", "compact-q4", "compact-q4-conditional")
    result = stage(
        engine, target, bundle, output / "serving", rows, routes, {}, ids, digest(audit)
    )
    for name in result["raw_sha256"]:
        if name.endswith("-direct.json"):
            continue
        batch = json.loads((output / "serving" / name).read_bytes())
        for r, b in zip(batch, baseline, strict=True):
            s = r["stats"]
            if any(s[k] != b["stats"][k] for k in ("rounds", "proposed", "accepted")):
                raise ValueError("proposal schedule differs from the released control")
            parts = [s[k] for k in ("accepted_verify_us", "rejected_verify_us")]
            if (
                any(type(x) is not int or x < 0 for x in parts)
                or sum(parts) > s["verify_us"]
            ):
                raise ValueError("invalid verification phase attribution")
    write(output / "summary.json", {"audit": verified, "serving": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "engine",
        "audit",
        "canonical",
        "target",
        "bundle",
        "reference",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
