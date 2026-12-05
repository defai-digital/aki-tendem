"""Check copy-route cap, EOS, recovery and target-only execution on a stripped target."""

import argparse
import json
from pathlib import Path

from compact_conditional import audit_states
from compact_mtp import digest
from compact_prepacked_study import archived
from direct_features import EOS
from feature_prefix_copy import PARENT
from native_pair import invoke, validate_reference, write
from target_prefix_copy import observations, schedule


def run(engine, audit_engine, trunk, parent, target_live, workflows, output):
    if (trunk / "mtp.safetensors").exists() or digest(
        parent / "token_fit.safetensors"
    ) != PARENT:
        raise ValueError("use the target-only directory and pinned feature weights")
    output.mkdir(parents=True, exist_ok=False)
    summary = json.loads((target_live / "summary.json").read_bytes())
    sha = summary["raw_sha256"]
    case = archived(target_live / "plan.json", sha["plan.json"])[0]["request"]
    answer = archived(target_live / "0-direct.json", sha["0-direct.json"])[0][
        "token_ids"
    ]
    if not 3 <= len(answer) < case["max_new_tokens"]:
        raise ValueError("expected a naturally stopped workflow")
    requests = [dict(case, max_new_tokens=n) for n in (1, 2, 3, 4, 7)]
    requests.extend(
        {"token_ids": case["token_ids"] + answer[:n], "max_new_tokens": 4}
        for n in (len(answer) - 1, len(answer))
    )
    requests.extend(
        {"token_ids": [42] * n, "max_new_tokens": cap}
        for n in (1, 4, 65)
        for cap in (1, 2, 4)
    )
    refs = invoke(engine, trunk, ["direct"], requests, False)
    tokens = [row["token_ids"] for row in refs]
    if tokens[5:7] != [answer[-1:], []]:
        raise ValueError("expected final-slot and initial EOS")
    results = {}
    policy = json.loads((target_live / "policy.json").read_bytes())
    transfer = str(policy["transferred_mask"])
    for name, args in (
        ("singleton", ["target-copy", "0"]),
        ("copy", ["target-copy", transfer]),
        ("always", ["target-copy", "255"]),
        ("feature-copy", ["feature-prefix", parent, transfer]),
    ):
        rows = invoke(engine, trunk, args, requests, True)
        if [r["token_ids"] for r in rows] != tokens:
            raise ValueError(f"boundary mismatch for {name}")
        results[name] = []
        for req, row in zip(requests, rows, strict=True):
            ids = row["token_ids"]
            stats = row["stats"]
            cap = req["max_new_tokens"]
            counters = [stats[k] for k in ("rounds", "proposed", "accepted", "copied")]
            if len(ids) > cap:
                raise ValueError("over-budget generation")
            if args[0] == "target-copy":
                obs = observations(
                    req["token_ids"], ids + ([EOS[0]] if len(ids) < cap else [])
                )
                if schedule(obs, int(args[-1]), cap) != tuple(counters[:3]):
                    raise ValueError("boundary schedule mismatch")
            results[name].append({"ids": ids, "counters": counters})
    write(
        output / "edges.json",
        {
            "requests": requests,
            "reference": tokens,
            "routes": results,
            "engine": digest(engine),
            "no_mtp_sidecar": True,
        },
    )
    work = json.loads((workflows / "summary.json").read_bytes())
    cases = archived(workflows / "plan.json", work["raw_sha256"]["plan.json"])
    probes = [dict(c["request"], max_new_tokens=10) for c in cases]
    ref = invoke(engine, trunk, ["direct"], probes, False)
    raw = invoke(audit_engine, trunk, ["audit", "conditional12"], probes, True)
    validate_reference(
        raw,
        [{"mtp": None, "token_ids": v["token_ids"]} for v in ref],
        [10] * len(cases),
    )
    checked = audit_states(raw)
    write(output / "state-raw.json", raw)
    write(
        output / "state.json",
        {
            **checked,
            "requests": [c["id"] for c in cases],
            "engine": digest(audit_engine),
            "raw_sha256": digest(output / "state-raw.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "engine",
        "audit-engine",
        "trunk",
        "parent",
        "target-live",
        "workflows",
        "output",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    run(**vars(p.parse_args()))
