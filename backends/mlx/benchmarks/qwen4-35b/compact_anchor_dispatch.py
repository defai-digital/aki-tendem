"""Test asynchronous anchor tile submission against the released conditional verifier."""

import argparse
from pathlib import Path

from compact_conditional import audit_states
from compact_mtp import HERE, digest, requests
from compact_pair import aggregate, validate
from compact_prepacked_study import DISK, DISK_WEIGHT, archived
from multilingual_results import topic_sensitivity
from native_pair import invoke, validate_reference, write

REFERENCES = {
    "short": (
        "244c6c92ec6852546e9c1daa84f94bb8305e28571e0c559012f001cebc176598",
        "9424142922eae9a96e411a798f69a23b170577c302c21c4b3cf3456fedfb4c8b",
        "2-compact-width384-prepacked.json",
        "6e02d6606c67887852bbd4523f2e56230c0ad83db408c4b9b5aa08fe24df2e63",
    ),
    "long": (
        "00affef2fe9fb5be735c5d000bcf78bbd6e38641f569dbaae2b66cde4951fa2c",
        "463aafe856688a5b5805863eb65dc9388b9e1c95cc238d21d4d239f9dc8eaacb",
        "1-compact-width384-prepacked.json",
        "05b25e9d33d74ee9d7bae8c349d9e30e72d7ccf129ab84c621d5a5f1dfd13f56",
    ),
}


def compare_verifier_topics(cases, arms):
    comparisons = {}
    for baseline in ("control", "direct"):
        observations = []
        for i, case in enumerate(cases):
            lanes = (arms[baseline], arms["candidate"])
            observations.append(
                {
                    "id": case["id"],
                    "domain": case["domain"],
                    "tokens": [len(passes[0][i]["token_ids"]) for passes in lanes],
                    "ns_by_pass_then_lane": [
                        [passes[rep][i]["elapsed_ns"] for passes in lanes]
                        for rep in range(2)
                    ],
                }
            )
        comparisons["candidate_vs_" + baseline] = topic_sensitivity(observations)
    return comparisons


def compare_schedules(
    control,
    candidate,
    candidate_args,
    target,
    bundle,
    reference,
    panel,
    output,
    *,
    control_args=None,
):
    protocol, direct_hash, native_name, native_hash = REFERENCES[panel]
    cases = archived(reference / "protocol.json", protocol)["plan"]
    direct = archived(reference / "0-direct.json", direct_hash)
    native = archived(reference / native_name, native_hash)
    calibration = {tuple(r["token_ids"]) for r in requests("validation")}
    if any(tuple(c["request"]["token_ids"]) in calibration for c in cases):
        raise ValueError("timing panel overlaps calibration")
    arms = {"direct": [], "control": [], "candidate": []}
    order = ("direct", "control", "candidate", "candidate", "control", "direct")
    for index, arm in enumerate(order):
        is_direct = arm == "direct"
        batch = [c["request"] for c in cases]
        if index >= 3:
            batch.reverse()
        command = {
            "direct": ["direct"],
            "control": [DISK, bundle] if control_args is None else control_args,
            "candidate": candidate_args,
        }[arm]
        rows = invoke(
            candidate if arm == "candidate" else control,
            target,
            command,
            [dict(cases[0]["request"], max_new_tokens=4), *batch],
            not is_direct,
        )[1:]
        if index >= 3:
            rows.reverse()
        for case, row, ref, old in zip(cases, rows, direct, native, strict=True):
            validate(
                row, "direct" if is_direct else DISK, case["request"]["max_new_tokens"]
            )
            if row["token_ids"] != ref["token_ids"] or (
                not is_direct
                and any(
                    row["stats"][k] != old["stats"][k]
                    for k in ("rounds", "proposed", "accepted")
                )
            ):
                raise ValueError(
                    f"incorrect output or schedule at {case['id']} on {arm}"
                )
        write(output / f"{index}-{arm}.json", rows)
        arms[arm].append(rows)
        print(index, arm, flush=True)
    report = {
        "overall": aggregate(
            cases, arms, [("candidate", "control"), ("candidate", "direct")]
        ),
        "panels": {},
    }
    for group in sorted({c["panel"] for c in cases}):
        inds = [i for i, case in enumerate(cases) if case["panel"] == group]
        report["panels"][group] = aggregate(
            [cases[i] for i in inds],
            {
                arm: [[rows[i] for i in inds] for rows in passes]
                for arm, passes in arms.items()
            },
            [("candidate", "control"), ("candidate", "direct")],
        )
    if panel == "long":
        report["topic_sensitivity"] = compare_verifier_topics(cases, arms)
    return report


def run(control, candidate, audit, target, bundle, reference, panel, output):
    if digest(bundle / "mtp.safetensors") != DISK_WEIGHT:
        raise ValueError("expected released prepacked checkpoint")
    output.mkdir(parents=True, exist_ok=False)
    prompts = [dict(r, max_new_tokens=10) for r in requests("validation")]
    if panel == "short":
        exact = invoke(control, target, ["direct"], prompts, False)
        raw = invoke(audit, target, ["audit", "conditional12"], prompts, True)
        validate_reference(
            raw,
            [{"mtp": r["stats"], "token_ids": r["token_ids"]} for r in exact],
            [10] * len(prompts),
        )
        write(output / "audit.json", raw)
        write(output / "audit-summary.json", audit_states(raw))

    report = compare_schedules(
        control, candidate, [DISK, bundle], target, bundle, reference, panel, output
    )
    report["hashes"] = {
        name: digest(path)
        for name, path in (
            ("control", control),
            ("candidate", candidate),
            ("audit", audit),
            ("overlay", HERE / "compact-anchor-dispatch.patch"),
        )
    }
    write(output / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in (
        "control",
        "candidate",
        "audit",
        "target",
        "bundle",
        "reference",
        "output",
    ):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("--panel", choices=REFERENCES, required=True)
    run(**vars(parser.parse_args()))
