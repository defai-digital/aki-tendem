"""Benchmark the target's native MTP at three chain lengths on the pinned Qwen4 panel."""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from bounded.crossover import measure
from stable.compact_mtp_bundle import expected_files, validate_bundle
from stable.compare_drafters import check_draft_load, check_quantized_artifacts
from stable.evolution_panel import PLAN

NATIVE_MODEL = "Qwen4ExpForCausalLMMTP"
TARGET_MODEL = "Qwen4ExpForConditionalGeneration"
COMPACT_ARMS = {"compact1": "compact-mtp", "compact384": "compact-mtp-384"}


def check_models(log, route, compact=None):
    lines = [
        line.split("type=", 1)[1].split(",", 1)[0]
        for line in log.splitlines()
        if "Load weight end." in line and "type=" in line
    ]
    if compact is not None:
        # The engine uses this exact local path and supplies embeddings and LM head from the target.
        if (
            route != "mtp"
            or f"'speculative_draft_model_path': {str(compact)!r}," not in log
        ):
            raise ValueError("compact NEXTN checkpoint not selected by the server")
        if "not found in params_dict, skip loading" in log:
            raise ValueError("compact NEXTN loader skipped a checkpoint tensor")
    expected = [TARGET_MODEL]
    if route == "mtp":
        expected.append(NATIVE_MODEL)
    if route in ("stock", "ranked"):
        expected.append("DFlash2DraftModel")
    if sorted(lines) != sorted(expected):
        raise ValueError(f"unexpected loaded models for {route}: {lines}")


def measure_route(
    base, cases, control, log, *, rep, route, compact=None, compact_label="compact-mtp"
):
    check_models(log.read_text(), route, compact)
    if route in ("stock", "ranked"):
        check_draft_load(log, lane=route, quantized=route == "ranked")
    rows = measure(base, cases, control, log, rep)
    for row in rows:
        if (row["meta"].get("spec_verify_ct", 0) > 0) != (route != "direct"):
            raise ValueError("verification counter disagrees with the selected route")
        row["arm"] = compact_label if compact is not None else route
        row["rep"] = rep
    return rows


def summarize_compact(output, cases, order):
    """Compare each arm to same-pass direct and to its own other launch."""
    modes = ("natural", "fixed64")
    case_keys = [(c["panel"], c["domain"], c["id"]) for c in cases]
    expected = {(key, mode) for key in case_keys for mode in modes}
    if len(expected) != 2 * len(cases):
        raise ValueError("duplicate reference case")
    batches = {}
    hashes = {}
    for name in order:
        route = "mtp" if name == "mtp1" or name in COMPACT_ARMS else name
        batches[name] = []
        for rep in range(2):
            path = output / f"{route}-{rep}-{name}.json"
            hashes[path.name] = panel.digest(path)
            keyed = {}
            for row in json.loads(path.read_bytes()):
                key = (row["panel"], row["domain"], row["id"]), row["mode"]
                arm = COMPACT_ARMS.get(name, route)
                rounds = row["meta"].get("spec_verify_ct", 0)
                if (
                    key not in expected
                    or key in keyed
                    or row["arm"] != arm
                    or row["rep"] != rep
                    or type(row["ns"]) is not int
                    or row["ns"] <= 0
                    or type(rounds) is not int
                    or rounds < 0
                    or (rounds > 0) != (route != "direct")
                    or len(row["token_ids"]) != row["meta"]["completion_tokens"]
                    or (row["mode"] == "fixed64" and len(row["token_ids"]) != 64)
                ):
                    raise ValueError(f"invalid compact trial row in {path.name}")
                keyed[key] = row
            if set(keyed) != expected:
                raise ValueError(f"incomplete compact trial in {path.name}")
            batches[name].append(keyed)
    summary = {}
    for mode in modes:
        keys = [(k, mode) for k in case_keys]
        summary[mode] = {}
        for name, launches in batches.items():
            times = [sum(batch[k]["ns"] for k in keys) for batch in launches]
            tokens = [
                sum(len(batch[k]["token_ids"]) for k in keys) for batch in launches
            ]
            exact = [
                sum(
                    batch[k]["token_ids"] == batches["direct"][rep][k]["token_ids"]
                    for k in keys
                )
                for rep, batch in enumerate(launches)
            ]
            summary[mode][name] = {
                "requests": len(keys),
                "tokens_by_launch": tokens,
                "tokens_per_second": sum(tokens) * 1e9 / sum(times),
                "tps_by_launch": [
                    n * 1e9 / t for n, t in zip(tokens, times, strict=True)
                ],
                "verify_rounds_by_launch": [
                    sum(batch[k]["meta"].get("spec_verify_ct", 0) for k in keys)
                    for batch in launches
                ],
                "exact_same_pass_direct": exact,
                "self_repeated": sum(
                    launches[0][k]["token_ids"] == launches[1][k]["token_ids"]
                    for k in keys
                ),
            }
    return {"raw_sha256": hashes, "modes": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "plan", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("parent", "quantized", "basis"):
        parser.add_argument(
            "--" + key, type=Path, help="include the DFlash2 comparison arms"
        )
    parser.add_argument("--port", type=int, default=31465)
    parser.add_argument(
        "--compact-draft",
        type=Path,
        help="compare a prepared 256-channel compact checkpoint with full MTP at one proposal",
    )
    parser.add_argument(
        "--wide-compact-draft",
        type=Path,
        help="include the pinned 384-channel fitted BF16 draft at one proposal",
    )
    args = parser.parse_args()
    compacts = {}
    for name, width, path in (
        ("compact1", 256, args.compact_draft),
        ("compact384", 384, args.wide_compact_draft),
    ):
        if path is not None:
            path = path.resolve()
            validate_bundle(path, width)
            compacts[name] = (width, path)
    controls = (args.parent, args.quantized, args.basis)
    if any(controls) and not all(controls):
        parser.error("the comparison arms require parent, quantized and basis together")
    if all(controls):
        panel.validate_artifacts(args, published_target=bool(compacts))
        check_quantized_artifacts(args.quantized)
    else:
        panel.validate_target(args.target, published_target=bool(compacts))
    plan = json.loads(args.plan.read_bytes())
    if (
        panel.digest(args.plan) != PLAN
        or panel.digest(args.target / "tokenizer-compat/tokenizer.json")
        != plan["tokenizer_sha256"]
    ):
        raise ValueError("unexpected plan or tokenizer")
    args.output.mkdir()
    args.paired_shortlist = None
    cases = [dict(case, panel=args.plan.stem) for case in plan["cases"]]
    parent = args.parent
    order = ["direct", "mtp1", "mtp2", "mtp4"]
    if all(controls):
        order = ["direct", "stock", "mtp1", "mtp2", "mtp4", "ranked"]
    if compacts:
        order = ["direct", "mtp1", *compacts]
        if all(controls):
            order = ["direct", "stock", "mtp1", *compacts, "ranked"]
        for name, (width, path) in compacts.items():
            filename = (
                "compact-checkpoint.json"
                if name == "compact1"
                else "compact384-checkpoint.json"
            )
            (args.output / filename).write_text(
                json.dumps(
                    {
                        "path": str(path),
                        "channels": width,
                        "sha256": expected_files(width),
                        "target_manifest_sha256": panel.digest(
                            args.target / "axquant_cuda_manifest.json"
                        ),
                    },
                    indent=2,
                )
                + "\n"
            )
    for key in (
        "TENDEM_DRAFT_CALIB",
        "AX_TENDEM_BOUNDED_QSA",
        "TENDEM_DRAFT_QUANT",
        "TENDEM_DRAFT_CHECK_QWEN35",
        "AX_TENDEM_GRAPH_THIRD_HEAD",
    ):
        os.environ.pop(key, None)
    os.environ.update(
        AX_TENDEM_STABLE_HC="1",
        AX_TENDEM_STABLE_NVFP4_ROUTES="1",
        AX_TENDEM_ORDERED_NVFP4_REDUCE="1",
    )
    for rep in range(2):
        for name in reversed(order) if rep else order:
            compact = compacts[name][1] if name in compacts else None
            route = "mtp" if name.startswith("mtp") or compact is not None else name
            if route == "mtp":
                args.mtp_steps = 1 if compact is not None else int(name[3:])
            args.parent = args.quantized if route == "ranked" else parent
            for flag in ("TENDEM_DRAFT_QUANT", "TENDEM_DRAFT_CHECK_QWEN35"):
                if route == "ranked":
                    os.environ[flag] = "1"
                else:
                    os.environ.pop(flag, None)
            panel.run(
                args,
                f"{route}-{rep}-{name}",
                cases,
                measurement=partial(
                    measure_route,
                    rep=rep,
                    route=route,
                    compact=compact,
                    compact_label=COMPACT_ARMS.get(name),
                ),
                fp8_nomination=route == "ranked",
                mtp_checkpoint=compact,
            )
    if compacts:
        (args.output / "compact-summary.json").write_text(
            json.dumps(summarize_compact(args.output, cases, order), indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
