"""Evaluate batched compact-MTP prompt projections against the released schedule."""

import argparse
import json
from pathlib import Path

from calibrate import CONFIG, PARENT
from compact_context import PLAN
from compact_depth import RELEASED, schedule, validate_times
from compact_mtp import HERE, digest, requests
from compact_pair import plan, stream_digest, validate_bundle
from compact_readout import released_control, stage
from fit_ranked_head import AFFINE_CONFIG, RELEASE_ARTIFACT
from native_pair import invoke, write

CANDIDATE = "compact-q4-shared-prompt"
REPOSITORY = "09e4c0fcdf62854af4f4a8c444ac7d9395a3c28c2ac3302f0ef8f1457e8f9547"
CONTEXT_COUNTS = "d58b34a79cd81101aa8cb7da45d551e23df550679583ecae06e77eb3f17bdc8f"


def check_passes(directory, report, released_counts=None):
    for filename, expected in report["raw_sha256"].items():
        path = directory / filename
        if digest(path) != expected:
            raise ValueError("timed launch digest mismatch")
        arm = path.stem.split("-", 1)[1]
        if arm not in (RELEASED, CANDIDATE):
            continue
        batch = json.loads(path.read_bytes())
        for row in batch:
            validate_times(row["stats"])
        if (
            arm == RELEASED
            and released_counts is not None
            and schedule(batch) != released_counts
        ):
            raise ValueError("released proposal schedule changed")


def passes_length_screen(report):
    metrics = report["panels"]["context-1920"]["arms"]
    candidate, released = (metrics[k]["tps_by_launch"] for k in (CANDIDATE, RELEASED))
    if len(candidate) != 2 or len(released) != 2:
        raise ValueError("length screen requires two mirrored launches")
    return all(a > b for a, b in zip(candidate, released, strict=True))


def audit_prompt_state(binary, target, bundle, cases):
    # Include the empty draft history at one prompt token and the first cache update at two.
    edges = [dict(token_ids=[1] * n, max_new_tokens=1) for n in (1, 2)]
    prompts = edges + [case["request"] for case in cases] + requests("validation")
    audit = invoke(binary, target, [bundle], prompts, True)
    for prompt, row in zip(prompts, audit, strict=True):
        state = row["prompt_state"]
        if (
            row["draft_position"] != len(prompt["token_ids"]) - 1
            or not state["same_layout"]
            or not state["same_text_history"]
            or (row["draft_position"] > 0 and not state["arrays"])
            or row["logits"] <= 0
            or not 0 <= row["changed_logits"] <= row["logits"]
        ):
            raise ValueError("prompt cache geometry, history or logit coverage differs")
    return {
        "binary": digest(binary),
        "input_lengths": [len(p["token_ids"]) for p in prompts],
        "rows": audit,
    }


def run(engine, audit, target, bundle, context, reference, output):
    from tokenizers import Tokenizer

    validate_bundle(target, bundle)
    output.mkdir(exist_ok=True, parents=True)
    if digest(context / "plan.json") != PLAN:
        raise ValueError("context panel differs from the published study")
    rows = json.loads((context / "plan.json").read_bytes())
    old = context / "serving"
    protocol = json.loads((old / "protocol.json").read_bytes())
    if protocol["plan"] != rows:
        raise ValueError("archived context launches used a different panel")
    direct = json.loads((old / "0-direct.json").read_bytes())
    control = json.loads((old / f"3-{RELEASED}.json").read_bytes())
    ids = [r["token_ids"] for r in direct]
    decoder = Tokenizer.from_file(str(target / "tokenizer.json"))
    published = json.loads((HERE / "compact-context-results.json").read_bytes())
    if (
        stream_digest(ids) != published["direct_stream_sha256"]
        or stream_digest(schedule(control)) != CONTEXT_COUNTS
    ):
        raise ValueError(
            "reference outputs or proposal counts differ from the published study"
        )
    if any(
        decoder.decode(x).strip() != c["expected"]
        for x, c in zip(ids, rows, strict=True)
    ):
        raise ValueError("reference retrieval failed")
    write(output / "audit.json", audit_prompt_state(audit, target, bundle, rows))
    routes = ("direct", RELEASED, CANDIDATE)
    screen = stage(
        engine,
        target,
        bundle,
        output / "context",
        rows,
        routes,
        {},
        ids,
        digest(HERE / "compact-prefill-protocol.md"),
    )
    check_passes(output / "context", screen, schedule(control))
    write(output / "context/summary.json", screen)
    if passes_length_screen(screen):
        baseline = released_control(reference, "direct")
        serving = stage(
            engine,
            target,
            bundle,
            output / "serving",
            plan(),
            routes,
            {},
            [r["token_ids"] for r in baseline],
            digest(output / "context/summary.json"),
        )
        check_passes(
            output / "serving",
            serving,
            schedule(released_control(reference, "compact-q4")),
        )
        write(output / "serving/summary.json", serving)


def replicate(engine, target, bundle, public, tendem, output):
    validate_bundle(target, bundle)
    for root, cfg, weight in (
        (public, CONFIG, PARENT),
        (tendem, AFFINE_CONFIG, RELEASE_ARTIFACT["weights"]),
    ):
        if (
            digest(root / "config.json") != cfg
            or digest(root / "model.safetensors") != weight
        ):
            raise ValueError("unexpected comparator checkpoint")
    frozen = HERE / "compact-repository-panel.json"
    if digest(frozen) != REPOSITORY:
        raise ValueError("unexpected repository panel")
    rows = json.loads(frozen.read_bytes())["cases"]
    routes = ("direct", "public", "tendem", RELEASED, CANDIDATE)
    result = stage(
        engine,
        target,
        bundle,
        output,
        rows,
        routes,
        {"public": public, "tendem": tendem},
        parent=REPOSITORY,
    )
    check_passes(output, result)
    write(output / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for command, names in (
        (
            run,
            ("engine", "audit", "target", "bundle", "context", "reference", "output"),
        ),
        (replicate, ("engine", "target", "bundle", "public", "tendem", "output")),
    ):
        args = sub.add_parser(command.__name__)
        for name in names:
            args.add_argument("--" + name, type=Path, required=True)
        args.set_defaults(execute=command)
    options = vars(parser.parse_args())
    options.pop("action")
    options.pop("execute")(**options)
