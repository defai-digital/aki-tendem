"""Compare two output limits on the same frozen prompts and grade the resulting streams."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from compact_mtp import HERE, digest
from compact_pair import plan, stream_digest, validate_bundle
from compact_quality import score_cases
from compact_readout import released_control, stage
from native_pair import write


def paired_interaction(rows, arms):
    """Resample a prompt once for both limits, arms and repetitions."""
    idx = {
        cap: [i for i, r in enumerate(rows) if r["panel"] == f"cap{cap}"]
        for cap in (32, 128)
    }
    short, long = idx.values()

    def keys(indices):
        return [(rows[i]["domain"], rows[i]["id"]) for i in indices]

    if not short or keys(short) != keys(long) or len(set(keys(short))) != len(short):
        raise ValueError("unpaired output limits")
    domains = np.array([rows[i]["domain"] for i in short])
    rng = np.random.default_rng(1701)
    strata = [np.flatnonzero(domains == k) for k in sorted(set(domains))]
    draws = np.column_stack([rng.choice(s, (10000, len(s))) for s in strata])
    draws = np.vstack([np.arange(len(short)), draws])
    gains = []
    for indices in idx.values():
        times = {}
        for arm, batches in arms.items():
            per_prompt = np.array(
                [sum(b[i]["elapsed_ns"] for b in batches) for i in indices]
            )
            times[arm] = per_prompt[draws].sum(axis=1)
        # Both arms emitted identical tokens by construction; their counts cancel.
        gains.append(100 * (times["direct"] / times["compact-q4"] - 1))
    change = gains[1] - gains[0]
    return {
        "cap128_minus_cap32_pp": float(change[0]),
        "paired_95_pp": np.percentile(change[1:], [2.5, 97.5]).tolist(),
    }


def run(engine, target, bundle, reference, output, humaneval, gsm8k, image):
    from tokenizers import Tokenizer

    validate_bundle(target, bundle)
    prev = json.loads((reference / "summary.json").read_bytes())
    if prev["engine"] != digest(engine):
        raise ValueError("output limit control requires the released study binary")
    baseline = released_control(reference, "direct")
    rows, expected = [], {}
    for case, row in zip(plan(), baseline, strict=True):
        if case["panel"] != "ranked-head-holdout":
            continue
        ordering = (32, 128) if len(expected) % 2 == 0 else (128, 32)
        expected[case["domain"], case["id"]] = row["token_ids"]
        for cap in ordering:
            rows.append(
                dict(
                    case,
                    panel=f"cap{cap}",
                    request=dict(case["request"], max_new_tokens=cap),
                )
            )
    output.mkdir(exist_ok=True)
    live = output / "live"
    arms = {"direct": [], "compact-q4": []}
    summary = stage(
        engine,
        target,
        bundle,
        live,
        rows,
        tuple(arms),
        {},
        parent=digest(reference / "summary.json"),
    )
    for filename in summary["raw_sha256"]:
        _, arm = Path(filename).stem.split("-", 1)
        arms[arm].append(json.loads((live / filename).read_bytes()))
    direct = arms["direct"][0]
    for case, row in zip(rows, direct, strict=True):
        ref = expected[case["domain"], case["id"]]
        if row["token_ids"][:32] != ref:
            raise ValueError(
                "short or early-stopped stream differs from the published reference"
            )
    tok = target / "tokenizer.json"
    if (
        digest(tok)
        != json.loads((HERE / "ranked-head-holdout.json").read_bytes())[
            "tokenizer_sha256"
        ]
    ):
        raise ValueError("unexpected quality tokenizer")
    decode = Tokenizer.from_file(str(tok)).decode
    quality = {}
    with TemporaryDirectory() as tmp:
        for cap in (32, 128):
            cases = [
                {"id": c["id"], "domain": c["domain"], "token_ids": r["token_ids"]}
                for c, r in zip(rows, direct, strict=True)
                if c["panel"] == f"cap{cap}"
            ]
            quality[f"cap{cap}"] = {
                "stream_sha256": stream_digest([r["token_ids"] for r in cases]),
                "scores": score_cases(
                    Path(tmp) / "panel.json",
                    cases,
                    prev["engine"],
                    target,
                    humaneval,
                    gsm8k,
                    image,
                    decode,
                ),
            }
    summary.pop("all_requests")
    summary.update(
        interaction=paired_interaction(rows, arms),
        quality=quality,
        image=image,
        humaneval_sha256=digest(humaneval),
        gsm8k_sha256=digest(gsm8k),
    )
    write(output / "caps.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "engine",
        "target",
        "bundle",
        "reference",
        "output",
        "humaneval",
        "gsm8k",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--image", required=True)
    run(**vars(parser.parse_args()))
