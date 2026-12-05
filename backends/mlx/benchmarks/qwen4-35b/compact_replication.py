"""Compare the released compact MTP on the historical, separate projection panel."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from calibrate import CONFIG, PARENT
from compact_mtp import INDEX, digest, requests
from compact_pair import checked, plan, stream_digest, validate_bundle
from compact_quality import score_tasks
from compact_readout import stage
from fit_ranked_head import AFFINE_CONFIG, RELEASE_ARTIFACT
from native_pair import write

PANEL = "5e8f589c87310947972819f50c6fed1540250e0a523469a456a89bdaecff5af0"
DIRECT_IDS = "b325d194fca85f1ac1ab3b144e85c0ecc60790574766e77d023292af607b0abd"
ROUTES = ("direct", "public", "tendem", "compact-q4-conditional")


def run(engine, target, bundle, public, tendem, panel, output, humaneval, gsm8k, image):
    validate_bundle(target, bundle)
    for path, config, weights in (
        (public, CONFIG, PARENT),
        (tendem, AFFINE_CONFIG, RELEASE_ARTIFACT["weights"]),
    ):
        if (
            digest(path / "config.json") != config
            or digest(path / "model.safetensors") != weights
        ):
            raise ValueError("unexpected comparator checkpoint")
    contents = json.loads(panel.read_bytes())
    if (
        digest(panel),
        contents["target_index_sha256"],
        contents["tokenizer_sha256"],
    ) != (PANEL, INDEX, digest(target / "tokenizer.json")):
        raise ValueError("unexpected projection panel or tokenizer")
    used = {tuple(c["request"]["token_ids"]) for c in plan()}
    used.update(
        tuple(r["token_ids"])
        for split in ("train", "validation")
        for r in requests(split)
    )
    rows = [dict(c, panel="projection-36") for c in contents["cases"]]
    if any(tuple(c["request"]["token_ids"]) in used for c in rows):
        raise ValueError(
            "projection prompts overlap compact training, selection or evaluation"
        )
    timing = stage(
        engine,
        target,
        bundle,
        output,
        rows,
        ROUTES,
        {"public": public, "tendem": tendem},
        parent=PANEL,
    )
    if timing["all_requests"]["direct_stream_sha256"] != DIRECT_IDS:
        raise ValueError("direct differs from the independent historical reference")
    scores, streams = {}, {}
    with TemporaryDirectory() as tmp:
        for filename, raw_hash in timing["raw_sha256"].items():
            path = output / filename
            if digest(path) != raw_hash:
                raise ValueError("changed timed outputs")
            arm = path.stem.split("-", 1)[1]
            batch = json.loads(path.read_bytes())
            checked(batch, arm, rows)
            cases = [
                {"domain": c["domain"], "id": c["id"], "token_ids": r["token_ids"]}
                for c, r in zip(rows, batch, strict=True)
            ]
            key = stream_digest([c["token_ids"] for c in cases])
            if key not in scores:
                scores[key] = score_tasks(
                    Path(tmp) / "tasks.json",
                    cases,
                    PANEL,
                    timing["engine"],
                    target,
                    humaneval,
                    gsm8k,
                    image,
                )
            streams[filename] = key
    quality = {
        "image": image,
        "humaneval_sha256": digest(humaneval),
        "gsm8k_sha256": digest(gsm8k),
        "scores_by_stream": scores,
        "stream_by_launch": streams,
    }
    write(output / "replication.json", {"timing": timing, "quality": quality})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "engine",
        "target",
        "bundle",
        "public",
        "tendem",
        "panel",
        "output",
        "humaneval",
        "gsm8k",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--image", required=True)
    run(**vars(parser.parse_args()))
