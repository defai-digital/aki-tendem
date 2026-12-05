"""Collect final mixer states and verified token embeddings on direct MXFP4 trajectories."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from compact_mtp import INDEX, digest, requests, serving_env
from compact_mtp_bench import PANELS, cases

WIDTH = 2048
EOS = (248044, 248046)
SPLITS = ("train", "validation", *PANELS)
ROW = np.dtype(
    [
        ("step", "<u4"),
        ("token", "<u4"),
        ("hidden", "<f4", WIDTH),
        ("embedding", "<f4", WIDTH),
    ]
)


def prompts(split):
    if split in ("train", "validation"):
        return requests(split)
    return [c["request"] for c in cases() if c["panel"] == split]


def groups(rows, outputs, plan):
    if not len(rows) or len(outputs) != len(plan):
        raise ValueError("empty capture or missing requests")
    starts = np.flatnonzero(rows["step"] == 0)
    if len(starts) != len(plan) or starts[0] != 0:
        raise ValueError("inconsistent request boundaries")
    result = np.split(rows, starts[1:])
    for group, ids, req in zip(result, outputs, plan, strict=True):
        cap = req["max_new_tokens"]
        emitted = group["token"].tolist()
        if (
            not np.array_equal(group["step"], np.arange(len(group)))
            or len(group) > cap
            or any(i in EOS or i > 248076 for i in ids)
            or (len(ids) < cap and emitted[-1] not in EOS)
            or (emitted[:-1] if emitted[-1] in EOS else emitted) != ids
        ):
            raise ValueError(
                "capture disagrees with canonical direct output or token cap"
            )
    return result


def read(root, split, plan=None):
    path = root / f"{split}.bin"
    meta = json.loads((root / f"{split}.json").read_bytes())
    if plan is None:
        plan = prompts(split)
    if (
        meta["target_index"] != INDEX
        or meta["requests"] != plan
        or meta["sha256"] != digest(path)
    ):
        raise ValueError("capture provenance mismatch")
    rows = np.memmap(path, mode="r", dtype=ROW)
    if (
        not np.isfinite(rows["hidden"]).all()
        or not np.isfinite(rows["embedding"]).all()
    ):
        raise ValueError("non-finite target features")
    return groups(rows, meta["output_ids"], plan)


def capture(engine, target, output, plans=None):
    if digest(target / "model.safetensors.index.json") != INDEX:
        raise ValueError("expected the pinned Qwen4 MXFP4 target")
    if output.exists():
        raise FileExistsError(output)
    engine_sha = digest(engine)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "features"
        root.mkdir()
        if plans is None:
            plans = {s: prompts(s) for s in SPLITS}
        for split, plan in plans.items():
            path = root / f"{split}.bin"
            path.touch()
            proc = subprocess.run(
                [engine, target, "direct"],
                input=json.dumps(plan),
                capture_output=True,
                text=True,
                check=False,
                env=dict(serving_env(), AX_TENDEM_DIRECT_FEATURES=str(path.resolve())),
            )
            if proc.returncode:
                raise RuntimeError(proc.stderr[-1600:])
            rows = [json.loads(line) for line in proc.stdout.splitlines()]
            if any(r["mtp"] is not None for r in rows):
                raise ValueError("expected direct target")
            meta = {
                "target_index": INDEX,
                "engine": engine_sha,
                "requests": plan,
                "output_ids": [r["token_ids"] for r in rows],
                "sha256": digest(path),
            }
            (root / f"{split}.json").write_text(json.dumps(meta) + "\n")
            data = read(root, split, plan)
            print(split, len(data), sum(map(len, data)), flush=True)
        root.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("engine", "target", "output"):
        p.add_argument("--" + arg, required=True, type=Path)
    args = p.parse_args()
    capture(args.engine, args.target, args.output)
