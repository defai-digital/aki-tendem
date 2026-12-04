"""Score every timed answer in the two frozen paired-graph panels."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

MLX = Path(__file__).resolve().parents[4] / "mlx/benchmarks/qwen4-35b"
# These literal counts are specified by the archived English prompts.
COUNTS = {
    "3135a5818b349a620fa619ba3420f726aaf7801d9b9e13846893d622cbc054d4": {
        "2": ("list", 3),
        "3": ("sentences", 2),
    },
    "acf9e788230755b2f9461269918b5f589bf18ae556955bf363bc82fd4efdf062": {
        "0": ("list", 2),
        "1": ("sentences", 2),
        "2": ("list", 3),
    },
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(args):
    from transformers import AutoTokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from score import observed

    plan_sha = digest(args.plan)
    plan = json.loads(args.plan.read_text())
    expected = {(case["domain"], case["id"]) for case in plan["cases"]}
    spec = COUNTS[plan_sha]
    tokdir = args.target / "tokenizer-compat"
    if not tokdir.is_dir():
        tokdir = args.target
    if digest(tokdir / "tokenizer.json") != plan["tokenizer_sha256"]:
        raise ValueError("tokenizer differs from panel")
    tok = AutoTokenizer.from_pretrained(tokdir, local_files_only=True)
    rows = json.loads(args.direct.read_text()) + json.loads(
        args.speculative.read_text()
    )
    arms = ("direct", "stock", "ranked", "compact")
    if len(rows) != len(expected) * 6 * len(arms) or {
        (r["arm"], r["rep"], r["domain"], r["id"]) for r in rows
    } != {(a, p, d, i) for a in arms for p in range(6) for d, i in expected}:
        raise ValueError("repeated, missing or unexpected request")
    for row in rows:
        row["sample_id"] = json.dumps(
            [row["arm"], row["rep"], row["domain"], row["id"], row["token_ids"]],
            separators=(",", ":"),
        )
        row["sample_id"] = hashlib.sha256(row["sample_id"].encode()).hexdigest()
    panel = {
        "plan_sha256": plan_sha,
        "target_index_sha256": digest(args.target / "model.safetensors.index.json"),
        "engine_sha256": digest(args.engine),
        "cases": rows,
    }
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "answers.json"
        path.write_text(json.dumps(panel))
        proc = subprocess.run(
            [
                sys.executable,
                str(MLX / "projection_quality.py"),
                "--target",
                str(args.target),
                "--tokenizer",
                str(tokdir),
                "--direct",
                str(path),
                "--humaneval",
                str(args.humaneval),
                "--gsm8k",
                str(args.gsm8k),
                "--image",
                args.image,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        checked = json.loads(proc.stdout)["cases"]["direct"]
    for domain in ("coding", "math"):
        matches = [r for r in rows if r["domain"] == domain]
        for result, row in zip(checked[domain], matches, strict=True):
            if result["id"] != row["id"] or result["sample_id"] != row["sample_id"]:
                raise ValueError("scorer order mismatch")
            row["passed"] = result["passed"]
    for row in rows:
        if row["domain"] == "chat" and row["id"] in spec:
            constraint, n = spec[row["id"]]
            row["passed"] = (
                observed(
                    constraint, tok.decode(row["token_ids"], skip_special_tokens=True)
                )
                == n
            )
    summary = {}
    for arm in arms:
        scores = {}
        for domain in ("coding", "math", "chat"):
            counts = []
            for rep in range(6):
                r = [
                    r
                    for r in rows
                    if r["arm"] == arm
                    and r["domain"] == domain
                    and r["rep"] == rep
                    and "passed" in r
                ]
                counts.append([sum(x["passed"] for x in r), len(r)])
            scores[domain] = counts
        summary[arm] = scores
    by_case = {(r["arm"], r["rep"], r["domain"], r["id"]): r for r in rows}
    agreement = {}
    for arm in arms[1:]:
        selected = [r for r in rows if r["arm"] == arm]
        agreement[arm] = sum(
            r["token_ids"]
            == by_case["direct", r["rep"], r["domain"], r["id"]]["token_ids"]
            for r in selected
        )
    return {
        "image": args.image,
        "exact_matches_to_direct": agreement,
        "answers_per_arm": len(expected) * 6,
        "plan_sha256": plan_sha,
        "passed_and_total_by_pass": summary,
        "cases": [
            {k: r[k] for k in ("arm", "rep", "id", "domain", "passed")}
            for r in rows
            if "passed" in r
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "plan",
        "target",
        "engine",
        "direct",
        "speculative",
        "humaneval",
        "gsm8k",
    ):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--image", required=True)
    print(json.dumps(score(p.parse_args()), indent=2))
