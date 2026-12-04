"""Score the CUDA panel's task checks against direct decoding.

HumanEval and GSM8K use the MLX study's scorer (projection_quality.py), which runs
generated Python in a pinned, network-less container. The two English chat requests
that state a count get the same literal check as the MLX confirmation panel.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from summarize import LABELS

SCORER = (
    Path(__file__).resolve().parents[3]
    / "mlx/benchmarks/qwen4-35b/projection_quality.py"
)
# Chat requests in ranked-head-confirmation.json that state how many items to supply.
CHAT_COUNTS = {"2": ("list", 3), "3": ("sentences", 2)}
CHAT_SCOPE = (
    "Literal count on the English chat requests that specify how many items or "
    "sentences to supply: numbered item starts or sentence-ending punctuation in the "
    "decoded output. Truncated text after a listed item still counts that item. Does "
    "not score fluency, factuality or usefulness."
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observed(constraint, text):
    if constraint == "list":
        return len(re.findall(r"^\s*\d+[.)]\s", text, re.MULTILINE))
    return len(re.findall(r"[.!?](?=\s|$)", text.strip()))


def chat_counts(tokenizer, lane):
    cases = {}
    for r in lane:
        if r["domain"] == "chat" and r["id"] in CHAT_COUNTS:
            constraint, requested = CHAT_COUNTS[r["id"]]
            text = tokenizer.decode(r["token_ids"], skip_special_tokens=True)
            n = observed(constraint, text)
            cases[r["id"]] = {
                "constraint": constraint,
                "requested": requested,
                "observed": n,
                "passed": n == requested,
            }
    if len(cases) != len(CHAT_COUNTS):
        raise ValueError("panel lacks the counted chat requests")
    return cases


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="panel.py output directory")
    parser.add_argument("plan", type=Path)
    parser.add_argument(
        "--target",
        type=Path,
        required=True,
        help="target directory with model.safetensors.index.json and the tokenizer",
    )
    parser.add_argument(
        "--engine",
        type=Path,
        required=True,
        help="the patched sglang/srt/models/dflash.py that served every lane",
    )
    for name in ("humaneval", "gsm8k"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--image", required=True, help="pinned Python image ID")
    args = parser.parse_args()

    d = args.directory
    plan = json.loads(args.plan.read_text())
    tokenizer_dir = args.target / "tokenizer-compat"
    if not tokenizer_dir.is_dir():
        tokenizer_dir = args.target
    if digest(tokenizer_dir / "tokenizer.json") != plan["tokenizer_sha256"]:
        raise ValueError("tokenizer differs from frozen requests")
    identities = [(r["domain"], r["id"]) for r in plan["cases"]]
    lanes = {}
    for label in LABELS:
        lane = json.loads((d / f"{label}.json").read_text())
        if [(r["domain"], r["id"]) for r in lane] != identities:
            raise ValueError(f"{label} does not match the frozen requests")
        lanes[label] = lane
        (d / f"quality-input-{label}.json").write_text(
            json.dumps(
                {
                    "plan_sha256": digest(args.plan),
                    "target_index_sha256": digest(
                        args.target / "model.safetensors.index.json"
                    ),
                    "engine_sha256": digest(args.engine),
                    "cases": lane,
                }
            )
        )

    scored = {}
    for p in ("1", "2"):
        out = subprocess.run(
            [
                sys.executable,
                str(SCORER),
                "--target",
                str(args.target),
                "--tokenizer",
                str(tokenizer_dir),
                "--humaneval",
                str(args.humaneval),
                "--gsm8k",
                str(args.gsm8k),
                "--direct",
                str(d / "quality-input-direct-1.json"),
                "--public",
                str(d / f"quality-input-stock-{p}.json"),
                "--candidate",
                str(d / f"quality-input-ranked-{p}.json"),
                "--image",
                args.image,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        (d / f"quality-{p}.json").write_text(out)
        scored[p] = json.loads(out)["cases"]
    if scored["1"]["direct"] != scored["2"]["direct"]:
        raise RuntimeError("direct scored differently in the two passes")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    quality = {
        "scope": "HumanEval: generated function executed against the dataset tests in "
        "the pinned image. GSM8K: final number of the response equals the reference. "
        + CHAT_SCOPE
        + " Multilingual requests are not scored.",
        "image": args.image,
    }
    for label, checks in (
        ("direct-1", scored["1"]["direct"]),
        ("stock-1", scored["1"]["public"]),
        ("ranked-1", scored["1"]["candidate"]),
        ("stock-2", scored["2"]["public"]),
        ("ranked-2", scored["2"]["candidate"]),
    ):
        quality[label] = {
            **checks,
            "english_chat_count_check": chat_counts(tokenizer, lanes[label]),
        }
    print(json.dumps(quality, indent=2))


if __name__ == "__main__":
    main()
