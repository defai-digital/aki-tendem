"""Freeze the 48-request Qwen4-35B Optuna development panel and its scoring keys."""

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
HUMANEVAL = "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6"
GSM8K = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"
TOKENIZER = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
CODING_IDS = (70, 18, 6, 8, 33, 111, 133, 161, 30, 150, 136, 163)
MATH_IDS = (123, 104, 1052, 1040, 670, 163, 143, 1254, 404, 1274, 563, 660)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def instruction_passes(text, expected):
    text = unicodedata.normalize("NFC", text.strip())
    if isinstance(expected, str):
        return text == expected

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON key")
        return result

    try:
        value = json.loads(text, object_pairs_hook=unique)
    except ValueError:
        return False
    return json.dumps(value, sort_keys=True) == json.dumps(expected, sort_keys=True)


def check_prior_requests(cases, plans):
    identities = {(c["domain"], c["id"]) for c in cases}
    tokens = {tuple(c["request"]["token_ids"]) for c in cases}

    def inspect(value, path):
        if isinstance(value, list):
            for item in value:
                if isinstance(item, (dict, list)):
                    inspect(item, path)
        elif isinstance(value, dict):
            if (
                "request" in value
                and (value.get("domain"), str(value.get("id"))) in identities
            ):
                raise ValueError(f"tuning problem ID already used in {path.name}")
            if (
                "max_new_tokens" in value
                and tuple(value.get("token_ids", ())) in tokens
            ):
                raise ValueError(f"tuning tokens already used in {path.name}")
            for child in value.values():
                if isinstance(child, (dict, list)):
                    inspect(child, path)

    for path in plans:
        inspect(json.loads(path.read_bytes()), path)


def prepare(tokenizer_path, humaneval, gsm8k):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    for path, sha in (
        (tokenizer_path, TOKENIZER),
        (humaneval, HUMANEVAL),
        (gsm8k, GSM8K),
    ):
        if digest(path) != sha:
            raise ValueError(f"unexpected tuning source {path.name}")
    tok = Tokenizer.from_file(str(tokenizer_path))
    instructions = HERE / "tuning-instructions.json"
    cases = []

    def add(domain, key, prompt, grader):
        wrapped = (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        ids = tok.encode(wrapped, add_special_tokens=False).ids
        if len(ids) + 256 > 1024:
            raise ValueError(f"tuning case exceeds the serving context: {domain}/{key}")
        cases.append(
            {
                "domain": domain,
                "id": str(key),
                "grader": grader,
                "request": {"token_ids": ids, "max_new_tokens": 256},
            }
        )

    for domain, path, column, indices, prefix, grader in (
        (
            "coding",
            humaneval,
            "prompt",
            CODING_IDS,
            "Complete the Python function below. Return the function as Python code only.\n\n",
            "humaneval",
        ),
        (
            "math",
            gsm8k,
            "question",
            MATH_IDS,
            "Solve this problem. Finish with the numeric answer.\n\n",
            "gsm8k",
        ),
    ):
        values = pq.read_table(path, columns=[column]).column(0)
        for i in indices:
            add(domain, i, prefix + values[i].as_py(), {"dataset": grader, "row": i})
    for domain, key, prompt, expected in json.loads(instructions.read_bytes()):
        add(domain, key, prompt, {"expected": expected})
    identities = {(c["domain"], c["id"]) for c in cases}
    tokens = {tuple(c["request"]["token_ids"]) for c in cases}
    if (
        len(identities) != 48
        or len(tokens) != 48
        or Counter(c["domain"] for c in cases)
        != dict.fromkeys(("coding", "math", "chat", "multilingual"), 12)
    ):
        raise ValueError("expected 12 distinct tuning requests per domain")
    prior = HERE.parents[3] / "mlx/benchmarks/qwen4-35b"
    if not (prior / "evolution-panel.json").is_file():
        raise ValueError("cannot check previous Qwen4 panels for overlap")
    check_prior_requests(cases, sorted(prior.glob("*.json")))
    return {
        "tokenizer_sha256": TOKENIZER,
        "humaneval_sha256": HUMANEVAL,
        "gsm8k_sha256": GSM8K,
        "instruction_source_sha256": digest(instructions),
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "humaneval", "gsm8k", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.tokenizer, args.humaneval, args.gsm8k)
    with args.output.open("x") as f:
        f.write(json.dumps(plan, ensure_ascii=False, separators=(",", ":")) + "\n")
