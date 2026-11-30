#!/usr/bin/env python3
"""Token-id prompt sets for Tendem proposal traces: a fitting set disjoint from the study's holdout.

The holdout is the 200-prompt mix of results/rtx_pro_6000_tree_width (the first 60 HumanEval and 60
GSM8K test problems and 80 chat prompts, `benchmarks/baselines/prompts.py`). The fitting set takes
HumanEval problems after the first 60, GSM8K train problems and UltraChat train first turns, and
drops any prompt whose text is in the holdout. Prompts are rendered with the target's chat template
without thinking, as the study's were.

    python benchmarks/sglang/tendem_prompts.py --target M/27b-nvfp4 --holdout ids200.json \\
        --out fit-ids.json --code 104 --math 300 --chat 400

Writes a JSON array of token-id lists and, next to it, `<out>.meta.json` with the family of each
prompt and the SHA-256 of both sets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CODE = "Complete the following Python function. Reply with the full function in a ```python code block.\n\n"
MATH = "Solve the problem step by step, then give the final answer on the last line as '#### <number>'.\n\n"


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True, help="token-id prompts that must not be reused")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--code", type=int, default=104)
    parser.add_argument("--math", type=int, default=300)
    parser.add_argument("--chat", type=int, default=400)
    parser.add_argument("--holdout-code", type=int, default=60, help="HumanEval problems the holdout took")
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)

    def encode(prompt):
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        return tokenizer(text, add_special_tokens=False).input_ids

    held = {tuple(ids) for ids in json.loads(args.holdout.read_text())}
    families, prompts = [], []

    def take(family, texts, count):
        kept = 0
        for text in texts:
            if kept == count:
                break
            ids = encode(text)
            if tuple(ids) in held:
                continue
            held.add(tuple(ids))
            prompts.append(ids)
            families.append(family)
            kept += 1
        if kept < count:
            raise SystemExit(f"{family}: only {kept} of {count} prompts available")

    humaneval = load_dataset("openai/openai_humaneval", split="test")
    take("code", (CODE + humaneval[i]["prompt"] for i in range(args.holdout_code, len(humaneval))), args.code)
    gsm8k = load_dataset("openai/gsm8k", "main", split="train")
    take("math", (MATH + row["question"] for row in gsm8k), args.math)
    ultrachat = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    take("chat", (p for p in (row["prompt"].strip() for row in ultrachat) if 20 <= len(p) <= 600), args.chat)

    args.out.write_text(json.dumps(prompts) + "\n")
    meta = {"families": families, "counts": {f: families.count(f) for f in ("code", "math", "chat")},
            "sha256": digest(prompts), "holdout_sha256": digest(json.loads(args.holdout.read_text())),
            "thinking": False}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("counts", "sha256", "holdout_sha256")}))


if __name__ == "__main__":
    main()
