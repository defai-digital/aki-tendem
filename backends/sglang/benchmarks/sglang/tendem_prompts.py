#!/usr/bin/env python3
"""Token-id prompt sets for Tendem proposal traces: a fitting set disjoint from the study's holdout.

The holdout is the 200-prompt mix of results/rtx_pro_6000_tree_width (the first 60 HumanEval and 60
GSM8K test problems and 80 chat prompts, `benchmarks/baselines/prompts.py`). The fitting set takes
HumanEval problems after the first 60, GSM8K train problems and UltraChat train first turns, and
drops any prompt whose text is in the holdout. Prompts are rendered with the target's chat template
without thinking, as the study's were.

    python benchmarks/sglang/tendem_prompts.py --target M/27b-nvfp4 --holdout ids200.json \\
        --out fit-ids.json --code 104 --math 300 --chat 400

A second holdout, for a number that no drafter was chosen on, takes the splits nothing was fitted,
trained or scored on: MBPP train problems (the quality score uses the sanitized test split; every
HumanEval problem is in the first holdout, the scorers' fitting set or the quality score), GSM8K test
problems after the 500 the quality score uses and UltraChat test first turns.

    python benchmarks/sglang/tendem_prompts.py --target M/27b-nvfp4 --holdout ids200.json \\
        --out release-ids200.json --code 60 --math 60 --chat 80 \\
        --code-set mbpp --math-split test --math-skip 500 --chat-split test_sft

Writes a JSON array of token-id lists and, next to it, `<out>.meta.json` with the family of each
prompt, the splits and the SHA-256 of both sets.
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
    parser.add_argument("--code-set", choices=("humaneval", "mbpp"), default="humaneval")
    parser.add_argument("--code-split", default="train", help="MBPP split of the full configuration, with --code-set mbpp")
    parser.add_argument("--math-split", default="train", help="GSM8K split")
    parser.add_argument("--math-skip", type=int, default=0, help="GSM8K problems to pass over first")
    parser.add_argument("--chat-split", default="train_sft", help="UltraChat split")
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

    if args.code_set == "humaneval":
        humaneval = load_dataset("openai/openai_humaneval", split="test")
        take("code", (CODE + humaneval[i]["prompt"] for i in range(args.holdout_code, len(humaneval))), args.code)
    else:
        mbpp = load_dataset("google-research-datasets/mbpp", "full", split=args.code_split)
        take("code", (CODE + f"{row['text']}\nIt must pass this test:\n{row['test_list'][0]}" for row in mbpp), args.code)
    gsm8k = load_dataset("openai/gsm8k", "main", split=args.math_split)
    take("math", (MATH + gsm8k[i]["question"] for i in range(args.math_skip, len(gsm8k))), args.math)
    ultrachat = load_dataset("HuggingFaceH4/ultrachat_200k", split=args.chat_split)
    take("chat", (p for p in (row["prompt"].strip() for row in ultrachat) if 20 <= len(p) <= 600), args.chat)

    args.out.write_text(json.dumps(prompts) + "\n")
    meta = {"families": families, "counts": {f: families.count(f) for f in ("code", "math", "chat")},
            "sha256": digest(prompts), "holdout_sha256": digest(json.loads(args.holdout.read_text())),
            "splits": {"code": (f"openai_humaneval test from {args.holdout_code}" if args.code_set == "humaneval"
                                else f"mbpp full {args.code_split}"),
                       "math": f"gsm8k {args.math_split} from {args.math_skip}",
                       "chat": f"ultrachat_200k {args.chat_split}"},
            "thinking": False}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("counts", "sha256", "holdout_sha256")}))


if __name__ == "__main__":
    main()
