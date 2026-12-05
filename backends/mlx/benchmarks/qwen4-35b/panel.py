"""Collect bounded greedy Qwen4 responses and aligned selector decisions on Apple Silicon."""

import argparse
import json
import math
import os
import subprocess
from ctypes import c_float
from pathlib import Path

from calibrate import digest

# Number of rows in the target head and the Qwen4 selector codebooks.
VOCAB_SIZE = 248320


def valid_token_id(token):
    return type(token) is int and 0 <= token < VOCAB_SIZE


def shadow_top32(row, width=16):
    top = row["top32"]
    if (
        not isinstance(top, list)
        or len(top) != 32
        or not all(valid_token_id(token) for token in top)
        or len(set(top)) != 32
        or top[:width] != row["ids"]
    ):
        raise ValueError("invalid shadow rank list")
    return top


def decisions(stderr, *, candidate_width=16):
    rows, slots = [], []
    compared = 0
    for line in stderr.splitlines():
        if line.startswith("TENDEM_SLOT "):
            row = json.loads(line.removeprefix("TENDEM_SLOT "))
            if row["slot"] == 0:
                if slots and (len(slots) != 7 or compared == 0):
                    raise ValueError("incomplete previous draft round")
                slots, compared = [], 0
            if row["slot"] != len(slots) or len(slots) >= 7:
                raise ValueError("unexpected draft slot")
            ids = row["ids"]
            if (
                not all(valid_token_id(token) for token in ids)
                or len(set(ids)) != candidate_width
                or len(ids) != candidate_width
                or any(len(row[k]) != candidate_width for k in ("unary", "edge"))
            ):
                raise ValueError("invalid candidate set")
            if not all(math.isfinite(x) for k in ("unary", "edge") for x in row[k]):
                raise ValueError("non-finite selector scores")
            slots.append(row)
        elif line.startswith("TENDEM_VERIFY "):
            if (
                len(slots) != 7
                or compared >= 7
                or (compared and rows[-1]["proposal"] != rows[-1]["gold"])
            ):
                raise ValueError("invalid verification after draft")
            _, proposal, gold = line.split()
            proposal, gold = int(proposal), int(gold)
            if not valid_token_id(gold):
                raise ValueError("invalid target token ID")
            row = slots[compared]
            scores = [c_float(a + b).value for a, b in zip(row["unary"], row["edge"])]
            if row["ids"][scores.index(max(scores))] != proposal:
                raise ValueError("selector replay disagrees with served proposal")
            rows.append(dict(row, proposal=proposal, gold=gold))
            compared += 1
    if slots and (len(slots) != 7 or compared == 0):
        raise ValueError("incomplete final draft round")
    return rows


def split_prompts(manifest, split):
    texts = manifest[split]
    if isinstance(texts, dict):
        return [text for domain in texts.values() for text in domain]
    return texts


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("engine", "target", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--draft", type=Path)
    parser.add_argument(
        "--split",
        choices=["calibration", "holdout", "coding", "chat", "selector_test"],
        required=True,
    )
    args = parser.parse_args()
    prompts = json.loads(Path(__file__).with_name("prompts.json").read_text())
    all_prompts = [text for split in prompts for text in split_prompts(prompts, split)]
    if len(set(all_prompts)) != len(all_prompts):
        raise ValueError("panels overlap")
    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    command = [args.engine, args.target]
    env = os.environ.copy()
    env.pop("AX_TENDEM_SELECTOR_TRACE", None)
    if args.draft:
        command.extend(["--dflash2", args.draft])
        env["AX_TENDEM_SELECTOR_TRACE"] = "1"
    identity = {
        "engine_sha256": digest(args.engine),
        "target_index_sha256": digest(args.target / "model.safetensors.index.json"),
        "draft_sha256": digest(args.draft / "model.safetensors")
        if args.draft
        else None,
    }
    texts = split_prompts(prompts, args.split)
    requests = []
    for prompt in texts:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        requests.append({"token_ids": list(ids), "max_new_tokens": 40})
    result = subprocess.run(
        command,
        input=json.dumps(requests),
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:])
    outputs = [json.loads(line) for line in result.stdout.splitlines()]
    traces = result.stderr.split("TENDEM_CASE ")[1:]
    runs = []
    for i, (prompt, request, run, trace) in enumerate(
        zip(texts, requests, outputs, traces, strict=True)
    ):
        case, _, stderr = trace.partition("\n")
        if int(case) != i:
            raise ValueError("engine reordered prompts")
        if args.draft:
            run["decisions"] = decisions(stderr)
            stats = run["dflash2"]
            rows = run["decisions"]
            if (
                len(rows) != stats["compared"]
                or sum(r["slot"] == 0 for r in rows) != stats["rounds"]
                or sum(r["gold"] == r["proposal"] for r in rows) != stats["accepted"]
            ):
                raise ValueError("trace differs from verifier counters")
        runs.append(dict(run, prompt=prompt, prompt_ids=request["token_ids"]))
    args.out.write_text(
        json.dumps({"split": args.split, **identity, "runs": runs}) + "\n"
    )


if __name__ == "__main__":
    main()
