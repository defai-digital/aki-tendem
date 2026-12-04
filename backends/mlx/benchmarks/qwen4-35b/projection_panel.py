"""Prepare a frozen independent three-domain panel and time untraced resident decoding."""

import argparse
import json
import os
import random
import subprocess
from pathlib import Path

from calibrate import digest

HUMANEVAL = "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6"
GSM8K = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"
CHAT = (
    "Tell a short story ending with the sentence: The lantern finally went out.",
    "Give three suggestions for welcoming a new teammate, as a numbered list.",
    "Write a two-sentence invitation to a free Saturday concert. Mention rain.",
    "Explain to a child in two sentences how a zipper closes.",
    "Draft a polite email to reschedule a dentist appointment. Include a subject line.",
    "Give exactly four short packing tips for an overnight train journey.",
    "In one paragraph, explain why a map needs a legend.",
    "Write an announcement for a lost scarf. Include the words green and library.",
    "Give two ways to make a neighborhood picnic accessible to wheelchair users.",
    "In three bullet points, explain how to organize a family recipe exchange.",
    "Write a thank-you message to a teacher. Mention the science fair.",
    "Compare borrowing and buying a bicycle in two sentences.",
)


def prepare(args):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    if digest(args.humaneval) != HUMANEVAL or digest(args.gsm8k) != GSM8K:
        raise ValueError("expected the pinned held-out parquet files")
    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    rng = random.Random(541203)

    def case(domain, key, text):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        return {
            "domain": domain,
            "id": str(key),
            "request": {"token_ids": list(ids), "max_new_tokens": 128},
        }

    domains = []
    for name, path, column, instruction in (
        (
            "coding",
            args.humaneval,
            "prompt",
            "Complete the Python function below. Return the function as Python code only.\n\n",
        ),
        (
            "math",
            args.gsm8k,
            "question",
            "Solve this problem. Finish with the numeric answer.\n\n",
        ),
    ):
        rows = pq.read_table(path, columns=[column]).column(0)
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        kept = []
        for index in indices:
            item = case(name, index, instruction + rows[index].as_py())
            if len(item["request"]["token_ids"]) <= 384:
                kept.append(item)
            if len(kept) == len(CHAT):
                break
        domains.append(kept)
    domains.append([case("chat", i, text) for i, text in enumerate(CHAT)])
    cases = [c for triple in zip(*domains, strict=True) for c in triple]
    return {
        "target_index_sha256": digest(args.target / "model.safetensors.index.json"),
        "tokenizer_sha256": digest(args.target / "tokenizer.json"),
        "cases": cases,
    }


def run(args):
    plan = json.loads(args.plan.read_text())
    index = digest(args.target / "model.safetensors.index.json")
    if (
        index != plan["target_index_sha256"]
        or digest(args.target / "tokenizer.json") != plan["tokenizer_sha256"]
    ):
        raise ValueError("wrong target or tokenizer")
    command = [args.engine, args.target]
    if args.draft:
        command.extend(["--dflash2", args.draft])
    requests = [c["request"] for c in plan["cases"]]
    # An identical warm-up for each new process precedes every timed panel.
    warmup = dict(requests[0], max_new_tokens=16)
    env = os.environ.copy()
    for key in (
        "AX_TENDEM_SELECTOR_TRACE",
        "AX_TENDEM_FEATURE_TRACE",
        "AX_TENDEM_PROJECTION_TRACE",
    ):
        env.pop(key, None)
    env["AX_TENDEM_TIMED"] = "1"
    proc = subprocess.run(
        command,
        input=json.dumps([warmup, *requests]),
        text=True,
        capture_output=True,
        check=True,
        env=env,
    )
    responses = [json.loads(line) for line in proc.stdout.splitlines()]
    if len(responses) != len(requests) + 1 or any(
        r["elapsed_ns"] <= 0 for r in responses
    ):
        raise ValueError("missing timing or response")
    return {
        "plan_sha256": digest(args.plan),
        "engine_sha256": digest(args.engine),
        "target_index_sha256": index,
        "draft_sha256": digest(args.draft / "model.safetensors")
        if args.draft
        else None,
        "cases": [
            dict(domain=c["domain"], id=c["id"], **r)
            for c, r in zip(plan["cases"], responses[1:], strict=True)
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for name, flags in (
        ("prepare", ("humaneval", "gsm8k")),
        ("run", ("engine", "plan")),
    ):
        parser = commands.add_parser(name)
        for flag in (*flags, "target", "out"):
            parser.add_argument("--" + flag, type=Path, required=True)
        if name == "run":
            parser.add_argument("--draft", type=Path)
    args = p.parse_args()
    report = prepare(args) if args.command == "prepare" else run(args)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
