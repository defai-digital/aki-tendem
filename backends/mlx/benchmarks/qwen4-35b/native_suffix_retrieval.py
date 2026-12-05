"""Compare initial draft histories when every request retrieves six nonadjacent records."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from compact_mtp import digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_workflow import grade
from native_pair import write
from native_suffix64 import Q4, SUFFIX
from native_task_crossover import measure_tasks
from original512_prepacked import measure
from transformers import AutoTokenizer

PLAN = "3d66c612ab5996d832cb77431e5959746520c97da81f24b41b957c96e3f9e742"


def make_cases(tokenizer):
    cases = []
    for n in (12, 32, 56):
        for kind in ("code", "tools", "zh"):
            rng = random.Random(f"tendem-six-records/{kind}/{n}")
            codes = [f"R-{v:04d}" for v in rng.sample(range(1000, 10000), n)]
            order = rng.sample(range(n), 6)
            if kind == "code":
                records = [
                    f"case_{i:02d} completed; trace={key}; assertions=4"
                    for i, key in enumerate(codes)
                ]
                names = ", ".join(f"case_{i:02d}" for i in order)
                question = f"Return the trace identifiers for {names}, in that order, as a JSON array of six strings."
            elif kind == "tools":
                records = [
                    json.dumps(
                        {"request": i, "result": key, "status": "ok"},
                        separators=(",", ":"),
                    )
                    for i, key in enumerate(codes)
                ]
                question = f"Read the tool log. For request numbers {', '.join(map(str, order))}, return the six result strings in that exact order as a JSON array."
            else:
                records = [
                    f"貨架 {i:02d} ｜批號 {key} ｜已核對" for i, key in enumerate(codes)
                ]
                question = f"請依序查出貨架 {'、'.join(f'{i:02d}' for i in order)} 的批號。只輸出有六個字串的 JSON 陣列。"
            prompt = "\n".join(records) + "\n\n" + question + "\nReturn only JSON."
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False,
            )
            if len(ids) <= 65 or len(ids) + 96 > 2048:
                raise ValueError("input outside the planned range")
            cases.append(
                {
                    "panel": "six-records",
                    "domain": kind,
                    "id": f"{kind}-{n}",
                    "expected": [codes[i] for i in order],
                    "request": {"token_ids": ids, "max_new_tokens": 96},
                }
            )
    return cases


def run(engine, target, four, output, compatible_engine=None, public=None, tendem=None):
    validate_target(target)
    if digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4:
        raise ValueError("unexpected weights")
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    cases = make_cases(tokenizer)
    encoded = (json.dumps(cases, indent=2, allow_nan=False) + "\n").encode()
    if hashlib.sha256(encoded).hexdigest() != PLAN:
        raise ValueError("unexpected tokenized plan")
    if any(x is not None for x in (compatible_engine, public, tendem)):
        if not all((compatible_engine, public, tendem)):
            raise ValueError(
                "provide both comparator bundles and the context-enabled comparator executable"
            )
        commands = {
            "direct": ["direct"],
            "public": ["public", public],
            Q4: [Q4, four],
            "tendem": ["tendem", tendem],
            SUFFIX: [SUFFIX, four],
        }
        measure_tasks(
            engine,
            compatible_engine,
            target,
            cases,
            tokenizer,
            commands,
            SUFFIX,
            PLAN,
            output,
        )
    else:
        args = {"direct": ["direct"], Q4: [Q4, four], SUFFIX: [SUFFIX, four]}
        measure(
            engine,
            target,
            cases,
            None,
            None,
            tuple(args),
            args,
            [(SUFFIX, Q4), (SUFFIX, "direct"), (Q4, "direct")],
            output,
        )
    check_record_results(output, cases, tokenizer)


def check_record_results(output, cases, tokenizer):
    summary = json.loads((output / "summary.json").read_bytes())
    rows = {}
    for name, sha in summary["raw_sha256"].items():
        if name == "plan.json":
            continue
        path = output / name
        if digest(path) != sha:
            raise ValueError("timed response changed")
        result = json.loads(path.read_bytes())
        if SUFFIX in name and any(
            row["stats"]["omitted_prompt_rows"]
            != len(case["request"]["token_ids"]) - 65
            or row["stats"]["proposed"] <= 0
            for case, row in zip(cases, result, strict=True)
        ):
            raise ValueError("suffix route failed to propose with the bounded cache")
        rows[name] = [
            grade(tokenizer.decode(r["token_ids"]), c["expected"])
            for c, r in zip(cases, result, strict=True)
        ]
    write(output / "grades.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "target", "four", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("compatible-engine", "public", "tendem"):
        parser.add_argument("--" + name, type=Path)
    run(**vars(parser.parse_args()))
