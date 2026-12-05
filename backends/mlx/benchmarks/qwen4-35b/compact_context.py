"""Measure identifier retrieval with the opt-in 2,048-token text benchmark build."""

import argparse
import json
from pathlib import Path

from calibrate import CONFIG, PARENT
from compact_conditional import audit_states
from compact_depth import RELEASED
from compact_mtp import digest
from compact_pair import validate_bundle
from compact_readout import stage
from fit_ranked_head import AFFINE_CONFIG, RELEASE_ARTIFACT
from native_pair import invoke, validate_reference, write

PLAN = "6a9d3a6691b91447174c7ca091326cc09340ab62b6b81a152dffe4a6a3932fc4"


def records(domain, count):
    keys = [f"AX-{347 + (i * 119) % 997:03d}" for i in range(count)]
    if domain == "code":
        lines = [
            f"test_case_{i:03d}: expected_result={v}; actual_result={v}; status=pass"
            for i, v in enumerate(keys)
        ]
    elif domain == "tools":
        lines = [
            json.dumps(dict(call=i, tool="lookup_bin", result=v), separators=(",", ":"))
            for i, v in enumerate(keys)
        ]
    elif domain == "zh":
        lines = [
            f"交班紀錄 {i:03d}，本次更新已完成，追蹤編號為 {v}。"
            for i, v in enumerate(keys)
        ]
    else:
        raise ValueError(f"unsupported retrieval domain {domain}")
    return keys, lines


def retrieval_request(tokenizer, domain, record_count):
    keys, lines = records(domain, record_count)
    idx = record_count // 3
    question = {
        "code": f"Which expected_result is recorded for test_case_{idx:03d}?",
        "tools": f"What result was returned by lookup_bin on call {idx}?",
        "zh": f"請找出交班紀錄 {idx:03d} 的追蹤編號。",
    }[domain]
    prompt = (
        "\n".join(lines)
        + "\n\n"
        + question
        + "\n"
        + (
            "只輸出完整編號。"
            if domain == "zh"
            else "Reply with only the complete identifier."
        )
    )
    ids = list(
        tokenizer.apply_chat_template(
            [dict(role="user", content=prompt)],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
    )
    return ids, keys[idx]


def make_case(tokenizer, domain, length):
    lo, hi = 1, 256
    while lo < hi:
        n = (lo + hi + 1) // 2
        if len(retrieval_request(tokenizer, domain, n)[0]) <= length:
            lo = n
        else:
            hi = n - 1
    ids, key = retrieval_request(tokenizer, domain, lo)
    if not length - 40 < len(ids) <= length:
        raise ValueError("tokenized prompt falls outside the registered length band")
    return dict(
        domain=domain,
        id=f"{domain}-{length}",
        panel=f"context-{length}",
        expected=key,
        request=dict(token_ids=ids, max_new_tokens=32),
    )


def run(engine, audit, canonical, target, bundle, public, tendem, output):
    from transformers import AutoTokenizer
    from tokenizers import Tokenizer

    validate_bundle(target, bundle)
    config = json.loads((target / "config.json").read_bytes())["text_config"]
    if config["max_position_embeddings"] < 2048:
        raise ValueError("target does not support the requested text context")
    for root, cfg, weight in (
        (public, CONFIG, PARENT),
        (tendem, AFFINE_CONFIG, RELEASE_ARTIFACT["weights"]),
    ):
        if (
            digest(root / "config.json") != cfg
            or digest(root / "model.safetensors") != weight
        ):
            raise ValueError("unexpected comparator checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(target, local_files_only=True)
    rows = [
        make_case(tok, k, n) for n in (384, 896, 1920) for k in ("code", "tools", "zh")
    ]
    plan = output / "plan.json"
    plan.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    if digest(plan) != PLAN:
        raise ValueError("unexpected context panel or tokenizer")
    small = [c["request"] for c in rows[:3]]
    before = invoke(canonical, target, ["direct"], small, False)
    after = invoke(engine, target, ["direct"], small, False)
    if [r["token_ids"] for r in before] != [r["token_ids"] for r in after]:
        raise ValueError("short direct reference changed with the wider input bound")
    audits = {}
    for i in (0, 4, 8):
        case = rows[i]
        probes = [dict(case["request"], max_new_tokens=8)]
        direct = invoke(engine, target, ["direct"], probes, False)
        if direct[0]["stats"] is not None:
            raise ValueError("direct reference used speculation")
        direct[0]["mtp"] = None
        raw = invoke(audit, target, ["audit", "conditional12"], probes, True)
        validate_reference(raw, direct, [8])
        metrics = audit_states(raw)
        if metrics["probes"] < 1:
            raise ValueError("empty context verification audit")
        path = output / (case["id"] + "-audit.json")
        write(path, raw)
        audits[case["id"]] = dict(metrics, sha256=digest(path))
    summary = stage(
        engine,
        target,
        bundle,
        output / "serving",
        rows,
        ("direct", "public", "tendem", RELEASED),
        {"public": public, "tendem": tendem},
        parent=PLAN,
    )
    decoder = Tokenizer.from_file(str(target / "tokenizer.json"))
    scores = {}
    for filename, checksum in summary["raw_sha256"].items():
        path = output / "serving" / filename
        if digest(path) != checksum:
            raise ValueError("timed launch digest mismatch")
        batch = json.loads(path.read_bytes())
        scores[filename] = [
            decoder.decode(r["token_ids"]).strip() == case["expected"]
            for r, case in zip(batch, rows, strict=True)
        ]
    write(
        output / "summary.json",
        dict(timing=summary, audits=audits, exact_answer=scores),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "engine",
        "audit",
        "canonical",
        "target",
        "bundle",
        "public",
        "tendem",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
