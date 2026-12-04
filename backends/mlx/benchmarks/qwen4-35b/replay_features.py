"""Replay captured Qwen4 prefixes through the canonical SpecForge training model."""

import argparse
import json
from pathlib import Path

import torch
from calibrate import digest
from safetensors import safe_open
from safetensors.torch import load_file
from specforge.algorithms.objectives.inputs import prepare_blocks
from specforge.modeling import build_draft_model
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig


def parse_trace(path):
    cases = []
    for line in path.read_text().splitlines():
        if line.startswith("TENDEM_CASE "):
            if int(line.split()[1]) != len(cases):
                raise ValueError("unexpected case order")
            cases.append({})
        elif line.startswith("TENDEM_FEATURE "):
            row = json.loads(line.split(" ", 1)[1])
            key = row["name"]
            if key in cases[-1]:
                raise ValueError("expected one draft block per request")
            cases[-1][key] = torch.tensor(row["data"]).reshape(row["shape"])
        elif line.startswith("TENDEM_PREFIX "):
            if "prefix" in cases[-1]:
                raise ValueError("duplicate served prefix")
            cases[-1]["prefix"] = json.loads(line.split(" ", 1)[1])
        elif line.startswith("TENDEM_SLOT "):
            row = json.loads(line.split(" ", 1)[1])
            if row["slot"] == 0:
                if (
                    "slot" in cases[-1]
                    or len(set(row["ids"])) != 16
                    or any(len(row[k]) != 16 for k in ("ids", "unary", "edge"))
                ):
                    raise ValueError("invalid first slot")
                cases[-1]["slot"] = row
    return cases


def relative_error(actual, reference):
    if actual.shape != reference.shape:
        raise ValueError("unaligned tensor shape")
    delta = torch.linalg.vector_norm(actual.float() - reference.float())
    norm = torch.linalg.vector_norm(reference.float())
    if not torch.isfinite(delta) or not torch.isfinite(norm) or norm == 0:
        raise ValueError("invalid tensor comparison")
    return (delta / norm).item()


def compare_slot(model, hidden, anchor, slot):
    # hidden is the successor slot, after the anchor; hold the predecessor fixed.
    unary = model.compute_logits(hidden)
    shared = torch.tensor([slot["ids"]])
    own = unary.topk(shared.shape[1]).indices

    def score(ids):
        return model.candidate_selector.score_candidates(
            candidate_ids=ids,
            unary_logits=unary.gather(-1, ids),
            hidden_states=hidden,
            predecessor_ids=torch.tensor([anchor]),
        )

    ref = torch.tensor([slot["unary"]]) + torch.tensor([slot["edge"]])
    shared_scores = score(shared)
    choice = own.gather(1, score(own).argmax(-1, keepdim=True)).item()
    return {
        "top16_overlap": len(set(shared[0].tolist()) & set(own[0].tolist())),
        "mean_absolute_unary_error_on_served_ids": (
            unary.gather(-1, shared) - torch.tensor(slot["unary"])
        )
        .abs()
        .mean()
        .item(),
        "mean_absolute_score_error_on_served_ids": (shared_scores - ref)
        .abs()
        .mean()
        .item(),
        "top16_same_position": (own == shared).sum().item(),
        "replayed_choice_on_served_ids": shared[0, shared_scores.argmax()].item(),
        "served_choice": shared[0, ref.argmax()].item(),
        "replayed_choice": choice,
    }


def replay(model, case, teacher, request):
    prefix = case["prefix"]
    ids = request["token_ids"]
    if not (
        teacher["input_ids"].tolist() == [ids]
        and ids == prefix["input_ids"]
        and request["max_new_tokens"] == 2
    ):
        raise ValueError(
            "teacher and verifier must share one prompt and one draft block"
        )
    anchor = prefix["anchor"]
    if teacher["anchor"].item() != anchor:
        raise ValueError("teacher and serving greedy anchors differ")
    n = len(ids)
    tokens = torch.tensor([ids + [anchor, 0]])
    batch = {
        "input_ids": tokens,
        "loss_mask": torch.ones_like(tokens),
        "anchors": torch.tensor([[n]]),
        "anchor_keep": torch.tensor([[True]]),
    }
    cfg = model.config.draft
    block = prepare_blocks(cfg, batch, num_anchors=1)
    taps = cfg.spec_config.target_features.target_layer_ids
    embedded = model.embed_tokens(block.input_ids)
    result = {
        "prompt_length": n,
        "served_anchor": anchor,
        "teacher_anchor": teacher["anchor"].item(),
        "embedding_error": relative_error(embedded, case["embedded"]),
        "taps": {},
        "replays": {},
    }
    for k in taps:
        key = f"tap_{k}"
        result["taps"][str(k)] = {
            source: relative_error(teacher[f"{source}_{k}"], case[key])
            for source in ("tap", "default")
        }
    result["served_hidden_scoring_control"] = compare_slot(
        model, case["draft_hidden"][:, 0].bfloat16(), anchor, case["slot"]
    )
    for name, features, tag, order in (
        ("serving_taps", case, "tap", taps),
        ("attention_input", teacher, "tap", taps),
        ("ordinary_capture", teacher, "default", taps),
        ("rotated_serving_taps", case, "tap", (*taps[1:], taps[0])),
    ):
        rows = torch.cat([features[f"{tag}_{k}"] for k in order], dim=-1).bfloat16()
        # The two extra rows describe the anchor and a placeholder label. prepare_blocks
        # hides them from all context reads. Keep real token IDs and positions throughout.
        rows = torch.nn.functional.pad(rows, (0, 0, 0, 2))
        hidden = model(
            block.input_ids, rows, block.layer_inputs, output_logits=False
        ).hidden_states
        result["replays"][name] = {
            "hidden_error": relative_error(hidden[:, 1:], case["draft_hidden"]),
            **compare_slot(model, hidden[:, 1], anchor, case["slot"]),
        }
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("canonical", "target", "requests", "trace", "captures"):
        p.add_argument("--" + flag, required=True, type=Path)
    args = p.parse_args()
    provenance = json.loads((args.captures / "capture.json").read_text())
    for key, path in (
        ("target_index_sha256", args.target / "model.safetensors.index.json"),
        ("target_config_sha256", args.target / "config.json"),
        ("requests_sha256", args.requests),
    ):
        if provenance[key] != digest(path):
            raise ValueError(f"teacher capture provenance mismatch: {key}")
    cfg = SpecForgeDraftConfig.from_json_file(args.canonical / "config.json").draft
    model = build_draft_model(cfg, device="cpu", dtype=torch.bfloat16).eval()
    model.load_state_dict(load_file(args.canonical / "model.safetensors"), strict=True)
    model.embed_tokens.load_target_weight(
        load_file(args.captures / "embedding.safetensors")["embedding"]
    )
    index = json.loads((args.target / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    key = "language_model.lm_head.weight"
    with safe_open(args.target / index[key], framework="pt") as f:
        model.lm_head.load_target_weight(f.get_tensor(key))
    cases = parse_trace(args.trace)
    requests = json.loads(args.requests.read_text())
    if not requests:
        raise ValueError("empty panel")
    results = []
    for i, (case, request) in enumerate(zip(cases, requests, strict=True)):
        teacher = load_file(args.captures / f"teacher-{i}.safetensors")
        results.append(replay(model, case, teacher, request))
    print(
        json.dumps(
            {
                "canonical_sha256": digest(args.canonical / "model.safetensors"),
                "target_index_sha256": digest(
                    args.target / "model.safetensors.index.json"
                ),
                "trace_sha256": digest(args.trace),
                "requests_sha256": digest(args.requests),
                "cases": results,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
