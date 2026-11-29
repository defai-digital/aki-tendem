"""Compare BF16 draft output projections on recorded CUDA teacher continuations."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


def load_tensor(pack, index, name):
    with safe_open(pack / index[name], framework="pt", device="cpu") as reader:
        return reader.get_tensor(name).to("cuda", dtype=torch.bfloat16)


def mtp_states(record, hidden, embed, weights, cfg):
    def norm(x, name):
        scale = (1 + weights[name + ".weight"].float()).to(x.dtype)
        return F.rms_norm(x, (x.size(-1),), scale, cfg["rms_norm_eps"])

    def linear(x, name):
        return F.linear(x, weights[name + ".weight"])

    def rotary(x):
        params = cfg["rope_parameters"]
        dims = int(cfg["head_dim"] * params["partial_rotary_factor"])
        freq = params["rope_theta"] ** (
            -torch.arange(0, dims, 2, device=x.device).float() / dims
        )
        pos = torch.arange(x.size(1), device=x.device).float()
        angle = (pos[:, None] * freq)[None, :, None, :]
        left, right = x[..., :dims].float().chunk(2, dim=-1)
        rotated = torch.cat(
            [
                left * angle.cos() - right * angle.sin(),
                right * angle.cos() + left * angle.sin(),
            ],
            dim=-1,
        )
        return torch.cat([rotated.to(x.dtype), x[..., dims:]], dim=-1).transpose(1, 2)

    tokens = torch.tensor(record["tokens"], device=embed.device)
    count = tokens.numel() - 1
    h = torch.tensor(
        hidden[record["row"] : record["row"] + count], device=embed.device, dtype=embed.dtype
    )
    x = linear(
        torch.cat(
            [
                norm(embed[tokens[:-1]], "pre_fc_norm_embedding"),
                norm(h, "pre_fc_norm_hidden"),
            ],
            dim=-1,
        ),
        "fc",
    ).unsqueeze(0)
    layer = "layers.0."
    attn = layer + "self_attn."
    z = norm(x, layer + "input_layernorm")
    shape = (1, count, -1, cfg["head_dim"])
    q, gate = (
        linear(z, attn + "q_proj")
        .view(1, count, cfg["num_attention_heads"], -1)
        .chunk(2, -1)
    )
    q = rotary(norm(q, attn + "q_norm"))
    k = rotary(norm(linear(z, attn + "k_proj").reshape(shape), attn + "k_norm"))
    v = linear(z, attn + "v_proj").reshape(shape).transpose(1, 2)
    attention = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    output = attention.transpose(1, 2).reshape(1, count, -1) * gate.flatten(2).sigmoid()
    x = x + linear(output, attn + "o_proj")
    z = norm(x, layer + "post_attention_layernorm")
    mlp = layer + "mlp."
    x = x + linear(
        F.silu(linear(z, mlp + "gate_proj")) * linear(z, mlp + "up_proj"),
        mlp + "down_proj",
    )
    return norm(x.squeeze(0), "norm"), tokens[1:]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pack", "teacher", "heldout_ids", "readout", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--student", type=Path,
        help="AX fitted MTP directory containing ax-draft.json and ax-draft.safetensors",
    )
    parser.add_argument(
        "--incremental-check-positions", type=int, default=0,
        help="compare single-position KV replay to the full causal oracle on a prefix of each request",
    )
    args = parser.parse_args()
    if args.incremental_check_positions < 0:
        parser.error("incremental check positions must be nonnegative")
    idx = json.loads((args.pack / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    cfg = json.loads((args.pack / "config.json").read_text())["text_config"]
    model = json.loads(args.readout.read_text())
    assert model["schema"] == "ax-qwen38-27b-mtp-readout-v1"
    assert model["tokens"] == sorted(set(model["tokens"])) and len(
        model["tokens"]
    ) == len(model["bias"])
    ids = torch.tensor(model["tokens"], device="cuda")
    bias = torch.tensor(model["bias"], device="cuda")
    head = load_tensor(args.pack, idx, "lm_head.weight")
    embed = load_tensor(args.pack, idx, "model.language_model.embed_tokens.weight")
    student_sha256 = None
    if args.student:
        checkpoint = args.student / "ax-draft.safetensors"
        manifest = json.loads((args.student / "ax-draft.json").read_text())
        with checkpoint.open("rb") as stream:
            student_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        if student_sha256 != manifest["student_sha256"]:
            raise ValueError("Fitted MTP tensor digest disagrees with its manifest")
        with safe_open(checkpoint, framework="pt", device="cpu") as reader:
            expected = {k for k in idx if k.startswith("mtp.")}
            if set(reader.keys()) != expected:
                raise ValueError("Fitted MTP tensors differ from the target block layout")
            weights = {
                k.removeprefix("mtp."): reader.get_tensor(k).to("cuda", dtype=torch.bfloat16)
                for k in expected
            }
    else:
        weights = {
            k.removeprefix("mtp."): load_tensor(args.pack, idx, k)
            for k in idx
            if k.startswith("mtp.")
        }
    compact = head.index_select(0, ids).contiguous()
    def compact_ids(states):
        return ids[(F.linear(states, compact).float() + bias).argmax(-1)]

    metadata = json.loads((args.teacher / "metadata.json").read_text())
    hidden = np.memmap(
        args.teacher / "states.f32",
        dtype=np.float32,
        mode="r",
        shape=(metadata["rows"], metadata["hidden_size"]),
    )
    names = set(args.heldout_ids.read_text().splitlines())
    states, targets, details = [], [], []
    incremental = None
    if args.incremental_check_positions:
        from ax_engine_sglang.fitted_mtp import FittedMtpStep
        incremental = FittedMtpStep(weights, cfg)
    parity = {"positions": 0, "matching_compact_ids": 0, "max_abs_hidden_error": 0.0}
    for line in (args.teacher / "sequences.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["id"] not in names:
            continue
        for j, token in enumerate(r["tokens"]):
            if token in (248044, 248046):
                r["tokens"] = r["tokens"][: j + 1]
                break
        if len(r["tokens"]) < 2:
            continue
        h, gold = mtp_states(r, hidden, embed, weights, cfg)
        if incremental is not None:
            cache = None
            replayed = []
            for j, token in enumerate(r["tokens"][:min(len(gold), args.incremental_check_positions)]):
                predecessor = torch.tensor(hidden[r["row"] + j], device=embed.device, dtype=embed.dtype)
                state, cache = incremental(predecessor[None], embed[token][None], cache)
                replayed.append(state)
            actual = torch.cat(replayed)
            expected = h[:len(actual)]
            parity["positions"] += len(actual)
            parity["matching_compact_ids"] += (compact_ids(actual) == compact_ids(expected)).sum().item()
            error = (actual.float() - expected.float()).abs().amax().item()
            parity["max_abs_hidden_error"] = max(parity["max_abs_hidden_error"], error)
        states.append(h)
        targets.append(gold)
        details.append({"id": r["id"], "positions": len(gold)})
    x, gold = torch.cat(states), torch.cat(targets)

    def full_fn(h):
        return F.linear(h, head).argmax(dim=-1)

    short_fn = compact_ids

    base = torch.cat([full_fn(batch) for batch in x.split(64)])
    short = torch.cat([short_fn(batch) for batch in x.split(64)])
    # Measure a single draft position including argmax and token-id remapping.
    sample = x[:1]
    timings = {"full": [], "compact": []}
    for fn in (full_fn, short_fn):
        for _ in range(10):
            fn(sample)
    torch.cuda.synchronize()
    for repeat in range(8):
        order = [("full", full_fn), ("compact", short_fn)]
        for name, fn in order[:: 1 if repeat % 2 == 0 else -1]:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(40):
                fn(sample)
            end.record()
            end.synchronize()
            timings[name].append(start.elapsed_time(end) / 40)
    result = dict(
        device=torch.cuda.get_device_name(),
        torch_version=torch.__version__,
        batch=1,
        dtype="bfloat16",
        full_rows=len(head),
        compact_rows=len(compact),
        requests=details,
        positions=len(gold),
        full_correct=(base == gold).sum().item(),
        compact_correct=(short == gold).sum().item(),
        compact_matches_full=(short == base).sum().item(),
        median_ms={k: median(v) for k, v in timings.items()},
        timings_ms=timings,
    )
    if incremental is not None:
        result["incremental_teacher_forced_parity"] = parity
    if student_sha256:
        result["student_sha256"] = student_sha256
    result["readout_sha256"] = hashlib.sha256(args.readout.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k not in ("requests", "timings_ms")})


if __name__ == "__main__":
    main()
