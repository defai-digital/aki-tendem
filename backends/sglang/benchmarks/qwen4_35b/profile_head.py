"""Replay MLX draft hidden states with the pinned SGLang CUDA head and ranked readout."""

import argparse
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch
from ranked_cuda import RankedReadout, rerank_union
from safetensors import safe_open
from sglang.kernels.ops.sampling.topk import radix_topk
from sglang.srt.models.dflash import candidate_topk


def recall(path, counts, stock, ranked):
    states = (
        torch.from_file(str(path), size=sum(counts) * 7 * 2048, dtype=torch.bfloat16)
        .reshape(-1, 7, 2048)
        .cuda()
    )
    offset = 0
    samples, means = [], []
    for n in counts:
        if n < 1:
            raise ValueError(f"{path.name}: every prompt needs at least one round")
        rounds = []
        for j in torch.linspace(0, n - 1, min(n, 8)).long().tolist():
            h = states[offset + j]
            samples.append(h)
            gold, _ = stock(h)
            ids, _ = ranked(h)
            pool = (
                ((h @ ranked.basis) @ ranked.coarse.T).topk(1024, sorted=False).indices
            )
            hits = (ids[:, :, None] == gold[:, None, :]).any(1).sum(1)
            rounds.append(
                (
                    hits.float().mean().item() / 16,
                    (hits == 16).all().item(),
                    torch.isin(gold[:, 0], pool).float().mean().item(),
                    pool.unique().numel(),
                )
            )
        offset += n
        means.append(list(map(statistics.mean, zip(*rounds))))
    names = ("top16_recall", "complete_blocks", "gold_top1_in_pool", "unique_pool_size")
    return dict(zip(names, map(statistics.mean, zip(*means)))), samples


def time_graphs(variants, samples):
    graphs, times = {}, {name: [] for name in variants}
    h = samples[0].clone()
    for name, fn in variants.items():
        for _ in range(8):
            fn(h)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = fn(h)
        graphs[name] = graph, outputs
    for i in range(max(90, len(samples))):
        h.copy_(samples[i % len(samples)])
        order = list(variants)
        if i % 2:
            order.reverse()
        shift = i % len(order)
        for name in order[shift:] + order[:shift]:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(10):
                graphs[name][0].replay()
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end) / 10)
    return {name: statistics.median(t) for name, t in times.items()}


@torch.inference_mode()
def profile(args):
    index = json.loads((args.target / "model.safetensors.index.json").read_text())
    shard = args.target / index["weight_map"]["lm_head.weight"]
    with safe_open(str(shard), framework="pt", device="cpu") as model:
        weight = model.get_tensor("lm_head.weight").cuda()
    head = SimpleNamespace(
        weight=weight, tp_size=1, org_vocab_size=weight.shape[0], quant_method=None
    )
    ranked = RankedReadout.from_checkpoint(head, args.basis)

    def stock(h):
        ids, values, _ = candidate_topk(h, head, 16)
        return ids, values

    def radix_nomination(h):
        _, ids = radix_topk((h @ ranked.basis) @ ranked.coarse.T, 1024)
        return rerank_union(h, weight, ids, 16)

    samples, panels = [], {}
    for name in ("ordinary", "multilingual"):
        counts = json.loads((args.traces / (name + "-rounds.json")).read_text())
        panels[name], hidden = recall(
            args.traces / (name + ".bf16"), counts, stock, ranked
        )
        samples.extend(hidden)
    times = time_graphs(
        {"sglang_stock": stock, "tendem": ranked, "radix_nomination": radix_nomination},
        samples,
    )
    return {
        "scope": "Head-only CUDA graph replay on "
        + torch.cuda.get_device_name()
        + " of public-drafter hidden states recorded on MLX, one seven-position block "
        "at a time. Recall weights prompts equally over up to eight sampled rounds "
        "each; latency is the median of at least 90 ten-replay measurements over all sampled "
        "states. Does not include drafting, verification, hidden states produced on "
        "CUDA or end-to-end serving throughput.",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "panels": panels,
        "timing_samples_per_variant": max(90, len(samples)),
        "cuda_graph_head_median_ms": times,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "basis", "traces"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(profile(parser.parse_args()), indent=2))
