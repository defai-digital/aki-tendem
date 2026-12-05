"""Replay a source-balanced selector learning curve on the released width-16 paths."""

import argparse
import codecs
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from calibrate import digest
from fit_evolution_selector import HERE, check, check_artifacts, trace
from fit_projection import solve
from selector_ablation import checked_runs
from selector_conditioned import (
    NEW_SHA,
    advances,
    coordinates,
    correction,
    dataset,
    new_requests,
    pca_basis,
    replay,
    train,
)
from selector_gap import (
    fresh_requests,
    matched_captures,
    panel_items,
    request_digest,
    tokenize_domains,
    tokenize_panel,
)

SOURCES_SHA = "ae7aa6da0762675cefcb3ec69973a654f2fef85d49652bf3870c2c3a694898ce"
HOLDOUT_SHA = "a855a3e321657272b3f2546cf502c908e1a7450ccaa98ce8a7a6943d733f06a6"
HOLDOUT = HERE / "selector-scale-holdout.json"
PREFIX_BYTES = 4 * 1024 * 1024


def selected_prompts(directory, spec):
    with (directory / spec["file"]).open("rb") as f:
        raw = f.read(PREFIX_BYTES)
    if hashlib.sha256(raw).hexdigest() != spec["prefix_sha256"]:
        raise ValueError("source prefix digest differs")
    # A prefix can end in the middle of the next, unused UTF-8 record.
    text = codecs.getincrementaldecoder("utf-8")().decode(raw, final=False)
    last = max(r["row"] for r in spec["rows"])
    if spec["file"].endswith(".jsonl"):
        records = [json.loads(s) for s in text.split("\n", last + 1)[: last + 1]]
    else:
        pos = text.index("[") + 1
        decoder = json.JSONDecoder()
        records = []
        for i in range(last + 1):
            while text[pos].isspace():
                pos += 1
            if i:
                if text[pos] != ",":
                    raise ValueError("expected a JSON array separator")
                pos += 1
                while text[pos].isspace():
                    pos += 1
            row, pos = decoder.raw_decode(text, pos)
            records.append(row)
    prompts = []
    for row in spec["rows"]:
        prompt = records[row["row"]][spec["field"]].strip()
        if hashlib.sha256(prompt.encode()).hexdigest() != row["sha256"]:
            raise ValueError("selected prompt digest differs")
        prompts.append(prompt)
    return prompts


def requests_for(target, sources):
    manifest = HERE / "selector-scale-sources.json"
    check(manifest, SOURCES_SHA)
    domains = {
        s["domain"]: selected_prompts(sources, s)
        for s in json.loads(manifest.read_text())
    }
    previous = fresh_requests(target) + new_requests(target)
    independent = tokenize_domains(target, domains, previous)
    holdout = tokenize_panel(target, HOLDOUT, HOLDOUT_SHA, previous + independent)
    return {"independent": independent, "holdout": holdout}


def capture(args):
    requests = requests_for(args.target, args.sources)
    args.output.mkdir()
    receipt = {
        "split_sha256": SOURCES_SHA,
        "holdout_sha256": HOLDOUT_SHA,
        "engine_sha256": digest(args.engine),
        "requests_sha256": {k: request_digest(v) for k, v in requests.items()},
    }
    for k, req in requests.items():
        receipt[k] = trace(args, k, req, args.base)
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def training_arms(original, independent):
    if len(original) != 96 or len(independent) != 96:
        raise ValueError("each source collection must contain 96 prompts")
    return {
        "original96": original,
        "independent96": independent,
        "mixed96": original[:48] + independent[:48],
        "mixed144": original + independent[:48],
        "mixed192": original + independent,
    }


def fit(runs, book, basis=None):
    data, states = dataset(runs, book)
    if basis is None:
        basis = pca_basis(states, data[3])
    coords = coordinates(states, basis)
    static = solve(data, 1.0)
    params = train(data, coords)
    return (basis, static, params), replay(data, coords, static, params)


def per_prompt(data, coords, params, runs):
    features, base, gold, *_ = data
    scores = base + correction(features, coords, *params)[0]
    net = (scores.argmax(-1) == gold).int() - (base.argmax(-1) == gold).int()
    sizes = [sum(r["gold"] in r["ids"] for r in run["decisions"]) for run in runs]
    return [int(part.sum()) for part in net.split(sizes)]


def first_rejections(domains, runs):
    """Locate rejected gold tokens on the released path using the shadow top 32."""
    totals = {name: {"top16": 0, "rank17_32": 0, "outside32": 0} for name in domains}
    for (domain, _, _), run in zip(panel_items(domains), runs, strict=True):
        for row in run["decisions"]:
            top = row["top32"]
            if len(top) != 32 or len(set(top)) != 32 or top[:16] != row["ids"]:
                raise ValueError("invalid shadow rank list")
            if row["proposal"] == row["gold"]:
                continue
            if row["gold"] in row["ids"]:
                key = "top16"
            elif row["gold"] in top:
                key = "rank17_32"
            else:
                key = "outside32"
            totals[domain][key] += 1
    return totals


def compare(args):
    original, panels, receipts = matched_captures(args)
    new, fifth = checked_runs(args.new, {"new16": new_requests(args.target)}, NEW_SHA)
    reference = json.loads((HERE / "selector-conditioned-results.json").read_text())
    if [*receipts, fifth] != reference["receipts"]:
        raise ValueError("prior captures differ from the original 96-prompt screen")
    panels.update(new)
    requests = requests_for(args.target, args.sources)
    runs, receipt = checked_runs(args.scale, requests, SOURCES_SHA)
    if (
        receipt["holdout_sha256"] != HOLDOUT_SHA
        or receipt["requests_sha256"]
        != {k: request_digest(v) for k, v in requests.items()}
        or receipt["engine_sha256"] != fifth["engine_sha256"]
    ):
        raise ValueError("unmatched scale capture")
    panels["holdout24"] = runs["holdout"]
    with safe_open(args.base / "model.safetensors", framework="pt") as f:
        book = f.get_tensor("candidate_selector.successor_codebook")

    models, results = {}, {}
    for name, training in training_arms(original, runs["independent"]).items():
        models[name], scores = fit(training, book)
        results[name] = {"prompts": len(training), "training": scores, "panels": {}}

    # Supplementary control frozen before opening the confirmation results.
    models["mixed192_fixed_basis"], scores = fit(
        original + runs["independent"], book, basis=models["mixed96"][0]
    )
    results["mixed192_fixed_basis"] = {"prompts": 192, "training": scores, "panels": {}}

    nets = {}
    for panel, examples in panels.items():
        data, states = dataset(examples, book)
        for name, (basis, static, params) in models.items():
            coords = coordinates(states, basis)
            scores = replay(data, coords, static, params)
            results[name]["panels"][panel] = scores
            if panel == "holdout24" and name in ("mixed96", "mixed192"):
                nets[name] = per_prompt(data, coords, params, examples)
                if sum(nets[name]) != scores["conditioned"]["net"]:
                    raise ValueError("prompt totals disagree with panel")

    domains = json.loads(HOLDOUT.read_text())
    pairs = []
    by_domain = dict.fromkeys(domains, 0)
    for (domain, index, _), small, large in zip(
        panel_items(domains), nets["mixed96"], nets["mixed192"], strict=True
    ):
        pairs.append(
            {
                "domain": domain,
                "index_within_domain": index,
                "mixed96_net": small,
                "mixed192_net": large,
                "difference": large - small,
            }
        )
        by_domain[domain] += large - small
    gates = {k: advances(v) for k, v in results["mixed192"]["panels"].items()}
    difference = sum(by_domain.values())
    result = {
        "scope": "FP32 offline replay of covered decisions on released width-16 M2 Ultra paths",
        "receipts": [*receipts, fifth, receipt],
        "arms": results,
        "holdout24_pairs": pairs,
        "exploratory_holdout24_first_rejections": first_rejections(
            domains, panels["holdout24"]
        ),
        "holdout24_difference_by_domain": by_domain,
        "holdout24_net_difference": difference,
        "mixed192_panel_gates": gates,
        "advance": all(gates.values()) and difference > 0,
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for cmd, fields in (
        ("capture", ("engine",)),
        ("compare", ("original", "extra", "replication", "fresh", "new", "scale")),
    ):
        sub = commands.add_parser(cmd)
        for arg in ("target", "base", "sources", "output", *fields):
            sub.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    check_artifacts(args)
    {"capture": capture, "compare": compare}[args.command](args)
