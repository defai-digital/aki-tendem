"""Build matched native training arms from the frozen parent's 16×32 verification traces."""
import argparse
import base64
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import urllib.request

from clean_corpus import Avoid, fold, read, sha256

BENCH = Path(__file__).resolve().parents[2] / "benchmarks/sglang"
sys.path.insert(0, str(BENCH))
from tendem_block_study import launch
from tendem_native_gate import RELEASE_IDS
from tendem_onpolicy import launch_servers, prompt_ids, stop_servers
from tendem_prompts import CODE, MATH, digest

DIAGNOSTIC_IDS = "6cd086a97bdef55a4258539a62e7db582bc36f94cfca744dfb99bb1a0744c843"
FAMILIES = {"ultrachat": "chat", "self-oss-instruct-sc2": "code"}
ARMS = ("absent", "present")
BLOCK = 16
WINDOW = 2048


def paired_marks(rows, answer, rid, rng):
    """Keep the original block start. Match absent/present rejections by request and draft depth."""
    groups = defaultdict(lambda: {arm: [] for arm in ARMS})
    offset = 0
    previous = -1
    for row in rows:
        accepted = row["accept"]
        if (row["rid"] != rid or row["kind"] != "tree" or row["width"] != 32 or row["bs"] != 1
                or row["round"] <= previous or type(accepted) != int or not 0 <= accepted < BLOCK):
            raise ValueError("unexpected request, route or ordering in lattice trace")
        previous = row["round"]
        verified = row["tokens"][:accepted + 1]
        if len(verified) != accepted + 1 or verified[0] != row["anchor"]:
            raise ValueError("incomplete verified path")
        delivered = answer[offset:offset + len(verified)]
        if delivered != verified[:len(delivered)]:
            raise ValueError("lattice trace disagrees with the delivered output")
        start = offset
        offset += len(verified)
        # Both arms train a whole block with the same number of supervised slots.
        if start + BLOCK > len(answer) or "cand" not in row or accepted >= 3:
            continue
        if (row["positions"], row["top_k"]) != (15, 16):
            raise ValueError("expected a 15-position, top-16 lattice")
        candidates = base64.b64decode(row["cand"], validate=True)
        if len(candidates) != 15 * 16 * 4:
            raise ValueError("incomplete candidate lattice")
        tokens = struct.unpack_from("<16i", candidates, accepted * 16 * 4)
        depth = accepted + 1
        arm = "present" if answer[start + depth] in tokens else "absent"
        groups[depth][arm].append(start)
    # A final verifier bonus token can be returned without a subsequent draft round.
    if len(answer) - offset > 1:
        raise ValueError("trace does not cover the delivered answer")
    marks = {arm: [] for arm in ARMS}
    counts = {}
    for depth, buckets in sorted(groups.items()):
        count = min(map(len, buckets.values()))
        for arm in ARMS:
            marks[arm].extend(rng.sample(buckets[arm], count))
        counts[depth] = count
    return marks, counts


def held_texts(tokenizer, release, diagnostic):
    texts = []
    for path, expected in ((release, RELEASE_IDS), (diagnostic, DIAGNOSTIC_IDS)):
        ids = json.loads(path.read_text())
        if digest(ids) != expected:
            raise ValueError(f"wrong frozen evaluation panel: {path}")
        for sequence in ids:
            text = tokenizer.decode(sequence).split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
            texts.append(text.removeprefix(CODE).removeprefix(MATH).strip())
    return texts


def prompts(args, tokenizer):
    texts = held_texts(tokenizer, args.release, args.diagnostic)
    for path in args.avoid:
        texts.extend(row["text"] for row in read(path))
    protected = Avoid(texts)
    used_ids, used_texts = set(), set()
    for path in args.exclude_training:
        for row in read(path):
            used_ids.add(row["id"])
            used_texts.update(fold(m["content"]) for m in row["conversations"] if m["role"] == "user")
    pool = read(args.pool)
    random.Random(args.seed).shuffle(pool)
    for row in pool:
        name = row["id"]
        family = FAMILIES.get(name.partition(":")[0])
        if family is None or name in used_ids:
            continue
        # Render only the source's first user turn. Existing answers never enter the trace.
        text = next((m["content"] for m in row["conversations"] if m["role"] == "user"), "")
        key = fold(text)
        bare = text.removeprefix(CODE).removeprefix(MATH)
        if not key or key in used_texts or protected.hits(text) or protected.hits(bare):
            continue
        used_ids.add(name)
        used_texts.add(key)
        ids = prompt_ids(tokenizer, [{"role": "user", "content": text}])
        if len(ids) + BLOCK <= WINDOW:
            yield family, name, ids


def capture(url, live, ids, rid):
    live.unlink(missing_ok=True)
    limit = min(256, WINDOW - len(ids))
    body = {"rid": rid, "input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": limit}}
    req = urllib.request.Request(url + "/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as handle:
        reply = json.load(handle)
    answer = reply["output_ids"]
    finish = reply["meta_info"]["finish_reason"]["type"]
    if finish not in ("length", "stop") or len(answer) > limit or (finish == "length" and len(answer) != limit):
        raise ValueError(f"incomplete generation for {rid}")
    if len(answer) < BLOCK:
        return answer, []
    # A previously completed request can still emit a final scheduler record.
    return answer, [r for r in read(live) if r["rid"] == rid]


def build(args, tokenizer, generate, work):
    counts = Counter()
    depths = defaultdict(Counter)
    selected = []
    for family, name, ids in prompts(args, tokenizer):
        if counts[family] >= args.per_family:
            continue
        rid = digest(ids)
        answer, rows = generate(ids, rid)
        if len(answer) < BLOCK:
            continue
        marks, pairs = paired_marks(rows, answer, rid, random.Random(f"{args.seed}:{rid}"))
        if not marks["absent"]:
            continue
        selected.append((name, ids, answer, marks))
        counts[family] += 1
        depths[family].update(pairs)
        if all(counts[f] == args.per_family for f in FAMILIES.values()):
            break
    if any(counts[f] != args.per_family for f in FAMILIES.values()):
        raise ValueError(f"insufficient usable training prompts: {dict(counts)}")
    for arm in ARMS:
        with (work / f"{arm}.jsonl").open("x") as out:
            for name, ids, answer, marks in selected:
                mask = [0] * len(ids) + [1] * len(answer)
                for start in marks[arm]:
                    mask[len(ids) + start] = 2
                print(json.dumps({"id": name, "input_ids": ids + answer, "loss_mask": mask}), file=out)
    return {"counts": counts, "matched_anchors_per_arm_by_depth": depths,
            "files": {arm: sha256(work / f"{arm}.jsonl") for arm in ARMS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pool", "release", "diagnostic", "package", "models", "source", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--exclude-training", nargs="+", type=Path, required=True,
                        help="conversation JSONL used by the parent and continuation")
    parser.add_argument("--avoid", nargs="*", type=Path, default=[], help="additional protected JSONL texts")
    parser.add_argument("--per-family", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=30640)
    args = parser.parse_args()
    if args.per_family < 1 or (2 * args.per_family) % 32 or args.out.exists():
        parser.error("choose a positive multiple of 16 prompts per family and a new output directory")
    sys.path.insert(0, str(args.source / "benchmarks/sglang"))
    import ab_adaptive_width as ab
    import bench_27b_nvfp4 as bench
    from transformers import AutoTokenizer
    target = args.models / "27b-nvfp4"
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as staging, TemporaryDirectory() as local:
        work = Path(staging) / "corpus"
        work.mkdir()
        draft = Path(local) / "draft"
        draft.mkdir()
        weights = (args.package / "model.safetensors").resolve(strict=True)
        (draft / "model.safetensors").symlink_to(weights)
        (draft / "config.json").symlink_to((args.models / "27b-dflash2/config.json").resolve(strict=True))
        live = Path(local) / "trace.jsonl"
        options = SimpleNamespace(models=args.models, draft=draft, slots=2, kv_tokens=32768, mem_fraction=0.82,
                                  port=args.port, server_env={}, server_args="--disable-radix-cache "
                                  "--attention-backend flashinfer --fp4-gemm-backend flashinfer_cutedsl")
        opts, command, flags = launch(options, ab, BLOCK, 32, {"AX_LATTICE_TRACE": str(live)})
        inputs = [args.pool, args.release, args.diagnostic, *args.exclude_training, *args.avoid]
        provenance = {"seed": args.seed, "per_family": args.per_family, "block": BLOCK, "nodes": 32,
                      "window": WINDOW, "max_output_tokens": 256, "parent_sha256": sha256(weights),
                      "inputs": {str(p): sha256(p) for p in inputs}}
        url = f"http://127.0.0.1:{args.port}"
        plan = [{"command": command, "flags": flags, "gpu": args.gpu, "target": opts.target,
                 "algorithm": "FC1_DFLASH_TREE", "port": args.port}]
        servers = launch_servers(SimpleNamespace(log_dir=work), bench, plan, "capture")
        try:
            result = build(args, tokenizer, lambda ids, rid: capture(url, live, ids, rid), work)
        finally:
            stop_servers(bench, servers)
        if sha256(weights) != provenance["parent_sha256"] or any(
                sha256(p) != provenance["inputs"][str(p)] for p in inputs):
            raise ValueError("capture inputs changed while collecting the paired corpus")
        (work / "manifest.json").write_text(json.dumps({**provenance, **result}, indent=2) + "\n")
        work.rename(args.out)


if __name__ == "__main__":
    main()
