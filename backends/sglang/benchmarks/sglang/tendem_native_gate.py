"""Classify a complete native speed gate and decompose a separate diagnostic panel's rates.

Pass the two public lane directories in launch order and a native lane served between them.
Request milliseconds per verify include prefill and request overhead. Traced timings are unsuitable.
"""
import argparse
import json
import math
from pathlib import Path

from tendem_paired import FAMILIES, interval, load, pairing_for, rate
from tendem_prompts import digest

RELEASE_IDS = "cac753b76aff09302db7764cde7ce1ea99cd7b029ddb547c363e563d2e5ed03d"


def decision(ratio):
    if ratio < 0.80:
        return "stop"
    if ratio < 0.85:
        return "diagnose-for-one-repair"
    if ratio < 0.95:
        return "diagnose-for-scale"
    return "repeat-speed-and-check-task-quality"


def checked_lane(path, counts, fingerprint, public, legacy=False):
    parts = json.loads((path / "passes.json").read_text())
    if len(parts) != len(FAMILIES) or {part["family"] for part in parts} != set(FAMILIES):
        raise ValueError(f"{path}: expected one pass per family")
    for part in parts:
        if len(part["rows"]) != counts[part["family"]] or part["repeat"] != 0 or part.get("concurrency", 1) != 1:
            raise ValueError(f"{path}: incomplete or repeated family")
        for row in part["rows"]:
            if not (math.isfinite(row["wall_s"]) and row["wall_s"] > 0 and isinstance(row["output_ids"], list)
                    and len(row["output_ids"]) == 256 and type(row["spec_verify_ct"]) is int
                    and row["spec_verify_ct"] > 0):
                raise ValueError(f"{path}: invalid request metrics")
    launch = json.loads((path / "launch.json").read_text())
    if (launch["block"], launch["nodes"]) != (16, 32) or path.name.startswith("trace-"):
        raise ValueError(f"{path}: expected untraced 16x32 lane")
    if launch.get("prompt_sha256") != fingerprint and not (legacy and "prompt_sha256" not in launch):
        raise ValueError(f"{path}: launch does not identify this panel")
    if launch.get("mode", "speed") != "speed" or launch.get("output_tokens", 256) != 256:
        raise ValueError(f"{path}: incorrect timing mode or output length")
    command = launch["command"]
    if command[command.index("--fp4-gemm-backend") + 1] != "flashinfer_cutedsl":
        raise ValueError(f"{path}: wrong FP4 backend")
    draft = Path(launch["draft"]).name
    if public != (draft == "27b-dflash2"):
        raise ValueError(f"{path}: public/native drafter mismatch")
    if not public and path.name != f"lane-{draft}-16x32":
        raise ValueError(f"{path}: lane name does not match its drafter")
    return load([path])


def metrics(rows):
    seconds, tokens, rounds = map(sum, zip(*rows))
    return {"tok_s": tokens / seconds, "tokens_per_verify": tokens / rounds,
            "request_ms_per_verify": 1000 * seconds / rounds}


def public_repeatability(paths):
    """Summarize the two validated public passes using their recorded pairing mode."""
    runs = []
    for path in paths:
        parts = json.loads((path / "passes.json").read_text())
        runs.append({(part["family"], row.get("prompt_id", i)): row
                     for part in parts for i, row in enumerate(part["rows"])})
    before, after = runs
    if before.keys() != after.keys():
        raise ValueError("public repeat covers different requests")
    rates = [sum(len(r["output_ids"]) for r in run.values()) / sum(r["wall_s"] for r in run.values())
             for run in runs]
    return {"before_tok_s": rates[0], "after_tok_s": rates[1], "after_over_before": rates[1] / rates[0],
            "requests": len(before),
            "same_output_ids": sum(row["output_ids"] == after[k]["output_ids"] for k, row in before.items()),
            "same_verify_count": sum(row["spec_verify_ct"] == after[k]["spec_verify_ct"] for k, row in before.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("gate", "diagnostic"))
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--require-prompt-ids", action="store_true", help="require request-level evidence on every lane")
    parser.add_argument("--base", type=Path, nargs=2, required=True)
    parser.add_argument("--native", type=Path, required=True)
    args = parser.parse_args()
    ids = json.loads(args.ids.read_text())
    fingerprint = digest(ids)
    if len(set(map(tuple, ids))) != len(ids) or len({p.resolve() for p in args.base + [args.native]}) != 3:
        parser.error("duplicate prompt or lane")
    if args.mode == "gate":
        if fingerprint != RELEASE_IDS:
            parser.error("wrong release prompt set")
        counts = {"code": 60, "math": 60, "chat": 80}
    else:
        meta = json.loads(args.ids.with_suffix(".meta.json").read_text())
        if (meta["sha256"] != fingerprint or meta["gate_sha256"] != RELEASE_IDS
                or fingerprint == RELEASE_IDS):
            parser.error("invalid diagnostic panel metadata")
        counts = meta["counts"]
    if set(counts) != set(FAMILIES) or sum(counts.values()) != len(ids) or min(counts.values()) <= 0:
        parser.error("invalid prompt counts")
    # The original queue predates prompt digests in launch.json. Its recorded public-i/j
    # runs and the archived ids.json came from one native-eval.sh invocation.
    legacy = (args.mode == "gate" and [p.name for p in args.base] ==
              ["lane-public-i-16x32", "lane-public-j-16x32"] and args.native.name == "lane-N60K42-16x32")
    pairing = pairing_for([*args.base, args.native], {digest(prompt) for prompt in ids})
    if args.require_prompt_ids and pairing == "legacy-family-index":
        parser.error("expected request-level prompt IDs on every lane")
    for path in args.base:
        checked_lane(path, counts, fingerprint, public=True, legacy=legacy)
    base = load(args.base)
    native = checked_lane(args.native, counts, fingerprint, public=False, legacy=legacy)
    public_rows = [row for f in FAMILIES for row in base[f]]
    native_rows = [row for f in FAMILIES for row in native[f]]
    ratio = rate(native_rows) / rate(public_rows)
    result = {"scope": "RTX PRO 6000 CUDA development run, one request, one seed; paired interval over prompts",
              "mode": args.mode, "pairing": pairing, "prompt_sha256": fingerprint, "counts": counts,
              "base": [p.name for p in args.base], "native": args.native.name, "ratio": ratio,
              "all": {"public": metrics(public_rows), "native": metrics(native_rows)},
              "ratio_95": interval(base, native, FAMILIES, 10000, 0), "families": {}}
    result["public_repeatability"] = public_repeatability(args.base)
    if args.mode == "gate":
        result["decision"] = decision(ratio)
    for f in FAMILIES:
        result["families"][f] = {"public": metrics(base[f]), "native": metrics(native[f])}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
