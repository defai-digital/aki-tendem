#!/usr/bin/env python3
"""Two training recipes with several seeds each: lanes of tendem_block_study.py speed, per drafter and arm.

    seed_gate.py RESULTS --ref public --arm base=B16L42,B16L43,B16L44 --arm soft=B16LS42,B16LS43,B16LS44 [--shape 16x32]

Per lane and family: verify rounds, output tokens, tokens per verify, tok/s. Against --ref on the same prompts: ratio
of tokens per verify and of tok/s, with a 95% interval from resampling prompts. Per arm: the mean over its seeds, and
the ratio of the second arm over the first (prompts resampled, seeds kept).
"""
import argparse, json, random
from pathlib import Path

FAMILIES = ("code", "math", "chat")


def load(results, lane, shape):
    passes = json.loads((Path(results) / f"lane-{lane}-{shape}" / "passes.json").read_text())
    out = {}
    for p in passes:
        rows = [(len(json.loads(r["output_ids"])) if isinstance(r["output_ids"], str) else len(r["output_ids"]),
                 r["spec_verify_ct"], r["wall_s"]) for r in p["rows"]]
        out.setdefault(p["family"], []).extend(rows)
    return out


def flat(lane, family):
    return [row for f in FAMILIES for row in lane.get(f, [])] if family == "all" else lane[family]


def tpv(rows, idx):
    return sum(rows[i][0] for i in idx) / sum(rows[i][1] for i in idx)


def tps(rows, idx):
    return sum(rows[i][0] for i in idx) / sum(rows[i][2] for i in idx)


def interval(stat, n, resamples, rng):
    vals = sorted(stat([rng.randrange(n) for _ in range(n)]) for _ in range(resamples))
    return [round(vals[int(0.025 * resamples)], 4), round(vals[int(0.975 * resamples) - 1], 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results"); ap.add_argument("--ref", required=True)
    ap.add_argument("--arm", action="append", default=[]); ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--shape", default="16x32"); ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--out")
    a = ap.parse_args()
    arms = {s.split("=")[0]: s.split("=")[1].split(",") for s in a.arm}
    names = [a.ref, *[l for ls in arms.values() for l in ls], *a.extra]
    lanes = {n: load(a.results, n, a.shape) for n in names}
    rng = random.Random(0)
    report = {"lanes": {}, "arms": {}, "contrast": {}}
    for family in (*FAMILIES, "all"):
        ref = flat(lanes[a.ref], family); n = len(ref); every = range(n)
        for name in names:
            rows = flat(lanes[name], family)
            assert len(rows) == n, (name, family, len(rows), n)
            entry = {"prompts": n, "rounds": sum(r[1] for r in rows), "tokens": sum(r[0] for r in rows),
                     "tokens_per_verify": round(tpv(rows, every), 3), "tok_s": round(tps(rows, every), 1)}
            if name != a.ref:
                entry["tpv_ratio"] = round(tpv(rows, every) / tpv(ref, every), 4)
                entry["tpv_ratio_95"] = interval(lambda i: tpv(rows, i) / tpv(ref, i), n, a.resamples, rng)
                entry["speed_ratio"] = round(tps(rows, every) / tps(ref, every), 4)
                entry["speed_ratio_95"] = interval(lambda i: tps(rows, i) / tps(ref, i), n, a.resamples, rng)
            report["lanes"].setdefault(name, {})[family] = entry
        mean = lambda fn, arm, i: sum(fn(flat(lanes[l], family), i) for l in arms[arm]) / len(arms[arm])  # noqa: E731
        for arm in arms:
            report["arms"].setdefault(arm, {})[family] = {
                "seeds": arms[arm],
                "tpv_ratio_mean": round(mean(tpv, arm, every) / tpv(ref, every), 4),
                "tpv_ratio_seeds": [report["lanes"][l][family]["tpv_ratio"] for l in arms[arm]],
                "speed_ratio_mean": round(mean(tps, arm, every) / tps(ref, every), 4),
                "speed_ratio_seeds": [report["lanes"][l][family]["speed_ratio"] for l in arms[arm]]}
        if len(arms) == 2:
            first, second = arms
            report["contrast"][family] = {
                "of": f"{second} over {first}",
                "tpv_ratio": round(mean(tpv, second, every) / mean(tpv, first, every), 4),
                "tpv_ratio_95": interval(lambda i: mean(tpv, second, i) / mean(tpv, first, i), n, a.resamples, rng),
                "speed_ratio": round(mean(tps, second, every) / mean(tps, first, every), 4),
                "speed_ratio_95": interval(lambda i: mean(tps, second, i) / mean(tps, first, i), n, a.resamples, rng)}
    for name in names:
        for family, e in report["lanes"][name].items():
            print(f"{name:12s} {family:5s} rounds {e['rounds']:6d} tok/verify {e['tokens_per_verify']:6.3f} tok/s {e['tok_s']:6.1f}"
                  + (f"  tpv x{e['tpv_ratio']:.3f} {e['tpv_ratio_95']}  speed x{e['speed_ratio']:.3f} {e['speed_ratio_95']}" if "tpv_ratio" in e else ""))
    for arm, fams in report["arms"].items():
        for family, e in fams.items():
            print(f"arm {arm:6s} {family:5s} tpv x{e['tpv_ratio_mean']:.3f} {e['tpv_ratio_seeds']}  speed x{e['speed_ratio_mean']:.3f} {e['speed_ratio_seeds']}")
    for family, e in report["contrast"].items():
        print(f"{e['of']} {family:5s} tpv x{e['tpv_ratio']:.4f} {e['tpv_ratio_95']}  speed x{e['speed_ratio']:.4f} {e['speed_ratio_95']}")
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")


main()
