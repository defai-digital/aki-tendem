"""Receipts of the release candidates: speed on both holdouts (paired), exact output against direct decoding, task quality,
package digests. Reads the shared volume; skips what is not there yet.   release_receipts.py [OUT]"""
import glob, hashlib, json, os, subprocess, sys
W = "/workspace/tendem-v2/clean"; R = sys.argv[1] if len(sys.argv) > 1 else W + "/results/release-receipts"; os.makedirs(R, exist_ok=True)
ARMS = ("B16L42", "B16L43", "B16P42")
BASE = ("ax-engine-sglang 0.6.4 at b7812df on SGLang 0.5.23, public NVFP4 Qwen 3.8 27B pack (RadixArk/Qwen3.8-27B-NVFP4), 16-block 32-node lattice "
        "tree, one request, greedy, thinking off, 256 tokens per prompt, two passes per lane. Baseline: the public DFlash2 drafter measured before and "
        "after the arms in the same session. B16L42 and B16L43 are seeds 42 and 43 of the release recipe (training text without CodeAlpaca); B16P42 is "
        "the earlier fine-tune whose text includes it. Intervals resample prompts within families and do not cover hosts, days or training seeds. "
        "Not an M5 or MLX result; says nothing about sampling, long contexts or other GPUs.")
HOSTS = {"e": "first", "f": "second", "h": "third", "h2": "third"}
def host(tag): return f"Development host: a rented RTX PRO 6000 Blackwell Server Edition pod (two GPUs, SM120), the {HOSTS[tag]} of three used this evening. "
def lanes(folder, names): return [f"{folder}/lane-{n}-16x32" for n in names if os.path.exists(f"{folder}/lane-{n}-16x32/passes.json")]
def paired(out, folder, base, arms, scope):
    b, a = lanes(folder, base), lanes(folder, arms)
    if len(b) != len(base) or not a: print("skip", out, len(b), len(a)); return
    r = subprocess.run([sys.executable, "/root/tendem-tools/tendem_paired.py", "--base", *b, "--lanes", *a, "--scope", scope, "--out", f"{R}/{out}"],
                       capture_output=True, text=True); print(out, r.stdout.strip()[-700:], r.stderr[-300:])
def rows_by_family(folder):  # first pass of each family -> {family: [output_ids]}
    out = {}
    for part in json.load(open(folder + "/passes.json")):
        if part.get("repeat", 0) == 0: out[part["family"]] = [r["output_ids"] for r in part["rows"]]
    return out
def exact(out, speed, direct, names, scope):
    path = direct + "/lane-ar/passes.json"
    if not os.path.exists(path): print("skip", out); return
    d = json.load(open(path))[0]; ref = [r["output_ids"] for r in d["rows"]]
    report = {"scope": scope, "direct": {"output_tokens": d["output_tokens"], "wall_s": round(d["wall_s"], 1), "tok_s": round(d["output_tokens"] / d["wall_s"], 2)}, "lanes": {}}
    for lane in lanes(speed, names):
        fam = rows_by_family(lane)
        if set(fam) != {"code", "math", "chat"}: continue   # a lane that is still running
        got = fam["code"] + fam["math"] + fam["chat"]; assert len(got) == len(ref), (len(got), len(ref))
        same = [g == r for g, r in zip(got, ref)]; bounds = [0, len(fam["code"]), len(fam["code"]) + len(fam["math"]), len(got)]
        first = [next((i for i, (x, y) in enumerate(zip(g, r)) if x != y), min(len(g), len(r))) for g, r in zip(got, ref)]
        report["lanes"][os.path.basename(lane)] = {"equal_to_direct": sum(same), "requests": len(same),
            "by_family": {f: sum(same[bounds[i]:bounds[i + 1]]) for i, f in enumerate(("code", "math", "chat"))},
            "mean_equal_prefix_tokens": round(sum(first) / len(first), 1)}
    json.dump(report, open(f"{R}/{out}", "w"), indent=1); print(out, {k: (v["equal_to_direct"], v["by_family"]) for k, v in report["lanes"].items()})
def quality(out, folders, scope):
    found = {}
    for tag, folder in folders:
        for lane in sorted(glob.glob(folder + "/lane-*")):
            counts = {}
            for path in sorted(glob.glob(lane + "/samples-*.jsonl")):
                rows = [json.loads(line) for line in open(path)]
                counts[os.path.basename(path)[8:-6]] = {"passed": sum(r["passed"] for r in rows), "problems": len(rows), "output_tokens": sum(len(r["output_ids"]) for r in rows)}
            if counts: found[f"{tag}/{os.path.basename(lane)}"] = counts | {"passed": sum(c["passed"] for c in counts.values()), "problems": sum(c["problems"] for c in counts.values())}
    if found: json.dump({"scope": scope, "lanes": found}, open(f"{R}/{out}", "w"), indent=1); print(out, {k: (v["passed"], v["problems"]) for k, v in found.items()})
A = "200 prompts of the first holdout, the set every earlier drafter was compared on (holdout-ids200.json). "
B = ("200 prompts of the second holdout (release-prompts.ids.json), which no drafter was selected on: 60 MBPP train, 60 GSM8K test from index 500, "
     "80 UltraChat test_sft. ")
paired("release-holdout-a-third-host.json", W + "/results/tree-loss-h2/speed", ("public-a", "public-b"), ARMS, host("h2") + A + "GPU 0 while GPU 1 scored task quality. " + BASE)
paired("release-holdout-a-first-host.json", W + "/results/tree-loss-e/speed", ("public-a", "public-b"), ARMS, host("e") + A + "GPU 0 with GPU 1 idle. " + BASE)
for tag, name in (("", "e"), ("-f", "f"), ("-h", "h")):
    S = f"{W}/results/release{tag}"; D = W + "/results/release/direct-h" if name == "h" else S + "/direct"
    paired(f"release-holdout-b-{HOSTS[name]}-host.json", S + "/speed", ("public-a", "public-b"), ARMS, host(name) + B + BASE)
    exact(f"release-holdout-b-{HOSTS[name]}-host-exact.json", S + "/speed", D, ("public-a", "public-b") + ARMS,
          host(name) + B + "Requests whose 256 output tokens equal direct decoding of the same pack on the same host and GPU the same evening, a diagnostic: the tree route "
          "on this pack is not token-identical to direct decoding with any drafter. `direct` is the direct lane's speed, one pass. " + BASE)
quality("release-quality.json", (("first-host", W + "/results/tree-loss-e/quality"), ("third-host", W + "/results/tree-loss-h2/quality"), ("second-host", W + "/results/release-f/quality")),
        "Task quality at natural answer length (stop token or 1,024 tokens) on rented RTX PRO 6000 development hosts, ax-engine-sglang 0.6.4, public NVFP4 "
        "Qwen 3.8 27B pack, greedy, thinking off: 164 HumanEval, 257 MBPP (sanitized test), first 500 GSM8K test problems. `lane-ar` is direct decoding; "
        "the others are the 16-block 32-node tree with the named drafter. One run per lane and host: the candidate was chosen on the first-host and third-host runs, "
        "and the second-host runs repeat both fine-tunes on another host afterwards. No chat quality check. Not an M5 or MLX result.")
cells = {}
for lane in sorted(glob.glob(W + "/results/joint0/engine/v064-*/lane-*")):
    key = lane.split("/engine/")[1]
    if key.split("/")[0] in ("v064-public", "v064-B16L42", "v064-B16P42"):
        cells[key] = [{"concurrency": p["concurrency"], "tok_s": round(p["output_tokens"] / p["wall_s"], 1), "tokens_per_verify": round(p.get("tokens_per_verify") or 0, 3),
                       "p95_request_s": round(p.get("p95_request_s") or 0, 3)} for p in json.load(open(lane + "/passes.json"))]
if "v064-B16L42/lane-tree32" in cells:
    json.dump({"scope": host("f") + "The lattice tree (`tree32`) and the batched tree (`btree8`) at 1, 4 and 8 concurrent requests on the first holdout's prompts in the "
               "upstream study's order, ax-engine-sglang 0.6.4, public NVFP4 pack, GPU 1, one pass per cell. The public drafter and B16P42 ran about two hours "
               "before B16L42 the same evening; one launch per drafter, so a difference of 1 to 2% between cells is inside launch-to-launch variation. "
               "Not an M5 or MLX result.", "concurrency": cells}, open(R + "/release-concurrency.json", "w"), indent=1)
aba = {}
for lane in sorted(glob.glob(W + "/results/release-f/concurrency/*/lane-*")):
    key = "/".join(lane.split("/")[-2:])
    if os.path.exists(lane + "/passes.json"):
        aba[key] = [{"concurrency": p["concurrency"], "tok_s": round(p["output_tokens"] / p["wall_s"], 1), "tokens_per_verify": round(p.get("tokens_per_verify") or 0, 3),
                     "p95_request_s": round(p.get("p95_request_s") or 0, 3)} for p in json.load(open(lane + "/passes.json"))]
if all(f"{n}/lane-{r}" in aba for n in ("public-a", "B16L42", "public-b") for r in ("tree32", "btree8")):
    json.dump({"scope": host("f") + "One session on GPU 1 with GPU 0 idle or serving one speed lane: the public drafter, B16L42, the public drafter again, each on the lattice "
               "tree (`tree32`) and the batched tree (`btree8`) at 1, 4 and 8 concurrent requests, on the first holdout's prompts in the upstream study's order, "
               "ax-engine-sglang 0.6.4, public NVFP4 pack, one pass per cell. The two public launches bracket the candidate and show the launch-to-launch "
               "variation of a cell. Not an M5 or MLX result; says nothing about sampling or long contexts.", "concurrency": aba},
              open(R + "/release-concurrency-bracketed.json", "w"), indent=1)
packages = {}
for arm in ARMS:
    sums = f"{W}/drafts/{arm}/SHA256SUMS"
    if os.path.exists(sums): packages[arm] = {line.split()[1].lstrip("./"): line.split()[0] for line in open(sums)}
json.dump({"scope": "SHA-256 of the files of each fine-tune's training package on the shared volume. `model.safetensors` is the served and published "
           "file; `config.json` here is the trainer's and is not served: every fine-tune is served with the public drafter's config.json "
           "(sha256 873e3556...).", "packages": packages}, open(R + "/release-packages.json", "w"), indent=1)
print(sorted(os.listdir(R)))
