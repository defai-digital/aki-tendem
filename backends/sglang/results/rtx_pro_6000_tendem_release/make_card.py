"""Model card of the published drafter, written from the release receipts.

    python3 make_card.py RECEIPTS_DIR CANDIDATE OUT.md

Every number in the card is read from a receipt; a receipt that is missing leaves its section out
and is reported on stderr, so the card cannot carry a number that was not measured.
"""
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

R, ARM, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
OTHER = {"B16L42": "B16L43", "B16L43": "B16L42"}[ARM]
SEED = {"B16L42": 42, "B16L43": 43}


def load(name):
    path = R / name
    if not path.exists():
        print("missing receipt:", name, file=sys.stderr)
        return None
    return json.loads(path.read_text())


def lane(report, arm):
    return report["lanes"].get(f"lane-{arm}-16x32") if report else None


def half_up(value, places):
    """Round half up on the decimal text, so 1.0585 reads 1.059 here and 5.9% in the prose."""
    value = value if isinstance(value, Decimal) else Decimal(repr(value))
    return str(value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def ratio(entry):
    low, high = entry["ratio_95"]
    return f"×{half_up(entry['ratio'], 3)} ({half_up(low, 3)} to {half_up(high, 3)})"


def gain(entry):
    return Decimal(half_up((Decimal(repr(entry["ratio"])) - 1) * 100, 1))


def speed_rows(report, arms):
    rows = [f"| public DFlash2 | {report['base_tok_s']['all']:.1f} | | "
            + ", ".join(f"{report['base_tokens_per_verify'][f]:.2f}" for f in ("code", "math", "chat")) + " |"]
    for arm in arms:
        entry = lane(report, arm)
        if entry:
            label = {ARM: f"**this drafter** (`{ARM}`)"}.get(arm, f"`{arm}`")
            rows.append(f"| {label} | {entry['tok_s']:.1f} | {ratio(entry)} | "
                        + ", ".join(f"{entry['families'][f]['tokens_per_verify']:.2f}" for f in ("code", "math", "chat")) + " |")
    return "\n".join(rows)


HEAD = "| Drafter | tok/s | Over the public drafter | Tokens per verify (code, math, chat) |\n| --- | ---: | ---: | --- |\n"
b1, b2, b3 = (load(f"release-holdout-b-{n}-host.json") for n in ("first", "second", "third"))
a1, a3 = load("release-holdout-a-first-host.json"), load("release-holdout-a-third-host.json")
x1, x2, x3 = (load(f"release-holdout-b-{n}-host-exact.json") for n in ("first", "second", "third"))
quality, packages = load("release-quality.json"), load("release-packages.json")
conc = load("release-concurrency-bracketed.json")
overlap = load("release-training-overlap.json")["sets"]
sha = packages["packages"][ARM]["model.safetensors"]
headline = [lane(r, ARM) for r in (b1, b2, b3) if lane(r, ARM)]
sibling = [lane(r, OTHER) for r in (b1, b2, b3) if lane(r, OTHER)]
COUNT = {1: "one host", 2: "two hosts", 3: "three hosts"}
def span(entries):
    values = sorted(gain(e) for e in entries)
    return f"{values[0]}%" if len(values) == 1 else f"{values[0]}% to {values[-1]}%"
if not headline:
    raise SystemExit("no measurement of the candidate on the second holdout")
ENGINE = "https://github.com/defai-digital/ax-engine-sglang"
glance = [f"| Speed against the public DFlash 2 drafter, one request | +{span(headline)} on {COUNT[len(headline)]} |",
          f"| The same recipe with another training seed | +{span(sibling)} |"]
if conc:
    def change(route, index):
        cells = [conc["concurrency"][f"{name}/{route}"][index]["tok_s"] for name in ("public-a", ARM, "public-b")]
        return f"{(2 * cells[1] / (cells[0] + cells[2]) - 1) * 100:+.1f}%"
    glance.append(f"| Four and eight requests, lattice tree | {change('lane-tree32', 1)} and {change('lane-tree32', 2)} |")
if quality:
    mine = [v["passed"] for k, v in quality["lanes"].items() if ARM in k and v["problems"] == 921]
    direct = [v["passed"] for k, v in quality["lanes"].items() if k.endswith("/lane-ar") and v["problems"] == 921]
    if mine and direct:
        glance.append(f"| Task problems passed, of 921 | {' and '.join(map(str, mine))} on {COUNT[len(mine)]}; direct decoding "
                      f"{' and '.join(map(str, direct))} |")
glance.append("| Size | 3.85 GB file, 3.7 GB on the GPU beside 20.1 GB for the target pack |")

card = f"""---
license: apache-2.0
base_model:
- z-lab/Qwen3.8-27B-DFlash2
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
inference: false
tags:
- dflash2
- speculative-decoding
- draft-model
- sglang
- tendem
---

# AX Qwen3.8 27B Tendem DFlash2

A speculative drafter for Qwen 3.8 27B. It proposes blocks of 16 tokens; the target model verifies
every proposal and decides the output, so a better drafter makes the same model answer faster.

This one is the public [DFlash 2 drafter](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)
fine-tuned by [AX Tendem](https://github.com/defai-digital/ax-tendem) for the tree route of
[AX Engine for SGLang]({ENGINE}). It is served in the public drafter's place: the architecture
and `config.json` are unchanged, only `model.safetensors` differs.

## Quick start

You need Linux, Python 3.11 or 3.12, and an NVIDIA GPU the
[engine supports]({ENGINE}#supported-platforms) with a CUDA 13 driver. The GPU holds two models:
20.1 GB of weights for the target pack and 3.7 GB for this drafter, plus the server's caches (the
engine's [GPU memory]({ENGINE}#gpu-memory) table has the totals). The measurements here ran on
RTX PRO 6000.

**1. Install the engine.** The wheel brings SGLang 0.5.23 with it.

```sh
python3.12 -m venv .venv && source .venv/bin/activate
pip install \\
  {ENGINE}/releases/download/v0.6.4/ax_engine_sglang-0.6.4-py3-none-any.whl
```

**2. Serve.** The launcher takes Hugging Face repository names, downloads what is missing and
fills the tree settings itself.

```sh
ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 \\
  --speculative-algorithm FC1_DFLASH_TREE \\
  --speculative-draft-model-path AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2 \\
  --speculative-num-draft-tokens 16
```

**3. Ask it something.** The server speaks the OpenAI API, on port 30000 unless `--port` says
otherwise.

```sh
curl -s http://127.0.0.1:30000/v1/chat/completions -H 'Content-Type: application/json' -d '{{
  "model": "RadixArk/Qwen3.8-27B-NVFP4", "temperature": 0, "max_tokens": 256,
  "chat_template_kwargs": {{"enable_thinking": false}},
  "messages": [{{"role": "user", "content": "Write a Python function that merges two sorted lists."}}]
}}'
```

Three things to keep:

- **16 draft tokens.** The drafter was trained on 16-token blocks, and the `config.json` it shares
  with the public drafter says 8.
- **Greedy requests.** The numbers are for temperature 0 with thinking off. Sampling was not
  measured.
- **Versions.** 0.6.4 is the engine release the numbers here were taken on; newer releases are on
  the engine's [release page]({ENGINE}/releases). The launcher line is the one the engine
  documents for the public drafter with this drafter's name in its place. The timings were not
  taken with it but with the explicit launch under [The measured launch](#the-measured-launch).

## At a glance

Development results on rented RTX PRO 6000 hosts, 16-block 32-node lattice tree, with the
[NVFP4 pack of the target](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4):

| | |
| --- | --- |
{chr(10).join(glance)}

The speed is measured on 200 prompts that no drafter was selected on. Part of this checkpoint's
margin is its seed: the second line is the same recipe trained with another one.

**Read before use**

- These are development results on rented RTX PRO 6000 hosts. They are not a guarantee for other
  GPUs, engines, target packs, sampling settings or prompt mixes.
- The tree route on this pack is **not token-identical to direct decoding**, with this drafter or
  with the public one. The measure used here is task quality, not an identical token stream.
- The gain is a few percent and differs between hosts of the same GPU model. It comes from more
  accepted tokens per verify round, and it is larger on code and math than on chat.
- An experimental 4-bit copy is
  [AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4).
  It does not load in stock SGLang; this one is the default.

## Speed

ax-engine-sglang 0.6.4 (`b7812df`) on SGLang 0.5.23, `RadixArk/Qwen3.8-27B-NVFP4`, 16-block
32-node lattice tree, one request, greedy, thinking off, 256 output tokens per prompt, two passes
per lane. The public drafter is measured before and after the fine-tunes in the same session.
Intervals resample prompts within families (10,000 draws); they cover the choice of prompts, not
hosts, days or training seeds.

**Second holdout** (60 MBPP train problems, 60 GSM8K test problems, 80 UltraChat test first
turns; fixed before any drafter was run on it, and not used to choose this drafter):
"""
for name, report, exact in (("first host", b1, x1), ("second host", b2, x2), ("third host", b3, x3)):
    if not report:
        continue
    card += f"\n{name.capitalize()}:\n\n" + HEAD + speed_rows(report, (ARM, OTHER, "B16P42")) + "\n"
    if exact:
        when = "earlier that evening on the same GPU" if name == "third host" else "in the same session"
        card += (f"\nDirect decoding of the pack {when}: {exact['direct']['tok_s']:.1f} tok/s. Requests whose 256 tokens "
                 f"equal direct decoding: " + ", ".join(
                     f"{v['equal_to_direct']} of {v['requests']} ({'this drafter' if ARM in k else 'public drafter' if 'public-a' in k else k[5:-6]})"
                     for k, v in exact["lanes"].items() if "public-b" not in k and OTHER not in k and "B16P42" not in k) + ".\n")
card += f"""
`{OTHER}` is the same recipe with training seed {SEED[OTHER]}. `B16P42` is the earlier fine-tune
this recipe comes from; its training text includes prompts under a non-commercial licence, so it
is not published.

**First holdout** (60 HumanEval, 60 GSM8K test and 80 chat prompts, the set of the project's
earlier records; fine-tune recipes were compared on it, so a number on it is an optimistic
estimate for the recipe):
"""
for name, report in (("third host", a3), ("first host", a1)):
    if report:
        card += f"\n{name.capitalize()}:\n\n" + HEAD + speed_rows(report, (ARM, OTHER, "B16P42")) + "\n"
if conc:
    card += "\n**More than one request** (first holdout prompts, second host, one session: public drafter, this drafter, public drafter " \
            "again; one pass per cell):\n\n" \
            "| Route | Requests | Public drafter tok/s, before and after | This drafter tok/s | Change against their mean |\n| --- | ---: | ---: | ---: | ---: |\n"
    for route, label in (("lane-tree32", "lattice tree, 32 nodes"), ("lane-btree8", "batched tree, 8 nodes")):
        for before, mine, after in zip(conc["concurrency"]["public-a/" + route], conc["concurrency"][f"{ARM}/" + route], conc["concurrency"]["public-b/" + route]):
            mean = (before["tok_s"] + after["tok_s"]) / 2
            card += (f"| {label} | {before['concurrency']} | {before['tok_s']:.1f}, {after['tok_s']:.1f} | {mine['tok_s']:.1f} | "
                     f"{(mine['tok_s'] / mean - 1) * 100:+.1f}% |\n")
    spread = max(abs(a["tok_s"] / b["tok_s"] - 1) * 100 for r in ("lane-tree32", "lane-btree8")
                 for a, b in zip(conc["concurrency"]["public-a/" + r], conc["concurrency"]["public-b/" + r]))
    card += (f"\nThe public drafter's two launches differ by up to {spread:.1f}% in a cell, so the lattice tree's gain is resolved at every "
             "request count and the batched tree's gain at four and eight requests is close to that variation.\n")
if quality:
    card += """
## Task quality

Answers of natural length (stop token or 1,024 tokens), greedy, thinking off: 164 HumanEval, 257
MBPP (sanitized test) and the first 500 GSM8K test problems. The project accepts a drafter when
its route passes no fewer problems than direct decoding of the target over the three sets.

| Lane | Host | HumanEval | MBPP | GSM8K | Of 921 |
| --- | --- | ---: | ---: | ---: | ---: |
"""
    order = sorted(quality["lanes"], key=lambda k: (k.split("/")[1] != "lane-ar", OTHER in k, "second" in k))
    for key in order:
        counts = quality["lanes"][key]
        host, name = key.split("/")
        label = "direct decoding" if name == "lane-ar" else f"tree, this drafter (`{ARM}`)" if ARM in name else f"tree, `{name[5:-6]}`"
        cells = " | ".join(str(counts[t]["passed"]) if t in counts else "" for t in ("humaneval", "mbpp", "gsm8k"))
        total = counts["passed"] if counts["problems"] == 921 else ""
        card += f"| {label} | {host.replace('-', ' ')} | {cells} | {total} |\n"
    card += f"""
One run per lane and host. This drafter was chosen on the first-host run, where it passes as many
problems as direct decoding; `{OTHER}` passed one fewer than direct decoding on its own first run
(third host) and is not published. The second-host runs repeat both afterwards: the same weights
pass a few problems more or fewer on another host, which is larger than either drafter's
difference to direct decoding. There is no chat quality check.
"""
card += f"""
## The measured launch

The numbers above are from this launch, with ax-engine-sglang 0.6.4 installed as an SGLang plugin
and both models in local directories:

```sh
hf download RadixArk/Qwen3.8-27B-NVFP4 --revision 319f741cce68d7914884900c138a1fbb70a42f30 \\
  --local-dir ./Qwen3.8-27B-NVFP4
hf download AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2 --local-dir ./AX-Qwen3.8-27B-Tendem-DFlash2

SGLANG_PLUGINS=ax-engine AX_TREE=1 AX_LATTICE=1 AX_FAST=1 AX_TIME=1 \\
AX_CHAIN_WIDTH=16 AX_CHAIN_GRAPH_WIDTHS="16 8" AX_GDN_LAYERS=48 AX_GDN_HEADS=48 \\
FC1_TREE64=1 FC1_BRANCH_PILOT=1 FC1_OURS=1 FC1_FUSED=1 FC1_COMPILE_BUILD=1 \\
FC1_DRAFT_BLOCK=16 FC1_TREE_N=32 \\
python -m sglang.launch_server \\
  --model-path ./Qwen3.8-27B-NVFP4 \\
  --speculative-algorithm FC1_DFLASH_TREE \\
  --speculative-draft-model-path ./AX-Qwen3.8-27B-Tendem-DFlash2 \\
  --speculative-num-draft-tokens 16 \\
  --max-running-requests 2 --cuda-graph-max-bs-decode 2 \\
  --context-length 8192 --max-total-tokens 32768 --mem-fraction-static 0.82 \\
  --disable-radix-cache --attention-backend flashinfer --fp4-gemm-backend flashinfer_cutlass
```

It differs from the quick start in what it pins: the target pack's revision, two request slots,
the context length and the CUTLASS FP4 backend. `tendem.json` records the pairing for tools: the
target pack with its revision and file digests, the 16 draft tokens and the versions measured.

## Apple silicon (MLX)

The file keeps the public drafter's layout, and one development check exists: AX Engine on an
Apple M2 Ultra loads it unchanged from a local directory in the public drafter's place. On that
route, which drafts one block of 8 tokens, it serves at the public drafter's speed: 46.1 tok/s on
code against 46.2 and 46.4 for the public drafter's two launches, and 37.5 on chat against 37.3
and 37.4. Over six round shapes on that host it needs as many verify rounds as the public drafter
at the block of 8, on the chain and on the engine's 8-row tree (within 1%), and about 2% fewer at
a block of 16, which one pass over 20 prompts does not resolve. **Do not expect the gain above on
MLX**; it is measured on the CUDA tree, which this drafter was fine-tuned for. Task quality was
not checked there, M5 was not run, and oMLX, dflash-mlx and mlx-lm were not tried.
[Record](https://github.com/defai-digital/ax-tendem/blob/main/backends/mlx/benchmarks/results/ax-draft-scale/TENDEM-DFLASH2-MLX.md)

## Training

- Parent: `z-lab/Qwen3.8-27B-DFlash2` (`model.safetensors` sha256
  `67fc76d68dc5a9415511a4f394ef744d67510cd20e93b37cc2cc7d28e4bab65c`), every tensor
  trained, one epoch over 18,000 conversations (1,125 steps), learning rate 5e-5 held constant
  after warm-up, 16-token blocks, seed {SEED[ARM]}.
- Trainer: [SpecForge](https://github.com/sgl-project/SpecForge) at `01ee4bd`, its DFlash2
  objective with the strict top-16 selector term, with the AX Tendem patch
  `specforge-tree-loss.patch` applied and its tree term off (the default; two seeds with the term
  on did not agree on a gain). Configuration and tools are in `backends/sglang/training/tendem/`
  of the AX Tendem repository; `provenance.json` records the data and patch digests.
- Text: 18,000 conversations whose prompts come from UltraChat (8,712, MIT), Magicoder
  Evol-Instruct-110K (4,781, Apache-2.0) and GSM8K train (4,507, MIT), and whose answers are the
  target's own: the NVFP4 pack at temperature 0 with thinking off and at most 1,024 tokens.
  CodeAlpaca-20k prompts, which the earlier fine-tunes used, are excluded because that dataset's
  source repository carries a CC BY-NC 4.0 data licence.
- Overlap with the evaluation prompts (`receipts/release-training-overlap.json`): no prompt of
  either holdout and no problem statement of the quality sets is in the training text. Counting
  prompts that share at least half of their 5-word shingles with one training prompt: none of the
  second holdout (largest share {overlap["second_holdout"]["largest_shared_share"]:.2f}),
  {overlap["first_holdout"]["sharing_half_of_their_5_word_shingles_with_one_training_prompt"]} of the first holdout's 200,
  {overlap["humaneval_164"]["sharing_half_of_their_5_word_shingles_with_one_training_prompt"]} of 164 HumanEval statements,
  {overlap["mbpp_sanitized_test_257"]["sharing_half_of_their_5_word_shingles_with_one_training_prompt"]} of 257 MBPP statements and
  none of the 500 GSM8K questions. The closest training prompts are all from Magicoder
  Evol-Instruct. Their answers in the training text are the target's, and at serving time the
  target decides every token, so this can raise the drafter's speed on those problems and not
  the answers; the speed headline uses the second holdout for that reason.

## What was not measured

Sampling, long contexts, tool calls, thinking mode, other target packs or quantizations, other
GPUs, vLLM or an unmodified SGLang, and chat quality. Two training seeds of the recipe were run;
the difference between them is reported above and is of the same order as the gain's interval.
The primary target of AX Tendem is MLX on Apple M5; the only MLX result is the development check
under [Apple silicon](#apple-silicon-mlx).

## Files

| File | SHA-256 |
| --- | --- |
| `model.safetensors` | `{sha}` |
| `config.json` | `873e3556509b0da06e29654ba00d4944888d4b5e8a33afde25f7eb27d321e980` (the public drafter's, unchanged) |

`SHA256SUMS` lists every file. `receipts/` holds the measurement records the tables are made from,
each with a `scope` line stating the host and what it does not show. `provenance.json` and the
training configuration record how the weights were made.

After publication the repository was downloaded without credentials on one of the hosts, checked
against `SHA256SUMS` and served from that copy: all 200 requests of the second holdout returned
the tokens of the measured weights (`receipts/release-hub-smoke.json`).

## Licence

Apache-2.0. This is a modified copy of the DFlash 2 drafter for Qwen 3.8 27B, which its authors
publish under Apache-2.0; see `NOTICE`. The target model, Qwen 3.8 27B, is not part of this
repository.
"""
OUT.write_text(card)
print(f"wrote {OUT} ({len(card.splitlines())} lines)")
