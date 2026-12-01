# Tendem status: tree term, an AX Quant target pack and engine lanes on RTX PRO 6000

Status record, 2026-11-30, written while the run was still going. It covers three questions asked
on the same rented hosts in one evening: whether a tree-aware loss term improves the drafter, how
a target pack made by AX Quant serves on the tree route, and how the route behaves under
concurrency and where a round's time goes in AX Engine for SGLang. It also
records how the drafter that will be published is prepared. Sections marked *in progress* have no
result yet.

Every number is from rented RTX PRO 6000 Blackwell Server Edition pods (SM120, 96 GB per GPU,
three pods of two GPUs), a development host. The engine is ax-engine-sglang 0.6.4 at `b7812df` on
SGLang 0.5.23; the target is Qwen 3.8 27B; decoding is greedy with thinking off. Unless stated, a
speed is 200 holdout prompts × 256 tokens on the 16-block, 32-node lattice tree at one request.
Nothing here is an M5 or MLX result.

## Summary

| Question | Result |
| --- | --- |
| Tree term in the drafter loss | Not adopted. Against the cross-entropy run of its seed it is 1.8% slower on seed 42 and 2.6% faster on seed 43, inside the spread between seeds. |
| `B16P42` on other hosts | +6.5% and +6.7% over the public drafter on two more hosts of this GPU model (first record: +7.3%). `B16P43` reads +3.6% (first record: +4.3%). |
| AX Quant W4A16 pack, direct decoding | 75.5 tok/s against 57.3 tok/s for the public W4A4 pack: 32% faster. |
| AX Quant W4A16 pack, tree route | 250.9 tok/s against 269.5 tok/s: 6.9% slower. `B16P42` is 5.5% faster than the public drafter on this pack without retraining. |
| AX Quant W4A16 pack, 16-node tree | 3% faster than its 32-node tree with either drafter. With `B16P42` it reads 272.2 tok/s, level with the public pack and public drafter at 32 nodes (ratio 1.010, 0.990 to 1.030). |
| AX Quant pack, task quality | Direct decoding passes 849 of 921 (HumanEval 154, MBPP 217, GSM8K 478); the public pack passes 845. The 16-node tree with `B16P42` passes 845 on it, four fewer than direct on the same pack: the gate is not met there. |
| Quantized output head in the weight-only format | Does not load in this engine: the head's tensors are not found and a round accepts 2.00 tokens. |
| BF16 output head, task quality (direct) | 846 of 921, the same as the quantized head (845): the BF16 head costs speed and buys no task quality. |
| Concurrency 4 and 8, v0.6.4 | `B16P42` stays ahead of the public drafter: +4.6% and +3.5% on the tree, +4.5% and +1.8% on the batched tree. |
| Engine 0.7.0 against 0.6.4 | The same speed: 0.5% slower with the public drafter, 0.9% faster with `B16P42`, and within 2% at four and eight requests. |
| Where a round's time goes | Target verify 17.1 ms, drafter 4.3 ms, of a 24 ms synchronized round. |
| Published drafter | Not published yet. Retrained without the CodeAlpaca prompts; measurement on a second holdout is in progress. |

## Tree term (FR-002)

`training/tendem/dflash2_tree.py` rebuilds the served 32-node tree from a training batch and adds
a bounded surrogate of the count of the target's nodes that fall out of it:
`sigmoid(-(score - threshold) / tau)` per reached position, where the threshold is the score of the
rival path that would take the node's place. `specforge-tree-loss.patch` applies it to SpecForge
`01ee4bd`. `test_dflash2_tree.py` checks the selection against enumeration of every path and
against `tendem_scorer.tree_accept`, the offline replay of the served tree.

A 120-step pilot set the coefficient: with coefficient 8 the rebuilt tree accepted 0.08 more
drafts per block on the steps that saw the same batch as the metrics-only run, cross-entropy rose
by 0.01, and training was stable. The arms are the `B16P42` recipe plus the term (coefficient 8,
`count` surrogate, `shared` rivals), seeds 42 and 43, each paired with the cross-entropy run of its
seed. The rule was fixed before the speeds were read: the term counts as an improvement only if
both seeds are at least 2 points faster than their pairs.

Training curves, on steps with the same batch
([tree-term-training.json](tree-term-training.json)):

| Seed | Greedy accepted drafts, cross-entropy run | Change with the term | Cross-entropy loss change |
| --- | ---: | ---: | ---: |
| 42 | 6.01 | +0.03 | +0.011 |
| 43 | 6.07 | +0.02 | +0.012 |

The term lengthened a run from about 72 to about 88 minutes.

Served speed, one host, one session, in the order public, `B16P42`, `B16PT42`, `B16PT43`,
`B16P43`, public ([tree-term-speed.json](tree-term-speed.json)):

| Drafter | tok/s | Over the public drafter | Code, math, chat tok/s | Tokens per verify |
| --- | ---: | ---: | --- | --- |
| public DFlash2 (before and after: 269.07, 269.05) | 269.1 | | 387.6, 364.9, 188.7 | 9.46, 8.84, 4.40 |
| `B16P42` (seed 42, cross-entropy) | 287.2 | 1.067 (1.046 to 1.090) | 426.9, 400.0, 197.1 | 10.50, 9.74, 4.60 |
| `B16PT42` (seed 42, with the term) | 282.1 | 1.049 (1.027 to 1.071) | 395.2, 404.9, 195.7 | 9.64, 9.87, 4.57 |
| `B16P43` (seed 43, cross-entropy) | 278.7 | 1.036 (1.015 to 1.057) | 396.0, 394.1, 193.2 | 9.66, 9.56, 4.51 |
| `B16PT43` (seed 43, with the term) | 286.0 | 1.063 (1.041 to 1.085) | 409.2, 410.4, 196.8 | 10.03, 9.98, 4.60 |

| Pair | Ratio, term over cross-entropy | Code | Math | Chat |
| --- | ---: | ---: | ---: | ---: |
| seed 42 | 0.982 (0.963 to 1.001) | 0.926 | 1.012 | 0.993 |
| seed 43 | 1.026 (1.005 to 1.048) | 1.033 | 1.041 | 1.018 |

The two pairs disagree in sign: 1.8% slower on seed 42 and 2.6% faster on seed 43, 0.4% on
average. The rule needed +2 points on both seeds, so the term is not adopted. The four arms span
278.7 to 287.2 tok/s, and the term moves a seed by about as much as a seed moves the recipe; most
of that movement is in code (0.926 and 1.033). Math is faster with the term on both seeds (1.2%
and 4.1%), which two seeds do not establish. Intervals resample prompts within families and do not
cover hosts or seeds ([tree-term-pair-42.json](tree-term-pair-42.json),
[tree-term-pair-43.json](tree-term-pair-43.json)).

Half a percent more accepted drafts on teacher-forced training batches did not become a served
gain that two seeds agree on. The term trains rows near the tree's threshold; the rounds that end a chat answer mostly
end on a token outside the 16 candidates, which no path score can accept.

## AX Quant target pack

`ax-quant` 3.1.0 (`11ee6d8`) planned and converted the BF16 source at the revision the public pack
was made from (`e13a4f0`): 496 linears to NVFP4 by RTN, weights only (W4A16), 703 tensors kept,
among them the output head and the embedding ([axq-pack.json](axq-pack.json)). Conversion took
147 seconds on one GPU. The pack is 20 GB and loads through SGLang's compressed-tensors path,
which serves weight-only NVFP4 linears with the FP4 Marlin kernel. The public pack
(`RadixArk/Qwen3.8-27B-NVFP4`) is ModelOpt mixed precision with quantized activations and a
quantized output head.

| Lane | Public pack | AX Quant pack | Ratio |
| --- | ---: | ---: | ---: |
| Direct decoding, tok/s | 57.3 | 75.5 | 1.318 |
| Tree, public drafter, tok/s | 269.5 | 250.9 | 0.931 (0.910 to 0.952) |
| Tree, `B16P42`, tok/s | 286.9 | 264.6 | 0.922 |
| `B16P42` over the public drafter on the pack | 1.065 (1.044 to 1.087) | 1.055 (1.045 to 1.065) | |
| Task quality, direct, of 921 | 845 | 849 | |

Intervals resample prompts within families and do not cover hosts or seeds
([packs-tree-speed.json](packs-tree-speed.json), [axq-pack-drafters.json](axq-pack-drafters.json),
[packs-direct-speed.json](packs-direct-speed.json), [packs-quality.json](packs-quality.json)). The
public pack's 845 was scored on another host of this GPU model
([earlier record](../rtx_pro_6000_tendem_clean/REPORT.md)).

The two packs trade places between the routes. One token at a time the AX Quant pack is a third
faster. A verify round of 32 nodes costs about as much as one direct token on the public pack
(17.1 ms against 17.5 ms) and more than that on the AX Quant pack, so the tree loses its lead
there. Two things differ and this record does not separate them: the BF16 output head, which an
earlier measurement on the public body priced at 8.7% of tree speed, and the weight-only kernel.

**A quantized head does not load.** `axqh_graft.py` quantizes `lm_head.weight` with AX Quant's own
quantizer (relative weight error 9.5%) and stores it under the names of the pack's other linears.
The server reports `Parameter lm_head.weight_packed not found in params_dict`, and the smoke
prompts accept 2.00 tokens per verify, which is a head that was not loaded
([axq-quantized-head.json](axq-quantized-head.json)). `ax-quant plan-cuda` has no switch for the
head, and `convert-cuda` refuses an edited plan. A quantized head in this format therefore needs
work in the engine's loader first.

**A BF16 head buys no task quality.** Direct decoding on the public body with a BF16 head passes
156, 213 and 477 (846); with the quantized head it passes 155, 215 and 475 (845).

**A smaller tree suits the pack.** The fused tree kernels take 16, 32 or 64 nodes, so the sizes 8
and 24 that were planned could not be served. At 16 nodes
([axq-tree16-vs-32.json](axq-tree16-vs-32.json),
[axq-tree16-vs-32-public.json](axq-tree16-vs-32-public.json),
[axq-tree16-drafters.json](axq-tree16-drafters.json),
[tree16-vs-public-pack.json](tree16-vs-public-pack.json)):

| Lane | 32 nodes tok/s | 16 nodes tok/s | Ratio, 16 over 32 | Tokens per verify at 16 nodes (code, math, chat) |
| --- | ---: | ---: | ---: | --- |
| AX Quant pack, public drafter | 250.9 | 258.6 | 1.031 (1.023 to 1.039) | 8.82, 7.71, 3.99 |
| AX Quant pack, `B16P42` | 264.6 | 272.2 | 1.029 (1.021 to 1.036) | 9.47, 8.64, 4.12 |
| Public pack, `B16P42` (one pass at 16 nodes) | 286.9 | 269.2 | 0.938 | 9.45, 8.65, 4.18 |

On the AX Quant pack the 16-node tree accepts fewer tokens per round and is still 3% faster; on
the public pack the same change costs 6%. That is what a verify pass that costs more per node
predicts. `B16P42` keeps its lead over the public drafter at 16 nodes (1.053, 1.042 to 1.064), and
with it the AX Quant pack reaches the public pack's speed with the public drafter (1.010, 0.990 to
1.030). The 16-node lanes ran 60 to 90 minutes after the 32-node lanes they are divided by, on the
same GPU, without a bracket of their own.

**The tree route on the AX Quant pack is four problems short of direct decoding.** At natural
answer length the 16-node tree with `B16P42` passes 154, 214 and 477 (845) and direct decoding of
the same pack passes 154, 217 and 478 (849). The gate asks for no fewer than direct, so this
route does not meet it on this pack as measured. It is one run of each; on the public pack the
same drafter on the 32-node tree passed 850 against 845 ([earlier record](../rtx_pro_6000_tendem_clean/REPORT.md)).

## Engine: concurrency and round time

One pass per cell, GPU 1 of the same pod, public pack ([engine.json](engine.json)):

| Route | Requests | Public drafter tok/s | `B16P42` tok/s | Change |
| --- | ---: | ---: | ---: | ---: |
| lattice tree, 32 nodes | 1 | 274.0 | 289.6 | +5.7% |
| | 4 | 601.6 | 629.4 | +4.6% |
| | 8 | 873.4 | 903.7 | +3.5% |
| batched tree, 8 nodes | 1 | 258.2 | 268.3 | +3.9% |
| | 4 | 784.1 | 819.3 | +4.5% |
| | 8 | 1301.0 | 1324.6 | +1.8% |

These lanes send the prompts in the upstream study's order and are not the 256-token speed lanes
above, so the one-request tree reads 274.0 here and 269.5 there. Each cell is one launch and one
pass; the earlier record put two launches of the public drafter 1.5% apart at eight requests, so
the +1.8% is inside that.

The engine's `axprof` plugin, with synchronized timing on 40 prompts, splits a round of the
one-request tree. It slows the server (236 against 269 tok/s) and is a breakdown, not a speed:

| Phase | Public drafter, ms | `B16P42`, ms |
| --- | ---: | ---: |
| Target verify forward (32 nodes) | 17.16 | 17.10 |
| Drafter forward | 4.30 | 4.24 |
| Round | 24.69 | 24.05 |

The drafter is about 17% of a round and the target's verify pass about 70%. A faster drafter can
return at most the first share.

Engine 0.7.0 (`65aba6e`) against 0.6.4, each in its own environment with the same SGLang, PyTorch
and FlashInfer versions, one session on the same GPU in the order 0.6.4 public, 0.7.0 public,
0.6.4 `B16P42`, 0.7.0 `B16P42`, 0.6.4 public ([engine-versions.json](engine-versions.json),
[engine-versions-B16P42.json](engine-versions-B16P42.json)):

| Drafter | 0.6.4 tok/s | 0.7.0 tok/s | Ratio |
| --- | ---: | ---: | ---: |
| public DFlash2 (0.6.4 before and after: 273.0, 273.8) | 273.4 | 272.0 | 0.995 (0.993 to 0.996) |
| `B16P42` | 288.5 | 291.0 | 1.009 (1.007 to 1.010) |

| Route, 0.7.0 | Requests | Public drafter tok/s | `B16P42` tok/s | Change |
| --- | ---: | ---: | ---: | ---: |
| lattice tree, 32 nodes | 1 | 273.0 | 290.7 | +6.5% |
| | 4 | 602.2 | 630.7 | +4.7% |
| | 8 | 870.5 | 914.0 | +5.0% |
| batched tree, 8 nodes | 1 | 258.8 | 272.0 | +5.1% |
| | 4 | 799.9 | 827.1 | +3.4% |
| | 8 | 1308.7 | 1331.7 | +1.8% |

The two versions accept the same tokens per verify and differ by less than 1% in speed at one
request and less than 2% at four and eight. The drafter's lead carries over.

One thing in these lanes is not explained. With the public drafter this session on GPU 1 accepts
9.58, 9.23 and 4.39 tokens per verify (code, math, chat) and reads 273.4 tok/s; the sessions on
GPU 0 of this host and of another accept 9.46, 8.84 and 4.40 and read 269.5 and 269.1, from launch
records that differ only in the port. Ratios here are taken inside one session for that reason.

## The drafter that will be published

No weights are published yet. Three things were changed before any are:

- **Training text without CodeAlpaca.** `regen-pilot.jsonl`, the text behind `B16P42`, takes
  4,006 of its 18,000 prompts from CodeAlpaca-20k. Its source repository carries a CC BY-NC 4.0
  data licence, while its Hugging Face mirror says CC BY 4.0. A drafter published under
  Apache-2.0 is trained without those prompts. `training/tendem/release_corpus.py` keeps the other
  13,994 rows and fills up to 18,000 from a second file of the same generator: UltraChat 8,712,
  Magicoder Evol-Instruct 4,781, GSM8K train 4,507 rows
  ([release-corpus-manifest.json](release-corpus-manifest.json)). The arms are `B16L42` and
  `B16L43`: the `B16P42` recipe on that text, without the tree term.
- **A second holdout for the headline number.** `B16P42` is the best of eight fine-tunes on the
  first holdout, so its +7.3% is an optimistic estimate. `tendem_prompts.py --code-set mbpp
  --math-split test --math-skip 500 --chat-split test_sft` builds 200 prompts that no drafter was
  selected on: 60 MBPP train problems (the quality score uses the sanitized test split), 60 GSM8K
  test problems after the 500 the quality score uses, 80 UltraChat test first turns. From a pool
  of 245, five prompts that share half of their 5-word shingles with a training prompt were
  removed; none of the 200 is in a training file or in the scorers' fitting set
  ([release-prompts.overlap.json](release-prompts.overlap.json),
  [release-prompts.ids.json](release-prompts.ids.json)). The set was fixed before any lane was run
  on it.
- **A paired interval.** `tendem_paired.py` pairs each prompt's request time under two drafters
  and resamples prompts within families.

Speed on both holdouts, task quality of the candidate, and the upload: *in progress*.

## What this record does not show

A chat quality check, sampling, long contexts, other targets or GPUs, vLLM or an upstream SGLang
wheel, more than two seeds of a recipe, the tree term with another coefficient or with gradients
to the rival paths, an AX Quant pack with quantized activations, and any MLX or M5 result.
