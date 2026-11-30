# Tendem v2 on CUDA: first measurements on RTX PRO 6000

Tendem v2 starts from the public DFlash2 drafter that ax-engine-sglang serves, and asks which of
four levers makes the served Qwen 3.8 27B route faster: a learned path scorer, longer draft
blocks, more tree nodes, or retraining the drafter for the conditions it is served under. The
first three were measured without training and did not pay. Retraining did.

A [later record](../rtx_pro_6000_tendem_clean/REPORT.md) scores the answers of this drafter on
HumanEval, MBPP and GSM8K against direct decoding, repeats the training through a recorded pipeline,
and measures a route that reproduces direct decoding.

## Result

One epoch of fine-tuning on 18,000 conversations answered by the served target made the 16-block,
32-node lattice tree 5.6% faster at one request than the public drafter, on 200 holdout prompts:

| Family | Public DFlash2 tok/s | Fine-tuned `ft-b16-a` tok/s | Change | Tokens per verify, public → fine-tuned |
| --- | ---: | ---: | ---: | ---: |
| code (60) | 379.1 | 424.8 | +12.1% | 9.19 → 10.39 |
| math (60) | 375.8 | 405.2 | +7.8% | 9.07 → 9.82 |
| chat (80) | 188.9 | 193.7 | +2.5% | 4.39 → 4.51 |
| all | 269.8 | 284.8 | +5.6% | |

Each cell is the mean of repeated passes in one server launch per drafter, run as A-B-A: the
public drafter three times, the fine-tuned drafter twice, the public drafter twice more. Repeats
of a lane agree within 0.3% (public: 269.7, 269.7, 269.8, then 269.8, 269.9 tok/s), and the public
drafter's two launches produced identical output ids on 200 of 200 prompts.

The fine-tuned weights are not in this repository. Their SHA-256 is
`acf5cfe3de41933fb47b73709002459687243d4bb7f0aa9abdcf91d532c12c54`; they were served with the
public `config.json`, so only the tensors differ.

## Exact output

No speculative route on this target reproduces direct decoding token for token, including the
public drafter. Against direct decoding (`lane-ar`), every tree, batched-tree and replay lane
matches 13 to 20 of 200 requests exactly, almost all of them code; chat matches 0 of 80. The
fine-tuned drafter matches 14 of 200, the public drafter on the same tree 16. The upstream report
for this host records the same (15 to 21 of 200 at C4) and attributes it to NVFP4 GEMM shapes
changing near-tie decisions. That attribution has not been checked here. No CUDA route in this
table emits the greedy stream of direct decoding. The count is a diagnostic: a drafter is accepted
on task quality against direct decoding, which this study did not measure and the later record does.

Against the public drafter on the same tree, the fine-tuned drafter matches 21 of 200 (code 18,
math 3, chat 0). A different drafter changes which tree is verified, so the committed tokens can
drift the same way. This study did not judge whether the fine-tuned outputs are as good as the
public ones beyond this count; the later record does, on three task sets.

## Levers that did not pay

**Learned path scorer: dropped.** A score table of the plugin's own shape `(position, parent,
child)` was fitted on 124,023 recorded rounds from 804 fitting prompts and replayed on 28,410
holdout rounds, so the kernels would not change. At 32 nodes on the tree16 route's anchors:

| Scorer | Tokens per round | Ratio to shipped |
| --- | ---: | ---: |
| shipped temperature 1.55 | 6.595 | 1.000 |
| refitted temperature 1.65 | 6.603 | 1.001 |
| per-depth temperature and tail bias | 6.592 | 1.000 |
| residual MLP | 6.658 | 1.010 (request-bootstrap lower bound 1.007) |
| residual MLP with accept history | 6.659 | 1.010 |
| oracle over the same top-16 candidates | 8.418 | 1.276 |

The best family is chat at 1.012. Every family, lane and node count is under the 2% kill
criterion. [Report](scorer-report-v0.json).

**Where a 32-node round ends** (code / math / chat / all): the true token is outside the top-16
candidates in 30% / 21% / 46% / 37% of rounds; it is a candidate the tree did not select in 37% /
61% / 53% / 52%; the block runs out in 34% / 18% / 0.5% / 11%.

**Longer blocks and more nodes with the public drafter** (tok/s, one pass per lane):

| Block × nodes | code | math | chat | all |
| --- | ---: | ---: | ---: | ---: |
| 16 × 32 | 377.8 | 374.6 | 188.2 | 268.8 |
| 24 × 32 | 392.0 | 361.5 | 180.3 | 262.2 |
| 32 × 32 | 385.6 | 344.8 | 180.3 | 258.6 |
| 16 × 64 | 349.6 | 326.2 | 166.4 | 239.2 |
| 24 × 64 | 337.6 | 319.9 | 159.8 | 231.0 |
| 32 × 64 | 314.0 | 296.3 | 155.6 | 220.3 |

The public drafter was trained on 8-token blocks. Lengthening the block raised code tokens per
verify only from 9.19 to 9.50 and lowered math and chat. Sixty-four nodes add tokens per verify
(+13% on code) and lose throughput (-7%).

## Route costs with the public drafter

| Route | C1 | C2 | C4 | C8 |
| --- | ---: | ---: | ---: | ---: |
| direct | 57.3 | | | |
| tree16 | 258.4 | | | |
| tree32 | 269.2 | | | |
| btree4 | 257.8 | 449.4 | 794.2 | 873.9 |
| btree8 | 258.6 | 448.9 | 781.2 | 1296.4 |
| replay8 code / math / chat | 230.8 / 245.0 / 137.8 | 448.7 / 452.0 / 255.0 | 847.6 / 836.1 / 480.6 | 1361.1 / 1395.0 / 863.3 |
| replay16 code / math / chat | 311.0 / 292.0 / 133.1 | 590.8 / 544.6 / 249.6 | 1002.3 / 980.2 / 476.5 | 1714.4 / 1503.6 / 773.8 |

At eight requests, chat is 11.5% faster with replay8 than replay16 and code is 26% faster with
replay16, so a per-request width choice has room under load. That planner is not built. The
upstream `tree64` lane did not start in this run and is covered by 16 × 64 above.

## Conditions

- Serving and measurement: one RTX PRO 6000 Server Edition (SM120, 96 GB), a rented development
  host. SGLang 0.5.23, ax-engine-sglang 0.6.4 ([`b7812df`](https://github.com/defai-digital/ax-engine-sglang/commit/b7812dffb083b867db443cbf3f4addc541ee9bbc)), PyTorch 2.14.1+cu130, FlashInfer 0.7.2,
  FlashInfer CUTLASS FP4 GEMM, FP8 KV, radix cache off.
- Target: Qwen 3.8 27B NVFP4 pack. Public drafter `model.safetensors` SHA-256
  `67fc76d68dc5a9415511a4f394ef744d67510cd20e93b37cc2cc7d28e4bab65c`.
- Holdout: the 200-prompt mix of the upstream tree-width study (60 HumanEval, 60 GSM8K test, 80
  chat), token-id SHA-256 `b5f8921e0b1d7be028699b5dd43ddb5e6b0b1d80b3cb6926910c56d6045623c3`.
  The receipt hashes the JSON serialization of the prompt list. Greedy, thinking off, 256 output tokens
  with EOS ignored, one request.
- Scorer fitting set: 804 prompts disjoint from the holdout (`tendem_prompts.py`), SHA-256
  `2e2d68c3…a414a94b5`.
- Training data: 18,000 prompts (UltraChat 8,000, GSM8K train 4,000, CodeAlpaca 4,000, Magicoder
  Evol-Instruct 2,000), none of which appears in the holdout, answered by the NVFP4 pack at
  temperature 0 with thinking off and at most 1,024 tokens (`regen-pilot.jsonl` SHA-256
  `48d92517…48adecb5`).
- Training: SpecForge `01ee4bd` (MIT), DFlash2 objective with the strict top-16 selector term,
  one BF16 capture server and one trainer rank on two RTX PRO 6000 GPUs. Warm start from the public
  weights converted with `scripts/convert_legacy_checkpoint.py`, block 16, sequence length 2,048,
  16 conversations per step, 1,125 steps (one epoch), learning rate 5e-5 cosine with 5% warm-up,
  exponential position weighting γ = 7. 72 minutes. `specforge export --converter sglang` wrote
  the same 81 tensors, shapes and dtypes as the public file. Config:
  [`training/tendem/tendem-ft.yaml`](../../training/tendem/tendem-ft.yaml) is the B300 variant.
  The recorded RTX settings differ in `training.batch_size=4`, `training.accumulation_steps=4`,
  `training.loss.execution.chunk_size=256`, and `training.lr_scheduler=cosine`.
  The original draft-architecture YAML, exact resolved RTX training config, and full digests
  for the regenerated training set and scorer fitting set are absent from the public receipts.
  Those inputs are needed to reproduce the training run.

## What this does not show

- Concurrency above one request with the fine-tuned drafter, sampling, long contexts, or other
  targets.
- That the gain survives more data or longer training; one epoch on 18,000 conversations is about
  2% of the public drafter's training data.
- M5 or MLX behaviour. These are development-host CUDA numbers.
- Whether the outputs that differ from direct decoding are near-ties or errors.

## Receipts

- [`summary-direct.json`](summary-direct.json): every lane's rate per family and exact matches
  against direct decoding, with output-id digests.
- [`summary-stock.json`](summary-stock.json): the fine-tuned drafter and the second public launch
  against the first public launch.
- [`scorer-report-v0.json`](scorer-report-v0.json): the path scorer fit and replay.

Scripts, run from an ax-engine-sglang 0.6.4 checkout (`--source`):
`benchmarks/sglang/tendem_prompts.py`, `tendem_scorer.py`, `tendem_block_study.py`,
`tendem_summary.py`. Data and training: `training/tendem/regen.sh`, `train-arm.sh`.
