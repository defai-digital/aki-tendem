# Tendem v2 on CUDA: task quality, the exact route, and what the training text decides

The [first CUDA record](../rtx_pro_6000_tendem_v2/REPORT.md) found a block-16 fine-tune of the public
DFlash2 drafter 5.6% faster on the lattice tree, with no judgement of its answers and with training
text of thin provenance. This record repeats the work from the public weights with recorded data,
scores the answers, and measures a route that reproduces direct decoding.

A drafter is accepted on task quality: on the same prompts the route must pass the task checks as
often as direct decoding of the target, and its speed is compared with the public drafter on the
same route, host and prompts. A token stream identical to direct decoding is reported as a
diagnostic.

## Result

On the 16-block, 32-node lattice tree, one request at a time, 200 holdout prompts × 256 tokens
(tok/s; tokens per verify in brackets):

| Drafter | Training text, token loss | code (60) | math (60) | chat (80) | all | vs public |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| public DFlash2 | | 378.8 (9.19) | 375.4 (9.07) | 188.8 (4.39) | 269.5 | |
| `B16U42` | clean corpus, cross-entropy | 399.7 (9.74) | 399.6 (9.71) | 191.8 (4.48) | 278.8 | +3.4% |
| `B16LD42-b2` | clean corpus, LK-λ with D-PACE weights | 418.7 (10.25) | 405.5 (9.82) | 194.7 (4.54) | 284.9 | +5.8% |
| `ft-b16-a` (first record) | stock-route text, cross-entropy | 424.7 (10.39) | 405.6 (9.82) | 193.8 (4.51) | 284.9 | +5.6% |
| `B16P42` | stock-route text, cross-entropy | 424.3 (10.37) | 402.1 (9.78) | 199.1 (4.64) | 288.9 | +7.3% |

Each fine-tune is two passes in one launch, compared with the public launches before and after it:
269.8 and 269.6 tok/s around `B16U42` and `ft-b16-a`, 269.1 and 269.5 around `B16P42` and
`B16LD42-b2`. The public row is the mean of those four launches; their eight passes span 269.0 to
269.9. All fine-tunes are one epoch at block 16 from the public weights, one seed each, served under
the public `config.json`.

Task quality on answers of natural length (to the stop token, at most 1,024 tokens): passes out of
164 HumanEval, 257 MBPP and 500 GSM8K problems, and the pass-rate difference to direct decoding over
all 921 with its one-sided 95% lower bound, in percentage points. Host A is the one-GPU pod, host B
the four-GPU pod.

| Lane | Host | HumanEval | MBPP | GSM8K | Difference, lower bound |
| --- | --- | ---: | ---: | ---: | ---: |
| direct decoding | B | 155 | 215 | 475 | |
| public DFlash2, three launches | A | 156 | 214 | 479 | +0.43, -0.51 |
| public DFlash2, two GPUs | B | 155 | 218 | 478 | +0.65, -0.33 |
| `B16U42` | A | 156 | 220 | 475 | +0.65, -0.42 |
| `B16LD42-b2` | B | 156 | 215 | 478 | +0.43, -0.44 |
| `ft-b16-a` | A | 157 | 219 | 476 | +0.76, -0.13 |
| `B16P42` | B | 157 | 218 | 475 | +0.54, -0.45 |

No fine-tuned drafter passes fewer problems than direct decoding on any task. The public drafter
passes one fewer on MBPP on host A. Over the 921 problems every speculative lane, the public one
included, has a one-sided 95% lower bound between -0.13 and -0.51 points; no margin was fixed
before the measurement, and the bound is a normal approximation. Between 3 and 17
problems per task change sides against direct decoding, and no exact sign test on them is below
p = 0.33. The same drafter gives the same answers on every launch on one host and different ones
on the other (the public drafter: 6 problems of 921 pass on host B only and 4 on host A only), so
a difference of a few problems between lanes is not a property of the drafter. Direct decoding ran
on host B only. Between 3 and 16 answers per task end at the token limit, in every lane.

On those answers the fine-tunes are faster than the public drafter on the same GPU:

| Drafter | HumanEval | MBPP | GSM8K |
| --- | ---: | ---: | ---: |
| `B16U42` | +2.4% | +3.0% | +6.0% |
| `B16LD42-b2` | +4.1% | +5.7% | +6.9% |
| `ft-b16-a` | +2.4% | +3.8% | +6.3% |
| `B16P42` | +2.1% | +3.5% | +5.8% |

Equal to direct decoding token for token, a diagnostic: 14 to 19 of the 200 holdout requests with
every drafter on the tree, the public one included ([`tree-summary.json`](tree-summary.json)).

## Reading

- **The first record's gain is real, reproduces, and holds at equal task quality.** `B16P42` repeats
  its recipe on its text through the recorded pipeline and is 7.3% faster than the public drafter;
  `ft-b16-a` itself measures 5.6% again. The two were trained on the same file; they differ in the
  learning-rate schedule (constant against cosine with warm-up) and in the SpecForge patch being
  applied. What moved chat from 4.51 to 4.64 tokens per verify is not separated, and one seed each
  does not separate it from seed noise.
- **The training text decides much of it.** The same recipe gains 3.4% on text equal to direct
  decoding and 7.3% on text the stock DFlash route wrote, from the same 18,000 prompts. In the
  training log, on rows not yet learned from, the selector's greedy accepted length rises from 6.48
  to 7.24 tokens with the stock-route text and from 6.53 to 6.72 with the clean text
  ([`training-curves.json`](training-curves.json)); with the stock-route text top-1 accuracy rises
  at every draft position (position 1: 0.875 to 0.891, position 8: 0.398 to 0.452), with the clean
  text mostly at the late ones (0.876 to 0.881, 0.399 to 0.408). Why is not established. The two
  texts differ in route (stock DFlash at 16 requests with FP8 KV and the fast kernels, against the
  verified chain at one prefill per batch), in row layout (whole conversations with the last answer
  supervised, against one row per answered turn), and in 93% of the first answers.
- **The token loss matters as much.** On the clean corpus the LK-λ loss with D-PACE position
  weights (SpecForge's Qwen 3.6 recipe) gains 5.8% where cross-entropy with exponential weights gains
  3.4%, although its training log moves no more (6.62 to 6.85). The log is teacher-forced and did
  not predict the served result. The two levers have not been combined in a measured arm.
- **Chat limits the total.** Code and math gain 5% to 12%. Chat, where a round commits 4.4 tokens
  and which takes 57% of the public drafter's time on this holdout, gains 1.6% to 5.5%.
- **On the exact route fine-tuning buys 1% to 2%.** See below.

## The exact route

`AX_QUALITY_PROFILE=verified` serves the width-eight DFlash2 chain on kernels that do not depend on
the batch shape. Measured with [`tendem_exact.py`](../../benchmarks/sglang/tendem_exact.py) against
direct decoding at one request, 200 holdout prompts × 256 tokens:

| Server | Lane | C1 equal / tok/s | C8 equal / tok/s |
| --- | --- | ---: | ---: |
| default prefill | direct | 200 / 54.2 | 168 / 401.9 |
| default prefill | chain-8, public drafter | 200 / 166.8 | 195 / 779.5 |
| `--max-prefill-tokens 1` | direct | 200 / 54.2 | 200 / 375.4 |
| `--max-prefill-tokens 1` | chain-8, public drafter | 200 / 167.5 | 200 / 764.7 |

Every stream that differed at eight requests had a prompt above 128 tokens and was prefilled in a
batch with other prompts. One prompt per prefill batch removes the differences and costs 6.6% of
direct throughput and 1.9% of the chain's at eight requests. The route runs at about 62% of the
tree's speed at one request (167.5 against 269.5 tok/s).

**Clean corpus.** [`tendem_onpolicy.py`](../../benchmarks/sglang/tendem_onpolicy.py) answered the
first record's 18,000 prompts on that route: 17,970 conversations kept, 24,963 answered turns,
12.75 million output tokens, with the tokens each verify round committed
([`corpus-manifest.json`](corpus-manifest.json), [`generation-settings.json`](generation-settings.json)).
A seeded sample of 200 conversations regenerated with direct decoding matched on 270 of 270 turns
([`corpus-audit.json`](corpus-audit.json)). Rows are pre-tokenized, one per answered turn
([`training-rows.json`](training-rows.json)).

**Block-8 arms.** Because the streams are equal, the verify rounds a drafter needs for the same
51,200 tokens are a count free of timing noise. Three anchor policies were trained at block 8, one
epoch each: `U` samples anchors uniformly, `R` trains at the block starts the public drafter
realized on this route, `M` at as many randomly placed marks.

| Drafter | Verify rounds | vs public | C1 tok/s | C8 tok/s | Equal to direct, C1 / C8 |
| --- | ---: | ---: | ---: | ---: | --- |
| public DFlash2 (four launches) | 11,789 | | 167.0 to 167.6 | 759.5 to 763.2 | 200 / 200 |
| `U42` | 11,690 | -0.84% | 168.7 | 770.0 | 200 / 200 |
| `R42` | 11,667 | -1.03% | 169.1 | 767.3 | 200 / 200 |
| `R43` | 11,679 | -0.93% | 168.4 | 770.6 | 200 / 200 |
| `M42` | 11,695 | -0.80% | 168.0 | 765.0 | 200 / 200 |

Anchor placement makes no difference that one seed can resolve, and the realized anchors are not
better than uniform ones. By family, `R42` needs 0.6% more rounds on code and 1.5% fewer on math and
chat. Arms `M43` and `U43` were trained and not evaluated.

**Block-16 drafters on the exact route** ([`eval-s4.json`](eval-s4.json)), where a round commits at
most eight tokens:

| Drafter | Verify rounds | vs public | code / math / chat rounds | C1 tok/s |
| --- | ---: | ---: | --- | ---: |
| public DFlash2 | 11,789 | | 2,553 / 2,646 / 6,590 | 167.4 |
| `B16U42` | 11,674 | -0.98% | 2,566 / 2,612 / 6,496 | 168.7 |
| `ft-b16-a` | 11,540 | -2.11% | 2,446 / 2,575 / 6,519 | 170.9 |

All three reproduce direct decoding on 200 of 200 requests. The drafter trained on stock-route text
is also the better one on text it was not trained on, by its code rounds (-4.2%).

## What did not pay

- **Anchor placement** at block 8 (above).
- **Shorter blocks with the public drafter** on the tree: 8 × 32 runs at 234.1 tok/s and 12 × 32 at
  261.4, against 269.5 at 16 × 32. Chat is 186.8, 191.1 and 188.8, so a per-family block choice has
  about 1% to offer.

## Conditions

- Hosts: RunPod development pods with RTX PRO 6000 Server Edition (SM120, 96 GB): one pod with one
  GPU for every speed comparison, one with four for generation, training and part of the task
  scoring. SGLang 0.5.23, ax-engine-sglang 0.6.4
  ([`b7812df`](https://github.com/defai-digital/ax-engine-sglang/commit/b7812dffb083b867db443cbf3f4addc541ee9bbc)).
- Target: Qwen 3.8 27B NVFP4 pack. Public drafter `model.safetensors` SHA-256 `67fc76d6…e4bab65c`;
  its SpecForge conversion, the parent of every arm, `ef1fbc72…5426adbf9`.
- Holdout: the 200 prompts of the first record. Task sets: HumanEval, MBPP sanitized test, the first
  500 GSM8K test problems, checked by ax-engine-sglang's `benchmarks/baselines/eval_quality.py`. The
  training prompts are UltraChat, GSM8K train, CodeAlpaca and Magicoder Evol-Instruct; none is a
  holdout or task prompt.
- Training: SpecForge `01ee4bd` with
  [`specforge-realized-anchors.patch`](../../training/tendem/specforge-realized-anchors.patch)
  (SHA-256 `1c4141a9…a443dc43e`), config
  [`tendem-clean-rtx.yaml`](../../training/tendem/tendem-clean-rtx.yaml) with
  [`draft-b8.yaml`](../../training/tendem/draft-b8.yaml) or
  [`draft-b16.yaml`](../../training/tendem/draft-b16.yaml), one BF16 capture server and one trainer
  rank on two GPUs, 256 anchors per sequence, 16 sequences per step, one epoch, learning rate 5e-5
  (cosine with 5% warm-up at block 8, constant at block 16), exponential position weights γ = 7.
  [`checkpoints.json`](checkpoints.json) lists every arm's overrides, data digest and weight digest.
  The weights are not in this repository.
- Stock-route text: `regen-pilot.jsonl` of the first record (SHA-256 `48d92517…48adecb5`), written by
  [`regen.sh`](../../training/tendem/regen.sh). It has no per-row record; its settings are the
  script's.

## What this does not show

- A chat quality check. Chat is 40% of the speed holdout and has no task score here.
- More than one seed per block-16 recipe, concurrency above one on the tree with a fine-tuned
  drafter, sampling, long contexts, other targets.
- Why the stock-route text trains better, whether text written by the tree route itself would, or
  what the stock-route text and the LK-λ loss do together.
- A margin for task quality fixed in advance. The bounds above are reported, not tested against one.
- Stock SGLang or vLLM. Every lane is ax-engine-sglang.
- M5 or MLX behaviour. These are development-host CUDA numbers.

## Receipts

- [`quality.json`](quality.json): pass counts, the pairs that differ from direct decoding, the
  pass-rate difference and its bound, identical answers and natural-length rates per lane and task,
  and the public drafter paired with itself across launches, hosts and GPUs.
- [`tree-summary.json`](tree-summary.json): tree lanes per family, with exact-output counts against
  direct decoding.
- [`gate-default-prefill.json`](gate-default-prefill.json),
  [`gate-single-prefill.json`](gate-single-prefill.json): the exact-route gate.
- [`eval-s1.json`](eval-s1.json), [`eval-s2.json`](eval-s2.json), [`eval-s4.json`](eval-s4.json):
  drafters on the exact route, with verify rounds per request and each prompt's family.
- [`corpus-manifest.json`](corpus-manifest.json), [`corpus-audit.json`](corpus-audit.json),
  [`training-rows.json`](training-rows.json), [`generation-settings.json`](generation-settings.json)
  (the generator's settings sidecar, as written): the clean corpus.
- [`training-curves.json`](training-curves.json), [`checkpoints.json`](checkpoints.json): training.

Scripts, run from an ax-engine-sglang 0.6.4 checkout (`--source`): `benchmarks/sglang/tendem_exact.py`,
`tendem_onpolicy.py`, `tendem_quality.py`, `tendem_block_study.py`, `tendem_summary.py`. Training:
`training/tendem/clean-arms.sh`, `train-arm.sh`, `train_curve.py`.
