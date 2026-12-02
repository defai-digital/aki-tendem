# Tendem v2 on CUDA: task quality, the exact route, and what training can still move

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
| `B16P43` | as `B16P42`, seed 43 | 403.1 (9.81) | 400.3 (9.69) | 194.0 (4.51) | 281.3 | +4.3% |
| `B16PQ42h` | as `B16P42`, features from the NVFP4 body | 428.1 (10.48) | 402.2 (9.73) | 194.4 (4.52) | 285.3 | +5.7% |
| `B16PLD42` | stock-route text, LK-λ with D-PACE weights | 416.8 (10.16) | 409.4 (9.92) | 197.0 (4.59) | 287.1 | +6.4% |
| `B16A42` | stock-route text, 28,267 rows, cross-entropy | 420.3 (10.28) | 403.9 (9.78) | 194.3 (4.52) | 284.5 | +5.4% |

Each fine-tune is two passes in one launch, compared with the public launches before and after it:
269.8 and 269.6 tok/s around `B16U42` and `ft-b16-a`, 269.1 and 269.5 around `B16P42` and
`B16LD42-b2`, 269.8 and 269.8 around `B16A42` and `B16PLD42`, 269.8 and 269.8 around `B16P43` and
`B16PQ42h`. The public row is the mean of the first four launches; the fourteen passes of all seven
span 269.0 to 269.9. All fine-tunes are one epoch at block 16 from the public weights, served under
the public `config.json`; `B16P42` and `B16P43` are seeds 42 and 43 of one recipe, every other
recipe has one seed. Text is 18,000 rows unless stated.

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
| `B16P43` | B | 154 | 218 | 479 | +0.65, -0.26 |
| `B16PQ42h` | B | 153 | 219 | 476 | +0.33, -0.67 |
| `B16PLD42` | B | 156 | 218 | 476 | +0.54, -0.31 |
| `B16A42` | B | 156 | 217 | 479 | +0.76, -0.13 |

Over the 921 problems no drafter passes fewer than direct decoding. On single tasks `B16P43`
passes one fewer HumanEval problem and `B16PQ42h` two fewer (exact sign tests p = 1.0 and 0.63),
and the public drafter one fewer on MBPP on host A. Every speculative lane, the public one
included, has a one-sided 95% lower bound between -0.13 and -0.67 points; no margin was fixed
before the measurement, and the bound is a normal approximation. Between 3 and 18
problems per task change sides against direct decoding, and no exact sign test on them is below
p = 0.29. The same drafter gives the same answers on every launch on one host and different ones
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
| `B16PQ42h` | +3.2% | +2.8% | +6.9% |
| `B16PLD42` | +4.2% | +6.1% | +6.3% |
| `B16A42` | +4.1% | +3.9% | +6.4% |

`B16PLD42`, `B16A42` and `B16PQ42h` are compared with the public launch on their GPU from two to
four hours earlier, the others with a public launch of the same session. `B16P43` ran on a GPU
without a public lane and has no rate here.

Equal to direct decoding token for token, a diagnostic: 14 to 20 of the 200 holdout requests with
every drafter on the tree, the public one included ([`tree-summary.json`](tree-summary.json)).

## Reading

- **Fine-tuning gains 3% to 7%, and a seed moves it by as much as a recipe does.** The eight
  block-16 fine-tunes gain between 3.4% and 7.3%, 5.5% on average. `B16P43` repeats `B16P42` with
  training seed 43 and gains 4.3% where seed 42 gains 7.3%: code accepts 9.81 tokens per verify
  against 10.37 and chat 4.51 against 4.64. Every difference between recipes below is smaller than
  or about the size of that seed difference, and is one seed against one seed.
- **The first record's gain is real, reproduces, and holds at equal task quality.** `B16P42` repeats
  its recipe on its text through the recorded pipeline and is 7.3% faster than the public drafter,
  `B16P43` 4.3%; `ft-b16-a` itself measures 5.6% again. `ft-b16-a` and `B16P42` were trained on the
  same file; they differ in the learning-rate schedule (constant against cosine with warm-up) and in
  the SpecForge patch being applied.
- **The training text may decide part of it.** The same recipe gains 3.4% on text equal to direct
  decoding and 7.3% and 4.3% (two seeds) on text the stock DFlash route wrote, from the same 18,000
  prompts; the clean-text arm has one seed, so the gap is not established. In the
  training log, on rows not yet learned from, the selector's greedy accepted length rises from 6.48
  to 7.24 tokens with the stock-route text and from 6.53 to 6.72 with the clean text
  ([`training-curves.json`](training-curves.json)); with the stock-route text top-1 accuracy rises
  at every draft position (position 1: 0.875 to 0.891, position 8: 0.398 to 0.452), with the clean
  text mostly at the late ones (0.876 to 0.881, 0.399 to 0.408). Why is not established. The two
  texts differ in route (stock DFlash at 16 requests with FP8 KV and the fast kernels, against the
  verified chain at one prefill per batch), in row layout (whole conversations with the last answer
  supervised, against one row per answered turn), and in 93% of the first answers.
- **The token loss may matter as much.** On the clean corpus the LK-λ loss with D-PACE position
  weights (SpecForge's Qwen 3.6 recipe) gains 5.8% where cross-entropy with exponential weights gains
  3.4%, although its training log moves no more (6.62 to 6.85). The log is teacher-forced and did
  not predict the served result.
- **The two do not add.** `B16PLD42` trains with the LK-λ loss on the stock-route text and gains
  6.4%, between the loss alone (5.8%) and the text alone (7.3%). It is the fastest arm on math and
  on MBPP answers of natural length, and slower than `B16P42` on code and chat.
- **Features from the quantized target do not show a gain.** `B16PQ42h` captures the five tapped
  layers from the NVFP4 body that is served, instead of the BF16 target, and gains 5.7%, between
  the two seeds of the same recipe on BF16 features. It has the highest code acceptance of any arm
  (10.48 tokens per verify) and chat at 4.52.
- **More of the same text does not help.** `B16A42` adds 10,267 rows from the same generator (1.57
  times the text, 1,767 steps against 1,125) and gains 5.4%, with chat at 4.52 tokens per verify
  against 4.64, inside the spread of the two seeds on the smaller file. Generating the remaining
  60,938 prompts of the pool is not supported by this.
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

## Where a round ends

A round stops at the first draft position whose target token the tree does not carry: the token is
not among that position's 16 candidates, or it is a candidate and the 32-node tree did not take its
path, or all 15 positions were accepted. Shares of rounds from lattice traces of the tree route on
the 200 holdout prompts ([`round-ends.json`](round-ends.json), `tendem_round_ends.py`); the last
column is what a selector that always took the true candidate would accept from the same candidates.

| Drafter | Family | not a candidate | candidate not selected | block exhausted | tokens per round | with an oracle selector |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| public DFlash2 | code | 26.7% | 39.4% | 33.9% | 9.65 | 11.08 |
| public DFlash2 | math | 21.4% | 59.5% | 19.1% | 9.50 | 12.04 |
| public DFlash2 | chat | 45.3% | 54.3% | 0.4% | 4.41 | 6.16 |
| `B16U42` | code | 23.4% | 34.4% | 42.2% | 10.25 | 11.44 |
| `B16U42` | math | 14.3% | 58.0% | 27.7% | 10.31 | 13.04 |
| `B16U42` | chat | 46.5% | 53.1% | 0.4% | 4.53 | 6.26 |
| `B16LD42-b2` | code | 22.0% | 32.7% | 45.3% | 10.80 | 12.04 |
| `B16LD42-b2` | math | 16.0% | 52.6% | 31.4% | 10.37 | 12.77 |
| `B16LD42-b2` | chat | 45.3% | 54.1% | 0.6% | 4.58 | 6.37 |
| `B16P42` | code | 23.6% | 31.8% | 44.6% | 10.79 | 12.02 |
| `B16P42` | math | 14.7% | 57.9% | 27.5% | 10.30 | 13.01 |
| `B16P42` | chat | 45.1% | 54.3% | 0.7% | 4.69 | 6.48 |

- **Chat ends the same way before and after fine-tuning**: 45% of rounds on a token outside the
  candidates, 54% on a candidate the tree did not select, under 1% at the end of the block. The
  fine-tunes move both failures later by the same proportion (4.41 to 4.69 tokens per round) and
  change neither share. An oracle selector over the same candidates would commit 38% more tokens per
  chat round with `B16P42` (6.48 against 4.69), and 40% more with the public drafter.
- **Code is running out of block.** With `B16P42` 45% of code rounds accept all 15 drafts (34% with
  the public drafter), and 27% of math rounds (19%). Longer blocks did not pay with the public
  drafter on this GPU (first record); that was measured before these drafters filled the block.
- **Selection is the largest share in math and chat** (58% and 54%), and it is the share the
  selector loss addresses. The first record's learned re-scorer over the drafter's own scores
  recovered about 1% of an oracle's 27%, so the information has to come from the drafter's states,
  not from a second pass over its scores.

**What one more candidate or one better selection is worth** (added 2026-12-02,
[`candidate-bounds.json`](candidate-bounds.json), [`candidate_bounds.py`](candidate_bounds.py), a
CPU replay of the same traces with no drafter run). Tokens per round of `B16P42` against what it
serves:

| Counterfactual | code | math | chat | all |
| --- | ---: | ---: | ---: | ---: |
| served | 10.79 | 10.30 | 4.69 | 7.10 |
| the first missing token is a candidate and is accepted, the round ends there | +2.2% | +1.4% | +9.6% | +4.8% |
| the first unselected candidate is selected, the round ends there | +2.9% | +5.6% | +11.6% | +7.1% |
| an oracle selector over the same candidates | +11.3% | +26.4% | +38.2% | +26.4% |
| one missing token added, then an oracle selector up to the second miss | +19.4% | +36.7% | +83.6% | +49.6% |

The first two rows are floors that assume the repaired token is accepted and nothing after it; the
last two are ceilings that assume a perfect selector. Chat is the family with room on both counts:
its rounds end at the third or fourth draft, half of them on a token outside the candidates. These
are tokens per round, not speed, and no method that reaches them is shown.

## SGLang's own DFlash route

The fine-tunes are not tied to the lattice tree. With `SGLANG_PLUGINS=none` the same server runs
SGLang's built-in `DFLASH` algorithm, without the AX Engine plugin. All-family tok/s on the 200
holdout prompts × 256 tokens ([`stock-summary.json`](stock-summary.json)):

| Drafter | block 8, 1 request | block 8, 8 requests | block 16, 1 request | block 16, 8 requests |
| --- | ---: | ---: | ---: | ---: |
| public DFlash2, two launches | 174.9, 174.8 | 882.2, 886.2 | 180.4, 180.5 | 783.0, 794.6 |
| `B16LD42-b2` | 176.1 (+0.7%) | 899.0 (+1.7%) | 189.8 (+5.2%) | 812.8 (+3.0%) |
| `B16P42` | 181.4 (+3.7%) | 904.5 (+2.3%) | 192.3 (+6.6%) | 835.8 (+6.0%) |

At block 16 and one request `B16P42` is 12.8% faster on code, 12.4% on math and 2.9% on chat
(8.78, 8.12 and 3.27 tokens per verify against 7.71, 7.19 and 3.17). The drafter's share is about
the same on both routes at one request (+6.6% here, +7.3% on the tree), and the tree route is about
50% faster than this one with either drafter (269.5 against 180.5 tok/s public, 288.9 against 192.3
fine-tuned). At eight requests the public drafter's two launches are 1.5% apart at block 16, so only
`B16P42`'s gain there is resolved. This is the SGLang 0.5.23 of the ax-engine-sglang environment with
its plugin off, not an upstream wheel, and the answers of this route were not scored.

## What did not pay

- **A target pack with a BF16 output head.** `RadixArk/Qwen3.8-27B-NVFP4-BF16-LMHead` has the same
  NVFP4 body and keeps `lm_head` in BF16. On the tree it is slower with both drafters
  ([`head-summary.json`](head-summary.json)):

  | Target pack | Drafter | code | math | chat | all | direct decoding |
  | --- | --- | ---: | ---: | ---: | ---: | ---: |
  | NVFP4 | public DFlash2 | 379.2 (9.19) | 375.8 (9.07) | 189.0 (4.39) | 269.8 | 57.3 |
  | BF16 head | public DFlash2 | 357.2 (9.61) | 339.0 (9.01) | 171.3 (4.40) | 246.3 | 54.2 |
  | BF16 head | `B16P42` | 368.4 (9.90) | 367.4 (9.82) | 178.3 (4.58) | 258.2 | |

  The public drafter accepts more code tokens per verify with the dense head (9.61 against 9.19)
  and the route is 8.7% slower; `B16P42` is 4.8% faster than the public drafter on this pack too.
  The dense head does not make the tree reproduce direct decoding either: 21 of 200 requests with
  the public drafter. The NVFP4 direct rate is from the first record's session; answers on this
  pack were not scored.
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
  rank on two GPUs (`B16PQ42h`: the capture server loads `RadixArk/Qwen3.8-27B-NVFP4-BF16-LMHead`,
  the served NVFP4 body with a BF16 output head, with the `flashinfer_cutlass` FP4 backend; the
  plain NVFP4 pack is refused because its output head is quantized), 256 anchors per sequence, 16 sequences per step, one epoch, learning rate 5e-5
  (cosine with 5% warm-up at block 8, constant at block 16), exponential position weights γ = 7.
  [`checkpoints.json`](checkpoints.json) lists every arm's overrides, data digest and weight digest.
  The weights are not in this repository.
- Stock-route text: `regen-pilot.jsonl` of the first record (SHA-256 `48d92517…48adecb5`), written by
  [`regen.sh`](../../training/tendem/regen.sh). It has no per-row record; its settings are the
  script's. `regen-all.jsonl` (SHA-256 `43b9e1cf…5fde1294`) is that file followed by 10,267 rows the
  same script wrote later from further prompts of the same pool.

## What this does not show

- A chat quality check. Chat is 40% of the speed holdout and has no task score here.
- More than two seeds of one block-16 recipe or a second seed of any other, concurrency above one on
  the tree with a fine-tuned
  drafter, sampling, long contexts, other targets.
- Why the stock-route text trains better, or whether text written by the tree route itself would.
- Whether any recipe differs from another by more than a seed does. Two seeds of one recipe are
  3.0 points apart.
- A margin for task quality fixed in advance. The bounds above are reported, not tested against one.
- An upstream SGLang wheel, or vLLM. The stock-route lanes run SGLang's own algorithm inside the
  ax-engine-sglang environment.
- M5 or MLX behaviour. These are development-host CUDA numbers.

## Receipts

- [`quality.json`](quality.json): pass counts, the pairs that differ from direct decoding, the
  pass-rate difference and its bound, identical answers and natural-length rates per lane and task,
  and the public drafter paired with itself across launches, hosts and GPUs.
- [`round-ends.json`](round-ends.json): how rounds end per drafter and family, from lattice traces recorded
  on local disk (a first recording on the network volume lost requests and was discarded).
- [`tree-summary.json`](tree-summary.json), [`stock-summary.json`](stock-summary.json),
  [`head-summary.json`](head-summary.json): tree lanes, SGLang's own DFlash lanes and the tree on the
  BF16-head pack per family, with exact-output counts against direct decoding.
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
