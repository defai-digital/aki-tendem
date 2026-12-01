# A 4-bit Tendem drafter on RTX PRO 6000

Record of 2026-12-01. One question: what happens to the published drafter,
[AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2)
(`B16L42` in the reports), when its MLP matrices are stored and multiplied in NVFP4, the 4-bit
format of the target pack's MLP, instead of BF16. The matrices are rounded by
[AX Quant](https://github.com/defai-digital/ax-quant) to nearest. Nothing is trained.

Every number is from rented RTX PRO 6000 Blackwell Server Edition hosts (SM120, 96 GB per GPU),
development hosts: the first host of the [earlier record](../rtx_pro_6000_tendem_release/REPORT.md)
(two GPUs) and a fourth host (four GPUs) rented for this record; one later check ran on a fifth host
with one GPU. The engine is ax-engine-sglang
0.6.4 at `b7812df` on SGLang 0.5.23 with flashinfer-python 0.7.2; the target is the public
`RadixArk/Qwen3.8-27B-NVFP4` pack; decoding is greedy with thinking off. Unless stated, a speed is
200 prompts of the second holdout × 256 tokens on the 16-block, 32-node lattice tree at one
request, two passes per lane, with the baseline served before and after. Nothing here is an M5 or
MLX result.

**SGLang 0.5.23 does not load the 4-bit drafter as shipped.** The lanes below run with an opt-in
switch in the server process, `draft_quant/sitecustomize.py`, described under
[What was served](#what-was-served). The measured checkpoint is published as an experimental
model, [AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4), with that
switch; the BF16 drafter stays the default.

## Summary

| Question | Result |
| --- | --- |
| Speed against `B16L42` in BF16, one request | +3.5% and +3.6% on two hosts with the CUTLASS FP4 backend, +4.6% and +4.7% with cute-dsl. A second GPU of the fourth host reads +5.7% and +4.1%. Every interval lies above no gain. |
| Speed against the public drafter, one request | +7.4% (CUTLASS) and +9.1% (cute-dsl) on the fourth host, where `B16L42` in BF16 is +3.7% and +4.3%. |
| Code prompts | In the 60-prompt comparisons the gain is in math and chat. On 300 code prompts afterwards the 4-bit drafter is 4.2% faster (−0.4 to +8.9) and its verify rounds are within the interval of the BF16 drafter's (+1.9%, −2.8 to +6.7): a loss of acceptance on code is not shown. |
| Task quality, cute-dsl | 852 of 921 problems; direct decoding 845, `B16L42` in BF16 845, the public drafter 850. |
| Task quality, CUTLASS | 844 of 921; direct decoding 845, `B16L42` in BF16 845, the public drafter 851. One problem fewer than direct decoding: 17 problems lost and 16 gained. |
| Four and eight requests | +4.5% and +1.7% on the lattice tree with CUTLASS, +4.3% and +4.1% with cute-dsl; +3.9% to +6.3% on the batched tree. |
| Code prompts | The family that does not gain reliably: −3.4%, −2.6%, +0.5%, +1.5%, +1.7% and +8.0% over six comparisons, each with an interval about ±10% wide. Math gains 6% to 9% and chat 4% to 6% in all six. |
| Drafter weights on the GPU, as the server reports at load | 1.95 GB against 3.72 GB. |
| 16-bit activations instead of 4-bit | A similar point estimate in the one comparison made, on the first host: +3.4% (−0.4 to +7.4) against +3.5%. Its task quality was not measured. |
| Cost of the rounding alone | Not resolved. The rounded weights served in BF16 read +0.6% (−2.8 to +4.3) over all prompts, which cannot exclude a loss of two points; on code prompts they read +0.9% with the MLP rounded and −4.4% with every matrix rounded. |

The gate of this project is task quality no lower than direct decoding. On the counts, the 4-bit
drafter meets it with cute-dsl and is one problem short with CUTLASS. Neither count differs
significantly from direct decoding (sign test p = 0.30 and 1.0): one run per lane, and one
checkpoint's count moves by up to eight problems between backends and hosts.

## What was served

`nvfp4_drafter.py` writes a drafter checkpoint in the ModelOpt layout that SGLang's dense NVFP4
loader reads. Of `B16L42`'s 1.92 billion parameters it converts the 15 MLP matrices (1.34 billion):
`gate_proj`, `up_proj` and `down_proj` of the five layers. Attention, the `fc` projection, the
convolution projections and the selector stay in BF16. The served output head is the target's.

- **Weights.** `axquant.nvfp4` at AX Quant `11ee6d8`: blocks of 16, E2M1 codes, one E4M3 scale a
  block from the block maximum, one FP32 scale a matrix, round to nearest. `gate_proj` and
  `up_proj` of a layer share the matrix scale, because SGLang serves them as one matrix. The
  relative error is 9.5% on every matrix (`rounding-mlp.json`). An MLP matrix of the public target
  pack, decoded by the same codec, is 9.5% from its BF16 original too (checked once; no receipt
  here).
- **Activations.** The 4-bit-activation drafter (`w4a4`) needs one input scale a matrix. It is the
  largest magnitude seen at that input while `B16L42` served 90 prompts of the first holdout
  (`draft-mlp-input-ranges.json`), times 1.25, over 2688. The 16-bit-activation drafter (`w4a16`)
  needs none.
- **Loading.** SGLang's `DFlash2DraftModel` leaves `supports_quantization` off, so its layers are
  built in BF16 and a quantized checkpoint does not fit them. `draft_quant/sitecustomize.py`, put on the server's `PYTHONPATH`
  with `TENDEM_DRAFT_QUANT=1`, installs an import hook in every server process that sets the
  attribute when SGLang's drafter module is first imported. Nothing else in SGLang or the engine
  is changed: the server then reports
  `type=DFlash2DraftModel, quant=modelopt_fp4, quant_algo=NVFP4`. It patches a class of another
  project at import time, so it holds for the versions named above and is an opt-in for
  experiments, not a supported way to serve. The request to load the checkpoint natively is
  [ax-engine-sglang issue 3](https://github.com/defai-digital/ax-engine-sglang/issues/3).

Receipts: `nvfp4-drafter-w4a4.json` (output SHA-256 `0eb5bd07…152d19`) and `nvfp4-drafter-w4a16.json`
(`27362246…362eb5`), both from `B16L42` at `d6d670c8…cf5bb6ef`. Rerunning the conversion on another
machine's CPU reproduced both digests. The published model is the `w4a4` file: it was downloaded
again and matches its `SHA256SUMS`, and the downloaded copy was not served again.

The FP4 GEMM backend is a server flag (`--fp4-gemm-backend`). The study scripts of this repository
pin `flashinfer_cutlass`, as the earlier records did; the engine's default on this GPU is
`flashinfer_cutedsl`. Both are measured, each for target and drafter together.

## Speed at one request

Ratio of tokens per second against `B16L42` in BF16, served before and after the 4-bit lane on the
same GPU. The interval resamples prompts within families; it does not cover hosts or seeds.

| Host, GPU | Backend | `B16L42` BF16 | 4-bit | Ratio | Code | Math | Chat |
| --- | --- | --- | --- | --- | --- | --- | --- |
| first, GPU 1 | CUTLASS | 243.5 | 252.0 | 1.035 (1.002 to 1.068) | 0.974 | 1.065 | 1.059 |
| first, GPU 1 | cute-dsl | 246.7 | 258.0 | 1.046 (1.014 to 1.078) | 1.015 | 1.072 | 1.054 |
| fourth, GPU 0 | CUTLASS | 253.2 | 262.3 | 1.036 (1.001 to 1.071) | 0.966 | 1.089 | 1.058 |
| fourth, GPU 1 | CUTLASS | 252.2 | 266.5 | 1.057 (1.018 to 1.097) | 1.080 | 1.075 | 1.040 |
| fourth, GPU 2 | cute-dsl | 256.3 | 268.3 | 1.047 (1.014 to 1.079) | 1.017 | 1.074 | 1.054 |
| fourth, GPU 3 | cute-dsl | 257.3 | 267.8 | 1.041 (1.011 to 1.070) | 1.005 | 1.061 | 1.054 |

On the first host the 16-bit-activation drafter reads 1.034 (0.996 to 1.074) with CUTLASS: a
similar point estimate from one comparison, whose interval includes no gain. It does not show
whether the 4-bit activations add speed or cost acceptance.

Against the public drafter, on the fourth host in one session (public, `B16L42`, 4-bit, `B16L42`,
public):

| Backend | Public | `B16L42` BF16 | 4-bit |
| --- | --- | --- | --- |
| CUTLASS | 244.2 tok/s | +3.7% (0.1 to 7.4) | +7.4% (3.9 to 11.0) |
| cute-dsl | 245.8 tok/s | +4.3% (0.9 to 7.6) | +9.1% (5.6 to 12.5) |

**Code prompts.** The gain is in math and chat. On code the 4-bit drafter accepts fewer tokens a
verify pass than the BF16 one in five of six comparisons (5.86 to 6.08 against 6.35 to 6.50; the
sixth reads 6.41 against 6.28), which cancels its cheaper forward pass there. Tokens per verify of
one BF16 checkpoint also differ between two GPUs of the fourth host with CUTLASS (6.50 and 6.28 on
code), so the route's acceptance on code is sensitive to small numeric differences and a single
comparison of that family is not a result.

**A larger set, afterwards.** Sixty code prompts do not settle that, so the question was put to 700
prompts disjoint from both holdouts (300 MBPP train problems, 200 GSM8K test problems, 200
UltraChat test first turns) on a fifth host with one GPU and cute-dsl, one pass a lane: BF16,
4-bit, BF16 again. The two BF16 launches wrote identical outputs on the 500 code and math prompts whose rows were kept.

| Family | Prompts | BF16 tok/s | 4-bit tok/s | Speed | Verify rounds, 4-bit over BF16 | Prompts where 4-bit needs fewer, more |
| --- | ---: | ---: | ---: | --- | --- | --- |
| code | 300 | 258.3 | 269.1 | ×1.042 (0.996 to 1.089) | +1.9% (−2.8 to +6.7) | 133, 140 |
| math | 200 | 430.1 | 456.2 | ×1.061 (1.043 to 1.079) | −0.2% (−2.0 to +1.7) | 67, 74 |
| chat | 200 | 193.3 | 203.0 | ×1.051 (1.030 to 1.070) | +1.0% (−0.9 to +3.1) | 88, 94 |
| all | 700 | 263.0 | 275.8 | ×1.048 (1.027 to 1.070) | +1.2% (−1.0 to +3.5) | 288, 308 |

On 300 code prompts the 4-bit drafter is 4.2% faster, as on the other families, and the verify
rounds it needs differ from the BF16 drafter's by less than the interval (sign test over prompts
p = 0.72). **A loss of acceptance on code is not shown.** The earlier readings are what 60
prompts give on a route whose text departs from the other lane's after about 60 tokens. What a
quantization setting could recover is at most the 1.9% of code rounds, under one point of speed
over all prompts, which this method does not resolve; a search over settings was not run for that
reason. [Report](fifth-host-large-set-cutedsl.json).

## Task quality

164 HumanEval, 257 MBPP and the first 500 GSM8K test problems at natural answer length, on the
fourth host, one run per lane. Direct decoding is run on each backend.

| Backend | Lane | HumanEval | MBPP | GSM8K | All | Lost / gained against direct |
| --- | --- | --- | --- | --- | --- | --- |
| CUTLASS | direct decoding | 155 | 215 | 475 | 845 | |
| CUTLASS | public drafter | 156 | 217 | 478 | 851 | 12 / 18 |
| CUTLASS | `B16L42` BF16 | 154 | 216 | 475 | 845 | 18 / 18 |
| CUTLASS | 4-bit | 155 | 214 | 475 | 844 | 17 / 16 |
| cute-dsl | direct decoding | 155 | 215 | 475 | 845 | |
| cute-dsl | public drafter | 153 | 218 | 479 | 850 | 14 / 19 |
| cute-dsl | `B16L42` BF16 | 153 | 219 | 473 | 845 | 14 / 14 |
| cute-dsl | 4-bit | 157 | 219 | 476 | 852 | 13 / 20 |

No lane differs from direct decoding by more than the problems it trades with it: the sign test
gives p = 1.0 for the 4-bit drafter with CUTLASS and 0.30 with cute-dsl. The counts move by a few
problems between backends for one checkpoint (the public drafter 851 and 850, the 4-bit drafter
844 and 852), as they did between hosts in the earlier record. Read strictly, the gate is met with
cute-dsl and missed by one problem with CUTLASS.

Direct decoding passes the same number of problems and writes the same number of tokens a task on
both backends, the numbers of the first host in the earlier record. It ran at 57.2 tok/s with CUTLASS and
72.1 tok/s with cute-dsl, on different GPUs of the host, one run each, so the difference cannot be
assigned to the backend.

## Four and eight requests

One session a backend on the fourth host: `B16L42` in BF16, the 4-bit drafter, `B16L42` again, on
the lattice tree and the batched tree, second holdout, one pass a cell. The ratio is the 4-bit
drafter over the mean of the two BF16 launches.

| Backend | Route | 1 request | 4 requests | 8 requests |
| --- | --- | --- | --- | --- |
| CUTLASS | lattice tree | +5.8% | +4.5% | +1.7% |
| CUTLASS | batched tree | +7.1% | +6.2% | +6.3% |
| cute-dsl | lattice tree | +4.4% | +4.3% | +4.1% |
| cute-dsl | batched tree | +8.7% | +3.9% | +5.4% |

The two BF16 launches of a cell agree within 0.3% in eight of twelve cells and differ by 0.6%, 0.7%,
1.7% and 1.9% in the others (the last two on the batched tree), so a cell is good to about two
points. No interval is computed for these cells. At eight requests the batched tree serves 1,267 tok/s with the 4-bit drafter against
1,192 with CUTLASS.

## Where the gain comes from

- **The products.** `draft_gemm.py` times the drafter's matrix products with random values at 16
  rows on the first host. A forward pass spends 2.67 ms in them in BF16. As NVFP4 the MLP products
  save 1.08 ms with CUTLASS and 1.38 ms with cute-dsl, of a drafter forward pass measured at
  4.3 ms in a 24 ms round. That is 4.5% and 5.7% of the round; the served gain is 3.5% to 5.7%.
- **Not acceptance.** `round_drafter.py` rounds the same matrices and stores the decoded values in
  BF16, so the rounded weights are served with BF16 products. That drafter reads 1.006 (0.972 to
  1.043) against `B16L42`, and with attention, `fc` and the convolution projections rounded too,
  1.003 (0.972 to 1.037). Over all prompts the rounding neither helps nor hurts the acceptance
  enough to see, within an interval of ±3.5 points. On code prompts the two read 1.009 and 0.956,
  so a cost on that family is not excluded.
- **What is left.** With every matrix in NVFP4 the microbenchmark saves 1.79 ms with cute-dsl
  against 1.38 ms for the MLP alone, and nothing more with CUTLASS. Attention was not served
  quantized: the engine's fused context key-value path refuses a quantized `qkv_proj`.

## Reproduce

```sh
# convert (CPU; needs an AX Quant checkout on PYTHONPATH)
python nvfp4_drafter.py --source B16L42 --config public-drafter/config.json --out L42-w4a4 \
    --algo NVFP4 --input-ranges draft-mlp-input-ranges.json --axquant /path/to/ax-quant

# serve and measure; the switch is read by the server process
PYTHONPATH=draft_quant TENDEM_DRAFT_QUANT=1 python benchmarks/sglang/tendem_block_study.py speed \
    --source SRC --models MODELS --ids release-ids200.json --out OUT --lanes 16x32 --passes 2 \
    --tag w4a4- --draft L42-w4a4 \
    --server-args "--disable-radix-cache --attention-backend flashinfer --fp4-gemm-backend flashinfer_cutedsl"
```

`TENDEM_DRAFT_CALIB=PATH` in the same file records the input ranges. `tendem_quality.py run`
takes the same `--server-args`; its direct-decoding lane now follows the `--fp4-gemm-backend`
given there.

## Files

| File | Content |
| --- | --- |
| `fifth-host-large-set-cutedsl.json` | 700 prompts outside both holdouts on a fifth host: speed and verify rounds of the 4-bit drafter against BF16, by family |
| `fourth-host-nvfp4-{cutlass,cutedsl}.json`, `…-second-gpu.json` | 4-bit against BF16 `B16L42`, one request, fourth host |
| `fourth-host-vs-public-{cutlass,cutedsl}.json` | both against the public drafter |
| `fourth-host-quality-{cutlass,cutedsl}.json` | task quality with paired counts |
| `fourth-host-concurrency-{cutlass,cutedsl}.json` | 1, 4 and 8 requests, bracketed |
| `first-host-nvfp4-{cutlass,cutedsl}.json` | 4-bit and 16-bit activations against BF16 `B16L42`, first host |
| `first-host-rounded-weights.json`, `first-host-bf16-vs-public.json` | rounded weights served in BF16; the BF16 baseline of that session |
| `rounding-mlp.json`, `rounding-all.json` | relative error of the rounding, a matrix a row |
| `nvfp4-drafter-w4a4.json`, `nvfp4-drafter-w4a16.json` | conversion receipts |
| `draft-mlp-input-ranges.json`, `draft-gemm.json` | activation ranges; product timings |
| `nvfp4_drafter.py`, `round_drafter.py`, `draft_gemm.py`, `draft_quant/sitecustomize.py` | the tools |
| `MODEL_CARD.md` | the card of the published model |

## What this record does not show

- A drafter that stock SGLang serves: it refuses the checkpoint without the opt-in switch.
- Whether the gain holds on another host model, engine version or prompt mix. It is a few percent
  and each interval's lower end is within two points of no gain.
- A second seed or a second checkpoint. Only `B16L42` was converted.
- Hosts beyond two of one GPU model, sampling, long contexts, a chat quality check, another
  target pack.
- Quantized attention or `fc` on the served path, and any training of the rounded weights.
- Calibration on other text: the activation ranges come from 90 prompts.
- Anything on M5 or MLX.
