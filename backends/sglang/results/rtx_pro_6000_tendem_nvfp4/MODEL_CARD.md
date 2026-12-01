---
license: apache-2.0
base_model:
- AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2
base_model_relation: quantized
library_name: transformers
pipeline_tag: text-generation
inference: false
tags:
- dflash2
- speculative-decoding
- draft-model
- sglang
- tendem
- nvfp4
---

# AX Qwen3.8 27B Tendem DFlash2 NVFP4 (experimental)

**Read this first.**

- **Stock SGLang 0.5.23 does not load this checkpoint.** It loads with an opt-in switch in the
  server process that is in this repository (`draft_quant/sitecustomize.py`, see [Use](#use)).
  The switch patches one class attribute of SGLang at import time. It was run on the versions
  named below and nowhere else.
- **It is not a drop-in replacement.** If you want a drafter that works wherever the public
  DFlash 2 drafter works, use the BF16 one:
  [AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2).
- **Everything here is a development result** on rented RTX PRO 6000 hosts with one engine
  version, one target pack and greedy decoding. Nothing is measured on other GPUs or on Apple
  silicon.

This is the [AX Tendem](https://github.com/defai-digital/ax-tendem) drafter for Qwen 3.8 27B with
the 15 MLP matrices of its five layers (1.34 of 1.92 billion parameters) stored and multiplied in
NVFP4, the 4-bit format of the target pack's MLP, with 4-bit activations. The weights are rounded
to nearest by [AX Quant](https://github.com/defai-digital/ax-quant); nothing is trained.
Attention, the other projections and the selector are the BF16 tensors of the parent. The
drafter's weights take 1.95 GB on the GPU against 3.72 GB.

A drafter proposes blocks of tokens; the target model verifies every proposal and decides the
output. A cheaper drafter forward pass shortens each round.

## What was measured

[AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang) 0.6.4 (`b7812df`) on
SGLang 0.5.23 with flashinfer-python 0.7.2, the
[NVFP4 pack of the target](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4), 16-block 32-node
lattice tree, greedy, thinking off. The full record is
[in the AX Tendem repository](https://github.com/defai-digital/ax-tendem/blob/main/backends/sglang/results/rtx_pro_6000_tendem_nvfp4/REPORT.md);
the JSON reports are under `receipts/`.

**Speed against the BF16 parent**, served before and after this drafter on the same GPU, one
request, 200 prompts × 256 tokens, two passes a lane. The prompts are 60 MBPP train problems, 60
GSM8K test problems and 80 UltraChat test first turns. The interval resamples prompts within
families; it does not cover hosts or seeds.

| Host, GPU | `--fp4-gemm-backend` | BF16 parent | This drafter | Ratio | Code | Math | Chat |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| first, GPU 1 | `flashinfer_cutlass` | 243.5 | 252.0 | ×1.035 (1.002 to 1.068) | ×0.974 | ×1.065 | ×1.059 |
| first, GPU 1 | `flashinfer_cutedsl` | 246.7 | 258.0 | ×1.046 (1.014 to 1.078) | ×1.015 | ×1.072 | ×1.054 |
| fourth, GPU 0 | `flashinfer_cutlass` | 253.2 | 262.3 | ×1.036 (1.001 to 1.071) | ×0.966 | ×1.089 | ×1.058 |
| fourth, GPU 1 | `flashinfer_cutlass` | 252.2 | 266.5 | ×1.057 (1.018 to 1.097) | ×1.080 | ×1.075 | ×1.040 |
| fourth, GPU 2 | `flashinfer_cutedsl` | 256.3 | 268.3 | ×1.047 (1.014 to 1.079) | ×1.017 | ×1.074 | ×1.054 |
| fourth, GPU 3 | `flashinfer_cutedsl` | 257.3 | 267.8 | ×1.041 (1.011 to 1.070) | ×1.005 | ×1.061 | ×1.054 |

Rates are tokens per second. The gain is a few percent, and the lower end of every interval is
within two points of no gain. It comes from math and chat prompts. **Code prompts do not gain
reliably**: this drafter accepts fewer tokens a verify pass on code than its parent in five of
the six comparisons, which cancels the cheaper forward pass there.

Against the public DFlash 2 drafter on the fourth host, one session: ×1.074 (1.039 to 1.110) with
CUTLASS and ×1.091 (1.056 to 1.125) with cute-dsl, where the BF16 parent reads ×1.037 and ×1.043.

**More than one request** (fourth host, one session a backend: BF16 parent, this drafter, BF16
parent again; one pass a cell, no interval):

| Backend | Route | 1 request | 4 requests | 8 requests |
| --- | --- | ---: | ---: | ---: |
| CUTLASS | lattice tree, 32 nodes | +5.8% | +4.5% | +1.7% |
| CUTLASS | batched tree, 8 nodes | +7.1% | +6.2% | +6.3% |
| cute-dsl | lattice tree, 32 nodes | +4.4% | +4.3% | +4.1% |
| cute-dsl | batched tree, 8 nodes | +8.7% | +3.9% | +5.4% |

The parent's two launches of a cell differ by up to 1.9%.

## Task quality

Answers of natural length (stop token or 1,024 tokens): 164 HumanEval, 257 MBPP (sanitized test)
and the first 500 GSM8K test problems, on the fourth host, one run a lane. AX Tendem accepts a
drafter when its route passes no fewer problems than direct decoding of the target.

| Backend | Lane | HumanEval | MBPP | GSM8K | Of 921 | Lost / gained against direct |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| cute-dsl | direct decoding | 155 | 215 | 475 | 845 | |
| cute-dsl | public DFlash 2 drafter | 153 | 218 | 479 | 850 | 14 / 19 |
| cute-dsl | BF16 parent | 153 | 219 | 473 | 845 | 14 / 14 |
| cute-dsl | **this drafter** | 157 | 219 | 476 | 852 | 13 / 20 |
| CUTLASS | direct decoding | 155 | 215 | 475 | 845 | |
| CUTLASS | public DFlash 2 drafter | 156 | 217 | 478 | 851 | 12 / 18 |
| CUTLASS | BF16 parent | 154 | 216 | 475 | 845 | 18 / 18 |
| CUTLASS | **this drafter** | 155 | 214 | 475 | 844 | 17 / 16 |

On the counts this drafter meets the gate with cute-dsl and is **one problem short with
CUTLASS**. Neither count differs significantly from direct decoding (sign test p = 0.30 and 1.0),
and one checkpoint's count moves by up to eight problems between backends and hosts. The tree
route on this pack is not token-identical to direct decoding with any drafter, which is why the
task checks are the measure. There is no chat quality check.

## Use

Tested launch. It is the launch of the BF16 parent with the switch on `PYTHONPATH`, its variable,
and the cute-dsl backend, which is the engine's default on this GPU and the backend the quality
gate was met on:

```sh
hf download RadixArk/Qwen3.8-27B-NVFP4 --local-dir ./Qwen3.8-27B-NVFP4
hf download AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4 --local-dir ./Tendem-NVFP4

PYTHONPATH=./Tendem-NVFP4/draft_quant TENDEM_DRAFT_QUANT=1 \
SGLANG_PLUGINS=ax-engine AX_TREE=1 AX_LATTICE=1 AX_FAST=1 AX_TIME=1 \
AX_CHAIN_WIDTH=16 AX_CHAIN_GRAPH_WIDTHS="16 8" AX_GDN_LAYERS=48 AX_GDN_HEADS=48 \
FC1_TREE64=1 FC1_BRANCH_PILOT=1 FC1_OURS=1 FC1_FUSED=1 FC1_COMPILE_BUILD=1 \
FC1_DRAFT_BLOCK=16 FC1_TREE_N=32 \
python -m sglang.launch_server \
  --model-path ./Qwen3.8-27B-NVFP4 \
  --speculative-algorithm FC1_DFLASH_TREE \
  --speculative-draft-model-path ./Tendem-NVFP4 \
  --speculative-num-draft-tokens 16 \
  --max-running-requests 2 --cuda-graph-max-bs-decode 2 \
  --context-length 8192 --max-total-tokens 32768 --mem-fraction-static 0.82 \
  --disable-radix-cache --attention-backend flashinfer --fp4-gemm-backend flashinfer_cutedsl
```

Check the server log for both lines before trusting a number:

```
TENDEM_DRAFT_QUANT live: DFlash2DraftModel.supports_quantization=True
Load weight end. ... type=DFlash2DraftModel, quant=modelopt_fp4, quant_algo=NVFP4 ...
```

Without the switch SGLang builds its DFlash 2 drafter in BF16 whatever the checkpoint's
quantization config says, and these tensors do not fit it. `draft_quant/sitecustomize.py` runs in every Python process that has it on
`PYTHONPATH`; it does nothing unless `TENDEM_DRAFT_QUANT=1` is set, and then it installs an import
hook that sets `supports_quantization` on `sglang.srt.models.dflash.DFlash2DraftModel`. Keep it
off the path of anything else. A request to load the checkpoint without it is open:
[ax-engine-sglang issue 3](https://github.com/defai-digital/ax-engine-sglang/issues/3).

Use 16 draft tokens, as with the parent.

## How it was made

- Parent: [AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2),
  `model.safetensors` sha256 `d6d670c849e63e2fc95391fe6051df55e0a6ff61af2163aff6f910adcf5bb6ef`.
  Its card describes the training and its text.
- Conversion: `nvfp4_drafter.py` with the codec of AX Quant at `11ee6d8` (`axquant.nvfp4`): blocks
  of 16, E2M1 codes, one E4M3 scale a block from the block maximum, one FP32 scale a matrix,
  round to nearest. `gate_proj` and `up_proj` of a layer share the matrix scale. The relative
  error is 9.5% on every matrix (`receipts/rounding-mlp.json`). Layout: ModelOpt (`weight` uint8,
  `weight_scale`, `weight_scale_2`, `input_scale`), with a `quantization_config` in `config.json`
  that names `NVFP4` and excludes `fc`, `self_attn`, `lm_head` and `embed_tokens`.
- Activation scales: the largest magnitude at each MLP's input and at its `down_proj` input while
  the parent served 90 prompts (`draft-mlp-input-ranges.json`), times 1.25, over 2688. Text unlike
  those prompts can exceed the ranges; that case was not measured.
- This file: `model.safetensors` sha256
  `0eb5bd07aa965537f3f84c8818fd267f01239e8b54086f6bfce8acfc56152d19`, the checkpoint the numbers
  above were measured on. `conversion.json` is its receipt; rerunning the conversion on a CPU
  reproduces the digest. The published files were downloaded again and match `SHA256SUMS`; the
  downloaded copy was not served again.

## What was not measured

Another checkpoint or training seed, sampling, long contexts, tool calls, thinking mode, other
target packs, other GPUs or engine versions, an unmodified SGLang, chat quality, and the task
quality of a 16-bit-activation variant. Attention and `fc` were not served quantized. The primary
target of AX Tendem is MLX on Apple M5; nothing here is an MLX result.

## License

Apache-2.0, as the parent and the public DFlash 2 drafter it derives from. See `LICENSE` and
`NOTICE`.
