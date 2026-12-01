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

A 4-bit copy of the [AX Tendem](https://github.com/defai-digital/ax-tendem) drafter for Qwen 3.8
27B. A drafter proposes blocks of tokens; the target model verifies every proposal and decides
the output. A cheaper drafter forward pass shortens each round.

The 15 MLP matrices of the drafter's five layers (1.34 of 1.92 billion parameters) are stored and
multiplied in NVFP4, the 4-bit format of the target pack's MLP, with 4-bit activations. The
weights are rounded to nearest by [AX Quant](https://github.com/defai-digital/ax-quant); nothing
is trained. Attention, the other projections and the selector are the BF16 tensors of the parent.

## Which drafter to use

| | [BF16 drafter](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2) | This one |
| --- | --- | --- |
| Loads in stock SGLang 0.5.23 | yes | **no**, it needs the switch in this repository |
| Launch | one line with the engine's launcher | the explicit launch below |
| Drafter weights on the GPU | 3.72 GB | 1.95 GB |
| Speed, one request | the reference | ×1.035 to ×1.057 in six comparisons |
| Code prompts | | ×1.04 on 300 prompts; the interval reaches no gain |

Use the BF16 drafter unless you can run a patched server process. Everything here is a development result on rented RTX PRO 6000 hosts with one engine
version, one target pack and greedy decoding. Nothing is measured on other GPUs or on Apple
silicon, and this file is a CUDA format that MLX runtimes do not read.

## Quick start

You need what the BF16 drafter needs: Linux, Python 3.11 or 3.12, and an NVIDIA GPU the
[engine supports](https://github.com/defai-digital/ax-engine-sglang#supported-platforms) with a CUDA 13 driver. The switch was run on SGLang
0.5.23 with ax-engine-sglang 0.6.4 on RTX PRO 6000 and nowhere else.

**1. Install the engine.** The wheel brings SGLang 0.5.23 with it.

```sh
python3.12 -m venv .venv && source .venv/bin/activate
pip install \
  https://github.com/defai-digital/ax-engine-sglang/releases/download/v0.6.4/ax_engine_sglang-0.6.4-py3-none-any.whl
```

**2. Download the target pack and this repository** into local directories. The switch has to be
a local file before the server starts, so repository names are not enough here.

```sh
hf download RadixArk/Qwen3.8-27B-NVFP4 --revision 319f741cce68d7914884900c138a1fbb70a42f30 \
  --local-dir ./Qwen3.8-27B-NVFP4
hf download AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4 --local-dir ./Tendem-NVFP4
```

**3. Serve.** This is the launch that was measured: the BF16 drafter's launch with the switch on
`PYTHONPATH`, its variable, and the cute-dsl backend, which is the engine's default on this GPU
and the backend the quality gate was met on.

```sh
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

**4. Check the server log.** Both lines must be there; without them the drafter is not running
in 4 bits.

```
TENDEM_DRAFT_QUANT live: DFlash2DraftModel.supports_quantization=True
Load weight end. ... type=DFlash2DraftModel, quant=modelopt_fp4, quant_algo=NVFP4 ...
```

**5. Ask it something.** The server speaks the OpenAI API, on port 30000 unless `--port` says
otherwise.

```sh
curl -s http://127.0.0.1:30000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "./Qwen3.8-27B-NVFP4", "temperature": 0, "max_tokens": 256,
  "chat_template_kwargs": {"enable_thinking": false},
  "messages": [{"role": "user", "content": "Write a Python function that merges two sorted lists."}]
}'
```

Keep 16 draft tokens, as with the parent: the drafter was trained on 16-token blocks and the
`config.json` says 8. The numbers are for greedy requests with thinking off.

## At a glance

| | |
| --- | --- |
| Speed against the BF16 parent, one request | ×1.035 to ×1.057 on two hosts, four GPUs and two FP4 backends |
| Speed against the public DFlash 2 drafter | ×1.074 with CUTLASS, ×1.091 with cute-dsl (the BF16 parent: ×1.037, ×1.043) |
| Where the gain is | math ×1.06, chat ×1.05 and code ×1.04 on 700 further prompts; the code interval reaches no gain |
| Four and eight requests, lattice tree | +4.5% and +1.7% with CUTLASS, +4.3% and +4.1% with cute-dsl |
| Task problems passed, of 921 | 852 with cute-dsl and 844 with CUTLASS; direct decoding 845 |
| Drafter weights on the GPU | 1.95 GB against 3.72 GB |

The lower end of every speed interval is within two points of no gain, and the CUTLASS quality
count is one problem under the project's gate. The sections below give the tables.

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
within two points of no gain. In these 60-prompt comparisons it comes from math and chat prompts,
and code reads between ×0.97 and ×1.08.

**A larger set** (700 prompts outside both holdouts, a fifth host with one GPU, cute-dsl, one pass
a lane) settles more of it: ×1.048 (1.027 to 1.070) over all prompts, code ×1.042 (0.996 to
1.089) on 300 MBPP problems, math ×1.061 (1.043 to 1.079), chat ×1.051 (1.030 to 1.070). The
verify rounds this drafter needs on code are within the interval of its parent's (+1.9%, −2.8 to
+6.7), so a loss of acceptance on code is not shown; the code interval still reaches no gain.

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

## The switch

Without it SGLang builds its DFlash 2 drafter in BF16 whatever the checkpoint's quantization
config says, and these tensors do not fit it. `draft_quant/sitecustomize.py` runs in every Python
process that has it on `PYTHONPATH`; it does nothing unless `TENDEM_DRAFT_QUANT=1` is set, and
then it installs an import hook that sets `supports_quantization` on
`sglang.srt.models.dflash.DFlash2DraftModel`. Keep it off the path of anything else.

A request for the engine to load the checkpoint without it is open:
[ax-engine-sglang issue 3](https://github.com/defai-digital/ax-engine-sglang/issues/3). When it does, the launch becomes the BF16 drafter's
one line (`ax-engine-sglang serve` with repository names) with this repository's name.

`tendem.json` records the pairing for tools: the target pack with its revision and file digests,
the 16 draft tokens, the backend, the versions measured, and the loader requirement.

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
