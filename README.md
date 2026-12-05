<div align="center">

<img src="docs/images/ax-tendem-banner.svg" alt="" width="100%">

# AX Tendem

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![MLX](https://img.shields.io/badge/MLX-Apple%20Silicon-111111)](docs/README.md#repository)
[![CUDA](https://img.shields.io/badge/CUDA-SGLang-76B900?logo=nvidia&logoColor=white)](https://github.com/defai-digital/ax-engine-sglang)

</div>

AX Tendem develops Tendem, a speculative drafter. The drafter proposes tokens. The target language model verifies every proposal and decides the output. A change is accepted on task quality: on the same prompts the draft route must pass the task checks as often as direct decoding of the target. Speed is compared with the public DFlash2 drafter on the same route, host and prompts. A token stream identical to direct decoding is a diagnostic. A result that depends on that match says so.

The primary deployment target is MLX on Apple M5 and later. M2 and M4 measurements are development results. The SGLang side is a PyTorch reference and CUDA kernels on [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang).

[Documentation](docs/README.md) · [Results record](docs/results.md) · [Qwen4 on CUDA](backends/sglang/benchmarks/qwen4_35b/stable/README.md) · [Qwen4 on MLX](backends/mlx/benchmarks/qwen4-35b/README.md)

**Qwen4-35B research direction.** Native Evolution retains the public RadixArk DFlash2 backbone and evaluates AX readout, candidate-selection and precision changes independently. The current compatible route for this target is the public RadixArk drafter. Scratch training has a separate research budget. Default eligibility is evaluated per device, runtime and workload against both public DFlash2 and direct decoding. [Development plan and qualification criteria](backends/mlx/benchmarks/qwen4-35b/evolution-protocol.md)

## Quick start

Serve the published BF16 drafter on Linux. Use Python 3.11 or 3.12 and an NVIDIA GPU that [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang#supported-platforms) supports, with a CUDA 13 driver. The target pack is about 20.1 GB of weights and this drafter about 3.7 GB, plus the server's caches.

The wheel below is ax-engine-sglang 0.6.4, the release the published numbers were taken on. It installs SGLang 0.5.23 with the add-on. Newer engine releases are on the [release page](https://github.com/defai-digital/ax-engine-sglang/releases).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install \
  https://github.com/defai-digital/ax-engine-sglang/releases/download/v0.6.4/ax_engine_sglang-0.6.4-py3-none-any.whl
```

The launcher accepts Hugging Face repository names, downloads what is missing, and fills the tree settings.

```sh
ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 \
  --speculative-algorithm FC1_DFLASH_TREE \
  --speculative-draft-model-path AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2 \
  --speculative-num-draft-tokens 16
```

The server speaks the OpenAI API on port 30000.

```sh
curl -s http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "RadixArk/Qwen3.8-27B-NVFP4",
    "temperature": 0,
    "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": false},
    "messages": [{"role": "user", "content": "Write a Python function that merges two sorted lists."}]
  }'
```

Keep 16 draft tokens. The drafter was trained on 16-token blocks, and the `config.json` it shares with the public drafter says 8. The published numbers are greedy requests with thinking off. They were taken with the [explicit launch](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2#the-measured-launch) on ax-engine-sglang 0.6.4, which pins the target revision, two request slots, the context length and the CUTLASS FP4 backend. This launcher line is the engine's public-drafter command with the Tendem repository name in its place.

| If you want | Start here |
|---|---|
| Published BF16 drafter | The commands above. [Model card](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2) |
| Experimental 4-bit drafter | Same engine, plus the opt-in switch. Stock SGLang 0.5.23 does not load it. [Model card](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4#quick-start) |
| The same BF16 file on Apple Silicon | AX Engine loads it in the public drafter's place. The recorded check is a development run on M2 Ultra. [Record](backends/mlx/benchmarks/results/ax-draft-scale/TENDEM-DFLASH2-MLX.md) |
| This repository's source | [Prepare a workspace](#prepare-a-workspace) |

## Contents

- [Quick start](#quick-start)
- [How a token is chosen](#how-a-token-is-chosen)
- [Drafters](#drafters)
- [Measured throughput](#measured-throughput): [Qwen4 on RTX PRO 6000](#qwen4-35b-on-rtx-pro-6000) · [Qwen4 on M2 Ultra](#qwen4-35b-on-apple-m2-ultra) · [Earlier Qwen4 studies](#earlier-qwen4-studies) · [Published 27B drafter](#qwen38-27b-published-drafter) · [4-bit drafter](#a-4-bit-drafter) · [Tendem v2](#tendem-v2) · [MLX tree shape](#mlx-tree-shape) · [Native drafter](#native-drafter)
- [Project status](#project-status)
- [Prepare a workspace](#prepare-a-workspace)
- [Layout](#layout)
- [Related projects](#related-projects)
- [License](#license)

## How a token is chosen

![Tendem proposes, the target verifies, and the committed tokens are the target's decision.](docs/images/how-a-token-is-chosen.svg)

Charts below use the AX Engine palette. Public DFlash2 is orange. Tendem is green. The background is `#f5f8fc`. Compare bars only inside one chart. A tok/s from a four-head server does not stand in for a tok/s from a server that loaded one drafter.

## Drafters

Three MLX drafters share one runtime. DFlash2 is the comparison baseline.

| Drafter | What it is |
|---|---|
| Original AX Draft | An independently initialized head over a shortlist vocabulary, configured by `ax-draft.json`. Teacher recordings come from the `ax_draft_teacher` binary. Training is `backends/mlx/scripts/train_ax_draft.py`. |
| Resident | A separate small model with its own request-local cache. Prompt and context gates decide whether a request is admitted. |
| Fitted | A narrowed, quantized copy of the target's own MTP block, self-fed for up to four proposals and read out through a compact vocabulary. `fit_distilled_mtp.py` trains it. `mtp.rs` serves it. |

The CUDA line starts from the public DFlash2 drafter that AX Engine for SGLang already serves and retrains that drafter.

| Checkpoint | Role |
|---|---|
| [AX-Qwen3.8-27B-Tendem-DFlash2](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2) | Published BF16 fine-tune. In the reports it is `B16L42`. Served in place of public DFlash2 with 16 draft tokens. |
| [AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4) | Experimental 4-bit copy of that drafter. Stock SGLang 0.5.23 does not load it. Use the BF16 drafter unless you want to test this one. |

The [collection](https://huggingface.co/collections/AutomatosX/ax-tendem-drafters-for-qwen-38-27b-6b0ebb30eaafba227b16632d) lists the target pack with the two drafters. Both model cards open with a quick start, and both repositories carry a `tendem.json` pairing record.

The MLX server loads a draft only when `AX_MLX_EXPERIMENTAL_AX_DRAFT_DIR` is set, and then requires prefix caches off and one concurrent request. The eligible decode is greedy, with no logits processor, tool call, structured output or think budget. Every experimental switch is an environment variable (`AX_DRAFT_EXPERIMENT_*`, `AX_MLX_EXPERIMENT_*`). The server logs a marker when the switch takes effect.

## Measured throughput

Updated 2026-12-04 UTC. Each table is one study. The bar label is the change against public DFlash2 inside that chart. Intervals resample prompts on that host unless the study says otherwise. CUDA rows are from rented RTX PRO 6000 hosts. M2 rows are development results. Nothing here is an Apple M5 qualification.

The full write-up, the training scripts and the list of what was not measured are in the [results record](docs/results.md).

### Qwen4-35B on RTX PRO 6000

Tendem's learned rank-512 head with FP8 nomination, on one RTX PRO 6000 Blackwell. Both drafters share the same stable target. Batch one. The public column pools both captured graphs and both launches.

![Qwen4 FP8 nomination against public DFlash2. Natural stop and 64 tokens, 24 and 36 prompts.](docs/figures/qwen4-rtx-fp8-nomination.svg)

| Frozen panel | Output limit | Public DFlash2, tokens/s | Tendem FP8, tokens/s | Gain over public (95% interval) | FP8 gain over learned BF16 |
|---|---|---:|---:|---:|---:|
| 24 prompts | Natural stopping | 292.39 | 300.01 | +2.61% (+2.13% to +3.02%) | +0.57% |
| 36 prompts | Natural stopping | 278.79 | 287.15 | +3.00% (+1.44% to +4.75%) | +0.51% |
| 24 prompts | Exactly 64 tokens | 239.45 | 250.91 | +4.79% (+3.32% to +6.84%) | +0.65% |
| 36 prompts | Exactly 64 tokens | 241.46 | 252.77 | +4.68% (+2.68% to +7.39%) | +0.70% |

Against direct greedy decoding at natural stopping, FP8 matched 12/24 and 14/36 complete outputs per launch. Direct itself repeated all 60. FP8 matched the learned BF16 head on all 240 requests across both launches and stopping policies.

| Natural-stop task checks per launch | 24 prompts, FP8 / public / direct | 36 prompts, FP8 / public / direct |
|---|---|---|
| Executable HumanEval | 1/8 · 1/8 · 1/8 | 1/12 · 1/12 · 1/12 |
| GSM8K final answer | 3/8 · 3/8 · 3/8 | 7/12 · 7/12 · 6/12 |
| English response count | 2/2 · 2/2 · 2/2 | 3/3 · 3/3 · 3/3 |

Three blinded judges scored natural-stop answers without model labels. The multilingual row is a separate check from the English count above.

| Majority pass count | Direct | Public DFlash2 | Tendem FP8 | Tendem W4A16 |
|---|---:|---:|---:|---:|
| English chat | 5/10 | 6/10 | 6/10 | 5/10 |
| Multilingual chat | 4/10 | 6/10 | 5/10 | 5/10 |

The same head with one drafter per server, four fresh launches:

![Qwen4 FP8 nomination with one drafter per server.](docs/figures/qwen4-rtx-one-drafter.svg)

| Panel | Length | Public, tokens/s | Tendem FP8, tokens/s | Gain (95% interval) | Gain by launch pair |
|---|---|---:|---:|---:|---|
| 24 | Natural | 275.60 | 294.96 | +7.02% (+4.06% to +9.75%) | +11.10%, +2.81% |
| 24 | 64 tokens | 224.61 | 245.23 | +9.18% (+6.61% to +11.57%) | +12.84%, +5.36% |
| 36 | Natural | 269.33 | 278.76 | +3.50% (+1.02% to +6.00%) | +3.81%, +3.18% |
| 36 | 64 tokens | 232.38 | 243.43 | +4.76% (+1.43% to +8.27%) | +5.08%, +4.41% |

[Serving recipe, per-launch results and the blinded check](backends/sglang/benchmarks/qwen4_35b/stable/README.md#fp8-nomination-on-a-repeatable-target)

### Qwen4-35B on Apple M2 Ultra

Development host. The learned rank-512 readout stored as unsigned 8-bit affine weights. Both drafters were resident, and the order reversed on a second pass. All 2,171 and 3,585 output tokens per pass matched direct decoding.

![Eight-bit Qwen4 nomination against public DFlash2 on an M2 Ultra.](docs/figures/qwen4-m2-affine8.svg)

| Mixed-domain panel | Public DFlash2 | Affine Tendem | Change vs public (95% interval) | Change vs the same learned readout in BF16 |
|---|---:|---:|---:|---:|
| 24 prompts | 42.56 | 43.73 | +2.75% (+2.25%, +3.23%) | +0.18% (−0.31%, +0.66%) |
| 36 prompts | 42.58 | 44.18 | +3.76% (+3.23%, +4.26%) | +0.42% (+0.06%, +0.79%) |

Rates are output tokens/s. Direct alone measured 43.14 and 46.44 tokens/s in separate processes, so it is not on the chart. [Reconstruction](backends/mlx/benchmarks/qwen4-35b/README.md#eight-bit-nomination-on-apple-m2-ultra)

### Earlier Qwen4 studies

Each row is its own comparison. Do not read a column down the table as one experiment.

| Study | Host | Result |
|---|---|---|
| Learned rank-512 readout, full vocabulary | M2 Ultra | 44.31 vs 42.93 tok/s on 36 requests (+3.22%) and 44.46 vs 43.14 on 24 (+3.05%). Both matched every direct greedy output. Direct measured 46.88 and 46.76. The same readout algorithm was 0.72% and 0.82% faster than an untrained equal-rank basis. |
| Learned readout, shared running server | RTX PRO 6000 | 298.73 vs 287.01 tok/s on 24 prompts (+4.08%) and 284.99 vs 279.96 on 36 (+1.80%). Fixed 64-token gains against two resident public copies were +2.88% (+1.71% to +4.05%) on 36 and +2.24% (−0.65% to +5.15%) on 24. After a restart the 36-prompt fixed-length gain was +1.39% (−1.18% to +3.80%). An earlier separate-launch benchmark was 4.00% slower than public DFlash2. |
| 5,376-wide student plus multilingual compact head | M2 Ultra | 44.46 vs 42.38 tok/s on 24 new requests (+4.92%, +4.32% to +5.47%). All 2,270 target tokens matched. With identical compact settings the difference was +0.115% (−0.067% to +0.299%). Direct measured 48.31. |
| Canonical routing, ranked head | RTX PRO 6000 | 293.74 vs 293.11 tok/s on 24 prompts (+0.21%, −2.65% to +2.94%). Task scores were equal. Fixing expert row order made 42/42 repeated expert outputs identical on recorded inputs. The target change is an experimental switch. |
| Learned multilingual rows | M2 Ultra | 41.03 vs 38.37 tok/s (+6.95%) on 48 requests, four topics and 12 response languages, with identical outputs. Against the released compact vocabulary, +0.70%. Against equally many random rows, +0.77%. |
| Dense 5,376-wide BF16 student | M2 Ultra | 5.97% fewer draft parameters. +0.29% vs stock on 24 new prompts, and −0.17% (−0.40% to +0.07%) on 48 further prompts. Both studies matched direct output token for token. The speed advantage did not replicate. |
| Narrower draft MLPs | M2 Ultra | 11.94% fewer parameters on 36 new requests, all 4,143 direct tokens matched, throughput 43.24 to 42.93 tok/s (−0.73%, −1.03% to −0.42%). |
| W4A16 draft MLPs on the stable target | RTX PRO 6000 | 314.26 vs 291.39 tok/s on the 24 natural-stop prompts (+7.85%, +5.52% to +10.52%) and 285.09 vs 278.13 on 36 (+2.50%, −0.01% to +5.01%). Holdout math was 6/12, public 7/12, direct 6/12. |

[MLX experiments](backends/mlx/benchmarks/qwen4-35b/README.md) · [CUDA crossover](backends/sglang/benchmarks/qwen4_35b/README.md#same-server-cuda-crossover) · [Stable target, including W4A16](backends/sglang/benchmarks/qwen4_35b/stable/README.md)

### Qwen3.8-27B published drafter

`B16L42` is the published fine-tune. `B16L43` is the other seed of that recipe. `B16P42` is the earlier checkpoint trained with the CodeAlpaca prompts, and it is not published. Lattice tree, one request, 200 prompts × 256 tokens. The interval resamples prompts and does not cover hosts or seeds.

![Published drafter against public DFlash2 on three RTX PRO 6000 hosts.](docs/figures/qwen38-published-drafter.svg)

| Prompts | Host | `B16L42` | `B16L43` | `B16P42` |
|---|---|---|---|---|
| First holdout | Third | +5.9% (3.9 to 8.0) | +6.2% (3.8 to 8.5) | +6.8% |
| First holdout | First | +5.5% (3.3 to 7.8) | not run | +6.1% |
| Second holdout | First | +3.5% (−0.1 to 7.1) | +0.4% (−2.6 to 3.4) | +3.5% |
| Second holdout | Second | +5.9% (2.5 to 9.3) | +2.6% (−0.5 to 5.8) | +5.2% |
| Second holdout | Third | +3.8% (0.3 to 7.2) | +0.7% (−2.2 to 3.6) | +4.1% |

The second holdout was fixed before any drafter ran on it. `B16L42` passes 845 of 921 task problems on one host and 850 on another. Direct decoding passes 845. At four and eight concurrent requests, `B16L42` is 5.8% and 6.1% faster on the 32-node tree.

[Full record](docs/results.md#cuda-the-published-drafter)

### A 4-bit drafter

The published drafter with its MLP matrices in NVFP4, rounded to nearest by [AX Quant](https://github.com/defai-digital/ax-quant) without training. The chart is the change against the same drafter in BF16, on the same GPU before and after.

![Four-bit drafter against its BF16 weights.](docs/figures/qwen38-nvfp4-drafter.svg)

| Host, GPU | FP4 backend | 4-bit against BF16 | Code | Math | Chat |
|---|---|---|---|---|---|
| First, GPU 1 | CUTLASS | +3.5% (0.2 to 6.8) | −2.6% | +6.5% | +5.9% |
| First, GPU 1 | cute-dsl | +4.6% (1.4 to 7.8) | +1.5% | +7.2% | +5.4% |
| Fourth, GPU 0 | CUTLASS | +3.6% (0.1 to 7.1) | −3.4% | +8.9% | +5.8% |
| Fourth, GPU 1 | CUTLASS | +5.7% (1.8 to 9.7) | +8.0% | +7.5% | +4.0% |
| Fourth, GPU 2 | cute-dsl | +4.7% (1.4 to 7.9) | +1.7% | +7.4% | +5.4% |
| Fourth, GPU 3 | cute-dsl | +4.1% (1.1 to 7.0) | +0.5% | +6.1% | +5.4% |

Against the public drafter on the fourth host it is 7.4% faster with CUTLASS and 9.1% faster with cute-dsl. Task quality on that host, 921 problems:

| FP4 backend | Direct decoding | Public drafter | `B16L42` BF16 | 4-bit |
|---|---:|---:|---:|---:|
| CUTLASS | 845 | 851 | 845 | 844 |
| cute-dsl | 845 | 850 | 845 | 852 |

Stock SGLang does not load this checkpoint. The lanes used an opt-in switch in the server process. [Full record](docs/results.md#cuda-a-4-bit-drafter)

### Tendem v2

Eight block-16 fine-tunes of the public drafter, one RTX PRO 6000, lattice tree, one request, 200 holdout prompts × 256 tokens. The public drafter served 269.5 tok/s. These checkpoints are not published: their training text includes the CodeAlpaca prompts. Two seeds of one recipe are 3.0 points apart, so the measurements do not order the recipes.

![Tendem v2 fine-tunes against public DFlash2.](docs/figures/qwen38-tendem-v2.svg)

| Drafter | Training text and token loss | Change |
|---|---|---:|
| `B16U42` | Text equal to direct decoding, cross-entropy | +3.4% |
| `B16LD42-b2` | That text, LK-λ with D-PACE position weights | +5.8% |
| `ft-b16-a` | Stock-route text, cross-entropy | +5.6% |
| `B16P42` | The same recipe, repeated through the recorded pipeline | +7.3% |
| `B16P43` | The `B16P42` recipe with training seed 43 | +4.3% |
| `B16PQ42h` | The `B16P42` recipe with features captured from the NVFP4 body | +5.7% |
| `B16PLD42` | Stock-route text, LK-λ with D-PACE position weights | +6.4% |
| `B16A42` | 1.57 times the stock-route text, cross-entropy | +5.4% |

Over 164 HumanEval, 257 MBPP and 500 GSM8K problems, no drafter passes fewer than direct decoding (845). The fine-tunes pass 848 to 852. [Full record](docs/results.md#cuda-tendem-v2)

### MLX tree shape

Development measurement on an M2 Ultra, 60 holdout prompts, counted in verify rounds.

| Comparison | Tokens committed per round |
|---|---|
| 16-row tree over a 16-token block, against the default 8×8 shape | 1.214× (1.176 to 1.258), fewer rounds on 60 of 60 prompts |
| Published drafter against the public drafter, 16-row shape | 1.087× (1.070 to 1.103) |
| Published drafter against the public drafter, default shape | 1.058× (1.036 to 1.089) |

On that M2 Ultra a 16-row round costs almost twice an 8-row round, and these lanes are slower than direct decoding. No M5 rate is measured. [Record](backends/mlx/benchmarks/results/ax-draft-scale/TENDEM-DFLASH2-MLX.md#a-16-token-block-on-the-tree)

### Native drafter

On the latest 200-prompt run, the experimental native Fresh v3 drafter reached 81.27% of public DFlash2 speed. Ordinary continuation measured 0.34% below fresh v3, and a 25% mixture of early misses measured 1.82% below it. Both paired 95% intervals included parity. Task quality for these checkpoints is still unmeasured. [Native benchmark](backends/sglang/results/rtx_pro_6000_tendem_native/README.md#200-prompt-speed-benchmark)

## Project status

The published BF16 drafter is `B16L42`. On 200 prompts that no drafter was selected on, it is 3.5%, 5.9% and 3.8% faster than the public drafter on three hosts. On the holdout the earlier fine-tunes were compared on, it is 5.5% and 5.9% faster. It passes 845 and 850 of 921 task problems on two hosts. Direct decoding passes 845. The other training seed gains 0.4%, 2.6% and 0.7% on the new prompts, so part of the margin is the seed. Training omitted the CodeAlpaca prompts.

Releases are tagged from v0.2.0. The dated measurement notes, from the 16-token MLX block through the 4-bit drafter and Tendem v2, are in the [results record](docs/results.md#project-status). [GitHub releases](https://github.com/defai-digital/ax-tendem/releases)

What this record does not contain: a chat quality check beyond the blinded Qwen4 screen, sampling, long contexts, other targets or GPUs, an M5 speed run, and a 4-bit drafter loaded by stock SGLang. The tree route on the NVFP4 pack is not token-identical to direct decoding with any drafter. The project's measure is task quality.

## Prepare a workspace

```sh
git clone https://github.com/defai-digital/ax-tendem.git
cd ax-tendem
python3 tools/materialize.py mlx
python3 tools/materialize.py sglang
```

`materialize.py` writes `.build/mlx` or `.build/sglang` and refuses a directory that already exists. Pass `--output` for another destination, or `--upstream` for a local clone of the upstream repository. Install dependencies from the upstream instructions in the prepared workspace. For MLX, use the version recorded in `.build/mlx/mlx.version`.

The CUDA study scripts do not run inside that materialized tree. They import helpers from an AX Engine for SGLang 0.6.4 checkout at [`b7812df`](https://github.com/defai-digital/ax-engine-sglang/commit/b7812dffb083b867db443cbf3f4addc541ee9bbc), passed as `--source`. The `base` revision in `sources.json` is older than that checkout.

Edit the tracked files under `backends/`. To keep an existing workspace's build cache, copy a changed file to the same relative path there. `git -C .build/mlx diff HEAD -- <path>` shows what the overlay changed in a file that also exists upstream.

```sh
cd .build/mlx
cargo test --locked -p ax-engine-mlx --lib fitted_draft_quantization_preserves_width_and_the_target_tensor_map
cargo build --locked --release -p ax-engine-server
```

The workspace pins the Rust toolchain. The unit suite expects `RUST_TEST_THREADS=1`, `MLX_ENABLE_TF32=0` and `GATED_DELTA_CHUNK=8`, which `.cargo/config.toml` sets. `mlx-sys` links the MLX library from the wheel named by `mlx.version`.

[Install notes and where each result lives](docs/README.md)

## Layout

`backends/mlx` and `backends/sglang` are overlays on the upstream revisions in [backends/sources.json](backends/sources.json). Each entry has a `base` revision, which `tools/materialize.py` checks out, and a `source` revision, which records where the overlay files originated. `.build/` is a local workspace and is not committed. `research/` holds the MLX fitting scripts. Historical names keep the AX Draft spelling (`ax-draft.json`, `train_ax_draft.py`, `AX_DRAFT_EXPERIMENT_*`, `--ax-fitted-*`).

`compare_dflash2.py` is the MLX serving harness. `qualify_fitted_draft.py` runs paired repeats and records whether the host is M5 or later as `qualifying_hardware`. The scripts under `research/` compare self-fed proposals, quantization and teacher-state alignment. Run them from `research/`. Two small safetensors files in the repository are fixtures for the routing gates. Target and draft checkpoints are passed by path.

## Related projects

- [AX Quant](https://github.com/defai-digital/ax-quant) quantizes checkpoints and builds AXQ packs.
- [AX Engine](https://github.com/defai-digital/ax-engine) runs models on Apple Silicon with MLX.
- [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang) runs CUDA inference and speculative verification through SGLang.

## License

AX Tendem is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Releases before 2026-11-30, up to and including commit `b24a16f`, were published under the MIT License. Copies obtained under those terms keep them.

Files imported from AX Engine and AX Engine for SGLang keep Apache-2.0 and their own notices. The upstream revisions are in `backends/sources.json`. `docs/figures/chart_style.py` is adapted from AX Engine for SGLang under the same license. Code reused from MIT-licensed projects keeps its MIT notice, including the SpecForge lines quoted by `specforge-realized-anchors.patch`.

Target and draft checkpoints and their training datasets follow their publishers' terms. The Qwen3.8-27B public DFlash2 drafter is Apache-2.0. The pinned RadixArk Qwen4-35B-A3B-Dflash2 snapshot contains no license file or license declaration. The 35B experiment distributes code and measurements. A drafter fine-tuned from it is a modified copy of those weights. The licence grants no right to use the Tendem or AX Tendem names.
