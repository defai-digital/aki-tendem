<div align="center">

<img src="docs/images/ax-tendem-banner.svg" alt="" width="100%">

# AX Tendem

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![MLX](https://img.shields.io/badge/MLX-Apple%20Silicon-111111)](docs/README.md#repository)
[![CUDA](https://img.shields.io/badge/CUDA-SGLang-76B900?logo=nvidia&logoColor=white)](https://github.com/defai-digital/ax-engine-sglang)

</div>

AX Tendem trains and evaluates speculative drafters for MLX and SGLang.
A drafter proposes several tokens at a time. The target model verifies
the proposals and decides which tokens to emit.

The published BF16 Qwen3.8-27B drafter is the starting point for serving
on NVIDIA. The 4-bit 27B drafter and the Qwen4-35B studies are experimental.
Apple M5 and later are the primary MLX deployment target. The M2 results
below are development measurements.

[Quick start](#quick-start) · [Components and workflow](#components-and-workflow) · [Measured throughput](#measured-throughput) · [Prepare a workspace](#prepare-a-workspace) · [Documentation](docs/README.md)

**Qwen4-35B research direction.** Native Evolution retains the public RadixArk DFlash2 backbone and evaluates AX readout, candidate-selection and precision changes independently. The current compatible route for this target is the public RadixArk drafter. Scratch training has a separate research budget. Default eligibility is evaluated per device, runtime and workload against both public DFlash2 and direct decoding. [Development plan and qualification criteria](backends/mlx/benchmarks/qwen4-35b/evolution-protocol.md)

## Quick start

Serve the [published BF16 drafter](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2)
on Linux with Python 3.11 or 3.12, a CUDA 13 driver, and a
[supported NVIDIA GPU](https://github.com/defai-digital/ax-engine-sglang#supported-platforms).
The target and drafter use about 20.1 GB and 3.7 GB of weights respectively.
Allow additional GPU memory for caches and CUDA graphs.

Install the AX Engine for SGLang 0.6.4 wheel used in the published study.
This wheel installs SGLang 0.5.23 with the add-on.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install \
  https://github.com/defai-digital/ax-engine-sglang/releases/download/v0.6.4/ax_engine_sglang-0.6.4-py3-none-any.whl

ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 \
  --host 127.0.0.1 --port 30000 \
  --speculative-algorithm FC1_DFLASH_TREE \
  --speculative-draft-model-path AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2 \
  --speculative-num-draft-tokens 16
```

Keep the explicit 16-token draft length. The checkpoint was trained with
that length and shares a config that declares eight. The
[measured launch](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2#the-measured-launch)
also pins the target revision, two request slots, context length, and
CUTLASS FP4 backend.

Once the server is ready, send a greedy request from a second terminal.

```bash
curl -fsS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "RadixArk/Qwen3.8-27B-NVFP4",
    "temperature": 0,
    "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": false},
    "messages": [{"role": "user", "content": "Write a function that merges two sorted arrays."}]
  }'
```

| Other route | What to use |
| --- | --- |
| Experimental 4-bit Qwen3.8-27B drafter | The published NVFP4 checkpoint with its opt-in SGLang load hook. [Model card](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4#quick-start) |
| Qwen3.8-27B BF16 on Apple Silicon | Use the published BF16 file where AX Engine expects the public DFlash2 drafter. The recorded check used M2 Ultra. [MLX record](backends/mlx/benchmarks/results/ax-draft-scale/TENDEM-DFLASH2-MLX.md) |
| Qwen4-35B experiments | Use the matched target and reproduction recipes. The published 27B drafter pairs with 27B. [CUDA](backends/sglang/benchmarks/qwen4_35b/stable/README.md) · [MLX](backends/mlx/benchmarks/qwen4-35b/README.md) |

<a id="how-a-token-is-chosen"></a>

## Components and workflow

![AX Tendem develops a drafter offline. During inference, it proposes tokens, the target verifies them, and committed context feeds the next round.](docs/images/ax-tendem-components.svg)

The CUDA line retrains or adapts the public DFlash2 drafter. The MLX
research also explores an independently initialized shortlist head, a
separate resident drafter, and a smaller fitted copy of the target's MTP
block. The serving runtime loads the drafter alongside a compatible target.
[Drafter designs and execution requirements](docs/README.md#repository)

## Measured throughput

Speed compares Tendem with public DFlash2 on the same target, route, host
and prompts. The task-quality check compares against direct target
decoding on the same prompts. Prompt-resampling intervals are conditional
on the measured setup. [How to read a number](docs/README.md#how-to-read-a-number)

### Qwen3.8-27B published drafter

On the second holdout of 200 prompts, the published BF16 checkpoint
(`B16L42`) was **3.5%, 5.9%, and 3.8%** faster than public DFlash2 on
three RTX PRO 6000 hosts. These runs used one request at a time and a
256-token output budget. The first host's interval included zero. The
checkpoint passed 845 and 850 of 921 task problems on two hosts. Direct
decoding passed 845. [Per-host results, intervals and quality checks](docs/results.md#cuda-the-published-drafter)

![Published Qwen3.8-27B BF16 Tendem and control seeds, relative to public DFlash2 across RTX PRO 6000 studies.](docs/figures/qwen38-published-drafter.svg)

### Qwen4-35B on RTX PRO 6000

One drafter per server, batch one, with an experimental repeatable
NVFP4 target. Tendem searches for candidate IDs with FP8 and rescores
them with the original BF16 head. The measurements pool four fresh
launches on one GPU.

![Public DFlash2 followed by Tendem FP8 in the Qwen4-35B single-drafter study.](docs/figures/qwen4-rtx-one-drafter.svg)

| Frozen panel | Stopping rule | Public DFlash2 (tok/s) | Tendem FP8 (tok/s) | Gain (95% prompt interval) |
| --- | --- | ---: | ---: | ---: |
| 24 prompts | Natural stop | 275.60 | 294.96 | +7.02% (+4.06% to +9.75%) |
| 24 prompts | 64 tokens | 224.61 | 245.23 | +9.18% (+6.61% to +11.57%) |
| 36 prompts | Natural stop | 269.33 | 278.76 | +3.50% (+1.02% to +6.00%) |
| 36 prompts | 64 tokens | 232.38 | 243.43 | +4.76% (+1.43% to +8.27%) |

The same-server four-head study has its own timing and task checks.
Its FP8 head matched the learned BF16 head on all 240 requests. At natural
stopping, FP8 matched direct greedy decoding on 12/24 and 14/36 complete
outputs per launch. [Standalone launches](backends/sglang/benchmarks/qwen4_35b/stable/README.md#one-drafter-per-server) · [Four-head and blinded language checks](backends/sglang/benchmarks/qwen4_35b/stable/README.md#fp8-nomination-on-a-repeatable-target)

### Qwen4-35B on Apple M2 Ultra

The 8-bit affine readout measured 43.73 vs 42.56 tok/s on 24 prompts and
44.18 vs 42.58 tok/s on 36 prompts against public DFlash2. Both draft
lanes matched direct output token for token in the paired passes. This
study establishes no M5 throughput. [MLX method and results](backends/mlx/benchmarks/qwen4-35b/README.md)

For the experimental [4-bit 27B drafter](docs/results.md#cuda-a-4-bit-drafter),
[Tendem v2](docs/results.md#cuda-tendem-v2), and the
[native drafter](backends/sglang/results/rtx_pro_6000_tendem_native/README.md#200-prompt-speed-benchmark),
see the individual reports. [Results archive](docs/results.md) · [Releases](https://github.com/defai-digital/ax-tendem/releases)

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
