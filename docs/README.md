# AX Tendem documentation

AX Tendem trains and measures speculative drafters. The drafter proposes
tokens. The target language model verifies every proposal and decides the
output. A change is accepted when the draft route passes the task checks as
often as direct decoding of the target. Speed is compared with the public
DFlash2 drafter on the same route, host and prompts.

[README](../README.md) · [Results record](results.md) · [MLX lab notebook](../backends/mlx/benchmarks/results/ax-draft-scale/README.md)

## Install

The published drafter is served by [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang). Linux, Python 3.11 or 3.12, a CUDA 13 driver, and an NVIDIA GPU from the engine's supported list. The 0.6.4 wheel is the release the published numbers were taken on. It installs SGLang 0.5.23 with the add-on.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install \
  https://github.com/defai-digital/ax-engine-sglang/releases/download/v0.6.4/ax_engine_sglang-0.6.4-py3-none-any.whl

ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 \
  --speculative-algorithm FC1_DFLASH_TREE \
  --speculative-draft-model-path AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2 \
  --speculative-num-draft-tokens 16
```

Keep 16 draft tokens. The full request, the 4-bit drafter and the Apple Silicon note are in the [README quick start](../README.md#quick-start). The published timings used the explicit launch on the [model card](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2#the-measured-launch), which pins the target revision, two request slots, the context length and the CUTLASS FP4 backend.

To build the overlays in this repository, follow [Prepare a workspace](../README.md#prepare-a-workspace).

## How to read a number

Compare numbers inside one study. A tok/s from a four-head server does not
stand in for a tok/s from a server that loaded one drafter. A gain on an M2
Ultra does not stand in for Apple M5. A rented RTX PRO 6000 result does not
stand in for another GPU.

| Label | What it means |
|---|---|
| Development host | M2, M4, or a rented CUDA GPU. The primary deployment target is MLX on Apple M5 and later. No M5 speed qualification is recorded. |
| Task-quality gate | On the same prompts, the draft route passes the task checks as often as direct decoding. A token stream identical to direct decoding is a diagnostic, and a result that depends on it says so. |
| Public DFlash2 | The published drafter for that target, served on the same route. Orange in the charts. |
| Tendem | The drafter this repository trains or adapts. Green in the charts. |
| Interval | A prompt resample on that host, unless the study says otherwise. It does not cover hosts, seeds or launches. |

The chart colors are the AX Engine for SGLang palette: background `#f5f8fc`,
ink `#14243b`, Tendem `#37b67c`, public DFlash2 `#e36a12`. A second Tendem
seed is `#91d7b7` and an earlier checkpoint is `#0b5d36`.

Regenerate the charts from the measurements in the linked study reports:

```sh
python3 docs/figures/render_charts.py
```

The script needs matplotlib. Each chart is written next to `render_charts.py`.

## Where a result lives

| Topic | Record |
|---|---|
| Qwen4-35B FP8 nomination on RTX PRO 6000 | [CUDA experiments](../backends/sglang/benchmarks/qwen4_35b/stable/README.md#fp8-nomination-on-a-repeatable-target) |
| Qwen4-35B on Apple Silicon | [MLX experiments](../backends/mlx/benchmarks/qwen4-35b/README.md) |
| Published Qwen3.8-27B drafter, the 4-bit copy, Tendem v2 | [Results record](results.md) |
| Native drafter speed | [200-prompt benchmark](../backends/sglang/results/rtx_pro_6000_tendem_native/README.md#200-prompt-speed-benchmark) |
| MLX fitted-draft notebook | [ax-draft-scale](../backends/mlx/benchmarks/results/ax-draft-scale/README.md) |

## Repository

`backends/mlx` and `backends/sglang` are overlays on the upstream revisions
in [backends/sources.json](../backends/sources.json). `tools/materialize.py`
checks out the `base` revision and copies the overlay onto it. `.build/` is
a local workspace and is not committed. `research/` holds the MLX fitting
scripts.

```sh
git clone https://github.com/defai-digital/ax-tendem.git
cd ax-tendem
python3 tools/materialize.py mlx
python3 tools/materialize.py sglang
```

`materialize.py` refuses a directory that already exists. Pass `--output`
for another destination, or `--upstream` for a local clone of the upstream
repository. Install dependencies from the upstream instructions in the
prepared workspace. For MLX, use the version recorded in `.build/mlx/mlx.version`.

The CUDA study scripts do not run inside that materialized tree. They import
helpers from an AX Engine for SGLang 0.6.4 checkout at
[`b7812df`](https://github.com/defai-digital/ax-engine-sglang/commit/b7812dffb083b867db443cbf3f4addc541ee9bbc),
passed as `--source`. The `base` revision in `sources.json` is older than
that checkout.

Edit the tracked files under `backends/`. To keep an existing workspace's
build cache, copy a changed file to the same relative path there.
`git -C .build/mlx diff HEAD -- <path>` shows what the overlay changed in a
file that also exists upstream.

Build and test the MLX runner from the prepared workspace:

```sh
cd .build/mlx
cargo test --locked -p ax-engine-mlx --lib fitted_draft_quantization_preserves_width_and_the_target_tensor_map
cargo build --locked --release -p ax-engine-server
```

The workspace pins the Rust toolchain. The unit suite expects
`RUST_TEST_THREADS=1`, `MLX_ENABLE_TF32=0` and `GATED_DELTA_CHUNK=8`, which
`.cargo/config.toml` sets. `mlx-sys` links the MLX library from the wheel
named by `mlx.version`.

Historical names keep the AX Draft spelling (`ax-draft.json`,
`train_ax_draft.py`, `AX_DRAFT_EXPERIMENT_*`, `--ax-fitted-*`).

## Related projects

- [AX Quant](https://github.com/defai-digital/ax-quant) quantizes checkpoints and builds AXQ packs.
- [AX Engine](https://github.com/defai-digital/ax-engine) runs models on Apple Silicon with MLX.
- [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang) runs CUDA inference and speculative verification through SGLang.
