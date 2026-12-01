# AX Tendem

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

AX Tendem develops Tendem, a speculative drafter. The drafter proposes tokens. The target language model verifies every proposal and decides the output. A change is accepted on task quality: on the same prompts the draft route must pass the task checks as often as direct decoding of the target. Speed is compared with the public DFlash2 drafter on the same route, host and prompts. A token stream identical to direct decoding is a diagnostic. A result that depends on that match says so.

The primary deployment target is MLX on Apple M5 and later. M2 and M4 measurements are development results. The SGLang side is a PyTorch reference and CUDA kernels on [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang).

## Project status

- [v0.2.0](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.0) is the first tagged release. It is a source release: the MLX and SGLang overlays, the training and study tools, and the Tendem v2 CUDA record. It contains no model weights.
- Tendem v2 on CUDA: eight block-16 fine-tunes of the public DFlash2 drafter are 3.4% to 7.3% faster than it on the lattice tree, 5.5% on average, and over HumanEval, MBPP and GSM8K together each passes at least as many problems as direct decoding. Two seeds of one recipe are 3.0 points apart, so the recipes are not ranked. Details are in [CUDA: Tendem v2](#cuda-tendem-v2).
- In progress (2026-11-30): measurements on rented RTX PRO 6000 hosts with an AX Quant target pack and AX Engine for SGLang, and the first public drafter. So far: a tree-aware loss term did not make the drafter faster and is not adopted; an AX Quant W4A16 pack of the target is 32% faster than the public pack in direct decoding and 6.9% slower on the 32-node tree, and its tree route passes four task problems fewer than its direct decoding; AX Engine for SGLang 0.7.0 serves the tree at the speed of 0.6.4; `B16P42` stays 3.5% to 4.6% ahead of the public drafter on the tree at four and eight requests. The drafter that will be published is being retrained without the CodeAlpaca prompts, whose source repository carries a non-commercial data licence, and measured on a second holdout that no drafter was selected on. No weights are published yet. The [status record](backends/sglang/results/rtx_pro_6000_tendem_release/REPORT.md) has the numbers and what is still running.
- The source and the training tools are public under [Apache-2.0](LICENSE). Fine-tuned Tendem v2 checkpoints are identified by SHA-256 in the CUDA reports and are not in this repository.
- CUDA development results cover greedy decoding of an NVFP4 Qwen 3.8 27B pack on one RTX PRO 6000. The [first measurements](backends/sglang/results/rtx_pro_6000_tendem_v2/REPORT.md) and the [task-quality record](backends/sglang/results/rtx_pro_6000_tendem_clean/REPORT.md) are the source for the numbers below. Over HumanEval, MBPP and GSM8K together, no fine-tuned drafter passes fewer problems than direct decoding; two pass one or two fewer on HumanEval alone. Chat has no task score. Sampling, and a fine-tuned drafter under concurrent load on the lattice tree, have not been measured. An upstream SGLang wheel and vLLM have not been measured.
- [MLX development results](backends/mlx/benchmarks/results/ax-draft-scale/README.md) include M2 and M4 runs. Speed qualification on M5 or later is still pending.

## Related projects

- [AX Quant](https://github.com/defai-digital/ax-quant) quantizes checkpoints and builds AXQ packs.
- [AX Engine](https://github.com/defai-digital/ax-engine) runs models on Apple Silicon with MLX.
- [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang) runs CUDA inference and speculative verification through SGLang.

## Layout

`backends/mlx` and `backends/sglang` are overlays on the upstream revisions in [backends/sources.json](backends/sources.json). Each entry has a `base` revision, which `tools/materialize.py` checks out, and a `source` revision, which records where the overlay files originated. `.build/` is a local workspace and is not committed. `research/` holds the MLX fitting scripts. Historical names keep the AX Draft spelling (`ax-draft.json`, `train_ax_draft.py`, `AX_DRAFT_EXPERIMENT_*`, `--ax-fitted-*`).

## Prepare a workspace

```sh
git clone https://github.com/defai-digital/ax-tendem.git
cd ax-tendem
python3 tools/materialize.py mlx
python3 tools/materialize.py sglang
```

`materialize.py` writes `.build/mlx` or `.build/sglang` and refuses a directory that already exists. Pass `--output` for another destination, or `--upstream` for a local clone of the upstream repository. Install dependencies from the upstream instructions in the prepared workspace. For MLX, use the version recorded in `.build/mlx/mlx.version`.

The CUDA study scripts do not run inside that materialized tree. They import `tree_width_study.py`, `ab_adaptive_width.py` and `bench_27b_nvfp4.py` from an AX Engine for SGLang 0.6.4 checkout at [`b7812df`](https://github.com/defai-digital/ax-engine-sglang/commit/b7812dffb083b867db443cbf3f4addc541ee9bbc), passed as `--source`. The `base` revision in `sources.json` is older than that checkout.

Edit the tracked files under `backends/`. To keep an existing workspace's build cache, copy a changed file to the same relative path there. `git -C .build/mlx diff HEAD -- <path>` shows what the overlay changed in a file that also exists upstream.

Build and test the MLX runner from the prepared workspace:

```sh
cd .build/mlx
cargo test --locked -p ax-engine-mlx --lib fitted_draft_quantization_preserves_width_and_the_target_tensor_map
cargo build --locked --release -p ax-engine-server
```

The workspace pins the Rust toolchain. The unit suite expects `RUST_TEST_THREADS=1`, `MLX_ENABLE_TF32=0` and `GATED_DELTA_CHUNK=8`, which `.cargo/config.toml` sets. `mlx-sys` links the MLX library from the wheel named by `mlx.version`.

## Drafters

Three MLX drafters share one runtime. DFlash2 is the comparison baseline.

1. **Original AX Draft.** An independently initialized head over a shortlist vocabulary, configured by `ax-draft.json`. Teacher recordings come from the `ax_draft_teacher` binary. Training is `backends/mlx/scripts/train_ax_draft.py`.
2. **Resident.** A separate small model with its own request-local cache. Prompt and context gates decide whether a request is admitted.
3. **Fitted.** A narrowed, quantized copy of the target's own MTP block, self-fed for up to four proposals and read out through a compact vocabulary. `fit_distilled_mtp.py` trains it. `mtp.rs` serves it.

The CUDA line starts from the public DFlash2 drafter that AX Engine for SGLang already serves and retrains that drafter.

The MLX server loads a draft only when `AX_MLX_EXPERIMENTAL_AX_DRAFT_DIR` is set, and then requires prefix caches off and one concurrent request. The eligible decode is greedy, with no logits processor, tool call, structured output or think budget. Every experimental switch is an environment variable (`AX_DRAFT_EXPERIMENT_*`, `AX_MLX_EXPERIMENT_*`). The server logs a marker when the switch takes effect.

## CUDA: Tendem v2

Tendem v2 retrains the public drafter for the route it is served on: 16-token blocks, the NVFP4 Qwen 3.8 27B pack, greedy decoding, thinking off. Every figure below is from one RTX PRO 6000 Server Edition (SM120, 96 GB), a rented development host, with SGLang 0.5.23 and ax-engine-sglang 0.6.4 at `b7812df`. Each fine-tune is one epoch from the public weights, served under the public `config.json`. One recipe has two training seeds; every other has one. The text is 18,000 conversations unless the row says otherwise.

On the 16-block, 32-node lattice tree, one request at a time, 200 holdout prompts × 256 tokens, against the public drafter at 269.5 tok/s:

| Drafter | Training text and token loss | Change |
| --- | --- | ---: |
| `B16U42` | text equal to direct decoding, cross-entropy | +3.4% |
| `B16LD42-b2` | that text, LK-λ with D-PACE position weights | +5.8% |
| `ft-b16-a` | stock-route text, cross-entropy (first record, measured again) | +5.6% |
| `B16P42` | the same recipe, repeated through the recorded pipeline | +7.3% |
| `B16P43` | the `B16P42` recipe with training seed 43 | +4.3% |
| `B16PQ42h` | the `B16P42` recipe with features captured from the NVFP4 body | +5.7% |
| `B16PLD42` | stock-route text, LK-λ with D-PACE position weights | +6.4% |
| `B16A42` | 1.57 times the stock-route text, cross-entropy | +5.4% |

The first measurement, before the recorded pipeline, was +5.6% overall (code +12.1%, math +7.8%, chat +2.5%). The eight fine-tunes gain between +3.4% and +7.3%, +5.5% on average. Two seeds of one recipe are 3.0 points apart (+7.3% and +4.3%), which is as much as any recipe differs from another, so the measurements do not order the recipes: neither the training text, the LK-λ loss, their combination, 1.57 times the text, nor features from the quantized target is shown to gain more than a seed does.

Task quality uses answers of natural length, stopped at the stop token or at 1,024 tokens: 164 HumanEval, 257 MBPP and the first 500 GSM8K test problems. Over all 921 problems no drafter passes fewer than direct decoding (845); the fine-tunes pass 848 to 852. On HumanEval alone `B16P43` passes one fewer and `B16PQ42h` two fewer than direct decoding. Every speculative lane has a one-sided 95% lower bound on the pass-rate difference between −0.13 and −0.67 points. No margin was fixed before the measurement, and a difference of a few problems is not a property of the drafter: the same public drafter passes different problems on two hosts. On those answers the fine-tunes are 2% to 7% faster than the public drafter on the same GPU.

On SGLang's own DFlash algorithm, with `SGLANG_PLUGINS=none`, `B16P42` is 6.6% faster than the public drafter at block 16 and one request, and `B16LD42-b2` is 5.2% faster. The lattice tree is about 50% faster than that route with the public drafter (269.5 against 180.5 tok/s) and with `B16P42` (288.9 against 192.3). At eight requests the public drafter's own two launches differ by 1.5% at block 16, so only `B16P42`'s gain there is resolved. The answers on this route were not scored. The SGLang package is the 0.5.23 install in the ax-engine-sglang environment.

The tree does not reproduce direct decoding token for token. On this holdout, 14 to 20 of 200 requests match, with every drafter, the public one included. The engine's verified chain-8 route (`AX_QUALITY_PROFILE=verified`) does match, on 200 of 200 requests at one request and at eight, when the server is started with `--max-prefill-tokens 1`. Without that limit, batched prefill of prompts longer than 128 tokens changes the stream. The verified route runs at about 62% of the tree's speed (167.5 against 269.5 tok/s). Fine-tuning there buys 1% to 2%: the block-8 arms need about 1% fewer verify rounds for the same 51,200 tokens, and `ft-b16-a` needs 2.1% fewer.

Chat limits the tree. It takes 57% of the public drafter's time on this holdout. Its rounds end the same way before and after fine-tuning: about 45% on a token outside the 16 candidates, about 54% on a candidate the 32-node tree did not select, and under 1% at the end of the block.

These did not pay on this host: a learned path scorer over the drafter's own scores, longer or shorter draft blocks, 64 tree nodes, where the block-8 training anchors were placed, more text from the same generator, and a target pack that keeps the output head in BF16 (8.7% slower on the tree with the public drafter; `B16P42` is 4.8% faster than the public drafter on that pack too).

The measurements do not show a chat quality check, more than two seeds of one block-16 recipe or a second seed of any other, concurrency above one on the tree with a fine-tuned drafter, sampling, long contexts, other targets, an upstream SGLang wheel, vLLM, or any MLX or M5 result.

### Scripts

The study scripts are in `backends/sglang/benchmarks/sglang/`. Pass the 0.6.4 checkout as `--source`. Run a script with `--help`.

- `tendem_prompts.py` builds a fitting prompt set disjoint from the holdout, and a second holdout from splits nothing was trained, fitted or scored on (`--code-set mbpp --math-split test --math-skip 500 --chat-split test_sft`).
- `tendem_scorer.py` fits and replays path scorers on `AX_LATTICE_TRACE` recordings.
- `tendem_block_study.py` serves the lattice tree at other block and node counts, or with another drafter (`--draft DIR --tag NAME-`), with repeated passes.
- `tendem_summary.py` writes a receipt of the lanes, including exact-output counts against a reference lane. The upstream study sends prompts as code, then math, then chat, and the summary accounts for that order.
- `tendem_round_ends.py` counts, from lattice traces, where a round ends: the target token is outside the candidates, a candidate the tree did not select, or the block is exhausted. `--requests` refuses a trace that holds another number of requests.
- `tendem_paired.py` pairs each prompt's request time under two drafters and reports the ratio of tokens per second with an interval that resamples prompts within families.
- `tendem_quality.py` scores HumanEval, MBPP and GSM8K answers of a served lane against direct decoding, and reports the rate on answers of natural length. It executes model-written Python. Run it on a disposable host.
- `tendem_exact.py` counts the requests whose token stream equals direct decoding on the verified profile, and the verify rounds each drafter needs.
- `tendem_onpolicy.py` writes training text on the verified chain-8 route with the block starts that route realized, audits a sample against direct decoding, and builds the pre-tokenized rows SpecForge trains on.

### Training

Training uses [SpecForge](https://github.com/sgl-project/SpecForge) at `01ee4bd`. `backends/sglang/training/tendem/` holds the configs and the scripts.

- `tendem-ft.yaml` is the B300 config. `tendem-clean-rtx.yaml` is the RTX PRO 6000 config. `draft-b8.yaml` and `draft-b16.yaml` are the draft architectures.
- `regen.sh` and `regen-large.sh` generate on-policy data with the served pack.
- `train-arm.sh` trains and stages a verified export. `clean-arms.sh` is its two-slot wrapper for a four-GPU pod. `train_curve.py` summarizes a training log.
- `dflash2_tree.py` is a tree term for the selector loss: it rebuilds the served 32-node tree from a training batch and penalizes the target's nodes that fall out of it. `specforge-tree-loss.patch` applies it to SpecForge (it contains the realized-anchors patch), and `test_dflash2_tree.py` checks it against the offline replay of the served tree. Against the cross-entropy run of its seed it serves 1.8% slower on one seed and 2.6% faster on the other, and it is not adopted ([status record](backends/sglang/results/rtx_pro_6000_tendem_release/REPORT.md)).
- `release_corpus.py` selects the training rows of a drafter that is published: the recorded rows without a prompt source, filled up from a second file of the same generator.
- `specforge-realized-anchors.patch` adds training at marked anchor positions. The RTX arms were trained with it applied. The SpecForge lines it quotes remain under the MIT License.

The public checkpoint is converted once with SpecForge's `scripts/convert_legacy_checkpoint.py` and loaded through `initialization.weights_from`. The recorded arms capture features from the BF16 target, except `B16PQ42h`, which captures them from an NVFP4 pack that keeps a BF16 output head. The plain NVFP4 pack does not load as a capture target, because SpecForge refuses a quantized output head. The reports record the settings and the input and checkpoint checksums ([first](backends/sglang/results/rtx_pro_6000_tendem_v2/REPORT.md#conditions), [later](backends/sglang/results/rtx_pro_6000_tendem_clean/REPORT.md#conditions)).

## MLX

The lab notebook is [backends/mlx/benchmarks/results/ax-draft-scale/](backends/mlx/benchmarks/results/ax-draft-scale/README.md). Qualify speed on Apple M5 or later, against DFlash2 on the same host, target pack, tokenized prompts, output limits and warm-up. Report decode throughput, service throughput and whether the token stream matches direct decoding. M2 and M4 numbers in that notebook are development results. `qualify_fitted_draft.py` records whether the host is M5 or later as `qualifying_hardware`.

`compare_dflash2.py` is the serving harness. Its lane is `direct`, `adaptive` (DFlash2), `ax-draft` or `target-mtp`. It strips ambient `AX_*` variables and maps `--ax-fitted-*` flags onto the experiment environment. `qualify_fitted_draft.py` runs paired repeats, compares each stream with direct decoding, and fails the run if an expected log marker is missing. Adding a switch means the Rust read and its log marker, the harness flag, and the qualifier's flag, expected marker and metadata.

The scripts under `research/` compare self-fed four-token proposals, quantization and teacher-state alignment. They take explicit input and output paths and need `mlx`, `mlx_lm` and `numpy`. Run them from `research/`. Most execute at module top level, and several have hyphenated names, so they are not importable libraries. `fit_recurrent_context.py` is the most complete of the fitted-block forks. Its objectives include `state`, `margin`, `suffix-ffn`, `capture-readout` and `retrieval`.

Two small safetensors files in the repository are fixtures for the routing gates (`compact-mtp-prompt-gate.safetensors`, `resident-context-gate.safetensors`). Target and draft checkpoints are passed by path.

Record teacher continuations with `research/capture_teacher_rollouts.py`. Gather the quantized embedding rows with `research/prepare_rollout_embeddings.py`.

### Retrieval readout

A fitted PCA projection retrieves candidate rows from the compact vocabulary. The native runner then scores those rows with the original Q3 weights and biases. Target verification still uses the full target model.

Capture reached draft states with `research/fit_recurrent_context.py --objective capture-readout`. Fit a sidecar with:

```sh
python3 research/screen_factorized_readout.py \
  --rows ROWS --head HEAD --readout READOUT \
  --output report.json --export SIDECAR
```

`--selection-recall` sets the coverage target used to choose a sidecar. `--candidate-counts` lists the candidate counts tried on the selection split. For a serving run, pass `--retrieval-head SIDECAR` to `qualify_fitted_draft.py`. The sidecar's `retrieval.json` binds its tensors to the compact vocabulary by SHA-256 and rejects unknown fields. `--indexed-q3` scores the retrieved rows with the Metal kernel. The qualification log records when that kernel is used.

`research/screen_factorized_readout.py --export` writes the sidecar and `mtp/retrieval_readout.rs` reads it. A format change has to land in both.

## License

AX Tendem is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Releases before 2026-11-30, up to and including commit `b24a16f`, were published under the MIT License. Copies obtained under those terms keep them.

Files imported from AX Engine and AX Engine for SGLang keep Apache-2.0 and their own notices. The upstream revisions are in `backends/sources.json`. Code reused from MIT-licensed projects keeps its MIT notice, including the SpecForge lines quoted by `specforge-realized-anchors.patch`.

Target and draft checkpoints and their training datasets follow their publishers' terms. The public DFlash2 drafter is Apache-2.0. A drafter fine-tuned from it is a modified copy of those weights. The licence grants no right to use the Tendem or AX Tendem names.
