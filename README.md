# AX Tendem

AX Tendem develops Tendem, a speculative draft model that proposes tokens for a target language model to verify. The primary deployment target is MLX on Apple M5 and later. M2 and M4 measurements are development results. The SGLang integration includes a PyTorch reference and CUDA kernels.

## Project status

- The source code and training tools are public under [Apache-2.0](LICENSE). The fine-tuned Tendem v2 checkpoints are identified by their checksums in the public reports and are not available for download from this repository.
- CUDA development results cover single-request greedy decoding on AX Engine for SGLang: the [first measurements](backends/sglang/results/rtx_pro_6000_tendem_v2/REPORT.md) and the [task-quality record](backends/sglang/results/rtx_pro_6000_tendem_clean/REPORT.md). The fine-tuned drafters pass HumanEval, MBPP and GSM8K as often as direct decoding of the target, and are also faster than the public drafter on SGLang's own DFlash algorithm with the AX Engine plugin off. Chat quality, sampling and the fine-tuned drafters under concurrent load on the tree route have not been measured. An upstream SGLang wheel and vLLM are unverified configurations for Tendem v2.
- [MLX development results](backends/mlx/benchmarks/results/ax-draft-scale/README.md) include M2 and M4 runs. Performance qualification on M5 or later remains pending.

## Related projects

- [AX Quant](https://github.com/defai-digital/ax-quant) — Quantizes model checkpoints and builds AXQ packs.
- [AX Engine](https://github.com/defai-digital/ax-engine) — Runs models on Apple Silicon with MLX.
- [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang) — Runs CUDA inference and speculative verification through SGLang.

## Native backends

The source under `backends/mlx` and `backends/sglang` overlays the `base` revisions in [backends/sources.json](backends/sources.json). The `source` revisions record where the overlay files originated. Clone the repository and prepare a clean checkout for the backend you want to work on.

```sh
git clone https://github.com/defai-digital/ax-tendem.git
cd ax-tendem
python3 tools/materialize.py mlx
python3 tools/materialize.py sglang
```

The resulting workspaces are in `.build/mlx` and `.build/sglang`. Follow the upstream setup instructions in each workspace to install its dependencies. For MLX, use the MLX version in `.build/mlx/mlx.version`. Build and test the native runner from the prepared MLX workspace.

```sh
cd .build/mlx
cargo test --locked -p ax-engine-mlx --lib fitted_draft_quantization_preserves_width_and_the_target_tensor_map
cargo build --locked --release -p ax-engine-server
```

Edit the tracked sources in `backends/`. Pass a new destination with `--output` to prepare a fresh build workspace. The original training entry point is `backends/mlx/scripts/train_ax_draft.py`. The fitted draft trainer and qualification runner are in `backends/mlx/benchmarks/results/ax-draft-scale/` as `fit_distilled_mtp.py` and `qualify_fitted_draft.py`. Run these tools with `--help` in a prepared workspace. Historical filenames and flags retain the AX Draft spelling for compatibility.

Use `research/capture_teacher_rollouts.py` to record the teacher continuations and `research/prepare_rollout_embeddings.py` to gather the corresponding quantized embedding rows. Both accept explicit input and output paths.

The MLX experiments under `research/` compare self-fed four-token proposals, quantization, and teacher-state alignment. Their command-line inputs include the draft, readout and recorded continuations. Two small fitted routing fixtures accompany the historical experiments. Supply the target and draft model checkpoints separately.

## CUDA: retraining the served drafter

On CUDA, Tendem v2 starts from the public DFlash2 drafter that AX Engine for SGLang serves and retrains it for the conditions it is served under: 16-token blocks, the NVFP4 Qwen 3.8 27B pack, greedy decoding with thinking off. A drafter is accepted on task quality: on the same prompts its route must pass the task checks as often as direct decoding of the target, and its speed is compared with the public drafter on the same route, host and prompts. A token stream identical to direct decoding is reported as a diagnostic.

On one RTX PRO 6000 development host, one epoch on 18,000 conversations answered by the served target made the 16-block, 32-node lattice tree 5.6% faster at one request on 200 holdout prompts (code +12.1%, math +7.8%, chat +2.5%). Repeated through a recorded pipeline the same recipe gains 7.3%; on training text equal to direct decoding it gains 3.4%, and 5.8% with SpecForge's LK-λ token loss and D-PACE position weights. The text and the loss together gain 6.4%, and 1.57 times the text gains 5.4%, so the recipes tried sit between 5% and 7%. Each figure is one training seed. The fine-tuned drafters pass HumanEval, MBPP and GSM8K as often as direct decoding. On SGLang's own DFlash algorithm, without the AX Engine plugin, the 7.3% drafter is 6.6% faster than the public one at block 16 and one request; the lattice tree is about 50% faster than that route with either drafter. Chat limits the total: it takes 57% of the public drafter's time on the holdout, and its rounds end on a token outside the 16 candidates (45%) or on a candidate the tree did not select (54%) before and after fine-tuning. A learned path scorer, longer or shorter draft blocks, more tree nodes, the placement of training anchors and more training text did not pay.

The tree route does not reproduce direct decoding token for token on this target, with any drafter. The engine's verified chain-8 route does, on 200 of 200 holdout requests at one and at eight requests when the server prefills one prompt per batch, at about 62% of the tree's speed; fine-tuning gains about 1% there. The measurements, conditions and receipts are in [`rtx_pro_6000_tendem_v2/REPORT.md`](backends/sglang/results/rtx_pro_6000_tendem_v2/REPORT.md) and [`rtx_pro_6000_tendem_clean/REPORT.md`](backends/sglang/results/rtx_pro_6000_tendem_clean/REPORT.md).

Pass an AX Engine for SGLang 0.6.4 checkout at commit [`b7812df`](https://github.com/defai-digital/ax-engine-sglang/commit/b7812dffb083b867db443cbf3f4addc541ee9bbc) as `--source` to the study scripts that need it. The scripts are under `backends/sglang/benchmarks/sglang/`.

- `tendem_prompts.py` builds a fitting prompt set disjoint from the holdout.
- `tendem_scorer.py` fits and replays path scorers on `AX_LATTICE_TRACE` recordings.
- `tendem_block_study.py` serves the lattice tree at other block and node counts, or with another drafter (`--draft DIR --tag NAME-`), with repeated passes.
- `tendem_summary.py` writes a compact receipt of the lanes with exact-output counts against a reference lane.
- `tendem_round_ends.py` counts from lattice traces where a drafter's rounds end: the target's token outside the candidates, a candidate the tree did not select, or the block exhausted.
- `tendem_quality.py` answers HumanEval, MBPP and GSM8K on a served lane, scores the answers against direct decoding, and reports the rate on answers of natural length. Its checks execute model-written Python, so run it on a disposable host.
- `tendem_exact.py` counts the requests whose token stream equals direct decoding on the engine's verified profile, and the verify rounds each drafter needs.
- `tendem_onpolicy.py` writes training text on the verified chain-8 route with the block starts it realized, audits a sample against direct decoding, and builds the pre-tokenized rows SpecForge trains on.

Training uses [SpecForge](https://github.com/sgl-project/SpecForge) at `01ee4bd`. `backends/sglang/training/tendem/` holds the training configs (`tendem-ft.yaml` for B300, `tendem-clean-rtx.yaml` for RTX PRO 6000), the draft architecture files (`draft-b8.yaml`, `draft-b16.yaml`), the scripts that generate on-policy data with the served pack (`regen.sh`, `regen-large.sh`), the script that trains and stages a verified export on the shared volume (`train-arm.sh`), its two-slot wrapper for a four-GPU pod (`clean-arms.sh`), and `train_curve.py`, which summarizes a training log. `specforge-realized-anchors.patch` adds training at marked anchor positions to SpecForge; the RTX arms were trained with it applied. The public checkpoint is converted once with SpecForge's `scripts/convert_legacy_checkpoint.py` and loaded through `initialization.weights_from`. The recorded arms capture features from the BF16 target. The NVFP4 pack that keeps a BF16 output head also loads as a capture target; the plain NVFP4 pack does not, because SpecForge refuses a quantized output head. The CUDA reports record the settings and the input and checkpoint checksums ([first](backends/sglang/results/rtx_pro_6000_tendem_v2/REPORT.md#conditions), [later](backends/sglang/results/rtx_pro_6000_tendem_clean/REPORT.md#conditions)).

## Experimental retrieval readout

A fitted PCA projection retrieves candidate rows from the compact vocabulary. The native MLX runner scores those rows with the original Q3 weights and biases before choosing each draft token. Target verification still uses the full target model.

Use `research/fit_recurrent_context.py --objective capture-readout` to capture the draft states. Fit a sidecar with `research/screen_factorized_readout.py --rows ROWS --head HEAD --readout READOUT --output report.json --export SIDECAR`. The `--selection-recall` and `--candidate-counts` options control the coverage target and the candidate counts tested on the selection split. For serving tests, pass `--retrieval-head SIDECAR` to `qualify_fitted_draft.py`. The sidecar manifest binds its tensors to the primary compact vocabulary by checksum. Add `--indexed-q3` to the qualification command to test direct scoring of the retrieved rows with the Metal kernel. The qualification log records when the kernel is used.

## License

AX Tendem is licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Releases before 2026-11-30, up to commit `b24a16f`, were published under the MIT License. Files imported from AX Engine and AX Engine for SGLang under `backends/` retain Apache-2.0 and the accompanying notices. The original source revisions and upstream repositories are recorded in `backends/sources.json`. Model weights and datasets follow their respective publishers' terms. Code reused from MIT-licensed projects keeps its MIT notice. The public DFlash2 drafter and the Qwen 3.8 27B target are Apache-2.0. A drafter fine-tuned from them is a modified copy of the DFlash2 weights. The licence grants no right to use the Tendem or AX Tendem names.
