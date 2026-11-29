# AkiTendem

AkiTendem develops Tendem, a speculative draft model that proposes tokens for a target language model to verify. The primary deployment target is MLX on Apple M5 and later. M2 and M4 measurements are development results. The SGLang integration includes a PyTorch reference and CUDA kernels.

## Native backends

The source under `backends/mlx` and `backends/sglang` overlays the exact upstream revisions recorded in `backends/sources.json`. From the repository root, prepare a clean checkout for the backend you want to work on.

```sh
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

## Experimental retrieval readout

A fitted PCA projection retrieves candidate rows from the compact vocabulary. The native MLX runner scores those rows with the original Q3 weights and biases before choosing each draft token. Target verification still uses the full target model.

Use `research/fit_recurrent_context.py --objective capture-readout` to capture the draft states. Fit a sidecar with `research/screen_factorized_readout.py --rows ROWS --head HEAD --readout READOUT --output report.json --export SIDECAR`. The `--selection-recall` and `--candidate-counts` options control the coverage target and the candidate counts tested on the selection split. For serving tests, pass `--retrieval-head SIDECAR` to `qualify_fitted_draft.py`. The sidecar manifest binds its tensors to the primary compact vocabulary by checksum. Add `--indexed-q3` to the qualification command to test direct scoring of the retrieved rows with the Metal kernel. The qualification log records when the kernel is used.

## License

Original AkiTendem code uses the MIT License. Files imported from AX Engine and AX Engine for SGLang under `backends/` retain Apache-2.0 and the accompanying notices. The original source revisions and upstream repositories are recorded in `backends/sources.json`. Model weights and datasets follow their respective publishers' terms.
