# AX Qwen4-35B-A3B feature drafter (BF16 research checkpoint)

This 1.5 MiB Apple Silicon drafter predicts one candidate token for the pinned Qwen4-35B-A3B MXFP4 target. It reads the target's last verified mixer state and the embedding of the verified anchor token. Three BF16 tensors contain 788,480 parameters. The MLX runtime expands these to FP32 and uses the target's output head for vocabulary scoring. The target verifies each proposed token.

The checkpoint was fitted independently from direct greedy target trajectories. Its regression initialization used rank-128 PCA and ridge regression. Token training used an encoder update with sampled hard negatives, 144 AdamW steps and seed 7351. The 96 requests provided 2,967 consecutive training transitions. The training plans are the original 48 training requests in `mlp-calibration.json` and 48 more in the `extra_train` split of `selector-ablation-panel.json`. The target supplied all teacher states and labels. Training and serving required zero DFlash2 or Qwen MTP weights. [Training method and results](https://github.com/defai-digital/ax-tendem/blob/v0.3.2/backends/mlx/benchmarks/qwen4-35b/feature-basis.md) · [Quantized training target](https://huggingface.co/AutomatosX/AX-Qwen4-35B-A3B-MLX-AXQ-MXFP4-MTP/tree/1223ed42b237f1b624de66bd8913842a264b6179) · [Qwen base model](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920)

**Intended use.** Reproduce the MLX experiments, investigate student training and compare proposal acceptance. On M2 Ultra the model accepted 292/1,256 proposals across the 52 historical requests. On the three 12/16/36-request panels it ran 6.27–7.01% slower than direct decoding. Those tests cover greedy text, one request at a time, and up to 32 output tokens. CUDA, M5, sampling, long contexts, task quality and concurrent serving require separate qualification. [Later distillation comparison](https://github.com/defai-digital/ax-tendem/blob/v0.3.2/backends/mlx/benchmarks/qwen4-35b/feature-distill.md)

**Files.** The archive includes `token_fit.safetensors`, `student.json`, this card, the project license and notice. The expected weight SHA-256 is `9f12228d6b4e5139e60afe5f54421267225117ce9a3b66f6b273d4b1b54cbbb8`. Download the target separately. [Release assets](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.2)

## Run a greedy request on Apple Silicon

Start in a checkout of AX Tendem v0.3.2. Use the MLX build dependencies and environment from the pinned AX runtime, including its MLX library and include paths. The runtime repository supplies the base source patch. [Pinned runtime build instructions](https://huggingface.co/AutomatosX/AX-Qwen4-35B-A3B-MLX-DFlash2-Runtime/blob/5a3b337e86f8e59a123f918a98201a715a756f77/README.md)

```sh
BENCH="$PWD/backends/mlx/benchmarks/qwen4-35b"
WORK="$PWD/feature-run"
mkdir -p "$WORK"
cd "$WORK"
gh release download v0.3.2 --repo defai-digital/ax-tendem --pattern 'qwen4-35b-feature-drafter-bf16.tar.gz'
tar -xzf qwen4-35b-feature-drafter-bf16.tar.gz
hf download AutomatosX/AX-Qwen4-35B-A3B-MLX-AXQ-MXFP4-MTP --revision 1223ed42b237f1b624de66bd8913842a264b6179 --exclude 'mtp*' --local-dir target
hf download AutomatosX/AX-Qwen4-35B-A3B-MLX-DFlash2-Runtime ax-engine-qwen4.patch --revision 5a3b337e86f8e59a123f918a98201a715a756f77 --local-dir runtime
git clone https://github.com/defai-digital/ax-engine.git engine
git -C engine checkout 659eec944076add38c6ca033efb6c040e61bdfa0
git -C engine apply "$WORK/runtime/ax-engine-qwen4.patch"
git -C engine apply "$BENCH/native-mtp.patch"
cp "$BENCH/native_mtp_probe.rs" engine/crates/ax-engine-mlx/src/
cp "$BENCH/qwen4_native_panel.rs" engine/crates/ax-engine-mlx/src/bin/
git -C engine apply "$BENCH/feature-student.patch"
cp "$BENCH/feature_student_probe.rs" engine/crates/ax-engine-mlx/src/
(cd engine && cargo build --locked --release -p ax-engine-mlx --bin qwen4_native_panel)
BIN="$WORK/engine/target/release/qwen4_native_panel"
jq '[.cases[0].request | .max_new_tokens=16]' "$BENCH/evolution-panel.json" > request.json
"$BIN" target feature-token qwen4-35b-feature-drafter-bf16 < request.json > student.jsonl
"$BIN" target direct < request.json > direct.jsonl
jq -es '.[0].token_ids == .[1].token_ids and (.[0].token_ids | length) == 16' student.jsonl direct.jsonl
```

The JSONL output includes emitted IDs and proposal counters. The serving runner verifies the student weights, target index and target manifest before inference.
