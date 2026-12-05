# AX Qwen4-35B native MTP, 384 channels with affine8 routed experts

An opt-in MLX drafter for greedy text generation on the pinned AX Quant Qwen4-35B-A3B MXFP4 target. The target verifies one proposed token at a time. The CLI reads a single request, reports the selected route, and can fall back to direct decoding. The packaged weights occupy 748,369,480 bytes. [Download the checkpoint](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.9/qwen4-35b-native-mtp-384-affine8.tar.gz)

## Weights and provenance

AX fitted 384 of the 512 routed expert channels using 785 captured rows from 48 prompts. The teacher was the original Qwen MTP at revision `849378c8db0d4537b7c6731738147378729d8920`. The fitted BF16 checkpoint is reproducible from the v0.3.3 captures and the v0.3.8 width recipe. The released sidecar stores the routed projections as eight-bit affine weights with groups of 64, BF16 scales and BF16 biases. The other 29 tensors are byte-identical to the fitted BF16 sidecar. There are 31 logical weights and four additional scale and bias arrays for the two stored expert tensors. Gate and up share one stored tensor. The draft vocabulary projection uses four-bit weights prepared from the target at startup. The target pack supplies its own embeddings and verifies all outputs. The archive includes the Qwen attribution and Apache 2.0 license. [Width study and fitting instructions](https://github.com/defai-digital/ax-tendem/blob/v0.3.8/backends/mlx/benchmarks/qwen4-35b/compact-width.md)

| Artifact | SHA-256 |
| --- | --- |
| Fitted 384 BF16 source weights | `574815000fc611617d98d27225afd7d3a809c3c14ac93c24adb42c3ce635bb6c` |
| Prepacked 384 affine8 weights | `a32d2ea108e47714856530f7987ed7d40342e9c6c5d541a0021309a21cfd5f80` |

## Run on Apple Silicon

Use the target, pinned engine checkout, environment and overlays from the 256-channel deployment instructions through `compact-prompt-cache.patch`. Set `BENCH` to the absolute path of this benchmark directory in the v0.3.10 Tendem checkout and `WORK` to your build directory. Run these commands from `WORK`. The standalone target trunk is sufficient. [Base setup and pinned revisions](https://github.com/defai-digital/ax-tendem/blob/v0.3.9/backends/mlx/benchmarks/qwen4-35b/compact-model-card.md)

```sh
gh release download v0.3.9 --repo defai-digital/ax-tendem --pattern qwen4-35b-native-mtp-384-affine8.tar.gz
tar -xzf qwen4-35b-native-mtp-384-affine8.tar.gz
cp "$BENCH/qwen4_expert_precision.rs" engine/crates/ax-engine-mlx/src/bin/
for overlay in compact-width compact-expert-precision compact-prepacked compact-prepacked-cli compact-buffered-tail; do
  git -C engine apply "$BENCH/$overlay.patch"
done
(cd engine && cargo build --locked --release -p ax-engine-mlx --bin qwen4_35b_infer)
BIN="${CARGO_TARGET_DIR:-$WORK/engine/target}/release/qwen4_35b_infer"
jq '.cases[0].request | .max_new_tokens=16' "$BENCH/evolution-panel.json" > request.json
"$BIN" target --try-prepacked-mtp qwen4-35b-native-mtp-384-affine8 < request.json
```

A successful native response has `route: prepacked-mtp` and MTP counters. Passing the public DFlash2 directory after the bundle allows a public fallback before direct decoding. The CLI buffers the response before retrying. Image requests select the direct route. The measurements cover single-request greedy text generation on one M2 Ultra. CUDA, M5, sampling and concurrent serving require separate measurements for this checkpoint.

## Measured on M2 Ultra

The original load-time conversion peaked at **24.687 and 24.691 GB** in the two outer launches. Prepacked loading peaked at **23.101 GB in both inner launches**, saving about **1.59 GB**. These decimal GB figures cover the whole process, including model loading and two requests. Launching with an empty request array and exiting took 7.07–7.10 seconds for conversion and 5.39–5.40 seconds for prepacked loading. Filesystem caches were not flushed. This does not measure a cold boot or steady-state memory in a long-running service.

| 24 greedy requests on one M2 Ultra | Direct | Pack at startup | Load prepacked |
| --- | ---: | ---: | ---: |
| Combined tokens/s | 41.87 | 42.01 | 42.22 |
| 12 confirmation requests, tokens/s | 39.98 | 41.05 | 41.35 |
| 12 multilingual requests, tokens/s | 43.95 | 43.00 | 43.14 |

Each pass emitted all 768 reference tokens. Both packing paths accepted the same 311 proposals and repeated the archived proposal, acceptance and verification-round counts for every request. The combined prepacked throughput difference relative to startup packing was +0.52% (paired 95% interval +0.19% to +0.89%). The prompts are the same short screen used to select the 384-channel route. The main demonstrated benefit is the lower process peak. [Per-request measurements and memory checks](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.9/qwen4-35b-native-mtp-384-affine8-measurements.tar.gz)

## Reproduce the export and comparison

Use the fitted BF16 384 source from the width study, including its two JSON files. The exporter checks the source and packed hashes. For the comparison, build `qwen4_expert_precision` from the same patched checkout, use the target pack with its original MTP sidecar, and extract the two indicated measurement archives. The footprint check measures one capped and one naturally stopped request in a separate process, including startup. [v0.3.8 reference](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.8) · [v0.3.6 reference](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.6)

```sh
python "$BENCH/compact_prepack.py" --source "$BF16_384" --output "$WORK/prepacked"
(cd engine && cargo build --locked --release -p ax-engine-mlx --bin qwen4_expert_precision)
python "$BENCH/compact_prepacked_study.py" --engine "$(dirname "$BIN")/qwen4_expert_precision" \
  --target "$TARGET_WITH_MTP" --bf16 "$BF16_384" --packed "$WORK/prepacked" \
  --reference "$EVIDENCE_038/affine8/serving" --memory-reference "$EVIDENCE_036/serving" \
  --output "$WORK/packing-study"
```
