# Qwen4-35B native MTP with full-width affine4 experts

This MLX draft checkpoint uses the original 512 channels of each routed expert in the Qwen4-35B-A3B MTP. AX Tendem quantized its two expert tensors (packed gate/up and down) from BF16 to affine4 in groups of 64. The 29 other tensors preserve their source values. The target supplies the embeddings and vocabulary projection. The draft vocabulary projection uses affine4 at runtime. The checkpoint is derived from Qwen's trained MTP. It requires no DFlash2 weights and no additional training.

| File | Value |
| --- | --- |
| Original Qwen revision | `849378c8db0d4537b7c6731738147378729d8920` |
| Original MTP SHA-256 | `d010f6c531bdff3db48de090fdc9d41dcb75a546cec910bb927e62b556cb610b` |
| Released mtp.safetensors SHA-256 | `eef7709632d24944322b747417f18ac6db99635811ca11a7918e7f30ddbc6f0a` |
| Released mtp.safetensors size | 559,625,800 bytes |
| Format and license | MLX affine, unsigned 32-bit packed weights with BF16 scales and biases. Apache-2.0. |

The pinned AX Quant pack supplies the original BF16 MTP for reproduction and the MXFP4 target for verification. The release includes the source attribution and license. [Qwen source](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) · [Target pack](https://huggingface.co/AutomatosX/AX-Qwen4-35B-A3B-MLX-AXQ-MXFP4-MTP/tree/1223ed42b237f1b624de66bd8913842a264b6179)

## Run a request on Apple Silicon

Use the v0.3.16 AX Tendem checkout and set `BENCH` to its absolute `backends/mlx/benchmarks/qwen4-35b` directory. Prepare the pinned engine checkout, MLX environment and target trunk according to the v0.3.10 instructions, through the application of `compact-buffered-tail.patch`. The existing 384-channel checkpoint is optional. From the working directory containing `engine` and `target`, run the following. [Engine and MLX setup](https://github.com/defai-digital/ax-tendem/blob/v0.3.10/backends/mlx/benchmarks/qwen4-35b/compact-prepacked-model-card.md)

```sh
gh release download v0.3.16 --repo defai-digital/ax-tendem \
  --pattern qwen4-35b-native-mtp-512-affine4.tar.gz
tar -xzf qwen4-35b-native-mtp-512-affine4.tar.gz
for overlay in original512-prepacked original512-affine4; do
  git -C engine apply --exclude='*/src/bin/*' "$BENCH/$overlay.patch"
done
git -C engine apply "$BENCH/original512-affine4-cli.patch"
(cd engine && cargo build --locked --release -p ax-engine-mlx --bin qwen4_35b_infer)
BIN="${CARGO_TARGET_DIR:-$PWD/engine/target}/release/qwen4_35b_infer"
jq '.cases[0].request | .max_new_tokens=16' "$BENCH/evolution-panel.json" > request.json
"$BIN" target --try-mtp-512-affine4 qwen4-35b-native-mtp-512-affine4 < request.json
```

A native response reports `route: mtp-512-affine4`, generated token IDs and MTP counters. The optional next argument is a public DFlash2 directory for fallback. The CLI retries a failed text request from its original input and supports direct decoding as the last route. Images use direct decoding. The plain command without an opt-in flag selects direct.

Across twelve multilingual prompts the four-bit native route reached 47.00 tokens/s, fitted 384 reached 45.97 and direct reached 48.51. On eighteen workflow tasks the same routes reached 41.34, 41.40 and 39.80 tokens/s. Both panels reproduced every direct output token.

This release covers single-request greedy decoding on one M2 Ultra. End-to-end request timing includes prefill and excludes process startup. M5, CUDA, sampling, concurrency and production context lengths require their own evaluations. [Memory, acceptance and throughput measurements](https://github.com/defai-digital/ax-tendem/blob/v0.3.16/backends/mlx/benchmarks/qwen4-35b/original512-affine4.md)
