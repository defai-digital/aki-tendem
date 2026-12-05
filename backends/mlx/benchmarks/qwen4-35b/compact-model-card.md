# AX Qwen4-35B-A3B compact MTP

This Apple Silicon research checkpoint proposes one token per attempt for the pinned AX Quant Qwen4-35B-A3B MXFP4 target. The target verifies each proposal. The bundle contains **455,971,584 BF16 parameters** across 31 tensors. It occupies 911,946,840 bytes for weights. AX Engine packs a separate four-bit draft vocabulary projection from the loaded target at startup. The target keeps its original output head. [Download v0.3.5](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.5/qwen4-35b-compact-mtp-bf16.tar.gz)

## Origin and training

The original MTP is from Qwen, revision `849378c8db0d4537b7c6731738147378729d8920`. AX Quant preserved its 31 tensors when converting the target. AX Tendem reduced each of the 256 routed experts from 512 to 256 intermediate channels, selected channels using observed activation and weight energy, and fitted the down projections to the original expert outputs with regularized least squares. The fitting split contained 785 rows from 48 prompts. A separate 12 prompts supplied 204 validation rows. The other tensors retain their source values. Training and deployment of this drafter use Qwen weights independently of DFlash2. [Upstream checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) · [Fitting code](https://github.com/defai-digital/ax-tendem/blob/v0.3.5/backends/mlx/benchmarks/qwen4-35b/compact_mtp.py) · [Calibration files](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.3)

The archive holds `mtp.safetensors`, `compact-mtp.json`, `mtplx_runtime.json`, this card, the upstream license, and the modification notice. The weight SHA-256 is `8f07e0c4e9fcc5b0997ec643e8856a640e6f27c5685b179d6b8286f3f74a9bf2`. Weights are distributed under Apache-2.0. The original weights are copyright 2026 Alibaba Cloud. The AX modifications are copyright 2026 DEFAI Private Limited. [Upstream license](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/LICENSE)

## Run on Apple Silicon

Use the pinned AX Engine toolchain and MLX library environment for Apple Silicon. Start in the AX Tendem v0.3.5 checkout. These commands create a separate runtime checkout and download the target independently. The compact route needs the target trunk and the three compact checkpoint files. Downloading the original Qwen MTP sidecar or a DFlash2 checkpoint is optional. [Build environment](https://huggingface.co/AutomatosX/AX-Qwen4-35B-A3B-MLX-DFlash2-Runtime/tree/5a3b337e86f8e59a123f918a98201a715a756f77)

```sh
BENCH="$PWD/backends/mlx/benchmarks/qwen4-35b"
mkdir compact-run
cd compact-run
WORK="$PWD"
gh release download v0.3.5 --repo defai-digital/ax-tendem --pattern qwen4-35b-compact-mtp-bf16.tar.gz
tar -xzf qwen4-35b-compact-mtp-bf16.tar.gz
hf download AutomatosX/AX-Qwen4-35B-A3B-MLX-AXQ-MXFP4-MTP --revision 1223ed42b237f1b624de66bd8913842a264b6179 --exclude 'mtp*' --local-dir target
hf download AutomatosX/AX-Qwen4-35B-A3B-MLX-DFlash2-Runtime ax-engine-qwen4.patch --revision 5a3b337e86f8e59a123f918a98201a715a756f77 --local-dir runtime
git clone https://github.com/defai-digital/ax-engine.git engine
git -C engine checkout 659eec944076add38c6ca033efb6c040e61bdfa0
git -C engine apply "$WORK/runtime/ax-engine-qwen4.patch"
git -C engine apply "$BENCH/native-mtp.patch"
src=engine/crates/ax-engine-mlx/src
cp "$BENCH/native_mtp_probe.rs" "$src/"
cp "$BENCH/qwen4_native_panel.rs" "$src/bin/"
git -C engine apply "$BENCH/feature-student.patch"
cp "$BENCH/feature_student_probe.rs" "$src/"
git -C engine apply "$BENCH/native-pair.patch"
cp "$BENCH/pair_probe.rs" "$src/"
cp "$BENCH/qwen4_pair_panel.rs" "$src/bin/"
for overlay in selector-trace feature-trace projection-trace qwen4-tendem mlp-width ranked-head ranked-head-affine8; do
  git -C engine apply --exclude='*/src/bin/*' "$BENCH/$overlay.patch"
done
git -C engine apply "$BENCH/conditional-pair.patch"
git -C engine apply --include='*/src/bin/qwen4_35b_infer.rs' "$BENCH/qwen4-tendem.patch"
git -C engine apply "$BENCH/request-fallback.patch"
git -C engine apply "$BENCH/compact-deploy.patch"
(cd engine && cargo build --locked --release -p ax-engine-mlx --bin qwen4_35b_infer)
BIN="${CARGO_TARGET_DIR:-$WORK/engine/target}/release/qwen4_35b_infer"
jq '.cases[0].request | .max_new_tokens=16' "$BENCH/evolution-panel.json" > request.json
"$BIN" target --try-compact-mtp qwen4-35b-compact-mtp-bf16 < request.json
```

The buffered CLI returns `route` and generated `token_ids`. On `compact-mtp` it also reports proposal and verification counters. A recoverable checkpoint or inference error retries the original request with direct decoding. Passing a pinned public drafter directory after the bundle enables an intermediate public DFlash2 fallback. Image requests use direct decoding. An explicit conflicting verifier environment setting also selects fallback. Input errors fail before generation. The plain CLI invocation continues to select direct decoding.

## Measured scope

On one M2 Ultra, the conditional compact route measured 42.35 tokens/s versus 42.03 direct across the 88-request study. Each of the two passes reproduced all 3,225 direct tokens. The extended-output subset gained 5.24% versus direct. The multilingual subset ran 4.81% slower. These warmed throughput measurements exclude loading. The earlier affine4 compact process peaked at 21.756 GiB. The single-request CLI loads the model on each invocation. Long contexts, concurrent serving, sampling, M5 and CUDA need separate evaluation. [Verification and throughput](https://github.com/defai-digital/ax-tendem/blob/v0.3.5/backends/mlx/benchmarks/qwen4-35b/compact-pair.md)
