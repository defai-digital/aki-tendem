# Qwen4 native compact width study

The 384-channel sidecar is 1,314,600,064 bytes compared with 911,946,840 at 256 and 1,717,253,368 at full width. Both 384 fits from the original activations reproduced SHA-256 `574815000fc611617d98d27225afd7d3a809c3c14ac93c24adb42c3ce635bb6c`. Relative expert reconstruction error on the same 204 rows fell from 0.1970 to 0.0833.

| 384 vs 256 on one M2 Ultra | Initial screen | Width-checked repeat |
| --- | ---: | ---: |
| 12 multilingual requests | +2.02% [+0.40, +3.76] | +1.52% [−0.07, +3.18] |
| 12 confirmation requests | +1.59% [+0.33, +2.90] | +0.08% [−0.48, +0.64] |

Both binaries reproduced all target tokens and speculative counters in both passes. Multilingual acceptance increased from 135 to 143 per pass, and full MTP accepted 150. The registered first screen passed. The confidence criterion did not repeat on the second binary. Five intentional loader mismatches failed as expected, including a 256-channel tensor file whose metadata claimed 384 channels. The research candidate is opt-in for benchmarks. [Per-arm throughput, intervals and provenance](compact-width-screen-results.json) · [48-request replication protocol](compact-width-holdout.md)

## Implementation and reproduction

The reference capture archive is available with v0.3.3. Fit with the original training plan, 384 retained channels and the pinned Qwen MTP target. The research loader checks the declared width, verifies the full weight hash and binds tensor shapes before inference. The standard release mode requires the original 256-channel metadata and released weight hash. [Reference captures](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.3) · [Runtime environment and overlay setup](compact-native-followup.md#reproduction)

```sh
python "$BENCH/compact_mtp.py" fit --target "$TARGET" --capture "$ORIGINAL_ROWS" \
  --channels 384 --output "$WORK/width384"
git -C "$ENGINE" apply "$BENCH/compact-width.patch"
cp "$BENCH/qwen4_width_panel.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_width_panel)
python "$BENCH/compact_width.py" --engine "$BIN/qwen4_width_panel" --target "$TARGET" \
  --bundle "$BUNDLE" --capture "$ORIGINAL_ROWS" --students "$WORK/width384" \
  --reference "$REFERENCE" --output "$WORK/width-screen"
```

Reproduce the loader checks with the same target and fitted bundle.

```sh
python "$BENCH/compact_width_admission.py" --engine "$BIN/qwen4_width_panel" --target "$TARGET" \
  --bundle "$BUNDLE" --candidate "$WORK/width384/fitted" --output "$WORK/width-admission.json"
```

For a passing screen, use the pinned 48-request direct output JSONL as `DIRECT_48`. The runner verifies the published hash, checks that training and screening prompts are disjoint from replication, and resamples translated topics together. The optional footprint pass measures the complete process on one capped and one naturally stopped request, separately from the timed serving runs. [Replication protocol](compact-width-holdout.md)

```sh
python "$BENCH/compact_width_holdout.py" --engine "$BIN/qwen4_width_panel" --target "$TARGET" \
  --bundle "$BUNDLE" --candidate "$WORK/width384/fitted" --screen "$WORK/width-screen" \
  --direct "$DIRECT_48" --output "$WORK/width-holdout" --memory-reference "$REFERENCE"
```
