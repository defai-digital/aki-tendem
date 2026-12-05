# Qwen4 native compact width study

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
