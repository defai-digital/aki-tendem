# Overlapping anchor submission with proposal construction

The released Qwen4-35B prepacked native MTP checks one proposed token against the quantized target. At three tile boundaries the host has built the anchor graph through layer 12, 24 or 36 and starts building the corresponding proposal graph. This experiment submits the required anchor residual to MLX at those boundaries. The authoritative target forward still synchronizes on logits, hidden outputs and cache arrays before returning. Proposal layers and the final tile decision use the same singleton graphs and state transitions as v0.3.10.

## Test and selection

1. Build two copies of the v0.3.10 panel binary from the same checkout. Apply `compact-anchor-dispatch.patch` only to the candidate; build its `qwen4_pair_panel` as well.
2. Use the existing 12-prompt validation set for forced acceptance and rejection. Compare every cached array, token history and resumed vocabulary logits to the singleton target. Compare emitted IDs and request-level proposal, acceptance and round counts in the serving runs with the frozen v0.3.9 archive.
3. On the 24-request short panel, launch direct, control, candidate, candidate, control and direct. Warm up each process and reverse request order halfway through. Measure end-to-end time and separately record accepted and rejected target time. Continue to the 48-request multilingual panel if both short subsets improve in point estimate and the overall candidate-versus-control paired interval excludes zero in the positive direction. Otherwise retain the released schedule.
4. Measure direct again in the longer panel. A gain over the old verifier qualifies this schedule for the native path only. General route promotion remains subject to the platform's deployment gates.

Use the prepacked model card to build the control. Set `BENCH` to this directory and save the control executable outside Cargo's output directory before rebuilding. The archives unpack into the reference directories used by the commands below. [Model card](compact-prepacked-model-card.md) · [Short evidence](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.9/qwen4-35b-native-mtp-384-affine8-measurements.tar.gz) · [Long evidence](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.9/qwen4-35b-v039-downloaded-checkpoint-holdout.tar.gz)

```sh
git -C engine apply "$BENCH/compact-anchor-dispatch.patch"
(cd engine && cargo build --locked --release -p ax-engine-mlx --bin qwen4_expert_precision --bin qwen4_pair_panel)
python "$BENCH/compact_anchor_dispatch.py" --control "$CONTROL" --candidate "$CANDIDATE" \
  --audit "$AUDIT" --target "$TARGET" --bundle "$PREPACKED" --reference "$SHORT_SERVING" \
  --panel short --output "$WORK/anchor-short"
```
