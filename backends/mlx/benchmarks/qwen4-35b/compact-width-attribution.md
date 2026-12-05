# Where the 384-channel native Qwen4 MTP misses a proposal

On each request, advance the pinned MXFP4 target one token at a time. At each prefix record its next greedy token and the rank of that token under each of four draft heads. All heads see the same committed history. Require replay to reproduce the direct token stream for each head and the measured prepacked model's proposal, acceptance and round counts. The rank uses ascending token ID to break score ties, matching the greedy decoder.

Use all 18 independent workflow requests and a subset of the previously published 48 multilingual requests. In the latter, take one request per language, with topic equal to the language index modulo four. This gives three requests per topic. Score only the nonterminal positions where the released 384-channel route actually attempted a proposal. Accepted bonus positions, the final cap-only step and target stop tokens are excluded. Count gains and losses separately when the more expensive head exchanges correct and wrong predictions.

| Head | Routed experts | Draft vocabulary readout |
| --- | --- | --- |
| Packed | Fitted 384, prepacked affine8 | Affine4 |
| Fitted | Same 384 fit, BF16 | Affine4 |
| Full | Original Qwen 512, BF16 | Affine4 |
| Full BF16 | Original Qwen 512, BF16 | BF16 |

The first comparison isolates storage precision on the fitted expert projections. The second restores the original Qwen expert capacity and weights. The last changes only the full head's vocabulary readout. A top-k hit indicates the target token was available at that rank. Only rank one is the greedy proposal. These conditional counts do not measure how the other heads would schedule their own proposals or how fast they would serve requests.

## Reproduction

Start with the engine checkout and overlays used for the host-margin verifier. Use the fitted BF16 sidecar, the v0.3.9 prepacked sidecar, and the target pack including the original Qwen MTP weights. Supply the serving records from the independent workflow experiment and the v0.3.9 multilingual holdout. [Verifier build](compact-host-margin.md) · [Original fit](compact-width.md) · [Prepacked weights](compact-prepacked-model-card.md) · [Workflow records](compact-workflow.md)

```sh
cp "$BENCH/qwen4_prefix_attribution.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/qwen4_width_attribution.rs"
git -C "$ENGINE" apply "$BENCH/compact-prefix-attribution.patch"
git -C "$ENGINE" apply "$BENCH/compact-width-attribution.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_width_attribution)
python "$BENCH/compact_width_attribution.py" \
  --engine "${CARGO_TARGET_DIR:-$ENGINE/target}/release/qwen4_width_attribution" \
  --target "$TARGET" --packed "$PREPACKED" --fitted "$FITTED_384" \
  --workflow "$WORK/workflow-fresh" --multilingual "$MULTILINGUAL_SERVING" --output "$WORK/width-ranks"
```
