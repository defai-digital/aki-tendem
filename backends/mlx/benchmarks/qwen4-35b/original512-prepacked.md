# Measuring the original Qwen MTP with prepacked affine8 experts

The v0.3.12 matched-prefix study found that restoring the original expert weights and all 512 channels recovered multilingual predictions that the fitted 384-channel model missed. This experiment measures the tradeoff in serving. It takes the pinned Qwen4 MTP sidecar and packs only its routed gate/up and down projections at eight bits in groups of 64. Its other 29 tensors retain their original values. The checkpoint contains 962,278,984 bytes, against 748,369,480 for the fitted model. The original model requires no additional training.

The comparison fixes the quantized target, draft vocabulary projection (affine4), paired verifier, final buffered singleton, prompt projections, execution binary and greedy decoding. The fitted and original models have different width and different expert weights. Twelve multilingual requests cover all twelve languages with three requests from each of four topics, using a different translation per language from the v0.3.12 rank study. The 18 workflow requests repeat the published structured-output panel.

Use six fresh processes in direct, fitted, original, original, fitted, direct order. Each warms up on the same request. Use the same shuffled order within each half and reverse it in the second half. Require every token to match its archived direct reference and both repetitions to reproduce the same native counters. Report total output tokens divided by total request time, latency percentiles, verification rounds, accepted and proposed tokens, and language-task results separately from workflow results. Record both Darwin maximum resident set size and peak process footprint across startup and all requests. Neither is steady-state model allocation.

Advance this candidate to a larger multilingual timing experiment if both passes are faster than fitted 384 and the paired lower bound by request is positive. Keep direct decoding as the baseline for deployment. Validate the workflow tradeoff separately. These screens cover one M2 Ultra at concurrency one.

## Reproduce

Start from the v0.3.11 host-margin checkout and apply the original-width research overlay. The original export checks the parent, index and runtime and verifies the packed output digest. The loader admits the full-width route only for that exact sidecar. Use the v0.3.12 workflow serving records and v0.3.9 multilingual serving records. [Engine setup](compact-host-margin.md) · [Workflow records](compact-workflow.md) · [Multilingual records](compact-prepacked-holdout.md)

```sh
python "$BENCH/compact_prepack.py" --original --source "$TARGET" --output "$WORK/original512"
git -C "$ENGINE" apply "$BENCH/original512-prepacked.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_expert_precision)
python "$BENCH/original512_prepacked.py" --engine "${CARGO_TARGET_DIR:-$ENGINE/target}/release/qwen4_expert_precision" \
  --target "$TARGET" --fitted "$PACKED384" --original "$WORK/original512" \
  --workflow "$WORKFLOW_SERVING" --multilingual "$MULTILINGUAL_SERVING" --output "$WORK/wide-study"
```

If the screen passes, repeat the command with `--confirmation` and a new output directory. Use the remaining 24 translations outside the 12 used for v0.3.12 attribution and the 12 used here. This confirmation uses the original-width route in the outer native launches. The same four topics and twelve languages appear in all three subsets, so this measures replication on additional translations of known topics.
