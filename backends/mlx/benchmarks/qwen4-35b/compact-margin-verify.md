# Proposal confidence and verification order

A rejected proposal costs about 25.7 ms to verify on the M2 Ultra multilingual panel. In the conditional verifier the host has already constructed 36 proposal layers for that decision. An alternative checks the anchor first and evaluates the proposal as a second singleton only when the target accepts it. The second strategy can save work on mistakes and lose overlap on correct drafts. The proposed choice depends on the draft's top-one minus top-two logit margin, available before the target runs.

Use the released prepacked weights, unchanged target and v0.3.10 sources. Apply only `compact-margin-verify.patch` and build `qwen4_expert_precision`. The experiment uses the existing corresponding singleton and conditional verifier code. Both strategies propose a token on every eligible round, check the target and maintain their MTP states. The one-slot tail keeps the v0.3.10 path.

## Selection and evaluation

Use twelve existing calibration questions, capped at 32 tokens. Run conditional, sequential, sequential and conditional with a warmup, reversing prompt order halfway. For each proposal require the same anchor position, anchor ID, draft ID, margin, acceptance and final direct output in both modes. Use measured verification microseconds from both passes to estimate the cost for six thresholds (0, 0.5, 1, 2, 4 and 8). Select the smallest threshold minimizing the sum. Below that threshold verify sequentially. At or above it retain the conditional pair. Selecting zero ends the trial.

Freeze the threshold before running any timing panel. For a nonzero threshold, measure both 24 short and 48 longer requests because rejection frequencies differ between them. They are disjoint from calibration. Run direct, released native, candidate, candidate, released native and direct; reverse request order halfway. The same binary serves all routes. Trace logging is off. The candidate pays for the full draft margin readout in its request latency. Require every output token and per-request speculation count to match the archived reference. Report both panels even if one regresses. Keep the research route off by default unless qualified separately.

```sh
python "$BENCH/compact_margin_verify.py" --engine "$BIN" --target "$TARGET" --bundle "$PREPACKED" \
  --panel calibration --output "$WORK/margin-calibration"
python "$BENCH/compact_margin_verify.py" --engine "$BIN" --target "$TARGET" --bundle "$PREPACKED" \
  --panel short --reference "$SHORT_SERVING" --selection "$WORK/margin-calibration/summary.json" \
  --output "$WORK/margin-short"
```

To count which proposals took each path, repeat a panel with `--trace-panel` and a separate output directory. This diagnostic includes logging and does not contribute to the published throughput.

For the longer panel use `--panel long`, its archived serving directory and a fresh output directory. [Build instructions](compact-prepacked-model-card.md) · [Reference panels](compact-anchor-dispatch.md)
