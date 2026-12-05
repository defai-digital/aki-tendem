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

## M2 Ultra results

The selected threshold was 0.5 logit units. Calibration observed the same 206 proposal histories in all four runs. Of the 25 proposals below the threshold, 9 were accepted and 16 were rejected. Across all proposals, sequential verification averaged 18.19 ms on rejection and 36.54 ms on acceptance. The conditional pair averaged 25.13 and 30.21 ms respectively. Applying the selected threshold to those calibration times predicted a 0.96% reduction in verifier time, before charging the margin calculation.

| Single-request greedy panel | Direct tok/s | Released order tok/s | Margin order tok/s | Margin vs released order, paired 95% interval |
| --- | ---: | ---: | ---: | --- |
| Short, 24 requests | 41.69 | 41.82 | 41.99 | +0.40% [−0.25%, +1.19%] |
| Longer multilingual, 48 requests | 51.35 | 48.12 | 48.65 | +1.10% [+0.59%, +1.61%] |

The longer panel contains four topics in twelve languages. Resampling whole topics gave −0.27% to +2.34% against the released verifier. One of the four topics slowed down. Against direct, the difference was −5.26% and all four topics favored direct. Each short pass reproduced 768 direct tokens and accepted 311 of 421 proposals. Each longer pass reproduced 4,374 direct tokens and accepted 1,537 of 2,775 proposals.

On the longer panel the mean measured target time for a rejected proposal fell from 24.67 to 22.59 ms. Accepted proposals took 30.25 ms against 29.63 ms. Recorded draft time divided by total proposal count grew from 1.87 to 2.10 ms. The same target and draft weights produced identical speculation counts for every request. This comparison measures a scheduling change on one M2 Ultra. CPU-side compilation overlapped parts of the longer run. M5, CUDA, concurrency and cross-host timing have separate qualification requirements.

A separate trace run found that 524 of the longer panel’s 2,775 proposals took the sequential path. The target rejected 407 of those 524 (77.7%). Among the 2,251 proposals sent through the conditional pair, it rejected 831 (36.9%). On the short panel 54 of 421 proposals took the sequential path and 42 of them were rejected. These counts measure how well the draft margin anticipated target rejection. The routing policy changes the cost of a decision and preserves the decision itself on these requests. [Metrics and topic sensitivity](compact-margin-verify-results.json) · [Timing and diagnostic traces](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.11/qwen4-35b-native-verifier-scheduling-measurements.tar.gz)

## Where the remaining rejections occur

The released untimed traces partition the 831 longer-panel rejections that still took conditional pair verification. Of these, 287 had draft margins from 0.5 to below 1 and 338 had margins from 1 to below 2. Together these bands account for 625/831 remaining pair rejections. In the 1-to-2 band the target rejected 338/612 longer-panel proposals (55.2%) versus 26/70 short-panel proposals (37.1%). The same score gap can have a different rejection frequency across workloads. A threshold selected after inspecting these panels would need new calibration and independent evaluation before supporting a deployment decision.
