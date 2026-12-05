# Recovering full-width affine4 expert outputs on native Qwen MTP

The v0.3.16 rank replay found that the target token ranked second for all 15 shared-prefix predictions lost by the four-bit experts to the eight-bit experts on twelve multilingual requests. Test a recovery fit that keeps the checkpoint size and the serving arithmetic fixed. Use training data from the original 48-prompt, 785-row Qwen MTP expert capture. The fit has no access to the twelve multilingual rank traces or the evaluation labels.

For each expert with at least sixteen routed calibration rows, run the frozen quantized gate/up projection on its own inputs and fit the output to the original BF16 expert. Keep every four-bit weight code and the grouping of 64 values fixed. Adjust the slope and offset of the eight down-projection groups in each of its 2,048 output rows. Use ridge regression on the output residual, with the diagonal penalty equal to the mean diagonal of that output's normal matrix. Bound the slope and intercept corrections in centered-code coordinates at half an original quantization step each. Round the recovered affine parameters to BF16, then retain an updated output row only when it reduces squared error on its calibration activations. The CPU fit approximates the forward pass. Actual acceptance is measured by the MLX verifier.

Use the same frozen MXFP4 target, full-width native Qwen MTP, single-request greedy verifier, affine4 readout and 32-token caps for the deployed control and fitted candidate. Record counts on the 48 training requests for diagnosis. Decide whether to time the candidate using two disjoint development subsets (12 original and 12 multilingual requests). Require at least 1% fewer pooled verification rounds and no increase on either subset; check every output against a fresh direct reference. A passing fit advances to a paired end-to-end comparison. A failed fit remains a research checkpoint.

## Weight-only comparison

Test a second fit independently of the routed-activation fit. Minimize BF16 weight reconstruction error within every 64-weight affine group of both routed tensors, across all experts. Start with the released four-bit codes. Alternate a least-squares fit of scale and offset with nearest-integer code assignment for three fixed iterations. Round scales and offsets to their stored BF16 representation before reassigning codes. Only accept a group update if its reconstructed squared weight error falls. Preserve the original sign of every scale, the same group layout, dtype and byte count. This candidate changes codes and both routed tensors, so it compares two recovery recipes and cannot isolate the effect of calibration data alone. Apply the same held-out rounds threshold, with fresh direct and original controls.

## M2 Ultra findings

Both candidates retained the released 559,625,800-byte size and emitted the same direct token IDs on all 72 requests. Two independent fits of each recipe reproduced the corresponding weight file byte for byte. The activation fit changed 2,125,543 of the down-projection groups across 134 of the 256 routed experts. Its packed codes and 33 of the 35 stored tensors remained identical. The weight-only fit changed the six packed expert tensors across all experts; the 29 other tensors matched both parents.

| Comparison | Released affine4 | Activation fit | Weight-only fit |
| --- | ---: | ---: | ---: |
| Training expert output squared error (relative to released) | 100% | 53.98% | 90.59% |
| Held-out expert output squared error (relative to released) | 100% | 71.96% | 90.46% |
| Training verification rounds (48 requests) | 820 | 821 | 823 |
| Original development rounds (12 requests) | 208 | 208 | 207 |
| Multilingual development rounds (12 requests) | 222 | 223 | 222 |
| Total development rounds | 430 | 431 | 429 |

The audit sums squared output residuals against the original BF16 expert on 6,280 training and 1,632 held-out routed expert evaluations, eight per captured token. This local error does not include router mixing, later normalization or token projection. The weight-only fit reduced squared weight error by about 9.6% in each routed tensor. The live activation fit added one verification round on the held-out requests. The weight-only fit saved one (0.23%). Neither met the prespecified 1% gate. The released affine4 model remains the serving option. The comparison gives no evidence that collecting more of the same calibration inputs would resolve the ranking errors. Actual token ordering and live verification counts are stronger selection criteria.

## Reproduce

Use the v0.3.16 research engine with the full Qwen target and the released four-bit checkpoint. The original expert capture is in the v0.3.3 calibration archive. Build the research executable with both recovery overlays, in the order shown. [v0.3.16 environment](original512-affine4.md#reproduction-on-mlx) · [Reference calibration](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.3/qwen4-35b-compact-mtp-calibration.tar.gz)

```sh
git -C "$ENGINE" apply "$BENCH/affine4-expert-recovery.patch"
git -C "$ENGINE" apply "$BENCH/affine4-weight-recovery.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_expert_precision)
python "$BENCH/affine4_expert_recovery.py" --target "$TARGET" --capture "$CAPTURE" \
  --bundle "$PACKED4" --output "$WORK/activation-fit"
python "$BENCH/affine4_weight_recovery.py" --target "$TARGET" \
  --bundle "$PACKED4" --output "$WORK/weight-fit"
for fit in activation weight; do
  set --
  if [ "$fit" = weight ]; then set -- --weight-only; fi
  python "$BENCH/affine4_recovery_audit.py" "$@" --target "$TARGET" --capture "$CAPTURE" \
    --bundle "$PACKED4" --fitted "$WORK/$fit-fit" --output "$WORK/$fit-audit.json"
  python "$BENCH/affine4_recovery_screen.py" "$@" --engine "$BINS/qwen4_expert_precision" \
    --target "$TARGET" --bundle "$PACKED4" --fitted "$WORK/$fit-fit" --output "$WORK/$fit-screen"
done
```

[Machine-readable audits and verifier results](native-precision-results.json) · [Raw per-request measurements](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.17/qwen4-35b-native-precision-and-task-measurements.tar.gz)
