# Reading a finished Qwen MTP proposal row on Apple Silicon

The margin-based verifier needs the highest two draft logits and the first token ID achieving the maximum. After the MTP forward, that row is already materialized in unified memory. This experiment uses Accelerate's `vDSP_maxvi` to find the first maximum and its index, then `vDSP_maxv` on the two slices excluding the winner. Ties still produce a margin of zero. The implementation requests a contiguous row, synchronizes it, and falls back to the existing MLX operation for nonfinite or subnormal values. Only the fixed-size Float32 draft vocabulary row on Apple Silicon uses this path.

Freeze the threshold selected on the Metal control. Check proposal IDs, all calibration margins and target decisions on the original 12 calibration prompts. Compare the two implementations on the 24-request panel using the same routing threshold, independent direct references and per-request counters. Charge the host scan, synchronization, margin evaluation and target work to full request latency. Timing the reduction alone cannot establish an inference benefit. This diagnostic does not change the model weights or select the user-facing route.

Build the Metal control with `compact-margin-verify.patch` on top of v0.3.10. Save the binary. Apply `compact-host-margin.patch` to the same checkout and rebuild the candidate. Use the Metal control's four calibration records and selection. The Rust `bonus_read_tests` include the eligible vocabulary shape, ties at distant indices, both endpoints, nonfinite and subnormal inputs. [Calibration and timing protocol](compact-margin-verify.md)

```sh
python "$BENCH/compact_host_margin.py" --control "$METAL" --candidate "$HOST" \
  --target "$TARGET" --bundle "$PREPACKED" --reference "$SHORT_SERVING" \
  --selection "$WORK/margin-calibration/summary.json" --output "$WORK/host-margin-short"
```

## M2 Ultra result

The host implementation matched all 206 calibration proposal IDs, margins and decisions. On the 24 short requests it reached **42.53 tokens/s**, compared with **42.31** using the Metal margin operation and **41.92** for direct decoding. The change from Metal was +0.51% (paired 95% interval +0.43% to +0.58%). The confirmation subset gained 0.39% and the multilingual subset gained 0.63%. Each launch reproduced 768 direct tokens and the 311/421 acceptance schedule. This comparison isolates the readout at the same frozen threshold. The longer 48-request scheduling experiment used the Metal readout, so these rate changes cannot be added together. [Metrics](compact-margin-verify-results.json) · [Timing and audit records](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.11/qwen4-35b-native-verifier-scheduling-measurements.tar.gz)
