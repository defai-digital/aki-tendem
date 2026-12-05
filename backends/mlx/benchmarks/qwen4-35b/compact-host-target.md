# Reading the target correction token on unified memory

On the native 384-channel paired route, the verifier synchronizes the target logits before deciding whether to commit the draft. The existing decision then submits two more MLX operations to obtain the highest token and the top-two margin. Evaluate the existing Accelerate host reduction on this already materialized target row. Apply it also to the cap-only final singleton. The accepted bonus read, model weights, proposal selection and target layers are identical. Restrict the host reduction to one contiguous Float32 row of 248,320 logits on Apple Silicon. Nonfinite or subnormal values fall back to the previous reduction.

Build the v0.3.14 readout runner, save the executable as control, then apply `compact-host-target.patch` and rebuild. Run the `bonus_read_tests` comparison against MLX, including exact ties, the last token ID and nonfinite values. Compare direct, control, candidate, candidate, control and direct on the archived 24 short requests, reversing request order on the second pass. Require identical tokens and native counters for each request. Judge the schedule by total request time including reductions. A positive paired lower bound and a gain in both short subsets justify a longer workload comparison.

For the longer comparison, replay the v0.3.14 distinct-topic panel with the original 512-channel affine8 model in both native arms. Use direct, control, candidate, candidate, control and direct and reverse request order for the second half. Require the archived direct tokens and original native counters on every request. Capture the same process footprint from both native executables. The time comparison isolates the correction/final readout while keeping the entire 512-channel drafter fixed.

## Results on M2 Ultra

| Requests | Direct tok/s | Existing native tok/s | Host read tok/s | Host vs existing | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 confirmation | 39.94 | 41.35 | 41.39 | +0.10% | +0.03% to +0.16% |
| 12 multilingual | 44.10 | 42.92 | 42.93 | +0.01% | −0.66% to +0.73% |
| All 24 | 41.92 | 42.12 | 42.14 | +0.06% | −0.28% to +0.40% |

All 24 prompts reached the 32-token cap. Each route matched the same 768 direct tokens per pass. Each native launch accepted 311 of 421 proposals in 433 verification rounds. The candidate's pooled p95 request latency was 856.61 ms against 847.74 ms for the existing native route. On the existing native route, instrumented verification accounted for 66.5% of total measured request time, and drafting accounted for 4.5%. Moving this particular reduction to the host yielded little change in total time.

The short screen's pooled interval crossed zero. The study stopped before the longer 512-channel comparison. The five targeted Rust tests passed, including the host/MLX comparison at the exact vocabulary size. The existing opt-in inference route remains the serving choice for this checkpoint.

[Detailed measurements](compact-host-target-results.json) · [Per-request measurements and protocol](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.15/qwen4-35b-host-target-readout-measurements.tar.gz)

## Reproduction on Apple Silicon

Start with the engine checkout and environment used for the [v0.3.14 readout study](compact-diagonal-readout.md). Build both executables with the same toolchain. Save them under different names before starting the measurements.

```sh
cd "$ENGINE"
cargo build --locked --release -p ax-engine-mlx --bin qwen4_expert_precision
BINS="${CARGO_TARGET_DIR:-$ENGINE/target}/release"
cp "$BINS/qwen4_expert_precision" "$WORK/target-control"
git apply "$BENCH/compact-host-target.patch"
cargo build --locked --release -p ax-engine-mlx --bin qwen4_expert_precision
cp "$BINS/qwen4_expert_precision" "$WORK/target-candidate"
cargo test --locked --release -p ax-engine-mlx --lib bonus_read_tests

python "$BENCH/compact_host_target.py" --control "$WORK/target-control" \
  --candidate "$WORK/target-candidate" --target "$TARGET" --bundle "$PACKED384" \
  --reference "$SHORT_SERVING" --output "$WORK/host-short"
```

Use the v0.3.9 prepacked serving records as `SHORT_SERVING`. If the short screen passes, use the `distinct` records from v0.3.14 for the next run.

```sh
python "$BENCH/compact_host_target.py" --control "$WORK/target-control" \
  --candidate "$WORK/target-candidate" --target "$TARGET" --bundle "$PACKED512" \
  --reference "$DISTINCT" --short "$WORK/host-short/summary.json" --output "$WORK/host-confirm"
```
