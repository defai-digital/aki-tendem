# Qwen4 native compact width study

The 384-channel sidecar is 1,314,600,064 bytes compared with 911,946,840 at 256 and 1,717,253,368 at full width. Both 384 fits from the original activations reproduced SHA-256 `574815000fc611617d98d27225afd7d3a809c3c14ac93c24adb42c3ce635bb6c`. Relative expert reconstruction error on the same 204 rows fell from 0.1970 to 0.0833.

| 384 vs 256 on one M2 Ultra | Initial screen | Width-checked repeat |
| --- | ---: | ---: |
| 12 multilingual requests | +2.02% [+0.40, +3.76] | +1.52% [−0.07, +3.18] |
| 12 confirmation requests | +1.59% [+0.33, +2.90] | +0.08% [−0.48, +0.64] |

Both binaries reproduced all target tokens and speculative counters in both passes. Multilingual acceptance increased from 135 to 143 per pass, and full MTP accepted 150. The registered first screen passed. The confidence criterion did not repeat on the second binary. Five intentional loader mismatches failed as expected, including a 256-channel tensor file whose metadata claimed 384 channels. The research candidate is opt-in for benchmarks. [Per-arm throughput, intervals and provenance](compact-width-screen-results.json) · [48-request replication protocol](compact-width-holdout.md)

## Independent multilingual replication

The 48 held-out requests cover four topics in twelve languages. Each route emitted the same 4,374 greedy tokens in each pass. Nine answers ended naturally and 39 reached the 96-token cap. The process and request order reversed for the second pass. Throughput uses the combined token count divided by combined request time.

| M2 Ultra route | Pass 1 tok/s | Pass 2 tok/s | Combined tok/s | Accepted / proposed per pass | Verification rounds per pass | p50 / p95 request, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 46.71 | 51.19 | 48.85 | — | — | 1,865 / 2,144 |
| Compact 256 | 44.51 | 46.75 | 45.60 | 1,409 / 2,902 | 2,926 | 2,041 / 2,340 |
| Compact 384 | 46.64 | 48.23 | 47.42 | 1,534 / 2,777 | 2,801 | 1,961 / 2,227 |
| Full 512 | 49.32 | 49.71 | 49.52 | 1,673 / 2,640 | 2,662 | 1,889 / 2,067 |

Increasing the width from 256 to 384 recovered 125 accepted proposals and saved 125 verification rounds per pass. It increased throughput by **3.99%** (paired 95% interval +3.19% to +4.80%). Resampling the four topics together with their translations gave a descriptive interval of +2.85% to +5.19%. Both passes favored 384, meeting the registered replication criterion. Direct was faster in both passes, with 384 averaging 2.93% below direct (paired 95% interval −3.99% to −1.87%). The two direct launches differed by 9.59%, so timing comparisons across individual launches need care. These observations cover greedy generation on one M2 Ultra at concurrency one and a 96-token output cap.

On a separate memory check, the 256-channel process peaked at 23.374–23.377 GB and 384 at 24.046–24.048 GB (decimal GB). Each launch loaded the target and answered one capped and one naturally stopped request. The wider fitted model costs about 0.67 GB more at process peak on this host. The request interval measures variation within languages, and the four-topic interval has limited power to generalize to other tasks.

## Eight-bit routed experts

Packing only the 384-channel routed gate, up and down projections to affine8 reduced their resident tensor payload from 1,207,959,552 to 641,728,512 bytes (46.875%). The disk bundle still contains the BF16 weights, which the benchmark packs during startup. Both 384 routes used the same affine4 vocabulary readout and verifier.

| 24-request screen | Released 256 tok/s | BF16 384 tok/s | Affine8 384 tok/s | Affine8 vs BF16 384, paired 95% interval |
| --- | ---: | ---: | ---: | --- |
| Multilingual | 42.18 | 42.95 | 42.93 | −0.05% [−0.18, +0.07] |
| Confirmation | 41.00 | 41.19 | 41.20 | +0.03% [−0.13, +0.20] |

Both 384 routes accepted 143 of 221 proposals per multilingual pass and 168 of 200 on confirmation. Every output matched direct. The packed model beat 256 by 1.78% on the multilingual subset (paired 95% interval +0.23% to +3.37%) and by 0.47% on confirmation (−0.16% to +1.09%). It met the registered criterion for independent replication. [Precision screen](compact-expert-precision-protocol.md) · [Independent replication protocol](compact-expert-replication.md)

The shorter resident arrays came with a higher whole-process peak during the measured startup and two-request sequence. The packed route peaked at 24.687–24.690 GB against 23.374–23.375 GB for the released 256 route in the same executable. The separate BF16-width measurement reached 24.046–24.048 GB. Per-request timings exclude process startup. Storing the routed weights prepacked is an untested alternative to converting them while loading.

The precision replication used fresh timing launches on the same 48 prompts as the width replication. All four routes reproduced the frozen 4,374 direct tokens on both passes. Compare timings within each experiment.

| Independent precision replication | Pass 1 tok/s | Pass 2 tok/s | Combined tok/s | Accepted / proposed per pass | Verification rounds per pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 51.01 | 51.39 | 51.20 | — | — |
| Compact BF16 256 | 46.59 | 46.98 | 46.79 | 1,409 / 2,902 | 2,926 |
| Compact BF16 384 | 47.86 | 48.18 | 48.02 | 1,534 / 2,777 | 2,801 |
| Compact affine8 384 | 48.02 | 48.17 | 48.09 | 1,537 / 2,775 | 2,798 |

The packed route beat BF16 256 by 2.79% (paired 95% interval +2.16% to +3.41%, descriptive topic interval +2.44% to +3.23%). It passed the independent criterion. Against BF16 384 the difference was +0.15% (−0.07% to +0.42%), and against direct it was −6.06% (−7.10% to −5.06%). This supports retaining the wider model's throughput with eight-bit routed weights. A prepacked loader would need to demonstrate a lower peak before deployment.

## Implementation and reproduction

The raw width screens, both independent experiments, source hashes, fit receipts, frozen direct responses and memory measurements are in the v0.3.8 archive. Its SHA-256 is `464a0e6d75092b1446b2194722471c61befe3dbb6d4986f15207e2b773cb96b1`. [Download raw evidence](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.8/qwen4-35b-native-width-measurements.tar.gz)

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

For a passing screen, use `independent/frozen-direct.jsonl` from the v0.3.8 measurements archive as `DIRECT_48`. The runner verifies the published hash, checks that training and screening prompts are disjoint from replication, and resamples translated topics together. The optional footprint pass measures the complete process on one capped and one naturally stopped request, separately from the timed serving runs. [Replication protocol](compact-width-holdout.md)

```sh
python "$BENCH/compact_width_holdout.py" --engine "$BIN/qwen4_width_panel" --target "$TARGET" \
  --bundle "$BUNDLE" --candidate "$WORK/width384/fitted" --screen "$WORK/width-screen" \
  --direct "$DIRECT_48" --output "$WORK/width-holdout" --memory-reference "$REFERENCE"
```

Apply the expert precision overlay after the width overlay to reproduce the 24-request precision screen. It packs only the 384-channel routed expert projections at process startup. The runner checks the conversion marker, the pinned fitted weights, greedy token IDs and repeat counters. The same executable measures all four routes.

```sh
git -C "$ENGINE" apply "$BENCH/compact-expert-precision.patch"
cp "$BENCH/qwen4_expert_precision.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_expert_precision)
python "$BENCH/compact_expert_precision.py" --engine "$BIN/qwen4_expert_precision" --target "$TARGET" \
  --bundle "$BUNDLE" --candidate "$WORK/width384/fitted" --reference "$REFERENCE" --output "$WORK/expert-precision"
```

Use the passing precision screen and its original executable for the independent replay.

```sh
python "$BENCH/compact_expert_holdout.py" --engine "$BIN/qwen4_expert_precision" --target "$TARGET" \
  --bundle "$BUNDLE" --candidate "$WORK/width384/fitted" --screen "$WORK/expert-precision" \
  --direct "$DIRECT_48" --output "$WORK/expert-holdout"
```
