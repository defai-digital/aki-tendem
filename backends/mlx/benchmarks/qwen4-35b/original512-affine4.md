# Trading expert precision for native Qwen MTP capacity

Test whether the original 512-channel MTP can fit below the released 384-channel checkpoint size. Quantize just the two routed expert tensors directly from the original BF16 model to affine4 in groups of 64. Keep the original channels, router, shared expert, deployed target, draft vocabulary readout and conditional verifier. Pin the new digest and schema separately from both affine8 bundles.

Screen on the 12 archived multilingual requests with different topics. These have been used to compare expert widths and are development data. Compare direct, fitted 384 affine8, original 512 affine8 and original 512 affine4, then reverse both launch and prompt order. Check every emitted token against archived direct and each old route's counters against its own records. Measure total request time, round counts and process peak footprint. To justify a second workload comparison, the four-bit head must reduce peak footprint relative to 384, beat 384 on pooled throughput and remain within 2% of 512 affine8 on pooled throughput. Estimate uncertainty with paired request resampling. The screen covers one host and single-request greedy decoding.

For a passing screen, repeat the same four routes on the 18 previously graded workflow tasks from the v0.3.13 serving archive. Keep that comparison separate because output lengths, termination and content differ from the multilingual panel.

## Reproduction on MLX

Use the [v0.3.14 research runner and model paths](compact-diagonal-readout.md). The full-width affine8 and affine4 exports pin the original BF16 MTP and are independent of DFlash2.

```sh
git -C "$ENGINE" apply "$BENCH/original512-affine4.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_expert_precision)
python "$BENCH/compact_prepack.py" --source "$TARGET" --original --bits 4 --output "$WORK/original512-affine4"
python "$BENCH/original512_affine4.py" --engine "$BINS/qwen4_expert_precision" --target "$TARGET" \
  --fitted "$PACKED384" --original "$PACKED512" --four-bit "$WORK/original512-affine4" \
  --reference "$DISTINCT" --output "$WORK/precision-screen"
```

For the second workload use the same command with `--screen "$WORK/precision-screen/summary.json"`, a new output directory, and `--reference` pointing to `serving` from the v0.3.13 full-width measurement archive.

Check the 29 dense tensors against their BF16 source, validate the packed expert layouts and exercise incorrect input bundles through the actual engine.

```sh
python "$BENCH/original512_affine4_admission.py" --engine "$BINS/qwen4_expert_precision" \
  --target "$TARGET" --four-bit "$WORK/original512-affine4" --original "$PACKED512" \
  --output "$WORK/affine4-admission.json"
```

## Checkpoint and multilingual results

Two exports from the pinned BF16 source produced the same 559,625,800-byte weight file. Its SHA-256 is `eef7709632d24944322b747417f18ac6db99635811ca11a7918e7f30ddbc6f0a`. The other 29 tensor values and dtypes matched the parent. Eight mismatched bundle, metadata or payload checks were rejected. The new weight file is 25.2% smaller than the fitted 384 affine8 checkpoint and 41.8% smaller than the full 512 affine8 checkpoint.

| 12 distinct topics | Pooled tok/s | Rounds per pass | Accepted / proposed | Max process footprint GB |
| --- | ---: | ---: | ---: | ---: |
| Direct | 48.51 | — | — | 22.86 |
| Fitted 384 affine8 | 45.97 | 729 | 411 / 721 | 24.44 |
| Original 512 affine8 | 47.40 | 695 | 445 / 685 | 24.80 |
| Original 512 affine4 | 47.00 | 703 | 437 / 693 | 24.13 |

Each pass emitted 1,152 identical tokens. The four-bit model needed eight more verification rounds than the eight-bit 512, while retaining 26 of the 34 rounds saved over the fitted 384. Its paired throughput change was +2.23% against fitted 384 (95% interval +0.34% to +4.37%), −0.86% against full-width affine8 (−1.78% to +0.01%) and −3.12% against direct (−6.06% to −0.26%). It passed the development screen and advanced to the separate workflow panel. Peak process footprint is the largest Darwin footprint across both launches and includes startup. Each process measured a warmup before timing the requests.

## Workflow replication

| 18 workflow requests | Pooled tok/s | Rounds per pass | Accepted / proposed | Max process footprint GB |
| --- | ---: | ---: | ---: | ---: |
| Direct | 39.80 | — | — | 24.69 |
| Fitted 384 affine8 | 41.40 | 469 | 420 / 468 | 26.35 |
| Original 512 affine8 | 41.57 | 468 | 421 / 467 | 26.71 |
| Original 512 affine4 | 41.34 | 470 | 419 / 469 | 26.04 |

The four-bit model reproduced 894 target tokens on each pass. Thirteen requests stopped before the cap. All routes produced the same answers as the previously graded direct reference (5/18 strict task successes). The new route was 3.87% faster than direct on this panel (paired 95% interval +2.36% to +5.04%). The changes relative to fitted 384 (−0.15%, −1.52% to +0.93%) and full-width affine8 (−0.54%, −1.58% to +0.30%) were within measurement uncertainty. Its peak process footprint was 0.31 GB lower than fitted 384 and 0.67 GB lower than original 512 affine8. Across both panels, this model offers lower memory use with throughput close to the eight-bit full-width model. Direct was fastest on the capped multilingual panel.

[Quantized weights and inference instructions](original512-affine4-model-card.md) · [Detailed results](original512-affine4-results.json) · [Download per-request measurements](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.16/qwen4-35b-native-mtp-512-affine4-measurements.tar.gz)

## Where four-bit experts lose a proposal

A follow-up on the same 12 development requests scored the full vocabulary at identical target prefixes. Replaying the original and four-bit ranks reproduced each model's archived token stream and per-request counters. On 666 nonterminal positions actually attempted by both full-width models, both predicted correctly at 418 and both missed at 227. Eight-bit alone was correct at 15 and four-bit alone at six. On **all 15** of the eight-bit-only hits the four-bit model placed the target token second. The fitted 384-channel head also missed nine of those 15.

A counterfactual replay preserves all four-bit hits and grants a correction only where the eight-bit model supplied the correct top-one token and the four-bit model ranked it second. Recomputing the trajectory after each correction would lower the four-bit schedule from 703 to 691 rounds. Allowing eight-bit corrections at any rank yields the same 691 rounds on this panel. Actual eight-bit serving used 695. This identifies a concrete quantization-recovery training target: preserve the eight-bit ordering on close competitors while retaining the four-bit model's existing hits. The ideal selector sees the reference answer and incurs no cost. Establish any deployable benefit on separate data with full-vocabulary decoding and end-to-end timing.

Apply the precision overlay, the [packed-width scorer overlay](compact-packed-width-ranks.md), then `original512-affine4-ranks.patch` to the v0.3.14 research checkout and rebuild `qwen4_width_attribution`. Use the `serving` and `rejections` directories from the v0.3.16 measurements archive.

```sh
python "$BENCH/original512_affine4_ranks.py" --engine "$BINS/qwen4_width_attribution" \
  --target "$TARGET" --bundle "$WORK/original512-affine4" --serving "$EVIDENCE/serving" \
  --rejections "$EVIDENCE/rejections" --output "$WORK/four-bit-ranks"
```

[Per-request ranks and recovered rounds](original512-affine4-rank-results.json) · [Raw four-bit prefix records](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.16/qwen4-35b-native-mtp-512-affine4-ranks.json.gz)
