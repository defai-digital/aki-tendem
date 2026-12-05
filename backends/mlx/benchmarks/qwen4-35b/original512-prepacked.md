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

## M2 Ultra results

| Panel | Direct tok/s | Fitted 384 tok/s | Original 512 tok/s | 512 vs 384, paired 95% interval | Verification rounds, 384 → 512 |
| --- | ---: | ---: | ---: | --- | ---: |
| 12 multilingual requests | 51.31 | 47.23 | 48.95 | +3.64% [+2.41%, +4.86%] | 722 → 683 |
| 24 additional multilingual requests | 51.27 | 48.55 | 49.97 | +2.93% [+2.04%, +3.85%] | 1,360 → 1,299 |
| 18 workflow requests | 39.84 | 41.77 | 41.81 | +0.09% [−0.46%, +0.68%] | 469 → 468 |

The native routes produced the archived 1,096, 2,150 and 894 direct output tokens respectively in each pass. On the 24-request confirmation, original 512 accepted 832 of 1,287 proposals. Fitted 384 accepted 771 of 1,347. Each of the four topics gained over fitted 384 and each still favored direct. Resampling whole topics gave a descriptive interval of +2.12% to +3.76% against fitted and −4.32% to −1.22% against direct. These translations cover four semantic prompts. The workflow outputs retain the published 5/18 exact JSON task score.

Peak process footprint on the 24-request confirmation was **23.67 GB** for original 512, **23.31–23.32 GB** for fitted 384 and **21.78–21.79 GB** for direct. Across the mixed 30-request screen those ranges were 26.96–27.03 GB, 26.60–26.67 GB and 24.92–24.99 GB, respectively. Darwin maximum resident set size alone rounded to 25.42 GB for every route in both experiments. Values include startup and are decimal GB.

On the 12 multilingual requests, target verification accounted for about 84% of timed request work with either model. The larger head needed 39 fewer verifier rounds. Its improvement came with a larger footprint and left a 4.60% gap to direct; the gap was 2.53% on the 24-request confirmation. The measured choice on multilingual M2 Ultra requests is direct. The 384-channel model offers comparable workflow throughput to 512 with a smaller checkpoint. [Metrics and paired comparisons](original512-prepacked-results.json) · [Raw launches and checksums](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.13/qwen4-35b-full-width-affine8-measurements.tar.gz)
