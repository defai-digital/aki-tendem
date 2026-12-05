# Isolating gate/up and down precision in the Qwen native MTP

The v0.3.16 full-width affine4 checkpoint put the correct token second on fifteen positions where both expert precisions attempted a proposal and only affine8 succeeded. Create a two-by-two precision comparison using the two released export layouts. For each hybrid copy full packed tensors, including their scales and biases, from the verified original four- and eight-bit projections. Preserve the other 29 weights, the affine4 vocabulary head and the conditional verifier.

Score both hybrids at exactly the same committed prefixes on the same twelve multilingual requests. Require each replay to reproduce its own live verifier counters and the archived direct IDs. At the fifteen affine8-only hits, also report how often just one eight-bit projection suffices. Use the six affine4-only hits to detect losses. Record all four actual round counts; matched-position counts alone cannot predict these. These requests are development data. The 694 MB four-bit gate/up with eight-bit down candidate remains smaller than the 748 MB fitted 384 model. Advance it to paired timing on a separate workload only if it recovers at least half of the eight-round gap on this development panel (699 rounds or fewer). The reverse hybrid is an attribution control and exceeds that size budget.

## Matched-prefix results

Both mixed heads produced the archived 1,152 direct tokens across 12 requests. Replaying each head's vocabulary ranks reconstructed its own per-request serving counters. The following cells count jointly attempted positions, conditional on the two homogeneous parents having reached them.

| Parent outcome | Both hybrids correct | Only down8 correct | Only gate8 correct | Neither correct |
| --- | ---: | ---: | ---: | ---: |
| Only full affine8 correct | 5 | 4 | 3 | 3 |
| Only full affine4 correct | 2 | 1 | 1 | 2 |
| Both parents wrong | 0 | 1 | 2 | 224 |
| Both parents correct | 415 | 2 | 1 | 0 |

Restoring the down projection alone recovered nine of the fifteen lost predictions. Restoring gate/up alone recovered eight, with five shared. Three needed both high-precision projections. Both hybrids also introduced losses, so recovery should be measured on full trajectories. Full affine4 used 703 rounds, down8 used 697, gate8 used 701 and full affine8 used 695. Down8 recovered six of the eight net rounds at a weight cost of 134,217,728 bytes over full affine4. It occupied 693,843,528 bytes; the reverse hybrid occupied 828,061,256. These counts establish a precision tradeoff on the development panel. Throughput and memory require separate serving measurements.

## Independent workflow timing

On the 18 historical workflow tasks, all four arms emitted the same 894 tokens per pass. Direct reached 39.82 tokens/s, full affine4 41.51, down8 41.55 and full affine8 41.53. Down8 saved one verification round per pass against affine4 (469 versus 470). Its throughput gain was +0.11% with a paired 95% interval of −0.19% to +0.45%. Its maximum observed process footprint was 26.17 GB versus 26.05 GB for affine4. These measurements include prompt processing and cover one warmed M2 Ultra.

## Fresh graded crossover

The [twelve additional requests](native-task-crossover.json) comprise four Python execution traces, four simulated tool decisions and four multilingual data-extraction tasks. Answers are graded against exact JSON, including types. Native options, public DFlash2, compatible Tendem and direct decoding share the pinned target, tokenized prompts and greedy output cap of 64. Use a warmup in each fresh process; reverse process and request order on the second pass. Report measured request time from prompt prefill to last token. The prompts are short, and the task suite measures generation for simulated tools without invoking any external service. Compare every native token to the direct reference and report all routes' exact-output and task-success counts. Two passes on one host cannot isolate small thermal or order effects.

| Route | Output tokens/s | p50 / p95 request latency (ms) | Correct tasks per pass |
| --- | ---: | ---: | ---: |
| Released native affine4 | 24.09 | 487 / 698 | 10/12 |
| Native down8 | 24.06 | 489 / 699 | 10/12 |
| Direct | 23.58 | 515 / 719 | 10/12 |
| Compatible Tendem | 22.77 | 527 / 753 | 10/12 |
| Public DFlash2 | 22.27 | 538 / 767 | 10/12 |

Each route produced the same 148 output tokens per pass, including the two incorrect answers. All passed 3/4 code, 3/4 tool and 4/4 multilingual tasks. On the two misses, direct and all drafters returned two Python chunks in the wrong order and misidentified the outstanding book loan. All requests stopped before the 64-token cap.

Released affine4 was +2.16% versus direct (paired 95% interval +0.32% to +4.00%), +5.82% versus compatible (+3.82% to +7.82%) and +8.20% versus public DFlash2 (+6.10% to +10.28%). Both native variants used 79 rounds per pass. Down8 versus released affine4 was −0.11% (−0.54% to +0.32%). Given the extra 134 MB, retain the released four-bit checkpoint. These short requests and the historical 18-request panel favor native over direct on this host. Direct was faster in the [longer multilingual comparison](original512-affine4.md).

[Machine-readable results](native-precision-results.json) · [Per-request evidence archive](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.17/qwen4-35b-native-precision-and-task-measurements.tar.gz)

## Reproduce

Use the [full-width v0.3.16 research runner](original512-affine4.md). Apply the two scorer overlays from the [four-bit rank comparison at 81d7510](https://github.com/defai-digital/ax-tendem/blob/81d7510/backends/mlx/benchmarks/qwen4-35b/original512-affine4.md#where-four-bit-experts-lose-a-proposal), followed by `mtp-mixed-experts.patch`. The recovery-study overlays are separate experiments. Set `PACKED4` and `PACKED8` to the full-width parent bundles and `EVIDENCE` to the extracted v0.3.16 measurement archive. Decompress the supplementary four-bit ranks into `RANKS4`.

```sh
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx \
  --bin qwen4_expert_precision --bin qwen4_width_attribution)
python "$BENCH/mtp_mixed_experts.py" --four "$PACKED4" --eight "$PACKED8" --output "$WORK/down8"
python "$BENCH/mtp_mixed_experts.py" --four "$PACKED4" --eight "$PACKED8" --wide-gate --output "$WORK/gate8"
python "$BENCH/mtp_mixed_attribution.py" --engine "$BINS/qwen4_expert_precision" --scorer "$BINS/qwen4_width_attribution" \
  --target "$TARGET" --down "$WORK/down8" --gate "$WORK/gate8" --serving "$EVIDENCE/serving" \
  --rejections "$EVIDENCE/rejections" --four-ranks "$RANKS4" --output "$WORK/mixed-ranks"
python "$BENCH/mtp_mixed_timing.py" --engine "$BINS/qwen4_expert_precision" --target "$TARGET" \
  --down "$WORK/down8" --four "$PACKED4" --eight "$PACKED8" --screen "$WORK/mixed-ranks/summary.json" \
  --reference "$EVIDENCE/workflow" --output "$WORK/mixed-workflow"
python "$BENCH/native_task_crossover.py" --engine "$BINS/qwen4_expert_precision" --target "$TARGET" \
  --compatible-engine "$COMPAT_ENGINE" --four "$PACKED4" --down "$WORK/down8" \
  --public "$PUBLIC" --tendem "$COMPAT" --output "$WORK/mixed-fresh"
```

Use the v0.3.12 [workflow comparator configuration](compact-workflow.md) for `COMPAT_ENGINE`, `PUBLIC` and `COMPAT`.
