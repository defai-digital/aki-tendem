# First native MTP rejections at the two deployed expert widths

Replay the 12 distinct-topic requests from v0.3.14. Both draft heads use the same frozen target trunk, affine8 routed expert weights and affine4 vocabulary readout. Each head computes its own draft states at each committed target prefix. The narrower head uses fitted weights; the full-width head uses the original Qwen weights. The comparison changes width and weights together. Both greedy schedules reproduce all 1,152 direct output tokens and their archived per-request round, proposal and acceptance counts.

| On the same target prefix | Positions attempted by 384 | Positions attempted by 512 | Positions attempted by both |
| --- | ---: | ---: | ---: |
| Both models correct | 396 | 378 | 336 |
| Only 384 correct | 15 | 14 | 10 |
| Only 512 correct | 69 | 67 | 59 |
| Same wrong token | 164 | 156 | 143 |
| Different wrong tokens | 77 | 70 | 64 |
| Total nonterminal positions | 721 | 685 | 612 |

On nine requests the first nonterminal rejection happened at exactly the same offset for both widths. On six requests both models missed at the very first proposal. The Traditional Chinese question was one such example: the desired token ranked 87th for the fitted head and 120th for the full head. The Japanese question was another: the corresponding ranks were five and four. Each language appears with a different topic, so a single observation cannot identify a language effect.

On the 612 commonly attempted positions, 207 proposals were wrong for both widths. At 67 of those positions the target token was in at least one head's top two, at 109 it was in at least one top four, and at 98 it was outside both top fours. A perfect, free choice between the two top-one predictions would require 684 rounds after recomputing the schedule at every decision. The actual full-width route used 695 rounds and fitted 384 used 729. This bounds a perfect selector's additional reduction relative to 512 at 11 rounds (1.58%) on these requests. Running two heads or training a selector incurs additional cost. The larger opportunity suggested by these observations is to retain full-width predictions at a lower expert cost and train against the remaining shared misses on separate requests.

Starting from the [v0.3.14 prefix scorer](compact-diagonal-readout.md), add the full-width prepacked scorer mode. Use the v0.3.14 archive's `distinct` directory as `DISTINCT`.

```sh
git -C "$ENGINE" apply "$BENCH/compact-packed-width-ranks.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_width_attribution)
python "$BENCH/compact_packed_width_ranks.py" --engine "$BINS/qwen4_width_attribution" \
  --target "$TARGET" --fitted "$PACKED384" --original "$PACKED512" \
  --reference "$DISTINCT" --output "$WORK/packed-width-ranks"
```

[Per-request first rejections and transition counts](compact-packed-width-ranks-results.json) · [Full prefix ranks](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.16/qwen4-35b-native-mtp-512-affine4-measurements.tar.gz)
