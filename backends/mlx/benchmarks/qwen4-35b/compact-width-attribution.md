# Where the 384-channel native Qwen4 MTP misses a proposal

On each request, advance the pinned MXFP4 target one token at a time. At each prefix record its next greedy token and the rank of that token under each of four draft heads. All heads see the same committed history. Require replay to reproduce the direct token stream for each head and the measured prepacked model's proposal, acceptance and round counts. The rank uses ascending token ID to break score ties, matching the greedy decoder.

Use all 18 independent workflow requests and a subset of the previously published 48 multilingual requests. In the latter, take one request per language, with topic equal to the language index modulo four. This gives three requests per topic. Score only the nonterminal positions where the released 384-channel route actually attempted a proposal. Accepted bonus positions, the final cap-only step and target stop tokens are excluded. Count gains and losses separately when the more expensive head exchanges correct and wrong predictions.

| Head | Routed experts | Draft vocabulary readout |
| --- | --- | --- |
| Packed | Fitted 384, prepacked affine8 | Affine4 |
| Fitted | Same 384 fit, BF16 | Affine4 |
| Full | Original Qwen 512, BF16 | Affine4 |
| Full BF16 | Original Qwen 512, BF16 | BF16 |

The first comparison isolates storage precision on the fitted expert projections. The second restores the original Qwen expert capacity and weights. The last changes only the full head's vocabulary readout. A top-k hit indicates the target token was available at that rank. Only rank one is the greedy proposal. These conditional counts do not measure how the other heads would schedule their own proposals or how fast they would serve requests.

## Reproduction

Start with the engine checkout and overlays used for the host-margin verifier. Use the fitted BF16 sidecar, the v0.3.9 prepacked sidecar, and the target pack including the original Qwen MTP weights. Supply the serving records from the independent workflow experiment and the v0.3.9 multilingual holdout. [Verifier build](compact-host-margin.md) · [Original fit](compact-width.md) · [Prepacked weights](compact-prepacked-model-card.md) · [Workflow records](compact-workflow.md)

```sh
cp "$BENCH/qwen4_prefix_attribution.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/qwen4_width_attribution.rs"
git -C "$ENGINE" apply "$BENCH/compact-prefix-attribution.patch"
git -C "$ENGINE" apply "$BENCH/compact-width-attribution.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_width_attribution)
python "$BENCH/compact_width_attribution.py" \
  --engine "${CARGO_TARGET_DIR:-$ENGINE/target}/release/qwen4_width_attribution" \
  --target "$TARGET" --packed "$PREPACKED" --fitted "$FITTED_384" \
  --workflow "$WORK/workflow-fresh" --multilingual "$MULTILINGUAL_SERVING" --output "$WORK/width-ranks"
```

## M2 Ultra results

All four heads saw the same 2,006 target anchors across the 30 requests. The 384-channel packed head reproduced all 30 live proposal, acceptance and round counts. The following table uses the subset of attempted nonterminal positions.

| Correct next-token rank | Workflow top 1 / 462 | Workflow top 2 / 462 | Multilingual top 1 / 710 | Multilingual top 2 / 710 |
| --- | ---: | ---: | ---: | ---: |
| Packed 384, affine4 readout | 420 | 447 | 401 | 482 |
| Fitted BF16 384, affine4 readout | 418 | 447 | 398 | 485 |
| Original 512, affine4 readout | 422 | 447 | 451 | 532 |
| Original 512, BF16 readout | 427 | 448 | 460 | 530 |

Using BF16 for the same fitted experts recovered one multilingual miss and lost four. Restoring the full 512-channel experts at the same affine4 readout recovered 72 and lost 19 versus fitted BF16. On the workflow panel that same change recovered nine and lost five. Restoring width and the original expert weights helped most on the multilingual subset.

Of 309 multilingual misses by the packed model, 235 remained wrong with the full BF16 head. That head recovered 74 but introduced 15 misses previously predicted correctly. On the workflow panel the corresponding counts were 30 shared misses, 12 recovered and five introduced. These observations support testing preservation of the full teacher's correct multilingual predictions during compression. The shared errors require a separate training or candidate-generation experiment. These counts alone do not establish a live benefit for the larger head or predict the effect of collecting more data. [All ranks and transitions](compact-workflow-results.json) · [Raw target prefixes and head outputs](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.12/qwen4-35b-native-workflow-measurements.tar.gz)

## How many rounds could an ideal choice between two tokens save?

Replay the entire target sequence in the v0.3.12 archive. At each eligible anchor, grant the drafter a correct proposal whenever the target token appears in its top two or top four. A correct proposal advances two tokens, so the next anchor depends on the hypothetical decision. The existing single-proposal schedule, terminal behavior and cap remain fixed. Replay at rank one agrees with the actual packed schedule on all 30 requests. The experiment assumes a free, perfect choice between candidates and measures verification rounds only.

| Panel and head | Greedy rounds | Ideal top-two rounds | Ideal top-four rounds |
| --- | ---: | ---: | ---: |
| 18 workflow, packed 384 | 469 | 454 | 450 |
| 18 workflow, original 512 with affine4 readout | 468 | 455 | 450 |
| 12 multilingual, packed 384 | 716 | 664 | 622 |
| 12 multilingual, original 512 with affine4 readout | 679 | 632 | 609 |

The best possible top-two choice with the existing packed head saves 15 rounds (3.2%) on workflows and 52 (7.3%) on this multilingual subset. A live top-two route would have to pay the cost of selecting or verifying the extra candidate. The measured top-one width effect on these greedy histories provides a lower-complexity experimental control. Direct and packed timings still need to be measured alongside any new serving route.

```sh
python "$BENCH/compact_rank_budget.py" --ranks "$WORK/width-ranks" \
  --workflow "$WORK/workflow-fresh" --multilingual "$MULTILINGUAL_SERVING" \
  --output "$WORK/rank-budget.json"
```
