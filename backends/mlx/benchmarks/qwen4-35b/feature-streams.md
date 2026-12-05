# Predicting draft coordinates from Qwen4 residual streams

Qwen4's native MTP reads four residual streams before the final mixer. The [released AX feature drafter](feature-model-card.md) reads the mixed state that supplies the target's vocabulary head. We tested whether those streams carry predictive information lost in mixing, and whether changing the coordinates used to supervise the encoder can help. All models share the released rank-128 decoder, bias and target vocabulary head. The external Qwen MTP and DFlash2 weights were absent from the target directory.

## Features and training

The capture records the four 2,048-wide streams from the target forward that produced the verified anchor. It also records that anchor's embedding, its token ID, the mixed state and the request-local step. Across 184 distinct tokenized requests and 5,853 recorded positions, every shared field matched the original direct capture exactly. Inputs always come from the already-computed row before processing the anchor. Only the training labels and supervised coordinates use the next row. The live verifier recomputes the student's proposals from its current decoding state.

The training corpus contains 2,967 transitions from the same 96 requests used for v0.3.2. Three encoders use the mixed state, only the first residual stream, or the four concatenated streams. Each includes the anchor embedding. The four-stream input uses joint RMS normalization followed by a factor of one half, keeping its hidden component at the same L2 scale as a single normalized stream. The four-stream model has a 10,240 × 128 encoder and 3.0 MiB of BF16 weights. The first-stream and mixed models have 4,096 × 128 encoders and 1.5 MiB of weights.

For each input we fitted two coordinate targets. The first is the least-squares projection of the normalized future hidden state into the fixed affine decoder. The second starts there and makes bounded changes directed at the correct training token. It preserves already correct coordinates, checks the actual BF16 vocabulary argmax, and uses the original coordinate if the search fails. Correction made the training target token recoverable at all 2,967 training positions, up from 1,647, with displacement capped at 18.64. A prefix encoder still has to predict those coordinates without seeing the next token.

Every encoder uses ridge initialization followed by 144 encoder-only updates with the same correct labels, mined negatives from the teacher and published student, learning rate and batch order. The six variants were ranked by validation verifier rounds, with full-prefix correct predictions as the tiebreaker. The original released model is a serving reference. Its original centered ridge initialization and its negative-mining inputs differ from those of the six-arm comparison.

| Prefix input | Coordinate target | Validation correct / 372 | Verifier rounds |
| --- | --- | ---: | ---: |
| Mixed | Nearest | 136 | 285 |
| Mixed | Corrected | 141 | 283 |
| First residual stream | Nearest | 141 | 282 |
| First residual stream | Corrected | 144 | 279 |
| Four residual streams | Nearest | 152 | **272** |
| Four residual streams | Corrected | 153 | 273 |
| Published mixed student | Original training | 138 | 282 |

Correction helped the two narrower encoders on validation. The four-stream nearest model won the predefined rounds comparison. All subsequent panel comparisons use this locked model, including on the four panels considered in earlier feature studies.

Four validation-only controls help interpret the feature comparison. Repeating the mixed input four times at half scale matches the full encoder parameter count and preserves the mixed ridge Gram matrix. It gave 291 rounds before token training (identical to mixed) and 280 after training. Repetition changes Adam's parameterization. A fixed random signed permutation and sum of the four streams, with the same encoder dimensions as mixed, gave 278 rounds after training. Shuffling all 2,967 prefix stream vectors across requests within the same generation step while preserving each anchor embedding gave 312 rounds. These controls support an effect from prefix-specific stream information beyond extra encoder parameters on this validation set.

Shuffling the training-time displacement between corrected and nearest coordinates, within the same generation step, gave 274 rounds for the full input. The correctly aligned correction gave 273, and nearest alone gave 272. The data provide little evidence for a gain from token-directed displacement with all four streams.

## Serving and generalization

| Actual proposals accepted / proposed, per pass | Confirmation (12) | Evolution (16) | Holdout (36) | Multilingual (12) |
| --- | ---: | ---: | ---: | ---: |
| Published model | 75/287 | 76/402 | 216/854 | 17/343 |
| Four-stream model | 86/277 | 86/392 | 232/838 | 26/335 |

On these panels the new model reduced the total verifier rounds from 1,946 to 1,900. The advantage came from tokens that had appeared as positive training labels. On historical positions with previously unlabelled gold tokens, matches fell from 4/700 to 0/700, and on the multilingual panel from 1/309 to 0/309. Greater access to target features improved aggregate prediction but did not close this coverage gap.

Six fresh processes ran direct, published, four-stream, four-stream, published and direct. Each warmed up once and then handled all 76 greedy requests, with a 32-token cap and reversed prompt order in the last three processes. Both students reproduced the same 2,403 direct output IDs per pass. Every request's actual proposals, acceptances and rounds matched the offline trajectory in both passes.

| Tokens/s including prefill | Confirmation | Evolution | Holdout | Multilingual |
| --- | ---: | ---: | ---: | ---: |
| Direct | 39.67 | 40.17 | 39.44 | 43.75 |
| Published | 37.11 | 37.40 | 36.84 | 40.06 |
| Four-stream | 37.21 | 37.38 | 36.80 | 40.11 |
| Four-stream vs published, paired 95% interval | +0.28% (+0.02% to +0.58%) | −0.06% (−0.39% to +0.25%) | −0.11% (−0.29% to +0.06%) | +0.13% (−0.17% to +0.44%) |

The four-stream model ran 6.19–8.32% slower than direct. The singleton verifier still performs one target forward per accepted extra token. These timing intervals resample prompts within domains on one host and two launches per arm. This experiment provides no task-quality, CUDA, M5, concurrent or long-context qualification.

## Can confidence pay for two-token verification?

We replayed a margin policy on the four-stream candidate's direct trajectory. Every eligible round still pays for a draft. A round with a sufficient gap between its top two logits verifies both tokens. Other rounds advance only the verified anchor. We selected a margin of 2.375 on validation using the previously measured 28.57 ms interleaved pair and 17.26 ms singleton target costs. The target-time estimate subtracts the incremental cost of every pair and credits a saved singleton on acceptance. This is a simulation with constant earlier target costs, not an end-to-end measurement of the dynamic policy.

| Locked margin, historical target costs | Confirmation | Evolution | Holdout | Multilingual |
| --- | ---: | ---: | ---: | ---: |
| Paired rounds accepted / taken | 36/40 | 34/63 | 104/118 | 5/5 |
| Target time available per attempted draft | 0.52 ms | −0.28 ms | 0.48 ms | 0.08 ms |

The actual singleton serving calls spent 2.15–2.21 ms per attempted draft across those panels. On Evolution the estimated paired target work alone was more expensive than direct. Draft latency includes the original Rust route's full readout and host synchronization. The gated route could incur additional decision overhead.

We then precomputed the decoder and target head product in FP32, stored the projected vocabulary rows and bias in BF16 (61.1 MiB), and retained the 128-dimensional student coordinate. On 48 matched validation prefixes, with two synchronized singleton calls per arm, computing the encoder, greedy ID and top-two margin averaged 2.18 ms through the original head and 0.89 ms through the projected head. The two paths agreed on 94/96 timed IDs. The microbenchmark excluded target verification and feature extraction. Projecting the head changes rounding, so we recomputed the candidate paths and selected the margin on validation again. None of the four evaluation panels allowed 0.89 ms per proposal under this cost model. This provides little reason to deploy this particular combination as a speed optimization on M2 Ultra.

[Per-request results, checkpoint hashes and controls](feature-stream-results.json)

## Reproduce on MLX

Use the feature-enabled engine from the [v0.3.2 model card](feature-model-card.md) and the original direct, extra and multilingual captures described in the [distillation study](feature-distill.md#reproduce). PARENT is the extracted v0.3.2 feature model directory. Use absolute paths and a fresh output directory.

```sh
git -C "$ENGINE" apply "$BENCH/stream-feature-capture.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_native_panel)
cp "$ENGINE/target/release/qwen4_native_panel" "$WORK/capture-panel"
python "$BENCH/feature_streams.py" capture --engine "$WORK/capture-panel" --target "$TARGET" --output "$WORK/streams"
git -C "$ENGINE" apply -R "$BENCH/stream-feature-capture.patch"
git -C "$ENGINE" apply "$BENCH/stream-feature-serving.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_native_panel)
BIN="$ENGINE/target/release/qwen4_native_panel"
python "$BENCH/feature_streams.py" fit --rows "$ROWS" --extra "$EXTRA" --fresh "$FRESH" --streams "$WORK/streams" --target "$TARGET" --parent "$PARENT" --output "$WORK/models"
python "$BENCH/feature_basis_live.py" --engine "$BIN" --rows "$ROWS" --extra "$EXTRA" --fresh "$FRESH" --target "$TARGET" --models "$WORK/models" --output "$WORK/live"
python "$BENCH/feature_streams.py" controls --rows "$ROWS" --extra "$EXTRA" --fresh "$FRESH" --streams "$WORK/streams" --target "$TARGET" --parent "$PARENT" --output "$WORK/controls.json"
python "$BENCH/stream_verify_budget.py" --rows "$ROWS" --extra "$EXTRA" --fresh "$FRESH" --streams "$WORK/streams" --target "$TARGET" --models "$WORK/models" --live "$WORK/live" --output "$WORK/budget.json"
python "$BENCH/stream_readout_cost.py" --rows "$ROWS" --extra "$EXTRA" --fresh "$FRESH" --streams "$WORK/streams" --target "$TARGET" --models "$WORK/models" --gate "$WORK/budget.json" --output "$WORK/readout.json"
```
