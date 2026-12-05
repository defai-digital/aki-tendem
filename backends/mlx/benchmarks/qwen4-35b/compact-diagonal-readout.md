# Teaching the native drafter from the deployed target's token choices

Keep the 384-channel fitted native MTP. Give each of its 2,048 final hidden coordinates one trainable gain between 0.875 and 1.125. Multiply the draft vocabulary projection's columns by the gains before startup affine4 packing. This leaves the verifier and the number of decoding operations per proposal unchanged. Compare two training objectives: a linear approximation to the gain's effect and the same fit with the BF16 fold and affine4 quantization in its forward pass.

Use 72 distinct training requests from the original and mixed calibration sets (48 each, 24 shared). At each committed target prefix, record the packed drafter's hidden vector, the target's greedy next token and the highest-scoring different draft token. Keep nonterminal positions at which the existing single-proposal schedule actually attempted a draft, including both hits and misses. Check the reconstructed greedy token sequences and all per-request proposal, acceptance and round counts against live direct and compact runs. Give each request equal total weight.

Fit the target-versus-rival logistic loss with 80 full-batch Adam updates, learning rate 0.01 and an L2 penalty of four times mean squared gain displacement from one. Both fits start at identity. The linear fit adds the dense-head margin change to the measured affine4 margin. The quantization-aware fit estimates the change from dequantized affine4 rows after the BF16 fold and passes gradients through the dense approximation. Candidates outside the training pair still compete in the live full-vocabulary readout.

Screen on 12 different calibration requests and 12 held-out multilingual requests. Compare actual greedy target IDs to direct and the identity-folded schedule to the unfurled baseline. Advance a fitted head only if neither panel needs more rounds than control and it saves at least 1% of combined verification rounds. A candidate passing the screen needs a fresh paired end-to-end comparison against the original model and direct. The two validation panels are development screens used in prior experiments, so estimates on them are conditional.

## Reproduce

Use the v0.3.13 native research executable source, the v0.3.12 prefix-scoring overlays, the released v0.3.9 prepacked sidecar and the full MXFP4 target. Apply the readout overlay to the same checkout containing both research binaries. The training capture stays outside the timed serving executable. [512/384 benchmark setup](original512-prepacked.md) · [Prefix scorer build](compact-width-attribution.md)

```sh
git -C "$ENGINE" apply "$BENCH/compact-diagonal-readout.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx \
  --bin qwen4_width_attribution --bin qwen4_expert_precision)
BINS="${CARGO_TARGET_DIR:-$ENGINE/target}/release"
python "$BENCH/compact_diagonal_readout.py" --engine "$BINS/qwen4_expert_precision" \
  --scorer "$BINS/qwen4_width_attribution" --target "$TARGET" \
  --bundle "$PACKED384" --out "$WORK/readout-fit"
```

## New multilingual topics

Use twelve original open-response tasks, one per language and one per topic. Tokenize with the same pinned chat template. Check disjoint tokenized prompts against training, validation, the earlier 18 workflow tasks and 48 translations. Each is capped at 96 tokens. Run direct, fitted 384 and original 512, plus each readout fit that passes the development screen, then reverse both process and within-process request order. Every launch gets its own warmup and every response must match the first direct launch token by token. Record end-to-end request time and process footprint. These requests measure greedy equivalence and timing. Their open answers have no separately graded quality score. [Frozen questions](native-distinct-topics.json)

```sh
python "$BENCH/native_distinct_topics.py" --engine "$BINS/qwen4_expert_precision" --target "$TARGET" \
  --fitted "$PACKED384" --original "$PACKED512" --study "$WORK/readout-fit" --output "$WORK/distinct"
```

Separately replay identity, linear and quantization-aware heads on all 72 training prompts with the real affine4 model. Compare their committed outputs to the captured singleton reference and compare identity rounds with the original schedule. This checks whether better margins on a fixed pair survive competition with the entire vocabulary and the changed sequence of attempted positions.

## Development screen

The capture produced 1,229 nonterminal proposals from the released schedule, involving 1,363 distinct target or rival vocabulary rows. Both fits increased the number of strictly positive margins on their fixed training pairs from 926 to 985. After actual affine4 folding, neither fit passed the live development screen.

| 12-request panel | Existing rounds | Linear fit | Quantization-aware fit |
| --- | ---: | ---: | ---: |
| Original validation | 213 | 214 | 214 |
| Multilingual validation | 229 | 228 | 230 |
| Combined | 442 | 442 | 444 |

The identity gain reproduced every control schedule. All five routes, including direct, emitted identical tokens. The linear fit exchanged one round between panels; the quantization-aware fit added two. The measured result supports keeping the existing draft readout. Only the original models advanced to the new-topic timing comparison.

On the 72 training requests the real deployment head used 1,271 rounds with identity gains, 1,256 with linear gains and 1,251 with quantization-aware gains. Accepted proposals rose from 931 to 946 and 951 respectively. The 15- and 20-round reductions survived full-vocabulary competition on these training prompts. They did not carry over to the two development panels. This narrows the next training question to generalization. It also shows why improved fixed-pair margins cannot be counted as saved verifier rounds.

## Results on twelve different topics

| Route | Pass 1 tok/s | Pass 2 tok/s | Pooled tok/s | Rounds per pass | Accepted / proposed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 44.73 | 48.71 | 46.63 | — | — |
| Fitted 384 | 43.99 | 45.91 | 44.93 | 729 | 411 / 721 |
| Original 512 | 46.60 | 47.33 | 46.96 | 695 | 445 / 685 |

Each route returned the same 1,152 tokens per pass. All twelve responses reached the 96-token cap. Across both passes the full-width model was faster than fitted 384 on each request. Its pooled gain was 4.52% (paired request-bootstrap 95% interval +3.00% to +6.09%). Against direct it gained 0.70% (−3.18% to +4.39%), and the faster route changed between passes. Direct varied from 44.73 to 48.71 tok/s between launches. These results extend the 512 versus 384 finding to twelve additional topics. They do not establish a general speed advantage over direct on M2 Ultra.

[Detailed metrics](compact-diagonal-readout-results.json) · [Capture, learned gains and per-request outputs](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.14/qwen4-35b-native-readout-and-multilingual-measurements.tar.gz)
