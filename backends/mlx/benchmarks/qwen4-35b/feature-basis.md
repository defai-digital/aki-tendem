# Data coverage and the output basis of the independent Qwen4 drafter

The 1.5 MiB feature drafter shares the MXFP4 target's embedding and output head. It predicts the next token from the verified anchor and the target state available before processing that anchor. The original student accepted 260 of 1,290 live proposals on the two serving panels. We tested two changes that preserve the runtime, features, BF16 checkpoint dimensions and parameter count. One adds 48 training requests. The other lets the token objective update the output projection as well as the encoder. The Qwen MTP and DFlash2 checkpoints are absent from the serving target directory.

## Training comparison

The baseline used 1,479 transitions from 48 requests. The expanded corpus added 1,488 transitions from 16 coding, 16 math and 16 chat requests. All labels came from greedy decoding on the same quantized target. The capture binary matched the original experiment. Reapplying the target head to the new captured hidden states reproduced every reference decision.

For each corpus we fitted one rank-128 initial model by ridge regression and PCA, then trained both variants from that initial state. Both received 144 AdamW updates with the same learning rate, batch order and mined negatives within each corpus. The legacy frozen-decoder run reproduced the published checkpoint SHA-256 exactly. Different corpus sizes give different initial models, negative sets and passes through the data. The controls below test two of those effects separately.

We selected the model with the fewest replayed verifier rounds on the original 12 validation requests, using full-vocabulary next-token accuracy to break ties. We locked the expanded, frozen-decoder student before scoring the other panels. The 12 confirmation prompts had previously been used by a separate selector experiment. They are new to the feature drafter study. All six request sets have distinct tokenized prompts. This checks exact prompt overlap. It does not establish topic or template independence.

| Training and decoder | Validation, 12 | Confirmation, 12 | Evolution, 16 | Holdout, 36 |
| --- | ---: | ---: | ---: | ---: |
| 48, frozen | 292 | 302 | 416 | 910 |
| 48, trainable | 292 | 305 | 423 | 916 |
| 96, frozen | **282** | 297 | 415 | 879 |
| 96, trainable | 287 | 294 | 420 | 876 |

Each cell counts verifier rounds over the entire panel. Fewer is better. Freeing the output basis at this learning rate did not consistently improve on freezing it. The selected model's next-token matches changed from 120 to 138 of 372 on validation, 103 to 113 of 372 on confirmation, 107 to 112 of 491 on Evolution, and 272 to 316 of 1,095 on the holdout. Full-prefix accuracy includes positions that the live verifier can skip after accepting a proposal.

## What changed when data increased

Before token training, refitting the regression model on 96 requests reduced validation rounds from 296 to 292. To isolate the training corpus, we also held the 48-request regression initialization fixed and changed only the corpus used by token training, including its negative examples. Over the same three paired minibatch shuffles, the frozen-decoder model went from 292, 291 and 292 rounds to 286, 284 and 284. The validation gain persisted with the same starting weights and fixed update budget. These are shuffle seeds on one set of prompts.

Giving the expanded frozen model six complete passes (282 updates) increased validation matches from 138 to 143 while leaving rounds at 282. The additional five correct decisions did not save a round. The fresh confirmation panel was reserved for the four main variants. These controls used validation alone.

## Which tokens benefited

Across the 64 confirmation, Evolution and holdout requests, the reference next token had appeared among the original training labels at 1,138 positions. The parent predicted 481 correctly and the expanded student predicted 520. At 120 positions the reference token had appeared only in the extra training labels. Matches rose from 0 to 17. At 700 positions the reference token was absent from both sets of training labels. Matches rose from 1 to 4. These are occurrences on fixed target prefixes. Tokens absent as training labels might still have appeared in prompts, as negatives or during target pretraining.

This is a concrete weakness of both students and a reason to test whether richer teacher supervision transfers to target choices that appear rarely as positive labels. It does not isolate the effects of token frequency, context difficulty and representation capacity.

## Live serving on M2 Ultra

We ran direct, parent, selected, selected, parent and direct in six fresh processes. Each had one four-token warmup followed by all 64 requests, with a 32-token cap, greedy natural stopping and concurrency one. Request order reversed for the last three launches. Every arm reproduced the same 2,019 output IDs in each pass. The actual rounds, proposals and acceptances matched the offline replay on every request in both student arms.

| Tokens/s including prefill | Confirmation, 12 | Evolution, 16 | Holdout, 36 |
| --- | ---: | ---: | ---: |
| Direct | 39.52 | 39.97 | 39.28 |
| Original student | 36.81 | 37.15 | 36.68 |
| Selected student | 37.04 | 37.17 | 36.78 |
| Selected vs original, paired 95% interval | +0.62% (+0.26% to +1.00%) | +0.05% (−0.24% to +0.37%) | +0.26% (+0.01% to +0.49%) |
| Selected vs direct | −6.27% | −7.01% | −6.36% |

On the 52 historical serving requests the new student accepted 292/1,256 proposals (23.25%) against 260/1,290 (20.16%). The independent 12-request confirmation added 75/287 versus 70/293. The singleton schedule performs a target forward for each accepted extra token, so reducing verification rounds saves little time on this route. Prompt-stratified intervals condition on the two measured launches and one host. Task quality, concurrent traffic, M5, CUDA, public DFlash2 and two-token verification were outside this comparison. [Results, per-request measurements and checkpoint hashes](feature-basis-results.json)

The expanded frozen checkpoint is available with the MLX loader instructions. [Model card and download](feature-model-card.md) · [Full-vocabulary follow-up](feature-distill.md)

## Reproduce

Use the target, capture binary and serving binary from the [independent feature student study](native-mtp.md#reproduce-the-feature-conditioned-student). ROWS points to the original four direct-feature captures. The workflow verifies the two extra splits, target readout, capture provenance and per-request counters. Each output path must be new.

```sh
python "$BENCH/feature_basis.py" capture --engine "$CAPTURE_BIN" --target "$TARGET" --output "$WORK/extra"
python "$BENCH/feature_basis.py" fit --target "$TARGET" --rows "$ROWS" --extra "$WORK/extra" --output "$WORK/models"
python "$BENCH/feature_basis.py" controls --target "$TARGET" --rows "$ROWS" --extra "$WORK/extra" --output "$WORK/controls.json"
python "$BENCH/feature_basis_live.py" --engine "$SERVING_BIN" --target "$TARGET" --rows "$ROWS" --extra "$WORK/extra" --models "$WORK/models" --output "$WORK/live"
python "$BENCH/feature_basis.py" coverage --target "$TARGET" --rows "$ROWS" --extra "$WORK/extra" --models "$WORK/models" --output "$WORK/coverage.json"
```
