# Full-vocabulary distillation and the independent feature drafter

The 96-request [feature student](feature-basis.md) learned from the correct token and a small set of training negatives. It matched 4 of 700 token decisions on the 64 confirmation, Evolution and holdout requests where the reference token had never appeared as a positive training label. We held the training requests, initial regression, BF16 decoder and serving code fixed and changed the encoder's objective. The [downloadable checkpoint](feature-model-card.md) is the existing sampled-training student.

## Training and prediction

Two new arms scored all 248,320 output rows at every update. The hard arm used the deployed target's greedy token. The soft arm used its full probability distribution at temperature one. We reconstructed that distribution by applying the deployed BF16 target head to the actual next target hidden state on the training trajectory. Its greedy prediction matched all 2,967 labels. Its mean maximum probability was 88.79% and its mean entropy was 0.317 nats. Only training uses the future target state. Inference reads the previous verified state and the verified anchor embedding.

With fixed decoder `D`, bias `c`, and target readout `W`, let `A = W Dᵀ` and `b = W c`. For a student coordinate `z`, the soft cross entropy at temperature one is `logsumexp(Az+b) − z·E[A] − E[b]`. The expectations cover the entire teacher distribution. This identity lets training store a 128-vector and a scalar per position. The hard control uses the single gold row of the same projection. Both use the same 144 minibatches, AdamW settings and coordinate penalty. The sampled checkpoint is an additional comparator. Comparing sampled to full hard also changes the negative set and the training-time matrix arithmetic.

The primary loss operates on an FP32 factorization. Serving reconstructs the hidden state and rounds it to BF16 before the target head. On 372 validation transitions, factorized and deployment-style top predictions matched on 366 for sampled, 367 for full hard and 369 for full soft. All entries below use the exported weights and the deployment-style head.

| Verifier rounds, fewer is better | Validation (12) | Confirmation (12) | Evolution (16) | Holdout (36) | Multilingual (12) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sampled hard | 282 | 297 | 415 | 879 | 355 |
| Full hard | 295 | 301 | 415 | 893 | 358 |
| Full soft | 294 | 300 | 414 | 896 | 358 |

The multilingual panel is a separate set of 12 existing project prompts with no exact tokenized prompt overlap with the six earlier splits. The soft and hard arms were specified before measuring any of the evaluation panels. Both matched 0/700 positions with previously unlabelled target tokens across the three historical serving panels, and 0/309 such positions on multilingual requests. The sampled comparator matched 4/700 and 1/309. The much lower multilingual results limit conclusions drawn from the earlier English-heavy panels.

## Temperature and rounding controls

On validation only, we repeated the full-vocabulary objectives with temperatures two and four. Both student and teacher logits use the same temperature and the cross entropy is scaled by its square. At temperature two the teacher's mean top probability fell to 57.70%, and hard/soft needed 297/294 rounds. At temperature four the mean was 0.53%, and hard/soft needed 310/292 rounds. The sampled reference used 282 rounds. Softening the distribution changed the training signal substantially without beating that reference.

We also trained both temperature-one variants through the actual BF16 hidden cast and vocabulary matmul. These reproduced the factorized-training validation totals, with 111/115 correct and 295/294 rounds for hard/soft. Agreement of these aggregate results is a check on the arithmetic explanation for this experiment. A separate dense miniature regression test compares gradients and objective values against direct full-distribution cross entropy.

## Can the fixed output projection express the missing tokens?

We held the exported decoder, bias and vocabulary head fixed and asked whether **any** bounded coordinate found by our search could emit each reference token. The search starts at zero, uses the true token ID and performs at most 24 projected updates. Coordinates have norm at most 37.285, the training-set 95th percentile for the original encoder. Each success was checked after saving and reloading the coordinate, reconstructing the hidden vector, casting to BF16 and taking the full-head argmax. The search produced verified coordinates for 1,020 of 1,196 distinct reference token IDs across validation and the four serving panels. Failure to find one leaves reachability unresolved.

| Decisions whose gold ID never appeared as a positive training label | Historical 64 requests | Multilingual 12 requests |
| --- | ---: | ---: |
| Positions | 700 | 309 |
| Sampled student correct from available inputs | 4 | 1 |
| Full soft student correct from available inputs | 0 | 0 |
| Actual future normalized hidden projected to its closest point in the affine decoder subspace | 27 | 1 |
| Positions with a verified gold-informed coordinate | 612 | 176 |

The 612 witnesses rule out absolute readout impossibility for those positions. They supply the correct ID to the search and establish no achievable acceptance rate for an encoder that only sees the prompt history. The gap between 27 nearest-hidden matches and 612 constructively reachable positions also shows that preserving Euclidean similarity to the teacher's hidden is a poor proxy for preserving these token decisions. The next question is whether richer available target features or a token-directed latent objective can predict useful coordinates from the verified prefix. The multilingual panel has a larger unresolved readout gap.

## Serving comparison on M2 Ultra

The four arms ran in eight fresh processes, ordered direct, sampled, full hard, full soft, then in reverse. Each process used a four-token warmup followed by the 76 timed, single-request prompts. Request order reversed in the second half. Every arm reproduced all 2,403 direct output IDs per pass. For every speculative request in both passes, the measured rounds, proposal and acceptance counts matched offline replay.

| Tokens/s including prefill | Confirmation | Evolution | Holdout | Multilingual |
| --- | ---: | ---: | ---: | ---: |
| Direct | 39.69 | 39.98 | 39.46 | 43.60 |
| Sampled hard | 37.16 | 37.26 | 36.63 | 39.68 |
| Full hard | 37.01 | 37.32 | 36.73 | 40.00 |
| Full soft | 36.93 | 37.29 | 36.77 | 39.97 |
| Full soft vs full hard | −0.19% | −0.09% | +0.12% | −0.08% |

All four paired 95% prompt intervals for soft versus hard include zero. Intervals condition on the host and the two launches per arm. Direct decode led on every panel. This experiment covers short greedy requests on a single M2 Ultra. Training used one shuffle seed. No M5, CUDA, non-greedy, concurrency or task-quality qualification was performed. [Measurements and checkpoint identifiers](feature-distill-results.json) · [Per-request traces and latent witnesses](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.2/qwen4-35b-feature-distillation-evidence.tar.gz)

## Reproduce

Use the environment, original direct captures and trained 96-request model from the [coverage experiment](feature-basis.md#reproduce). The capture runner is the direct-feature binary. The serving runner is the feature-enabled native panel. All commands below use the target directory with the external drafter sidecars removed.

```sh
python "$BENCH/feature_distill.py" capture --engine "$CAPTURE_BIN" --target "$TARGET" --output "$WORK/fresh"
python "$BENCH/feature_distill.py" fit --rows "$ROWS" --extra "$EXTRA" --fresh "$WORK/fresh" --target "$TARGET" --previous "$PREVIOUS_MODELS" --output "$WORK/models"
python "$BENCH/feature_basis_live.py" --engine "$SERVING_BIN" --rows "$ROWS" --extra "$EXTRA" --fresh "$WORK/fresh" --target "$TARGET" --models "$WORK/models" --output "$WORK/live"
python "$BENCH/feature_distill.py" controls --rows "$ROWS" --extra "$EXTRA" --fresh "$WORK/fresh" --target "$TARGET" --previous "$PREVIOUS_MODELS" --output "$WORK/controls.json"
python "$BENCH/feature_witness.py" --rows "$ROWS" --extra "$EXTRA" --fresh "$WORK/fresh" --target "$TARGET" --models "$WORK/models" --output "$WORK/witness"
```
