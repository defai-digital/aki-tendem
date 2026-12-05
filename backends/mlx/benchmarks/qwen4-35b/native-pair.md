# Two-token verification on Qwen4-35B

The MXFP4 target and the two independent drafter experiments use the same M2 Ultra as the [native MTP study](native-mtp.md). The reference verifier advances one token at a time. An accepted proposal still requires another target step. This experiment tests whether executing the two known input tokens together reduces actual request time while preserving the target's greedy output.

## Matching target work on identical prefixes

Twelve calibration prompts provided up to four width-two probes each, at offsets 0, 2, 4 and 6. The singleton target supplied both input tokens. For every prefix we compared both target logit rows and the next singleton logit row after resuming the trial's checkpoint on the same token. A zero maximum absolute difference means all compared logit values were equal. A matching greedy token alone provides weaker evidence. Timings below measure two sequential singleton forwards or the experimental pair from the same state, after warmup, in singleton–pair–pair–singleton order. They exclude prompt prefill, drafting, host token selection and rejection recovery.

| Two-token target path | Mean pair time | Matched singleton time | Matching row 0 / row 1 / resumed greedy tokens |
| --- | ---: | ---: | --- |
| Mixed projection policy | 39.02 ms | 34.77 ms | 47 / 48 / 48 of 48 |
| Mixed, submit every three layers | 34.83 ms | 34.62 ms | 47 / 48 / 48 of 48 |
| Row-exact projections throughout | 38.41 ms | 34.82 ms | 48 / 48 / 48 of 48 |
| Row-exact, submit every three layers | 33.76 ms | 34.57 ms | 48 / 48 / 48 of 48 |
| Two singleton graphs, interleaved in three-layer groups | 38.71 ms | 34.69 ms | 48 / 48 / 48 of 48 |
| Two singleton graphs, interleaved in twelve-layer groups | 28.57 ms | 34.51 ms | 48 / 48 / 48 of 48 |

The mixed policy uses shared main projections and row-exact verifier projections. Submitting work to Metal while the CPU builds later layers reduces elapsed time. The mixed arithmetic still changes some predictions. Both row-exact modes reproduced the full logits on these inputs. A dense two-row verification returns one final recurrent checkpoint. After disagreement, it must run the anchor again to get the correct one-token checkpoint.

The interleaved implementation keeps a checkpoint for each token. It processes a group of layers for the anchor, passes those layers' cache handles to the proposal graph and advances the proposal over the same layers. The two graphs keep separate GDN, attention and n-gram state. Upon rejection the verifier commits the saved anchor checkpoint. It has already spent target compute on the rejected proposal. With 40 target layers, both group sizes exercise a shorter final group. Both schedules also reproduced all 48 subsequent logit rows after deliberately evaluating a wrong proposal and resuming from the saved anchor.

## End-to-end serving

Each serving comparison used fresh processes in direct–singleton–pair–pair–singleton–direct order. Each process performed one four-token warmup before 52 timed requests. Prompt order reversed in the second half. The 16 Evolution and 36 holdout requests are disjoint by token identity from calibration. Each request stopped naturally or at 32 output tokens. Speed uses total emitted tokens divided by total elapsed request time, including prefill, drafting and target verification. Confidence intervals resample whole prompts within domains, pairing both launches of every arm. These intervals describe prompt variation within the two measured launches. Estimating variability across launches, hosts or training seeds requires further repetitions.

With Qwen's full MTP, the dense row-exact pair with eager submission reproduced all output IDs but ran 4.13% and 8.30% slower than singleton MTP on Evolution and the holdout. Interleaving 12 layers preserved the midpoint and changed the result.

| 12-layer interleave, Qwen MTP | 16 Evolution prompts | 36 holdout prompts |
| --- | ---: | ---: |
| Direct | 40.47 tokens/s | 39.77 tokens/s |
| Same MTP, singleton verifier | 37.67 tokens/s | 36.70 tokens/s |
| Same MTP, interleaved verifier | 41.19 tokens/s | 39.01 tokens/s |
| Interleaved vs singleton MTP (paired 95% interval) | +9.35% (+8.00% to +10.61%) | +6.28% (+5.35% to +7.20%) |
| Interleaved vs direct (paired 95% interval) | +1.79% (+0.40% to +3.09%) | −1.91% (−2.97% to −0.81%) |

All three arms reproduced the same 1,635 output IDs in each pass. Singleton and interleaved MTP accepted the same 230/250 proposals on Evolution and 494/580 on the holdout. Timing reflects the changed target schedule with the same checkpoint and accepted tokens.

The independent 1.5 MiB token-trained feature drafter accepted 75/404 proposals on Evolution and 185/886 on the holdout in each pass. Interleaving spent target work on both rows even when the proposal was rejected. It reproduced all 1,635 direct output IDs per pass but slowed down relative to this student's own singleton verifier.

| Same feature student and target | 16 Evolution prompts | 36 holdout prompts |
| --- | ---: | ---: |
| Direct | 40.25 tokens/s | 39.41 tokens/s |
| Singleton verifier | 37.41 tokens/s | 36.64 tokens/s |
| Interleaved verifier | 28.77 tokens/s | 28.74 tokens/s |
| Interleaved vs singleton (paired 95% interval) | −23.08% (−24.43% to −21.46%) | −21.58% (−22.69% to −20.33%) |
| Interleaved vs direct (paired 95% interval) | −28.51% (−29.86% to −26.90%) | −27.09% (−28.23% to −25.82%) |

On 48 calibration prefixes, the 12-layer schedule reproduced every value in 4,368 pairs of target cache arrays after acceptance. It reproduced another 4,368 pairs after forcing a rejection and retaining the anchor. All 96 comparisons matched the reference cache layout, token position, request owner and n-gram history. A separate run removed both the Qwen MTP sidecar and DFlash2 from the target directory. The feature student still reproduced the first 16 directly emitted tokens, and the target-only audit passed on four prefixes.

For a simple target-only cost estimate, let `s` be the time for one singleton forward, `t` the measured interleaved pair time and `p` the probability of accepting the proposal. Canonical verification costs approximately `s × (1 + p)` per attempted pair, while interleaving spends `t` on both rows. The measured 28.57 ms pair versus 34.51 ms for two singletons puts the crossover near 65.5% acceptance under equal singleton costs. This estimate excludes drafting, prefill and token selection. An end-to-end routing threshold requires independent calibration for each checkpoint, device and workload.

The state audit uses a separate executable build with additional state comparisons. The result file records distinct binary hashes for calibration, each serving comparison and the audit. The M2 Ultra development results cover short greedy requests at concurrency one. The paired study has no public DFlash2 or released Tendem arm and provides no new M5, CUDA or task-quality qualification. The routes remain opt-in. [Measurements and checkpoint identifiers](native-pair-results.json) · [Raw per-request traces](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.1/qwen4-35b-m2-ultra-verifier-traces.tar.gz)

## Reproduce

Start from the pinned MLX checkout with the [native and feature-student benchmark overlays](native-mtp.md#reproduce-the-feature-conditioned-student). The target, evaluation plans and optional token-trained student are the same as in that study. Set absolute paths in the commands below. The pair runner accepts the experimental batched target schedule explicitly. The Python commands clear ambient AX configuration and enable that schedule only for the pair process.

```sh
git -C "$ENGINE" apply "$BENCH/native-pair.patch"
cp "$BENCH/pair_probe.rs" "$ENGINE/crates/ax-engine-mlx/src/"
cp "$BENCH/qwen4_pair_panel.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_pair_panel --bin qwen4_native_panel)
for family in dense tiles; do
  case "$family" in tiles) set -- --tiles ;; *) set -- ;; esac
  python "$BENCH/native_pair.py" matched "$@" --target "$TARGET" --pair "$PAIR_BIN" --native "$NATIVE_BIN" --output "$WORK/$family"
  python "$BENCH/native_pair.py" serving --target "$TARGET" --pair "$PAIR_BIN" --native "$NATIVE_BIN" --matched "$WORK/$family" --output "$WORK/$family-live"
  python "$BENCH/native_pair.py" summarize "$WORK/$family-live"
done
python "$BENCH/native_pair.py" serving --target "$TARGET" --pair "$PAIR_BIN" --native "$NATIVE_BIN" --matched "$WORK/tiles" --feature-student "$STUDENT" --output "$WORK/feature-live"
jq '[.validation[] | .max_new_tokens=10]' "$BENCH/mlp-calibration.json" > "$WORK/audit-requests.json"
MODE=$(jq -r .selected "$WORK/tiles/matched.json")
AX_FLASH_NEXT_MTP_VERIFIER=batched "$PAIR_BIN" "$TARGET" audit "$MODE" < "$WORK/audit-requests.json" > "$WORK/state-audit.jsonl"
```
