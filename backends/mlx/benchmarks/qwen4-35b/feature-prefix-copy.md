# Copy proposals for the independent Qwen4 feature drafter

The released 1.5 MiB feature student predicts the next target token using the last target mixer state and the verified anchor embedding. It rarely predicted tokens that had never appeared as positive training labels. This experiment gives it a second source for a proposal: the prompt and the tokens already committed by the target. The feature and copy models use no DFlash2 checkpoint or Qwen MTP sidecar. The separate 560 MB Qwen MTP is a serving comparator. [Feature checkpoint](feature-model-card.md) · [Prior coverage results](feature-streams.md)

## How the candidate is selected

At each anchor, find the longest suffix of one to four tokens with a previous occurrence in this request. The earlier occurrence must have a successor already in the history. Use the most recent successor. The suffix width and whether every matched successor agrees identify one of eight cases. A learned eight-bit table says which cases can supply a copy. When the table declines, the feature route uses its learned readout. The target-only variant takes one target step on a decline. Both verify every proposed token with the same conditional two-row target and append only committed tokens. The current research implementation scans history and limits total request length to 2,048 tokens.

We searched all 256 tables, including copying in zero cases. The feature objective minimizes verification rounds on the 96 training requests, with fewer copies preferred on a tie. Fitting the table to predictions from a student trained on those same requests chose zero. We trained two rank-128 students for 144 updates each on separate groups of 48 requests. Each supplied predictions only for the other group. Using those out-of-fold predictions to select the table gave 234. It enables unanimous one-, two-, three- and four-token matches plus conflicting four-token matches. All serving tests use the original frozen 96-request student and this locked table. The 2,390 versus 2,303 rounds on the out-of-fold predictions are training results for the table itself.

The target-only variant was also evaluated with its own table. Its training objective estimates elapsed time from the numbers of singleton, accepted-pair and rejected-pair steps, using earlier M2 Ultra measurements of 17.26, 30.39 and 25.50 ms. This selected zero copy cases. We ran that policy as the singleton control and transferred table 234 as a separate experiment. Actual throughput below includes all prompt processing, generation and matching. The measured times can differ from those historical cost estimates.

## Held-out proposals and serving

All experiments used greedy decoding, one request at a time, on one M2 Ultra. Each fresh process handled a warmup before the timed requests. We reversed both process order and shuffled request order in the second half of each crossover. Some CPU-side compilation and CLI review overlapped the first measurements.

| Panel | Parent feature student | Copy-assisted feature | Direct | 560 MB native MTP | Copy-assisted change vs parent (paired 95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 validation requests | 33.85 | 35.87 | 39.82 | 40.67 | +5.95% [+3.14%, +8.88%] |
| 12 graded short workflows | 19.59 | 20.97 | 23.91 | 24.56 | +7.05% [+3.04%, +11.26%] |
| 9 six-record retrieval requests | 25.94 | 31.73 | 32.49 | 34.08 | +22.29% [+18.55%, +26.80%] |

The figures are output tokens per second. All four routes returned exactly the archived 964 direct tokens per pass. The feature model used 394 verification rounds for the six-record answers, accepted 38 proposals and emitted 432 tokens. With copy proposals, it used 279 rounds and accepted 153 proposals. On the short workflows it went from 138 to 130 rounds. Each request in the 12-prompt validation set matched its offline round, proposal, acceptance and copy counts in both passes. These measurements establish an improvement over the feature parent on these tasks. The full native MTP still led all three panels.

## Target-only copy with singleton fallback

We ran a separate crossover on the same short workflows and six-record requests. On a declined match this route goes directly to the target and avoids the feature model’s vocabulary projection. The zero-table route uses the same research loop and measures its singleton overhead. Production direct decoding has a separate implementation.

| Panel | Direct | Target-only, no proposals | Target-only, table 234 | Native MTP | Table 234 vs direct (paired 95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 short workflows | 24.06 | 23.68 | 23.34 | 24.52 | −2.99% [−3.92%, −1.89%] |
| 9 six-record retrieval requests | 32.51 | 31.81 | 33.38 | 34.00 | +2.67% [+1.65%, +4.00%] |

The target accepted 138 of 190 copy proposals on retrieval and 15 of 44 on short workflows. Per-request verification rounds, attempts and acceptances matched a replay of the committed direct IDs on all 21 requests in both passes. Removing learned fallback can therefore pay on highly repetitive output, while a missed copy still costs target verification. The 560 MB native checkpoint was faster on both panels.

## Editing existing records and deriving new values

We locked table 234 before constructing this set. Twelve new coding, tool and Chinese workflows each had a 96-token output budget and stopped naturally. Six ask for a specific edit to an existing JSON record and six require deriving an answer. Each group has two requests per domain. Both public DFlash2 and compatible Tendem use the same pinned backbones, readouts and context executable as the previous five-route study. This crossover has twelve launches and one request in flight.

| Route | All 12, tokens/s | 6 edits | 6 derived answers |
| --- | ---: | ---: | ---: |
| Direct | 31.73 | 35.23 | 26.46 |
| Public DFlash2 | 30.11 | 33.48 | 25.06 |
| Compatible Tendem | 30.43 | 33.71 | 25.46 |
| Copy-assisted feature | 31.24 | 37.37 | 23.52 |
| Target-only copy | 32.98 | 38.24 | 25.86 |
| Native MTP, 560 MB | 33.47 | 37.70 | 27.33 |

All six routes emitted the same 309 tokens per pass. Strict JSON grading accepted all six edits and three of six derived answers. The quantized target miscomputed the CI critical-path duration, omitted the last range element and miscomputed the Chinese shift total. Greedy verification preserved all three errors.

On edits, target-only copy measured +8.54% [paired 95% interval +8.25% to +8.80%] against direct and +1.42% [paired 95% interval +0.95% to +1.87%] against native MTP. The copy verifier accepted 91 of 102 attempts. On derived answers it accepted 10 of 32 attempts, and target-only copy measured -2.28% [paired 95% interval -4.11% to -0.52%] against direct. The two task groups also differ in answer length. These six requests per group and the single host do not establish a general routing threshold. The native checkpoint remains opt-in. [Recorded results](feature-prefix-copy-results.json) · [Raw launches, policy and state audit](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.19)

With the MTP sidecar removed, the target-only and copy-assisted routes matched direct on all 16 EOS and cap boundary requests. A separate verifier audit forced acceptance and rejection on 48 prefixes from the twelve new workflows. The accepted-state comparison covered 4,368 array pairs and rollback covered another 4,368. Full logits and resumed logits matched singleton references on the tested prefixes.

## Where did the useful copies come from?

After release we replayed the same committed streams, restricting candidate sources to the prompt alone or the previously generated answer alone. The eight-bit table stayed fixed. Both the matched occurrence and its successor must come from the allowed source. Each variant advances through its own accepted tokens. The full-history replay reproduced each measured verification count in both launches. These counterfactuals estimate acceptance and rounds. They do not measure elapsed time.

| Panel | Accepted / proposed, full history | Prompt only | Generated answer only |
| --- | ---: | ---: | ---: |
| 12 short workflows | 15 / 44 | 9 / 32 | 8 / 16 |
| 9 six-record answers | 138 / 190 | 82 / 118 | 74 / 155 |
| 6 JSON edits | 91 / 102 | 91 / 102 | 2 / 22 |
| 6 derived answers | 10 / 32 | 9 / 25 | 3 / 14 |

The six JSON edits retained all 91 accepted proposals when restricted to prompt text. On the six-record tasks, each single-source restriction lost at least 56 accepted proposals. These counts explain why restricting the source to the prompt is a plausible specialization for text editing and carries a measurable acceptance cost for this retrieval task. [Per-request results](prefix-copy-source-results.json)

To reproduce, extract the [v0.3.19 raw archive](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.19/qwen4-35b-prefix-copy-measurements.tar.gz) and run `python "$BENCH/prefix_copy_sources.py" --archive "$EXTRACTED" --output "$WORK/sources.json"`.

## Reproduce

Start with the [full-width context research checkout](compact-context-protocol.md#released-560-mb-affine4-mtp-on-the-same-requests). Use the [Qwen4 direct feature captures](feature-basis.md) and the [multilingual capture](feature-distill.md) for training. Set `ROWS`, `EXTRA` and `FRESH` to their respective capture directories. Set `PARENT` to the extracted [v0.3.2 feature checkpoint](feature-model-card.md), `FOUR` to the [v0.3.16 full-width affine4 checkpoint](original512-affine4-model-card.md) and `EVIDENCE` to the extracted [v0.3.18 prompt history archive](native-prompt-history.md#reproduction). Each output directory must be new.

```sh
git -C "$ENGINE" apply "$BENCH/feature-prefix-copy.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_expert_precision)
cp "$BINS/qwen4_expert_precision" "$WORK/feature-prefix"
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 python "$BENCH/feature_prefix_copy.py" \
  --rows "$ROWS" --extra "$EXTRA" --fresh "$FRESH" --target "$TARGET" --parent "$PARENT" --output "$WORK/fit.json"
python "$BENCH/feature_prefix_live.py" --engine "$WORK/feature-prefix" --target "$TARGET" \
  --parent "$PARENT" --four "$FOUR" --fit "$WORK/fit.json" --validation "$ROWS" --evidence "$EVIDENCE" --output "$WORK/feature-live"

git -C "$ENGINE" apply "$BENCH/target-prefix-copy.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_expert_precision)
cp "$BINS/qwen4_expert_precision" "$WORK/target-prefix"
python "$BENCH/target_prefix_copy.py" --engine "$WORK/target-prefix" --target "$TARGET" \
  --rows "$ROWS" --extra "$EXTRA" --feature-fit "$WORK/fit.json" --four "$FOUR" --evidence "$EVIDENCE" --output "$WORK/target-live"
python "$BENCH/feature_copy_workflows.py" --engine "$WORK/target-prefix" --compatible-engine "$COMPAT_CONTEXT_ENGINE" \
  --target "$TARGET" --four "$FOUR" --parent "$PARENT" --fit "$WORK/fit.json" --public "$PUBLIC" --tendem "$TENDEM" --output "$WORK/workflows"
```

Build the public and compatible comparator as described in the [text context benchmark](compact-pair.md#text-context-diagnostic). The research executables take a JSON batch on standard input. To run only the copy-assisted feature route, pass `TARGET feature-prefix PARENT 234`. For the target-only variant pass `TARGET target-copy 234`. Set `AX_FLASH_NEXT_MTP_VERIFIER=batched` for both. The feature route loads the feature checkpoint; the target-only mode requires only the target pack.

For state and boundary checks, use the same research checkout. Point `TRUNK` to a target directory containing only the target shards, metadata and tokenizer, with the MTP sidecar absent. The audit checks the 16 capped/EOS cases and both forced verifier branches on the new workflows.

```sh
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_pair_panel)
python "$BENCH/feature_prefix_audit.py" --engine "$WORK/target-prefix" --audit-engine "$BINS/qwen4_pair_panel" \
  --trunk "$TRUNK" --parent "$PARENT" --target-live "$WORK/target-live" --workflows "$WORK/workflows" --output "$WORK/audit"
```
