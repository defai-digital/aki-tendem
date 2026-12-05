# Half-width Qwen4 MTP with recoverable verification

AX fitted 256 of the original 512 intermediate channels per routed expert in Qwen4's native MTP. Both the full and compact sidecars use the same Qwen attention, router, embeddings and target. The compact MTP runs independently of DFlash2. The comparison uses the AX Engine benchmark on one M2 Ultra, greedy decoding, one request at a time and natural stopping.

## M2 Ultra results

On validation, the BF16, affine8 and affine4 draft heads delivered 38.25, 38.93, 39.20 tokens/s, respectively. Affine4 advanced to serving under the predeclared total-time rule. All three retained the complete output vocabulary.

| Serving panel | Direct | Public DFlash2 | Released AX affine8 | Compact MTP BF16 | Selected compact MTP | Selected vs direct, paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Confirmation (12) | 39.88 | 35.02 | 36.27 | 38.57 | 39.52 | -0.90% [-2.29, +0.37] |
| Evolution (16) | 40.36 | 36.68 | 37.49 | 40.09 | 40.61 | +0.63% [-1.84, +2.89] |
| Holdout (36) | 39.52 | 35.03 | 36.13 | 37.61 | 38.42 | -2.79% [-3.92, -1.51] |
| Multilingual (12) | 43.63 | 34.66 | 36.91 | 38.96 | 39.26 | -10.00% [-13.71, -6.06] |
| Extended output (12) | 47.20 | 43.07 | 44.03 | 47.95 | 48.94 | +3.68% [+2.69, +4.68] |
| All requests (88) | 41.91 | 37.00 | 38.21 | 40.52 | 41.27 | -1.52% [-2.34, -0.67] |

Cells give emitted tokens/s including prefill. The selected route emitted 3,225 direct-reference tokens in each pass. It accepted 1,398/1,710 proposals, compared with 1,397/1,709 for the BF16 compact head. Against released AX affine8 the selected route measured +8.01% [+7.29, +8.74]. On the two answer-scored panels, direct passed 1/16 and 5/12. The selected route passed 1/16 and 5/12.

| Matched verifier study | Full singleton | Full pair | Compact singleton | Compact pair | Compact pair vs compact singleton |
| --- | ---: | ---: | ---: | ---: | ---: |
| Confirmation | 36.48 | 39.11 | 36.80 | 38.46 | +4.51% [+3.19, +5.78] |
| Evolution | 37.04 | 40.04 | 37.23 | 40.13 | +7.79% [+5.31, +9.93] |
| Holdout | 36.24 | 37.61 | 36.36 | 37.72 | +3.74% [+2.52, +5.05] |
| Multilingual | 40.07 | 39.86 | 39.72 | 37.93 | -4.52% [-7.61, -0.92] |
| Extended output | 43.04 | 47.65 | 43.12 | 46.63 | +8.16% [+6.90, +9.41] |
| All requests | 38.38 | 40.64 | 38.48 | 40.18 | +4.40% [+3.60, +5.25] |

The compact model with BF16 readout accepted 136/227 multilingual proposals and 392/427 on the extended panel. Each attempted pair spends target work on both rows. When the second row is frequently rejected, fewer of those target evaluations contribute an emitted token.

| Process measurement, median of two launches per arm | Peak footprint, GiB | Open and exit, seconds |
| --- | ---: | ---: |
| Full MTP BF16 | 22.740 | 3.47 |
| Compact MTP BF16 | 21.490 | 5.92 |
| Compact MTP BF16, precision study | 21.490 | 5.93 |
| Selected compact MTP Affine4 | 21.756 | 5.97 |

Peak footprint covers a fresh Darwin process opening the model and generating two requests. Open-and-exit time comes from separate fresh processes on an empty panel. Model files were already in the OS cache. All timing measurements are from one development host. Several baseline lanes overlapped with CPU-side build or QA work. The precision comparison ran after those builds. Intervals condition on the two timed launches. [Timing, quality, phase counters and artifact digests](compact-pair-results.json)

## Task results on the 36-prompt holdout

The 32-token direct outputs passed 0/12 isolated HumanEval tests, 1/12 GSM8K final-answer checks and 1/2 descriptive English chat checks. All five serving routes returned exactly the same answers in both launches. Each distinct token stream was scored once. The two chat checks cover sentence count and reservation details. They were added after examining the prompt set. The short outputs limit the absolute task scores. Long-context, production agent tasks, concurrency, M5 and CUDA need separate evaluation.

[Calibration activations and capture metadata](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.3/qwen4-35b-compact-mtp-calibration.tar.gz) · [Per-request raw evidence](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.3/qwen4-35b-m2-compact-readout-evidence.tar.gz)

## Output length on the same 36 requests

Each holdout request ran at both limits using the v0.3.3 binary and the same input tokens. Limit order alternated between prompts. The second pass reversed both prompt and route order. Every route reproduced all 1,129 short and 4,050 long reference tokens per pass. The first 32 tokens of each long stream, or its complete output on earlier EOS, also matched the released short reference.

| Output limit | Hit limit | Direct tok/s | Compact affine4 tok/s | Relative to direct, paired 95% interval | Accepted / proposed | HumanEval | GSM8K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 34/36 | 39.58 | 38.50 | −2.73% [−3.81, −1.50] | 478/597 | 0/12 | 1/12 |
| 128 | 26/36 | 50.06 | 49.58 | −0.96% [−2.17, +0.40] | 1,815/2,191 | 1/12 | 2/12 |

The relative throughput difference improved by 1.77 percentage points [0.59, 3.00]. The interval resamples the same prompt at both limits, keeping its routes and repetitions together within each domain. The direct advantage at 32 tokens narrowed. At 128 tokens the interval includes parity. The separate 12-request extended panel measured a win, so request mix also matters. The descriptive chat checks passed 1/2 and 2/2, respectively. Twenty-six requests still exhausted the larger limit. [Scores, counters and hashes](compact-cap-results.json)

Run both limits against the reproduced compact readout reference using the same executable that produced it.

```sh
python "$BENCH/compact_caps.py" --engine "$BIN" --target "$TARGET" --bundle "$BUNDLE" \
  --reference "$WORK/readout/serving" --output "$WORK/cap-control" \
  --humaneval "$HUMANEVAL" --gsm8k "$GSM8K" --image "$IMAGE_ID"
```

## What the comparisons measure

The first verifier comparison uses one executable for direct decoding, public DFlash2, and both MTP models with singleton or recoverable two-token verification. The recoverable verifier interleaves 12 target layers at a time. A rejected proposal retains the target state after the anchor. Comparing each model against its own singleton verifier measures the effect of that schedule. Comparing compact with full MTP on the same schedule measures the effect of the fitted sidecar. Public DFlash2 uses its own block and verification path. The separate precision study uses a second build that also accepts the released AX readout and the draft-only quantization modes. Speed comparisons within each study use its own direct and BF16 controls. Both binary digests are recorded.

The 88 distinct prompts contain 33–317 input tokens and exclude the requests used to fit the compact MTP or validate its readout precision. Four panels cap output at 32 tokens. A fifth allows 128 output tokens on 12 different requests. A longer output cap and longer input context are separate workload dimensions. Each lane uses two fresh processes, a four-token warmup and reversed launch and prompt order on the second pass. Throughput divides total emitted tokens by total generation time, including prefill. Generation timings exclude model loading and warmup. Confidence intervals resample matched prompts within each panel's domains, keeping their two launches together. They describe prompt variation on this host. Tail latency uses individual warmed requests.

The runner compares each native output against both direct runs and checks every native request's round, proposal and acceptance counts across verifier schedules. On the original 76 prompts it also checks an independent direct token-stream digest, and on the 52 historical Evolution and holdout requests it checks the round counts against the earlier compact study. The existing terminal-answer and exact-JSON scorers grade the 16 Evolution and 12 extended requests. These prompts include short coding, math, extraction and tool-call tasks. [Scoring implementation](evolution_study.py) · [Compact expert fit](native-mtp.md) · [Verifier state audit](native-pair.md)

## Full-vocabulary draft-only quantization

The target's BF16 output matrix contains 248,320 rows of width 2,048. In the baseline, the compact drafter shares that projection. The experimental readout packs a separate copy once at load using affine groups of 64 input channels and four or eight bits per weight. It retains the full vocabulary. Only the draft graph gets the packed matrix. The target still verifies every proposal with its original head. Quantization therefore trades additional resident memory for fewer bytes read per proposal. The study measures whole-process peak footprint on macOS, including load, and independently measures the change in request time and proposal acceptance.

Twelve calibration-validation requests select among BF16, affine8 and affine4 using total emitted tokens divided by total request time. BF16 can win. The selected precision proceeds to all five serving panels against direct decoding, public DFlash2, the released Tendem affine8 width-16 readout and BF16 compact MTP in the same executable. Per-request output equality, proposal counts, memory and comparison intervals are retained separately. The memory probe separately times a fresh process opening the model and exiting with an empty request list. The OS file cache is warm. A deployment decision also needs independent hardware, longer contexts and concurrent workloads. [Qualification criteria](evolution-protocol.md)

## Reproduce

Start from the pinned target, public drafter, and AX Engine with the native MTP and feature-student benchmark overlays used by the [two-token study](native-pair.md#reproduce). Apply the current native pair patch once and copy its support module. The compact fitting recipe uses PyTorch, NumPy and safetensors. The results analyzer also needs tokenizers. HumanEval scoring uses the pinned Python container from the existing projection quality study. Set `HUMANEVAL` and `GSM8K` to the two pinned test parquet files. Use absolute paths for the variables below.

```sh
git -C "$ENGINE" apply "$BENCH/native-pair.patch"
cp "$BENCH/pair_probe.rs" "$ENGINE/crates/ax-engine-mlx/src/"
for overlay in selector-trace feature-trace projection-trace qwen4-tendem mlp-width ranked-head ranked-head-affine8; do
  git -C "$ENGINE" apply --exclude='*/src/bin/*' "$BENCH/$overlay.patch"
done
cp "$BENCH/qwen4_compact_pair.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_compact_pair)
python "$BENCH/compact_mtp.py" fit --target "$TARGET" --capture "$CAPTURE" --output "$WORK/students"
BUNDLE="$WORK/students/fitted"
python "$BENCH/compact_pair.py" run --engine "$BIN" --target "$TARGET" --bundle "$BUNDLE" --public "$PUBLIC" --output "$WORK/live"
python "$BENCH/compact_pair.py" summarize "$WORK/live" --tokenizer "$TARGET/tokenizer.json"
python "$BENCH/compact_pair.py" footprint "$WORK/live" --engine "$BIN" --target "$TARGET" --bundle "$BUNDLE"
python "$BENCH/compact_readout.py" --engine "$BIN" --target "$TARGET" --bundle "$BUNDLE" --reference "$WORK/live" --output "$WORK/readout" --public "$PUBLIC" --tendem "$TENDEM"
python "$BENCH/compact_quality.py" --directory "$WORK/readout/serving" --target "$TARGET" --humaneval "$HUMANEVAL" --gsm8k "$GSM8K" --image "$IMAGE_ID"
```

`TENDEM` is the reconstructed [released affine8 width-16 checkpoint](README.md#reproduce-the-ranked-readout). Set `BIN` to the newly built executable and `CAPTURE` to the directory containing the four native capture files. The [native MTP capture instructions](native-mtp.md#reproduce-the-compact-student) also generate these files locally. A fresh fit from the release calibration archive reproduced the measured sidecar byte-for-byte. Its SHA-256 is `8f07e0c4e9fcc5b0997ec643e8856a640e6f27c5685b179d6b8286f3f74a9bf2`. The original teacher sidecar and target are required to reconstruct it.


For a single opt-in greedy request, the benchmark accepts the target's token IDs. Choose the compact route recorded in the validation summary. Set the pair verifier mode before starting this process.

```sh
ROUTE=$(jq -r .selected "$WORK/readout/validation/summary.json")
jq '[.cases[0].request | .max_new_tokens=32]' "$BENCH/evolution-panel.json" |
  AX_FLASH_NEXT_MTP_VERIFIER=batched "$BIN" "$TARGET" "$ROUTE" "$BUNDLE"
```

## Conditional final verification tile

On Qwen4's 40-layer target, the 12-layer tile schedule reaches the decision with four proposal layers and the proposal vocabulary projection still available to defer. The experimental verifier retains the fully evaluated anchor state and its authoritative target prediction. On acceptance it finishes the proposal and reads the bonus token. On rejection it discards the staged proposal state. The accepted path introduces a synchronization point before the final tile. Whole-request timing measures the tradeoff.

The audit invokes the serving decision with a known correct proposal and a deliberately wrong proposal on the same committed prefix. It checks committed IDs, the next token, full-vocabulary logits, cache contents, layout, history and resumed decoding. The timed comparison uses the same program for direct, eager affine4 and conditional affine4. Each speculative request must reproduce the released round, proposal and acceptance counts. The phase counters attribute verification time separately to accepted and rejected attempts; final singleton rounds contribute only to the overall verifier time.


| Request set | Direct tok/s | Eager tok/s | Conditional tok/s | Conditional vs eager (95%) | Conditional vs direct (95%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| confirmation (12) | 39.88 | 39.93 | 39.94 | +0.02% [-0.68, +0.75] | +0.15% [-0.68, +0.99] |
| evolution-panel (16) | 40.47 | 40.89 | 41.45 | +1.38% [+0.68, +2.13] | +2.42% [+0.67, +4.04] |
| ranked-head-holdout (36) | 39.68 | 38.88 | 39.48 | +1.55% [+0.90, +2.23] | -0.51% [-1.34, +0.39] |
| multilingual (12) | 43.75 | 39.91 | 41.64 | +4.34% [+3.33, +5.35] | -4.81% [-7.74, -1.75] |
| extended (12) | 47.31 | 49.14 | 49.80 | +1.34% [+0.76, +1.97] | +5.24% [+4.57, +5.89] |
| All (88) | 42.03 | 41.68 | 42.35 | +1.62% [+1.27, +1.98] | +0.77% [+0.18, +1.39] |

Across both passes, verification time per rejected proposal averaged 29.67 ms eager and 25.16 ms conditional. Accepted proposals averaged 30.10 and 30.20 ms. Each pass produced 3,225 matching direct tokens, with 1,398 accepted proposals out of 1,710 attempts in both speculative arms. The 48 forced acceptances and 48 forced rejections matched the singleton state in 4,368 array pairs per branch. All four sets of 48 full-vocabulary comparisons were identical. A clean build reproduced the reference on 5 requests spanning all five panels. The workload was greedy with one request at a time on one M2 Ultra. Some launches overlapped CPU-side builds or review tools. The intervals resample prompts and retain both launch measurements. M5 and CUDA qualification remain open. [Measurements and digests](conditional-pair-results.json) · [Raw per-request evidence](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.4/qwen4-35b-m2-conditional-verifier-evidence.tar.gz)

Starting from the compact readout build above, keep the original executable for the output-limit experiment. Apply the extra overlay to the checkout with both pair probe sources installed. Set `AX_BIN` to the Cargo release binary directory and `CANONICAL` to the existing singleton reference executable.

```sh
cp "$BENCH/qwen4_pair_panel.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/"
git -C "$ENGINE" apply "$BENCH/conditional-pair.patch"
cp "$BENCH/qwen4_compact_pair.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/qwen4_conditional_pair.rs"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_conditional_pair --bin qwen4_pair_panel)
python "$BENCH/compact_conditional.py" --engine "$AX_BIN/qwen4_conditional_pair" \
  --audit "$AX_BIN/qwen4_pair_panel" --canonical "$CANONICAL" --target "$TARGET" \
  --bundle "$BUNDLE" --reference "$WORK/readout/serving" --output "$WORK/conditional"
```


## Replication on the projection panel

The Qwen-derived native drafter delivered **49.67 tokens/s** against 48.84 direct, 43.22 public DFlash2 and 44.74 released AX affine8 on a separate 36-prompt M2 Ultra panel. All four emitted the same 3,890 tokens in both passes. Inputs were 33–285 tokens with a 128-token output limit. These historical HumanEval, GSM8K and English chat prompts are disjoint from compact-MTP fitting, precision selection and the previous 88 requests. The experiment used fresh processes for direct, public, released AX and compact, then reversed the process and prompt order. All 3,890 direct tokens also reproduced the archived output from the earlier projection study. Timings include prefill and exclude model loading. Some CPU builds, packaging and QA overlapped the runs. Direct rose from 47.84 to 49.88 tokens/s across launches, while compact rose from 49.38 to 49.97. The compact advantage over direct was 3.23% on the first pass and 0.18% on the second. The larger advantage over both speculative controls held on each pass.

| Comparator | Tokens/s | Native compact change, paired 95% interval |
| --- | ---: | ---: |
| Direct | 48.84 | +1.72% [+0.53, +2.87] |
| Public DFlash2 | 43.22 | +14.92% [+13.92, +15.88] |
| Released AX affine8 | 44.74 | +11.03% [+10.10, +11.92] |

All routes passed 2/12 executable HumanEval tests and 4/12 GSM8K numeric checks. English chat outputs were compared token by token. The narrow context, single device and single-request workload limit deployment conclusions. The intervals resample prompts within domains and retain both launches. The new CLI also reproduced direct tokens using a target directory without the original MTP sidecar and the independently unpacked checkpoint. Tests exercised fallback to public and direct, invalid weights, conflicting configuration, a direct image request and invalid input. [Timings, scores and CLI checks](compact-deployment-results.json) · [Per-request evidence](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.5) · [Checkpoint and runnable example](compact-model-card.md)

To reproduce the panel, prepare it with `projection_panel.py prepare` using the pinned HumanEval and GSM8K test files, or use `projection/plan.json` from the evidence archive. Use the compact conditional benchmark executable, the fitted bundle and the same comparators as the verifier study.

```sh
python "$BENCH/compact_replication.py" --engine "$AX_BIN/qwen4_conditional_pair" \
  --target "$TARGET" --bundle "$BUNDLE" --public "$PUBLIC" --tendem "$TENDEM" \
  --panel "$PLAN" --output "$WORK/replication" --humaneval "$HUMANEVAL" \
  --gsm8k "$GSM8K" --image "$IMAGE_ID"
```

## Proposal depth before verification

The [preregistered depth comparison](conditional-depth-protocol.md) held the drafter, target and 12-layer anchor tile fixed and varied how many proposal layers were staged before the acceptance decision.

The released 36-layer schedule ranked first among the four speculative arms in both validation passes. Each arm emitted the same 384 direct tokens per pass. Across both passes, 320 of 408 proposals were accepted. Deferring more work saved time on the 88 rejections and cost time on the more frequent acceptances.

| Proposal layers staged | End-to-end tokens/s | Accepted verifier ms/proposal | Rejected verifier ms/proposal |
| ---: | ---: | ---: | ---: |
| 36 (released) | 39.37 | 30.39 | 25.50 |
| 24 | 38.58 | 32.35 | 23.00 |
| 12 | 38.21 | 33.89 | 20.06 |
| 0 | 37.45 | 35.73 | 17.86 |

Direct reached 39.59 tokens/s. All four schedules reproduced the singleton verifier on 48 forced acceptance and rejection prefixes each. Each branch matched 4,368 cache array pairs per schedule. The released schedule has four layers left after the decision. In the experimental overlay a four-layer remainder ends at layer 40 with either a 12-layer budget or an unrestricted final call. The same binary includes the released control. The 12 prompts support selection for this experiment, and the crossover captures two launches on one host.

On a fresh 88-request crossover, the selected 36-layer route reached 41.88 tokens/s against 41.89 direct. The paired difference was −0.02% (95% interval −0.61% to +0.61%). Both passes reproduced all 3,225 direct tokens and the archived proposal counts. The multilingual subset was 6.59% slower than direct (−9.46% to −3.60%); the extended subset was 3.05% faster (+2.39% to +3.87%). The earlier +0.77% overall advantage over direct did not reproduce on this run. Model and runtime settings were fixed. CPU builds and external QA overlapped portions of these timings. The intervals resample prompts within panel and domain, retaining the two launches per prompt. [Per-panel latencies, verifier times and hashes](conditional-depth-results.json)

Start with the conditional verifier build described in [the compact MTP benchmark](compact-pair.md#conditional-final-verification-tile). Use distinct executable names to preserve previous benchmark binaries.

```sh
git -C "$ENGINE" apply "$BENCH/conditional-depth.patch"
cp "$BENCH/qwen4_compact_pair.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/qwen4_depth_pair.rs"
cp "$ENGINE/crates/ax-engine-mlx/src/bin/qwen4_pair_panel.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/qwen4_depth_audit.rs"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_depth_pair --bin qwen4_depth_audit)
python "$BENCH/compact_depth.py" --engine "$AX_BIN/qwen4_depth_pair" \
  --audit "$AX_BIN/qwen4_depth_audit" --canonical "$CANONICAL" --target "$TARGET" \
  --bundle "$BUNDLE" --reference "$WORK/readout/serving" --output "$WORK/depth"
```

## Text context diagnostic

The opt-in text benchmark admits up to 2,048 total tokens for requests without images. It exercises the released 36-layer compact verifier on synthetic code logs, tool results and Traditional Chinese records. The model card and standard inference command retain their 512-token request limit. [Frozen requests and evaluation rules](compact-context-protocol.md)

All four routes answered all nine requests correctly in both passes. Each produced the same 46 output tokens, with only five or six tokens per answer. Direct had the shortest median request latency in every length band. Timings include prefill. Some CPU compilation and QA overlapped the runs.

| Input tokens | Direct median ms | Public DFlash2 median ms | Released AX affine8 median ms | Compact MTP median ms |
| --- | ---: | ---: | ---: | ---: |
| 369–379 | 467 | 481 | 479 | 510 |
| 874–891 | 841 | 854 | 851 | 931 |
| 1,898–1,913 | 1,674 | 1,685 | 1,699 | 1,919 |

These medians pool three synthetic requests per band across both passes. The seven forced accept/reject prefixes at the three audited lengths also reproduced singleton cache arrays and resumed logits. The measurements favor direct for this short-answer workload; longer generated responses and other task types need their own measurements. [Timing, output equivalence and state checks](compact-context-results.json)

Use the conditional verifier checkout, with its patched pair audit source installed. Keep an existing conditional panel binary built with the standard feature set as the short-input reference.

```sh
git -C "$ENGINE" apply "$BENCH/compact-context.patch"
cp "$BENCH/qwen4_compact_pair.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/qwen4_context_panel.rs"
cp "$ENGINE/crates/ax-engine-mlx/src/bin/qwen4_pair_panel.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/qwen4_context_audit.rs"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_context_panel --bin qwen4_context_audit)
python "$BENCH/compact_context.py" --engine "$AX_BIN/qwen4_context_panel" \
  --audit "$AX_BIN/qwen4_context_audit" --canonical "$AX_BIN/qwen4_conditional_pair" \
  --target "$TARGET" --bundle "$BUNDLE" --public "$PUBLIC" --tendem "$TENDEM" --output "$WORK/context"
```

## Batched draft prompt projections

v0.3.6 uses batched hidden, embedding and cache projections while the fitted MTP initially absorbs the target's prompt features. The target and the draft's subsequent decode steps retain their original projection policies. The released compact loader selects this path when the user opts in with `--try-compact-mtp`. The standard inference command still defaults to direct. The model weights are the v0.3.5 checkpoint. [Implementation and quick start](compact-model-card.md)

| M2 Ultra workload | Direct tok/s | Released compact tok/s | Batched compact tok/s | Change vs released compact |
| --- | ---: | ---: | ---: | ---: |
| 9 retrieval prompts, 5–6 generated tokens | 5.13 | 4.52 | 5.07 | +12.25% |
| 88 serving prompts, 3,225 tokens per pass | 41.84 | 42.17 | 42.76 | +1.40% [+1.27, +1.53] |
| 12 new repository questions, 1,536 tokens per pass | 44.27 | 46.72 | 48.12 | +2.99% [+2.58, +3.44] |

For retrieval near 1,900 input tokens the median request latency fell from 1,951 to 1,691 ms; direct took 1,682 ms. On the 88 requests, batched compact gained 2.21% against direct [+1.60, +2.85]. On the multilingual subset it remained 3.96% slower than direct [−6.98, −0.80]. One multilingual request used one fewer proposal, with the same accepted count, verification rounds and output IDs.

The separate repository questions contain 177–869 input tokens. All routes emitted the same 128 tokens per request in both passes. Public DFlash2 and released AX affine8 delivered 40.49 and 42.16 tokens/s. The compact improvement over its previous schedule reproduced on both launches (46.30 to 47.89 and 47.16 to 48.35). Direct varied from 41.17 to 47.87. These are capped open-ended answers with no independent correctness grade.

The audit compared 23 initial prompt states, including one- and two-token boundaries. All matched cache geometry, history and cursor position. Twenty-one had differing draft cache values. First-proposal full-vocabulary logits differed by up to 0.15625, with the same top proposal on all 23. Target verification produced identical greedy output streams on all three panels. Each arm ran in two fresh warmed processes with mirrored route and request order; CPU-side compilation or QA overlapped portions of timing. The 95% intervals resample prompts within panel and domain and retain both launches. The retrieval panel has one prompt per length/domain cell, so only its observed difference is reported. These are single-request, single-device measurements. [Measurements and audit](compact-prompt-cache-results.json) · [Registered screen](compact-prefill-protocol.md) · [Independent replication](compact-repository-protocol.md) · [Raw measurements](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.6/qwen4-35b-m2-compact-prompt-cache-evidence.tar.gz)

To reproduce the study, use the checkout and overlays in the model card. Retain a normal build of `qwen4_35b_infer` for deployment checks. The benchmark below adds the text-context research feature and a separate executable for direct inspection of the draft cache.

```sh
git -C "$ENGINE" apply "$BENCH/compact-context.patch"
cp "$BENCH/qwen4_compact_pair.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/qwen4_prompt_cache_panel.rs"
git -C "$ENGINE" apply "$BENCH/compact-prompt-panel.patch"
git -C "$ENGINE" apply "$BENCH/compact-prompt-audit.patch"
cp "$BENCH/qwen4_prompt_audit.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_prompt_cache_panel --bin qwen4_prompt_audit)
python "$BENCH/compact_prompt_cache.py" run --engine "$AX_BIN/qwen4_prompt_cache_panel" \
  --audit "$AX_BIN/qwen4_prompt_audit" --target "$TARGET" --bundle "$BUNDLE" \
  --context "$WORK/context" --reference "$WORK/readout/serving" --output "$WORK/prompt-cache"
python "$BENCH/compact_prompt_cache.py" replicate --engine "$AX_BIN/qwen4_prompt_cache_panel" \
  --target "$TARGET" --bundle "$BUNDLE" --public "$PUBLIC" --tendem "$TENDEM" --output "$WORK/repository"
```
