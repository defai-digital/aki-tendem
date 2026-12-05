# Prompt preparation in the full-width native MTP

A Qwen4 target prefill produces the first greedy token and residual rows for the whole prompt. The native drafter pairs each subsequent prompt token with the preceding target residual to prepare its own attention history. This experiment changes that preparation in two ways on one M2 Ultra. Both use the same 560 MB v0.3.16 drafter, its four-bit vocabulary readout and the same MXFP4 target. Each patch applies independently to the [2,048-token research build](compact-context-protocol.md#released-560-mb-affine4-mtp-on-the-same-requests).

## Computing only the prompt cache

The released path builds an attention result and keeps its key/value and index cache. MLX can discard unused lazy computations. A separate implementation explicitly stages only the keys, values and index history for shared multirow prompt projections. A second executable compares those tensors with the original full attention operation at the same position, including the pooled index blocks when sparse selection is forced. Single-row calls keep the existing fused path.

All 21 historical requests reproduced the archived direct output (194 tokens per launch) and both timed implementations had identical per-request verification, proposal and acceptance counts. An eight-request audit at input lengths 1, 2, 3, 4, 5, 6, 17 and 65 also checked forced sparse index selection. The audit covers incomplete and complete four-row blocks. The original and modified native routes produced identical streams and counters in both dense and sparse operation.

The first four-launch crossover measured a **0.42% slowdown** over all 21 requests. Repeating it measured a **0.72% speedup**. The 12 graded tasks independently changed by −0.36% and +0.75%, respectively. No consistent end-to-end gain was observed. The first run completed every timed launch before encountering a summary bug that assumed a direct process had been timed. The corrected reducer accepts the verified archived direct IDs for a native-only comparison. Both sets of raw requests are included with the release.

## Keeping 64 initial draft pairs

The second experiment retains the last 65 prompt tokens and their full-target residuals to construct up to 64 initial draft KV pairs. The draft starts its rotary positions at zero and tracks the number of omitted prompt rows when aligning with the target. Generated tokens continue to extend that request’s draft history. The target always receives the original prompt. A rebased cursor stays local to the request and is ineligible for the existing prefix snapshot format.

Each of the three native/direct routes ran twice with reversed process and prompt order. The following throughput includes prompt processing and excludes model loading. Each retrieval length contains one code log, one tool log and one Chinese handoff. Three tasks per length cannot estimate a general speed difference.

| Panel | Direct tokens/s | Full draft history | 64 draft pairs | Change vs full |
| --- | ---: | ---: | ---: | ---: |
| 369–379 input tokens, single identifier | 10.71 | 10.51 | 10.58 | +0.60% |
| 874–891 input tokens, single identifier | 6.35 | 6.32 | 6.29 | −0.42% |
| 1,898–1,913 input tokens, single identifier | 2.98 | 2.97 | 2.96 | −0.23% |
| 12 short graded tasks | 24.01 | 24.62 | 24.66 | +0.14% |

All routes reproduced the historical direct tokens. Each passed 9/9 single-identifier tasks and 10/12 short graded tasks per pass. Short graded requests used 79 verification rounds with either draft history. At the middle retrieval length the shorter history required ten rounds against nine. Its difference on the graded requests had a paired 95% interval of −0.16% to +0.47%.

Seventeen additional requests exercised the truncation boundary, generation caps of one, two and four, and termination on a target EOS. Both draft routes matched direct on every case. A model-backed Rust test also checked absolute cursor alignment, repeat initialization and snapshot eligibility at six input lengths.

## Where the time goes on short answers

Four separate instrumented launches timed the original nine single-identifier tasks. Target time runs from the start of target prefill until the first greedy token is available on the host. Draft setup runs through evaluation of the initial draft cache. Each table entry is the mean of three requests measured twice. Percentages use the sum of warmed request times. The throughput comparisons above used executables with this instrumentation disabled.

| Input tokens | Target to first token, full history | Share of request | Full draft setup | Share of request | 64-pair draft setup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 369–379 | 378.79 ms | 79.8% | 3.73 ms | 0.79% | 1.12 ms |
| 874–891 | 742.71 ms | 88.1% | 6.34 ms | 0.75% | 1.08 ms |
| 1,898–1,913 | 1,492.78 ms | 87.7% | 16.84 ms | 0.99% | 9.29 ms |

These requests return five or six tokens. Even eliminating all full-history draft setup would remove at most about 1% of their measured time under this breakdown. The largest cost is processing the input on the target. A change to target prefill or reuse of a verified common prefix has a larger potential payoff for this workload. Prefix reuse would require a separate test with requests that actually share an input prefix.

## Retrieving six records per answer

Nine fresh requests use code logs, tool logs and Chinese handoffs. Each asks for six identifiers in a specified order from 12, 32 or 56 records (291–1,184 input tokens). Each native and direct launch produced 432 tokens. The strict JSON grader accepted six of nine responses. On all three tool-log requests, direct emitted the six correct identifiers in order inside a Markdown code fence, which violates the requested JSON format. Both native routes reproduced the same responses.

In the first three-route crossover, full draft history reached 34.18 tokens/s and direct reached 32.29 (+5.86%, paired 95% interval +5.29% to +6.60%). Keeping 64 pairs reached 33.99 tokens/s (−0.55% versus full, interval −0.87% to −0.25%). The shorter history accepted 210 proposals and needed 222 rounds per pass. Full history accepted 213 and needed 219 rounds. Some CPU-side build and review work overlapped the initial experiments.

A second crossover repeated these requests in ten warmed launches with a different request order and two DFlash2 comparators. Both native routes again emitted every direct token and had the same per-request verification counts as the first crossover. Times include input processing and generation. Tail latencies are descriptive for these nine prompts.

| Route | Tokens/s | p50 / p95 request time (ms) | Exact direct streams per pass | Strict JSON passes |
| --- | ---: | ---: | ---: | ---: |
| Direct | 32.34 | 1,452 / 1,906 | 9/9 | 6/9 |
| Public DFlash2 | 30.43 | 1,545 / 2,008 | 9/9 | 6/9 |
| DFlash2-compatible Tendem | 30.90 | 1,520 / 1,985 | 9/9 | 6/9 |
| Native MTP, full history | 33.88 | 1,394 / 1,828 | 9/9 | 6/9 |
| Native MTP, 64 initial draft pairs | 33.86 | 1,399 / 1,820 | 9/9 | 6/9 |

Full-history native measured +4.78% (paired 95% interval +4.20% to +5.52%) against direct and +11.36% (paired 95% interval +10.27% to +12.71%) against public DFlash2. The 64-pair history measured -0.05% (paired 95% interval -0.30% to +0.20%) against full history. The intervals resample these requests. Results cover one M2 Ultra, three templates, greedy decoding and one request at a time. The 2,048-token research limit applies to these executables. The released opt-in CLI admits 512 total tokens. [Machine-readable results](native-prompt-history-results.json) · [Raw measurements](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.18)

## Output length at fixed input

A follow-up on the same M2 Ultra kept each of the nine six-record requests unchanged and varied its output cap. Every request started with fresh model state. Two warmed launches per route ran in mirrored order, with all 36 prompt/cap combinations interleaved and the order reversed for the second half. Each route emitted the corresponding prefix of the archived direct answer. Timing includes prefill. The 96-token cap allowed all answers to stop naturally at 43–53 tokens. The lower caps intentionally interrupt generation.

| Output tokens per request | Direct tokens/s | Full native tokens/s | Native change, paired 95% interval |
| --- | ---: | ---: | ---: |
| 4 | 5.98 | 5.96 | −0.42% [−0.59%, −0.28%] |
| 12 | 14.76 | 15.01 | +1.70% [+1.21%, +2.36%] |
| 24 | 23.23 | 24.16 | +3.98% [+3.41%, +4.69%] |
| 43–53, natural stop | 32.58 | 34.28 | +5.24% [+4.63%, +6.02%] |

The increasing advantage within these same prompts supports output length as one explanation for the difference between short- and longer-answer retrieval. The crossover can depend on the task, hardware, prompt length and acceptance rate. There are nine distinct prompts, two timed passes and one host; the intervals describe this panel. [Per-request timings and verification counts](native-retrieval-budget-results.json)

To reproduce, set `REFERENCE` to the extracted `six-records/` directory in the v0.3.18 archive and use the original full-history context build described below.

```sh
python "$BENCH/native_retrieval_budget.py" --engine "$CONTROL" --target "$TARGET" --four "$PACKED4" \
  --reference "$REFERENCE" --output "$WORK/output-budget"
```

## Reproduction

Start from the [research checkout used for the full-width retrieval trial](compact-context-protocol.md#released-560-mb-affine4-mtp-on-the-same-requests). The commands assume separate copies of this checkout for the two experiments, the v0.3.16 full-width affine4 weights in `PACKED4`, and the pinned target in `TARGET`. Set `CONTROL` to the unmodified context-enabled `qwen4_expert_precision` binary. Set `RETRIEVAL_PLAN` to `retrieval-plan.json` from the [measurement archive](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.18/qwen4-35b-native-prompt-history-measurements.tar.gz). Set `FRESH` to the `fresh/` directory extracted from the [v0.3.17 evidence](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.17/qwen4-35b-native-precision-and-task-measurements.tar.gz). Build the comparator executable `qwen4_context_panel` as described in the [context benchmark instructions](compact-pair.md#text-context-diagnostic). Each output directory must be new.

```sh
git -C "$KV_ENGINE" apply "$BENCH/native-prompt-kv.patch"
(cd "$KV_ENGINE" && cargo build --release --locked -p ax-engine-mlx --bin qwen4_expert_precision --features qwen4-context-probe)
cp "$BINS/qwen4_expert_precision" "$WORK/kv-serving"
(cd "$KV_ENGINE" && cargo build --release --locked -p ax-engine-mlx --bin qwen4_expert_precision --features qwen4-context-probe,qwen4-prompt-cache-audit)
cp "$BINS/qwen4_expert_precision" "$WORK/kv-audit"
python "$BENCH/native_prompt_kv.py" --engine "$WORK/kv-serving" --baseline "$CONTROL" --audit "$WORK/kv-audit" \
  --target "$TARGET" --four "$PACKED4" --retrieval "$RETRIEVAL_PLAN" --fresh "$FRESH" --output "$WORK/kv-study"

git -C "$SUFFIX_ENGINE" apply "$BENCH/native-suffix64.patch"
(cd "$SUFFIX_ENGINE" && cargo build --release --locked -p ax-engine-mlx --bin qwen4_expert_precision --features qwen4-context-probe)
cp "$BINS/qwen4_expert_precision" "$WORK/suffix-serving"
python "$BENCH/native_suffix64.py" --engine "$WORK/suffix-serving" --target "$TARGET" --four "$PACKED4" \
  --retrieval "$RETRIEVAL_PLAN" --fresh "$FRESH" --output "$WORK/history"
python "$BENCH/native_suffix_retrieval.py" --engine "$WORK/suffix-serving" --target "$TARGET" --four "$PACKED4" --output "$WORK/six-records"


python "$BENCH/native_suffix_retrieval.py" --engine "$WORK/suffix-serving" --target "$TARGET" --four "$PACKED4" \
  --compatible-engine "$COMPAT_CONTEXT_ENGINE" --public "$PUBLIC" --tendem "$TENDEM" --output "$WORK/five-route"
(cd "$SUFFIX_ENGINE" && AX_FLASH_NEXT_MTP_VERIFIER=batched AX_FLASH_NEXT_REAL_PACK="$TARGET" AX_TEST_NATIVE_AFFINE4="$PACKED4" cargo test --release --locked -p ax-engine-mlx --features qwen4-context-probe --lib suffix64_tests -- --ignored --test-threads=1)

git -C "$SUFFIX_ENGINE" apply "$BENCH/native-prompt-stages.patch"
(cd "$SUFFIX_ENGINE" && cargo build --release --locked -p ax-engine-mlx --bin qwen4_expert_precision --features qwen4-context-probe,qwen4-prompt-stage-times)
python "$BENCH/native_prompt_stages.py" --engine "$BINS/qwen4_expert_precision" --target "$TARGET" \
  --four "$PACKED4" --retrieval "$RETRIEVAL_PLAN" --serving "$WORK/history" --output "$WORK/stages.json"
```
