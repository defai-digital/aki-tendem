# Qwen4-35B independent drafter experiments

The first independent baseline uses Qwen's native MTP module and the deployed quantized target. It can run from the target pack alone on the benchmark CUDA and MLX paths. Neither runtime loads a DFlash2 checkpoint for this route. The first compact student has been fitted and evaluated on MLX. A second MLX prototype trains its own feature-conditioned projections from direct target trajectories. It shares the target embedding and output head and loads no dedicated MTP or DFlash2 weights. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) · [Recorded measurements](native-mtp-results.json)

## What actually loaded

The official card describes one multi-step-trained MTP layer and reports roughly 2B MTP parameters. We compared every tensor with an `mtp.` prefix in the official index, the CUDA AXQ pack and the MLX sidecar. All 31 names, shapes, BF16 dtypes and tensor payload hashes matched across the three. Those named tensors contain **858,624,768 parameters**, and the MLX sidecar occupies 1,717,253,368 bytes. This count covers the dedicated tensors only. The module also uses the target's embedding and output head. The index and parameter counts use different scopes from a system-wide memory figure.

## M2 Ultra

The 35B-specific MLX session previously exposed direct and DFlash2 decoding. Its native MTP loader accepted the earlier `qwen4_exp` family, and its target-schedule check rejected the 35B MXFP4 pack. The research entry point now admits the validated 35B family, pins the reference pack metadata and passes the loaded tensors through the existing MXFP4 schedule validation. It requires the canonical singleton target verifier and verifies the selected architecture with real requests. All prompt and decode state starts fresh per request.

On the 16 frozen Evolution prompts, greedy natural stopping, 32-token cap, both MTP launches reproduced all 506 direct token IDs. Each accepted 230 of 250 proposed tokens (92%) across 261 rounds. The released 35B target and native BF16 sidecar were the only model weights opened by the MTP route.

| Fresh launch order | Output tokens/s |
| --- | ---: |
| Direct | 40.56 |
| Native MTP | 37.36 |
| Native MTP | 37.39 |
| Direct | 40.53 |

The native route was **7.83% slower** using total tokens divided by total request time across the two launches per route. Each launch prefaced the 16 timed requests with the first prompt capped at four output tokens. The timing includes prefill, proposal, verification and host token selection after model load. The cursor's internal stage counters overlap and cross lazy-evaluation boundaries. Use full request time for speed comparisons. These short greedy results do not establish M5 performance, longer-context behavior or non-greedy equivalence.

Use the MLX engine revision and Qwen4 base runtime patch in the parent benchmark. Then apply `native-mtp.patch` to that working tree, copy `native_mtp_probe.rs` under `crates/ax-engine-mlx/src/` and `qwen4_native_panel.rs` under its `bin/` directory. Build with `cargo build --locked --release -p ax-engine-mlx --bin qwen4_native_panel`. The following prepares the input once. Run each process sequentially against the same MXFP4 target.

```sh
jq '[.cases[].request | .max_new_tokens=32] | [ (.[0] | .max_new_tokens=4) ] + .' \
  evolution-panel.json > requests.json
for launch in 0-direct 1-mtp 2-mtp 3-direct; do
  qwen4_native_panel "$TARGET" "${launch#*-}" < requests.json > "$launch.jsonl"
done
```

## Half-width MTP student on M2 Ultra

The compact student keeps the native MTP router, attention, shared expert, target embedding and vocabulary head. It retains 256 of 512 intermediate channels in each of 256 routed experts, with eight experts active per proposal. This reduces dedicated BF16 parameters from 858,624,768 to 455,971,584. The sidecar file shrinks from 1,717,253,368 to 911,946,840 bytes (46.9%). These are checkpoint bytes. Peak device memory was not measured.

The training set consisted of 48 frozen requests on the MXFP4 target. We captured 785 singleton proposal inputs and their routed expert IDs. Within each expert, we ranked channels by mean squared activation times the squared norm of the corresponding output weights. The pruning control keeps those channels and their original output weights. The fitted student uses the same channels and fits a ridge correction to the teacher expert output, then exports the corrected weights in BF16. Twenty experts had no training rows and used weight-only selection. Fifty-nine had no validation rows. On 204 rows from 12 distinct validation requests, relative summed squared expert output error fell from 0.2307 to 0.1970. This metric weights observed expert outputs by their squared energy and provides no estimate for experts absent from validation. Training used native teacher trajectories and one proposal at a time.

The live comparison used two separate panels, both disjoint from calibration by exact prompt token IDs. Each arm ran twice from a fresh process in the order direct, native, pruned, fitted, fitted, pruned, native, direct. Each process warmed on one four-token request. The second half reversed the timed request order. Rates use total emitted tokens divided by total request time, including prefill. Each request used greedy natural stopping with a 32-token cap. The confidence intervals resample prompts within domains and keep both launches paired. They describe this host and prompt set.

| M2 Ultra route | Evolution, 16 prompts (tokens/s) | Holdout, 36 prompts (tokens/s) | Accepted / proposed per pass, both panels |
| --- | ---: | ---: | ---: |
| Direct | 40.47 | 36.63 | — |
| Full native MTP | 37.39 | 36.40 | 724 / 830 |
| Half-width, pruned | 37.41 | 36.23 | 706 / 854 |
| Half-width, fitted | 37.39 | 36.39 | 704 / 853 |

All three MTP routes reproduced every direct output in both passes (1,635 tokens per pass). Compared with the full sidecar, the fitted student's speed changed by −0.01% on Evolution (paired 95% interval −0.21% to +0.18%) and −0.02% on the holdout (−0.25% to +0.22%). Its 882 verification rounds per pass compare with 862 for the full sidecar. The smaller checkpoint retained the measured throughput while accepting fewer proposals. Neither panel establishes an end-to-end speed improvement from fitting. [Checkpoint hashes, expert coverage and per-launch results](compact-mtp-results.json)

Against direct, the fitted student was 7.62% slower on Evolution. The holdout direct baseline moved from 33.98 to 39.71 tokens/s between launches, reversing the ordering against the student. Prompt resampling does not capture host or launch drift. Additional alternating launches would be necessary to resolve the direct comparison on that panel. CUDA, M5, longer outputs and concurrent traffic remain untested for the compact student. The next training comparison should target early token rejection on deployed student trajectories and keep this smaller student as the control. The current evidence supports its use as a research checkpoint.

The [recoverable compact MTP study](compact-pair.md) compares the same fitted and full checkpoints under two verification schedules, with public DFlash2 and direct decoding on 88 requests.

### Reproduce the compact student

Start with the working native MTP benchmark described above. The optional capture patch records routed expert inputs. Remove it before timing so that the benchmark uses the regular inference path. Use Python with PyTorch, NumPy and safetensors. Set `BENCH`, `ENGINE`, `TARGET` and `WORK` to absolute paths. Set `BIN` to the release binary produced by this Cargo build.

```sh
mkdir -p "$WORK"
git -C "$ENGINE" apply "$BENCH/native-mtp-capture.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_native_panel)
cp "$BIN" "$WORK/capture-panel"
python "$BENCH/compact_mtp.py" capture --engine "$WORK/capture-panel" --target "$TARGET" --output "$WORK/rows"
python "$BENCH/compact_mtp.py" fit --capture "$WORK/rows" --target "$TARGET" --output "$WORK/students"
git -C "$ENGINE" apply -R "$BENCH/native-mtp-capture.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_native_panel)
python "$BENCH/compact_mtp_bench.py" run --engine "$BIN" --target "$TARGET" --students "$WORK/students" --output "$WORK/bench"
python "$BENCH/compact_mtp_bench.py" summarize "$WORK/bench"
```

## CUDA correctness before speed

On the RTX PRO 6000, all three native routes loaded the Qwen target and its native MTP class from the same AXQ pack. We forced 64 output tokens on each of the 16 prompts. The server reported the following verification counters.

| Proposed chain length | Verification rounds | Accepted / proposed | Full streams matching direct |
| ---: | ---: | ---: | ---: |
| 1 | 548 | 464 / 548 | 6/16 |
| 2 | 442 | 572 / 884 | 8/16 |
| 4 | 405 | 623 / 1,620 | 7/16 |

For each route we located its first disagreement on each changed request, then replayed the identical direct token history ending at the disagreement and one token earlier. The union yielded 38 labeled probes per route. Each route matched fresh direct decoding on **38/38 first tokens**. Over the four output tokens, the matches fell to **25/38, 23/38 and 21/38** respectively. At the original disagreement offsets, even fresh direct prefill reproduced the original incremental direct token only 3/10, 3/8 and 5/9 times for the three selected subsets. The probes establish execution-path sensitivity. They do not isolate one faulty kernel or prove a near-tie explanation. The shorter chains also generated more verification rounds. These untimed diagnostics cannot rank serving speed.

From the CUDA benchmark directory run `stable/native_prefix.py --target "$TARGET" --plan "$PLAN" --output ./native64`, then the same command with `--initial ./native64 --output ./prefix`. Set `PLAN` to the pinned 16-request Evolution panel. This uses the stable CUDA target setup from the parent benchmark. The separate `stable/native_mtp.py` timing runner accepts direct and MTP alone, or adds the public and W4A16+FP8 controls when all three comparison artifacts are supplied.

## Independent feature-conditioned student

This single-proposal student consumes the final mixer state that produced the verified anchor and the target embedding of that anchor. It independently learns two projections and a bias from direct trajectories on the MXFP4 pack. Their 788,480 BF16 parameters occupy 1,577,192 bytes on disk. The benchmark expands the student matrices to FP32 for inference and shares the target's full vocabulary head. Per-request generation uses the existing canonical singleton verifier. Only the target commits tokens.

Each supervision pair spans consecutive positions in one request. For a prefix ending before anchor `a`, the inputs are the already-computed mixer state and the embedding of `a`. Processing `a` in the direct target supplies the *next* mixer state and reference token for training. Request boundaries and early EOS are checked against the captured direct output. The fit sees 1,479 transitions from 48 prompts. The 12 validation prompts and both live panels have disjoint prompt token sequences from training.

The regression objective uses a rank-128 basis of normalized training target states and ridge regression to predict coordinates in that basis. The token objective starts from the identical fitted student and updates only the encoder, using the correct next token and hard negatives mined on training requests. All evaluations use the full vocabulary. The projected actual next state uses privileged future information and measures how well the fitted basis preserves the target's next-token decision. It cannot be used to propose a token during serving.

| M2 Ultra, two launches per arm | Evolution (16 prompts) | Holdout (36 prompts) | Accepted / proposed per pass, combined |
| --- | ---: | ---: | ---: |
| Direct | 40.62 tokens/s | 39.87 tokens/s | — |
| Full Qwen MTP | 37.58 tokens/s | 36.58 tokens/s | 724 / 830 |
| Half-width fitted MTP | 37.50 tokens/s | 36.53 tokens/s | 704 / 853 |
| Independent feature student, regression | 37.86 tokens/s | 37.24 tokens/s | 256 / 1,291 |

The regression student matched all 1,635 directly emitted tokens in both passes. It ran 0.75% and 1.79% faster than full native MTP on Evolution and the holdout respectively. Its throughput relative to direct fell by 6.80% on Evolution (paired prompt 95% interval −6.96% to −6.63%) and 6.59% on the holdout (−6.81% to −6.37%). The comparator runs used the same MXFP4 pack, prompt order reversal, 32-token cap and warmup as the compact study.

**On this verifier, matching more proposals cannot by itself eliminate a target forward.** The canonical singleton path advances the target on the anchor in every round and again on the accepted proposal. Full native MTP used 862 rounds plus 724 accepted proposals. The independent regression student used 1,330 plus 256. Both sum to the same 1,586 singleton target forwards after prefill as direct decoding. This is a property of this measured MLX execution schedule. The project's separate width-four experiment recovered greedy agreement on six prompts, but even deducting the entire measured rejection replay time left it slower than singleton verification. The follow-up two-token study measures earlier Metal submission and preserves the first token’s checkpoint when interleaving target layers. [Two-token verification](native-pair.md) [Verification measurements](window-replay-cost-results.json)

| Correct next token on frozen direct prefixes | Training (1,479) | Validation (372) | Evolution (491) | Holdout (1,095) |
| --- | ---: | ---: | ---: | ---: |
| Repeat the verified anchor | 2 | 0 | 1 | 3 |
| Last verified state only | 781 | 88 | 85 | 210 |
| Anchor embedding only | 580 | 82 | 71 | 199 |
| Both inputs, regression | 845 | 109 | 98 | 256 |
| Both inputs, token objective | 1,352 | 120 | 107 | 272 |
| Actual next hidden projected into the learned basis | 942 | 175 | 182 | 471 |

Replaying the full head on actual next hidden states reproduced every reference token in all four splits. The projected next state preserves only 37.1% and 43.0% of the two serving panels' token decisions. Using the available prefix features introduces a further gap. This identifies two losses in the pipeline. The projected result is one reconstruction using future state and does not bound every possible score vector in that subspace.

With fixed validation prompts, the regression student got 77–104 of 372 transitions correct on three 12-prompt training subsets, 103–109 on their nested 24-prompt subsets and 109 using all 48 training prompts. Switching to the token objective at 48 prompts raised validation accuracy to 120/372. The range at each size reflects three sampled subsets of one small dataset. The measurements support testing broader trajectories and a token-aware output basis before scaling this regression recipe unchanged. No M5, CUDA, long-context, sampled decoding or task-quality qualification was performed for this student. [Per-prompt results and model hashes](feature-student-results.json)

In a separate untimed-for-comparison serving pass, the token-trained export reproduced all 52 direct outputs. Live acceptance moved from 256/1,291 (19.83%) to 260/1,290 (20.16%). Rounds fell from 1,330 to 1,326. Replaying singleton scheduling on offline proposals reproduced each panel’s live round, proposal and acceptance totals for both students. A later paired study compared this checkpoint with a student trained on 96 requests. The 36-prompt holdout needed 31 fewer verifier rounds with the expanded student. [Training ablation and serving comparison](feature-basis.md)

### Reproduce the feature-conditioned student

Start from the native MLX benchmark and build the calibration and serving runners separately. Use absolute paths for the variables. `COMPACT` points to the compact study's exported `students` directory and is used only for the comparison arm. The feature capture and fitting commands require the target and the benchmark binary.

```sh
mkdir -p "$WORK"
git -C "$ENGINE" apply "$BENCH/direct-feature-capture.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_native_panel)
cp "$BIN" "$WORK/direct-feature-capture"
python "$BENCH/direct_features.py" --engine "$WORK/direct-feature-capture" --target "$TARGET" --output "$WORK/rows"
git -C "$ENGINE" apply -R "$BENCH/direct-feature-capture.patch"
python "$BENCH/feature_student.py" --rows "$WORK/rows" --target "$TARGET" --output "$WORK/student"
cp "$BENCH/feature_student_probe.rs" "$ENGINE/crates/ax-engine-mlx/src/"
git -C "$ENGINE" apply "$BENCH/feature-student.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_native_panel)
python "$BENCH/compact_mtp_bench.py" run --engine "$BIN" --target "$TARGET" --students "$COMPACT" --feature-student "$WORK/student" --output "$WORK/bench"
python "$BENCH/compact_mtp_bench.py" summarize "$WORK/bench"
jq -s '[.[].cases[].request | .max_new_tokens=32]' "$BENCH/evolution-panel.json" "$BENCH/ranked-head-holdout.json" > "$WORK/requests.json"
"$BIN" "$TARGET" feature-token "$WORK/student" < "$WORK/requests.json" > "$WORK/token-fit.jsonl"
```

## Two student prototypes

1. **Compact MTP.** Freeze the deployment target and use native MTP as teacher. The first single-proposal student establishes a runnable half-width control. Measure the bytes and latency of feature fusion, expert layers and the shared readout independently. Compare teacher-forced and student-induced prefixes with matched training and teacher-generation budgets. Re-evaluate the actual history after every mismatch before assigning a teacher target. Use direct greedy agreement, accepted prefixes, request latency and peak memory to decide whether to test two and four steps.
2. **Feature-conditioned student.** The first prototype uses independent projections, the verified anchor embedding and the final target mixer state. Compare an additional intermediate layer only after measuring the cost of exporting it. Keep the readout, teacher, data split and GPU-hour budget matched to the compact MTP study. Evaluate short chains before tree verification. Multi-level feature fusion, recurrent drafting and multi-step training have prior art. Attribute any AX contribution to an ablation on the deployed quantized target. [EAGLE-3](https://arxiv.org/abs/2503.01840) · [Apple ReDrafter](https://machinelearning.apple.com/research/recurrent-drafter)

Select checkpoints using committed tokens divided by total elapsed time. Track data generation, training and hyperparameter search separately. Hold out problem families, translations and tool workflows. Log teacher probability outside any shortlist. For deployment, compare direct, public DFlash2, opt-in Tendem and the independent student on the same target. Keep the existing per-platform quality, speed, long-context, concurrency and fallback gates. [Qualification protocol](evolution-protocol.md)
