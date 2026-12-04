# Native drafter follow-up

A native drafter starts from randomly initialized draft weights. In the initial benchmark, N18K42 reached 78.2% of public DFlash2 throughput on 200 release prompts. A different training recipe, N60K42, reached 63.5% (95% interval 61.6–65.4%). Both the data and optimizer settings changed between those runs. The project speed target is 95%. [N60K42 gate](n60-release.json)

We continued N18K42 on 2,048 previously seen examples and on 2,048 fresh examples. Both arms started from the same weights and optimizer settings, trained with seed 42 and completed 64 updates. Each had 1,536 chat and 512 math examples matched across arms by source, user-turn count and conversation-length bin. The 24 diagnostic prompts comprised eight each of code, math and chat. The benchmark ran one request at a time on one RTX PRO 6000 Blackwell Server Edition with a 16-token block and 32-node tree.

| Drafter | Tokens/s | Speed relative to parent | 95% paired interval |
| --- | ---: | ---: | ---: |
| Original N18K42, measured before and after | 209.19 | 1.000 | |
| Continued on seen data | 210.02 | 1.004 | 0.973–1.041 |
| Continued on fresh data | 220.90 | 1.056 | 0.985–1.133 |

Fresh versus seen was 1.052 (0.988–1.123). Both intervals against the parent include parity. [Against parent](against-parent.json) · [Fresh versus seen](fresh-vs-seen.json) · [Per-launch counts](verification.json)

## 200-prompt speed benchmark

On December 4 UTC we ran the public drafter, the original native checkpoint, the fresh-data continuation and the public drafter again on one RTX PRO 6000 Blackwell Server Edition. Every run used the same 200 release prompts, 256 output tokens per prompt, one request at a time, a 16-token block and a 32-node tree. The two public runs served 233.85 and 233.96 tokens/s. The baseline below pools their request times and token counts.

| Drafter | Tokens/s | Speed relative to public | Output tokens per verification round |
| --- | ---: | ---: | ---: |
| Public DFlash2 | 233.90 | 100% | 5.70 |
| Original N18K42 | 180.50 | 77.17% | 4.41 |
| N18K42 continued on fresh examples | 189.57 | 81.05% | 4.57 |

The fresh continuation was 5.03% faster than its parent (paired 95% interval +2.75% to +7.39%). Its speed relative to public DFlash2 had a paired 95% interval of 78.63% to 83.54%. The 95% speed target remains open. These intervals cover variation across prompts on this host and training seed. The seen-data control ran only on the 24-prompt panel above, so the larger comparison measures the combined effect of further training and fresh examples. Task quality against direct decoding remains unmeasured for this checkpoint. [Fresh versus parent](release200-fresh-vs-parent.json) · [Fresh versus public](release200-fresh-vs-public.json) · [Parent versus public](release200-parent-vs-public.json)

| Topic | Prompts | Fresh tokens/s | Public tokens/s | Fresh verification rounds | Public rounds per pass | Extra rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | 80 | 143.42 | 178.77 | 5,994 | 4,770 | 1,224 |
| Code | 60 | 187.92 | 246.73 | 3,387 | 2,536 | 851 |
| Math | 60 | 337.26 | 365.01 | 1,816 | 1,676 | 140 |

Across all prompts, request time per verification round averaged 24.12 ms for the fresh drafter and 24.37 ms for public DFlash2, including prefill and request overhead. The fresh drafter needed 2,215 extra rounds to deliver the same number of tokens. Chat accounted for 55.3% of them and code for 38.4%. Code had the largest relative speed gap, reaching 76.2% of public throughput. These runs recorded final outputs and round counts. Identifying the first rejected token and whether it appeared among the candidates requires a trace of the fresh drafter.

## Rebuilding the matched data

The original fresh arm lost one row during tokenization. The final run replaced the affected pair, checked both arms with SpecForge preprocessing and verified the saved optimizer step. To reproduce the final training JSONL files from the two original target-answered corpora, use the recorded replacement manifest.

```sh
python3 backends/sglang/training/tendem/native_data_pairs.py \
  --seen /workspace/tendem-v2/data/regen-release.jsonl \
  --pool /workspace/tendem-v2/clean60/data/clean-60k.jsonl \
  --replay-manifest backends/sglang/results/rtx_pro_6000_tendem_native/pairs-v3.json \
  --out /workspace/tendem-v2/native/data-pairs-18k-v3
```

The builder checks the original row IDs and the digests of both input corpora and both output arms. The training environment uses SpecForge at `01ee4bd` with the realized-anchor and single-GPU patches in the training directory. On the prepared pod, run `native-data-control.sh` with `prepare`, `seen`, `fresh` and `evaluate` in order through Bash.

## Experimental training on early candidate misses

The 24-prompt trace of the fresh checkpoint found that 36.1% of chat rounds and 36.3% of code rounds ended in the first three draft positions with the verified token missing from the 16 candidates. Public DFlash2 measured 20.3% and 21.9% on the same prompts. A separate 200-prompt comparison of the existing fresh and seen continuations measured 190.60 and 189.22 tokens/s respectively (+0.73%, paired 95% interval −1.61% to +3.18%). [Round endings](early-coverage-baseline.json) · [Fresh versus seen](release200-fresh-vs-seen.json)

The experiment below tests where to sample training blocks. The frozen fresh checkpoint generates answers to separate UltraChat and Self-OSS-Instruct training prompts. On the same answer, the collector pairs rounds that first rejected a token at the same draft position (1, 2 or 3). In the treatment the verified token was absent from the 16 proposals. In the control it was present and the tree skipped its path. Both arms mark the original block start and train the existing token and selector losses across all 15 following positions. They share the text, row order, number of marks at each rejection depth, optimizer settings and parent weights. The corpus includes only prompts with both kinds of round.

Run from the repository root on the prepared single-GPU pod with the pinned AX Engine and patched SpecForge checkouts. Supply a pool of training conversations with the source-prefixed IDs produced by `clean_corpus.py`. Supply additional benchmark texts (one JSON object with a `text` field per line) for the task-quality sets and other protected prompts. The collector checks the frozen release and diagnostic prompt digests, filters their text and excludes prior training IDs and normalized user turns.

```sh
t=backends/sglang/training/tendem
w=/workspace/tendem-v2/native
/root/tendem/venv/bin/python "$t/native_early_coverage.py" --source /root/tendem/src --models /dev/shm/axm \
  --package "$w/drafts/N18K42-control-fresh-v3" --pool "$TRAINING_POOL" \
  --release /workspace/tendem-v2/prompts/release-ids200.json --diagnostic "$w/followup/diagnostic-ids.json" \
  --exclude-training /workspace/tendem-v2/data/regen-release.jsonl "$w/data-pairs-18k-v3"/{seen,fresh}.jsonl \
  --avoid "$QUALITY_TEXTS" --out "$w/early-coverage"
bash "$t/native-early-coverage.sh" present "$w/early-coverage"
bash "$t/native-early-coverage.sh" absent "$w/early-coverage"
```

The default corpus has 1,024 accepted prompts per family and 64 updates per arm. Each request respects EOS and the 2,048-token training window. The manifest records input and output hashes, the parent weight hash, and matched counts by depth. Use the v0.2.7 one-GPU and realized-anchor patches with SpecForge `01ee4bd`.

Both arms completed all 64 updates from the fresh v3 checkpoint with seed 42. The same 2,048 answers yielded 14,364 marked block starts per arm, including 11,269 in chat and 3,095 in code. The data producer processed every training row. [Training corpus manifest](early-coverage-corpus.json)

### Early misses on the 24 diagnostic prompts

The table shows the percentage of scorable rounds where the first rejected token was missing from the 16 candidates at draft position 1, 2 or 3. Lower is better. Each drafter followed its own generated sequence on eight prompts per topic. Replaying the saved traces on a second machine reproduced the report exactly. [Parent and public traces](early-coverage-baseline.json) · [Experimental traces](early-coverage-trained-traces.json)

| Drafter | Chat | Code | Math | Tokens per scorable round, all topics |
| --- | ---: | ---: | ---: | ---: |
| Public DFlash2 | 20.3% | 21.9% | 2.9% | 6.05 |
| Fresh v3 parent | 36.1% | 36.3% | 2.6% | 5.25 |
| Correct token present, control | 37.6% | 54.6% | 10.7% | 4.82 |
| Correct token absent, treatment | 33.3% | 43.1% | 3.4% | 5.06 |

### Early-miss training on 200 prompts

Each of the five untraced passes ran the same 200 prompts on one RTX PRO 6000 Blackwell Server Edition, with 256 output tokens per request, concurrency one and the 16×32 tree. Public DFlash2 ran at 245.24 tokens/s before the three native passes and 245.26 after them. The fresh parent's output tokens and verification counts matched its earlier release run on all 200 prompts.

| Drafter | Output tokens/s | Speed relative to public | Tokens per verification |
| --- | ---: | ---: | ---: |
| Public DFlash2, pooled | 245.25 | 100.00% | 5.70 |
| Fresh v3 parent | 198.46 | 80.92% | 4.57 |
| Correct token present, control | 192.71 | 78.58% | 4.44 |
| Correct token absent, treatment | 193.85 | 79.04% | 4.46 |

The treatment ran 0.59% faster than the matched control (paired 95% interval −1.32% to +2.53%) and 2.33% slower than its parent (−4.48% to −0.11%). The control ran 2.90% slower than the parent (−4.98% to −0.69%). The treatment took 281 more verification rounds than the parent to deliver the same 51,200 tokens. Both averaged about 23 ms per round. These intervals measure prompt variability for one training seed on one host. [Speed measurements and paired intervals](early-coverage-speed.json)

Keep fresh v3 as the native reference. The improvement in the chat diagnostic did not translate to a throughput gain on the full panel. A follow-up could test whether retaining ordinary training blocks helps preserve performance. The same 2,048 answers can support a control using ordinary blocks and a treatment replacing a fixed fraction with early misses, with the total number of training blocks and updates matched. Task quality against direct decoding is still unmeasured for these arms.

### Ordinary blocks with a 25% early-miss mixture

This follow-up asks whether replacing a quarter of ordinary block starts with known misses helps the fresh v3 drafter. It reuses the 2,048 training answers from the targeted-only experiment. Both arms allocate each answer the same number of blocks as before. Answers with more marked misses therefore carry more training weight in both arms.

The control samples uniformly from answer positions with 15 verified successor tokens. The treatment reserves one quarter of the total slots in each family for known misses, rounded to the nearest slot. A seeded random draw allocates those slots across rows. The treatment fills the rest from the control's random ordering, skipping positions already forced. Ordinary sampling can also select a known miss.

| Training measure | Ordinary | Mixed |
| --- | ---: | ---: |
| Block starts | 14,364 | 14,364 |
| Slots forced to a known miss | 0 | 3,591 |
| Starts at a previously marked miss | 706 (4.9%) | 4,010 (27.9%) |
| Supervised successor tokens | 215,460 | 215,460 |

The two arms differ at 3,416 block starts. The manifest records the counts by family and the positions of the selected starts in quarters of each answer's eligible range. Miss labels come from the previously matched trace subset. [Frozen corpus hashes and counts](mixed25-corpus.json)

From the repository root, the data builder runs on CPU. The training commands use the prepared GPU environment described above.

```sh
t=backends/sglang/training/tendem
w=/workspace/tendem-v2/native
python3 "$t/native_mixed_coverage.py" --absent "$w/early-paired-46ca2e4/corpus/absent.jsonl" --out "$w/mixed25"
bash "$t/native-early-coverage.sh" ordinary "$w/mixed25"
bash "$t/native-early-coverage.sh" mixed25 "$w/mixed25"
```

Patched SpecForge at `01ee4bd` retained every marked block and all 15 successor targets per block in both corpora on CPU. A small-model optimizer step succeeded in each arm. Both full-size continuations completed 64 optimizer updates from fresh v3 with seed 42. Each processed all 2,048 rows with zero failed prompts. The 200-prompt speed results appear below. Task quality against direct decoding remains open.

#### Where fresh v3 spends its verification rounds

On the separate 24-prompt diagnostic, a round reaches draft position *d* when it accepts the preceding *d* − 1 positions. We replayed the two archived traces and checked the counts at all 15 depths against the recorded round endings. The first column below counts visits to the first three positions divided by visits to all 15 positions. The last two columns use scorable rounds as their denominator. [Fresh v3 and public DFlash2 counts](fresh-public-depth-profile.json)

| Fresh v3 topic (8 prompts each) | Share of visits at positions 1–3 | Rounds reaching position 4 | Rounds reaching position 10 |
| --- | ---: | ---: | ---: |
| Chat | 68.9% | 47.4% | 2.7% |
| Code | 55.8% | 52.2% | 10.5% |
| Math | 32.7% | 91.0% | 41.8% |

The ordinary and mixed recipes already apply exponential position weights with gamma 7. On a full 15-target block, 39.5% of the token-loss position weight falls on the first three predictions. That fraction describes the configured coefficients. The actual gradient also depends on prediction errors. Chat and math have different depth profiles on this panel. Keep gamma fixed for the mask comparison so a change in speed can be attributed to the sampling policy within this run. A separate experiment could vary gamma if the depth differences recur on more prompts.

#### How to evaluate the GPU run

The block-study driver now records the SHA-256 of the input token sequence with each response. Each launch also records the expected IDs by family after applying its prompt limit. The paired evaluator joins request IDs within family across runs and repeats, including reordered results. It rejects missing, duplicate, or substituted requests. For the new comparison, pass the frozen panel to the paired evaluator and require request IDs in the native speed gate. With a common directory containing all five completed lanes, run the following from the repository root.

```sh
b=backends/sglang/benchmarks/sglang
p="$RUN/lane-N18K42-control-fresh-v3-16x32"
o="$RUN/lane-N18K42-early-ordinary-16x32"
m="$RUN/lane-N18K42-early-mixed25-16x32"
python3 "$b/tendem_paired.py" --ids "$IDS" --base "$p" --lanes "$o" "$m" \
  --scope '200 prompts, one GPU and seed, relative to fresh v3' --out "$RUN/vs-fresh.json"
python3 "$b/tendem_paired.py" --ids "$IDS" --base "$o" --lanes "$m" \
  --scope '200 prompts, one GPU and seed, effect of sampling policy' --out "$RUN/mixed-vs-ordinary.json"
python3 "$b/tendem_native_gate.py" gate --ids "$IDS" --require-prompt-ids \
  --base "$RUN/lane-public-before-16x32" "$RUN/lane-public-after-16x32" --native "$m"
```

Use mixed versus ordinary to estimate the effect of changing the mask. Compare each against fresh v3 to decide which checkpoint merits another run. Inspect the paired intervals, public speed drift, and the counts of repeated public outputs and verification counts. If a gain is comparable to timing drift, repeat with the native order reversed. Check task quality against direct decoding before promoting a checkpoint.

The original six speed comparisons reproduce using family order, reported as `legacy-family-index`. The public passes ran at 245.24 and 245.26 tokens/s and repeated the same outputs and round counts on 200/200 rows under that alignment. Historical rows lack individual prompt IDs. New measurements and historical measurements must be analyzed separately.

#### Mixed sampling on 200 prompts

The public drafter, fresh v3, ordinary continuation, mixed continuation and public drafter ran consecutively on one RTX PRO 6000 Blackwell Server Edition. Public throughput was 235.53 tokens/s before and 235.76 after. Under request-ID pairing the two public passes reproduced 200/200 output streams and 200/200 verification counts. Every lane produced 51,200 tokens. [Speed, per-topic measurements, paired intervals and checkpoint hashes](mixed25-speed.json)

| Drafter | Output tokens/s | Speed relative to public | Tokens per verification | Verification rounds |
| --- | ---: | ---: | ---: | ---: |
| Public DFlash2, pooled | 235.65 | 100.00% | 5.70 | 8,982 |
| Fresh v3 parent | 191.51 | 81.27% | 4.57 | 11,197 |
| Ordinary block starts | 190.86 | 80.99% | 4.55 | 11,247 |
| 25% forced early misses | 188.03 | 79.79% | 4.49 | 11,400 |

The mixed arm measured 1.48% below ordinary sampling (paired 95% interval −3.60% to +0.79%) and 1.82% below fresh v3 (−4.04% to +0.47%). Ordinary sampling measured 0.34% below fresh v3 (−2.64% to +2.00%). All three intervals include parity. The mixed arm needed 203 more verification rounds than fresh v3. Both spent about 23.9 ms per round. The intervals describe variability across prompts for these checkpoints and this host.

Keep fresh v3 as the native reference. Forcing one quarter of starts onto previous misses provided no demonstrated speed benefit at this training budget. Both arms remain below the 95% speed target. This single-seed study leaves training-data scale, backbone changes and downstream task quality unresolved.
