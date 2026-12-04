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

Compare the trained arms on the frozen 24 diagnostic prompts with the 16×32 tree. Read `ends_outside_candidates_first_three` from `tendem_round_ends.py` for chat and code (fraction of all scorable rounds), alongside math and tokens per verify. Use separate untraced 200-prompt passes for paired throughput. Check task quality against direct decoding before promoting a checkpoint. Training and serving results for these two experimental arms are pending.
