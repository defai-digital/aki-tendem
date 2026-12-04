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
