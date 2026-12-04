# Native drafter follow-up

A native drafter starts from randomly initialized draft weights. N18K42 reached 78.2% of public DFlash2 throughput on 200 release prompts. A different training recipe, N60K42, reached 63.5% (95% interval 61.6–65.4%). Both the data and optimizer settings changed between those runs. The project speed target is 95%. [N60K42 gate](n60-release.json)

We continued N18K42 on 2,048 previously seen examples and on 2,048 fresh examples. Both arms started from the same weights and optimizer settings, trained with seed 42 and completed 64 updates. Each had 1,536 chat and 512 math examples matched across arms by source, user-turn count and conversation-length bin. The 24 diagnostic prompts comprised eight each of code, math and chat. The benchmark ran one request at a time on one RTX PRO 6000 Blackwell Server Edition with a 16-token block and 32-node tree.

| Drafter | Tokens/s | Speed relative to parent | 95% paired interval |
| --- | ---: | ---: | ---: |
| Original N18K42, measured before and after | 209.19 | 1.000 | |
| Continued on seen data | 210.02 | 1.004 | 0.973–1.041 |
| Continued on fresh data | 220.90 | 1.056 | 0.985–1.133 |

Fresh versus seen was 1.052 (0.988–1.123). Both intervals against the parent include parity. The run ended at the diagnostic screen. Qualification of the fresh checkpoint against public DFlash2 on 200 prompts and task quality remains open. [Against parent](against-parent.json) · [Fresh versus seen](fresh-vs-seen.json) · [Per-launch counts](verification.json)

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
