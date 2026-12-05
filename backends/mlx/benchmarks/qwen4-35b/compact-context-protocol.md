# Compact MTP text context diagnostic

Measure how much of the Qwen4 compact MTP speed survives when the prompt takes longer to process. The released inference command admits at most 512 total tokens and 128 generated tokens. A separate M2 Ultra benchmark build admits text requests up to 2,048 total tokens. The pinned target config declares 1,048,576 positions. All other input limits, media handling, weights, verifier and stopping rules use the released settings.

The frozen nine-request panel has SHA-256 `6a9d3a6691b91447174c7ca091326cc09340ab62b6b81a152dffe4a6a3932fc4`. It has three synthetic identifier retrieval tasks per length: a code test log, tool-call results and a Traditional Chinese handoff log. The question asks for a record one third into each log. The actual input lengths are 369–379, 874–891 and 1,898–1,913 tokens. Every request has a 32-token output budget and uses natural greedy stopping. Compare the trimmed full answer with the exact requested identifier.

1. Establish direct token equality between the release-equivalent build and the extended executable on all three short inputs. At one input per length, force acceptance and rejection and compare the full logits, resumed logits and cache arrays to singleton execution. Stop on a mismatch.
2. Run direct, public DFlash2, released AX affine8 and the published compact model with the 36-layer verifier schedule. Warm each fresh process, then reverse both process and request order. Check both compact streams against direct on every request. Record output tokens, total request latency including prefill, latency per length, acceptance and answer accuracy per route.
3. Report the nine observations as a bounded diagnostic. Their shared templates and small sample sizes cannot establish long-context serving speed, general retrieval quality or platform-wide default eligibility.

## Released 560 MB affine4 MTP on the same requests

A follow-up used the v0.3.16 full-width native checkpoint. On one M2 Ultra, both direct and native returned the historical 46 tokens and all nine correct identifiers on both passes. The mean request times below include prefill and average both launches. These requests produced only 5–6 output tokens each.

| Input tokens | Direct mean request latency | Native affine4 mean request latency |
| --- | ---: | ---: |
| 369–379 | 467 ms | 484 ms |
| 874–891 | 843 ms | 855 ms |
| 1,898–1,913 | 1,651 ms | 1,685 ms |

Direct was faster at all three lengths on this panel. Each length includes one code log, one tool log and one Chinese handoff with a short identifier answer. These measurements do not establish a routing threshold for longer answers or other hosts. The wider context limit is enabled only in the research build. [Token IDs, per-request latencies and grades](native512-context-results.json)

To reproduce, apply the context overlay to the [native precision research checkout](mtp-mixed-experts.md#reproduce), enable its Cargo feature and run the paired benchmark. The runner checks the frozen prompt digest, historical token streams, exact retrieval answers, both launches per arm, matching direct and native outputs at the 2,048-token limit and direct rejection at 2,049.

```sh
git -C "$ENGINE" apply "$BENCH/compact-context.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx \
  --features qwen4-context-probe --bin qwen4_expert_precision)
python "$BENCH/native512_context.py" --engine "$BINS/qwen4_expert_precision" \
  --target "$TARGET" --four "$PACKED4" --output "$WORK/native512-context"
```
