# Qwen4-35B independent drafter experiments

The first independent baseline uses Qwen's native MTP module and the deployed quantized target. It can run from the target pack alone on the benchmark CUDA and MLX paths. Neither runtime loads a DFlash2 checkpoint for this route. The compact student and the independently initialized feature-conditioned student still need training and serving evaluation. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) · [Recorded measurements](native-mtp-results.json)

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

## CUDA correctness before speed

On the RTX PRO 6000, all three native routes loaded the Qwen target and its native MTP class from the same AXQ pack. We forced 64 output tokens on each of the 16 prompts. The server reported the following verification counters.

| Proposed chain length | Verification rounds | Accepted / proposed | Full streams matching direct |
| ---: | ---: | ---: | ---: |
| 1 | 548 | 464 / 548 | 6/16 |
| 2 | 442 | 572 / 884 | 8/16 |
| 4 | 405 | 623 / 1,620 | 7/16 |

For each route we located its first disagreement on each changed request, then replayed the identical direct token history ending at the disagreement and one token earlier. The union yielded 38 labeled probes per route. Each route matched fresh direct decoding on **38/38 first tokens**. Over the four output tokens, the matches fell to **25/38, 23/38 and 21/38** respectively. At the original disagreement offsets, even fresh direct prefill reproduced the original incremental direct token only 3/10, 3/8 and 5/9 times for the three selected subsets. The probes establish execution-path sensitivity. They do not isolate one faulty kernel or prove a near-tie explanation. The shorter chains also generated more verification rounds. These untimed diagnostics cannot rank serving speed.

From the CUDA benchmark directory run `stable/native_prefix.py --target "$TARGET" --plan "$PLAN" --output ./native64`, then the same command with `--initial ./native64 --output ./prefix`. Set `PLAN` to the pinned 16-request Evolution panel. This uses the stable CUDA target setup from the parent benchmark. The separate `stable/native_mtp.py` timing runner accepts direct and MTP alone, or adds the public and W4A16+FP8 controls when all three comparison artifacts are supplied.

## Two student prototypes

1. **Compact MTP.** Freeze the deployment target and use native MTP as teacher. Begin with single proposals and one compact student. Measure the bytes and latency of feature fusion, expert layers and the shared readout independently. Compare teacher-forced and student-induced prefixes with matched training and teacher-generation budgets. Re-evaluate the actual history after every mismatch before assigning a teacher target. Use direct greedy agreement, accepted prefixes, request latency and peak memory to decide whether to test two and four steps.
2. **Feature-conditioned student.** Start with independent weights, the last verified token embedding and features the target already exposes at that prefix. Begin with the final target features. Compare an additional intermediate layer only after measuring the cost of exporting it. Keep the readout, teacher, data split and GPU-hour budget matched to the compact MTP study. Evaluate short chains before tree verification. Multi-level feature fusion, recurrent drafting and multi-step training have prior art. Attribute any AX contribution to an ablation on the deployed quantized target. [EAGLE-3](https://arxiv.org/abs/2503.01840) · [Apple ReDrafter](https://machinelearning.apple.com/research/recurrent-drafter)

Select checkpoints using committed tokens divided by total elapsed time. Track data generation, training and hyperparameter search separately. Hold out problem families, translations and tool workflows. Log teacher probability outside any shortlist. For deployment, compare direct, public DFlash2, opt-in Tendem and the independent student on the same target. Keep the existing per-platform quality, speed, long-context, concurrency and fallback gates. [Qualification protocol](evolution-protocol.md)
