# Qwen4-35B ranked readout on CUDA

This research overlay applies the 2 MiB BF16 projection from AX Tendem v0.2.15 to the public Qwen4-35B-A3B DFlash2 drafter. The target uses the AX Quant NVFP4 expert pack with a BF16 output head. Only the routed experts are NVFP4, and they are weight-only. SGLang serves them with its FP4 Marlin MoE runner on every route. Every other target layer is BF16, so `--fp4-gemm-backend` has no effect on this target. The harness fails a launch whose log does not show that expert scheme. The supported experiment serves one greedy request at a time on one CUDA GPU, with seven proposed tokens per round and 16 candidates per position.

The projection scores the full vocabulary at rank 512. Each of the seven positions nominates 1,024 IDs. The readout sorts all 7,168 IDs, masks duplicate entries and rescores the shared pool with the original target head. Keeping the tensor dimensions fixed allows CUDA graph replay. DFlash2 applies its usual unary score transform and learned transition selector. The target still verifies the proposals. The public control uses SGLang's original candidate computation.

## RTX PRO 6000 Blackwell result

| Serving route | First launch, tokens/s | Second launch, tokens/s | Combined tokens/s | Verification rounds by launch |
| --- | ---: | ---: | ---: | --- |
| Direct target | 154.71 | | 154.71 | |
| Public DFlash2 | 277.91 | 288.02 | **283.00** | 500, 552 |
| Tendem ranked readout | 254.45 | 291.57 | **271.67** | 533, 541 |

Tendem served 4.00% fewer tokens/s than the public drafter overall on these 24 requests. The paired prompt bootstrap interval was −7.42% to −0.20%, conditional on these launches. The faster route flipped between passes. Both speculative routes beat direct decoding. The experts ran on the FP4 Marlin MoE kernel. PyTorch was 2.14.1+cu130, the toolkit was 13.2.86 and the NVIDIA driver was 595.112.07. All 33 target shards matched their manifest hashes. [Per-request measurements and task checks](results.json)

The task checks below are scored by `score.py`. Under the short output caps, direct passed 1/8 HumanEval and 3/8 GSM8K checks. Tendem passed 2/8 then 1/8 HumanEval and 3/8 GSM8K on both launches. Public DFlash2 passed 1/8 then 0/8 HumanEval and 5/8 then 3/8 GSM8K. All five launches listed three actions and produced two sentences on the two English chat instructions that specify a count. Multilingual fluency was not scored.

Each speculative route reproduced its own previous token stream on only 6/24 requests. Against direct decoding, public DFlash2 matched 5/24 and 6/24 outputs, and Tendem matched 8/24 and 6/24. A separate direct pilot with fewer warmups matched the measured direct output on 7/24. Requests, seeds and greedy settings were fixed. Different output trajectories therefore contribute to this comparison. These results do not establish a repeatable CUDA advantage for the learned head or isolate a training effect. The release includes raw token IDs, timing and per-request verification counters. [Measurement archive](https://github.com/defai-digital/ax-tendem/releases/download/v0.2.16/qwen4-35b-cuda-panel.tar.gz)

## Reproduce the serving comparison

Use the SGLang Qwen4 image source at revision `cd1dc2840977f9a39c731442f09fcee9cabd2225`. The matching image layer is `sha256:6089b8ec08f1aca52a7f7ca842a05feb8d98386fcb05112b8ba6ca6b7f292ab9`. Apply the patch to the source imported by the server. An editable install of the patched checkout works. The pinned target, drafter and tokenizer are checked before the benchmark. The readout verifies the released basis when it first attaches. [Image source notes](../../../mlx/benchmarks/qwen4-35b/README.md#execution-path-reviewed) · [RadixArk drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) · [Learned readout weights](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.15)

The readout builds a 245 MiB BF16 table on the first draft call, after SGLang has reserved `--mem-fraction-static` (0.83) for weights and KV cache. The table therefore comes from the remaining headroom, about 15 GB on the 96 GB card. The static pool is the same on every route. The readout stops with an error if less than twice the table's size is free.

From the AX Tendem checkout, set `SGLANG_SRC` to that SGLang checkout, `TARGET` to the matching AX Quant target directory, `DRAFT` to the RadixArk snapshot, and `BASIS` to the released safetensors file. Run with the Python interpreter that imports the patched SGLang. The harness launches and stops its own local servers. Use an unused port and a new output directory. The harness refuses a port that already has a server. It stops every process of a server before the next route starts. It also records the GPU, driver, PyTorch, SGLang and source revision in `runtime.json`.

```sh
BENCH="$PWD/backends/sglang/benchmarks/qwen4_35b"
PLAN="$PWD/backends/mlx/benchmarks/qwen4-35b/ranked-head-confirmation.json"
git -C "$SGLANG_SRC" apply --check "$BENCH/ranked-head.patch"
git -C "$SGLANG_SRC" apply "$BENCH/ranked-head.patch"
python "$BENCH/panel.py" --target "$TARGET" --parent "$DRAFT" --basis "$BASIS" \
  --plan "$PLAN" --output ./cuda-panel
```

The task checks need Docker, the pinned Python image `sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016` and an interpreter with `transformers` and `pyarrow`. Generated HumanEval code runs in that image without network access. Set `HUMANEVAL` and `GSM8K` to the pinned parquet test files that `projection_quality.py` checks. Set `ENGINE` to the patched `python/sglang/srt/models/dflash.py`. `TARGET` can be the full target directory or any copy holding its `model.safetensors.index.json` and tokenizer. `--pilot` adds the agreement count for a separate direct launch, if you ran one.

```sh
python "$BENCH/score.py" ./cuda-panel "$PLAN" --target "$TARGET" --engine "$ENGINE" \
  --humaneval "$HUMANEVAL" --gsm8k "$GSM8K" \
  --image sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 \
  > ./cuda-panel/quality.json
python "$BENCH/summarize.py" ./cuda-panel "$PLAN" --quality ./cuda-panel/quality.json \
  > ./cuda-panel/summary.json
```

Rerunning `score.py` on the archived launches reproduces every HumanEval, GSM8K and chat count check in `results.json`.

The comparison uses the frozen 24-request MLX confirmation panel as a CUDA holdout. There are eight HumanEval, eight GSM8K, four English chat and four multilingual requests. Output limits are 96 or 128 tokens. Each launch runs three short warmups and the whole panel once before timing. Stock and Tendem run in A–B–B–A order. Each reported throughput divides all generated tokens by elapsed localhost HTTP time, including prefill and verification. The paired interval resamples prompts 20,000 times within domains, keeping both launches of each prompt together. Run-to-run variation is reported separately. The study does not test continuous batching, sampling or serving multiple simultaneous requests.

## Profile the candidate head

The head-only replay uses public-drafter hidden states recorded on MLX. It runs all heads on the same CUDA input and includes SGLang's pinned `candidate_topk` implementation as the control. A third offline variant uses SGLang's radix top-k for low-rank nomination. Only the regular Tendem implementation was measured end to end.

The stock head took 0.705 ms per block, Tendem took 0.396 ms and the offline radix-nomination variant took 0.385 ms. Tendem recovered 99.34% of the public top-16 candidate IDs on the ordinary traces and 99.27% on multilingual traces. The public top-1 was in the nomination pool at every sampled slot. All seven top-16 sets matched together on 46.88% and 45.83% of sampled blocks respectively. Score ties can change which IDs enter the top 16. The head-only saving did not yield a serving speedup in this panel. [CUDA graph timings and recall](head-profile.json)

Use the `validation` split from `mlp-calibration.json` and `mlp-multilingual-calibration.json` with the MLX capture procedure. In the trace directory, name their raw BF16 files `ordinary.bf16` and `multilingual.bf16`. Save each capture receipt's `rounds` array in the corresponding `ordinary-rounds.json` and `multilingual-rounds.json`. For recall, the profiler selects up to eight rounds uniformly spaced within each prompt and weights prompts equally. Every prompt needs at least one round. The latency figure is the median of 90 ten-replay CUDA event measurements per implementation. The current profiler cycles through all sampled states. The published timings cycled through the last sampled state of each prompt. [MLX capture code](../../../mlx/benchmarks/qwen4-35b/fit_ranked_head.py)

```sh
python "$BENCH/profile_head.py" --target "$TARGET" --basis "$BASIS" --traces "$TRACES"
```
