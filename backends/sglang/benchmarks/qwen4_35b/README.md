# Qwen4-35B ranked readout on CUDA

This research overlay applies the 2 MiB BF16 projection from AX Tendem v0.2.15 to the public Qwen4-35B-A3B DFlash2 drafter. The target uses the AX Quant NVFP4 expert pack with a BF16 output head. Only the routed experts are NVFP4, and they are weight-only. SGLang serves them with its FP4 Marlin MoE runner on every route. Every other target layer is BF16, so `--fp4-gemm-backend` has no effect on this target. The harness fails a launch whose log does not show that expert scheme. The supported experiment serves one greedy request at a time on one CUDA GPU, with seven proposed tokens per round and 16 candidates per position.

The projection scores the full vocabulary at rank 512. Each of the seven positions nominates 1,024 IDs. The readout sorts all 7,168 IDs, masks duplicate entries and rescores the shared pool with the original target head. Keeping the tensor dimensions fixed allows CUDA graph replay. DFlash2 applies its usual unary score transform and learned transition selector. The target still verifies the proposals. The public control uses SGLang's original candidate computation.

## FP8 and W4A16 on the stable target

On the same RTX PRO 6000, a fixed reduction order in the target hyperconnection let all four speculative routes repeat their output tokens across two separate captures on 60 prompts. Tendem's FP8 nomination increased throughput over the two resident public DFlash2 copies by **2.61–3.00% at natural stopping** and **4.68–4.79% at fixed length**. The study includes separate one-drafter-per-server comparisons, direct decoding, task scores, a blinded language check, and a W4A16 conversion of the drafter MLPs. [Results and reproduction](stable/README.md#fp8-nomination-on-a-repeatable-target)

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

Use the `validation` split from `mlp-calibration.json` and `mlp-multilingual-calibration.json` with the MLX capture procedure. In the trace directory, name their raw BF16 files `ordinary.bf16` and `multilingual.bf16`. Save each capture receipt's `rounds` array in the corresponding `ordinary-rounds.json` and `multilingual-rounds.json`. For recall, the profiler selects up to eight rounds uniformly spaced within each prompt and weights prompts equally. Every prompt needs at least one round. The current profiler times all sampled states, with at least 90 ten-replay CUDA event measurements per implementation. The published median used 90 measurements cycling through the last sampled state of each prompt. [MLX capture code](../../../mlx/benchmarks/qwen4-35b/fit_ranked_head.py)

```sh
python "$BENCH/profile_head.py" --target "$TARGET" --basis "$BASIS" --traces "$TRACES"
```

## Same-server CUDA crossover

A single SGLang process held the same target and public draft backbone throughout each panel. Four independently captured draft graphs selected the original DFlash2 head, the learned rank-512 head, a compact 67,258-row head, or a second copy of the original head. All used the same verification and sampling path. The 24-prompt confirmation and 36-prompt holdout are disjoint and use their existing frozen token IDs. Throughput includes prefill and localhost HTTP time at batch size one. The 95% intervals resample complete prompts within domains, with 20,000 draws, conditional on this host and server configuration.

| Natural stop, six orders per prompt | Public DFlash2 | Ranked Tendem | Compact | Ranked gain vs public (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| 24 prompts | 287.01 | 298.73 | 283.93 | +4.08% (+1.76%, +6.54%) |
| 36 prompts | 279.96 | 284.99 | 278.90 | +1.80% (+0.38%, +3.22%) |

These runs checked graph capture and first use. A one-pass comparison between the two public copies gave −2.63% and −0.58% respectively, with both intervals crossing zero. The same prompt and pass produced identical ranked and public token streams in 36/144 and 61/216 pairs. Within those selected pairs, ranked gains were 1.32% and 1.89%. The matched subset covers 12 and 17 distinct prompts and is a diagnostic.

| Six natural-stop generations per prompt | Direct target | Public DFlash2 | Ranked Tendem |
| --- | ---: | ---: | ---: |
| 24 prompts, HumanEval / GSM8K / English count | 6/48 · 21/48 · 11/12 | 6/48 · 23/48 · 12/12 | 6/48 · 23/48 · 12/12 |
| 36 prompts, HumanEval / GSM8K / English count | 6/72 · 39/72 · 18/18 | 6/72 · 40/72 · 18/18 | 6/72 · 40/72 · 18/18 |

Repeats share the same questions. The code and math checks retain the original short caps. English checks cover only explicit item or sentence counts. Multilingual fluency and long-generation quality remain unmeasured. Ranked matched the separately generated direct token stream in 43/144 and 62/216 pairs, and public matched in 28/144 and 61/216.

### Fixed-length control

Each request emitted exactly 64 tokens, ignoring EOS. Each prompt used all four orders of a Williams design, rotating all four heads through each position and balancing preceding heads. The client checked each request's draft-graph acknowledgement. Post-EOS tokens contribute to timing only. The two public copies contribute equal numbers of observations to the pooled public control.

| Panel | Public | Public copy | Ranked Tendem | Ranked vs pooled public (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| 24 prompts | 240.42 | 238.16 | 244.65 | +2.24% (−0.65%, +5.15%) |
| 36 prompts | 241.42 | 239.15 | 247.20 | +2.88% (+1.71%, +4.05%) |

On the 36-prompt holdout, ranked averaged 3.366 output tokens per verification and 13.62 ms of end-to-end time per verification. The two public captures averaged 3.361 and 3.316 tokens and 13.92 and 13.87 ms. This separates the observed round count from round cost without attributing all elapsed time to a GPU kernel. The compact route averaged 242.67 tokens/s and its interval against pooled public included zero. [Per-panel results](paired/results.json) · [Raw measurements and trace instructions](https://github.com/defai-digital/ax-tendem/releases/download/v0.2.17/qwen4-35b-paired-evidence.tar.gz)

A fresh server running the packaged harness repeated the fixed-length 36-prompt panel. Ranked served 243.94 tokens/s. The two public graphs served 238.62 and 242.61. The pooled comparison was +1.39% (95% interval -1.18% to +3.80%).

### Greedy repeatability on the target

Six identical direct requests were each replayed three times. Explicit greedy sampling parameters and seed, serial scheduling, disabling decode graphs, and disabling the Marlin atomic-add option individually left differences. SGLang's full deterministic mode stopped at the unsupported graph-safe QSA top-k path on this GPU.

Forward hooks then captured **all prefill positions** at the first layer's expert module. For each of the six prompts, input activations, router logits, selected expert IDs and routing weights were bitwise equal across all three runs. The expert output changed in both repeats for every prompt. Maximum absolute output differences by prompt ranged from 0.001953125 to 0.0078125. This isolates one source of numerical variation inside the target's expert call before any new token is chosen. A follow-up localized one cause to the order of the routed token rows entering the Marlin GEMMs. Canonical ordering stabilized the recorded expert output and the initial top-five log probabilities. Later generated tokens could still differ. [Kernel replay and serving checks](stable/README.md) A separate last-position-only trace first detected the difference one layer later for one prompt. [All-position comparisons](paired/expert-inputs.json)

### Reproduce the crossover

After applying the readout patch above, apply the optional paired-graph patch to the same SGLang checkout. Use a new output directory for each run. Repeat with the 36-prompt `ranked-head-holdout.json` plan. Natural stopping and fixed length use separate runs. The published fixed-length experiment warmed and evaluated the two panels consecutively in one server. The command below runs the selected panel in a fresh server.

```sh
git -C "$SGLANG_SRC" apply "$BENCH/paired/paired-graphs.patch"
SHORTLIST="$BENCH/../../../mlx/benchmarks/qwen4-35b/tendem-multilingual-shortlist.json"
python "$BENCH/panel.py" --target "$TARGET" --parent "$DRAFT" --basis "$BASIS" \
  --plan "$PLAN" --paired-shortlist "$SHORTLIST" --output ./natural
python "$BENCH/paired/analyze.py" ./natural/ranked-paired.json ./natural/stock-null.json "$PLAN"
python "$BENCH/paired/score_repeats.py" --target "$TARGET" --engine "$ENGINE" \
  --plan "$PLAN" --direct ./natural/direct-paired.json --speculative ./natural/ranked-paired.json \
  --humaneval "$HUMANEVAL" --gsm8k "$GSM8K" \
  --image sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
python "$BENCH/panel.py" --target "$TARGET" --parent "$DRAFT" --basis "$BASIS" \
  --plan "$PLAN" --paired-shortlist "$SHORTLIST" --fixed-length-control --output ./fixed
python "$BENCH/paired/analyze_fixed.py" ./fixed/ranked-fixed.json "$PLAN"
```

## Short-context QSA crossover

The target's sparse attention normally scores compressed groups of four tokens and selects up to 512 groups. With the server limited to 1,024 tokens and DFlash verifying eight positions, every visible group fits. An optional CUDA patch emits the same ordered group IDs and padding, then uses the original expansion routine for partial groups. It skips the indexer's projections and private compression writes. Attention still reads and writes the ordinary target KV cache. The switch checks the server configuration at startup. The experiment uses one request, one GPU, greedy decoding and disabled prefix caching. [Patch](bounded/bounded-qsa.patch)

| Panel and stopping rule | Original DFlash2 | Original target + ranked | Bounded target + DFlash2 | Bounded target + ranked | Last vs first (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 36 prompts, natural | 270.00 | 283.82 | 284.91 | 288.08 | +6.70% (+3.19%, +11.47%) |
| 36 prompts, fixed 64 | 242.54 | 247.16 | 241.67 | 249.05 | +2.68% (+0.02%, +5.35%) |
| 24 prompts, natural | 300.25 | 297.11 | 302.56 | 307.10 | +2.28% (−0.29%, +4.83%) |
| 24 prompts, fixed 64 | 240.91 | 247.83 | 257.00 | 251.10 | +4.23% (−0.30%, +8.25%) |

Values are output tokens per second including prefill and localhost HTTP time. Launch order was original, bounded, bounded, original. Both heads ran on each target in alternating order, reversed across launches. The independent direct runs gained 1.34%–1.56% across the four comparisons. On the bounded target, ranked gained 1.11% on the 36 natural prompts (−3.33%, +5.62%) and lost 2.30% on the 24 fixed prompts (−4.27%, −0.43%). The evidence supports a configuration win on the 36-prompt panel. It leaves the contribution of the learned head uncertain. Prompt bootstrap intervals condition on this GPU and these launches. [All effects, launch splits and task checks](bounded/results.json)

On the 36 natural prompts, ranked with bounded QSA passed 1/12 coding, 7/12 math and 3/3 English count checks on both launches. Direct passed 1/12, 6/12 and 3/3. On the 24 natural prompts, the bounded ranked runs passed 1/8 then 0/8 coding, 3/8 math and 2/2 English count checks. Direct passed 1/8, 4/8 and 2/2. Full token agreement with direct occurred on 17/72 and 11/48 bounded ranked responses respectively. Multilingual answer quality was unscored.

Apply the patch to the pinned SGLang tree described above. Keep both paired draft graphs available and pass their pinned artifacts to the runner. The default serving route uses the original indexer. Shadow mode uses `AX_TENDEM_BOUNDED_QSA=shadow` and asserts identical tensor shapes, dtypes and index values on the GPU. The measurement used the same arithmetic before adding stricter startup guards and the startup marker.

```sh
git -C "$SGLANG" apply "$BENCH/bounded/bounded-qsa.patch"
python "$BENCH/bounded/crossover.py" --target "$TARGET" --parent "$DRAFT" \
  --basis "$BASIS" --paired-shortlist "$SHORTLIST" --output ./qsa-panel \
  --plans "$PLANS/ranked-head-confirmation.json" "$PLANS/ranked-head-holdout.json"
python "$BENCH/bounded/analyze.py" ./qsa-panel \
  "$PLANS/ranked-head-confirmation.json" "$PLANS/ranked-head-holdout.json"
```

The scorer takes the same pinned image, datasets, tokenizer and engine as the paired-graph study. Run it with `bounded/quality.py --help` for the complete arguments.

On the release patch, shadow mode also passed 12 prompt lengths from 1 to 1,015 on both the public DFlash2 graph and eager direct decoding. Inputs straddled 4-token compression groups and 64-token pages, with requests ending up to one token below the server limit. Natural EOS ended some requests before their eight-token limit.

### Fixed-order hyper-connection reduction on SM120

On six identical histories with the ordered Marlin target, 10 of 12 first singleton comparisons first diverged at an attention or MLP input. The Qwen4 hyper-connection mix feeds these inputs. Its persistent CUDA kernel accumulates the down-projection partials with floating-point atomics. We replaced that operation with one private partial per input chunk and a fixed reduction before the existing SiLU, up-projection and branch gates. The change applies to contiguous BF16 rows of the studied SM120 shape. [Kernel](stable/stable_hc.py) · [Opt-in integration](stable/stable-hc.patch)

With the same ordered expert routing and real histories, every recorded layer matched in 12/12 first singleton comparisons, up from 2/12. At a four-token limit all six direct requests and both speculative routes reproduced their streams across three repeats. Each speculative route matched direct on 18/18 responses. The first singleton comparison used eager direct execution. The speculative checks used CUDA graphs. These small checks isolate a source of target drift. They establish repeatability only on the tested histories.

With actual layer-zero weights and seeded synthetic inputs, the replacement took 8.22 µs at 1, 8 and 16 rows, compared with 10.26–10.28 µs for stock. At 16 rows, 33 stock output elements varied across 80 graph replays. The ordered implementation repeated exactly at all three shapes. At 16 rows both implementations had a maximum absolute error of 0.001953125 against a float32 composition with the BF16 activation boundary. [Kernel and live diagnostics](stable/hc-results.json)

Apply the existing ordered Marlin overlay and the HC patch to the pinned runtime. Put the directory holding `stable_hc.py` on the worker's Python path and set `AX_TENDEM_STABLE_HC=1` for serving. `stable/profile_hc.py --target "$TARGET"` compares the original path and the ordered kernel directly. Leave the HC switch unset for that comparison.
