# Repeatability of NVFP4 expert routing on Qwen4-35B

The RTX PRO 6000 measurements in v0.2.17 localized variation to the first target expert layer with equal input activations, router scores, expert IDs and weights at all prefill positions. This experiment reuses the actual packed layer-zero weights and six recorded routing payloads from that run. Stock alignment assigns flattened (token, slot) indices to padded expert blocks. The order of indices inside an expert can change between calls. The two Marlin matrix multiplications consume this alignment and write their results back by route index.

With eight calls per input, all 42 comparisons to the first call changed the live row order and the expert output under the stock settings. The block expert IDs stayed the same. Reusing the exact alignment arrays from the first call made both GEMMs, the activation and the combined expert output repeat. Disabling atomic additions on both GEMMs while rebuilding the stock alignment still produced unequal combined outputs in 27/42 comparisons in the initial instrumented replay. In a second run using the packaged replay script, the stock combined outputs differed in 39/42 comparisons. The full-sort reference and the Triton implementation each had zero differences in 42 comparisons, and their expert outputs matched bit for bit on all six inputs. These counts describe one layer and these six inputs.

The optional Triton kernel writes ascending original route indices inside each expert's existing range. It retains upstream block labels, activation and weight lookup by original index, the inactive prefix, the two published size words and the trailing padding. The existing pinned small-input path already writes stable rows for at most 64 pairs when the expert count exceeds its small-batch threshold. A CPU reference checked 450 GPU alignments across ten sizes, five block widths and three routing distributions. The largest test had 16,384 routes. The reference included filtered routes, empty experts and partially filled blocks.

## Serving repeatability

Six frozen requests (two code, two math and two chat) each ran three times with greedy sampling and a 48-token cap on each lane. The table counts prompts with *one identical complete token stream across all three passes*. Each column has six distinct prompts. The stock direct control in the first row also collected a one-time packed-weight capture.

| Target control | Direct | Public DFlash2 | Ranked Tendem |
| --- | ---: | ---: | ---: |
| Stock alignment, capture run | 0/6 |  |  |
| Canonical full sort | 5/6 | 3/6 | 3/6 |
| Canonical Triton | 2/6 | 2/6 | 4/6 |
| Canonical Triton, ordered GEMM reductions | 2/6 | 3/6 | 5/6 |

The initial five reported token IDs and log probabilities varied on all six stock direct prompts. All three canonical controls repeated those initial five IDs and probabilities on every prompt and lane. Later tokens could still differ. With canonical Triton and ordered reductions, ranked equaled the corresponding direct answer on 9/18 samples, public on 8/18. The full-sort and Triton implementations produced the same layer-zero expert output in offline replay. Their individual serving launches above do not establish a speed or stability ranking between them.

## 24-prompt comparison with canonical routing and ordered reductions

On the frozen CUDA confirmation panel, six interleaved orders per prompt measured public DFlash2 at **293.11 tokens/s** and ranked Tendem at **293.74**. The ranked gain was +0.21% with a domain-stratified prompt-bootstrap 95% interval of −2.65% to +2.94%. Compact measured 283.47 tokens/s. The target switches were active for every serving lane. Six new direct generations per prompt supplied the quality control.

| Natural-stop metric | Direct | Public DFlash2 | Ranked Tendem |
| --- | ---: | ---: | ---: |
| Same complete output in all six passes | 6/24 | 9/24 | 7/24 |
| Exact matches to same-pass direct | | 60/144 | 61/144 |
| Executable HumanEval | 6/48 | 6/48 | 6/48 |
| GSM8K final number | 15/48 | 17/48 | 17/48 |
| English item or sentence count | 12/12 | 12/12 | 12/12 |

In the earlier stock-target launches, the same-output counts were 3/24, 2/24 and 3/24 for direct, public and ranked. Public and ranked had 28/144 and 43/144 matches to direct. The earlier ranked gain over public was +4.08% on this panel. Independent target launches, different trajectories and variation in direct math scores limit attribution across experiments. The paired result on the modified target leaves its ranked-head speed advantage unresolved. Both target switches remain experimental. [Measurement summary](results.json)

### Cost of the target-side control

On identical inputs of 33 to 278 tokens, an isolated graph replay of the first expert layer took 0.150–0.292 ms with stock routing. The explicit canonical kernel added 0.063–0.109 ms per layer call across the six shapes. Enabling ordered reductions as well added 0.063–0.115 ms over stock. Timing used all six orders of the three implementations, eighteen samples per arm per shape and twenty replays per sample. The explicit second pass over the aligned rows has a measurable cost. These layer times exclude the rest of the target and any HTTP work.

### First decode step after matching prefill

An eager direct replay hashed all available rows at the embedding, selected attention and MoE hooks, and block outputs. All recorded prefill values matched on 12/12 repeat comparisons across six prompts. On the first singleton decode step, all six prompts still had identical token histories. Eight of twelve comparisons already had a differing activation. Depending on the comparison, the first differing hook was a linear-attention output, an MoE gate or an expert output. These hook locations bound the divergence and do not identify a single kernel. CUDA graph replay was disabled for this probe.

A separate eager run read the active GDN cache slot on entry to the first singleton step before the layer updated it. Across six prompts, 30 GDN layers and two repeats against the first pass, the stored convolution state matched in **360/360** comparisons and the temporal state matched in **360/360**. The incoming QKVZ projection differed in 62/360 comparisons and the BA projection in 61/360. The measured state at this boundary is repeatable. The earliest operation changing a singleton activation remains open. [Raw requests, kernel timings and both eager traces](https://github.com/defai-digital/ax-tendem/releases/download/v0.2.18/qwen4-35b-marlin-evidence.tar.gz)

## Reproduce

Use the pinned SGLang source, target, CUDA environment, public drafter, ranked basis and prompt plans from the parent benchmark. Set `STUDY` to this directory's absolute path. The overlay is experimental and limited to non-EP NVFP4 Marlin on the tested single-request setup. Run the kernel test with the Python environment that imports that SGLang build.

```sh
git -C "$SGLANG_SRC" apply --check "$STUDY/stable-marlin.patch"
git -C "$SGLANG_SRC" apply "$STUDY/stable-marlin.patch"
export PYTHONPATH="$STUDY${PYTHONPATH:+:$PYTHONPATH}"
python "$STUDY/check_alignment.py"
export AX_TENDEM_STABLE_NVFP4_ROUTES=1
export AX_TENDEM_ORDERED_NVFP4_REDUCE=1
```

The first switch enables canonical route ordering. The second independently disables Marlin atomic addition for NVFP4, including singleton decode. Set these before starting the server. Use the parent benchmark's same-server crossover commands with these variables to evaluate the public and learned draft heads on this target configuration. The study keeps target arithmetic identical across competing heads.

For the offline replay, use the expert input directory produced by the v0.2.17 trace procedure. To capture the layer's packed weights on the same build, start a separate diagnostic direct server after applying `capture-weights.patch` to the pinned runner. Set `AX_TENDEM_CAPTURE_INPUTS` to the full path of the expert input directory and `AX_TENDEM_CAPTURE_WEIGHTS` to a new local file path. Send the six original prompt token sequences. The helper saves the effective arguments once, on a matching eager prefill. These arguments include model weights and stay on the measurement host. Remove that capture patch and unset both capture switches before measurement. For offline replay, also unset both target arithmetic switches to start from stock alignment.

```sh
python "$STUDY/replay_stages.py" "$WEIGHT_CAPTURE" "$EXPERT_INPUTS" > replay.json
```

The replay records the row and expert order consumed by the GEMMs, the gate/up projection, the gated activation, the down projection and the final expert output. It compares stock and fixed alignments, GEMM atomic flags, a full-sort reference and the Triton implementation on the same inputs. The copies and synchronizations in this diagnostic preclude latency claims.

## FP8 nomination on a repeatable target

On one RTX PRO 6000 Blackwell (SM120), Tendem used the public RadixArk drafter with its learned rank-512 readout. Only the first candidate search used FP8. All seven slots shared a pool of nominees, which the original BF16 head rescored. For each speculative launch, two independently captured public graphs, the BF16 learned head and the FP8 learned head shared the same target and server. A separate direct server ran each panel twice. Each route used canonical NVFP4 routing, ordered Marlin reductions and the fixed-order short-row hyperconnection. The bounded-QSA bypass was off.

| Frozen panel | Output limit | Public DFlash2, tokens/s | Tendem FP8, tokens/s | Gain over public (95% interval) | FP8 gain over learned BF16 |
| --- | --- | ---: | ---: | ---: | ---: |
| 24 prompts | Natural stopping | 292.39 | 300.01 | +2.61% (+2.13% to +3.02%) | +0.57% |
| 36 prompts | Natural stopping | 278.79 | 287.15 | +3.00% (+1.44% to +4.75%) | +0.51% |
| 24 prompts | Exactly 64 tokens | 239.45 | 250.91 | +4.79% (+3.32% to +6.84%) | +0.65% |
| 36 prompts | Exactly 64 tokens | 241.46 | 252.77 | +4.68% (+2.68% to +7.39%) | +0.70% |

Throughput is total output tokens divided by summed HTTP request time. The public column pools both public graphs and both launches. The FP8 head improved on each panel in each launch. Both frozen panels have been used in prior revisions. Intervals resample whole prompts within domains and are conditional on these launches. All 480 speculative output pairs matched across the two fresh launches. FP8 matched the learned BF16 head on all 240 requests across both launches and stopping policies. Against direct greedy decoding at natural stopping, FP8 matched 12/24 and 14/36 complete outputs per launch. Direct itself repeated all 60.

| Natural-stop task checks per launch | 24 prompts, FP8 / public / direct | 36 prompts, FP8 / public / direct |
| --- | --- | --- |
| Executable HumanEval | 1/8 · 1/8 · 1/8 | 1/12 · 1/12 · 1/12 |
| GSM8K final answer | 3/8 · 3/8 · 3/8 | 7/12 · 7/12 · 6/12 |
| English response count | 2/2 · 2/2 · 2/2 | 3/3 · 3/3 · 3/3 |

These short prompts cover batch-one greedy serving with a 1,024-token context. The chat score checks only specified English response counts. Host-to-host variation is unmeasured. The separate blinded language check below also scores intent and completeness. In the isolated candidate search and rerank, FP8 took 0.311–0.314 ms per block, BF16 took 0.395–0.396 ms and public took 0.705 ms. Rank 256 retained under 99% of the full head's top-16 IDs on the recorded calibration inputs. Rank 512 retained 99.27–99.34% and covered the top ID on every sampled slot. [Readout profile](../paired/fp8-profile.json) · [Serving metrics and task counts](serving-results.json) · [Raw requests and token IDs](https://github.com/defai-digital/ax-tendem/releases/download/v0.2.20/qwen4-35b-cuda-serving-evidence.tar.gz)

### One drafter per server

Four independent launches served Tendem FP8, public DFlash2, public DFlash2 and Tendem FP8. Each launch warmed its request shapes and served both panels in both stopping modes. This uses the ordinary SGLang inference path with one resident draft graph. The numbers below describe the same host, experimental target, batch size and context limit as the four-head experiment.

| Panel | Length | Public, tokens/s | Tendem FP8, tokens/s | Gain (95% interval) | Gain by launch pair |
| --- | --- | ---: | ---: | ---: | ---: |
| 24 | Natural | 275.60 | 294.96 | +7.02% (+4.06% to +9.75%) | +11.10%, +2.81% |
| 24 | 64 tokens | 224.61 | 245.23 | +9.18% (+6.61% to +11.57%) | +12.84%, +5.36% |
| 36 | Natural | 269.33 | 278.76 | +3.50% (+1.02% to +6.00%) | +3.81%, +3.18% |
| 36 | 64 tokens | 232.38 | 243.43 | +4.76% (+1.43% to +8.27%) | +5.08%, +4.41% |

Across the two configurations, 480/480 token streams matched the corresponding same-head, same-prompt outputs from the four-graph benchmark. The first standalone FP8 smoke also matched direct on 18/18 short requests. A prompt-bootstrap interval describes variation across prompts on this host. More independent hosts are required to estimate hardware and launch variability.

### Blinded language check

MiniMax M4, GLM 5.4 and Qwen4 Max independently scored the natural-stop answers to ten English chat and ten multilingual requests. Each judge saw 61 unique prompt–answer pairs in shuffled order, without model labels, covering four routes. Identical decoded answers to the same prompt received one score per judge. The rubric required a complete, usable answer that followed the requested language, intent and explicit constraints. The three judges agreed on 54/61 answers.

| Majority pass count | Direct | Public DFlash2 | Tendem FP8 | Tendem W4A16 |
| --- | ---: | ---: | ---: | ---: |
| English chat | 5/10 | 6/10 | 6/10 | 5/10 |
| Multilingual chat | 4/10 | 6/10 | 5/10 | 5/10 |

This exploratory model-judged screen provides a separate check on ten prompts per group. Direct, public and FP8 used the first stable four-head or direct launch. W4A16 used its first independent stable launch. The release includes the rubric, anonymized items, mapping and individual ballots. Human evaluation and a larger multilingual test remain open.

### Run the FP8 readout

Use the parent benchmark's pinned SGLang checkout, target, RadixArk draft checkpoint, tokenizer and server arguments. Set `BENCH` to the absolute path of the parent benchmark directory and `BASIS` to the released weights. Apply `ranked-head.patch`, `stable-marlin.patch` and `stable-hc.patch` once to the source imported by the server. The normal single-head SGLang server uses these settings.

```sh
export PYTHONPATH="$BENCH/stable:$BENCH${PYTHONPATH:+:$PYTHONPATH}"
export AX_TENDEM_STABLE_NVFP4_ROUTES=1 AX_TENDEM_ORDERED_NVFP4_REDUCE=1 AX_TENDEM_STABLE_HC=1
export AX_TENDEM_CUDA_BASIS="$BASIS" AX_TENDEM_CUDA_NOMINATION=fp8
```

As of v0.2.21, the FP8 loader packs at most 4,096 rows at a time using one scale for the whole vocabulary. On the RTX PRO 6000, attaching the readout to an already-loaded BF16 output head added a peak of **406.5 MiB** of live PyTorch allocations, down from **1,248.5 MiB** in v0.2.20. The corresponding incremental peak reserved by PyTorch fell from 1,270 MiB to 420 MiB. With a PyTorch allocation limit set 640 MiB above the initial reserved memory, v0.2.20 ran out of memory and v0.2.21 initialized successfully. Both produced the same packed table and scale with sufficient memory. These figures cover initialization on the pinned 248,320 × 512 table and exclude model loading, KV cache and graph capture.

The single-head path logs `TENDEM_FP8_RANKED_HEAD_ACTIVE rank=512` on initialization. For the four-head benchmark apply the parent's `paired/paired-graphs.patch` as well. The driver selects and checks its own controls. Set `PLANS` to the absolute path of `backends/mlx/benchmarks/qwen4-35b`.

```sh
python "$BENCH/stable/repeat_heads.py" --target "$TARGET" --parent "$DRAFT" --basis "$BASIS" \
  --paired-shortlist "$PLANS/tendem-multilingual-shortlist.json" --output ./cuda-four-heads \
  --plans "$PLANS/ranked-head-confirmation.json" "$PLANS/ranked-head-holdout.json"
python "$BENCH/stable/analyze_heads.py" ./cuda-four-heads \
  "$PLANS/ranked-head-confirmation.json" "$PLANS/ranked-head-holdout.json"
```

### Quantizing the five draft MLPs

The weight-only experiment packs all 15 gate, up and down projection matrices in the public drafter's five MLPs using AX Quant W4A16. The learned readout uses BF16 nomination in this experiment. The safetensors file shrank from 790,326,352 to 519,011,720 bytes (34.33%). Conversion on two hosts produced the same SHA-256, `9fdd116be15fa7caf7e6d0aa813147a770ad3f437ff642e27b5de42a8fe5bd49`. The target pack is identical between arms.

On the stable target, W4A16 served 314.26 vs 291.39 tokens/s on the 24 natural-stop prompts (+7.85%, 95% interval +5.52% to +10.52%). On the 36-prompt panel it served 285.09 vs 278.13 (+2.50%, −0.01% to +5.01%). The fixed-64 differences were +5.04% (+2.05% to +8.11%) and +2.43% (−2.19% to +7.24%). All its outputs repeated. Its holdout math score was 6/12, compared with public's 7/12 and direct's 6/12. On the original target its natural-stop gains were +3.19% and +7.80%, with a one-answer change between repeats on each math panel. These results support W4A16 as a smaller optional draft artifact. The benchmark pairs W4A16 weights with BF16 nomination. The combined W4A16 and FP8 experiment is reported below.

Use AX Quant revision `cbdeb5c7fa0f439f7e6ebf5f17ec29ef4b8d5beb`. Set `AXQUANT` to that checkout. The runner requires the import hook in the converter's `draft_quant` directory for the pinned SGLang version. It verifies the draft artifact and the quantization method of every fused MLP.

```sh
CONVERTER="$BENCH/../../results/rtx_pro_6000_tendem_nvfp4"
PYTHONPATH="$AXQUANT/src" python "$CONVERTER/nvfp4_drafter.py" \
  --source "$DRAFT" --config "$DRAFT/config.json" --out ./qwen35-w4a16 \
  --algo W4A16_NVFP4 --axquant "$AXQUANT"
export PYTHONPATH="$CONVERTER/draft_quant:$BENCH/stable:$BENCH${PYTHONPATH:+:$PYTHONPATH}"
python "$BENCH/stable/compare_drafters.py" --stable-target --target "$TARGET" --parent "$DRAFT" \
  --quantized ./qwen35-w4a16 --basis "$BASIS" --output ./cuda-weightonly \
  --plans "$PLANS/ranked-head-confirmation.json" "$PLANS/ranked-head-holdout.json"
python "$BENCH/stable/analyze_drafters.py" ./cuda-weightonly \
  "$PLANS/ranked-head-confirmation.json" "$PLANS/ranked-head-holdout.json" --stable-direct ./cuda-four-heads
```

Removing `--stable-target` reproduces the original-target experiment. Both experiments alternate independent Tendem, public, public and Tendem launches, with one resident drafter per server. Each measured request uses the same prompts and caps as the four-head experiment.

For a standalone FP8 crossover, pass `--fp8-head` in place of `--quantized ./qwen35-w4a16`, choose a fresh output directory, and select `--variant fp8` when running `analyze_drafters.py`. Each Tendem server verifies the rank-512 FP8 activation marker. The public controls use the original full head. Score natural stops with the parent quality command and `bounded/quality.py --layout fp8`; `--layout stable` selects the four-head data and `--layout weightonly` selects the W4A16 data.

### W4A16 drafter with FP8 nomination

Run the standalone comparison above with both `--quantized ./qwen35-w4a16` and `--fp8-head` and choose a new output directory. Use `--variant combined` in the analyzer and `--layout combined` in the task scorer. Keep the experimental hook on the server's Python path as for the weight-only run. The combined lane must report both its five W4A16 MLPs and its rank-512 FP8 readout. Each public control uses the pinned public weights and the stock head.

Use the same stable target, 24- and 36-prompt plans, natural stopping and fixed-64 controls, and candidate–public–public–candidate order as the earlier standalone comparisons. Report both launch pairs and the paired interval for each panel. Compare the combined route with the public drafter on this host. Estimating the marginal contribution of either component requires a same-host component control.

For two independent direct controls on the same host, run `stable/repeat_heads.py --direct-only` with the same target, parent, basis and two plans, and a fresh output directory. Pass this directory to the draft analyzer with `--stable-direct` to count exact output matches. Use the task scorer with `--layout direct` to score the direct answers.


### Combined CUDA results on a second RTX PRO 6000

The 16-prompt Evolution replication served 146.40 tokens/s with direct decoding, 315.91 with public DFlash2 and 323.89 with the FP8 head on public draft weights. FP8 gained 2.53% over public (paired 95% interval +1.52% to +3.44%). The previous host measured +3.25%. On the separate 384-token quality pass, direct passed 8/16 and both speculative routes passed 6/16. None reached the cap.

| W4A16 draft with FP8 nomination | Combined tokens/s | Public tokens/s | Paired gain (95% interval) |
| --- | ---: | ---: | ---: |
| 24 prompts, natural | 317.47 | 292.06 | +8.70% (+6.80% to +10.86%) |
| 36 prompts, natural | 288.37 | 278.47 | +3.55% (+1.03% to +6.06%) |
| 24 prompts, fixed 64 | 253.62 | 238.48 | +6.35% (+3.45% to +9.33%) |
| 36 prompts, fixed 64 | 248.74 | 240.40 | +3.47% (−0.99% to +8.11%) |

On natural stops, verification rounds across the two launches fell from 1,062 to 970 on the 24 prompts and rose from 1,960 to 1,984 on the 36 prompts. The largest reversal was multilingual, from 66 fewer rounds on the 24-prompt panel to 32 more on the 36-prompt panel. These measurements cover a single request at a time and a 1,024-token context limit.

In both launches the combined route matched the direct control's task counts on the graded coding, math and chat subsets of each panel. On the 36-prompt panel all three scored 1/12 on executable coding, and the combined route and direct scored 6/12 on math versus public's 7/12. The chat grader covered three explicit count constraints on this panel. The combined route matched direct token-for-token on 11/24 and 15/36 natural outputs per launch. Across both launches and stopping modes, its 240 output streams and verification counts also matched the archived stable W4A16 run with BF16 nomination. This cross-host comparison concerns output and round counts. The separate speed contribution of FP8 on the W4A16 draft still needs a same-host timing comparison.

The SGLang drafter load line reported 1.04 GB for W4A16 and 1.28 GB for public before graph capture. Peak serving memory was not measured. The combined route remains opt-in. [Per-panel results, direct controls, code and math grades and artifact digests](combined-host-results.json)

### What changed on the multilingual requests?

A separate untimed experiment captured the seven proposals and their top-16 candidate sets on every verification round. The ten multilingual requests reproduced the outputs, round counts and acceptance histograms from both earlier launches of each route. Per launch, combined W4A16 + FP8 saved 33 rounds on the four confirmation requests and used 16 more on the six holdout requests. Splitting each request's change in `output tokens × rounds per output token` symmetrically gives the following signed contributions.

| Multilingual subset | Change in rounds | From output length | From rounds per output token |
| --- | ---: | ---: | ---: |
| Confirmation, four prompts | −33 | −17.33 | −15.67 |
| Holdout, six prompts | +16 | +11.41 | +4.59 |

We also replayed identical input token IDs from direct-decoding prefixes every four tokens up to offset 44. These two-token probes use fresh prefills. On the holdout, both routes reproduced the direct anchor and next token at 57 of 65 offsets. Both pools contained the target at the same 43 offsets. Both selectors chose it at 31 offsets and only the combined selector chose it at two more. On confirmation, 36 of 38 offsets matched direct; the pools agreed on all 36, including 27 hits. The ten excluded probes agreed between draft routes but differed from the archived direct continuation. Results describe the first proposal slot on these short, selected prompts. Naturally diverging trajectories and later proposal slots can behave differently. [Per-request counts and input digests](multilingual-trace-results.json)

To reproduce, apply `stable/multilingual-trace.patch` to the stable SGLang checkout, then run `stable/multilingual_trace.py` with the same target, public parent, basis, quantized draft and plans as the combined experiment. Pass its archived direct control directory via `--direct` and a fresh `--output` directory. Run `stable/analyze_multilingual_trace.py TRACE_DIRECTORY COMBINED_DIRECTORY DIRECT_DIRECTORY`. The analysis checks the published response digests. Remove the diagnostic overlay before timing.

### FP8 nomination width experiment

With the target, W4A16 draft, learned basis, exact BF16 reranking and top-16 selector held fixed, compare 512 versus 1,024 nominees per slot. The narrower pool halves the rows gathered for reranking before duplicate masking. Use the original 24- and 36-prompt panels, natural stopping and fixed 64, in 512/1024/1024/512 fresh-server order. Require positive paired 95% lower bounds on both natural panels and matching outputs, verification counts and task scores before recommending this as a drop-in optimization. The released configuration uses 1,024. Run `stable/compare_nominees.py` with the same arguments as the combined comparison except `--stable-target` and `--fp8-head`, which are implicit.

| Panel and stopping rule | 512 nominees, tok/s | 1,024 nominees, tok/s | Paired change (95% interval) | Identical output pairs |
| --- | ---: | ---: | ---: | ---: |
| 24 prompts, natural | 321.74 | 319.62 | +0.66% (+0.37% to +0.96%) | 48/48 |
| 36 prompts, natural | 292.67 | 290.54 | +0.73% (+0.47% to +1.02%) | 70/72 |
| 24 prompts, fixed 64 | 255.64 | 254.46 | +0.46% (−0.06% to +1.02%) | 46/48 |
| 36 prompts, fixed 64 | 253.61 | 251.02 | +1.03% (+0.39% to +1.98%) | 70/72 |

Keep 1,024 nominees as the default. The narrower pool reproduced the released output in 234 of 240 paired comparisons across both launches and stopping rules. Both widths earned the same graded scores on both passes. Each fresh 1,024 control reproduced all 120 archived token streams and verification counts. These marginal speed changes use the released combined configuration as their baseline. The follow-up study will test projection rank and pool width together on fresh prompts. [Width results and raw run digests](nominee-width-results.json) · [Optuna study plan](optuna-plan.md)

## Preparing the independently fitted compact MTP for CUDA

The MLX compact release contains 31 BF16 tensors under Qwen's original `mtp.*` names. The NEXTN preparation command uses those same weight bytes. It copies the pinned unquantized Qwen config and sets `text_config.moe_intermediate_size` to 256, matching the fitted routed experts. The shared expert retains width 512. The pinned SGLang config normalizer maps the upstream architecture to Qwen4Exp and selects its one-layer MTP class when loading the draft. The single-GPU worker shares the target embedding and vocabulary head. This CUDA configuration therefore uses the target's vocabulary head and differs from the four-bit draft-only readout on MLX. Local verification covered 33 target shard hashes and all 31 BF16 MTP tensor names. Only the two routed expert tensors changed shape. CUDA load, greedy correctness, memory and throughput still require a live trial. The result compares the full serving configurations; attributing a speed difference to width alone also requires checking the effective full and compact draft kernels. [Checked tensor shapes and hashes](compact-preflight-results.json)

```sh
python "$STUDY/compact_mtp_bundle.py" --config "$QWEN_BF16/config.json" \
  --bundle "$RELEASED_COMPACT" --output "$WORK/compact-nextn"
python "$STUDY/native_mtp.py" --target "$TARGET" --plan "$PLAN" \
  --compact-draft "$WORK/compact-nextn" --output "$WORK/native-compact-crossover"
```

Use the unquantized config at Qwen revision `849378c8db0d4537b7c6731738147378729d8920` and the unpacked v0.3.5 compact release directory, including its notice and license. The compact trial also accepts the public CUDA target from AutomatosX at revision `a54dabc6b3116125647acbcc3f1ad2dfe9736064` or `62609692d6ce2d0844912a4295d58276d97ff300`. Their manifests differ in the README entry only. The trial checks the target config, index and every declared weight shard and records the selected target manifest. Both the source config and compact checkpoint are hash-checked. The trial holds target arithmetic, rank count and one proposal per verification fixed; it warms and repeats direct, full MTP and compact MTP in reverse order. The existing optional public and released DFlash2 arguments add those controls. It records natural stops and fixed-64 results separately. The compact arm requires its exact path and the native MTP class in the server log; a skipped tensor warning invalidates the run. [Upstream Qwen config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json) · [Fitted checkpoint](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.5)

The same crossover accepts the fitted 384-channel BF16 research checkpoint. Prepare it from the original MLX captures, then supply its two fitted files and the license and notice from the 256 release. Both widths come from the same Qwen revision and fitting procedure. The exporter checks separate hashes for the weight, provenance and config at each width. A cached export also verifies its source bundle. The native worker uses the CUDA target's vocabulary head, so the MLX timings do not predict the CUDA timings. [384-channel fit and MLX results](../../../../mlx/benchmarks/qwen4-35b/compact-width.md)

Local preparation verified 33 target shard hashes and all 31 MTP tensor bindings. The 29 tensors outside the two routed expert tensors matched the target byte for byte. Both width mismatches were rejected. A local CLI rehearsal checked the real target, tokenizer, both bundles, launch order and one-step settings with the server calls substituted. Actual CUDA loading, output equivalence, memory and throughput are outstanding. [Preflight receipt and raw MLX results](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.8/qwen4-35b-native-width-measurements.tar.gz)

```sh
mkdir -p "$WORK/width384-source"
cp "$WORK/width384/fitted/mtp.safetensors" "$WORK/width384/fitted/compact-mtp.json" "$WORK/width384-source/"
cp "$RELEASED_COMPACT/LICENSE" "$RELEASED_COMPACT/NOTICE" "$WORK/width384-source/"
python "$STUDY/compact_mtp_bundle.py" --channels 384 --config "$QWEN_BF16/config.json" \
  --bundle "$WORK/width384-source" --output "$WORK/width384-nextn"
python "$STUDY/native_mtp.py" --target "$TARGET" --plan "$PLAN" \
  --compact-draft "$WORK/compact-nextn" --wide-compact-draft "$WORK/width384-nextn" \
  --output "$WORK/native-width-crossover"
```
