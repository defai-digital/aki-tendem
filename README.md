# AX Tendem

**Qwen4-35B on RTX PRO 6000 Blackwell.** Tendem's learned rank-512 head with FP8 nomination beat public RadixArk DFlash2 on both frozen panels with both drafters sharing the same stable target. At natural stopping it served **300.01 vs 292.39 tokens/s** on 24 prompts and **287.15 vs 278.79** on 36. With 64 output tokens the gains were **4.79% and 4.68%**. With one drafter per server in four fresh launches, the natural-stop gains were **+7.02% and +3.50%**. The two drafters tied on executable code, final math answers and English count checks. In a separate blinded multilingual check, Tendem passed 5/10, public 6/10 and direct 4/10. These are batch-one results on one GPU. [CUDA experiments, per-launch results and serving recipe](backends/sglang/benchmarks/qwen4_35b/stable/README.md#fp8-nomination-on-a-repeatable-target)

**Qwen4-35B on M2 Ultra.** Tendem's learned rank-512 readout with 8-bit nomination beat public RadixArk DFlash2 by **2.75% on 24 prompts** and **3.76% on 36 prompts**. All 5,756 output tokens per pass matched the direct target. Against the same learned readout in BF16, the differences were +0.18% and +0.42%. CUDA short-context and repeatability experiments are reported separately. [MLX results and reconstruction](backends/mlx/benchmarks/qwen4-35b/README.md#eight-bit-nomination-on-apple-m2-ultra) · [CUDA target crossover](backends/sglang/benchmarks/qwen4_35b/README.md#short-context-qsa-crossover)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Qwen4-35B-A3B is the current development target.** The trained Tendem readout beat stock RadixArk DFlash2 on an M2 Ultra by **3.22%** on 36 fresh requests (44.31 vs 42.93 output tokens/s) and **3.05%** on 24 different requests (44.46 vs 43.14). Both models matched every direct greedy output. Direct decoding alone measured 46.88 and 46.76 tokens/s. Tendem adds a 2 MiB learned output projection to the public DFlash2 backbone. With the same readout algorithm, it measured 0.72% and 0.82% faster than an untrained equal-rank basis. M5 performance remains open. [Release and learned weights](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.15) · [Experiments and reproduction](backends/mlx/benchmarks/qwen4-35b/README.md#full-vocabulary-draft-readout-with-a-learned-basis)

On one RTX PRO 6000 Blackwell, the learned Tendem readout beat public DFlash2 when both shared a running CUDA server. It served **298.73 vs 287.01 tokens/s** on 24 prompts (+4.08%) and **284.99 vs 279.96** on 36 other prompts (+1.80%). With all outputs fixed at 64 tokens, its gain against two resident public copies was **2.88%** on the 36 prompts (95% interval +1.71% to +4.05%) and **2.24%** on the 24 (−0.65% to +5.15%). After restarting the server, the 36-prompt fixed-length gain measured +1.39% (−1.18% to +3.80%). Both drafters matched each other's aggregate code, math and English count scores with natural stopping. Greedy outputs varied between repeats, including direct decoding. In the earlier separate-launch benchmark, Tendem served 4.00% fewer tokens/s than public DFlash2. These results concern the 2 MiB learned readout on the public backbone. [CUDA measurements and reproduction](backends/sglang/benchmarks/qwen4_35b/README.md#same-server-cuda-crossover)

A deployable combination of the **5,376-wide trained Tendem student and its multilingual compact head** measured **44.46 vs 42.38 tokens/s for stock DFlash2** on 24 new mixed-domain M2 Ultra requests (+4.92%, 95% interval +4.32% to +5.47%). All 2,270 target tokens matched. With both drafters using the identical compact settings, the difference was +0.115% (−0.067% to +0.299%). Direct measured 48.31 tokens/s. [Combined model recipe and controls](backends/mlx/benchmarks/qwen4-35b/README.md#combining-the-mixed-data-student-and-multilingual-head)

A CUDA diagnostic traced one source of numerical variation to the order of token rows within a target expert. Fixing that order made 42/42 repeated expert outputs identical on recorded inputs. With canonical routing and ordered reductions enabled in the target, ranked Tendem measured **293.74 vs 293.11 tokens/s** on 24 prompts (+0.21%, 95% interval −2.65% to +2.94%). The public and ranked drafters had equal task scores. Later greedy tokens could still diverge. The target change remains an experimental switch. [Marlin routing study](backends/sglang/benchmarks/qwen4_35b/stable/README.md)

The optional multilingual recipe measured **41.03 vs 38.37 output tokens/s for stock DFlash2** (+6.95%) on a separate M2 Ultra panel, with identical outputs on all 48 requests. The 48 requests cover four topics across 12 response languages. Compared with the released compact recipe, the learned vocabulary gained 0.70%. Compared with equally many randomly added rows, it gained 0.77%. [Multilingual results and adapter recipe](backends/mlx/benchmarks/qwen4-35b/README.md#learning-additional-multilingual-output-rows)

The 5,376-wide dense BF16 student trained on a mixed-language calibration set has 5.97% fewer draft parameters. On 24 new prompts it measured 0.29% faster than stock DFlash2, and 0.62% faster than the same-width fit using the original calibration. On a second set of 48 new prompts the same student measured 0.17% slower than stock (95% interval −0.40% to +0.07%). Both studies matched direct output token for token. This places the dense student near stock throughput on M2 Ultra; its speed advantage did not replicate. [Dense model reproduction and paired results](backends/mlx/benchmarks/qwen4-35b/README.md#fixed-width-multilingual-calibration)

A separate model-only experiment narrowed the five BF16 draft MLPs while keeping the full output head and verifier. On 36 new requests the smaller drafter used 11.94% fewer parameters and matched all 4,143 direct output tokens, but lost 0.73% throughput (43.24 → 42.93 tokens/s, 95% interval −1.03% to −0.42%). Seven multilingual prompts accounted for 54 of the 79 extra verification rounds. [Narrower model results](backends/mlx/benchmarks/qwen4-35b/README.md#distilling-narrower-draft-mlps)

**Qwen3.8-27B status, 2026-12-04 UTC.** On the latest 200-prompt run, the experimental native Fresh v3 drafter reached **81.27% of public DFlash2 speed**. Ordinary continuation measured 0.34% below fresh v3 and a 25% mixture of early misses measured 1.82% below it. Both paired 95% intervals included parity. The fresh checkpoint remains the native reference for the 95% target. Task quality for these checkpoints is still unmeasured. [Native benchmark](backends/sglang/results/rtx_pro_6000_tendem_native/README.md#200-prompt-speed-benchmark) · [Mixed-sampling results](backends/sglang/results/rtx_pro_6000_tendem_native/README.md#mixed-sampling-on-200-prompts)

The public Tendem fine-tune is available in [BF16](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2) and [experimental NVFP4](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4).

AX Tendem develops Tendem, a speculative drafter. The drafter proposes tokens. The target language model verifies every proposal and decides the output. A change is accepted on task quality: on the same prompts the draft route must pass the task checks as often as direct decoding of the target. Speed is compared with the public DFlash2 drafter on the same route, host and prompts. A token stream identical to direct decoding is a diagnostic. A result that depends on that match says so.

The primary deployment target is MLX on Apple M5 and later. M2 and M4 measurements are development results. The SGLang side is a PyTorch reference and CUDA kernels on [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang).

## Project status

Updated 2026-12-04 UTC. Everything on CUDA is a development result from rented RTX PRO 6000 hosts; nothing has been qualified on Apple M5 yet.

**Released**

- [AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2) is the first public Tendem drafter: a fine-tune of the public DFlash2 drafter for Qwen 3.8 27B under Apache-2.0, served in its place with 16 draft tokens. In the reports it is `B16L42`.
  - On 200 prompts that no drafter was selected on it is 3.5%, 5.9% and 3.8% faster than the public drafter on three hosts, on the lattice tree at one request. On the holdout the earlier fine-tunes were compared on it is 5.5% and 5.9% faster.
  - It passes 845 and 850 of 921 task problems on two hosts; direct decoding of the target passes 845.
  - The same recipe with another training seed gains 0.4%, 2.6% and 0.7% on the new prompts, so part of the checkpoint's margin is its seed.
  - It was trained without the CodeAlpaca prompts, whose source repository carries a non-commercial data licence. The numbers are in [CUDA: the published drafter](#cuda-the-published-drafter), and the model card carries its receipts.
- [AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4) is an experimental 4-bit copy of that drafter (2026-12-01). Stock SGLang 0.5.23 does not load it: it is served with an opt-in switch in the server process that ships with it. Use the BF16 drafter unless you want to test this one.
- v0.2.15 distributes the learned Qwen4 BF16 readout, the original DFlash2 and equal-rank controls, a local reconstruction command and a second benchmark with independently rebuilt weights. [Release notes](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.15)
- v0.2.14 tests two narrower BF16 context projections on M2 Ultra. The 1,536-wide model averaged 42.62 vs 42.66 output tokens/s over 36 requests. The K/V-aware 1,024-wide model averaged 42.69 vs 42.72 over a separate 24. Both matched every direct token in both passes. Both speed intervals include zero. The existing compact configuration remains the faster option against stock on this host. [Training, measurements and reproduction](backends/mlx/benchmarks/qwen4-35b/README.md#distilling-the-verified-context-projections)
- [v0.2.13](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.13) combines the trained smaller drafter with the learned compact head and adds an equal-block training-data control. [Results and reproduction](backends/mlx/benchmarks/qwen4-35b/README.md#combining-the-mixed-data-student-and-multilingual-head) On 48 held-out requests on an M2 Ultra, the compact Tendem adapter ran at **44.45 output tokens/s** versus **42.26** for stock RadixArk DFlash2 (+5.18%). Both reproduced all 5,370 direct output tokens. Direct decoding measured 46.97 tokens/s. With the same compact vocabulary and MXFP4 projections on both drafters, the fitted weights gained 0.29% (95% interval −0.24% to +0.81%) and both used 1,877 rounds. The measured advantage comes from the serving configuration. A four-way follow-up on a 12-prompt subset reproduced the gain against stock (+4.92%), with direct, stock, compact public and compact Tendem at 47.64, 40.09, 42.29 and 42.06 tokens/s. M5 and CUDA performance remain open. [35B measurements and reproduction](backends/mlx/benchmarks/qwen4-35b/README.md#compact-draft-head-on-qwen4-35b-a3b)
- [v0.2.12](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.12) publishes the mixed-data BF16 drafter training recipe and its independent 24- and 48-request comparisons. [Model-only measurements](backends/mlx/benchmarks/qwen4-35b/README.md#fixed-width-multilingual-calibration)
- [v0.2.11](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.11) adds the learned multilingual vocabulary recipe and comparisons against stock DFlash2, the original compact recipe and a size-matched random control. [Multilingual experiment](backends/mlx/benchmarks/qwen4-35b/README.md#learning-additional-multilingual-output-rows)
- [v0.2.10](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.10) publishes the reproducible BF16 width experiment and a larger selector training comparison on the Qwen4-35B-A3B drafter. [Measurements and reproduction](backends/mlx/benchmarks/qwen4-35b/README.md#distilling-narrower-draft-mlps)
- [v0.2.9](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.9) adds the Qwen4-35B compact draft-head adapter, its MLX inference route and a 48-prompt comparison against both stock DFlash2 and a matched public-weight control. [Experiment](backends/mlx/benchmarks/qwen4-35b/README.md#compact-draft-head-on-qwen4-35b-a3b)
- [v0.2.8](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.8) publishes the 200-prompt native drafter benchmark. Continuing training on fresh examples improved throughput by 5.03% over the original native checkpoint (paired 95% interval +2.75% to +7.39%). Chat and code accounted for 94% of the extra verification rounds against public DFlash2. [Results by topic](backends/sglang/results/rtx_pro_6000_tendem_native/README.md#200-prompt-speed-benchmark)
- [v0.2.7](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.7) adds the native drafter data comparison and checks for incomplete training and benchmark runs. The fresh-data arm ran 5.2% faster than the seen-data arm on 24 prompts (95% interval −1.2% to +12.3%). [Native study](backends/sglang/results/rtx_pro_6000_tendem_native/README.md)
- [v0.2.6](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.6) adds three seeds of two training recipes: a loss on the target's distribution has no effect. [v0.2.5](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.5) adds the 4-bit drafter on 700 further prompts. [v0.2.4](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.4) adds the published drafter on six MLX round shapes. [v0.2.3](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.3) goes with the reworked model cards, the pairing records and the MLX development check. [v0.2.2](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.2) is the source release that goes with the 4-bit drafter, and [v0.2.1](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.1) the one that goes with the BF16 drafter. [v0.2.0](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.0) was the first tagged release.
- Both model cards open with a quick start (install [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang), serve, send a request), and both repositories carry a `tendem.json` that records the pairing for tools: the target pack with its revision and file digests, the 16 draft tokens and the versions measured. The [collection](https://huggingface.co/collections/AutomatosX/ax-tendem-drafters-for-qwen-38-27b-6b0ebb30eaafba227b16632d) lists the target pack with the two drafters.
- The source and the training tools are public under [Apache-2.0](LICENSE).

**Measured 2026-12-02: a 16-token block on the MLX tree**

- On MLX a draft tree could not reach past the seventh draft of a round: the tree-verify kernel in AX Engine held eight depths, so a 16-row tree over a 16-token block was verified as a chain. Raising the limit to 16 is one constant. It is in this repository's overlay, with the tree builder, the kernel (bit for bit against the chain kernel) and a model's tree forward tested down to depth 15.
- Development measurement on an M2 Ultra, 60 holdout prompts, counted in verify rounds, which do not depend on the host's kernels. A 16-row tree over a 16-token block commits 1.214 times the tokens a round of the default shape, 8 rows over a block of 8 (1.176 to 1.258), with fewer rounds on 60 of 60 prompts: 1.41 on math, 1.21 on code, 1.13 on chat. A replay of drafts recorded at every output position predicted the served counts within 2%.
- In that shape the published drafter commits 1.087 times the tokens a round of the public drafter (1.070 to 1.103), and 1.058 times at the default shape (1.036 to 1.089). The recorded drafts show where: after eight right tokens the published drafter is right at each further position 90% of the time, the public drafter 89% falling to 78%.
- No rate on M5 is measured. On the M2 Ultra a 16-row round costs almost twice an 8-row round and these lanes are slower than direct decoding. Priced at AX Engine's recorded round costs for the M5 Max, the shape is worth about 5% over these prompts and 21% on math with the published drafter. That is arithmetic on recorded costs and needs a run on M5. [Record](backends/mlx/benchmarks/results/ax-draft-scale/TENDEM-DFLASH2-MLX.md#a-16-token-block-on-the-tree).

**Measured 2026-12-02: a loss on the target's distribution**

- Training the drafter's token head on the target's full distribution (SpecForge's LK-λ loss with D-PACE position weights) instead of the token the target chose does not help. Three seeds of each recipe on the release corpus, 700 prompts, a sixth host: the new recipe over the release recipe accepts 1.008 times the tokens per verify (0.994 to 1.021) and serves 1.012 times as fast (1.000 to 1.025), under the 2 points set beforehand. Against the published drafter the three new drafters read 1.009, 1.001 and 0.998. The published drafter is not replaced.
- Three seeds of the release recipe gain 5.2% to 7.4% in tokens per verify over the public drafter on these prompts: the spread between seeds is wider than the difference between the two recipes.
- Draft blocks of 24 and 32 tokens do not pay with the published drafter: 250.8, 244.7 and 240.1 tok/s at 16, 24 and 32.
- A replay of recorded rounds bounds what better candidates are worth. If the first target token missing from the 16 candidates were a candidate and accepted, a chat round would commit at least 9.6% more tokens, a code round 2.2% and a math round 1.4%. These are tokens per round from recorded traces, not speed, and no method that reaches them is shown. Receipts: [the gate](backends/sglang/results/rtx_pro_6000_tendem_release/REPORT.md#after-the-release-a-loss-on-the-targets-distribution-and-longer-blocks) and [the bounds](backends/sglang/results/rtx_pro_6000_tendem_clean/REPORT.md#where-a-round-ends).

**Measured 2026-12-01: a 4-bit drafter**

- The published drafter with its MLP matrices in NVFP4, rounded to nearest by [AX Quant](https://github.com/defai-digital/ax-quant) without any training, serves 3.5% to 5.7% faster than the published BF16 drafter at one request (six comparisons on two hosts and two FP4 backends), and 7.4% and 9.1% faster than the public drafter.
- Task quality: 852 of 921 problems with the cute-dsl FP4 backend and 844 with CUTLASS; direct decoding passes 845 with both. On the counts the gate is met with one backend and one problem short with the other; neither differs significantly from direct decoding.
- Math and chat prompts gain 4% to 9%. Code prompts read −3.4% to +8.0% on the 60 code prompts of the holdout. On 700 further prompts (a fifth host, one GPU, cute-dsl) the 4-bit drafter is 4.8% faster over all (2.7 to 7.0) and 4.2% on 300 code prompts (−0.4 to +8.9), and its verify rounds on code are within the interval of the BF16 drafter's, so a loss of acceptance on code is not shown. A search over quantization settings was therefore not run: there is under one point of speed to recover.
- Stock SGLang does not load it: the lanes ran with an opt-in switch in the server process, and a request to load it natively is open as [ax-engine-sglang issue 3](https://github.com/defai-digital/ax-engine-sglang/issues/3). The numbers are in [CUDA: a 4-bit drafter](#cuda-a-4-bit-drafter).

**Measured 2026-11-30**

- A tree-aware loss term for the drafter is not adopted: two seeds disagree in sign.
- An [AX Quant](https://github.com/defai-digital/ax-quant) W4A16 pack of the target is 32% faster than the public pack in direct decoding and slower on the tree, where it does not meet the task-quality gate as measured.
- AX Engine for SGLang 0.7.0 serves the tree at the speed of 0.6.4. At four and eight concurrent requests the published drafter keeps its lead on the lattice tree.

**Earlier records**

- Tendem v2 on CUDA: eight block-16 fine-tunes of the public DFlash2 drafter are 3.4% to 7.3% faster than it on the lattice tree, 5.5% on average, and over HumanEval, MBPP and GSM8K together each passes at least as many problems as direct decoding. Two seeds of one recipe are 3.0 points apart, so the recipes are not ranked. Details are in [CUDA: Tendem v2](#cuda-tendem-v2). Those checkpoints are identified by SHA-256 in the reports and are not published: their training text includes the CodeAlpaca prompts.
- [MLX development results](backends/mlx/benchmarks/results/ax-draft-scale/README.md) include M2 and M4 runs. Speed qualification on M5 or later is still pending.
- The published BF16 drafter on MLX (development check on M2 Ultra, 2026-12-01): AX Engine loads the file in the public DFlash2 drafter's place without conversion, and on that 8-token route it serves at the public drafter's speed (within 0.5%, where the public drafter's two launches differ by 0.4%). Over six round shapes it needs as many verify rounds as the public drafter at the block of 8, chain or 8-row tree (within 1%), and about 2% fewer at a block of 16, which 20 prompts do not resolve. On 60 other prompts the day after, it needs fewer rounds at both blocks (see the 2026-12-02 block above). [Record](backends/mlx/benchmarks/results/ax-draft-scale/TENDEM-DFLASH2-MLX.md).

**Not measured**

A chat quality check, sampling, long contexts, other targets or GPUs, an upstream SGLang wheel, vLLM, a 4-bit drafter served without the opt-in switch or converted from another checkpoint, the task quality of 16-bit activations, the launcher's one-line launch with a Tendem drafter (the timings use the explicit launch), and the CUDA drafters on MLX beyond two development checks of the BF16 drafter in AX Engine (no M5 run, no task quality there, no other MLX runtime, and the 4-bit copy is a CUDA format). The tree route on the NVFP4 pack is not token-identical to direct decoding with any drafter (1 to 7 of 200 requests on the new prompts); the project's measure is task quality.

## Related projects

- [AX Quant](https://github.com/defai-digital/ax-quant) quantizes checkpoints and builds AXQ packs.
- [AX Engine](https://github.com/defai-digital/ax-engine) runs models on Apple Silicon with MLX.
- [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang) runs CUDA inference and speculative verification through SGLang.

## Layout

`backends/mlx` and `backends/sglang` are overlays on the upstream revisions in [backends/sources.json](backends/sources.json). Each entry has a `base` revision, which `tools/materialize.py` checks out, and a `source` revision, which records where the overlay files originated. `.build/` is a local workspace and is not committed. `research/` holds the MLX fitting scripts. Historical names keep the AX Draft spelling (`ax-draft.json`, `train_ax_draft.py`, `AX_DRAFT_EXPERIMENT_*`, `--ax-fitted-*`).

## Prepare a workspace

```sh
git clone https://github.com/defai-digital/ax-tendem.git
cd ax-tendem
python3 tools/materialize.py mlx
python3 tools/materialize.py sglang
```

`materialize.py` writes `.build/mlx` or `.build/sglang` and refuses a directory that already exists. Pass `--output` for another destination, or `--upstream` for a local clone of the upstream repository. Install dependencies from the upstream instructions in the prepared workspace. For MLX, use the version recorded in `.build/mlx/mlx.version`.

The CUDA study scripts do not run inside that materialized tree. They import `tree_width_study.py`, `ab_adaptive_width.py` and `bench_27b_nvfp4.py` from an AX Engine for SGLang 0.6.4 checkout at [`b7812df`](https://github.com/defai-digital/ax-engine-sglang/commit/b7812dffb083b867db443cbf3f4addc541ee9bbc), passed as `--source`. The `base` revision in `sources.json` is older than that checkout.

Edit the tracked files under `backends/`. To keep an existing workspace's build cache, copy a changed file to the same relative path there. `git -C .build/mlx diff HEAD -- <path>` shows what the overlay changed in a file that also exists upstream.

Build and test the MLX runner from the prepared workspace:

```sh
cd .build/mlx
cargo test --locked -p ax-engine-mlx --lib fitted_draft_quantization_preserves_width_and_the_target_tensor_map
cargo build --locked --release -p ax-engine-server
```

The workspace pins the Rust toolchain. The unit suite expects `RUST_TEST_THREADS=1`, `MLX_ENABLE_TF32=0` and `GATED_DELTA_CHUNK=8`, which `.cargo/config.toml` sets. `mlx-sys` links the MLX library from the wheel named by `mlx.version`.

## Drafters

Three MLX drafters share one runtime. DFlash2 is the comparison baseline.

1. **Original AX Draft.** An independently initialized head over a shortlist vocabulary, configured by `ax-draft.json`. Teacher recordings come from the `ax_draft_teacher` binary. Training is `backends/mlx/scripts/train_ax_draft.py`.
2. **Resident.** A separate small model with its own request-local cache. Prompt and context gates decide whether a request is admitted.
3. **Fitted.** A narrowed, quantized copy of the target's own MTP block, self-fed for up to four proposals and read out through a compact vocabulary. `fit_distilled_mtp.py` trains it. `mtp.rs` serves it.

The CUDA line starts from the public DFlash2 drafter that AX Engine for SGLang already serves and retrains that drafter.

The MLX server loads a draft only when `AX_MLX_EXPERIMENTAL_AX_DRAFT_DIR` is set, and then requires prefix caches off and one concurrent request. The eligible decode is greedy, with no logits processor, tool call, structured output or think budget. Every experimental switch is an environment variable (`AX_DRAFT_EXPERIMENT_*`, `AX_MLX_EXPERIMENT_*`). The server logs a marker when the switch takes effect.

## CUDA: Tendem v2

Tendem v2 retrains the public drafter for the route it is served on: 16-token blocks, the NVFP4 Qwen 3.8 27B pack, greedy decoding, thinking off. Every figure below is from one RTX PRO 6000 Server Edition (SM120, 96 GB), a rented development host, with SGLang 0.5.23 and ax-engine-sglang 0.6.4 at `b7812df`. Each fine-tune is one epoch from the public weights, served under the public `config.json`. One recipe has two training seeds; every other has one. The text is 18,000 conversations unless the row says otherwise.

On the 16-block, 32-node lattice tree, one request at a time, 200 holdout prompts × 256 tokens, against the public drafter at 269.5 tok/s:

| Drafter | Training text and token loss | Change |
| --- | --- | ---: |
| `B16U42` | text equal to direct decoding, cross-entropy | +3.4% |
| `B16LD42-b2` | that text, LK-λ with D-PACE position weights | +5.8% |
| `ft-b16-a` | stock-route text, cross-entropy (first record, measured again) | +5.6% |
| `B16P42` | the same recipe, repeated through the recorded pipeline | +7.3% |
| `B16P43` | the `B16P42` recipe with training seed 43 | +4.3% |
| `B16PQ42h` | the `B16P42` recipe with features captured from the NVFP4 body | +5.7% |
| `B16PLD42` | stock-route text, LK-λ with D-PACE position weights | +6.4% |
| `B16A42` | 1.57 times the stock-route text, cross-entropy | +5.4% |

The first measurement, before the recorded pipeline, was +5.6% overall (code +12.1%, math +7.8%, chat +2.5%). The eight fine-tunes gain between +3.4% and +7.3%, +5.5% on average. Two seeds of one recipe are 3.0 points apart (+7.3% and +4.3%), which is as much as any recipe differs from another, so the measurements do not order the recipes: neither the training text, the LK-λ loss, their combination, 1.57 times the text, nor features from the quantized target is shown to gain more than a seed does.

Task quality uses answers of natural length, stopped at the stop token or at 1,024 tokens: 164 HumanEval, 257 MBPP and the first 500 GSM8K test problems. Over all 921 problems no drafter passes fewer than direct decoding (845); the fine-tunes pass 848 to 852. On HumanEval alone `B16P43` passes one fewer and `B16PQ42h` two fewer than direct decoding. Every speculative lane has a one-sided 95% lower bound on the pass-rate difference between −0.13 and −0.67 points. No margin was fixed before the measurement, and a difference of a few problems is not a property of the drafter: the same public drafter passes different problems on two hosts. On those answers the fine-tunes are 2% to 7% faster than the public drafter on the same GPU.

On SGLang's own DFlash algorithm, with `SGLANG_PLUGINS=none`, `B16P42` is 6.6% faster than the public drafter at block 16 and one request, and `B16LD42-b2` is 5.2% faster. The lattice tree is about 50% faster than that route with the public drafter (269.5 against 180.5 tok/s) and with `B16P42` (288.9 against 192.3). At eight requests the public drafter's own two launches differ by 1.5% at block 16, so only `B16P42`'s gain there is resolved. The answers on this route were not scored. The SGLang package is the 0.5.23 install in the ax-engine-sglang environment.

The tree does not reproduce direct decoding token for token. On this holdout, 14 to 20 of 200 requests match, with every drafter, the public one included. The engine's verified chain-8 route (`AX_QUALITY_PROFILE=verified`) does match, on 200 of 200 requests at one request and at eight, when the server is started with `--max-prefill-tokens 1`. Without that limit, batched prefill of prompts longer than 128 tokens changes the stream. The verified route runs at about 62% of the tree's speed (167.5 against 269.5 tok/s). Fine-tuning there buys 1% to 2%: the block-8 arms need about 1% fewer verify rounds for the same 51,200 tokens, and `ft-b16-a` needs 2.1% fewer.

Chat limits the tree. It takes 57% of the public drafter's time on this holdout. Its rounds end the same way before and after fine-tuning: about 45% on a token outside the 16 candidates, about 54% on a candidate the 32-node tree did not select, and under 1% at the end of the block.

These did not pay on this host: a learned path scorer over the drafter's own scores, longer or shorter draft blocks, 64 tree nodes, where the block-8 training anchors were placed, more text from the same generator, and a target pack that keeps the output head in BF16 (8.7% slower on the tree with the public drafter; `B16P42` is 4.8% faster than the public drafter on that pack too).

The measurements of this record do not show a chat quality check, more than two seeds of one block-16 recipe or a second seed of any other, sampling, long contexts, other targets, an upstream SGLang wheel, vLLM, or any MLX or M5 result. Concurrency on the tree with a fine-tuned drafter was measured later and is in the next section.

## CUDA: the published drafter

The [status record](backends/sglang/results/rtx_pro_6000_tendem_release/REPORT.md) of 2026-11-30 has the receipts for this section. Three rented RTX PRO 6000 hosts of two GPUs, the same engine, pack and route as above. 
**The drafter.** `B16L42` and `B16L43` are seeds 42 and 43 of the `B16P42` recipe on 18,000 conversations without CodeAlpaca prompts (UltraChat, Magicoder Evol-Instruct and GSM8K train prompts, answered by the target). `B16L42` is the published one. It was chosen on task quality, where it passed as many problems as direct decoding and `B16L43` one fewer; the second holdout had no part in the choice.

Speed against the public drafter, lattice tree, one request, 200 prompts × 256 tokens. The interval resamples prompts and does not cover hosts or seeds:

| Prompts | Host | `B16L42` | `B16L43` | `B16P42` |
| --- | --- | --- | --- | --- |
| first holdout | third | +5.9% (3.9 to 8.0) | +6.2% (3.8 to 8.5) | +6.8% |
| first holdout | first | +5.5% (3.3 to 7.8) | not run | +6.1% |
| second holdout | first | +3.5% (−0.1 to 7.1) | +0.4% (−2.6 to 3.4) | +3.5% |
| second holdout | second | +5.9% (2.5 to 9.3) | +2.6% (−0.5 to 5.8) | +5.2% |
| second holdout | third | +3.8% (0.3 to 7.2) | +0.7% (−2.2 to 3.6) | +4.1% |

The second holdout is 60 MBPP train problems, 60 GSM8K test problems and 80 UltraChat test first turns, fixed before any drafter was run on it. The gain there is smaller than on the first holdout, it differs between hosts of the same GPU model, and the second seed gains about three points less than the first. A drafter's published number should be read with all three.

Task quality over 164 HumanEval, 257 MBPP and 500 GSM8K problems: `B16L42` passes 845 on one host and 850 on another, `B16L43` 844 and 852, and direct decoding 845. A difference of a few problems between hosts is larger than the difference to direct decoding.

At four and eight concurrent requests, with the public drafter measured before and after in one session, `B16L42` is 5.8% and 6.1% faster on the 32-node tree and 2.3% and 1.5% on the batched tree, where two launches of the public drafter differ by about 1%.

The release text shares no prompt with either holdout or with the quality sets. 14 of 164 HumanEval statements and 5 of 257 MBPP statements share at least half of their 5-word shingles with a Magicoder Evol-Instruct prompt in it; none of the second holdout's prompts does. The target decides every served token, so this can raise speed on those problems and not the answers.

**Also measured.**

- *Tree term.* `dflash2_tree.py` adds to the selector loss a smooth count of the target's nodes that fall out of the served 32-node tree. Against the cross-entropy run of its seed it serves 1.8% slower on seed 42 and 2.6% faster on seed 43. The rule fixed beforehand needed two points on both seeds; it is not adopted.
- *AX Quant target pack.* A W4A16 RTN pack of the target made by AX Quant 3.1.0 decodes directly at 75.5 tok/s against 57.3 for the public W4A4 pack, and serves the 32-node tree 6.9% slower. A 16-node tree suits it better (3% faster than 32 nodes), and with `B16P42` it is then level with the public pack and public drafter. Its tree route passes 845 task problems against 849 for its own direct decoding, so the gate is not met on that pack as measured. A quantized output head in that format does not load in the engine.
- *Engine.* ax-engine-sglang 0.7.0 is within 1% of 0.6.4 at one request and within 2% at four and eight. A synchronized profile puts the target's verify pass at 17.1 ms and the drafter at 4.3 ms of a 24 ms round.

### Scripts

The study scripts are in `backends/sglang/benchmarks/sglang/`. Pass the 0.6.4 checkout as `--source`. Run a script with `--help`.

- `tendem_prompts.py` builds a fitting prompt set disjoint from the holdout, and a second holdout from splits nothing was trained, fitted or scored on (`--code-set mbpp --math-split test --math-skip 500 --chat-split test_sft`).
- `tendem_scorer.py` fits and replays path scorers on `AX_LATTICE_TRACE` recordings.
- `tendem_block_study.py` serves the lattice tree at other block and node counts, or with another drafter (`--draft DIR --tag NAME-`), with repeated passes.
- `tendem_summary.py` writes a receipt of the lanes, including exact-output counts against a reference lane. The upstream study sends prompts as code, then math, then chat, and the summary accounts for that order.
- `tendem_round_ends.py` counts, from lattice traces, where a round ends: the target token is outside the candidates, a candidate the tree did not select, or the block is exhausted. `--requests` refuses a trace that holds another number of requests.
- `tendem_paired.py` pairs each prompt's request time under two drafters and reports the ratio of tokens per second with an interval that resamples prompts within families.
- `tendem_quality.py` scores HumanEval, MBPP and GSM8K answers of a served lane against direct decoding, and reports the rate on answers of natural length. Its direct-decoding lane follows the `--fp4-gemm-backend` given in `--server-args`. It executes model-written Python. Run it on a disposable host.
- `tendem_exact.py` counts the requests whose token stream equals direct decoding on the verified profile, and the verify rounds each drafter needs.
- `tendem_onpolicy.py` writes training text on the verified chain-8 route with the block starts that route realized, audits a sample against direct decoding, and builds the pre-tokenized rows SpecForge trains on.

### Training

Training uses [SpecForge](https://github.com/sgl-project/SpecForge) at `01ee4bd`. `backends/sglang/training/tendem/` holds the configs and the scripts.

- `tendem-ft.yaml` is the B300 config. `tendem-clean-rtx.yaml` is the RTX PRO 6000 config. `draft-b8.yaml` and `draft-b16.yaml` are the draft architectures.
- `regen.sh` and `regen-large.sh` generate on-policy data with the served pack.
- `train-arm.sh` trains and stages a verified export. `clean-arms.sh` is its two-slot wrapper for a four-GPU pod. `train_curve.py` summarizes a training log.
- `dflash2_tree.py` is a tree term for the selector loss: it rebuilds the served 32-node tree from a training batch and penalizes the target's nodes that fall out of it. `specforge-tree-loss.patch` applies it to SpecForge (it contains the realized-anchors patch), and `test_dflash2_tree.py` checks it against the offline replay of the served tree. Against the cross-entropy run of its seed it serves 1.8% slower on one seed and 2.6% faster on the other, and it is not adopted ([status record](backends/sglang/results/rtx_pro_6000_tendem_release/REPORT.md)).
- `release_corpus.py` selects the training rows of a drafter that is published: the recorded rows without a prompt source, filled up from a second file of the same generator.
- `specforge-realized-anchors.patch` adds training at marked anchor positions. The RTX arms were trained with it applied. The SpecForge lines it quotes remain under the MIT License.

The public checkpoint is converted once with SpecForge's `scripts/convert_legacy_checkpoint.py` and loaded through `initialization.weights_from`. The recorded arms capture features from the BF16 target, except `B16PQ42h`, which captures them from an NVFP4 pack that keeps a BF16 output head. The plain NVFP4 pack does not load as a capture target, because SpecForge refuses a quantized output head. The reports record the settings and the input and checkpoint checksums ([first](backends/sglang/results/rtx_pro_6000_tendem_v2/REPORT.md#conditions), [later](backends/sglang/results/rtx_pro_6000_tendem_clean/REPORT.md#conditions)).

## CUDA: a 4-bit drafter

The [record](backends/sglang/results/rtx_pro_6000_tendem_nvfp4/REPORT.md) of 2026-12-01 has the receipts for this section: the first host of [the published drafter's record](#cuda-the-published-drafter) and a fourth rented RTX PRO 6000 host of four GPUs, the same engine, pack, route and prompts.

**What it is.** [AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4), an experimental model: `B16L42` with the 15 MLP matrices of its five layers (1.34 of 1.92 billion parameters) stored and multiplied in NVFP4, the 4-bit format of the target pack's MLP, with 4-bit activations. AX Quant's codec rounds the weights to nearest; nothing is trained. Attention and the other projections stay in BF16. The drafter's weights take 1.95 GB on the GPU against 3.72 GB.

**What it needs.** SGLang 0.5.23 builds its DFlash2 drafter in BF16 whatever the checkpoint says, so a quantized checkpoint does not load. The lanes run with [`draft_quant/sitecustomize.py`](backends/sglang/results/rtx_pro_6000_tendem_nvfp4/draft_quant/sitecustomize.py), an import hook that turns that one attribute on in every server process; the engine then loads and serves the checkpoint unchanged. It patches a class of another project, so it is an opt-in for experiments on the versions measured, and the BF16 drafter stays the default.

Speed against `B16L42` in BF16, served before and after on the same GPU, lattice tree, one request, 200 prompts × 256 tokens. `--fp4-gemm-backend` is a server flag: the study scripts pin CUTLASS and the engine's default on this GPU is cute-dsl.

| Host, GPU | FP4 backend | 4-bit against BF16 | Code | Math | Chat |
| --- | --- | --- | --- | --- | --- |
| first, GPU 1 | CUTLASS | +3.5% (0.2 to 6.8) | −2.6% | +6.5% | +5.9% |
| first, GPU 1 | cute-dsl | +4.6% (1.4 to 7.8) | +1.5% | +7.2% | +5.4% |
| fourth, GPU 0 | CUTLASS | +3.6% (0.1 to 7.1) | −3.4% | +8.9% | +5.8% |
| fourth, GPU 1 | CUTLASS | +5.7% (1.8 to 9.7) | +8.0% | +7.5% | +4.0% |
| fourth, GPU 2 | cute-dsl | +4.7% (1.4 to 7.9) | +1.7% | +7.4% | +5.4% |
| fourth, GPU 3 | cute-dsl | +4.1% (1.1 to 7.0) | +0.5% | +6.1% | +5.4% |

Against the public drafter on the fourth host it is 7.4% (CUTLASS) and 9.1% (cute-dsl) faster, where `B16L42` in BF16 is 3.7% and 4.3%. At four and eight requests it is 4.5% and 1.7% faster than `B16L42` on the lattice tree with CUTLASS, 4.3% and 4.1% with cute-dsl, and 3.9% to 6.3% on the batched tree.

Task quality on the fourth host, 921 problems, one run per lane:

| FP4 backend | Direct decoding | Public drafter | `B16L42` BF16 | 4-bit |
| --- | --- | --- | --- | --- |
| CUTLASS | 845 | 851 | 845 | 844 |
| cute-dsl | 845 | 850 | 845 | 852 |

With CUTLASS the 4-bit drafter loses 17 problems that direct decoding passes and gains 16; with cute-dsl it loses 13 and gains 20. On the counts the gate is met with cute-dsl and one problem short with CUTLASS. Neither differs significantly from direct decoding (sign test p = 0.30 and 1.0), and a checkpoint's count moves by more than that between backends and hosts.

The gain is the cheaper matrix products, not acceptance: the same rounded weights served in BF16 read +0.6% (−2.8 to +4.3) over all prompts, which does not exclude a small cost. On the holdout's 60 code prompts the 4-bit drafter accepts fewer tokens a verify pass in five of six comparisons; on 300 code prompts afterwards its verify rounds are within the interval of the BF16 drafter's (+1.9%, −2.8 to +6.7) and it is 4.2% faster, so that reading is what 60 prompts give and not a shown loss. Only this checkpoint was converted, and its activation scales come from 90 prompts.

## MLX

The lab notebook is [backends/mlx/benchmarks/results/ax-draft-scale/](backends/mlx/benchmarks/results/ax-draft-scale/README.md). Qualify speed on Apple M5 or later, against DFlash2 on the same host, target pack, tokenized prompts, output limits and warm-up. Report decode throughput, service throughput and whether the token stream matches direct decoding. M2 and M4 numbers in that notebook are development results. `qualify_fitted_draft.py` records whether the host is M5 or later as `qualifying_hardware`.

`compare_dflash2.py` is the serving harness. Its lane is `direct`, `adaptive` (DFlash2), `ax-draft` or `target-mtp`. It strips ambient `AX_*` variables and maps `--ax-fitted-*` flags onto the experiment environment. `qualify_fitted_draft.py` runs paired repeats, compares each stream with direct decoding, and fails the run if an expected log marker is missing. Adding a switch means the Rust read and its log marker, the harness flag, and the qualifier's flag, expected marker and metadata.

The scripts under `research/` compare self-fed four-token proposals, quantization and teacher-state alignment. They take explicit input and output paths and need `mlx`, `mlx_lm` and `numpy`. Run them from `research/`. Most execute at module top level, and several have hyphenated names, so they are not importable libraries. `fit_recurrent_context.py` is the most complete of the fitted-block forks. Its objectives include `state`, `margin`, `suffix-ffn`, `capture-readout` and `retrieval`.

Two small safetensors files in the repository are fixtures for the routing gates (`compact-mtp-prompt-gate.safetensors`, `resident-context-gate.safetensors`). Target and draft checkpoints are passed by path.

Record teacher continuations with `research/capture_teacher_rollouts.py`. Gather the quantized embedding rows with `research/prepare_rollout_embeddings.py`.

### Retrieval readout

A fitted PCA projection retrieves candidate rows from the compact vocabulary. The native runner then scores those rows with the original Q3 weights and biases. Target verification still uses the full target model.

Capture reached draft states with `research/fit_recurrent_context.py --objective capture-readout`. Fit a sidecar with:

```sh
python3 research/screen_factorized_readout.py \
  --rows ROWS --head HEAD --readout READOUT \
  --output report.json --export SIDECAR
```

`--selection-recall` sets the coverage target used to choose a sidecar. `--candidate-counts` lists the candidate counts tried on the selection split. For a serving run, pass `--retrieval-head SIDECAR` to `qualify_fitted_draft.py`. The sidecar's `retrieval.json` binds its tensors to the compact vocabulary by SHA-256 and rejects unknown fields. `--indexed-q3` scores the retrieved rows with the Metal kernel. The qualification log records when that kernel is used.

`research/screen_factorized_readout.py --export` writes the sidecar and `mtp/retrieval_readout.rs` reads it. A format change has to land in both.

## License

AX Tendem is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Releases before 2026-11-30, up to and including commit `b24a16f`, were published under the MIT License. Copies obtained under those terms keep them.

Files imported from AX Engine and AX Engine for SGLang keep Apache-2.0 and their own notices. The upstream revisions are in `backends/sources.json`. Code reused from MIT-licensed projects keeps its MIT notice, including the SpecForge lines quoted by `specforge-realized-anchors.patch`.

Target and draft checkpoints and their training datasets follow their publishers' terms. The Qwen3.8-27B public DFlash2 drafter is Apache-2.0. The pinned RadixArk Qwen4-35B-A3B-Dflash2 snapshot contains no license file or license declaration. The 35B experiment distributes code and measurements. A drafter fine-tuned from it is a modified copy of those weights. The licence grants no right to use the Tendem or AX Tendem names.
