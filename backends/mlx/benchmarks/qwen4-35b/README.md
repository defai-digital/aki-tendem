# Qwen4-35B-A3B Tendem development experiment

On a held-out set of four topics in twelve languages, fitting the native Qwen MTP at 384 routed expert channels saved 125 verification rounds per pass relative to width 256. The wider checkpoint produced 47.42 tokens/s and direct decoding produced 48.85 on the M2 Ultra. [Width, precision and memory study](compact-width.md)

Giving the independent drafter access to Qwen4's four pre-mixer residual streams reduced verifier rounds on all four short evaluation panels. On M2 Ultra it remained 6.19–8.32% slower than direct decoding. [Input ablation, timing and verifier cost](feature-streams.md)

The independent 1.5 MiB feature drafter was retrained on 96 direct requests. The validation-selected student used 879 verifier rounds on the 36-prompt holdout, down from 910. On 16 Evolution prompts it used 415, down from 416. [Data coverage, output-basis ablation and paired serving](feature-basis.md)

The Qwen4 native MTP student uses a 46.9% smaller dedicated checkpoint. On M2 Ultra it matched all 1,635 direct output tokens in each pass over 52 prompts and delivered essentially the same throughput as full native MTP. A separately trained 1.5 MiB feature drafter also matched all 52 direct outputs and ran 6.6–6.8% slower than direct on M2 Ultra. [Independent MTP benchmarks and reproduction](native-mtp.md) [Two-token verification on identical prefixes and complete requests](native-pair.md)


The parent is the 395,158,784-parameter BF16 DFlash2 drafter for Qwen4-35B-A3B. Its 81 tensors omit the embedding and output head, which come from the target. The block has one anchor and seven proposals. The draft uses causal attention, hidden size 2,048, mask ID 248077 and target layers 19, 23, 27, 31 and 35. In the pinned AX runtime, tap *k* reads the prepared attention input of layer *k+1* after the target's PLE and HC operations. The 27B training preset uses a different width, mask ID, tap list and within-block visibility. [RadixArk model card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7/README.md) · [35B canonical training preset](../../../sglang/training/tendem/qwen4-35b-dflash2.yaml)

## Experiment

The shared target head supplies 16 unary candidates per slot. The DFlash2 selector adds a learned transition score for each candidate given its predecessor. If the correct token is in the set, changing these scores can recover a rejected proposal. A miss outside the set requires changing candidate generation. We measured both kinds of first rejection on actual target-verified prefixes. This follows the on-policy rejection analysis described in Draft-OPD and uses the selector factorization in SpecForge. Only verified slots through the first mismatch get labels. [Draft-OPD](https://github.com/Simplified-Reasoning/Draft-OPD) · [SpecForge selector at the training revision](https://github.com/sgl-project/SpecForge/blob/01ee4bd792fc03f449949442eea1172c21eb3ab6/specforge/modeling/draft/heads/candidate_selector.py)

Six fixed calibration prompts select a multiplier from 0.5 to 1.5, spaced by 1/16. The criterion is cross-entropy on covered, verified decisions, averaged within each prompt and then across prompts. The export multiplies the selector's hidden projection in FP32 and rounds it back to BF16. The resulting scores can differ slightly from multiplying the parent scores after projection. The six different holdout prompts compare the exported model with the public parent and direct greedy decoding. All runs disable thinking and allow up to 40 new tokens. The bounded AX runtime verifies with singleton target steps and the trace synchronizes the device. These runs measure proposals, rounds and output agreement. They do not measure production throughput.

## Measured result and decision

On the M2 Ultra, the best global multiplier on the calibration grid was **1.0**, the public value. The exported control has the same tensor values in a reserialized safetensors file. On six held-out prompts, the public parent and this control each emitted 240 tokens in 64 rounds. All six output token sequences matched direct decoding. The identical first-slot unary and edge scores on all six prompts also check the export at this scale. This run establishes a baseline; it produced no improved weights. [Per-prompt results](results.json)

| Observed decisions | Calibration | Holdout |
| --- | ---: | ---: |
| Verified proposals | 228 | 224 |
| First rejections | 71 | 49 |
| Rejected with gold in the 16 candidates | 60 | 43 |
| Rejected with gold outside the 16 candidates | 11 | 6 |
| Rejected with gold ranked second after transition scoring | 33 | 22 |
| Accepted because the selector corrected the unary first choice | 9 | 27 |
| Rejected after the selector changed a correct unary first choice | 3 | 5 |

The final two rows use the same observed predecessor and prefix. A live unary-only run would visit other prefixes. On this sample most misses arise at the final ranking step, but the selector already makes more corrections than errors relative to the unary first choice. Of the 43 covered holdout misses, **38** also had an incorrect unary first choice. These measurements localize the decision where acceptance fails. They do not identify which learned component or training dataset caused the error.

### Training feature replay

Two fixed prefixes, 36 and 37 tokens long, ran through the Rust serving engine and a separate MLX-VLM teacher on the same AXQ weights. Both teachers chose the same anchor in each case. The replay uses the canonical public drafter, SpecForge's training block preparation, the AXQ embedding materialized in BF16, and the target head. The same anchor and weights are used in each row. The table reports intersection size with the serving engine's first-slot top 16 and the mean absolute error in the total selector scores on those same 16 IDs. [Inputs](feature-requests.json) · [Measurements by tap and prefix](feature-results.json)

| Input to the replay | Candidates shared, chat / code | Score error, chat / code |
| --- | --- | --- |
| Serving draft hidden state fed to the head and selector | 16 / 16 | 0.000 / 0.000 |
| Five serving taps fed to the full training drafter | 16 / 16 | 0.031 / 0.129 |
| MLX-VLM prepared attention input at the next layer | 15 / 14 | 0.256 / 0.388 |
| MLX-VLM ordinary layer capture | 10 / 10 | 2.049 / 1.230 |
| Serving taps cyclically permuted before fusion | 6 / 1 | 3.998 / 7.913 |

The top-16 measure compares membership. With serving taps, 11 of 16 positions matched in chat and 14 of 16 in code. The embedding rows matched exactly. With the correct capture point, the relative L2 difference between the two implementations' target features ranged from 0.094 to 0.221 across ten comparisons. With ordinary MLX-VLM capture it ranged from 1.797 to 2.628. Substituting the prepared attention input recovered the served first proposal on both prefixes; ordinary capture changed the chat proposal. These are first-block checks on Apple Silicon. The residual differences across target implementations have not been attributed to a particular operator. For a small same-runtime training experiment, the serving taps give the closest measured input. CUDA training capture needs its own comparison on the intended target.

### Rejections on 24 additional prompts

Twelve coding and twelve chat prompts from separate lists ran on the unchanged public drafter, using the same greedy AXQ route with 40 generated tokens per prompt. All counts below use reached verification decisions, including each round's first rejection. [Prompts](prompts.json) · [Counts and score margins](ranking-results.json)

| | Coding | Chat |
| --- | ---: | ---: |
| First rejections | 116 | 191 |
| Correct token inside the top 16 | 109 (94%) | 139 (73%) |
| Correct token outside the top 16 | 7 | 52 |
| Correct token ranked second after transition scoring | 50 | 56 |
| Correct unary choices lost / wrong unary choices corrected by the selector | 10 / 39 | 13 / 29 |

The coding result motivates improving order within the existing candidate set. In chat, 52 misses could not have been repaired by reranking those 16 candidates. MiniMax M4 suggested checking whether whitespace or punctuation deserved a separate transition scale. When the **target** token consisted entirely of ASCII whitespace or punctuation, coding had 17 rejections in 147 comparisons and chat had 21 in 96. For all other target tokens the counts were 99 in 304 and 170 in 370. These descriptive rates depend on the prompt mix. They do not establish whether changing the **candidate's** transition scale helps. Keep the public weights as the baseline and use fresh prompts to evaluate any follow-up change in rounds, speed and task quality.

### Two transition scales on 24 fresh prompts

We fitted separate multipliers for successor tokens made entirely of ASCII punctuation or whitespace (0.850) and all other IDs (0.775). The fit used 858 verified decisions where the target token was in the top 16, drawn from the preceding 12 coding and 12 chat prompts. Each prompt had equal weight. The grid ranged from 0.5 to 1.5 in steps of 0.025 with a quadratic penalty of 0.02 toward the public values. Only rows of the BF16 successor codebook were scaled. Repeating the export produced identical checkpoint bytes.

The independent panel contained 12 new coding and 12 new chat prompts. All 24 outputs from each drafter matched direct greedy decoding on the M2 Ultra, for 960 tokens per lane. On all 24 shared initial decisions, the unary candidates and scores matched. The largest relative L2 difference between the served candidate transition scores and the scaled parent scores on those first slots was 0.58%. [Per-prompt results and checkpoint hashes](group-results.json)

| Live verification rounds | Public DFlash2 | Two-scale candidate |
| --- | ---: | ---: |
| Coding | 151 | 151 |
| Chat | 206 | 205 |
| Total | 357 | 356 |
| Output tokens per round | 2.689 | 2.697 |

The candidate used fewer rounds on six prompts, more on six, and the same number on twelve. Total rounds changed by **−0.28%**. A paired bootstrap over prompts within each domain (10,000 draws, seed 42) gave a 95% interval of **−2.97% to +2.29%**. The panel covers short greedy continuations with a 40-token cap. Production throughput and benchmark task scores remain unmeasured.

On the fixed public paths, rescoring in FP32 recovered 14 correct choices and lost eight. Conditional loss on covered decisions fell from 0.9677 to 0.9586 on the new prompts. After a choice changes, the live BF16 drafter can see a different predecessor and visit different slots. Its measured gain was one round. Across the two live paths, reducing the transition weights reduced both helpful overrides of the unary first choice (79 to 68) and harmful overrides (24 to 12).

Keep the public weights as the 35B reference. The next experiment should test whether the current context can predict when to override the unary first choice. Freeze the public candidate generator and compare a small update to the selector's hidden projection with the unmodified parent. Use serving features from both helpful and harmful choices for training and a fresh prompt panel to measure rounds. The 70 public rejections with the target outside the top 16 require a separate candidate-generation experiment.

## Reproduce on Apple Silicon

Use the Apple Silicon instructions in the pinned runtime card for MLX, tokenizer dependencies, AX Engine, the base patch and the target pack. The three shell variables below are paths to the already patched engine checkout, the target directory and the unmodified RadixArk serving snapshot. Set `BENCH` to this directory's absolute path. The extra Rust source adds a diagnostic command that keeps the target resident across prompts. It opens a new decoding state for each request. [Pinned AX runtime](https://huggingface.co/AutomatosX/AX-Qwen4-35B-A3B-MLX-DFlash2-Runtime/tree/5a3b337e86f8e59a123f918a98201a715a756f77) · [Pinned AXQ target](https://huggingface.co/AutomatosX/AX-Qwen4-35B-A3B-MLX-AXQ-MXFP4-MTP/tree/1223ed42b237f1b624de66bd8913842a264b6179) · [Pinned draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)

```sh
git -C "$ENGINE" apply "$BENCH/selector-trace.patch"
cp "$BENCH/qwen4_selector_panel.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/"
(cd "$ENGINE" && cargo build --locked -p ax-engine-mlx --bin qwen4_selector_panel)
BIN="$ENGINE/target/debug/qwen4_selector_panel"
python "$BENCH/panel.py" --engine "$BIN" --target "$TARGET" --draft "$PARENT" \
  --split calibration --out calibration.json
# This step needs PyTorch and safetensors.
python "$BENCH/calibrate.py" --parent "$PARENT" --trace calibration.json --out candidate
export AX_TENDEM_QWEN4_DRAFT_SHA256=$(shasum -a 256 candidate/model.safetensors | cut -d' ' -f1)
(cd "$ENGINE" && cargo build --locked -p ax-engine-mlx --bin qwen4_selector_panel)
python "$BENCH/panel.py" --engine "$BIN" --target "$TARGET" --draft "$PARENT" --split holdout --out parent.json
python "$BENCH/panel.py" --engine "$BIN" --target "$TARGET" --draft candidate --split holdout --out candidate.json
python "$BENCH/panel.py" --engine "$BIN" --target "$TARGET" --split holdout --out direct.json
python "$BENCH/compare.py" --parent parent.json --candidate candidate.json --direct direct.json \
  --receipt candidate/calibration.json
```

For a full fine-tune, prepare a canonical parent with the existing SpecForge environment at commit `01ee4bd`. The importer compares the serving configuration with the canonical export, validates the complete tensor map and checks all saved tensor values byte for byte. This step has been run on the real 35B checkpoint. A full training run still needs a confirmed 35B target capture path and training data from that target.

```sh
TRAINING="$BENCH/../../../sglang/training/tendem"
python "$TRAINING/restore_native_draft.py" "$PARENT" canonical-parent \
  --draft-config "$TRAINING/qwen4-35b-dflash2.yaml"
```

## Execution path reviewed

The Qwen4 SGLang image supplies a source snapshot, `cd1dc284`, in layer `sha256:6089b8ec08f1aca52a7f7ca842a05feb8d98386fcb05112b8ba6ca6b7f292ab9`. The public model card names `e5465283` for its GB300 measurements. We inspected the image source and the pinned MLX implementation. Exact numerical parity with the card's CUDA build has not been established. [SGLang Qwen4 image](https://hub.docker.com/r/lmsysorg/sglang/tags?name=qwen4-amd64)

1. **Read the verified prefix.** In the image, `configs/qwen4_exp.py` maps the Qwen4 MoE architecture to its implementation. The Qwen capture setup shifts each configured index by one. In `models/qwen4_exp.py`, `_attn_mix` adds the layer's PLE contribution when present and applies the learned hyper-connection mix. `_prepare_attn_stage` then captures the prepared input. Concatenating the five 2,048-wide feature rows gives the draft's fusion projection 10,240 inputs per verified token. A generic hook on five transformer block outputs could collect tensors of the expected shape with different values.
2. **Draft seven positions.** In `speculative/dflash_worker_v2.py`, the target's known token goes in slot zero. The remaining seven slots start as mask ID 248077. One five-layer causal draft forward computes hidden vectors for all seven positions with the verified prefix as context. Causal visibility over masked positions supports this parallel forward. The draft reuses the target embedding and output head.
3. **Select one path.** The shared head supplies the 16 highest unary scores at each position. In `models/dflash.py`, the selector adds a learned transition from the preceding token. At the first slot that predecessor is the target anchor. At later slots it is the previous draft choice. SGLang builds a lattice and walks a path. The bounded MLX implementation computes the row it needs at each step. The 16 candidates per slot do not imply 16 paths sent to the verifier.
4. **Verify and resume.** The public CUDA evaluation uses block verification and reports both sampled and greedy acceptance. The local MLX reference compares greedy tokens in order with singleton target steps. Matching tokens extend the prefix, and the first disagreement supplies the target correction for the next round. Rewards or labels for later positions on that discarded draft path would be misaligned. This experiment studies the local greedy rule.

The inspected SpecForge DFlash2 objective has full-vocabulary unary supervision and selector supervision when the target appears in the top-k set. Its training config and the RadixArk serving export establish the model interface. The public checkpoint does not disclose its complete training mix or loss history. [SpecForge DFlash2 objective](https://github.com/sgl-project/SpecForge/blob/01ee4bd792fc03f449949442eea1172c21eb3ab6/specforge/algorithms/objectives/protocols/dflash2.py)

In the local z-lab DFlash reference, the generic MLX layer hook stores the selected block's returned output. That hook and the Qwen4 prepared attention input above have different definitions. Reusing the generic hook for Qwen4 requires a tensor-level comparison. [Reference hook at the reviewed revision](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model_mlx.py#L507-L536)

## Reproduce the feature and ranking diagnostics

Use the pinned engine, target and drafter above. The patch below applies after the selector trace patch. The feature requests limit generation to two tokens so there is only one draft block per request. The capture records the prefix IDs and anchor as well as the tensors. The independent teacher used MLX 0.32.4 and MLX-VLM commit `f7fcdbe3`. The CPU replay used PyTorch 2.15.0 and SpecForge `01ee4bd`. Set `MLX_PY` and `SF_PY` to the respective Python interpreters. The independent embedding export uses about 1 GB of scratch space.

```sh
git -C "$ENGINE" apply "$BENCH/feature-trace.patch"
(cd "$ENGINE" && cargo build --locked -p ax-engine-mlx --bin qwen4_selector_panel)
AX_TENDEM_SELECTOR_TRACE=1 AX_TENDEM_FEATURE_TRACE=1 "$BIN" "$TARGET" --dflash2 "$PARENT" \
  < "$BENCH/feature-requests.json" > served.jsonl 2> served.trace
"$MLX_PY" "$BENCH/capture_features.py" --target "$TARGET" --requests "$BENCH/feature-requests.json" --out captures
"$SF_PY" "$BENCH/replay_features.py" --canonical canonical-parent --target "$TARGET" \
  --requests "$BENCH/feature-requests.json" --trace served.trace --captures captures
for split in coding chat; do
  "$MLX_PY" "$BENCH/panel.py" --engine "$BIN" --target "$TARGET" --draft "$PARENT" --split "$split" --out "$split.json"
done
"$MLX_PY" "$BENCH/ranking_diagnostics.py" --coding coding.json --chat chat.json --target "$TARGET"
```

## Reproduce the two-scale selector experiment

Use the coding and chat parent traces from the preceding commands. The fit needs NumPy, tokenizers, CPU PyTorch and safetensors. The evaluation needs NumPy and tokenizers. The engine embeds the permitted derived checkpoint hash at build time. Run all three evaluation lanes with that same binary.

```sh
"$SF_PY" "$BENCH/group_calibration.py" --parent "$PARENT" --target "$TARGET" \
  --coding coding.json --chat chat.json --out grouped-candidate
export AX_TENDEM_QWEN4_DRAFT_SHA256=$(shasum -a 256 grouped-candidate/model.safetensors | cut -d' ' -f1)
(cd "$ENGINE" && cargo build --locked -p ax-engine-mlx --bin qwen4_selector_panel)
"$MLX_PY" "$BENCH/panel.py" --engine "$BIN" --target "$TARGET" --split selector_test --draft "$PARENT" --out grouped-parent.json
"$MLX_PY" "$BENCH/panel.py" --engine "$BIN" --target "$TARGET" --split selector_test --draft grouped-candidate --out grouped-derived.json
"$MLX_PY" "$BENCH/panel.py" --engine "$BIN" --target "$TARGET" --split selector_test --out grouped-direct.json
"$MLX_PY" "$BENCH/group_eval.py" --target "$TARGET" --parent grouped-parent.json \
  --candidate grouped-derived.json --direct grouped-direct.json --receipt grouped-candidate/calibration.json
```

## Context-dependent selector projection

The selector multiplies 256 projected hidden channels by the predecessor embedding, then scores 16 successor embeddings. Tendem learns a bounded gain for each channel and folds it into the corresponding row of the public BF16 hidden projection. This needs no additional serving operation. The training loss is 16-way cross-entropy on verified decisions where the target token is present, with equal prompt weights. We compared three regularization strengths and the unchanged parent on separate development prompts. GLM 5.4 contributed the bounded-gain and margin-binning design. MiniMax M4 reviewed the timing controls.

The 24 training prompts supplied 858 covered decisions and the 24 development prompts supplied 855. Reconstructing the served edge scores from the predecessor-weighted features and successor weights had relative L2 error below 0.17% on both splits. The selected regularization coefficient was 1.0. Development conditional loss moved from 0.96766 to 0.96639. On the fixed development paths, the update recovered 14 decisions and lost seven. All 21 switches occurred at a public top-two score gap below 1.0. Among the 61 covered decisions with a gap below 0.25, the public selector got 17 correct and the fitted selector got 23. This diagnostic uses only the parent's reached candidates. [Margin breakdown](projection-margins.json)

The independent speed panel interleaves 12 HumanEval, 12 GSM8K and 12 chat requests. Each is capped at 128 output tokens. The optimized MLX build times each resident request from prefill through greedy generation with tracing off, and excludes loading and the warm-up request. Each clock comparison uses the same tokenized inputs and target. Public, candidate and direct all produced identical output on 36/36 requests (3,890 tokens per route). Public used 1,036 verification rounds and Tendem used 1,040. All three passed 2/12 HumanEval tests and 4/12 numeric math checks at this cap. Chat output agreement was 12/12; no independent chat rubric was scored. [Task checks](projection-quality.json)

On the M2 Ultra, the public–candidate–public timing sequence measured **40.82, 43.65 and 43.51 output tokens/s**. Direct decoding measured 50.02 tokens/s. The public baseline drifted by 6.58% across passes. We therefore ran a second comparison with both drafters resident, alternating their order on each prompt and reversing it on a second pass. Both models reproduced every token and round count from their original runs. The result was **43.25 tokens/s for public and 43.13 for Tendem**, a **−0.28%** throughput change (paired, domain-stratified bootstrap 95% interval **−0.49% to −0.07%**, 10,000 samples, seed 754). The two passes gave −0.26% and −0.31%. Treat the public drafter as the baseline. The timing interval describes prompt variation on this host. [Timing results and per-prompt observations](projection-results.json)

After export, 98.12% of the projection elements changed. The BF16 update retained 99.99% of the intended update's L2 norm. Relative L2 error of the update itself was 1.02%. The data therefore show a small development ranking gain that did not transfer to held-out rounds or speed. A larger controlled fit can test whether mixing projection channels improves decisions.

A follow-up fitted a diagonal plus rank-four correction on 96 training prompts and selected the second epoch on 24 separate prompts. On 1,545 covered development decisions, loss fell from 0.61452 to 0.61126, with 20 decisions recovered and nine lost. The separate 36-prompt speed panel produced the same 4,177 direct output tokens with both models. Verification rounds fell from 1,116 to 1,109, while throughput moved from 43.140 to 43.164 output tokens/s (+0.056%, paired 95% interval −0.081% to +0.191%). Seven fewer rounds did not establish a speed improvement on this host. [Fit, checkpoint hashes and per-prompt timings](channel-mix-results.json)

A further experiment fitted context-dependent corrections for 97 frequently observed outputs using 96 training and 24 separate selection prompts. At load it replaced 97 rows in a private full BF16 draft head; the target still used its own head. The fit recovered eight covered top-one decisions and lost five on the 1,545 selection decisions. Two 12-request live validation panels each saved two rounds. On the 36-request speed evaluation, stock measured 44.097 and the private fitted head 43.875 tokens/s (−0.503%, paired 95% interval −0.605% to −0.403%), with 1,116 and 1,117 rounds and identical 4,177 output tokens. The comparison does not isolate the cost of storing the private head. The result does not support promoting this variant. [Readout fit and paired clocks](draft-row-results.json)

### Reproduce the projection fit and speed comparison

Use the pinned engine and public snapshot described above, with the selector and feature tracing patches applied. Apply the projection patch, then compile the diagnostic runner. Run the coding, chat and selector_test splits with the public drafter, using the same binary for all three.

```sh
git -C "$ENGINE" apply "$BENCH/projection-trace.patch"
cp "$BENCH"/qwen4_{selector,paired}_panel.rs "$ENGINE/crates/ax-engine-mlx/src/bin/"
(cd "$ENGINE" && cargo build --locked -p ax-engine-mlx --bin qwen4_selector_panel)
for split in coding chat selector_test; do
  AX_TENDEM_PROJECTION_TRACE=1 "$MLX_PY" "$BENCH/panel.py" --engine "$BIN" --target "$TARGET" \
    --draft "$PARENT" --split "$split" --out "$split.json"
done
OMP_NUM_THREADS=4 "$SF_PY" "$BENCH/fit_projection.py" --parent "$PARENT" \
  --coding coding.json --chat chat.json --selector-test selector_test.json --out projection-candidate
"$SF_PY" "$BENCH/selector_margins.py" --development selector_test.json --parent "$PARENT" \
  --receipt projection-candidate/calibration.json
export AX_TENDEM_QWEN4_DRAFT_SHA256=$(shasum -a 256 projection-candidate/model.safetensors | cut -d' ' -f1)
(cd "$ENGINE" && cargo build --release --locked -p ax-engine-mlx --bin qwen4_selector_panel --bin qwen4_paired_panel)
```

Set `HUMANEVAL` and `GSM8K` to the test parquet files in the pinned snapshots. The preparation command verifies both file digests and requires PyArrow and Transformers. Set `RELEASE` to the release build directory. The output plan records the row IDs, token IDs and target identity. [HumanEval snapshot](https://huggingface.co/datasets/openai/openai_humaneval/tree/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544) · [GSM8K snapshot](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866)

```sh
"$MLX_PY" "$BENCH/projection_panel.py" prepare --humaneval "$HUMANEVAL" --gsm8k "$GSM8K" \
  --target "$TARGET" --out plan.json
panel() { "$MLX_PY" "$BENCH/projection_panel.py" run --engine "$RELEASE/qwen4_selector_panel" \
  --target "$TARGET" --plan plan.json "$@"; }
panel --draft "$PARENT" --out before.json
panel --draft projection-candidate --out fitted.json
panel --draft "$PARENT" --out after.json
panel --out direct.json
python -c 'import json; r=[c["request"] for c in json.load(open("plan.json"))["cases"]]; print(json.dumps([dict(r[0],max_new_tokens=24),*r]))' > paired-input.json
"$RELEASE/qwen4_paired_panel" "$TARGET" "$PARENT" projection-candidate < paired-input.json > paired.jsonl
"$MLX_PY" "$BENCH/projection_results.py" --plan plan.json --before before.json --candidate fitted.json \
  --after after.json --direct direct.json --receipt projection-candidate/calibration.json --crossed paired.jsonl \
  --crossed-engine "$RELEASE/qwen4_paired_panel"
```

The quality command runs generated functions against the HumanEval assertions in fresh, network-disabled, read-only containers. Set `IMAGE_ID` to the local immutable image ID of a Linux Python image with a `python` command. The math check compares the number at the end of the generated answer with the gold numeric answer.

```sh
"$MLX_PY" "$BENCH/projection_quality.py" --image "$IMAGE_ID" --target "$TARGET" \
  --humaneval "$HUMANEVAL" --gsm8k "$GSM8K" --public after.json --candidate fitted.json --direct direct.json
```

## Compact draft head on Qwen4-35B-A3B

The target's shared output matrix has 248,320 rows of 2,048 BF16 values (1.02 GB). The Tendem adapter gathers 66,234 of those rows at load time and uses them to propose tokens. It converts the 16 highest-scoring compact IDs back to tokenizer IDs before applying the DFlash2 transition scores. When the verified anchor falls outside the list, that round uses the full head. The target still verifies every token using its full output matrix. Large draft projections use MXFP4. The selector and its 256 fitted channel gains use BF16.

The list contains the first 65,536 tokenizer IDs plus 698 additional IDs drawn from the training traces and stop tokens. We built it with 24 original coding/chat requests and 24 new training requests. The tokenizer ID prefix is a heuristic. GLM 5.4 raised the risk of lower multilingual coverage and recommended checking remapping. Qwen 4 Max reviewed the fallback, and the Rust regression exercises a non-contiguous vocabulary and an excluded anchor. On the original development traces the list retained 846 of the 855 verified labels present in the public top 16. Token membership alone does not determine whether the selector accepts a proposal.

We chose the configuration on nine development prompts capped at 80 output tokens. Eligible configurations had to preserve the direct outputs and use at most 5% more rounds than stock. The selected candidate measured 43.41 output tokens/s. Public BF16 measured 41.48 before and 41.43 after. The frozen evaluation uses 48 different prompts, with 12 each from HumanEval, GSM8K, English chat and multilingual chat. The last group includes Traditional Chinese and Cantonese. Each prompt has a 128-token cap. Both drafters stay resident, order alternates by prompt, and a second pass reverses that order. Throughput includes prefill and generation. It excludes initial loading and one warm-up. The 95% intervals use 20,000 paired, domain-stratified prompt resamples with seed 20261204. [Frozen inputs](shortlist-holdout.json)

On the M2 Ultra, the complete adapter measured **44.45 output tokens/s**, versus **42.26** for stock public DFlash2, a **5.18%** increase (paired 95% interval **4.71% to 5.65%**). The two passes gave +5.31% and +5.05%. Both routes reproduced all **5,370** direct tokens across 48 prompts in both passes. Direct decoding measured **46.97 tokens/s** in a separate pass. Another inference workload ran on the machine during part of the comparisons. The intervals describe variation across prompts on this shared development host. Deployment performance on M5 and CUDA remains unmeasured. [Measurements by prompt and pass](shortlist-results.json) · [Direct token sequences](shortlist-direct.json)

| Same-session comparison | Public weights, tokens/s | Fitted weights, tokens/s | Change (95% interval) | Verification rounds, public / fitted |
| --- | ---: | ---: | --- | ---: |
| Stock BF16 public vs full Tendem recipe | 42.26 | 44.45 | +5.18% (+4.71% to +5.65%) | 1,809 / 1,877 |
| Same compact head and MXFP4 projections on both | 43.08 | 43.21 | +0.29% (−0.24% to +0.81%) | 1,877 / 1,877 |

The compact recipe reduced cost per verification round. Its 68 extra rounds against stock include 46 on multilingual requests. With both drafters using the same recipe, channel training saved eight multilingual rounds and cost four each in math and English chat. The controlled timing passes changed sign (+0.91%, −0.32%). These measurements establish a throughput gain for the complete configuration on the 48 tested requests. They leave the contribution of trained weights to throughput unresolved.

At the 128-token cap, direct passed 1/12 executable HumanEval checks and 4/12 GSM8K final-number checks. A manual count of sentences or list items met the requested count on 5/6 English chat prompts that specified one. The cable-labeling answer stopped during the third of four requested ideas. The speculative lanes emitted the same answers. Multilingual results measure token agreement, with no independent fluency score. [Task checks](shortlist-quality.json)

The MLX verifier advances the target once per generated token on this route. On six development prompts, timing attributed about 87% of measured phase time to the target step. Testing two-, four- and eight-token verification windows yielded 27.56, 29.71 and 26.93 tokens/s, compared with 41.09 for singleton verification. Respectively 3, 3 and 5 of the six outputs matched direct decoding. All six matched with singleton verification. The packaged runtime uses singleton verification.

A follow-up verified each candidate window from the same saved target state in two ways. One target call processed the window, and a sequence of singleton calls processed the identical input IDs. On six development prompts capped at 12 tokens, the two paths selected different top tokens on 1/90 inspected rows at width four and 1/76 at width two. The early hidden differences spanned multiple layers. At width four and a 64-token cap, setting only the verifier projection policy to `RowExact` matched 2/6 direct outputs at 26.19 tokens/s. Applying it to both projection policies matched 6/6 at 26.32 tokens/s. A clean rebuild of the packaged patch repeated the 6/6 result at 26.12 tokens/s. Projection arithmetic thus affects correctness on this sample. Replaying an accepted prefix after rejection and drafting again after each short window both add work. These measurements do not isolate a GDN or attention kernel.

On a separate M2 Ultra run, the row-exact width-four verifier emitted all 363 direct output tokens on the same six prompts. Of 127 draft rounds, 58 replayed rejected windows, consuming 91 singleton target rows and 23.24% of elapsed time in the recorded replay phases. Width four measured **26.32 tokens/s**. Subtracting those replay phases in full gives **34.29 tokens/s** on the same execution. This estimate gives state saving and restoration zero cost. The measured public singleton route served **40.73 tokens/s**. Direct decoding before and after measured **40.72 and 46.48 tokens/s**. Eliminating the measured replay work alone would still leave width four below both direct measurements. A second run reproduced the 363 output tokens and measured 26.73 tokens/s for width four. Removing its recorded replay phases gives 35.20 tokens/s, compared with 40.49 for the singleton route and 46.38 and 45.59 for direct. Further work on this host should measure the staged target forward itself. The width-four measurement enabled phase logging, and the two direct measurements show host variation. [Per-request costs and output digests](window-replay-cost-results.json) · [Measurement driver](window_replay_cost.py)

Two further runs on the same six prompts separated the initial window from rejection replay. Each produced 363 direct-matching tokens in 127 rounds, evaluated 502 rows in the initial windows, and replayed another 91 singleton rows. The initial window's target forward took 54.57% and 53.97% of total elapsed time. Its CPU greedy selection took 0.88% and 0.89%, its context projection 0.48% and 0.49%, and draft generation 9.30% and 9.48%. Rejection replay took 23.86% and 24.14%. The remaining time includes prompt prefill and work outside the timed phases. Even removing the entire initial-window CPU greedy scan would save less than 1% here. The timings combine all layers of the target forward and do not identify a specific kernel. [Per-request phase times](window-replay-cost-results.json)

Apply the diagnostic overlay to the pinned runtime after the selector, feature and projection trace patches. Build the release `qwen4_selector_panel` and feed it the same request array as the singleton control. Set `AX_TENDEM_VERIFY_WIDTH=4` and `AX_TENDEM_VERIFY_ARITHMETIC=all` for row-exact projections. For the matched-input probe, unset the arithmetic flag and set `AX_TENDEM_MATCHED_WINDOWS=1`. This probe materializes hidden states and logits on the host, so its timings must be discarded. Each stderr row gives the prefix length, window row, first differing layer input (−1 for none), largest hidden and logit differences, both top IDs and window length. [Experimental verification patch](verify-windows.patch)

### Run the adapter

Apply the pinned Qwen4 runtime and the selector, feature and projection patches described above. Copy the two benchmark runner sources from this directory as in the projection reproduction. The following patch then adds the explicit Tendem route to the ordinary inference CLI and both benchmark runners. The recipe reconstructs the tested derived draft locally from the original RadixArk snapshot. It validates the parent, reconstructed draft, target index and tokenizer digests. Use a new destination directory. [Adapter recipe](tendem-shortlist.json)

```sh
git -C "$ENGINE" apply "$BENCH/qwen4-tendem.patch"
"$SF_PY" "$BENCH/prepare_tendem.py" --parent "$PARENT" --target "$TARGET" --out tendem-35b
export AX_TENDEM_QWEN4_DRAFT_SHA256=7994a14ee4dbcffbfd59d804a6be73026a674975049affe179cc51b81bc99c8b
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx \
  --bin qwen4_35b_infer --bin qwen4_selector_panel --bin qwen4_paired_panel)
"$RELEASE/qwen4_35b_infer" "$TARGET" --tendem tendem-35b tendem-35b/tendem.json < request.json
```

The ordinary CLI accepts the pinned tokenizer's `token_ids` and a `max_new_tokens` limit. To reproduce the timing, disable all trace flags and use one release build for both lanes. A dash in the public spec position selects the stock BF16 route. The matched control applies the identical vocabulary and MXFP4 projections to the original public weights.

```sh
export PLAN="$BENCH/shortlist-holdout.json"
python3 -c 'import json,os; r=[c["request"] for c in json.load(open(os.environ["PLAN"]))["cases"]]; print(json.dumps([dict(r[0],max_new_tokens=24),*r]))' > requests.json
AX_TENDEM_TIMED=1 "$RELEASE/qwen4_selector_panel" "$TARGET" < requests.json > direct.jsonl
"$RELEASE/qwen4_paired_panel" "$TARGET" "$PARENT" tendem-35b - \
  tendem-35b/tendem.json < requests.json > stock.jsonl
"$RELEASE/qwen4_paired_panel" "$TARGET" "$PARENT" tendem-35b \
  tendem-35b/public-control.json tendem-35b/tendem.json < requests.json > matched.jsonl
"$MLX_PY" "$BENCH/shortlist_results.py" --plan "$PLAN" --direct direct.jsonl \
  --stock stock.jsonl --matched matched.jsonl --direct-engine "$RELEASE/qwen4_selector_panel" \
  --paired-engine "$RELEASE/qwen4_paired_panel" > results.json
```

### Four-way follow-up

A separate run kept four routes resident together on the same M2 Ultra. It used the first three quartets from the published holdout, giving three coding, three math, three English chat and three multilingual prompts. Each quartet used a balanced Williams square across four passes, so each route ran in each position for every prompt. The harness checked for other Qwen inference processes and the Rust compiler during measurement, discarded overlapping blocks, and suspended its own trace collection for the timed portions. This checks known sources of contention. Background operating-system activity was still possible.

All four routes reproduced all 1,233 direct tokens on each of four passes. Direct measured **47.64 tokens/s**, stock public **40.09**, compact public **42.29**, and compact Tendem **42.06**. Tendem was **4.92% faster than stock** (paired 95% interval +3.69% to +5.84%), **0.55% slower than compact public** (−1.25% to +0.05%), and **11.71% slower than direct** (−12.42% to −10.84%). The speculative routes used 421, 432 and 431 rounds respectively. This subset reproduces the configuration-level gain with the stock and direct baselines on the same clock. [Four-way results and raw timings by prompt](four-lane-results.json)

To reproduce, copy `qwen4_four_lane.rs` from this directory into `$ENGINE/crates/ax-engine-mlx/src/bin/` after applying the compact-head patch and build the `qwen4_four_lane` release binary with the same checkpoint digest. Split the first 12 requests in `shortlist-holdout.json` into consecutive groups of four. For each group, prepend a warm-up copy of its first request capped at 24 tokens. The binary reads that JSON array from standard input. The four positional model arguments after the target are the public directory, candidate directory, public compact spec, and candidate spec. The analyzer verifies the Williams ordering, unique observations and every generated token before reporting throughput.

```sh
"$RELEASE/qwen4_four_lane" "$TARGET" "$PARENT" tendem-35b \
  tendem-35b/public-control.json tendem-35b/tendem.json < group-0.json > block-0.jsonl
# Repeat for group-4.json and group-8.json, writing block-4.jsonl and block-8.jsonl.
"$MLX_PY" "$BENCH/four_lane_results.py" --plan "$BENCH/shortlist-holdout.json" \
  --direct "$BENCH/shortlist-direct.json" --engine "$RELEASE/qwen4_four_lane" \
  block-0.jsonl block-4.jsonl block-8.jsonl
```

## Distilling narrower draft MLPs

Each of the public drafter's five layers has a gated MLP with 6,144 intermediate channels. We trained two smaller BF16 students from the public checkpoint. The target, the draft's full shared output head, its selector over 16 candidates per slot and the singleton verification rule are identical across all three widths. The change removes rows from the gate and up projections and the corresponding columns from the down projection.

Calibration used 48 coding, math and chat prompts on the public drafter's own trajectories. We recorded eight gated activation vectors per layer in each of 769 draft blocks. Each prompt contributes equal total weight. Within each layer we retained channels with the largest product of mean squared activation and squared down-column norm. A rank-128 regression predicts the removed channels' output from the retained activations. We fit on uncentered principal components with a ridge penalty of 0.015 times the mean diagonal of the feature Gram matrix, fold the correction into the down projection, and export the result in BF16. These checkpoints use ordinary dense projections with a narrower intermediate width. The target owns every committed output token.

| Draft MLP width | Total draft parameters | Random selection, rounds | Activation selection, rounds | Activation selection and fitted weights, rounds |
| ---: | ---: | ---: | ---: | ---: |
| 6,144 (public) | 395,158,784 | — | — | 184 |
| 5,376 | 371,565,824 | 191 | 186 | 181 |
| 4,608 | 347,972,864 | 197 | 188 | 188 |

All six derived checkpoints reproduced all 672 public output tokens on 12 validation requests. The fitted weights reduced held-out layer reconstruction error in all ten layer/width comparisons. Live verification rounds improved over uncompensated selection at width 5,376 and stayed level at 4,608. The selection rule minimizes validation rounds times the fraction of total draft parameters retained, a proxy for inference cost. It selected 4,608 for the independent timing panel. The benchmark uses a separate set of 36 prompts across coding, math, English chat and multilingual chat. [Calibration inputs](mlp-calibration.json) · [Selection and checkpoint identities](mlp-width-selection.json) · [Independent timing inputs](mlp-width-holdout.json)

On the independent M2 Ultra panel, both passes of each lane reproduced all 4,143 direct output tokens. Stock averaged **43.24 tokens/s** and the 4,608-wide fitted model averaged **42.93 tokens/s** (−0.73%, 95% paired prompt interval −1.03% to −0.42%). Verification rounds rose from 1,213 to 1,292. The seven multilingual prompts accounted for 54 of the 79 extra rounds. Dividing whole-request elapsed time by rounds gives 78.99 ms for stock and 74.70 ms for the student, including prefill. The smaller model saved time per round but needed 6.51% more rounds. On the separate layer reconstruction check, the fit recovered only 6.6–17.1% of the discarded output energy across the five layers at this width.

At the 128-token limit the direct outputs passed 0/12 HumanEval cases and 2/12 GSM8K final-answer checks. A manual check found 7/12 chat answers ended with a complete thought. Both speculative routes reproduced those same outputs. These scores describe short, capped generation on this panel. [Crossed timings, domain breakdown and quality checks](mlp-width-results.json)

A further 30 requests were frozen before the 36-prompt timing report, with different coding and math tasks, new chat instructions, and planned output caps of 96 and 192 tokens. The direct-runner preflight rejected 192 because this pinned engine permits 128. Before measuring either drafter we reduced those caps to 128 on both lanes, kept every prompt, and discarded the partial direct run. The predeclared rule repeats width 4,608 if the first paired lower confidence bound exceeds zero and all outputs match direct. Otherwise it evaluates width 5,376 on these untouched requests. [Follow-up inputs](mlp-width-followup.json)

On those 30 new requests, width 5,376 measured **42.23 output tokens/s** against **42.32 for stock** (−0.22%, paired 95% interval −0.52% to +0.07%). All 2,782 output tokens matched direct in both passes of both lanes. Verification rounds increased from 789 to 827, with 30 of the 38 extra rounds on the five multilingual requests. The direct responses passed 4/10 HumanEval tests and 2/10 GSM8K checks. Chat was checked for token agreement. The validation advantage in rounds did not transfer to this independent panel. [Per-prompt timing and task checks](mlp-width-followup-results.json)

### Reproduce the narrower students

Start from the pinned Qwen4 engine with the compact-head patch and benchmark runners described above. Apply the capture patch, build the public runner, and collect both frozen splits. The collector checks the pinned public weights, tokenizer and target index, and verifies stream length against every run's draft-round count. The five MLP streams together require about 0.47 GB at these panel sizes.

```sh
git -C "$ENGINE" apply "$BENCH/mlp-capture.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_selector_panel)
for split in train validation; do
  "$SF_PY" "$BENCH/capture_mlp.py" --engine "$RELEASE/qwen4_selector_panel" \
    --parent "$PARENT" --target "$TARGET" --split "$split" --output "capture-$split"
done
for width in 5376 4608; do
  "$SF_PY" "$BENCH/distill_mlp.py" --parent "$PARENT" --train capture-train \
    --validation capture-validation --width "$width" --output "draft-$width"
done
```

Build the serving binary from the same base without the capture instrumentation. The width patch validates the exact config and model digests together, including the shape and dtype of the three MLP matrices in all five layers. Each export stores its digest pair in `fit.json`. The stock public checkpoint remains accepted in the same binary. All lanes in this experiment use the regular `--dflash2` BF16 route.

```sh
git -C "$ENGINE" apply -R "$BENCH/mlp-capture.patch"
git -C "$ENGINE" apply "$BENCH/mlp-width.patch"
export AX_TENDEM_QWEN4_MLP_PINS=$(python3 -c 'import json; print(" ".join(",".join((a["config"],a["weights"],str(a["width"]))) for w in (5376,4608) for a in json.load(open(f"draft-{w}/fit.json"))["artifacts"].values()))')
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_35b_infer \
  --bin qwen4_selector_panel --bin qwen4_paired_panel)
"$RELEASE/qwen4_35b_infer" "$TARGET" --dflash2 draft-4608/student < request.json
```

For the crossed timing panel, send the same warm-up and requests to the direct runner and to the two resident drafters. The summary checks the alternating order on each pass, compares token IDs with direct decoding, and bootstraps entire prompts within domains.

```sh
jq '[.cases[].request] | [ (.[0] + {max_new_tokens:24}) ] + .' \
  "$BENCH/mlp-width-holdout.json" > width-requests.json
"$RELEASE/qwen4_selector_panel" "$TARGET" < width-requests.json > width-direct.jsonl
"$RELEASE/qwen4_paired_panel" "$TARGET" "$PARENT" draft-4608/student \
  < width-requests.json > width-paired.jsonl
PYTHONPATH="$BENCH" "$SF_PY" - "$BENCH/mlp-width-holdout.json" <<'PY'
import json
import sys
from pathlib import Path
from shortlist_results import jsonl, summarize

cases = json.loads(Path(sys.argv[1]).read_text())["cases"]
result = summarize(cases, jsonl(Path("width-direct.jsonl"))[1:], jsonl(Path("width-paired.jsonl")))
print(json.dumps(result, indent=2))
PY
```

### Allocate channels across layers at fixed parameter count

GLM 5.4 proposed testing whether uniform pruning removes too many channels from sensitive layers. The offline screen keeps the same total width across the five layers. It ranks channels on the training split, evaluates the down-projected sum of the deleted channels at each width, and chooses the allocation with the smallest sum of layer-relative squared errors on training prompts. Only then does it score the chosen widths against uniform pruning on the separate validation prompts. Both sides use uncompensated public activations. Narrowing earlier layers can change later activations in a running student.

```sh
"$SF_PY" "$BENCH/allocate_mlp.py" --parent "$PARENT" --train capture-train \
  --validation capture-validation > layer-allocation.json
```

At the 5,376 budget, the selected layer widths were 5,760, 5,760, 4,992, 5,376 and 4,992. They reduced the validation mean of the five relative squared errors from 0.02218 to 0.02171 (2.09%). At the 4,608 budget the reduction was 0.32%. These comparisons precede ridge fitting. [Per-layer training and validation curves](mlp-layer-allocation.json)

Pass `--allocation layer-allocation.json --width 5376` to `distill_mlp.py` to fit and export all three controls with the selected widths. The exporter checks the budget and hashes of the training and validation receipts. For these models the third field of each compile-time pin lists all five widths separated by `x`, for example `5760x5760x4992x5376x4992`. The loader checks each layer's three projection shapes against its pinned width.

The predeclared rule advances the allocated candidate to an independent 24-prompt comparison only if it reproduces the 672 validation output tokens and uses at most 181 rounds, the live validation result of the equal-parameter uniform student. The 24 prompts differ from both earlier width panels. [Frozen allocation follow-up](mlp-allocation-holdout.json)

All three allocated variants reproduced the 672 output tokens. The fitted and uncompensated allocated models each used 186 rounds, and the random control used 191. The equal-parameter uniform fitted checkpoint used 181 and stock used 184. The allocation missed its advancement criterion, so the frozen 24-prompt panel remains unused. In this run the lower layer reconstruction error did not translate into better verified proposals. [Live controls and checkpoint identities](mlp-allocation-validation.json)

### Fixed-width multilingual calibration

The two independent width panels found that multilingual requests accounted for 54 of 79 and 30 of 38 extra rounds. A follow-up holds width at 5,376, the training budget at 48 prompts and 56 output tokens per prompt, and the fitter, seed and precision fixed. It keeps 24 of the original calibration requests and replaces the other 24 with two different instructions, each in 12 response languages. Token counts and verification rounds can vary across corpora. Compare the resulting weights with the original uniform fitted checkpoint on the same two validation panels. The predeclared criterion requires fewer multilingual rounds, fewer rounds across both panels than the uniform checkpoint, and no more rounds on the original panel than stock. Every validated output must match direct. The frozen 24-case panel is still eligible for this comparison because the allocated student stopped before using it. [Calibration requests](mlp-multilingual-calibration.json)

On the 12 multilingual selection requests, the equal-width baseline used 432 verification rounds, the mixed-data fit 387, and stock 385. On the original 12 requests the counts were 181, 183 and 184, respectively. All outputs agreed with independent direct decoding. The mixed model qualified for independent timing. The original and mixed training captures had 769 and 1,130 verified blocks, respectively, yielding 6,152 and 9,040 activation rows. This controls prompt count and output caps, but the language mix, topics and number of captured states change together. [Selection and per-request counters](mlp-multilingual-selection.json)

On the independent **24-prompt** mixed-domain panel, stock measured **42.510** and the mixed-data student **42.635 output tokens/s** (+0.294%, paired prompt 95% interval +0.024% to +0.577%). In a separate comparison at the identical 5,376 width, the original fit measured 42.344 and the mixed-data fit 42.605 tokens/s (+0.617%, interval +0.286% to +0.929%). The mixed student used 594 verification rounds, compared with 588 stock and 619 at the original 5,376 fit. All lanes reproduced all 2,193 direct output tokens on both passes. The capped direct answers passed 2/8 coding and 2/8 math checks. [Timing observations and task scores](mlp-mixed-first-results.json)

To rebuild the mixed-data weights, use the capture binary from the width experiment and the frozen mixed calibration plan, then fit the same dense width. The student weight digest is `59ff331394989b51195abb89110eee84927911a869873fe7068b41f6979526c3`.

```sh
for split in train validation; do
  "$SF_PY" "$BENCH/capture_mlp.py" --engine "$CAPTURE_ENGINE" --parent "$PARENT" \
    --target "$TARGET" --plan "$BENCH/mlp-multilingual-calibration.json" \
    --split "$split" --output "mixed-$split"
done
"$SF_PY" "$BENCH/distill_mlp.py" --parent "$PARENT" --train mixed-train \
  --validation mixed-validation --width 5376 --output mixed-5376
```

For a block-count control, add `--match-training-capture capture-train` when fitting the mixed corpus. This keeps every verified block of the 24 shared prompts, reserves a block for every replacement prompt, distributes the remaining budget in proportion to available blocks, and samples evenly spaced blocks within each trajectory. All eight positions of each selected block contribute. The exporter records the reference receipt and selected block indices.

With both fits limited to **769 verified training blocks**, the mixed-data student used **389 rounds** on the 12 multilingual validation requests, compared with **432** for the original fit and **387** for the mixed fit using all 1,130 blocks. On the original 12 requests the respective counts were 184, 181 and 183. Both direct output streams (672 tokens per panel) matched. The multilingual benefit therefore persisted at equal block count on these requests. The conclusion applies to this change in training prompts, including their language and subject matter. [Selected blocks, weights and validation counts](mlp-matched-block-results.json)

A second panel freezes 48 further requests for the unchanged mixed-data checkpoint and stock BF16 drafter. It contains 16 coding, 16 math, eight English chat and eight multilingual inputs. The original 24 requests, calibration inputs and prior width panels are excluded. [Confirmation inputs](mlp-mixed-confirmation.json)

On the **48-request confirmation** the unchanged mixed-data student averaged **42.738 tokens/s** and stock averaged **42.810 tokens/s** (−0.168%, paired prompt 95% interval −0.397% to +0.072%). Both passes reproduced all 4,931 direct tokens. The student used 1,409 rounds versus 1,395 for stock. Direct measured 47.194 tokens/s in a separate warm run. All three routes scored 4/16 HumanEval and 2/16 GSM8K at the frozen caps. The first 24-request speed advantage did not replicate on these new inputs. The two estimates are reported separately. [Confirmation clocks and task scores](mlp-mixed-confirmation-results.json)

## Learning additional multilingual output rows

The compact adapter can copy additional tokenizer rows into its draft head. We fitted 1,024 rows using only direct target continuations from six training instructions in each of 12 languages (72 requests). Selection ranks tokens absent from the released vocabulary by observed frequency, breaking ties by token ID. A seeded control adds the same number of random unseen rows. Each has 67,258 rows and uses the same fitted draft weights, precision and verifier.

The frozen evaluation uses four different instructions in those same 12 languages (48 requests). Within its 4,374 direct output tokens the original vocabulary contained 2,421, the expanded random vocabulary contained 2,434 and the learned vocabulary contained 2,901. These are vocabulary-membership counts. The independent timing comparison checks how many proposals the verifier accepts and the elapsed time. Translations of each instruction share a topic. [Training inputs](multilingual-train.json) · [Held-out inputs](multilingual-holdout.json)

The crossed stock comparison measured **38.37 output tokens/s for RadixArk DFlash2 and 41.03 for the expanded Tendem adapter** (+6.95%, paired prompt 95% interval +6.40% to +7.49%). Whole-topic resampling gave +5.55% to +8.36%. The two passes gave +7.00% and +6.90%. Both lanes matched all 4,374 direct output tokens on both passes. The stock drafter used 2,644 verification rounds and the adapter used 2,783. The configuration-level comparison changes both the readout vocabulary and projection precision. [Stock comparison, per-prompt timings and token membership](multilingual-stock-results.json)

The two equal-size heads were run in alternating order on every prompt, reversing order on a second pass. The random control averaged **40.63** and the learned rows **40.94 output tokens/s** (+0.77%, paired prompt interval +0.57% to +0.97%). Both reproduced all 4,374 direct tokens on both passes. Resampling whole topics with all 12 response languages together gave +0.50% to +0.94%. Every topic had a positive point estimate, from +0.35% to +0.97%. The learned rows required 2,783 rounds versus 2,764 for the random rows. These figures compare two compact vocabularies on four topics. [Equal-size comparison and topic sensitivity](multilingual-matched-results.json)

Against the original released compact vocabulary, the learned expansion measured **41.03 vs 40.75 tokens/s** (+0.70%, paired prompt interval +0.49% to +0.91%; whole-topic interval +0.45% to +1.03%). Both lanes matched direct on all requests. The same fitted BF16 checkpoint and quantization settings served both heads. Use the optional learned recipe with `prepare_tendem.py --recipe` to reproduce the expanded head without rerunning the training prompts. [Learned recipe](tendem-multilingual-shortlist.json) · [Comparison against the released vocabulary](multilingual-release-results.json)

```sh
"$SF_PY" "$BENCH/fit_shortlist.py" --engine "$RELEASE/qwen4_selector_panel" \
  --target "$TARGET" --out multilingual-fit
"$SF_PY" "$BENCH/prepare_tendem.py" --parent "$PARENT" --target "$TARGET" \
  --recipe multilingual-fit/learned.json --out multilingual-adapter
```

On a separate replay of 12 of these requests, one per language, the learned rows reduced full-head fallbacks from **368 of 710 rounds** with random rows to **300 of 718 rounds**. The compact head handled 418 rounds with the learned vocabulary, up from 342. Every traced route reproduced the corresponding untraced tokens and counters. This helps explain how throughput can rise while the total number of rounds also rises. [Per-request head selection](multilingual-head-paths.json)

For untimed diagnostics, apply `head-fallback-trace.patch` to the same engine and set `AX_TENDEM_TRACE_HEAD=1`. The runner reports each proposal anchor ID and whether it used the compact head (1) or the full head (0). Count one head record per verified round and check that the traced token IDs and round counts match the original untraced run.

The direct target mixed simplified characters or an English word into all four replies explicitly requesting Taiwan Traditional Chinese. Both size-matched compact heads reproduced those replies exactly. This checks the requested written form on four topics. [Language-form observations](multilingual-language-check.json)

### Combining the mixed-data student and multilingual head

A separate 24-request comparison uses the 5,376-wide mixed-data student with the learned 67,258-row draft head and MXFP4 draft projections. In the matched comparison both lanes use identical token IDs, precision and greedy verification; the public weights retain their original width. A second crossed comparison measures the same candidate against stock DFlash2 with its normal full readout. The two tests estimate the contribution of the smaller fitted model under shared serving settings and the total configuration change, respectively. These requests are new to both the width and vocabulary studies. [Frozen combined-model inputs](combined-holdout.json)

On 24 new requests the combined model measured **44.46 output tokens/s** versus **42.38 for stock DFlash2** (+4.92%, paired 95% interval +4.32% to +5.47%). The mixed student used 655 rounds and stock used 637. With the learned vocabulary and MXFP4 projections on both sides, the mixed student measured 44.50 vs 44.45 for public weights (+0.115%, interval −0.067% to +0.299%, 655 vs 660 rounds). The same 2,270 direct tokens appeared in all four measured lanes on both passes. The direct route independently averaged 48.31 tokens/s. All routes passed 1/8 coding and 2/8 math checks at the test output caps. The trained, smaller model beats stock as a complete configuration on this panel. The matched comparison leaves the throughput contribution of its width and weights uncertain. [Full timings and capped task scores](combined-results.json)

To run the combined candidate, materialize the optional multilingual recipe, then attach its vocabulary to the pinned mixed student. Build the width-aware binary with the mixed student's config digest, weight digest and width listed in `AX_TENDEM_QWEN4_MLP_PINS`. The regular public control needs no width override.

```sh
"$SF_PY" "$BENCH/prepare_tendem.py" --parent "$PARENT" --target "$TARGET" \
  --recipe "$BENCH/tendem-multilingual-shortlist.json" --out multilingual-reference
jq --arg sha "$(jq -r '.artifacts.student.weights' mixed-5376/fit.json)" \
  '.draft_sha256 = $sha' multilingual-reference/tendem.json > mixed-5376/compact.json
"$RELEASE/qwen4_35b_infer" "$TARGET" --tendem mixed-5376/student \
  mixed-5376/compact.json < request.json
```

## Distilling the verified-context projections

The public Qwen4 drafter concatenates five target-layer taps, projects the resulting 10,240 values to 2,048, applies RMS normalization and projects to 2,560 keys and values. This path runs during prefill and as verified tokens enter the prefix. The experiment narrows the two projections together. It keeps the public draft MLPs, full output head, block size, BF16 precision and target verifier.

We collected 5,266 context states from 48 mixed-language calibration requests. Each request contributed equal total weight. The leading uncentered covariance directions initialize the input projection. The output matrix folds in the public RMS gain and fits the residual key/value error on BF16-rounded normalized features. Its RMS denominator depends on the retained energy of each token. The residual fit can correct a systematic scale error. Validation measures the remaining token-dependent error.

| Context width | Training energy retained | Parameters on disk | Ordinary rounds, 12 requests | Multilingual rounds, 12 requests |
| --- | ---: | ---: | ---: | ---: |
| Stock 2,048 | 100% | 395,158,784 | 184 | 385 |
| 512 | 97.568% | 380,740,864 | 197 | 414 |
| 1,024 | 99.653% | 387,294,464 | 190 | 384 |
| 1,536 | 99.977% | 393,848,064 | 181 | 386 |

Every candidate matched the direct target tokens on all 24 validation requests. Only 1,536 met the frozen limit of 2% additional rounds on each panel. In the context path the two BF16 projection matrices shrink from 26,214,400 to 19,660,800 coefficients at this width. The original attention layers also need their per-layer K/V weights when processing a draft block. Total checkpoint size therefore falls by only 0.33%. [Selection rule](context-protocol.txt) · [Held-out requests](context-holdout.json)

On the frozen 36 requests the 1,536-wide model measured **42.621 output tokens/s** and the public BF16 model measured **42.664** on an M2 Ultra. The difference was −0.099% (paired 95% interval −0.276% to +0.064%). They used 933 and 935 verification rounds, respectively. Both reproduced all 3,472 direct tokens in both passes. Direct alone measured 48.030 tokens/s. The shared outputs passed 4/12 HumanEval and 4/12 GSM8K checks at the fixed token caps. Chat quality was checked for token identity only. The preregistered timing result keeps the 1,536 model experimental. [Timing, task scores and K/V diagnostics](context-results.json)

The offline K/V diagnostic evaluates the reduced basis on withheld public projection outputs. It includes the narrowed normalization and rounded student K/V coefficients. End-to-end inference also includes rounding from folding the basis into the input projection. At width 512 the ordinary panel's relative squared value error is 19.33%, versus 3.74% for keys. At width 1,536 both errors are below 0.025%. Retaining high training energy alone gave an unreliable indication of the narrow student's behavior.

### Reproduce the context experiment

Use the same target, stock checkpoint and MLX build environment as the narrower-MLP experiment above. Start from its width-aware runtime, with the capture instrumentation removed. The collector and serving patches are used in separate builds. Build the benchmark binaries using the paired and selector drivers from the width experiment.

```sh
git -C "$ENGINE" apply "$BENCH/context-capture.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_selector_panel)
for split in train validation; do
  "$SF_PY" "$BENCH/capture_context.py" --engine "$RELEASE/qwen4_selector_panel" \
    --target "$TARGET" --parent "$PARENT" --plan "$BENCH/mlp-multilingual-calibration.json" \
    --split "$split" --output "context-mixed-$split"
done
"$SF_PY" "$BENCH/capture_context.py" --engine "$RELEASE/qwen4_selector_panel" \
  --target "$TARGET" --parent "$PARENT" --plan "$BENCH/mlp-calibration.json" \
  --split validation --output context-ordinary
"$SF_PY" "$BENCH/distill_context.py" --parent "$PARENT" --capture context-mixed-train \
  --plan "$BENCH/mlp-multilingual-calibration.json" --output context-fit
"$SF_PY" "$BENCH/context_diagnostics.py" --parent "$PARENT" --train context-mixed-train \
  --ordinary context-ordinary --multilingual context-mixed-validation --fit context-fit

git -C "$ENGINE" apply -R "$BENCH/context-capture.patch"
git -C "$ENGINE" apply "$BENCH/context-rank.patch"
export AX_TENDEM_QWEN4_CONTEXT_PINS=$(jq -r '[.ranks | to_entries[] | [.value.config,.value.weights,.key] | join(",")] | join(" ")' context-fit/fit.json)
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_selector_panel --bin qwen4_paired_panel)
"$SF_PY" "$BENCH/measure_context.py" --engine "$RELEASE/qwen4_selector_panel" \
  --paired "$RELEASE/qwen4_paired_panel" --target "$TARGET" --parent "$PARENT" \
  --fit context-fit --output context-panel
```

The measurement driver reruns both validation sets before opening the timing panel. The two resident drafters alternate order per request and reverse order on the second pass. Timing intervals resample complete prompts within each domain. The generated `quality-input.json` is compatible with the HumanEval and GSM8K scorer used above. The optional `time_context.py --parent "$PARENT" --fit context-fit --rank 1536` measures just the two projections and normalization using Python MLX on synthetic inputs of the same shape.

### Preserving the outputs of each attention layer

A follow-up gives the 1,024-wide model 512 leading input directions and learns 512 more from the K/V residual after projecting out those directions. It gives each layer's key and value block equal weight before choosing the extra directions. Training data, output ridge fit, BF16 precision and all other draft weights match the input-only 1,024-wide experiment. Re-exporting the checkpoint from the documented trainer reproduced its full weight digest.

On the ordinary validation set this reduced key/value relative squared error from 0.00679/0.02005 to 0.00513/0.01099. On the multilingual set it reduced errors from 0.00693/0.01899 to 0.00532/0.01063. Fifth-percentile retained energy exceeded 97.6% in both. Verification used 186 and 386 rounds (public 184 and 385). At a width of 1,024, fitting with the layer outputs brought the model within both live thresholds. [Independent timing plan and selection rules](context-protocol.txt)

On the separate 24-request panel, both models used exactly 620 verification rounds and reproduced all 2,251 direct tokens in each pass. The K/V-aware drafter averaged **42.685 tokens/s**, public DFlash2 **42.725** and direct decoding **48.173**. The paired difference was −0.092% (95% interval −0.246% to +0.060%). Under the fixed output caps the common answers passed 0/8 coding and 4/8 math checks. These two experiments give no end-to-end speed reason to replace the stock context projection on M2 Ultra. [Per-request results and quality scores](context-kv-results.json)

Repeat the training command with `--kv-aware --output context-kv-fit`. Run `context_diagnostics.py` for both fit directories and save each JSON output. Build the serving binary with the config and weight digests from `context-kv-fit/fit.json`. Pass `--fit context-kv-fit --pca-diagnostics pca.json --candidate-diagnostics kv.json` to `measure_context.py`; it applies the K/V error and energy gates, checks both live validation groups, then uses the separate 24-request timing plan.

## Full-vocabulary draft readout with a learned basis

Public DFlash2 computes dense output logits for all seven draft positions and keeps 16 candidates per position. The learned variant adds a 2,048-by-512 BF16 basis fitted to the public drafter's final hidden states. At load time it uses the current target head to construct a 248,320-by-512 coarse readout. At generation time each position nominates 1,024 rows. The union is sorted by original token ID and duplicate scores are suppressed. One seven-position matrix multiplication then recomputes exact BF16 scores for the surviving rows. The standard DFlash2 transition selector receives the 16 best candidates per position. The target commits tokens with the original full head and greedy verifier. Approximate nomination can omit a row that the public drafter would have selected.

The basis adds 2 MiB to the public draft checkpoint. The coarse BF16 readout requires another 242.5 MiB of persistent device data. Both are draft-side costs. On the two 12-prompt development panels the 512-dimensional, 1,024-row shared-pool variant recovered all seven teacher top-16 sets on 95.8% and 100% of the sampled blocks. An initial variant reranking each slot separately recovered all seven sets on only 16.7% and 11.5% at the same rank with a pool of 128. Under the shared policy the learned readout took 2.40 ms versus 5.16 ms for the full head in the isolated seven-slot microbenchmark. The 24 live validation prompts matched direct token-for-token and individually matched all public accepted, compared and round counters. [Frozen evaluation protocol](ranked-head-protocol.txt)

On 36 new requests, the learned readout served **44.31 tokens/s** and stock DFlash2 served **42.93 tokens/s**, a **3.22%** increase (paired 95% interval +2.93% to +3.48%). They both used 973 rounds. Direct decoding measured 46.88 tokens/s. With the same restricted readout on both lanes, the learned basis measured 44.45 tokens/s and the equal-rank untrained basis 44.13, an increase of 0.72% (paired 95% interval +0.48% to +0.97%). The untrained control needed 1,061 rounds. These are two separate paired comparisons. Every speculative lane reproduced all 3,585 output tokens on both passes. The common answers passed 1/12 HumanEval and 2/12 GSM8K checks under the fixed caps. A retrospective count check found that all three English chat prompts requesting a specific number of items or sentences met that constraint. Other chat and multilingual results measure token agreement. [Per-request timings and task checks](ranked-head-results.json) · [Offline candidate recall](ranked-head-screen.json)

The independently rebuilt student measured **44.46 vs 43.14 output tokens/s** on 24 other prompts, +3.05% (95% interval +2.73% to +3.33%) against stock. The separately timed target alone measured 46.76 tokens/s. With the same ranked readout, the learned basis measured 44.36 vs 43.99 tokens/s for the random basis, +0.82% (95% interval +0.53% to +1.10%). Verification rounds were 511 for stock, 565 for random, and 511 for the student. All 2,171 direct tokens matched in both passes of both comparisons. The common answers passed 1/8 HumanEval and 3/8 GSM8K checks at the capped lengths. Both English prompts requesting a specific item or sentence count met it. The regular inference CLI also reproduced the first confirmation request using the checkpoint reconstructed from the release asset. [Confirmation results](ranked-head-confirmation-results.json)

In a separate load check with the filesystem cache warm, four fresh processes per lane took a median 5.50 s to load stock and 5.56 s to load the learned variant. Median peak process footprint increased from 19.58 to 19.83 GiB. The generation tables exclude that startup time.

### Reproduce the ranked readout

Start from the width-aware Qwen4 runtime described above. The stock benchmark and this experiment both use the ordinary dense BF16 DFlash2 route. Use distinct builds for capture and serving, and the same target and public checkpoint paths used for the other 35B experiments.

```sh
git -C "$ENGINE" apply "$BENCH/ranked-head-capture.patch"
(cd "$ENGINE" && cargo build --release --locked -p ax-engine-mlx --bin qwen4_selector_panel)
"$SF_PY" "$BENCH/fit_ranked_head.py" capture --engine "$RELEASE/qwen4_selector_panel" \
  --parent "$PARENT" --target "$TARGET" --output head-capture
"$SF_PY" "$BENCH/fit_ranked_head.py" fit --parent "$PARENT" \
  --capture-dir head-capture --output head-fit
git -C "$ENGINE" apply -R "$BENCH/ranked-head-capture.patch"
git -C "$ENGINE" apply "$BENCH/ranked-head.patch"
export AX_TENDEM_QWEN4_RANKED_CONFIG=$(jq -r '.artifacts.student.config' head-fit/fit.json)
export AX_TENDEM_QWEN4_RANKED_WEIGHTS=$(jq -r '[.artifacts[].weights] | join(" ")' head-fit/fit.json)
(cd "$ENGINE" && cargo build --release --locked -p ax-engine-mlx \
  --bin qwen4_35b_infer --bin qwen4_selector_panel --bin qwen4_paired_panel)
"$RELEASE/qwen4_35b_infer" "$TARGET" --dflash2 head-fit/student < request.json
"$SF_PY" "$BENCH/measure_ranked_head.py" --engine "$RELEASE/qwen4_selector_panel" \
  --paired "$RELEASE/qwen4_paired_panel" --parent "$PARENT" --target "$TARGET" \
  --fit head-fit --output ranked-timing
```

For an offline recall check, run the capture binary with `fit_ranked_head.py capture --split validation`, using either calibration plan. Pass that capture directory and the same plan to `check_ranked_recall.py --target "$TARGET" --fit head-fit --capture CAPTURE --plan PLAN` using a Python environment with MLX and PyTorch. The checker compares the shared candidate pool with the live public selector's original IDs and previously accepted prefix.

The optional `--confirmation` flag on `measure_ranked_head.py` runs both comparisons on the separate 24-prompt panel. `quality-input.json` feeds the HumanEval and GSM8K scorer described above.

To use the learned basis directly, download the release asset and reconstruct the pinned full drafter locally. The reconstruction checks the asset, parent, final weights and config digests before installing the student directory.

```sh
gh release download v0.2.15 --repo defai-digital/ax-tendem \
  --pattern qwen4-35b-tendem-ranked-head-basis.safetensors
"$SF_PY" "$BENCH/fit_ranked_head.py" materialize --parent "$PARENT" \
  --basis qwen4-35b-tendem-ranked-head-basis.safetensors --output ranked-student
export AX_TENDEM_QWEN4_RANKED_CONFIG=0f61cb6b3c743e8e20fce81a1b8c3ea422c49b52d8ec759f20d3c802a1161ca2
export AX_TENDEM_QWEN4_RANKED_WEIGHTS=5c8dae0ae4d85a3d1f57fcf60f5c3ad0778ceacf4348d75fa395ca32eecefee6
(cd "$ENGINE" && cargo build --release --locked -p ax-engine-mlx --bin qwen4_35b_infer)
"$RELEASE/qwen4_35b_infer" "$TARGET" --dflash2 ranked-student < request.json
```

## Eight-bit nomination on Apple M2 Ultra

The new readout stores the learned 248,320-row nomination table as unsigned 8-bit affine weights in groups of 64, with BF16 scales and biases. It builds the table once at startup from the released BF16 basis and original output head. Each of seven slots still nominates 1,024 candidates. Exact BF16 scores rerank the shared pool and the original target verifies each proposed token. The derived checkpoint uses the existing learned weights with a pinned configuration. [Runtime patch](ranked-head-affine8.patch)

| Mixed-domain panel | Public DFlash2 | Affine Tendem | Change vs public (95% interval) | Change vs same learned readout in BF16 |
| --- | ---: | ---: | ---: | ---: |
| 24 prompts | 42.56 | 43.73 | +2.75% (+2.25%, +3.23%) | +0.18% (−0.31%, +0.66%) |
| 36 prompts | 42.58 | 44.18 | +3.76% (+3.23%, +4.26%) | +0.42% (+0.06%, +0.79%) |

Rates are output tokens/s. Both draft models were resident, and execution order reversed on a second pass. All 2,171 and 3,585 output tokens per pass matched direct decoding in both comparisons. Public DFlash2 and affine Tendem used the same 511 and 973 verification rounds on the respective panels. The equal-basis comparisons isolate the change to the nomination table. Most of the measured advantage over public DFlash2 was already present in the learned BF16 readout. Direct alone measured 43.14 and 46.44 tokens/s in separate processes. One 24-prompt public comparison overlapped part of a local CPU build. The separate 36-prompt comparison ran after that build completed. [Counts, paired intervals, independent direct scores and raw data hashes](affine8-results.json)

The natural answers passed 1/8 HumanEval, 3/8 GSM8K and 2/2 English count checks on the smaller panel. On the larger panel they passed 1/12, 2/12 and 3/3. These are short-output panels with caps of 96 or 128. Exact output agreement establishes parity with the tested direct target on multilingual prompts as well. The study did not grade multilingual answer quality.

After preparing the ranked readout as above, apply the affine patch to the same engine and rebuild the binaries with the same pins. Materialize the candidate from the release basis. The regular inference CLI chooses the affine path from the measured config and weight hashes. To reproduce each paired study use the existing head fit directory for the BF16 control and add `--confirmation` for the 24-prompt panel.

```sh
git -C "$ENGINE" apply "$BENCH/ranked-head-affine8.patch"
(cd "$ENGINE" && cargo build --release --locked -p ax-engine-mlx \
  --bin qwen4_35b_infer --bin qwen4_selector_panel --bin qwen4_paired_panel)
"$SF_PY" "$BENCH/fit_ranked_head.py" materialize --affine8 --parent "$PARENT" \
  --basis qwen4-35b-tendem-ranked-head-basis.safetensors --output affine8-student
"$RELEASE/qwen4_35b_infer" "$TARGET" --dflash2 affine8-student < request.json
"$SF_PY" "$BENCH/measure_ranked_head.py" --engine "$RELEASE/qwen4_selector_panel" \
  --paired "$RELEASE/qwen4_paired_panel" --parent "$PARENT" --target "$TARGET" \
  --fit head-fit --affine-student affine8-student --output affine8-holdout
```

## First Native Evolution screen

The frozen 16-prompt panel tested a single change to the learned MLX readout. Width 32 exposes an additional 16 exact-reranked unary candidates per slot to the existing transition weights. The CUDA control used the released width-16 FP8 readout on the same new prompts. [Plan, fallback behavior and reproduction](evolution-protocol.md) · [Per-prompt timings, task scores and trace counts](evolution-results.json)

| Batch-one route | M2 Ultra, tokens/s | RTX PRO 6000 SM120, tokens/s |
| --- | ---: | ---: |
| Direct | 41.92 | 146.25 |
| Public RadixArk DFlash2 | 38.44 | 311.80 |
| Learned width 16 | 39.49 | 321.95 |
| Learned width 32 | 39.30 | Unmeasured |

On MLX, width 32 changed throughput by -0.49% (-1.05% to +0.05%) relative to width 16. All four lanes returned the same 1,151 tokens per pass. The three draft lanes used 238 verification rounds per pass. On the width-16 path, the correct token was already in the top 16 for 124 of 145 first rejections. Five more ranked 17–32 and 16 fell outside the top 32 of the reranked pool. In the separate live width-32 trace, the selector chose ranks 17–32 on just one verified decision. The target accepted that proposal. The next controlled experiment should train the selector on covered first rejections, while retaining examples of currently accepted proposals to measure regressions.

On the stable CUDA target, FP8 gained +3.25% (+2.78% to +3.75%) against public DFlash2. It missed the 5% default-eligibility threshold. With 384 tokens available, the strict code-tracing checks passed on 4/4 direct responses and 2/4 responses from each drafter. Both missed draft responses contained the correct count in their explanation but did not end in the form accepted by the predeclared grader. Across all 16 cases, direct passed 8 and each speculative route passed 6. No response hit the extended cap. These are small, format-sensitive tasks, including single tool calls. Longer-context serving, concurrency, executable code, multi-step agents and independent hosts remain qualification work.

A second RTX PRO 6000 measured 323.89 tokens/s for FP8, 315.91 for public and 146.40 for direct on this same panel. The gain over public was +2.53% (95% interval +1.52% to +3.44%). The 384-token task counts repeated at 8/16 direct and 6/16 for each draft route. [CUDA replication and combined-drafter measurements](../../../sglang/benchmarks/qwen4_35b/stable/README.md#combined-cuda-results-on-a-second-rtx-pro-6000)

The buffered MLX CLI served four tokens from the same prompt in four configurations. It reported Evolution with the learned checkpoint, public when Evolution was missing, and direct when both were missing or their roles were swapped. All four outputs matched direct decoding token for token.

## Width-16 selector training result

The fitted selector used 107 verification rounds per pass on 12 fresh prompts. The released selector used 103. Keep the released selector. [Training recipe and reproduction](selector-evolution.md) · [Per-prompt results and folded-weight audit](selector-evolution-results.json)

| M2 Ultra route | Output tokens/s | Verification rounds per pass |
| --- | ---: | ---: |
| Direct | 36.95 | — |
| Public DFlash2 | 35.06 | 103 |
| Released affine width 16 | 35.48 | 103 |
| Fitted affine width 16 | 34.87 | 107 |

The fitted throughput change against released width 16 was -1.70% (paired prompt-bootstrap 95% interval -3.54% to +0.20%). All 192 timed outputs matched direct decoding, with 540 tokens per route per pass. All four routes passed the same 4/12 short-format task checks. All six coding and arithmetic responses reached the 64-token cap on every route. The task scores describe these truncated responses. The interval conditions on these prompts and this host.

Fixed-path FP32 replay recovered 33 choices and lost 13 on the 48 training prompts. On the 12 validation prompts it recovered two and lost five. Reloading the BF16 export on validation, 582 decisions had the same round anchor and slot in both runs. Of these, 0 fitted choices differed from their FP32 replay. The folded selector recovered 1 and lost 4 choices at these matched inputs. Across complete validation runs, verification rounds went from 184 to 185. These counts separate rounding effects from performance on newly reached states. The next training experiment should use a separate, larger set of verified prefixes and test whether the update helps across prompt splits before spending time on a CUDA port.

## Selector trace validation and training-size comparison

Two replay defects could feed incorrect examples into the fit. A reached label could disagree with the token the target emitted while the round counters still matched. A negative candidate ID could index the final PyTorch codebook row. The parser now checks candidate and target ID bounds. Before fitting, it replays each reached slot against the committed stream and checks the transition to the next round, EOS and the request cap.

The original 48 training and 12 validation requests reproduced the prior traces byte for byte under the executable used for the new data. The prior BF16 checkpoint and validation audit also reproduced. The four arms below use the released width-16 selector as their common baseline. Each cell shows recovered choices minus lost choices on fixed verifier prefixes.

| Training prompts | Covered-miss weight | Prior validation (12 prompts) | Separate confirmation (12 prompts) |
| ---: | ---: | ---: | ---: |
| 48 | 1× | 2 − 3 = -1 | 4 − 4 = +0 |
| 48 | 2× | 2 − 5 = -3 | 7 − 5 = +2 |
| 96 | 1× | 2 − 0 = +2 | 2 − 2 = +0 |
| 96 | 2× | 1 − 3 = -2 | 5 − 5 = +0 |

Equal weighting with 96 prompts reduced conditional loss on both splits and tied the released selector on confirmation choices. All four fits missed the predeclared requirement for positive net recoveries on both splits. Keep the released selector. This screen measured model choices on recorded prefixes, so it supplies no new throughput estimate. [Protocol and reproduction](selector-evolution.md#training-size-and-rejection-weight) · [Counts, losses and capture hashes](selector-ablation-results.json)

## Which selector choices changed?

On the original 12 confirmation prompts the 96-prompt equal-weight fit switched six proposals. It recovered two chat tokens (from Markdown punctuation to “ of” and “ on”), lost two previously correct tokens, and switched between two incorrect tokens twice. The first loss was “5” to “2” at an exact tie in the released scores. The second was “:” to “ was” with the original colon ahead by 0.1875. Fitting separate selectors to the two 48-prompt halves reproduced both recoveries and the colon loss in both half-fits. The halves disagreed about the digit change.

| Released width-16 paths | Reached | Gold present but missed | Recovered | Lost | Changed, both wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| Confirmation, 12 prompts | 638 | 129 | 2 | 2 | 2 |
| Replication, 36 prompts | 1,827 | 292 | 4 | 2 | 7 |

On replication, 196 of the 292 covered misses had a score gap above 1 between the released choice and the target token. Only 27 had a gap of 0.25 or less. All four recovered tokens had gaps of at most 0.1875. The halves agreed with the full fit on two of the four recoveries and one of the two losses. This gives little basis for a rule that keeps only changes agreed on by both halves.

Keep the released selector. A follow-up training experiment could sample by the released-to-gold score gap, include currently accepted examples, and measure recoveries and regressions by gap on fresh prompts. A change on these recorded prefixes can alter later live proposals, so the net gain of two local choices supplies no throughput estimate. [Per-choice token IDs, scores and split-half results](selector-switch-results.json) · [Capture and replay commands](selector-evolution.md#audit-of-changed-choices)

## Does sampling more high-gap misses help?

Six fits used the same released selector traces from 96 training requests. Per seed, the two arms retained the same 1,906 accepted decisions and sampled 522 covered misses. Uniform sampling included 335–340 misses where the released choice led the gold token by more than one point. Prioritizing those misses increased that count to 503. The projection architecture, update bounds and optimizer were fixed.

| Evaluation panel | Released high-gap misses | High-gap recoveries, each enriched fit | Enriched net choices vs released, median | Enriched minus uniform net choices, paired median |
| --- | ---: | ---: | ---: | ---: |
| Earlier 36 prompts | 196 | 0 | +6 | +1 |
| Fresh 24 prompts | 206 | 0 | −1 | −3 |

On the new prompts the enriched fits had 7 recoveries and 7 losses, 10 and 11, and 5 and 12 for seeds 17, 29 and 43 respectively. Every recovery in both arms came from the smaller-gap misses. Keep the released selector. The data support moving on from this sampling change for the tested bounded projection. An offline comparison with a more expressive selector on identical candidate sets would help distinguish limits of the update from limits of the input features. This screen measured fixed-path choices on M2 Ultra and supplies no end-to-end speed estimate. [Per-seed measurements](selector-gap-results.json) · [Method and commands](selector-evolution.md#sampling-by-target-score-gap)

## Can the current transition state tell the selector when to change its gains?

Allowing 256 gains to depend on eight components of the transition state recovered **44 of 647** high-gap misses on the 96 training prompts. It recovered **one of 533** across the three held-out panels. Both fits used all 4,765 covered training decisions and the same 16 candidates from the released drafter. The net counts below subtract previously correct choices lost from previously wrong choices recovered.

| Prompts | Conditioned recoveries / losses | Conditioned net | Static net | Same fitted weights with context zeroed, net | High-gap recoveries / misses, conditioned |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training, 96 | 204 / 16 | +188 | +10 | −11 | 44 / 647 |
| Earlier panel, 36 | 12 / 18 | −6 | +2 | −4 | 1 / 196 |
| Earlier panel, 24 | 17 / 19 | −2 | −3 | −2 | 0 / 206 |
| New panel, 16 | 12 / 15 | −3 | −2 | 0 | 0 / 131 |

The conditioned selector increased conditional loss relative to the released selector on all three evaluation panels. Keep the released width-16 model. A training-only four-fold check (72 training and 24 held-out prompts per fold) found 82 recoveries and 92 losses at penalty 1. Increasing the penalty to 10 reduced these to 9 and 13, and high-gap recoveries fell from four to zero. Across the same 4,765 covered decisions, the static selector recovered 18 and lost 27 at penalty 1. At penalty 10 it recovered one and lost five. Stronger regularization reduced the number of changes for both selectors. Both still lost more correct decisions than they recovered. These FP32 comparisons on released verifier paths measure generalization of the selector. The study did not advance to BF16 export or live speed qualification. [Protocol and commands](selector-evolution.md#context-conditioned-channel-gains) · [Full results and capture identities](selector-conditioned-results.json)

## Does doubling selector training data improve held-out choices?

On M2 Ultra, the 192-prompt fit recovered 12 released-selector mistakes and introduced 14 on 24 new prompts. The matched 96-prompt fit recovered 20 and introduced 29. Doubling training data gained seven net correct choices over the smaller fit. The released selector still made two more correct choices than the larger fit on the same recorded prefixes.

| Training prompts | Prior 36 | Prior 24 | Prior 16 | New 24 |
| --- | ---: | ---: | ---: | ---: |
| Original 96 | −6 | −2 | −3 | −8 |
| Independent 96 | +7 | +2 | −2 | −10 |
| Mixed 96, equal source proportions | −4 | −2 | −4 | −9 |
| Original 96 plus independent 48 | −7 | −1 | −1 | −3 |
| Mixed 192, equal source proportions | −3 | 0 | −1 | −2 |
| Mixed 192 using the mixed-96 PCA basis | +1 | 0 | +1 | −8 |

Cells count additional correct choices relative to the released width-16 selector. On the new panel, mixed 192 improved on mixed 96 for eight prompts, tied on eleven and regressed on five. The paired net differences were +7 for coding, +1 for math, 0 for chat and −1 for multilingual requests. The 192-prompt fit recovered one of 201 covered high-gap misses there and zero on the other three panels. Holding the smaller fit's PCA basis fixed reduced the new-panel advantage from seven choices to one. The original 96-prompt control reproduced its prior training and evaluation metrics exactly.

Keep the released selector. None of the four panels passed the promotion criteria for mixed 192. The learning curve covers fixed verifier paths where the correct token was already in the top 16. Live throughput was outside this screen.

A separate exploratory count on the same new panel located the gold token at each of 476 first rejections. In 304 cases it was already in the top 16, in 39 it ranked 17–32 and in 133 it fell outside the first 32. On the six multilingual prompts alone, 77 of 177 first rejections fell outside the first 32. Coding showed a different pattern, with the correct token inside the first 16 on 64 of 88 first rejections. These counts motivate separate tests of multilingual candidate recall and of the signals used to choose among existing coding candidates. [Frozen protocol and reproduction](selector-evolution.md#independent-source-training-learning-curve) · [Per-prompt counts and capture hashes](selector-scale-results.json)

## Does the public full head recover the ranked readout's outside-32 misses?

The public DFlash2 full-vocabulary head recovered **0 of 133** of the released readout's outside-32 gold tokens into its own top 32 on the 24-prompt selector-scale holdout. All 24 emitted token streams matched. The paths shared all 1,301 verified positions, including all 476 first rejections. The predecessor-weighted selector transition and verified gold matched at every compared position.

| Domain | First rejections | Gold outside released top 32 | Also outside public top 32 |
| --- | ---: | ---: | ---: |
| Coding | 88 | 16 | 16 |
| Math | 74 | 10 | 10 |
| Chat | 137 | 30 | 30 |
| Multilingual | 177 | 77 | 77 |

For these misses, both heads ranked the correct next token below 32. Restoring the public head alone offers no recall improvement at that cutoff on these requests. On coding prompts, the released selector corrected 34 wrong unary first choices and displaced 11 correct ones. Keep that selector as a control. A subsequent candidate-generation experiment should test whether conditioning the draft's token scores on verified multilingual continuations raises gold-token ranks on separate prompts. The panel has six prompts per domain and this comparison measures ranks and choices on recorded paths. [Method and reproduction](selector-evolution.md#compare-first-rejections-with-the-public-full-head) · [Per-request counts and capture identities](selector-head-audit-results.json)

## Can a multilingual continuation table restore missed candidates?

The table learned 72 one-token and 26 two-token suffixes from 4,439 generated tokens across 72 requests. The six training topics each requested answers in 12 languages. Confirmation used separate prompts written in each language. At each reached slot the table can add up to two candidates after rank 14. The frequency control adds the same number at the same slots.

| Evaluation panel | Reached slots | Table triggered | Net coverage at 16 | Net coverage at 32 | Accepted proposals displaced |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior six multilingual prompts | 329 | 66 | +4 | +4 | 0 |
| New 24 multilingual prompts | 1,312 | 149 | +2 | 0 | 0 |
| Frequency control on the new panel | 1,312 | 149 | −3 | −2 | 0 |

The confirmation table recovered four candidates and lost two at width 16. At width 32 it recovered two on one Cantonese request and lost one each on Korean and Italian requests. Of 342 outside-32 gold tokens on this panel (counting occurrences), 65 occurred anywhere in training and seven had followed the same previous token. This coverage limits what a suffix table trained on these continuations can retrieve. Keep the released nomination path. The predeclared positive top-32 criterion failed. These are offline membership counts. [Protocol and reproduction](selector-evolution.md#multilingual-continuation-nominations) · [Prompt and language breakdown](continuation-nomination-results.json)

## Can selector states nominate multilingual tokens beyond the training vocabulary?

All 72 released-drafter training outputs matched the pinned direct continuations. The linear readout fitted 4,369 verified positions and 2,571 distinct target IDs, including labels absent from the original shortlist. At each slot it scored 248,044 ordinary tokenizer IDs against the successor codebook and inserted two proposals after rank 14. Of those rows, 4,808 had zero norm and received cosine score zero.

| Panel | Net gold coverage at 16 | Net gold coverage at 32 | Previously accepted tokens displaced at 16 |
| --- | ---: | ---: | ---: |
| Training, 72 prompts | −36 | −19 | 2 |
| Earlier multilingual panel, 24 prompts | −15 | −7 | 1 |
| Separate multilingual panel, 12 prompts | −6 | −3 | 1 |

On the separate panel, 1,170 of 1,306 proposals were outside the original top 32. These additions recovered one gold token and displaced four at that cutoff. The one recovery was on the English prompt and its token had appeared among the training labels. The shifted-label and constant controls both scored −4 net at 32. On the training data itself, the matched fit recovered three and displaced 22 at 32. Increasing the candidate supply offered little benefit with this scoring objective and fixed insertion rule. Keep the released readout and selector. A subsequent experiment can distinguish scoring from displacement by measuring gold-token rank against actual competing draft logits before changing shortlist membership. These counts come from offline replay on short M2 Ultra requests. [Protocol and commands](selector-evolution.md#state-conditioned-multilingual-nomination) · [Training and per-prompt results](state-nomination-results.json)

## Why did the two state-based nominations miss?

On the 12-prompt multilingual panel, the fitted scorer gave the verified token a higher cosine score than the released rank-32 token on **63 of 151** misses. The verified token's median rank across the 248,044 ordinary vocabulary rows was **55,815**. Only one of the 151 misses entered the two nominations available to the selector. Comparing a known correct token with one competitor substantially overestimates how often the readout can actually find it.

| Previously evaluated panel | Width | Misses | Gold beats boundary under fitted cosine | Median full-vocabulary gold rank | Gold nominated |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 prompts | 16 | 413 | 191 | 45,895 | 0 |
| 24 prompts | 32 | 342 | 156 | 48,209.5 | 0 |
| 12 prompts | 16 | 198 | 79 | 56,391 | 1 |
| 12 prompts | 32 | 151 | 63 | 55,815 | 1 |

The archived decisions matched at all 1,965 reached positions. The released unary head scored 150 of the 151 missed gold tokens below its rank-32 boundary on the 12-prompt panel. One tied the boundary. The median gold-minus-boundary logit was −2.3125. On that panel forced insertion recovered one correct top-32 membership and lost four. Admitting the same two nominees by released unary scores recovered zero and lost zero on both panels at both widths.

A follow-up kept the first K−2 candidates and let the learned scorer choose the last two from the released unary top 128. Of the 151 top-32 misses on the 12 prompts, 63 had gold in positions 33–128. The bounded scorer recovered one and lost four at width 32, and recovered zero and lost seven at width 16. On the 24 prompts it recovered three and lost six at width 32. Both 16-wide runs displaced one originally accepted proposal. Keep the released model. A future training experiment can use the newly captured draft hidden states and real near-cutoff competitors to test a ranking objective. These retrospective counts measure shortlist coverage on two short panels. Live throughput and output quality require separate evaluation. [Protocol and reproduction](selector-evolution.md#why-did-state-based-nominations-miss-the-shortlist-boundary) · [Per-prompt results and capture hashes](nomination-boundary-results.json)

### Does pairwise training improve membership near rank 16?

On twelve new multilingual prompts, the pairwise reranker recovered one target token at width 16 and displaced seven. It changed the last two candidates at 495 of 637 reached positions. Of the 160 positions where the target token fell outside the original top 16, only 27 had an eligible target at ranks 17–32. Even perfect replacement within that range could recover at most those 27 positions. Keep the released selector.

| M2 Ultra fixed-path panel | Reached positions | Recovered | Lost | Net | Previously accepted tokens displaced | Shifted-training control net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 72 training prompts | 4,369 | 26 | 13 | +13 | 0 | +5 |
| 24 earlier prompts | 1,312 | 6 | 11 | −5 | 1 | −2 |
| 12 earlier prompts | 653 | 6 | 3 | +3 | 0 | +1 |
| 12 fresh prompts | 637 | 1 | 7 | −6 | 0 | −2 |

The fit used 5,864 comparisons from 345 eligible positions across 71 of the 72 training prompts. The gains did not transfer consistently across the evaluation panels. The fresh-panel loss measures candidate membership. The experiment did not time a modified inference route. [Frozen method and commands](selector-evolution.md#pairwise-training-at-the-width-16-boundary) · [Results by prompt](pairwise-boundary-results.json)
