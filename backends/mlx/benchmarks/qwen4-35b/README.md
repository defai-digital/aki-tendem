# Qwen4-35B-A3B Tendem development experiment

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
