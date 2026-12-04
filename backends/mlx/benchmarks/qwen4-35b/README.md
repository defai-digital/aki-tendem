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

**Next experiment.** Keep the parent. Match token IDs, all five tap tensors, unary top-16 IDs and first-slot scores between the proposed training capture and the chosen serving runtime on fixed prefixes. Then collect a larger, prompt-disjoint Qwen4 coding/chat panel with token ranks and score margins for accepted and rejected decisions. MiniMax M4 proposed a two-group transition scale for punctuation/whitespace and other tokens. First test for a reproducible difference between those groups while counting correct proposals a change would lose. A follow-up weight change needs a live held-out comparison of rounds, throughput and task quality. The six-prompt result does not justify a backbone redesign or a large retrain.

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
