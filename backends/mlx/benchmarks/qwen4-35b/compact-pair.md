# Half-width Qwen4 MTP with recoverable verification

AX fitted 256 of the original 512 intermediate channels per routed expert in Qwen4's native MTP. Both the full and compact sidecars use the same Qwen attention, router, embeddings and target. The compact MTP runs independently of DFlash2. The comparison uses the AX Engine benchmark on one M2 Ultra, greedy decoding, one request at a time and natural stopping.

## What the comparisons measure

One executable runs direct decoding, public DFlash2, and both MTP models with singleton or recoverable two-token verification. The recoverable verifier interleaves 12 target layers at a time. A rejected proposal retains the target state after the anchor. Comparing each model against its own singleton verifier measures the effect of that schedule. Comparing compact with full MTP on the same schedule measures the effect of the fitted sidecar. Public DFlash2 uses its own block and verification path.

The 88 distinct prompts contain 33–317 input tokens and exclude the requests used to fit the compact MTP or validate its readout precision. Four panels cap output at 32 tokens. A fifth allows 128 output tokens on 12 different requests. A longer output cap and longer input context are separate workload dimensions. Each lane uses two fresh processes, a four-token warmup and reversed launch and prompt order on the second pass. Throughput divides total emitted tokens by total generation time, including prefill. Generation timings exclude model loading and warmup. Confidence intervals resample matched prompts within each panel's domains, keeping their two launches together. They describe prompt variation on this host. Tail latency uses individual warmed requests.

The runner compares each native output against both direct runs and checks every native request's round, proposal and acceptance counts across verifier schedules. On the original 76 prompts it also checks an independent direct token-stream digest, and on the 52 historical Evolution and holdout requests it checks the round counts against the earlier compact study. The existing terminal-answer and exact-JSON scorers grade the 16 Evolution and 12 extended requests. These prompts include short coding, math, extraction and tool-call tasks. [Scoring implementation](evolution_study.py) · [Compact expert fit](native-mtp.md) · [Verifier state audit](native-pair.md)

## Full-vocabulary draft-only quantization

The target's BF16 output matrix contains 248,320 rows of width 2,048. In the baseline, the compact drafter shares that projection. The experimental readout packs a separate copy once at load using affine groups of 64 input channels and four or eight bits per weight. It retains the full vocabulary. Only the draft graph gets the packed matrix. The target still verifies every proposal with its original head. Quantization therefore trades additional resident memory for fewer bytes read per proposal. The study measures whole-process peak footprint on macOS, including load, and independently measures the change in request time and proposal acceptance.

Twelve calibration-validation requests select among BF16, affine8 and affine4 using total emitted tokens divided by total request time. BF16 can win. The selected precision proceeds to all five serving panels against direct decoding, public DFlash2, the released Tendem affine8 width-16 readout and BF16 compact MTP in the same executable. Per-request output equality, proposal counts, memory and comparison intervals are retained separately. The memory probe separately times a fresh process opening the model and exiting with an empty request list. The OS file cache is warm. A deployment decision also needs independent hardware, longer contexts and concurrent workloads. [Qualification criteria](evolution-protocol.md)

## Reproduce

Start from the pinned target, public drafter, and AX Engine with the native MTP and feature-student benchmark overlays used by the [two-token study](native-pair.md#reproduce). Apply the current native pair patch once and copy its support module. The compact fitting recipe uses PyTorch, NumPy and safetensors. The results analyzer also needs tokenizers. HumanEval scoring uses the pinned Python container from the existing projection quality study. Set `HUMANEVAL` and `GSM8K` to the two pinned test parquet files. Use absolute paths for the variables below.

```sh
git -C "$ENGINE" apply "$BENCH/native-pair.patch"
cp "$BENCH/pair_probe.rs" "$ENGINE/crates/ax-engine-mlx/src/"
for overlay in qwen4-tendem mlp-width ranked-head ranked-head-affine8; do
  git -C "$ENGINE" apply "$BENCH/$overlay.patch"
done
cp "$BENCH/qwen4_compact_pair.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_compact_pair)
python "$BENCH/compact_mtp.py" fit --target "$TARGET" --capture "$CAPTURE" --output "$WORK/students"
BUNDLE="$WORK/students/fitted"
python "$BENCH/compact_pair.py" run --engine "$BIN" --target "$TARGET" --bundle "$BUNDLE" --public "$PUBLIC" --output "$WORK/live"
python "$BENCH/compact_pair.py" summarize "$WORK/live" --tokenizer "$TARGET/tokenizer.json"
python "$BENCH/compact_pair.py" footprint "$WORK/live" --engine "$BIN" --target "$TARGET" --bundle "$BUNDLE"
python "$BENCH/compact_readout.py" --engine "$BIN" --target "$TARGET" --bundle "$BUNDLE" --reference "$WORK/live" --output "$WORK/readout" --public "$PUBLIC" --tendem "$TENDEM"
python "$BENCH/compact_quality.py" --directory "$WORK/readout/serving" --target "$TARGET" --humaneval "$HUMANEVAL" --gsm8k "$GSM8K" --image "$IMAGE_ID"
```

`TENDEM` is the reconstructed [released affine8 width-16 checkpoint](README.md#reproduce-the-ranked-readout). Set `BIN` to the newly built executable and `CAPTURE` to the directory containing the four native capture files. The [native MTP capture instructions](native-mtp.md#reproduce-the-compact-student) also generate these files locally. On the measured software stack the fitted sidecar SHA-256 is `8f07e0c4e9fcc5b0997ec643e8856a640e6f27c5685b179d6b8286f3f74a9bf2`. The original teacher sidecar and target are required to reconstruct it.


For a single opt-in greedy request, the benchmark accepts the target's token IDs. Choose the compact route recorded in the validation summary. Set the pair verifier mode before starting this process.

```sh
ROUTE=$(jq -r .selected "$WORK/readout/validation/summary.json")
jq '[.cases[0].request | .max_new_tokens=32]' "$BENCH/evolution-panel.json" |
  AX_FLASH_NEXT_MTP_VERIFIER=batched "$BIN" "$TARGET" "$ROUTE" "$BUNDLE"
```
