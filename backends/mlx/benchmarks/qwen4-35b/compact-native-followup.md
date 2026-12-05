# Qwen4 compact MTP acceptance on multilingual requests

These M2 Ultra studies use v0.3.6 as the compact baseline. The multilingual and confirmation panels contain twelve previously measured prompts each. The multilingual screen covers two instructions. Six languages describe a tree in spring and another six compare digital and printed photographs. All 24 responses across the two panels reached the cap of 32 output tokens. Each timed arm ran in a fresh warmed process, then repeated with the arm and request order reversed. Every output matched the archived direct IDs. Paired 95% intervals resample requests within the panel and domain and keep both passes. These measurements cover one device, greedy text and one active request. CPU builds and review tools overlapped some timings.

## Switching to direct after eight proposals

The experimental policy switches to ordinary singleton decoding if fewer than five of the first eight proposals are accepted. It uses the committed target state and the last emitted token. Five multilingual requests switched, then used 19–22 singleton steps. None of the confirmation requests switched. During this comparison the multilingual panel measured 43.90 tok/s direct, 42.07 released compact and 42.53 with the switch. The 1.09% change against compact had a paired 95% interval of −0.23% to +2.78%. Both passes improved, but the interval missed the registered threshold. Confirmation changed by +0.32% [−0.06, +0.68] with identical execution decisions. The policy stays experimental. [Registered decision](compact-handoff-protocol.md)

## Changing the fitting data at fixed capacity

The mixed recipe retains 24 of the 48 original training prompts, adds 24 multilingual training prompts and retains the original 12 validation prompts. The 204 held-out expert activations were byte-identical to the previous capture. The same binary generated 809 training rows, up from 785, and observed 254 of 256 experts, up from 236. On the held-out activations the fitted expert relative squared error rose from 0.1970 to 0.2425. On the twelve validation requests the deployed models accepted 160 and 159 proposals respectively, out of 204. The target emitted 384 identical tokens per pass. [Fitting protocol](compact-mixed-fit-protocol.md)

| Serving screen | Direct tok/s | Released compact tok/s | Mixed fit tok/s | Accepted / proposed, original → mixed | Mixed vs original, paired 95% interval |
| --- | ---: | ---: | ---: | --- | --- |
| Multilingual | 43.89 | 42.15 | 42.32 | 135/227 → 140/224 | +0.41% [−1.95, +2.96] |
| Confirmation | 39.92 | 41.17 | 40.46 | 167/201 → 162/204 | −1.72% [−2.34, −1.12] |

The multilingual change was positive in both passes. Its interval crossed zero and the confirmation regression exceeded the 1% limit. The experiment stopped before 48-prompt replication. Refitting the same captures reproduced the mixed weight SHA-256 exactly. The v0.3.7 evidence archive includes the training and validation captures under `mixed/rows`. The released model remains the supported checkpoint.

## What changes the proposed token?

On the same 372 multilingual nonterminal positions, the original complete Qwen MTP with BF16 readout predicted 261 target tokens correctly. Keeping its experts and packing only the readout to affine4 produced 263 correct. Compressing the routed experts from 512 to 256 channels with the original AX fitting recipe produced 218 correct with BF16 or 222 with affine4. More multilingual fitting data at the same width recovered ten net correct positions on this panel and lost five on confirmation. The two compact checkpoints reproduced live proposal, acceptance and round counts on all 24 requests when replayed from the recorded ranks. Another 27 boundary probes reproduced the released counters, including 25 requests where the draft and target both predicted a stop token. [Matched-prefix results](compact-acceptance-results.json) · [Registered comparison](compact-prefix-attribution.md)

| Drafter | Multilingual top-1 / top-8 | Confirmation top-1 / top-8 |
| --- | ---: | ---: |
| Full Qwen MTP, BF16 readout | 261 / 349 | 321 / 367 |
| Full Qwen MTP, affine4 readout | 263 / 346 | 318 / 369 |
| Original compact, BF16 readout | 218 / 324 | 306 / 367 |
| Released compact, affine4 readout | 222 / 323 | 307 / 367 |
| Mixed compact, affine4 readout | 232 / 336 | 302 / 367 |

Each column uses 372 target positions. Ranks cover the full vocabulary with token ID as the tiebreaker. Of the 150 tokens missed by released compact on multilingual requests, full BF16 recovered 54 and still missed 96. It also lost 15 tokens the released compact predicted correctly. This establishes a compression-related component and a substantial set of errors shared with the full MTP on these prompts. Rank within the first eight estimates an oracle bound. A deployed model still has to select the right token within its time budget.

The handoff boundary check exercised 39 additional requests. Five accepted exactly five of the first eight proposals and continued in compact mode at a 15-token cap. For the five switched requests, release, candidate and direct agreed immediately before and after the handoff and out to 128 tokens. All five of those long requests reached the cap. [Raw per-request outputs and calibration captures](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.7)

## Reproduction

Start with the v0.3.6 MLX engine checkout, target and compact weights. Use the target pack with its original MTP sidecar for fitting and diagnostics. Extract the v0.3.6 raw evidence to obtain the `serving` directory used as `REFERENCE`. The compact-pair instructions build the research executable `qwen4_prompt_cache_panel`. The native MTP instructions build a separate capture-enabled executable. Keep the capture executable separate from timing binaries. [Runtime setup](compact-model-card.md) · [Compact-pair builds](compact-pair.md#batched-draft-prompt-projections) · [Expert capture setup](native-mtp.md) · [Released reference measurements](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.6/qwen4-35b-m2-compact-prompt-cache-evidence.tar.gz)

Apply the handoff and attribution overlays to the current v0.3.6 runtime source. Copy the two panel sources before building. Set `BIN` to the Cargo release binary directory and `CAPTURE` to the native expert capture binary.

```sh
git -C "$ENGINE" apply "$BENCH/compact-handoff.patch"
git -C "$ENGINE" apply "$BENCH/compact-prefix-attribution.patch"
cp "$BENCH/qwen4_handoff_panel.rs" "$BENCH/qwen4_prefix_attribution.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --bin qwen4_handoff_panel --bin qwen4_prefix_attribution)
python "$BENCH/compact_handoff.py" --engine "$BIN/qwen4_handoff_panel" --target "$TARGET" \
  --bundle "$BUNDLE" --reference "$REFERENCE" --output "$WORK/handoff"
python "$BENCH/compact_handoff.py" --engine "$BIN/qwen4_handoff_panel" --target "$TARGET" \
  --bundle "$BUNDLE" --reference "$REFERENCE" --output "$WORK/handoff" --edges
python "$BENCH/compact_mtp.py" capture --mixed-train --target "$TARGET" --engine "$CAPTURE" --output "$WORK/mixed-rows"
python "$BENCH/compact_mtp.py" fit --mixed-train --target "$TARGET" --capture "$WORK/mixed-rows" --output "$WORK/mixed-students"
python "$BENCH/compact_mixed_fit.py" --engine "$BIN/qwen4_prompt_cache_panel" --target "$TARGET" \
  --bundle "$BUNDLE" --students "$WORK/mixed-students" --reference "$REFERENCE" --output "$WORK/mixed-study"
python "$BENCH/compact_prefix_attribution.py" --engine "$BIN/qwen4_prefix_attribution" --target "$TARGET" \
  --bundle "$BUNDLE" --students "$WORK/mixed-students" --serving "$WORK/mixed-study/serving" --output "$WORK/attribution" \
  --stop-reference "$REFERENCE" --serving-engine "$BIN/qwen4_prompt_cache_panel"
```
