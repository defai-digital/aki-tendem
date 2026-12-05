# Native Evolution, v0.3 development plan

Use Qwen4-35B-A3B as the primary research target. Native Evolution preserves the public RadixArk backbone and replaces one measurable component at a time. The compatible path uses the public drafter for the same target. Retain scratch training as a separately evaluated research track. A starting allocation for one research cycle is 70% Evolution, 20% compatibility and qualification, and 10% scratch.

1. Freeze the current learned affine readout, transition weights, seven proposal slots, target and singleton verifier. Measure the effect of increasing unary candidates per slot from 16 to 32 in the MLX selector. Use the existing FP8 rank-512 head on CUDA as an independent test of the current Evolution baseline.
2. On the same verified baseline prefixes, count first rejections with the target token at ranks 1–16, 17–32 or outside the top 32 of the shared readout pool. Run the 32-wide variant live as well. Report verification rounds, accepted tokens and elapsed time. Use the difference between recall and live acceptance to choose between new nomination training and selector training.
3. Qualify routing by target, tokenizer, device, engine, context range and concurrency. For default eligibility require at least 5% higher end-to-end throughput than the compatible route, a positive paired 95% lower bound against both compatible and direct, and repeatability on a second host. Independently test tail latency, memory, long context, concurrent requests, executable coding, multilingual and multi-step tool quality against direct before promotion. Set a quality noninferiority margin and sample size before those qualification runs. M5 and CUDA qualify separately. Keep known-compatible and direct decoding available. A rejected draft token follows the usual target correction. A serving failure requires resuming from the verified prefix or retrying an uncommitted request on a healthy route.

## Frozen first experiment

The 16 prompts in `evolution-panel.json` (SHA-256 `48bab85e2faae3a8b8358b2acd5aa34f51d1fc20dbc4cc803daa6040bb560e61`) are new to this experiment. Four each cover code tracing, arithmetic, multilingual instructions and single JSON tool calls. All routes receive identical token IDs, greedy decoding and a 96-token cap. For numeric items score the trailing number, preserving leading zeroes, with optional terminal punctuation and Markdown emphasis. Tool responses must decode as a single JSON object with the specified keys, value types and values. Multilingual numeric scoring checks the requested answer only. The four tool cases exercise argument formatting.

MLX uses four resident sessions in a balanced Williams square over four passes. Direct, public, learned affine16 and affine32 share warmup and prompt order. Collect selector traces in separate untimed runs. CUDA uses one server at a time in direct/public/FP8/FP8/public/direct order, reverses measured prompt order on the second pass and warms all prompt shapes per server. The stable target settings are identical across CUDA routes. Trace and timing runs use separate processes. Report sums of generated tokens divided by sums of request times and intervals from 20,000 within-domain paired prompt resamples. Intervals condition on the measured host and launches.

Hold back width 32 unless it matches direct outputs on this MLX panel, improves throughput over width 16 with a positive lower confidence bound, and passes the public and direct speed gates. The short single-host screen can rule out promotion. Passing it advances a configuration to qualification.

After the 96-token CUDA runs, all four math cases in the FP8 lane exhausted the cap before a scorable final number. A separate follow-up repeats the same 16 prompts once per CUDA route at a 384-token cap, using the same predeclared answers. The follow-up reports task counts and length-limit hits independently of the frozen speed screen.

The [first screen results](README.md#first-native-evolution-screen) include both platforms and the live selector trace.

## Reproduction

Use the pinned MLX target, RadixArk snapshot, basis and affine8 runtime from the [ranked readout build](README.md#eight-bit-nomination-on-apple-m2-ultra). Set `BENCH`, `ENGINE`, `BASIS`, `PARENT`, `TARGET` and `RELEASE` as in that build. Apply the two experiment patches after the affine patch. The same weights with distinct pinned configs identify the width-16 and width-32 runs.

```sh
git -C "$ENGINE" apply "$BENCH/candidate-width.patch" "$BENCH/request-fallback.patch"
cp "$BENCH/qwen4_four_lane.rs" "$ENGINE/crates/ax-engine-mlx/src/bin/"
(cd "$ENGINE" && cargo build --release --locked -p ax-engine-mlx \
  --bin qwen4_four_lane --bin qwen4_selector_panel --bin qwen4_35b_infer)
"$SF_PY" "$BENCH/fit_ranked_head.py" materialize --affine8 --wide-candidates \
  --parent "$PARENT" --basis "$BASIS" --output affine32-student
"$SF_PY" "$BENCH/evolution_study.py" run-mlx --four "$RELEASE/qwen4_four_lane" \
  --selector "$RELEASE/qwen4_selector_panel" --target "$TARGET" --public "$PARENT" \
  --base affine8-student --wide affine32-student --output ./mlx-evolution
"$SF_PY" "$BENCH/evolution_study.py" score mlx ./mlx-evolution "$TARGET"
```

For a local, buffered request the new opt-in route accepts the learned artifact and same-target public checkpoint. It checks the loaded checkpoint identity against the requested role and reports which route produced the complete response. Each recoverable initialization or generation error drops the failed session and replays the original request, first with the public drafter and then with direct decoding. Media requests go directly to the target. The existing direct and explicit drafter options retain their behavior. This CLI handles returned errors within the process; process loss and streaming recovery require a serving supervisor.

```sh
"$RELEASE/qwen4_35b_infer" "$TARGET" --try-tendem affine8-student "$PARENT" < request.json
```

For the CUDA control use the [stable SM120 target and FP8 setup](../../../sglang/benchmarks/qwen4_35b/stable/README.md#run-the-fp8-readout). Set `CUDA_BENCH` to that benchmark's parent directory and `CUDA_TARGET` to its NVFP4 target pack. The CUDA script validates the public draft, target and tokenizer. Use new output directories.

```sh
python "$CUDA_BENCH/stable/evolution_panel.py" --target "$CUDA_TARGET" --parent "$PARENT" \
  --basis "$BASIS" --plan "$BENCH/evolution-panel.json" --output ./cuda-speed
python "$CUDA_BENCH/stable/evolution_panel.py" --target "$CUDA_TARGET" --parent "$PARENT" \
  --basis "$BASIS" --plan "$BENCH/evolution-panel.json" --quality-only --output ./cuda-quality
"$SF_PY" "$BENCH/evolution_study.py" score cuda ./cuda-speed \
  "$CUDA_TARGET/tokenizer-compat" --quality-directory ./cuda-quality
```
