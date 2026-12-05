# Independent workflow qualification for the native MTP verifier

Freeze the v0.3.11 threshold at 0.5 and use the host proposal readout. Compare the combined candidate against direct, the v0.3.10 prepacked native schedule, public BF16 DFlash2 and released affine8 Tendem on one M2 Ultra. All five use the same MXFP4 target. The native schedules and direct use the host-margin research executable. The two DFlash2 paths use the earlier prompt-cache panel executable with its public and Tendem loaders.

The panel contains 18 new self-contained questions: six Python traces, six simulated tool or workflow requests, and six Traditional Chinese transformations. Every question has an independently specified JSON answer. Only the prompt and formatting instruction go to the model. The six Python answers were checked by executing the fixed source snippets during panel preparation. The grader parses the whole response, rejects duplicate object keys and distinguishes strings, numbers and booleans. Object key order and whitespace are immaterial. These tasks exercise exact structured responses at concurrency one. There are no external tool calls or multi-turn agent trajectories.

Run five cyclic rotations of the five routes. Every route occupies each launch position once. Within each rotation all routes get the same deterministically shuffled requests. Each fresh process warms up on the same capped request. Measure full request time excluding loading and count emitted tokens, including naturally short responses. Check every native and direct token against the first direct pass and the native proposal, acceptance and round counts against the old schedule. Record exact-output agreement and task scores separately for compatible routes. Report pooled throughput, per-rotation changes, latency percentiles and throughput by domain. The intervals resample whole requests within domains, retaining all timing repetitions.

For an experimental native CLI option to advance on this workload, require at least 5% higher end-to-end throughput than the compatible Tendem route, positive paired lower bounds versus compatible and direct, and identical native/direct output and task scores. General deployment still requires independent hardware replication, memory, context and concurrency qualification. Retain the buffered production path if the fresh direct comparison fails. [Existing qualification policy](evolution-protocol.md)

Use the v0.3.11 host-margin build, v0.3.9 prepacked bundle and existing `qwen4_prompt_cache_panel` comparator binary. [Native build](compact-host-margin.md) · [Comparator build](compact-pair.md#reproduction)

```sh
python "$BENCH/compact_workflow.py" --engine "$HOST_MARGIN" --compatible-engine "$PROMPT_CACHE" \
  --target "$TARGET" --bundle "$PREPACKED" --public "$PUBLIC" --tendem "$AFFINE8" \
  --output "$WORK/workflow-fresh"
```

The five rotations balance launch position. Routes have a fixed predecessor within each rotation, so thermal carryover between processes may still affect small timing differences. A fresh process resets model state, and every route runs every task in each rotation. The interval quantifies request variation on this host. It does not quantify between-host variation.
