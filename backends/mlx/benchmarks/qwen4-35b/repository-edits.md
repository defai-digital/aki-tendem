# Qwen4 verified copying on repository edits

We selected five single-function Python changes from the history of AX Tendem before generating answers or timing routes. Each request contains the parent function and a hand-written description of the requested change. The panel records the commit, path and historical result. These five short edits involve forwarding an argument, selecting artifacts or calibration inputs, reusing a validator and parameterizing rank selection. They are a small development sample of code editing. [Pinned tasks](repository-edits.json)

## Results on one M2 Ultra

| Route | Output tokens/s | First pass | Reverse pass |
| --- | ---: | ---: | ---: |
| Direct | 48.20 | 47.79 | 48.60 |
| Public DFlash2 | 44.41 | 44.46 | 44.36 |
| Compatible Tendem | 45.28 | 45.26 | 45.30 |
| Independent feature drafter with copy | 51.63 | 51.70 | 51.57 |
| Native Qwen MTP, 560 MB | 51.85 | 51.57 | 52.13 |
| Target-only copy | **53.30** | 53.55 | 53.05 |

Table 234 from v0.3.19 supplied copy candidates. Target-only copy takes a singleton target step when the table declines. It accepted 169 of 191 proposals across 226 verification rounds per pass. Native MTP accepted 194 of 201 across 201 rounds. Target-only copy achieved higher throughput despite needing 25 more rounds. On these requests its paired advantage was +10.59% over direct (95% prompt bootstrap interval +9.12% to +11.93%) and +2.80% over native MTP (+1.52% to +3.69%).

Each of the six routes returned the same 395 greedy output tokens in both passes. All five answers stopped naturally before the 128-token cap. Four matched the complete Python abstract syntax tree of the historical edit. On the bundle validator the target assigned the integer channel count to a local variable and passed it to `set()`. The default call would raise `TypeError` before checking the files. The grader parses the returned module, ignores formatting and comments, and compares the AST with the pinned reference. An alternative correct implementation can have a different AST. [Per-route scores, timings and hashes](repository-edit-results.json)

Each fresh process ran a two-token warmup. The second pass reversed both the route order and the shuffled request order. Rates divide total output tokens by total timed generation wall time, including prompt processing, with one request in flight. The direct passes differed by 1.69%. The confidence intervals resample the five fixed tasks and cannot estimate cross-host variation. Local CPU review and checks overlapped part of the benchmark. M5, CUDA, longer edits, cold starts and concurrent serving require separate measurements.

## Longer context for ambiguous candidates

When several previous occurrences of a four-token suffix disagree on its successor, an offline variant compares up to 32 tokens of left context and prefers the most recent match on a tie. It uses only committed history. Replaying the released rule reproduced measured rounds, proposals and acceptances for every request in both launches. The longer rule reduced repository-edit rounds from 226 to 223, with 172 of 188 proposals accepted. The changes came from two edits. It yielded the same aggregate counts on the 33 previously measured workflow and retrieval requests. Three fewer rounds on these five edits gives limited grounds for investing in a new runtime path. The timing table uses the released four-token rule. [Per-request replays](repository-edit-results.json)

## Reproduction

Build both comparators and prepare the target and weights as documented in the [v0.3.19 copy study](feature-prefix-copy.md#reproduce). From the benchmark environment, run the following commands with a new output directory. The release archive contains the plan, full token streams, per-request counters and timings for both passes. [Raw archive](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.20/qwen4-35b-repository-edit-measurements.tar.gz)

```sh
python "$BENCH/repository_edits.py" --engine "$WORK/target-prefix" \
  --compatible-engine "$COMPAT_CONTEXT_ENGINE" --target "$TARGET" --four "$FOUR" \
  --parent "$PARENT" --public "$PUBLIC" --tendem "$TENDEM" --output "$WORK/repo-edits"

python "$BENCH/copy_context_replay.py" --measurements "$WORK/repo-edits" \
  --output "$WORK/repo-edits-replay.json"
```

For the earlier tasks, pass the extracted v0.3.19 `target-live` and `workflows` directories separately to the replay command.
