# Final-token verification on the prepacked Qwen4 MTP

When a greedy request has one output slot left, the target must still evaluate the last emitted token to predict its successor. A buffered request discards both model states when it returns. Previously the 384-channel MTP updated its draft cache on this last step. A two-token request also initialized the draft cache over the entire prompt, although it could never propose a token.

The patch uses the existing singleton target forward and the existing combined argmax and top-two finiteness check on the final row. It counts the target round, filters terminal and undefined token IDs, and avoids both disposable cache operations. It applies only to the prepacked, buffered MLX route. A caller retaining the cursor for another turn still needs the original cache transition. Earlier verification phases measure the target call through token selection. In the patched final step, the verifier timer also includes the finite-logit check.

## Measurement

The comparison uses the v0.3.9 weights on one M2 Ultra and 51 requests per launch. Eight multilingual prompts each contribute output caps of 1, 2, 3, 4 and 32, plus a synthetic 499-token input at cap 2. One further request stops naturally. Re-prefilling two prefixes of its direct output exercises EOS in the final slot and EOS at prefill. The test checks every output ID against direct decoding and compares every request's accepted, proposed and verification counts across all launches. Both binaries warm up before each panel. The four launches use old/new/new/old order with the request order reversed for the last two. Latency covers the full buffered request after model loading.

Each old and new pass returned the same 402 tokens and per-request counters. The clean control binary reproduced the v0.3.9 holdout binary digest. In the separate first comparison against the original published packing-study binary, cap-2 latency fell 0.87% on short inputs and 0.96% on 499-token inputs. The table reports the clean-build confirmation on the same prompts.

| Input / output cap | Requests per pass | Old mean ms | New mean ms | Latency change |
| --- | ---: | ---: | ---: | ---: |
| Short / 1 | 8 | 195.06 | 195.05 | −0.01% |
| Short / 2 | 8 | 215.06 | 213.16 | −0.88% |
| 499 tokens / 2 | 8 | 479.07 | 474.31 | −0.99% |
| Short / 3 | 8 | 233.96 | 233.85 | −0.05% |
| Short / 4 | 8 | 249.75 | 249.07 | −0.27% |
| Short / 32 | 8 | 813.02 | 813.83 | +0.10% |

The eight-prompt paired bootstrap interval for the short cap-2 latency change was −1.17% to −0.59%. For the 499-token cap-2 requests it was −1.06% to −0.93%. For cap 32 it was −0.41% to +0.70%. These are within-panel intervals on one device, calculated by averaging both passes for each prompt and resampling the eight paired prompts 10,000 times (NumPy generator seed 42). The three extra EOS cases serve as correctness checks. The ordinary CLI smoke test covered the native, public fallback and direct fallback routes with the released weights. [Raw comparisons and CLI checks](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.10/qwen4-35b-buffered-tail-measurements.tar.gz)

## Reproduction

Follow the prepacked model card to build the benchmark binary. Save one copy before applying `compact-buffered-tail.patch` and one after. Use the v0.3.9 weights and the same engine checkout, compiler and target pack for both binaries. [Model card and build commands](compact-prepacked-model-card.md)

```sh
python "$BENCH/compact_buffered_tail.py" --control "$CONTROL" --candidate "$CANDIDATE" \
  --target "$TARGET" --bundle "$PREPACKED" --output "$WORK/tail-comparison"
```

For the Rust readout regression, apply `compact-buffered-tail-test.patch` to the patched checkout. The upstream test target also includes a DFlash2 fixture at compile time. Copy the public DFlash2 snapshot's `config.json` into `crates/ax-engine-core/tests/fixtures/qwen4_35b/dflash2-config.json` (SHA-256 `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f`). Run `cargo test --locked --release -p ax-engine-mlx --lib bonus_read_tests`. This compares the existing token and margin operations to the combined operation on tied logits, a finite winner with a nonfinite runner-up, and nonfinite winners.
