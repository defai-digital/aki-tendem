# Repeatability of NVFP4 expert routing on Qwen4-35B

The RTX PRO 6000 measurements in v0.2.17 localized variation to the first target expert layer with equal input activations, router scores, expert IDs and weights at all prefill positions. This experiment reuses the actual packed layer-zero weights and six recorded routing payloads from that run. Stock alignment assigns flattened (token, slot) indices to padded expert blocks. The order of indices inside an expert can change between calls. The two Marlin matrix multiplications consume this alignment and write their results back by route index.

With eight calls per input, all 42 comparisons to the first call changed the live row order and the expert output under the stock settings. The block expert IDs stayed the same. Reusing the exact alignment arrays from the first call made both GEMMs, the activation and the combined expert output repeat. Disabling atomic additions on both GEMMs while rebuilding the stock alignment still produced unequal combined outputs in 27/42 comparisons in the initial instrumented replay. In a second run using the packaged replay script, the stock combined outputs differed in 39/42 comparisons. The full-sort reference and the Triton implementation each had zero differences in 42 comparisons, and their expert outputs matched bit for bit on all six inputs. These counts describe one layer and these six inputs.

The optional Triton kernel writes ascending original route indices inside each expert's existing range. It retains upstream block labels, activation and weight lookup by original index, the inactive prefix, the two published size words and the trailing padding. The existing pinned small-input path already writes stable rows for at most 64 pairs when the expert count exceeds its small-batch threshold. A CPU reference checked 450 GPU alignments across ten sizes, five block widths and three routing distributions. The largest test had 16,384 routes. The reference included filtered routes, empty experts and partially filled blocks.

## Serving repeatability

Six frozen requests (two code, two math and two chat) each ran three times with greedy sampling and a 48-token cap on each lane. The table counts prompts with *one identical complete token stream across all three passes*. Each column has six distinct prompts. The stock direct control in the first row also collected a one-time packed-weight capture.

| Target control | Direct | Public DFlash2 | Ranked Tendem |
| --- | ---: | ---: | ---: |
| Stock alignment, capture run | 0/6 |  |  |
| Canonical full sort | 5/6 | 3/6 | 3/6 |
| Canonical Triton | 2/6 | 2/6 | 4/6 |
| Canonical Triton, ordered GEMM reductions | 2/6 | 3/6 | 5/6 |

The initial five reported token IDs and log probabilities varied on all six stock direct prompts. All three canonical controls repeated those initial five IDs and probabilities on every prompt and lane. Later tokens could still differ. With canonical Triton and ordered reductions, ranked equaled the corresponding direct answer on 9/18 samples, public on 8/18. The full-sort and Triton implementations produced the same layer-zero expert output in offline replay. Their individual serving launches above do not establish a speed or stability ranking between them.

## Reproduce

Use the pinned SGLang source, target, CUDA environment, public drafter, ranked basis and prompt plans from the parent benchmark. Set `STUDY` to this directory's absolute path. The overlay is experimental and limited to non-EP NVFP4 Marlin on the tested single-request setup. Run the kernel test with the Python environment that imports that SGLang build.

```sh
git -C "$SGLANG_SRC" apply --check "$STUDY/stable-marlin.patch"
git -C "$SGLANG_SRC" apply "$STUDY/stable-marlin.patch"
export PYTHONPATH="$STUDY${PYTHONPATH:+:$PYTHONPATH}"
python "$STUDY/check_alignment.py"
export AX_TENDEM_STABLE_NVFP4_ROUTES=1
export AX_TENDEM_ORDERED_NVFP4_REDUCE=1
```

The first switch enables canonical route ordering. The second independently disables Marlin atomic addition for NVFP4, including singleton decode. Set these before starting the server. Use the parent benchmark's same-server crossover commands with these variables to evaluate the public and learned draft heads on this target configuration. The study keeps target arithmetic identical across competing heads.

For the offline replay, use the expert input directory produced by the v0.2.17 trace procedure. To capture the layer's packed weights on the same build, start a separate diagnostic direct server after applying `capture-weights.patch` to the pinned runner. Set `AX_TENDEM_CAPTURE_INPUTS` to the full path of the expert input directory and `AX_TENDEM_CAPTURE_WEIGHTS` to a new local file path. Send the six original prompt token sequences. The helper saves the effective arguments once, on a matching eager prefill. These arguments include model weights and stay on the measurement host. Remove that capture patch and unset both capture switches before measurement. For offline replay, also unset both target arithmetic switches to start from stock alignment.

```sh
python "$STUDY/replay_stages.py" "$WEIGHT_CAPTURE" "$EXPERT_INPUTS" > replay.json
```

The replay records the row and expert order consumed by the GEMMs, the gate/up projection, the gated activation, the down projection and the final expert output. It compares stock and fixed alignments, GEMM atomic flags, a full-sort reference and the Triton implementation on the same inputs. The copies and synchronizations in this diagnostic preclude latency claims.
