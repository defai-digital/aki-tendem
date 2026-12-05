# Shrinking sparse expert activation estimates during native MTP fitting

Twenty of 256 routed experts received zero training activations in the original capture, and 36 received only one to four. The released selector ranks channels using observed squared activation times output-weight energy. For experts with zero observations it substitutes a gate/up weight-energy estimate. Test whether an abrupt switch from the prior at zero observations to fully empirical ranking at one observation discards useful channels.

Hold the 384-channel width, capture hashes, output ridge fit, teacher, validation rows, runtime and readout fixed. Use eight prior observations: scale the gate/up weight-energy vector to the observed mean energy, then combine with the empirical estimate in proportion to the training row count. Use the existing weight-only ranking at zero observations. Rerun the unmodified selection as control, require the released fitted weight hash, and report relative squared error pooled across validation activations as well as for experts with 1–8 and 9+ captured training rows. Exclude zero-observation experts from the sparse subgroup since both recipes give them the same weights.

Advance only if pooled fitted error falls by at least 2% relative and the 1–8 subgroup improves. Reproduce the fitted candidate bytes before any live test. A passing offline result warrants a matched 24-request serving comparison against the original 384 BF16 model with the same affine4 readout. Select for a larger study only if both passes favor the new model on multilingual throughput, the paired interval lower bound exceeds zero, and confirmation loses at most 1%. The original 48-request multilingual panel has already informed development and is a regression panel.

## Results on M2 Ultra

The control reproduced the v0.3.8 BF16 weight hash. Two independent fits of the prior produced the same candidate hash. Relative squared expert error on 204 held-out rows fell from 0.08333 to 0.07942 (−4.69%). For experts with 1–8 observations it fell from 0.22303 to 0.21865. Experts with zero training observations were unchanged. These are reconstruction scores on the same routed inputs. The effective number of independent observations is smaller when several tokens come from one prompt.

The live candidate accepted 146 proposals per multilingual pass against 143 for the control. On confirmation it accepted 166 against 168. The multilingual throughput change was +0.28% (paired 95% interval −0.99% to +1.60%), and the confirmation change was −0.57% (−1.41% to −0.06%). Both launches of each route reproduced all 768 direct tokens. The candidate failed the registered serving criterion and stays experimental. [Fit hashes, individual pass rates and intervals](compact-channel-prior-results.json)

The initial runner omitted the batched-verifier flag for the experimental alias. The native engine rejected that launch before returning any measurements. The corrected runner resumed from its bound protocol and completed all six launches. All compact schedules are now checked for zero rejection replay, including the prepacked route. The four archived v0.3.9 prepacked launches on the short and long panels also passed that check.

To reproduce, fit the original v0.3.3 captures at 384 channels once with `--channel-prior-rows 0` and twice in separate directories with `--channel-prior-rows 8`. Pass those three fit directories to the runner, along with the v0.3.8 precision reference. Use the width-capable v0.3.9 benchmark executable and the full pinned target.

```sh
python "$BENCH/compact_channel_prior.py" --engine "$BIN/qwen4_expert_precision" --target "$TARGET_WITH_MTP" \
  --control "$CONTROL" --candidate "$CANDIDATE" --repeated "$REPEATED" \
  --reference "$EVIDENCE_038/affine8/serving" --output "$WORK/channel-prior-study"
```
