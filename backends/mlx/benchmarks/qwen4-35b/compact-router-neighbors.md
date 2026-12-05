# Supplementing compact expert training with nearby router inputs

The original 512-channel model recovered useful multilingual predictions in serving. Can the existing 384-channel student preserve more of its teacher at the same deployment cost? This pilot keeps the fitted student's channel selection, then uses additional teacher evaluations from the existing training captures to update the retained down projections.

Compare the existing fit with two alternatives. For each expert take 24 training inputs that the router assigned to other experts. One arm selects inputs closest to the routing boundary, using the expert's logit minus that input's eighth-highest logit. The control samples 24 non-routed inputs uniformly. Both add the same total regression weight, one quarter of the routed sample count (one effective routed row for an unseen expert). We scale the regression inputs and teacher outputs together, and use the original routed samples to set the ridge penalty whenever available. Validation inputs are used only for scoring.

To select the pilot experts, sort all 256 by routed training sample count and take positions 4, 12, …, 252 (zero based). Score experts with at least one routed validation row. The advance criterion was a reduction of at least 2% in pooled held-out squared reconstruction error against the existing fit, and a lower error than the equal-budget random arm. All three arms use the same 48 training prompts and 12 validation prompts.

| Fit on 25 scorable experts | Squared error / teacher output energy |
| --- | ---: |
| Existing fit | 0.106361 |
| Near-boundary inputs | 0.105264 |
| Random non-routed inputs | 0.106697 |

The CPU router reproduced the captured top-eight cutoff for all 6,280 recorded expert selections, counting ties at the boundary. Seven of the 32 pilot experts had no routed validation rows. Across the remaining 191 expert–validation-row pairs, the near-boundary fit reduced relative error by 1.03%. It missed the 2% criterion, so this recipe stopped at the reconstruction screen. There is no live throughput result for the fit. [Per-expert results](compact-router-neighbors-results.json) · [Full-width benchmark](original512-prepacked.md)

Use the pinned Qwen target and the training and validation captures from the [compact MTP fit](compact-width.md).

```sh
python "$BENCH/compact_router_neighbors.py" --target "$TARGET" --capture "$CAPTURE" \
  --output "$WORK/near-router-results.json"
```
