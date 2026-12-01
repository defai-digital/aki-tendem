# The published Tendem drafter on MLX

The drafter published for the CUDA tree route
([AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2))
keeps the layout of the public DFlash2 drafter. This check asks whether AX Engine on MLX loads
it in the public drafter's place, and what it serves then.

It is a development check on an Apple M2 Ultra with 192 GB and MLX 0.32.4, not a result on M5 or
later. One pass a lane, 20 prompts, greedy, one request at a time, in the order public drafter,
Tendem drafter, public drafter, direct. The target is a local copy of the Qwen 3.8 27B AXQ MXFP4
pack. The server loads either drafter from a local directory, converts it to MXFP4 and drafts in
blocks of 8. The adaptive window is on and the handoff to MTP is off
(`AX_MLX_DFLASH2_HANDOFF=0`); the round is a chain, not a tree.

| Lane | Coding tok/s | Chat tok/s | Accepted of proposed, coding | Tokens per step (coding, chat) | Streams equal to direct |
| --- | ---: | ---: | ---: | --- | ---: |
| direct | 36.19 | 36.47 | | | |
| public DFlash2, first launch | 46.22 | 37.31 | 2450 of 3936 | 3.15, 2.44 | 18 of 20 |
| Tendem drafter | 46.07 | 37.51 | 2457 of 4008 | 3.16, 2.43 | 18 of 20 |
| public DFlash2, second launch | 46.39 | 37.45 | 2450 of 3936 | 3.15, 2.44 | 18 of 20 |

What it shows:

- **The file loads unchanged.** No conversion step is needed beyond the one the engine applies to
  the public drafter. The server log names the Tendem weights by their digest.
- **No speed difference on this route.** The Tendem drafter is within 0.5% of the public
  drafter's mean on both families, and the public drafter's two launches differ by 0.4%. The
  drafter was fine-tuned on 16-token blocks for a tree of candidates; this route drafts one block
  of 8.
- **The streams are not the same.** The Tendem drafter's output equals the public drafter's on
  18 of 20 prompts, and each equals direct decoding on 18 of 20, on different prompts
  (`projection-code-1` and `chat-reading-zh` for Tendem, `chat-budget` and `chat-reading-zh` for
  the public drafter).

What it does not show: task quality, a 16-token block, another MLX runtime (oMLX, dflash-mlx and
mlx-lm were not run), another target pack, or M5. The 4-bit NVFP4 copy of the drafter is a CUDA
format and was not tried.

## Other round shapes

The check above uses one round shape. Six were run to see whether the block length, the engine's
MXFP4 conversion of the drafter or the tree hides a difference. Same host, target, prompts and
rule: one pass a lane, 20 prompts, 4,352 output tokens. The measure is verify rounds, which does
not depend on the host's kernels; fewer rounds for the same tokens is the drafter's part of a
speed-up.

| Round shape | Public, rounds | Tendem, rounds | Tendem over public | Prompts where Tendem needs fewer, more, the same |
| --- | ---: | ---: | ---: | --- |
| adaptive window, chain, block 8 (the check above) | 1453 | 1450 | −0.2% | 7, 9, 4 |
| adaptive window, chain, block 16 | 1474 | 1446 | −1.9% | 13, 4, 3 |
| adaptive window, chain, block 8, drafter kept in BF16 | 1443 | 1444 | +0.1% | 10, 8, 2 |
| full window, chain, block 8 | 1205 | 1196 | −0.7% | 12, 4, 4 |
| full window, tree of 8 rows, block 8 | 1125 | 1121 | −0.4% | 9, 8, 3 |
| full window, chain, block 16 | 1141 | 1118 | −2.0% | 10, 6, 4 |

- **At the block of 8 the two drafters need the same number of rounds**, within 1%, on the chain
  and on the tree. The full window with a tree of 8 rows is the engine's default on hosts with
  the NAX verify kernel (M5 or later), so the route this project qualifies on is the one where
  the fine-tune shows least.
- **At a block of 16 the Tendem drafter needs 2% fewer rounds**, on both window rules. That is the
  block it was fine-tuned on. It is one pass over 20 prompts, so 2% is an indication, not a
  resolved difference, and on this host the 16-token rounds are slower than the 8-token ones for
  both drafters (43 against 46 tok/s on code with the adaptive window, 24 against 38 with the
  full window).
- **The MXFP4 conversion is not what hides it**: with the drafter kept in BF16 the rounds are the
  same and both drafters are slower.
- The tree was asked with 16 rows and a 16-token block as well; the engine verified a chain
  there, so no 16-row tree was measured.

The rates of these lanes are in the JSON. They are not M5 rates: this host has no NAX verify
kernel, and a round wider than the adaptive window costs more here than it does there.

The harness has no flag for `AX_MLX_DFLASH2_BLOCK`, `AX_MLX_DFLASH2_WINDOW`,
`AX_MLX_DFLASH2_TREE_ROWS` or `AX_MLX_DFLASH2_BF16` and strips them from its environment, so each
lane started the server through a wrapper that exported them. A traced prompt confirmed the
shape: with the window pinned to 8 every round verified a tree (105 of 105); with the adaptive
window one round of 137 did.

[Rounds, rates and acceptance by round shape](tendem-dflash2-mlx-routes.json).

## Reproduce

```sh
harness=benchmarks/results/ax-draft-scale/compare_dflash2.py
python "$harness" adaptive --server "$server" --target "$pack" --drafter "$public" --output-dir "$out/public-a"
python "$harness" adaptive --server "$server" --target "$pack" --drafter "$tendem" --output-dir "$out/tendem"
python "$harness" adaptive --server "$server" --target "$pack" --drafter "$public" --output-dir "$out/public-b"
python "$harness" direct --server "$server" --target "$pack" --output-dir "$out/direct"
```

`$tendem` is a directory with the published `config.json` and `model.safetensors`.

[Rates, counts and stream digests by prompt](tendem-dflash2-mlx.json).
