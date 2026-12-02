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
  there, so no 16-row tree was measured. [The section below](#a-16-token-block-on-the-tree) finds
  why and measures it.

The rates of these lanes are in the JSON. They are not M5 rates: this host has no NAX verify
kernel, and a round wider than the adaptive window costs more here than it does there.

The harness had no flag for `AX_MLX_DFLASH2_BLOCK`, `AX_MLX_DFLASH2_WINDOW`,
`AX_MLX_DFLASH2_TREE_ROWS` or `AX_MLX_DFLASH2_BF16` when these lanes ran and strips them from its
environment, so each lane started the server through a wrapper that exported them. It has had
`--dflash2-block`, `--dflash2-window` and `--dflash2-tree-rows` since 2026-12-02. A traced prompt confirmed the
shape: with the window pinned to 8 every round verified a tree (105 of 105); with the adaptive
window one round of 137 did.

[Rounds, rates and acceptance by round shape](tendem-dflash2-mlx-routes.json).

## A 16-token block on the tree

The 16-row tree over a 16-token block could not be measured above because the engine verified a
chain. The cause is a limit in the engine, not in either drafter: the tree kernel of the
gated-delta layers kept one recurrent state per depth for eight depths
(`GATED_DELTA_TREE_MAX_DEPTH = 8`), so the tree builder declined any block longer than 8 and no
tree could reach the eighth draft or any later one.

Two measurements on 2026-12-02 look at what that limit costs. Same host, target and rule as
above, on other prompts: 60 of the second release holdout (the first 20 of code, math and chat),
256 output tokens each, one pass a lane. The measure is again verify rounds.

### What the drafts hold

Each drafter was recorded on the chain with a draft at every output position, at a block of 16 and
of 8 (15,240 drafts a lane), and the engine's `scripts/simulate_dflash2_tree.py` replayed the
requests under other round shapes. The replayed chain agrees with what the engine's own verify
matched on all but 4 of 60,140 rounds.

Position 1 is the token after the anchor. Block of 16, all 60 prompts:

| Draft position | 1 | 4 | 8 | 12 | 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tendem: chain right so far | 0.86 | 0.50 | 0.32 | 0.22 | 0.16 |
| public: chain right so far | 0.85 | 0.50 | 0.30 | 0.17 | 0.09 |
| Tendem: right here, given right before | 0.86 | 0.86 | 0.90 | 0.91 | 0.90 |
| public: right here, given right before | 0.85 | 0.86 | 0.89 | 0.84 | 0.78 |

- **Positions 9 to 15 are drafted and are right.** A Tendem draft that is right through position
  8 is right at each later position 90% of the time. The public drafter falls from 89% to 78%
  over the same positions. This is where the fine-tune on 16-token blocks shows; up to position 8
  the two drafters differ by a point at most.
- **How often a chain gets that far depends on the text.** At position 8 the Tendem chain is
  still right in 54% of drafts on math, 35% on code and 7% on chat. Depth pays on math and code.
  Chat needs width: its target token is among the 16 candidates through position 8 in 25% of
  drafts.
- Drafting 16 positions does not hurt the first 8: the chain cut to 8 rows commits 4.07 tokens a
  round from the block of 16 and 4.02 from the block of 8.

Tokens per round in the replay, Tendem then public:

| Round shape | Code | Math | Chat | All |
| --- | --- | --- | --- | --- |
| chain of 8 rows, block 8 | 4.11, 3.97 | 5.70, 5.47 | 3.05, 2.98 | 4.02, 3.90 |
| tree of 8 rows, block 8 (the default on M5 or later) | 4.29, 4.14 | 5.89, 5.66 | 3.41, 3.29 | 4.31, 4.15 |
| tree of 16 rows, block 8 | 4.53, 4.38 | 6.50, 6.31 | 3.77, 3.66 | 4.69, 4.54 |
| chain of 16 rows, block 16 | 4.86, 4.47 | 7.51, 6.85 | 3.16, 3.03 | 4.57, 4.29 |
| tree of 12 rows, block 16 | 4.97, 4.57 | 7.42, 6.82 | 3.69, 3.50 | 4.94, 4.60 |
| tree of 16 rows, block 16 | 5.31, 4.78 | 8.29, 7.47 | 3.83, 3.64 | 5.26, 4.86 |
| tree of 32 rows, block 16 | 5.56, 5.12 | 9.32, 8.42 | 4.12, 3.92 | 5.66, 5.27 |
| every covered position accepted, block 16 | 7.69, 8.00 | 12.01, 11.04 | 5.80, 5.63 | 7.78, 7.63 |

Rows spent on a block of 8 run out of depth: for the Tendem drafter 32 rows there commit 4.92
tokens a round, no more than 12 rows over a block of 16. The last line is a bound, not a route: it
accepts every leading position whose target token is among the candidates, whatever the rows.

### Served, with the limit raised

Raising the constant to 16 is the whole change to the engine. The kernel keeps its per-depth
states on each thread's stack, 17 small rows instead of 9. Three tests were extended to a block of
16: the tree builder against its host reference, the kernel against the chain kernel bit for bit
in float32 and bfloat16 down to depth 15, and a model's tree forward and commit against a chain
verify of every path.

The served lanes then verified a tree on every round. Tokens per round:

| Lane | Rounds | Code | Math | Chat | All | Replay, all | Streams equal to direct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tendem, 8 rows, block 8 | 3513 | 4.42 | 5.91 | 3.41 | 4.36 | 4.31 | 54 of 60 |
| Tendem, 16 rows, block 8 | 3205 | 4.72 | 6.52 | 3.80 | 4.77 | 4.69 | 57 of 60 |
| Tendem, 16 rows, block 16 | 2894 | 5.32 | 8.33 | 3.85 | 5.29 | 5.26 | 56 of 60 |
| public, 8 rows, block 8 | 3717 | 4.00 | 5.68 | 3.30 | 4.12 | 4.15 | 54 of 60 |
| public, 16 rows, block 16 | 3145 | 4.78 | 7.51 | 3.65 | 4.86 | 4.86 | 55 of 60 |

The replay predicted the served count within 2% on every lane. The difference comes from the
few prompts on which a served lane and the recorded chain write different text, one code prompt
most of all; over the prompts with the same stream (54 to 58 a lane) the served and replayed
rounds differ by less than 0.1% on every lane.

Ratios of tokens per round, with a 95% interval from resampling prompts, and the same ratio over
only the prompts where both lanes wrote the same stream:

| Contrast | Code | Math | Chat | All | All, same stream |
| --- | ---: | ---: | ---: | --- | --- |
| Tendem: 16 rows at block 16 over 8 rows at block 8 | 1.205 | 1.410 | 1.130 | 1.214 (1.176 to 1.258) | 1.214 on 57 |
| Tendem: 16 rows at block 8 over 8 rows at block 8 | 1.069 | 1.104 | 1.114 | 1.096 (1.080 to 1.113) | 1.090 on 56 |
| public: 16 rows at block 16 over 8 rows at block 8 | 1.195 | 1.323 | 1.104 | 1.182 (1.146 to 1.231) | 1.175 on 54 |
| Tendem over public, 16 rows at block 16 | 1.114 | 1.109 | 1.057 | 1.087 (1.070 to 1.103) | 1.086 on 57 |
| Tendem over public, 8 rows at block 8 | 1.105 | 1.041 | 1.032 | 1.058 (1.036 to 1.089) | 1.050 on 56 |

- **The 16-row tree over a 16-token block commits 21% more tokens a round than the default
  shape**, with fewer rounds on 60 of 60 prompts. Half of that needs the longer block: 16 rows
  over a block of 8 give 10%.
- **The Tendem drafter needs fewer rounds than the public drafter on both shapes here**: 9% more
  tokens a round at the block of 16 (fewer rounds on 53 prompts, more on 4) and 5 to 6% at the
  block of 8. The 20 prompts above showed no difference at the block of 8. These are other
  prompts and three times as many; both results stand as measured.
- The tree at depth 16 is not less faithful to direct decoding than the default shape: 56 of 60
  streams equal direct, against 54 of 60. That count is a diagnostic. Task quality was not scored.

### What this does not show

The rate on M5. On this host a 16-row round takes 182 ms to verify against 98 ms for 8 rows, so
the 16-row lanes run at 25 to 27 tok/s, below direct decoding (35.9) and below the 8-row lanes
(38 to 40). Without the NAX verify kernel the extra rows cost more than the tokens they add.

The engine's own record for the M5 Max gives 43.7 ms for an 8-row round and 48.6 ms for a 16-row
round at the block of 8. Priced at those costs, and adding 2 ms for drafting 16 positions (the
draft takes 2.6 ms longer on this host), the replayed rounds of the Tendem drafter come to 104
tok/s for 16 rows at block 16 against 99 for the default: 5% more over the 60 prompts, 21% more
on math, 7% more on code and 3% less on chat. Choosing the cheaper shape for each request would
give 9%. For the public drafter the same arithmetic gives 1% and 5%. This is arithmetic on
recorded costs, not a measurement; it needs a run on M5.

It also does not show a tree of more than 16 rows served (24 and 32 rows are replay only; the
kernel holds 16), more than one pass, or another target pack.

[Positions, replay, served rounds, contrasts and the projection](tendem-dflash2-mlx-depth.json).
[The 60 prompts](tendem-dflash2-mlx-depth-prompts.jsonl).

```sh
harness=benchmarks/results/ax-draft-scale/compare_dflash2.py
study=benchmarks/results/ax-draft-scale/dflash2_block_depth.py
prompts=benchmarks/results/ax-draft-scale/tendem-dflash2-mlx-depth-prompts.jsonl
# a draft at every output position; the rates of these runs mean nothing
python "$harness" adaptive --server "$server" --target "$pack" --drafter "$tendem" --output-dir "$out/trace-16" \
  --prompts "$prompts" --output-tokens 256 --dflash2-block 16 --dflash2-tree-rows 0 \
  --dflash2-candidate-trace "$out/tendem-b16.jsonl" --dflash2-trace-every-position
python "$study" replay --prompts "$prompts" --simulator scripts/simulate_dflash2_tree.py \
  --trace tendem-b16="$out/tendem-b16.jsonl" --work "$out/work" --output "$out/replay.json"
# served
python "$harness" adaptive --server "$server" --target "$pack" --drafter "$tendem" --output-dir "$out/t16-b16" \
  --prompts "$prompts" --output-tokens 256 --dflash2-block 16 --dflash2-window 16 --dflash2-tree-rows 16
python "$harness" direct --server "$server" --target "$pack" --output-dir "$out/direct" --prompts "$prompts" --output-tokens 256
python "$study" served --lane t16-b16="$out/t16-b16" --lane t8-b8="$out/t8-b8" --direct "$out/direct" \
  --contrast t16-b16 t8-b8 --output "$out/served.json"
```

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
