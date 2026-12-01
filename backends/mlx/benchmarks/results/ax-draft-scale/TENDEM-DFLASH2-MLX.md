# The published Tendem drafter on MLX

The drafter published for the CUDA tree route
([AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2))
keeps the layout of the public DFlash2 drafter. This check asks whether AX Engine on MLX loads
it in the public drafter's place, and what it serves then.

It is a development check on an Apple M2 Ultra with 192 GB and MLX 0.32.4, not a result on M5 or
later. One pass a lane, 20 prompts, greedy, one request at a time, in the order public drafter,
Tendem drafter, public drafter, direct. The target is a local copy of the Qwen 3.8 27B AXQ MXFP4
pack. The server loads either drafter from a local directory, converts it to MXFP4 and drafts in
blocks of 8 with the adaptive window and handoff disabled.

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
