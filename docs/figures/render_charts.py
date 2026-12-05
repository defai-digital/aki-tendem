"""Render the README charts in the AX Engine for SGLang style.

    python docs/figures/render_charts.py

Needs matplotlib. Numbers come from the linked study reports. Update
figures and their corresponding tables together. Public DFlash2 uses the stock SGLang orange. Tendem
uses the AX Engine green. The background is #f5f8fc.
"""
from pathlib import Path

from chart_style import bar_chart, percent

OUT = Path(__file__).resolve().parent

SGLANG = "#e36a12"   # public DFlash2, the stock SGLang speculative route
AX = "#37b67c"       # Tendem, the AX Engine green
AX_LIGHT = "#91d7b7"
AX_DARK = "#0b5d36"


def gain(values, digits=2):
    """Label suffix: each series against series 0, Public DFlash2."""
    return [[None if s == 0 or v is None else percent((v / values[0][c] - 1) * 100, digits)
             for c, v in enumerate(row)] for s, row in enumerate(values)]


def finish(path):
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")


def qwen4_rtx_four_head():
    path = OUT / "qwen4-rtx-fp8-nomination.svg"
    panels = [
        {"title": "24 prompts", "categories": ["Natural stop", "64 tokens"],
         "values": [[292.39, 239.45], [300.01, 250.91]]},
        {"title": "36 prompts", "categories": ["Natural stop", "64 tokens"],
         "values": [[278.79, 241.46], [287.15, 252.77]]},
    ]
    for panel in panels:
        panel["suffix"] = gain(panel["values"])
    bar_chart(
        path,
        title="RTX PRO 6000 · Qwen4-35B-A3B · FP8 nomination",
        subtitle="One GPU · batch one · shared stable target · four draft heads in one server",
        series=[("Public DFlash2", SGLANG), ("Tendem FP8", AX)],
        panels=panels,
        xlabel="Output tokens per second · same scale in both panels",
        note="The public bars pool both captured graphs and both launches. This is a development host.",
        fmt=lambda v: f"{v:.2f}",
        headroom=0.28,
        description="Qwen4 FP8 nomination against public DFlash2 on one RTX PRO 6000, natural stop and 64 tokens.",
    )
    finish(path)


def qwen4_rtx_one_drafter():
    path = OUT / "qwen4-rtx-one-drafter.svg"
    panels = [
        {"title": "24 prompts", "categories": ["Natural stop", "64 tokens"],
         "values": [[275.60, 224.61], [294.96, 245.23]]},
        {"title": "36 prompts", "categories": ["Natural stop", "64 tokens"],
         "values": [[269.33, 232.38], [278.76, 243.43]]},
    ]
    for panel in panels:
        panel["suffix"] = gain(panel["values"])
    bar_chart(
        path,
        title="RTX PRO 6000 · Qwen4-35B-A3B · one drafter per server",
        subtitle="Four fresh launches · one resident draft graph · same stable target and context limit",
        series=[("Public DFlash2", SGLANG), ("Tendem FP8", AX)],
        panels=panels,
        xlabel="Output tokens per second · same scale in both panels",
        note="These rates are a different serving path from the four-head chart. Do not compare the two charts.",
        fmt=lambda v: f"{v:.2f}",
        headroom=0.28,
        description="Qwen4 FP8 nomination with one drafter per server on one RTX PRO 6000.",
    )
    finish(path)


def qwen4_m2_affine8():
    path = OUT / "qwen4-m2-affine8.svg"
    values = [[42.56, 42.58], [43.73, 44.18]]
    bar_chart(
        path,
        title="M2 Ultra · Qwen4-35B-A3B · 8-bit nomination",
        subtitle="Development host · both drafters resident · order reversed on a second pass",
        series=[("Public DFlash2", SGLANG), ("Affine Tendem", AX)],
        panels=[{"title": "Mixed-domain panels", "categories": ["24 prompts", "36 prompts"],
                 "values": values, "suffix": gain(values)}],
        xlabel="Output tokens per second",
        note="Every output token matched direct decoding. Direct ran in other processes and is not on this chart. Not an M5 result.",
        fmt=lambda v: f"{v:.2f}",
        headroom=0.32,
        description="Eight-bit Qwen4 nomination against public DFlash2 on an Apple M2 Ultra development host.",
    )
    finish(path)


def published_drafter():
    path = OUT / "qwen38-published-drafter.svg"
    bar_chart(
        path,
        title="RTX PRO 6000 · Qwen3.8-27B · published drafter",
        subtitle="Lattice tree · one request · 200 prompts × 256 tokens · change against the public drafter",
        series=[("B16L42, published", AX), ("B16L43, other seed", AX_LIGHT), ("B16P42", AX_DARK)],
        panels=[{
            "title": "Three hosts",
            "categories": ["Host 3 · holdout", "Host 1 · holdout", "Host 1 · new set",
                           "Host 2 · new set", "Host 3 · new set"],
            "values": [
                [5.9, 5.5, 3.5, 5.9, 3.8],
                [6.2, None, 0.4, 2.6, 0.7],
                [6.8, 6.1, 3.5, 5.2, 4.1],
            ],
            "missing": "not run",
        }],
        xlabel="Change in output tokens per second",
        note="Holdout is the set used to choose the published seed. The new set was fixed before any drafter ran on it. Intervals resample prompts only.",
        fmt=lambda v: percent(v, 1),
        tick_suffix="%",
        headroom=0.34,
        left_label=1.55,
        description="Published Qwen3.8-27B Tendem drafter against public DFlash2 on three RTX PRO 6000 hosts.",
    )
    finish(path)


def nvfp4_drafter():
    path = OUT / "qwen38-nvfp4-drafter.svg"
    bar_chart(
        path,
        title="RTX PRO 6000 · 4-bit drafter against its BF16 weights",
        subtitle="Lattice tree · one request · 200 prompts × 256 tokens · same GPU before and after",
        series=[("NVFP4 MLP vs BF16 B16L42", AX)],
        panels=[{
            "title": "Six comparisons",
            "categories": ["H1 G1 CUTLASS", "H1 G1 cute-dsl", "H4 G0 CUTLASS",
                           "H4 G1 CUTLASS", "H4 G2 cute-dsl", "H4 G3 cute-dsl"],
            "values": [[3.5, 4.6, 3.6, 5.7, 4.7, 4.1]],
        }],
        xlabel="Change in output tokens per second",
        note="H1 is the first host and H4 the fourth. The study scripts pin CUTLASS. The engine default on this GPU is cute-dsl.",
        fmt=lambda v: percent(v, 1),
        tick_suffix="%",
        headroom=0.28,
        left_label=1.45,
        description="Experimental NVFP4 copy of the published drafter against the same BF16 checkpoint.",
    )
    finish(path)


def tendem_v2():
    path = OUT / "qwen38-tendem-v2.svg"
    bar_chart(
        path,
        title="RTX PRO 6000 · Tendem v2 fine-tunes",
        subtitle="Lattice tree · one request · 200 holdout prompts × 256 tokens · public drafter at 269.5 tok/s",
        series=[("Change vs public DFlash2", AX)],
        panels=[{
            "title": "One epoch from the public weights",
            "categories": ["B16U42", "B16LD42-b2", "ft-b16-a", "B16P42", "B16P43",
                           "B16PQ42h", "B16PLD42", "B16A42"],
            "values": [[3.4, 5.8, 5.6, 7.3, 4.3, 5.7, 6.4, 5.4]],
        }],
        xlabel="Change in output tokens per second",
        note="B16P42 and B16P43 are two seeds of one recipe, 3.0 points apart. These checkpoints are not published.",
        fmt=lambda v: percent(v, 1),
        tick_suffix="%",
        headroom=0.28,
        left_label=1.35,
        description="Tendem v2 block-16 fine-tunes against public DFlash2 on one RTX PRO 6000.",
    )
    finish(path)


def main():
    qwen4_rtx_four_head()
    qwen4_rtx_one_drafter()
    qwen4_m2_affine8()
    published_drafter()
    nvfp4_drafter()
    tendem_v2()


if __name__ == "__main__":
    main()
