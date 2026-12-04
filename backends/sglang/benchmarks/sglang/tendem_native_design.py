"""Screen two serving changes on a frozen N18K42 checkpoint and confirm a winner on the release gate.

Run on the native RTX pod with --models, --source, --checkpoint, --panel, --holdout and a new --out.
Each study brackets candidates with controls. Only the highest panel ratio passing the prespecified
screen advances. The public reference always uses its released width and the 16x32 route.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from tendem_native_gate import RELEASE_IDS
from tendem_paired import FAMILIES, interval, load, pairing_for, rate
from tendem_prompts import digest

CONTROL = (16, "16x32")
VARIANTS = {"wide": (32, "16x32"), "short": (16, "8x16")}


def stage(checkpoint, public, out, width):
    config = json.loads((public / "config.json").read_text())
    sections = [section for section in config.values() if isinstance(section, dict) and "selector_top_k" in section]
    if len(sections) != 1 or sections[0]["selector_top_k"] != 16:
        raise ValueError("expected a public DFlash2 config with one 16-candidate selector")
    sections[0]["selector_top_k"] = width
    out.mkdir()
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "model.safetensors").symlink_to((checkpoint / "model.safetensors").resolve())


def compare(bases, candidate, counts, panel=None):
    pairing = pairing_for([*bases, candidate], {digest(ids) for ids in panel} if panel is not None else None)
    for lane in [*bases, candidate]:
        parts = json.loads((lane / "passes.json").read_text())
        if len(parts) != 3 or {p["family"]: len(p["rows"]) for p in parts} != counts:
            raise ValueError(f"{lane}: expected one complete pass per family")
        if any(type(row.get("spec_verify_ct")) is not int or row["spec_verify_ct"] <= 0
               for part in parts for row in part["rows"]):
            raise ValueError(f"{lane}: invalid verify count")
        if any(p["repeat"] != 0 or p["concurrency"] != 1 for p in parts):
            raise ValueError(f"{lane}: wrong concurrency or repeat")
    base, tested = load(bases), load([candidate])
    baseline = rate([v for f in FAMILIES for v in base[f]])
    speed = rate([v for f in FAMILIES for v in tested[f]])
    return {"pairing": pairing, "ratio": speed / baseline, "interval": interval(base, tested, FAMILIES, 10000, 0),
            "tok_s": speed, "base_tok_s": baseline,
            "families": {f: rate(tested[f]) / rate(base[f]) for f in FAMILIES}}


def screen_winner(screen):
    eligible = [name for name, result in screen.items()
                if result["ratio"] >= 1.02 and result["interval"][0] > 1]
    return max(eligible, key=lambda name: screen[name]["ratio"], default=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "models", "out", "panel", "holdout"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    panel, gate = [json.loads(path.read_text()) for path in (args.panel, args.holdout)]
    manifest = json.loads(args.panel.with_suffix(".meta.json").read_text())
    if (digest(gate) != RELEASE_IDS or digest(panel) != manifest["sha256"] or
            manifest["gate_sha256"] != RELEASE_IDS or set(map(tuple, panel)) & set(map(tuple, gate))):
        parser.error("incorrect or overlapping prompt sets")
    public = args.models / "27b-dflash2"
    info = json.loads((args.checkpoint / "provenance.json").read_text())
    if info["run"] != "N18K42" or info["initialization"] != "random":
        parser.error("expected the N18K42 native checkpoint")
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=args.checkpoint, check=True)
    args.out.mkdir(parents=True, exist_ok=False)
    for k in (16, 32):
        stage(args.checkpoint, public, args.out / f"draft-k{k}", k)
    report = {"scope": "RTX PRO 6000, one request, cute-dsl, fixed N18K42 weights. Speed only.",
              "checkpoint_manifest_sha256": hashlib.sha256((args.checkpoint / "SHA256SUMS").read_bytes()).hexdigest(),
              "panel_sha256": digest(panel), "gate_sha256": digest(gate), "screen": {}}

    def save():
        tmp = args.out / "study.tmp"
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.out / "study.json")

    def serve(tag, design, ids, public_weights=False):
        width, shape = design
        draft = public if public_weights else args.out / f"draft-k{width}"
        cmd = [sys.executable, str(Path(__file__).with_name("tendem_block_study.py")), "speed",
               "--source", str(args.source), "--models", str(args.models), "--out", str(args.out),
               "--ids", str(ids), "--draft", str(draft), "--tag", tag + "-", "--lanes", shape,
               "--port", "30640", "--server-args",
               "--disable-radix-cache --attention-backend flashinfer --fp4-gemm-backend flashinfer_cutedsl"]
        subprocess.run(cmd, check=True)
        return args.out / f"lane-{tag}-{shape}"

    save()
    before = serve("screen-before", CONTROL, args.panel)
    lanes = {name: serve(name, design, args.panel) for name, design in VARIANTS.items()}
    after = serve("screen-after", CONTROL, args.panel)
    report["screen"] = {name: compare([before, after], lane, manifest["counts"], panel) for name, lane in lanes.items()}
    best = screen_winner(report["screen"])
    if best is None:
        report["decision"] = "screen did not establish a gain; retain the native control"
        save()
        return
    report["winner"] = best
    save()
    public_a = serve("gate-public-before", CONTROL, args.holdout, True)
    base_a = serve("gate-native-before", CONTROL, args.holdout)
    winner = serve("gate-" + best, VARIANTS[best], args.holdout)
    base_b = serve("gate-native-after", CONTROL, args.holdout)
    public_b = serve("gate-public-after", CONTROL, args.holdout, True)
    counts = {"code": 60, "math": 60, "chat": 80}
    native = compare([base_a, base_b], winner, counts, gate)
    upstream = compare([public_a, public_b], winner, counts, gate)
    report.update(vs_native=native, vs_public=upstream)
    report["decision"] = ("speed target met; task quality pending" if upstream["ratio"] >= .95
                          else "speed target missed")
    save()


if __name__ == "__main__":
    main()
