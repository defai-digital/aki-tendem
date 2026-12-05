"""Check the 27B SGLang drafter's quantization after the server becomes ready.

The local conversion records NVFP4 or W4A16_NVFP4 in the drafter config.
The pinned SGLang loader emits a live hook marker and reports the loaded
algorithm on the DFlash2 model's completed weight-load line. The study
drivers call this after the external serve helper returns, which is after
the weight load has been logged. Run this file directly to validate a
captured log: `python tendem_quant_check.py SERVER_LOG [QUANT_ALGO]`.
"""
import json
import os
import re
from pathlib import Path

LIVE_MARKER = "TENDEM_DRAFT_QUANT live: DFlash2DraftModel.supports_quantization=True"
WEIGHT_PREFIX = "type=DFlash2DraftModel, quant=modelopt_fp4, quant_algo="
WEIGHT_MARKER = WEIGHT_PREFIX + "NVFP4"


def expected(server_env=None):
    """The lane serves the quantized drafter when the switch reaches the server.

    The documented launches export the switch on the driver command line
    (inherited by the server) or pass it through `--server-env`.
    """
    env = {**os.environ, **(server_env or {})}
    return env.get("TENDEM_DRAFT_QUANT") == "1"


def check_lane(log, draft, flags):
    """Verify the format declared by the selected local drafter, even with no hook switch."""
    config = json.loads((draft / "config.json").read_text())
    quant = config.get("quantization_config") or {}
    algo = quant.get("quant_algo")
    if algo in ("NVFP4", "W4A16_NVFP4"):
        require(log, algo)
    elif expected(flags):
        if algo:
            raise ValueError(f"unsupported quantized drafter algorithm {algo!r} in {draft}")
        require(log)


def require(log, algo="NVFP4"):
    """Check both the hook and the completed weight load for this drafter."""
    marker = WEIGHT_PREFIX + algo
    draft_load = re.compile(r"Load weight end\..*?\btype=DFlash2DraftModel(?=,|\s|$)")
    weight = re.compile(re.escape(marker) + r"(?=,|\s|$)")
    live_seen = weight_seen = False
    with Path(log).open(errors="replace") as stream:
        for line in stream:
            live_seen |= line.rstrip().endswith(LIVE_MARKER)
            if draft_load.search(line):
                if not weight.search(line):
                    raise RuntimeError(f"quantized drafter not confirmed in {log}: expected {marker}")
                weight_seen = True
    if live_seen and weight_seen:
        return
    missing = [text for text, seen in ((LIVE_MARKER, live_seen), (marker, weight_seen)) if not seen]
    raise RuntimeError(f"quantized drafter not confirmed in {log}: missing {missing}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: python tendem_quant_check.py SERVER_LOG [QUANT_ALGO]")
    require(sys.argv[1], *(sys.argv[2:3]))
    print(f"{sys.argv[1]}: drafter quantization confirmed")
