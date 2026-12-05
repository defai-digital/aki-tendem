"""Fail a study lane when the server is not actually serving the NVFP4 drafter.

Stock SGLang 0.5.23 loads the quantized DFlash2 drafter only through
`draft_quant/sitecustomize.py` (`TENDEM_DRAFT_QUANT=1` reaching the server
process). The hook prints one marker per server process and the weight load
reports the quantization; the model card's launch check requires both lines.
The Qwen4-35B harness asserts its marker; the 27B studies asserted nothing,
so a lost environment variable or a renamed upstream module would only be
caught by a human reading the log. Call `require` once the server is up.
"""
import os
from pathlib import Path

LIVE_MARKER = "TENDEM_DRAFT_QUANT live: DFlash2DraftModel.supports_quantization=True"
WEIGHT_MARKER = "type=DFlash2DraftModel, quant=modelopt_fp4, quant_algo=NVFP4"
MARKERS = (LIVE_MARKER, WEIGHT_MARKER)


def expected(server_env=None):
    """The lane serves the quantized drafter when the switch reaches the server.

    The documented launches export the switch on the driver command line
    (inherited by the server) or pass it through `--server-env`; either counts.
    """
    env = {**os.environ, **(server_env or {})}
    return env.get("TENDEM_DRAFT_QUANT") == "1"


def require(log):
    """Raise unless the server log proves the drafter runs in NVFP4."""
    missing = [m for m in MARKERS if m not in Path(log).read_text(errors="replace")]
    if missing:
        raise RuntimeError(f"quantized drafter not confirmed in {log}: missing {missing}")
