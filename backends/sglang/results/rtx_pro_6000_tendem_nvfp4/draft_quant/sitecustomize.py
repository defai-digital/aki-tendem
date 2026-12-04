"""Measurement switches for a quantized DFlash2 drafter on stock SGLang. Not a serving feature.

Put this directory on PYTHONPATH of the server. Nothing happens unless a variable is set:

  TENDEM_DRAFT_QUANT=1     DFlash2DraftModel accepts a checkpoint's quantization config (upstream leaves
                           `supports_quantization` off for it), so NVFP4 MLP matrices load as NVFP4.
  TENDEM_DRAFT_CALIB=PATH  records the largest magnitude at each drafter MLP's input and at its down_proj
                           input into PATH.<pid>.json while the file PATH.dump exists (create it once the
                           server is past its CUDA graph captures: reading the buffer during a capture
                           breaks it). The maxima are kept in a GPU buffer and updated by tensor ops, so
                           they also advance while a CUDA graph replays.

Both patch `sglang.srt.models.dflash` when it is first imported and print a marker to stderr.
"""
import os
import sys

_QUANT = os.environ.get("TENDEM_DRAFT_QUANT") == "1"
_CALIB = os.environ.get("TENDEM_DRAFT_CALIB")
_TARGET = "sglang.srt.models.dflash"


def _patch(module):
    import torch

    if _QUANT:
        module.DFlash2DraftModel.supports_quantization = True
        if os.environ.get("TENDEM_DRAFT_CHECK_QWEN35") == "1":
            original_init = module.DFlash2DraftModel.__init__

            def checked_init(model, *args, **kwargs):
                original_init(model, *args, **kwargs)
                methods = {
                    type(projection.quant_method).__name__
                    for layer in model.layers
                    for projection in (layer.mlp.gate_up_proj, layer.mlp.down_proj)
                }
                if len(model.layers) != 5 or methods != {"ModelOptNvFp4A16LinearMethod"}:
                    raise ValueError(f"unexpected Qwen4-35B drafter MLP methods {methods}")
                print("TENDEM_QUANT_MLP 5 ModelOptNvFp4A16LinearMethod", file=sys.stderr, flush=True)

            module.DFlash2DraftModel.__init__ = checked_init
        print("TENDEM_DRAFT_QUANT live: DFlash2DraftModel.supports_quantization=True", file=sys.stderr, flush=True)
    if _CALIB:
        import json
        import threading
        import time

        mlps = []
        init = module.DFlashMLP.__init__

        def __init__(self, *args, **kwargs):
            init(self, *args, **kwargs)
            self.register_buffer("_tendem_range", torch.zeros(2, dtype=torch.float32), persistent=False)
            mlps.append(self)

        def forward(self, x):
            gate_up, _ = self.gate_up_proj(x)
            hidden = self.act_fn(gate_up)
            seen = torch.stack((x.detach().abs().amax().float(), hidden.detach().abs().amax().float()))
            self._tendem_range.copy_(torch.maximum(self._tendem_range, seen))
            out, _ = self.down_proj(hidden)
            return out

        def dump():
            path = f"{_CALIB}.{os.getpid()}.json"
            while True:
                time.sleep(5)
                if not os.path.exists(_CALIB + ".dump"):    # reading a GPU buffer while a CUDA graph is captured breaks the capture
                    continue
                try:
                    rows = [m._tendem_range.tolist() for m in mlps]
                    if rows and any(r[0] > 0 for r in rows):
                        with open(path + ".tmp", "w") as handle:
                            json.dump({"layers": [{"mlp_input": r[0], "down_input": r[1]} for r in rows]}, handle)
                        os.replace(path + ".tmp", path)
                except Exception as error:  # the server must not die of a measurement
                    print("TENDEM_DRAFT_CALIB dump failed:", error, file=sys.stderr, flush=True)

        module.DFlashMLP.__init__ = __init__
        module.DFlashMLP.forward = forward
        threading.Thread(target=dump, daemon=True).start()
        print("TENDEM_DRAFT_CALIB live:", _CALIB, file=sys.stderr, flush=True)


if _QUANT or _CALIB:
    import importlib.abc
    import importlib.util

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                _patch(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
