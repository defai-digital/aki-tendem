"""Exercise the two study loaders with mismatched metadata and tensor widths."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from compact_handoff import RELEASED
from compact_mtp import digest, serving_env
from compact_width import CANDIDATE
from native_pair import write


def run(engine, target, bundle, candidate, output):
    env = dict(serving_env(), AX_FLASH_NEXT_MTP_VERIFIER="batched")
    rejected = {}

    def reject(label, arm, root, message):
        result = subprocess.run(
            [engine, target, arm, root],
            input="[]",
            text=True,
            capture_output=True,
            env=env,
            check=False,
        )
        if result.returncode == 0 or message not in result.stderr:
            raise ValueError(
                f"{label} failed to reject the selected mismatch: {result.stderr[-500:]}"
            )
        rejected[label] = result.stderr.strip().splitlines()[-1]

    reject("384_as_released", RELEASED, candidate, "channel count")
    reject("released_as_384", CANDIDATE, bundle, "channel count")
    meta = json.loads((bundle / "compact-mtp.json").read_bytes())
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        receipt = root / "compact-mtp.json"
        write(
            receipt,
            dict(meta, ranked_channels=512, sha256=digest(target / "mtp.safetensors")),
        )
        reject("512_as_released", RELEASED, root, "channel count")
        write(receipt, dict(meta, sha256=digest(candidate / "mtp.safetensors")))
        reject("384_claims_released_width", RELEASED, root, "released fitted")
        write(receipt, dict(meta, ranked_channels=384))
        for name in ("mtp.safetensors", "mtplx_runtime.json"):
            try:
                os.link(bundle / name, root / name)
            except OSError:
                shutil.copyfile(bundle / name, root / name)
        reject("256_bytes_claim_384", CANDIDATE, root, "shape")
    write(output, {"engine": digest(engine), "rejections": rejected})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "target", "bundle", "candidate", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
