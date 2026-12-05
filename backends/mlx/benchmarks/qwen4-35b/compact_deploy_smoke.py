"""Exercise the released buffered CLI, both fallbacks and its checkpoint checks."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from compact_mtp import HERE, digest, serving_env
from native_pair import write


def run(engine, target, bundle, public, *, prepacked=False, original_affine4=False):
    flag = "--try-prepacked-mtp" if prepacked else "--try-compact-mtp"
    native = "prepacked-mtp" if prepacked else "compact-mtp"
    if original_affine4:
        flag, native = "--try-mtp-512-affine4", "mtp-512-affine4"
    if (target / "mtp.safetensors").exists() or (
        target / "mtplx_runtime.json"
    ).exists():
        raise ValueError("use a trunk-only target directory for the deployment check")
    case = json.loads((HERE / "evolution-panel.json").read_bytes())["cases"][0][
        "request"
    ]
    request = dict(case, max_new_tokens=16)
    reports = {}

    def call(req, *args, override=None):
        env = serving_env()
        if override is not None:
            env["AX_FLASH_NEXT_MTP_VERIFIER"] = override
        return subprocess.run(
            [engine, target, *args],
            input=json.dumps(req),
            text=True,
            env=env,
            capture_output=True,
            check=False,
            timeout=180,
        )

    def success(req, *args, override=None):
        proc = call(req, *args, override=override)
        if proc.returncode:
            raise RuntimeError(proc.stderr[-1600:])
        return json.loads(proc.stdout), proc.stderr

    direct, _ = success(request)
    ids = direct["token_ids"]
    if not ids or "route" in direct:
        raise ValueError("unexpected direct CLI response")

    def check(label, req, expected, route, *paths, override=None, diagnostic=None):
        result, err = success(req, flag, *paths, override=override)
        if (
            result.get("route") != route
            or result["token_ids"] != expected
            or (diagnostic is not None and diagnostic not in err)
        ):
            raise ValueError(f"{label}: wrong route, fallback reason or emitted tokens")
        if (
            route == native
            and req["max_new_tokens"] > 2
            and result["mtp"]["proposed"] < 1
        ):
            raise ValueError("compact route failed to attempt a proposal")
        reports[label] = {"route": route, "token_ids": expected}
        if "mtp" in result:
            reports[label]["counts"] = {
                k: result["mtp"][k] for k in ("rounds", "accepted", "proposed")
            }

    check("native", request, ids, native, bundle)
    check("one_token", dict(request, max_new_tokens=1), ids[:1], native, bundle)
    if prepacked or original_affine4:
        check("two_tokens", dict(request, max_new_tokens=2), ids[:2], native, bundle)
        if reports["two_tokens"]["counts"] != {
            "rounds": 1,
            "accepted": 0,
            "proposed": 0,
        }:
            raise ValueError("the final buffered token requires one target-only round")
    check("explicit_batched", request, ids, native, bundle, override="batched")
    check(
        "explicit_canonical",
        request,
        ids,
        "direct",
        bundle,
        override="canonical",
        diagnostic="conflicts",
    )
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        missing = folder / "absent"
        check("missing_native", request, ids, "direct", missing)
        check("public_fallback", request, ids, "public", missing, public)
        check("missing_both", request, ids, "direct", missing, missing)
        for filename in ("compact-mtp.json", "mtplx_runtime.json"):
            shutil.copyfile(bundle / filename, folder / filename)
        with (
            (bundle / "mtp.safetensors").open("rb") as src,
            (folder / "mtp.safetensors").open("wb") as fake,
        ):
            size = src.read(8)
            fake.write(size + src.read(int.from_bytes(size, "little")))
            fake.truncate((bundle / "mtp.safetensors").stat().st_size)
        check(
            "wrong_weight_bytes",
            request,
            ids,
            "direct",
            folder,
            diagnostic="hash differs",
        )
        meta = json.loads((folder / "compact-mtp.json").read_bytes())
        write(folder / "compact-mtp.json", {**meta, "fit": "pruned"})
        check(
            "wrong_fit",
            request,
            ids,
            "direct",
            folder,
            diagnostic="expected the released fitted",
        )
    image = {
        "placeholder_index": 1,
        "soft_token_count": 1,
        "patches": [0.0] * (4 * 1536),
        "num_patches": 4,
        "patch_dim": 1536,
        "height": 32,
        "width": 32,
        "patch_size": 16,
        "spatial_merge_size": 2,
    }
    visual = {
        "token_ids": [248053, 248056, 248054, *case["token_ids"]],
        "max_new_tokens": 2,
        "media": {"images": [image]},
    }
    visual_direct, _ = success(visual)
    check("image", visual, visual_direct["token_ids"], "direct", bundle, public)
    invalid = call(dict(request, max_new_tokens=0), flag, bundle)
    if (
        invalid.returncode == 0
        or invalid.stdout.strip()
        or "1..128" not in invalid.stderr
    ):
        raise ValueError("invalid input must fail without emitting a response")
    return {
        "engine": digest(engine),
        "weights": digest(bundle / "mtp.safetensors"),
        "cases": reports,
        "invalid_input_rejected": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "bundle", "public", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    routes = parser.add_mutually_exclusive_group()
    routes.add_argument("--prepacked", action="store_true")
    routes.add_argument("--original-affine4", action="store_true")
    args = vars(parser.parse_args())
    output = args.pop("output")
    write(output, run(**args))
