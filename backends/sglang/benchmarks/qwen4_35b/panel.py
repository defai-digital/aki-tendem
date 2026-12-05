"""Benchmark Qwen4-35B direct, stock DFlash2 and the greedy ranked-head research overlay."""

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

BASIS = "f26c6f78c9298e53752416150c42412063186335bcb4b2b21bbe15f79f5c8760"
PARENT = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"
TARGET_INDEX = "63968d98280650ad301730b766d7b188eb6ae55100a58df08ddffc1187c9996e"
# Only the routed experts are NVFP4 (weight-only); every other layer is BF16. This
# SGLang build always serves them with the FP4 Marlin MoE runner, so
# --fp4-gemm-backend is not consulted for this target. Each launch must log it.
EXPERT_SCHEME = "Using CompressedTensorsW4A16Nvfp4MoE"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def query(base, path, payload=None, timeout=1200):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(base + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return response.read()


def generate(base, case, cap=None, *, ignore_eos=False):
    r = case["request"]
    payload = {
        "input_ids": r["token_ids"],
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": cap or r["max_new_tokens"],
        },
        "return_logprob": False,
    }
    if ignore_eos:
        payload["sampling_params"]["ignore_eos"] = True
    start = time.perf_counter_ns()
    raw = query(base, "/generate", payload)
    elapsed = time.perf_counter_ns() - start
    ans = json.loads(raw)
    meta = ans["meta_info"]
    ids = ans["output_ids"]
    if not ids or len(ids) != meta["completion_tokens"]:
        raise ValueError("inconsistent generated token count")
    counters = {
        k: v
        for k, v in meta.items()
        if k.startswith("spec_") or k in ("finish_reason", "completion_tokens")
    }
    return {
        "id": case["id"],
        "domain": case["domain"],
        "token_ids": ids,
        "ns": elapsed,
        "meta": counters,
    }


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def stop(proc, timeout=60):
    """Stop the server and every process in its session, then wait for all to exit."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            proc.poll()  # reap the session leader so the group can empty
            if not group_alive(proc.pid):
                return
            time.sleep(1)
    raise RuntimeError(f"server process group {proc.pid} survived SIGKILL")


def port_in_use(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def runtime(args):
    from importlib import metadata, util

    def command(*cmd, cwd=None):
        if not shutil.which(cmd[0]):
            return None
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
        return out.stdout.strip() if out.returncode == 0 else None

    gpu = command(
        "nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"
    )
    nvcc = command("nvcc", "--version")
    source = Path(util.find_spec("sglang").origin).parent
    return {
        "gpu": gpu.split(", ")[0] if gpu else None,
        "driver": gpu.split(", ")[1] if gpu else None,
        "torch": metadata.version("torch"),
        "nvcc": (re.search(r"V(\d+(?:\.\d+)+)", nvcc or "") or [None, None])[1],
        "sglang": metadata.version("sglang"),
        "sglang_source": str(source),
        "source_revision": command("git", "rev-parse", "HEAD", cwd=source),
        "target_manifest_sha256": digest(args.target / "axquant_cuda_manifest.json"),
        "target_expert_kernel": "FP4 Marlin MoE, weight-only NVFP4 experts; "
        "other target layers BF16; --fp4-gemm-backend not consulted",
    }


def check_fp8_readout(log_text, expected):
    marker = "TENDEM_FP8_RANKED_HEAD_ACTIVE"
    records = [
        line.partition(marker)[2].strip()
        for line in log_text.splitlines()
        if marker in line
    ]
    if expected is None:
        if records:
            raise ValueError("unexpected standalone FP8 readout activation")
        return
    rank, nominees = expected
    if set(records) != {f"rank={rank} nominees={nominees}"}:
        raise ValueError(
            "standalone FP8 readout rank and nomination width did not match"
        )


def run(
    args, label, cases, *, measurement=None, fp8_nomination=False, mtp_checkpoint=None
):
    lane = label.split("-")[0]
    if fp8_nomination and (lane != "ranked" or args.paired_shortlist):
        raise ValueError("standalone FP8 nomination requires a single ranked readout")
    base = f"http://127.0.0.1:{args.port}"
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(args.target),
        "--trust-remote-code",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--tp-size",
        "1",
        "--context-length",
        "1024",
        "--mem-fraction-static",
        "0.83",
        "--max-running-requests",
        "1",
        "--disable-radix-cache",
        "--disable-flashinfer-autotune",
        "--skip-server-warmup",
        "--disable-prefill-cuda-graph",
        "--cuda-graph-max-bs-decode",
        "1",
        "--random-seed",
        "42",
        "--kv-cache-dtype",
        "bf16",
        "--skip-tokenizer-init",
    ]
    if lane == "mtp":
        steps = args.mtp_steps
        if steps not in (1, 2, 4):
            raise ValueError("native MTP expects a chain of 1, 2 or 4 proposals")
        cmd.extend(
            [
                "--speculative-algorithm",
                "NEXTN",
                "--speculative-num-steps",
                str(steps),
                "--speculative-eagle-topk",
                "1",
                "--speculative-num-draft-tokens",
                str(steps + 1),
                "--speculative-draft-model-quantization",
                "unquant",
            ]
        )
        if mtp_checkpoint is not None:
            cmd.extend(["--speculative-draft-model-path", str(mtp_checkpoint)])
    elif lane != "direct":
        cmd.extend(
            [
                "--speculative-algorithm",
                "DFLASH",
                "--speculative-draft-model-path",
                str(args.parent),
                "--speculative-dflash-block-size",
                "8",
                "--speculative-use-block-verification",
                "--speculative-draft-kv-cache-dtype",
                "bf16",
            ]
        )
    env = dict(
        os.environ,
        SGLANG_PLUGINS="benchmark-no-plugins",
        PYTHONSAFEPATH="1",  # python -m must use the selected graph module before the working directory.
        TOKENIZERS_PARALLELISM="false",
    )
    for name in (
        "AX_TENDEM_CUDA_BASIS",
        "AX_TENDEM_CUDA_NOMINATION",
        "AX_TENDEM_CUDA_FP8_NOMINEES",
        "AX_TENDEM_CUDA_FP8_RANK",
        "AX_TENDEM_GRAPH_CONTROL",
        "AX_TENDEM_COMPACT_PATH",
    ):
        env.pop(name, None)
    # An empty entry would put the working directory on the server's import path.
    inherited = env.get("PYTHONPATH", "").split(os.pathsep)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parent), *filter(None, inherited)]
    )
    expected_fp8 = None
    if lane == "ranked":
        env["AX_TENDEM_CUDA_BASIS"] = str(args.basis.resolve())
        if fp8_nomination:
            env["AX_TENDEM_CUDA_NOMINATION"] = "fp8"
            rank = getattr(args, "fp8_rank", 512)
            nominees = getattr(args, "fp8_nominees", 1024)
            expected_fp8 = (rank, nominees)
            env["AX_TENDEM_CUDA_FP8_RANK"] = str(rank)
            env["AX_TENDEM_CUDA_FP8_NOMINEES"] = str(nominees)
    if args.paired_shortlist and lane == "ranked":
        control = args.output / "graph-control.byte"
        control.write_bytes(bytes([0, 255]))
        env.update(
            AX_TENDEM_GRAPH_CONTROL=str(control.resolve()),
            AX_TENDEM_COMPACT_PATH=str(args.paired_shortlist.resolve()),
        )
        env["PYTHONPATH"] = os.pathsep.join(
            [str(Path(__file__).resolve().parent / "paired"), env["PYTHONPATH"]]
        )
    path = args.output / f"{label}.log"
    if port_in_use(args.port):
        raise RuntimeError(f"port {args.port} is already in use; stop that server")
    with path.open("w") as log:
        proc = subprocess.Popen(
            cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + 2400
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"{label} exited; inspect {path}")
                try:
                    query(base, "/health", timeout=2)
                except OSError:
                    time.sleep(2)
                    continue
                if proc.poll() is not None:
                    raise RuntimeError(f"{label} exited; inspect {path}")
                break
            else:
                raise TimeoutError(label)
            if measurement is not None:
                results = measurement(
                    base,
                    cases,
                    control if args.paired_shortlist and lane == "ranked" else None,
                    path,
                )
            elif args.paired_shortlist:
                from paired.measure import direct_repeats, measure_graphs

                if lane == "direct":
                    results = direct_repeats(base, cases, generate)
                else:
                    results = measure_graphs(
                        base,
                        cases,
                        generate,
                        control,
                        path,
                        null_output=None
                        if args.fixed_length_control
                        else args.output / "stock-null.json",
                    )
            else:
                for i in (0, 2, 1):
                    generate(base, cases[i], 24)
                # Compile kernels for every request shape before collecting latency.
                for case in cases:
                    generate(base, case)
                results = [generate(base, case) for case in cases]
            text = path.read_text()
            if EXPERT_SCHEME not in text:
                raise RuntimeError(f"{label} did not log the FP4 Marlin expert scheme")
            if lane == "ranked" and "TENDEM_RANKED_HEAD_ACTIVE" not in text:
                raise RuntimeError("ranked readout was never attached")
            check_fp8_readout(text, expected_fp8)
            if expected_fp8:
                for row in results:
                    row["fp8_rank"], row["fp8_nominees"] = expected_fp8
            (args.output / f"{label}.json").write_text(json.dumps(results) + "\n")
        finally:
            stop(proc)


def validate_artifacts(args, *, published_target=False):
    for path, expected in (
        (args.basis, BASIS),
        (
            args.parent / "config.json",
            "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
        ),
        (args.parent / "model.safetensors", PARENT),
    ):
        if digest(path) != expected:
            raise ValueError(f"unexpected artifact {path}")
    return validate_target(args.target, published_target=published_target)


def validate_target(target, *, published_target=False):
    manifests = {"d04f2c4b385a945d3455576a9145f07f0400c33f74d8e42bf7ca6fb538206835"}
    if published_target:
        # These public revisions differ only in the manifest's README entry.
        manifests.update(
            {
                "ce9df4fede373ecaa2b63fa0075d807af84bde9bc5703c97f500eeeb4951693a",
                "6f80c70e6c32f0714acfc843d36dbdc29589293a0b50efd046873d63f4f71b34",
            }
        )
    if digest(target / "axquant_cuda_manifest.json") not in manifests:
        raise ValueError("unexpected CUDA target manifest")
    if digest(target / "model.safetensors.index.json") != TARGET_INDEX:
        raise ValueError("unexpected CUDA target weight index")
    manifest = json.loads((target / "axquant_cuda_manifest.json").read_text())
    if published_target:
        configs = [f["sha256"] for f in manifest["files"] if f["path"] == "config.json"]
        if configs != [digest(target / "config.json")]:
            raise ValueError("unexpected CUDA target config")
    shards = 0
    for entry in manifest["files"]:
        if entry["path"].endswith(".safetensors"):
            if digest(target / entry["path"]) != entry["sha256"]:
                raise ValueError(f"target shard differs from manifest: {entry['path']}")
            shards += 1
    return shards


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "parent", "basis", "plan", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--port", type=int, default=31465)
    p.add_argument(
        "--paired-shortlist",
        type=Path,
        help="run the paired graph study with the pinned learned shortlist",
    )
    p.add_argument(
        "--fixed-length-control",
        action="store_true",
        help="balance both stock graphs and both Tendem heads at exactly 64 output tokens",
    )
    args = p.parse_args()
    if args.fixed_length_control and not args.paired_shortlist:
        p.error("--fixed-length-control requires --paired-shortlist")
    shards = validate_artifacts(args)
    plan = json.loads(args.plan.read_text())
    if (
        digest(args.target / "tokenizer-compat/tokenizer.json")
        != plan["tokenizer_sha256"]
    ):
        raise ValueError("tokenizer differs from frozen requests")
    if len(plan["cases"]) < 3 or any(
        not r["request"]["token_ids"]
        or len(r["request"]["token_ids"]) + r["request"]["max_new_tokens"] > 1024
        for r in plan["cases"]
    ):
        raise ValueError("panel must fit the fixed 1024-token context")
    args.output.mkdir(exist_ok=False)
    (args.output / "runtime.json").write_text(
        json.dumps({**runtime(args), "target_weight_shards_checked": shards}, indent=2)
        + "\n"
    )
    labels = (
        ("direct-paired", "ranked-paired")
        if args.paired_shortlist
        else ("direct-1", "stock-1", "ranked-1", "ranked-2", "stock-2")
    )
    if args.fixed_length_control:
        labels = ("ranked-fixed",)
    for label in labels:
        run(args, label, plan["cases"])
