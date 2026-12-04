"""Benchmark Qwen4-35B direct, stock DFlash2 and the greedy ranked-head research overlay."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

BASIS = "f26c6f78c9298e53752416150c42412063186335bcb4b2b21bbe15f79f5c8760"
PARENT = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"
TARGET_INDEX = "63968d98280650ad301730b766d7b188eb6ae55100a58df08ddffc1187c9996e"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def query(base, path, payload=None, timeout=1200):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(base + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return response.read()


def generate(base, case, cap=None):
    r = case["request"]
    payload = {
        "input_ids": r["token_ids"],
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": cap or r["max_new_tokens"],
        },
        "return_logprob": False,
    }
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


def run(args, label, cases):
    lane = label.split("-")[0]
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
    if lane != "direct":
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
        TOKENIZERS_PARALLELISM="false",
    )
    env.pop("AX_TENDEM_CUDA_BASIS", None)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parent), env.get("PYTHONPATH", "")]
    )
    if lane == "ranked":
        env["AX_TENDEM_CUDA_BASIS"] = str(args.basis.resolve())
    path = args.output / f"{label}.log"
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
                    break
                except OSError:
                    time.sleep(2)
            else:
                raise TimeoutError(label)
            for i in (0, 2, 1):
                generate(base, cases[i], 24)
            # Compile kernels for every request shape before collecting latency.
            for case in cases:
                generate(base, case)
            results = [generate(base, case) for case in cases]
            if lane == "ranked" and "TENDEM_RANKED_HEAD_ACTIVE" not in path.read_text():
                raise RuntimeError("ranked readout was never attached")
            (args.output / f"{label}.json").write_text(json.dumps(results) + "\n")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "parent", "basis", "plan", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--port", type=int, default=31465)
    args = p.parse_args()
    for path, expected in (
        (args.basis, BASIS),
        (
            args.parent / "config.json",
            "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
        ),
        (
            args.target / "axquant_cuda_manifest.json",
            "d04f2c4b385a945d3455576a9145f07f0400c33f74d8e42bf7ca6fb538206835",
        ),
        (args.parent / "model.safetensors", PARENT),
        (args.target / "model.safetensors.index.json", TARGET_INDEX),
    ):
        if digest(path) != expected:
            raise ValueError(f"unexpected artifact {path}")
    manifest = json.loads((args.target / "axquant_cuda_manifest.json").read_text())
    for entry in manifest["files"]:
        if (
            entry["path"].endswith(".safetensors")
            and digest(args.target / entry["path"]) != entry["sha256"]
        ):
            raise ValueError(f"target shard differs from manifest: {entry['path']}")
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
    for label in ("direct-1", "stock-1", "ranked-1", "ranked-2", "stock-2"):
        run(args, label, plan["cases"])
