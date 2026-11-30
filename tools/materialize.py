"""Prepare a native backend from its pinned upstream revision and AX Tendem sources."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = json.loads((ROOT / "backends/sources.json").read_text())


def prepare(backend, output, upstream=None):
    config = SOURCES[backend]
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        work = Path(staging) / "workspace"
        subprocess.run(["git", "init", "-q", work], check=True)
        subprocess.run(["git", "-C", work, "fetch", "-q", "--depth=1",
                        str(upstream.resolve() if upstream else config["url"]), config["base"]], check=True)
        subprocess.run(["git", "-C", work, "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
        actual = subprocess.check_output(["git", "-C", work, "rev-parse", "HEAD"], text=True).strip()
        if actual != config["base"]:
            raise RuntimeError(f"Unexpected upstream revision {actual}")
        overlay = ROOT / "backends" / backend
        for source in sorted(overlay.rglob("*")):
            if source.is_file() and "__pycache__" not in source.parts:
                dest = work / source.relative_to(overlay)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, dest)
        work.rename(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=SOURCES)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--upstream", type=Path, help="Use a local copy of the upstream Git repository")
    args = parser.parse_args()
    print(prepare(args.backend, args.output or ROOT / ".build" / args.backend, args.upstream))
