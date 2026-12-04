#!/usr/bin/env bash
# Train one of two matched arms from the same frozen native checkpoint and data manifest.
set -euo pipefail
if [[ $# != 2 ]] || [[ ! $1 =~ ^(absent|present|ordinary|mixed25)$ ]]; then
    echo "usage: $0 absent|present|ordinary|mixed25 CORPUS_DIRECTORY" >&2
    exit 2
fi
arm=$1
data=$(cd -- "$2" && pwd)
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=${TENDEM_ROOT:-/root/tendem}
volume=${TENDEM_SHARED:-/workspace/tendem-v2/native}
package=$volume/drafts/N18K42-control-fresh-v3
study=$root/native-early-coverage
mkdir -p "$study"
exec 9>"$study/train.lock"
flock -n 9 || exit 1
if [[ $arm == ordinary || $arm == mixed25 ]]; then
    study=$study/mixed25
    mkdir -p "$study"
fi
(cd "$package" && sha256sum -c --quiet SHA256SUMS)
export TENDEM_ONE_GPU=1
py=$root/venv-sf/bin/python
steps=$(PYTHONPATH="$root/SpecForge" "$py" - "$data" "$package" "$study" "$arm" "$here/tendem-native-rtx.yaml" <<'PY'
import hashlib, json, sys
from pathlib import Path

import yaml
from specforge.config.schema import load_config
from specforge.data.loss_mask import has_consecutive_supervised_tokens
from specforge.data.prompt_builder import prepare_prompt_tasks

data, parent, study = map(Path, sys.argv[1:4])
arm_name, template = sys.argv[4:]
manifest = json.loads((data / "manifest.json").read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if digest(parent / "model.safetensors") != manifest["parent_sha256"]:
    raise ValueError("training parent differs from the traced drafter")
counts = manifest["counts"]
if set(counts) != {"code", "chat"} or counts["code"] != counts["chat"] or min(counts.values()) < 1:
    raise ValueError("expected balanced chat and code training rows")
rows = sum(counts.values())
if arm_name in ("ordinary", "mixed25"):
    reference = Path(template).resolve().parents[2] / "results/rtx_pro_6000_tendem_native/mixed25-corpus.json"
    if manifest != json.loads(reference.read_text()):
        raise ValueError("mixed experiment requires its frozen paired masks")
    arms = ("ordinary", "mixed25")
else:
    arms = ("absent", "present")
for arm in arms:
    path = data / f"{arm}.jsonl"
    if digest(path) != manifest["files"][arm]:
        raise ValueError(f"{arm}: corpus differs from capture manifest")
    sibling = parent.parent / f"N18K42-early-{arm}" / "provenance.json"
    if sibling.exists() and json.loads(sibling.read_text())["train_data"]["sha256"] != manifest["files"][arm]:
        raise ValueError(f"{arm}: published arm used different training data")
    tasks = prepare_prompt_tasks(path, None, chat_template=None, max_length=2048, is_preformatted=False,
                                train_only_last_turn=False, cache_dir=None, cache_key=None, num_proc=None,
                                min_loss_tokens=2, loss_mask_filter=has_consecutive_supervised_tokens)
    if len(tasks) != rows or any(2 not in t["payload"]["loss_mask"] for t in tasks):
        raise ValueError(f"{arm}: incomplete marked corpus after SpecForge preprocessing")
if rows % 32:
    raise ValueError("choose enough rows for whole 32-example optimizer steps")
receipt = study / "manifest.json"
if receipt.exists() and json.loads(receipt.read_text()) != manifest:
    raise ValueError("the paired arms require the same frozen capture")
cfg = yaml.safe_load(Path(template).read_text())
cfg["initialization"] = {"weights_from": {"checkpoint": str(study / "canonical")}}
cfg["data"]["train_data_path"] = str(data / f"{arm_name}.jsonl")
cfg["training"].update(num_epochs=1, learning_rate=5e-5, lr_scheduler="constant", warmup_ratio=0.05, weight_decay=0.0)
cfg["training"]["objective_options"]["anchor_marks"] = "required"
recipe = study / f"{arm_name}.yaml"
recipe.write_text(yaml.safe_dump(cfg))
load_config(str(recipe))
pending = receipt.with_suffix(".tmp")
pending.write_text(json.dumps(manifest, sort_keys=True))
pending.replace(receipt)
print(rows // 32)
PY
)
CUDA_VISIBLE_DEVICES= PYTHONPATH="$root/SpecForge" "$py" "$here/restore_native_draft.py" "$package" "$study/canonical"
export TENDEM_EXPECT_STEPS=$steps TENDEM_SHARED=$volume TENDEM_INIT=parent
export TENDEM_LOG=${TENDEM_LOG:-$root/logs} TENDEM_RUNS=${TENDEM_RUNS:-/root/tendem-runs}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ulimit -n 65536
bash "$here/train-arm.sh" "N18K42-early-$arm" "$study/$arm.yaml"
