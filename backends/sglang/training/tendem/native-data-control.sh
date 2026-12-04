#!/usr/bin/env bash
# N18K42 continuation on matched examples. prepare only converts weights and validates config.
# One seed, 2048 rows, batch 32, one pass in each arm. Both arms start from the same native parent.
set -euo pipefail
arm=${1:-}
case "$arm" in prepare|seen|fresh|evaluate) ;; *) echo "usage: $0 prepare|seen|fresh|evaluate" >&2; exit 2 ;; esac
root=${TENDEM_ROOT:-/root/tendem}
volume=${TENDEM_SHARED:-/workspace/tendem-v2/native}
pairs=$volume/data-pairs-18k-v3
parent=$volume/drafts/N18K42
study=$root/native-data-control
mkdir -p "$study"
exec 9>"$study/control.lock"
flock -n 9 || exit 1
export TENDEM_ONE_GPU=1
py=$root/venv-sf/bin/python
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$root/SpecForge"
if [[ $arm == prepare ]]; then
    rm -f -- "$study/control.sha256"
    (cd "$parent" && sha256sum -c --quiet SHA256SUMS)
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH="$root/SpecForge" "$py" \
            "$script_dir/restore_native_draft.py" "$parent" "$study/canonical"
    "$py" - "$volume" "$study" "$pairs" <<'PY'
import hashlib, json, sys
from pathlib import Path
import yaml
from specforge.config.schema import load_config
from specforge.data.loss_mask import has_consecutive_supervised_tokens
from specforge.data.prompt_builder import prepare_prompt_tasks
from transformers import AutoTokenizer

volume, study, pairs = map(Path, sys.argv[1:])
parent = volume / "drafts/N18K42"
info = json.loads((parent / "provenance.json").read_text())
manifest = json.loads((pairs / "manifest.json").read_text())
# Bind this named experiment to its reviewed corpus, including the quotas and replacement IDs.
if hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() != "cbea2e40af1999223d2f220b627479a3a3c46a52b828573e8fb7dcb1116f4f99":
    raise ValueError("unexpected manifest for the frozen v3 data comparison")
if info["initialization"] != "random" or info["train_data"]["sha256"] != manifest["parent_data_sha256"]:
    raise ValueError("parent provenance does not match the paired corpus")
config = yaml.safe_load((volume / "drafts/N60K42/train-config.yaml").read_text())
config["initialization"] = {"weights_from": {"checkpoint": str(study / "canonical")}}
config["training"].update(num_epochs=1, learning_rate=5e-5, warmup_ratio=0.05, lr_scheduler="constant",
                          accumulation_steps=32, weight_decay=0.0, seed=42, prompt_seed=42)
tokenizer = AutoTokenizer.from_pretrained(config["model"]["target_model_path"], local_files_only=True,
                                          trust_remote_code=config["model"]["trust_remote_code"])
for arm in ("seen", "fresh"):
    rows = pairs / f"{arm}.jsonl"
    with rows.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != manifest["files"][arm]:
            raise ValueError(f"{arm}: corpus digest differs from the manifest")
    with rows.open("rb") as f:
        if sum(1 for line in f if line.strip()) != 2048:
            raise ValueError(f"{arm}: expected 2048 input rows")
    tasks = prepare_prompt_tasks(rows, tokenizer, chat_template=config["data"]["chat_template"],
                                 max_length=config["data"]["max_length"], is_preformatted=False,
                                 train_only_last_turn=False, cache_dir=None, cache_key=None,
                                 num_proc=config["data"]["build_dataset_num_proc"], min_loss_tokens=2,
                                 loss_mask_filter=has_consecutive_supervised_tokens)
    if len(tasks) != 2048:
        raise ValueError(f"{arm}: {len(tasks)} usable rows after SpecForge preprocessing, expected 2048")
    config["data"]["train_data_path"] = str(rows)
    path = study / f"{arm}.yaml"
    path.write_text(yaml.safe_dump(config))
    load_config(str(path))
print("Both continuation recipes validated against the same native parent.")
PY
    (cd "$study" && sha256sum canonical/{config.json,model.safetensors} fresh.yaml seen.yaml \
         "$pairs"/{manifest.json,fresh.jsonl,seen.jsonl} > control.sha256.tmp && mv control.sha256.tmp control.sha256)
    exit 0
fi
if [[ $arm == evaluate ]]; then
    bench=${TENDEM_BENCH:-$root/src/benchmarks/sglang}
    panel=$volume/followup/diagnostic-ids.json
    work=$(mktemp -d "$volume/data-pair-eval.XXXXXX")
    export PATH="$root/venv/bin:$PATH"
    for lane in before seen fresh after; do
        name=N18K42
        if [[ $lane == seen || $lane == fresh ]]; then name=N18K42-control-$lane-v3; fi
        draft=$study/serve-$name
        mkdir -p "$draft"
        (cd "$volume/drafts/$name" && sha256sum -c --quiet SHA256SUMS)
        ln -sf "$volume/drafts/$name/model.safetensors" "$draft/model.safetensors"
        ln -sf /dev/shm/axm/27b-dflash2/config.json "$draft/config.json"
        python "$bench/tendem_block_study.py" speed --source "$root/src" --models /dev/shm/axm \
            --ids "$panel" --out "$work" --lanes 16x32 --tag "$lane-" --draft "$draft" --port 30640 \
            --server-args "--disable-radix-cache --attention-backend flashinfer --fp4-gemm-backend flashinfer_cutedsl"
    done
    scope="RTX PRO 6000, single N18K42 parent, equal updates, matched chat/math rows, independent 24-prompt screen"
    python "$bench/tendem_paired.py" --base "$work"/lane-{before,after}-16x32 --lanes "$work"/lane-{seen,fresh}-16x32 \
        --scope "$scope" --out "$work/against-parent.json"
    python "$bench/tendem_paired.py" --base "$work/lane-seen-16x32" --lanes "$work/lane-fresh-16x32" \
        --scope "$scope" --out "$work/fresh-vs-seen.json"
    exit 0
fi
[[ -s $study/$arm.yaml && -s $study/canonical/model.safetensors ]]
(cd "$study" && sha256sum -c --quiet control.sha256)
name=N18K42-control-$arm-v3
ulimit -n 65536
TENDEM_EXPECT_STEPS=64 TENDEM_INIT=parent TENDEM_SHARED="$volume" TENDEM_LOG="$root/logs" TENDEM_RUNS=/root/tendem-runs \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    bash "$script_dir/train-arm.sh" "$name" "$study/$arm.yaml"
