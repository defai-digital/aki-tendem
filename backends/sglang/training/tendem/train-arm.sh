#!/usr/bin/env bash
# Training pod: one training arm, then a verified package in the SGLang serving layout on the shared volume.
#   train-arm.sh RUN CONFIG [overrides...]
#
# An arm continues a parent checkpoint (`initialization.weights_from` in the config). TENDEM_INIT=random
# trains from random initialization instead and then refuses a config that names a parent, so that neither
# kind of arm can be started as the other by an omission; provenance.json records which one it was.
#
# The exit status is non-zero when training, export, packaging or verification fails. The checkpoint
# ($TENDEM_RUNS/RUN) is removed after a verified package is moved into place, so a failed export
# can be repeated separately. The package is assembled and verified in a staging directory
# and renamed into $TENDEM_SHARED/drafts/RUN in one step; SHA256SUMS lists its files by relative path,
# so `sha256sum -c SHA256SUMS` inside the directory verifies it on any machine.
set -uo pipefail
if (( $# < 2 )); then
  printf 'Usage: %s RUN CONFIG [overrides...]\n' "$0" >&2
  exit 2
fi
RUN=$1; CFG=$2; shift 2
INIT=${TENDEM_INIT:-parent}
if [[ $INIT != parent && $INIT != random ]]; then
  printf 'TENDEM_INIT is "parent" (default) or "random".\n' >&2
  exit 2
fi
if [[ ! $RUN =~ ^[[:alnum:]][[:alnum:]._-]*$ || ! -f $CFG ]]; then
  printf 'Expected a run name and an existing config file.\n' >&2
  exit 2
fi
for arg in "$@"; do
  case ${arg%%=*} in
    run_id|output_dir|deployment.disaggregated.control_dir|deployment.disaggregated.consumer_state_dir|data.cache_dir)
      echo "train-arm: the runner sets ${arg%%=*}" >&2; exit 2 ;;
  esac
done
[[ $CFG == /* ]] || CFG=$PWD/$CFG
W=${TENDEM_SHARED:-/workspace/tendem-v2}; L=${TENDEM_ROOT:-/root/tendem}; LOG=${TENDEM_LOG:-$W/logs}
R=${TENDEM_RUNS:-/dev/shm/tendem-runs}/$RUN
OUT=$W/drafts/$RUN
STAGE=
export PATH="$L/venv-sf/bin:/usr/local/cuda/bin:$PATH" HF_HUB_OFFLINE=1
mkdir -p "$(dirname "$R")" "$W/drafts" "$LOG" || exit
step() { printf '%s %s\n' "$(date -u +%FT%TZ) $RUN" "$*" >> "$LOG/train-progress.log"; }
fail() { step "FAILED: $1 (checkpoint directory $R)"; echo "train-arm: $1" >&2; exit "${2:-1}"; }
trap 'if [[ -n $STAGE ]]; then rm -rf -- "$STAGE"; fi' EXIT
digest() { sha256sum "$1" | cut -d' ' -f1; }
[[ ! -e $OUT && ! -L $OUT ]] || fail "A published package already exists at $OUT. Choose a new run name."
cd "$L/SpecForge" || fail "no SpecForge checkout in $L/SpecForge"
inputs=$(python3 - "$INIT" "$CFG" "$@" <<'PY'
import sys
from specforge.config.schema import load_config

init = sys.argv[1]
config = load_config(sys.argv[2], sys.argv[3:])
initialization = getattr(config, "initialization", None)
parent = getattr(initialization, "weights_from", None) if initialization else None
if not isinstance(config.draft, str):
    raise ValueError("Tendem training requires a draft config file")
if init == "parent" and not parent:
    raise ValueError("Tendem training requires a warm-start checkpoint (TENDEM_INIT=random trains without one)")
if init == "random" and parent:
    raise ValueError("TENDEM_INIT=random refuses a config with initialization.weights_from")
print(config.data.train_data_path)
print(parent.checkpoint if parent else "")
print(config.draft)
PY
) || fail "cannot resolve training config for TENDEM_INIT=$INIT"
{
  IFS= read -r DATA
  IFS= read -r PARENT
  IFS= read -r DRAFT
} <<< "$inputs"
[[ -f $DATA ]] || fail "no training data $DATA"
[[ $INIT == random || -f $PARENT/model.safetensors ]] || fail "no parent weights in $PARENT"
[[ -f $DRAFT ]] || fail "no draft config $DRAFT"
DATA_SHA=$(digest "$DATA") && DATA_ROWS=$(awk 'NF { rows++ } END { print rows+0 }' "$DATA") || fail "cannot read training inputs"
if [[ $INIT == random ]]; then PARENT_SHA=; PARENT_NOTE="random initialization"; else
  PARENT_SHA=$(digest "$PARENT/model.safetensors") || fail "cannot read training inputs"
  PARENT_NOTE="parent ${PARENT_SHA:0:16}"
fi
CONFIG_SHA=$(digest "$CFG") && DRAFT_SHA=$(digest "$DRAFT") || fail "cannot read recipe"
STARTED=$(date -u +%FT%TZ)

mkdir -- "$R" || fail "cannot reserve $R. Export the retained checkpoint or choose a new run name."
rm -rf -- "$L/cache/$RUN" || fail "cannot clear the run cache"
step "start $* (data $DATA_ROWS rows ${DATA_SHA:0:16}, $PARENT_NOTE)" || fail "cannot write the run log"
specforge train -c "$CFG" run_id="$RUN" output_dir="$R" \
  deployment.disaggregated.control_dir="$R/control" deployment.disaggregated.consumer_state_dir="$R/consumer-state" \
  data.cache_dir="$L/cache/$RUN" training.max_checkpoints=1 "$@" > "$LOG/$RUN.log" 2>&1
code=$?; step "train exit=$code"
[[ $code == 0 ]] || fail "training exited with $code" $code
if [[ -n ${TENDEM_EXPECT_STEPS:-} ]]; then
  latest=$(readlink -f "$R/$RUN-latest") || fail "cannot resolve the final checkpoint"
  [[ -d $latest && $latest == "$(cd "$R" && pwd -P)/$RUN-step$TENDEM_EXPECT_STEPS" ]] || fail "expected $TENDEM_EXPECT_STEPS optimizer steps, found ${latest##*/}"
  step "verified $TENDEM_EXPECT_STEPS optimizer steps"
fi
[[ $(digest "$DATA") == "$DATA_SHA" ]] || fail "the training data changed during the run"

if [[ $INIT == parent && $(digest "$PARENT/model.safetensors") != "$PARENT_SHA" ]]; then
  fail "parent weights changed during training"
fi

STAGE=$(mktemp -d "$W/drafts/.staging-$RUN.XXXXXX") || fail "cannot create staging directory"
BUNDLE=$STAGE/bundle
CUDA_VISIBLE_DEVICES= specforge export --converter sglang --checkpoint "$R/$RUN-latest" --output-dir "$BUNDLE" >> "$LOG/$RUN.log" 2>&1
code=$?; step "export exit=$code"
[[ $code == 0 ]] || fail "export exited with $code" $code
[[ -s $BUNDLE/model.safetensors && -s $BUNDLE/config.json ]] || fail "the export wrote no model.safetensors or config.json"

cp -- "$CFG" "$BUNDLE/train-config.yaml" && cp -- "$DRAFT" "$BUNDLE/draft-config.yaml" \
  || fail "copying the package failed"
[[ $(digest "$BUNDLE/train-config.yaml") == "$CONFIG_SHA" && $(digest "$BUNDLE/draft-config.yaml") == "$DRAFT_SHA" ]] \
  || fail "recipe changed during training"
printf '%s\n' "$*" > "$BUNDLE/train-overrides.txt" || fail "writing the training overrides failed"
awk 'match($0, /step [0-9]*: [{].*[}]/) { print substr($0, RSTART, RLENGTH) }' \
  "$LOG/$RUN.log" > "$BUNDLE/train-metrics.txt" || fail "writing the training metrics failed"
python3 - "$RUN" "$STARTED" "$DATA" "$DATA_ROWS" "$DATA_SHA" "$PARENT" "$PARENT_SHA" > "$BUNDLE/provenance.json" <<'PY' || fail "writing provenance failed"
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone

run, started, data, rows, data_sha, parent, parent_sha = sys.argv[1:]


def collect(*command):
    try:
        return subprocess.check_output(command, stderr=subprocess.DEVNULL)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


commit = collect("git", "rev-parse", "HEAD")
status = collect("git", "status", "--porcelain")
patch = collect("git", "diff", "HEAD")
gpus = collect("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
print(json.dumps({
    "run": run,
    "started": started,
    "finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "train_data": {"path": data, "rows": int(rows), "sha256": data_sha},
    "initialization": "parent" if parent else "random",
    "parent": {"path": parent, "model_sha256": parent_sha} if parent else None,
    "specforge_commit": commit.decode().strip() if commit else None,
    "specforge_dirty_files": len(status.splitlines()) if status is not None else None,
    "specforge_patch_sha256": hashlib.sha256(patch).hexdigest() if patch is not None else None,
    "gpus": gpus.decode().splitlines() if gpus else [],
}, indent=2))
PY
( cd "$BUNDLE" && find . -type f ! -name SHA256SUMS -print0 | xargs -0 sha256sum -- > SHA256SUMS ) \
  || fail "writing SHA256SUMS failed"
( cd "$BUNDLE" && sha256sum -c --quiet SHA256SUMS ) >> "$LOG/$RUN.log" 2>&1 || fail "the staged package does not verify"
# A directory rename cannot replace another attempt's non-empty result.
python3 - "$BUNDLE" "$OUT" <<'PY' || fail "moving the package to $OUT failed"
import os
import sys

os.rename(sys.argv[1], sys.argv[2])
PY
step "published $OUT" || fail "cannot record publication at $OUT"
rm -rf "$R"
