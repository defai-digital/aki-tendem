#!/usr/bin/env bash
# Run on the N60K42 pod after queue3. The JSON outputs carry full precision.
# gate reads existing release lanes. diagnose serves the independently frozen panel.
# repair trains a single batch-32 arm and brackets it with the public drafter.
set -euo pipefail
mode=${1:-}
W=/workspace/tendem-v2/native
L=/root/tendem
M=/dev/shm/axm
release=/root/native-eval
dest=$W/followup
tools=${TENDEM_BENCH:-$L/src/benchmarks/sglang}
export PATH="$L/venv/bin:$PATH"
mkdir -p "$dest"
exec 9>/root/tendem-native-followup.lock
flock -n 9 || { echo "Native follow-up is already running" >&2; exit 1; }
[[ ! -e $release/paired-N60K42.json ]] && { echo "N60K42 benchmark pending" >&2; exit 1; }
ids=$release/ids.json
python="$L/venv/bin/python"
run_gate() {
  local dir=$1 name=$2 before=$3 after=$4 panel=$5 kind=$6
  "$python" "$tools/tendem_native_gate.py" "$kind" --ids "$panel" \
    --base "$dir/lane-$before-16x32" "$dir/lane-$after-16x32" --native "$dir/lane-$name-16x32"
}
run_gate "$release/results" N60K42 public-i public-j "$ids" gate > "$dest/gate.tmp"
mv "$dest/gate.tmp" "$dest/gate.json"
[[ $mode != gate ]] || exit 0
panel=$dest/diagnostic-ids.json
# Stage the serving layout on local storage. Exported models stay on the persistent volume.
staged=$(mktemp -d /root/tendem-stage.XXXXXX)
trap 'rm -rf -- "$staged"' EXIT
flags="--disable-radix-cache --attention-backend flashinfer --fp4-gemm-backend flashinfer_cutedsl"
serve_lane() {
  local name=$1 prompt_file=$2 draft=$3 kind=${4:-speed}
  "$python" "$tools/tendem_block_study.py" "$kind" --source "$L/src" --models "$M" \
    --out "$work" --ids "$prompt_file" --lanes 16x32 --tag "$name-" --draft "$draft" \
    --port 30640 --passes 1 --server-args "$flags"
}
stage() {
  local name=$1 package=$W/drafts/$1
  (cd "$package" && sha256sum -c --quiet SHA256SUMS)
  mkdir -p "$staged/$name" "$work/provenance/$name"
  cp "$package/provenance.json" "$package/SHA256SUMS" "$work/provenance/$name/"
  ln -sf "$package/model.safetensors" "$staged/$name/model.safetensors"
  ln -sf "$M/27b-dflash2/config.json" "$staged/$name/config.json"
}
case "$mode" in
diagnose)
  if [[ -d $dest/diagnostic ]]; then
    for name in N18K42 N60K42; do
      run_gate "$dest/diagnostic" "$name" public-before public-after "$panel" diagnostic >/dev/null
    done
    exit 0
  fi
  work=$(mktemp -d "$dest/diagnostic-attempt.XXXXXX")
  stage N18K42
  stage N60K42
  serve_lane public-before "$panel" "$M/27b-dflash2"
  for name in N18K42 N60K42; do serve_lane "$name" "$panel" "$staged/$name"; done
  serve_lane public-after "$panel" "$M/27b-dflash2"
  for name in N18K42 N60K42; do
    run_gate "$work" "$name" public-before public-after "$panel" diagnostic > "$work/$name.json"
  done
  mv -T "$work" "$dest/diagnostic"
  ;;
trace)
  if [[ -s $dest/trace/round-ends.json ]]; then exit 0; fi
  "$python" - "$dest/diagnostic/N60K42.json" <<'ENDPY'
import json, sys
cost = json.load(open(sys.argv[1]))["all"]
if cost["native"]["tokens_per_verify"] >= cost["public"]["tokens_per_verify"]:
    sys.exit("Diagnostic panel shows no deficit in tokens per verify")
ENDPY
  work=$(mktemp -d "$dest/trace-attempt.XXXXXX")
  stage N60K42
  serve_lane public "$panel" "$M/27b-dflash2" trace
  serve_lane N60K42 "$panel" "$staged/N60K42" trace
  "$python" "$L/src/benchmarks/sglang/tendem_round_ends.py" \
    --drafter public "$work"/trace-public-16x32/c1-*.jsonl \
    --drafter N60K42 "$work"/trace-N60K42-16x32/c1-*.jsonl \
    --requests "$("$python" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$panel")" \
    --scope "Separate native diagnostic panel, RTX PRO 6000, 16x32, cute-dsl" --nodes 32 --out "$work/round-ends.json"
  mv -T "$work" "$dest/trace"
  ;;
repair)
  "$python" - "$dest/gate.json" "$dest/diagnostic/N60K42.json" <<'PY'
import json, sys
gate, diag = [json.load(open(path)) for path in sys.argv[1:]]
if gate["decision"] != "diagnose-for-one-repair" or diag["mode"] != "diagnostic":
    sys.exit("Repair requires the middle speed band and completed independent diagnostics")
from math import log
pub, nat = diag["all"]["public"], diag["all"]["native"]
acceptance_gap = log(pub["tokens_per_verify"] / nat["tokens_per_verify"])
time_gap = log(nat["request_ms_per_verify"] / pub["request_ms_per_verify"])
if acceptance_gap <= max(0, time_gap):
    sys.exit("Acceptance does not explain most of the diagnostic speed deficit")
PY
  name=N60K42-b32
  baseline=$W/drafts/N60K42
  if [[ ! -d $W/drafts/$name ]]; then
    (cd "$baseline" && sha256sum -c --quiet SHA256SUMS)
    "$python" - "$baseline/provenance.json" <<'PY'
import json, sys, hashlib
p = json.load(open(sys.argv[1]))
data = p["train_data"]
with open(data["path"], "rb") as f:
    sha = hashlib.file_digest(f, "sha256").hexdigest()
if (p["run"], p["initialization"], data["rows"], data["sha256"]) != ("N60K42", "random", 60000, sha):
    sys.exit("Reference provenance or training file changed")
PY
    read -r -a overrides < "$baseline/train-overrides.txt"
    changes=0
    for i in "${!overrides[@]}"; do
      if [[ ${overrides[i]} == training.accumulation_steps=128 ]]; then
        overrides[i]=training.accumulation_steps=32
        changes=$((changes+1))
      fi
    done
    [[ $changes == 1 ]]
    cmp "$baseline/draft-config.yaml" "$L/configs/draft-b16.yaml"
    ulimit -n 65536
    TENDEM_INIT=random TENDEM_ONE_GPU=1 TENDEM_SHARED="$W" TENDEM_LOG="$L/logs" \
      TENDEM_RUNS=/root/tendem-runs PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      bash /root/tendem-tools/train/train-arm.sh "$name" "$baseline/train-config.yaml" "${overrides[@]}"
  fi
  work=$(mktemp -d "$dest/repair-eval.XXXXXX")
  stage "$name"
  stage N60K42
  serve_lane public-before "$ids" "$M/27b-dflash2"
  for candidate in N60K42 "$name"; do serve_lane "$candidate" "$ids" "$staged/$candidate"; done
  serve_lane public-after "$ids" "$M/27b-dflash2"
  run_gate "$work" "$name" public-before public-after "$ids" gate > "$work/$name.json"
  "$python" "$tools/tendem_paired.py" --base "$work/lane-N60K42-16x32" --lanes "$work/lane-$name-16x32" \
    --scope "Batch 32 versus 128, one training seed, 200 paired prompts on one RTX PRO 6000" --out "$work/repair-vs-original.json"
  ;;
qualify)
  name=${2:-N60K42}
  case "$name" in N60K42|N60K42-b32) ;; *) exit 2 ;; esac
  work=$(mktemp -d "$dest/qualification.XXXXXX")
  stage "$name"
  serve_lane public-before "$ids" "$M/27b-dflash2"
  serve_lane "$name" "$ids" "$staged/$name"
  serve_lane public-after "$ids" "$M/27b-dflash2"
  run_gate "$work" "$name" public-before public-after "$ids" gate > "$work/repeat-gate.json"
  "$python" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["ratio"] < 0.95)' "$work/repeat-gate.json"
  quality_tool=$L/src/benchmarks/sglang/tendem_quality.py
  common=(--source "$L/src" --models "$M" --out "$work/quality" --server-args "$flags")
  "$python" "$quality_tool" run "${common[@]}" --lane ar
  "$python" "$quality_tool" run "${common[@]}" --lane 16x32 --draft "$staged/$name" --tag "$name-"
  "$python" "$quality_tool" compare --out "$work/quality" --scope "RTX PRO 6000, direct versus $name, 921 tasks"
  "$python" - "$work/quality/quality.json" "$name" <<'ENDPY'
import json, sys
tasks = json.load(open(sys.argv[1]))["lanes"][f"lane-{sys.argv[2]}-16x32"]
scores = tasks["all_tasks_against_direct"]
print(f"Native {scores['passed']} versus direct {scores['direct_passed']}")
if sum(row["n"] for row in tasks["tasks"].values()) != 921 or scores["passed"] < scores["direct_passed"]:
    sys.exit("Task-quality gate missed")
ENDPY
  ;;
*) echo "Usage: $0 gate|diagnose|trace|repair|qualify [N60K42|N60K42-b32]" >&2; exit 2 ;;
esac
