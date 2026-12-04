#!/usr/bin/env bash
# Checks train-arm.sh against a stand-in `specforge` (no GPU, no SpecForge): failures must return a
# non-zero status and keep the checkpoint; a package must verify after it is moved to another directory.
#   bash test_train_arm.sh        (needs sha256sum, as on the training pods)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); T=$(mktemp -d); failures=0
trap 'rm -rf "$T"' EXIT
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; failures=$((failures + 1)); fi; }

setup() {  # a fresh root, shared volume and stand-in tool per case
  rm -rf "$T"/*
  mkdir -p "$T/root/venv-sf/bin" "$T/root/SpecForge/specforge/config" "$T/root/parent" "$T/shared" "$T/runs"
  touch "$T/root/SpecForge/specforge/__init__.py" "$T/root/SpecForge/specforge/config/__init__.py"
  echo '{"a": 1}' > "$T/data.jsonl"; echo weights > "$T/root/parent/model.safetensors"; echo "block_size: 8" > "$T/draft.yaml"
  cat > "$T/root/SpecForge/specforge/config/schema.py" <<'PY'
import json
from pathlib import Path
from types import SimpleNamespace


def load_config(path, overrides):
    config = json.loads(Path(path).read_text(), object_hook=lambda fields: SimpleNamespace(**fields))
    for override in overrides:
        key, value = override.split("=", 1)
        if key == "data.train_data_path":
            config.data.train_data_path = value
    return config
PY
  printf '{"draft":"%s","initialization":{"weights_from":{"checkpoint":"%s"}},"data":{"train_data_path":"%s"}}\n' \
    "$T/draft.yaml" "$T/root/parent" "$T/data.jsonl" > "$T/cfg.yaml"
  cat > "$T/root/venv-sf/bin/specforge" <<'TOOL'
#!/usr/bin/env bash
# stand-in: `train` writes a checkpoint, `export` writes a package; either can be told to fail
mode=$1; shift
if [[ $mode == train ]]; then
  for arg in "$@"; do [[ $arg == output_dir=* ]] && out=${arg#output_dir=}; [[ $arg == run_id=* ]] && run=${arg#run_id=}; done
  if [[ -n ${FAKE_CHANGE_FILE:-} ]]; then echo changed >> "$FAKE_CHANGE_FILE"; fi
  [[ ${FAKE_TRAIN:-0} == 0 ]] || exit "$FAKE_TRAIN"
  mkdir -p "$out/$run-step${FAKE_STEPS:-64}" && ln -s "$run-step${FAKE_STEPS:-64}" "$out/$run-latest" &&
    echo checkpoint > "$out/$run-latest/state" && echo "step 10: {'loss': 1.0}"
else
  while [[ $# -gt 0 ]]; do [[ $1 == --output-dir ]] && out=$2; shift; done
  [[ ${FAKE_EXPORT:-0} == 0 ]] || exit "$FAKE_EXPORT"
  mkdir -p "$out"; [[ ${FAKE_EMPTY:-0} == 1 ]] || { echo tensors > "$out/model.safetensors"; echo '{}' > "$out/config.json"; }
fi
TOOL
  chmod +x "$T/root/venv-sf/bin/specforge"
}
arm() { TENDEM_SHARED=$T/shared TENDEM_ROOT=$T/root TENDEM_LOG=$T/shared/logs TENDEM_RUNS=$T/runs \
  bash "$HERE/train-arm.sh" "$@" > "$T/out.txt" 2>&1; }

setup; TENDEM_EXPECT_STEPS=64 arm ok "$T/cfg.yaml" training.seed=1; code=$?
check "a successful arm returns 0" "[[ $code == 0 ]]"
check "the package verifies in place" "(cd $T/shared/drafts/ok && sha256sum -c --quiet SHA256SUMS)"
check "SHA256SUMS holds relative paths only" "! grep -Eq '^[[:xdigit:]]+[[:space:]]+[/]' $T/shared/drafts/ok/SHA256SUMS"
check "the package carries its provenance, configs and overrides" \
  "grep -q \"\$(sha256sum $T/data.jsonl | cut -d' ' -f1)\" $T/shared/drafts/ok/provenance.json && [[ -f $T/shared/drafts/ok/draft-config.yaml && -f $T/shared/drafts/ok/train-config.yaml ]] && grep -q training.seed=1 $T/shared/drafts/ok/train-overrides.txt"
mv "$T/shared/drafts/ok" "$T/moved"
check "the package verifies after being moved" "(cd $T/moved && sha256sum -c --quiet SHA256SUMS)"
check "the checkpoint is removed after a verified publish" "[[ ! -e $T/runs/ok ]]"
check "no staging directory is left" "! ls -A $T/shared/drafts | grep -q staging"

setup; TENDEM_EXPECT_STEPS=64 FAKE_STEPS=63 arm short "$T/cfg.yaml"; code=$?
check "a short run keeps the checkpoint and publishes nothing" \
  "[[ $code != 0 && -f $T/runs/short/short-latest/state && ! -e $T/shared/drafts/short ]]"

setup; printf '{"a":1}\n\n{"b":2}' > "$T/data.jsonl"; arm rows "$T/cfg.yaml"; code=$?
check "JSONL row count includes an unterminated final record and excludes blanks" \
  "[[ $code == 0 ]] && grep -q '\"rows\": 2' $T/shared/drafts/rows/provenance.json"
setup; FAKE_CHANGE_FILE=$T/draft.yaml arm drift "$T/cfg.yaml"; code=$?
check "changed recipe cannot be published" "[[ $code != 0 && ! -e $T/shared/drafts/drift ]]"
setup; arm moved "$T/cfg.yaml" output_dir="$T/elsewhere"; code=$?
check "overrides cannot redirect checkpoint output" "[[ $code == 2 && ! -e $T/runs/moved ]]"

setup; FAKE_EXPORT=42 arm bad "$T/cfg.yaml"; code=$?
check "a failed export returns its status" "[[ $code == 42 ]]"
check "a failed export keeps the checkpoint" "[[ -f $T/runs/bad/bad-latest/state ]]"
check "a failed export publishes nothing" "[[ ! -e $T/shared/drafts/bad ]] && ! grep -q published $T/shared/logs/train-progress.log"
arm bad "$T/cfg.yaml"; code=$?
check "reusing the run name preserves the failed export's checkpoint" "[[ $code != 0 && -f $T/runs/bad/bad-latest/state ]]"

setup; FAKE_EMPTY=1 arm empty "$T/cfg.yaml"; code=$?
check "an export without weights fails and keeps the checkpoint" "[[ $code != 0 && -f $T/runs/empty/empty-latest/state && ! -e $T/shared/drafts/empty ]]"

setup; FAKE_TRAIN=7 arm trainfail "$T/cfg.yaml"; code=$?
check "a failed training returns its status" "[[ $code == 7 && ! -e $T/shared/drafts/trainfail ]]"

setup; arm twice "$T/cfg.yaml"; arm twice "$T/cfg.yaml"; code=$?
check "a published package is not overwritten" "[[ $code != 0 ]]"

setup; arm nodata "$T/cfg.yaml" data.train_data_path=$T/missing.jsonl; code=$?
check "missing training data fails before training" "[[ $code != 0 && ! -e $T/runs/nodata ]]"

setup; echo '{"b": 2}' > "$T/other.jsonl"; arm override "$T/cfg.yaml" data.train_data_path=$T/other.jsonl; code=$?
check "an override of the data path is the one recorded" \
  "[[ $code == 0 ]] && grep -q \"\$(sha256sum $T/other.jsonl | cut -d' ' -f1)\" $T/shared/drafts/override/provenance.json"

setup; TENDEM_INIT=random arm warm "$T/cfg.yaml"; code=$?
check "random initialization refuses a config that names a parent" "[[ $code != 0 && ! -e $T/runs/warm && ! -e $T/shared/drafts/warm ]]"

setup; printf '{"draft":"%s","data":{"train_data_path":"%s"}}\n' "$T/draft.yaml" "$T/data.jsonl" > "$T/native.yaml"
arm cold "$T/native.yaml"; code=$?
check "a config without a parent is refused unless random initialization is asked for" "[[ $code != 0 && ! -e $T/runs/cold ]]"
TENDEM_INIT=random arm native "$T/native.yaml" training.seed=1; code=$?
check "a random-initialization arm publishes a verified package" "[[ $code == 0 ]] && (cd $T/shared/drafts/native && sha256sum -c --quiet SHA256SUMS)"
check "its provenance records random initialization and no parent" \
  "grep -q '\"initialization\": \"random\"' $T/shared/drafts/native/provenance.json && grep -q '\"parent\": null' $T/shared/drafts/native/provenance.json && grep -q 'random initialization' $T/shared/logs/train-progress.log"
setup; arm ok2 "$T/cfg.yaml"; code=$?
check "a warm-start arm records its parent" "[[ $code == 0 ]] && grep -q '\"initialization\": \"parent\"' $T/shared/drafts/ok2/provenance.json && grep -q \"\$(sha256sum $T/root/parent/model.safetensors | cut -d' ' -f1)\" $T/shared/drafts/ok2/provenance.json"
TENDEM_INIT=other arm bogus "$T/cfg.yaml"; code=$?
check "an unknown TENDEM_INIT is a usage error" "[[ $code == 2 ]]"

echo "$failures failure(s)"; exit $((failures > 0))
