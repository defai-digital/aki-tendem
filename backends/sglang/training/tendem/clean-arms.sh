#!/usr/bin/env bash
# Training pod with four GPUs: two arms at a time, one per slot (slot 0: GPUs 0 and 1; slot 1: GPUs 2
# and 3), each through train-arm.sh with tendem-clean-rtx.yaml.
#   clean-arms.sh SLOT RUN [overrides...]        one arm, in the foreground
#   clean-arms.sh pair RUN0 "OVERRIDES0" RUN1 "OVERRIDES1"     two arms side by side; waits for both
# train-arm.sh gives every run its own output, control, consumer-state and cache directories.
# The exit status is non-zero when an arm fails.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
L=${TENDEM_ROOT:-/root/tendem}
slot_config() {  # the tracked config for slot 0; ports and GPUs moved for slot 1
  local out=$L/configs/tendem-clean-slot$1.yaml
  mkdir -p "$L/configs" || return 1
  if [[ $1 == 0 ]]; then cp "$HERE/tendem-clean-rtx.yaml" "$out" || return 1; else
    sed -e 's/master_port: 29500/master_port: 29510/' -e 's/trainer_cuda_visible_devices: \["1"\]/trainer_cuda_visible_devices: ["3"]/' \
        -e 's/rpc_port: 25551/rpc_port: 26551/' -e 's/metadata_port: 25880/metadata_port: 26880/' \
        -e 's/metrics_port: 25903/metrics_port: 26903/' -e 's/- port: 30000/- port: 30010/' \
        -e 's/cuda_visible_devices: \["0"\]/cuda_visible_devices: ["2"]/' "$HERE/tendem-clean-rtx.yaml" > "$out"
    [[ $(diff "$HERE/tendem-clean-rtx.yaml" "$out" | grep -c '^>') == 7 ]] || { echo "clean-arms: slot 1 config was not derived" >&2; return 1; }
  fi
  printf '%s' "$out"
}
arm() { local slot=$1 run=$2 config; shift 2; config=$(slot_config "$slot") || return 1; bash "$HERE/train-arm.sh" "$run" "$config" "$@"; }
if [[ ${1:-} == pair ]]; then
  [[ $# == 5 ]] || { echo "usage: clean-arms.sh pair RUN0 OVERRIDES0 RUN1 OVERRIDES1" >&2; exit 2; }
  # shellcheck disable=SC2086  # the override strings are word lists
  arm 0 "$2" $3 & first=$!
  sleep 20      # the two launches read the same SpecForge tree; let the first settle its ports
  # shellcheck disable=SC2086
  arm 1 "$4" $5 & second=$!
  wait $first; a=$?; wait $second; b=$?
  echo "clean-arms: $2 exit=$a, $4 exit=$b"; exit $(( a != 0 || b != 0 ))
fi
[[ $# -ge 2 && ( $1 == 0 || $1 == 1 ) ]] || { echo "usage: clean-arms.sh SLOT RUN [overrides...]" >&2; exit 2; }
arm "$@"
