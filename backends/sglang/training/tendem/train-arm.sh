#!/usr/bin/env bash
# Training pod: one fine-tuning arm, then export to the SGLang serving layout on the shared volume.
#   train-arm.sh RUN CONFIG [overrides...]
set -uo pipefail
RUN=$1; CFG=$2; shift 2
W=${TENDEM_SHARED:-/workspace/tendem-v2}; L=${TENDEM_ROOT:-/root/tendem}; LOG=${TENDEM_LOG:-$W/logs}
R=${TENDEM_RUNS:-/dev/shm/tendem-runs}/$RUN
export PATH="$L/venv-sf/bin:/usr/local/cuda/bin:$PATH" HF_HUB_OFFLINE=1
step() { printf '%s %s\n' "$(date -u +%FT%TZ) $RUN" "$*" >> $LOG/train-progress.log; }
rm -rf $R $L/cache/$RUN; mkdir -p $(dirname $R) $W/drafts $LOG
cd $L/SpecForge
step "start $*"
specforge train -c $CFG run_id=$RUN output_dir=$R \
  deployment.disaggregated.control_dir=$R/control deployment.disaggregated.consumer_state_dir=$R/consumer-state \
  data.cache_dir=$L/cache/$RUN training.max_checkpoints=1 "$@" > $LOG/$RUN.log 2>&1
code=$?; step "train exit=$code"
[[ $code == 0 ]] || exit $code
rm -rf $L/export/$RUN
CUDA_VISIBLE_DEVICES= specforge export --converter sglang --checkpoint $R/$RUN-latest --output-dir $L/export/$RUN >> $LOG/$RUN.log 2>&1
step "export exit=$?"
mkdir -p $W/drafts/$RUN && cp $L/export/$RUN/* $W/drafts/$RUN/ && cp $CFG $W/drafts/$RUN/train-config.yaml && echo "$*" > $W/drafts/$RUN/train-overrides.txt
grep -o "step [0-9]*: {.*}" $LOG/$RUN.log > $W/drafts/$RUN/train-metrics.txt
sha256sum $L/export/$RUN/model.safetensors > $W/drafts/$RUN/SHA256
step "published $W/drafts/$RUN"
rm -rf $R
