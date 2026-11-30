#!/usr/bin/env bash
# On-policy training data: the served NVFP4 pack answers an 18,000-prompt mix greedily, thinking off,
# on one DFlash2 server per GPU (GPUS, default "0 1"). Writes $L/data/regen-pilot.jsonl.
# Needs the ax-engine-sglang serving venv at $L/venv and the SpecForge checkout at $L/SpecForge.
set -uo pipefail
W=${TENDEM_SHARED:-/workspace/tendem-v2}; L=${TENDEM_ROOT:-/root/tendem}; M=${TENDEM_MODELS:-/dev/shm/axm}; LOG=${TENDEM_LOG:-$W/logs}; D=$L/data
PY=$L/venv/bin/python
export HF_HOME=/root/hf PATH="$L/venv/bin:$PATH"
mkdir -p $D $W/data $LOG
step() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a $LOG/regen-progress.log; }
step start
cd $L/SpecForge
if [[ ! -f $D/regen-input.jsonl ]]; then
  for spec in ultrachat:8000 gsm8k:4000 codealpaca-20k:4000 magicoder-evol-instruct:2000; do
    $PY scripts/prepare_data.py --dataset ${spec%%:*} --sample-size ${spec##*:} --output-path $D/raw >> $LOG/regen-prepare.log 2>&1 \
      || { step "prepare ${spec%%:*} failed"; exit 1; }
  done
  $PY - <<PY
import json, random
from pathlib import Path
rows = []
for path in sorted(Path("$D/raw").glob("*_train.jsonl")):
    part = [json.loads(line) for line in path.open()]
    for row in part:
        row["id"] = f"{path.stem.removesuffix('_train')}:{row['id']}"
    rows += part
    print(path.name, len(part))
random.Random(0).shuffle(rows)
with open("$D/regen-input.jsonl", "w") as out:
    for row in rows:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
print("total", len(rows))
PY
fi
step "input rows $(wc -l < $D/regen-input.jsonl)"
pids=()
for gpu in ${GPUS:-0 1}; do
  port=$((31000 + gpu))
  env -u HF_HOME CUDA_VISIBLE_DEVICES=$gpu HF_HUB_OFFLINE=1 SGLANG_PLUGINS=ax-engine AX_GDN_CHAIN_REPLAY=1 AX_FI_OFFSET_FIX=0 \
    SGLANG_FLASHINFER_WORKSPACE_SIZE=67108864 \
    $PY -m sglang.launch_server --model-path $M/27b-nvfp4 --host 127.0.0.1 --port $port \
      --attention-backend flashinfer --fp4-gemm-backend flashinfer_cutlass --max-running-requests 16 \
      --cuda-graph-max-bs-decode 16 --context-length 8192 --max-total-tokens 65536 --mem-fraction-static 0.90 \
      --chunked-prefill-size 512 --disable-radix-cache --disable-flashinfer-autotune --random-seed 42 \
      --speculative-algorithm DFLASH --speculative-draft-model-path $M/27b-dflash2 --speculative-num-draft-tokens 8 \
      --mamba-ssm-dtype float32 --linear-attn-verify-backend triton --kv-cache-dtype fp8_e4m3 \
      > $LOG/regen-server-$gpu.log 2>&1 &
  pids+=($!)
  [[ $gpu == 0 ]] && sleep 240    # the first server builds the shared kernel caches
done
addresses=()
for gpu in ${GPUS:-0 1}; do
  port=$((31000 + gpu))
  for i in $(seq 1 360); do curl -sf -m 2 http://127.0.0.1:$port/health > /dev/null && break; sleep 5; done
  curl -sf -m 2 http://127.0.0.1:$port/health > /dev/null || { step "server $gpu not healthy"; kill "${pids[@]}"; exit 1; }
  addresses+=("localhost:$port")
done
step "servers ready: ${addresses[*]}"
$PY scripts/regenerate_train_data.py --model $M/27b-nvfp4 --reasoning disable --temperature 0 --max-tokens 1024 \
  --concurrency 16 --server-address "${addresses[@]}" --input-file-path $D/regen-input.jsonl \
  --output-file-path $D/regen-pilot.jsonl --resume > $LOG/regen-run.log 2>&1
step "regen exit=$? rows $(wc -l < $D/regen-pilot.jsonl)"
kill "${pids[@]}" 2>/dev/null
cp $D/regen-input.jsonl $D/regen-pilot*.jsonl $W/data/ 2>/dev/null
step done
