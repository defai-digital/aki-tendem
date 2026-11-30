#!/usr/bin/env bash
# Second, larger on-policy set. New prompts only (ids not in the first 18,000), answered by the
# served NVFP4 pack, greedy, thinking off. One direct-decoding server on GPU ${GPU:-1} at high concurrency.
set -uo pipefail
W=${TENDEM_SHARED:-/workspace/tendem-v2}; L=${TENDEM_ROOT:-/root/tendem}; M=${TENDEM_MODELS:-/dev/shm/axm}; LOG=${TENDEM_LOG:-$W/logs}; D=$L/data
PY=$L/venv/bin/python
export HF_HOME=/root/hf PATH="$L/venv/bin:$PATH"
step() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a $LOG/regen2-progress.log; }
step start
cd $L/SpecForge
if [[ ! -f $D/regen2-input.jsonl ]]; then
  for spec in ultrachat:40000 gsm8k:7473 codealpaca-20k:20000 magicoder-evol-instruct:20000; do
    $PY scripts/prepare_data.py --dataset ${spec%%:*} --sample-size ${spec##*:} --output-path $D/raw2 >> $LOG/regen2-prepare.log 2>&1 \
      || { step "prepare ${spec%%:*} failed"; exit 1; }
  done
  $PY - <<PY
import json, random
from pathlib import Path
seen = {json.loads(line)["id"] for line in open("$D/regen-input.jsonl")}
rows = []
for path in sorted(Path("$D/raw2").glob("*_train.jsonl")):
    part = [json.loads(line) for line in path.open()]
    for row in part:
        row["id"] = f"{path.stem.removesuffix('_train')}:{row['id']}"
    new = [row for row in part if row["id"] not in seen]
    seen.update(row["id"] for row in new)
    rows += new
    print(path.name, len(part), "new", len(new))
random.Random(1).shuffle(rows)
with open("$D/regen2-input.jsonl", "w") as out:
    for row in rows:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
print("total", len(rows))
PY
fi
step "input rows $(wc -l < $D/regen2-input.jsonl)"
gpu=${GPU:-1}; port=31000; C=${CONCURRENCY:-128}
env -u HF_HOME CUDA_VISIBLE_DEVICES=$gpu HF_HUB_OFFLINE=1 SGLANG_PLUGINS=ax-engine AX_FI_OFFSET_FIX=0 \
  SGLANG_FLASHINFER_WORKSPACE_SIZE=67108864 \
  $PY -m sglang.launch_server --model-path $M/27b-nvfp4 --host 127.0.0.1 --port $port \
    --attention-backend flashinfer --fp4-gemm-backend flashinfer_cutlass --max-running-requests $C \
    --cuda-graph-max-bs-decode $C --context-length 8192 --max-total-tokens 400000 --mem-fraction-static ${MEM:-0.5} \
    --chunked-prefill-size 2048 --disable-radix-cache --disable-flashinfer-autotune --random-seed 42 \
    --mamba-ssm-dtype float32 --kv-cache-dtype fp8_e4m3 > $LOG/regen2-server.log 2>&1 &
pid=$!
for i in $(seq 1 360); do curl -sf -m 2 http://127.0.0.1:$port/health > /dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 5; done
curl -sf -m 2 http://127.0.0.1:$port/health > /dev/null || { step "server not healthy"; kill $pid 2>/dev/null; exit 1; }
step "server ready"
$PY scripts/regenerate_train_data.py --model $M/27b-nvfp4 --reasoning disable --temperature 0 --max-tokens 1024 \
  --concurrency $C --server-address localhost:$port --input-file-path $D/regen2-input.jsonl \
  --output-file-path $D/regen2.jsonl --resume > $LOG/regen2-run.log 2>&1
step "regen2 exit=$? rows $(wc -l < $D/regen2.jsonl)"
kill $pid 2>/dev/null
cp $D/regen2-input.jsonl $D/regen2*.jsonl $W/data/ 2>/dev/null
step done
