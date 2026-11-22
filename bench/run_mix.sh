#!/bin/bash
# Prefill and decode sharing one A100 under vLLM: default batching vs a small token budget.
set -u
ROOT=/storage/users/pratheekps/experiment/compiler/VCORE
OUT=$ROOT/results/$(date +%F)-athena-phase-mix
mkdir -p "$OUT"; cd "$ROOT"
VPY=$HOME/miniconda3/envs/vcore-vllm/bin
MODEL=Qwen/Qwen3-8B; PORT=8012
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw \
  --format=csv,noheader,nounits -lms 200 > "$OUT/gpu.csv" &
SMI=$!; trap 'kill $SMI 2>/dev/null' EXIT
run() { # tag, extra flags...
  TAG=$1; shift
  CUDA_VISIBLE_DEVICES=0 $VPY/vllm serve $MODEL --port $PORT --max-model-len 12000 \
    --gpu-memory-utilization 0.90 "$@" > "$OUT/server_$TAG.log" 2>&1 &
  SRV=$!
  for i in $(seq 1 240); do
    curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null && break
    kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 "$OUT/server_$TAG.log"; return; }
    sleep 3
  done
  $VPY/python bench/loadgen.py --base http://127.0.0.1:$PORT --model $MODEL --suite mix \
    --out "$OUT/load_$TAG.json" 2>&1 | tee "$OUT/load_$TAG.log"
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; pkill -u "$USER" -f "vllm serve" 2>/dev/null; sleep 5
}
run default
run budget2048 --max-num-batched-tokens 2048
run budget512 --max-num-batched-tokens 512
echo "== done $OUT"
