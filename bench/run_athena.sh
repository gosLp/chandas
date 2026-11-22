#!/bin/bash
# Bubble map on athena (4x A100-40GB, NVLink): where does time go in a conventional stack?
# Usage: srun -p athena -N1 -n1 -c 48 -t 90 bench/run_athena.sh [tp sizes...]
set -u
ROOT=/storage/users/pratheekps/experiment/compiler/VCORE
OUT=$ROOT/results/$(date +%F)-athena-bubblemap
mkdir -p "$OUT"
cd "$ROOT"
VPY=$HOME/miniconda3/envs/vcore-vllm/bin
EPY=$HOME/miniconda3/envs/mirage-a100-cu128/bin/python
MODEL=Qwen/Qwen3-8B
PORT=8011
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
TPS=${*:-1 2 4}

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw \
  --format=csv,noheader,nounits -lms 200 > "$OUT/gpu.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT

if [ ! -s "$OUT/eager.json" ]; then
  echo "== eager profile"; date +%s.%N > "$OUT/eager.t0"
  CUDA_VISIBLE_DEVICES=0 $EPY bench/eager_profile.py "$OUT/eager.json" > "$OUT/eager.log" 2>&1
  date +%s.%N > "$OUT/eager.t1"; tail -3 "$OUT/eager.log"
fi

for TP in $TPS; do
  echo "== vllm tp=$TP"
  DEV=$(seq -s, 0 $((TP - 1)))
  CUDA_VISIBLE_DEVICES=$DEV $VPY/vllm serve $MODEL --port $PORT --tensor-parallel-size $TP \
    --max-model-len 12000 --gpu-memory-utilization 0.90 > "$OUT/server_tp$TP.log" 2>&1 &
  SRV=$!
  for i in $(seq 1 240); do
    curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null && break
    kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 "$OUT/server_tp$TP.log"; break; }
    sleep 3
  done
  if curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null; then
    $VPY/python bench/cpu_sampler.py $SRV "$OUT/cpu_tp$TP.csv" &
    SUITE=tpn; [ "$TP" = 1 ] && SUITE=tp1
    $VPY/python bench/loadgen.py --base http://127.0.0.1:$PORT --model $MODEL --suite $SUITE \
      --out "$OUT/load_tp$TP.json" 2>&1 | tee "$OUT/load_tp$TP.log"
  fi
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
  pkill -u "$USER" -f "vllm serve" 2>/dev/null; sleep 5
done
echo "== done $OUT"
