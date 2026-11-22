#!/bin/bash
# (A) two model servers sharing GPU 0: default time slicing vs MPS; (B) kernel-level profile of a decode step.
set -u
ROOT=/storage/users/pratheekps/experiment/compiler/VCORE
OUT=$ROOT/results/$(date +%F)-athena-pair
mkdir -p "$OUT"; cd "$ROOT"
VPY=$HOME/miniconda3/envs/vcore-vllm/bin
MODEL=Qwen/Qwen3-8B
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
MPSD=/tmp/vcore-mps-${SLURM_JOB_ID:-$$}
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw \
  --format=csv,noheader,nounits -lms 200 > "$OUT/gpu.csv" &
SMI=$!
cleanup() { kill $SMI 2>/dev/null; pkill -u "$USER" -f "vllm serve" 2>/dev/null
  [ -d "$MPSD" ] && { echo quit | CUDA_MPS_PIPE_DIRECTORY=$MPSD/pipe nvidia-cuda-mps-control 2>/dev/null; rm -rf "$MPSD"; }; }
trap cleanup EXIT
wait_up() { for i in $(seq 1 240); do curl -sf -m 2 http://127.0.0.1:$1/health > /dev/null && return 0
  kill -0 $2 2>/dev/null || return 1; sleep 3; done; return 1; }
lg() { $VPY/python bench/loadgen.py --base http://127.0.0.1:$1 --model $MODEL --suite pair --only $2 --out "$3"; }

mps_stop() {
  if [ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ]; then
    echo quit | nvidia-cuda-mps-control; sleep 2
    cp -r $MPSD/log "$OUT/mps_log" 2>/dev/null; rm -rf "$MPSD"
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
  fi
  unset CUDA_VISIBLE_DEVICES
}

pair() { # mode
  MODE=$1
  export CUDA_VISIBLE_DEVICES=0
  if [ "$MODE" = mps ]; then
    mkdir -p $MPSD/pipe $MPSD/log
    export CUDA_MPS_PIPE_DIRECTORY=$MPSD/pipe CUDA_MPS_LOG_DIRECTORY=$MPSD/log
    nvidia-cuda-mps-control -d; sleep 2
  fi
  $VPY/vllm serve $MODEL --port 8021 --max-model-len 12000 --gpu-memory-utilization 0.47 > "$OUT/srvA_$MODE.log" 2>&1 &
  A=$!; wait_up 8021 $A || { echo "A failed ($MODE)"; tail -15 "$OUT/srvA_$MODE.log"; mps_stop; return; }
  $VPY/vllm serve $MODEL --port 8022 --max-model-len 12000 --gpu-memory-utilization 0.47 > "$OUT/srvB_$MODE.log" 2>&1 &
  B=$!; wait_up 8022 $B || { echo "B failed ($MODE)"; tail -15 "$OUT/srvB_$MODE.log"; kill $A; wait $A; mps_stop; return; }
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  lg 8021 decode_c16 "$OUT/${MODE}_solo_decode.json"
  lg 8021 prefill_c2 "$OUT/${MODE}_solo_prefill.json"
  lg 8021 decode_c16 "$OUT/${MODE}_dp_decode.json" & lg 8022 prefill_c2 "$OUT/${MODE}_dp_prefill.json"; wait %% 2>/dev/null; sleep 4
  lg 8021 decode_c16 "$OUT/${MODE}_dd_decodeA.json" & lg 8022 decode_c16 "$OUT/${MODE}_dd_decodeB.json"; wait %% 2>/dev/null; sleep 4
  lg 8021 prefill_c2 "$OUT/${MODE}_pp_prefillA.json" & lg 8022 prefill_c2 "$OUT/${MODE}_pp_prefillB.json"; wait %% 2>/dev/null; sleep 4
  kill $A $B 2>/dev/null; wait $A $B 2>/dev/null; pkill -u "$USER" -f "vllm serve" 2>/dev/null; sleep 5
  mps_stop
}

profile() { # tp
  TP=$1; PD=$OUT/prof_tp$TP; mkdir -p "$PD"
  CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((TP - 1))) $VPY/vllm serve $MODEL --port 8023 --tensor-parallel-size $TP \
    --max-model-len 12000 --gpu-memory-utilization 0.9 --profiler-config.profiler=torch \
    --profiler-config.torch_profiler_dir="$PD" --profiler-config.torch_profiler_with_stack=false \
    --profiler-config.torch_profiler_use_gzip=false > "$OUT/srv_prof_tp$TP.log" 2>&1 &
  P=$!; wait_up 8023 $P || { echo "profile server failed tp=$TP"; tail -15 "$OUT/srv_prof_tp$TP.log"; return; }
  $VPY/python bench/profile_client.py http://127.0.0.1:8023 "$OUT/prof_client_tp$TP.json"; sleep 3
  kill $P 2>/dev/null; wait $P 2>/dev/null; pkill -u "$USER" -f "vllm serve" 2>/dev/null; sleep 5
  ls -la "$PD" | head; cat "$OUT/prof_client_tp$TP.json"
  $VPY/python bench/parse_trace.py "$PD" "$OUT/prof_client_tp$TP.json" "$OUT/prof_summary_tp$TP.json"
}

pgrep -u "$USER" -a nvidia-cuda-mps && echo "WARNING: stale MPS daemon"
for step in ${*:-prof1 prof2 prof4 timeslice mps}; do
  echo "== $step"
  case $step in timeslice|mps) pair $step ;; prof1) profile 1 ;; prof2) profile 2 ;; prof4) profile 4 ;; esac
done
echo "== done $OUT"
