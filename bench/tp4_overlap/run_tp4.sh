#!/bin/bash
# Option A: Real Multi-GPU NVLink P2P TP=4 / TP=8 Qwen3-8B Decode Benchmark
# Usage: TP=4 bash bench/tp4_overlap/run_tp4.sh   (or TP=8 on an 8-GPU NVLink node)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/bench/common_env.sh"

chandas_load_cuda || exit 1
CUTLASS_INC="$(chandas_find_cutlass "$ROOT")" || exit 1

TP="${TP:-4}"
GPU_NAME="$(chandas_query_gpu name)"
CAP="$(chandas_query_gpu compute_cap)"
[ -z "$CAP" ] && { echo "ERROR: could not query GPU via nvidia-smi" >&2; exit 1; }
CAPN="${CAP/./}"
ARCH="${ARCH:-sm_$CAPN}"
TARGET="${TARGET:-$(chandas_detect_target "$GPU_NAME" "$CAPN")}"
OUT="${OUT:-$ROOT/results/tp${TP}-overlap-${TARGET}}"
mkdir -p "$OUT"

{
  echo "date: $(date -Is)"; echo "host: $(hostname -s)"; echo "TP=$TP  GPU=$GPU_NAME ($ARCH)"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
  nvcc --version | tail -2
  echo "=== nvidia-smi topo -m ==="
  nvidia-smi topo -m 2>&1
  echo "=== nvidia-smi nvlink -s ==="
  nvidia-smi nvlink -s 2>&1 || true
} > "$OUT/env.txt" 2>&1

BIN="${TMPDIR:-/tmp}/chandas_tp${TP}-$$"
trap 'rm -f "$BIN"' EXIT

echo "== Compiling chandas_tp4.cu (TP=$TP, $ARCH, CUTLASS=$CUTLASS_INC)"
build_bin() {
  nvcc -O3 -use_fast_math -std=c++17 --expt-relaxed-constexpr --ptxas-options=-v \
    -DTP="$TP" -arch="$1" -I"$CUTLASS_INC" -o "$BIN" "$HERE/chandas_tp4.cu" 2> "$OUT/build.log"
}
if ! build_bin "$ARCH"; then
  if [ "$CAPN" -ge 100 ] && build_bin sm_90; then
    echo "NOTE: nvcc could not target $ARCH; compiled with -arch=sm_90 (PTX forward-compatible)." >&2
  else
    echo "TP${TP} BUILD FAILED:" >&2; cat "$OUT/build.log" >&2; exit 1
  fi
fi

echo "== Running ${TP}-GPU NVLink TP=${TP} Qwen3-8B benchmark on $GPU_NAME"
timeout 600 "$BIN" > "$OUT/tp${TP}.jsonl" 2> "$OUT/run.log"
RC=$?
cat "$OUT/run.log" >&2
cat "$OUT/tp${TP}.jsonl"
exit "$RC"
