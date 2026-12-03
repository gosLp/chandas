#!/bin/bash
# Option B: Real SM- & L2-Partitioned Prefill + Decode Co-Execution Benchmark
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/bench/common_env.sh"

chandas_load_cuda || exit 1
CUTLASS_INC="$(chandas_find_cutlass "$ROOT")" || exit 1

GPU_NAME="$(chandas_query_gpu name)"
CAP="$(chandas_query_gpu compute_cap)"
[ -z "$CAP" ] && { echo "ERROR: could not query GPU via nvidia-smi" >&2; exit 1; }
CAPN="${CAP/./}"
ARCH="${ARCH:-sm_$CAPN}"
TARGET="${TARGET:-$(chandas_detect_target "$GPU_NAME" "$CAPN")}"
OUT="${OUT:-$ROOT/results/cosched-${TARGET}}"
mkdir -p "$OUT"

BIN="${TMPDIR:-/tmp}/chandas_cosched-$$"
trap 'rm -f "$BIN"' EXIT

echo "== Compiling chandas_cosched.cu ($ARCH, $GPU_NAME, CUTLASS=$CUTLASS_INC)"
build_bin() {
  nvcc -O3 -use_fast_math -std=c++17 --expt-relaxed-constexpr --ptxas-options=-v \
    -arch="$1" -I"$CUTLASS_INC" -o "$BIN" "$HERE/chandas_cosched.cu" -lcuda 2> "$OUT/build.log"
}
if ! build_bin "$ARCH"; then
  if [ "$CAPN" -ge 100 ] && build_bin sm_90; then
    echo "NOTE: nvcc could not target $ARCH; compiled with -arch=sm_90 (PTX forward-compatible)." >&2
  else
    echo "COSCHED BUILD FAILED:" >&2; cat "$OUT/build.log" >&2; exit 1
  fi
fi

echo "== Running SM/L2-partitioned Prefill+Decode benchmark ($TARGET)"
timeout 600 "$BIN" > "$OUT/cosched.jsonl" 2> "$OUT/run.log"
RC=$?
cat "$OUT/run.log" >&2
cat "$OUT/cosched.jsonl"
exit "$RC"
