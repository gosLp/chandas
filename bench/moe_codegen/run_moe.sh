#!/bin/bash
# Emit Chandas-compiled CUDA MoE backend, compile with nvcc, run on GPU 0, and summarize.
# Usage: TARGET=a100|gh200 OUT=<dir> bash bench/moe_codegen/run_moe.sh [extra binary args]
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

if ! command -v nvcc >/dev/null 2>&1; then
  for init in /usr/share/Modules/init/bash /etc/profile.d/modules.sh /etc/profile.d/lmod.sh \
              /usr/share/lmod/lmod/init/bash; do
    [ -f "$init" ] && source "$init" && break
  done
  for m in ${CUDA_MODULE:-} cuda/12.8.1 cuda/12.8 cuda CUDA cudatoolkit; do
    module load "$m" >/dev/null 2>&1 && command -v nvcc >/dev/null 2>&1 && break
  done
fi
if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc not found" >&2; exit 1
fi

PY=""
for cand in "$(command -v python3 2>/dev/null)" /usr/bin/python3 "$(command -v python 2>/dev/null)" /usr/bin/python; do
  if [ -n "$cand" ] && "$cand" -c 'import sys' >/dev/null 2>&1; then
    PY="$cand"; break
  fi
done

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
FIRST_GPU="${CUDA_VISIBLE_DEVICES%%,*}"
q() { nvidia-smi -i "$FIRST_GPU" --query-gpu="$1" --format=csv,noheader 2>/dev/null | head -1; }
GPU_NAME="$(q name)"; CAP="$(q compute_cap)"
CAPN="${CAP/./}"
ARCH="${ARCH:-sm_$CAPN}"
PDL=0; [ "$CAPN" -ge 90 ] && PDL=1
TARGET="${TARGET:-$([ "$CAPN" -ge 90 ] && echo gh200 || echo a100)}"
OUT="${OUT:-$ROOT/results/moe-$TARGET-$(hostname -s)-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}}"
mkdir -p "$OUT"

CU="$OUT/chandas_moe_generated.cu"
BIN="${TMPDIR:-/tmp}/chandas_moe-$$"
trap 'rm -f "$BIN"' EXIT

"$PY" "$HERE/compile_moe.py" emit "$TARGET" "$CU" | tee "$OUT/codegen.log"
nvcc -O3 -arch="$ARCH" -DPDL=$PDL -o "$BIN" "$CU" 2> "$OUT/build.log" || { cat "$OUT/build.log" >&2; exit 1; }
timeout 900 "$BIN" "$@" > "$OUT/moe.jsonl" 2> "$OUT/run.log"
RC=$?
cat "$OUT/run.log" >&2
[ "$RC" -eq 0 ] || exit "$RC"
"$PY" "$HERE/compile_moe.py" analyze "$OUT/moe.jsonl" | tee "$OUT/summary.txt"
echo "results in $OUT"
