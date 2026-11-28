#!/bin/bash
# Build and run the boundary microbenchmark on GPU 0 of the current node.
# Usage: bench/boundary/run.sh [extra bmb args, e.g. -r 50 or a list of K values]
# Environment overrides:
#   OUT=<dir>       results directory (default results/boundary-<gpu>-<host>-<job or timestamp>)
#   ARCH=sm_90      compile target (default: taken from the GPU's compute capability)
#   CUDA_MODULE=... environment module to load if nvcc is not already on PATH
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/bench/common_env.sh"

chandas_load_cuda || exit 1

q() { chandas_query_gpu "$1"; }
GPU_NAME="$(q name)"; CAP="$(q compute_cap)"
[ -z "$CAP" ] && { echo "could not query the GPU with nvidia-smi" >&2; exit 1; }
CAPN="${CAP/./}"
ARCH="${ARCH:-sm_$CAPN}"
PDL=0; [ "$CAPN" -ge 90 ] && PDL=1

TAG="$(echo "$GPU_NAME" | tr -c 'A-Za-z0-9\n' '-' | sed 's/^NVIDIA-//; s/-*$//')"
OUT="${OUT:-$ROOT/results/boundary-$TAG-$(hostname -s)-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}}"
mkdir -p "$OUT"
BIN="${TMPDIR:-/tmp}/bmb-$$"
trap 'rm -f "$BIN"' EXIT

{
  echo "date: $(date -Is)"; echo "host: $(hostname -s)"; echo "gpu: $GPU_NAME (compute capability $CAP)"
  echo "driver: $(q driver_version)"; echo "arch flag: $ARCH  PDL=$PDL"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
  echo "git: $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null) $(git -C "$ROOT" status --porcelain bench/boundary 2>/dev/null | wc -l) modified"
  nvcc --version | tail -2
  nvidia-smi
} > "$OUT/env.txt" 2>&1

build() { nvcc -O3 -arch="$1" -DPDL=$PDL -o "$BIN" "$HERE/bmb.cu" 2> "$OUT/build.log"; }
if ! build "$ARCH"; then
  if [ "$PDL" = 1 ] && [ "$ARCH" != sm_90 ] && build sm_90; then
    echo "this nvcc cannot target $ARCH; built for sm_90 instead" | tee -a "$OUT/env.txt"
  else
    cat "$OUT/build.log" >&2; echo "build failed" >&2; exit 1
  fi
fi

# All variants interleaved in one process is the best measurement. If that fails (for example a
# dependent-launch variant errors on this driver), fall back to one process per group so the
# groups that work still produce data.
if timeout 1500 "$BIN" -g all -ts "$OUT" "$@" > "$OUT/bmb.jsonl" 2> "$OUT/run.log"; then
  echo "run: all variants in one process" >> "$OUT/env.txt"
else
  echo "combined run failed (exit $?), see run.log; retrying per group" | tee -a "$OUT/env.txt"
  mv "$OUT/bmb.jsonl" "$OUT/bmb_failed_combined.jsonl"; rm -f "$OUT"/ts_K*.bin
  groups="base dyn"; [ "$PDL" = 1 ] && groups="base dyn pdl gpdl"
  for g in $groups; do
    if timeout 1500 "$BIN" -g "$g" -ts "$OUT" "$@" > "$OUT/bmb_$g.jsonl" 2>> "$OUT/run.log"; then
      cat "$OUT/bmb_$g.jsonl" >> "$OUT/bmb.jsonl"; echo "group $g: ok" >> "$OUT/env.txt"
    else
      echo "group $g: FAILED (exit $?)" | tee -a "$OUT/env.txt"
    fi
  done
fi
cat "$OUT/run.log" >&2
[ -s "$OUT/bmb.jsonl" ] || { echo "no results" >&2; exit 1; }

PY=""
for cand in "$(command -v python3 2>/dev/null)" /usr/bin/python3 "$(command -v python 2>/dev/null)" /usr/bin/python; do
  if [ -n "$cand" ] && "$cand" -c 'import sys' >/dev/null 2>&1; then
    PY="$cand"; break
  fi
done
if [ -n "$PY" ]; then "$PY" "$HERE/analyze.py" "$OUT" | tee "$OUT/summary.txt"; fi
echo; echo "results in $OUT"
