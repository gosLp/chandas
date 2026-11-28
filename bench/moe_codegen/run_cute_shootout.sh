#!/bin/bash
# True SOTA Apples-to-Apples Shootout on A100 / GH200 / H200 / Blackwell B200:
#   1. Chandas-to-CuTe TensorCore Backend (cute_graph, cute_graph_pdl, cute_static_mega, cute_flat_steal, chandas_cute_compiled)
#   2. PyTorch + cuBLAS CUDA Graph (real NVIDIA TensorCores)
#   3. Triton Fused MoE (`tl.dot` TensorCores) + CUDA Graph
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/bench/common_env.sh"

chandas_load_cuda || exit 1
CUTLASS_INC="$(chandas_find_cutlass "$ROOT")" || exit 1
PY="$(chandas_find_python)" || exit 1
VPY="$(chandas_find_torch_python)"

GPU_NAME="$(chandas_query_gpu name)"
CAP="$(chandas_query_gpu compute_cap)"
[ -z "$CAP" ] && { echo "ERROR: could not query GPU via nvidia-smi" >&2; exit 1; }
CAPN="${CAP/./}"
ARCH="${ARCH:-sm_$CAPN}"
PDL=0; [ "$CAPN" -ge 90 ] && PDL=1
TARGET="${TARGET:-$(chandas_detect_target "$GPU_NAME" "$CAPN")}"
OUT="${OUT:-$ROOT/results/shootout-cute-$TARGET-$(hostname -s)}"
mkdir -p "$OUT"

CU="$OUT/chandas_cute_moe.cu"
BIN="${TMPDIR:-/tmp}/chandas_cute_moe-$$"
trap 'rm -f "$BIN"' EXIT

echo "== [1/3] Emitting Chandas-to-CuTe TensorCore CUDA backend ($TARGET, $GPU_NAME, $ARCH)"
"$PY" -c "
import sys; sys.path.insert(0, '$ROOT')
from chandas import A100_40GB, GH200_96GB, H200_141GB, B200_180GB
from chandas.codegen_cute import emit_cute_moe_cuda
hw_map = {'a100': A100_40GB, 'gh200': GH200_96GB, 'h200': H200_141GB, 'b200': B200_180GB}
hw = hw_map.get('$TARGET', A100_40GB)
_, opt, _ = emit_cute_moe_cuda(hw, num_layers=24, active_experts=8, skew_mult=3.5, batch=8, out_path='$CU')
m = {}
for e in opt.edges: m[e.lowering.mechanism] = m.get(e.lowering.mechanism, 0) + 1
print('Emitted', '$CU', 'for', hw.name, 'histogram:', m)
" | tee "$OUT/codegen.log"

echo "== [2/3] Compiling CuTe TensorCore binary with nvcc ($ARCH, PDL=$PDL, CUTLASS=$CUTLASS_INC)"
build_bin() {
  nvcc -O3 -use_fast_math -std=c++17 --expt-relaxed-constexpr -arch="$1" -DPDL=$PDL \
    -I"$CUTLASS_INC" -o "$BIN" "$CU" 2> "$OUT/build.log"
}
if ! build_bin "$ARCH"; then
  if [ "$CAPN" -ge 100 ] && build_bin sm_90; then
    echo "NOTE: nvcc could not target $ARCH; compiled with -arch=sm_90 (PTX forward-compatible)." >&2
  else
    echo "BUILD FAILED:" >&2; cat "$OUT/build.log" >&2; exit 1
  fi
fi

timeout 900 "$BIN" > "$OUT/cute.jsonl" 2> "$OUT/cute_run.log"
RC=$?; cat "$OUT/cute_run.log" >&2
[ "$RC" -eq 0 ] || exit "$RC"

echo "== [3/3] Running PyTorch+cuBLAS & Triton Fused MoE CUDA Graph baselines"
if [ -n "$VPY" ]; then
  echo "Using PyTorch/Triton python: $VPY"
  timeout 900 "$VPY" "$HERE/shootout_baselines.py" "$OUT/baselines.jsonl" > "$OUT/baselines_stdout.log" 2> "$OUT/baselines_err.log"
  [ $? -ne 0 ] && { echo "Baselines failed:" >&2; cat "$OUT/baselines_err.log" >&2; }
else
  echo "NOTE: No python with torch+triton found (set VPY=/path/to/python to include cuBLAS/Triton baselines)."
fi

cat "$OUT/cute.jsonl" "$OUT/baselines.jsonl" 2>/dev/null > "$OUT/all.jsonl"
"$PY" "$HERE/summarize_shootout.py" "$OUT/all.jsonl" | tee "$OUT/summary.txt"
echo "results in $OUT"
