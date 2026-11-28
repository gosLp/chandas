#!/bin/bash
# Run ONCE on the cluster login node (where internet access is available) before submitting sbatch jobs.
# Fetches NVIDIA CUTLASS 3.x / CuTe headers into third_party/cutlass (~lightweight shallow clone).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
CUTLASS_DIR="$ROOT/third_party/cutlass"

mkdir -p "$ROOT/third_party"

if [ -f "$CUTLASS_DIR/include/cute/tensor.hpp" ]; then
  echo "[ok] CUTLASS/CuTe headers already present at $CUTLASS_DIR/include"
else
  echo "== Cloning NVIDIA CUTLASS 3.x headers (shallow clone) into $CUTLASS_DIR"
  git clone --depth 1 --filter=blob:none --sparse https://github.com/NVIDIA/cutlass.git "$CUTLASS_DIR"
  git -C "$CUTLASS_DIR" sparse-checkout set include
  echo "[ok] Installed CuTe headers at $CUTLASS_DIR/include"
fi

cat <<'EOF'

==============================================================================
Next Step (Optional — only needed for PyTorch/cuBLAS & Triton MoE baselines):
==============================================================================
On an interactive GPU node or login node, create a conda env with PyTorch+Triton:

  module load Miniconda3   # or your site's conda module
  conda create -n chandas python=3.11 -y
  conda activate chandas

  # For Hopper (H200 / H100 / GH200):
  pip install torch --index-url https://download.pytorch.org/whl/cu126
  # For Blackwell (B200 / B100 — requires CUDA 12.8+):
  pip install torch --index-url https://download.pytorch.org/whl/cu128

Then check available CUDA modules on your cluster with:
  module spider CUDA

And fill in <ACCOUNT_NAME>, <PARTITION_NAME>, and (optionally) CUDA_MODULE in:
  slurm/run_h200_suite.sbatch
  slurm/run_blackwell_suite.sbatch
==============================================================================
EOF
