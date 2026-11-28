#!/bin/bash
# ==============================================================================
# Chandas Full Real-Silicon Benchmark Suite — Blackwell B200/B100 NVLink (sm_100)
# ==============================================================================
# Before submitting:
#   1. Run `bash slurm/setup_login_node.sh` once on the login node (fetches CuTe headers).
#   2. Replace <ACCOUNT_NAME> and <PARTITION_NAME> below (or pass -A / -p to sbatch).
#   3. Blackwell sm_100 native compilation requires CUDA 12.8+ (falls back to sm_90 PTX if older).
#   4. Change --gres=gpu:4 to --gres=gpu:8 to automatically run BOTH TP=4 and TP=8!
#
# Submit:
#   sbatch -A <ACCOUNT_NAME> -p <PARTITION_NAME> slurm/run_blackwell_suite.sbatch
# ==============================================================================
#SBATCH --job-name=chandas-b200
#SBATCH --account=<ACCOUNT_NAME>
#SBATCH --partition=<PARTITION_NAME>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:4
#SBATCH --gres-flags=enforce-binding
#SBATCH --time=02:00:00
#SBATCH --output=logs/chandas-b200-%j.out
#SBATCH --error=logs/chandas-b200-%j.err

set -euo pipefail
mkdir -p logs

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"

# Clean environment and load CUDA 12.8+ (override CUDA_MODULE with your cluster's Blackwell CUDA module)
if command -v module >/dev/null 2>&1; then
  module reset || true
fi
export CUDA_MODULE="${CUDA_MODULE:-}"   # e.g., CUDA/12.8.1 or CUDA/12.9.0
# Optional: point VPY at a conda env with PyTorch cu128 + Triton for full 7-column MoE shootout
# export VPY="$HOME/miniconda3/envs/chandas/bin/python"

source "$ROOT/bench/common_env.sh"
chandas_load_cuda
export CUTLASS_INC="$(chandas_find_cutlass "$ROOT")"

# Inspect Blackwell GPU & NVLink 5 topology
echo "=================================================================="
echo "Host: $(hostname -s) | Job: ${SLURM_JOB_ID:-local} | Date: $(date -Is)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvcc --version | tail -2
nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv
nvidia-smi topo -m
nvidia-smi nvlink -s || true
echo "=================================================================="

N_GPUS="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
ALL_DEVS="${CUDA_VISIBLE_DEVICES:-}"
FIRST_DEV="${ALL_DEVS%%,*}"
[ -z "$FIRST_DEV" ] && FIRST_DEV="0"
STAMP="${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"

# ------------------------------------------------------------------------------
# [1/4] Boundary & Irregularity Sweep (Uniform + Skew 10%:4x) on 1x Blackwell
# ------------------------------------------------------------------------------
echo "=== [1/4] Boundary microbenchmark (Blackwell uniform & skew 10:4) ==="
CUDA_VISIBLE_DEVICES="$FIRST_DEV" OUT="$ROOT/results/boundary-B200-uniform-$STAMP" \
  bash "$ROOT/bench/boundary/run.sh"
CUDA_VISIBLE_DEVICES="$FIRST_DEV" OUT="$ROOT/results/boundary-B200-skew10x4-$STAMP" \
  bash "$ROOT/bench/boundary/run.sh" -skew 10:4

# ------------------------------------------------------------------------------
# [2/4] SOTA CuTe MoE Shootout (PDL=1 + PyTorch/cuBLAS + Triton if VPY found)
# ------------------------------------------------------------------------------
echo "=== [2/4] SOTA CuTe TensorCore MoE Shootout (Blackwell, PDL=1) ==="
CUDA_VISIBLE_DEVICES="$FIRST_DEV" TARGET=b200 OUT="$ROOT/results/shootout-cute-B200-$STAMP" \
  bash "$ROOT/bench/moe_codegen/run_cute_shootout.sh"

# ------------------------------------------------------------------------------
# [3/4] SM/L2-Partitioned Prefill + Decode Co-Execution (1x Blackwell)
# ------------------------------------------------------------------------------
echo "=== [3/4] Spatial SM/L2 Prefill + Decode Co-Execution (Blackwell) ==="
CUDA_VISIBLE_DEVICES="$FIRST_DEV" TARGET=b200 OUT="$ROOT/results/cosched-B200-$STAMP" \
  bash "$ROOT/bench/cosched/run_cosched.sh"

# ------------------------------------------------------------------------------
# [4/4] Multi-GPU NVLink 5 TP=4 (and TP=8 if 8 GPUs allocated!) Qwen3-8B Decode
# ------------------------------------------------------------------------------
if [ "$N_GPUS" -ge 4 ]; then
  echo "=== [4/4] 4-GPU NVLink 5 TP=4 Qwen3-8B Decode (4x Blackwell) ==="
  TP=4 TARGET=b200 OUT="$ROOT/results/tp4-overlap-B200-$STAMP" \
    bash "$ROOT/bench/tp4_overlap/run_tp4.sh"
fi
if [ "$N_GPUS" -ge 8 ]; then
  echo "=== [4b/4] 8-GPU NVLink 5 TP=8 Qwen3-8B Decode (8x Blackwell) ==="
  TP=8 TARGET=b200 OUT="$ROOT/results/tp8-overlap-B200-$STAMP" \
    bash "$ROOT/bench/tp4_overlap/run_tp4.sh"
fi

echo "=== ALL BLACKWELL BENCHMARKS COMPLETE (results/*-B200*-$STAMP) ==="
