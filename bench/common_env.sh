#!/bin/bash
# Shared Slurm/HPC environment helper for Chandas GPU benchmarks.
# Handles EasyBuild/Lmod uppercase & lowercase CUDA modules, Slurm cgroups GPU queries,
# CUTLASS/CuTe header discovery, and Blackwell (sm_100) / Hopper (sm_90) / Ampere (sm_80) detection.

chandas_load_cuda() {
  if ! command -v nvcc >/dev/null 2>&1; then
    for init in /usr/share/Modules/init/bash /etc/profile.d/modules.sh /etc/profile.d/lmod.sh \
                /usr/share/lmod/lmod/init/bash /etc/profile.d/z00_lmod.sh; do
      [ -f "$init" ] && source "$init" >/dev/null 2>&1 && break
    done
    # Try explicit override first, then modern CUDA 12.8+ (required for Blackwell sm_100),
    # supporting both EasyBuild uppercase (CUDA/...) and lowercase (cuda/...) naming.
    for m in ${CUDA_MODULE:-} \
             CUDA/12.8.1 CUDA/12.8.0 CUDA/12.8 CUDA/12.9.0 CUDA/12.9 CUDA/12.6.3 CUDA/12.6.0 CUDA/12.6 \
             cuda/12.8.1 cuda/12.8 cuda/12.9 cuda/12.6 \
             CUDA cuda cudatoolkit; do
      if module load "$m" >/dev/null 2>&1 && command -v nvcc >/dev/null 2>&1; then
        break
      fi
    done
  fi
  if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found. Run 'module spider CUDA' and export CUDA_MODULE=<module>." >&2
    return 1
  fi
}

chandas_find_cutlass() {
  local root="$1"
  if [ -n "${CUTLASS_INC:-}" ] && [ -f "$CUTLASS_INC/cute/tensor.hpp" ]; then
    echo "$CUTLASS_INC"; return 0
  fi
  for cand in \
      "$root/third_party/cutlass/include" \
      "$root/third_party/mirage-upstream/deps/cutlass/include" \
      "/usr/local/include" \
      "/opt/cutlass/include"; do
    if [ -f "$cand/cute/tensor.hpp" ]; then
      echo "$cand"; return 0
    fi
  done
  echo "ERROR: CUTLASS/CuTe headers (cute/tensor.hpp) not found." >&2
  echo "       Run 'bash slurm/setup_login_node.sh' on the login node, or export CUTLASS_INC=/path/to/cutlass/include." >&2
  return 1
}

chandas_find_python() {
  for cand in "${PY:-}" "$(command -v python3 2>/dev/null)" /usr/bin/python3 "$(command -v python 2>/dev/null)"; do
    if [ -n "$cand" ] && [ -x "$cand" ] && "$cand" -c 'import sys' >/dev/null 2>&1; then
      echo "$cand"; return 0
    fi
  done
  echo "ERROR: No working python3 interpreter found." >&2
  return 1
}

chandas_find_torch_python() {
  for cand in \
      "${VPY:-}" \
      "${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}" \
      "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" \
      "$HOME/miniconda3/envs/chandas/bin/python" \
      "$HOME/miniconda3/envs/vcore-vllm/bin/python" \
      "$(command -v python3 2>/dev/null)"; do
    if [ -n "$cand" ] && [ -x "$cand" ] && "$cand" -c 'import torch, triton' >/dev/null 2>&1; then
      echo "$cand"; return 0
    fi
  done
  echo ""
  return 0
}

# Safe GPU query under Slurm cgroups (where CUDA_VISIBLE_DEVICES may be a UUID or remapped index).
chandas_query_gpu() {
  local field="$1"
  local val=""
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    local first="${CUDA_VISIBLE_DEVICES%%,*}"
    val="$(nvidia-smi -i "$first" --query-gpu="$field" --format=csv,noheader 2>/dev/null | head -1)"
  fi
  if [ -z "$val" ]; then
    val="$(nvidia-smi --query-gpu="$field" --format=csv,noheader 2>/dev/null | head -1)"
  fi
  echo "$val"
}

chandas_detect_target() {
  local gpu_name="$1"
  local capn="$2"
  case "$gpu_name" in
    *B200*|*B100*|*GB200*|*Blackwell*) echo "b200" ;;
    *H200*) echo "h200" ;;
    *GH200*) echo "gh200" ;;
    *H100*) echo "h200" ;;
    *)
      if [ "$capn" -ge 100 ]; then echo "b200"
      elif [ "$capn" -ge 90 ]; then echo "gh200"
      else echo "a100"
      fi ;;
  esac
}
