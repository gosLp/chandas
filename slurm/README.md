# Running Chandas on Multi-GPU H200 & Blackwell (B200/B100) Slurm Nodes

All four experiment suites (**Boundary & Skew**, **CuTe TensorCore MoE + PDL Shootout**, **SM/L2 Prefill+Decode Co-Execution**, and **NVLink TP=4 / TP=8 Decode**) can be executed in a single Slurm batch job.

## 1. One-Time Login Node Setup (Fetches CuTe Headers)

Compute nodes often lack outbound internet access. Run once on the login node:

```bash
bash slurm/setup_login_node.sh
```

This shallow-clones NVIDIA CUTLASS 3.x headers (`include/cute/tensor.hpp`) into `third_party/cutlass/`.

*(Optional, for cuBLAS & Triton MoE comparison columns)*: create a conda environment with PyTorch (`cu126` for Hopper H200, `cu128` for Blackwell B200) and export `VPY=/path/to/env/bin/python` inside your sbatch script.

## 2. Check Your Cluster's CUDA Module & Submit

Check available CUDA toolkits (`CUDA 12.8+` recommended for native Blackwell `sm_100`; scripts automatically fall back to `sm_90` PTX if only CUDA 12.6 is available):

```bash
module spider CUDA
```

Submit without hardcoding private partition/account names in git:

```bash
# 4-GPU H200 NVLink suite (pass --gres=gpu:8 to automatically run BOTH TP=4 and TP=8)
sbatch -A <YOUR_ACCOUNT> -p <YOUR_H200_PARTITION> slurm/run_h200_suite.sbatch

# 4-GPU Blackwell (B200/B100) NVLink 5 suite (pass --gres=gpu:8 for TP=4 + TP=8)
sbatch -A <YOUR_ACCOUNT> -p <YOUR_BLACKWELL_PARTITION> slurm/run_blackwell_suite.sbatch
```

You can also pass `CUDA_MODULE` and `VPY` at submission time:

```bash
sbatch -A <YOUR_ACCOUNT> -p <YOUR_PARTITION> --gres=gpu:8 \
  --export=ALL,CUDA_MODULE=CUDA/12.8.0,VPY=$HOME/miniconda3/envs/chandas/bin/python \
  slurm/run_blackwell_suite.sbatch
```

## 3. NVLink Verification

Each Slurm script automatically requests `--nodes=1` and `--gres-flags=enforce-binding` (ensuring CPU/NUMA locality to allocated GPUs inside a single NVLink/NVSwitch node) and logs `nvidia-smi topo -m` and `nvidia-smi nvlink -s` alongside every `tp4`/`tp8` run.
