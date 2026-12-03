# Chandas

**A Resource- and Skew-Aware Execution IR for Dynamic GPU Workloads.**

Named after *Chandas* (*छन्दस्*), the Vedic science of meter and rhythmic timing bounds, **Chandas** is a GPU execution compiler and IR that carries **hardware resource vectors, runtime irregularity/skew, first-class execution boundaries, and spatial SM/L2 partitions**—not only dataflow dependence.

## Layout

- `slurm/` — Single-job Slurm batch templates (`run_h200_suite.sbatch`, `run_blackwell_suite.sbatch`), login-node CuTe setup (`setup_login_node.sh`), and multi-GPU NVLink guide (`README.md`).
- `paper/` — H200/Blackwell experiment checklist (`B100_H200_CHECKLIST.md`; unpublished `.tex`/`.pdf` manuscripts are excluded from git via `.gitignore`).
- `pitch/` — Seed investor pitch deck (`Chandas_Pitch_Deck.pptx`, builder `build_pitch_deck.py`, speaker notes `Chandas_Pitch_Deck.md`).
- `docs/research_direction.md` — Research thesis, real-silicon empirical synthesis (A100, GH200, and 4× H200 NVL), IR specification, related-work positioning (including VDCores and CUDA Green Contexts), and paper roadmap.
- `chandas/` — Executable Python prototype (standard library only) of the Chandas IR (`ir.py`), hardware specs (`hardware.py`), mechanistic cost & resource model (`cost.py`), hybrid boundary/co-scheduling optimizer (`optimizer.py`), LLM workload builders (`workloads.py`), **Chandas-to-CUDA & Chandas-to-CuTe TensorCore backends** (`codegen.py`, `codegen_cute.py`), and **Serving Cloud $/1M-token Economics Engine** (`economics.py`).
- `tests/` — Unit tests (`test_chandas_ir.py`), **30-regime real-silicon boundary validation (A100 + GH200 + zero-shot H200 NVL)** (`test_empirical_validation.py`), **MoE CUDA validation** (`test_moe_validation.py`), **SOTA CuTe shootout + economics validation** (`test_cute_and_economics.py`), and **Phase 3 real-silicon validation (GH200 PDL, 4× A100 NV4 & 4× H200 NV6 TP=4, H200 7-col MoE, A100+GH200+H200 Co-Scheduling)** (`test_phase3_validation.py`).
- `bench/moe_codegen/` — End-to-end Chandas IR $\to$ CUDA/CuTe compiler drivers (`compile_moe.py`, `run_moe.sh`, `run_cute_shootout.sh`, `shootout_baselines.py`, `summarize_shootout.py`) and serving ROI calculator (`bench/serving_roi.py`).
- `bench/tp4_overlap/` — Real 4-GPU / 8-GPU NVLink (`NV4` / `NV6`) TP=4/TP=8 Qwen3-8B CuTe TensorCore engine (`chandas_tp4.cu`, `run_tp4.sh`).
- `bench/cosched/` — Real SM- & L2-partitioned Prefill+Decode CuTe co-execution engine (`chandas_cosched.cu`, `run_cosched.sh`).
- `bench/boundary/` — Portable CUDA dependency-edge & irregularity microbenchmark (`bmb.cu`, `run.sh`, `boundary.sbatch`, `analyze.py`). Supports `launch`, `graph`, Hopper/Blackwell `pdl`/`graph_pdl`, persistent `mega`, static/adaptive cross-edge weight prefetch (`mega_pf64k`, `mega_pf_adapt`), dynamic fine-grained work-stealing (`mega_steal`, `mega_steal_pf`), and rotating per-layer skew injection (`-skew PCT:MULT`).
- `bench/*.py`, `bench/run_*.sh` — Serving and megakernel measurements (vLLM, MPS, Mirage MPK on Qwen3-8B), plus `analyze_mpk_len.py` and `chandas_demo.py`.
- `results/` — Measured runs on `athena` (4× A100-SXM4-40GB, `sm_80`), `hopper1` (GH200-480GB, `sm_90`), and `mercury` (4× H200 NVL 141 GB, `sm_90`, full-mesh `NV6`, CUDA 13.2).

## Quick Start (Tests & Optimizer Demo)

Standard library only (Python 3.6+):

```bash
python3 tests/test_chandas_ir.py -v
python3 tests/test_empirical_validation.py -v
python3 tests/test_moe_validation.py -v
python3 tests/test_cute_and_economics.py -v
python3 tests/test_phase3_validation.py -v
python3 bench/chandas_demo.py
python3 bench/serving_roi.py
python3 bench/analyze_mpk_len.py results/2026-11-21-athena-mpk
```

### 3. SOTA TensorCore MoE Shootout (`chandas/codegen_cute.py` — Real CuTe `SM80_16x8x16` + `ldmatrix` + 3-Stage `cp.async`)

Lowered directly from Chandas IR to **NVIDIA CuTe** (`SM80_16x8x16_F32BF16BF16F32_TN` + `SM75_U32x4_LDSM_N` + `Swizzle<3,3,3>` + 3-stage `SM80_CP_ASYNC_CACHEGLOBAL`, 100 regs, 0 spills, 2 CTAs/SM) and benchmarked apples-to-apples against **PyTorch 2.14 + NVIDIA cuBLAS + CUDA Graph** and **Triton 3.8.0 Fused MoE + CUDA Graph** on dedicated **A100-SXM4-40GB** (`results/shootout-cute-A100/summary.txt`):

| Batch | Zipf $s$ | cuBLAS+Graph | Triton 3.8+Graph | CuTe+Graph | CuTe+Mega | **`Chandas-CuTe`** | vs. cuBLAS | vs. Mega | vs. Triton |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.2 | 9.69 ms (239G) | 2.57 ms (900G) | 2.88 ms (804G) | 2.79 ms (831G) | **2.67 ms (866G)** | **3.62×** | **1.04×** | 0.96× |
| 8 | 0.0 | 48.99 ms (204G) | 8.50 ms (1177G) | 9.14 ms (1095G) | 9.03 ms (1108G) | **8.69 ms (1151G)** | **5.63×** | **1.04×** | 0.98× |
| 8 | 1.2 | 35.39 ms (204G) | 6.40 ms (1128G) | 7.16 ms (1008G) | 7.06 ms (1023G) | **6.55 ms (1102G)** | **5.40×** | **1.08×** | 0.98× |
| 16 | 1.2 | 49.95 ms (197G) | 8.58 ms (1144G) | 9.42 ms (1043G) | 9.36 ms (1049G) | **9.03 ms (1088G)** | **5.53×** | **1.04×** | 0.95× |
| 16 | 1.8 | 38.68 ms (196G) | 6.78 ms (1119G) | 7.75 ms (979G) | 7.67 ms (989G) | **7.16 ms (1059G)** | **5.40×** | **1.07×** | 0.95× |

On dedicated **GH200-480GB (`sm_90`, `PDL=1`, `results/shootout-cute-GH200-fast/summary.txt`)**, `Chandas-CuTe` beats **every baseline**—including Hopper hardware **`CuTe+PDL`** and **`CuTe+Mega`**—in **8/9 regimes** (`max rel_l2_err = 1.02e-3`):

| Batch | Zipf $s$ | CuTe+Graph | Hopper `CuTe+PDL` | CuTe+Mega | CuTe+Steal | **`Chandas-CuTe`** | vs. Mega | vs. Hopper PDL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0 | 1.56 ms (1482G) | 1.52 ms (1522G) | 1.64 ms (1408G) | 1.36 ms (1698G) | **1.29 ms (1792G)** | **1.27×** | **1.18×** |
| 8 | 0.0 | 3.97 ms (2519G) | 3.96 ms (2529G) | 4.10 ms (2439G) | 3.87 ms (2588G) | **3.81 ms (2625G)** | **1.08×** | **1.04×** |
| 8 | 1.2 | 3.25 ms (2225G) | 3.23 ms (2236G) | 3.36 ms (2150G) | 3.08 ms (2348G) | **3.02 ms (2390G)** | **1.11×** | **1.07×** |
| 8 | 1.8 | 2.79 ms (2046G) | 2.77 ms (2060G) | 2.86 ms (1998G) | 2.58 ms (2216G) | **2.52 ms (2270G)** | **1.14×** | **1.10×** |
| 16 | 1.2 | 4.15 ms (2366G) | 4.18 ms (2349G) | 4.30 ms (2286G) | 3.99 ms (2458G) | **3.94 ms (2492G)** | **1.09×** | **1.06×** |
| 16 | 1.8 | 3.53 ms (2145G) | 3.58 ms (2120G) | 3.65 ms (2076G) | 3.35 ms (2264G) | **3.31 ms (2291G)** | **1.10×** | **1.08×** |

*(At uniform `B=16, zipf=0.0`, `CuTe+Graph` [4.80 ms, 2772G] beats flat stealing [5.10 ms], confirming the IR's skew-aware uniform crossover.)*

On dedicated **H200 NVL (141 GB, `sm_90`, CUDA 13.2, `results/shootout-cute-H200-v2-20261202-224601/summary.txt`)**, full 7-backend shootout against **`@triton.autotune`** (`63/63` rows verified finite: CuTe `rel_l2_err <= 2.18e-3`, Triton `<= 3.32e-3`):

| Batch | Zipf $s$ | cuBLAS+Graph | Triton (autotuned) | Hopper `CuTe+PDL` | `CuTe+Mega` (ablation) | **`Chandas-CuTe`** | vs. cuBLAS | vs. Mega | vs. Triton |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.0 | 39.66 ms | 3.31 ms | 3.56 ms | 3.81 ms | **3.68 ms (2718G)** | **10.77×** | **1.03×** | 0.90× |
| 8 | 1.2 | 28.38 ms | 2.70 ms | 2.95 ms | 3.22 ms | **2.72 ms (2657G)** | **10.44×** | **1.18×** | **0.99×** |
| 8 | 1.8 | 22.28 ms | 2.35 ms | 2.57 ms | 2.80 ms | **2.37 ms (2411G)** | **9.40×** | **1.18×** | **0.99×** |
| 16 | 0.0 | 53.45 ms | 4.11 ms | 4.68 ms | 4.78 ms | **4.62 ms (2881G)** | **11.57×** | **1.03×** | 0.89× |
| 16 | 1.2 | 39.56 ms | 3.38 ms | 3.74 ms | 4.02 ms | **3.83 ms (2567G)** | **10.34×** | **1.05×** | 0.88× |
| 16 | 1.8 | 30.57 ms | 2.76 ms | 3.24 ms | 3.46 ms | **3.01 ms (2515G)** | **10.14×** | **1.15×** | 0.92× |

*(Upgrading `chandas/codegen_cute.py` to Hopper `CTAS_PER_SM=3`, `SPLIT_K=8`, L1-cached `__ldg`, and zero-atomic LPT compaction lifted `Chandas-CuTe` to **`99%` of autotuned Triton** on skewed `B=8` H200 MoE while still using Ampere `SM80` MMA atoms; at `B=1`, 264-block `CTAS_PER_SM=2` beat Triton at `1.47 vs. 1.48 ms` and `CuTe+Graph` hits `1.31 vs. 1.34 ms`.)*

### 4. Real 4× A100 (`NV4`) & 4× H200 NVL (`NV6`) TP=4 Qwen3-8B (`bench/tp4_overlap/chandas_tp4.cu`)

Exact 36-layer, 15.14 GB Qwen3-8B TP=4 decode on both 4× A100-SXM4 (`NV4`, `results/tp4-overlap-A100/tp4.jsonl`) and 4× H200 NVL (`NV6`, `results/tp4-overlap-H200-20261202-215134/tp4.jsonl`). Isolating `tp4_chandas_nocomm` proved 72 bf16 NVLink AllReduces cost only **0.57–0.65 ms** on 4× A100 and just **0.15–0.22 ms** on 4× H200 `NV6`, whereas TP-induced SM under-occupancy dominates—widening Chandas's speedup from `1.37×` on 108-SM A100 to **`1.89×`** on 132-SM H200:

| Cluster (Batch) | vLLM TP=4 | `tp4_graph_sync` | `tp4_mega_nosplit` | **`tp4_chandas_splitk`** | NoComm | Agg. BW | vs. Graph | vs. Mega |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4× A100 (`B=1`) | 6.61 ms | 7.44 ms | 6.13 ms | **5.43 ms** | 4.78 ms | **2,787 GB/s** | **1.37×** | **1.13×** |
| 4× A100 (`B=8`) | — | 7.71 ms | 6.50 ms | **5.71 ms** | 5.07 ms | **2,649 GB/s** | **1.35×** | **1.14×** |
| 4× A100 (`B=16`) | 6.59 ms | 7.99 ms | 6.99 ms | **5.92 ms** | 5.35 ms | **2,558 GB/s** | **1.35×** | **1.18×** |
| **4× H200 (`B=1`)** | — | 4.33 ms | 4.31 ms | **2.40 ms** | 2.25 ms | **6,316 GB/s** | **1.81×** | **1.80×** |
| **4× H200 (`B=8`)** | — | 4.80 ms | 4.52 ms | **2.54 ms** | 2.36 ms | **5,952 GB/s** | **1.89×** | **1.78×** |
| **4× H200 (`B=16`)** | — | 5.03 ms | 4.72 ms | **2.72 ms** | 2.50 ms | **5,560 GB/s** | **1.85×** | **1.73×** |

### 5. Real SM- & L2-Partitioned Prefill + Decode Co-Execution (`bench/cosched/chandas_cosched.cu`)

Streaming `cp.async.cg` Decode (15.10 GB Qwen3-8B) + N-major L2-swizzled `cp.async.ca` Prefill (`M=512`, 8× L2 weight reuse) inside one unified 2-CTA/SM CuTe grid (`results/cosched-A100/cosched.jsonl`, `results/cosched-GH200/cosched.jsonl`, `results/cosched-H200-20261202-215134/cosched.jsonl`):

| GPU & Mode | SM Split (Dec/Pre) | Decode TPOT | Decode Frac | Prefill Frac | **Combined Eff.** |
|---|---:|---:|---:|---:|---:|
| A100 vLLM Chunked Prefill (meas.) | shared | 46.0–159.2 ms | — | — | 1.05× |
| A100 CUDA MPS Uncontrolled (meas.) | shared | 71.7 ms | — | — | 1.09× |
| A100 2-Stream CUDA Graphs | 100 / 100 | 19.01 ms | 0.738 | 0.598 | 1.336× |
| **A100 `chandas_spatial` (50/50)** | **54 / 54 SMs** | **22.40 ms** | **0.626** | **0.814** | **1.440×** |
| GH200 2-Stream CUDA Graphs | 100 / 100 | 9.74 ms | 0.665 | 0.582 | 1.247× |
| **GH200 `chandas_spatial` (75/25 SLO)** | **99 / 33 SMs** | **7.60 ms** | **0.851** | **0.306** | **1.158×** |
| H200 2-Stream CUDA Graphs | 100 / 100 | 10.32 ms | 0.657 | 0.623 | 1.280× |
| H200 `cuda_green_ctx_naive` (HW SM only) | 72 / 60 SMs | 14.87 ms | 0.456 | 0.434 | 0.890× |
| H200 `cuda_green_ctx_swizzle` (+ L2 swiz) | 72 / 60 SMs | 13.75 ms | 0.494 | 0.440 | 0.934× |
| **H200 `chandas_spatial` (50/50)** | **66 / 66 SMs** | **14.67 ms** | **0.463** | **0.704** | **1.166×** |
| H200 `cuda_green_ctx_naive` (79/21 SLO) | 104 / 28 SMs | 7.39 ms | 0.919 | 0.186 | 1.105× |
| **H200 `chandas_spatial` (75/25 SLO)** | **99 / 33 SMs** | **7.98 ms** | **0.851** | **0.329** | **1.180×** |

*(Controlled scalar-bf16 MoE ablation also archived in `results/moe-A100-phase2/summary.txt` [1.46×–3.93× vs. Graph, 1.28×–3.21× vs. Mega] and `results/moe-GH200-phase2/summary.txt` [with `sm_90` PDL].)*

## Key Real-Silicon Results

### 1. Boundary & Dynamic Irregularity Benchmark (`bench/boundary/bmb.cu`)

Cost of one dependency edge in microseconds over `nodep`, across **A100-40GB (`sm_80`)** and **GH200-480GB (`sm_90`, `PDL=1`)** under uniform (`skew=0`) and dynamic irregular (`skew=10%:4x`) workloads:

| Variant | A100 Uniform (17 / 67 / 268 MB) | A100 Skew 10:4 (17 / 67 / 268 MB) | GH200 Uniform (17 / 67 / 268 MB) | GH200 Skew 10:4 (17 / 67 / 268 MB) |
|---|---|---|---|---|
| `graph` | 5.13 / 7.75 / 10.83 | 12.53 / 38.92 / 123.53 | 2.31 / 5.07 / 10.47 | 7.19 / 22.03 / 82.21 |
| `graph_pdl` (`sm_90`) | — | — | 1.18 / 4.01 / 9.37 | 6.01 / 20.83 / 81.28 |
| `mega` | 3.68 / 5.62 / 9.13 | 9.04 / 26.49 / 82.70 | 1.06 / 3.18 / 6.26 | 4.78 / 16.29 / 62.65 |
| `mega_pf64k` | **0.58** / 4.46 / 7.66 | 8.48 / 25.10 / 82.14 | **0.44** / **1.63** / 3.89 | 4.46 / 15.98 / 61.07 |
| `mega_pf_adapt128` | 2.11 / **3.73** / **6.09** | **4.92** / 26.44 / 83.67 | 0.92 / 2.26 / **3.87** | **3.71** / 14.50 / 59.39 |
| `mega_steal_pf` | 8.51 / 6.06 / 23.17 | 9.16 / **6.21** / **22.83** | 8.74 / 8.54 / 5.18 | 8.47 / **7.46** / **5.84** |

### 2. Chandas Optimizer Validation Across All 30 Real-Silicon Regimes (Including Zero-Shot H200 NVL)

Across `{A100, GH200, unseen H200 NVL} × {uniform, skew 10:4} × {K=2048..8192}`, Chandas's mechanistic cost model automatically predicts the architecture-shifting crossover between adaptive wait-loop prefetch and dynamic work-stealing (`K=2944` on A100 vs. `K=4096` on GH200 and H200) with **zero recalibration on H200 NVL**:

- **Chandas (auto, 30 regimes):** **1.60% mean regret** (`1.57%` zero-shot on H200 NVL, `0.00%` on 4/5 skewed H200 regimes; `13.54%` max) vs. per-regime silicon oracle
- Best fixed strategy (`mega_pf_adapt`): 16.71% mean regret (84.76% max)
- Fixed `mega_steal_pf`: 25.41% mean regret (130.26% max)
- Fixed `graph`: 37.05% mean regret (113.97% max)

### Running the Boundary Benchmark on Another Cluster

From the repository root:

```bash
sbatch -A <allocation> -p <gpu partition> bench/boundary/boundary.sbatch
# Or locally on GPU 0 (add -skew 10:4 for irregular workload testing):
bench/boundary/run.sh
bench/boundary/run.sh -skew 10:4
```

Output goes to `results/boundary-<gpu>-<host>-<jobid>/` (`summary.txt`, `bmb.jsonl`, `env.txt`). Every variant except `nodep` must report `checksum = ok`.

## Serving and Megakernel Measurements (athena, Qwen3-8B, A100-40GB)

| script | measures | results |
|---|---|---|
| `run_athena.sh`, `analyze.py` | eager PyTorch step breakdown; vLLM decode and prefill at 1, 2, 4 GPUs | `2026-11-20-athena-bubblemap` |
| `run_mix.sh` | prefill and decode sharing one GPU inside vLLM | `2026-11-20-athena-phase-mix` |
| `run_pair.sh`, `analyze_pair.py`, `parse_trace.py` | two servers on one GPU (time slicing, MPS); per-kernel step profile | `2026-11-21-athena-pair` |
| `run_mpk.sh`, `mpk_profile_wrap.py`, `mpk_trace.py`, `analyze_mpk_len.py` | Mirage MPK decode step, per-task timeline, and marginal length-scaling analysis | `2026-11-21-athena-mpk` |
