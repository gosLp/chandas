# Chandas Labs — Seed Investor Pitch Deck Companion & Speaker Notes

**PowerPoint Deck:** [`pitch/Chandas_Pitch_Deck.pptx`](file:///home/users/pratheekps/experiment/compiler/VCORE/pitch/Chandas_Pitch_Deck.pptx) (12 slides, 16:9 widescreen, dark-tech executive styling, built via [`pitch/build_pitch_deck.py`](file:///home/users/pratheekps/experiment/compiler/VCORE/pitch/build_pitch_deck.py)).

---

## Slide-by-Slide Narrative & Talking Points

### Slide 1 — Cover: The Resource-Aware GPU Compiler
- **Headline:** *Unlocking 30–44% Stranded AI Inference Capacity.*
- **4 Hero Metrics (all measured on real A100 / 4× A100 NV4 / GH200 / 4× H200 NVL NV6 silicon):**
  - **1.89×** Faster on 4× H200 NVL (`NV6`) TP=4 (`2.40 ms` at `B=1`, `6,316 GB/s` agg; `1.81×–1.89×` vs. CuTe Graphs, `1.73×–1.80×` vs. Static Mega; 72 NVLink AllReduces = `0.15 ms`!)
  - **1.44×** Combined GPU Efficiency (A100 SM/L2 prefill+decode co-execution = 30.6% fewer GPUs vs. disaggregation)
  - **1.22×** Faster Than vLLM TP=4 (`5.43 ms` vs. `6.61 ms` on real 4× A100 `NV4`; `5.5×–10.7×` vs. cuBLAS on H200 MoE)
  - **1.57%** Zero-Shot H200 Regret (`1.60%` mean oracle regret across 30 real A100+GH200+H200 regimes vs. `16.7%–42.8%` for every fixed strategy)

### Slide 2 — The Problem: 30–63% of Paid GPU Silicon Runs Idle
- Inference spend now dominates AI compute, yet modern LLM serving has become wildly dynamic: Sparse MoE routing skew (`3×–8×`), TP=4/8 sharded decode, ragged KV caches, and mixed prefill+decode bursts.
- Real measurements on A100: vLLM TP=4 runs at **37% of HBM floor** (`6.61 ms` vs. `2.43 ms`); co-locating prefill+decode collapses decode TPOT by **5.1×–11.7×** (`71.7 ms` MPS, `159 ms` vLLM); static megakernels (Mirage MPK) waste **37.9%** worker time + 12/108 scheduler SMs and suffer a **20.7×** steeper KV slope.

### Slide 3 — Why Existing Stacks Fail
- **Serving Engines (vLLM / SGLang):** Treat kernels as black boxes; cannot hoist cross-edge weights or isolate L2/SMs.
- **Kernel Compilers (Triton / CUTLASS / CuTe):** Optimize one op at a time; zero cross-edge sync or multi-tenant resource model.
- **Static Megakernels (Mirage MPK / Hazy):** Rigid shapes, spin-polling scheduler SMs, stall under MoE skew & long context.
- **Disaggregation (DistServe / Splitwise):** Solves SLO interference only by capping GPU efficiency at `<= 1.00×` and adding KV transfer overhead.

### Slide 4 — Our Breakthrough: Chandas IR
- Four typed IR primitives—`ResourceVector`, `SkewProfile`, `DepEdge` (7-mode lowering), and `CoSchedulePlan`—governed by a single zero-autotuning mechanistic cost model that compiles directly down to NVIDIA CuTe TensorCores.

### Slide 5 — Competitive Moat & Differentiation
- **Key message for VCs:** *We do NOT compete with NVIDIA CuTe/CUTLASS, VDCores, or vLLM—we complete them.* VDCores (He et al., UCSD/Cornell) decouples async memory/compute $\mu$ops *inside* async pipelines, and CUDA Green Contexts slice SMs without L2 isolation; Chandas sits one level above, owning the cross-boundary, skew-aware, and SM+L2 co-execution compiler layer nobody else models.

### Slide 6 — Real-Silicon Proof #1: Sparse MoE (A100, GH200 & H200 NVL)
- **H200 NVL (`sm_90`, 7-column shootout vs. `@triton.autotune`, 63/63 rows verified finite `rel_l2_err <= 3.32e-3`):** `5.15×–11.57×` faster than PyTorch+cuBLAS+Graphs, up to `1.18×` vs. controlled static CuTe megakernels, beats Hopper hardware PDL across all `B >= 8`, and reaches **`99%` of autotuned Triton** on skewed `B=8` MoE (`2.72 vs. 2.70 ms` at `s=1.2`; `2.37 vs. 2.35 ms` at `s=1.8`) while still using Ampere `SM80` MMA atoms!
- **A100:** `3.62×–5.88×` faster than PyTorch+cuBLAS+CUDA Graphs, `1.03×–1.09×` faster than static CuTe megakernels, and `95%–98%` of hand-tuned Triton 3.8.0 (`865–1,151 GB/s`, `rel_l2_err <= 1.65e-3`).
- **GH200 (`sm_90`, `PDL=1`):** Beats `CuTe+Graph`, Hopper hardware `CuTe+PDL` (up to `1.18×`), and `CuTe+Mega` (up to `1.27×`) in 8/9 regimes, hitting `2,625 GB/s`.

### Slide 7 — Real-Silicon Proof #2: Multi-GPU NVLink TP=4 (4× A100 NV4 & 4× H200 NV6)
- Isolated 72 bf16 NVLink AllReduces at just `0.57–0.65 ms` on 4× A100 (`NV4`) and **`0.15–0.22 ms`** on 4× H200 NVL (`NV6`)—exposing **TP-induced SM under-occupancy** as the dominant multi-GPU bottleneck.
- **4× A100 `NV4`:** **`5.43 ms`** at `B=1` (`1.22×` faster than vLLM `6.61 ms`, `1.37×` vs. CuTe Graphs) and **`5.92 ms`** at `B=16` (`1.11×` vs. vLLM, `1.18×` vs. Mega).
- **4× H200 NVL `NV6`:** **`2.40 ms`** at `B=1` (**`6,316 GB/s`** agg., **`1.81×`** vs. Graph, **`1.80×`** vs. Mega), **`2.54 ms`** at `B=8` (**`1.89×`** vs. Graph), **`2.72 ms`** at `B=16` (**`1.85×`** vs. Graph, **`1.73×`** vs. Mega) — proving the structural Hopper/Blackwell tailwind as SM counts scale!

### Slide 8 — Real-Silicon Proof #3: Spatial Prefill + Decode Co-Execution vs. NVIDIA CUDA Green Contexts
- **Our biggest commercial wedge:** Combining streaming `cp.async.cg` Decode + N-major L2-swizzled `cp.async.ca` Prefill (`8×` L2 weight reuse) inside one unified CuTe grid achieves **`1.440×` combined GPU efficiency on A100** (`30.6%` fewer GPUs vs. disaggregation, `24.3%` fewer vs. MPS `1.09×`, `3.2×` lower TPOT than MPS).
- **Head-to-head vs. native NVIDIA CUDA Green Contexts (`cuGreenCtxCreate`) on H200 NVL:** Hardware SM slicing alone (`cuda_green_ctx_naive`, M-major prefill) collapses to **`0.890×–0.978×`** at 55/45 and 30/70 (worse than disaggregation!). Adding Chandas's N-major L2 swizzle inside Green Contexts improves every split (+2.8 to +4.4 pts), and Chandas's unified spatial grid reaches **`1.166×`** at 50/50 (**+27.6 pts** vs. naive Green Contexts!) and **`7.98 ms`** TPOT (`1.180×`, **29% faster** than 2-stream graphs `10.32 ms`) at 75/25 SLO.

### Slide 9 — Unit Economics & Customer ROI
- Grounded directly in `bench/serving_roi.py` at standard cloud GPU rates (`A100=$1.65/hr`, `GH200=$3.40/hr`, `H200=$3.99/hr`):
  - **100k tok/s 4× H200 TP=4 fleet (`SLO <= 3.0 ms`):** saves **76 H200s = $2.66M/yr (-45.2%)** vs. CuTe Graphs and **68 H200s = $2.38M/yr (-42.5%)** vs. Static Mega!
  - **1,000-A100 mixed fleet:** saves **306 A100s = $4.42M/yr** vs. disaggregation (**223 A100s = $3.22M/yr** vs. MPS).
  - **100k tok/s 4× A100 TP=4 fleet:** saves **20 A100s = $289k/yr** vs. vLLM (`68 A100s = $983k/yr` vs. CuTe Graphs).
  - Stacking MoE/TP speedups with spatial co-execution yields **35–50% lower $/1M output tokens**.

### Slide 10 — Business Model & GTM
- **Phase 1 (Months 1–12):** Drop-in Chandas Compiler Plugin for vLLM/SGLang (`$150–$250/GPU/mo` license or 20% gain-share of verified GPU savings).
- **Phase 2 (Months 12–24):** High-margin Chandas Inference Cloud running on wholesale bare-metal H200/B200 capacity, undercutting serverless API competitors while earning 45–60% software-like gross margins.

### Slide 11 — Execution Roadmap
- **Done Today:** Verified A100, 4× A100 NV4, GH200, and **4× H200 NVL NV6** silicon + **22/22 automated validation tests**.
- **Next 6 Months:** Hopper `WGMMA/TMA` + Blackwell `tcgen05` (FP8/FP4), native CUDA Green Contexts, 8-GPU TP=8/EP=8, drop-in vLLM plugin, OSDI/ASPLOS publication.
- **Months 6–12:** 3–5 enterprise design partners ($1M–$2M ARR).
- **Months 12–24:** Chandas Serving Cloud ($8M–$15M ARR run-rate).

### Slide 12 — The Ask
- **Raising $5M Seed** (18-month runway): 65% GPU compiler/CUTLASS engineers, 20% H200/Blackwell compute cluster, 15% design-partner GTM & cloud alpha.
