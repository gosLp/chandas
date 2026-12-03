// Option B (v2): Real SM- & L2-Partitioned Prefill + Decode Co-Execution Engine (Chandas CoSchedulePlan)
//
// v2 Architectural Upgrades (from real A100 & GH200 profiling):
//   1. Realistic Qwen3-8B projection width N_DEC = 12288 (192 tiles of BN_D=64, 150 matrices = 15.10 GB/step)
//      + CTAS_PER_SM = 2 (216 blks A100, 264 blks GH200) -> eliminates the 64-tile wave-quantization cliff!
//   2. N-major L2 tile swizzle for Prefill (`ni = rem / mt, mi = rem - ni * mt`): all 8 M-tiles of M=512
//      reuse the EXACT SAME W column slice back-to-back in L2 cache -> cuts Prefill HBM BW by 8x!
//   3. Strict streaming `cp.async.cg` for Decode vs L2-reusing `cp.async.ca` for Prefill inside one unified
//      spatially partitioned CuTe grid, compared directly against solo baselines and 2-stream CUDA Graphs.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
#define HAS_GREEN_CTX 1
#else
#define HAS_GREEN_CTX 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace cute;

#define K_DIM 4096
#define N_DEC 12288           // Exact Qwen3-8B FFN width (12288 x 4096 x 2B = 100.66 MB/mat, 192 BN=64 tiles!)
#define DEC_MATS_PER_STEP 150 // 150 * 100.66 MB = 15.10 GB exact Qwen3-8B weight read!
#define DEC_POOL 12           // 12 * 100.66 MB = 1.21 GB (>24x L2 cache)
#define DEC_M 16

#define PRE_M 512
#define PRE_N 4096
#define PRE_K 4096
#define PRE_POOL 16           // 16 * 33.55 MB = 537 MB distinct prefill weight matrices

#define THREADS 128
#define CTAS_PER_SM 2         // 2 CTAs/SM -> 98 KB/SM (< 164 KB A100 / 228 KB GH200), hides HBM & L2 latency!
#define BM_D 16
#define BN_D 64
#define BM_P 64
#define BN_P 64
#define BK 64
#define STAGES 3

#define CK(x)                                                                  \
  do {                                                                         \
    cudaError_t e_ = (x);                                                      \
    if (e_ != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),      \
              __FILE__, __LINE__);                                             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

struct SmemCo {
  union {
    struct {
      alignas(128) bfloat16_t sA[STAGES][BM_D * BK];
      alignas(128) bfloat16_t sB[STAGES][BN_D * BK];
    } dec;
    struct {
      alignas(128) bfloat16_t sA[STAGES][BM_P * BK];
      alignas(128) bfloat16_t sB[STAGES][BN_P * BK];
    } pre;
  };
};

using MMA_Op_t = cute::SM80_16x8x16_F32BF16BF16F32_TN;
using TiledMMA_Dec = decltype(make_tiled_mma(
    MMA_Atom<MMA_Op_t>{}, Layout<Shape<_1, _4, _1>>{}, Tile<Int<BM_D>, Int<BN_D>, _16>{}));
using TiledMMA_Pre = decltype(make_tiled_mma(
    MMA_Atom<MMA_Op_t>{}, Layout<Shape<_2, _2, _1>>{}, Tile<Int<BM_P>, Int<BN_P>, _16>{}));

using SmemA_Dec = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<BM_D>, Int<BK>>, Stride<Int<BK>, _1>>{}));
using SmemB_Dec = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<BN_D>, Int<BK>>, Stride<Int<BK>, _1>>{}));
using SmemA_Pre = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<BM_P>, Int<BK>>, Stride<Int<BK>, _1>>{}));
using SmemB_Pre = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<BN_P>, Int<BK>>, Stride<Int<BK>, _1>>{}));

// Decode: CACHEGLOBAL streaming (minimal L2 footprint!)
using CopyB_Dec = decltype(make_tiled_copy(
    Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, bfloat16_t>{},
    Layout<Shape<_16, _8>, Stride<_8, _1>>{}, Layout<Shape<_1, _8>>{}));
// Prefill: CACHEALWAYS L2-reusing across all 8 M-tiles per N-column slice!
using CopyAB_Pre = decltype(make_tiled_copy(
    Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, bfloat16_t>{},
    Layout<Shape<_16, _8>, Stride<_8, _1>>{}, Layout<Shape<_1, _8>>{}));

using S2RA_Dec = decltype(make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, bfloat16_t>{}, TiledMMA_Dec{}));
using S2RB_Dec = decltype(make_tiled_copy_B(Copy_Atom<SM75_U32x4_LDSM_N, bfloat16_t>{}, TiledMMA_Dec{}));
using S2RA_Pre = decltype(make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, bfloat16_t>{}, TiledMMA_Pre{}));
using S2RB_Pre = decltype(make_tiled_copy_B(Copy_Atom<SM75_U32x4_LDSM_N, bfloat16_t>{}, TiledMMA_Pre{}));

__global__ void k_init_bf16(bfloat16_t *W, size_t n, unsigned seed, float scale) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n; i += stride) {
    unsigned h = (unsigned)(i * 2654435761u) ^ seed;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    W[i] = bfloat16_t(((float)h * (1.0f / 4294967296.0f) * 2.0f - 1.0f) * scale);
  }
}

__device__ __forceinline__ void dec_tile(
    const bfloat16_t *X, const bfloat16_t *W, bfloat16_t *Y, int row, SmemCo &smem) {
  TiledMMA_Dec mma;
  CopyB_Dec cb;
  S2RA_Dec sa; S2RB_Dec sb;
  auto tm = mma.get_slice(threadIdx.x);
  auto tcb = cb.get_slice(threadIdx.x);
  auto tsa = sa.get_slice(threadIdx.x);
  auto tsb = sb.get_slice(threadIdx.x);
  auto tCcC = tm.partition_C(make_identity_tensor(make_shape(Int<BM_D>{}, Int<BN_D>{})));
  auto tCrC = partition_fragment_C(mma, Shape<Int<BM_D>, Int<BN_D>>{});
  clear(tCrC);

  const int k_tiles = K_DIM / BK;
  for (int st = 0; st < STAGES - 1; ++st) {
    auto gB = make_tensor(make_gmem_ptr(W + (size_t)row * K_DIM + st * BK),
                          make_layout(make_shape(Int<BN_D>{}, Int<BK>{}), make_stride(Int<K_DIM>{}, Int<1>{})));
    auto sB = make_tensor(make_smem_ptr(smem.dec.sB[st]), SmemB_Dec{});
    copy(cb, tcb.partition_S(gB), tcb.partition_D(sB));
    auto sA = make_tensor(make_smem_ptr(smem.dec.sA[st]), SmemA_Dec{});
    auto sAv = recast<uint128_t>(sA);
    int m = threadIdx.x >> 3, c8 = threadIdx.x & 7;
    uint4 u = __ldg(reinterpret_cast<const uint4 *>(X + m * K_DIM + st * BK) + c8);
    sAv(m, c8) = *reinterpret_cast<const uint128_t *>(&u);
    cp_async_fence();
  }
  #pragma unroll 1
  for (int kt = 0; kt < k_tiles; ++kt) {
    int cur = kt % STAGES;
    if (kt + 1 < k_tiles) cp_async_wait<1>(); else cp_async_wait<0>();
    __syncthreads();
    auto sA = make_tensor(make_smem_ptr(smem.dec.sA[cur]), SmemA_Dec{});
    auto sB = make_tensor(make_smem_ptr(smem.dec.sB[cur]), SmemB_Dec{});
    auto tCsA = tsa.partition_S(sA); auto tCsB = tsb.partition_S(sB);
    auto tCrA = tm.partition_fragment_A(sA); auto tCrB = tm.partition_fragment_B(sB);
    auto tCrAv = tsa.retile_D(tCrA); auto tCrBv = tsb.retile_D(tCrB);
    #pragma unroll
    for (int kb = 0; kb < size<2>(tCrA); ++kb) {
      copy(sa, tCsA(_, _, kb), tCrAv(_, _, kb));
      copy(sb, tCsB(_, _, kb), tCrBv(_, _, kb));
      gemm(mma, tCrA(_, _, kb), tCrB(_, _, kb), tCrC);
    }
    int nxt = kt + (STAGES - 1);
    if (nxt < k_tiles) {
      int nst = nxt % STAGES;
      auto gB = make_tensor(make_gmem_ptr(W + (size_t)row * K_DIM + nxt * BK),
                            make_layout(make_shape(Int<BN_D>{}, Int<BK>{}), make_stride(Int<K_DIM>{}, Int<1>{})));
      auto sBn = make_tensor(make_smem_ptr(smem.dec.sB[nst]), SmemB_Dec{});
      copy(cb, tcb.partition_S(gB), tcb.partition_D(sBn));
      auto sAn = make_tensor(make_smem_ptr(smem.dec.sA[nst]), SmemA_Dec{});
      auto sAv = recast<uint128_t>(sAn);
      int m = threadIdx.x >> 3, c8 = threadIdx.x & 7;
      uint4 u = __ldg(reinterpret_cast<const uint4 *>(X + m * K_DIM + nxt * BK) + c8);
      sAv(m, c8) = *reinterpret_cast<const uint128_t *>(&u);
      cp_async_fence();
    }
  }
  #pragma unroll
  for (int i = 0; i < size(tCrC); ++i) {
    int m = get<0>(tCcC(i)), n = get<1>(tCcC(i));
    int out_col = (row + n) % K_DIM;
    Y[m * K_DIM + out_col] = bfloat16_t(tCrC(i));
  }
}

__device__ __forceinline__ void pre_tile(
    const bfloat16_t *A, const bfloat16_t *B, bfloat16_t *C, int m0, int n0, SmemCo &smem) {
  TiledMMA_Pre mma;
  CopyAB_Pre cab;
  S2RA_Pre sa; S2RB_Pre sb;
  auto tm = mma.get_slice(threadIdx.x);
  auto tcab = cab.get_slice(threadIdx.x);
  auto tsa = sa.get_slice(threadIdx.x);
  auto tsb = sb.get_slice(threadIdx.x);
  auto tCcC = tm.partition_C(make_identity_tensor(make_shape(Int<BM_P>{}, Int<BN_P>{})));
  auto tCrC = partition_fragment_C(mma, Shape<Int<BM_P>, Int<BN_P>>{});
  clear(tCrC);

  const int k_tiles = PRE_K / BK;
  for (int st = 0; st < STAGES - 1; ++st) {
    auto gA = make_tensor(make_gmem_ptr(A + (size_t)m0 * PRE_K + st * BK),
                          make_layout(make_shape(Int<BM_P>{}, Int<BK>{}), make_stride(Int<PRE_K>{}, Int<1>{})));
    auto gB = make_tensor(make_gmem_ptr(B + (size_t)n0 * PRE_K + st * BK),
                          make_layout(make_shape(Int<BN_P>{}, Int<BK>{}), make_stride(Int<PRE_K>{}, Int<1>{})));
    auto sA = make_tensor(make_smem_ptr(smem.pre.sA[st]), SmemA_Pre{});
    auto sB = make_tensor(make_smem_ptr(smem.pre.sB[st]), SmemB_Pre{});
    copy(cab, tcab.partition_S(gA), tcab.partition_D(sA));
    copy(cab, tcab.partition_S(gB), tcab.partition_D(sB));
    cp_async_fence();
  }
  #pragma unroll 1
  for (int kt = 0; kt < k_tiles; ++kt) {
    int cur = kt % STAGES;
    if (kt + 1 < k_tiles) cp_async_wait<1>(); else cp_async_wait<0>();
    __syncthreads();
    auto sA = make_tensor(make_smem_ptr(smem.pre.sA[cur]), SmemA_Pre{});
    auto sB = make_tensor(make_smem_ptr(smem.pre.sB[cur]), SmemB_Pre{});
    auto tCsA = tsa.partition_S(sA); auto tCsB = tsb.partition_S(sB);
    auto tCrA = tm.partition_fragment_A(sA); auto tCrB = tm.partition_fragment_B(sB);
    auto tCrAv = tsa.retile_D(tCrA); auto tCrBv = tsb.retile_D(tCrB);
    #pragma unroll
    for (int kb = 0; kb < size<2>(tCrA); ++kb) {
      copy(sa, tCsA(_, _, kb), tCrAv(_, _, kb));
      copy(sb, tCsB(_, _, kb), tCrBv(_, _, kb));
      gemm(mma, tCrA(_, _, kb), tCrB(_, _, kb), tCrC);
    }
    int nxt = kt + (STAGES - 1);
    if (nxt < k_tiles) {
      int nst = nxt % STAGES;
      auto gA = make_tensor(make_gmem_ptr(A + (size_t)m0 * PRE_K + nxt * BK),
                            make_layout(make_shape(Int<BM_P>{}, Int<BK>{}), make_stride(Int<PRE_K>{}, Int<1>{})));
      auto gB = make_tensor(make_gmem_ptr(B + (size_t)n0 * PRE_K + nxt * BK),
                            make_layout(make_shape(Int<BN_P>{}, Int<BK>{}), make_stride(Int<PRE_K>{}, Int<1>{})));
      auto sAn = make_tensor(make_smem_ptr(smem.pre.sA[nst]), SmemA_Pre{});
      auto sBn = make_tensor(make_smem_ptr(smem.pre.sB[nst]), SmemB_Pre{});
      copy(cab, tcab.partition_S(gA), tcab.partition_D(sAn));
      copy(cab, tcab.partition_S(gB), tcab.partition_D(sBn));
      cp_async_fence();
    }
  }
  #pragma unroll
  for (int i = 0; i < size(tCrC); ++i) {
    int m = get<0>(tCcC(i)), n = get<1>(tCcC(i));
    C[(m0 + m) * PRE_N + n0 + n] = bfloat16_t(tCrC(i));
  }
}

__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t;
}

__global__ __launch_bounds__(THREADS, CTAS_PER_SM) void k_decode_mat(
    const bfloat16_t *xin, const bfloat16_t *W, bfloat16_t *xout) {
  extern __shared__ char sr[]; SmemCo &smem = *reinterpret_cast<SmemCo *>(sr);
  int t = blockIdx.x;
  if (t < N_DEC / BN_D) dec_tile(xin, W, xout, t * BN_D, smem);
}

__global__ __launch_bounds__(THREADS, CTAS_PER_SM) void k_prefill_gemm(
    const bfloat16_t *A, const bfloat16_t *W, bfloat16_t *C) {
  extern __shared__ char sr[]; SmemCo &smem = *reinterpret_cast<SmemCo *>(sr);
  const int mt = PRE_M / BM_P;  // 8
  int idx = blockIdx.x;
  // N-major L2 swizzle: 8 consecutive blocks share the exact same 512 KB W column slice in L2!
  int ni = idx / mt, mi = idx - ni * mt;
  pre_tile(A, W, C, mi * BM_P, ni * BN_P, smem);
}

__global__ __launch_bounds__(THREADS, CTAS_PER_SM) void k_decode_step(
    bfloat16_t *const *Wpool, bfloat16_t *x0, bfloat16_t *x1, int *bars, int *tile_qs, int n_mats) {
  extern __shared__ char sr[]; SmemCo &smem = *reinterpret_cast<SmemCo *>(sr);
  __shared__ int sh_t;
  int B = gridDim.x;
  const int nt = N_DEC / BN_D;  // 192 tiles
  for (int m = 0; m < n_mats; ++m) {
    if (m > 0) {
      if (threadIdx.x == 0) { volatile int *c = bars + (m - 1); while (*c < B) {} }
      __syncthreads();
    }
    bfloat16_t *xin = (m & 1) ? x1 : x0;
    bfloat16_t *xout = (m & 1) ? x0 : x1;
    const bfloat16_t *W = Wpool[m % DEC_POOL];
    while (true) {
      if (threadIdx.x == 0) sh_t = atomicAdd(tile_qs + m, 1);
      __syncthreads();
      if (sh_t >= nt) break;
      dec_tile(xin, W, xout, sh_t * BN_D, smem);
    }
    __syncthreads(); __threadfence();
    if (threadIdx.x == 0) atomicAdd(bars + m, 1);
  }
}

__global__ __launch_bounds__(THREADS, CTAS_PER_SM) void k_prefill_work(
    const bfloat16_t *A, bfloat16_t *const *Wpool, bfloat16_t *C, int n_gemms) {
  extern __shared__ char sr[]; SmemCo &smem = *reinterpret_cast<SmemCo *>(sr);
  int b = blockIdx.x, B = gridDim.x;
  const int mt = PRE_M / BM_P;   // 8
  const int nt = PRE_N / BN_P;   // 64
  const int tiles_per_gemm = mt * nt;
  const int total_tiles = n_gemms * tiles_per_gemm;
  for (int idx = b; idx < total_tiles; idx += B) {
    int g = idx / tiles_per_gemm;
    int rem = idx - g * tiles_per_gemm;
    int ni = rem / mt, mi = rem - ni * mt;  // N-major L2 swizzle!
    pre_tile(A, Wpool[g % PRE_POOL], C, mi * BM_P, ni * BN_P, smem);
  }
}

// Persistent multi-step decode kernel for Green Contexts (identical work & timing to Chandas decode partition!)
__global__ __launch_bounds__(THREADS, CTAS_PER_SM) void k_decode_multistep_gc(
    bfloat16_t *const *dWpool, bfloat16_t *dx0, bfloat16_t *dx1,
    int *dec_bars, int *dec_qs, int dec_steps, int n_mats_per_step,
    int *stop_flag, unsigned long long *dec_step_ns) {
  extern __shared__ char sr[]; SmemCo &smem = *reinterpret_cast<SmemCo *>(sr);
  __shared__ int sh_t;
  int b = blockIdx.x, B = gridDim.x;
  const int nt = N_DEC / BN_D;
  for (int step = 0; step < dec_steps; ++step) {
    unsigned long long t0 = 0;
    if (b == 0 && threadIdx.x == 0) t0 = gtime();
    for (int m = 0; m < n_mats_per_step; ++m) {
      int bid = step * n_mats_per_step + m;
      if (bid > 0) {
        if (threadIdx.x == 0) { volatile int *c = dec_bars + (bid - 1); while (*c < B) {} }
        __syncthreads();
      }
      bfloat16_t *xin = (m & 1) ? dx1 : dx0;
      bfloat16_t *xout = (m & 1) ? dx0 : dx1;
      const bfloat16_t *W = dWpool[m % DEC_POOL];
      while (true) {
        if (threadIdx.x == 0) sh_t = atomicAdd(dec_qs + bid, 1);
        __syncthreads();
        if (sh_t >= nt) break;
        dec_tile(xin, W, xout, sh_t * BN_D, smem);
      }
      __syncthreads(); __threadfence();
      if (threadIdx.x == 0) atomicAdd(dec_bars + bid, 1);
    }
    if (b == 0 && threadIdx.x == 0) {
      volatile int *c = dec_bars + (step + 1) * n_mats_per_step - 1;
      while (*c < B) {}
      dec_step_ns[step] = gtime() - t0;
    }
  }
  if (b == 0 && threadIdx.x == 0) atomicExch(stop_flag, 1);
}

// Persistent prefill kernel for Green Contexts: supports both M-major (naive SM-only) & N-major (L2 swizzled)!
__global__ __launch_bounds__(THREADS, CTAS_PER_SM) void k_prefill_until_stop_gc(
    const bfloat16_t *pA, bfloat16_t *const *pWpool, bfloat16_t *pC,
    int *pre_tile_q, int *stop_flag, unsigned long long *pre_tiles_done, int n_major_swizzle) {
  extern __shared__ char sr[]; SmemCo &smem = *reinterpret_cast<SmemCo *>(sr);
  __shared__ int sh_t;
  const int mt = PRE_M / BM_P;   // 8
  const int nt = PRE_N / BN_P;   // 64
  const int tiles_per_gemm = mt * nt;
  unsigned long long local_done = 0;
  while (true) {
    if (threadIdx.x == 0) {
      volatile int *sf = stop_flag;
      if (*sf) sh_t = -1;
      else sh_t = atomicAdd(pre_tile_q, 1);
    }
    __syncthreads();
    int idx = sh_t;
    if (idx < 0) break;
    int g = (idx / tiles_per_gemm) % PRE_POOL;
    int rem = idx % tiles_per_gemm;
    int mi, ni;
    if (n_major_swizzle) { ni = rem / mt; mi = rem - ni * mt; }
    else { mi = rem / nt; ni = rem - mi * nt; }  // Naive M-major: sweeps all 33.5 MB W before reuse!
    pre_tile(pA, pWpool[g], pC, mi * BM_P, ni * BN_P, smem);
    local_done++;
  }
  if (threadIdx.x == 0) atomicAdd(pre_tiles_done, local_done);
}

// Chandas Spatial Co-Execution Kernel (2 CTAs/SM, dynamic decode stealing, N-major L2-swizzled prefill!)
__global__ __launch_bounds__(THREADS, CTAS_PER_SM) void k_chandas_cosched(
    bfloat16_t *const *dWpool, bfloat16_t *dx0, bfloat16_t *dx1, int *dec_bars, int *dec_qs,
    const bfloat16_t *pA, bfloat16_t *const *pWpool, bfloat16_t *pC,
    int dec_blocks, int dec_steps, int n_mats_per_step,
    int *pre_tile_q, int *stop_flag,
    unsigned long long *dec_step_ns, unsigned long long *pre_tiles_done) {
  extern __shared__ char sr[]; SmemCo &smem = *reinterpret_cast<SmemCo *>(sr);
  __shared__ int sh_t;
  int b = blockIdx.x;

  if (b < dec_blocks) {
    // ---- DECODE PARTITION (HBM-BW priority, streaming cp.async.cg, smooth dynamic tile queue!) ----
    const int nt = N_DEC / BN_D;  // 192 tiles
    for (int step = 0; step < dec_steps; ++step) {
      unsigned long long t0 = 0;
      if (b == 0 && threadIdx.x == 0) t0 = gtime();
      for (int m = 0; m < n_mats_per_step; ++m) {
        int bid = step * n_mats_per_step + m;
        if (bid > 0) {
          if (threadIdx.x == 0) { volatile int *c = dec_bars + (bid - 1); while (*c < dec_blocks) {} }
          __syncthreads();
        }
        bfloat16_t *xin = (m & 1) ? dx1 : dx0;
        bfloat16_t *xout = (m & 1) ? dx0 : dx1;
        const bfloat16_t *W = dWpool[m % DEC_POOL];
        while (true) {
          if (threadIdx.x == 0) sh_t = atomicAdd(dec_qs + bid, 1);
          __syncthreads();
          if (sh_t >= nt) break;
          dec_tile(xin, W, xout, sh_t * BN_D, smem);
        }
        __syncthreads(); __threadfence();
        if (threadIdx.x == 0) atomicAdd(dec_bars + bid, 1);
      }
      if (b == 0 && threadIdx.x == 0) {
        volatile int *c = dec_bars + (step + 1) * n_mats_per_step - 1;
        while (*c < dec_blocks) {}
        dec_step_ns[step] = gtime() - t0;
      }
    }
    if (b == 0 && threadIdx.x == 0) atomicExch(stop_flag, 1);
  } else {
    // ---- PREFILL PARTITION (TensorCore-bound, N-major L2-swizzled cp.async.ca -> 8x L2 weight reuse!) ----
    const int mt = PRE_M / BM_P;   // 8
    const int nt = PRE_N / BN_P;   // 64
    const int tiles_per_gemm = mt * nt;
    unsigned long long local_done = 0;
    while (true) {
      if (threadIdx.x == 0) {
        volatile int *sf = stop_flag;
        if (*sf) sh_t = -1;
        else sh_t = atomicAdd(pre_tile_q, 1);
      }
      __syncthreads();
      int idx = sh_t;
      if (idx < 0) break;
      int g = (idx / tiles_per_gemm) % PRE_POOL;
      int rem = idx % tiles_per_gemm;
      // N-major: consecutive blocks grab mi=0..7 of the SAME N-column -> 8x L2 hit rate on W!
      int ni = rem / mt, mi = rem - ni * mt;
      pre_tile(pA, pWpool[g], pC, mi * BM_P, ni * BN_P, smem);
      local_done++;
    }
    if (threadIdx.x == 0) atomicAdd(pre_tiles_done, local_done);
  }
}

static double now_ms() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  int B = prop.multiProcessorCount * CTAS_PER_SM;
  int smem_bytes = (int)sizeof(SmemCo);
  CK(cudaFuncSetAttribute(k_decode_mat, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  CK(cudaFuncSetAttribute(k_prefill_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  CK(cudaFuncSetAttribute(k_decode_step, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  CK(cudaFuncSetAttribute(k_prefill_work, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  CK(cudaFuncSetAttribute(k_decode_multistep_gc, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  CK(cudaFuncSetAttribute(k_prefill_until_stop_gc, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  CK(cudaFuncSetAttribute(k_chandas_cosched, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));

  fprintf(stderr, "Chandas Co-Schedule v2 on %s (sm_%d%d, %d SMs x %d CTAs = %d blks, smem=%d B)\n",
          prop.name, prop.major, prop.minor, prop.multiProcessorCount, CTAS_PER_SM, B, smem_bytes);

  std::vector<bfloat16_t *> hdW(DEC_POOL), hpW(PRE_POOL);
  for (int p = 0; p < DEC_POOL; ++p) {
    CK(cudaMalloc(&hdW[p], (size_t)N_DEC * K_DIM * 2));
    k_init_bf16<<<1024, 256>>>(hdW[p], (size_t)N_DEC * K_DIM, 1000u + p * 17, 0.02f);
  }
  for (int p = 0; p < PRE_POOL; ++p) {
    CK(cudaMalloc(&hpW[p], (size_t)PRE_N * PRE_K * 2));
    k_init_bf16<<<1024, 256>>>(hpW[p], (size_t)PRE_N * PRE_K, 5000u + p * 31, 0.02f);
  }
  bfloat16_t **dW, **pW;
  CK(cudaMalloc(&dW, DEC_POOL * sizeof(bfloat16_t *)));
  CK(cudaMemcpy(dW, hdW.data(), DEC_POOL * sizeof(bfloat16_t *), cudaMemcpyHostToDevice));
  CK(cudaMalloc(&pW, PRE_POOL * sizeof(bfloat16_t *)));
  CK(cudaMemcpy(pW, hpW.data(), PRE_POOL * sizeof(bfloat16_t *), cudaMemcpyHostToDevice));

  bfloat16_t *dx0, *dx1, *pA, *pC;
  CK(cudaMalloc(&dx0, DEC_M * K_DIM * 2));
  CK(cudaMalloc(&dx1, DEC_M * K_DIM * 2));
  CK(cudaMalloc(&pA, (size_t)PRE_M * PRE_K * 2));
  CK(cudaMalloc(&pC, (size_t)PRE_M * PRE_N * 2));
  k_init_bf16<<<256, 256>>>(dx0, DEC_M * K_DIM, 42u, 0.5f);
  k_init_bf16<<<1024, 256>>>(pA, (size_t)PRE_M * PRE_K, 99u, 0.5f);

  const int dec_steps = 8;
  int *dec_bars, *dec_qs, *pre_tile_q, *stop_flag;
  unsigned long long *dec_step_ns, *pre_tiles_done;
  CK(cudaMalloc(&dec_bars, (size_t)dec_steps * DEC_MATS_PER_STEP * sizeof(int)));
  CK(cudaMalloc(&dec_qs, (size_t)dec_steps * DEC_MATS_PER_STEP * sizeof(int)));
  CK(cudaMalloc(&pre_tile_q, sizeof(int)));
  CK(cudaMalloc(&stop_flag, sizeof(int)));
  CK(cudaMalloc(&dec_step_ns, dec_steps * sizeof(unsigned long long)));
  CK(cudaMalloc(&pre_tiles_done, sizeof(unsigned long long)));

  cudaStream_t s0, s1;
  CK(cudaStreamCreate(&s0)); CK(cudaStreamCreate(&s1));
  CK(cudaDeviceSynchronize());

  // 1. Solo Decode baseline (15.10 GB / step)
  std::vector<double> d_solo;
  for (int r = -2; r < 10; ++r) {
    CK(cudaMemsetAsync(dec_bars, 0, DEC_MATS_PER_STEP * sizeof(int), s0));
    CK(cudaMemsetAsync(dec_qs, 0, DEC_MATS_PER_STEP * sizeof(int), s0));
    CK(cudaStreamSynchronize(s0));
    double t0 = now_ms();
    k_decode_step<<<B, THREADS, smem_bytes, s0>>>(dW, dx0, dx1, dec_bars, dec_qs, DEC_MATS_PER_STEP);
    CK(cudaStreamSynchronize(s0));
    if (r >= 0) d_solo.push_back(now_ms() - t0);
  }
  std::sort(d_solo.begin(), d_solo.end());
  double solo_dec_ms = d_solo[d_solo.size() / 2];
  double dec_gbps = (DEC_MATS_PER_STEP * (double)N_DEC * K_DIM * 2.0 / 1e9) / (solo_dec_ms / 1e3);

  // 2. Solo Prefill baseline (n_gemms=64, 512 tiles each)
  const int pre_gemms = 64;
  const int tiles_per_gemm = (PRE_M / BM_P) * (PRE_N / BN_P);
  std::vector<double> p_solo;
  for (int r = -2; r < 10; ++r) {
    double t0 = now_ms();
    k_prefill_work<<<B, THREADS, smem_bytes, s0>>>(pA, pW, pC, pre_gemms);
    CK(cudaStreamSynchronize(s0));
    if (r >= 0) p_solo.push_back(now_ms() - t0);
  }
  std::sort(p_solo.begin(), p_solo.end());
  double solo_pre_ms = p_solo[p_solo.size() / 2];
  double solo_pre_tiles_per_ms = (double)(pre_gemms * tiles_per_gemm) / solo_pre_ms;
  double pre_tflops = ((double)pre_gemms * 2.0 * PRE_M * PRE_N * PRE_K / 1e12) / (solo_pre_ms / 1e3);

  printf("{\"gpu\": \"%s\", \"mode\": \"solo_baselines\", \"solo_dec_ms\": %.3f, \"solo_dec_gbps\": %.1f, "
         "\"solo_pre_tflops\": %.1f, \"solo_pre_tiles_per_ms\": %.1f}\n",
         prop.name, solo_dec_ms, dec_gbps, pre_tflops, solo_pre_tiles_per_ms);

  // 3. Uncontrolled concurrent streams (realistic 2-stream CUDA Graphs competing blindly for SMs & L2)
  cudaGraph_t gd, gp;
  cudaGraphExec_t ged, gep;
  CK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeGlobal));
  for (int m = 0; m < DEC_MATS_PER_STEP; ++m) {
    k_decode_mat<<<N_DEC / BN_D, THREADS, smem_bytes, s0>>>(
        (m & 1) ? dx1 : dx0, hdW[m % DEC_POOL], (m & 1) ? dx0 : dx1);
  }
  CK(cudaStreamEndCapture(s0, &gd));
  CK(cudaGraphInstantiate(&ged, gd, 0));
  CK(cudaGraphDestroy(gd));

  CK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeGlobal));
  for (int g = 0; g < pre_gemms; ++g) {
    k_prefill_gemm<<<tiles_per_gemm, THREADS, smem_bytes, s1>>>(pA, hpW[g % PRE_POOL], pC);
  }
  CK(cudaStreamEndCapture(s1, &gp));
  CK(cudaGraphInstantiate(&gep, gp, 0));
  CK(cudaGraphDestroy(gp));

  std::vector<double> cs_dec, cs_pre;
  for (int r = -1; r < 6; ++r) {
    CK(cudaDeviceSynchronize());
    double t0 = now_ms();
    CK(cudaGraphLaunch(ged, s0));
    CK(cudaGraphLaunch(gep, s1));
    CK(cudaStreamSynchronize(s0));
    double td = now_ms() - t0;
    CK(cudaStreamSynchronize(s1));
    double tp = now_ms() - t0;
    if (r >= 0) { cs_dec.push_back(td); cs_pre.push_back(tp); }
  }
  CK(cudaGraphExecDestroy(ged)); CK(cudaGraphExecDestroy(gep));
  std::sort(cs_dec.begin(), cs_dec.end());
  std::sort(cs_pre.begin(), cs_pre.end());
  double cs_d_ms = cs_dec[cs_dec.size() / 2];
  double cs_p_ms = cs_pre[cs_pre.size() / 2];
  double cs_df = solo_dec_ms / cs_d_ms;
  double cs_pf = solo_pre_ms / cs_p_ms;
  printf("{\"gpu\": \"%s\", \"mode\": \"concurrent_streams\", \"dec_sm_frac\": 1.00, "
         "\"dec_tpot_ms\": %.3f, \"dec_frac\": %.3f, \"pre_frac\": %.3f, \"combined_eff\": %.3f}\n",
         prop.name, cs_d_ms, cs_df, cs_pf, cs_df + cs_pf);
  fflush(stdout);

  // 4. Chandas Spatial SM- & L2-Partitioned Co-Execution sweep (multiples of CTAS_PER_SM so SMs partition cleanly!)
  for (double frac : std::vector<double>{0.25, 0.35, 0.50, 0.60, 0.75}) {
    int dec_sms = std::max(1, std::min(prop.multiProcessorCount - 1, (int)round(prop.multiProcessorCount * frac)));
    int dec_b = dec_sms * CTAS_PER_SM;
    std::vector<double> step_meds, pre_rates;
    for (int r = -1; r < 5; ++r) {
      CK(cudaMemset(dec_bars, 0, (size_t)dec_steps * DEC_MATS_PER_STEP * sizeof(int)));
      CK(cudaMemset(dec_qs, 0, (size_t)dec_steps * DEC_MATS_PER_STEP * sizeof(int)));
      CK(cudaMemset(pre_tile_q, 0, sizeof(int)));
      CK(cudaMemset(stop_flag, 0, sizeof(int)));
      CK(cudaMemset(pre_tiles_done, 0, sizeof(unsigned long long)));
      double t0 = now_ms();
      k_chandas_cosched<<<B, THREADS, smem_bytes, s0>>>(
          dW, dx0, dx1, dec_bars, dec_qs, pA, pW, pC,
          dec_b, dec_steps, DEC_MATS_PER_STEP,
          pre_tile_q, stop_flag, dec_step_ns, pre_tiles_done);
      CK(cudaGetLastError());
      CK(cudaStreamSynchronize(s0));
      double wall_ms = now_ms() - t0;
      std::vector<unsigned long long> hns(dec_steps);
      unsigned long long hpt = 0;
      CK(cudaMemcpy(hns.data(), dec_step_ns, dec_steps * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(&hpt, pre_tiles_done, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
      if (r >= 0) {
        std::sort(hns.begin(), hns.end());
        step_meds.push_back((double)hns[dec_steps / 2] / 1e6);
        pre_rates.push_back((double)hpt / wall_ms);
      }
    }
    std::sort(step_meds.begin(), step_meds.end());
    std::sort(pre_rates.begin(), pre_rates.end());
    double dec_ms = step_meds[step_meds.size() / 2];
    double df = solo_dec_ms / dec_ms;
    double pf = pre_rates[pre_rates.size() / 2] / solo_pre_tiles_per_ms;
    printf("{\"gpu\": \"%s\", \"mode\": \"chandas_spatial\", \"dec_sm_frac\": %.2f, \"dec_sms\": %d, \"pre_sms\": %d, "
           "\"dec_tpot_ms\": %.3f, \"dec_frac\": %.3f, \"pre_frac\": %.3f, \"combined_eff\": %.3f}\n",
           prop.name, (double)dec_sms / prop.multiProcessorCount, dec_sms, prop.multiProcessorCount - dec_sms,
           dec_ms, df, pf, df + pf);
    fflush(stdout);
  }

#if HAS_GREEN_CTX
  // 5. Native NVIDIA CUDA Green Contexts Baseline (hardware SM slicing only vs + Chandas N-major L2 swizzle)
  {
    CUdevice cudev = 0;
    CUdevResource sm_res = {};
    if (cuDeviceGet(&cudev, 0) == CUDA_SUCCESS &&
        cuDeviceGetDevResource(cudev, &sm_res, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) {
      int max_act_dec = 0, max_act_pre = 0;
      CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_act_dec, k_decode_multistep_gc, THREADS, smem_bytes));
      CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_act_pre, k_prefill_until_stop_gc, THREADS, smem_bytes));
      int ctas_dec = std::min(CTAS_PER_SM, std::max(1, max_act_dec));
      int ctas_pre = std::min(CTAS_PER_SM, std::max(1, max_act_pre));

      for (double frac : std::vector<double>{0.25, 0.50, 0.75}) {
        unsigned int req_dec = (unsigned int)std::max(8, (int)round(prop.multiProcessorCount * frac));
        unsigned int nbGroups = 1;
        CUdevResource dec_res = {}, pre_res = {};
        CUresult sr = cuDevSmResourceSplitByCount(&dec_res, &nbGroups, &sm_res, &pre_res, 0, req_dec);
        if (sr != CUDA_SUCCESS || nbGroups < 1 || dec_res.sm.smCount == 0 || pre_res.sm.smCount == 0) {
          fprintf(stderr, "GreenCtx split skipped for frac=%.2f (err=%d)\n", frac, (int)sr);
          continue;
        }
        CUdevResourceDesc dec_desc = nullptr, pre_desc = nullptr;
        CUgreenCtx gctx_dec = nullptr, gctx_pre = nullptr;
        CUstream cs_dec = nullptr, cs_pre = nullptr;
        if (cuDevResourceGenerateDesc(&dec_desc, &dec_res, 1) != CUDA_SUCCESS ||
            cuDevResourceGenerateDesc(&pre_desc, &pre_res, 1) != CUDA_SUCCESS ||
            cuGreenCtxCreate(&gctx_dec, dec_desc, cudev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS ||
            cuGreenCtxCreate(&gctx_pre, pre_desc, cudev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS ||
            cuGreenCtxStreamCreate(&cs_dec, gctx_dec, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS ||
            cuGreenCtxStreamCreate(&cs_pre, gctx_pre, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) {
          fprintf(stderr, "GreenCtx create/stream skipped for frac=%.2f\n", frac);
          if (gctx_dec) cuGreenCtxDestroy(gctx_dec);
          if (gctx_pre) cuGreenCtxDestroy(gctx_pre);
          continue;
        }
        cudaStream_t gs_dec = reinterpret_cast<cudaStream_t>(cs_dec);
        cudaStream_t gs_pre = reinterpret_cast<cudaStream_t>(cs_pre);
        int g_dec_sms = (int)dec_res.sm.smCount;
        int g_pre_sms = (int)pre_res.sm.smCount;
        int g_dec_b = g_dec_sms * ctas_dec;
        int g_pre_b = g_pre_sms * ctas_pre;

        for (int swizzle : std::vector<int>{0, 1}) {
          std::vector<double> step_meds, pre_rates;
          for (int r = -1; r < 5; ++r) {
            CK(cudaMemset(dec_bars, 0, (size_t)dec_steps * DEC_MATS_PER_STEP * sizeof(int)));
            CK(cudaMemset(dec_qs, 0, (size_t)dec_steps * DEC_MATS_PER_STEP * sizeof(int)));
            CK(cudaMemset(pre_tile_q, 0, sizeof(int)));
            CK(cudaMemset(stop_flag, 0, sizeof(int)));
            CK(cudaMemset(pre_tiles_done, 0, sizeof(unsigned long long)));
            CK(cudaDeviceSynchronize());
            double t0 = now_ms();
            k_decode_multistep_gc<<<g_dec_b, THREADS, smem_bytes, gs_dec>>>(
                dW, dx0, dx1, dec_bars, dec_qs, dec_steps, DEC_MATS_PER_STEP, stop_flag, dec_step_ns);
            k_prefill_until_stop_gc<<<g_pre_b, THREADS, smem_bytes, gs_pre>>>(
                pA, pW, pC, pre_tile_q, stop_flag, pre_tiles_done, swizzle);
            CK(cudaStreamSynchronize(gs_dec));
            CK(cudaStreamSynchronize(gs_pre));
            double wall_ms = now_ms() - t0;
            std::vector<unsigned long long> hns(dec_steps);
            unsigned long long hpt = 0;
            CK(cudaMemcpy(hns.data(), dec_step_ns, dec_steps * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&hpt, pre_tiles_done, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            if (r >= 0) {
              std::sort(hns.begin(), hns.end());
              step_meds.push_back((double)hns[dec_steps / 2] / 1e6);
              pre_rates.push_back((double)hpt / wall_ms);
            }
          }
          std::sort(step_meds.begin(), step_meds.end());
          std::sort(pre_rates.begin(), pre_rates.end());
          double dec_ms = step_meds[step_meds.size() / 2];
          double df = solo_dec_ms / dec_ms;
          double pf = pre_rates[pre_rates.size() / 2] / solo_pre_tiles_per_ms;
          const char *mname = swizzle ? "cuda_green_ctx_swizzle" : "cuda_green_ctx_naive";
          printf("{\"gpu\": \"%s\", \"mode\": \"%s\", \"dec_sm_frac\": %.2f, \"dec_sms\": %d, \"pre_sms\": %d, "
                 "\"dec_tpot_ms\": %.3f, \"dec_frac\": %.3f, \"pre_frac\": %.3f, \"combined_eff\": %.3f}\n",
                 prop.name, mname, (double)g_dec_sms / prop.multiProcessorCount, g_dec_sms, g_pre_sms,
                 dec_ms, df, pf, df + pf);
          fflush(stdout);
        }
        cuStreamDestroy(cs_dec);
        cuStreamDestroy(cs_pre);
        cuGreenCtxDestroy(gctx_dec);
        cuGreenCtxDestroy(gctx_pre);
      }
    }
  }
#endif
  return 0;
}
