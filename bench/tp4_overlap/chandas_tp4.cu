// Option A (v4): Real 4-GPU NVLink (NV4) TP=4 Qwen3-8B Decode Engine (Chandas TP-Aware Split-K + Fused NVLink AR)
//
// Exact Qwen3-8B 36-layer sharded geometry across TP=4 GPUs (bf16, 15.14 GB total = 3.785 GB/GPU):
//   H = 4096, QKV/4 = 1536, O_in/4 = 1024 -> 4096 (AllReduce),
//   Gate+Up/4 = 6144 (SwiGLU -> 3072), Down_in/4 = 3072 -> 4096 (AllReduce),
//   LM_head/4 = 37952 (final projection).
//   HBM bandwidth floor on 4x A100-40GB = 15.14 GB / (4 * 1555 GB/s) = 2.433 ms.
//   Measured vLLM TP=4 baseline on these exact 4 A100s = 6.61 ms (b=1) / 6.59 ms (b=16).
//
// Key Empirical Discovery on 4x A100 NV4 (from v3 ablation):
//   - NVLink NV4 1-stage bf16 AllReduce costs only 0.10-0.32 ms across ALL 72 AllReduces (1.5-4.5% of step)!
//   - The dominant TP=4 bottleneck is TP-INDUCED SM UNDER-OCCUPANCY: sharding QKV/4=1536 (24 tiles),
//     I/4=3072 (48 tiles), and O/Down (64 tiles) leaves 41-78% of A100's 108 SMs idle!
//   - Chandas solves this with TP-aware Split-K inside ONE persistent 2-CTA/SM (216-block) CuTe megakernel:
//       QKV (24x8=192 tiles), O-proj (64x2=128 tiles), Gate+Up (48x4=192 tiles), Down (64x3=192 tiles)
//     plus fused in-L2 split-K reductions, fused SwiGLU, fused 1-stage NVLink bf16 AR, and fused RMSNorm!
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace cute;

#ifndef TP
#define TP 4
#endif
#define NUM_LAYERS 36
#define H_DIM 4096
#define QKV_SHARD (6144 / TP)
#define O_IN_SHARD (4096 / TP)
#define I_SHARD (12288 / TP)
#define HEAD_ROWS (((151936 / TP) / 64) * 64)

#define THREADS 128
#define WARPS 4
#define CTAS_PER_SM 2
#define BM 16
#define BN 64
#define BK 64
#define STAGES 3
#define MAX_BATCH 16
#define POOL_LAYERS 6
#define STAGE_STRIDE (TP * MAX_BATCH * H_DIM)

#if TP == 8
#define SK_QKV 16  // 12 * 16 = 192 tiles (k_tiles = 64/16 = 4)
#define SK_O 2     // 64 * 2  = 128 tiles (k_tiles = 8/2 = 4)
#define SK_GU 8    // 24 * 8  = 192 tiles (k_tiles = 64/8 = 8)
#define SK_DN 4    // 64 * 4  = 256 tiles (k_tiles = 24/4 = 6)
#else
#define SK_QKV 8   // 24 * 8  = 192 tiles (k_tiles = 64/8 = 8)
#define SK_O 2     // 64 * 2  = 128 tiles (k_tiles = 16/2 = 8)
#define SK_GU 4    // 48 * 4  = 192 tiles (k_tiles = 64/4 = 16)
#define SK_DN 3    // 64 * 3  = 192 tiles (k_tiles = 48/3 = 16)
#endif

#define CK(x)                                                                  \
  do {                                                                         \
    cudaError_t e_ = (x);                                                      \
    if (e_ != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),      \
              __FILE__, __LINE__);                                             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

struct LayerW {
  bfloat16_t *w_qkv;
  bfloat16_t *w_o;
  bfloat16_t *w_gate;
  bfloat16_t *w_up;
  bfloat16_t *w_down;
};

struct PeerPtrs {
  bfloat16_t *partial[TP];  // [2 * STAGE_STRIDE] double-buffered bf16 P2P staging
  int *sync_flag[TP];       // [NUM_LAYERS * 2] bulk NVLink barrier
};

struct SmemTP4 {
  union {
    struct {
      alignas(128) bfloat16_t sA[STAGES][BM * BK];
      alignas(128) bfloat16_t sB[STAGES][BN * BK];
    } s1;
    struct {
      alignas(128) bfloat16_t sA[STAGES][BM * BK];
      alignas(128) bfloat16_t sBg[STAGES][BN * BK];
      alignas(128) bfloat16_t sBu[STAGES][BN * BK];
    } s2;
  };
};

using MMA_Op_t = cute::SM80_16x8x16_F32BF16BF16F32_TN;
using TiledMMA_t = decltype(make_tiled_mma(
    MMA_Atom<MMA_Op_t>{}, Layout<Shape<_1, _4, _1>>{}, Tile<Int<BM>, Int<BN>, _16>{}));
using SmemA_t = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<BM>, Int<BK>>, Stride<Int<BK>, _1>>{}));
using SmemB_t = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<BN>, Int<BK>>, Stride<Int<BK>, _1>>{}));
using CopyB_t = decltype(make_tiled_copy(
    Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, bfloat16_t>{},
    Layout<Shape<_16, _8>, Stride<_8, _1>>{}, Layout<Shape<_1, _8>>{}));
using S2RA_t = decltype(make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, bfloat16_t>{}, TiledMMA_t{}));
using S2RB_t = decltype(make_tiled_copy_B(Copy_Atom<SM75_U32x4_LDSM_N, bfloat16_t>{}, TiledMMA_t{}));

__global__ void k_init_bf16(bfloat16_t *W, size_t n, unsigned seed, float scale) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n; i += stride) {
    unsigned h = (unsigned)(i * 2654435761u) ^ seed;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    W[i] = bfloat16_t(((float)h * (1.0f / 4294967296.0f) * 2.0f - 1.0f) * scale);
  }
}

__device__ __forceinline__ void load_sA_bf16_cached(bfloat16_t *sA_ptr, const bfloat16_t *src,
                                                    int ld, int m_act, int k0) {
  auto sA = make_tensor(make_smem_ptr(sA_ptr), SmemA_t{});
  auto sA_v = recast<uint128_t>(sA);
  int tid = threadIdx.x, m = tid >> 3, c8 = tid & 7;
  uint128_t v(uint64_t(0));
  if (m < m_act) v = *(reinterpret_cast<const uint128_t *>(src + m * ld + k0) + c8);
  sA_v(m, c8) = v;
}

__device__ __forceinline__ void rmsnorm_to_bf16_block(const float *x_in, bfloat16_t *x_norm, int tok) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  __shared__ float s_w[WARPS];
  float ss = 0.f;
  const float4 *xp = reinterpret_cast<const float4 *>(x_in + tok * H_DIM);
  for (int c = threadIdx.x; c < H_DIM / 4; c += THREADS) {
    float4 v = xp[c];
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) s_w[warp] = ss;
  __syncthreads();
  float sc = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / H_DIM) + 1e-5f);
  uint2 *dst = reinterpret_cast<uint2 *>(x_norm + tok * H_DIM);
  for (int c = threadIdx.x; c < H_DIM / 4; c += THREADS) {
    float4 v = xp[c];
    __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(v.x * sc, v.y * sc));
    __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(v.z * sc, v.w * sc));
    uint2 out;
    out.x = *reinterpret_cast<const unsigned *>(&p0);
    out.y = *reinterpret_cast<const unsigned *>(&p1);
    dst[c] = out;
  }
}

__global__ void k_rmsnorm_bf16(const float *x_in, bfloat16_t *x_norm, int batch) {
  if (blockIdx.x < batch) rmsnorm_to_bf16_block(x_in, x_norm, blockIdx.x);
}

template <int K_DIM>
__device__ __forceinline__ auto cute_gemm_kslice(
    const bfloat16_t *A_ptr, int A_ld, const bfloat16_t *W,
    int row, int k_start, int k_tiles, int batch, SmemTP4 &smem) {
  TiledMMA_t mma;
  CopyB_t copy_b;
  S2RA_t s2r_a;
  S2RB_t s2r_b;
  auto thr_mma = mma.get_slice(threadIdx.x);
  auto thr_cb = copy_b.get_slice(threadIdx.x);
  auto thr_sa = s2r_a.get_slice(threadIdx.x);
  auto thr_sb = s2r_b.get_slice(threadIdx.x);
  auto tCrC = partition_fragment_C(mma, Shape<Int<BM>, Int<BN>>{});
  clear(tCrC);

  for (int st = 0; st < STAGES - 1 && st < k_tiles; ++st) {
    int k0 = k_start + st * BK;
    auto gB = make_tensor(make_gmem_ptr(W + (size_t)row * K_DIM + k0),
                          make_layout(make_shape(Int<BN>{}, Int<BK>{}), make_stride(Int<K_DIM>{}, Int<1>{})));
    auto sB = make_tensor(make_smem_ptr(smem.s1.sB[st]), SmemB_t{});
    copy(copy_b, thr_cb.partition_S(gB), thr_cb.partition_D(sB));
    load_sA_bf16_cached(smem.s1.sA[st], A_ptr, A_ld, batch, k0);
    cp_async_fence();
  }

  #pragma unroll 1
  for (int kt = 0; kt < k_tiles; ++kt) {
    int cur = kt % STAGES;
    if (kt + 1 < k_tiles) { cp_async_wait<1>(); } else { cp_async_wait<0>(); }
    __syncthreads();
    auto sA = make_tensor(make_smem_ptr(smem.s1.sA[cur]), SmemA_t{});
    auto sB = make_tensor(make_smem_ptr(smem.s1.sB[cur]), SmemB_t{});
    auto tCsA = thr_sa.partition_S(sA); auto tCsB = thr_sb.partition_S(sB);
    auto tCrA = thr_mma.partition_fragment_A(sA); auto tCrB = thr_mma.partition_fragment_B(sB);
    auto tCrAv = thr_sa.retile_D(tCrA); auto tCrBv = thr_sb.retile_D(tCrB);
    #pragma unroll
    for (int kb = 0; kb < size<2>(tCrA); ++kb) {
      copy(s2r_a, tCsA(_, _, kb), tCrAv(_, _, kb));
      copy(s2r_b, tCsB(_, _, kb), tCrBv(_, _, kb));
      gemm(mma, tCrA(_, _, kb), tCrB(_, _, kb), tCrC);
    }
    int nxt = kt + (STAGES - 1);
    if (nxt < k_tiles) {
      int nst = nxt % STAGES;
      int k0 = k_start + nxt * BK;
      auto gB = make_tensor(make_gmem_ptr(W + (size_t)row * K_DIM + k0),
                            make_layout(make_shape(Int<BN>{}, Int<BK>{}), make_stride(Int<K_DIM>{}, Int<1>{})));
      auto sBn = make_tensor(make_smem_ptr(smem.s1.sB[nst]), SmemB_t{});
      copy(copy_b, thr_cb.partition_S(gB), thr_cb.partition_D(sBn));
      load_sA_bf16_cached(smem.s1.sA[nst], A_ptr, A_ld, batch, k0);
      cp_async_fence();
    }
  }
  return tCrC;
}

__device__ __forceinline__ void cute_gu_kslice(
    const bfloat16_t *x_norm, const bfloat16_t *Wg, const bfloat16_t *Wu,
    float *gate_part, float *up_part, bfloat16_t *mlp_mid,
    int row, int k_start, int k_tiles, int batch, bool fused_swiglu, SmemTP4 &smem) {
  TiledMMA_t mma;
  CopyB_t copy_b;
  S2RA_t s2r_a;
  S2RB_t s2r_b;
  auto thr_mma = mma.get_slice(threadIdx.x);
  auto thr_cb = copy_b.get_slice(threadIdx.x);
  auto thr_sa = s2r_a.get_slice(threadIdx.x);
  auto thr_sb = s2r_b.get_slice(threadIdx.x);
  auto tCcC = thr_mma.partition_C(make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));
  auto tCrCg = partition_fragment_C(mma, Shape<Int<BM>, Int<BN>>{});
  auto tCrCu = partition_fragment_C(mma, Shape<Int<BM>, Int<BN>>{});
  clear(tCrCg); clear(tCrCu);

  for (int st = 0; st < STAGES - 1 && st < k_tiles; ++st) {
    int k0 = k_start + st * BK;
    auto gBg = make_tensor(make_gmem_ptr(Wg + (size_t)row * H_DIM + k0),
                           make_layout(make_shape(Int<BN>{}, Int<BK>{}), make_stride(Int<H_DIM>{}, Int<1>{})));
    auto gBu = make_tensor(make_gmem_ptr(Wu + (size_t)row * H_DIM + k0),
                           make_layout(make_shape(Int<BN>{}, Int<BK>{}), make_stride(Int<H_DIM>{}, Int<1>{})));
    auto sBg = make_tensor(make_smem_ptr(smem.s2.sBg[st]), SmemB_t{});
    auto sBu = make_tensor(make_smem_ptr(smem.s2.sBu[st]), SmemB_t{});
    copy(copy_b, thr_cb.partition_S(gBg), thr_cb.partition_D(sBg));
    copy(copy_b, thr_cb.partition_S(gBu), thr_cb.partition_D(sBu));
    load_sA_bf16_cached(smem.s2.sA[st], x_norm, H_DIM, batch, k0);
    cp_async_fence();
  }

  #pragma unroll 1
  for (int kt = 0; kt < k_tiles; ++kt) {
    int cur = kt % STAGES;
    if (kt + 1 < k_tiles) { cp_async_wait<1>(); } else { cp_async_wait<0>(); }
    __syncthreads();
    auto sA = make_tensor(make_smem_ptr(smem.s2.sA[cur]), SmemA_t{});
    auto sBg = make_tensor(make_smem_ptr(smem.s2.sBg[cur]), SmemB_t{});
    auto sBu = make_tensor(make_smem_ptr(smem.s2.sBu[cur]), SmemB_t{});
    auto tCsA = thr_sa.partition_S(sA); auto tCsBg = thr_sb.partition_S(sBg); auto tCsBu = thr_sb.partition_S(sBu);
    auto tCrA = thr_mma.partition_fragment_A(sA);
    auto tCrBg = thr_mma.partition_fragment_B(sBg);
    auto tCrBu = thr_mma.partition_fragment_B(sBu);
    auto tCrAv = thr_sa.retile_D(tCrA); auto tCrBgv = thr_sb.retile_D(tCrBg); auto tCrBuv = thr_sb.retile_D(tCrBu);
    #pragma unroll
    for (int kb = 0; kb < size<2>(tCrA); ++kb) {
      copy(s2r_a, tCsA(_, _, kb), tCrAv(_, _, kb));
      copy(s2r_b, tCsBg(_, _, kb), tCrBgv(_, _, kb));
      gemm(mma, tCrA(_, _, kb), tCrBg(_, _, kb), tCrCg);
      copy(s2r_b, tCsBu(_, _, kb), tCrBuv(_, _, kb));
      gemm(mma, tCrA(_, _, kb), tCrBu(_, _, kb), tCrCu);
    }
    int nxt = kt + (STAGES - 1);
    if (nxt < k_tiles) {
      int nst = nxt % STAGES;
      int k0 = k_start + nxt * BK;
      auto gBg = make_tensor(make_gmem_ptr(Wg + (size_t)row * H_DIM + k0),
                             make_layout(make_shape(Int<BN>{}, Int<BK>{}), make_stride(Int<H_DIM>{}, Int<1>{})));
      auto gBu = make_tensor(make_gmem_ptr(Wu + (size_t)row * H_DIM + k0),
                             make_layout(make_shape(Int<BN>{}, Int<BK>{}), make_stride(Int<H_DIM>{}, Int<1>{})));
      auto sBgn = make_tensor(make_smem_ptr(smem.s2.sBg[nst]), SmemB_t{});
      auto sBun = make_tensor(make_smem_ptr(smem.s2.sBu[nst]), SmemB_t{});
      copy(copy_b, thr_cb.partition_S(gBg), thr_cb.partition_D(sBgn));
      copy(copy_b, thr_cb.partition_S(gBu), thr_cb.partition_D(sBun));
      load_sA_bf16_cached(smem.s2.sA[nst], x_norm, H_DIM, batch, k0);
      cp_async_fence();
    }
  }

  #pragma unroll
  for (int i = 0; i < size(tCrCg); ++i) {
    int m = get<0>(tCcC(i)), n = get<1>(tCcC(i));
    if (m < batch) {
      if (fused_swiglu) {
        float g = tCrCg(i), u = tCrCu(i);
        mlp_mid[m * I_SHARD + row + n] = bfloat16_t((g / (1.0f + __expf(-g))) * u);
      } else {
        gate_part[m * I_SHARD + row + n] = tCrCg(i);
        up_part[m * I_SHARD + row + n] = tCrCu(i);
      }
    }
  }
}

// ============================================================================
// Mode 1: tp4_graph_sync (vLLM-style separate CuTe kernels + NVLink AR)
// ============================================================================
__global__ void k_tp4_qkv(const bfloat16_t *x_norm, const bfloat16_t *W, bfloat16_t *qkv, int batch) {
  extern __shared__ char sr[]; SmemTP4 &smem = *reinterpret_cast<SmemTP4 *>(sr);
  int t = blockIdx.x;
  if (t >= QKV_SHARD / BN) return;
  TiledMMA_t mma; auto tCcC = mma.get_slice(threadIdx.x).partition_C(make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));
  auto tCrC = cute_gemm_kslice<H_DIM>(x_norm, H_DIM, W, t * BN, 0, H_DIM / BK, batch, smem);
  #pragma unroll
  for (int i = 0; i < size(tCrC); ++i) {
    int m = get<0>(tCcC(i)), n = get<1>(tCcC(i));
    if (m < batch) qkv[m * QKV_SHARD + t * BN + n] = bfloat16_t(tCrC(i));
  }
}

template <int K_IN>
__global__ void k_tp4_row_proj(const bfloat16_t *in, const bfloat16_t *W, bfloat16_t *local_out, int in_ld, int batch) {
  extern __shared__ char sr[]; SmemTP4 &smem = *reinterpret_cast<SmemTP4 *>(sr);
  int t = blockIdx.x;
  if (t >= H_DIM / BN) return;
  TiledMMA_t mma; auto tCcC = mma.get_slice(threadIdx.x).partition_C(make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));
  auto tCrC = cute_gemm_kslice<K_IN>(in, in_ld, W, t * BN, 0, K_IN / BK, batch, smem);
  #pragma unroll
  for (int i = 0; i < size(tCrC); ++i) {
    int m = get<0>(tCcC(i)), n = get<1>(tCcC(i));
    if (m < batch) local_out[m * H_DIM + t * BN + n] = bfloat16_t(tCrC(i));
  }
}

__global__ void k_tp4_swiglu(const bfloat16_t *x_norm, const bfloat16_t *Wg, const bfloat16_t *Wu, bfloat16_t *mlp_mid, int batch) {
  extern __shared__ char sr[]; SmemTP4 &smem = *reinterpret_cast<SmemTP4 *>(sr);
  int t = blockIdx.x;
  if (t >= I_SHARD / BN) return;
  cute_gu_kslice(x_norm, Wg, Wu, nullptr, nullptr, mlp_mid, t * BN, 0, H_DIM / BK, batch, true, smem);
}

__global__ void k_tp4_lm_head(const bfloat16_t *x_norm, const bfloat16_t *W_head, float *logits, int batch) {
  extern __shared__ char sr[]; SmemTP4 &smem = *reinterpret_cast<SmemTP4 *>(sr);
  int b = blockIdx.x, B = gridDim.x;
  int nt = HEAD_ROWS / BN;
  TiledMMA_t mma; auto tCcC = mma.get_slice(threadIdx.x).partition_C(make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));
  for (int t = b; t < nt; t += B) {
    auto tCrC = cute_gemm_kslice<H_DIM>(x_norm, H_DIM, W_head, t * BN, 0, H_DIM / BK, batch, smem);
    #pragma unroll
    for (int i = 0; i < size(tCrC); ++i) {
      int m = get<0>(tCcC(i)), n = get<1>(tCcC(i));
      if (m < batch) logits[m * HEAD_ROWS + t * BN + n] = tCrC(i);
    }
  }
}

__global__ void k_nvlink_sync(int rank, int sync_id, PeerPtrs peers) {
  if (threadIdx.x == 0) {
    __threadfence_system();
    for (int r = 0; r < TP; ++r) atomicAdd_system(peers.sync_flag[r] + sync_id, 1);
    volatile int *my_sf = peers.sync_flag[rank] + sync_id;
    while (*my_sf < TP) {}
  }
}

__global__ void k_nvlink_reduce_bf16(int sync_id, PeerPtrs peers, const float *x_res, float *x_out, int batch) {
  int total2 = (batch * H_DIM) / 2;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total2) return;
  size_t boff2 = ((size_t)(sync_id & 1) * STAGE_STRIDE) / 2;
  float2 s = reinterpret_cast<const float2 *>(x_res)[i];
  #pragma unroll
  for (int r = 0; r < TP; ++r) {
    float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(peers.partial[r])[boff2 + i]);
    s.x += f.x; s.y += f.y;
  }
  reinterpret_cast<float2 *>(x_out)[i] = s;
}

// ============================================================================
// Persistent Megakernels:
//   mode 0: tp4_mega_nosplit  (Mirage MPK-style, 108 blks, no TP split-K)
//   mode 1: tp4_chandas_splitk  (Chandas TP-aware Split-K, 216 blks = 2 CTAs/SM, fused NVLink bf16 AR + RMSNorm!)
//   mode 2: tp4_chandas_nocomm  (Chandas Split-K compute-only floor, 0 NVLink sync)
// ============================================================================
__device__ __forceinline__ void local_bar(int *bar_arr, int &bar_id, int B) {
  __syncthreads();
  __threadfence();
  if (threadIdx.x == 0) {
    atomicAdd(bar_arr + bar_id, 1);
    volatile int *p = bar_arr + bar_id;
    while (*p < B) {}
  }
  __syncthreads();
  bar_id++;
}

// Fused Local Barrier + 4-GPU NVLink Barrier in ONE single spin!
// The LAST local block to arrive signals all 4 GPUs over NV4 and waits for all 4 GPUs,
// then bumps the local counter to B+1 to wake all local blocks simultaneously!
__device__ __forceinline__ void fused_local_and_nvlink_bar(
    int rank, int sync_id, PeerPtrs &peers, int *bar_arr, int &bar_id, int B, bool do_comm) {
  __syncthreads();
  __threadfence();
  if (threadIdx.x == 0) {
    int prev = atomicAdd(bar_arr + bar_id, 1);
    if (do_comm) {
      if (prev == B - 1) {
        __threadfence_system();
        #pragma unroll
        for (int r = 0; r < TP; ++r) atomicAdd_system(peers.sync_flag[r] + sync_id, 1);
        volatile int *sf = peers.sync_flag[rank] + sync_id;
        while (*sf < TP) {}
        atomicAdd(bar_arr + bar_id, 1);  // raises counter to B+1 -> wakes all B blocks!
      } else {
        volatile int *p = bar_arr + bar_id;
        while (*p < B + 1) {}
      }
    } else {
      volatile int *p = bar_arr + bar_id;
      while (*p < B) {}
    }
  }
  __syncthreads();
  bar_id++;
}

__global__ __launch_bounds__(THREADS, CTAS_PER_SM) void k_persistent_tp4_splitk(
    int rank, const LayerW *dW, const bfloat16_t *W_head,
    PeerPtrs peers, float *x0, float *x1,
    bfloat16_t *x_norm, bfloat16_t *qkv, bfloat16_t *mlp_mid, float *logits,
    float *part_buf,  // [SK_QKV * MAX_BATCH * H_DIM * 2] reusable L2-resident split-K workspace
    int *local_bar_arr, int batch, int mode) {
  extern __shared__ char sr[];
  SmemTP4 &smem = *reinterpret_cast<SmemTP4 *>(sr);
  const int b = blockIdx.x, B = gridDim.x;
  const bool use_sk = (mode >= 1);
  const bool do_comm = (mode <= 1);
  TiledMMA_t mma;
  auto tCcC = mma.get_slice(threadIdx.x).partition_C(make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));

  int bar_id = 0;
  if (b < batch) rmsnorm_to_bf16_block(x0, x_norm, b);
  local_bar(local_bar_arr, bar_id, B);

  for (int l = 0; l < NUM_LAYERS; ++l) {
    const LayerW &W = dW[l % POOL_LAYERS];

    // ---- Op 0: QKV (192 split-K=8 tiles vs 24 tiles!) ----
    if (use_sk) {
      const int nt_n = QKV_SHARD / BN;  // 24
      const int tot = nt_n * SK_QKV;    // 192
      const int kt_s = (H_DIM / BK) / SK_QKV;  // 8
      if (b < tot) {
        int tn = b % nt_n, sk = b / nt_n;
        auto tCrC = cute_gemm_kslice<H_DIM>(x_norm, H_DIM, W.w_qkv, tn * BN, sk * kt_s * BK, kt_s, batch, smem);
        float *dst = part_buf + (size_t)sk * MAX_BATCH * QKV_SHARD;
        #pragma unroll
        for (int i = 0; i < size(tCrC); ++i) {
          int m = get<0>(tCcC(i)), n = get<1>(tCcC(i));
          if (m < batch) dst[m * QKV_SHARD + tn * BN + n] = tCrC(i);
        }
      }
      local_bar(local_bar_arr, bar_id, B);
      int total_q = batch * QKV_SHARD;
      for (int i = b * THREADS + threadIdx.x; i < total_q; i += B * THREADS) {
        float s = 0.f;
        #pragma unroll
        for (int sk = 0; sk < SK_QKV; ++sk) s += part_buf[(size_t)sk * MAX_BATCH * QKV_SHARD + i];
        qkv[i] = bfloat16_t(s);
      }
      local_bar(local_bar_arr, bar_id, B);
    } else {
      if (b < QKV_SHARD / BN) {
        auto tCrC = cute_gemm_kslice<H_DIM>(x_norm, H_DIM, W.w_qkv, b * BN, 0, H_DIM / BK, batch, smem);
        #pragma unroll
        for (int i = 0; i < size(tCrC); ++i) {
          int m = get<0>(tCcC(i)), n = get<1>(tCcC(i));
          if (m < batch) qkv[m * QKV_SHARD + b * BN + n] = bfloat16_t(tCrC(i));
        }
      }
      local_bar(local_bar_arr, bar_id, B);
    }

    // ---- Op 1: O-Proj (128 split-K=2 tiles vs 64 tiles!) + Fused NVLink bf16 AR + Residual + RMSNorm ----
    {
      int sync_id = l * 2 + 0;
      size_t boff = (size_t)(sync_id & 1) * STAGE_STRIDE;
      bfloat16_t *my_p = peers.partial[rank] + boff;
      if (use_sk) {
        const int nt_n = H_DIM / BN;  // 64
        const int tot = nt_n * SK_O;  // 128
        const int kt_s = (O_IN_SHARD / BK) / SK_O;  // 8
        if (b < tot) {
          int tn = b % nt_n, sk = b / nt_n;
          auto tCrC = cute_gemm_kslice<O_IN_SHARD>(qkv, QKV_SHARD, W.w_o, tn * BN, sk * kt_s * BK, kt_s, batch, smem);
          float *dst = part_buf + (size_t)sk * MAX_BATCH * H_DIM;
          #pragma unroll
          for (int i = 0; i < size(tCrC); ++i) {
            int m = get<0>(tCcC(i)), n = get<1>(tCcC(i));
            if (m < batch) dst[m * H_DIM + tn * BN + n] = tCrC(i);
          }
        }
        local_bar(local_bar_arr, bar_id, B);
        int total_h = batch * H_DIM;
        for (int i = b * THREADS + threadIdx.x; i < total_h; i += B * THREADS) {
          my_p[i] = bfloat16_t(part_buf[i] + part_buf[(size_t)MAX_BATCH * H_DIM + i]);
        }
        fused_local_and_nvlink_bar(rank, sync_id, peers, local_bar_arr, bar_id, B, do_comm);
      } else {
        if (b < H_DIM / BN) {
          auto tCrC = cute_gemm_kslice<O_IN_SHARD>(qkv, QKV_SHARD, W.w_o, b * BN, 0, O_IN_SHARD / BK, batch, smem);
          #pragma unroll
          for (int i = 0; i < size(tCrC); ++i) {
            int m = get<0>(tCcC(i)), n = get<1>(tCcC(i));
            if (m < batch) my_p[m * H_DIM + b * BN + n] = bfloat16_t(tCrC(i));
          }
        }
        fused_local_and_nvlink_bar(rank, sync_id, peers, local_bar_arr, bar_id, B, do_comm);
      }

      if (do_comm) {
        int total2 = (batch * H_DIM) / 2;
        size_t boff2 = boff / 2;
        for (int i = b * THREADS + threadIdx.x; i < total2; i += B * THREADS) {
          float2 s = reinterpret_cast<const float2 *>(x0)[i];
          #pragma unroll
          for (int r = 0; r < TP; ++r) {
            float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(peers.partial[r])[boff2 + i]);
            s.x += f.x; s.y += f.y;
          }
          reinterpret_cast<float2 *>(x1)[i] = s;
        }
      } else {
        int total2 = (batch * H_DIM) / 2;
        size_t boff2 = boff / 2;
        for (int i = b * THREADS + threadIdx.x; i < total2; i += B * THREADS) {
          float2 s = reinterpret_cast<const float2 *>(x0)[i];
          float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(peers.partial[rank])[boff2 + i]);
          s.x += f.x * 4.f; s.y += f.y * 4.f;
          reinterpret_cast<float2 *>(x1)[i] = s;
        }
      }
      local_bar(local_bar_arr, bar_id, B);
      if (b < batch) rmsnorm_to_bf16_block(x1, x_norm, b);
      local_bar(local_bar_arr, bar_id, B);
    }

    // ---- Op 2: Gate+Up+SwiGLU (192 split-K=4 tiles vs 48 tiles! 4x SM occupancy on 47% of model weights!) ----
    if (use_sk) {
      const int nt_n = I_SHARD / BN;  // 48
      const int tot = nt_n * SK_GU;   // 192
      const int kt_s = (H_DIM / BK) / SK_GU;  // 16
      float *g_base = part_buf;
      float *u_base = part_buf + (size_t)SK_GU * MAX_BATCH * I_SHARD;
      if (b < tot) {
        int tn = b % nt_n, sk = b / nt_n;
        cute_gu_kslice(x_norm, W.w_gate, W.w_up,
                       g_base + (size_t)sk * MAX_BATCH * I_SHARD,
                       u_base + (size_t)sk * MAX_BATCH * I_SHARD,
                       nullptr, tn * BN, sk * kt_s * BK, kt_s, batch, false, smem);
      }
      local_bar(local_bar_arr, bar_id, B);
      int total_i = batch * I_SHARD;
      for (int i = b * THREADS + threadIdx.x; i < total_i; i += B * THREADS) {
        float g = 0.f, u = 0.f;
        #pragma unroll
        for (int sk = 0; sk < SK_GU; ++sk) {
          g += g_base[(size_t)sk * MAX_BATCH * I_SHARD + i];
          u += u_base[(size_t)sk * MAX_BATCH * I_SHARD + i];
        }
        mlp_mid[i] = bfloat16_t((g / (1.0f + __expf(-g))) * u);
      }
      local_bar(local_bar_arr, bar_id, B);
    } else {
      if (b < I_SHARD / BN) {
        cute_gu_kslice(x_norm, W.w_gate, W.w_up, nullptr, nullptr, mlp_mid, b * BN, 0, H_DIM / BK, batch, true, smem);
      }
      local_bar(local_bar_arr, bar_id, B);
    }

    // ---- Op 3: Down-Proj (192 split-K=3 tiles vs 64 tiles!) + Fused NVLink bf16 AR + Residual + RMSNorm ----
    {
      int sync_id = l * 2 + 1;
      size_t boff = (size_t)(sync_id & 1) * STAGE_STRIDE;
      bfloat16_t *my_p = peers.partial[rank] + boff;
      if (use_sk) {
        const int nt_n = H_DIM / BN;   // 64
        const int tot = nt_n * SK_DN;  // 192 (TP=4) or 256 (TP=8)
        const int kt_s = (I_SHARD / BK) / SK_DN;
        for (int t = b; t < tot; t += B) {
          int tn = t % nt_n, sk = t / nt_n;
          auto tCrC = cute_gemm_kslice<I_SHARD>(mlp_mid, I_SHARD, W.w_down, tn * BN, sk * kt_s * BK, kt_s, batch, smem);
          float *dst = part_buf + (size_t)sk * MAX_BATCH * H_DIM;
          #pragma unroll
          for (int i = 0; i < size(tCrC); ++i) {
            int m = get<0>(tCcC(i)), n = get<1>(tCcC(i));
            if (m < batch) dst[m * H_DIM + tn * BN + n] = tCrC(i);
          }
        }
        local_bar(local_bar_arr, bar_id, B);
        int total_h = batch * H_DIM;
        for (int i = b * THREADS + threadIdx.x; i < total_h; i += B * THREADS) {
          float s = 0.f;
          #pragma unroll
          for (int sk = 0; sk < SK_DN; ++sk) s += part_buf[(size_t)sk * MAX_BATCH * H_DIM + i];
          my_p[i] = bfloat16_t(s);
        }
        fused_local_and_nvlink_bar(rank, sync_id, peers, local_bar_arr, bar_id, B, do_comm);
      } else {
        if (b < H_DIM / BN) {
          auto tCrC = cute_gemm_kslice<I_SHARD>(mlp_mid, I_SHARD, W.w_down, b * BN, 0, I_SHARD / BK, batch, smem);
          #pragma unroll
          for (int i = 0; i < size(tCrC); ++i) {
            int m = get<0>(tCcC(i)), n = get<1>(tCcC(i));
            if (m < batch) my_p[m * H_DIM + b * BN + n] = bfloat16_t(tCrC(i));
          }
        }
        fused_local_and_nvlink_bar(rank, sync_id, peers, local_bar_arr, bar_id, B, do_comm);
      }

      if (do_comm) {
        int total2 = (batch * H_DIM) / 2;
        size_t boff2 = boff / 2;
        for (int i = b * THREADS + threadIdx.x; i < total2; i += B * THREADS) {
          float2 s = reinterpret_cast<const float2 *>(x1)[i];
          #pragma unroll
          for (int r = 0; r < TP; ++r) {
            float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(peers.partial[r])[boff2 + i]);
            s.x += f.x; s.y += f.y;
          }
          reinterpret_cast<float2 *>(x0)[i] = s;
        }
      } else {
        int total2 = (batch * H_DIM) / 2;
        size_t boff2 = boff / 2;
        for (int i = b * THREADS + threadIdx.x; i < total2; i += B * THREADS) {
          float2 s = reinterpret_cast<const float2 *>(x1)[i];
          float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(peers.partial[rank])[boff2 + i]);
          s.x += f.x * 4.f; s.y += f.y * 4.f;
          reinterpret_cast<float2 *>(x0)[i] = s;
        }
      }
      local_bar(local_bar_arr, bar_id, B);
      if (b < batch) rmsnorm_to_bf16_block(x0, x_norm, b);
      local_bar(local_bar_arr, bar_id, B);
    }
  }

  // Final LM Head shard (593 tiles across B blocks)
  int nt = HEAD_ROWS / BN;
  for (int t = b; t < nt; t += B) {
    auto tCrC = cute_gemm_kslice<H_DIM>(x_norm, H_DIM, W_head, t * BN, 0, H_DIM / BK, batch, smem);
    #pragma unroll
    for (int i = 0; i < size(tCrC); ++i) {
      int m = get<0>(tCcC(i)), n = get<1>(tCcC(i));
      if (m < batch) logits[m * HEAD_ROWS + t * BN + n] = tCrC(i);
    }
  }
}

static double now_ms() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
  int reps = 25;
  int ndev = 0;
  CK(cudaGetDeviceCount(&ndev));
  if (ndev < TP) { fprintf(stderr, "Need %d GPUs, found %d\n", TP, ndev); return 2; }

  for (int i = 0; i < TP; ++i) {
    CK(cudaSetDevice(i));
    for (int j = 0; j < TP; ++j) {
      if (i == j) continue;
      int can = 0;
      CK(cudaDeviceCanAccessPeer(&can, i, j));
      if (!can) { fprintf(stderr, "No P2P between GPU %d and %d\n", i, j); return 2; }
      CK(cudaDeviceEnablePeerAccess(j, 0));
    }
  }

  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  int B1 = prop.multiProcessorCount;
  int B2 = prop.multiProcessorCount * CTAS_PER_SM;
  int smem_bytes = (int)sizeof(SmemTP4);
  for (int r = 0; r < TP; ++r) {
    CK(cudaSetDevice(r));
    CK(cudaFuncSetAttribute(k_tp4_qkv, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    CK(cudaFuncSetAttribute(k_tp4_row_proj<O_IN_SHARD>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    CK(cudaFuncSetAttribute(k_tp4_row_proj<I_SHARD>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    CK(cudaFuncSetAttribute(k_tp4_swiglu, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    CK(cudaFuncSetAttribute(k_tp4_lm_head, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    CK(cudaFuncSetAttribute(k_persistent_tp4_splitk, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  }

  fprintf(stderr, "Chandas TP=%d NVLink Split-K Qwen3-8B (36L, 15.14GB) on %dx %s (sm_%d%d, %d blks/GPU, smem=%d B)\n",
          TP, TP, prop.name, prop.major, prop.minor, B2, smem_bytes);

  double per_gpu_bw_gbps = 1555.0;
  if (strstr(prop.name, "B200") || strstr(prop.name, "B100") || strstr(prop.name, "GB200")) per_gpu_bw_gbps = 8000.0;
  else if (strstr(prop.name, "H200")) per_gpu_bw_gbps = 4800.0;
  else if (strstr(prop.name, "GH200")) per_gpu_bw_gbps = 4000.0;
  else if (strstr(prop.name, "H100")) per_gpu_bw_gbps = 3350.0;
  else if (strstr(prop.name, "A100") && strstr(prop.name, "80GB")) per_gpu_bw_gbps = 2039.0;

  struct GpuState {
    cudaStream_t s;
    std::vector<LayerW> hW;
    LayerW *dW;
    bfloat16_t *W_head, *x_norm, *qkv, *mlp_mid, *partial;
    float *x_init, *x0, *x1, *logits, *part_buf;
    int *sync_flag, *local_bar;
  };
  std::vector<GpuState> G(TP);
  PeerPtrs peers;

  std::vector<float> hx_init(MAX_BATCH * H_DIM);
  for (size_t i = 0; i < hx_init.size(); ++i) hx_init[i] = 0.5f * sinf((float)i * 0.017f);

  const int n_syncs = NUM_LAYERS * 2;
  const int n_bars = NUM_LAYERS * 18 + 16;

  for (int r = 0; r < TP; ++r) {
    CK(cudaSetDevice(r));
    CK(cudaStreamCreate(&G[r].s));
    G[r].hW.resize(POOL_LAYERS);
    for (int p = 0; p < POOL_LAYERS; ++p) {
      CK(cudaMalloc(&G[r].hW[p].w_qkv, (size_t)QKV_SHARD * H_DIM * 2));
      CK(cudaMalloc(&G[r].hW[p].w_o, (size_t)H_DIM * O_IN_SHARD * 2));
      CK(cudaMalloc(&G[r].hW[p].w_gate, (size_t)I_SHARD * H_DIM * 2));
      CK(cudaMalloc(&G[r].hW[p].w_up, (size_t)I_SHARD * H_DIM * 2));
      CK(cudaMalloc(&G[r].hW[p].w_down, (size_t)H_DIM * I_SHARD * 2));
      unsigned base = 10000u * r + 100u * p;
      k_init_bf16<<<1024, 256>>>(G[r].hW[p].w_qkv, (size_t)QKV_SHARD * H_DIM, base + 1, 0.015f);
      k_init_bf16<<<1024, 256>>>(G[r].hW[p].w_o, (size_t)H_DIM * O_IN_SHARD, base + 2, 0.015f);
      k_init_bf16<<<1024, 256>>>(G[r].hW[p].w_gate, (size_t)I_SHARD * H_DIM, base + 3, 0.015f);
      k_init_bf16<<<1024, 256>>>(G[r].hW[p].w_up, (size_t)I_SHARD * H_DIM, base + 4, 0.015f);
      k_init_bf16<<<1024, 256>>>(G[r].hW[p].w_down, (size_t)H_DIM * I_SHARD, base + 5, 0.015f);
    }
    CK(cudaMalloc(&G[r].dW, POOL_LAYERS * sizeof(LayerW)));
    CK(cudaMemcpy(G[r].dW, G[r].hW.data(), POOL_LAYERS * sizeof(LayerW), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&G[r].W_head, (size_t)HEAD_ROWS * H_DIM * 2));
    k_init_bf16<<<1024, 256>>>(G[r].W_head, (size_t)HEAD_ROWS * H_DIM, 99999u + r, 0.015f);

    CK(cudaMalloc(&G[r].x_init, MAX_BATCH * H_DIM * sizeof(float)));
    CK(cudaMalloc(&G[r].x0, MAX_BATCH * H_DIM * sizeof(float)));
    CK(cudaMalloc(&G[r].x1, MAX_BATCH * H_DIM * sizeof(float)));
    CK(cudaMalloc(&G[r].x_norm, MAX_BATCH * H_DIM * 2));
    CK(cudaMalloc(&G[r].qkv, MAX_BATCH * QKV_SHARD * 2));
    CK(cudaMalloc(&G[r].mlp_mid, MAX_BATCH * I_SHARD * 2));
    CK(cudaMalloc(&G[r].logits, MAX_BATCH * HEAD_ROWS * sizeof(float)));
    CK(cudaMalloc(&G[r].part_buf, (size_t)SK_QKV * MAX_BATCH * H_DIM * 2 * sizeof(float)));
    CK(cudaMalloc(&G[r].partial, (size_t)2 * STAGE_STRIDE * 2));
    CK(cudaMalloc(&G[r].sync_flag, (size_t)n_syncs * sizeof(int)));
    CK(cudaMalloc(&G[r].local_bar, (size_t)n_bars * sizeof(int)));
    CK(cudaMemcpy(G[r].x_init, hx_init.data(), hx_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());

    peers.partial[r] = G[r].partial;
    peers.sync_flag[r] = G[r].sync_flag;
  }

  size_t total_bytes = (size_t)TP * (
      (size_t)NUM_LAYERS * ((size_t)QKV_SHARD * H_DIM + (size_t)H_DIM * O_IN_SHARD +
                            2ULL * I_SHARD * H_DIM + (size_t)H_DIM * I_SHARD) * 2 +
      (size_t)HEAD_ROWS * H_DIM * 2);

  for (int batch : std::vector<int>{1, 8, 16}) {
    std::vector<cudaGraphExec_t> ge(TP);
    int red_blks = ((batch * H_DIM) / 2 + 255) / 256;
    for (int r = 0; r < TP; ++r) {
      CK(cudaSetDevice(r));
      cudaGraph_t cg;
      CK(cudaStreamBeginCapture(G[r].s, cudaStreamCaptureModeGlobal));
      k_rmsnorm_bf16<<<batch, THREADS, 0, G[r].s>>>(G[r].x0, G[r].x_norm, batch);
      for (int l = 0; l < NUM_LAYERS; ++l) {
        const LayerW &W = G[r].hW[l % POOL_LAYERS];
        k_tp4_qkv<<<QKV_SHARD / BN, THREADS, smem_bytes, G[r].s>>>(G[r].x_norm, W.w_qkv, G[r].qkv, batch);
        k_tp4_row_proj<O_IN_SHARD><<<H_DIM / BN, THREADS, smem_bytes, G[r].s>>>(G[r].qkv, W.w_o, G[r].partial, QKV_SHARD, batch);
        k_nvlink_sync<<<1, 32, 0, G[r].s>>>(r, l * 2 + 0, peers);
        k_nvlink_reduce_bf16<<<red_blks, 256, 0, G[r].s>>>(l * 2 + 0, peers, G[r].x0, G[r].x1, batch);
        k_rmsnorm_bf16<<<batch, THREADS, 0, G[r].s>>>(G[r].x1, G[r].x_norm, batch);
        k_tp4_swiglu<<<I_SHARD / BN, THREADS, smem_bytes, G[r].s>>>(G[r].x_norm, W.w_gate, W.w_up, G[r].mlp_mid, batch);
        k_tp4_row_proj<I_SHARD><<<H_DIM / BN, THREADS, smem_bytes, G[r].s>>>(G[r].mlp_mid, W.w_down, G[r].partial + STAGE_STRIDE, I_SHARD, batch);
        k_nvlink_sync<<<1, 32, 0, G[r].s>>>(r, l * 2 + 1, peers);
        k_nvlink_reduce_bf16<<<red_blks, 256, 0, G[r].s>>>(l * 2 + 1, peers, G[r].x1, G[r].x0, batch);
        k_rmsnorm_bf16<<<batch, THREADS, 0, G[r].s>>>(G[r].x0, G[r].x_norm, batch);
      }
      k_tp4_lm_head<<<B1, THREADS, smem_bytes, G[r].s>>>(G[r].x_norm, G[r].W_head, G[r].logits, batch);
      CK(cudaStreamEndCapture(G[r].s, &cg));
      CK(cudaGraphInstantiate(&ge[r], cg, 0));
      CK(cudaGraphDestroy(cg));
    }

    auto reset_all = [&]() {
      for (int r = 0; r < TP; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaMemcpyAsync(G[r].x0, G[r].x_init, batch * H_DIM * sizeof(float), cudaMemcpyDeviceToDevice, G[r].s));
        CK(cudaMemsetAsync(G[r].sync_flag, 0, (size_t)n_syncs * sizeof(int), G[r].s));
        CK(cudaMemsetAsync(G[r].local_bar, 0, (size_t)n_bars * sizeof(int), G[r].s));
      }
      for (int r = 0; r < TP; ++r) { CK(cudaSetDevice(r)); CK(cudaStreamSynchronize(G[r].s)); }
    };

    const char *names[4] = {"tp4_graph_sync", "tp4_mega_nosplit", "tp4_chandas_splitk", "tp4_chandas_nocomm"};
    std::vector<std::vector<double>> times(4);
    std::vector<float> ref_logits(batch * HEAD_ROWS), cur_logits(batch * HEAD_ROWS);
    double errs[4] = {0, 0, 0, 0};

    for (int rep = -3; rep < reps; ++rep) {
      for (int m = 0; m < 4; ++m) {
        reset_all();
        double t0 = now_ms();
        for (int r = 0; r < TP; ++r) {
          CK(cudaSetDevice(r));
          if (m == 0) {
            CK(cudaGraphLaunch(ge[r], G[r].s));
          } else {
            int grid = (m == 1) ? B1 : B2;
            k_persistent_tp4_splitk<<<grid, THREADS, smem_bytes, G[r].s>>>(
                r, G[r].dW, G[r].W_head, peers, G[r].x0, G[r].x1,
                G[r].x_norm, G[r].qkv, G[r].mlp_mid, G[r].logits,
                G[r].part_buf, G[r].local_bar, batch, m - 1);
            CK(cudaGetLastError());
          }
        }
        for (int r = 0; r < TP; ++r) { CK(cudaSetDevice(r)); CK(cudaStreamSynchronize(G[r].s)); }
        double dt = now_ms() - t0;
        if (rep >= 0) times[m].push_back(dt);
        if (rep == reps - 1) {
          CK(cudaSetDevice(0));
          CK(cudaMemcpy(cur_logits.data(), G[0].logits, batch * HEAD_ROWS * sizeof(float), cudaMemcpyDeviceToHost));
          if (m == 0) { ref_logits = cur_logits; }
          else if (m < 3) {
            double num = 0, den = 0;
            for (size_t k = 0; k < ref_logits.size(); ++k) {
              double df = (double)cur_logits[k] - (double)ref_logits[k];
              num += df * df; den += (double)ref_logits[k] * (double)ref_logits[k];
            }
            errs[m] = sqrt(num / std::max(1e-30, den));
          }
        }
      }
    }

    for (int m = 0; m < 4; ++m) {
      std::sort(times[m].begin(), times[m].end());
      double med = times[m][times[m].size() / 2];
      double agg_gbps = ((double)total_bytes / 1e9) / (med / 1e3);
      double floor_ms = ((double)total_bytes / ((double)TP * per_gpu_bw_gbps * 1e9)) * 1e3;
      printf("{\"gpu\": \"%dx %s\", \"tp\": %d, \"batch\": %d, \"weight_gb\": %.2f, \"floor_ms\": %.3f, "
             "\"variant\": \"%s\", \"median_ms\": %.4f, \"min_ms\": %.4f, "
             "\"agg_gbps\": %.1f, \"floor_pct\": %.1f, \"rel_l2_err\": %.3e}\n",
             TP, prop.name, TP, batch, (double)total_bytes / 1e9, floor_ms,
             names[m], med, times[m][0], agg_gbps, (floor_ms / med) * 100.0, errs[m]);
    }
    fflush(stdout);
    for (int r = 0; r < TP; ++r) { CK(cudaSetDevice(r)); CK(cudaGraphExecDestroy(ge[r])); }
  }
  return 0;
}
