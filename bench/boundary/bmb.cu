// Boundary microbenchmark: what does one dependency edge cost?
//
// Work: a chain of L dependent matrix-vector products x_{l+1} = W_l x_l (K x K, fp32).
// Every layer must read K*K*4 bytes of weights from device memory, so the chain is
// bandwidth-bound like batch-1 LLM decode. Each layer is split across B blocks.
// The identical tile code runs under each way of expressing the edge between layers:
//
//   launch          one kernel launch per layer, issued by the host on a stream
//   graph           the same launches captured in a CUDA graph (hardware-chained)
//   mega            one persistent kernel; a layer's tiles bump a global atomic counter and
//                   the next layer's tiles poll it (megakernel-style event)
//   mega_pfNk       as mega, but each block unconditionally touches N KB of its NEXT tile's
//                   weights before waiting, so they sit in L2 on resume
//   mega_pf_adapt   as mega, but each block polls the barrier FIRST and opportunistically
//                   prefetches 16 KB chunks of its next tile only WHILE waiting (bounded by
//                   an L2-safe cap), so straggler blocks pay zero prefetch overhead
//   mega_steal      persistent kernel with dynamic fine-grained tile claiming (4*B tiles per
//                   layer via atomic work counter) to absorb irregular per-block skew
//   mega_steal_pf   mega_steal + opportunistic wait-loop prefetch into shared L2
//   nodep           one persistent kernel with the waits removed (wrong answer, same bytes):
//                   the best this tile code can do with no boundaries at all
//
// Optional irregularity injection: -skew PCT:MULT (e.g. -skew 10:4) assigns PCT% of blocks
// (rotating per layer) MULTx row weight while keeping total K rows and exact checksum
// unchanged across all variants, mimicking dynamic MoE expert / ragged-KV straggler skew.
//
// Built with -DPDL=1 (needs sm_90 or newer: Hopper, Blackwell), programmatic dependent
// launch variants are added. Every launch carries the ProgrammaticStreamSerialization
// attribute and every layer calls cudaGridDependencySynchronize() before reading its input:
//
//   pdl_end                 no explicit trigger: next layer released when warps exit
//   pdl                     trigger right after wait: next layer admitted while this works
//   pdl_pfNk                as pdl, parked layer touches N KB/block of its weights before wait
//   pdl_late_pf64k          trigger at 85% of tile_body so next layer's prefetch overlaps only
//                           the tail/straggler window instead of the full HBM-saturated body
//   graph_pdl, graph_pdl_pf64k, graph_pdl_late_pf64k   the same launches in a CUDA graph
//
// Output: one JSON line per (K, variant) with median and min milliseconds for the chain,
// plus (with -ts DIR) per-block per-layer timestamps for one run of selected variants.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef PDL
#define PDL 0
#endif

#define THREADS 512
#define WARPS (THREADS / 32)
#define KMAX 8192

#define F_WAIT 1       // wait on the previous grid before reading the input
#define F_TRIG 2       // release the dependent grid right after the wait
#define F_PF 4         // touch part of this tile's weights before waiting
#define F_TRIG_LATE 8  // release the dependent grid at 85% of tile_body (tail overlap)

#define CK(x)                                                                  \
  do {                                                                         \
    cudaError_t e_ = (x);                                                      \
    if (e_ != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),      \
              __FILE__, __LINE__);                                             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

__global__ void k_init(float *W, size_t n, unsigned seed, float scale) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n; i += stride) {
    unsigned h = (unsigned)(i * 2654435761u) ^ seed;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    W[i] = ((float)h * (1.0f / 4294967296.0f) * 2.0f - 1.0f) * scale;
  }
}

// Compute [r0, r1) row slice for block b in layer l.
// When skew_hot == 0 or skew_mult <= 1, this is uniform: [b*K/B, (b+1)*K/B).
// Otherwise, skew_hot blocks (rotating with layer l) receive skew_mult weight and
// the remaining blocks receive weight 1, partitioning [0, K) exactly with no overlap.
__device__ __forceinline__ void block_row_range(int K, int b, int B, int layer,
                                                int skew_hot, int skew_mult,
                                                int &r0, int &r1) {
  if (skew_hot <= 0 || skew_mult <= 1) {
    r0 = (int)((long long)b * K / B);
    r1 = (int)((long long)(b + 1) * K / B);
    return;
  }
  int start = (layer * 17) % B;
  int slot = b - start;
  if (slot < 0) slot += B;
  long long wtot = (long long)skew_hot * skew_mult + (B - skew_hot);
  long long p0, p1;
  if (slot < skew_hot) {
    p0 = (long long)slot * skew_mult;
    p1 = p0 + skew_mult;
  } else {
    p0 = (long long)skew_hot * skew_mult + (slot - skew_hot);
    p1 = p0 + 1;
  }
  r0 = (int)(p0 * K / wtot);
  r1 = (int)(p1 * K / wtot);
}

// Compute rows [r0, r1) of y = W x given x already loaded in shared memory sx.
__device__ __forceinline__ void compute_rows(const float *W, float *xout,
                                             int K, int r0, int r1,
                                             const float *sx) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int r = r0 + warp; r < r1; r += WARPS) {
    const float4 *row = (const float4 *)(W + (size_t)r * K);
    float acc = 0.f;
    for (int k = lane; k < K / 4; k += 32) {
      float4 w = row[k];
      const float *xs = sx + 4 * k;
      acc += w.x * xs[0] + w.y * xs[1] + w.z * xs[2] + w.w * xs[3];
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) xout[r] = acc;
  }
}

// One tile of one layer: rows [r0, r1) of y = W x. One warp per row,
// 16-byte loads, x held in shared memory (loaded via L2-coherent __ldcg).
__device__ __forceinline__ void tile_body_range(const float *W, const float *xin,
                                                float *xout, int K, int r0, int r1,
                                                float *sx, bool trig_late) {
  for (int i = threadIdx.x; i < K; i += THREADS) sx[i] = __ldcg(xin + i);
  __syncthreads();
#if PDL
  if (trig_late) {
    int rows = r1 - r0;
    int split = (rows > WARPS) ? (r0 + (rows * 85) / 100) : r1;
    compute_rows(W, xout, K, r0, split, sx);
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
    if (split < r1) compute_rows(W, xout, K, split, r1, sx);
    return;
  }
#else
  (void)trig_late;
#endif
  compute_rows(W, xout, K, r0, r1, sx);
}

// Touch float4 words [off16, lim16) of rows [r0, r1) of W (never past the slice).
// The result must be consumed by the caller so the loads are not optimized away.
__device__ __forceinline__ float touch_slice_range(const float *W, int K,
                                                   int r0, int r1,
                                                   int off16, int lim16) {
  const float4 *p = (const float4 *)(W + (size_t)r0 * K);
  int max16 = (r1 - r0) * (K / 4);
  int lim = min(lim16, max16);
  float j = 0.f;
  for (int k = off16 + threadIdx.x; k < lim; k += THREADS) j += p[k].x;
  return j;
}

#define NEVER 1.2345e30f  // weights are bounded by 1, so a sum of them never equals this

// ts (optional) receives per layer and block: kernel entry, work start, work end (ns).
__global__ void k_layer(const float *W, const float *xin, float *xout, int K,
                        int flags, int pf16, int skew_hot, int skew_mult,
                        unsigned long long *ts, int layer) {
  __shared__ float sx[KMAX];
  const int b = blockIdx.x, B = gridDim.x;
  int r0, r1;
  block_row_range(K, b, B, layer, skew_hot, skew_mult, r0, r1);
  unsigned long long t_in = 0, t_work = 0;
  if (ts && threadIdx.x == 0) t_in = gtime();
  float junk = 0.f;
  if (flags & F_PF) junk = touch_slice_range(W, K, r0, r1, 0, pf16);
#if PDL
  if (flags & F_WAIT) cudaGridDependencySynchronize();
  if (flags & F_TRIG) cudaTriggerProgrammaticLaunchCompletion();
#endif
  if (ts && threadIdx.x == 0) t_work = gtime();
  tile_body_range(W, xin, xout, K, r0, r1, sx, (flags & F_TRIG_LATE) != 0);
  if (junk == NEVER) xout[0] = junk;
  if (ts) {
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned long long *q = ts + ((size_t)layer * B + b) * 3;
      q[0] = t_in; q[1] = t_work; q[2] = gtime();
    }
  }
}

// mode:
//   0 = wait on previous layer's counter
//   1 = no waits (nodep)
//   2 = unconditional touch then wait (mega_pfNk)
//   3 = opportunistic wait-loop prefetch in 16 KB chunks up to pf16 (mega_pf_adapt)
//   4 = flat global work-stealing across 4*B tiles (mega_steal)
//   5 = flat global work-stealing + opportunistic wait-loop prefetch (mega_steal_pf)
//   6 = hierarchical 8-cluster work-stealing across 4*B tiles (mega_hsteal)
//   7 = hierarchical 8-cluster work-stealing + opportunistic wait-loop prefetch (mega_hsteal_pf)
#define HSTEAL_CLUSTERS 8
__global__ void k_mega(float *const *Wp, float *x0, float *x1, int K, int L,
                       int *counters, int *work_ctrs, int *hwork_ctrs,
                       int mode, int pf16, int skew_hot, int skew_mult,
                       unsigned long long *ts) {
  __shared__ float sx[KMAX];
  __shared__ int sh_flag;
  const int b = blockIdx.x, B = gridDim.x;
  const bool flat_steal = (mode == 4 || mode == 5);
  const bool hier_steal = (mode == 6 || mode == 7);
  const bool steal = flat_steal || hier_steal;
  const bool adapt_pf = (mode == 3 || mode == 5 || mode == 7);
  const int NT = 4 * B;
  const int my_c = (b * HSTEAL_CLUSTERS) / B;
  float junk = 0.f;
  for (int l = 0; l < L; ++l) {
    const float *W = Wp[l];
    const float *xin = (l & 1) ? x1 : x0;
    float *xout = (l & 1) ? x0 : x1;
    int r0, r1;
    if (steal) {
      // Disjoint stripe per block for shared-L2 warming during barrier wait
      r0 = (int)((long long)b * K / B);
      r1 = (int)((long long)(b + 1) * K / B);
    } else {
      block_row_range(K, b, B, l, skew_hot, skew_mult, r0, r1);
    }
    unsigned long long t_in = 0, t_work = 0;
    if (ts && threadIdx.x == 0) t_in = gtime();

    if (mode == 2 && l > 0) {
      junk += touch_slice_range(W, K, r0, r1, 0, pf16);
    }
    if (mode != 1 && l > 0) {
      volatile int *c = counters + (l - 1);
      if (adapt_pf) {
        int off = 0;
        const int chunk = 1024;  // 16 KB (1024 float4s)
        while (true) {
          if (threadIdx.x == 0) sh_flag = (*c >= B);
          __syncthreads();
          if (sh_flag) break;
          if (off < pf16) {
            int lim = min(off + chunk, pf16);
            junk += touch_slice_range(W, K, r0, r1, off, lim);
            off = lim;
          } else {
            if (threadIdx.x == 0) {
              while (*c < B) {}
            }
            __syncthreads();
            break;
          }
        }
      } else {
        if (threadIdx.x == 0) {
          while (*c < B) {}
        }
        __syncthreads();
      }
    }

    if (ts && threadIdx.x == 0) t_work = gtime();
    if (flat_steal) {
      for (int i = threadIdx.x; i < K; i += THREADS) sx[i] = __ldcg(xin + i);
      __syncthreads();
      while (true) {
        if (threadIdx.x == 0) sh_flag = atomicAdd(work_ctrs + l, 1);
        __syncthreads();
        int t = sh_flag;
        if (t >= NT) break;
        int tr0 = (int)((long long)t * K / NT);
        int tr1 = (int)((long long)(t + 1) * K / NT);
        compute_rows(W, xout, K, tr0, tr1, sx);
      }
      __syncthreads();
    } else if (hier_steal) {
      for (int i = threadIdx.x; i < K; i += THREADS) sx[i] = __ldcg(xin + i);
      __syncthreads();
      for (int step = 0; step < HSTEAL_CLUSTERS; ++step) {
        int cl = (my_c + step) % HSTEAL_CLUSTERS;
        int lo = (cl * NT) / HSTEAL_CLUSTERS;
        int hi = ((cl + 1) * NT) / HSTEAL_CLUSTERS;
        int len = hi - lo;
        while (true) {
          if (threadIdx.x == 0) {
            volatile int *qp = hwork_ctrs + l * HSTEAL_CLUSTERS + cl;
            if (*qp >= len) sh_flag = len;
            else sh_flag = atomicAdd(hwork_ctrs + l * HSTEAL_CLUSTERS + cl, 1);
          }
          __syncthreads();
          int off = sh_flag;
          if (off >= len) break;
          int t = lo + off;
          int tr0 = (int)((long long)t * K / NT);
          int tr1 = (int)((long long)(t + 1) * K / NT);
          compute_rows(W, xout, K, tr0, tr1, sx);
        }
      }
      __syncthreads();
    } else {
      tile_body_range(W, xin, xout, K, r0, r1, sx, false);
      __syncthreads();
    }

    if (mode != 1) {
      __threadfence();
      if (threadIdx.x == 0) atomicAdd(counters + l, 1);
    }
    if (ts && threadIdx.x == 0) {
      unsigned long long *q = ts + ((size_t)l * B + b) * 3;
      q[0] = t_in; q[1] = t_work; q[2] = gtime();
    }
  }
  if (junk == NEVER) x0[0] = junk;
}

static double now_ms() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Var {
  std::string name;
  int kind;   // 0 = host launches, 1 = CUDA graph, 2 = megakernel
  int flags;  // F_* for kinds 0/1, mode for kind 2
  int pf;     // bytes touched ahead per block (or cap for adapt)
  bool pdl;   // launches carry the programmatic stream serialization attribute
  bool want_ts;
};

struct Ctx {
  cudaStream_t s;
  int K, L, B;
  int skew_hot, skew_mult;
  std::vector<float *> hW;
  float **dW;
  float *x0, *x1;
  int *counters;
  int *work_ctrs;
  int *hwork_ctrs;
};

static void launch_chain(const Ctx &c, const Var &v, unsigned long long *ts) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(c.B);
  cfg.blockDim = dim3(THREADS);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = c.s;
  cudaLaunchAttribute at[1];
  if (v.pdl) {
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
  }
  for (int l = 0; l < c.L; ++l) {
    const float *W = c.hW[l];
    const float *xin = (l & 1) ? c.x1 : c.x0;
    float *xout = (l & 1) ? c.x0 : c.x1;
    CK(cudaLaunchKernelEx(&cfg, k_layer, W, xin, xout, c.K, v.flags, v.pf / 16,
                          c.skew_hot, c.skew_mult, ts, l));
  }
}

static cudaGraphExec_t build_graph(const Ctx &c, const Var &v, unsigned long long *ts) {
  cudaGraph_t g;
  cudaGraphExec_t e;
  CK(cudaStreamBeginCapture(c.s, cudaStreamCaptureModeGlobal));
  launch_chain(c, v, ts);
  CK(cudaStreamEndCapture(c.s, &g));
  CK(cudaGraphInstantiate(&e, g, 0));
  CK(cudaGraphDestroy(g));
  return e;
}

static void run(const Ctx &c, const Var &v, cudaGraphExec_t ge, unsigned long long *ts) {
  if (v.kind == 0) launch_chain(c, v, ts);
  else if (v.kind == 1) CK(cudaGraphLaunch(ge, c.s));
  else k_mega<<<c.B, THREADS, 0, c.s>>>(c.dW, c.x0, c.x1, c.K, c.L, c.counters,
                                        c.work_ctrs, c.hwork_ctrs, v.flags, v.pf / 16,
                                        c.skew_hot, c.skew_mult, ts);
}

int main(int argc, char **argv) {
  int L = 144, reps = 25, B = 0;
  int skew_pct = 0, skew_mult = 1;
  std::vector<int> Ks;
  std::string tsdir, group = "all";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-L") L = atoi(argv[++i]);
    else if (a == "-r") reps = atoi(argv[++i]);
    else if (a == "-B") B = atoi(argv[++i]);
    else if (a == "-ts") tsdir = argv[++i];
    else if (a == "-g") group = argv[++i];  // all | base | dyn | pdl | gpdl
    else if (a == "-skew") {
      std::string s = argv[++i];
      size_t col = s.find(':');
      if (col != std::string::npos) {
        skew_pct = atoi(s.substr(0, col).c_str());
        skew_mult = atoi(s.substr(col + 1).c_str());
      } else {
        skew_pct = atoi(s.c_str());
        skew_mult = 4;
      }
    } else Ks.push_back(atoi(a.c_str()));
  }
  if (Ks.empty()) Ks = {2048, 2944, 4096, 5760, 8192};
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  if (B == 0) B = prop.multiProcessorCount;
  int skew_hot = (skew_pct > 0 && skew_mult > 1) ? std::max(1, (B * skew_pct + 50) / 100) : 0;
  if (skew_hot >= B) skew_hot = B / 2;
  fprintf(stderr, "%s (sm_%d%d): %d SMs, %d blocks x %d threads, L=%d, reps=%d, PDL=%d, group=%s, skew=%d%%:%dx (%d hot)\n",
          prop.name, prop.major, prop.minor, prop.multiProcessorCount, B, THREADS, L, reps, PDL,
          group.c_str(), skew_pct, skew_mult, skew_hot);
  if (PDL && prop.major < 9) {
    fprintf(stderr, "built with PDL=1 but this GPU is older than sm_90\n");
    return 2;
  }

  // launch and nodep are always run: they are the checksum and the no-boundary references.
  std::vector<Var> vars = {{"launch", 0, 0, 0, false, true}, {"nodep", 2, 1, 0, false, false}};
  bool all = group == "all";
  if (all || group == "base") {
    vars.push_back({"graph", 1, 0, 0, false, true});
    vars.push_back({"mega", 2, 0, 0, false, true});
    vars.push_back({"mega_pf64k", 2, 2, 64 << 10, false, true});
    vars.push_back({"mega_pf256k", 2, 2, 256 << 10, false, false});
  }
  if (all || group == "dyn") {
    vars.push_back({"mega_pf_adapt", 2, 3, 64 << 10, false, true});
    vars.push_back({"mega_pf_adapt128", 2, 3, 128 << 10, false, false});
    vars.push_back({"mega_steal", 2, 4, 0, false, true});
    vars.push_back({"mega_steal_pf", 2, 5, 64 << 10, false, true});
    vars.push_back({"mega_hsteal", 2, 6, 0, false, true});
    vars.push_back({"mega_hsteal_pf", 2, 7, 64 << 10, false, true});
  }
#if PDL
  if (all || group == "pdl") {
    vars.push_back({"pdl_end", 0, F_WAIT, 0, true, true});
    vars.push_back({"pdl", 0, F_WAIT | F_TRIG, 0, true, true});
    vars.push_back({"pdl_pf64k", 0, F_WAIT | F_TRIG | F_PF, 64 << 10, true, true});
    vars.push_back({"pdl_late_pf64k", 0, F_WAIT | F_TRIG_LATE | F_PF, 64 << 10, true, true});
    vars.push_back({"pdl_pf256k", 0, F_WAIT | F_TRIG | F_PF, 256 << 10, true, false});
  }
  if (all || group == "gpdl") {
    vars.push_back({"graph_pdl", 1, F_WAIT | F_TRIG, 0, true, true});
    vars.push_back({"graph_pdl_pf64k", 1, F_WAIT | F_TRIG | F_PF, 64 << 10, true, false});
    vars.push_back({"graph_pdl_late_pf64k", 1, F_WAIT | F_TRIG_LATE | F_PF, 64 << 10, true, true});
  }
#endif

  Ctx c;
  c.L = L; c.B = B; c.skew_hot = skew_hot; c.skew_mult = skew_mult;
  CK(cudaStreamCreate(&c.s));

  for (int K : Ks) {
    if (K > KMAX || K % 128) { fprintf(stderr, "skip K=%d\n", K); continue; }
    c.K = K;
    size_t bytes = (size_t)K * K * 4;
    int P = (int)std::min<size_t>(L, (size_t)12e9 / bytes);
    std::vector<float *> pool(P);
    for (int i = 0; i < P; ++i) {
      CK(cudaMalloc(&pool[i], bytes));
      k_init<<<1024, 256>>>(pool[i], (size_t)K * K, 1234567u + 7919u * i, sqrtf(3.0f / K));
    }
    c.hW.resize(L);
    for (int l = 0; l < L; ++l) c.hW[l] = pool[l % P];
    float *xinit; unsigned long long *ts;
    CK(cudaMalloc(&c.dW, L * sizeof(float *)));
    CK(cudaMemcpy(c.dW, c.hW.data(), L * sizeof(float *), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&c.x0, K * 4)); CK(cudaMalloc(&c.x1, K * 4)); CK(cudaMalloc(&xinit, K * 4));
    CK(cudaMalloc(&c.counters, L * sizeof(int)));
    CK(cudaMalloc(&c.work_ctrs, L * sizeof(int)));
    CK(cudaMalloc(&c.hwork_ctrs, L * HSTEAL_CLUSTERS * sizeof(int)));
    CK(cudaMalloc(&ts, (size_t)L * B * 3 * 8));
    std::vector<float> ones(K, 1.0f);
    CK(cudaMemcpy(xinit, ones.data(), K * 4, cudaMemcpyHostToDevice));

    std::vector<cudaGraphExec_t> ge(vars.size(), nullptr);
    for (size_t v = 0; v < vars.size(); ++v)
      if (vars[v].kind == 1) ge[v] = build_graph(c, vars[v], nullptr);

    std::vector<std::vector<double>> t(vars.size());
    std::vector<double> csum(vars.size(), 0.0);
    float *xres = (L & 1) ? c.x1 : c.x0;
    std::vector<float> hx(K);
    auto reset = [&]() {
      CK(cudaMemcpyAsync(c.x0, xinit, K * 4, cudaMemcpyDeviceToDevice, c.s));
      CK(cudaMemsetAsync(c.counters, 0, L * sizeof(int), c.s));
      CK(cudaMemsetAsync(c.work_ctrs, 0, L * sizeof(int), c.s));
      CK(cudaMemsetAsync(c.hwork_ctrs, 0, L * HSTEAL_CLUSTERS * sizeof(int), c.s));
      CK(cudaStreamSynchronize(c.s));
    };

    for (int rep = -3; rep < reps; ++rep) {  // negative reps are warm-up
      for (size_t v = 0; v < vars.size(); ++v) {
        reset();
        double a = now_ms();
        run(c, vars[v], ge[v], nullptr);
        CK(cudaStreamSynchronize(c.s));
        double e = now_ms() - a;
        if (rep >= 0) t[v].push_back(e);
        if (rep == reps - 1) {
          CK(cudaMemcpy(hx.data(), xres, K * 4, cudaMemcpyDeviceToHost));
          double s = 0; for (float f : hx) s += (double)f * f;
          csum[v] = s;
        }
      }
    }
    for (size_t v = 0; v < vars.size(); ++v) {
      std::sort(t[v].begin(), t[v].end());
      printf("{\"gpu\": \"%s\", \"K\": %d, \"L\": %d, \"blocks\": %d, \"bytes_per_layer\": %zu, "
             "\"skew_pct\": %d, \"skew_mult\": %d, "
             "\"variant\": \"%s\", \"median_ms\": %.4f, \"min_ms\": %.4f, \"p90_ms\": %.4f, "
             "\"checksum\": %.6e}\n",
             prop.name, K, L, B, bytes, skew_pct, skew_mult,
             vars[v].name.c_str(), t[v][t[v].size() / 2], t[v][0],
             t[v][(size_t)(t[v].size() * 0.9)], csum[v]);
    }
    fflush(stdout);

    if (!tsdir.empty()) {  // one timestamped run per selected variant
      for (size_t v = 0; v < vars.size(); ++v) {
        if (!vars[v].want_ts) continue;
        cudaGraphExec_t g = vars[v].kind == 1 ? build_graph(c, vars[v], ts) : nullptr;
        for (int pass = 0; pass < 2; ++pass) {  // first pass warms up, second is kept
          reset();
          CK(cudaMemset(ts, 0, (size_t)L * B * 3 * 8));
          run(c, vars[v], g, ts);
          CK(cudaStreamSynchronize(c.s));
        }
        std::vector<unsigned long long> h((size_t)L * B * 3);
        CK(cudaMemcpy(h.data(), ts, h.size() * 8, cudaMemcpyDeviceToHost));
        std::string fn = tsdir + "/ts_K" + std::to_string(K) + "_" + vars[v].name + ".bin";
        FILE *f = fopen(fn.c_str(), "wb");
        if (f) { fwrite(h.data(), 8, h.size(), f); fclose(f); }
        if (g) CK(cudaGraphExecDestroy(g));
      }
    }
    for (cudaGraphExec_t g : ge) if (g) CK(cudaGraphExecDestroy(g));
    for (float *p : pool) CK(cudaFree(p));
    CK(cudaFree(c.dW)); CK(cudaFree(c.x0)); CK(cudaFree(c.x1)); CK(cudaFree(xinit));
    CK(cudaFree(c.counters)); CK(cudaFree(c.work_ctrs)); CK(cudaFree(c.hwork_ctrs)); CK(cudaFree(ts));
  }
  return 0;
}
