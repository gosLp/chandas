"""Head-to-head SOTA baselines on the exact same 24-layer bf16 Qwen3-30B-A3B MoE geometry:
  1. PyTorch + NVIDIA cuBLAS (bf16 TensorCores, per-active-expert loop captured in CUDA Graph)
  2. Autotuned Triton Fused MoE (`@triton.autotune` + `@triton.jit` `tl.dot` TensorCores,
     vLLM-style token-sorted grouped MoE captured in CUDA Graph, verified finite rel_l2_err!)

Emits identical JSONL schema to Chandas-CuTe so results merge into one apples-to-apples table.
Usage: python bench/moe_codegen/shootout_baselines.py <out.jsonl>
"""
import json
import math
import sys
import time

import torch
import triton
import triton.language as tl

H_DIM = 2048
QKV_DIM = 3072
I_EXP = 768
NUM_EXPERTS = 64
TOP_K = 8
NUM_LAYERS = 24
POOL_LAYERS = 4


def _moe_autotune_configs():
    return [
        triton.Config({"BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 128}, num_warps=8, num_stages=3),
    ]


@triton.autotune(configs=_moe_autotune_configs(), key=["N", "K", "batch_key"])
@triton.jit
def triton_fused_moe_gu_kernel(
    x_ptr, w_gate_ptr, w_up_ptr, out_ptr,
    sorted_tok_ptr, expert_ids_ptr, num_tokens_padded_ptr,
    stride_xm, stride_xk,
    stride_we, stride_wn, stride_wk,
    stride_om, stride_on,
    N: tl.constexpr, K: tl.constexpr, batch_key: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    num_padded = tl.load(num_tokens_padded_ptr)
    if pid_m * BLOCK_M >= num_padded:
        return

    exp_id = tl.load(expert_ids_ptr + pid_m)
    if exp_id < 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    tok_ids = tl.load(sorted_tok_ptr + offs_m, mask=offs_m < num_padded, other=-1)
    m_mask = tok_ids >= 0
    safe_tok = tl.where(m_mask, tok_ids, 0)

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    wg_base = w_gate_ptr + exp_id * stride_we
    wu_base = w_up_ptr + exp_id * stride_we

    for k in range(0, K, BLOCK_K):
        k_offs = k + offs_k
        a = tl.load(
            x_ptr + safe_tok[:, None] * stride_xm + k_offs[None, :] * stride_xk,
            mask=m_mask[:, None] & (k_offs[None, :] < K),
            other=0.0,
        )
        bg = tl.load(
            wg_base + offs_n[None, :] * stride_wn + k_offs[:, None] * stride_wk,
            mask=(offs_n[None, :] < N) & (k_offs[:, None] < K),
            other=0.0,
        )
        bu = tl.load(
            wu_base + offs_n[None, :] * stride_wn + k_offs[:, None] * stride_wk,
            mask=(offs_n[None, :] < N) & (k_offs[:, None] < K),
            other=0.0,
        )
        acc_g += tl.dot(a, bg)
        acc_u += tl.dot(a, bu)

    silu_g = acc_g * tl.sigmoid(acc_g)
    res = (silu_g * acc_u).to(tl.bfloat16)
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        res,
        mask=m_mask[:, None] & (offs_n[None, :] < N),
    )


@triton.autotune(configs=_moe_autotune_configs(), key=["N", "K", "batch_key"])
@triton.jit
def triton_fused_moe_dn_kernel(
    mid_ptr, w_dn_ptr, out_ptr,
    sorted_tok_ptr, sorted_wt_ptr, expert_ids_ptr, num_tokens_padded_ptr,
    stride_mm, stride_mk,
    stride_we, stride_wn, stride_wk,
    stride_om, stride_on,
    N: tl.constexpr, K: tl.constexpr, batch_key: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    num_padded = tl.load(num_tokens_padded_ptr)
    if pid_m * BLOCK_M >= num_padded:
        return

    exp_id = tl.load(expert_ids_ptr + pid_m)
    if exp_id < 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    tok_ids = tl.load(sorted_tok_ptr + offs_m, mask=offs_m < num_padded, other=-1)
    wts = tl.load(sorted_wt_ptr + offs_m, mask=offs_m < num_padded, other=0.0)
    m_mask = tok_ids >= 0

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    wd_base = w_dn_ptr + exp_id * stride_we

    for k in range(0, K, BLOCK_K):
        k_offs = k + offs_k
        a = tl.load(
            mid_ptr + offs_m[:, None] * stride_mm + k_offs[None, :] * stride_mk,
            mask=m_mask[:, None] & (k_offs[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            wd_base + offs_n[None, :] * stride_wn + k_offs[:, None] * stride_wk,
            mask=(offs_n[None, :] < N) & (k_offs[:, None] < K),
            other=0.0,
        )
        acc += tl.dot(a, b)

    weighted = acc * wts[:, None]
    safe_tok = tl.where(m_mask, tok_ids, 0)
    tl.atomic_add(
        out_ptr + safe_tok[:, None] * stride_om + offs_n[None, :] * stride_on,
        weighted,
        mask=m_mask[:, None] & (offs_n[None, :] < N),
    )


def build_zipf_routing(batch, zipf_s):
    """Exact same deterministic Zipfian routing generator as vcore/codegen_cute.py."""
    cdf = []
    s = 0.0
    for e in range(NUM_EXPERTS):
        s += 1.0 / ((e + 1) ** zipf_s)
        cdf.append(s)
    cdf = [c / s for c in cdf]

    rng = 20261127
    def next_u():
        nonlocal rng
        rng = (rng ^ ((rng << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF
        rng = (rng ^ (rng >> 17)) & 0xFFFFFFFF
        rng = (rng ^ ((rng << 5) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return float(rng & 0xFFFFFF) / float(0x1000000)

    import bisect
    layers = []
    total_active = 0
    skew_sum = 0.0
    for l in range(NUM_LAYERS):
        shift = (l * 11) % NUM_EXPERTS
        buckets = [[] for _ in range(NUM_EXPERTS)]
        for t in range(batch):
            chosen = []
            while len(chosen) < TOP_K:
                u = next_u()
                rank = min(NUM_EXPERTS - 1, bisect.bisect_left(cdf, u))
                e = (rank + shift) % NUM_EXPERTS
                if e not in chosen:
                    chosen.append(e)
            ws = [1.0 / (k + 1) for k in range(TOP_K)]
            wsum = sum(ws)
            for k, e in enumerate(chosen):
                buckets[e].append((t, ws[k] / wsum))
        active = [(e, b) for e, b in enumerate(buckets) if b]
        total_active += len(active)
        max_m = max(len(b) for _, b in active)
        skew_sum += max_m / (batch * TOP_K / NUM_EXPERTS)
        layers.append(active)

    dense_bytes = NUM_LAYERS * (QKV_DIM * H_DIM + H_DIM * H_DIM) * 2
    exp_bytes = total_active * (3 * I_EXP * H_DIM) * 2
    return layers, dense_bytes + exp_bytes, skew_sum / NUM_LAYERS


def main():
    out_path = sys.argv[1]
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    torch.manual_seed(0)

    # Allocate 4 distinct layer weight pools in bf16 (same 2.5 GB VRAM & uniform [-0.02, 0.02] scale as CuTe!)
    pool = []
    for _ in range(POOL_LAYERS):
        pool.append({
            "w_qkv": torch.empty((QKV_DIM, H_DIM), dtype=torch.bfloat16, device=device).uniform_(-0.02, 0.02),
            "w_o": torch.empty((H_DIM, H_DIM), dtype=torch.bfloat16, device=device).uniform_(-0.02, 0.02),
            "w_gate": torch.empty((NUM_EXPERTS, I_EXP, H_DIM), dtype=torch.bfloat16, device=device).uniform_(-0.02, 0.02),
            "w_up": torch.empty((NUM_EXPERTS, I_EXP, H_DIM), dtype=torch.bfloat16, device=device).uniform_(-0.02, 0.02),
            "w_down": torch.empty((NUM_EXPERTS, H_DIM, I_EXP), dtype=torch.bfloat16, device=device).uniform_(-0.02, 0.02),
        })

    rows = []
    BLOCK_M = 16
    reps = 20

    for batch in (1, 8, 16):
        x_init = torch.empty((batch, H_DIM), dtype=torch.float32, device=device).uniform_(-0.5, 0.5)
        for zipf_s in (0.0, 1.2, 1.8):
            layers, active_bytes, avg_skew = build_zipf_routing(batch, zipf_s)

            # Prebuild Triton vLLM-style block-padded token sorting arrays per layer
            triton_meta = []
            cublas_meta = []
            max_m_blocks = 0
            for active in layers:
                s_tok, s_wt, e_ids = [], [], []
                c_list = []
                for e, pairs in active:
                    toks = [p[0] for p in pairs]
                    wts = [p[1] for p in pairs]
                    c_list.append((
                        e,
                        torch.tensor(toks, dtype=torch.long, device=device),
                        torch.tensor(wts, dtype=torch.float32, device=device).unsqueeze(1),
                    ))
                    pad = ((len(pairs) + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
                    for b_i in range(pad // BLOCK_M):
                        e_ids.append(e)
                    s_tok.extend(toks + [-1] * (pad - len(pairs)))
                    s_wt.extend(wts + [0.0] * (pad - len(pairs)))
                max_m_blocks = max(max_m_blocks, len(e_ids))
                triton_meta.append((
                    torch.tensor(s_tok, dtype=torch.int32, device=device),
                    torch.tensor(s_wt, dtype=torch.float32, device=device),
                    torch.tensor(e_ids, dtype=torch.int32, device=device),
                    torch.tensor([len(s_tok)], dtype=torch.int32, device=device),
                    len(e_ids),
                ))
                cublas_meta.append(c_list)

            moe_mid_buf = torch.empty((max_m_blocks * BLOCK_M, I_EXP), dtype=torch.bfloat16, device=device)

            # ---- Baseline A: PyTorch + cuBLAS bf16 captured in CUDA Graph ----
            def run_cublas(x):
                for l in range(NUM_LAYERS):
                    W = pool[l % POOL_LAYERS]
                    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                    xn = (x * rms).to(torch.bfloat16)
                    qkv = torch.matmul(xn, W["w_qkv"].t())
                    o = torch.matmul(qkv[:, :H_DIM], W["w_o"].t())
                    x_out = x + o.float()
                    x_mid = x_out.to(torch.bfloat16)
                    for e, tidx, wts in cublas_meta[l]:
                        xm = x_mid.index_select(0, tidx)
                        g = torch.matmul(xm, W["w_gate"][e].t()).float()
                        u = torch.matmul(xm, W["w_up"][e].t()).float()
                        mid = (torch.nn.functional.silu(g) * u).to(torch.bfloat16)
                        dn = torch.matmul(mid, W["w_down"][e].t()).float() * wts
                        x_out.index_add_(0, tidx, dn)
                    x = x_out
                return x

            # Warmup & capture cuBLAS CUDA Graph
            x_in_cb = x_init.clone()
            for _ in range(2):
                _ = run_cublas(x_in_cb)
            torch.cuda.synchronize()
            g_cb = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_cb):
                y_cb = run_cublas(x_in_cb)
            torch.cuda.synchronize()

            t_cb = []
            for rep in range(-3, reps):
                x_in_cb.copy_(x_init)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                g_cb.replay()
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1e3
                if rep >= 0:
                    t_cb.append(dt)
            t_cb.sort()
            med_cb = t_cb[len(t_cb) // 2]

            # ---- Baseline B: Triton 3.8.0 Fused MoE (`tl.dot` TensorCores) + CUDA Graph ----
            def run_triton(x):
                for l in range(NUM_LAYERS):
                    W = pool[l % POOL_LAYERS]
                    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                    xn = (x * rms).to(torch.bfloat16)
                    qkv = torch.matmul(xn, W["w_qkv"].t())
                    o = torch.matmul(qkv[:, :H_DIM], W["w_o"].t())
                    x_out = x + o.float()
                    x_mid = x_out.to(torch.bfloat16)
                    s_tok, s_wt, e_ids, num_pad, n_mblk = triton_meta[l]
                    grid_gu = lambda meta: (n_mblk * triton.cdiv(I_EXP, meta["BLOCK_N"]),)
                    triton_fused_moe_gu_kernel[grid_gu](
                        x_mid, W["w_gate"], W["w_up"], moe_mid_buf,
                        s_tok, e_ids, num_pad,
                        x_mid.stride(0), x_mid.stride(1),
                        W["w_gate"].stride(0), W["w_gate"].stride(1), W["w_gate"].stride(2),
                        moe_mid_buf.stride(0), moe_mid_buf.stride(1),
                        N=I_EXP, K=H_DIM, batch_key=batch, BLOCK_M=BLOCK_M,
                    )
                    grid_dn = lambda meta: (n_mblk * triton.cdiv(H_DIM, meta["BLOCK_N"]),)
                    triton_fused_moe_dn_kernel[grid_dn](
                        moe_mid_buf, W["w_down"], x_out,
                        s_tok, s_wt, e_ids, num_pad,
                        moe_mid_buf.stride(0), moe_mid_buf.stride(1),
                        W["w_down"].stride(0), W["w_down"].stride(1), W["w_down"].stride(2),
                        x_out.stride(0), x_out.stride(1),
                        N=H_DIM, K=I_EXP, batch_key=batch, BLOCK_M=BLOCK_M,
                    )
                    x = x_out
                return x

            x_in_tr = x_init.clone()
            for _ in range(3):
                x_in_tr.copy_(x_init)
                _ = run_triton(x_in_tr)
            torch.cuda.synchronize()
            x_in_tr.copy_(x_init)
            g_tr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_tr):
                y_tr = run_triton(x_in_tr)
            torch.cuda.synchronize()

            t_tr = []
            for rep in range(-3, reps):
                x_in_tr.copy_(x_init)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                g_tr.replay()
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1e3
                if rep >= 0:
                    t_tr.append(dt)
            t_tr.sort()
            med_tr = t_tr[len(t_tr) // 2]

            # Check strict finite numerical agreement between cuBLAS and autotuned Triton
            assert torch.isfinite(y_cb).all(), "cuBLAS reference produced non-finite output!"
            assert torch.isfinite(y_tr).all(), "Triton Fused MoE produced non-finite output!"
            err_tr = float((y_tr - y_cb).norm().item() / max(1e-12, y_cb.norm().item()))
            assert math.isfinite(err_tr) and err_tr < 0.05, "Triton rel_l2_err out of bounds: {}".format(err_tr)

            for name, med, mn, err in (
                ("pytorch_cublas_graph", med_cb, t_cb[0], 0.0),
                ("triton_fused_moe_graph", med_tr, t_tr[0], err_tr),
            ):
                row = {
                    "gpu": gpu_name,
                    "batch": batch,
                    "zipf_s": zipf_s,
                    "avg_skew": round(avg_skew, 2),
                    "layers": NUM_LAYERS,
                    "active_mb": round(active_bytes / 1e6, 1),
                    "variant": name,
                    "median_ms": round(med, 4),
                    "min_ms": round(mn, 4),
                    "eff_gbps": round((active_bytes / 1e9) / (med / 1e3), 1),
                    "rel_l2_err": err,
                }
                rows.append(row)
                print(json.dumps(row), flush=True)

            del g_cb, g_tr

    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
