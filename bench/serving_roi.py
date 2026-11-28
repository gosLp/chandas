"""Chandas Serving Cloud & $/1M-Token ROI Calculator (100% Real-Silicon Grounded).

Generates a unit-economics & GPU-fleet savings report directly from measured
silicon benchmarks across A100-SXM4-40GB (4x NV4) and GH200-480GB (sm_90):
  1. Sparse MoE (Qwen3-30B-A3B 48L) — A100 CuTe vs cuBLAS/Triton & GH200 CuTe vs Hopper PDL
  2. Dense TP=4 (Qwen3-8B 36L, 15.14 GB) — Real 4x A100 NV4 Chandas Split-K vs vLLM & CUDA Graph
  3. Mixed Prefill + Decode Co-Location — Real A100 (1.44x) & GH200 (7.60ms SLO) SM/L2 Partitioning

Usage: python3 bench/serving_roi.py [a100_shootout_jsonl]
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chandas.economics import (
    GPU_HOURLY_USD,
    compare_fleet_roi,
    compute_serving_economics,
    load_shootout_economics,
)


def print_header(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def load_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            if line.startswith("{"):
                rows.append(json.loads(line))
    return rows


def main():
    a100_shootout = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.path.join(ROOT, "results/shootout-cute-A100/all.jsonl")
    )
    gh200_shootout = os.path.join(ROOT, "results/shootout-cute-GH200-fast/cute.jsonl")
    tp4_path = os.path.join(ROOT, "results/tp4-overlap-A100/tp4.jsonl")
    cosched_a100_path = os.path.join(ROOT, "results/cosched-A100/cosched.jsonl")
    cosched_gh200_path = os.path.join(ROOT, "results/cosched-GH200/cosched.jsonl")

    print("Chandas Inference Cloud Economics Report (Cloud rates: A100=${:.2f}/hr, GH200=${:.2f}/hr)".format(
        GPU_HOURLY_USD["A100_40GB"], GPU_HOURLY_USD["GH200_96GB"]
    ))

    # 1A. Sparse MoE on A100
    if os.path.exists(a100_shootout):
        print_header("[1A] Sparse MoE Serving — A100-40GB (Qwen3-30B-A3B 48L, b=16, Zipf s=1.2, SLO<=35ms)")
        econs = load_shootout_economics(a100_shootout, gpu_key="A100_40GB", batch=16, zipf_s=1.2, tpot_slo_ms=35.0)
        print("  {:24s} {:>9s} {:>8s} {:>11s} {:>11s} {:>8s}".format(
            "Backend", "step_ms", "SLO_ok", "tok/s/GPU", "$/1M tok", "vs_Chandas"
        ))
        vc = econs.get("vcore_cute_compiled")
        for v in (
            "pytorch_cublas_graph",
            "triton_fused_moe_graph",
            "cute_graph",
            "cute_static_mega",
            "cute_flat_steal",
            "vcore_cute_compiled",
        ):
            if v not in econs:
                continue
            e = econs[v]
            ratio = (e["usd_per_1m_tok"] / vc["usd_per_1m_tok"]) if vc else 1.0
            print("  {:24s} {:8.2f}ms {:>8s} {:10.1f}  ${:9.4f}   {:5.2f}x".format(
                v, e["step_ms"], "PASS" if e["slo_ok"] else "FAIL",
                e["eff_tok_per_s"], e["usd_per_1m_tok"], ratio
            ))
        if vc:
            for base_key, label in (
                ("pytorch_cublas_graph", "PyTorch + cuBLAS + CUDA Graph"),
                ("cute_static_mega", "CuTe Static Megakernel (MPK-style)"),
                ("triton_fused_moe_graph", "Triton 3.8 Fused MoE + CUDA Graph"),
            ):
                if base_key in econs:
                    roi = compare_fleet_roi(econs[base_key], vc, target_tok_per_s=100000.0)
                    print("  100k tok/s ROI vs {:34s}: {} -> {} A100s (saves {} GPUs = ${:,.0f}/yr, {:+.1f}%)".format(
                        label, roi["baseline_gpus"], roi["chandas_gpus"],
                        roi["gpus_saved"], roi["annual_savings_usd"], -roi["cost_reduction_pct"]
                    ))

    # 1B. Sparse MoE on GH200 (sm_90, PDL=1)
    if os.path.exists(gh200_shootout):
        print_header("[1B] Sparse MoE Serving — GH200-480GB sm_90 (Qwen3-30B-A3B 48L, b=16, Zipf s=1.8, SLO<=10ms)")
        econs_gh = load_shootout_economics(gh200_shootout, gpu_key="GH200_96GB", batch=16, zipf_s=1.8, tpot_slo_ms=10.0)
        vc_gh = econs_gh.get("vcore_cute_compiled")
        for v in ("cute_graph", "cute_graph_pdl", "cute_static_mega", "cute_flat_steal", "vcore_cute_compiled"):
            if v not in econs_gh:
                continue
            e = econs_gh[v]
            ratio = (e["usd_per_1m_tok"] / vc_gh["usd_per_1m_tok"]) if vc_gh else 1.0
            print("  {:24s} {:8.2f}ms {:>8s} {:10.1f}  ${:9.4f}   {:5.2f}x".format(
                v, e["step_ms"], "PASS" if e["slo_ok"] else "FAIL",
                e["eff_tok_per_s"], e["usd_per_1m_tok"], ratio
            ))
        if vc_gh and "cute_graph_pdl" in econs_gh:
            roi_pdl = compare_fleet_roi(econs_gh["cute_graph_pdl"], vc_gh, target_tok_per_s=100000.0)
            roi_mega = compare_fleet_roi(econs_gh["cute_static_mega"], vc_gh, target_tok_per_s=100000.0)
            print("  100k tok/s ROI vs Hopper Hardware PDL : {} -> {} GH200s (saves {} GPUs = ${:,.0f}/yr, -{:.1f}%)".format(
                roi_pdl["baseline_gpus"], roi_pdl["chandas_gpus"],
                roi_pdl["gpus_saved"], roi_pdl["annual_savings_usd"], roi_pdl["cost_reduction_pct"]
            ))
            print("  100k tok/s ROI vs CuTe Static Mega    : {} -> {} GH200s (saves {} GPUs = ${:,.0f}/yr, -{:.1f}%)".format(
                roi_mega["baseline_gpus"], roi_mega["chandas_gpus"],
                roi_mega["gpus_saved"], roi_mega["annual_savings_usd"], roi_mega["cost_reduction_pct"]
            ))

    # 2. Dense Qwen3-8B TP=4 on REAL 4x A100 NV4 silicon
    tp4_rows = load_jsonl(tp4_path)
    if tp4_rows:
        print_header("[2] Low-Latency Dense TP=4 — REAL 4x A100 NV4 (Qwen3-8B 36L, 15.14 GB, b=16, SLO<=7ms)")
        b16 = {r["variant"]: r for r in tp4_rows if r["batch"] == 16}
        b1 = {r["variant"]: r for r in tp4_rows if r["batch"] == 1}
        vllm_tp4 = compute_serving_economics("vLLM TP=4 (measured)", "A100_40GB", 4, 16, 6.59, tpot_slo_ms=7.0)
        graph_tp4 = compute_serving_economics("CuTe Graph TP=4 (measured)", "A100_40GB", 4, 16, b16["tp4_graph_sync"]["median_ms"], tpot_slo_ms=7.0)
        mega_tp4 = compute_serving_economics("CuTe Mega TP=4 (measured)", "A100_40GB", 4, 16, b16["tp4_mega_nosplit"]["median_ms"], tpot_slo_ms=7.0)
        vc_tp4 = compute_serving_economics("Chandas Split-K TP=4 (measured)", "A100_40GB", 4, 16, b16["tp4_vcore_splitk"]["median_ms"], tpot_slo_ms=7.0)
        for label, e in (
            ("CuTe Graph Sync (4x A100)", graph_tp4),
            ("CuTe Mega NoSplit (MPK)", mega_tp4),
            ("vLLM TP=4 (measured)", vllm_tp4),
            ("Chandas TP-SplitK (measured)", vc_tp4),
        ):
            print("  {:28s} step={:5.2f}ms ({}) eff={:6.0f} tok/s  ${:.4f}/1M tok".format(
                label, e["step_ms"], "PASS" if e["slo_ok"] else "FAIL",
                e["eff_tok_per_s"], e["usd_per_1m_tok"]
            ))
        print("  (At batch=1 low-latency: vLLM=6.61ms vs Chandas TP-SplitK={:.2f}ms = {:.2f}x faster, {:.0f} GB/s agg!)".format(
            b1["tp4_vcore_splitk"]["median_ms"],
            6.61 / b1["tp4_vcore_splitk"]["median_ms"],
            b1["tp4_vcore_splitk"]["agg_gbps"],
        ))
        roi_vllm = compare_fleet_roi(vllm_tp4, vc_tp4, target_tok_per_s=100000.0)
        roi_graph = compare_fleet_roi(graph_tp4, vc_tp4, target_tok_per_s=100000.0)
        print("  100k tok/s Fleet ROI vs vLLM TP=4       : {} -> {} A100s (saves {} GPUs = ${:,.0f}/yr, -{:.1f}%)".format(
            roi_vllm["baseline_gpus"], roi_vllm["chandas_gpus"],
            roi_vllm["gpus_saved"], roi_vllm["annual_savings_usd"], roi_vllm["cost_reduction_pct"]
        ))
        print("  100k tok/s Fleet ROI vs CuTe Graph TP=4 : {} -> {} A100s (saves {} GPUs = ${:,.0f}/yr, -{:.1f}%)".format(
            roi_graph["baseline_gpus"], roi_graph["chandas_gpus"],
            roi_graph["gpus_saved"], roi_graph["annual_savings_usd"], roi_graph["cost_reduction_pct"]
        ))

    # 3. Mixed Prefill + Decode Co-Location — REAL A100 & GH200 silicon
    ca = load_jsonl(cosched_a100_path)
    cg = load_jsonl(cosched_gh200_path)
    if ca or cg:
        print_header("[3] Mixed Prefill + Decode Co-Location — REAL A100 & GH200 Silicon (15.10 GB Decode + M=512 Prefill)")
        print("  Historical baselines on A100: vLLM Chunked Prefill = 46.0-159.2ms (1.05x) | CUDA MPS = 71.7ms (1.09x)")
        if ca:
            cs = [r for r in ca if r["mode"] == "concurrent_streams"][0]
            best = max([r for r in ca if r["mode"] == "vcore_spatial"], key=lambda x: x["combined_eff"])
            print("  A100 2-Stream Graphs (measured)  : dec_tpot={:5.2f}ms ({:.2f}x), pre={:.2f}x -> combined_eff={:.3f}x".format(
                cs["dec_tpot_ms"], cs["dec_frac"], cs["pre_frac"], cs["combined_eff"]
            ))
            print("  A100 Chandas Spatial {:.0f}/{:.0f} (meas.): dec_tpot={:5.2f}ms ({:.2f}x), pre={:.2f}x -> combined_eff={:.3f}x (+{:.1f}% free GPU!)".format(
                best["dec_sm_frac"] * 100, (1 - best["dec_sm_frac"]) * 100,
                best["dec_tpot_ms"], best["dec_frac"], best["pre_frac"], best["combined_eff"],
                (best["combined_eff"] - 1.0) * 100.0
            ))
            gpu_red = (1.0 - 1.0 / best["combined_eff"]) * 100.0
            print("  -> A100 Fleet Impact: {:.1f}% fewer GPUs vs disaggregated/time-sliced serving ({:.1f}% fewer vs MPS 1.09x)!".format(
                gpu_red, (1.0 - 1.09 / best["combined_eff"]) * 100.0
            ))
        if cg:
            csg = [r for r in cg if r["mode"] == "concurrent_streams"][0]
            slo_g = [r for r in cg if r["mode"] == "vcore_spatial" and r["dec_sm_frac"] >= 0.70][0]
            print("  GH200 2-Stream Graphs (measured) : dec_tpot={:5.2f}ms ({:.2f}x), pre={:.2f}x -> combined_eff={:.3f}x".format(
                csg["dec_tpot_ms"], csg["dec_frac"], csg["pre_frac"], csg["combined_eff"]
            ))
            print("  GH200 Chandas Spatial {:.0f}/{:.0f} (meas): dec_tpot={:5.2f}ms ({:.2f}x, {:.0f}% faster TPOT!), pre={:.2f}x -> combined_eff={:.3f}x".format(
                slo_g["dec_sm_frac"] * 100, (1 - slo_g["dec_sm_frac"]) * 100,
                slo_g["dec_tpot_ms"], slo_g["dec_frac"],
                (csg["dec_tpot_ms"] / slo_g["dec_tpot_ms"] - 1.0) * 100.0,
                slo_g["pre_frac"], slo_g["combined_eff"]
            ))


if __name__ == "__main__":
    main()
