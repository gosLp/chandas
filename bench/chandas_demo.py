"""End-to-end demonstration of the Chandas compiler IR, cost model, and lowering optimizer.

Usage: python3 bench/chandas_demo.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chandas import (
    A100_40GB,
    GH200_96GB,
    EdgeLowering,
    emit_execution_plan,
    estimate_graph_latency_ms,
    make_moe_decode_graph,
    make_prefill_chunk_graph,
    make_qwen3_decode_graph,
    optimize_coschedule,
    optimize_graph,
)


def set_uniform_lowering(graph, mechanism, pf_bytes=0, tiles_per_sm=1):
    for e in graph.edges:
        e.lowering = EdgeLowering(mechanism, pf_bytes, tiles_per_sm)
    return graph


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


section("[1] Qwen3-8B Decode (batch=1, ctx=512): Static CUDA Graph vs Chandas Optimizer")
for hw in (A100_40GB, GH200_96GB):
    print("\nTarget: {}".format(hw))
    print("  {:4s}  {:9s}  {:9s}  {:9s}  {:10s}  {}".format(
        "TP", "floor_ms", "graph_ms", "chandas_ms", "edge_save", "lowered_mechanisms"
    ))
    for tp in (1, 2, 4):
        g_base = set_uniform_lowering(make_qwen3_decode_graph(tp=tp, ctx_len=512, hw=hw), "graph")
        est_base = estimate_graph_latency_ms(g_base, hw)
        g_opt, _ = optimize_graph(make_qwen3_decode_graph(tp=tp, ctx_len=512, hw=hw), hw)
        plan = emit_execution_plan(g_opt, hw)
        est_opt = plan["estimated"]
        edge_save = (1.0 - est_opt["total_edge_ms"] / max(1e-9, est_base["total_edge_ms"])) * 100.0
        print("  {:4d}  {:9.2f}  {:9.2f}  {:9.2f}  {:8.1f}%   {}".format(
            tp,
            est_opt["hbm_floor_ms"],
            est_base["total_ms"],
            est_opt["total_ms"],
            edge_save,
            plan["mechanism_histogram"],
        ))


section("[2] Dynamic / Irregular MoE Decode (32 layers, 8 active experts, 3.5x routing skew)")
for hw in (A100_40GB, GH200_96GB):
    g_graph = set_uniform_lowering(make_moe_decode_graph(32, 8, 3.5, batch=8, hw=hw), "graph")
    g_mega = set_uniform_lowering(make_moe_decode_graph(32, 8, 3.5, batch=8, hw=hw), "mega")
    g_opt, _ = optimize_graph(make_moe_decode_graph(32, 8, 3.5, batch=8, hw=hw), hw)
    e_graph = estimate_graph_latency_ms(g_graph, hw)
    e_mega = estimate_graph_latency_ms(g_mega, hw)
    plan = emit_execution_plan(g_opt, hw)
    e_opt = plan["estimated"]
    print("\nTarget: {}".format(hw))
    print("  CUDA Graph (static)  : {:6.2f} ms  (edge overhead {:5.2f} ms)".format(
        e_graph["total_ms"], e_graph["total_edge_ms"]
    ))
    print("  Persistent Mega      : {:6.2f} ms  (edge overhead {:5.2f} ms)".format(
        e_mega["total_ms"], e_mega["total_edge_ms"]
    ))
    print("  Chandas Optimized      : {:6.2f} ms  (edge overhead {:5.2f} ms)  [{:.2f}x vs graph]".format(
        e_opt["total_ms"], e_opt["total_edge_ms"], e_graph["total_ms"] / e_opt["total_ms"]
    ))
    print("  Lowering plan        : {}".format(plan["mechanism_histogram"]))


section("[3] Heterogeneous Co-Scheduling: Qwen3-8B Decode (c=16) + Prefill Chunk (512 tok)")
for hw, slo in ((A100_40GB, 20.0), (GH200_96GB, 10.0)):
    dec = make_qwen3_decode_graph(tp=1, ctx_len=512, batch=16, hw=hw)
    pre = make_prefill_chunk_graph(tokens=512, hw=hw)
    res = optimize_coschedule(dec, pre, hw, decode_tpot_slo_ms=slo)
    print("\nTarget: {} (decode TPOT SLO <= {:.1f} ms)".format(hw.name, slo))
    for name in ("timeslice", "mps_uncontrolled"):
        b = res["baselines"][name]
        print("  {:18s}: decode={:4.0%} (TPOT {:5.1f} ms) + prefill={:4.0%} => sum={:.2f}".format(
            name, b["decode_frac"], b["decode_tpot_ms"], b["prefill_frac"], b["combined_efficiency"]
        ))
    be = res["best_eval"]
    bp = res["best_plan"]
    print("  {:18s}: decode={:4.0%} (TPOT {:5.1f} ms) + prefill={:4.0%} => sum={:.2f}  "
          "[SM {:.0%}/{:.0%}, BW {:.0%}/{:.0%}, L2_iso={}]".format(
              "chandas_partitioned",
              be["decode_frac"],
              be["decode_tpot_ms"],
              be["prefill_frac"],
              be["combined_efficiency"],
              bp["decode_sm_frac"],
              bp["prefill_sm_frac"],
              bp["decode_bw_frac"],
              bp["prefill_bw_frac"],
              bp["l2_isolation"],
          ))
