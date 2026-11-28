"""Chandas Cost- and Resource-Aware Lowering Optimizer.

Takes a ChandasGraph + HardwareSpec (and optional latency SLO) and automatically
selects per-edge lowering mechanisms, L2-safe prefetch budgets, dynamic
work-stealing tile granularity, and heterogeneous co-scheduling partitions.
"""
import copy

from chandas.cost import estimate_coschedule, estimate_edge_cost_us, estimate_graph_latency_ms
from chandas.ir import CoSchedulePlan, EdgeLowering


def _candidate_lowerings(src, dst, edge, hw, allow_megakernel=True):
    """Enumerate legal, hardware-valid candidate lowerings for one DepEdge."""
    cands = [
        EdgeLowering("graph", 0, 1, 0.0, "CUDA graph hardware-chained launch"),
    ]

    # Collective edges can also attempt tile-pipelined comm/compute overlap
    if edge.kind == "collective_sync" or src.resources.comm_bytes > 0:
        pf_cap = min(64 * 1024, hw.l2_prefetch_budget_per_sm()) if (edge.hoistable_bytes and edge.hoistable_bytes > 0) else 0
        cands.append(
            EdgeLowering(
                "comm_overlap",
                pf_cap,
                1,
                0.0,
                "Tile-pipelined NVLink collective overlap with adjacent projection",
            )
        )

    # Hopper / Blackwell Programmatic Dependent Launch
    if hw.supports_pdl:
        cands.append(
            EdgeLowering("graph_pdl", 0, 1, 0.0, "Hardware PDL in CUDA graph (no megakernel tax)")
        )
        if edge.hoistable_bytes and edge.hoistable_bytes > 0:
            # L2-bounded prefetch candidate (never exceed safe L2 budget per SM)
            pf_cap = min(64 * 1024, hw.l2_prefetch_budget_per_sm())
            cands.append(
                EdgeLowering(
                    "graph_pdl_late_pf",
                    pf_cap,
                    1,
                    0.85,
                    "Late-triggered PDL (85%) + L2-bounded weight prefetch",
                )
            )

    # Persistent kernel lowerings (disfavored if dynamic_shape breaks static task graphs,
    # unless using dynamic work-stealing queues!)
    if allow_megakernel:
        if not src.skew.dynamic_shape:
            cands.append(EdgeLowering("mega", 0, 1, 0.0, "Persistent kernel atomic barrier"))
            if edge.hoistable_bytes and edge.hoistable_bytes > 0:
                pf_cap = min(64 * 1024, hw.l2_prefetch_budget_per_sm())
                cands.append(
                    EdgeLowering(
                        "mega_pf_static",
                        pf_cap,
                        1,
                        0.0,
                        "Persistent barrier + unconditional L2-bounded prefetch",
                    )
                )
                cands.append(
                    EdgeLowering(
                        "mega_pf_adapt",
                        pf_cap,
                        1,
                        0.0,
                        "Persistent barrier + opportunistic wait-loop prefetch (zero straggler tax)",
                    )
                )
                # Also consider larger adaptive cap when L2 is large (e.g., GH200 50 MB L2)
                if hw.l2_prefetch_budget_per_sm() >= 128 * 1024:
                    cands.append(
                        EdgeLowering(
                            "mega_pf_adapt",
                            128 * 1024,
                            1,
                            0.0,
                            "Persistent barrier + 128 KB opportunistic wait-loop prefetch",
                        )
                    )

        # Dynamic work-stealing works even for dynamic/irregular shapes if decomposable!
        if src.skew.decomposable_tiles >= 2 * hw.num_sms:
            cands.append(
                EdgeLowering(
                    "mega_steal",
                    0,
                    4,
                    0.0,
                    "Flat global 4x-tile work-stealing queue to absorb runtime skew",
                )
            )
            cands.append(
                EdgeLowering(
                    "mega_hsteal",
                    0,
                    4,
                    0.0,
                    "Hierarchical 8-cluster 4x-tile work-stealing queue (low L2 atomic contention)",
                )
            )
            if edge.hoistable_bytes and edge.hoistable_bytes > 0:
                pf_cap = min(64 * 1024, hw.l2_prefetch_budget_per_sm())
                cands.append(
                    EdgeLowering(
                        "mega_steal_pf",
                        pf_cap,
                        4,
                        0.0,
                        "Flat 4x-tile work-stealing + opportunistic shared-L2 prefetch",
                    )
                )
                cands.append(
                    EdgeLowering(
                        "mega_hsteal_pf",
                        pf_cap,
                        4,
                        0.0,
                        "Hierarchical 8-cluster work-stealing + opportunistic shared-L2 prefetch",
                    )
                )

    return cands


def optimize_graph(graph, hw, allow_megakernel=True):
    """Return an optimized copy of `graph` with best EdgeLowering chosen per edge."""
    opt = copy.deepcopy(graph)
    decisions = []

    for edge in opt.edges:
        src = opt.nodes[edge.src]
        dst = opt.nodes[edge.dst]
        cands = _candidate_lowerings(src, dst, edge, hw, allow_megakernel=allow_megakernel)

        best_lw = None
        best_rep = None
        cand_scores = []
        for lw in cands:
            rep = estimate_edge_cost_us(src, dst, edge, hw, lowering=lw)
            cand_scores.append((lw.mechanism, lw.prefetch_bytes_per_sm, rep["total_edge_us"]))
            if best_rep is None or rep["total_edge_us"] < best_rep["total_edge_us"]:
                best_lw = lw
                best_rep = rep

        edge.lowering = best_lw
        decisions.append({
            "edge": "{} -> {}".format(edge.src, edge.dst),
            "chosen": best_lw.to_dict(),
            "predicted_edge_us": round(best_rep["total_edge_us"], 3),
            "breakdown": {k: round(v, 3) for k, v in best_rep.items()},
            "alternatives": [
                {"mechanism": m, "pf_bytes": p, "edge_us": round(u, 3)}
                for m, p, u in sorted(cand_scores, key=lambda x: x[2])[:4]
            ],
        })

    summary = estimate_graph_latency_ms(opt, hw)
    return opt, {"summary": summary, "decisions": decisions}


def optimize_coschedule(decode_graph, prefill_graph, hw, decode_tpot_slo_ms=None):
    """Find the best spatial SM/BW/L2 partition for concurrent decode + prefill.

    Maximizes combined_efficiency (decode_frac + prefill_frac) subject to
    decode_tpot_ms <= decode_tpot_slo_ms (if provided).
    """
    baselines = {}
    for mode in ("timeslice", "mps_uncontrolled"):
        p = CoSchedulePlan(mode, 0.5, 0.5, 0.5, 0.5, l2_isolation=False)
        baselines[mode] = estimate_coschedule(decode_graph, prefill_graph, hw, p)

    best_plan = None
    best_eval = None

    # Grid search over SM split and HBM BW share (decode gets priority BW, prefill gets SMs)
    for d_sm_i in range(20, 75, 5):
        d_sm = d_sm_i / 100.0
        p_sm = 1.0 - d_sm
        for d_bw_i in range(50, 95, 5):
            d_bw = d_bw_i / 100.0
            p_bw = 1.0 - d_bw
            plan = CoSchedulePlan("chandas_partitioned", d_sm, p_sm, d_bw, p_bw, l2_isolation=True)
            ev = estimate_coschedule(decode_graph, prefill_graph, hw, plan)
            if decode_tpot_slo_ms is not None and ev["decode_tpot_ms"] > decode_tpot_slo_ms:
                continue
            if best_eval is None or ev["combined_efficiency"] > best_eval["combined_efficiency"]:
                best_plan = plan
                best_eval = ev

    return {
        "baselines": baselines,
        "best_plan": best_plan.to_dict() if best_plan else None,
        "best_eval": best_eval,
    }


def emit_execution_plan(graph, hw):
    """Emit a concrete lowering/execution plan from an optimized ChandasGraph."""
    mech_counts = {}
    max_pf = 0
    uses_steal = False
    uses_pdl = False
    for e in graph.edges:
        m = e.lowering.mechanism
        mech_counts[m] = mech_counts.get(m, 0) + 1
        max_pf = max(max_pf, e.lowering.prefetch_bytes_per_sm)
        if m in ("mega_steal", "mega_steal_pf", "mega_hsteal", "mega_hsteal_pf"):
            uses_steal = True
        if "pdl" in m:
            uses_pdl = True

    dominant = max(mech_counts.items(), key=lambda kv: kv[1])[0] if mech_counts else "graph"
    return {
        "graph": graph.name,
        "target_gpu": hw.name,
        "target_arch": hw.arch,
        "dominant_lowering": dominant,
        "mechanism_histogram": mech_counts,
        "max_prefetch_bytes_per_sm": max_pf,
        "aggregate_l2_prefetch_mb": round(max_pf * hw.num_sms / 1e6, 2),
        "requires_pdl_attrs": uses_pdl,
        "requires_work_queue": uses_steal,
        "estimated": {
            k: round(v, 3)
            for k, v in estimate_graph_latency_ms(graph, hw).items()
            if k != "edge_reports"
        },
    }
