"""Mechanistic GPU cost & resource model for Chandas IR.

Models:
  1. Node body execution time (roofline HBM + FLOPs + NVLink collective + mechanism modifiers)
  2. Two-phase shared-bandwidth straggler law (for HBM-bound skewed work) vs. compute skew
  3. Serialized L2 atomic queue contention law for dynamic work-stealing: B * G * tau_atomic
  4. Dependency-edge latency: sync gap + spread + L2-bounded prefetch vs. L2 thrashing / early-PDL collision
  5. Co-scheduling interference for concurrent decode (BW-bound) and prefill (compute-bound) phases
"""


def _is_persistent(mechanism):
    return mechanism in (
        "mega",
        "mega_pf_static",
        "mega_pf_adapt",
        "mega_steal",
        "mega_steal_pf",
        "mega_hsteal",
        "mega_hsteal_pf",
        "nodep",
    )


def _is_steal(mechanism):
    return mechanism in ("mega_steal", "mega_steal_pf", "mega_hsteal", "mega_hsteal_pf")


def _is_hsteal(mechanism):
    return mechanism in ("mega_hsteal", "mega_hsteal_pf")


def estimate_node_body_us(node, hw, mechanism="graph", tiles_per_sm=1):
    """Mean active compute/memory time for a node (microseconds)."""
    r = node.resources
    if mechanism == "nodep":
        eff_bw = hw.effective_bw_gbps
    elif _is_steal(mechanism):
        eff_bw = hw.effective_bw_gbps * hw.steal_bw_ratio
    elif _is_persistent(mechanism):
        eff_bw = hw.effective_bw_gbps * hw.mega_body_bw_ratio
    else:
        eff_bw = hw.effective_bw_gbps * hw.launch_bw_ratio

    active_sms = min(hw.num_sms, max(1, r.max_parallelism))
    sm_util = float(active_sms) / float(hw.num_sms)
    bw_scale = min(1.0, sm_util / 0.55) if sm_util < 0.55 else 1.0

    hbm_us = (float(r.hbm_bytes) / (eff_bw * 1e9 * bw_scale)) * 1e6 if r.hbm_bytes > 0 else 0.0
    flop_us = (float(r.flops) / (hw.peak_bf16_tflops * 1e12 * sm_util)) * 1e6 if r.flops > 0 else 0.0
    comm_us = 0.0
    if r.comm_bytes > 0:
        comm_us = hw.nvlink_latency_us + (float(r.comm_bytes) / (hw.nvlink_bw_gbps * 1e9)) * 1e6

    body_us = max(hbm_us, flop_us, comm_us)
    if not _is_persistent(mechanism) and r.hbm_bytes > 0:
        body_us += hw.launch_body_penalty_us

    # Serialized L2 atomic work-queue overhead:
    # Flat global queue: B * G * tau_atomic (L2 hardware pipelines single hot bank well!)
    # Naive 8-cluster hierarchical probing (measured on A100: +5.5 us extra __syncthreads__ + L2 probe tax)
    if _is_hsteal(mechanism):
        body_us += (hw.num_sms * max(1, tiles_per_sm) * hw.steal_atomic_ns) / 1e3 + 5.5
    elif _is_steal(mechanism):
        body_us += (hw.num_sms * max(1, tiles_per_sm) * hw.steal_atomic_ns) / 1e3

    return body_us


def estimate_spread_us(node, hw, body_us, mechanism="graph", tiles_per_sm=1):
    """Order-statistic straggler penalty: E[max_b T_b] - E[T_b] in microseconds.

    For HBM-bound ops under skew, applies the two-phase shared-bandwidth law:
    once cold SMs finish, hot straggler SMs get a larger share of chip HBM BW
    (softened by limited per-SM memory-level parallelism `hw.tail_sm_bw_eff`).
    For compute-bound ops, stragglers scale linearly with `max_over_mean`.
    """
    if mechanism == "nodep":
        return 0.0
    skew = node.skew
    hw_jitter = hw.natural_spread_frac * body_us

    if _is_steal(mechanism) and skew.decomposable_tiles >= 2 * hw.num_sms:
        # Dynamic fine-grained tile stealing eliminates static skew; residual is tiny last-tile tail
        return hw_jitter * 0.5

    if skew.max_over_mean <= 1.01:
        return hw_jitter

    r = node.resources
    hbm_bound = True
    if r.hbm_bytes > 0 and r.flops > 0:
        ai = float(r.flops) / float(r.hbm_bytes)
        ridge = (hw.peak_bf16_tflops * 1e12) / (hw.effective_bw_gbps * 1e9)
        hbm_bound = ai < ridge

    if hbm_bound:
        # Two-phase shared-BW straggler model:
        # Assume ~10% hot SMs carry `max_over_mean` relative work; cold SMs finish at frac f1.
        # Non-persistent kernels suffer slightly worse tail MLP efficiency (~0.80x) due to launch drain.
        hot_frac = 0.10
        cold_ratio = max(0.2, (1.0 - hot_frac * skew.max_over_mean) / (1.0 - hot_frac))
        f1 = min(0.95, cold_ratio)
        tail_eff = hw.tail_sm_bw_eff * (1.0 if _is_persistent(mechanism) else 0.78)
        total_factor = f1 + (1.0 - f1) / max(0.10, tail_eff)
        skew_overhead = max(0.0, total_factor - 1.0) * body_us
    else:
        skew_overhead = (skew.max_over_mean - 1.0) * body_us

    return hw_jitter + skew_overhead


def estimate_edge_cost_us(src, dst, edge, hw, lowering=None):
    """Cost of one dependency edge above the ideal no-boundary (`nodep`) baseline (us)."""
    lw = lowering if lowering is not None else edge.lowering
    mech = lw.mechanism

    if mech == "nodep":
        return {
            "total_edge_us": 0.0,
            "gap_us": 0.0,
            "body_delta_us": 0.0,
            "spread_us": 0.0,
            "prefetch_saved_us": 0.0,
            "prefetch_penalty_us": 0.0,
        }

    nodep_body = estimate_node_body_us(src, hw, mechanism="nodep", tiles_per_sm=1)
    mech_body = estimate_node_body_us(src, hw, mechanism=mech, tiles_per_sm=lw.tiles_per_sm)
    body_delta_us = mech_body - nodep_body

    if mech == "launch":
        gap_us = hw.gap_launch_us
    elif mech == "graph":
        gap_us = hw.gap_graph_us
    elif mech == "pdl":
        gap_us = hw.gap_pdl_us + 0.35
    elif mech in ("graph_pdl", "graph_pdl_pf", "graph_pdl_late_pf"):
        gap_us = hw.gap_pdl_us
    elif mech == "comm_overlap":
        gap_us = hw.gap_pdl_us if hw.supports_pdl else hw.gap_mega_us
    else:
        gap_us = hw.gap_mega_us

    spread_us = estimate_spread_us(src, hw, mech_body, mechanism=mech, tiles_per_sm=lw.tiles_per_sm)

    if mech == "comm_overlap" and (src.resources.comm_bytes > 0 or edge.kind == "collective_sync"):
        # Tile-pipelined collective overlap (e.g. fusing row-parallel GEMV tiles with NVLink
        # reduce-scatter / all-reduce) hides ~60% of both NVLink latency and transfer time.
        comm_bytes = max(src.resources.comm_bytes, dst.resources.comm_bytes)
        transfer_us = (float(comm_bytes) / (hw.nvlink_bw_gbps * 1e9)) * 1e6 if comm_bytes > 0 else 0.0
        body_delta_us -= 0.60 * (hw.nvlink_latency_us + transfer_us)

    pf_per_sm = lw.prefetch_bytes_per_sm
    hoistable = edge.hoistable_bytes if edge.hoistable_bytes is not None else dst.independent_input_bytes
    prefetch_saved_us = 0.0
    prefetch_penalty_us = 0.0

    if pf_per_sm > 0 and hoistable > 0:
        tile_bytes = float(hoistable) / float(hw.num_sms)
        eff_pf_per_sm = min(float(pf_per_sm), tile_bytes)
        agg_pf_bytes = eff_pf_per_sm * hw.num_sms
        pf_hbm_us = (agg_pf_bytes / (hw.effective_bw_gbps * 1e9)) * 1e6
        l2_safe = float(hw.l2_prefetch_budget_bytes())
        l2_over = max(0.0, (agg_pf_bytes - l2_safe) / l2_safe)

        if mech == "graph_pdl_pf":
            # Early PDL trigger causes dst prefetch to collide with src's active HBM stream
            prefetch_saved_us = 0.0
            prefetch_penalty_us = 1.15 * pf_hbm_us + 5.0 * l2_over
        elif mech == "graph_pdl_late_pf":
            # Mid-kernel __syncthreads() + grid-wide PDL trigger stalls warp scheduling & loses BW
            prefetch_saved_us = 0.20 * min(spread_us, pf_hbm_us)
            prefetch_penalty_us = 0.11 * mech_body + 1.5 + 5.0 * l2_over
        elif mech == "mega_pf_static":
            # Unconditional prefetch before wait: overlaps well on tiny layers (hiding barrier refill),
            # but stragglers also execute touch_tile and large footprints thrash L2.
            refill_bonus = 2.6 if tile_bytes <= 2.5 * pf_per_sm else 1.2
            useful = min(spread_us + refill_bonus, pf_hbm_us)
            prefetch_saved_us = (0.78 if l2_over < 0.25 else 0.25) * useful
            straggler_tax = 0.28 * pf_hbm_us + (0.012 * mech_body if src.skew.is_irregular() else 0.008 * mech_body)
            prefetch_penalty_us = straggler_tax + 8.0 * (l2_over ** 1.5)
        elif mech in ("mega_pf_adapt", "mega_steal_pf", "mega_hsteal_pf"):
            # Opportunistic wait-loop prefetch: ONLY runs while *c < B!
            # Straggler pays zero prefetch overhead; fast blocks absorb slack up to L2 budget.
            useful = min(spread_us + 1.4, pf_hbm_us)
            prefetch_saved_us = (0.82 if l2_over < 0.30 else 0.35) * useful
            prefetch_penalty_us = 0.25 + 6.5 * (l2_over ** 1.5)

    total_edge_us = max(0.0, gap_us + body_delta_us + spread_us - prefetch_saved_us + prefetch_penalty_us)
    return {
        "total_edge_us": total_edge_us,
        "gap_us": gap_us,
        "body_delta_us": body_delta_us,
        "spread_us": spread_us,
        "prefetch_saved_us": prefetch_saved_us,
        "prefetch_penalty_us": prefetch_penalty_us,
    }


def estimate_graph_latency_ms(graph, hw):
    """Estimate end-to-end critical-path latency of a ChandasGraph in milliseconds."""
    order = graph.topological_order()
    finish_us = {}
    edge_reports = []
    nodep_total_us = 0.0

    for nid in order:
        node = graph.nodes[nid]
        inc = graph.incoming_edges(nid)
        dst_nodep = estimate_node_body_us(node, hw, mechanism="nodep", tiles_per_sm=1)
        nodep_total_us += dst_nodep
        if not inc:
            finish_us[nid] = dst_nodep
        else:
            best_start = 0.0
            for e in inc:
                src_node = graph.nodes[e.src]
                rep = estimate_edge_cost_us(src_node, node, e, hw)
                edge_reports.append((e.src, e.dst, e.lowering.mechanism, rep))
                cand_start = finish_us[e.src] + rep["total_edge_us"]
                if cand_start > best_start:
                    best_start = cand_start
            finish_us[nid] = best_start + dst_nodep

    total_us = max(finish_us.values()) if finish_us else 0.0
    total_edge_us = sum(r["total_edge_us"] for _, _, _, r in edge_reports)
    return {
        "total_ms": total_us / 1e3,
        "nodep_floor_ms": nodep_total_us / 1e3,
        "hbm_floor_ms": (float(graph.total_hbm_bytes()) / (hw.hbm_bw_gbps * 1e9)) * 1e3,
        "total_edge_ms": total_edge_us / 1e3,
        "mean_edge_us": total_edge_us / max(1, len(edge_reports)),
        "edge_reports": edge_reports,
    }


def estimate_coschedule(decode_graph, prefill_graph, hw, plan):
    """Estimate throughput fractions and decode TPOT when decode + prefill share one GPU.

    Grounded in results/2026-11-21-athena-pair (timeslice=0.91, MPS=1.09 with 5x decode slowdown).
    """
    solo_decode_ms = estimate_graph_latency_ms(decode_graph, hw)["total_ms"]
    solo_prefill_ms = estimate_graph_latency_ms(prefill_graph, hw)["total_ms"]

    d_ai = float(decode_graph.total_flops()) / max(1.0, float(decode_graph.total_hbm_bytes()))
    p_ai = float(prefill_graph.total_flops()) / max(1.0, float(prefill_graph.total_hbm_bytes()))
    ridge_ai = (hw.peak_bf16_tflops * 1e12) / (hw.hbm_bw_gbps * 1e9)

    if plan.mode == "timeslice":
        d_frac = 0.45
        p_frac = 0.46
        decode_tpot_ms = solo_decode_ms / d_frac
    elif plan.mode == "mps_uncontrolled":
        d_frac = 0.21
        p_frac = 0.89
        decode_tpot_ms = solo_decode_ms / d_frac
    elif plan.mode == "chandas_partitioned":
        d_bw_cap = min(1.0, plan.decode_sm_frac / 0.50) * plan.decode_bw_frac
        d_comp_cap = plan.decode_sm_frac * (ridge_ai / max(1.0, d_ai))
        d_l2_penalty = 0.03 if plan.l2_isolation else 0.12
        d_frac = max(0.05, min(1.0, min(d_bw_cap, d_comp_cap) * (1.0 - d_l2_penalty)))

        p_bw_needed_frac = min(1.0, (ridge_ai / max(1.0, p_ai)) * plan.prefill_sm_frac)
        p_bw_limit = min(1.0, plan.prefill_bw_frac / max(0.05, p_bw_needed_frac))
        p_l2_penalty = 0.04 if plan.l2_isolation else 0.10
        p_frac = max(0.05, min(1.0, plan.prefill_sm_frac * p_bw_limit * (1.0 - p_l2_penalty)))
        decode_tpot_ms = solo_decode_ms / d_frac
    else:
        raise ValueError("Unknown CoSchedulePlan mode: {}".format(plan.mode))

    return {
        "mode": plan.mode,
        "solo_decode_ms": solo_decode_ms,
        "solo_prefill_ms": solo_prefill_ms,
        "decode_tpot_ms": decode_tpot_ms,
        "decode_frac": d_frac,
        "prefill_frac": p_frac,
        "combined_efficiency": d_frac + p_frac,
        "decode_slowdown": decode_tpot_ms / max(1e-9, solo_decode_ms),
    }
