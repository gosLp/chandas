"""Unit tests for Chandas IR, hardware constraints, optimizer, and execution plan emission."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chandas import (
    A100_40GB,
    GH200_96GB,
    DepEdge,
    EdgeLowering,
    ResourceVector,
    SkewProfile,
    ChandasGraph,
    WorkNode,
    emit_execution_plan,
    emit_moe_cuda,
    extract_op_plans,
    make_boundary_chain,
    make_moe_decode_graph,
    make_prefill_chunk_graph,
    make_qwen3_decode_graph,
    optimize_coschedule,
    optimize_graph,
)


class TestChandasIR(unittest.TestCase):
    def test_cycle_detection(self):
        g = ChandasGraph("cyclic")
        r = ResourceVector(hbm_bytes=1024, flops=1024)
        g.add_node(WorkNode("a", "gemv", r))
        g.add_node(WorkNode("b", "gemv", r))
        g.add_edge(DepEdge("a", "b"))
        g.add_edge(DepEdge("b", "a"))
        with self.assertRaises(ValueError):
            g.topological_order()

    def test_json_roundtrip_structure(self):
        g = make_boundary_chain(2048, 4, A100_40GB)
        opt, _ = optimize_graph(g, A100_40GB)
        blob = json.loads(opt.to_json())
        self.assertEqual(blob["name"], g.name)
        self.assertEqual(len(blob["nodes"]), 4)
        self.assertEqual(len(blob["edges"]), 3)
        self.assertIn("mechanism", blob["edges"][0]["lowering"])

    def test_no_pdl_on_ampere(self):
        g = make_boundary_chain(4096, 8, A100_40GB)
        opt, _ = optimize_graph(g, A100_40GB, allow_megakernel=False)
        for e in opt.edges:
            self.assertNotIn("pdl", e.lowering.mechanism)
            self.assertEqual(e.lowering.mechanism, "graph")

    def test_pdl_chosen_on_hopper_when_no_megakernel(self):
        g = make_boundary_chain(4096, 8, GH200_96GB)
        opt, _ = optimize_graph(g, GH200_96GB, allow_megakernel=False)
        for e in opt.edges:
            self.assertEqual(e.lowering.mechanism, "graph_pdl")

    def test_l2_prefetch_budget_never_exceeded(self):
        for hw in (A100_40GB, GH200_96GB):
            g = make_boundary_chain(4096, 8, hw)
            opt, _ = optimize_graph(g, hw)
            for e in opt.edges:
                agg = e.lowering.prefetch_bytes_per_sm * hw.num_sms
                self.assertLessEqual(agg, hw.l2_prefetch_budget_bytes() + hw.num_sms)

    def test_dynamic_skew_switches_to_work_stealing_on_large_layers(self):
        # Uniform K=5760 must NOT pick work stealing (high atomic queue tax)
        g_uni = make_boundary_chain(5760, 8, GH200_96GB, skew_pct=0, skew_mult=1)
        opt_uni, _ = optimize_graph(g_uni, GH200_96GB)
        self.assertNotIn("steal", opt_uni.edges[0].lowering.mechanism)

        # Skewed 10:4 K=5760 MUST switch to dynamic work stealing
        g_skew = make_boundary_chain(5760, 8, GH200_96GB, skew_pct=10, skew_mult=4)
        opt_skew, _ = optimize_graph(g_skew, GH200_96GB)
        self.assertIn("steal", opt_skew.edges[0].lowering.mechanism)

    def test_small_skewed_layer_prefers_adapt_prefetch_over_work_steal(self):
        # At K=2048 (16.8 MB), queue serialization overhead exceeds skew -> adaptive prefetch wins!
        for hw in (A100_40GB, GH200_96GB):
            g_small = make_boundary_chain(2048, 8, hw, skew_pct=10, skew_mult=4)
            opt_small, _ = optimize_graph(g_small, hw)
            self.assertIn("pf", opt_small.edges[0].lowering.mechanism)
            self.assertNotIn("steal", opt_small.edges[0].lowering.mechanism)

    def test_qwen3_tp4_uses_collective_overlap(self):
        g = make_qwen3_decode_graph(tp=4, ctx_len=512, hw=A100_40GB)
        opt, _ = optimize_graph(g, A100_40GB)
        mechs = {e.lowering.mechanism for e in opt.edges}
        self.assertIn("comm_overlap", mechs)

    def test_moe_dynamic_shape_avoids_static_megakernel_and_steals(self):
        g = make_moe_decode_graph(num_layers=8, active_experts=8, skew_mult=3.5, hw=GH200_96GB)
        opt, _ = optimize_graph(g, GH200_96GB)
        plan = emit_execution_plan(opt, GH200_96GB)
        self.assertTrue(plan["requires_work_queue"])
        self.assertIn("mega_steal_pf", plan["mechanism_histogram"])

    def test_moe_cuda_codegen_emits_valid_hybrid_schedule(self):
        for hw in (A100_40GB, GH200_96GB):
            src, opt, _ = emit_moe_cuda(hw, num_layers=4, active_experts=8, skew_mult=3.5, batch=8)
            plans = extract_op_plans(opt, num_layers=4)
            self.assertEqual(len(plans), 16)
            # Dense ops use adaptive prefetch (2), MoE ops use dynamic steal + prefetch (4)
            self.assertEqual(plans[0][1], 2)
            self.assertEqual(plans[2][1], 4)
            self.assertEqual(plans[-1][1], 4)
            self.assertIn(hw.name, src)
            self.assertIn("c_chandas_plans", src)
            self.assertNotIn("__OP_PLANS_INIT__", src)
            self.assertNotIn("__GPU_NAME__", src)

    def test_coschedule_beats_timeslice_and_mps_under_slo(self):
        dec = make_qwen3_decode_graph(tp=1, ctx_len=512, batch=16, hw=A100_40GB)
        pre = make_prefill_chunk_graph(tokens=512, hw=A100_40GB)
        res = optimize_coschedule(dec, pre, A100_40GB, decode_tpot_slo_ms=20.0)
        self.assertIsNotNone(res["best_eval"])
        self.assertLessEqual(res["best_eval"]["decode_tpot_ms"], 20.0)
        self.assertGreater(
            res["best_eval"]["combined_efficiency"],
            res["baselines"]["mps_uncontrolled"]["combined_efficiency"],
        )
        self.assertGreater(
            res["best_eval"]["combined_efficiency"],
            res["baselines"]["timeslice"]["combined_efficiency"],
        )


if __name__ == "__main__":
    unittest.main()
