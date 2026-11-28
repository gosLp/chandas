"""Unit tests for Chandas-to-CuTe TensorCore codegen and Serving Economics engine."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chandas import (
    A100_40GB,
    GH200_96GB,
    compare_fleet_roi,
    compute_serving_economics,
    emit_cute_moe_cuda,
)


class TestCuTeCodegenAndEconomics(unittest.TestCase):
    def test_cute_codegen_emits_tensorcore_mma_and_cp_async(self):
        for hw in (A100_40GB, GH200_96GB):
            src, opt, _ = emit_cute_moe_cuda(hw, num_layers=4, active_experts=8, skew_mult=3.5, batch=8)
            self.assertIn("#include <cute/tensor.hpp>", src)
            self.assertIn("SM80_16x8x16_F32BF16BF16F32_TN", src)
            self.assertIn("SM80_CP_ASYNC_CACHEGLOBAL", src)
            self.assertIn("c_chandas_plans", src)
            self.assertIn(hw.name, src)
            self.assertNotIn("__OP_PLANS_INIT__", src)
            self.assertNotIn("__GPU_NAME__", src)

    def test_serving_economics_and_fleet_roi(self):
        base = compute_serving_economics(
            "Triton MoE", "A100_40GB", num_gpus=1, batch_size=16, step_ms=40.0, tpot_slo_ms=35.0
        )
        vc = compute_serving_economics(
            "Chandas-CuTe", "A100_40GB", num_gpus=1, batch_size=16, step_ms=20.0, tpot_slo_ms=35.0
        )
        self.assertFalse(base["slo_ok"])
        self.assertTrue(vc["slo_ok"])
        self.assertAlmostEqual(base["usd_per_1m_tok"] / vc["usd_per_1m_tok"], 2.0, places=2)
        roi = compare_fleet_roi(base, vc, target_tok_per_s=100000.0)
        self.assertEqual(roi["speedup_x"], 2.0)
        self.assertGreater(roi["gpus_saved"], 0)
        self.assertGreater(roi["annual_savings_usd"], 1e6)

    def test_a100_cute_shootout_results(self):
        import json
        path = os.path.join(ROOT, "results/shootout-cute-A100/all.jsonl")
        self.assertTrue(os.path.exists(path), "Missing A100 CuTe shootout results")
        by = {}
        with open(path) as f:
            for line in f:
                if line.startswith("{"):
                    r = json.loads(line)
                    by.setdefault((r["batch"], r["zipf_s"]), {})[r["variant"]] = r
        self.assertEqual(len(by), 9)
        for (batch, zipf_s), d in by.items():
            vc = d["vcore_cute_compiled"]
            # SOTA HBM bandwidth (>850 GB/s at B=1, >1000 GB/s at B>=8)
            self.assertGreater(vc["eff_gbps"], 850.0 if batch == 1 else 1000.0)
            # Numerically faithful (< 5e-3 rel L2 error in bf16)
            self.assertLess(vc["rel_l2_err"], 5e-3)
            # Beats PyTorch+cuBLAS+Graph by >3.5x; beats CuTe+Mega everywhere and CuTe+Graph on skewed/small-batch MoE
            self.assertGreater(d["pytorch_cublas_graph"]["median_ms"] / vc["median_ms"], 3.5)
            self.assertLess(vc["median_ms"], d["cute_static_mega"]["median_ms"])
            if zipf_s > 0.0 or batch <= 8:
                self.assertLess(vc["median_ms"], d["cute_graph"]["median_ms"])
            # Within 8% of Triton 3.8.0 Fused MoE CUDA Graph (same SOTA TensorCore speed class)
            self.assertGreater(d["triton_fused_moe_graph"]["median_ms"] / vc["median_ms"], 0.92)


if __name__ == "__main__":
    unittest.main()
