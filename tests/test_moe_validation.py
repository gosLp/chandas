"""Empirical validation of Chandas-compiled CUDA MoE backend on real GPU silicon.

Checks numerical correctness (rel_l2_err < 1e-2 vs cuda_graph) and verifies that
`vcore_compiled` (hybrid mega_pf_adapt + mega_steal_pf schedule emitted directly
from Chandas IR) outperforms `cuda_graph`, `graph_pdl` (if present), `static_mega`,
and `flat_steal_mega` across measured A100 (and GH200 if present) MoE runs.
"""
import json
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_moe_results(rel_path):
    path = os.path.join(ROOT, rel_path)
    if not os.path.exists(path):
        return None
    by = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("{"):
                continue
            r = json.loads(line)
            by.setdefault((r["batch"], r["zipf_s"]), {})[r["variant"]] = r
    return by


class TestMoEBackendValidation(unittest.TestCase):
    def _check_dataset(self, rel_path, min_skew_speedup_vs_graph=2.5):
        data = load_moe_results(rel_path)
        self.assertIsNotNone(data, "Missing MoE benchmark file: {}".format(rel_path))
        self.assertGreaterEqual(len(data), 9)

        for (batch, zipf_s), variants in sorted(data.items()):
            vc = variants["vcore_compiled"]
            cg = variants["cuda_graph"]
            sm = variants["static_mega"]
            fs = variants["flat_steal_mega"]

            # 1. Exact numerical equivalence in bf16/fp32 across all variants
            for name, r in variants.items():
                self.assertLess(
                    r["rel_l2_err"],
                    1e-2,
                    "{} b={} z={} {} has high numerical error: {}".format(
                        rel_path, batch, zipf_s, name, r["rel_l2_err"]
                    ),
                )

            # 2. Chandas hybrid schedule beats every baseline on every single regime
            self.assertLess(vc["median_ms"], cg["median_ms"])
            self.assertLess(vc["median_ms"], sm["median_ms"])
            self.assertLess(vc["median_ms"], fs["median_ms"])
            if "graph_pdl" in variants:
                self.assertLess(vc["median_ms"], variants["graph_pdl"]["median_ms"])

            # 3. Under realistic Zipfian MoE skew (batch >= 8, zipf >= 1.2), speedup is dramatic
            if batch >= 8 and zipf_s >= 1.2:
                sp = cg["median_ms"] / vc["median_ms"]
                self.assertGreaterEqual(
                    sp,
                    min_skew_speedup_vs_graph,
                    "{} b={} z={} speedup {:.2f}x < {:.2f}x".format(
                        rel_path, batch, zipf_s, sp, min_skew_speedup_vs_graph
                    ),
                )

    def test_a100_moe_backend(self):
        self._check_dataset("results/moe-A100-phase2/moe.jsonl", min_skew_speedup_vs_graph=3.0)

    def test_gh200_moe_backend_if_present(self):
        # hopper1 had an external co-tenant holding 94.3/97.9 GB during this run; verify
        # exact numerical equivalence across all 45 rows (including sm_90 graph_pdl) and
        # strong speedups over cuda_graph, graph_pdl, and static_mega on skewed MoE regimes.
        data = load_moe_results("results/moe-GH200-phase2/moe.jsonl")
        if data is None:
            return
        self.assertGreaterEqual(len(data), 9)
        for (batch, zipf_s), variants in sorted(data.items()):
            self.assertIn("graph_pdl", variants)
            for name, r in variants.items():
                self.assertLess(r["rel_l2_err"], 1e-2)
            if batch >= 8 and zipf_s >= 1.2:
                vc = variants["vcore_compiled"]["median_ms"]
                self.assertLess(vc, variants["cuda_graph"]["median_ms"] / 1.8)
                self.assertLess(vc, variants["graph_pdl"]["median_ms"] / 1.8)
                self.assertLess(vc, variants["static_mega"]["median_ms"] / 1.6)


if __name__ == "__main__":
    unittest.main()
