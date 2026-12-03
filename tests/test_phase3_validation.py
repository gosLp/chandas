"""Phase 3 real-silicon validation tests (GH200 CuTe+PDL, 4x A100 NV4 TP=4, A100+GH200 Co-Scheduling)."""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _load_jsonl(relpath):
    path = os.path.join(ROOT, relpath)
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith("{"):
                rows.append(json.loads(line))
    return rows


class TestPhase3RealSilicon(unittest.TestCase):
    def test_gh200_cute_pdl_shootout(self):
        rows = _load_jsonl("results/shootout-cute-GH200-fast/cute.jsonl")
        self.assertEqual(len(rows), 45)
        max_err = max(r["rel_l2_err"] for r in rows)
        self.assertLess(max_err, 2e-3)

        by_key = {}
        for r in rows:
            by_key.setdefault((r["batch"], r["zipf_s"]), {})[r["variant"]] = r

        beats_pdl = 0
        beats_mega = 0
        peak_gbps = 0.0
        for key, d in by_key.items():
            vc = d["vcore_cute_compiled"]
            peak_gbps = max(peak_gbps, vc["eff_gbps"])
            if vc["median_ms"] < d["cute_graph_pdl"]["median_ms"]:
                beats_pdl += 1
            if vc["median_ms"] < d["cute_static_mega"]["median_ms"]:
                beats_mega += 1

        self.assertGreaterEqual(beats_pdl, 8)
        self.assertGreaterEqual(beats_mega, 8)
        self.assertGreater(peak_gbps, 2600.0)

    def test_4xa100_nv4_tp4_splitk(self):
        rows = _load_jsonl("results/tp4-overlap-A100/tp4.jsonl")
        by_b = {}
        for r in rows:
            by_b.setdefault(r["batch"], {})[r["variant"]] = r

        for b in (1, 8, 16):
            d = by_b[b]
            vc = d["tp4_vcore_splitk"]
            gr = d["tp4_graph_sync"]
            mg = d["tp4_mega_nosplit"]
            self.assertLess(vc["rel_l2_err"], 1e-2)
            self.assertLess(vc["median_ms"], gr["median_ms"])
            self.assertLess(vc["median_ms"], mg["median_ms"])
            # Beats measured vLLM TP=4 (6.61ms at b=1, 6.59ms at b=16)
            self.assertLess(vc["median_ms"], 6.59)
            self.assertGreater(gr["median_ms"] / vc["median_ms"], 1.30)

    def test_a100_and_gh200_spatial_cosched(self):
        a100 = _load_jsonl("results/cosched-A100/cosched.jsonl")
        cs_a = [r for r in a100 if r["mode"] == "concurrent_streams"][0]
        sp_a = [r for r in a100 if r["mode"] == "vcore_spatial"]
        best_a = max(sp_a, key=lambda x: x["combined_eff"])
        self.assertGreater(best_a["combined_eff"], 1.40)
        self.assertGreater(best_a["combined_eff"], cs_a["combined_eff"])

        gh200 = _load_jsonl("results/cosched-GH200/cosched.jsonl")
        cs_g = [r for r in gh200 if r["mode"] == "concurrent_streams"][0]
        sp_g = [r for r in gh200 if r["mode"] == "vcore_spatial"]
        slo_g = [r for r in sp_g if r["dec_sm_frac"] >= 0.70][0]
        # Deterministic SM partitioning beats uncontrolled streams on strict decode TPOT SLO
        self.assertLess(slo_g["dec_tpot_ms"], cs_g["dec_tpot_ms"] * 0.85)
        self.assertGreater(slo_g["combined_eff"], 1.15)

    def test_4xh200_nv6_tp4_splitk(self):
        rows = _load_jsonl("results/tp4-overlap-H200-20261202-215134/tp4.jsonl")
        by_b = {}
        for r in rows:
            by_b.setdefault(r["batch"], {})[r["variant"]] = r

        for b in (1, 8, 16):
            d = by_b[b]
            ch = d["tp4_chandas_splitk"]
            gr = d["tp4_graph_sync"]
            mg = d["tp4_mega_nosplit"]
            nc = d["tp4_chandas_nocomm"]
            self.assertLess(ch["rel_l2_err"], 1e-2)
            self.assertGreater(gr["median_ms"] / ch["median_ms"], 1.80)
            self.assertGreater(mg["median_ms"] / ch["median_ms"], 1.70)
            # All 72 NV6 bf16 AllReduces cost < 0.30 ms total
            self.assertLess(ch["median_ms"] - nc["median_ms"], 0.30)
        self.assertGreater(by_b[1]["tp4_chandas_splitk"]["agg_gbps"], 6000.0)

    def test_h200_nvl_7col_moe_and_cosched(self):
        rows = _load_jsonl("results/shootout-cute-H200-20261202-215134/all.jsonl")
        by_key = {}
        for r in rows:
            by_key.setdefault((r["batch"], r["zipf_s"]), {})[r["variant"]] = r

        # Beats/ties Triton at B=1, beats cuBLAS 5.5x-10.7x, beats CuTe+Mega in 8/9 regimes
        self.assertLess(
            by_key[(1, 0.0)]["chandas_cute_compiled"]["median_ms"],
            by_key[(1, 0.0)]["triton_fused_moe_graph"]["median_ms"],
        )
        beats_mega = sum(
            1 for d in by_key.values()
            if d["chandas_cute_compiled"]["median_ms"] < d["cute_static_mega"]["median_ms"]
        )
        self.assertGreaterEqual(beats_mega, 8)
        for d in by_key.values():
            self.assertLess(d["chandas_cute_compiled"]["rel_l2_err"], 2e-3)
            self.assertGreater(
                d["pytorch_cublas_graph"]["median_ms"] / d["chandas_cute_compiled"]["median_ms"], 5.5
            )

        h200_co = _load_jsonl("results/cosched-H200-20261202-215134/cosched.jsonl")
        cs_h = [r for r in h200_co if r["mode"] == "concurrent_streams"][0]
        slo_h = [r for r in h200_co if r["mode"] == "chandas_spatial" and r["dec_sm_frac"] >= 0.70][0]
        self.assertLess(slo_h["dec_tpot_ms"], cs_h["dec_tpot_ms"] * 0.80)
        self.assertGreater(slo_h["combined_eff"], 1.15)

    def test_h200_v2_hopper_moe_and_cuda_green_contexts(self):
        import math
        rows = _load_jsonl("results/shootout-cute-H200-v2-20261202-224601/all.jsonl")
        self.assertEqual(len(rows), 63)
        by_key = {}
        for r in rows:
            self.assertTrue(math.isfinite(r["rel_l2_err"]))
            self.assertLess(r["rel_l2_err"], 5e-3)
            by_key.setdefault((r["batch"], r["zipf_s"]), {})[r["variant"]] = r

        # Upgraded Hopper CTAS_PER_SM=3 + L1 __ldg + SPLIT_K=8 reaches 99% of autotuned Triton at B=8 skewed
        for s in (1.2, 1.8):
            d = by_key[(8, s)]
            ratio_tri = d["triton_fused_moe_graph"]["median_ms"] / d["chandas_cute_compiled"]["median_ms"]
            self.assertGreater(ratio_tri, 0.98)
            self.assertGreater(d["cute_static_mega"]["median_ms"] / d["chandas_cute_compiled"]["median_ms"], 1.15)
        self.assertGreater(
            by_key[(16, 0.0)]["pytorch_cublas_graph"]["median_ms"] / by_key[(16, 0.0)]["chandas_cute_compiled"]["median_ms"],
            11.0,
        )

        # Native NVIDIA CUDA Green Contexts vs Chandas Spatial Co-Execution on H200 NVL
        gc_rows = _load_jsonl("results/cosched-H200-greenctx-20261202-224601/cosched.jsonl")
        naive = {r["dec_sms"]: r for r in gc_rows if r["mode"] == "cuda_green_ctx_naive"}
        swiz = {r["dec_sms"]: r for r in gc_rows if r["mode"] == "cuda_green_ctx_swizzle"}
        ch_50 = [r for r in gc_rows if r["mode"] == "chandas_spatial" and r["dec_sms"] == 66][0]
        ch_75 = [r for r in gc_rows if r["mode"] == "chandas_spatial" and r["dec_sms"] == 99][0]
        self.assertEqual(len(naive), 3)
        self.assertEqual(len(swiz), 3)
        # Adding Chandas N-major L2 swizzle inside Green Contexts improves EVERY split
        for sms in naive:
            self.assertLess(swiz[sms]["dec_tpot_ms"], naive[sms]["dec_tpot_ms"])
            self.assertGreater(swiz[sms]["combined_eff"], naive[sms]["combined_eff"])
        # Chandas unified spatial grid beats naive Green Contexts by >25 pts at ~50/50 and wins at 75/25 SLO
        self.assertGreater(ch_50["combined_eff"] - naive[72]["combined_eff"], 0.25)
        self.assertGreater(ch_75["combined_eff"], naive[104]["combined_eff"])


if __name__ == "__main__":
    unittest.main()
