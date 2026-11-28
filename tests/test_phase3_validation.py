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


if __name__ == "__main__":
    unittest.main()
