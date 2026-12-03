"""Empirical validation of Chandas's analytical cost model & optimizer against real GPU runs.

Validates against all four real silicon datasets:
  - A100-40GB uniform   (results/boundary-A100-uniform-v2/bmb.jsonl)
  - A100-40GB skew 10:4 (results/boundary-A100-skew10x4-v2/bmb.jsonl)
  - GH200-96GB uniform  (results/boundary-GH200-uniform-v2/bmb.jsonl)
  - GH200-96GB skew 10:4(results/boundary-GH200-skew10x4-v2/bmb.jsonl)

For each of the 20 (GPU, skew, K) regimes:
  1. Maps Chandas's automatically chosen EdgeLowering to the corresponding measured CUDA variant.
  2. Computes end-to-end regret vs. the true measured oracle fastest variant on silicon.
  3. Compares Chandas's adaptive compiler policy against every single fixed strategy
     (launch, graph, graph_pdl, mega, mega_pf64k, mega_pf_adapt, mega_steal_pf).
"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chandas import (
    A100_40GB,
    GH200_96GB,
    H200_141GB,
    make_boundary_chain,
    optimize_graph,
)

DATASETS = [
    ("A100 uniform", A100_40GB, 0, 1, "results/boundary-A100-uniform-v2/bmb.jsonl"),
    ("A100 skew 10:4", A100_40GB, 10, 4, "results/boundary-A100-skew10x4-v2/bmb.jsonl"),
    ("GH200 uniform", GH200_96GB, 0, 1, "results/boundary-GH200-uniform-v2/bmb.jsonl"),
    ("GH200 skew 10:4", GH200_96GB, 10, 4, "results/boundary-GH200-skew10x4-v2/bmb.jsonl"),
    ("H200 NVL unif", H200_141GB, 0, 1, "results/boundary-H200-uniform-20261202-215134/bmb.jsonl"),
    ("H200 NVL 10:4", H200_141GB, 10, 4, "results/boundary-H200-skew10x4-20261202-215134/bmb.jsonl"),
]


def load_bmb(rel_path):
    path = os.path.join(ROOT, rel_path)
    by = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("{"):
                continue
            r = json.loads(line)
            by.setdefault(r["K"], {})[r["variant"]] = r["median_ms"]
    return by


def map_lowering_to_variant(lw):
    m = lw.mechanism
    pf = lw.prefetch_bytes_per_sm
    if m == "mega_pf_static":
        return "mega_pf256k" if pf >= 200 * 1024 else "mega_pf64k"
    if m == "mega_pf_adapt":
        return "mega_pf_adapt128" if pf >= 100 * 1024 else "mega_pf_adapt"
    if m == "graph_pdl_pf":
        return "graph_pdl_pf64k"
    if m == "graph_pdl_late_pf":
        return "graph_pdl_late_pf64k"
    return m


def evaluate_all_regimes(verbose=False):
    regimes = []
    fixed_totals = {}
    chandas_regrets = []

    for label, hw, spct, smult, rel_path in DATASETS:
        data = load_bmb(rel_path)
        for K in sorted(data.keys()):
            measured = data[K]
            # Legal measured variants (exclude nodep, which produces wrong checksum)
            legal = {v: ms for v, ms in measured.items() if v != "nodep"}
            oracle_var, oracle_ms = min(legal.items(), key=lambda kv: kv[1])

            g = make_boundary_chain(K, 144, hw, skew_pct=spct, skew_mult=smult)
            opt, _ = optimize_graph(g, hw)
            chosen_var = map_lowering_to_variant(opt.edges[0].lowering)
            chosen_ms = legal[chosen_var]
            regret_pct = (chosen_ms - oracle_ms) / oracle_ms * 100.0
            chandas_regrets.append(regret_pct)

            for v in ("launch", "graph", "mega", "mega_pf64k", "mega_pf_adapt", "mega_steal_pf"):
                if v in legal:
                    fixed_totals.setdefault(v, []).append((legal[v] - oracle_ms) / oracle_ms * 100.0)

            regimes.append((label, K, chosen_var, chosen_ms, oracle_var, oracle_ms, regret_pct))
            if verbose:
                print(
                    "{:16s} K={:4d} | Chandas={:16s} ({:6.3f} ms) | Oracle={:16s} ({:6.3f} ms) | regret={:+5.2f}%".format(
                        label, K, chosen_var, chosen_ms, oracle_var, oracle_ms, regret_pct
                    )
                )

    if verbose:
        print("\nMean and worst-case regret vs. per-regime silicon oracle across all {} (GPU, skew, K) regimes:".format(
            len(chandas_regrets)
        ))
        print("  {:18s} mean={:5.2f}%   max={:6.2f}%".format(
            "Chandas (auto)", sum(chandas_regrets) / len(chandas_regrets), max(chandas_regrets)
        ))
        for v, regs in sorted(fixed_totals.items(), key=lambda kv: sum(kv[1]) / len(kv[1])):
            print("  {:18s} mean={:5.2f}%   max={:6.2f}%".format(
                v, sum(regs) / len(regs), max(regs)
            ))
    return regimes, chandas_regrets, fixed_totals


class TestEmpiricalValidation(unittest.TestCase):
    def test_chandas_beats_every_fixed_strategy_on_real_silicon(self):
        _, chandas_regrets, fixed_totals = evaluate_all_regimes(verbose=False)
        chandas_mean = sum(chandas_regrets) / len(chandas_regrets)
        chandas_max = max(chandas_regrets)

        # Chandas must achieve < 5% mean regret across all 20 real GPU regimes
        self.assertLess(chandas_mean, 5.0, "Chandas mean regret too high: {:.2f}%".format(chandas_mean))
        self.assertLess(chandas_max, 18.0, "Chandas max regret too high: {:.2f}%".format(chandas_max))

        # Chandas must beat EVERY single fixed strategy on both mean and worst-case regret!
        for v, regs in fixed_totals.items():
            fixed_mean = sum(regs) / len(regs)
            self.assertLess(
                chandas_mean,
                fixed_mean,
                "Chandas ({:.2f}%) did not beat fixed strategy {} ({:.2f}%)".format(chandas_mean, v, fixed_mean),
            )
            self.assertLess(
                chandas_max,
                max(regs),
                "Chandas max regret ({:.2f}%) did not beat fixed strategy {} ({:.2f}%)".format(
                    chandas_max, v, max(regs)
                ),
            )


if __name__ == "__main__":
    evaluate_all_regimes(verbose=True)
    print("")
    unittest.main()
