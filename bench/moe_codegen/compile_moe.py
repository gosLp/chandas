"""CLI to compile a Chandas MoE graph into CUDA C++ and summarize benchmark JSONL output.

Usage:
  Emit CUDA:   python3 bench/moe_codegen/compile_moe.py emit <a100|gh200> <out.cu>
  Analyze:     python3 bench/moe_codegen/compile_moe.py analyze <moe.jsonl>
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from chandas import A100_40GB, GH200_96GB, emit_moe_cuda

HW_MAP = {"a100": A100_40GB, "gh200": GH200_96GB}


def cmd_emit(target, out_cu):
    hw = HW_MAP[target.lower()]
    _, opt, rep = emit_moe_cuda(hw, num_layers=24, active_experts=8, skew_mult=3.5, batch=8, out_path=out_cu)
    mechs = {}
    for e in opt.edges:
        m = e.lowering.mechanism
        mechs[m] = mechs.get(m, 0) + 1
    print("Emitted {} for {} ({})".format(out_cu, hw.name, hw.arch))
    print("Compiler lowering histogram: {}".format(mechs))


def cmd_analyze(jsonl_path):
    rows = [json.loads(l) for l in open(jsonl_path) if l.startswith("{")]
    if not rows:
        sys.exit("No JSON rows in {}".format(jsonl_path))
    gpu = rows[0]["gpu"]
    layers = rows[0]["layers"]
    print("{} | {}-layer bf16 Sparse MoE (Qwen3-30B-A3B geometry: H=2048, E=64, top_k=8, I=768)".format(
        gpu, layers
    ))
    by = {}
    for r in rows:
        key = (r["batch"], r["zipf_s"])
        by.setdefault(key, {})[r["variant"]] = r

    order = ["cuda_graph", "graph_pdl", "static_mega", "flat_steal_mega", "chandas_compiled"]
    present = [v for v in order if any(v in d for d in by.values())]
    hdr = "{:>5s} {:>5s} {:>5s} {:>7s} | ".format("batch", "zipf", "skew", "act_MB")
    hdr += "  ".join("{:>15s}".format(v) for v in present)
    hdr += " | vs_graph  vs_mega  max_err"
    print(hdr)
    print("-" * len(hdr))
    for (batch, zipf_s), d in sorted(by.items()):
        any_r = next(iter(d.values()))
        vals = []
        for v in present:
            if v in d:
                vals.append("{:7.3f}ms/{:4.0f}G".format(d[v]["median_ms"], d[v]["eff_gbps"]))
            else:
                vals.append("{:>15s}".format("-"))
        sp_g = d["cuda_graph"]["median_ms"] / d["chandas_compiled"]["median_ms"]
        sp_m = d["static_mega"]["median_ms"] / d["chandas_compiled"]["median_ms"]
        max_err = max(r["rel_l2_err"] for r in d.values())
        print("{:5d} {:5.1f} {:5.2f} {:7.0f} | {} |   {:5.2f}x   {:5.2f}x  {:.1e}".format(
            batch, zipf_s, any_r["avg_skew"], any_r["active_mb"],
            "  ".join(vals), sp_g, sp_m, max_err
        ))


if __name__ == "__main__":
    if sys.argv[1] == "emit":
        cmd_emit(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "analyze":
        cmd_analyze(sys.argv[2])
    else:
        sys.exit("Usage: compile_moe.py <emit|analyze> ...")
