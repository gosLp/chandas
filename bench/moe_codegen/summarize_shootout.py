"""Summarize unified SOTA shootout (PyTorch/cuBLAS, Triton Fused MoE, CuTe Graph, CuTe Mega, Chandas-CuTe)."""
import json
import sys

rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
if not rows:
    sys.exit("No JSONL rows found")

gpu = rows[0]["gpu"]
layers = rows[0]["layers"]
print("{} | SOTA TensorCore MoE Shootout ({}-layer bf16 Qwen3-30B-A3B: H=2048, E=64, top_k=8, I=768)".format(
    gpu, layers
))

by = {}
for r in rows:
    v = r["variant"]
    if v == "chandas_cute_compiled":
        v = "vcore_cute_compiled"
    by.setdefault((r["batch"], r["zipf_s"]), {})[v] = r

order = [
    "pytorch_cublas_graph",
    "triton_fused_moe_graph",
    "cute_graph",
    "cute_graph_pdl",
    "cute_static_mega",
    "cute_flat_steal",
    "vcore_cute_compiled",
]
present = [v for v in order if any(v in d for d in by.values())]
short = {
    "pytorch_cublas_graph": "cuBLAS+Graph",
    "triton_fused_moe_graph": "Triton+Graph",
    "cute_graph": "CuTe+Graph",
    "cute_graph_pdl": "CuTe+PDL",
    "cute_static_mega": "CuTe+Mega",
    "cute_flat_steal": "CuTe+Steal",
    "vcore_cute_compiled": "Chandas-CuTe",
}

hdr = "{:>3s} {:>4s} {:>6s} | ".format("B", "zipf", "actMB")
hdr += " ".join("{:>14s}".format(short[v]) for v in present)
hdr += " | vsTriton vsCuBLAS vsMega"
print(hdr)
print("-" * len(hdr))

for (batch, zipf_s), d in sorted(by.items()):
    any_r = next(iter(d.values()))
    cells = []
    for v in present:
        if v in d:
            cells.append("{:6.2f}ms/{:4.0f}G".format(d[v]["median_ms"], d[v]["eff_gbps"]))
        else:
            cells.append("{:>14s}".format("-"))
    vc = d.get("vcore_cute_compiled", {}).get("median_ms")
    def sp(k):
        if vc and k in d:
            return "{:6.2f}x".format(d[k]["median_ms"] / vc)
        return "      -"
    print("{:3d} {:4.1f} {:6.0f} | {} |  {}  {} {}".format(
        batch, zipf_s, any_r["active_mb"], " ".join(cells),
        sp("triton_fused_moe_graph"), sp("pytorch_cublas_graph"), sp("cute_static_mega")
    ))
