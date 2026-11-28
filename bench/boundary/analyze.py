"""Summarize a boundary benchmark run. Usage: analyze.py <results dir>

Standard library only, so it runs on any cluster python3.

Table 1: median time for the whole chain per variant and layer size, with a fit
         time per layer = alpha + bytes_per_layer / beta.
Table 2: cost of one dependency edge = (variant - nodep) / L, where nodep is the same
         work with no waits between layers.
Table 3: from the timestamped runs, where each block's time goes per layer.
"""
import array
import glob
import json
import os
import sys
from collections import defaultdict

d = sys.argv[1]
rows = [json.loads(l) for l in open(f"{d}/bmb.jsonl") if l.startswith("{")]
by = defaultdict(dict)
for r in rows:  # launch and nodep can appear once per group run; keep the first
    by[r["variant"]].setdefault(r["K"], r)
L, B = rows[0]["L"], rows[0]["blocks"]
Ks = sorted({r["K"] for r in rows})
order = [v for v in ("launch", "graph", "pdl_end", "pdl", "pdl_pf64k", "pdl_late_pf64k",
                     "pdl_pf256k", "graph_pdl", "graph_pdl_pf64k", "graph_pdl_late_pf64k",
                     "mega", "mega_pf64k", "mega_pf256k", "mega_pf_adapt", "mega_pf_adapt128",
                     "mega_steal", "mega_steal_pf", "mega_hsteal", "mega_hsteal_pf", "nodep") if v in by]
order += [v for v in by if v not in order]


def fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return slope, my - slope * mx


print(f"{rows[0].get('gpu', '?')}: chain of {L} layers, {B} blocks; median ms for the whole chain")
print(f"{'variant':22s} " + " ".join(f"K={k:<6d}" for k in Ks) + "   alpha us/layer   beta GB/s   checksum")
ref = {k: r["checksum"] for k, r in by["launch"].items()}
for v in order:
    ks = [k for k in Ks if k in by[v]]
    xs = [by[v][k]["bytes_per_layer"] for k in ks]
    ys = [by[v][k]["median_ms"] / L * 1e3 for k in ks]
    slope, icpt = fit(xs, ys) if len(ks) > 1 else (float("nan"), float("nan"))
    ok = all(abs(by[v][k]["checksum"] - ref[k]) <= 1e-3 * abs(ref[k]) for k in ks)
    tag = "ok" if ok else ("differs (expected)" if v == "nodep" else "WRONG RESULT")
    print(f"{v:22s} " + " ".join(f"{by[v][k]['median_ms']:8.3f}" if k in by[v] else "       -" for k in Ks)
          + f"   {icpt:10.2f}   {1e-3 / slope if slope == slope and slope > 0 else float('nan'):9.0f}   {tag}")

print("\ncost of one edge over the no-boundary run, us = (median - nodep) / L")
print(f"{'bytes/layer (MB)':22s} " + " ".join(f"{k * k * 4 / 1e6:8.1f}" for k in Ks))
for v in order:
    if v == "nodep":
        continue
    print(f"{v:22s} " + " ".join(
        f"{(by[v][k]['median_ms'] - by['nodep'][k]['median_ms']) / L * 1e3:8.2f}" if k in by[v] else "       -"
        for k in Ks))

files = sorted(glob.glob(f"{d}/ts_K*_*.bin"), key=lambda f: (int(os.path.basename(f).split("_")[1][1:]), f))
if files:
    print("\ntimestamped runs (one run each, us, layers 2 onward):")
    print("  work   = a block's time computing one layer")
    print("  idle   = a block's time between finishing layer l and starting work on layer l+1")
    print("  gap    = time with no block working: first start of l+1 minus last finish of l")
    print("           (negative means the layers overlapped, which would be a bug)")
    print("  spread = last block's finish minus first block's finish within a layer")
    print("  early  = for launched kernels, how long before its work started the block was already")
    print("           resident on the GPU (entry to work start)")
    print(f"  {'K':>5s} {'variant':22s} {'period':>8s} {'work':>8s} {'idle':>8s} {'gap':>8s} {'spread':>8s} {'early':>8s}")
for f in files:
    name = os.path.basename(f)[:-4]
    _, k, v = name.split("_", 2)
    a = array.array("Q")
    with open(f, "rb") as fh:
        a.frombytes(fh.read())
    if len(a) != L * B * 3 or 0 in a:
        print(f"  {k[1:]:>5s} {v:22s} incomplete timestamps, skipped")
        continue
    T = lambda l, b, i: a[(l * B + b) * 3 + i]  # noqa: E731
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    ls = range(2, L)
    work = mean([T(l, b, 2) - T(l, b, 1) for l in ls for b in range(B)]) / 1e3
    early = mean([T(l, b, 1) - T(l, b, 0) for l in ls for b in range(B)]) / 1e3
    idle = mean([T(l + 1, b, 1) - T(l, b, 2) for l in range(2, L - 1) for b in range(B)]) / 1e3
    ends = {l: [T(l, b, 2) for b in range(B)] for l in ls}
    starts = {l: [T(l, b, 1) for b in range(B)] for l in ls}
    gap = mean([min(starts[l + 1]) - max(ends[l]) for l in range(2, L - 1)]) / 1e3
    spread = mean([max(ends[l]) - min(ends[l]) for l in ls]) / 1e3
    period = (min(starts[L - 1]) - min(starts[2])) / (L - 3) / 1e3
    print(f"  {k[1:]:>5s} {v:22s} {period:8.1f} {work:8.1f} {idle:8.1f} {gap:8.1f} {spread:8.1f} {early:8.1f}")
