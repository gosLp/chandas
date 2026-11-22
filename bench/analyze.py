"""Turn the athena bubble-map run into tables. Usage: analyze.py <results dir>"""
import csv
import glob
import json
import os
import sys
import time
from collections import defaultdict

d = sys.argv[1]
eager = json.load(open(f"{d}/eager.json")) if os.path.exists(f"{d}/eager.json") else None
BETA = 1555e9
W = eager["step_weight_bytes"] if eager else 16.4e9
KV = eager["kv_bytes_per_token"] if eager else 147456

if eager:
    print(f"model {eager['model']}  weights read per step {W/1e9:.2f} GB  KV {KV/1024:.0f} KiB/token  "
          f"tied head {eager['tied_head']}")
    print("\n[1] eager PyTorch, one A100, decode step after a 512-token prompt")
    print("batch  wall_ms  floor_ms  in-kernel-above-floor  no-kernel-running  gpu_events/step  tok/s")
    for r in eager["runs"]:
        w, b, f = r["wall_ms"], r["kern_busy_ms"], r["floor_ms"]
        print(f"{r['batch']:5d}  {w:7.2f}  {f:8.2f}  {b-f:8.2f} ({(b-f)/w:4.0%})      "
              f"{w-b:7.2f} ({(w-b)/w:4.0%})  {r['n_gpu_events']:10.0f}  {r['tok_per_s']:8.1f}")

gpu = defaultdict(list)  # index -> [(epoch, util, memutil)]
if os.path.exists(f"{d}/gpu.csv"):
    for row in csv.reader(open(f"{d}/gpu.csv")):
        try:
            ts = row[0].strip()
            ep = time.mktime(time.strptime(ts[:19], "%Y/%m/%d %H:%M:%S")) + float("0" + ts[19:])
            gpu[int(row[1])].append((ep, float(row[2]), float(row[3])))
        except (ValueError, IndexError):
            pass


def gpu_window(lo, hi, n):
    us, ms = [], []
    for i in range(n):
        s = [(u, m) for (t, u, m) in gpu.get(i, []) if lo <= t <= hi]
        if s:
            us.append(sum(x[0] for x in s) / len(s))
            ms.append(sum(x[1] for x in s) / len(s))
    return (sum(us) / len(us), sum(ms) / len(ms)) if us else (float("nan"), float("nan"))


def cpu_window(path, lo, hi):
    per = defaultdict(list)
    if not os.path.exists(path):
        return None
    for row in csv.reader(open(path)):
        t = float(row[0])
        if lo <= t <= hi:
            per[(row[1], row[2], row[3])].append(float(row[4]))
    secs = max(1.0, hi - lo)
    load = sorted(((sum(v) / secs, k) for k, v in per.items()), reverse=True)
    return load


table = {}
for path in sorted(glob.glob(f"{d}/load_tp*.json")):
    tp = int(path.split("load_tp")[1].split(".")[0])
    res = json.load(open(path))
    print(f"\n[2] vLLM, tensor parallel over {tp} GPU(s)")
    print("scenario        group    conc  out_tok/s   in_tok/s  step_ms  floor_ms  floor/step  "
          "gpu_busy%  gpu_mem%  hottest host threads (cores)")
    for name, sc in res.items():
        lo, hi = sc["t_start"] + sc["warm"], sc["t_deadline"]
        gu, gm = gpu_window(lo, hi, tp)
        cl = cpu_window(f"{d}/cpu_tp{tp}.csv", lo, hi) or []
        hot = "  ".join(f"{k[2]}:{v:.2f}" for v, k in cl[:3])
        tot = sum(v for v, _ in cl)
        for g, s in sc["groups"].items():
            # closed loop: steady-state rate from mean request latency (window counts are quantized)
            if s.get("latency_s"):
                s["out_tok_per_s"] = s["conc"] * s["max_tokens"] / s["latency_s"]
                s["in_tok_per_s"] = s["conc"] * s["plen"] / s["latency_s"]
            table[(tp, name, g)] = s
            step = s["tpot_ms"]
            if g == "decode" and step:
                ctx = s["plen"] + s["max_tokens"] / 2
                conc_all = s["conc"]
                floor = (W + conc_all * ctx * KV) / tp / BETA * 1e3
                fs = f"{step:7.2f}  {floor:8.2f}  {floor/step:9.0%}"
            else:
                fs = f"{'':7}  {'':8}  {'':9}"
            err = f"  ERR {s['n_err']}: {s['first_err']}" if s["n_err"] else ""
            print(f"{name:15s} {g:8s} {s['conc']:4d}  {s['out_tok_per_s']:9.1f}  {s['in_tok_per_s']:9.0f}  {fs}  "
                  f"{gu:8.0f}  {gm:8.0f}  {hot}  (all threads {tot:.1f}){err}")

print("\n[3] scaling with GPUs (throughput relative to 1 GPU; ideal = number of GPUs)")
for (tp, name, g), s in sorted(table.items()):
    base = table.get((1, name, g))
    if tp > 1 and base:
        key = "in_tok_per_s" if g == "prefill" else "out_tok_per_s"
        if base[key]:
            print(f"  {name:12s} {g:8s} {tp} GPUs: {s[key]/base[key]:.2f}x  ({base[key]:.0f} -> {s[key]:.0f} tok/s)")

a, b, m = table.get((1, "decode_c16", "decode")), table.get((1, "prefill_c4", "prefill")), None
md, mp = table.get((1, "mixed_d16_p4", "decode")), table.get((1, "mixed_d16_p4", "prefill"))
if a and b and md and mp and md.get("tpot_ms"):  # mixed runs are summarized from results/*-phase-mix
    print("\n[4] decode and prefill sharing one GPU")
    print(f"  decode alone   {a['out_tok_per_s']:.0f} tok/s, step {a['tpot_ms']:.1f} ms")
    print(f"  prefill alone  {b['in_tok_per_s']:.0f} tok/s")
    print(f"  together       decode {md['out_tok_per_s']:.0f} tok/s ({md['out_tok_per_s']/a['out_tok_per_s']:.0%}), "
          f"step {md['tpot_ms']:.1f} ms; prefill {mp['in_tok_per_s']:.0f} tok/s ({mp['in_tok_per_s']/b['in_tok_per_s']:.0%})")
    print(f"  sum of the two fractions {md['out_tok_per_s']/a['out_tok_per_s'] + mp['in_tok_per_s']/b['in_tok_per_s']:.2f} "
          "(1.0 = pure time slicing, 2.0 = no interference)")
