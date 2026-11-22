"""Summarize run_pair.sh. Usage: analyze_pair.py <results dir>

Part A: two model servers on one GPU. Each workload's rate is divided by its solo rate;
the sum of the two fractions is 1.0 for pure time slicing and 2.0 for no interference.
Part B: where a decode step's GPU time goes, from the workers' profiler traces.
"""
import json
import os
import sys

d = sys.argv[1]
BETA, W = 1555e9, 15.14e9


def rate(path):
    if not os.path.exists(path):
        return None
    sc = next(iter(json.load(open(path)).values()))
    g, s = next(iter(sc["groups"].items()))
    if s["n_err"]:
        print(f"   note: {os.path.basename(path)} had {s['n_err']} errors: {s['first_err']}")
    if g == "decode":
        return s["win_tok_per_s"], s["win_gap_ms"]
    return (s["conc"] * s["plen"] / s["latency_s"] if s["latency_s"] else 0.0), None


for mode in ("timeslice", "mps"):
    sd, sp = rate(f"{d}/{mode}_solo_decode.json"), rate(f"{d}/{mode}_solo_prefill.json")
    if not sd or not sp:
        print(f"[A] {mode}: missing")
        continue
    print(f"\n[A] two processes on one A100, {mode}")
    print(f"  solo: decode {sd[0]:.0f} tok/s (token gap {sd[1]:.1f} ms), prefill {sp[0]:.0f} tok/s")
    for tag, fa, fb, sa, sb in (("decode + prefill", "dp_decode", "dp_prefill", sd, sp),
                                ("decode + decode", "dd_decodeA", "dd_decodeB", sd, sd),
                                ("prefill + prefill", "pp_prefillA", "pp_prefillB", sp, sp)):
        a, b = rate(f"{d}/{mode}_{fa}.json"), rate(f"{d}/{mode}_{fb}.json")
        if not a or not b:
            print(f"  {tag}: missing")
            continue
        gap = f", decode token gap {a[1]:.1f} ms" if a[1] else ""
        print(f"  {tag:18s} {a[0]/sa[0]:5.0%} + {b[0]/sb[0]:5.0%} = {a[0]/sa[0] + b[0]/sb[0]:.2f}"
              f"   ({a[0]:.0f} and {b[0]:.0f} tok/s{gap})")

print("\n[B] decode step at batch 1, per GPU worker (ms per step)")
print(" gpus  step(unprofiled)  floor  kernels-busy  gemm  attention  nccl  other  memcpy  kernels/step")
for tp in (1, 2, 4):
    p = f"{d}/prof_summary_tp{tp}.json"
    if not os.path.exists(p):
        continue
    r = json.load(open(p))
    c = r["client"]
    ws = [w for w in r["workers"] if w.get("busy_ms_per_step")]
    for w in ws:
        cat = w["cat_ms_per_step"]
        print(f" {tp:4d}  {c['step_ms_unprofiled']:8.2f} (prof {c['step_ms_profiled']:.2f})  {W/tp/BETA*1e3:5.2f}  "
              f"{w['busy_ms_per_step']:8.2f}  {cat.get('gemm', 0):6.2f}  {cat.get('attention', 0):6.2f}  "
              f"{cat.get('nccl', 0):6.2f}  {cat.get('other', 0):5.2f}  {cat.get('memcpy/memset', 0):5.2f}  "
              f"{w['gpu_events_per_step']:6.0f}   [{w['steps_in_trace']} steps]")
    if ws:
        print("   top kernels on first worker: " + "; ".join(f"{n[:38]} x{k:.0f} {ms:.2f}" for n, k, ms in ws[0]["top"][:6]))
