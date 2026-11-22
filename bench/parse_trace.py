"""Summarize GPU activity in torch-profiler Chrome traces written by vLLM workers.
Usage: parse_trace.py <trace dir> <client json> <out json>"""
import glob
import gzip
import json
import re
import sys
from collections import defaultdict

tdir, client, out = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3]
N = max(1, client["steps_in_window"])
CATS = [("nccl", re.compile(r"nccl", re.I)),
        ("gemm", re.compile(r"gemm|gemv|cutlass|matmul|cublas", re.I)),
        ("attention", re.compile(r"flash|attention|fmha|sdpa", re.I))]
res = {"client": client, "workers": []}
for path in sorted(glob.glob(f"{tdir}/**/*", recursive=True)):
    if not re.search(r"\.json(\.gz)?$", path):
        continue
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        ev = json.load(f)
    ev = ev["traceEvents"] if isinstance(ev, dict) else ev
    gpu = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not gpu:
        res["workers"].append({"file": path.split("/")[-1], "gpu_events": 0})
        continue
    by_cat, by_name, ivs = defaultdict(float), defaultdict(lambda: [0, 0.0]), []
    for e in gpu:
        nm, d = e["name"], e["dur"]
        cat = "memcpy/memset" if e["cat"] != "kernel" else next((c for c, rx in CATS if rx.search(nm)), "other")
        by_cat[cat] += d
        by_name[nm[:70]][0] += 1
        by_name[nm[:70]][1] += d
        ivs.append((e["ts"], e["ts"] + d))
    ivs.sort()
    busy, cs, ce = 0.0, None, None
    for s, en in ivs:
        if ce is None or s > ce:
            if ce is not None:
                busy += ce - cs
            cs, ce = s, en
        else:
            ce = max(ce, en)
    busy += ce - cs
    span = ivs[-1][1] - ivs[0][0]
    # the trace covers more steps than the client's window; count them from the trace itself
    N = max(1, round(span / 1e3 / client["step_ms_profiled"]))
    gd = sorted((e["dur"] for e in gpu), reverse=True)
    long_k = sum(1 for x in gd if x > 0.5 * gd[min(5, len(gd) - 1)])
    cpu_ops = sum(1 for e in ev if e.get("ph") == "X" and e.get("cat") == "cpu_op")
    launches = sum(1 for e in ev if e.get("ph") == "X" and e.get("cat") == "cuda_runtime"
                   and "Launch" in e.get("name", ""))
    res["workers"].append({
        "file": path.split("/")[-1], "steps_in_trace": N, "gpu_events_per_step": len(gpu) / N,
        "busy_ms_per_step": busy / N / 1e3, "span_ms_per_step": span / N / 1e3,
        "cat_ms_per_step": {k: v / N / 1e3 for k, v in by_cat.items()},
        "cpu_ops_per_step": cpu_ops / N, "kernel_launch_calls_per_step": launches / N,
        "long_kernel_count": long_k, "span_over_profiled_step": span / 1e3 / client["step_ms_profiled"],
        "top": sorted(((n, c / N, d / N / 1e3) for n, (c, d) in by_name.items()), key=lambda x: -x[2])[:8]})
json.dump(res, open(out, "w"), indent=1)
for w in res["workers"]:
    print(json.dumps({k: v for k, v in w.items() if k != "top"}))
