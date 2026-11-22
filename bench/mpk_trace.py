"""Decode a raw Mirage persistent-kernel profiler buffer into a per-step time budget.
Usage: mpk_trace.py <buffer.npy> <out.json>
Layout (from mirage profiler.h / profiler_persistent.py): entry 0 is a header
(num_blocks, num_groups as int32); stream (block b, group g) owns entries
1 + b*G + g, then every B*G entries. Each entry is (tag:u32, timestamp_ns:u32).
"""
import json
import sys
from collections import defaultdict

import numpy as np

NAMES = {10: "begin", 101: "embed", 108: "linear+residual", 110: "argmax_partial", 111: "argmax_reduce",
         116: "attention", 118: "silu_mul", 119: "rmsnorm", 120: "linear", 200: "sched_tasks",
         201: "sched_events", 202: "get_event", 203: "get_next_task", 204: "sched_prepare_batch"}
buf = np.load(sys.argv[1])
B, G = (int(x) for x in buf[:1].view(np.int32))
body = buf[1:]
streams = {}
for b in range(B):
    for g in range(G):
        s = body[b * G + g::B * G]
        s = s[s != 0]
        if len(s) == 0:
            continue
        tag = (s & 0xFFFFFFFF).astype(np.int64)
        ts = (s >> 32).astype(np.int64)
        ts = ts + (np.cumsum(np.concatenate([[0], (np.diff(ts) < -2**31)])) << 32)  # unwrap 32-bit timer
        streams[(b, g)] = (tag >> 19, (tag >> 2) & 0x1FF, tag & 3, ts)

# decode-iteration boundaries: argmax_reduce (111) ends once per iteration
ends = sorted(int(t) for (_no, idx, ty, ts) in streams.values() for t in ts[(idx == 111) & (ty == 1)])
res = {"num_blocks": B, "num_groups": G, "streams": len(streams), "iterations": len(ends)}
if len(ends) < 12:
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    sys.exit(f"too few iterations found: {res}")
lo, hi = ends[7], ends[-1]           # skip the prompt iterations and the first decode steps
nsteps = len(ends) - 8
step_ms = (hi - lo) / nsteps / 1e6
roles = defaultdict(lambda: {"n": 0, "busy": defaultdict(float), "count": defaultdict(float), "span": 0.0})
unpaired = 0
for key, (_no, idx, ty, ts) in streams.items():
    m = (ts >= lo) & (ts <= hi)
    idx, ty, ts = idx[m], ty[m], ts[m]
    if len(ts) == 0:
        continue
    role = "scheduler" if (idx >= 200).any() and not ((idx >= 100) & (idx < 200)).any() else "worker"
    r = roles[role]
    r["n"] += 1
    open_ = {}
    for i, t, x in zip(idx.tolist(), ty.tolist(), ts.tolist()):
        if t == 0:
            open_[i] = x
        elif t == 1 and i in open_:
            r["busy"][i] += x - open_.pop(i)
            r["count"][i] += 1
        elif t == 1:
            unpaired += 1
    r["span"] += hi - lo
res.update(step_ms_profiled=step_ms, steps_measured=nsteps, unpaired_ends=unpaired, roles={})
print(f"blocks {B} groups {G} streams {len(streams)} | {nsteps} decode steps, {step_ms:.3f} ms per step (profiling on)")
for role, r in roles.items():
    n = r["n"]
    per = {NAMES.get(i, str(i)): (r["busy"][i] / n / nsteps / 1e6, r["count"][i] / n / nsteps) for i in r["busy"]}
    busy = sum(v[0] for v in per.values())
    res["roles"][role] = {"streams": n, "busy_ms_per_step": busy, "idle_ms_per_step": step_ms - busy,
                          "by_task": {k: {"ms": v[0], "tasks": v[1]} for k, v in per.items()}}
    print(f"\n{role}: {n} streams; per stream per step: in tasks {busy:.3f} ms, outside tasks {step_ms - busy:.3f} ms "
          f"({(step_ms - busy) / step_ms:.0%})")
    for k, v in sorted(per.items(), key=lambda kv: -kv[1][0]):
        print(f"   {k:18s} {v[0]:7.3f} ms  {v[1]:7.1f} tasks  {1e3 * v[0] / max(v[1], 1e-9):7.1f} us/task")
json.dump(res, open(sys.argv[2], "w"), indent=1)
