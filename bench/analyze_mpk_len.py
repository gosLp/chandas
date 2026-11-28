"""Analyze Mirage MPK length-scaling logs and decode-step breakdown.

Usage: python3 bench/analyze_mpk_len.py <results/2026-11-21-athena-mpk>

Mirage's demo/qwen3/demo.py computes:
    per_tok_ms = run_time / (prompt_len + tokens_generated)
Because the prompt (39 tokens) is processed in chunked-prefill steps of
max_num_batched_tokens=8 (~5 iterations) rather than 39 decode steps, dividing
total runtime by (prompt_len + tokens_generated) artificially deflates the
reported per-token latency at short lengths (e.g., 9.615 ms at L=128, below
the 9.74 ms HBM weight-read floor).

Taking finite differences between successive max_seq_length runs isolates the
true marginal decode step latency and its slope vs. context length.
"""
import json
import os
import re
import sys

HBM_BYTES_PER_S = 1555e9  # A100-SXM4-40GB nominal peak
WEIGHT_BYTES = 15.14e9    # Qwen3-8B active weights per step (bf16, untied head)
KV_BYTES_PER_TOK = 147456 # 36 layers * 2 * 8 kv_heads * 128 dim * 2 bytes

d = sys.argv[1]
pat = re.compile(
    r"Prompt length\s+(\d+),\s+generate length\s+(-?\d+),\s+per-token latency:\s+([0-9.]+)\s+ms"
)

rows = []
for L in (128, 256, 384, 512, 768, 1024):
    path = os.path.join(d, "mpk_L{}.log".format(L))
    if not os.path.exists(path):
        continue
    text = open(path).read()
    m = pat.search(text)
    if not m:
        continue
    prompt = int(m.group(1))
    gen = int(m.group(2))
    reported = float(m.group(3))
    total_ms = reported * (prompt + gen)
    rows.append((L, prompt, gen, reported, total_ms))

print("Mirage MPK Qwen3-8B batch-1 length sweep (A100-40GB, weight floor = {:.2f} ms)".format(
    WEIGHT_BYTES / HBM_BYTES_PER_S * 1e3
))
print("{:>6s} {:>6s} {:>6s} {:>11s} {:>10s} {:>12s} {:>12s} {:>11s}".format(
    "maxL", "prompt", "gen", "reported_ms", "total_ms", "marg_step_ms", "kv_floor_ms", "above_floor"
))
prev = None
marg_points = []
for L, prompt, gen, reported, total_ms in rows:
    if prev is None:
        print("{:6d} {:6d} {:6d} {:11.3f} {:10.1f} {:>12s} {:>12s} {:>11s}".format(
            L, prompt, gen, reported, total_ms, "-", "-", "-"
        ))
    else:
        pL, _, pgen, _, ptot = prev
        dgen = gen - pgen
        dtot = total_ms - ptot
        marg = dtot / dgen
        mid_ctx = 0.5 * (pL + L)
        floor = (WEIGHT_BYTES + mid_ctx * KV_BYTES_PER_TOK) / HBM_BYTES_PER_S * 1e3
        marg_points.append((mid_ctx, marg, floor))
        print("{:6d} {:6d} {:6d} {:11.3f} {:10.1f} {:12.3f} {:12.3f} {:+10.3f}".format(
            L, prompt, gen, reported, total_ms, marg, floor, marg - floor
        ))
    prev = (L, prompt, gen, reported, total_ms)

if len(marg_points) >= 2:
    c0, m0, f0 = marg_points[0]
    c1, m1, f1 = marg_points[-1]
    slope_us = (m1 - m0) / (c1 - c0) * 1e3
    floor_slope_us = (f1 - f0) / (c1 - c0) * 1e3
    print("\nMarginal context-length slope ({:.0f} -> {:.0f} tokens):".format(c0, c1))
    print("  measured MPK slope : {:.3f} us/token".format(slope_us))
    print("  KV-cache HBM floor : {:.3f} us/token  ({:.1f}x steeper than HBM floor)".format(
        floor_slope_us, slope_us / floor_slope_us
    ))

raw_summary = os.path.join(d, "mpk_raw", "summary.json")
if os.path.exists(raw_summary):
    s = json.load(open(raw_summary))
    span = s["span_ms"]
    in_tasks = s["in_tasks_ms"]
    out_tasks = span - in_tasks
    print("\nOn-GPU persistent-kernel worker breakdown (mpk_raw/summary.json):")
    print("  workers: {} / 108 SMs (12 SMs dedicated to schedulers)".format(s["workers"]))
    print("  step span: {:.3f} ms | in tasks: {:.3f} ms ({:.1%}) | outside tasks: {:.3f} ms ({:.1%})".format(
        span, in_tasks, in_tasks / span, out_tasks, out_tasks / span
    ))
    by_task = s["by_task_ms"]
    tasks_per = s["tasks_per_worker"]
    for name, ms in sorted(by_task.items(), key=lambda kv: -kv[1]):
        if ms < 0.005:
            continue
        cnt = tasks_per.get(name, 0.0)
        print("    {:28s} {:7.3f} ms  ({:5.1f} tasks/worker, {:6.1f} us/task)".format(
            name, ms, cnt, ms * 1e3 / max(cnt, 1e-9)
        ))
