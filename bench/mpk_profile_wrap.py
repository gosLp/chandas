"""Run the Mirage qwen3 demo with profiling, but keep the raw on-GPU timing buffer.

The stock demo allocates a 3000*128-entry buffer, which holds only a couple of decode
steps per worker, and then converts it to a Perfetto trace. This wrapper (which does not
modify the Mirage checkout) enlarges the buffer and saves it raw so we can decode it.
Usage: mpk_profile_wrap.py <out.npy> <demo.py> [demo args...]
"""
import os
import runpy
import sys

import numpy as np
import torch

out, demo = sys.argv[1], sys.argv[2]
sys.argv = [demo] + sys.argv[3:]
sys.path.insert(0, os.path.dirname(os.path.abspath(demo)))  # the demo imports its sibling `models` package
ENTRIES = 48_000_000
_zeros = torch.zeros


def zeros(*a, **k):
    if a and a[0] == 3000 * 128 and k.get("dtype") == torch.uint64:
        return _zeros(ENTRIES, **k)
    return _zeros(*a, **k)


torch.zeros = zeros


def dump(buf, *_a, **_k):
    arr = buf.detach().cpu().numpy()
    last = int(np.flatnonzero(arr)[-1]) + 1 if arr.any() else 1
    np.save(out, arr[:last])
    print(f"[wrap] saved {last} profiler entries to {out}", flush=True)


import mirage.mpk.persistent_kernel as pk  # noqa: E402
import mirage.mpk.profiler_persistent as pp  # noqa: E402

for mod in (pp, pk):
    if hasattr(mod, "export_to_perfetto_trace"):
        mod.export_to_perfetto_trace = dump
    if hasattr(mod, "export_to_csv"):
        mod.export_to_csv = lambda *a, **k: None
pp.export_to_perfetto_trace, pp.export_to_csv = dump, (lambda *a, **k: None)
runpy.run_path(demo, run_name="__main__")
