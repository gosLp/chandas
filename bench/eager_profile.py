"""Single-GPU decode step decomposition for a kernel-per-operator stack (eager PyTorch).

For each batch size it reports, per decode step:
  wall_ms        un-profiled wall time (one sync at the end of the timed loop)
  kern_busy_ms   union of GPU activity intervals seen by the profiler (CUPTI timestamps)
  n_gpu_events   number of GPU activities (kernels + memcpy/memset) per step
  floor_ms       bytes that must be read from HBM per step / peak HBM bandwidth
so that wall = floor + (kern_busy - floor) + (wall - kern_busy):
  bandwidth floor | in-kernel time above the floor | time with no kernel running.
"""
import json
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM

MODEL = "Qwen/Qwen3-8B"
HBM_BYTES_PER_S = 1555e9  # A100-SXM4-40GB nominal peak
PROMPT = 512
out_path = sys.argv[1]

model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
cfg = model.config
emb = model.get_input_embeddings().weight
head = model.get_output_embeddings().weight
tied = head is emb or head.data_ptr() == emb.data_ptr()
total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
emb_bytes = emb.numel() * emb.element_size()
# Every step reads all block weights and the full LM head; the input embedding is a row gather.
step_weight_bytes = total_bytes if tied else total_bytes - emb_bytes
kv_bytes_per_tok = cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * (
    cfg.hidden_size // cfg.num_attention_heads) * 2

res = {"model": MODEL, "tied_head": bool(tied), "total_param_bytes": total_bytes,
       "step_weight_bytes": step_weight_bytes, "kv_bytes_per_token": kv_bytes_per_tok,
       "hbm_bytes_per_s": HBM_BYTES_PER_S, "prompt_tokens": PROMPT,
       "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "runs": []}


@torch.inference_mode()
def run(batch):
    g = torch.Generator(device="cuda").manual_seed(0)
    ids = torch.randint(1000, 100000, (batch, PROMPT), device="cuda", generator=g)
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = model(input_ids=ids, use_cache=True)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t
    state = {"past": out.past_key_values, "ids": out.logits[:, -1].argmax(-1, keepdim=True)}

    def step():
        o = model(input_ids=state["ids"], past_key_values=state["past"], use_cache=True)
        state["past"] = o.past_key_values
        state["ids"] = o.logits[:, -1].argmax(-1, keepdim=True)

    for _ in range(8):
        step()
    torch.cuda.synchronize()
    n = 64
    t = time.perf_counter()
    for _ in range(n):
        step()
    torch.cuda.synchronize()
    wall = (time.perf_counter() - t) / n

    k = 8
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(k):
            step()
        torch.cuda.synchronize()
    ivs, names = [], {}
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            s, en = e.time_range.start, e.time_range.end
            ivs.append((s, en))
            key = e.name[:60]
            names[key] = names.get(key, 0) + (en - s)
    ivs.sort()
    busy, cur_s, cur_e = 0.0, None, None
    for s, en in ivs:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, en
        else:
            cur_e = max(cur_e, en)
    if cur_e is not None:
        busy += cur_e - cur_s
    span = (ivs[-1][1] - ivs[0][0]) if ivs else 0.0
    ctx = PROMPT + 8 + n // 2
    floor = (step_weight_bytes + batch * ctx * kv_bytes_per_tok) / HBM_BYTES_PER_S
    top = sorted(names.items(), key=lambda kv: -kv[1])[:6]
    return {"batch": batch, "prefill_tok_per_s": batch * PROMPT / prefill_s,
            "wall_ms": wall * 1e3, "kern_busy_ms": busy / k / 1e3,
            "profiled_span_ms": span / k / 1e3, "n_gpu_events": len(ivs) / k,
            "floor_ms": floor * 1e3, "tok_per_s": batch / wall,
            "top_gpu_events_ms_per_step": [(nm, d / k / 1e3) for nm, d in top]}


for b in (1, 8, 32):
    r = run(b)
    res["runs"].append(r)
    print(json.dumps(r), flush=True)
json.dump(res, open(out_path, "w"), indent=1)
