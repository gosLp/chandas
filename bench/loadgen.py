"""Closed-loop load generator for an OpenAI-compatible completions server.

A scenario is a set of groups run concurrently for a fixed duration. Each group is
`conc` workers that send one request after another: a random prompt of `plen` token
ids (so no prefix is ever reused) and exactly `max_tokens` generated tokens.
"""
import argparse
import asyncio
import json
import random
import time
import urllib.request

import aiohttp

SUITES = {
    # name: [(group, conc, prompt_tokens, max_tokens), ...]
    "tp1": [
        ("decode_c1", [("decode", 1, 64, 256)]),
        ("decode_c4", [("decode", 4, 64, 256)]),
        ("decode_c16", [("decode", 16, 64, 256)]),
        ("decode_c64", [("decode", 64, 64, 256)]),
        ("prefill_c4", [("prefill", 4, 8192, 1)]),
        ("mixed_d16_p4", [("decode", 16, 64, 256), ("prefill", 4, 8192, 1)]),
    ],
    "mix": [
        ("decode_c16", [("decode", 16, 64, 256)]),
        ("prefill_c4", [("prefill", 4, 8192, 1)]),
        ("mixed_d16_p1", [("decode", 16, 64, 256), ("prefill", 1, 8192, 1)]),
        ("mixed_d16_p4", [("decode", 16, 64, 256), ("prefill", 4, 8192, 1)]),
    ],
    "pair": [
        ("decode_c16", [("decode", 16, 64, 256)]),
        ("prefill_c2", [("prefill", 2, 6144, 1)]),
    ],
    "tpn": [
        ("decode_c1", [("decode", 1, 64, 256)]),
        ("decode_c16", [("decode", 16, 64, 256)]),
        ("decode_c64", [("decode", 64, 64, 256)]),
        ("prefill_c4", [("prefill", 4, 8192, 1)]),
    ],
}


def scrape(base):
    out = {}
    try:
        txt = urllib.request.urlopen(base + "/metrics", timeout=10).read().decode()
    except Exception as ex:  # noqa: BLE001
        return {"error": str(ex)}
    for line in txt.splitlines():
        if line.startswith("#") or "_bucket" in line or "_created" in line:
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


async def one(session, url, model, plen, max_tokens, rng):
    body = {"model": model, "prompt": [rng.randrange(1000, 100000) for _ in range(plen)],
            "max_tokens": max_tokens, "temperature": 0, "stream": True, "ignore_eos": True,
            "stream_options": {"include_usage": True}}
    t0, tf, chunks, usage, err, ct = time.time(), None, 0, {}, None, []
    try:
        async with session.post(url, json=body) as r:
            if r.status != 200:
                err = f"{r.status} {(await r.text())[:300]}"
            else:
                async for line in r.content:
                    if not line.startswith(b"data: "):
                        continue
                    d = line[6:].strip()
                    if d == b"[DONE]":
                        break
                    j = json.loads(d)
                    if j.get("usage"):
                        usage = j["usage"]
                    if j.get("choices"):
                        if tf is None:
                            tf = time.time()
                        chunks += 1
                        ct.append(time.time())
    except Exception as ex:  # noqa: BLE001
        err = repr(ex)
    return {"t0": t0, "tf": tf, "t1": time.time(), "chunks": chunks, "err": err, "ct": ct,
            "ctok": usage.get("completion_tokens"), "ptok": usage.get("prompt_tokens")}


async def worker(session, url, model, plen, max_tokens, deadline, seed, sink):
    rng = random.Random(seed)
    while time.time() < deadline:
        sink.append(await one(session, url, model, plen, max_tokens, rng))


def summarize(reqs, lo, hi):
    ok = [r for r in reqs if not r["err"] and r["ctok"]]
    win = [r for r in ok if lo <= r["t1"] <= hi]
    dur = hi - lo
    tpot = [(r["t1"] - r["tf"]) / (r["ctok"] - 1) for r in win if r["ctok"] > 1 and r["tf"]]
    ttft = [r["tf"] - r["t0"] for r in win if r["tf"]]
    lat = [r["t1"] - r["t0"] for r in win]
    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    # per-token view: chunks that arrived inside the window, from every request (finished or not)
    live = [r for r in reqs if not r["err"]]
    win_chunks = sum(1 for r in live for t in r["ct"] if lo <= t <= hi)
    gaps = [b - a for r in live for a, b in zip(r["ct"], r["ct"][1:]) if lo <= a and b <= hi]
    one_tok = all(r["ctok"] == r["chunks"] for r in ok)
    return {"win_tok_per_s": win_chunks / dur, "win_gap_ms": mean(gaps) and mean(gaps) * 1e3,
            "win_gap_p99_ms": (sorted(gaps)[int(0.99 * (len(gaps) - 1))] * 1e3) if gaps else None,
            "chunk_is_one_token": one_tok,
            "n_total": len(reqs), "n_err": len(reqs) - len(ok), "n_window": len(win),
            "first_err": next((r["err"] for r in reqs if r["err"]), None),
            "out_tok_per_s": sum(r["ctok"] for r in win) / dur,
            "in_tok_per_s": sum(r["ptok"] or 0 for r in win) / dur,
            "tpot_ms": mean(tpot) and mean(tpot) * 1e3, "ttft_ms": mean(ttft) and mean(ttft) * 1e3,
            "latency_s": mean(lat)}


async def run_scenario(base, model, groups, duration, warm):
    url = base + "/v1/completions"
    sinks = {g[0]: [] for g in groups}
    m0 = scrape(base)
    ts = time.time()
    deadline = ts + duration
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=None)) as s:
        tasks = []
        for gi, (name, conc, plen, mt) in enumerate(groups):
            for w in range(conc):
                tasks.append(worker(s, url, model, plen, mt, deadline, 1000 * gi + w + int(ts), sinks[name]))
        await asyncio.gather(*tasks)
    te = time.time()
    m1 = scrape(base)
    dm = {k: m1[k] - m0.get(k, 0.0) for k in m1 if isinstance(m1[k], float) and m1[k] != m0.get(k, 0.0)}
    return {"t_start": ts, "t_deadline": deadline, "t_end": te, "warm": warm,
            "groups": {name: dict(conc=conc, plen=plen, max_tokens=mt, **summarize(sinks[name], ts + warm, deadline))
                       for (name, conc, plen, mt) in groups},
            "metrics_delta": dm}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8011")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--duration", type=float, default=40)
    ap.add_argument("--warm", type=float, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="run just this scenario of the suite")
    a = ap.parse_args()
    res = {}
    for name, groups in SUITES[a.suite]:
        if a.only and name != a.only:
            continue
        res[name] = await run_scenario(a.base, a.model, groups, a.duration, a.warm)
        print(name, json.dumps(res[name]["groups"]), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        await asyncio.sleep(3)


asyncio.run(main())
