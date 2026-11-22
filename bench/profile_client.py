"""Drive one decode stream, switch the server's torch profiler on for a short window,
and report how many decode steps fell inside it. Usage: profile_client.py <base url> <out json>"""
import asyncio
import json
import random
import sys
import time

import aiohttp

base, out = sys.argv[1], sys.argv[2]
MODEL = "Qwen/Qwen3-8B"


async def main():
    ct = []
    body = {"model": MODEL, "prompt": [random.Random(7).randrange(1000, 100000) for _ in range(64)],
            "max_tokens": 4000, "temperature": 0, "stream": True, "ignore_eos": True}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
        async def stream():
            async with s.post(base + "/v1/completions", json=body) as r:
                async for line in r.content:
                    if line.startswith(b"data: ") and b'"choices"' in line:
                        ct.append(time.time())
        task = asyncio.create_task(stream())
        await asyncio.sleep(4.0)
        ta = time.time()
        async with s.post(base + "/start_profile") as r:
            await r.read()
        t0 = time.time()
        await asyncio.sleep(1.2)
        t1 = time.time()
        async with s.post(base + "/stop_profile") as r:
            await r.read()
        tb = time.time()
        task.cancel()
    warm = [b - a for a, b in zip(ct, ct[1:]) if 1.0 <= a - ct[0] and b <= ta]
    prof = [b - a for a, b in zip(ct, ct[1:]) if t0 <= a and b <= t1]
    json.dump({"t0": t0, "t1": t1, "start_call_s": t0 - ta, "stop_call_s": tb - t1,
               "steps_in_window": sum(1 for t in ct if t0 <= t <= t1),
               "step_ms_unprofiled": 1e3 * sum(warm) / len(warm),
               "step_ms_profiled": 1e3 * sum(prof) / max(1, len(prof))}, open(out, "w"), indent=1)


asyncio.run(main())
