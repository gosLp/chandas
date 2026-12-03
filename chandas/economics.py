"""Chandas Serving Economics & $/1M-Token Unit-Cost Engine (Side-by-Side Track B).

Translates real measured GPU step latencies (A100-40GB / GH200-96GB) into
monetizable serving cloud economics:
  - Effective throughput (tok/s/GPU) under strict TPOT SLOs
  - Cost per 1M output tokens ($/1M tok) at standard cloud GPU hourly rates
  - GPU fleet size required for target production QPS / tok/s
  - Annual GPU spend savings vs. vLLM, Triton/cuBLAS, and Mirage MPK
"""
import json


# Representative on-demand cloud GPU hourly pricing ($/GPU-hour)
GPU_HOURLY_USD = {
    "A100_40GB": 1.65,
    "H100_80GB": 2.95,
    "GH200_96GB": 3.40,
    "H200_141GB": 3.99,
}


def compute_serving_economics(
    workload_name,
    gpu_key,
    num_gpus,
    batch_size,
    step_ms,
    tpot_slo_ms=None,
    utilization=0.75,
    gpu_hourly_usd=None,
):
    """Compute throughput, SLO compliance, and $/1M output tokens for one config."""
    rate = gpu_hourly_usd if gpu_hourly_usd is not None else GPU_HOURLY_USD[gpu_key]
    raw_tok_per_s = (float(batch_size) / (float(step_ms) / 1e3))
    eff_tok_per_s = raw_tok_per_s * utilization
    eff_tok_per_hr = eff_tok_per_s * 3600.0
    cost_per_hr = rate * num_gpus
    usd_per_1m_tok = (cost_per_hr / max(1.0, eff_tok_per_hr)) * 1e6
    slo_ok = (tpot_slo_ms is None) or (step_ms <= tpot_slo_ms)
    return {
        "workload": workload_name,
        "gpu": gpu_key,
        "num_gpus": num_gpus,
        "batch": batch_size,
        "step_ms": round(step_ms, 2),
        "tpot_slo_ms": tpot_slo_ms,
        "slo_ok": slo_ok,
        "raw_tok_per_s": round(raw_tok_per_s, 1),
        "eff_tok_per_s": round(eff_tok_per_s, 1),
        "usd_per_1m_tok": round(usd_per_1m_tok, 4),
    }


def compare_fleet_roi(baseline_econ, chandas_econ, target_tok_per_s=100000.0):
    """Compare fleet size and annual GPU spend at a target serving volume (tok/s)."""
    base_rate = GPU_HOURLY_USD[baseline_econ["gpu"]]
    vc_rate = GPU_HOURLY_USD[chandas_econ["gpu"]]

    base_replicas = int((target_tok_per_s + baseline_econ["eff_tok_per_s"] - 1) // baseline_econ["eff_tok_per_s"])
    vc_replicas = int((target_tok_per_s + chandas_econ["eff_tok_per_s"] - 1) // chandas_econ["eff_tok_per_s"])

    base_gpus = base_replicas * baseline_econ["num_gpus"]
    vc_gpus = vc_replicas * chandas_econ["num_gpus"]

    hrs_per_yr = 24.0 * 365.0
    base_annual_usd = base_gpus * base_rate * hrs_per_yr
    vc_annual_usd = vc_gpus * vc_rate * hrs_per_yr
    savings_usd = base_annual_usd - vc_annual_usd
    cost_reduction_pct = (savings_usd / max(1.0, base_annual_usd)) * 100.0

    return {
        "target_tok_per_s": target_tok_per_s,
        "baseline_usd_per_1m": baseline_econ["usd_per_1m_tok"],
        "chandas_usd_per_1m": chandas_econ["usd_per_1m_tok"],
        "speedup_x": round(baseline_econ["step_ms"] / max(1e-9, chandas_econ["step_ms"]), 2),
        "baseline_gpus": base_gpus,
        "chandas_gpus": vc_gpus,
        "gpus_saved": base_gpus - vc_gpus,
        "baseline_annual_usd": round(base_annual_usd, 0),
        "chandas_annual_usd": round(vc_annual_usd, 0),
        "annual_savings_usd": round(savings_usd, 0),
        "cost_reduction_pct": round(cost_reduction_pct, 1),
    }


def load_shootout_economics(jsonl_path, gpu_key="A100_40GB", batch=16, zipf_s=1.2, tpot_slo_ms=30.0):
    """Build $/1M-token comparison directly from a measured shootout JSONL file."""
    rows = {}
    with open(jsonl_path) as f:
        for line in f:
            if not line.startswith("{"):
                continue
            r = json.loads(line)
            if r["batch"] == batch and abs(r["zipf_s"] - zipf_s) < 1e-6:
                rows[r["variant"]] = r
    out = {}
    for variant, r in rows.items():
        # Scale 24 measured layers to full 48-layer Qwen3-30B-A3B model (2.0x)
        full_48l_ms = r["median_ms"] * (48.0 / float(r["layers"]))
        out[variant] = compute_serving_economics(
            workload_name="Qwen3-30B-A3B (48L, b={}, zipf={}) [{}]".format(batch, zipf_s, variant),
            gpu_key=gpu_key,
            num_gpus=1,
            batch_size=batch,
            step_ms=full_48l_ms,
            tpot_slo_ms=tpot_slo_ms,
        )
    return out
