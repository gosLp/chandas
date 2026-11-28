"""Hardware specifications calibrated to Chandas microbenchmark measurements."""


class HardwareSpec(object):
    """Mechanistic hardware model for GPU boundary, memory, and compute costs."""

    def __init__(
        self,
        name,
        arch,
        num_sms,
        hbm_bw_gbps,
        effective_bw_gbps,
        peak_bf16_tflops,
        l2_bytes,
        smem_per_sm_bytes,
        supports_pdl,
        nvlink_bw_gbps,
        nvlink_latency_us,
        gap_launch_us,
        gap_graph_us,
        gap_pdl_us,
        gap_mega_us,
        launch_body_penalty_us,
        launch_bw_ratio,
        mega_body_bw_ratio,
        natural_spread_frac,
        steal_atomic_ns,
        steal_bw_ratio,
        tail_sm_bw_eff,
        l2_safe_prefetch_frac,
    ):
        self.name = name
        self.arch = arch
        self.num_sms = num_sms
        self.hbm_bw_gbps = hbm_bw_gbps
        self.effective_bw_gbps = effective_bw_gbps
        self.peak_bf16_tflops = peak_bf16_tflops
        self.l2_bytes = l2_bytes
        self.smem_per_sm_bytes = smem_per_sm_bytes
        self.supports_pdl = supports_pdl
        self.nvlink_bw_gbps = nvlink_bw_gbps
        self.nvlink_latency_us = nvlink_latency_us
        self.gap_launch_us = gap_launch_us
        self.gap_graph_us = gap_graph_us
        self.gap_pdl_us = gap_pdl_us
        self.gap_mega_us = gap_mega_us
        # Non-resident kernel launch CTA ramp/drain fixed penalty per layer (us).
        self.launch_body_penalty_us = launch_body_penalty_us
        # Ratio of non-resident launched kernel BW to nodep BW.
        self.launch_bw_ratio = launch_bw_ratio
        # Ratio of persistent-kernel BW to nodep BW.
        self.mega_body_bw_ratio = mega_body_bw_ratio
        # Empirical straggler spread overhead (E[max] - E[mean]) / E[mean] on uniform layers.
        self.natural_spread_frac = natural_spread_frac
        # Serialized L2 atomic contention per global work-queue claim (nanoseconds).
        self.steal_atomic_ns = steal_atomic_ns
        # Ratio of fine-grained work-stealing kernel BW to nodep BW.
        self.steal_bw_ratio = steal_bw_ratio
        # Fraction of chip HBM BW achievable when only 10% of SMs remain active in straggler tail.
        self.tail_sm_bw_eff = tail_sm_bw_eff
        # Fraction of L2 safely usable for cross-edge weight prefetch before eviction thrashing.
        self.l2_safe_prefetch_frac = l2_safe_prefetch_frac

    def l2_prefetch_budget_bytes(self):
        return int(self.l2_bytes * self.l2_safe_prefetch_frac)

    def l2_prefetch_budget_per_sm(self):
        return int(self.l2_prefetch_budget_bytes() // self.num_sms)

    def __repr__(self):
        return "HardwareSpec(name={!r}, arch={!r}, sms={}, bw={}GB/s, l2={}MB, pdl={})".format(
            self.name,
            self.arch,
            self.num_sms,
            self.hbm_bw_gbps,
            int(self.l2_bytes // (1024 * 1024)),
            self.supports_pdl,
        )


# Calibrated against results/boundary-A100-uniform-v2 and boundary-A100-skew10x4-v2
# A100-SXM4-40GB: 108 SMs, 1555 GB/s peak (1463 GB/s nodep achieved), 40 MB L2, sm_80.
A100_40GB = HardwareSpec(
    name="NVIDIA A100-SXM4-40GB",
    arch="sm_80",
    num_sms=108,
    hbm_bw_gbps=1555.0,
    effective_bw_gbps=1463.0,
    peak_bf16_tflops=312.0,
    l2_bytes=40 * 1024 * 1024,
    smem_per_sm_bytes=164 * 1024,
    supports_pdl=False,
    nvlink_bw_gbps=300.0,
    nvlink_latency_us=8.5,
    gap_launch_us=3.0,
    gap_graph_us=1.7,
    gap_pdl_us=0.0,
    gap_mega_us=0.35,
    launch_body_penalty_us=3.3,
    launch_bw_ratio=0.967,
    mega_body_bw_ratio=0.970,
    natural_spread_frac=0.025,
    steal_atomic_ns=15.0,
    steal_bw_ratio=0.925,
    tail_sm_bw_eff=0.36,
    l2_safe_prefetch_frac=0.32,
)


# Calibrated against results/boundary-GH200-uniform-v2 and boundary-GH200-skew10x4-v2
# GH200-480GB (H100 96GB HBM3): 132 SMs, 4000 GB/s nominal (3676 GB/s nodep achieved), 50 MB L2, sm_90.
GH200_96GB = HardwareSpec(
    name="NVIDIA GH200 480GB",
    arch="sm_90",
    num_sms=132,
    hbm_bw_gbps=4000.0,
    effective_bw_gbps=3676.0,
    peak_bf16_tflops=989.0,
    l2_bytes=50 * 1024 * 1024,
    smem_per_sm_bytes=228 * 1024,
    supports_pdl=True,
    nvlink_bw_gbps=450.0,
    nvlink_latency_us=6.0,
    gap_launch_us=2.6,
    gap_graph_us=1.4,
    gap_pdl_us=0.4,
    gap_mega_us=0.3,
    launch_body_penalty_us=0.9,
    launch_bw_ratio=0.900,
    mega_body_bw_ratio=0.955,
    natural_spread_frac=0.032,
    steal_atomic_ns=17.5,
    steal_bw_ratio=0.985,
    tail_sm_bw_eff=0.22,
    l2_safe_prefetch_frac=0.42,
)


# NVIDIA H200-141GB SXM5 (Hopper sm_90, 132 SMs, 4800 GB/s HBM3e, 50 MB L2, 900 GB/s NVLink 4).
# Initial transfer parameters from GH200 sm_90; recalibrate via bench/boundary/run.sh on H200.
H200_141GB = HardwareSpec(
    name="NVIDIA H200 141GB",
    arch="sm_90",
    num_sms=132,
    hbm_bw_gbps=4800.0,
    effective_bw_gbps=4350.0,
    peak_bf16_tflops=989.0,
    l2_bytes=50 * 1024 * 1024,
    smem_per_sm_bytes=228 * 1024,
    supports_pdl=True,
    nvlink_bw_gbps=450.0,
    nvlink_latency_us=5.5,
    gap_launch_us=2.5,
    gap_graph_us=1.35,
    gap_pdl_us=0.4,
    gap_mega_us=0.3,
    launch_body_penalty_us=0.9,
    launch_bw_ratio=0.900,
    mega_body_bw_ratio=0.955,
    natural_spread_frac=0.032,
    steal_atomic_ns=17.5,
    steal_bw_ratio=0.985,
    tail_sm_bw_eff=0.22,
    l2_safe_prefetch_frac=0.42,
)


# NVIDIA B200-180GB SXM (Blackwell sm_100, 148 SMs, 8000 GB/s HBM3e, 128 MB L2, 1800 GB/s NVLink 5).
# Initial pre-calibration parameters; recalibrate via bench/boundary/run.sh on B200.
B200_180GB = HardwareSpec(
    name="NVIDIA B200 180GB",
    arch="sm_100",
    num_sms=148,
    hbm_bw_gbps=8000.0,
    effective_bw_gbps=7200.0,
    peak_bf16_tflops=2250.0,
    l2_bytes=128 * 1024 * 1024,
    smem_per_sm_bytes=228 * 1024,
    supports_pdl=True,
    nvlink_bw_gbps=900.0,
    nvlink_latency_us=4.5,
    gap_launch_us=2.2,
    gap_graph_us=1.2,
    gap_pdl_us=0.35,
    gap_mega_us=0.25,
    launch_body_penalty_us=0.8,
    launch_bw_ratio=0.900,
    mega_body_bw_ratio=0.955,
    natural_spread_frac=0.035,
    steal_atomic_ns=18.0,
    steal_bw_ratio=0.985,
    tail_sm_bw_eff=0.20,
    l2_safe_prefetch_frac=0.42,
)
