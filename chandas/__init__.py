"""Chandas: Value, Cost, and Resource-aware Execution IR for dynamic GPU workloads."""
from chandas.hardware import A100_40GB, B200_180GB, GH200_96GB, H200_141GB, HardwareSpec
from chandas.ir import (
    CoSchedulePlan,
    DepEdge,
    EdgeLowering,
    ResourceVector,
    SkewProfile,
    ChandasGraph,
    WorkNode,
)
from chandas.cost import (
    estimate_coschedule,
    estimate_edge_cost_us,
    estimate_graph_latency_ms,
    estimate_node_body_us,
)
from chandas.optimizer import (
    emit_execution_plan,
    optimize_coschedule,
    optimize_graph,
)
from chandas.codegen import emit_moe_cuda, extract_op_plans
from chandas.codegen_cute import emit_cute_moe_cuda
from chandas.economics import (
    GPU_HOURLY_USD,
    compare_fleet_roi,
    compute_serving_economics,
    load_shootout_economics,
)
from chandas.workloads import (
    make_boundary_chain,
    make_moe_decode_graph,
    make_prefill_chunk_graph,
    make_qwen3_decode_graph,
)

__all__ = [
    "A100_40GB",
    "GH200_96GB",
    "H200_141GB",
    "B200_180GB",
    "HardwareSpec",
    "ResourceVector",
    "SkewProfile",
    "WorkNode",
    "EdgeLowering",
    "DepEdge",
    "ChandasGraph",
    "CoSchedulePlan",
    "estimate_node_body_us",
    "estimate_edge_cost_us",
    "estimate_graph_latency_ms",
    "estimate_coschedule",
    "optimize_graph",
    "optimize_coschedule",
    "emit_execution_plan",
    "emit_moe_cuda",
    "extract_op_plans",
    "make_boundary_chain",
    "make_qwen3_decode_graph",
    "make_moe_decode_graph",
    "make_prefill_chunk_graph",
]
