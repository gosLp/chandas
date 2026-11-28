"""Chandas Intermediate Representation (IR).

Unlike pure dataflow/dependence IRs, every node in Chandas carries an explicit
ResourceVector and SkewProfile (dynamism/irregularity), and every dependency
edge is a first-class schedulable object carrying hoistable independent inputs
and a concrete EdgeLowering (sync mechanism, prefetch budget, tile granularity).
"""
import json


class ResourceVector(object):
    """Quantitative hardware resource demand of one WorkNode."""

    def __init__(
        self,
        hbm_bytes=0,
        flops=0,
        l2_working_set_bytes=0,
        smem_bytes=0,
        comm_bytes=0,
        min_parallelism=1,
        max_parallelism=1024,
    ):
        self.hbm_bytes = int(hbm_bytes)
        self.flops = int(flops)
        self.l2_working_set_bytes = int(l2_working_set_bytes)
        self.smem_bytes = int(smem_bytes)
        self.comm_bytes = int(comm_bytes)
        self.min_parallelism = int(min_parallelism)
        self.max_parallelism = int(max_parallelism)

    def arithmetic_intensity(self):
        if self.hbm_bytes <= 0:
            return float("inf") if self.flops > 0 else 0.0
        return float(self.flops) / float(self.hbm_bytes)

    def to_dict(self):
        return {
            "hbm_bytes": self.hbm_bytes,
            "flops": self.flops,
            "l2_working_set_bytes": self.l2_working_set_bytes,
            "smem_bytes": self.smem_bytes,
            "comm_bytes": self.comm_bytes,
            "min_parallelism": self.min_parallelism,
            "max_parallelism": self.max_parallelism,
        }


class SkewProfile(object):
    """Describes dynamic runtime irregularity and work imbalance across blocks."""

    def __init__(
        self,
        kind="static_uniform",
        max_over_mean=1.0,
        dynamic_shape=False,
        decomposable_tiles=1,
    ):
        self.kind = kind
        self.max_over_mean = max(1.0, float(max_over_mean))
        self.dynamic_shape = bool(dynamic_shape)
        self.decomposable_tiles = max(1, int(decomposable_tiles))

    def is_irregular(self):
        return self.max_over_mean > 1.15 or self.kind != "static_uniform"

    def to_dict(self):
        return {
            "kind": self.kind,
            "max_over_mean": round(self.max_over_mean, 3),
            "dynamic_shape": self.dynamic_shape,
            "decomposable_tiles": self.decomposable_tiles,
        }


class WorkNode(object):
    """A schedulable unit of GPU work carrying cost, resource, and skew metadata."""

    def __init__(
        self,
        node_id,
        op_type,
        resources,
        skew=None,
        phase="decode",
        independent_input_bytes=0,
        slo_weight=1.0,
    ):
        self.node_id = node_id
        self.op_type = op_type
        self.resources = resources
        self.skew = skew if skew is not None else SkewProfile()
        self.phase = phase
        # Bytes of inputs (e.g. weights, routing tables) that do NOT depend on
        # upstream outputs and are therefore legally hoistable across incoming edges.
        self.independent_input_bytes = int(independent_input_bytes)
        self.slo_weight = float(slo_weight)

    def to_dict(self):
        return {
            "node_id": self.node_id,
            "op_type": self.op_type,
            "phase": self.phase,
            "independent_input_bytes": self.independent_input_bytes,
            "slo_weight": self.slo_weight,
            "resources": self.resources.to_dict(),
            "skew": self.skew.to_dict(),
        }


VALID_MECHANISMS = (
    "launch",
    "graph",
    "pdl",
    "graph_pdl",
    "graph_pdl_pf",
    "graph_pdl_late_pf",
    "mega",
    "mega_pf_static",
    "mega_pf_adapt",
    "mega_steal",
    "mega_steal_pf",
    "mega_hsteal",
    "mega_hsteal_pf",
    "comm_overlap",
    "nodep",
)


class EdgeLowering(object):
    """Concrete lowering strategy attached to a first-class DepEdge."""

    def __init__(
        self,
        mechanism="graph",
        prefetch_bytes_per_sm=0,
        tiles_per_sm=1,
        pdl_trigger_frac=0.0,
        rationale="",
    ):
        if mechanism not in VALID_MECHANISMS:
            raise ValueError("Unknown edge mechanism: {}".format(mechanism))
        self.mechanism = mechanism
        self.prefetch_bytes_per_sm = int(prefetch_bytes_per_sm)
        self.tiles_per_sm = max(1, int(tiles_per_sm))
        self.pdl_trigger_frac = float(pdl_trigger_frac)
        self.rationale = rationale

    def to_dict(self):
        return {
            "mechanism": self.mechanism,
            "prefetch_bytes_per_sm": self.prefetch_bytes_per_sm,
            "tiles_per_sm": self.tiles_per_sm,
            "pdl_trigger_frac": self.pdl_trigger_frac,
            "rationale": self.rationale,
        }


class DepEdge(object):
    """First-class dependency edge carrying sync semantics and hoistable prologue."""

    def __init__(
        self,
        src,
        dst,
        kind="data_full",
        hoistable_bytes=None,
        lowering=None,
    ):
        self.src = src
        self.dst = dst
        self.kind = kind  # data_full | data_tile_local | collective_sync | control
        self.hoistable_bytes = hoistable_bytes
        self.lowering = lowering if lowering is not None else EdgeLowering()

    def to_dict(self):
        return {
            "src": self.src,
            "dst": self.dst,
            "kind": self.kind,
            "hoistable_bytes": self.hoistable_bytes,
            "lowering": self.lowering.to_dict(),
        }


class ChandasGraph(object):
    """Directed acyclic graph of WorkNodes connected by first-class DepEdges."""

    def __init__(self, name, nodes=None, edges=None):
        self.name = name
        self.nodes = {}
        self.node_order = []
        self.edges = []
        if nodes:
            for n in nodes:
                self.add_node(n)
        if edges:
            for e in edges:
                self.add_edge(e)

    def add_node(self, node):
        if node.node_id in self.nodes:
            raise ValueError("Duplicate node_id: {}".format(node.node_id))
        self.nodes[node.node_id] = node
        self.node_order.append(node.node_id)
        return node

    def add_edge(self, edge):
        if edge.src not in self.nodes or edge.dst not in self.nodes:
            raise ValueError("Edge references unknown node: {} -> {}".format(edge.src, edge.dst))
        if edge.hoistable_bytes is None:
            edge.hoistable_bytes = self.nodes[edge.dst].independent_input_bytes
        self.edges.append(edge)
        return edge

    def incoming_edges(self, node_id):
        return [e for e in self.edges if e.dst == node_id]

    def outgoing_edges(self, node_id):
        return [e for e in self.edges if e.src == node_id]

    def topological_order(self):
        indeg = {nid: 0 for nid in self.node_order}
        adj = {nid: [] for nid in self.node_order}
        for e in self.edges:
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1
        queue = [nid for nid in self.node_order if indeg[nid] == 0]
        order = []
        while queue:
            cur = queue.pop(0)
            order.append(cur)
            for nxt in adj[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    queue.append(nxt)
        if len(order) != len(self.node_order):
            raise ValueError("ChandasGraph '{}' contains a cycle".format(self.name))
        return order

    def total_hbm_bytes(self):
        return sum(self.nodes[nid].resources.hbm_bytes for nid in self.node_order)

    def total_flops(self):
        return sum(self.nodes[nid].resources.flops for nid in self.node_order)

    def total_comm_bytes(self):
        return sum(self.nodes[nid].resources.comm_bytes for nid in self.node_order)

    def to_json(self, indent=2):
        return json.dumps(
            {
                "name": self.name,
                "nodes": [self.nodes[nid].to_dict() for nid in self.node_order],
                "edges": [e.to_dict() for e in self.edges],
            },
            indent=indent,
        )


class CoSchedulePlan(object):
    """Resource-partitioned co-execution plan for two concurrent workloads."""

    def __init__(
        self,
        mode,
        decode_sm_frac,
        prefill_sm_frac,
        decode_bw_frac,
        prefill_bw_frac,
        l2_isolation=False,
    ):
        self.mode = mode  # timeslice | mps_uncontrolled | chandas_partitioned
        self.decode_sm_frac = float(decode_sm_frac)
        self.prefill_sm_frac = float(prefill_sm_frac)
        self.decode_bw_frac = float(decode_bw_frac)
        self.prefill_bw_frac = float(prefill_bw_frac)
        self.l2_isolation = bool(l2_isolation)

    def to_dict(self):
        return {
            "mode": self.mode,
            "decode_sm_frac": round(self.decode_sm_frac, 3),
            "prefill_sm_frac": round(self.prefill_sm_frac, 3),
            "decode_bw_frac": round(self.decode_bw_frac, 3),
            "prefill_bw_frac": round(self.prefill_bw_frac, 3),
            "l2_isolation": self.l2_isolation,
        }
