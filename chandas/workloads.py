"""Workload graph constructors for Chandas IR validation and research case studies."""
from chandas.ir import DepEdge, ResourceVector, SkewProfile, ChandasGraph, WorkNode


def make_boundary_chain(K, L, hw, skew_pct=0, skew_mult=1):
    """Construct the exact L-layer KxK fp32 MatVec chain from bench/boundary/bmb.cu."""
    bytes_per_layer = K * K * 4
    flops_per_layer = 2 * K * K
    if skew_pct > 0 and skew_mult > 1:
        hot = max(1, (hw.num_sms * skew_pct + 50) // 100)
        wtot = hot * skew_mult + (hw.num_sms - hot)
        max_over_mean = float(skew_mult * hw.num_sms) / float(wtot)
        skew = SkewProfile(
            kind="dynamic_skew",
            max_over_mean=max_over_mean,
            dynamic_shape=False,
            decomposable_tiles=4 * hw.num_sms,
        )
    else:
        skew = SkewProfile(
            kind="static_uniform",
            max_over_mean=1.0,
            dynamic_shape=False,
            decomposable_tiles=4 * hw.num_sms,
        )

    g = ChandasGraph("boundary_K{}_L{}_skew{}x{}".format(K, L, skew_pct, skew_mult))
    for l in range(L):
        res = ResourceVector(
            hbm_bytes=bytes_per_layer,
            flops=flops_per_layer,
            l2_working_set_bytes=min(bytes_per_layer, hw.l2_bytes),
            smem_bytes=K * 4,
            comm_bytes=0,
            min_parallelism=hw.num_sms,
            max_parallelism=4 * hw.num_sms,
        )
        g.add_node(
            WorkNode(
                node_id="layer_{}".format(l),
                op_type="gemv",
                resources=res,
                skew=skew,
                phase="decode",
                independent_input_bytes=bytes_per_layer,
            )
        )
        if l > 0:
            g.add_edge(DepEdge("layer_{}".format(l - 1), "layer_{}".format(l), kind="data_full"))
    return g


def make_qwen3_decode_graph(tp=1, ctx_len=512, batch=1, hw=None):
    """Model a Qwen3-8B decode step (36 layers, GQA 32/8, hidden=4096, inter=12288, bf16)."""
    num_sms = hw.num_sms if hw is not None else 108
    n_layers = 36
    H = 4096
    I = 12288
    kv_heads = 8
    head_dim = 128
    vocab = 151936

    g = ChandasGraph("qwen3_8b_decode_tp{}_b{}_ctx{}".format(tp, batch, ctx_len))
    prev = None
    for l in range(n_layers):
        # 1. QKV projection (weight bytes sharded by tp)
        qkv_bytes = (H * (H + 2 * kv_heads * head_dim) * 2) // tp
        qkv = g.add_node(
            WorkNode(
                "L{}_qkv".format(l),
                "gemv",
                ResourceVector(qkv_bytes, 2 * batch * (qkv_bytes // 2), min(qkv_bytes, 4 << 20), 16384, 0, num_sms, 4 * num_sms),
                SkewProfile("static_uniform", 1.0, False, 4 * num_sms),
                phase="decode",
                independent_input_bytes=qkv_bytes,
            )
        )
        if prev:
            g.add_edge(DepEdge(prev, qkv.node_id, kind="data_full"))

        # 2. Paged KV decode attention (ragged if batch > 1)
        kv_bytes = (batch * ctx_len * 2 * kv_heads * head_dim * 2) // tp
        attn_skew = SkewProfile(
            "ragged" if batch > 1 else "static_uniform",
            1.6 if batch > 1 else 1.0,
            dynamic_shape=True,
            decomposable_tiles=max(kv_heads // tp, 4 * num_sms),
        )
        attn = g.add_node(
            WorkNode(
                "L{}_attn".format(l),
                "attention_decode",
                ResourceVector(kv_bytes, 2 * kv_bytes, min(kv_bytes, 4 << 20), 32768, 0, max(1, kv_heads // tp), 4 * num_sms),
                attn_skew,
                phase="decode",
                independent_input_bytes=kv_bytes,
            )
        )
        g.add_edge(DepEdge(qkv.node_id, attn.node_id, kind="data_full"))

        # 3. Output projection (+ TP allreduce if tp > 1)
        o_bytes = (H * H * 2) // tp
        oproj = g.add_node(
            WorkNode(
                "L{}_oproj".format(l),
                "gemv",
                ResourceVector(o_bytes, 2 * batch * (o_bytes // 2), min(o_bytes, 4 << 20), 16384, 0, num_sms, 4 * num_sms),
                SkewProfile("static_uniform", 1.0, False, 4 * num_sms),
                phase="decode",
                independent_input_bytes=o_bytes,
            )
        )
        g.add_edge(DepEdge(attn.node_id, oproj.node_id, kind="data_full"))
        cur = oproj.node_id

        if tp > 1:
            ar = g.add_node(
                WorkNode(
                    "L{}_ar_attn".format(l),
                    "allreduce",
                    ResourceVector(batch * H * 4, batch * H, batch * H * 2, 0, batch * H * 2 * 2, 16, num_sms),
                    SkewProfile("static_uniform", 1.0, False, 1),
                    phase="collective",
                    independent_input_bytes=0,
                )
            )
            g.add_edge(DepEdge(cur, ar.node_id, kind="collective_sync"))
            cur = ar.node_id

        # 4. Gate + Up MLP projection
        gu_bytes = (2 * H * I * 2) // tp
        gu = g.add_node(
            WorkNode(
                "L{}_gate_up".format(l),
                "gemv",
                ResourceVector(gu_bytes, 2 * batch * (gu_bytes // 2), min(gu_bytes, 8 << 20), 16384, 0, num_sms, 4 * num_sms),
                SkewProfile("static_uniform", 1.0, False, 4 * num_sms),
                phase="decode",
                independent_input_bytes=gu_bytes,
            )
        )
        g.add_edge(DepEdge(cur, gu.node_id, kind="collective_sync" if tp > 1 else "data_full"))

        # 5. Down MLP projection
        down_bytes = (I * H * 2) // tp
        down = g.add_node(
            WorkNode(
                "L{}_down".format(l),
                "gemv",
                ResourceVector(down_bytes, 2 * batch * (down_bytes // 2), min(down_bytes, 8 << 20), 16384, 0, num_sms, 4 * num_sms),
                SkewProfile("static_uniform", 1.0, False, 4 * num_sms),
                phase="decode",
                independent_input_bytes=down_bytes,
            )
        )
        g.add_edge(DepEdge(gu.node_id, down.node_id, kind="data_full"))
        cur = down.node_id

        if tp > 1:
            ar2 = g.add_node(
                WorkNode(
                    "L{}_ar_mlp".format(l),
                    "allreduce",
                    ResourceVector(batch * H * 4, batch * H, batch * H * 2, 0, batch * H * 2 * 2, 16, num_sms),
                    SkewProfile("static_uniform", 1.0, False, 1),
                    phase="collective",
                    independent_input_bytes=0,
                )
            )
            g.add_edge(DepEdge(cur, ar2.node_id, kind="collective_sync"))
            cur = ar2.node_id
        prev = cur

    # LM head (untied in Qwen3-8B)
    head_bytes = (H * vocab * 2) // tp
    head = g.add_node(
        WorkNode(
            "lm_head",
            "gemv",
            ResourceVector(head_bytes, 2 * batch * (head_bytes // 2), min(head_bytes, 8 << 20), 16384, 0, num_sms, 4 * num_sms),
            SkewProfile("static_uniform", 1.0, False, 4 * num_sms),
            phase="decode",
            independent_input_bytes=head_bytes,
        )
    )
    g.add_edge(DepEdge(prev, head.node_id, kind="data_full"))
    return g


def make_moe_decode_graph(num_layers=32, active_experts=8, skew_mult=3.5, batch=8, hw=None):
    """Model a sparse MoE decode step (e.g. Qwen3-30B-A3B style) with dynamic expert routing skew."""
    num_sms = hw.num_sms if hw is not None else 132
    H = 2048
    I_exp = 768
    g = ChandasGraph("moe_decode_L{}_E{}_skew{:.1f}".format(num_layers, active_experts, skew_mult))
    prev = None
    for l in range(num_layers):
        attn_bytes = (H * H * 4 * 2)
        attn = g.add_node(
            WorkNode(
                "L{}_attn_proj".format(l),
                "gemv",
                ResourceVector(attn_bytes, 2 * batch * (attn_bytes // 2), min(attn_bytes, 4 << 20), 16384, 0, num_sms, 4 * num_sms),
                SkewProfile("static_uniform", 1.0, False, 4 * num_sms),
                phase="decode",
                independent_input_bytes=attn_bytes,
            )
        )
        if prev:
            g.add_edge(DepEdge(prev, attn.node_id, kind="data_full"))

        # Routed MoE MLP: data-dependent token-to-expert counts produce heavy straggler skew
        moe_bytes = active_experts * 3 * H * I_exp * 2
        moe_flops = 2 * batch * active_experts * 3 * H * I_exp
        moe = g.add_node(
            WorkNode(
                "L{}_moe_ffn".format(l),
                "moe_routed_gemm",
                ResourceVector(moe_bytes, moe_flops, min(moe_bytes, 16 << 20), 32768, 0, num_sms, 4 * num_sms),
                SkewProfile("dynamic_skew", skew_mult, dynamic_shape=True, decomposable_tiles=4 * num_sms),
                phase="decode",
                independent_input_bytes=moe_bytes,
            )
        )
        g.add_edge(DepEdge(attn.node_id, moe.node_id, kind="data_full"))
        prev = moe.node_id
    return g


def make_prefill_chunk_graph(tokens=512, hw=None):
    """Model one compute-bound Qwen3-8B prefill chunk of `tokens` tokens."""
    num_sms = hw.num_sms if hw is not None else 108
    n_layers = 36
    H = 4096
    I = 12288
    # Per-layer weight bytes (~400 MB) + high FLOPs (~2 * tokens * params)
    g = ChandasGraph("qwen3_8b_prefill_T{}".format(tokens))
    prev = None
    for l in range(n_layers):
        w_bytes = (4 * H * H + 3 * H * I) * 2
        flops = 2 * tokens * (4 * H * H + 3 * H * I) + 4 * tokens * tokens * H
        node = g.add_node(
            WorkNode(
                "P_L{}".format(l),
                "prefill_chunk",
                ResourceVector(w_bytes, flops, 16 << 20, 65536, 0, num_sms, 8 * num_sms),
                SkewProfile("static_uniform", 1.0, False, 4 * num_sms),
                phase="prefill",
                independent_input_bytes=w_bytes,
                slo_weight=0.5,
            )
        )
        if prev:
            g.add_edge(DepEdge(prev, node.node_id, kind="data_full"))
        prev = node.node_id
    return g
