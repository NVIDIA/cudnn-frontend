# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Dedicated coverage for rarely-used SDPA features that are no longer exercised
by the randomized configurations in test_mhas_v2.py: ALiBi masking, the
score_max/score_sum_exp softmax outputs, and dropout. A few deterministic
configs verify that basic graph lowering and numerics keep working.
"""

import cudnn
import pytest
import torch

from sdpa.fp16 import exec_sdpa
from sdpa.random_config import ExecConfig


def make_config(
    *,
    data_type=torch.bfloat16,
    is_infer=True,
    is_alibi=False,
    is_dropout=False,
    dropout_prob=0.0,
    with_score_max=False,
    with_score_sum_exp=False,
    right_bound=None,
    implementation=cudnn.attention_implementation.AUTO,
    s_q=512,
    s_kv=512,
    with_sink_token=False,
    is_bias=False,
):
    cfg = ExecConfig(
        data_type=data_type,
        rng_data_seed=1234,
        rng_geom_seed=5678,
        is_alibi=is_alibi,
        is_infer=is_infer,
        is_paged=False,
        is_bias=is_bias,
        is_block_mask=False,
        is_padding=False,
        is_cu_seq_len=False,
        is_ragged=False,
        is_dropout=is_dropout,
        is_determin=False,
        with_score_max=with_score_max,
        with_score_sum_exp=with_score_sum_exp,
        batches=2,
        d_qk=64,
        d_v=64,
        s_q=s_q,
        s_kv=s_kv,
        h_q=4,
        h_k=4,
        h_v=4,
        diag_align=cudnn.diagonal_alignment.TOP_LEFT,
        left_bound=None,
        right_bound=right_bound,
        dropout_prob=dropout_prob,
        implementation=implementation,
        with_sink_token=with_sink_token,
    )
    cfg.fill_derived_fields()
    return cfg


@pytest.mark.L0
@pytest.mark.parametrize("is_infer", [True, False], ids=["fwd", "bwd"])
def test_sdpa_alibi(is_infer, request, cudnn_handle):
    # ALiBi requires a causal mask (right_bound=0, top-left alignment).
    cfg = make_config(is_infer=is_infer, is_alibi=True, right_bound=0)
    exec_sdpa(cfg, request, cudnn_handle)


@pytest.mark.L0
@pytest.mark.parametrize("is_infer", [True, False], ids=["fwd", "bwd"])
def test_sdpa_score_max_sum_exp(is_infer, request, cudnn_handle):
    cfg = make_config(is_infer=is_infer, with_score_max=True, with_score_sum_exp=True)
    exec_sdpa(cfg, request, cudnn_handle)


@pytest.mark.L0
@pytest.mark.parametrize("is_infer", [True, False], ids=["fwd", "bwd"])
def test_sdpa_dropout(is_infer, request, cudnn_handle):
    cfg = make_config(
        data_type=torch.float16,
        is_infer=is_infer,
        is_dropout=True,
        dropout_prob=0.1,
        right_bound=0,
    )
    exec_sdpa(cfg, request, cudnn_handle)


@pytest.mark.L0
@pytest.mark.parametrize("data_type", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("right_bound", [None, 0], ids=["no_mask", "causal"])
@pytest.mark.parametrize("s_q_s_kv", [(512, 512), (300, 1000)], ids=["s512", "s300x1000"])
def test_sdpa_dropout_bwd_unified(data_type, right_bound, s_q_s_kv, request, cudnn_handle):
    """Backward dropout on the unified SDPA backward node: the kernel regenerates the forward's Philox mask
    (the test compares the gradients against a reference built from the forward's RNG dump)."""
    cfg = make_config(
        data_type=data_type,
        is_infer=False,
        is_dropout=True,
        dropout_prob=0.1,
        right_bound=right_bound,
        s_q=s_q_s_kv[0],
        s_kv=s_q_s_kv[1],
    )
    # The unified forward does not generate Stats with dropout, so the forward runs on AUTO (composite) and only
    # the backward is pinned to the unified node.
    cfg.bwd_implementation = cudnn.attention_implementation.UNIFIED
    exec_sdpa(cfg, request, cudnn_handle)


@pytest.mark.L0
@pytest.mark.parametrize("data_type", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("right_bound", [None, 0], ids=["no_mask", "causal"])
@pytest.mark.parametrize("s_q_s_kv", [(512, 512), (300, 200)], ids=["s512", "s300x200"])
def test_sdpa_dbias_bwd_unified(data_type, right_bound, s_q_s_kv, request, cudnn_handle):
    """Bias gradient on the unified SDPA backward node, compared against the reference dBias."""
    cfg = make_config(
        data_type=data_type,
        is_infer=False,
        is_bias=True,
        right_bound=right_bound,
        s_q=s_q_s_kv[0],
        s_kv=s_q_s_kv[1],
    )
    cfg.bwd_implementation = cudnn.attention_implementation.UNIFIED
    exec_sdpa(cfg, request, cudnn_handle)


@pytest.mark.L0
@pytest.mark.parametrize("bwd_implementation", [None, cudnn.attention_implementation.UNIFIED], ids=["auto", "unified_bwd"])
@pytest.mark.parametrize("s_q_s_kv", [(300, 1000), (92, 92)], ids=["s300x1000", "s92"])
def test_sdpa_dropout_with_sink_token(bwd_implementation, s_q_s_kv, request, cudnn_handle):
    """Dropout together with a learnable sink token (fwd + bwd). Previously untested: the sink gradient was scaled
    by the keep probability, and the SM100 forward weighted the sink by the keep probability in the row sum."""
    cfg = make_config(
        data_type=torch.bfloat16,
        is_infer=False,
        is_dropout=True,
        dropout_prob=0.1,
        right_bound=0,
        with_sink_token=True,
        s_q=s_q_s_kv[0],
        s_kv=s_q_s_kv[1],
    )
    if bwd_implementation is not None:
        cfg.bwd_implementation = bwd_implementation
    exec_sdpa(cfg, request, cudnn_handle)


@pytest.mark.L0
def test_sdpa_dbias_auto_falls_back_to_composite(cudnn_handle):
    """AUTO serves a dBias whose shape differs from the bias, which the unified backward declines."""
    b, h, s, d = 2, 4, 256, 64
    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT, handle=cudnn_handle
    )

    def tensor(dim, data_type=cudnn.data_type.HALF):
        stride = [1] * len(dim)
        for i in range(len(dim) - 2, -1, -1):
            stride[i] = stride[i + 1] * dim[i + 1]
        return graph.tensor(dim=dim, stride=stride, data_type=data_type)

    q, k, v, o, dO = (tensor((b, h, s, d)) for _ in range(5))
    grads = graph.sdpa_backward(
        q=q,
        k=k,
        v=v,
        o=o,
        dO=dO,
        stats=tensor((b, h, s, 1), cudnn.data_type.FLOAT),
        attn_scale=d**-0.5,
        bias=tensor((b, 1, s, s)),
        dBias=tensor((1, h, s, s)),
    )
    for grad in grads:
        grad.set_output(True)
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    graph.check_support()


@pytest.mark.L0
@pytest.mark.skipif(cudnn.backend_version() < 93000, reason="AUTO picks the unified backward from cuDNN 9.30")
@pytest.mark.parametrize("dq_type", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16], ids=["dQ_fp16", "dQ_bf16"])
def test_sdpa_bwd_auto_follows_the_output_configuration(dq_type, cudnn_handle):
    """AUTO takes the gradients' data types into account although the caller sets them after sdpa_backward() returns:
    the unified backward needs one 16-bit type, and the composite deterministic plan on SM10x also writes the other."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("only the deterministic plan on SM10x converts dQ to the other 16-bit type")
    b, h, s, d = 2, 4, 256, 64
    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT, handle=cudnn_handle
    )
    stride = (h * s * d, s * d, d, 1)
    q, k, v, o, dO = (graph.tensor(dim=(b, h, s, d), stride=stride, data_type=cudnn.data_type.HALF) for _ in range(5))
    stats = graph.tensor(dim=(b, h, s, 1), stride=(h * s, s, 1, 1), data_type=cudnn.data_type.FLOAT)
    grads = graph.sdpa_backward(q=q, k=k, v=v, o=o, dO=dO, stats=stats, attn_scale=d**-0.5, use_deterministic_algorithm=True)
    for grad, data_type in zip(grads, (dq_type, cudnn.data_type.HALF, cudnn.data_type.HALF)):
        grad.set_output(True).set_data_type(data_type)
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    graph.check_support()
    engines = {int(graph.get_engine_and_knobs_at_index(i)[0]) for i in range(graph.get_execution_plan_count())}
    unified_engines = {12, 13, 14, 19}
    assert bool(engines & unified_engines) == (dq_type == cudnn.data_type.HALF)


@pytest.mark.L0
def test_sdpa_backward_positional_arguments():
    """New sdpa_backward() parameters go to the end, so that calls with positional arguments keep their meaning."""
    signature = cudnn._pybind_module.backend_graph.sdpa_backward.__doc__.split(") ->")[0]
    names = ["seq_len_kv", "max_total_seq_len_q", "max_total_seq_len_kv", "use_causal_mask", "dSink_token", "implementation", "cu_seq_len_q", "cu_seq_len_kv"]
    positions = [signature.index(f" {name}:") for name in names]
    assert positions == sorted(positions)
