# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The batch-invariant attention engine's execute and admission contract (SM100 / SM103 / SM107).

Execute reads nothing back from the device and allocates nothing, so it runs under ``set_sync_debug_mode("error")`` and
inside a CUDA graph capture, where a replay follows the lengths the captured buffers hold. The workspace is the caller's
and is checked. A graph the class does not serve is declined with a reason that names the feature; nothing falls back.
"""

import math

import pytest
import torch

import cudnn
from bi_graphs import Problem, assert_rows_equal, dense, requires_class, thd

pytestmark = [requires_class]


@pytest.mark.L0
def test_execute_does_not_sync_the_host():
    p = Problem(128, 8, 2, [(300, 900), (1, 513)], seed=1)
    run = thd(p, page=16, sinks=True)
    run.launch(p)
    torch.cuda.set_sync_debug_mode("error")
    try:
        run.g.execute(run.vp, run.ws)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()


@pytest.mark.L0
def test_cuda_graph_replay_follows_new_lengths():
    """A captured execute replays the plan the device planner writes for the lengths in the captured buffers: new
    lengths written between replays give the rows an eager execute gives for them."""
    p = Problem(128, 8, 2, [(1, 700), (1, 1300), (1, 40)], seed=2)
    run = dense(p, page=16)
    eager = run.launch(p)
    kv_lens = run.kv_lens
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        run.g.execute(run.vp, run.ws)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run.g.execute(run.vp, run.ws)
    torch.cuda.synchronize()
    run.out["o"].fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert_rows_equal(eager, {(r, 0): (run.out["o"][r, :, 0].clone(), run.out["stats"][r, :, 0, 0].clone()) for r in range(p.B)}, "replay")
    # shorter requests: the replay plans them on the device; request 1 now matches an eager run over its first 600 keys
    kv_lens.copy_(torch.tensor([700, 600, 40], dtype=torch.int32, device="cuda").view_as(kv_lens))
    graph.replay()
    torch.cuda.synchronize()
    short = Problem(128, 8, 2, [(1, 600)], seed=0)
    short.q, short.k, short.v = [p.q[1]], [p.k[1][:600]], [p.v[1][:600]]
    ref = dense(short, page=16).launch(short)
    assert_rows_equal(ref, {(0, 0): (run.out["o"][1, :, 0].clone(), run.out["stats"][1, :, 0, 0].clone())}, "replay over new lengths")


@pytest.mark.L0
def test_workspace_is_checked():
    p = Problem(128, 8, 2, [(64, 600)], seed=3)
    run = thd(p, page=16)
    with pytest.raises(ValueError, match="workspace"):
        run.g.execute(run.vp, torch.empty(16, dtype=torch.uint8, device="cuda"))
    big = torch.empty(run.g.get_workspace_size() + 512, dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="256-byte"):
        run.g.execute(run.vp, big[16:])


def _graph(D=128, dtype=cudnn.data_type.BFLOAT16, kv_dtype=None, d_v=None, **sdpa):
    g = cudnn.pygraph(io_data_type=dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    B, H, S = 2, 8, 256
    q = g.tensor(dim=[B, H, S, D], stride=[S * H * D, D, H * D, 1], data_type=dtype)
    k = g.tensor(dim=[B, 2, S, D], stride=[S * 2 * D, D, 2 * D, 1], data_type=kv_dtype or dtype)
    v = g.tensor(dim=[B, 2, S, d_v or D], stride=[S * 2 * (d_v or D), d_v or D, 2 * (d_v or D), 1], data_type=kv_dtype or dtype)
    sdpa.setdefault("attn_scale", 1.0 / math.sqrt(D))
    o, st = g.sdpa(q=q, k=k, v=v, generate_stats=True, **sdpa)
    o.set_output(True).set_dim([B, H, S, d_v or D]).set_stride([S * H * (d_v or D), d_v or D, H * (d_v or D), 1]).set_data_type(dtype)
    st.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    return g


@pytest.mark.L0
@pytest.mark.parametrize(
    "kwargs, token",
    [
        (dict(dtype=cudnn.data_type.HALF), "bf16"),
        (dict(use_causal_mask=True), "top-left"),
        (dict(D=96, use_causal_mask_bottom_right=True), "head dims"),
        (dict(attn_scale=-0.125, use_causal_mask_bottom_right=True), "positive"),
        (dict(diagonal_band_left_bound=64), "window"),
    ],
    ids=["fp16", "top_left_causal", "d96", "negative_scale", "window_without_causal"],
)
def test_declines_name_the_feature(kwargs, token):
    g = _graph(**kwargs)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=token):
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        g.check_support()
        g.build_plans()


@pytest.mark.L0
@pytest.mark.parametrize("D", [64, 128, 256])
def test_fingerprints_are_the_class(D):
    """The class's identity: the specification's fingerprint is the pinned one, and FlashInfer's where it is installed."""
    from cudnn.sdpa.batch_invariant import spec

    assert spec.spec_fingerprint(D) == spec.FINGERPRINTS[D]
    try:
        from flashinfer.attention.batch_invariant import spec as fi_spec
    except ImportError:
        return
    assert fi_spec.spec_fingerprint(D) == spec.FINGERPRINTS[D]
