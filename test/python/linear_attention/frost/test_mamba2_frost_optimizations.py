# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Optimized with ADAPT (https://gitlab-master.nvidia.com/gkwasniewski/adapt)

import pytest
import torch

from determinism_utils import assert_bitwise, snapshot
from launch_records import kernel_records
from linear_attention.reference_mamba2 import mamba2_reference
from linear_attention.test_la import BWD_TOL, CUDNN_DTYPE, FWD_TOL, assert_rms_close, frost_la_unavailable
from sdpa.frost.frost_test_utils import cuda_launch_names

pytestmark = [pytest.mark.L0, pytest.mark.gpu_exclusive, pytest.mark.xdist_group(name="gpu_exclusive")]


@pytest.fixture(autouse=True)
def require_frost_mamba2():
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)


def test_mamba2_direct_piece_table_preserves_forward_context():
    from cudnn.linear_attention.ops import mamba2

    tokens, heads, groups = 8192, 16, 2
    rng = torch.Generator(device="cuda").manual_seed(84419)
    x = torch.randn((tokens, heads, 64), device="cuda", dtype=torch.bfloat16, generator=rng) * 0.125
    b, c = [torch.randn((tokens, groups, 128), device="cuda", dtype=torch.bfloat16, generator=rng) * 0.125 for _ in range(2)]
    a = torch.full((heads,), -1.0, device="cuda", dtype=torch.float32)
    dt = torch.full((tokens, heads), 2.0, device="cuda", dtype=torch.float32)
    offsets = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
    dy = torch.randn(x.shape, device="cuda", dtype=x.dtype, generator=rng) * 0.125
    leaves = tuple(t.requires_grad_() for t in (x, dt, a, b, c))

    def forward(output_context=False):
        return mamba2(*leaves, offsets, output_context=output_context, plan_name="mamba2_frost")

    def gradients(y):
        return dict(zip(("dx", "ddt", "dA", "dB", "dC"), torch.autograd.grad(y, leaves, dy)))

    plain = forward()[0]
    y, _, context = forward(output_context=True)
    assert context.numel() > 0
    assert_bitwise(snapshot({"y": plain}), snapshot({"y": y}), "private state chain versus saved-state chain")
    assert_bitwise(snapshot(gradients(y)), snapshot(gradients(plain)), "backward with and without the saved-state chain")

    with torch.no_grad():
        for run, block in ((forward, 256), (lambda: forward(output_context=True), 1024)):
            launches = kernel_records(run)
            prologues = [record for record in launches if "frost_mamba2_chain_prologue" in record.name]
            assert [record.block for record in prologues] == [(block, 1, 1)], launches
            assert sum("frost_scalar_state_chain" in record.name for record in launches) == 1, launches
            assert any("frost_mamba2_prefill" in record.name and "prologue" not in record.name for record in launches), launches

        # One head and a few value channels retain the complete history and every key channel.
        ref, _ = mamba2_reference(c[None, :, :1], b[None, :, :1], x[None, :, :1, :4], dt[None, :, :1], A=a[:1], scale=1.0)
        assert_rms_close("private state chain FP64 reference", plain[:, :1, :4], ref[0], FWD_TOL[x.dtype])

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(stream):
                forward()
                with torch.cuda.graph(graph, stream=stream):
                    captured = forward()[0]
                for raw_dt, decay in ((2.0, -1.0), (-5.0, -1.0), (-5.0, -1.0e-6), (2.0, -1.0)):
                    dt.fill_(raw_dt)
                    a.fill_(decay)
                    want = snapshot({"y": forward(output_context=True)[0]})
                    captured.fill_(torch.nan)
                    graph.replay()
                    assert_bitwise(snapshot({"y": captured}), want, f"private state chain CUDA Graph replay at dt={raw_dt}, A={decay}")
        finally:
            stream.synchronize()
            graph.reset()
            torch.cuda.current_stream().wait_stream(stream)


def test_mamba2_paired_grouped_backward_fold():
    import cudnn
    from cudnn.linear_attention.ops.common import select_plan

    batch, tokens, heads, groups = 4, 2048, 64, 8
    start, stop = 104, 152  # Exercise both sides of a 128-token boundary with a compact FP64 oracle.
    rng = torch.Generator(device="cuda").manual_seed(46451)

    def packed_window(shape_tail):
        tensor = torch.zeros((batch, tokens, *shape_tail), device="cuda", dtype=torch.bfloat16)
        tensor[:, start:stop] = torch.randn((batch, stop - start, *shape_tail), device="cuda", dtype=tensor.dtype, generator=rng) * 0.125
        return tensor

    x, b, c, dy = [packed_window(shape_tail) for shape_tail in ((heads, 64), (groups, 128), (groups, 128), (heads, 64))]
    dt = torch.full((batch, tokens, heads), -3.0, device="cuda", dtype=torch.float32)
    a = torch.full((heads,), -0.75, device="cuda", dtype=torch.float32)
    offsets = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * tokens
    inputs = dict(q=c.flatten(0, 1), k=b.flatten(0, 1), v=x.flatten(0, 1), g=dt.flatten(0, 1), a=a, cu_seqlens=offsets, dO=dy.flatten(0, 1))

    # Give both arms the same port strides. For the fallback arm the two outputs occupy
    # different halves of each token in one allocation. Their bounding intervals intersect.
    carrier = torch.empty((batch * tokens, 2, groups, 128), device="cuda", dtype=x.dtype)
    separate_b, separate_c = torch.empty_like(carrier), torch.empty_like(carrier)
    gradients = dict(dx=torch.empty_like(inputs["v"]), ddt=torch.empty_like(inputs["g"]), dA=torch.empty_like(a))
    paired = dict(gradients, dB=separate_b[:, 0], dC=separate_c[:, 1])
    stock = {**{name: torch.empty_like(tensor) for name, tensor in gradients.items()}, "dB": carrier[:, 0], "dC": carrier[:, 1]}

    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), stride=list(t.stride()), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    dq_port, dk_port, dx_port, ddt_port, da_port, *_ = graph.mamba2_bwd(**ports, dt_softplus=True)
    output_ports = dict(dx=dx_port, ddt=ddt_port, dA=da_port, dB=dk_port, dC=dq_port)
    for name, port in output_ports.items():
        tensor = paired[name]
        port.set_output(True).set_data_type(CUDNN_DTYPE[tensor.dtype]).set_stride(list(tensor.stride()))
    graph.validate()
    graph.build_operation_graph()
    select_plan(graph, "mamba2_frost")
    graph.build_plans()
    workspace = torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device="cuda")
    input_pack = {ports[name]: tensor for name, tensor in inputs.items()}

    def backward(outputs):
        graph.execute(input_pack | {port: outputs[name] for name, port in output_ports.items()}, workspace)

    backward(paired)
    got = snapshot(paired)
    backward(stock)
    assert_bitwise(got, snapshot(stock), "paired grouped backward versus disjoint stores in one allocation")
    launches = cuda_launch_names(lambda: backward(paired), lambda: backward(stock))
    assert launches is not None and all(launches), "could not observe the CUDA kernels for the grouped backward"
    paired_launches, stock_launches = launches
    assert sum("fold_both_heads" in name for name in paired_launches) == 1, paired_launches
    assert not any("frost_head_reduce" in name for name in paired_launches), paired_launches
    assert sum("frost_head_reduce" in name for name in stock_launches) == 2, stock_launches
    assert not any("fold_both_heads" in name for name in stock_launches), stock_launches

    # Before the live window, both factors of each state update are zero. After it, the loss has no upstream gradient.
    reference_inputs = (x[:, start:stop], dt[:, start:stop], a.detach(), b[:, start:stop], c[:, start:stop])
    ref_x, ref_dt, ref_a, ref_b, ref_c = (t.double().requires_grad_() for t in reference_inputs)
    ref, _ = mamba2_reference(ref_c, ref_b, ref_x, ref_dt, A=ref_a, scale=1.0)
    expected = torch.autograd.grad(ref, (ref_x, ref_dt, ref_a, ref_b, ref_c), dy[:, start:stop].double())
    for name, want in zip(output_ports, expected):
        actual = got[name]
        if name != "dA":
            actual = actual.unflatten(0, (batch, tokens))
            padded = torch.zeros_like(actual, dtype=want.dtype)
            padded[:, start:stop] = want
            want = padded
        assert_rms_close(name, actual, want, BWD_TOL[x.dtype])

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    capture = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            backward(paired)
            with torch.cuda.graph(capture, stream=stream):
                backward(paired)
            for _ in range(2):
                for grad in paired.values():
                    grad.fill_(torch.nan)
                capture.replay()
                assert_bitwise(snapshot(paired), got, "paired grouped backward CUDA Graph replay")
    finally:
        stream.synchronize()
        capture.reset()
        torch.cuda.current_stream().wait_stream(stream)
