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


@pytest.mark.parametrize("fused", [False, True], ids=["plain", "d-and-z"])
def test_mamba2_direct_piece_table_preserves_forward_context(fused):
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
    d = torch.randn(x.shape[1:], device="cuda", dtype=torch.float32, generator=rng).requires_grad_() if fused else None
    z = torch.randn(x.shape, device="cuda", dtype=x.dtype, generator=rng).requires_grad_() if fused else None

    def forward(output_context=False):
        return mamba2(*leaves, offsets, D=d, z=z, output_context=output_context, plan_name="mamba2_frost")

    def gradients(y):
        names = ("dx", "ddt", "dA", "dB", "dC")
        operands = leaves
        if fused:
            names += ("dD", "dz")
            operands += (d, z)
        return dict(zip(names, torch.autograd.grad(y, operands, dy), strict=True))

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
        ref, _ = mamba2_reference(
            c[None, :, :1],
            b[None, :, :1],
            x[None, :, :1, :4],
            dt[None, :, :1],
            A=a[:1],
            D=d[:1, :4] if fused else None,
            z=z[None, :, :1, :4] if fused else None,
            scale=1.0,
        )
        assert_rms_close("private state chain FP64 reference", plain[:, :1, :4], ref[0], FWD_TOL[x.dtype])

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(stream):
                forward()
                with torch.cuda.graph(graph, stream=stream):
                    captured = forward()[0]
                for start, end, raw_dt, decay in (
                    (0, tokens, 2.0, -1.0),
                    (0, tokens, -5.0, -1.0),
                    (0, tokens, -5.0, -1.0e-6),
                    (128, tokens - 129, -5.0, -1.0e-6),
                    (128, 173, -5.0, -1.0),
                    (128, 128, 2.0, -1.0),
                    (0, tokens, 2.0, -1.0),
                ):
                    offsets.copy_(torch.tensor((start, end), dtype=offsets.dtype, device=offsets.device))
                    dt.fill_(raw_dt)
                    a.fill_(decay)
                    want = snapshot({"y": forward(output_context=True)[0][start:end]})
                    captured.fill_(torch.nan)
                    graph.replay()
                    assert_bitwise(snapshot({"y": captured[start:end]}), want, f"private state chain replay for [{start}, {end}) at dt={raw_dt}, A={decay}")
                    assert torch.isnan(captured[:start]).all()
                    assert torch.isnan(captured[end:]).all()
        finally:
            stream.synchronize()
            graph.reset()
            torch.cuda.current_stream().wait_stream(stream)


def test_mamba2_private_prefill_warm_stress():
    from cudnn.linear_attention.ops import mamba2
    from warm_stress import StressCase, assert_warm_stress

    tokens, heads, groups = 8192, 16, 2
    rng = torch.Generator(device="cuda").manual_seed(18441)
    x = torch.randn((tokens, heads, 64), dtype=torch.bfloat16, device="cuda", generator=rng) / 8
    b, c = [torch.randn((tokens, groups, 128), dtype=x.dtype, device=x.device, generator=rng) / 8 for _ in range(2)]
    dt = 8 * torch.rand((tokens, heads), dtype=torch.float32, device=x.device, generator=rng) - 7
    a = -torch.ones(heads, dtype=torch.float32, device=x.device)
    offsets = torch.tensor([0, tokens], dtype=torch.int32, device=x.device)

    def forward(context=False):
        return mamba2(x, dt, a, b, c, offsets, output_context=context, plan_name="mamba2_frost")[0]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    capture = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            reference = forward(context=True)
            launches = kernel_records(forward)
            (prefill,) = (record for record in launches if "frost_mamba2_prefill" in record.name and "prologue" not in record.name)
            with torch.cuda.graph(capture, stream=stream):
                out = forward()
            # A 64-chunk sequence with 16 heads and at most 16 pieces
            # refills the 2-stage value ring at least twice in a piece.
            assert_warm_stress(StressCase("Mamba-2 private prefill", capture.replay, {"y": out}, prefill.grid[0], 2, {"y": reference}))
    finally:
        stream.synchronize()
        capture.reset()
        torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("seeded", [False, True], ids=["zero", "seeded"])
@pytest.mark.parametrize("key_tiles", [1, 2], ids=["single-key-tile", "split-key-rows"])
def test_mamba2_adjoint_summary_operand_pipeline(seeded, key_tiles, monkeypatch):
    from cudnn.frost.compiled_cache import compile_cached
    from cudnn.frost.device import compute_capability, current_device, multiprocessor_count
    from cudnn.linear_attention.frost.common.host import tensormap_workspace_bytes
    from cudnn.linear_attention.frost.common.split_k import WORK_ITEM_FIELDS
    from cudnn.linear_attention.frost.kernel import mamba2_bprop_summary_f16 as kernel
    from cudnn.linear_attention.frost.kernel.mamba2_warmup_backward_f16 import build_summary_backward, run_summary_backward
    from warm_stress import StressCase, assert_warm_stress

    device = current_device()
    batch, heads = (9, 16) if key_tiles == 1 else (4, 18)
    length, groups = 641, 2
    tiles = batch * heads
    blocks = tiles * key_tiles
    num_sm = multiprocessor_count(device)
    if compute_capability(device) != (10, 0) or num_sm < blocks:
        pytest.skip("two-stage BF16 adjoint test requires a 144-CTA Blackwell SM100 wave")
    rng = torch.Generator(device="cuda").manual_seed(42517)
    tokens = batch * length
    q = torch.randn((tokens, groups, 128), device="cuda", dtype=torch.bfloat16, generator=rng) / 8
    do = torch.randn((tokens, heads, 64), device="cuda", dtype=q.dtype, generator=rng) / 8
    dt = torch.rand((tokens, heads), device="cuda", dtype=torch.float32, generator=rng) * 3 - 5
    a = -torch.ones(heads, device="cuda", dtype=torch.float32)
    regular = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * length
    offsets = regular.clone()
    state_shape = (batch, heads, 64, 128)
    seed = torch.randn(state_shape, device="cuda", dtype=torch.float32, generator=rng) / 8 if seeded else None
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    choices = []
    build_cfg = kernel.build_cfg

    def observe_cfg(*args, **kwargs):
        config = build_cfg(*args, **kwargs)
        choices.append((config.pipeline_qdo, config.key_tiles))
        return config

    monkeypatch.setattr(kernel, "build_cfg", observe_cfg)

    def make_launch(available_sms):
        out = torch.empty(state_shape, device="cuda", dtype=torch.float32)
        buffers = dict(
            q=q,
            do=do,
            gate=dt,
            a=a,
            dt_bias=None,
            cu_seqlens=offsets,
            dstate_in=seed,
            dstate0=out,
            work_items=torch.empty((tiles, WORK_ITEM_FIELDS), device="cuda", dtype=torch.int32),
            work_count=torch.empty((1,), device="cuda", dtype=torch.int32),
            scheduler=torch.empty((4,), device="cuda", dtype=torch.int32),
            workspace=torch.empty((tensormap_workspace_bytes(kernel, batch) // 8,), device="cuda", dtype=torch.int64),
            dt_min=0.0,
            dt_max=float("inf"),
            stream=stream.cuda_stream,
        )
        compiled = build_summary_backward(
            **buffers,
            num_sm=available_sms,
            b_t=128,
            dt_softplus=True,
            device=device,
            compile_host=compile_cached,
        )
        return lambda: run_summary_backward(compiled, **buffers), out

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            reference, want = make_launch(tiles - 1)
            execute, got = make_launch(blocks)
            assert choices == [(False, 1), (True, key_tiles)]
            reference()
            execute()
            with torch.cuda.graph(graph, stream=stream):
                execute()

            log_prefix = (-torch.nn.functional.softplus(dt[:length, 0].double())).cumsum(0)
            expected = (do[:length, 0, :4].double() * log_prefix.exp()[:, None]).T @ q[:length, 0].double()
            if seed is not None:
                expected += seed[0, 0, :4].double() * log_prefix[-1].exp()
            assert_rms_close("adjoint summary FP64", want[0, 0, :4], expected, BWD_TOL[q.dtype])
            assert_warm_stress(StressCase("Mamba-2 adjoint Q/dO stage reuse", graph.replay, {"d_initial_state": got}, blocks, 3, {"d_initial_state": want}))

            ragged = regular.clone()
            ragged[0] += 13
            ragged[2] = ragged[1]
            ragged[-1] -= 31
            for bounds in (ragged, regular):
                offsets.copy_(bounds)
                reference()
                got.fill_(torch.nan)
                graph.replay()
                assert_bitwise(snapshot({"d_initial_state": got}), snapshot({"d_initial_state": want}), "adjoint summary rebound offsets")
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
