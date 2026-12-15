# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Optimized with ADAPT (https://gitlab-master.nvidia.com/gkwasniewski/adapt)

"""Exact summary/state aliasing preserves the FP32 piece-chain recurrence."""

import math

import pytest
import torch

from determinism_utils import assert_bitwise, snapshot
from linear_attention.test_la import frost_la_unavailable

pytestmark = [pytest.mark.L0, pytest.mark.gpu_exclusive, pytest.mark.xdist_group(name="gpu_exclusive")]


def test_safe_gated_summary_cutoff_replay():
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    from cudnn.linear_attention.frost.kernel.kda_summary_cutoff_f16 import build_cutoff, run_cutoff
    from cudnn.linear_attention.ops import kimi_delta_attention_summary_bwd

    tokens, heads = 512, 3
    shape = (tokens, heads, 128)
    gate = torch.full(shape, -3.5, device="cuda", dtype=torch.bfloat16)
    q = torch.full_like(gate, 0.125)
    k = q.clone()
    dout = torch.full_like(gate, 0.5)
    beta = torch.zeros((tokens, heads), device="cuda", dtype=torch.bfloat16)
    sums = torch.empty((heads, tokens // 128), device="cuda")
    valid = torch.empty_like(sums, dtype=torch.int32)
    offsets = torch.empty(2, device="cuda", dtype=torch.int32)
    full_offsets = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
    buffers = (gate, q, k, dout, beta, sums, valid, offsets)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    compiled = build_cutoff(*buffers, stream=stream.cuda_stream)

    def adjoint(cu):
        return kimi_delta_attention_summary_bwd(
            q,
            k,
            gate,
            beta,
            dout,
            cu,
            safe_gate=True,
            gate_lower_bound=-5.0,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            plan_name="kda_summary_frost",
        )

    def launch():
        run_cutoff(compiled, *buffers, stream=stream.cuda_stream)
        return adjoint(offsets)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        launch()
        with torch.cuda.graph(graph, stream=stream):
            captured = launch()

        def replay(expected, *, check_adjoint=True):
            offsets.fill_(-1)
            graph.replay()
            wanted = torch.tensor([0, expected], device=offsets.device, dtype=offsets.dtype)
            assert_bitwise(snapshot({"offsets": offsets}), {"offsets": wanted}, "KDA cutoff")
            if check_adjoint:
                reference = adjoint(full_offsets)
                if expected == tokens:
                    assert_bitwise(snapshot({"state": captured}), snapshot({"state": reference}), "full KDA adjoint")
                else:
                    torch.testing.assert_close(captured, reference, atol=1e-7, rtol=1e-5)
                return snapshot({"state": captured})

        contract = 4.95 / (1.0 + math.exp(3.5))
        strong_cut = math.ceil(32.0 / (128 * contract)) * 128
        first = replay(strong_cut)
        gate.fill_(-12.0)
        replay(tokens)
        gate.fill_(-3.5)
        dout[-1, -1, -1] = float("nan")
        replay(tokens, check_adjoint=False)
        dout[-1, -1, -1] = 0.5
        assert_bitwise(replay(strong_cut), first, "restored KDA adjoint")


def test_forward_state_arena_policy():
    from cudnn.linear_attention.frost.kda_engine import _forward_head_divisor

    gib = 1024**3
    # Preserve the previous wave count below the live-arena threshold.
    assert _forward_head_divisor(96, 40 * gib, 2048, 148, 30 * gib) == 2
    assert _forward_head_divisor(96, 64 * gib, 4096, 148, 48 * gib) == 4
    assert _forward_head_divisor(96, 128 * gib, 8192, 148, 96 * gib) == 8
    # Exact equality stays below the threshold; do not split away parallelism.
    assert _forward_head_divisor(96, 64 * gib, 4096, 148, 32 * gib) == 2
    assert _forward_head_divisor(96, 128 * gib, 4, 148, 96 * gib) == 2
    assert _forward_head_divisor(3, 128 * gib, 8192, 148, 96 * gib) == 1


@pytest.mark.parametrize("key_dim,value_dim", [(64, 64), (128, 128), (64, 128), (128, 64)])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("pieces", [1, 3])
@pytest.mark.parametrize("has_seed", [False, True], ids=["zero-seed", "seeded"])
@pytest.mark.parametrize("emit_summary", [True, False], ids=["with-transition-product", "state-only"])
def test_state_chain_summary_alias_capture(key_dim, value_dim, reverse, pieces, has_seed, emit_summary):
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    from cudnn.linear_attention.frost.common.piece_chain import build_state_chain, run_state_chain

    batch, heads = 3, 4
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            generator = torch.Generator(device="cuda").manual_seed(20261115)
            h = torch.randn(batch * pieces, heads, value_dim, key_dim, device="cuda", generator=generator) * 0.01
            m = torch.randn(batch * pieces, heads, key_dim, key_dim, device="cuda", generator=generator) * 0.001
            m += torch.eye(key_dim, device="cuda") * 0.9
            seed = torch.randn(batch, heads, value_dim, key_dim, device="cuda", generator=generator) * 0.01
            seed_arg = seed if has_seed else None
            storage = torch.full((h.numel() + 64,), 17.0, device="cuda")
            alias = storage[: h.numel()].view_as(h)
            separate = torch.empty_like(h)
            tails = [torch.empty_like(seed) for _ in range(2)]
            products = [torch.empty(batch, heads, key_dim, key_dim, device="cuda") if emit_summary else None for _ in range(2)]
            compiled = build_state_chain(
                heads_out=heads,
                dim_v=value_dim,
                dim_k=key_dim,
                pieces=pieces,
                reverse=reverse,
                transpose=reverse,
                has_seed=has_seed,
                has_tail=True,
                emit_summary=emit_summary,
                device=torch.cuda.current_device(),
                opt_level=3,
            )

            def run_inplace():
                alias.copy_(h)
                run_state_chain(compiled, batch, alias, m, alias, seed_arg, tails[1], products[1], stream.cuda_stream)

            def read_outputs(state, index):
                outputs = dict(state=state, tail=tails[index])
                if emit_summary:
                    outputs["product"] = products[index]
                return snapshot(outputs)

            run_inplace()
            with torch.cuda.graph(graph, stream=stream):
                run_inplace()
            for _ in range(3):
                h.mul_(-0.8)
                seed.add_(0.001)
                if not has_seed and pieces == 1:
                    h[:, :, 0, 0] = -0.0
                run_state_chain(compiled, batch, h, m, separate, seed_arg, tails[0], products[0], stream.cuda_stream)
                expected = read_outputs(separate, 0)
                alias.fill_(float("nan"))
                tails[1].fill_(float("nan"))
                if emit_summary:
                    products[1].fill_(float("nan"))
                graph.replay()
                actual = read_outputs(alias, 1)
                assert_bitwise(actual, expected, "in-place FP32 state chain")
                assert all(torch.isfinite(value).all() for value in actual.values())
                assert (storage[h.numel() :] == 17).all()
                if not emit_summary:
                    # Round only on output in the reference, independently of the kernel's four partial sums.
                    state = seed.double() if has_seed else torch.zeros_like(seed, dtype=torch.float64)
                    order = range(pieces - 1, -1, -1) if reverse else range(pieces)
                    for slot in order:
                        torch.testing.assert_close(actual["state"][slot::pieces], state.float(), rtol=3e-6, atol=1e-7)
                        transition = m[slot::pieces].double()
                        if reverse:
                            transition = transition.transpose(-2, -1)
                        state = state @ transition + h[slot::pieces].double()
                    torch.testing.assert_close(actual["tail"], state.float(), rtol=3e-6, atol=1e-7)
                    if not has_seed and pieces == 1:
                        assert not torch.signbit(actual["tail"][:, :, 0, 0]).any()
    finally:
        stream.synchronize()
        graph.reset()
        torch.cuda.current_stream().wait_stream(stream)


def test_zero_entry_state_chain_warm_stress():
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    from cudnn.linear_attention.frost.common.piece_chain import CHAIN_M_BUFFERS, build_state_chain, run_state_chain
    from warm_stress import StressCase, assert_warm_stress

    batch, heads, pieces, width, rows = 4, 12, 5, 64, 8
    device = torch.cuda.current_device()
    stream = torch.cuda.current_stream()
    shape = (batch, pieces, heads, width, width)
    h = (torch.arange(batch * pieces * heads * width * width, device=device, dtype=torch.int32).reshape(shape) % 17).float() / 16
    m = (torch.eye(width, device=device) * 0.5).expand(shape).contiguous()
    m[:, 0].fill_(float("nan"))
    x = torch.empty_like(h)
    tail = torch.empty_like(h[:, 0], memory_format=torch.contiguous_format)
    reference = torch.empty_like(h)
    state = torch.zeros_like(tail)
    for slot in range(pieces):
        reference[:, slot].copy_(state)
        state = state * 0.5 + h[:, slot]
    compiled = build_state_chain(
        heads_out=heads,
        dim_v=width,
        dim_k=width,
        pieces=pieces,
        rows_per_cta=rows,
        reverse=False,
        transpose=False,
        has_seed=False,
        has_tail=True,
        emit_summary=False,
        device=device,
        opt_level=3,
    )

    def run():
        run_state_chain(
            compiled,
            batch,
            h.flatten(0, 1),
            m.flatten(0, 1),
            x.flatten(0, 1),
            None,
            tail,
            None,
            stream.cuda_stream,
        )

    assert_warm_stress(
        StressCase(
            name="state chain with a zero entry",
            launch=run,
            outputs=dict(state=x, tail=tail),
            thread_blocks=batch * heads * (width // rows),
            refills_per_launch=pieces - 1 - CHAIN_M_BUFFERS,
            reference=dict(state=reference, tail=state),
        )
    )


def test_summary_chain_partial_row_reuse_warm_stress():
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
    from cudnn.frost.device import compute_capability, current_device, multiprocessor_count
    from cudnn.linear_attention.frost.common.piece_chain import build_state_chain, launch_state_chain, run_state_chain
    from warm_stress import StressCase, assert_warm_stress

    device = current_device()
    heads, width, pieces = 24, 128, 6
    if compute_capability(device) != (10, 0) or multiprocessor_count(device) < 6 * heads:
        pytest.skip("The summary row-slice schedule requires a 144-CTA SM100 wave")

    rng = torch.Generator(device="cuda").manual_seed(3582)
    h = torch.randn((pieces, heads, width, width), device="cuda", generator=rng) / 16
    m = torch.randn(h.shape, device="cuda", generator=rng) / 256 + torch.eye(width, device="cuda") / 2
    seed = torch.randn((1, heads, width, width), device="cuda", generator=rng) / 16
    counts = torch.tensor((0, pieces * heads), device="cuda", dtype=torch.int32)
    active_elements = seed.numel()
    padded_elements = active_elements + 16 * width
    tail_storage = torch.full((padded_elements,), 17.0, device="cuda")
    product_storage = torch.full_like(tail_storage, 17.0)
    tail = tail_storage[:active_elements].view_as(seed)
    product = product_storage[:active_elements].view_as(seed)
    reference = {"tail": torch.empty_like(seed), "product": torch.empty_like(seed)}
    baseline = build_state_chain(
        heads_out=heads,
        dim_v=width,
        dim_k=width,
        pieces=pieces,
        rows_per_cta=16,
        reverse=False,
        transpose=False,
        has_seed=True,
        has_tail=True,
        emit_summary=True,
        emit_states=False,
        filled_only=True,
        device=device,
        opt_level=3,
    )
    stream = torch.cuda.current_stream()
    run_state_chain(baseline, 1, h, m, None, seed, reference["tail"], reference["product"], stream.cuda_stream, main_rows=counts)

    expected_tail = seed.double()
    expected_product = torch.eye(width, device="cuda", dtype=torch.float64)
    for lhs, rhs in zip(h, m, strict=True):
        expected_tail = expected_tail @ rhs.double() + lhs.double()
        expected_product = expected_product @ rhs.double()
    torch.testing.assert_close(reference["tail"], expected_tail.float(), rtol=3e-5, atol=3e-7)
    torch.testing.assert_close(reference["product"], expected_product.float().unsqueeze(0), rtol=3e-5, atol=3e-7)

    arguments = (h, m, None, seed, tail, product, counts, None, None)
    sample = tuple(from_dlpack(tensor) if tensor is not None else None for tensor in arguments)
    handle = cuda.CUstream(stream.cuda_stream)
    compiled = cute.compile(
        launch_state_chain,
        cutlass.Int32(heads),
        width,
        width,
        24,
        cutlass.Int32(pieces),
        False,
        False,
        True,
        True,
        True,
        False,
        cutlass.Int32(1),
        *sample,
        handle,
        reuse_m=True,
        options="--enable-tvm-ffi --opt-level 3",
    )

    def run():
        compiled(heads, pieces, 1, *arguments, handle)

    assert_warm_stress(StressCase("KDA summary partial row tile", run, {"tail": tail, "product": product}, 6 * heads, pieces - 2, reference))
    assert (tail_storage[active_elements:] == 17).all()
    assert (product_storage[active_elements:] == 17).all()
