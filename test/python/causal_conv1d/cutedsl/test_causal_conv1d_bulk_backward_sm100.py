# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU correctness for the experimental bulk backward."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from cudnn._causal_conv1d_arch import F32X2_COMPUTE_CAPABILITIES, is_functional_arch
from causal_conv1d.cutedsl.causal_conv1d_reference import causal_conv1d_bulk_reference

pytestmark = pytest.mark.L1


def _load_autograd_prototype():
    try:
        from cudnn.causal_conv1d_bulk_sm100 import (
            CausalConv1dBulkAutogradPrototype,
        )
    except (ImportError, OSError) as error:
        pytest.skip(f"CuTe DSL dependencies unavailable: {error}")
    return CausalConv1dBulkAutogradPrototype


def _dense_reference(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """Evaluate the reference formula on the CPU in float64 and return it on the device and in the dtype of ``x``.

    Both moves are differentiable, so ``backward`` still reaches the caller's leaves. The formula is not evaluated
    on the device: for a one-token sequence (the first packed sequence of the offsets cells) the device convolution
    of the reference can return a wrong preactivation, which fails the comparison on the reference side.
    """
    tokens = x.shape[1]
    preactivation = F.conv1d(
        x.cpu().double().transpose(1, 2),
        weight.cpu().double().unsqueeze(1),
        None if bias is None else bias.cpu().double(),
        padding=3,
        groups=x.shape[2],
    )[..., :tokens].transpose(1, 2)
    return F.silu(preactivation).to(device=x.device, dtype=x.dtype)


def _reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    offsets: tuple[int, ...] | None,
) -> torch.Tensor:
    if offsets is None:
        return _dense_reference(x, weight, bias)
    return torch.cat(
        [_dense_reference(x[:, start:end], weight, bias) for start, end in zip(offsets[:-1], offsets[1:])],
        dim=1,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    ("shape", "offsets", "schedule", "with_bias"),
    [
        ((2, 65, 8), None, "t64", False),
        ((1, 70, 8), (0, 1, 3, 6, 70), "t64", False),
        ((1, 70, 8), (0, 1, 3, 6, 70), "t64-partial", False),
        ((2, 65, 8), None, "t64", True),
        ((1, 70, 8), (0, 1, 3, 6, 70), "t64", True),
        ((1, 70, 8), (0, 1, 3, 6, 70), "t64-partial", True),
        ((1, 16384, 8), None, "auto", True),
        ((1, 64, 512), None, "v4-stream", False),
        ((1, 49, 512), None, "v4-stream", False),
        ((1, 65, 256), None, "v2-cpasync", False),
        # This shape exposes a one-token final tile unless the planner folds it
        # into the preceding G8 tile.
        ((1, 8242, 2048), None, "v2-cpasync", False),
    ],
)
def test_stateless_backward_matches_independent_recurrence(shape, offsets, schedule, with_bias):
    capability = torch.cuda.get_device_capability()
    if not is_functional_arch(capability):
        pytest.skip(f"unsupported compute capability {capability}")
    if schedule == "v2-cpasync" and capability not in F32X2_COMPUTE_CAPABILITIES:
        pytest.skip(f"packed-f32x2 is unsupported on compute capability {capability}")

    prototype = _load_autograd_prototype()
    generator = torch.Generator(device="cuda").manual_seed(20260829)
    x = (torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    weight = (
        torch.randn(
            (shape[2], 4),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.25
    ).requires_grad_()
    bias = (torch.randn(shape[2], device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_() if with_bias else None
    dy = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    cu_seqlens = None if offsets is None else torch.tensor(offsets, device="cuda", dtype=torch.int32)

    reference_x = x.detach().float().requires_grad_()
    reference_weight = weight.detach().float().requires_grad_()
    reference_bias = bias.detach().float().requires_grad_() if bias is not None else None
    expected = _reference(reference_x, reference_weight, reference_bias, offsets)
    expected.backward(dy.float())

    operation = prototype(x, weight, cu_seqlens, schedule=schedule, sample_bias=bias)
    actual = operation(x, weight, cu_seqlens, bias=bias)
    actual.backward(dy)

    torch.testing.assert_close(actual.float(), expected, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(x.grad.float(), reference_x.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(weight.grad.float(), reference_weight.grad, atol=1e-1, rtol=5e-2)
    if bias is not None:
        torch.testing.assert_close(bias.grad.float(), reference_bias.grad, atol=1e-1, rtol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    ("shape", "schedule"),
    [
        ((1, 64, 512), "v4-stream"),
        ((1, 8192, 256), "v2-cpasync"),
    ],
)
def test_streaming_backward_supports_fp32_weight(shape, schedule):
    capability = torch.cuda.get_device_capability()
    if not is_functional_arch(capability):
        pytest.skip(f"unsupported compute capability {capability}")
    if schedule == "v2-cpasync" and capability not in F32X2_COMPUTE_CAPABILITIES:
        pytest.skip(f"packed-f32x2 is unsupported on compute capability {capability}")

    prototype = _load_autograd_prototype()
    generator = torch.Generator(device="cuda").manual_seed(20260903)
    x = (
        torch.randn(
            shape,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.25
    ).requires_grad_()
    weight = (
        torch.randn(
            (shape[2], 4),
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )
        * 0.25
    ).requires_grad_()
    dy = (
        torch.randn(
            shape,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.25
    )

    reference_x = x.detach().float().requires_grad_()
    reference_weight = weight.detach().requires_grad_()
    expected = _dense_reference(reference_x, reference_weight, None)
    expected.backward(dy.float())

    operation = prototype(x, weight, schedule=schedule)
    actual = operation(x, weight)
    actual.backward(dy)

    assert operation.backward_backend.kernel_variant in (
        "vec4-stream",
        "vec2-cpasync",
    )
    assert weight.grad.dtype == torch.float32
    torch.testing.assert_close(actual.float(), expected, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(x.grad.float(), reference_x.grad, atol=1.25e-1, rtol=5e-2)
    torch.testing.assert_close(weight.grad, reference_weight.grad, atol=2.0, rtol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_vec2_cpasync_fast_tanh_extremes_and_exact_cancellation():
    capability = torch.cuda.get_device_capability()
    if capability not in F32X2_COMPUTE_CAPABILITIES:
        pytest.skip(f"packed-f32x2 is unsupported on compute capability {capability}")

    prototype = _load_autograd_prototype()
    shape = (1, 64, 512)
    x = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((shape[2], 4), device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        levels = torch.tensor((-32.0, -16.0, -8.0, -4.0, -1.0, 0.0, 1.0, 4.0, 8.0, 16.0, 32.0), device="cuda", dtype=torch.bfloat16)
        x[..., :256] = levels.repeat((shape[1] * 256 + levels.numel() - 1) // levels.numel())[: shape[1] * 256].view(shape[1], 256)
        weight[:256, 3] = 1.0

        # For every interior token these four terms cancel z and dX exactly:
        # z = 96 - 96 + 64 - 64 and dX = -64 + 64 - 96 + 96.
        x[..., 256:] = 1.0
        weight[256:, 0] = 96.0
        weight[256:, 1] = -96.0
        weight[256:, 2] = 64.0
        weight[256:, 3] = -64.0
    x.requires_grad_()
    weight.requires_grad_()
    dy = torch.full_like(x, 1.359375)

    reference_x = x.detach().float().requires_grad_()
    reference_weight = weight.detach().float().requires_grad_()
    expected = _dense_reference(reference_x, reference_weight, None)
    expected.backward(dy.float())

    operation = prototype(x, weight, schedule="v2-cpasync")
    assert operation.backward_backend.kernel_variant == "vec2-cpasync"
    actual = operation(x, weight)
    actual.backward(dy)

    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(weight.grad).all()
    torch.testing.assert_close(x.grad.float(), reference_x.grad, atol=1.25e-1, rtol=5e-2)
    torch.testing.assert_close(weight.grad.float(), reference_weight.grad, atol=2.0, rtol=5e-2)
    torch.testing.assert_close(x.grad[0, 3:61, 256:], torch.zeros_like(x.grad[0, 3:61, 256:]), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    ("shape", "offsets", "schedule", "with_bias"),
    [
        ((2, 1, 8), None, "t64", False),
        ((2, 2, 8), None, "t64", True),
        ((2, 3, 8), None, "t64-partial", False),
        ((2, 4, 8), None, "t64-partial", True),
        ((1, 10, 8), (0, 1, 3, 6, 10), "t64", True),
        ((1, 10, 8), (0, 1, 3, 6, 10), "t64-partial", False),
        # Zero-length sequences: leading, middle, trailing, and more sequences than tokens.
        ((1, 10, 8), (0, 0, 1, 1, 3, 3, 10, 10), "t64", True),
        ((1, 10, 8), (0, 0, 1, 1, 3, 3, 10, 10), "t64-partial", False),
        ((1, 3, 8), (0, 1, 2, 3, 3, 3), "t64-partial", True),
    ],
)
def test_stateful_backward_matches_tail4_recurrence(shape, offsets, schedule, with_bias):
    """Exercise every short-sequence boundary, zero-length sequences, and both dw schedules."""

    capability = torch.cuda.get_device_capability()
    if not is_functional_arch(capability):
        pytest.skip(f"unsupported compute capability {capability}")

    prototype = _load_autograd_prototype()
    generator = torch.Generator(device="cuda").manual_seed(20260830 + shape[1] + int(with_bias))
    num_sequences = shape[0] if offsets is None else len(offsets) - 1
    x = (torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    weight = (torch.randn((shape[2], 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    bias = (torch.randn(shape[2], device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_() if with_bias else None
    initial_state = (torch.randn((num_sequences, shape[2], 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    dy = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    d_final_state = torch.randn(initial_state.shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    cu_seqlens = None if offsets is None else torch.tensor(offsets, device="cuda", dtype=torch.int32)

    reference_x = x.detach().float().requires_grad_()
    reference_weight = weight.detach().float().requires_grad_()
    reference_bias = bias.detach().float().requires_grad_() if bias is not None else None
    reference_initial_state = initial_state.detach().float().requires_grad_()
    expected_output, expected_final_state = causal_conv1d_bulk_reference(
        reference_x,
        reference_weight,
        bias=reference_bias,
        cu_seqlens=cu_seqlens,
        initial_state=reference_initial_state,
    )
    torch.autograd.backward(
        (expected_output, expected_final_state),
        (dy.float(), d_final_state.float()),
    )

    operation = prototype(
        x,
        weight,
        cu_seqlens,
        schedule=schedule,
        sample_bias=bias,
        sample_initial_state=initial_state,
        output_final_state=True,
    )
    actual = operation(
        x,
        weight,
        cu_seqlens,
        bias=bias,
        initial_state=initial_state,
        output_final_state=True,
    )
    torch.autograd.backward(
        (actual["output_tensor"], actual["final_state_tensor"]),
        (dy, d_final_state),
    )

    torch.testing.assert_close(actual["output_tensor"].float(), expected_output, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(actual["final_state_tensor"].float(), expected_final_state, atol=0, rtol=0)
    torch.testing.assert_close(x.grad.float(), reference_x.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(weight.grad.float(), reference_weight.grad, atol=1e-1, rtol=5e-2)
    torch.testing.assert_close(initial_state.grad.float(), reference_initial_state.grad, atol=5e-2, rtol=5e-2)
    # Lane zero is observable only through a zero-length sequence's final state.
    torch.testing.assert_close(initial_state.grad[..., 0].float(), reference_initial_state.grad[..., 0], atol=0, rtol=0)
    if bias is not None:
        torch.testing.assert_close(bias.grad.float(), reference_bias.grad, atol=1e-1, rtol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_final_state_gradient_without_initial_state_reaches_only_surviving_tokens():
    capability = torch.cuda.get_device_capability()
    if not is_functional_arch(capability):
        pytest.skip(f"unsupported compute capability {capability}")

    prototype = _load_autograd_prototype()
    generator = torch.Generator(device="cuda").manual_seed(20260831)
    shape = (1, 6, 8)
    offsets = (0, 1, 3, 6)
    x = (torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    weight = (torch.randn((shape[2], 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    dy = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    d_final_state = torch.randn((len(offsets) - 1, shape[2], 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    cu_seqlens = torch.tensor(offsets, device="cuda", dtype=torch.int32)

    reference_x = x.detach().float().requires_grad_()
    reference_weight = weight.detach().float().requires_grad_()
    expected_output, expected_final_state = causal_conv1d_bulk_reference(
        reference_x,
        reference_weight,
        cu_seqlens=cu_seqlens,
    )
    torch.autograd.backward((expected_output, expected_final_state), (dy.float(), d_final_state.float()))

    operation = prototype(x, weight, cu_seqlens, output_final_state=True)
    actual = operation(x, weight, cu_seqlens, output_final_state=True)
    torch.autograd.backward((actual["output_tensor"], actual["final_state_tensor"]), (dy, d_final_state))

    torch.testing.assert_close(x.grad.float(), reference_x.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(weight.grad.float(), reference_weight.grad, atol=1e-1, rtol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_final_state_gradient_is_accumulated_before_the_single_bf16_dx_cast():
    capability = torch.cuda.get_device_capability()
    if not is_functional_arch(capability):
        pytest.skip(f"unsupported compute capability {capability}")

    prototype = _load_autograd_prototype()
    x = torch.zeros((1, 1, 8), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.zeros((8, 4), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        weight[:, 3] = 96.0
    dy = torch.full_like(x, 1.359375)
    d_final_state = torch.zeros((1, 8, 4), device="cuda", dtype=torch.bfloat16)
    d_final_state[..., 3] = -65.0

    operation = prototype(x, weight, output_final_state=True)
    actual = operation(x, weight, output_final_state=True)
    torch.autograd.backward(
        (actual["output_tensor"], actual["final_state_tensor"]),
        (dy, d_final_state),
    )

    # At z=0, SiLU'=0.5: 1.359375 * 0.5 * 96 - 65 = 0.25.
    torch.testing.assert_close(x.grad, torch.full_like(x, 0.25), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_initial_state_gradient_without_final_state_output():
    capability = torch.cuda.get_device_capability()
    if not is_functional_arch(capability):
        pytest.skip(f"unsupported compute capability {capability}")

    prototype = _load_autograd_prototype()
    generator = torch.Generator(device="cuda").manual_seed(20260901)
    shape = (1, 3, 8)
    x = (torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    weight = (torch.randn((shape[2], 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    initial_state = (torch.randn((shape[0], shape[2], 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    dy = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25

    reference_x = x.detach().float().requires_grad_()
    reference_weight = weight.detach().float().requires_grad_()
    reference_initial_state = initial_state.detach().float().requires_grad_()
    expected_output, _ = causal_conv1d_bulk_reference(
        reference_x,
        reference_weight,
        initial_state=reference_initial_state,
    )
    expected_output.backward(dy.float())

    operation = prototype(x, weight, sample_initial_state=initial_state)
    actual = operation(x, weight, initial_state=initial_state)
    assert isinstance(actual, torch.Tensor)
    actual.backward(dy)

    torch.testing.assert_close(x.grad.float(), reference_x.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(weight.grad.float(), reference_weight.grad, atol=1e-1, rtol=5e-2)
    torch.testing.assert_close(initial_state.grad.float(), reference_initial_state.grad, atol=5e-2, rtol=5e-2)
    # Lane zero is observable only through a zero-length sequence's final state.
    torch.testing.assert_close(initial_state.grad[..., 0].float(), reference_initial_state.grad[..., 0], atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "schedule,tokens,channels",
    [
        ("t64-partial", 128, 256),
        ("v4-stream", 256, 512),
        ("v2-cpasync", 512, 512),
        ("v2-nc", 512, 512),
        ("v2-nc", 1031, 512),
    ],
    ids=["t64-partial-padded", "v4-stream-padded", "v2-cpasync-padded", "v2-nc-padded", "v2-nc-odd-len-padded"],
)
def test_padded_channel_last_backward_matches_contiguous_and_captures_cuda_graph(schedule, tokens, channels):
    capability = torch.cuda.get_device_capability()
    if not is_functional_arch(capability):
        pytest.skip(f"unsupported compute capability {capability}")
    if schedule in ("v2-cpasync", "v2-nc") and capability not in F32X2_COMPUTE_CAPABILITIES:
        pytest.skip(f"{schedule} requires packed-f32x2 support")

    from cudnn.causal_conv1d_bulk_sm100.backward import CausalConv1dBulkBwdPrototype as api_class

    generator = torch.Generator(device="cuda").manual_seed(20260911)
    row_stride = channels + 128
    parent_x = torch.randn(1, tokens, row_stride, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    parent_dy = torch.randn(1, tokens, row_stride, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    x_padded = parent_x[:, :, 64 : 64 + channels]
    dy_padded = parent_dy[:, :, 16 : 16 + channels]
    x_contig = x_padded.contiguous()
    dy_contig = dy_padded.contiguous()
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25

    api_padded = api_class(x_padded, weight, dy_padded, schedule=schedule, deterministic=True)
    assert api_padded.check_support()
    api_padded.compile()
    dx_padded = torch.empty(1, tokens, channels, device="cuda", dtype=torch.bfloat16)
    dw_padded = torch.empty(channels, 4, device="cuda", dtype=torch.float32)
    ws_padded = torch.empty(api_padded.dweight_workspace_numel, device="cuda", dtype=torch.float32) if api_padded.dweight_workspace_numel else None
    api_padded.execute(x_padded, weight, dy_padded, dx_padded, dw_padded, dweight_workspace=ws_padded)

    api_contig = api_class(x_contig, weight, dy_contig, schedule=schedule, deterministic=True)
    assert api_contig.check_support()
    api_contig.compile()
    dx_contig = torch.empty(1, tokens, channels, device="cuda", dtype=torch.bfloat16)
    dw_contig = torch.empty(channels, 4, device="cuda", dtype=torch.float32)
    ws_contig = torch.empty(api_contig.dweight_workspace_numel, device="cuda", dtype=torch.float32) if api_contig.dweight_workspace_numel else None
    api_contig.execute(x_contig, weight, dy_contig, dx_contig, dw_contig, dweight_workspace=ws_contig)

    torch.testing.assert_close(dx_padded, dx_contig, atol=0, rtol=0)
    torch.testing.assert_close(dw_padded, dw_contig, atol=0, rtol=0)

    ref_x = x_contig.detach().float().requires_grad_()
    ref_w = weight.detach().float().requires_grad_()
    ref_y, _ = causal_conv1d_bulk_reference(ref_x, ref_w)
    ref_y.backward(dy_contig.float())
    torch.testing.assert_close(dx_padded.float(), ref_x.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(dw_padded, ref_w.grad, atol=1e-1, rtol=5e-2)

    # Verify bitwise determinism and sync-free CUDA graph capture + replay.
    dx_repeat = torch.empty_like(dx_padded)
    dw_repeat = torch.empty_like(dw_padded)
    api_padded.execute(x_padded, weight, dy_padded, dx_repeat, dw_repeat, dweight_workspace=ws_padded)
    torch.testing.assert_close(dx_repeat, dx_padded, atol=0, rtol=0)
    torch.testing.assert_close(dw_repeat, dw_padded, atol=0, rtol=0)

    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        api_padded.execute(x_padded, weight, dy_padded, dx_padded, dw_padded, dweight_workspace=ws_padded)
    torch.cuda.current_stream().wait_stream(capture_stream)

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=capture_stream):
            previous_sync_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                api_padded.execute(x_padded, weight, dy_padded, dx_padded, dw_padded, dweight_workspace=ws_padded)
            finally:
                torch.cuda.set_sync_debug_mode(previous_sync_mode)

        parent_x.normal_(generator=generator).mul_(0.25)
        parent_dy.normal_(generator=generator).mul_(0.25)
        dx_padded.zero_()
        dw_padded.zero_()
        graph.replay()

        api_padded.execute(x_padded, weight, dy_padded, dx_repeat, dw_repeat, dweight_workspace=ws_padded)
        torch.testing.assert_close(dx_padded, dx_repeat, atol=0, rtol=0)
        torch.testing.assert_close(dw_padded, dw_repeat, atol=0, rtol=0)
    finally:
        graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_public_causal_conv1d_autograd_on_padded_btd_slice():
    capability = torch.cuda.get_device_capability()
    if not is_functional_arch(capability):
        pytest.skip(f"unsupported compute capability {capability}")

    from cudnn.ops.causal_conv1d import causal_conv1d

    generator = torch.Generator(device="cuda").manual_seed(20260912)
    parent = (torch.randn(1, 256, 640, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    x_bdt = parent[:, :, 64:576].transpose(1, 2)
    weight = (torch.randn(512, 4, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    dy_bdt = torch.randn(1, 256, 512, device="cuda", dtype=torch.bfloat16, generator=generator).transpose(1, 2) * 0.25

    y_bdt = causal_conv1d(x_bdt, weight, activation="silu")
    y_bdt.backward(dy_bdt)

    ref_x = parent.detach()[:, :, 64:576].contiguous().float().requires_grad_()
    ref_w = weight.detach().float().requires_grad_()
    ref_y, _ = causal_conv1d_bulk_reference(ref_x, ref_w)
    ref_y.backward(dy_bdt.transpose(1, 2).contiguous().float())

    torch.testing.assert_close(y_bdt.transpose(1, 2).float(), ref_y, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(parent.grad[:, :, 64:576].float(), ref_x.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(parent.grad[:, :, :64], torch.zeros_like(parent.grad[:, :, :64]), atol=0, rtol=0)
    torch.testing.assert_close(parent.grad[:, :, 576:], torch.zeros_like(parent.grad[:, :, 576:]), atol=0, rtol=0)
    torch.testing.assert_close(weight.grad.float(), ref_w.grad, atol=1e-1, rtol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("packed", [False, True])
def test_public_causal_conv1d_deterministic_with_bias_dense_and_packed(packed):
    capability = torch.cuda.get_device_capability()
    if not is_functional_arch(capability):
        pytest.skip(f"unsupported compute capability {capability}")

    from cudnn.ops.causal_conv1d import _get_causal_conv1d_last_route, causal_conv1d, causal_conv1d_is_supported

    generator = torch.Generator(device="cuda").manual_seed(20260913 + int(packed))
    batch, tokens, channels = (1, 512, 256) if packed else (2, 512, 256)
    cu_seqlens = torch.tensor([0, 73, 73, 257, 512], device="cuda", dtype=torch.int32) if packed else None
    x_data = torch.randn(batch, tokens, channels, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    w_data = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    b_data = torch.randn(channels, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    dy_bdt = torch.randn(batch, tokens, channels, device="cuda", dtype=torch.bfloat16, generator=generator).transpose(1, 2) * 0.25

    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        assert causal_conv1d_is_supported(x_data.transpose(1, 2), w_data, b_data, activation="silu", cu_seqlens=cu_seqlens)

        def run_once():
            x = x_data.clone().requires_grad_()
            w = w_data.clone().requires_grad_()
            b = b_data.clone().requires_grad_()
            y = causal_conv1d(x.transpose(1, 2), w, b, activation="silu", cu_seqlens=cu_seqlens)
            assert _get_causal_conv1d_last_route() in ("native-autograd", "se-forward-native-backward")
            y.backward(dy_bdt)
            return x.grad, w.grad, b.grad

        dx0, dw0, db0 = run_once()
        for _ in range(3):
            dx1, dw1, db1 = run_once()
            torch.testing.assert_close(dx1, dx0, atol=0, rtol=0)
            torch.testing.assert_close(dw1, dw0, atol=0, rtol=0)
            torch.testing.assert_close(db1, db0, atol=0, rtol=0)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn_only)

    ref_x = x_data.detach().float().requires_grad_()
    ref_w = w_data.detach().float().requires_grad_()
    ref_b = b_data.detach().float().requires_grad_()
    ref_y, _ = causal_conv1d_bulk_reference(ref_x, ref_w, bias=ref_b, cu_seqlens=cu_seqlens)
    ref_y.backward(dy_bdt.transpose(1, 2).contiguous().float())
    torch.testing.assert_close(dx0.float(), ref_x.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(dw0.float(), ref_w.grad, atol=1e-1, rtol=5e-2)
    torch.testing.assert_close(db0.float(), ref_b.grad, atol=1e-1, rtol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_public_causal_conv1d_training_cache_reuses_padded_b1_with_different_batch_strides(monkeypatch):
    capability = torch.cuda.get_device_capability()
    if not is_functional_arch(capability):
        pytest.skip(f"unsupported compute capability {capability}")

    from cudnn.causal_conv1d_bulk_sm100.autograd import CausalConv1dBulkAutogradPrototype
    from cudnn.ops.causal_conv1d import causal_conv1d

    generator = torch.Generator(device="cuda").manual_seed(20260915)
    weight = (torch.randn(512, 4, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    dy_bdt = torch.randn(1, 128, 512, device="cuda", dtype=torch.bfloat16, generator=generator).transpose(1, 2) * 0.25

    # Two B=1 padded views with identical logical shape [1, 512, 128] and row stride 640
    # but different singleton batch strides (128 * 640 vs 256 * 640).
    parent_a = (torch.randn(1, 128, 640, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    parent_b = (torch.randn(1, 256, 640, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    x_a = parent_a[:, :, 64:576].transpose(1, 2)
    x_b = parent_b[:, :128, 64:576].transpose(1, 2)
    assert x_a.stride(0) != x_b.stride(0)

    seen_inputs = []
    orig_call = CausalConv1dBulkAutogradPrototype.__call__

    def record_call(self, x, *args, **kwargs):
        seen_inputs.append((tuple(x.stride()), x.storage_offset(), x.data_ptr()))
        return orig_call(self, x, *args, **kwargs)

    monkeypatch.setattr(CausalConv1dBulkAutogradPrototype, "__call__", record_call)

    y_a = causal_conv1d(x_a, weight, activation="silu")
    y_a.backward(dy_bdt)
    weight.grad = None

    y_b = causal_conv1d(x_b, weight, activation="silu")
    y_b.backward(dy_bdt)

    assert seen_inputs == [
        (tuple(x_a.transpose(1, 2).stride()), x_a.storage_offset(), x_a.data_ptr()),
        (tuple(x_b.transpose(1, 2).stride()), x_b.storage_offset(), x_b.data_ptr()),
    ]

    ref_x = parent_b.detach()[:, :128, 64:576].contiguous().float().requires_grad_()
    ref_w = weight.detach().float().requires_grad_()
    ref_y, _ = causal_conv1d_bulk_reference(ref_x, ref_w)
    ref_y.backward(dy_bdt.transpose(1, 2).contiguous().float())
    torch.testing.assert_close(y_b.transpose(1, 2).float(), ref_y, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(parent_b.grad[:, :128, 64:576].float(), ref_x.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(weight.grad.float(), ref_w.grad, atol=1e-1, rtol=5e-2)
