# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU correctness for the public causal-convolution decode update."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from cudnn._causal_conv1d_arch import (
    is_supported_causal_conv1d_update_compute_capability,
)


from causal_conv1d_reference import causal_conv1d_decode_reference as _reference_step


def _has_supported_gpu() -> bool:
    return torch.cuda.is_available() and is_supported_causal_conv1d_update_compute_capability(torch.cuda.get_device_capability())


def _has_supported_cutedsl() -> bool:
    from cudnn.frost.buffers import cutedsl_state, cutedsl_too_old

    installed, version = cutedsl_state()
    return installed and not cutedsl_too_old(version)


pytestmark = [
    pytest.mark.skipif(
        not _has_supported_gpu(),
        reason="requires a functionally supported GPU architecture",
    ),
    pytest.mark.skipif(
        not _has_supported_cutedsl(),
        reason="requires nvidia-cutlass-dsl at or above cudnn.frost.buffers.CUTEDSL_MIN_VERSION",
    ),
]


def _load_api():
    try:
        from cudnn.ops import causal_conv1d_update
    except ImportError as error:
        pytest.skip(f"CuTe DSL dependencies unavailable: {error}")
    return causal_conv1d_update


def _assert_state_bits_equal(actual, expected):
    torch.testing.assert_close(
        actual.contiguous().view(torch.int16),
        expected.contiguous().view(torch.int16),
        rtol=0,
        atol=0,
    )


def _padded_x(values, row_stride):
    storage = torch.empty(
        values.shape[0],
        row_stride,
        device=values.device,
        dtype=values.dtype,
    )
    result = storage[:, : values.shape[1]]
    result.copy_(values)
    return result


@pytest.mark.L0
@torch.no_grad()
def test_nonzero_state_across_consecutive_steps():
    causal_conv1d_update = _load_api()
    torch.manual_seed(0)
    rows, channels = 3, 521
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(channels, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(rows, channels, 4, device="cuda", dtype=torch.bfloat16)

    for _ in range(3):
        x = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16)
        expected_output, expected_state = _reference_step(x, weight, state, bias=bias, activation="silu")
        output = causal_conv1d_update(x, state, weight, bias, activation="silu")
        torch.testing.assert_close(output, expected_output, atol=3e-2, rtol=3e-2)
        _assert_state_bits_equal(state, expected_state)


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize("state_len", [3, 4], ids=["w-minus-one", "legacy-four"])
def test_padded_x_rows_match_reference(state_len):
    causal_conv1d_update = _load_api()
    torch.manual_seed(11 + state_len)
    rows, channels, row_stride = 3, 10, 16
    dense_x = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16)
    x = _padded_x(dense_x, row_stride)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(rows, channels, state_len, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(channels, device="cuda", dtype=torch.bfloat16)
    expected_output, expected_state = _reference_step(dense_x, weight, state, bias=bias, activation="silu")

    output = causal_conv1d_update(x, state, weight, bias, activation="silu")

    assert output.shape == dense_x.shape
    assert output.dtype == dense_x.dtype
    assert output.device == dense_x.device
    torch.testing.assert_close(output, expected_output, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(state, expected_state)


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize("channels", [2048, 4096])
def test_n128_representative_shape_correctness(channels):
    causal_conv1d_update = _load_api()
    torch.manual_seed(1)
    rows = 128
    x = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(rows, channels, 4, device="cuda", dtype=torch.bfloat16)
    expected_output, expected_state = _reference_step(x, weight, state)

    output = causal_conv1d_update(x, state, weight)

    torch.testing.assert_close(output, expected_output, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(state, expected_state)


@pytest.mark.L0
@torch.no_grad()
def test_paged_state_slots_and_untouched_rows():
    causal_conv1d_update = _load_api()
    torch.manual_seed(4)
    rows, slots, channels = 2, 4, 259
    x = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(slots, channels, 4, device="cuda", dtype=torch.bfloat16)
    state_indices = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    expected_output, expected_state = _reference_step(x, weight, state, state_indices)

    output = causal_conv1d_update(x, state, weight, conv_state_indices=state_indices)

    torch.testing.assert_close(output, expected_output, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(state, expected_state)


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize("state_len", [3, 4], ids=["w-minus-one", "legacy-four"])
def test_padding_state_indices_write_zero_and_do_not_mutate_state(state_len):
    causal_conv1d_update = _load_api()
    torch.manual_seed(5 + state_len)
    rows, slots, channels = 4, 5, 257
    x = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(channels, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(slots, channels, state_len, device="cuda", dtype=torch.bfloat16)
    state_indices = torch.tensor([-1, 3, -1, 1], device="cuda", dtype=torch.int32)
    expected_output, expected_state = _reference_step(
        x,
        weight,
        state,
        state_indices,
        bias=bias,
        activation="silu",
    )

    output = causal_conv1d_update(
        x,
        state,
        weight,
        bias,
        activation="silu",
        conv_state_indices=state_indices,
    )

    torch.testing.assert_close(output, expected_output, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(output[[0, 2]], torch.zeros_like(output[[0, 2]]), rtol=0, atol=0)
    _assert_state_bits_equal(state, expected_state)


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize("state_len", [3, 4], ids=["w-minus-one", "legacy-four"])
@pytest.mark.parametrize("indices", [[0, -1], [-1, 0]], ids=["live-first", "padding-first"])
def test_padding_row_next_to_slot_zero_matches_unpadded_call(state_len, indices):
    # A padding row must not touch slot 0, which a live row of the same launch owns.
    causal_conv1d_update = _load_api()
    torch.manual_seed(11 + state_len)
    slots, channels = 3, 515
    live = indices.index(0)
    x = torch.randn(2, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    initial = torch.randn(slots, channels, state_len, device="cuda", dtype=torch.bfloat16)

    unpadded_state = initial.clone()
    unpadded_output = causal_conv1d_update(
        x[live : live + 1].clone(), unpadded_state, weight, activation="silu", conv_state_indices=torch.tensor([0], device="cuda", dtype=torch.int32)
    )
    padded_state = initial.clone()
    padded_output = causal_conv1d_update(x, padded_state, weight, activation="silu", conv_state_indices=torch.tensor(indices, device="cuda", dtype=torch.int32))

    _assert_state_bits_equal(padded_state, unpadded_state)
    _assert_state_bits_equal(padded_output[live : live + 1], unpadded_output)
    assert torch.equal(padded_output[1 - live], torch.zeros_like(padded_output[1 - live]))


def _paged_state(slots, channels, state_len, channel_last, extra):
    """A per-slot view into a larger cache block, as a paged allocator lays it out."""

    page = channels * state_len + extra
    cache = torch.randn(slots, page, device="cuda", dtype=torch.bfloat16)
    if channel_last:
        state = cache[:, : channels * state_len].view(slots, state_len, channels).transpose(1, 2)
    else:
        state = cache[:, : channels * state_len].view(slots, channels, state_len)
    return cache, state


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize("paged", [False, True], ids=["compact", "paged"])
@pytest.mark.parametrize(
    "state_len,channel_last",
    [(3, True), (3, False), (4, False)],
    ids=["L3-channel-last", "L3-compact", "L4-compact"],
)
def test_null_slot_rows_behave_like_padding(state_len, channel_last, paged):
    # CUDA-graph padding that names a reserved null slot instead of -1.
    causal_conv1d_update = _load_api()
    torch.manual_seed(21 + state_len)
    slots, channels, null_slot = 16, 520, 0
    if paged:
        cache, state = _paged_state(slots, channels, state_len, channel_last, extra=64)
    else:
        cache = None
        state = torch.randn(slots, channels, state_len, device="cuda", dtype=torch.bfloat16)
        if channel_last:
            state = state.transpose(1, 2).contiguous().transpose(1, 2)
    indices = torch.tensor([5, 9, 12, null_slot, null_slot, -1, null_slot], device="cuda", dtype=torch.int32)
    x = torch.randn(indices.numel(), channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    as_padding = torch.where(indices == null_slot, torch.full_like(indices, -1), indices)
    expected_output, expected_state = _reference_step(x, weight, state.contiguous(), as_padding, activation="silu")
    cache_before = None if cache is None else cache.clone()

    output = causal_conv1d_update(x, state, weight, activation="silu", conv_state_indices=indices, null_slot_index=null_slot)

    torch.testing.assert_close(output, expected_output, atol=3e-2, rtol=3e-2)
    assert torch.equal(output[as_padding == -1], torch.zeros_like(output[as_padding == -1]))
    _assert_state_bits_equal(state, expected_state)
    if cache is not None:
        # Bytes between slots belong to the cache owner, never to this op.
        tail = slice(channels * state_len, None)
        _assert_state_bits_equal(cache[:, tail], cache_before[:, tail])


@pytest.mark.L0
@torch.no_grad()
def test_null_slot_and_paged_layout_host_validation():
    causal_conv1d_update = _load_api()
    slots, channels = 4, 256
    x = torch.randn(2, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(slots, channels, 4, device="cuda", dtype=torch.bfloat16)
    indices = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="null_slot_index requires"):
        causal_conv1d_update(x, state, weight, null_slot_index=0)
    with pytest.raises(ValueError, match="null_slot_index must be"):
        causal_conv1d_update(x, state, weight, conv_state_indices=indices, null_slot_index=slots)
    with pytest.raises(TypeError, match="null_slot_index must be an int"):
        causal_conv1d_update(x, state, weight, conv_state_indices=indices, null_slot_index=True)

    # The L=4 kernel moves each channel's state as one 8-byte vector.
    _, misaligned = _paged_state(slots, channels, 4, False, extra=2)
    with pytest.raises(ValueError, match="slot stride"):
        causal_conv1d_update(x, misaligned, weight, conv_state_indices=indices)
    overlapping = torch.randn(slots * channels * 4, device="cuda", dtype=torch.bfloat16).as_strided((slots, channels, 4), (channels * 2, 4, 1))
    with pytest.raises(ValueError, match="slot stride"):
        causal_conv1d_update(x, overlapping, weight, conv_state_indices=indices)


@pytest.mark.L0
def test_null_slot_under_torch_compile_matches_eager():
    causal_conv1d_update = _load_api()
    torch.manual_seed(31)
    slots, channels = 6, 264
    x = torch.randn(4, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    initial = torch.randn(slots, channels, 3, device="cuda", dtype=torch.bfloat16)
    indices = torch.tensor([3, 0, 5, 0], device="cuda", dtype=torch.int32)

    def step(x, state, weight, indices):
        return causal_conv1d_update(x, state, weight, activation="silu", conv_state_indices=indices, null_slot_index=0)

    with torch.no_grad():
        eager_state = initial.clone()
        eager = step(x, eager_state, weight, indices)
        compiled_state = initial.clone()
        compiled = torch.compile(step, fullgraph=True)(x, compiled_state, weight, indices)
    _assert_state_bits_equal(compiled, eager)
    _assert_state_bits_equal(compiled_state, eager_state)


@pytest.mark.L0
@torch.no_grad()
def test_channel_fast_wminus1_state_matches_next_causal_output():
    causal_conv1d_update = _load_api()
    torch.manual_seed(7)
    rows, channels, prefix_len = 3, 259, 11
    prefix = torch.randn(rows, channels, prefix_len, device="cuda", dtype=torch.bfloat16)
    next_x = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(channels, device="cuda", dtype=torch.bfloat16)
    state = prefix[..., -3:].transpose(1, 2).contiguous().transpose(1, 2)
    full_history = torch.cat((prefix, next_x.unsqueeze(-1)), dim=-1)
    expected_window = full_history[..., -4:]
    expected_output = F.silu((expected_window.float() * weight.float().unsqueeze(0)).sum(dim=-1) + bias.float()).to(torch.bfloat16)
    expected_state = full_history[..., -3:]

    output = causal_conv1d_update(next_x, state, weight, bias, activation="silu")

    torch.testing.assert_close(output, expected_output, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(state, expected_state)


@pytest.mark.L0
@torch.no_grad()
def test_public_api_returns_an_ordinary_tensor():
    causal_conv1d_update = _load_api()
    rows, channels = 2, 257
    x = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(rows, channels, 4, device="cuda", dtype=torch.bfloat16)
    expected_output, expected_state = _reference_step(x, weight, state)

    result = causal_conv1d_update(x, state, weight)

    assert type(result) is torch.Tensor
    torch.testing.assert_close(result, expected_output, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(state, expected_state)


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("state_len", [3, 4], ids=["w-minus-one", "legacy-four"])
def test_state_shift_and_append_are_bitwise(state_len, dtype):
    causal_conv1d_update = _load_api()
    torch.manual_seed(2)
    rows, channels = 2, 257
    state_bits = torch.randint(
        -(2**15),
        2**15,
        (rows, channels, state_len),
        device="cuda",
        dtype=torch.int16,
    )
    x_bits = torch.randint(
        -(2**15),
        2**15,
        (rows, channels),
        device="cuda",
        dtype=torch.int16,
    )
    state = state_bits.view(dtype)
    x = x_bits.view(dtype)
    weight = torch.zeros(channels, 4, device="cuda", dtype=dtype)
    expected_bits = torch.cat((state_bits, x_bits.unsqueeze(-1)), dim=-1)[..., -state_len:]

    causal_conv1d_update(x, state, weight)

    torch.testing.assert_close(state.view(torch.int16), expected_bits, rtol=0, atol=0)


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_channel_fast_wminus1_state_shift_and_append_are_bitwise(dtype):
    causal_conv1d_update = _load_api()
    torch.manual_seed(3)
    rows, channels = 2, 257
    backing_bits = torch.randint(
        -(2**15),
        2**15,
        (rows, 3, channels),
        device="cuda",
        dtype=torch.int16,
    )
    state = backing_bits.view(dtype).transpose(1, 2)
    initial_bits = state.contiguous().view(torch.int16)
    x_bits = torch.randint(
        -(2**15),
        2**15,
        (rows, channels),
        device="cuda",
        dtype=torch.int16,
    )
    x = x_bits.view(dtype)
    weight = torch.zeros(channels, 4, device="cuda", dtype=dtype)
    expected_bits = torch.cat((initial_bits, x_bits.unsqueeze(-1)), dim=-1)[..., -3:]

    causal_conv1d_update(x, state, weight)

    torch.testing.assert_close(state.contiguous().view(torch.int16), expected_bits, rtol=0, atol=0)


@pytest.mark.L0
@torch.no_grad()
def test_silu_special_values_and_channel_tail():
    causal_conv1d_update = _load_api()
    values = torch.tensor(
        [
            -float("inf"),
            -100.0,
            -20.0,
            -10.0,
            -1.0,
            -0.0,
            0.0,
            1.0,
            10.0,
            20.0,
            100.0,
            float("inf"),
            float("nan"),
        ],
        device="cuda",
        dtype=torch.float32,
    ).to(torch.bfloat16)
    channels = 257
    x = values.repeat((channels + values.numel() - 1) // values.numel())[:channels]
    x = x.unsqueeze(0)
    state = torch.zeros(1, channels, 3, device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros(channels, 4, device="cuda", dtype=torch.bfloat16)
    weight[:, 3] = 1
    expected = F.silu(x.float()).to(torch.bfloat16)

    output = causal_conv1d_update(x, state, weight, activation="silu")

    finite = torch.isfinite(expected)
    torch.testing.assert_close(output[finite], expected[finite], atol=3e-2, rtol=3e-2)
    infinite = torch.isinf(expected)
    torch.testing.assert_close(output[infinite], expected[infinite], rtol=0, atol=0)
    assert torch.equal(torch.isnan(output), torch.isnan(expected))


@pytest.mark.L0
@torch.no_grad()
def test_silu_and_swish_aliases_are_observably_identical():
    causal_conv1d_update = _load_api()
    torch.manual_seed(13)
    rows, channels = 3, 257
    x = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    initial_state = torch.randn(rows, channels, 3, device="cuda", dtype=torch.bfloat16)
    silu_state = initial_state.clone()
    swish_state = initial_state.clone()

    silu_output = causal_conv1d_update(x, silu_state, weight, activation="silu")
    swish_output = causal_conv1d_update(x, swish_state, weight, activation="swish")

    torch.testing.assert_close(silu_output, swish_output, rtol=0, atol=0)
    _assert_state_bits_equal(silu_state, swish_state)


@pytest.mark.L0
@torch.no_grad()
def test_public_torch_compile_fullgraph_observes_state_mutation():
    causal_conv1d_update = _load_api()
    torch.manual_seed(23)
    rows, channels = 2, 257
    x = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(rows, channels, 4, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    expected_output, expected_state = _reference_step(x, weight, state, activation="silu")

    compiled_update = torch.compile(causal_conv1d_update, fullgraph=True)
    output = compiled_update(x, state, weight, activation="silu")

    torch.testing.assert_close(output, expected_output, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(state, expected_state)


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_public_cuda_graph_capture_and_replay_observe_state_mutation(dtype):
    causal_conv1d_update = _load_api()
    torch.manual_seed(29)
    rows, channels = 2, 257
    x = torch.randn(rows, channels, device="cuda", dtype=dtype)
    weight = torch.randn(channels, 4, device="cuda", dtype=dtype)
    initial_state = torch.randn(rows, channels, 4, device="cuda", dtype=dtype)
    warmup_stream = torch.cuda.Stream()
    with torch.cuda.stream(warmup_stream):
        causal_conv1d_update(x, initial_state.clone(), weight, activation="silu")
    warmup_stream.synchronize()

    state = initial_state.clone()
    expected_output, expected_state = _reference_step(x, weight, initial_state, activation="silu")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_output = causal_conv1d_update(x, state, weight, activation="silu")
    captured_output.fill_(float("nan"))
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()

    tolerance = 1e-3 if dtype == torch.float16 else 3e-2
    torch.testing.assert_close(captured_output, expected_output, atol=tolerance, rtol=tolerance)
    _assert_state_bits_equal(state, expected_state)

    x.neg_()
    expected_output_2, expected_state_2 = _reference_step(x, weight, expected_state, activation="silu")
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured_output, expected_output_2, atol=tolerance, rtol=tolerance)
    _assert_state_bits_equal(state, expected_state_2)


@pytest.mark.L0
@torch.no_grad()
def test_decode_dtype_specialization_with_identical_shapes():
    causal_conv1d_update = _load_api()
    # Narrow arithmetic rounds 2048 + 1 back to 2048 before cancellation.
    for dtype in (torch.bfloat16, torch.float16, torch.bfloat16, torch.float16):
        x = torch.zeros(2, 17, device="cuda", dtype=dtype)
        weight = torch.ones(17, 4, device="cuda", dtype=dtype)
        history = torch.tensor([8, 2048, 1, -2048], device="cuda", dtype=dtype)
        state = history.expand(2, 17, 4).contiguous()

        output = causal_conv1d_update(x, state, weight)

        torch.testing.assert_close(output, torch.ones_like(x), rtol=0, atol=0)
        expected_state = torch.cat((history[1:], history.new_zeros(1))).expand_as(state)
        _assert_state_bits_equal(state, expected_state)


@pytest.mark.L0
@torch.no_grad()
def test_public_call_respects_current_torch_stream():
    causal_conv1d_update = _load_api()
    torch.manual_seed(31)
    rows, channels = 2, 257
    x_real = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16)
    state_real = torch.randn(rows, channels, 4, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    expected_output, expected_state = _reference_step(x_real, weight, state_real)
    causal_conv1d_update(x_real, state_real.clone(), weight)
    torch.cuda.synchronize()

    x = torch.full_like(x_real, float("nan"))
    state = torch.full_like(state_real, float("nan"))
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        torch.cuda._sleep(100_000_000)
        x.copy_(x_real)
        state.copy_(state_real)
        output = causal_conv1d_update(x, state, weight)
    side.synchronize()

    assert not torch.isnan(output).any(), "kernel read poisoned data from another stream"
    torch.testing.assert_close(output, expected_output, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(state, expected_state)


_DEVICE_ASSERT_WORKER = r"""
import os
import sys

import torch
import cudnn

case = sys.argv[1]
source_cudnn = sys.argv[2]
cudnn.__path__.insert(0, source_cudnn)

from cudnn.ops import causal_conv1d_update

torch.manual_seed(17)
rows, channels, slots = 3, 257, 3
x = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16)
weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
state = torch.randn(slots, channels, 4, device="cuda", dtype=torch.bfloat16)
null_slot_index = 0 if case == "duplicate_beside_null_slot" else None

# Warm the same shape and sentinel so the invalid call reuses a compiled plan.
valid_indices = [2, 0, 1] if null_slot_index is not None else [0, 1, 2]
valid_indices = torch.tensor(valid_indices, device="cuda", dtype=torch.int32)
causal_conv1d_update(x, state, weight, conv_state_indices=valid_indices, null_slot_index=null_slot_index)
torch.cuda.synchronize()

invalid_indices = {
    "below_padding": [-2, 1, 2],
    "out_of_range": [0, slots, 1],
    "duplicate": [1, 1, 2],
    "duplicate_beside_null_slot": [2, 0, 2],
}[case]
invalid_indices = torch.tensor(invalid_indices, device="cuda", dtype=torch.int32)

try:
    causal_conv1d_update(x, state, weight, conv_state_indices=invalid_indices, null_slot_index=null_slot_index)
    torch.cuda.synchronize()
except (ValueError, TypeError, NotImplementedError) as error:
    print(f"UNEXPECTED_HOST_REJECTION:{case}:{type(error).__name__}:{error}", flush=True)
    os._exit(8)
except RuntimeError as error:
    print(f"EXPECTED_DEVICE_FAILURE:{case}:{type(error).__name__}:{error}", flush=True)
    os._exit(0)

print(f"MISSING_DEVICE_FAILURE:{case}", flush=True)
os._exit(9)
"""


@pytest.mark.L1
@pytest.mark.parametrize("case", ["below_padding", "out_of_range", "duplicate", "duplicate_beside_null_slot"])
def test_invalid_state_indices_fail_closed_in_fresh_process(case):
    source_cudnn = Path(__file__).resolve().parents[4] / "python" / "cudnn"
    environment = os.environ.copy()
    environment["PYTHONNOUSERSITE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", _DEVICE_ASSERT_WORKER, case, str(source_cudnn)],
        cwd=Path(__file__).resolve().parents[4],
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
    )
    diagnostics = result.stdout + result.stderr
    assert result.returncode == 0, diagnostics
    assert f"EXPECTED_DEVICE_FAILURE:{case}:" in diagnostics, diagnostics


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda x, w, s, i: (x, w[:, :3].contiguous(), s, i), "supports only"),
        (lambda x, w, s, i: (x, w.float(), s, i), "weight must have dtype"),
        (lambda x, w, s, i: (x, w, s[..., :2].contiguous(), i), "L must satisfy"),
        (lambda x, w, s, i: (x, w, s, i[:1]), "must have shape"),
        (
            lambda x, w, s, i: (
                torch.empty_strided(
                    x.shape,
                    (x.shape[1] + 2, 1),
                    device=x.device,
                    dtype=x.dtype,
                ),
                w,
                s,
                i,
            ),
            "16-byte-aligned",
        ),
    ],
)
def test_bad_public_contracts_fail_closed(mutate, match):
    causal_conv1d_update = _load_api()
    rows, channels = 2, 10
    x = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(rows, channels, 4, device="cuda", dtype=torch.bfloat16)
    indices = torch.arange(rows, device="cuda", dtype=torch.int32)
    bad_x, bad_weight, bad_state, bad_indices = mutate(x, weight, state, indices)

    with pytest.raises((TypeError, ValueError, NotImplementedError), match=match):
        causal_conv1d_update(
            bad_x,
            bad_state,
            bad_weight,
            conv_state_indices=bad_indices,
        )
