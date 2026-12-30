# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""L0 GPU correctness for the bulk causal-convolution forward API."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from cuda.bindings import driver as cuda

from causal_conv1d.cutedsl.causal_conv1d_reference import (
    causal_conv1d_bulk_reference,
    causal_conv1d_update_reference,
)

_SUPPORTED_COMPUTE_CAPABILITIES = {
    (8, 0),
    (8, 6),
    (8, 7),
    (8, 9),
    (9, 0),
    (10, 0),
    (10, 3),
    (10, 7),
    (11, 0),
    (12, 0),
    (12, 1),
}


def _is_supported_arch() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() in _SUPPORTED_COMPUTE_CAPABILITIES


pytestmark = [
    pytest.mark.L0,
    pytest.mark.gpu_exclusive,
    pytest.mark.xdist_group(name="gpu_exclusive"),
    pytest.mark.skipif(not _is_supported_arch(), reason="requires a supported SM80-or-newer architecture"),
]


def _load_wrapper():
    try:
        from cudnn.frost.buffers import cutedsl_state, cutedsl_too_old
        from cudnn.causal_conv1d_bulk_sm100 import causal_conv1d_bulk_fwd_wrapper_sm100
    except (ImportError, OSError) as error:
        pytest.skip(f"CuTe DSL dependencies unavailable: {error}")
    installed, version = cutedsl_state()
    if not installed or cutedsl_too_old(version):
        pytest.skip("causal_conv1d_bulk_sm100 requires nvidia-cutlass-dsl>=4.8.0")
    return causal_conv1d_bulk_fwd_wrapper_sm100


def _load_class():
    try:
        from cudnn.frost.buffers import cutedsl_state, cutedsl_too_old
        from cudnn.causal_conv1d_bulk_sm100 import CausalConv1dBulkFwdSm100
    except (ImportError, OSError) as error:
        pytest.skip(f"CuTe DSL dependencies unavailable: {error}")
    installed, version = cutedsl_state()
    if not installed or cutedsl_too_old(version):
        pytest.skip("causal_conv1d_bulk_sm100 requires nvidia-cutlass-dsl>=4.8.0")
    return CausalConv1dBulkFwdSm100


def _assert_state_bits_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)


@torch.no_grad()
def test_dense_channel_tail_without_state_has_stable_outputs():
    from cudnn.api_base import TupleDict

    wrapper = _load_wrapper()
    torch.manual_seed(101)
    x = torch.randn(2, 7, 259, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(259, 4, device="cuda", dtype=torch.bfloat16)
    expected, _ = causal_conv1d_bulk_reference(x, weight)

    result = wrapper(x, weight, output_final_state=False)

    assert isinstance(result, TupleDict)
    assert list(result.keys()) == ["output_tensor", "final_state_tensor"]
    assert result[0] is result["output_tensor"]
    assert result[1] is result["final_state_tensor"]
    torch.testing.assert_close(result["output_tensor"], expected, atol=3e-2, rtol=3e-2)
    assert result["final_state_tensor"].shape == (0,)
    assert result["final_state_tensor"].dtype == torch.bfloat16
    assert result["final_state_tensor"].device == x.device
    assert result["final_state_tensor"].is_contiguous()

    # T is intentionally absent from the wrapper cache key: one symbolic
    # compile must safely serve a different runtime token extent.
    x2 = torch.randn(2, 11, 259, device="cuda", dtype=torch.bfloat16)
    expected2, _ = causal_conv1d_bulk_reference(x2, weight)
    result2 = wrapper(x2, weight, output_final_state=False)
    torch.testing.assert_close(result2["output_tensor"], expected2, atol=3e-2, rtol=3e-2)

    with torch.enable_grad(), pytest.raises(RuntimeError, match="inference-only"):
        wrapper(x.detach().requires_grad_(True), weight)


@torch.no_grad()
@pytest.mark.parametrize("channels,packed", [(264, False), (263, True)])
def test_optional_bias_matches_reference_for_vec8_and_scalar_paths(channels, packed):
    wrapper = _load_wrapper()
    torch.manual_seed(109 + channels)
    x = torch.randn(1, 11, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(channels, device="cuda", dtype=torch.bfloat16)
    cu_seqlens = torch.tensor((0, 3, 11), device="cuda", dtype=torch.int32) if packed else None
    expected, _ = causal_conv1d_bulk_reference(
        x,
        weight,
        bias=bias,
        cu_seqlens=cu_seqlens,
    )

    result = wrapper(
        x,
        weight,
        cu_seqlens_tensor=cu_seqlens,
        bias_tensor=bias,
    )

    torch.testing.assert_close(result["output_tensor"], expected, atol=3e-2, rtol=3e-2)


@torch.no_grad()
def test_dense_class_nonzero_state_final_state_and_decode_recurrence():
    api_class = _load_class()
    torch.manual_seed(102)
    batch, tokens, channels = 2, 3, 257
    x = torch.randn(batch, tokens, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    initial_state = torch.randn(batch, channels, 4, device="cuda", dtype=torch.bfloat16)
    initial_state_before = initial_state.clone()
    expected, expected_final = causal_conv1d_bulk_reference(x, weight, initial_state=initial_state)

    output = torch.empty_like(x)
    final_state = torch.empty_like(initial_state)
    api = api_class(
        sample_x=x,
        sample_weight=weight,
        sample_output=output,
        sample_initial_state=initial_state,
        sample_final_state=final_state,
    )
    assert api.check_support()
    api.compile()
    result = api.execute(
        x_tensor=x,
        weight_tensor=weight,
        output_tensor=output,
        initial_state_tensor=initial_state,
        final_state_tensor=final_state,
    )

    assert list(result.keys()) == ["output_tensor", "final_state_tensor"]
    assert result["output_tensor"] is output
    assert result["final_state_tensor"] is final_state
    torch.testing.assert_close(result["output_tensor"], expected, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(result["final_state_tensor"], expected_final)
    _assert_state_bits_equal(initial_state, initial_state_before)

    # The full-width state needs no repacking before the next decode token.
    next_x = torch.randn(batch, channels, device="cuda", dtype=torch.bfloat16)
    expected_next, expected_after_decode = causal_conv1d_update_reference(next_x, expected_final, weight)
    actual_next, actual_after_decode = causal_conv1d_update_reference(next_x, result["final_state_tensor"], weight)
    torch.testing.assert_close(actual_next, expected_next, atol=0, rtol=0)
    _assert_state_bits_equal(actual_after_decode, expected_after_decode)

    # The combined causal-convolution feature must expose decode through the
    # public semantic operation, not through its private backend package.
    from cudnn.ops import causal_conv1d_update

    decode_state = result["final_state_tensor"].clone()
    decode_output = causal_conv1d_update(next_x, decode_state, weight, activation="silu")
    torch.testing.assert_close(decode_output, expected_next, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(decode_state, expected_after_decode)

    # The preallocated class API revalidates outputs and aliases at execute,
    # rather than trusting the descriptors used for compilation.
    with pytest.raises(ValueError, match="Output T must match X"):
        api.execute(
            x,
            weight,
            torch.empty(batch, tokens + 1, channels, device="cuda", dtype=x.dtype),
            initial_state_tensor=initial_state,
            final_state_tensor=final_state,
        )
    with pytest.raises(TypeError, match="Output dtype mismatch"):
        api.execute(x, weight, output.float(), initial_state_tensor=initial_state, final_state_tensor=final_state)
    with pytest.raises(ValueError, match=r"Output must be.*contiguous"):
        api.execute(
            x,
            weight,
            torch.empty(batch, tokens, channels * 2, device="cuda", dtype=x.dtype)[..., ::2],
            initial_state_tensor=initial_state,
            final_state_tensor=final_state,
        )
    with pytest.raises(ValueError, match="Final state presence must match"):
        api.execute(x, weight, output, initial_state_tensor=initial_state)
    with pytest.raises(ValueError, match="Final state stride mismatch"):
        api.execute(
            x,
            weight,
            output,
            initial_state_tensor=initial_state,
            final_state_tensor=torch.empty(batch, channels, 8, device="cuda", dtype=x.dtype)[..., ::2],
        )
    with pytest.raises(ValueError, match="Output must not overlap"):
        api.execute(x, weight, x, initial_state_tensor=initial_state, final_state_tensor=final_state)
    with pytest.raises(ValueError, match="Final state must not overlap"):
        api.execute(x, weight, output, initial_state_tensor=initial_state, final_state_tensor=initial_state)
    dlpack_output_alias = torch.from_dlpack(x)
    assert dlpack_output_alias.data_ptr() == x.data_ptr()
    with pytest.raises(ValueError, match="Output must not overlap"):
        api.execute(x, weight, dlpack_output_alias, initial_state_tensor=initial_state, final_state_tensor=final_state)
    dlpack_final_alias = torch.from_dlpack(initial_state)
    assert dlpack_final_alias.data_ptr() == initial_state.data_ptr()
    with pytest.raises(ValueError, match="Final state must not overlap"):
        api.execute(x, weight, output, initial_state_tensor=initial_state, final_state_tensor=dlpack_final_alias)
    with torch.enable_grad(), pytest.raises(RuntimeError, match="inference-only"):
        api.execute(x.detach().requires_grad_(True), weight, output, initial_state_tensor=initial_state, final_state_tensor=final_state)


@torch.no_grad()
def test_vec8_dense_initial_and_final_state_match_reference():
    wrapper = _load_wrapper()
    torch.manual_seed(104)
    batch, tokens, channels = 2, 9, 264
    x = torch.randn(batch, tokens, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    initial_state = torch.randn(batch, channels, 4, device="cuda", dtype=torch.bfloat16)
    initial_state_before = initial_state.clone()
    expected, expected_final = causal_conv1d_bulk_reference(x, weight, initial_state=initial_state)

    result = wrapper(
        x,
        weight,
        initial_state_tensor=initial_state,
        output_final_state=True,
    )

    torch.testing.assert_close(result["output_tensor"], expected, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(result["final_state_tensor"], expected_final)
    _assert_state_bits_equal(initial_state, initial_state_before)

    # The vec8 specialization must retain the same symbolic-T cache contract
    # as the scalar fallback, including execution on a caller-owned stream.
    x2 = torch.randn(batch, 13, channels, device="cuda", dtype=torch.bfloat16)
    expected2, expected_final2 = causal_conv1d_bulk_reference(x2, weight, initial_state=initial_state)
    launch_stream = torch.cuda.Stream()
    torch.cuda.current_stream().synchronize()
    result2 = wrapper(
        x2,
        weight,
        initial_state_tensor=initial_state,
        output_final_state=True,
        current_stream=cuda.CUstream(launch_stream.cuda_stream),
    )
    launch_stream.synchronize()
    torch.testing.assert_close(result2["output_tensor"], expected2, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(result2["final_state_tensor"], expected_final2)


@torch.no_grad()
@pytest.mark.parametrize(
    "use_initial_state,output_final_state",
    [(False, True), (True, False)],
)
def test_optional_state_presence_compile_specializations(use_initial_state, output_final_state):
    wrapper = _load_wrapper()
    torch.manual_seed(107 + int(use_initial_state))
    batch, tokens, channels = 2, 5, 264
    x = torch.randn(batch, tokens, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    initial_state = torch.randn(batch, channels, 4, device="cuda", dtype=torch.bfloat16) if use_initial_state else None
    initial_state_before = initial_state.clone() if initial_state is not None else None
    expected, expected_final = causal_conv1d_bulk_reference(x, weight, initial_state=initial_state)

    result = wrapper(
        x,
        weight,
        initial_state_tensor=initial_state,
        output_final_state=output_final_state,
    )

    torch.testing.assert_close(result["output_tensor"], expected, atol=3e-2, rtol=3e-2)
    if output_final_state:
        _assert_state_bits_equal(result["final_state_tensor"], expected_final)
    else:
        assert result["final_state_tensor"].shape == (0,)
    if initial_state is not None:
        _assert_state_bits_equal(initial_state, initial_state_before)


@torch.no_grad()
def test_packed_unequal_sequences_do_not_bleed_across_boundaries():
    wrapper = _load_wrapper()
    torch.manual_seed(103)
    lengths = (17, 2, 14)  # Crosses scalar token tiles and includes T < width.
    channels = 263
    total_tokens = sum(lengths)
    x = torch.randn(1, total_tokens, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    cu_seqlens = torch.tensor((0, 17, 19, 33), device="cuda", dtype=torch.int32)
    initial_state = torch.randn(len(lengths), channels, 4, device="cuda", dtype=torch.bfloat16)
    initial_state_before = initial_state.clone()
    expected, expected_final = causal_conv1d_bulk_reference(
        x,
        weight,
        cu_seqlens=cu_seqlens,
        initial_state=initial_state,
    )

    result = wrapper(
        x,
        weight,
        cu_seqlens_tensor=cu_seqlens,
        initial_state_tensor=initial_state,
        output_final_state=True,
    )

    torch.testing.assert_close(result["output_tensor"], expected, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(result["final_state_tensor"], expected_final)
    _assert_state_bits_equal(initial_state, initial_state_before)

    # The first output of each sequence must depend on its own initial state,
    # never on the token immediately before the packed boundary.
    for sequence, begin in enumerate(cu_seqlens[:-1].tolist()):
        one_token, _ = causal_conv1d_bulk_reference(
            x[:, begin : begin + 1],
            weight,
            initial_state=initial_state[sequence : sequence + 1],
        )
        torch.testing.assert_close(result["output_tensor"][:, begin : begin + 1], one_token, atol=3e-2, rtol=3e-2)

    # Packed N/D/state presence form the compile signature, while total_T and
    # the boundary values remain runtime inputs. Reuse this scalar compiled
    # object at a second legal T with different cross-tile boundaries.
    lengths2 = (8, 1, 12)
    x2 = torch.randn(1, sum(lengths2), channels, device="cuda", dtype=torch.bfloat16)
    cu_seqlens2 = torch.tensor((0, 8, 9, 21), device="cuda", dtype=torch.int32)
    expected2, expected_final2 = causal_conv1d_bulk_reference(
        x2,
        weight,
        cu_seqlens=cu_seqlens2,
        initial_state=initial_state,
    )
    result2 = wrapper(
        x2,
        weight,
        cu_seqlens_tensor=cu_seqlens2,
        initial_state_tensor=initial_state,
        output_final_state=True,
    )
    torch.testing.assert_close(result2["output_tensor"], expected2, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(result2["final_state_tensor"], expected_final2)


@torch.no_grad()
@pytest.mark.parametrize("pass_explicit_handle", [False, True])
def test_side_stream_launch_records_temporary_operand_lifetimes(pass_explicit_handle):
    # A raw CuTe launch is invisible to PyTorch's allocator. Delay a side-stream
    # launch, drop every read operand, then pressure the matching allocation
    # buckets on the default stream. This covers both an explicit handle and
    # current_stream=None while a non-default torch stream is current.
    if not hasattr(torch.cuda, "_sleep"):
        pytest.skip("torch.cuda._sleep is unavailable")

    wrapper = _load_wrapper()
    torch.manual_seed(106)
    batch, tokens, channels = 2, 13, 264
    warm_x = torch.randn(batch, tokens, channels, device="cuda", dtype=torch.bfloat16)
    warm_weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    warm_state = torch.randn(batch, channels, 4, device="cuda", dtype=torch.bfloat16)
    wrapper(warm_x, warm_weight, initial_state_tensor=warm_state, output_final_state=True)
    torch.cuda.synchronize()

    ephemeral_x = torch.randn(batch, tokens, channels, device="cuda", dtype=torch.bfloat16)
    ephemeral_weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    ephemeral_state = torch.randn(batch, channels, 4, device="cuda", dtype=torch.bfloat16)
    expected, expected_final = causal_conv1d_bulk_reference(
        ephemeral_x,
        ephemeral_weight,
        initial_state=ephemeral_state,
    )
    torch.cuda.current_stream().synchronize()

    delayed_stream = torch.cuda.Stream()
    with torch.cuda.stream(delayed_stream):
        torch.cuda._sleep(100_000_000)
        delayed_result = wrapper(
            ephemeral_x,
            ephemeral_weight,
            initial_state_tensor=ephemeral_state,
            output_final_state=True,
            current_stream=cuda.CUstream(delayed_stream.cuda_stream) if pass_explicit_handle else None,
        )

    del ephemeral_x, ephemeral_weight, ephemeral_state
    poison = []
    for _ in range(8):
        poison.extend(
            (
                torch.full((batch, tokens, channels), float("nan"), device="cuda", dtype=torch.bfloat16),
                torch.full((channels, 4), float("nan"), device="cuda", dtype=torch.bfloat16),
                torch.full((batch, channels, 4), float("nan"), device="cuda", dtype=torch.bfloat16),
            )
        )
    delayed_stream.synchronize()
    torch.testing.assert_close(delayed_result["output_tensor"], expected, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(delayed_result["final_state_tensor"], expected_final)


@torch.no_grad()
def test_vec8_packed_short_sequences_match_reference_and_final_state_bits():
    wrapper = _load_wrapper()
    torch.manual_seed(105)
    lengths = (1, 2, 3, 4, 5)
    channels = 264
    x = torch.randn(1, sum(lengths), channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    cu_seqlens = torch.tensor((0, 1, 3, 6, 10, 15), device="cuda", dtype=torch.int32)
    initial_state = torch.randn(len(lengths), channels, 4, device="cuda", dtype=torch.bfloat16)
    initial_state_before = initial_state.clone()
    expected, expected_final = causal_conv1d_bulk_reference(
        x,
        weight,
        cu_seqlens=cu_seqlens,
        initial_state=initial_state,
    )

    result = wrapper(
        x,
        weight,
        cu_seqlens_tensor=cu_seqlens,
        initial_state_tensor=initial_state,
        output_final_state=True,
    )

    torch.testing.assert_close(result["output_tensor"], expected, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(result["final_state_tensor"], expected_final)
    _assert_state_bits_equal(initial_state, initial_state_before)

    # The cached packed plan rebinds to more sequences than tokens; the
    # trailing zero-length sequences carry their initial state through.
    short_x = torch.randn(1, 3, channels, device="cuda", dtype=torch.bfloat16)
    short_cu = torch.tensor((0, 1, 2, 3, 3, 3), device="cuda", dtype=torch.int32)
    short_expected, short_expected_final = causal_conv1d_bulk_reference(short_x, weight, cu_seqlens=short_cu, initial_state=initial_state)
    short_result = wrapper(
        short_x,
        weight,
        cu_seqlens_tensor=short_cu,
        initial_state_tensor=initial_state,
        output_final_state=True,
    )
    torch.testing.assert_close(short_result["output_tensor"], short_expected, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(short_result["final_state_tensor"], short_expected_final)


def _rows_at_a_pitch(values: torch.Tensor, pitch: int):
    """``values[B, T, D]`` as a view of rows that stand ``pitch`` elements apart inside a wider buffer, and that buffer."""

    batch, tokens, channels = values.shape
    slab = torch.randn(batch, tokens, pitch, device=values.device, dtype=values.dtype)
    slab[:, :, :channels] = values
    return slab[:, :, :channels], slab


@torch.no_grad()
@pytest.mark.parametrize("with_state", [True, False], ids=["state", "plain"])
@pytest.mark.parametrize(
    "batch,tokens,channels,pitch,lengths,weight_dtype,with_bias",
    [
        pytest.param(1, 8192, 10240, 16384, None, torch.bfloat16, False, id="dense-8192x10240-pitch16384"),
        pytest.param(2, 9, 264, 272, None, torch.bfloat16, True, id="dense-two-sequences-pitch272-bias"),
        pytest.param(1, 37, 264, 4096, None, torch.float32, False, id="dense-fp32-weight-pitch4096"),
        pytest.param(1, 15, 264, 272, (1, 2, 3, 4, 5), torch.bfloat16, True, id="packed-pitch272-bias"),
        pytest.param(1, 15, 264, 4096, (0, 7, 0, 8), torch.float32, False, id="packed-fp32-weight-pitch4096"),
    ],
)
def test_rows_at_a_pitch_match_their_contiguous_copy_bitwise(monkeypatch, batch, tokens, channels, pitch, lengths, weight_dtype, with_bias, with_state):
    """The vector schedule reads token rows where they stand in a wider buffer: every byte of the output and of the final state
    equals the call on a contiguous copy of the same rows, and the wider buffer is left as it was."""

    wrapper = _load_wrapper()
    api_class = _load_class()

    ran = []
    execute = api_class.execute

    def recording_execute(self, x_tensor, *args, **kwargs):
        ran.append((self.x_row_pitch, x_tensor.data_ptr(), tuple(x_tensor.stride())))
        return execute(self, x_tensor, *args, **kwargs)

    monkeypatch.setattr(api_class, "execute", recording_execute)

    torch.manual_seed(20261228 + pitch + tokens)
    values = torch.randn(batch, tokens, channels, device="cuda", dtype=torch.bfloat16)
    pitched, slab = _rows_at_a_pitch(values, pitch)
    assert tuple(pitched.stride()) == (tokens * pitch, pitch, 1) and not pitched.is_contiguous()
    slab_before = slab.clone()
    weight = torch.randn(channels, 4, device="cuda", dtype=weight_dtype)
    operands = {"output_final_state": with_state}
    if with_bias:
        operands["bias_tensor"] = torch.randn(channels, device="cuda", dtype=torch.bfloat16)
    num_sequences = batch
    if lengths is not None:
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        operands["cu_seqlens_tensor"] = torch.tensor(offsets, device="cuda", dtype=torch.int32)
        num_sequences = len(lengths)
    if with_state:
        operands["initial_state_tensor"] = torch.randn(num_sequences, channels, 4, device="cuda", dtype=torch.bfloat16)

    expected = wrapper(values, weight, **operands)
    result = wrapper(pitched, weight, **operands)

    # Each call ran the object compiled for its own pitch, on the caller's rows: nothing copied the pitched rows on the way in.
    assert ran == [
        (channels, values.data_ptr(), (tokens * channels, channels, 1)),
        (pitch, pitched.data_ptr(), (tokens * pitch, pitch, 1)),
    ]
    assert result["output_tensor"].is_contiguous()
    assert result["output_tensor"].shape == values.shape
    _assert_state_bits_equal(result["output_tensor"], expected["output_tensor"])
    assert result["final_state_tensor"].shape == expected["final_state_tensor"].shape
    _assert_state_bits_equal(result["final_state_tensor"], expected["final_state_tensor"])
    _assert_state_bits_equal(slab, slab_before)


@torch.no_grad()
def test_class_compiled_for_a_row_pitch_serves_that_pitch_only():
    """The row pitch is a fact of the compiled object: it runs the rows of its pitch and turns every other layout away."""

    api_class = _load_class()

    torch.manual_seed(20261229)
    batch, tokens, channels, pitch = 2, 9, 264, 272
    values = torch.randn(batch, tokens, channels, device="cuda", dtype=torch.bfloat16)
    pitched, _ = _rows_at_a_pitch(values, pitch)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    output = torch.empty_like(values)
    expected = torch.empty_like(values)

    api = api_class(sample_x=pitched, sample_weight=weight, sample_output=output)
    assert api.check_support()
    assert api.x_row_pitch == pitch
    api.compile()
    contiguous_api = api_class(sample_x=values, sample_weight=weight, sample_output=expected)
    assert contiguous_api.check_support()
    assert contiguous_api.x_row_pitch == channels
    contiguous_api.compile()

    assert api.execute(x_tensor=pitched, weight_tensor=weight, output_tensor=output)["output_tensor"] is output
    contiguous_api.execute(x_tensor=values, weight_tensor=weight, output_tensor=expected)
    _assert_state_bits_equal(output, expected)

    # A longer run of rows at the same pitch reuses the object.
    more_values = torch.randn(batch, tokens + 4, channels, device="cuda", dtype=torch.bfloat16)
    more_pitched, _ = _rows_at_a_pitch(more_values, pitch)
    more_output = torch.empty_like(more_values)
    more_expected = torch.empty_like(more_values)
    api.execute(x_tensor=more_pitched, weight_tensor=weight, output_tensor=more_output)
    contiguous_api.execute(x_tensor=more_values, weight_tensor=weight, output_tensor=more_expected)
    _assert_state_bits_equal(more_output, more_expected)

    other_pitch, _ = _rows_at_a_pitch(values, pitch + 8)
    for rejected in (values, other_pitch):
        with pytest.raises(ValueError, match="X must keep the compiled row pitch"):
            api.execute(x_tensor=rejected, weight_tensor=weight, output_tensor=output)
    with pytest.raises(ValueError, match=r"X must be.*contiguous"):
        contiguous_api.execute(x_tensor=pitched, weight_tensor=weight, output_tensor=expected)
    pitched_output, _ = _rows_at_a_pitch(values, pitch)
    with pytest.raises(ValueError, match=r"Output must be.*contiguous"):
        api.execute(x_tensor=pitched, weight_tensor=weight, output_tensor=pitched_output)


@torch.no_grad()
def test_lazy_negative_view_of_rows_at_a_pitch_is_turned_away_before_launch():
    """The kernel reads storage, and a lazy negative view (``Tensor.is_neg()``) stores the negation of its values behind the
    layout, the pitch and the alignment of the rows it views: the cached plan of those rows declines it, and the operation
    keeps it off the route."""

    wrapper = _load_wrapper()
    from cudnn._causal_conv1d_arch import uses_vec8_schedule
    from cudnn.ops.causal_conv1d import _can_route_causal_conv1d_bulk, causal_conv1d

    torch.manual_seed(20261230)
    batch, tokens, channels, pitch = 2, 9, 264, 272
    values = torch.randn(batch, tokens, channels, device="cuda", dtype=torch.bfloat16)
    pitched, _ = _rows_at_a_pitch(values, pitch)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    # The scalar schedule declines the pitched layout itself; contiguous rows hold the rule there.
    rows = pitched if uses_vec8_schedule(torch.cuda.get_device_capability(), channels) else values
    negative = torch._neg_view(rows)
    assert negative.is_neg() and negative.data_ptr() == rows.data_ptr() and negative.stride() == rows.stride()

    before = wrapper(rows, weight)["output_tensor"]
    with pytest.raises(ValueError, match="X is a lazy negative view"):
        wrapper(negative, weight)
    with pytest.raises(ValueError, match="Weight is a lazy negative view"):
        wrapper(rows, torch._neg_view(weight))
    _assert_state_bits_equal(wrapper(rows, weight)["output_tensor"], before)

    assert _can_route_causal_conv1d_bulk(rows.transpose(1, 2), weight, None, None, "silu")
    assert not _can_route_causal_conv1d_bulk(negative.transpose(1, 2), weight, None, None, "silu")
    assert not _can_route_causal_conv1d_bulk(rows.transpose(1, 2), torch._neg_view(weight), None, None, "silu")
    with pytest.raises(NotImplementedError, match="cannot execute this stateful causal_conv1d call"):
        causal_conv1d(negative.transpose(1, 2), weight, None, "silu", return_final_states=True)


@torch.no_grad()
def test_zero_tensor_with_the_layout_of_rows_at_a_pitch_is_turned_away_before_launch(monkeypatch):
    """The kernel reads storage, and a zero tensor (``Tensor._is_zerotensor()``) has the layout of rows at a pitch and no
    storage: the cached plan of such rows declines it, the operation keeps it off the route, and a plain call computes on
    the zeros PyTorch hands the library primitive."""

    wrapper = _load_wrapper()
    import cudnn
    import cudnn.causal_conv1d_bulk_sm100.api as api_module
    from cudnn._causal_conv1d_arch import uses_vec8_schedule
    from cudnn.ops.causal_conv1d import _can_route_causal_conv1d_bulk, _get_causal_conv1d_last_route, causal_conv1d

    torch.manual_seed(20261231)
    batch, tokens, channels, pitch = 2, 9, 264, 272
    values = torch.randn(batch, tokens, channels, device="cuda", dtype=torch.bfloat16)
    pitched, _ = _rows_at_a_pitch(values, pitch)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    # The scalar schedule declines the pitched layout itself; contiguous rows hold the rule there.
    rows = pitched if uses_vec8_schedule(torch.cuda.get_device_capability(), channels) else values
    zero = torch._efficientzerotensor((batch, tokens, rows.stride(1)), dtype=torch.bfloat16, device="cuda")[:, :, :channels]
    assert zero._is_zerotensor() and zero.shape == rows.shape and zero.stride() == rows.stride()
    zero_weight = torch._efficientzerotensor((channels, 4), dtype=torch.bfloat16, device="cuda")

    before = wrapper(rows, weight)["output_tensor"]
    # A zero tensor has no storage to launch on. For the two calls that hand one to the cached plan, the plan's kernel is
    # a recorder: a check that is missing then shows as a recorded launch, not as a read of that address on the device.
    plan_key = api_module._cache_key(rows, weight, None, None, None, False)
    assert api_module._cache_key(zero, weight, None, None, None, False) == plan_key
    assert api_module._cache_key(rows, zero_weight, None, None, None, False) == plan_key
    launches = []
    with monkeypatch.context() as recording:
        recording.setattr(api_module._API_CACHE[plan_key], "_compiled_kernel", lambda *operands: launches.append(operands))
        with pytest.raises(ValueError, match="X is a zero tensor"):
            wrapper(zero, weight)
        with pytest.raises(ValueError, match="Weight is a zero tensor"):
            wrapper(rows, zero_weight)
    assert launches == []
    _assert_state_bits_equal(wrapper(rows, weight)["output_tensor"], before)

    assert _can_route_causal_conv1d_bulk(rows.transpose(1, 2), weight, None, None, "silu")
    assert not _can_route_causal_conv1d_bulk(zero.transpose(1, 2), weight, None, None, "silu")
    assert not _can_route_causal_conv1d_bulk(rows.transpose(1, 2), zero_weight, None, None, "silu")
    with pytest.raises(NotImplementedError, match="cannot execute this stateful causal_conv1d call"):
        causal_conv1d(zero.transpose(1, 2), weight, None, "silu", return_final_states=True)

    # A plain call goes to the library primitive, a registered operator, which PyTorch hands materialized zeros: it gives
    # what the same call gives for stored zeros in a layout the route does not take.
    bias = torch.randn(channels, device="cuda", dtype=torch.bfloat16)
    stored_zeros = torch.zeros(batch, channels, tokens, device="cuda", dtype=torch.bfloat16)
    assert not _can_route_causal_conv1d_bulk(stored_zeros, weight, bias, None, "silu")
    if getattr(cudnn, "causal_conv1d_forward", None) is None:
        pytest.skip("the entry and the route turned the zero tensor away; the plain call needs the library primitive's binding")
    semantic = sys.modules["cudnn.ops.causal_conv1d"]
    try:
        with monkeypatch.context() as without_se:
            # ``auto`` would send stored NCW zeros to SE; the reference is the library primitive's result.
            without_se.setattr(semantic, "_try_causal_conv1d_se_dense", lambda *args, **kwargs: None)
            expected = causal_conv1d(stored_zeros, weight, bias, "silu")
    except NotImplementedError as declined:
        pytest.skip(f"the entry and the route turned the zero tensor away; the plain call's library primitive is not served here: {declined}")
    assert _get_causal_conv1d_last_route() == "generic-cudnn"
    actual = causal_conv1d(zero.transpose(1, 2), weight, bias, "silu")
    assert _get_causal_conv1d_last_route() == "generic-cudnn"
    _assert_state_bits_equal(actual, expected)


def _tensor_work_of(call):
    """Names of the tensor operations ``call`` runs that are not views: each allocates, or writes and so launches on the device."""

    from torch.utils._python_dispatch import TorchDispatchMode

    names = []

    class Work(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if not func.is_view:
                names.append(func.name())
            return func(*args, **(kwargs or {}))

    with Work():
        call()
    return names


@pytest.mark.parametrize(
    "mode,batch,tokens,channels,pitch",
    [
        pytest.param("stateful", 1, 8192, 10240, 16384, id="stateful-8192x10240-pitch16384"),
        pytest.param("plain", 2, 9, 264, 272, id="plain-two-sequences-pitch272"),
        pytest.param("stateful", 2, 9, 264, 272, id="stateful-two-sequences-pitch272"),
        pytest.param("packed-stateful", 1, 15, 264, 4096, id="packed-stateful-pitch4096"),
    ],
)
@torch.no_grad()
def test_token_rows_at_a_pitch_run_where_they_stand(monkeypatch, mode, batch, tokens, channels, pitch) -> None:
    """Token rows that stand in a wider buffer take the inference route with no copy before or behind the convolution: every
    byte of the result equals the call on a contiguous copy of the rows, and both calls run the same tensor operations."""

    _load_wrapper()
    import importlib

    from cudnn.ops.causal_conv1d import (
        _get_causal_conv1d_last_route,
        causal_conv1d,
    )

    # The contiguous call checks the native route; ``auto`` would send it to SE.
    semantic = importlib.import_module("cudnn.ops.causal_conv1d")
    monkeypatch.setattr(semantic, "_try_causal_conv1d_se", lambda *args, **kwargs: None)
    monkeypatch.setattr(semantic, "_try_causal_conv1d_se_dense", lambda *args, **kwargs: None)

    generator = torch.Generator(device="cuda").manual_seed(20261228 + pitch + tokens)
    slab = torch.randn((batch, tokens, pitch), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    pitched = slab[:, :, :channels].transpose(1, 2)
    contiguous = slab[:, :, :channels].contiguous().transpose(1, 2)
    assert contiguous.transpose(1, 2).is_contiguous() and not pitched.transpose(1, 2).is_contiguous()
    weight = torch.randn((channels, 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    keywords = {}
    sequences = batch
    if "packed" in mode:
        keywords["cu_seqlens"] = torch.tensor((0, 4, 4, tokens), device="cuda", dtype=torch.int32)
        sequences = 3
    if "stateful" in mode:
        keywords["initial_states"] = torch.randn((sequences, channels, 3), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
        keywords["return_final_states"] = True

    def run(x):
        result = causal_conv1d(x, weight, None, "silu", **keywords)
        assert _get_causal_conv1d_last_route() == "native-inference"
        return result if isinstance(result, tuple) else (result,)

    slab_before = slab.clone()
    expected = run(contiguous)
    actual = run(pitched)

    assert len(actual) == len(expected)
    for name, a, b in zip(("y", "final"), actual, expected):
        assert a.shape == b.shape, name
        assert torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)), name
    assert torch.equal(slab.view(torch.int16), slab_before.view(torch.int16))
    # The backend's own buffer comes back: dense token rows, in the caller's dimension order.
    assert actual[0].transpose(1, 2).is_contiguous()
    # Both plans exist by now, so the two calls differ in nothing but the rows they read.
    assert _tensor_work_of(lambda: run(pitched)) == _tensor_work_of(lambda: run(contiguous))


@torch.no_grad()
@pytest.mark.parametrize("channels", [264, 257], ids=["vec8-or-scalar", "scalar-tail"])
@pytest.mark.parametrize("with_initial_state", [True, False], ids=["initial", "zero-initial"])
@pytest.mark.parametrize(
    "lengths",
    [
        (0, 3, 0, 0, 5, 0),
        (0, 0, 1),
        (2, 0, 0, 0),
        # Empty runs on the eight- and sixteen-token tile boundaries.
        (8, 0, 8, 0, 0, 16, 0, 3),
    ],
    ids=["lead-mid-trail", "leading-only", "trailing-only", "tile-boundaries"],
)
def test_packed_zero_length_sequences_match_reference(lengths, with_initial_state, channels):
    wrapper = _load_wrapper()
    torch.manual_seed(106 + len(lengths))
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    x = torch.randn(1, offsets[-1], channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
    cu_seqlens = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    initial_state = torch.randn(len(lengths), channels, 4, device="cuda", dtype=torch.bfloat16) if with_initial_state else None
    expected, expected_final = causal_conv1d_bulk_reference(x, weight, cu_seqlens=cu_seqlens, initial_state=initial_state)

    result = wrapper(
        x,
        weight,
        cu_seqlens_tensor=cu_seqlens,
        initial_state_tensor=initial_state,
        output_final_state=True,
    )

    torch.testing.assert_close(result["output_tensor"], expected, atol=3e-2, rtol=3e-2)
    _assert_state_bits_equal(result["final_state_tensor"], expected_final)


@pytest.mark.parametrize(
    "case",
    [
        "x-rank",
        "weight-shape",
        "x-dtype",
        "unsupported-weight-dtype",
        "x-stride",
        "x-pitch-not-a-multiple-of-eight",
        "x-pitch-under-the-channel-count",
        "x-batch-axis-off-the-pitch",
        "x-pitched-rows-off-the-16-byte-boundary",
        "weight-stride",
        "packed-batch",
        "cu-too-short",
        "cu-dtype",
        "cu-stride",
        "state-shape",
        "state-dtype",
        "state-stride",
        "cu-device",
    ],
)
def test_invalid_public_contract_is_rejected_before_launch(case):
    wrapper = _load_wrapper()
    x = torch.zeros(1, 4, 8, device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros(8, 4, device="cuda", dtype=torch.bfloat16)
    cu_seqlens = None
    initial_state = None

    if case == "x-rank":
        x = x.squeeze(0)
    elif case == "weight-shape":
        weight = weight[:, :3]
    elif case == "x-dtype":
        x = x.float()
    elif case == "unsupported-weight-dtype":
        weight = weight.half()
    elif case == "x-stride":
        x = torch.empty(1, 8, 4, device="cuda", dtype=x.dtype).transpose(1, 2)
    elif case == "x-pitch-not-a-multiple-of-eight":
        x = torch.zeros(1, 4, 12, device="cuda", dtype=x.dtype)[:, :, :8]
    elif case == "x-pitch-under-the-channel-count":
        x = torch.zeros(1, 20, device="cuda", dtype=x.dtype).as_strided((1, 4, 8), (16, 4, 1))
    elif case == "x-batch-axis-off-the-pitch":
        x = torch.zeros(2, 5, 16, device="cuda", dtype=x.dtype)[:, :4, :8]
    elif case == "x-pitched-rows-off-the-16-byte-boundary":
        x = torch.zeros(1, 4, 16, device="cuda", dtype=x.dtype)[:, :, 1:9]
    elif case == "weight-stride":
        weight = torch.empty(8, 8, device="cuda", dtype=weight.dtype)[:, ::2]
    elif case == "packed-batch":
        x = x.expand(2, -1, -1).contiguous()
        cu_seqlens = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    elif case == "cu-too-short":
        cu_seqlens = torch.empty(0, device="cuda", dtype=torch.int32)
    elif case == "cu-dtype":
        cu_seqlens = torch.tensor([0, 4], device="cuda", dtype=torch.int64)
    elif case == "cu-stride":
        cu_seqlens = torch.tensor([0, -1, 4, -1], device="cuda", dtype=torch.int32)[::2]
    elif case == "state-shape":
        initial_state = torch.zeros(2, 8, 4, device="cuda", dtype=x.dtype)
    elif case == "state-dtype":
        initial_state = torch.zeros(1, 8, 4, device="cuda", dtype=torch.float32)
    elif case == "state-stride":
        initial_state = torch.empty(1, 8, 8, device="cuda", dtype=x.dtype)[:, :, ::2]
    elif case == "cu-device":
        cu_seqlens = torch.tensor([0, 4], device="cpu", dtype=torch.int32)
    else:
        raise AssertionError(f"unhandled case {case}")

    with pytest.raises((TypeError, ValueError, RuntimeError)):
        wrapper(
            x,
            weight,
            cu_seqlens_tensor=cu_seqlens,
            initial_state_tensor=initial_state,
            output_final_state=True,
        )


_DEVICE_ASSERT_WORKER = r"""
import os
import sys

import torch
import cudnn

case = sys.argv[1]
source_cudnn = sys.argv[2]
cudnn.__path__.insert(0, source_cudnn)

from cudnn.causal_conv1d_bulk_sm100 import CausalConv1dBulkFwdSm100

torch.manual_seed(19)
n_channels = 257
x = torch.randn(1, 6, n_channels, device="cuda", dtype=torch.bfloat16)
weight = torch.randn(n_channels, 4, device="cuda", dtype=torch.bfloat16)
output = torch.empty_like(x)
valid_cu = torch.tensor([0, 2, 4, 6], device="cuda", dtype=torch.int32)
api = CausalConv1dBulkFwdSm100(x, weight, output, sample_cu_seqlens=valid_cu)
api.check_support()
api.compile()
api.execute(x, weight, output, cu_seqlens_tensor=valid_cu)
torch.cuda.synchronize()

invalid_cu = {
    "start_nonzero": [1, 2, 4, 6],
    "end_mismatch": [0, 2, 4, 5],
    "non_increasing": [0, 4, 3, 6],
}[case]
invalid_cu = torch.tensor(invalid_cu, device="cuda", dtype=torch.int32)

try:
    api.execute(x, weight, output, cu_seqlens_tensor=invalid_cu)
    torch.cuda.synchronize()
except Exception as error:
    print(f"EXPECTED_DEVICE_FAILURE:{case}:{type(error).__name__}:{error}", flush=True)
    os._exit(0)

print(f"MISSING_DEVICE_FAILURE:{case}", flush=True)
os._exit(9)
"""


@pytest.mark.parametrize("case", ["start_nonzero", "end_mismatch", "non_increasing"])
def test_invalid_cu_seqlens_fail_closed_in_fresh_process(case):
    # A PTX trap poisons its CUDA context, so isolate each metadata class and
    # first prove that the same compiled object accepts valid boundaries.
    _load_class()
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


@torch.no_grad()
@pytest.mark.parametrize(
    "batch,tokens,channels,row_stride,offset,with_bias",
    [
        (1, 512, 512, 640, 64, False),
        (2, 128, 512, 640, 16, True),
        (1, 64, 257, 320, 8, False),
    ],
    ids=["vec8-dense-padded", "vec8-batched-bias-padded", "scalar-padded"],
)
def test_padded_channel_last_forward_matches_contiguous_and_captures_cuda_graph(batch, tokens, channels, row_stride, offset, with_bias):
    api_class = _load_class()
    generator = torch.Generator(device="cuda").manual_seed(20260910)
    parent = torch.randn(batch, tokens, row_stride, device="cuda", dtype=torch.bfloat16, generator=generator)
    x_padded = parent[:, :, offset : offset + channels]
    x_contig = x_padded.contiguous()
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16, generator=generator)
    bias = torch.randn(channels, device="cuda", dtype=torch.bfloat16, generator=generator) if with_bias else None

    out_padded = torch.empty(batch, tokens, channels, device="cuda", dtype=torch.bfloat16)
    out_contig = torch.empty(batch, tokens, channels, device="cuda", dtype=torch.bfloat16)

    api_padded = api_class(x_padded, weight, out_padded, sample_bias=bias)
    assert api_padded.check_support()
    api_padded.compile()
    api_padded.execute(x_padded, weight, out_padded, bias_tensor=bias)

    api_contig = api_class(x_contig, weight, out_contig, sample_bias=bias)
    assert api_contig.check_support()
    api_contig.compile()
    api_contig.execute(x_contig, weight, out_contig, bias_tensor=bias)

    expected, _ = causal_conv1d_bulk_reference(x_contig, weight, bias=bias)
    torch.testing.assert_close(out_padded, out_contig, atol=0, rtol=0)
    torch.testing.assert_close(out_padded, expected, atol=3e-2, rtol=3e-2)

    # Verify sync-free CUDA graph capture and changed-input replay on the padded view.
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        api_padded.execute(x_padded, weight, out_padded, bias_tensor=bias)
    torch.cuda.current_stream().wait_stream(capture_stream)

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=capture_stream):
            previous_sync_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                api_padded.execute(x_padded, weight, out_padded, bias_tensor=bias)
            finally:
                torch.cuda.set_sync_debug_mode(previous_sync_mode)

        parent.normal_(generator=generator)
        out_padded.zero_()
        graph.replay()
        expected_replay, _ = causal_conv1d_bulk_reference(x_padded.contiguous(), weight, bias=bias)
        torch.testing.assert_close(out_padded, expected_replay, atol=3e-2, rtol=3e-2)
    finally:
        graph.reset()


@torch.no_grad()
def test_pipelined_vec8_forward_handles_more_than_65535_token_tiles():
    api_class = _load_class()
    batch, tokens, channels = 128, 32768, 8  # 128 * (32768 / 64) == 65536 token tiles (> grid.y limit)
    generator = torch.Generator(device="cuda").manual_seed(20260914)
    x = torch.randn(batch, tokens, channels, device="cuda", dtype=torch.bfloat16, generator=generator)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16, generator=generator)
    output = torch.empty_like(x)

    api = api_class(x, weight, output)
    assert api.check_support()
    api.compile()
    api.execute(x, weight, output)

    # Spot-check boundary sequences (first and last, past tile 65535) against reference.
    for seq_idx in (0, batch - 1):
        expected, _ = causal_conv1d_bulk_reference(x[seq_idx : seq_idx + 1], weight)
        torch.testing.assert_close(output[seq_idx : seq_idx + 1], expected, atol=3e-2, rtol=3e-2)
