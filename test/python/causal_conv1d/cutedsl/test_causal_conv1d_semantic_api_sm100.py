# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""L1 GPU correctness for the model-facing causal-conv state adapter."""

from __future__ import annotations

import pytest
import torch
import torch.utils.checkpoint
from causal_conv1d.cutedsl.causal_conv1d_reference import causal_conv1d_bulk_reference

pytestmark = [
    pytest.mark.L1,
    pytest.mark.gpu_exclusive,
    pytest.mark.xdist_group(name="gpu_exclusive"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
]


def _require_native_route() -> None:
    try:
        from cudnn._causal_conv1d_arch import is_functional_arch
        from cudnn.frost.buffers import cutedsl_state, cutedsl_too_old
    except (ImportError, OSError) as error:
        pytest.skip(f"CuTe DSL dependencies unavailable: {error}")
    installed, version = cutedsl_state()
    if not installed or cutedsl_too_old(version):
        pytest.skip("causal_conv1d state requires nvidia-cutlass-dsl>=4.8.0")
    capability = torch.cuda.get_device_capability()
    if not is_functional_arch(capability):
        pytest.skip(f"unsupported compute capability {capability}")


def test_glm_mixed_fp32_weight_contract_matches_fp32_oracle() -> None:
    """Keep the exact GLM D=24576 parameter and gradient dtypes native."""

    _require_native_route()
    from cudnn.ops.causal_conv1d import (
        _get_causal_conv1d_last_route,
        causal_conv1d,
    )

    generator = torch.Generator(device="cuda").manual_seed(20260903)
    batch, tokens, channels = 1, 16, 24576
    x_btd = (
        torch.randn(
            (batch, tokens, channels),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.25
    ).requires_grad_()
    weight = (
        torch.randn(
            (channels, 4),
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )
        * 0.25
    ).requires_grad_()
    dy_btd = (
        torch.randn(
            x_btd.shape,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.25
    )

    reference_x = x_btd.detach().float().requires_grad_()
    reference_weight = weight.detach().requires_grad_()
    expected_btd, _ = causal_conv1d_bulk_reference(
        reference_x,
        reference_weight,
    )
    expected_btd.backward(dy_btd.float())

    actual = causal_conv1d(
        x_btd.transpose(1, 2),
        weight,
        activation="silu",
    )
    assert _get_causal_conv1d_last_route() == "native-autograd"
    actual.backward(dy_btd.transpose(1, 2))

    assert actual.dtype == torch.bfloat16
    assert x_btd.grad.dtype == torch.bfloat16
    assert weight.grad.dtype == torch.float32
    torch.testing.assert_close(actual.float(), expected_btd.transpose(1, 2), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(x_btd.grad.float(), reference_x.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(weight.grad, reference_weight.grad, atol=1e-1, rtol=5e-2)


@pytest.mark.parametrize(
    "packed_offsets",
    [None, (0, 1, 3, 6), (0, 0, 1, 1, 3, 6, 6)],
    ids=("dense", "packed", "packed-zero-length"),
)
def test_public_w_minus_one_state_matches_oracle_and_initial_gradient(
    packed_offsets: tuple[int, ...] | None,
) -> None:
    """Exercise public state shape, output/final values, and dInitial mapping."""

    _require_native_route()
    from cudnn.ops.causal_conv1d import (
        _get_causal_conv1d_last_route,
        causal_conv1d,
    )

    packed = packed_offsets is not None
    generator = torch.Generator(device="cuda").manual_seed(20260902 + int(packed))
    batch, tokens, channels = (1, 6, 8) if packed else (2, 5, 8)
    offsets = packed_offsets
    num_sequences = len(offsets) - 1 if offsets is not None else batch
    cu_seqlens = None if offsets is None else torch.tensor(offsets, device="cuda", dtype=torch.int32)

    x_btd = (
        torch.randn(
            (batch, tokens, channels),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.25
    ).requires_grad_()
    public_x = x_btd.transpose(1, 2)
    weight = (torch.randn((channels, 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    bias = (torch.randn(channels, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    initial_backing = torch.randn(
        (num_sequences, 3, channels),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    initial_states = (initial_backing * 0.25).transpose(1, 2).detach().requires_grad_()
    final_states_out = torch.empty(
        (num_sequences, 3, channels),
        device="cuda",
        dtype=torch.bfloat16,
    ).transpose(1, 2)
    dy_btd = torch.randn(x_btd.shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    d_final_states = (
        torch.randn(
            initial_states.shape,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.25
    )

    reference_x = x_btd.detach().float().requires_grad_()
    reference_weight = weight.detach().float().requires_grad_()
    reference_bias = bias.detach().float().requires_grad_()
    reference_initial_states = initial_states.detach().float().requires_grad_()
    reference_full_state = torch.cat(
        (torch.zeros_like(reference_initial_states[..., :1]), reference_initial_states),
        dim=-1,
    )
    expected_btd, expected_full_final = causal_conv1d_bulk_reference(
        reference_x,
        reference_weight,
        bias=reference_bias,
        cu_seqlens=cu_seqlens,
        initial_state=reference_full_state,
    )
    expected_final_states = expected_full_final[..., 1:]
    d_full_final = torch.cat(
        (torch.zeros_like(d_final_states[..., :1]), d_final_states),
        dim=-1,
    )
    torch.autograd.backward(
        (expected_btd, expected_full_final),
        (dy_btd.float(), d_full_final.float()),
    )

    actual, actual_final_states = causal_conv1d(
        public_x,
        weight,
        bias,
        "silu",
        cu_seqlens=cu_seqlens,
        initial_states=initial_states,
        return_final_states=True,
        final_states_out=final_states_out,
    )
    assert _get_causal_conv1d_last_route() == "native-autograd"
    torch.autograd.backward(
        (actual, actual_final_states),
        (dy_btd.transpose(1, 2), d_final_states),
    )

    assert actual.shape == public_x.shape
    assert actual.stride() == public_x.stride()
    assert actual_final_states is final_states_out
    assert actual_final_states.shape == (num_sequences, channels, 3)
    torch.testing.assert_close(actual.float(), expected_btd.transpose(1, 2), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(actual_final_states.float(), expected_final_states, atol=0, rtol=0)
    torch.testing.assert_close(initial_states.grad.float(), reference_initial_states.grad, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("requires_grad", [False, True], ids=("inference", "autograd"))
def test_public_all_empty_pack_declines(requires_grad: bool) -> None:
    """Zero-length sequences are supported, but the pack still needs one token."""

    _require_native_route()
    from cudnn.ops.causal_conv1d import causal_conv1d

    channels = 8
    x = torch.zeros((1, channels, 0), device="cuda", dtype=torch.bfloat16, requires_grad=requires_grad)
    weight = torch.zeros((channels, 4), device="cuda", dtype=torch.bfloat16, requires_grad=requires_grad)
    cu_seqlens = torch.zeros(3, device="cuda", dtype=torch.int32)
    initial_states = torch.zeros((2, channels, 3), device="cuda", dtype=torch.bfloat16)

    with pytest.raises(NotImplementedError):
        causal_conv1d(x, weight, activation="silu", cu_seqlens=cu_seqlens, initial_states=initial_states, return_final_states=True)


def test_public_inference_separates_bf16_and_fp32_weight_plans() -> None:
    """A same-shape FP32 call must not reuse the preceding BF16 plan."""

    _require_native_route()
    from cudnn.ops.causal_conv1d import (
        _get_causal_conv1d_last_route,
        causal_conv1d,
    )

    generator = torch.Generator(device="cuda").manual_seed(20260904)
    x_btd = torch.randn((1, 8, 16), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    weight_bf16 = torch.randn((16, 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    weight_fp32 = torch.randn((16, 4), device="cuda", dtype=torch.float32, generator=generator) * 0.25

    expected_bf16, _ = causal_conv1d_bulk_reference(x_btd, weight_bf16)
    expected_fp32, _ = causal_conv1d_bulk_reference(x_btd, weight_fp32)

    with torch.no_grad():
        actual_bf16 = causal_conv1d(x_btd.transpose(1, 2), weight_bf16, activation="silu")
        assert _get_causal_conv1d_last_route() == "native-inference"
        actual_fp32 = causal_conv1d(x_btd.transpose(1, 2), weight_fp32, activation="silu")
        assert _get_causal_conv1d_last_route() == "native-inference"

    torch.testing.assert_close(actual_bf16.float(), expected_bf16.transpose(1, 2).float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(actual_fp32.float(), expected_fp32.transpose(1, 2).float(), atol=3e-2, rtol=3e-2)


def test_public_packed_bias_backward_under_nonreentrant_checkpoint() -> None:
    """Optional saved inputs must share checkpoint's one unpack operation."""

    _require_native_route()
    from cudnn.ops.causal_conv1d import causal_conv1d

    generator = torch.Generator(device="cuda").manual_seed(20260907)
    x = torch.randn((1, 8, 16), device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_()
    weight = torch.randn((16, 4), device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_()
    bias = torch.randn((16,), device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_()
    cu_seqlens = torch.tensor([0, 3, 8], device="cuda", dtype=torch.int32)

    def forward(x_value, weight_value, bias_value):
        return causal_conv1d(
            x_value.transpose(1, 2),
            weight_value,
            bias_value,
            "silu",
            cu_seqlens=cu_seqlens,
        )

    output = torch.utils.checkpoint.checkpoint(
        forward,
        x,
        weight,
        bias,
        use_reentrant=False,
    )
    output.float().square().mean().backward()
    assert x.grad is not None
    assert weight.grad is not None
    assert bias.grad is not None


@pytest.mark.parametrize(
    "batch,channels,tokens,offsets",
    [(2, 264, 1, None), (2, 1, 17, None), (1, 264, 1, (0, 1))],
    ids=("dense_t1", "dense_d1", "packed_one_token"),
)
def test_row_major_input_with_a_size_one_dim_takes_the_native_route(batch, channels, tokens, offsets) -> None:
    """A row-major ``[B, D, T]`` input is contiguous in its ``[B, T, D]`` transpose when ``T == 1`` or ``D == 1``, so the route
    admits it, but that transpose carries a free stride on the size-1 dim.  It must run, and match the same values passed
    through the channel-last allocation bitwise (output, final state and every gradient)."""

    _require_native_route()
    from cudnn.ops.causal_conv1d import (
        _get_causal_conv1d_last_route,
        causal_conv1d,
    )

    generator = torch.Generator(device="cuda").manual_seed(20261101 + channels + tokens)
    num_sequences = len(offsets) - 1 if offsets is not None else batch
    cu_seqlens = None if offsets is None else torch.tensor(offsets, device="cuda", dtype=torch.int32)
    values = torch.randn((batch, tokens, channels), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    weight0 = torch.randn((channels, 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    bias0 = torch.randn(channels, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    initial0 = torch.randn((num_sequences, channels, 3), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    dy_values = torch.randn((batch, tokens, channels), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    d_final = torch.randn((num_sequences, channels, 3), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25

    results = {}
    for layout in ("channel_last", "row_major"):
        if layout == "channel_last":
            x = values.clone().transpose(1, 2)
            dy = dy_values.clone().transpose(1, 2)
        else:
            x = values.transpose(1, 2).clone(memory_format=torch.contiguous_format)
            dy = dy_values.transpose(1, 2).clone(memory_format=torch.contiguous_format)
            assert x.stride() != values.clone().transpose(1, 2).stride(), "the layouts must differ in stride"
        x.requires_grad_()
        weight = weight0.clone().requires_grad_()
        bias = bias0.clone().requires_grad_()
        initial = initial0.clone().requires_grad_()
        y, final = causal_conv1d(x, weight, bias, "silu", cu_seqlens=cu_seqlens, initial_states=initial, return_final_states=True)
        assert _get_causal_conv1d_last_route() == "native-autograd"
        torch.autograd.backward((y, final), (dy, d_final))
        results[layout] = [t.contiguous() for t in (y.detach(), final.detach(), x.grad, weight.grad, bias.grad, initial.grad)]

    for name, a, b in zip(("y", "final", "dx", "dweight", "dbias", "dinitial"), results["channel_last"], results["row_major"]):
        if name in ("dweight", "dbias"):  # FP32 atomics outside deterministic mode
            torch.testing.assert_close(b, a, atol=1e-2, rtol=1e-2)
        else:
            assert torch.equal(a, b), name


@pytest.mark.L0
@pytest.mark.parametrize("deterministic", [False, True], ids=("atomic", "deterministic"))
def test_packed_sequence_count_reuses_one_plan(monkeypatch, deterministic: bool) -> None:
    """Packed N varies per microbatch at fixed total_T; one fwd and one bwd plan serve every N.

    Each shared-plan result must also equal a plan compiled for that exact N.
    """

    _require_native_route()
    import importlib

    from cudnn.causal_conv1d_bulk_sm100 import api as forward_api

    # ``cudnn.ops`` re-exports the function under the module's name.
    semantic = importlib.import_module("cudnn.ops.causal_conv1d")

    compiles = {"forward": 0, "training": 0}
    compile_training = semantic._compile_causal_conv1d_training_backend
    compile_forward = forward_api.CausalConv1dBulkFwdSm100.compile

    def count_training(*args, **kwargs):
        compiles["training"] += 1
        return compile_training(*args, **kwargs)

    def count_forward(self):
        if self._compiled_kernel is None:
            compiles["forward"] += 1
        return compile_forward(self)

    monkeypatch.setattr(semantic, "_compile_causal_conv1d_training_backend", count_training)
    monkeypatch.setattr(forward_api.CausalConv1dBulkFwdSm100, "compile", count_forward)
    monkeypatch.setattr(semantic, "_CAUSAL_CONV1D_TRAINING_CACHE", type(semantic._CAUSAL_CONV1D_TRAINING_CACHE)())
    monkeypatch.setattr(forward_api, "_API_CACHE", type(forward_api._API_CACHE)())
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: deterministic)

    generator = torch.Generator(device="cuda").manual_seed(20261119 + int(deterministic))
    tokens, channels = 517, 264
    offsets_by_count = {
        1: (0, tokens),
        3: (0, 5, 300, tokens),
        7: (0, 1, 2, 3, 130, 131, 400, tokens),
        40: tuple(range(0, 40 * 3, 3)) + (tokens,),
    }
    weight0 = torch.randn((channels, 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    bias0 = None if deterministic else torch.randn(channels, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25

    def run(offsets, x0, dy0, initial0, d_final):
        cu_seqlens = torch.tensor(offsets, device="cuda", dtype=torch.int32)
        x = x0.clone().transpose(1, 2).requires_grad_()
        weight = weight0.clone().requires_grad_()
        bias = None if bias0 is None else bias0.clone().requires_grad_()
        initial = initial0.clone().requires_grad_()
        y, final = semantic.causal_conv1d(x, weight, bias, "silu", cu_seqlens=cu_seqlens, initial_states=initial, return_final_states=True)
        torch.autograd.backward((y, final), (dy0.transpose(1, 2), d_final))
        return [t.contiguous() for t in (y.detach(), final.detach(), x.grad, weight.grad, initial.grad)]

    cases = {}
    for count, offsets in offsets_by_count.items():
        x0 = torch.randn((1, tokens, channels), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
        dy0 = torch.randn((1, tokens, channels), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
        initial0 = torch.randn((count, channels, 3), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
        d_final = torch.randn((count, channels, 3), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
        cases[count] = (offsets, x0, dy0, initial0, d_final)

    shared = {count: run(*case) for count, case in cases.items()}
    assert compiles == {"forward": 1, "training": 1}

    for count, case in cases.items():
        semantic._CAUSAL_CONV1D_TRAINING_CACHE.clear()
        forward_api._API_CACHE.clear()
        exact = run(*case)
        for name, a, b in zip(("y", "final", "dx", "dweight", "dinitial"), shared[count], exact):
            if name == "dweight" and not deterministic:  # FP32 atomics
                torch.testing.assert_close(a, b, atol=1e-2, rtol=1e-2)
            else:
                assert torch.equal(a, b), (count, name)

        offsets, x0, dy0, initial0, d_final = case
        cu_seqlens = torch.tensor(offsets, device="cuda", dtype=torch.int32)
        reference_x = x0.float().requires_grad_()
        reference_initial = initial0.float().requires_grad_()
        expected, expected_full_final = causal_conv1d_bulk_reference(
            reference_x,
            weight0.float(),
            bias=None if bias0 is None else bias0.float(),
            cu_seqlens=cu_seqlens,
            initial_state=torch.cat((torch.zeros_like(reference_initial[..., :1]), reference_initial), dim=-1),
        )
        torch.autograd.backward(
            (expected, expected_full_final),
            (dy0.float(), torch.cat((torch.zeros_like(d_final[..., :1]), d_final), dim=-1).float()),
        )
        y, final, dx, _, dinitial = shared[count]
        torch.testing.assert_close(y.transpose(1, 2).float(), expected, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(final.float(), expected_full_final[..., 1:], atol=0, rtol=0)
        torch.testing.assert_close(dx.transpose(1, 2).float(), reference_x.grad, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(dinitial.float(), reference_initial.grad, atol=5e-2, rtol=5e-2)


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


@pytest.mark.L0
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
def test_token_rows_at_a_pitch_run_where_they_stand(mode, batch, tokens, channels, pitch) -> None:
    """Token rows that stand in a wider buffer take the inference route with no copy before or behind the convolution: every
    byte of the result equals the call on a contiguous copy of the rows, and both calls run the same tensor operations."""

    _require_native_route()
    from cudnn._causal_conv1d_arch import uses_vec8_schedule
    from cudnn.ops.causal_conv1d import (
        _can_route_causal_conv1d_bulk,
        _get_causal_conv1d_last_route,
        causal_conv1d,
    )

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

    if not uses_vec8_schedule(torch.cuda.get_device_capability(), channels):
        assert not _can_route_causal_conv1d_bulk(pitched, weight, None, keywords.get("cu_seqlens"), "silu")
        return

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
