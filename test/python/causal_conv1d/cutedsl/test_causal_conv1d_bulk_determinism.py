# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Packed BF16 width-four causal convolution determinism, including zero-length sequences.

Forward: output and W-1 final state. Backward under ``torch.use_deterministic_algorithms``
(bias-free): dX, dWeight and dInitialState. dWeight reduces over every sequence, so it is
replayed but not compared across batch compositions.
"""

import pytest
import torch
from causal_conv1d_reference import causal_conv1d_bulk_reference
from determinism_utils import assert_bitwise, assert_golden, assert_replays


def _require_native_route(monkeypatch):
    try:
        from cudnn._causal_conv1d_arch import is_functional_arch
        from cudnn.frost.buffers import cutedsl_state, cutedsl_too_old
    except (ImportError, OSError) as error:
        pytest.skip(f"CuTe DSL dependencies unavailable: {error}")
    else:
        installed, version = cutedsl_state()
        if not installed or cutedsl_too_old(version):
            pytest.skip("causal_conv1d requires nvidia-cutlass-dsl>=4.8.0")
        capability = torch.cuda.get_device_capability()
        if not is_functional_arch(capability):
            pytest.skip(f"unsupported compute capability {capability}")
    # These cases cover the native kernels; ``auto`` would send inference to SE.
    import importlib

    semantic = importlib.import_module("cudnn.ops.causal_conv1d")
    monkeypatch.setattr(semantic, "_se_admits", lambda *args, **kwargs: False)


pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
]

# Leading, middle and trailing empty sequences around ragged lengths that cross
# the eight- and sixteen-token tiles.
_LENGTHS = (0, 37, 0, 0, 300, 5, 0, 1, 64, 0)
_TARGET = 4


def _operands(lengths, channels, seed=2026):
    # Generate on CPU so the case data do not depend on the GPU's SM count.
    generator = torch.Generator().manual_seed(seed)
    tokens = sum(lengths)

    def draw(*shape):
        return (torch.randn(shape, generator=generator) * 0.25).to(device="cuda", dtype=torch.bfloat16)

    return {
        "x": draw(1, tokens, channels),
        "weight": draw(channels, 4),
        "initial": draw(len(lengths), channels, 3),
        "dy": draw(1, tokens, channels),
        "d_final": draw(len(lengths), channels, 3),
    }


def _offsets(lengths):
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    return offsets


def _run(operands, lengths, *, backward):
    from cudnn.ops.causal_conv1d import _get_causal_conv1d_last_route, causal_conv1d

    cu_seqlens = torch.tensor(_offsets(lengths), device="cuda", dtype=torch.int32)
    x_btd = operands["x"].clone().requires_grad_(backward)
    weight = operands["weight"].clone().requires_grad_(backward)
    initial = operands["initial"].transpose(1, 2).contiguous().transpose(1, 2).requires_grad_(backward)
    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with torch.set_grad_enabled(backward):
            output, final = causal_conv1d(
                x_btd.transpose(1, 2),
                weight,
                None,
                "silu",
                cu_seqlens=cu_seqlens,
                initial_states=initial,
                return_final_states=True,
            )
            assert _get_causal_conv1d_last_route() == ("native-autograd" if backward else "native-inference")
            result = {"output": output.transpose(1, 2), "final": final}
            if backward:
                torch.autograd.backward((output, final), (operands["dy"].transpose(1, 2), operands["d_final"]))
                result.update(dx=x_btd.grad, dweight=weight.grad, dinitial=initial.grad)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn_only)
    return {name: tensor.detach() for name, tensor in result.items()}


def _check_reference(actual, operands, lengths, *, backward):
    cu_seqlens = torch.tensor(_offsets(lengths), device="cuda", dtype=torch.int32)
    x = operands["x"].float().requires_grad_(backward)
    weight = operands["weight"].float().requires_grad_(backward)
    initial = operands["initial"].float().requires_grad_(backward)
    full_initial = torch.cat((torch.zeros_like(initial[..., :1]), initial), dim=-1)
    with torch.set_grad_enabled(backward):
        output, full_final = causal_conv1d_bulk_reference(x, weight, cu_seqlens=cu_seqlens, initial_state=full_initial)
    torch.testing.assert_close(actual["output"].float(), output, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(actual["final"].float(), full_final[..., 1:], atol=0, rtol=0)
    if backward:
        d_full_final = torch.cat((torch.zeros_like(operands["d_final"][..., :1]), operands["d_final"]), dim=-1).float()
        torch.autograd.backward((output, full_final), (operands["dy"].float(), d_full_final))
        torch.testing.assert_close(actual["dx"].float(), x.grad, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(actual["dweight"].float(), weight.grad, atol=2e-1, rtol=5e-2)
        torch.testing.assert_close(actual["dinitial"].float(), initial.grad, atol=5e-2, rtol=5e-2)


def _sequence_view(result, lengths, index):
    begin = _offsets(lengths)[index]
    end = begin + lengths[index]
    view = {"output": result["output"][:, begin:end], "final": result["final"][index]}
    if "dx" in result:
        view.update(dx=result["dx"][:, begin:end], dinitial=result["dinitial"][index])
    return view


def _repack(operands, lengths, order, *, negate_neighbors=False, target=None):
    """Select sequences in ``order``, keeping each one's tokens, state and upstream gradients."""

    offsets = _offsets(lengths)
    packed = {}
    for name in ("x", "dy"):
        pieces = [operands[name][:, offsets[i] : offsets[i + 1]] for i in order]
        if negate_neighbors:
            pieces = [piece if i == target else -piece for piece, i in zip(pieces, order)]
        packed[name] = torch.cat(pieces, dim=1)
    for name in ("initial", "d_final"):
        rows = operands[name][list(order)]
        if negate_neighbors:
            rows = torch.stack([row if i == target else -row for row, i in zip(rows, order)])
        packed[name] = rows
    packed["weight"] = operands["weight"]
    return packed, tuple(lengths[i] for i in order)


@pytest.mark.parametrize("backward", [False, True], ids=["fprop-bf16", "bprop-bf16"])
@pytest.mark.parametrize("channels", [264, 257], ids=["D264", "D257-tail"])
def test_packed_zero_length_replay_and_batch_invariance(backward, channels, monkeypatch):
    _require_native_route(monkeypatch)
    operands = _operands(_LENGTHS, channels)
    before = {name: tensor.clone() for name, tensor in operands.items()}

    repeated = assert_replays(lambda: _run(operands, _LENGTHS, backward=backward))
    _check_reference(repeated, operands, _LENGTHS, backward=backward)
    assert_bitwise(operands, before, "read-only operands")
    target = _sequence_view(repeated, _LENGTHS, _TARGET)

    def check(order, label, which=_TARGET, **kwargs):
        packed, lengths = _repack(operands, _LENGTHS, order, target=which, **kwargs)
        result = _run(packed, lengths, backward=backward)
        expected = target if which == _TARGET else _sequence_view(repeated, _LENGTHS, which)
        assert_bitwise(_sequence_view(result, lengths, order.index(which)), expected, label)

    everyone = tuple(range(len(_LENGTHS)))
    check((_TARGET,), "alone")
    check(tuple(reversed(everyone)), "reordered")
    check(everyone, "changed neighbors", negate_neighbors=True)
    check((0, 2, _TARGET, 3, 9), "only empty neighbors")
    # Every empty sequence carries its own initial state through, in any position.
    for index, length in enumerate(_LENGTHS):
        if length == 0:
            check((index,) + tuple(i for i in everyone if i != index), f"empty {index} moved first", which=index)


@pytest.mark.parametrize("backward", [False, True], ids=["fprop-bf16", "bprop-bf16"])
def test_packed_zero_length_golden(backward, monkeypatch):
    _require_native_route(monkeypatch)
    lengths = (0, 3, 0, 2)
    operands = _operands(lengths, 16, seed=7)
    actual = assert_replays(lambda: _run(operands, lengths, backward=backward))
    _check_reference(actual, operands, lengths, backward=backward)
    direction = "bprop" if backward else "fprop"
    assert_golden(f"causal_conv1d_packed_zero_length_bf16_{direction}", operands, actual)
