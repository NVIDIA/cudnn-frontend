# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 CUDA KDA: state-gradient precision, steep decay and byte stability.

Q/K/V and their gradients are BF16; gates, beta and states are FP32. Pin the
CUDA provider so a fallback cannot pass these precision and steep-decay checks.
"""

import pytest
import torch

from cudnn.linear_attention import kimi_delta_attention
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from linear_attention.determinism import check_reference, pack, sequences, split
from linear_attention.hopper.test_kda_sm90_cuda import ENGINE, requires_hopper
from linear_attention.reference_kda import kda_reference, rms_ratio

pytestmark = [pytest.mark.L0, requires_hopper]
LEAVES = ("q", "k", "v", "g", "beta", "initial_state")
STEEP_BWD_TOL = 0.08


def _steep_samples(lengths, heads, seed=20261220):
    """CPU-seeded, normalized KDA inputs with fixed non-zero state and upstream gradients."""
    samples = sequences("kda", lengths, heads=heads, key_dim=128, value_dim=128, seed=seed)
    for sample in samples:
        sample["q"] = torch.nn.functional.normalize(sample["q"].float(), dim=-1).bfloat16()
        sample["k"] = torch.nn.functional.normalize(sample["k"].float(), dim=-1).bfloat16()
        sample["g"].fill_(-16.0)
        sample["beta"].fill_(0.5)
    return samples


def _check_steep_value(got, want, label):
    got = got.detach().cpu()
    assert torch.isfinite(got).all(), f"{label}: non-finite gradient"
    error = rms_ratio(got, want)
    assert error < STEEP_BWD_TOL, f"{label}: rms_ratio {error:.6g} >= {STEEP_BWD_TOL}"


def _check_steep_gradients(inputs, result):
    """Check every gradient globally, per head, and at each sequence/head intersection."""
    leaves = [inputs[name].detach().cpu().double().unsqueeze(0).requires_grad_(True) for name in LEAVES[:-1]]
    state = inputs["initial_state"].detach().cpu().double().requires_grad_(True)
    ref_out, ref_final = kda_reference(
        leaves[0],
        leaves[1],
        leaves[2],
        leaves[3],
        leaves[4],
        initial_state=state,
        cu_seqlens=inputs["cu"].cpu(),
    )
    ref_grads = torch.autograd.grad(
        (ref_out, ref_final),
        (*leaves, state),
        (inputs["do"].cpu().double().unsqueeze(0), inputs["dfs"].cpu().double()),
    )
    expected = {name: grad[0] for name, grad in zip(LEAVES[:-1], ref_grads[:-1])}
    expected["initial_state"] = ref_grads[-1]

    lengths = inputs["cu"].tolist()
    heads = inputs["q"].shape[1]
    for name in LEAVES:
        got, want = result[f"d{name}"], expected[name]
        _check_steep_value(got, want, f"d{name} whole")
        for head in range(heads):
            _check_steep_value(got[:, head], want[:, head], f"d{name} head={head}")
        for sequence in range(len(lengths) - 1):
            first, last = lengths[sequence], lengths[sequence + 1]
            critical = {first, last - 1}
            for boundary in (16, 64, 128):
                critical.update(token for token in (boundary - 1, boundary) if first <= token < last)
            for head in range(heads):
                if name == "initial_state":
                    _check_steep_value(got[sequence, head], want[sequence, head], f"d{name} sequence={sequence} head={head}")
                    continue
                _check_steep_value(got[first:last, head], want[first:last, head], f"d{name} sequence={sequence} head={head}")
                for token in sorted(critical):
                    _check_steep_value(got[token, head], want[token, head], f"d{name} token={token} head={head}")
    return expected


def run(inputs, *, scale=None, snapshot_result=True):
    leaves = [inputs[name].detach().clone().requires_grad_() for name in LEAVES]
    out, state = kimi_delta_attention(
        *leaves[:5],
        inputs["cu"],
        initial_state=leaves[-1],
        output_final_state=True,
        scale=scale,
        batch_invariant=True,
        plan_name=ENGINE,
    )[:2]
    grads = torch.autograd.grad((out, state), leaves, (inputs["do"], inputs["dfs"]))
    result = dict(zip(("out", "final_state", *(f"d{name}" for name in LEAVES)), (out, state, *grads)))
    return snapshot(result) if snapshot_result else result


@pytest.mark.parametrize("heads", [1, 8], ids=["bv32", "bv16"])
@pytest.mark.parametrize("lengths", [(2,), (64,), (65,), (257,), (0, 2, 65)], ids=["tail2", "full64", "tail65", "refill257", "ragged-empty"])
def test_p_preserves_cancellation_residual(heads, lengths):
    """Q_g^T dO = 1 + 2^-10 cancels an incoming -1, leaving exactly 2^-10.

    Keys are e1 and queries e0, so the state update/projection cannot modify
    this coordinate. All operands and the expected residual are exactly
    representable. BF16 storage of P makes d_initial_state zero instead.
    """
    inputs = pack(sequences("kda", lengths, heads=heads, key_dim=128, value_dim=128))
    for name in LEAVES + ("do", "dfs"):
        inputs[name].zero_()
    inputs["k"][..., 1] = 1
    inputs["beta"].fill_(0.5)
    want = torch.zeros_like(inputs["initial_state"])
    offset = 0
    for index, length in enumerate(lengths):
        if length:
            inputs["q"][offset : offset + 2, :, 0] = 1
            inputs["do"][offset, :, 0] = 1
            inputs["do"][offset + 1, :, 0] = 2**-10
            inputs["dfs"][index, :, 0, 0] = -1
            want[index, :, 0, 0] = 2**-10
        offset += length
    got = run(inputs, scale=1.0)
    torch.testing.assert_close(got["dinitial_state"], want, atol=0, rtol=0)
    for name, value in got.items():
        if name != "dinitial_state":
            assert torch.count_nonzero(value) == 0, name


@pytest.mark.parametrize("heads", [2, 8], ids=["bv32", "bv16"])
@pytest.mark.parametrize("lengths", [(1, 15, 16, 17, 63, 64, 65, 0), (257,), (256,)], ids=["ragged", "single-tail", "single-full"])
def test_reference_and_replay(heads, lengths):
    inputs = pack(sequences("kda", lengths, heads=heads, key_dim=128, value_dim=128))
    before = snapshot(inputs)
    result = assert_replays(lambda: run(inputs))
    check_reference("kda", inputs, result, True)
    assert_bitwise(inputs, before, "inputs unchanged")


@pytest.mark.parametrize("length", [1, 2, 3, 4, 15, 16, 17, 63, 64, 65, 66, 67, 68, 127, 128, 129], ids=lambda length: f"t{length}")
def test_steep_backward_tile_boundaries(length):
    """Steep backward covers sub-block, chunk, tail and multi-chunk boundaries."""
    inputs = pack(_steep_samples((length,), heads=1))
    _check_steep_gradients(inputs, run(inputs))


@pytest.mark.parametrize(
    "length, gate, spike",
    [
        (71, -0.125, -60.0),
        (72, -0.125, -60.0),
        (4, -7.0, None),
        (4, -8.0, None),
        (4, -9.0, None),
    ],
    ids=["tail-7", "tail-8", "gate-minus-7", "gate-minus-8", "gate-minus-9"],
)
def test_short_chunk_reverse_boundaries(length, gate, spike):
    """Strict FP64 checks straddle the short-chunk length and gate thresholds."""
    inputs = pack(_steep_samples((length,), heads=1))
    inputs["g"].fill_(gate)
    if spike is not None:
        inputs["g"][64, :, 0] = spike
    _check_steep_gradients(inputs, run(inputs))


@pytest.mark.parametrize("length", [66, 127], ids=lambda length: f"t{length}")
def test_steep_backward_partial_tail_public_completion(length):
    """Exercise final partial chunks through the public path for memcheck."""
    inputs = pack(_steep_samples((length,), heads=1))
    result = run(inputs)
    for name, value in result.items():
        assert torch.isfinite(value).all(), name


@pytest.mark.parametrize("lengths", [(33, 47), (65, 17, 70)], ids=["33_47", "65_17_70"])
def test_steep_backward_varlen(lengths):
    """Packed steep sequences retain all six gradients at each sequence/head."""
    inputs = pack(_steep_samples(lengths, heads=2))
    _check_steep_gradients(inputs, run(inputs))


@pytest.mark.parametrize(
    "mode",
    ["channel_mix", "spike", "extreme_spike", "mild"],
    ids=["channel-mix", "single-spike", "finite-extreme-spike", "mild-control"],
)
def test_steep_backward_mixed_gates(mode):
    """Mix mild and dangerous channels, including finite spikes followed by mild decay."""
    inputs = pack(_steep_samples((64,), heads=2))
    inputs["g"].fill_(-0.125)
    if mode == "channel_mix":
        inputs["g"][..., ::16] = -16.0
    elif mode in ("spike", "extreme_spike"):
        inputs["g"][5, :, 0] = -91.0 if mode == "spike" else -1e8
    result = run(inputs)
    expected = _check_steep_gradients(inputs, result)
    if mode in ("spike", "extreme_spike"):
        for token in (4, 5, 6, 7, 15, 16):
            for head in range(inputs["q"].shape[1]):
                _check_steep_value(
                    result["dg"][token, head, 0],
                    expected["g"][token, head, 0],
                    f"dg spike={mode} token={token} head={head} channel=0",
                )


@pytest.mark.parametrize("length", [1, 65], ids=["mild_t1", "mild_t65"])
def test_mild_backward_single_token_tail(length):
    """Mild standalone/suffix tokens retain all gradients and carried dFinalState."""
    inputs = pack(_steep_samples((length,), heads=2))
    inputs["g"].fill_(-0.125)
    _check_steep_gradients(inputs, run(inputs))


def test_steep_backward_replay_and_batch_invariance():
    """All steep forward/backward results are byte-stable and packed-input invariant."""
    samples = _steep_samples((65, 47), heads=2)
    inputs = pack(samples)
    before = snapshot(inputs)
    expected = assert_replays(lambda: run(inputs), repeats=4)
    _check_steep_gradients(inputs, expected)
    assert_bitwise(inputs, before, "inputs and fixed upstream gradients changed")

    expected_pieces = split("kda", expected, samples)
    for order in ((0,), (1,), (1, 0), (0, 0)):
        selected = [samples[index] for index in order]
        actual = split("kda", run(pack(selected)), selected)
        for index, piece in zip(order, actual):
            assert_bitwise(piece, expected_pieces[index], f"packed order={order}, sequence={index}")


@pytest.mark.parametrize("heads", [2, 8], ids=["bv32", "bv16"])
@pytest.mark.parametrize("lengths", [(257, 0, 65, 17), (17001, 0, 129, 17)], ids=["short", "long"])
def test_batch_invariance(heads, lengths):
    samples = sequences("kda", lengths, heads=heads, key_dim=128, value_dim=128)
    expected = split("kda", run(pack(samples)), samples)
    for order in ((0,), (2,), (3, 2, 1, 0), (0, 0), (1, 3, 0)):
        selected = [samples[i] for i in order]
        actual = split("kda", run(pack(selected)), selected)
        for index, piece in zip(order, actual):
            assert_bitwise(piece, expected[index], f"order={order}, sequence={index}")
    changed = sequences("kda", (lengths[0],), heads=heads, key_dim=128, value_dim=128, seed=19)[0]
    actual = split("kda", run(pack([changed, *samples[1:]])), samples)
    for index in range(1, len(samples)):
        assert_bitwise(actual[index], expected[index], f"changed neighbor, sequence={index}")


def test_golden():
    inputs = pack(sequences("kda", (17, 3), key_dim=128, value_dim=128))
    result = assert_replays(lambda: run(inputs), repeats=3)
    check_reference("kda", inputs, result, True)
    assert_golden("kda-sm90-fp32-p-fwd-bwd-bf16", inputs, result)


def test_long_replay_with_concurrent_work():
    inputs = pack(sequences("kda", (4097, 129, 0, 65), heads=8, key_dim=128, value_dim=128))
    expected = run(inputs)
    other = torch.cuda.Stream()
    junk = torch.empty(1024, 1024, device="cuda")
    other.wait_stream(torch.cuda.current_stream())
    for _ in range(8):
        with torch.cuda.stream(other):
            junk.fill_(0.125)
            junk.square_()
        assert_bitwise(run(inputs), expected, "fresh buffers with concurrent work")
    torch.cuda.current_stream().wait_stream(other)


def test_scan_warm_stress():
    """A graph retains outputs/workspace while the scan wraps its three stages."""
    from warm_stress import StressCase, assert_warm_stress

    inputs = pack(sequences("kda", (1025, 513, 257, 129), heads=8, key_dim=128, value_dim=128))
    # Capture the public call, including autograd, without snapshot's CPU checks.
    run(inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run(inputs, snapshot_result=False)
    try:
        case = StressCase("kda-sm90-fp32-p", graph.replay, outputs, thread_blocks=256, refills_per_launch=14)
        assert_warm_stress(case)
    finally:
        torch.cuda.synchronize()
        graph.reset()
