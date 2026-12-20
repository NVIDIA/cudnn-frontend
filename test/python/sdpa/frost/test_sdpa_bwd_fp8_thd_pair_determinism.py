# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Determinism of the packed THD per-tensor FP8 backward on the SM100 FP8 pair (``sdpa_bwd_sm100_d128_fp8_pair``).

Outputs: dQ / dK / dV over the live packed rows and the four amax scalars.  Raw-byte replay under concurrent work, batch
invariance (a sequence alone, packed with neighbours, reordered, duplicated, with changed neighbours; ragged lengths with 0,
1 and off-tile tails), changed-input CUDA Graph replay, input preservation and strict goldens.  The independent numerical
reference is the per-sequence dense-pair oracle in ``test_sdpa_bwd_fp8_thd_pair_sm100.py``.  The pair has no reduction across
CTAs (each kernel owns its output tiles; the amax folds are maxima); every graph here sets ``use_deterministic_algorithm``,
the public deterministic mode, which the row serves on the pair for packed graphs.
"""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from frost_test_utils import _SM
import test_sdpa_bwd_fp8_thd_pair_sm100 as thd

pytestmark = thd.pytestmark  # L0, the DSL and the SM100-line pair

# (D, H_q, H_kv, causal, left window, gradient dtype)
CONFIGS = [
    pytest.param(128, 8, 2, True, None, torch.bfloat16, id="d128-gqa8_2-causal-bf16"),
    pytest.param(128, 4, 4, False, None, thd.E4M3, id="d128-mha4-dense-e4m3"),
    pytest.param(64, 8, 2, True, 128, torch.float16, id="d64-gqa8_2-window128-fp16", marks=thd.requires_sm100_103),
]
LENGTHS = [0, 1, 127, 128, 129, 300, 517]
ENVELOPE = 600  # one declared S_max for every packing (the graph validator refuses an S_max of 1)


def Packed(*args, **kwargs):
    """A packed batch whose graphs request deterministic mode."""
    return thd.Packed(*args, deterministic=True, **kwargs)


def live_outputs(batch, outs, amax):
    """dQ / dK / dV over the live rows (gap and tail rows hold the poison) and the amax scalars."""
    result = {"dQ": outs["dQ"][batch.live_q], "dK": outs["dK"][batch.live_kv], "dV": outs["dV"][batch.live_kv]}
    result.update({n: amax[n].reshape(1) for n in thd.AMAX})
    return result


def execute(batch, graph):
    g, ts = graph
    outs, amax = batch.outputs()
    g.execute(batch.bind(ts, outs, amax), torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8))
    return outs, amax


def per_sequence(batch, outs):
    return [{"dQ": outs["dQ"][sq], "dK": outs["dK"][skv], "dV": outs["dV"][skv]} for sq, skv in map(batch.rows, range(len(batch.lens_q)))]


@pytest.mark.parametrize("d,hq,hkv,causal,left,grad", CONFIGS)
def test_replay_and_input_preservation(d, hq, hkv, causal, left, grad):
    batch = Packed(LENGTHS, LENGTHS, hq, hkv, d, causal, grad, gap=3, left=left)
    inputs = {n: t.clone() for n, t in batch.data.items()}
    graph = batch.graph()

    def run():
        outs, amax = execute(batch, graph)  # fresh output buffers on every launch
        return live_outputs(batch, outs, amax)

    assert_replays(run)
    for name, value in inputs.items():
        assert torch.equal(batch.data[name].view(torch.uint8), value.view(torch.uint8)), f"{name}: the backward modified an input"


@pytest.mark.parametrize("d,hq,hkv,causal,left,grad", CONFIGS)
def test_batch_invariance(d, hq, hkv, causal, left, grad):
    """Each sequence keeps its bytes alone, packed, reordered, duplicated, with removed or changed neighbours and other gaps."""
    base = Packed(LENGTHS, LENGTHS, hq, hkv, d, causal, grad, left=left, seed=11)
    sequences = [{n: t.clone() for n, t in base.sequence(i).items()} for i in range(len(LENGTHS))]
    other = Packed(LENGTHS, LENGTHS, hq, hkv, d, causal, grad, left=left, seed=12)
    changed = [{n: t.clone() for n, t in other.sequence(i).items()} for i in range(len(LENGTHS))]

    def packed(order, gap, data=None):
        data = data or {}
        batch = Packed(
            [LENGTHS[i] for i in order], [LENGTHS[i] for i in order], hq, hkv, d, causal, grad, gap, left, sequences=[data.get(i, sequences[i]) for i in order]
        )
        return per_sequence(batch, execute(batch, batch.graph(envelope=ENVELOPE))[0])

    alone = {i: snapshot(packed([i], 0)[0]) for i, n in enumerate(LENGTHS) if n}
    for label, order, gap, data in (
        ("packed", list(range(len(LENGTHS))), 0, None),
        ("reordered", [6, 3, 0, 5, 1, 4, 2], 5, None),
        ("removed", [5, 2, 1], 2, None),
        ("duplicated", [4, 4, 1, 4], 1, None),
        ("changed neighbours", [2, 5, 4, 1], 0, {5: changed[5], 1: changed[1]}),
    ):
        for slot, (i, got) in enumerate(zip(order, packed(order, gap, data))):
            if LENGTHS[i] and (data is None or i not in data):
                assert_bitwise(snapshot(got), alone[i], f"{label} slot {slot} (sequence {i}, S {LENGTHS[i]})")


@pytest.mark.parametrize("d,hq,hkv,causal,left,grad", CONFIGS)
def test_changed_input_cuda_graph(d, hq, hkv, causal, left, grad):
    """A captured execute reads the payloads, Stats, lengths and offsets present at replay time."""
    first = Packed(LENGTHS, LENGTHS, hq, hkv, d, causal, grad, gap=2, left=left, seed=21)
    order = [6, 5, 4, 3, 2, 1, 0]
    second = Packed([LENGTHS[i] for i in order], [LENGTHS[i] for i in order], hq, hkv, d, causal, grad, gap=2, left=left, seed=22)
    eager = live_outputs(second, *execute(second, second.graph()))
    outs, amax = thd.replay_rebound(first, second)
    replayed = live_outputs(second, outs, {n: torch.tensor([v], device="cuda") for n, v in amax.items()})
    assert_bitwise(snapshot(replayed), snapshot(eager), "changed-input CUDA Graph replay")


@pytest.mark.parametrize("d,hq,hkv,causal,left,grad", CONFIGS)
def test_golden(d, hq, hkv, causal, left, grad):
    """Strict per-runtime goldens (``CUDNN_DETERMINISM_RECORD=<dir>`` records them; a runtime without one skips)."""
    batch = Packed([1, 129, 300], [1, 129, 300], hq, hkv, d, causal, grad, left=left, seed=31)
    graph = batch.graph()
    expected = assert_replays(lambda: live_outputs(batch, *execute(batch, graph)), repeats=2)
    name = f"sdpa_bwd_fp8_thd_pair_d{d}_h{hq}x{hkv}_{'causal' if causal else 'dense'}_w{left or 0}_{str(grad).split('.')[-1]}_sm{_SM}"
    assert_golden(name, dict(batch.data), expected)
