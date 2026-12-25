# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeCo attention forward: replay, batch invariance and K/V stage reuse under warm launches.

The operands are prepared once per sequence; batches are built from those exact bytes."""

import pytest
import torch

from deco_attention.cutedsl.test_deco_attention import D, model, needs_gpu, prepared, rel
from determinism_utils import assert_bitwise, assert_replays, snapshot

NAMES = ("q_packed", "k_packed", "sf_q", "sf_k", "v_fp8")


def forward(p):
    from cudnn.ops import deco_attention_forward

    return {"o": deco_attention_forward(**{n: p[n] for n in NAMES})["o"]}


def stack(samples):
    return {n: torch.cat([s[n] for s in samples]).contiguous() for n in NAMES}


@needs_gpu
@pytest.mark.L0
def test_replay():
    p = prepared(1, 2048, 2)
    assert_replays(lambda: forward(p))


@needs_gpu
@pytest.mark.L0
def test_batch_invariance():
    seqs = [prepared(1, 1024, 2, seed=s) for s in (11, 12, 13)]
    alone = [snapshot(forward(s)) for s in seqs]
    for order in ((0, 1, 2), (2, 0, 1), (1, 1, 0)):
        packed = snapshot(forward(stack([seqs[i] for i in order])))
        for row, i in enumerate(order):
            assert_bitwise({"o": packed["o"][row : row + 1]}, alone[i], f"order {order} row {row}")
    # A neighbor with different data leaves the sequence unchanged.
    other = prepared(1, 1024, 2, seed=99)
    packed = snapshot(forward(stack([seqs[0], other])))
    assert_bitwise({"o": packed["o"][:1]}, alone[0], "changed neighbor")


# Every switch set computes the same function. The production default minus these switches (the per-warp P commit and,
# where set, the short max chain) keeps every other default path, the S hand-off included, and stretches the window
# between a softmax warp's S load and the next QK^T into the same TMEM columns: on a full-size SM100 part, a hand-off
# that releases S before its load has drained shows up within a few hundred launches.
STRETCH_DROP = ("onearr", "fmx", "nclamp", "s1")


@needs_gpu
@pytest.mark.L1
def test_replay_with_stretched_handoff(monkeypatch):
    from cudnn.deco_attention import knobs
    from cudnn.ops import deco_attention_forward

    default = knobs.DEFAULTS[torch.cuda.get_device_capability()].split(",")
    stretched = [k for k in default if k not in STRETCH_DROP]
    assert len(stretched) < len(default)
    monkeypatch.setenv("CUDNN_DECO_KNOBS", ",".join(stretched))
    p = prepared(1, 16384, 8, seed=5)
    out = torch.empty(1, 16384, 8, D, dtype=torch.bfloat16, device="cuda")
    deco_attention_forward(**{n: p[n] for n in NAMES}, out=out)
    expected = out.clone()
    assert rel(expected, model(p)) < 0.05
    bad = []
    for launch in range(400):
        out.view(torch.uint8).fill_(0xA5)
        deco_attention_forward(**{n: p[n] for n in NAMES}, out=out)
        if not torch.equal(out.view(torch.int16), expected.view(torch.int16)):
            rows = (out.view(torch.int16) != expected.view(torch.int16)).any(-1)[0].nonzero()
            bad.append(f"launch {launch}: {rows.shape[0]} (token, head) rows differ, first {rows[0].tolist()}")
    assert not bad, f"{len(bad)} of 400 launches differ from the first: " + "; ".join(bad[:4])


@needs_gpu
@pytest.mark.L0
def test_warm_stage_reuse():
    from warm_stress import StressCase, assert_warm_stress
    from cudnn.ops import deco_attention_forward

    # 512 thread blocks: above the stress control's three per SM on 148 SMs.
    b, s, h = 1, 16384, 8
    p = prepared(b, s, h, seed=5)
    out = torch.empty(b, s, h, D, dtype=torch.bfloat16, device="cuda")
    ref = deco_attention_forward(**{n: p[n] for n in NAMES})["o"].clone()
    assert rel(ref, model(p)) < 0.05
    case = StressCase(
        name=f"deco_attention_forward {b}x{s}x{h}",
        launch=lambda: deco_attention_forward(**{n: p[n] for n in NAMES}, out=out),
        outputs={"o": out},
        thread_blocks=b * h * (s // 256),
        refills_per_launch=s // 128,  # every unit walks all S/128 K/V tiles through a 3- or 4-stage ring
    )
    assert_warm_stress(case)
