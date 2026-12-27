# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property: every forward plan offered for a padded THD graph serves it or declines.

A THD graph always binds ragged offsets, and whether they equal prefix(lengths) is runtime data (TE's
``cu_seqlens_padded`` puts gaps between sequences, here filled with NaN). A plan that addresses sequences at the length
prefixes returns wrong rows with no error. The plans enumerated are the heuristic list plus every engine the family
offers (opt-in FROST engines included), so a leg nobody pinned by name is covered. A plan passes if its live O/Stats rows
match the reference or if building it raises a typed decline; anything else (wrong rows, an untyped error) fails.
"""

import os

import pytest
import torch

import cudnn
from frost_test_utils import requires_dsl
import test_sdpa_fwd_thd_sm90_offsets as padded

pytestmark = [pytest.mark.L1, requires_dsl]

_PADS = {"q": [5, 0, 9], "o": [5, 0, 9], "k": [3, 11, 0], "v": [3, 11, 0]}
_LENS = {
    "prefill": ([130, 64, 7], [130, 200, 7]),
    "decode": ([1, 1, 1], [130, 200, 7]),
    "short_q": ([3, 2, 1], [130, 200, 7]),
}
_DECLINES = (NotImplementedError, cudnn.cudnnGraphNotSupportedError)


_KNOB_GRID = [
    {},
    *(
        {cudnn.knob_type.TILE_CGA_M: cga, cudnn.knob_type.SPLIT_KV: split, cudnn.knob_type.PACK_GQA: pack}
        for cga in (1, 2)
        for split in (1, 3)
        for pack in (0, 1)
    ),
]


_MAX_PLANS = 4000


class _Exhausted(Exception):
    """Raised only past the last plan: every other exception is a result of the plan under test."""


def _select(index, consulted, heuristic_only=False):
    """Plan ``index``: the heuristic list first, then (unless ``heuristic_only``) every offered engine under each knob
    combination.

    ``consulted`` is set once the build reaches plan selection; a graph no engine proposes a plan for fails before it."""

    def select(graph, _name, **_pins):
        consulted.append(index)
        count = graph.get_execution_plan_count()
        if index < count:
            graph.select_plan(index)
            return
        if heuristic_only:
            raise _Exhausted
        from cudnn.engines.manifest import family_for

        offered = list(family_for(graph).offered_ids(graph).items())
        extra = index - count
        if extra >= len(offered) * len(_KNOB_GRID):
            raise _Exhausted
        graph.create_execution_plan(offered[extra // len(_KNOB_GRID)][1], _KNOB_GRID[extra % len(_KNOB_GRID)])
        graph.select_plan(graph.get_execution_plan_count() - 1)

    return select


def _enumerate_and_run(monkeypatch, lens, mask, d, h, hkv, dtype, stats, sink=False, runtime_scale=False, heuristic_only=False, cu_offsets=False):
    lens_q, lens_kv = lens
    monkeypatch.setattr(padded, "_D", d)
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    pads = {p: [0] * len(lens_q) for p in _PADS} if cu_offsets else _PADS
    served, declined, wrong = [], [], []
    index = 0
    while True:
        assert index < _MAX_PLANS, f"plan enumeration did not terminate after {_MAX_PLANS} plans"
        consulted = []
        monkeypatch.setattr(padded, "_select_engine", _select(index, consulted, heuristic_only))
        if os.environ.get("PADDED_AUDIT_TRACE"):
            print(f"TRACE plan {index} free={torch.cuda.mem_get_info()[0] >> 20}MiB", flush=True)
        try:
            packed, stor, geom, hh = padded._run_padded_full(
                lens_q,
                lens_kv,
                pads,
                h_q=h,
                h_kv=hkv,
                dtype=dtype,
                gap="nan",
                stats=stats,
                mask=mask,
                handles=True,
                sink=sink,
                runtime_scale=runtime_scale,
                cu_offsets=cu_offsets,
            )
        except _Exhausted:
            break
        except padded.ExecuteFailed as e:
            wrong.append((index, f"execute {str(e)[:120]}"))
        except _DECLINES as e:
            declined.append((index, f"{type(e).__name__}: {str(e)[:90]}"))
            if not consulted:
                break  # the build declined before plan selection: no engine offers this graph, nothing to enumerate
            if os.environ.get("PADDED_AUDIT_TRACE") and index < 8:
                print(f"TRACE decline {index}: {declined[-1][1]}", flush=True)
        except Exception as e:  # noqa: BLE001  an untyped failure is reported, not silently skipped
            wrong.append((index, f"untyped {type(e).__name__}: {str(e)[:120]}"))
            if not consulted:
                break  # the failure precedes plan selection, so every later index would repeat it
        else:
            try:
                name = hh.g.get_plan_name_at_index(hh.g._plan_index)
            except Exception:  # noqa: BLE001
                name = f"plan{index}"
            try:
                padded._check(lens_q, lens_kv, packed, stor, geom, mask, stats=stats, sinks=hh.sink)
                served.append(name)
            except AssertionError as e:
                wrong.append((name, str(e)[:120]))
        index += 1
    return served, declined, wrong


@pytest.mark.parametrize("lens_kind", list(_LENS))
@pytest.mark.parametrize("mask", ["none", "causal", "swa_br"])
@pytest.mark.parametrize("d", [64, 96, 128, 192, 256, 512])
@pytest.mark.parametrize("h,hkv", [(8, 4), (4, 4)], ids=["gqa", "mha"])
@pytest.mark.parametrize("stats", [None, "token_major"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("sink", [False, True], ids=["nosink", "sink"])
def test_every_offered_plan_serves_padded_thd_or_declines(monkeypatch, lens_kind, mask, d, h, hkv, stats, dtype, sink):
    served, declined, wrong = _enumerate_and_run(monkeypatch, _LENS[lens_kind], mask, d, h, hkv, dtype, stats, sink)
    if os.environ.get("PADDED_AUDIT_PRINT"):
        print(
            f"AUDIT {lens_kind} {mask} d{d} h{h}/{hkv} {stats} {dtype}: served={sorted({s.split('[')[0] for s in served})} declined={len(declined)} wrong={wrong}"
        )
    assert not wrong, f"plans that mis-serve a padded THD layout: {wrong}"


@pytest.mark.L0
@pytest.mark.parametrize("d", [32, 64, 96, 160, 192], ids=["d32", "d64", "d96", "d160", "d192"])
@pytest.mark.parametrize("h,hkv", [(8, 2), (4, 4)], ids=["gqa", "mha"])
def test_runtime_attn_scale_padded_thd(monkeypatch, d, h, hkv):
    """TE's padded THD forward graph (runtime attn_scale) is served right or declined by every offered plan."""
    _, _, wrong = _enumerate_and_run(monkeypatch, _LENS["prefill"], "causal", d, h, hkv, torch.bfloat16, None, runtime_scale=True)
    assert not wrong, f"plans that mis-serve a padded THD layout: {wrong}"


@pytest.mark.L0
@pytest.mark.parametrize("d", [64, 128, 192, 256])
@pytest.mark.parametrize("h,hkv", [(8, 4), (4, 4)], ids=["gqa", "mha"])
@pytest.mark.parametrize("stats", [None, "token_major"])
def test_heuristic_plans_serve_padded_thd_or_decline(monkeypatch, d, h, hkv, stats):
    """The heuristic list alone: every plan serves the padded layout or declines it, and one plan serves it."""
    served, declined, wrong = _enumerate_and_run(monkeypatch, _LENS["prefill"], "none", d, h, hkv, torch.bfloat16, stats, heuristic_only=True)
    assert not wrong, f"plans that mis-serve a padded THD layout: {wrong}"
    assert served, f"no plan served the padded layout; declines: {declined}"


def _pin_d64_multi_q(monkeypatch, knobs):
    """Serve the D=64 graph from ``sdpa_fwd_sm100_d128_multi_q`` under ``knobs`` (SM100 / SM103 only)."""
    from frost_test_utils import _SM

    if _SM not in (100, 103):
        pytest.skip("the D64 multi-Q leg is SM100 / SM103")
    monkeypatch.setattr(padded, "_D", 64)

    def pin(graph, _name, **_pins):
        from cudnn.engines.manifest import family_for

        graph.create_execution_plan(family_for(graph).offered_ids(graph)["sdpa_fwd_sm100_d128_multi_q"], knobs)
        graph.select_plan(graph.get_execution_plan_count() - 1)

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    monkeypatch.setattr(padded, "_select_engine", pin)


@pytest.mark.L0
@pytest.mark.parametrize("pack", [0, 1])
def test_d64_multi_q_serves_prefix_and_padded_offsets(monkeypatch, pack):
    """The D64 multi-Q leg, packed or not, serves offsets bound to the cu_seq_len tensors themselves (the packed
    prefixes) and separate offset tensors that pad the layout."""
    _pin_d64_multi_q(monkeypatch, {cudnn.knob_type.TILE_CGA_M: 2, cudnn.knob_type.SPLIT_KV: 1, cudnn.knob_type.PACK_GQA: pack})
    lens_q, lens_kv = [130, 67], [130, 67]
    zero = {p: [0, 0] for p in _PADS}
    packed, stor, geom, _ = padded._run_padded_full(
        lens_q, lens_kv, zero, h_q=4, h_kv=2, dtype=torch.bfloat16, mask="causal", stats="token_major", cu_offsets=True
    )
    padded._check(lens_q, lens_kv, packed, stor, geom, "causal", stats="token_major")
    pads = {p: [3, 5] for p in _PADS}
    packed, stor, geom, _ = padded._run_padded_full(lens_q, lens_kv, pads, h_q=4, h_kv=2, dtype=torch.bfloat16, mask="causal", stats="token_major")
    padded._check(lens_q, lens_kv, packed, stor, geom, "causal", stats="token_major")


@pytest.mark.L0
def test_prefix_only_leg_declines_separate_offsets(monkeypatch):
    """A leg lowered without per-port origins serves offsets bound to the cu_seq_len tensors themselves, and declines at
    plan build when the graph binds separate offset tensors. No served SM100 leg lacks origins, so the D64 multi-Q leg
    stands in with its device left out of the origin-lowering set."""
    from cudnn.sdpa.fwd import engines as fwd_engines

    _pin_d64_multi_q(monkeypatch, {cudnn.knob_type.TILE_CGA_M: 2, cudnn.knob_type.SPLIT_KV: 1, cudnn.knob_type.PACK_GQA: 0})
    monkeypatch.setattr(fwd_engines, "_THD_ORIGIN_CCS", ())
    lens_q, lens_kv = [130, 67], [130, 67]
    zero = {p: [0, 0] for p in _PADS}
    packed, stor, geom, _ = padded._run_padded_full(
        lens_q, lens_kv, zero, h_q=4, h_kv=2, dtype=torch.bfloat16, mask="causal", stats="token_major", cu_offsets=True
    )
    padded._check(lens_q, lens_kv, packed, stor, geom, "causal", stats="token_major")
    pads = {p: [3, 5] for p in _PADS}
    with pytest.raises(_DECLINES, match="ragged offsets"):
        padded._run_padded_full(lens_q, lens_kv, pads, h_q=4, h_kv=2, dtype=torch.bfloat16, mask="causal", stats="token_major")
