# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A backward row may be offered a THD graph only if it reads the bound ragged offsets.

A THD graph always binds ragged offsets, and whether they equal ``prefix(lengths)`` (packed) or carry gaps
(``cu_seqlens_padded``) is runtime data, so it cannot be told apart at plan time. A row that addresses sequences at the
length prefixes mis-addresses a padded layout silently (NaN / garbage gradients); such a row must decline THD graphs.
"""

import dataclasses

import pytest
import torch

import cudnn
from frost_test_utils import requires_dsl, requires_sm80
import test_sdpa_bwd_thd_sm100 as base
from thd_padded_test_utils import padded

pytestmark = [pytest.mark.L0]


def _prefix_only_rows():
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS

    return [s for s in ENGINE_SPECS if s.capabilities.thd and not s.capabilities.thd_ragged_offsets]


def _graph_facts(d=256):
    """Facts of a ragged half-precision backward graph."""
    from cudnn.sdpa import graph_analyzer as ga

    case = base._thd_case((64, 32), (64, 32), 2, d, torch.bfloat16)
    g, _, _ = base._build_thd_bwd_graph(case, stats_layout="token_major")
    g.validate()
    g.build_operation_graph()
    return ga.analyze(g)


@requires_sm80
@pytest.mark.skipif(not _prefix_only_rows(), reason="no prefix-only THD rows")
@pytest.mark.parametrize("row", [s.name for s in _prefix_only_rows()])
def test_prefix_only_thd_rows_decline_thd_graphs(row, monkeypatch):
    """The gate is the capability flag: everything else about the row is widened so only the THD guard can speak."""
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS, mismatch

    spec = next(s for s in ENGINE_SPECS if s.name == row)
    monkeypatch.setattr(ga, "_device_cc", lambda: (spec.capabilities.sm_lo // 10, spec.capabilities.sm_lo % 10))
    facts = _graph_facts()
    widened = dataclasses.replace(
        spec.capabilities,
        d=frozenset({facts.d_qk}),
        d_envelope=False,
        dqk_ge_dv=True,
        is_fp8=False,
        is_mxfp8=False,
        dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
        out_dtypes=frozenset(),
        declaration_check=None,
        knob_check=None,
        gqa=True,
        causal=True,
        layouts=frozenset({"bshd"}),
    )
    reason = mismatch(widened, facts)
    assert reason is not None and "ragged offsets" in reason, reason
    reason = mismatch(dataclasses.replace(widened, thd_ragged_offsets=True), facts)
    assert reason is None or "ragged offsets" not in reason, reason


@requires_dsl
@requires_sm80
@pytest.mark.parametrize("fill", [float("nan"), 1e4], ids=["nan", "large"])
def test_every_offered_plan_serves_padded_thd(fill):
    """End to end, whatever plan the graph is offered must be right on a padded layout whose gaps are poisoned."""
    case = padded(base._thd_case((130, 40, 33), (130, 40, 33), 4, 256, torch.bfloat16, hkv=2), [5, 0, 9], fill)
    wrong, index, executed = [], 0, 0
    while True:
        g, vp, (dq_t, dk_t, dv_t) = base._build_thd_bwd_graph(case, hkv=2, stats_layout="token_major")
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        if index >= g.get_execution_plan_count():
            break
        name = g.get_plan_name_at_index(index)
        index += 1
        g.select_plan(index - 1)
        try:
            g.check_support()
            g.build_plans()
        except cudnn.cudnnGraphNotSupportedError:
            continue
        dq, dk, dv = torch.zeros_like(case.q), torch.zeros_like(case.k), torch.zeros_like(case.v)
        vp.update({dq_t: dq, dk_t: dk, dv_t: dv})
        ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
        g.execute(vp, ws)
        executed += 1
        torch.cuda.synchronize()
        try:
            base._check(case, dq, dk, dv, hkv=2)
        except AssertionError as exc:
            wrong.append(f"{name}: {str(exc)[:120]}")
    # A graph that no plan serves would pass vacuously: at least one offered plan must have run and been checked.
    assert executed > 0, f"no offered plan executed (of {index})"
    assert not wrong, wrong


@pytest.mark.cpu_only_test
def test_mxfp8_origin_table_extends_the_nine_rows():
    """The MXFP8 row's thirteen origin ports keep the nine shared rows first and in order (every nine-row artifact's origins tensor,
    frame and roles are unchanged), then its four extra payloads; the offsets bound on them are read only when asked for."""
    from types import SimpleNamespace

    from cudnn.sdpa.bwd import d128_thd_contract as c
    from cudnn.sdpa.bwd.engines import _ragged_ports

    assert c.ORIGIN_PORTS_MXFP8[: len(c.ORIGIN_PORTS)] == c.ORIGIN_PORTS and len(c.ORIGIN_PORTS) == 9
    assert c.ORIGIN_PORTS_MXFP8[9:] == c.MXFP8_EXTRA_ORIGIN_PORTS and len(set(c.ORIGIN_PORTS_MXFP8)) == 13
    assert c.RAGGED_ROLES_MXFP8[:9] == c.RAGGED_ROLES

    def port(mult):
        ro = SimpleNamespace(get_data_type=lambda: cudnn.data_type.INT64)
        return SimpleNamespace(ragged_offset=ro, ragged_offset_multiplier=mult)

    names = ("q_t", "k_t", "v_t", "o_t", "do_t", "dq_t", "dk_t", "dv_t", "stats_t", "q_T_t", "k_T_t", "dO_T_t", "dO_f16_t")
    facts = SimpleNamespace(**{name: port(i + 1) for i, name in enumerate(names)})
    nine = _ragged_ports(facts)
    assert tuple(nine) == c.ORIGIN_PORTS
    thirteen = _ragged_ports(facts, c.ORIGIN_PORTS_MXFP8)
    assert tuple(thirteen) == c.ORIGIN_PORTS_MXFP8
    assert [mult for _, _, mult in thirteen.values()] == list(range(1, 14))


@pytest.mark.cpu_only_test
def test_launch_validation_sizes_the_offset_slots_by_the_table():
    from cudnn.sdpa.bwd.d128_thd_contract import validate_launch

    def frame(n):
        return [(1 << 20) + 4096 * i for i in range(11 + n)], [64] * (11 + n)

    validate_launch(*frame(9), 1 << 40, 1 << 16, 1.0)
    validate_launch(*frame(13), 1 << 40, 1 << 16, 1.0, n_offsets=13)
    with pytest.raises(ValueError, match="13 optional offset slots"):
        validate_launch(*frame(9), 1 << 40, 1 << 16, 1.0, n_offsets=13)


@pytest.mark.cpu_only_test
def test_launch_validation_accepts_disjoint_interleaved_gradient_rows():
    """dK / dV as the halves of one ``[T, 2, H, D]`` record share an extent but no byte; any real overlap is still refused."""
    from cudnn.sdpa.bwd.d128_thd_contract import validate_launch

    row, tokens = 1024, 64
    pitch, span = 2 * row, (tokens - 1) * 2 * row + row

    def check(dv_shift, rows=True):
        pointers = [(1 << 30) + (1 << 24) * i for i in range(20)]
        pointers[8] = pointers[7] + dv_shift
        spans = [span] * 9 + [64] * 11
        validate_launch(pointers, spans, 1 << 40, 1 << 16, 1.0, rows=((pitch, row),) * 9 if rows else None)

    check(row)
    with pytest.raises(ValueError, match="overlaps"):
        check(row, rows=False)
    for shift in (0, row // 2, row + 16):
        with pytest.raises(ValueError, match="overlaps"):
            check(shift)
