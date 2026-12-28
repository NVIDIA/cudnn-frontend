# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""benchmark/placement_gen scoring: a cell's measured default counts as FROST for forward and backward plan names."""

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only_test

_GEN = Path(__file__).resolve().parents[4] / "benchmark" / "placement_gen" / "gen.py"


@pytest.fixture(scope="module")
def gen():
    spec = importlib.util.spec_from_file_location("placement_gen_gen", _GEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.L0
@pytest.mark.parametrize("plan, frost", [("sdpa_fwd_sm80", True), ("sdpa_bwd_sm80", True), ("eng7", False), (None, False)])
def test_default_plan_direction(gen, plan, frost):
    assert gen._ran_frost(plan) is frost


@pytest.mark.L0
@pytest.mark.parametrize("default_plan", ["sdpa_bwd_sm80", "eng7"])
def test_changed_cells_follow_the_default(gen, default_plan):
    """A rule that switches the measured default is a changed cell in both directions; one that keeps it is not."""
    x = dict(be=2.0, fr=1.0, au=1.0 if default_plan.startswith("sdpa_") else 2.0, dflt=gen._ran_frost(default_plan))
    keep, switch = ("always", "never") if x["dflt"] else ("never", "always")
    assert gen._changed([x], (keep, None))[1] == []
    assert len(gen._changed([x], (switch, None))[1]) == 1


@pytest.mark.L0
def test_emitted_block_keeps_every_fitted_verdict(gen):
    """An entry placement answers only through another emitted entry (verify falls back to prefill) is kept."""
    import cudnn
    from cudnn.sdpa import placement_table as pt
    from cudnn.sdpa.fwd import placement
    from cudnn.sdpa.fwd.engines import sm100_legacy_policy_spec
    from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

    row, cells = "sdpa_fwd_prefill_sm80", []
    for s_q, lead in ((64, True), (16, False)):
        for s_kv in (2048, 2049):
            facts = dict(b=4, h_q=32, h_kv=8, s_q=s_q, s_kv=s_kv, d_qk=128, d_v=128, dtype=cudnn.data_type.BFLOAT16, causal=False, bottom_right=False)
            facts.update(window_left=None, has_sink=False, has_paged_kv=False, page_size=0, padded=False, thd=False, max_total_seq_len_q=None)
            cells.append((SdpaGraphFacts(**facts, device_cc=(8, 0), device_sm_count=108, has_bias=False, has_dropout=False, right_band_widening=False), lead))
    block = {pt.class_key(row, f): pt.Entry("always" if lead else "never", None, "synthetic") for f, lead in cells}
    drop = gen._drop_restating(row, "synthetic", block, cells)
    saved = dict(pt.TABLE)
    pt.TABLE.update({k: e for k, e in block.items() if k not in drop})
    try:
        assert all((placement.place(sm100_legacy_policy_spec(row), f) == placement.LEAD) == lead for f, lead in cells)
    finally:
        pt.TABLE.clear()
        pt.TABLE.update(saved)


@pytest.mark.L0
def test_net_value_bar(gen):
    """--net passes a rule on the time it saves over its changed cells, and refuses one with a changed cell above 1.5x."""
    x = lambda be, fr, au, dflt: dict(be=be, fr=fr, au=au, dflt=dflt, **dict.fromkeys(gen.pt.FEATURES, 0.0))  # noqa: E731
    xs = [x(2.0, 1.0, 2.0, False), x(1.0, 1.2, 1.0, False), x(1.0, 1.0, 1.0, True)]
    n = gen._net(xs, ("always", None))
    assert (n["changed"], n["losing"], round(n["saved"]), round(n["lost"]), round(n["worst_abs"])) == (2, 1, 1000, 200, 200)
    assert gen._net_passes(n)
    assert not gen._net_passes(gen._net([*xs, x(1.0, 1.6, 1.0, False)], ("always", None)))
    assert not gen._net_passes(gen._net(xs, ("never", None)))
    assert gen.constrained_fit(xs, net=True) == ("always", None, None)


@pytest.mark.L0
def test_cell_bound_refuses_a_rule_that_pushes_a_cell_past_it(gen):
    """--cell-bound: a rule that passes the net bar is refused when one cell's regret exceeds max(bound, its default's regret)."""
    x = lambda be, fr, dflt: dict(be=be, fr=fr, au=fr if dflt else be, dflt=dflt, **dict.fromkeys(gen.pt.FEATURES, 0.0))  # noqa: E731
    xs = [x(2.0, 1.0, False), x(2.0, 1.0, False), x(1.0, 1.3, False)]
    assert gen.constrained_fit(xs, net=True) == ("always", None, None)
    assert not gen._within_cell_bound(xs, ("always", None), 1.25) and gen._within_cell_bound(xs, ("always", None), 1.5)
    assert gen.constrained_fit(xs, net=True, cell_bound=1.25) is None
    assert gen._within_cell_bound([x(1.0, 1.4, True)], ("always", None), 1.25)  # the default already ran it at 1.4


@pytest.mark.L0
@pytest.mark.parametrize("net", [True, False])
def test_score_applies_the_cell_bound_the_fit_applies(gen, net):
    """--score --cell-bound: a holdout side that passes its bar still FAILs when one cell exceeds the bound, with or without --net."""
    x = lambda be, fr, dflt: dict(be=be, fr=fr, au=fr if dflt else be, dflt=dflt, **dict.fromkeys(gen.pt.FEATURES, 0.0))  # noqa: E731
    if net:
        xs = [x(2.0, 1.0, False), x(2.0, 1.0, False), x(1.0, 1.3, False)]
    else:  # under the 1.10 bar a changed cell can only exceed a bound below 1.10
        xs = [x(2.0, 1.0, False), x(1.0, 1.08, False)]
    bound = 1.25 if net else 1.05
    assert gen._side_verdict(xs, ("always", None), net) == "PASS"
    assert gen._side_verdict(xs, ("always", None), net, cell_bound=bound) == "FAIL"
    assert gen._side_verdict(xs, ("never", None), net, cell_bound=bound) == "VACUOUS"
