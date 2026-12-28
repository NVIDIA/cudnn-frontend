# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SDPA-backward heuristic's recommend contract (no GPU): every eligible
row lists exactly one entry, and the entry spells the tiles the lowering would
pick when handed no knobs -- so a recorded (engine_id, knobs) pins the kernel."""

import dataclasses
import pytest

import cudnn
from cudnn.sdpa.bwd import engines as bwd_engines
from cudnn.sdpa.bwd.config_sm120 import DEFAULT_TILES, padded_head_dims
from cudnn.sdpa.bwd.engines import SdpaBwdKnobs, mismatch
from cudnn.sdpa.bwd.heuristics import _DEFAULT_TILE_RESOLVERS, default_knobs, recommend
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts
from frost_test_utils import requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.cpu_only_test]  # mismatch() declines every row without the DSL


@pytest.fixture(autouse=True)
def _mock_target_for_cross_arch_contracts(monkeypatch):
    # This module probes Rubin rows on non-Rubin hosts too (the analyzer's cc faked to 10.7).  bwd mismatch() now carries the
    # fwd rows' sm_107a DSL gate (AGENTS.md Rule 7), so match the fake device with a fake compiler target -- exactly as the
    # fwd suites do; real Rubin runs use the real build.
    import torch
    from cudnn.frost import buffers

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)


_OFFERED = {
    "sdpa_bwd_sm120": 20600,
    "sdpa_bwd_sm80": 20601,
    "sdpa_bwd_sm90": 20634,
    "sdpa_bwd_sm90_f16_two_subgroup": 20639,
    "sdpa_bwd_sm100_f16_two_subgroup": 20640,
    "sdpa_bwd_sm100": 20602,
    "sdpa_bwd_sm100_d512_role_split": 20626,
    "sdpa_bwd_sm100_d512_2x2": 20627,
    "sdpa_bwd_sm100_mxfp8": 20603,
    "sdpa_bwd_sm107": 20604,  # retained record; delegated to the fixed native owner
    "sdpa_bwd_sm107_d256_f16_4x1": 20632,
    "sdpa_bwd_sm100_d192_fp8": 20613,
    "sdpa_bwd_sm107_fp8": 20605,
    "sdpa_bwd_sm107_mxfp8": 20606,
    "sdpa_bwd_sm107_d192": 20610,
    "sdpa_bwd_sm107_d256_envelope": 20638,
    "sdpa_bwd_sm100_d256": 20607,
    "sdpa_bwd_sm107_d512": 20608,
    "sdpa_bwd_sm100_d128": 20609,
    "sdpa_bwd_sm100_d128_recompute": 20628,
    "sdpa_bwd_sm100_d128_pair": 20629,
    "sdpa_bwd_sm100_d128_accumulation": 20630,
    "sdpa_bwd_sm100_d128_accumulation_2cta": 20631,
    "sdpa_bwd_sm120_f16_fused": 20618,
    "sdpa_bwd_sm80_f16_d64": 20619,
    "sdpa_bwd_sm80_f16_two_subgroup": 20620,
    "sdpa_bwd_sm120_f16_two_subgroup": 20621,
    "sdpa_bwd_sm100_d128_fp8_pair": 20622,
    "sdpa_bwd_sm100_d128_fp8_accumulation": 20623,
    "sdpa_bwd_sm100_mxfp8_pair": 20624,
    "sdpa_bwd_sm100_d256_mxfp8": 20625,
    "sdpa_bwd_sm89": 20635,
    "sdpa_bwd_sm89_f16_d64": 20636,
    "sdpa_bwd_d512_fp8": 20614,
    "sdpa_bwd_sm100_d256_fp8": 20641,
    "sdpa_bwd_d512_mxfp8": 20615,
    "sdpa_bwd_sm120_fp8": 20616,
    "sdpa_bwd_sm120_mxfp8": 20617,
}


# The SM80 two-subgroup body compiled for a later part: it lists after every row written for that part.
_SM80_BODY_ROW = {(9, 0): 20639, (10, 0): 20640, (10, 3): 20640, (10, 7): 20640}


def _own(plans, cc):
    """``plans`` without the SM80 body's row of ``cc``, which may only be the last entry."""
    row = _SM80_BODY_ROW.get(tuple(cc))
    if plans and plans[-1].engine_id == row:
        plans = plans[:-1]
    assert row not in [p.engine_id for p in plans]
    return plans


def _facts(**over):
    base = dict(is_backward=True, b=2, h_q=8, h_kv=8, s_q=256, s_kv=256, d_qk=128, d_v=128, dtype=cudnn.data_type.HALF, causal=True, device_cc=(12, 0))
    base.update(over)
    return SdpaGraphFacts(**base)


@pytest.mark.parametrize("d", [32, 40, 64, 128, 192, 256])
def test_sm120_row_lists_the_kernels_per_head_dim_default(d):
    plans = recommend("A", _facts(d_qk=d, d_v=d), _OFFERED)
    assert [p.engine_id for p in plans] == [20618]  # the fused body; the SM120 row keeps its packed and D > 256 bodies
    q_tile, kv_tile = DEFAULT_TILES[padded_head_dims(d, d)[0]]  # d=40 runs at the padded 64
    assert plans[0].knobs == SdpaBwdKnobs(tile_m=q_tile, tile_n=kv_tile)
    kt = cudnn.knob_type
    assert plans[0].knobs.to_public() == {kt.TILE_M: q_tile, kt.TILE_N: kv_tile}
    assert plans[0].mode is None and plans[0].cpp_index is None


def test_fixed_geometry_row_lists_no_knobs():
    # sm100 f16: the kernel takes no tile choice, so {} is the complete record.
    plans = _own(recommend("A", _facts(d_qk=512, d_v=512, device_cc=(10, 0)), _OFFERED), (10, 0))
    assert [(p.engine_id, p.knobs) for p in plans] == [(20626, None), (20627, None)]


def test_single_point_domain_row_lists_its_sole_tiles():
    facts = _facts(d_qk=256, d_v=256, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.HALF, is_mxfp8=True, device_cc=(10, 0))
    plans = recommend("A", facts, _OFFERED)
    assert [(p.engine_id, p.knobs) for p in plans] == [(20625, SdpaBwdKnobs(tile_m=128, tile_n=128))]  # the MXFP8 row's D256 chain


def test_listed_knobs_are_admissible_and_kind_does_not_matter():
    for facts in (_facts(), _facts(d_qk=256, d_v=256), _facts(d_qk=512, d_v=512, device_cc=(10, 0))):
        a = recommend("A", facts, _OFFERED)
        assert a and a == recommend("FALLBACK", facts, _OFFERED)
        for p in a:
            spec = next(s for s in bwd_engines.ENGINE_SPECS if _OFFERED.get(s.name) == p.engine_id)
            assert mismatch(spec.capabilities, facts, p.knobs) is None


def test_unoffered_rows_are_not_listed():
    assert recommend("A", _facts(), {"sdpa_bwd_sm100": 20602}) == []


def test_every_row_with_a_tile_choice_resolves_a_default():
    """A new row that advertises a tile domain must either be a single point
    or register a resolver -- otherwise its plan would be listed as {} while
    the kernel picks a tile of its own, the drift this heuristic removes."""
    for spec in bwd_engines.ENGINE_SPECS:
        caps = spec.capabilities
        if not caps.tile_ms and not caps.tile_ns:
            assert default_knobs(spec, _facts()) is None
            continue
        single_point = len(caps.tile_ms) == 1 and len(caps.tile_ns) == 1
        assert single_point or bwd_engines.policy_name(spec) in _DEFAULT_TILE_RESOLVERS, spec.name


@pytest.mark.parametrize(
    "cc, want",
    [((10, 7), [20632]), ((11, 0), [20607]), ((10, 0), [20607]), ((10, 3), [20607]), ((12, 0), [20618])],
    ids=["sm107", "sm110", "sm100", "sm103", "sm120"],
)
def test_sm107_half_row_lists_one_knobless_entry_on_the_rubin_line(cc, want):
    """The Rubin d256 bf16 / fp16 backward row (slot 4 -> 20632) is fixed-geometry: on cc 10.7-11.x it lists exactly one
    entry with NO knobs (``{}`` is the complete record), and off the Rubin line it is absent -- on the SM100 line the
    d256 half graph lists exactly the 2x2-datapath row (slot 7 -> 20607, knobless too; the sm100 d512 row's envelope floor
    is exclusive at 256), on SM120 only that line's own fused continuum body (20618, with its tiles) lists."""
    assert any(s.name == "sdpa_bwd_sm107" for s in bwd_engines.ENGINE_SPECS), "sdpa_bwd_sm107 is not registered (plan s7)"
    plans = _own(recommend("A", _facts(d_qk=256, d_v=256, dtype=cudnn.data_type.BFLOAT16, causal=False, device_cc=cc), _OFFERED), cc)
    assert [p.engine_id for p in plans] == want
    assert all(p.knobs is None for p in plans if p.engine_id in (20632, 20607)), "the d256 half rows have no tile axis: {} is the complete record"
    assert all(p.mode is None and p.cpp_index is None for p in plans)


@pytest.mark.parametrize(
    "cc, listed",
    [((10, 0), True), ((10, 3), True), ((10, 4), True), ((10, 5), True), ((10, 6), True), ((10, 7), False), ((12, 0), False), ((8, 0), False)],
    ids=["cc10.0", "cc10.3", "cc10.4", "cc10.5", "cc10.6", "cc10.7", "cc12.0", "cc8.0"],
)
def test_sm100_d256_row_lists_one_knobless_entry_on_the_sm100_line(monkeypatch, cc, listed):
    """The SM100 d256 bf16 / fp16 backward row (slot 7 -> 20607, the 2x2-datapath body) lists one knob-less entry on the
    SM100 line (cc 10.0-10.6: the row's ``sm_hi = 106`` admits every pre-Rubin Blackwell datacenter cc, like the MXFP8
    row) for the causal GQA graph too, and nowhere else (the other lines list their own rows); on the SM100 line it lists
    last for a head pair of its envelope (d = 128 below), and never for d = 512 or for a decode-shaped graph."""
    monkeypatch.setattr(bwd_engines, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.8.0")))
    assert any(s.name == "sdpa_bwd_sm100_d256" for s in bwd_engines.ENGINE_SPECS), "sdpa_bwd_sm100_d256 is not registered"
    facts = _facts(d_qk=256, d_v=256, h_kv=2, dtype=cudnn.data_type.BFLOAT16, causal=True, device_cc=cc)
    plans = _own(recommend("A", facts, _OFFERED), cc)
    assert (20607 in [p.engine_id for p in plans]) == listed, plans
    assert all(p.knobs is None for p in plans if p.engine_id == 20607), "fixed geometry: {} is the complete record"
    if listed:
        assert [p.engine_id for p in plans] == [20607]
        assert 20607 not in [p.engine_id for p in recommend("A", _facts(d_qk=512, d_v=512, device_cc=cc), _OFFERED)]
        expected = [20630, 20628, 20629] if cc in ((10, 0), (10, 3)) else [20628]
        assert [p.engine_id for p in _own(recommend("A", _facts(d_qk=128, d_v=128, device_cc=cc), _OFFERED), cc)] == expected + [20607]
        assert _own(recommend("A", _facts(d_qk=256, d_v=256, s_q=1, device_cc=cc), _OFFERED), cc) == []


@pytest.mark.parametrize("cc", [(10, 0), (10, 3)], ids=["cc10.0", "cc10.3"])
def test_sm100_d256_row_lists_ahead_of_the_d192_half_row_on_dense_graphs(monkeypatch, cc):
    """With the opt-in d192 half row offered too, a half-precision (192, 128) MHA backward lists the d256 row (its native
    192/128 geometry) before the d192 accumulation row on a dense graph, and the d192 THD row first on a packed one."""
    monkeypatch.setattr(bwd_engines, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.8.0")))
    offered = {**_OFFERED, "sdpa_bwd_sm100_d192": 20612}
    base = dict(d_qk=192, d_v=128, h_q=16, h_kv=16, dtype=cudnn.data_type.BFLOAT16, device_cc=cc)
    thd = dict(thd=True, max_total_seq_len_q=2 * 256, max_total_seq_len_kv=2 * 256)
    for causal in (False, True):
        assert [p.engine_id for p in _own(recommend("A", _facts(**base, causal=causal), offered), cc)] == [20607, 20612], causal
        assert [p.engine_id for p in _own(recommend("A", _facts(**base, causal=causal, **thd), offered), cc)] == [20612, 20607], causal


@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (10, 6), (10, 7), (11, 0)], ids=["cc10.0", "cc10.3", "cc10.6", "cc10.7", "cc11.0"])
def test_sm100_d128_dense_owners_keep_default_order(monkeypatch, cc):
    """Dense MHA offers recompute explicitly; grouped and THD retain the accumulation row, and dense grouped also lists the pair. The D256 geometry's
    head-pair envelope lists after them (the SM100 row on cc 10.0-10.6 and Thor, the cc 10.7 row on its own part), and after the pair alone for a
    grouped FP16 graph."""
    from cudnn.sdpa.bwd.d128_contract import ACCUMULATION_CCS, PAIR_CCS

    monkeypatch.setattr(bwd_engines, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.8.0")))
    facts = _facts(device_cc=cc)
    expected = [(20630, None), (20628, None)] if cc in ACCUMULATION_CCS else [(20628, None)]
    if cc in PAIR_CCS:
        expected.append((20629, None))
    envelope = [(20607, None)] if cc != (10, 7) else [(20638, None)]
    assert [(p.engine_id, p.knobs) for p in _own(recommend("A", facts, _OFFERED), cc)] == expected + envelope
    grouped = _own(recommend("A", _facts(device_cc=cc, h_kv=2, dtype=cudnn.data_type.BFLOAT16), _OFFERED), cc)
    two_cta = [(20631, None)] if cc != (11, 0) else []  # the two-CTA accumulation row keeps its named parts (no Thor)
    pair = [(20629, None)] if cc in PAIR_CCS else []  # an unspecified request keeps the deterministic pair, last of the row
    assert [(p.engine_id, p.knobs) for p in grouped] == ([(20630, None)] + two_cta + pair if cc in ACCUMULATION_CCS else []) + envelope
    assert ((10, 7) in ACCUMULATION_CCS) and ((10, 6) not in ACCUMULATION_CCS)  # the admitted parts are named, the envelope's hypothetical ccs are not
    half_grouped = _own(recommend("A", _facts(device_cc=cc, h_kv=2, dtype=cudnn.data_type.HALF), _OFFERED), cc)
    assert [(p.engine_id, p.knobs) for p in half_grouped] == pair + envelope


@pytest.mark.parametrize(
    "cc, d, want",
    [
        ((10, 7), 512, [20608]),
        ((11, 0), 512, [20626, 20627]),  # Thor: the SM100 d512 explicit rows (sm_extra)
        ((10, 7), 264, [20608]),
        ((10, 7), 504, [20608]),
        ((10, 0), 512, [20626, 20627]),
        ((10, 3), 512, [20626, 20627]),
        ((10, 7), 256, [20632]),
        ((10, 7), 128, [20630, 20628, 20629, 20638]),  # accumulation default, explicit recompute, the pair, then the D256-geometry envelope; never the d512 row
        ((11, 0), 128, [20630, 20628, 20607]),  # Thor: the SM100 d128 rows (sm_extra), the cc 10.7 order, then the D256 row's envelope
        ((12, 0), 512, [20621]),  # SM120's two-subgroup body
        ((9, 0), 512, []),  # no row written for cc 9.0 above D256
        ((9, 0), 128, [20634]),  # the key-owner chain
    ],
    ids=[
        "sm107-d512",
        "sm110-d512",
        "sm107-d264",
        "sm107-d504",
        "sm100-d512",
        "sm103-d512",
        "sm107-d256",
        "sm107-d128",
        "sm110-d128",
        "sm120-d512",
        "sm90-d512",
        "sm90-d128",
    ],
)
def test_sm107_d512_row_lists_one_knobless_entry_on_the_rubin_line(monkeypatch, cc, d, want):
    """The cc 10.7 d512 bf16 / fp16 backward row (slot 8 -> 20608) is fixed-geometry: on the Rubin line (cc 10.7-11.x) a
    d in (256, 512] graph lists exactly one entry with NO knobs (``{}`` is the complete record); the SM100 line keeps its
    explicit d512 owners (20626 then 20627); d = 256 on the Rubin line stays the d256 row's (20632: the envelope floor is exclusive at 256);
    d = 128 on cc 10.7 lists accumulation, explicit recompute, the pair and last the D256-geometry envelope; past that range (cc 11.0) neither is listed,
    on SM120 the native wide row lists its 16x16 tile pair. The SM80 body's trailing row of a part is set aside (``_own``)."""
    monkeypatch.setattr(bwd_engines, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.8.0")))
    assert any(s.name == "sdpa_bwd_sm107_d512" for s in bwd_engines.ENGINE_SPECS), "sdpa_bwd_sm107_d512 is not registered"
    plans = _own(recommend("A", _facts(d_qk=d, d_v=d, dtype=cudnn.data_type.BFLOAT16, causal=False, device_cc=cc), _OFFERED), cc)
    assert [p.engine_id for p in plans] == want
    assert all(
        p.knobs is None for p in plans if p.engine_id in (20626, 20627, 20632, 20608)
    ), "the fixed-geometry rows have no tile axis: {} is the complete record"
    assert all(p.mode is None and p.cpp_index is None for p in plans)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", sorted(_SM80_BODY_ROW), ids=lambda cc: f"cc{cc[0]}.{cc[1]}")
def test_sm80_body_row_lists_last_on_later_parts(monkeypatch, cc):
    """The SM80 two-subgroup body compiled for a later part lists once, after every row written for that part, with no
    knobs, and alone where no such row serves the graph."""
    from cudnn.frost import buffers

    monkeypatch.setattr(bwd_engines, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    row = _SM80_BODY_ROW[cc]
    dense = dict(device_cc=cc, dtype=cudnn.data_type.BFLOAT16)
    for over in (dict(), dict(d_qk=64, d_v=64), dict(d_qk=256, d_v=256), dict(d_qk=512, d_v=512), dict(d_qk=64, d_v=128), dict(d_qk=256, d_v=256, s_q=1)):
        plans = recommend("A", _facts(**dense, **over), _OFFERED)
        assert plans and (plans[-1].engine_id, plans[-1].knobs) == (row, None) and [p.engine_id for p in plans].count(row) == 1, (over, plans)
    assert [p.engine_id for p in recommend("A", _facts(**dense, d_qk=576, d_v=512), _OFFERED)] == [row]


@pytest.mark.parametrize(
    "cc, want", [((10, 7), [20605]), ((10, 0), [20641, 20614]), ((10, 3), [20641, 20614]), ((12, 0), [20616])], ids=["sm107", "sm100", "sm103", "sm120"]
)
def test_d256_fp8_architecture_owner(cc, want):
    """The per-tensor FP8 d256 backward row (slot 5 -> 20605): one knob-less entry for an E4M3 ``sdpa_fp8_backward``
    graph with FP8 gradients on Rubin; SM100/103 list the D256 chain (20641) ahead of 20614, and SM120 uses 20616."""
    assert any(s.name == "sdpa_bwd_sm107_fp8" for s in bwd_engines.ENGINE_SPECS), "sdpa_bwd_sm107_fp8 is not registered (plan s7)"
    facts = _facts(d_qk=256, d_v=256, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.FP8_E4M3, is_fp8=True, causal=True, device_cc=cc)
    plans = recommend("A", facts, _OFFERED)
    assert [(p.engine_id, p.knobs) for p in plans] == [(e, None) for e in want]


@pytest.mark.parametrize(
    "cc, want",
    [((10, 7), [20606]), ((11, 0), []), ((10, 0), [20625]), ((10, 3), [20625]), ((12, 0), [20617])],
    ids=["sm107", "sm110", "sm100", "sm103", "sm120"],
)
def test_sm107_mxfp8_row_lists_one_knobless_entry_on_the_rubin_line(cc, want):
    """The block-scale MXFP8 d256 backward row (slot 6 -> 20606): one knob-less entry for an E4M3 ``sdpa_mxfp8_backward`` graph
    with bf16 gradients on the Rubin line (the sm107 rows have no tile axis, unlike the SM100 MXFP8 row's single-point domain);
    on the SM100 line only that line's own D256 chain (20625, the 20603 row's body) lists; on SM120 only its own MXFP8 row (20617)."""
    assert any(s.name == "sdpa_bwd_sm107_mxfp8" for s in bwd_engines.ENGINE_SPECS), "sdpa_bwd_sm107_mxfp8 is not registered"
    facts = _facts(d_qk=256, d_v=256, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16, is_mxfp8=True, causal=True, device_cc=cc)
    plans = recommend("A", facts, _OFFERED)
    assert [p.engine_id for p in plans] == want
    assert all(p.knobs is None for p in plans if p.engine_id == 20606), "the Rubin MXFP8 row has no tile axis: {} is the complete record"


@pytest.mark.parametrize("cc", [(10, 0), (10, 7)], ids=["sm100", "sm107"])
def test_d192_fp8_pair_is_the_first_trailing_fallback(monkeypatch, cc):
    """FP8 D192/V128 backward keeps the backend first; behind it the shared pair (20613) precedes cc 10.7's native body (20605)."""
    from cudnn.engines.heuristics import is_backend_block, is_last_resort
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.bwd import heuristics

    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    offered = next(f for f in MANIFEST if f.name == "frost_sdpa_bwd").offered_ids()
    facts = _facts(
        device_cc=cc, d_qk=192, d_v=128, h_q=8, h_kv=8, s_q=4096, s_kv=4096, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.FP8_E4M3, is_fp8=True
    )
    tags = ["backend" if is_backend_block(p) else "last_resort" if is_last_resort(p) else p.engine_id for p in heuristics.propose("A", facts, offered)]
    assert tags[:3] == ["backend", "last_resort", 20613], tags
    if cc == (10, 7):
        assert 20605 in tags[3:], tags


@pytest.mark.parametrize("dt", ["fp8", "mxfp8"])
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
def test_sm100_quantized_bodies_are_offered_by_default_and_bounded_outside_their_box(monkeypatch, dt, cc):
    """The SM100 / SM103 FP8 and MXFP8 bodies are offered by default. Each graph is either led by a body or ranked behind the
    backend and LAST_RESORT, never between them; graphs outside the measured box (unequal lengths, unmeasured gradient
    dtypes, D192, deterministic per-tensor FP8, the FP8 D128 pair on cc 10.7) trail; the FROST opt-in keeps a body first everywhere. Which in-box classes lead is a measured verdict
    (studies sm100_fp8_bwd_default_20261201 and, for S off the 128-key tile, sm100_fp8_bwd_offtile_20261201) and is not asserted here."""
    from cudnn.engines.heuristics import is_backend_block, is_last_resort
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.bwd import heuristics

    family = next(f for f in MANIFEST if f.name == "frost_sdpa_bwd")
    bodies = ("sdpa_bwd_sm100_d128_fp8_pair", "sdpa_bwd_sm100_d128_fp8_accumulation", "sdpa_bwd_sm100_mxfp8_pair")
    assert not any(family.slots[n].opt_in for n in bodies)
    fp8 = dt == "fp8"
    base = dict(device_cc=cc, h_q=8, h_kv=8, s_q=4096, s_kv=4096, dtype=cudnn.data_type.FP8_E4M3, is_fp8=fp8, is_mxfp8=not fp8)
    base["dtype_o"] = cudnn.data_type.FP8_E4M3 if fp8 else cudnn.data_type.BFLOAT16
    tag = lambda p: "backend" if is_backend_block(p) else "last_resort" if is_last_resort(p) else "frost"

    def order(**over):
        plans = heuristics.propose("A", _facts(**{**base, **over}), _OFFERED)
        assert [p.engine_id for p in plans if tag(p) == "frost"], ("no quantized body admits the graph", over)
        tags = [tag(p) for p in plans]
        return [t for i, t in enumerate(tags) if i == 0 or t != tags[i - 1]]  # a row's bodies list together

    lead, trail = ["frost"], ["backend", "last_resort", "frost"]
    in_box = (dict(h_kv=1), dict(), dict(h_kv=1, causal=False), dict(d_qk=64, d_v=64, window_left=127))
    off_tile = dict(s_q=4000, s_kv=4000)
    in_box += (off_tile, dict(h_kv=1, causal=False, **off_tile), dict(d_qk=64, d_v=64, window_left=127, **off_tile))
    if not fp8:  # deterministic D64 has an MXFP8 body only
        in_box += (dict(d_qk=64, d_v=64, h_kv=1, window_left=127, deterministic=True),)
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    for over in in_box:
        assert order(**over) in (lead, trail), over
    wrong_dtype_o = cudnn.data_type.BFLOAT16 if fp8 else cudnn.data_type.HALF
    outside = [dict(h_kv=1, s_kv=512), dict(s_q=4000, s_kv=3968), dict(h_kv=1, dtype_o=wrong_dtype_o), dict(d_qk=192, d_v=128, h_kv=1)]
    if fp8:  # deterministic per-tensor FP8 was not in the study
        outside += [dict(device_cc=(10, 7), h_kv=1), dict(h_kv=1, deterministic=True)]
    for over in outside:
        if over.get("d_qk") == 192 and fp8:
            continue  # no FP8 D192 body admits GQA; test_d192_fp8_pair_is_the_first_trailing_fallback orders the MHA graph
        assert order(**over) == trail, over
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    for over in in_box:
        assert order(**over) == lead, over


def test_trail_only_rows_rank_behind_the_backend(monkeypatch):
    """The default rows with no measured lead shard sit after the LAST_RESORT marker: behind every requested mode's
    backend block (a correctness fallback for graphs the backend declines); the FROST opt-in keeps them first."""
    from cudnn.engines.base import PlanConfig
    from cudnn.engines.heuristics import is_backend_block, is_last_resort
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.bwd import heuristics

    tag = lambda p: "backend" if is_backend_block(p) else "last_resort" if is_last_resort(p) else "frost"
    family = next(f for f in MANIFEST if f.name == "frost_sdpa_bwd")
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    specs = {s.name: s for s in bwd_engines.ENGINE_SPECS}
    for name in heuristics.TRAIL_ONLY_ROWS:
        # A delegating row never runs itself: its default-offered explicit owners are what trails.
        owners = sorted(specs[name].capabilities.delegated) or [name]
        offered = [n for n in owners if not family.slots[n].opt_in]
        assert offered, name
        for owner in offered:
            eid = _OFFERED[owner]
            monkeypatch.setattr(heuristics, "recommend", lambda kind, facts, offered, eid=eid: [PlanConfig(eid, None)])
            # d256: no study timed these head dims, so no placement_table entry lifts the row
            assert [tag(p) for p in heuristics.propose("A", _facts(d_qk=256, d_v=256), _OFFERED)] == ["backend", "last_resort", "frost"], owner
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    assert [tag(p) for p in heuristics.propose("A", _facts(), _OFFERED)] == ["frost"]


def test_sm90_square_study_lifts_squares_of_its_own_request_mode(monkeypatch):
    """A ``sm90_bwd_`` entry answers the square graphs of its class: a non-square graph keyed the same keeps trailing (the study
    timed squares only), and a deterministic graph keys its own ``prefill_det`` class."""
    from cudnn.sdpa import placement_table as pt
    from cudnn.sdpa.bwd import heuristics

    spec = {s.name: s for s in bwd_engines.ENGINE_SPECS}["sdpa_bwd_sm90"]
    square = _facts(dtype=cudnn.data_type.BFLOAT16, device_cc=(9, 0), causal=False, s_q=4096, s_kv=4096)
    key = pt.class_key("sdpa_bwd_sm90", square)
    monkeypatch.setattr(pt, "TABLE", {key: pt.Entry("always", None, "sm90_bwd_property")})
    assert heuristics._lifted(spec, square)
    chunk = dataclasses.replace(square, s_q=2048)
    assert pt.class_key("sdpa_bwd_sm90", chunk) == key and not heuristics._lifted(spec, chunk)
    det = dataclasses.replace(square, deterministic=True)
    assert pt.class_key("sdpa_bwd_sm90", det)[4] == "prefill_det" and not heuristics._lifted(spec, det)


@pytest.mark.parametrize("row,cc", [("sdpa_bwd_sm120", (12, 1)), ("sdpa_bwd_sm80", (8, 0)), ("sdpa_fwd_prefill_sm120", (12, 0))])
def test_short_square_class_does_not_reclassify_other_measured_rows(row, cc):
    from cudnn.sdpa import placement_table as pt

    for s in (5, 16, 63, 127, 128, 129):
        assert pt.class_key(row, _facts(s_q=s, s_kv=s, device_cc=cc))[4] == "prefill"


@pytest.mark.parametrize("sq,sk,phase", [(1, 1, "q1"), (4, 4, "mtp"), (5, 7, "prefill"), (127, 128, "prefill")])
def test_sm120_short_square_split_preserves_other_phases(sq, sk, phase):
    from cudnn.sdpa import placement_table as pt

    assert pt.class_key("sdpa_bwd_sm120", _facts(s_q=sq, s_kv=sk))[4] == phase


@pytest.mark.L0
@pytest.mark.parametrize("d, cc", [(128, (10, 0)), (128, (10, 3)), (128, (10, 7)), (256, (10, 0))])
def test_thd_lead_boxes_on_capacity_shaped_declarations(monkeypatch, d, cc):
    """A THD graph whose S_q spans the whole declared token total over a bucketed batch (TransformerEngine's backward:
    B = 32, S_q = token capacity) trails the backend in the d256 lead box and leads in the d128 box (the d128 grids follow
    the packed totals). The same tokens declared with S_q the longest sequence lead in both, however wide the batch, and so
    does a single sequence spanning the total. Through propose(), the plan list a framework gets: for d256 the backend comes
    first from the box's minimum batch on, with the FROST plans still offered behind it, and FROST leads one sequence below
    it; for d128 FROST leads at B = 32."""
    from cudnn.engines.heuristics import is_backend_block, is_last_resort
    from cudnn.sdpa.bwd import heuristics
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == ("sdpa_bwd_sm100_d128" if d == 128 else "sdpa_bwd_sm100_d256"))
    defers = d == 256
    cap = 8192

    def leads(b, s_q, total):
        f = _facts(device_cc=cc, d_qk=d, d_v=d, dtype=cudnn.data_type.BFLOAT16, h_q=16, h_kv=4, b=b, s_q=s_q, s_kv=s_q, thd=True, padded=True)
        return heuristics._leads(spec, dataclasses.replace(f, max_total_seq_len_q=total, max_total_seq_len_kv=total))

    assert leads(32, cap, cap) != defers  # TransformerEngine's declaration
    assert leads(8, 1024, 7 * 1024) and leads(48, 1024, 7 * 1024)  # S_q = the longest sequence
    assert leads(1, cap, cap)  # one sequence spanning the total

    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)

    def order(b):
        f = _facts(device_cc=cc, d_qk=d, d_v=d, dtype=cudnn.data_type.BFLOAT16, h_q=16, h_kv=4, b=b, s_q=cap, s_kv=cap, thd=True, padded=True)
        f = dataclasses.replace(f, max_total_seq_len_q=cap, max_total_seq_len_kv=cap)
        return ["backend" if is_backend_block(p) else "last_resort" if is_last_resort(p) else "frost" for p in heuristics.propose("A", f, _OFFERED)]

    if not defers:
        assert order(32)[0] == "frost", order(32)
        return
    k = heuristics.SM100_D256_CAPACITY_MIN_B
    at_k, below = order(k), order(k - 1)
    assert at_k[0] == "backend" and "frost" in at_k, at_k
    assert below[0] == "frost", below


def _order(plans):
    from cudnn.engines.heuristics import is_backend_block, is_last_resort

    return ["backend" if is_backend_block(p) else "last_resort" if is_last_resort(p) else p.engine_id for p in plans]


def test_sm100_fp8_d64_gqa_leads_on_the_measured_part_only(monkeypatch):
    """Unwindowed D64 GQA on the per-tensor FP8 row leads on cc 10.0 only: with E4M3 gradients and no determinism request the
    row's first body (accumulation) runs ahead of the backend on causal squares and mask-free graphs; the pair leads a
    deterministic request or FP16 gradients up to the box's key-tile count, and FP16-gradient mask-free graphs past it where
    the conditions hold. cc 10.3 keeps the backend first."""
    from cudnn.sdpa.bwd import heuristics

    monkeypatch.setattr(bwd_engines, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    e4m3 = cudnn.data_type.FP8_E4M3
    base = _facts(device_cc=(10, 0), dtype=e4m3, dtype_o=e4m3, is_fp8=True, d_qk=64, d_v=64, b=8, h_q=32, h_kv=8, s_q=1024, s_kv=1024)
    assert _order(heuristics.propose("A", base, _OFFERED))[:2] == [20623, 20622]
    assert _order(heuristics.propose("A", dataclasses.replace(base, device_cc=(10, 3)), _OFFERED))[0] == "backend"
    bound = heuristics.SM100_FP8_D64_GQA_PAIR_MAX_KV_TILES
    det = dataclasses.replace(base, deterministic=True)
    half = dataclasses.replace(base, dtype_o=cudnn.data_type.HALF)
    for graph in (det, half):
        for causal in (True, False):
            tiles = bound[(graph.deterministic, causal)]
            inside, past = (dataclasses.replace(graph, causal=causal, s_q=128 * t, s_kv=128 * t) for t in (tiles, tiles + 1))
            assert heuristics._sm100_fp8_d64_gqa_leads(inside) and _order(heuristics.propose("A", inside, _OFFERED))[0] == 20622, (graph, causal)
            assert _order(heuristics.propose("A", past, _OFFERED))[0] == "backend", (graph, causal)
    short = dataclasses.replace(half, causal=False, s_q=256, s_kv=8192)
    assert heuristics._sm100_fp8_d64_gqa_leads(short) and _order(heuristics.propose("A", short, _OFFERED))[0] == 20622
    # Off the key tile the FP16-gradient mask-free lead past the box needs enough key tiles: 88 trails, 96 leads.
    below, above = (dataclasses.replace(half, causal=False, b=1, s_q=256, s_kv=s_kv) for s_kv in (1281, 1409))
    assert _order(heuristics.propose("A", below, _OFFERED))[0] == "backend"
    assert _order(heuristics.propose("A", above, _OFFERED))[0] == 20622
