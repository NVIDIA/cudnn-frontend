# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SDPA-forward heuristic's recommend contract.

Unit tier (no GPU): recommend() emits ordered COMPLETE knob assignments — the
same engine repeated with different sets, every set admissible, no cartesian
blowup, cross-axis constraints never emitted, mode never on an entry.

Executable tier (SM100): explicit public knob assignments build independently
of recommendation order. The split plan carves its partial slabs from caller
workspace, recombines correctly (O and Stats), and its (engine_id, knobs)
record replays on a fresh graph.
"""

import math

import pytest
import torch

import cudnn
from cudnn.engines import manifest
from cudnn.engines.base import PlanConfig
from cudnn.sdpa.fwd import engines
from cudnn.engines.heuristics import _assemble
from cudnn.sdpa.fwd.heuristics import _MAX_SETS_PER_ENGINE, recommend
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts
from cudnn.sdpa.fwd.kernels.sm107 import mxfp8_contract as sm107_mxfp8
from cudnn.sdpa.fwd.kernels.sm120 import half_exact_contract as sm120_half
from cudnn.sdpa.fwd.kernels.sm120 import quantized_general_contract as sm120_quant_general
from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL

from cudnn.sdpa.fwd.kernels.sm100.d256_f16_contract import LOOKAHEAD, SWAP_AB
from cudnn.sdpa.fwd.kernels.sm100.d512_f16_contract import ROLE_SPLIT, TWO_BY_TWO

_LEGACY_F16 = "sdpa_fwd_prefill_sm100"
_F16 = "sdpa_fwd_sm100_d128_multi_q"
_SMALL_FP8 = {
    "sdpa_fwd_sm100_d128_fp8_multi_q": 20527,
    "sdpa_fwd_sm100_d128_fp8_dual_kv": 20528,
    "sdpa_fwd_sm100_d128_fp8_swap_ab": 20529,
}
_OFFERED = {
    _F16: 20500,
    _LEGACY_F16: 20511,
    "sdpa_fwd_sm100_d64_quadrant": 20536,
    "sdpa_fwd_prefill_sm100_fp8": 20501,
    LOOKAHEAD: 20519,
    SWAP_AB: 20520,
    ROLE_SPLIT: 20521,
    TWO_BY_TWO: 20522,
    "sdpa_fwd_sm100_d192_multi_q": 20531,
    "sdpa_fwd_sm100_d128_single_q": 20532,
    "sdpa_fwd_sm100_d512_fp8_role_split": 20523,
    "sdpa_fwd_sm100_d256_fp8_single_q": 20524,
    "sdpa_fwd_sm100_d192_fp8_multi_q": 20525,
    **_SMALL_FP8,
}
_HALF_IDS = (20500, 20511, 20519, 20520, 20521, 20522, 20531, 20532, 20536)


def _spec_for_plan(plan):
    """Resolve the implementation belonging to this fixture's recorded candidate."""
    return next(spec for spec in engines.ENGINE_SPECS if _OFFERED.get(spec.name) == plan.engine_id)


@pytest.fixture
def sm107_metadata_target(monkeypatch):
    """Heuristic unit tests model a supported target independently of the worker's DSL."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)


def _facts(**over):
    base = dict(
        b=1,
        h_q=4,
        h_kv=4,
        s_q=128,
        s_kv=8192,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.HALF,
        causal=True,
        device_cc=(10, 0),
        device_sm_count=148,
    )
    base.update(over)
    return SdpaGraphFacts(**base)


@pytest.mark.L0
def test_recommend_emits_multiple_complete_sets_per_engine():
    plans = recommend("A", _facts(), _OFFERED)
    f16 = [p for p in plans if p.engine_id in _HALF_IDS]
    assert len(f16) >= 3, "expected sched + split runners behind the primary"
    for p in f16:
        k = p.knobs
        # Complete assignment: every axis the row declares carries a value.
        assert None not in (k.sched_policy, k.tile_m, k.tile_n, k.cga, k.split_kv)
        assert p.mode is None and p.cpp_index is None
    assert len({p.knobs for p in f16}) == len(f16), "duplicate knob sets emitted"
    assert len(f16) <= _MAX_SETS_PER_ENGINE


@pytest.mark.L0
def test_recommend_primary_reproduces_the_derived_scheduler():
    # Behavior preservation on the UNSPLIT leg: the first set carries exactly
    # what the adapter's internal derivation historically chose (causal + small
    # working set -> LPT_L2; mask-free -> NATURAL with no sched runners). A
    # grid that fills the machine never splits, so it reads the derivation
    # straight off the primary.
    # d128 f16 causal at S_kv=8192 (4 MiB of K+V per head) now leads with plain
    # LPT (heuristics._SM100_D128_LPT_L2_MIN_BYTES: B200-measured, LPT_L2 only
    # pays off from ~16 MiB per head); the 32K graph keeps the L2 grouping.
    causal = recommend("A", _facts(s_q=8192), _OFFERED)
    assert causal[0].knobs.split_kv == 1 and causal[0].knobs.sched_policy == 1  # SCHED_LPT
    long_causal = recommend("A", _facts(s_q=32768, s_kv=32768), _OFFERED)
    assert long_causal[0].knobs.split_kv == 1 and long_causal[0].knobs.sched_policy == 2  # SCHED_LPT_L2
    dense = recommend("A", _facts(causal=False), _OFFERED)
    dense_f16 = [p for p in dense if p.engine_id in _HALF_IDS]
    assert dense_f16[0].knobs.sched_policy == 0  # SCHED_NATURAL
    assert all(p.knobs.sched_policy == 0 for p in dense_f16), "mask-free graphs gain nothing from LPT runners"


@pytest.mark.L0
def test_recommend_packs_gqa_under_a_band_on_sm100():
    """SM100 rows pack a GQA group under a diagonal band at prefill S_q (llama
    3.1 layer: 64/8 heads, S=2048 causal), unpacked as the runner-up; a dense
    graph of the same shape keeps the decode rule (unpacked first); MHA never
    packs (heuristics._sm100_banded_gqa_packs)."""
    llama = dict(b=2, h_q=64, h_kv=8, s_q=2048, s_kv=2048)
    rows = (
        (20500, dict(dtype=cudnn.data_type.HALF)),
        (20527, dict(dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.FP8_E4M3, is_fp8=True)),
    )
    for eid, dt in rows:
        plans = [p for p in recommend("A", _facts(causal=True, **dt, **llama), _OFFERED) if p.engine_id in (_HALF_IDS if eid == 20500 else (eid,))]
        assert plans and plans[0].knobs.pack_gqa is True and False in {p.knobs.pack_gqa for p in plans}, (eid, [p.knobs for p in plans])
        window = [
            p for p in recommend("A", _facts(causal=True, window_left=127, **dt, **llama), _OFFERED) if p.engine_id in (_HALF_IDS if eid == 20500 else (eid,))
        ]
        assert window and window[0].knobs.pack_gqa is True, (eid, window[0].knobs)
        dense = [p for p in recommend("A", _facts(causal=False, **dt, **llama), _OFFERED) if p.engine_id in (_HALF_IDS if eid == 20500 else (eid,))]
        assert dense and dense[0].knobs.pack_gqa is False, (eid, dense[0].knobs)
        mha = [
            p for p in recommend("A", _facts(causal=True, **dt, **{**llama, "h_kv": 64}), _OFFERED) if p.engine_id in (_HALF_IDS if eid == 20500 else (eid,))
        ]
        assert mha and all(p.knobs.pack_gqa is False for p in mha), (eid, [p.knobs for p in mha])


@pytest.mark.L0
def test_recommend_packs_partial_gqa_group_on_decode_shapes():
    # 96 query heads over 8 KV heads (G=12) at S_q=1: 12 does not divide the
    # 128-row tile, but 4 does -- the d128 f16 flavor packs 4 heads per token
    # row-group (partial PackGQA), and the packed set leads like any other
    # decode-shaped GQA graph, unpacked as the runner-up.
    f16 = [p for p in recommend("A", _facts(h_q=96, h_kv=8, s_q=1, causal=False), _OFFERED) if p.engine_id in _HALF_IDS]
    assert f16[0].knobs.pack_gqa is True and False in {p.knobs.pack_gqa for p in f16}, [p.knobs for p in f16]
    # G=3 shares no factor with the tile: no packed set is proposed.
    f16 = [p for p in recommend("A", _facts(h_q=24, h_kv=8, s_q=1, causal=False), _OFFERED) if p.engine_id in _HALF_IDS]
    assert f16 and all(p.knobs.pack_gqa is False for p in f16), [p.knobs for p in f16]


@pytest.mark.L0
def test_split_model_sees_the_partial_pack_group_not_the_gqa_ratio(monkeypatch):
    """The split-KV wave-cost model is fed the PACKED launch.  Under partial
    PackGQA the kernel launches ``h_q // p`` packed heads (96/8, p=4: 24 packed
    heads of s_q*4 rows), not ``h_q // G`` (8): fed G, the model saw a 3x
    smaller grid and over-proposed the split on the GLM decode shape (b=1:
    split 8 instead of 2; b=2..4: a split where the packed grid already fills
    the machine).  Both launches the model compares -- the split leg and the
    unsplit runner-up -- must carry p.  The packed leg rides the d128 DECODE
    tile (S_q * p = 4 <= 128 rows: TILE_CGA_M=1, one CTA per tile), so the
    model is fed ctas_per_tile=1 and levels the 24 x b grid over 148 SMs with
    split 4 / 2 / 1 at b = 1 / 2 / 4 (2 / 1 / 1 while the leg rode the cga2
    prefill tile)."""
    import cudnn.sdpa.fwd.heuristics as heur

    seen = []
    real = heur.choose_split_kv

    def recording(**kw):
        seen.append(kw)
        return real(**kw)

    monkeypatch.setattr(heur, "choose_split_kv", recording)
    for b, want in ((1, 4), (2, 2), (4, 1)):
        seen.clear()
        facts = _facts(b=b, h_q=96, h_kv=8, s_q=1, s_kv=4096, causal=False, dtype=cudnn.data_type.BFLOAT16)
        f16 = [p for p in recommend("A", facts, _OFFERED) if p.engine_id in _HALF_IDS]
        assert seen, "the split leg never consulted the wave-cost model"
        # Geometry runners now consult the model too. Packed candidates carry
        # p=4 (24 head groups), unpacked ones carry all 96 heads; no candidate
        # may mistake the GQA ratio G=12 for p and model only eight heads.
        assert {kw["heads_q"] for kw in seen} == {24, 96}
        for kw in seen:
            assert kw["q_tiles"] == 1
            assert kw["unsplit_launch"] is not None and kw["unsplit_launch"].heads_q == kw["heads_q"], kw["unsplit_launch"]
            # The combine still reduces the graph's own (S_q, H, B) rows.
            assert kw["combine_rows"] == 1 * 96 * b
        assert f16[0].knobs.pack_gqa is True and f16[0].knobs.cga == 1 and f16[0].knobs.split_kv == want, (b, f16[0].knobs)
        # Exactly the split the model gives the 24-packed-head geometry on the decode tile.
        assert f16[0].knobs.split_kv == real(q_tiles=1, heads_q=24, batch=b, kv_tiles=32, sm_count=148, combine_rows=96 * b, ctas_per_tile=1)


@pytest.mark.L0
def test_split_and_scheduler_stay_coupled_whichever_leads():
    """A split set rides the plain scheduler — structural, so it must bind the
    PRIMARY too, not just the runner-ups. config_sm120 raises outright on
    split_kv > 1 under an LPT remap, so an LPT+split set is unbuildable there.
    Regression: flipping the split to lead once let it inherit the derived
    LPT_L2 policy on causal graphs."""
    for f in (_facts(), _facts(causal=False), _facts(s_q=8192), _facts(h_q=1, h_kv=1)):
        for p in recommend("A", f, _OFFERED):
            if (p.knobs.split_kv or 1) > 1:
                assert p.knobs.sched_policy == 0, f"split set on a non-plain scheduler: {p.knobs}"


@pytest.mark.L0
def test_recommend_split_leads_and_respects_structure():
    # A split the wave-cost model asks for is what a plain build_plans() runs,
    # with no-split behind it for autotune / select_plan. Sweep justifying the
    # lead (B300, ar_dit chunked prefill, bf16 B1xH9xD128, S_kv=62208, no mask):
    #   S_q=985   0.955 ms -> 0.556 ms (split 4, 1.72x)
    #   S_q=2048  0.960 ms -> 0.722 ms (split 2, 1.33x)
    #   S_q>=4096 unchanged (model declines to split a full grid)
    plans = [p for p in recommend("A", _facts(causal=False), _OFFERED) if p.engine_id in _HALF_IDS]
    assert plans[0].knobs.split_kv > 1, "an underfilled grid runs the split the model chose"
    assert any(p.knobs.split_kv == 1 for p in plans), "no-split must stay reachable as the runner-up"
    for bad in (dict(thd=True, padded=True), dict(padded=True), dict(s_q=8192)):
        got = [p for p in recommend("A", _facts(**bad), _OFFERED) if p.engine_id in _HALF_IDS]
        assert all(p.knobs.split_kv == 1 for p in got), f"split emitted under {bad}"
    # A sink no longer suppresses the split on the half flavors: the partials are
    # sink-free and the combine folds the sink once (gpt-oss decode at b=1 ran
    # unsplit before, 10x behind the split kernels).
    with_sink = [p for p in recommend("A", _facts(has_sink=True), _OFFERED) if p.engine_id in _HALF_IDS]
    assert with_sink[0].knobs.split_kv > 1, "a sink graph splits like the sink-free one"


@pytest.mark.L0
def test_recommend_every_set_is_admissible():
    facts = _facts()
    for p in recommend("A", facts, _OFFERED):
        spec = next(s for s in engines.ENGINE_SPECS if _OFFERED.get(s.name) == p.engine_id)
        assert engines.mismatch(spec.capabilities, facts, p.knobs) is None


@pytest.mark.L0
@pytest.mark.parametrize("b,h", [(65536, 1), (1, 65536)], ids=["batch", "heads"])
def test_grid_past_65535_rides_the_flat_lpt_grid(b, h):
    """#1573: NATURAL launches heads and batch on gridDim.y/z, capped at 65535 by CUDA."""
    facts = _facts(b=b, h_q=h, h_kv=h, s_q=128, s_kv=64, d_qk=64, d_v=64, causal=False)
    caps = next(s for s in engines.ENGINE_SPECS if s.name == _F16).capabilities
    natural = engines.SdpaFwdKnobs(sched_policy=SCHED_NATURAL, tile_m=128, tile_n=128, cga=1, pack_gqa=False, split_kv=1)
    assert "gridDim.y/z" in engines.mismatch(caps, facts, natural)
    # The split-KV combine launches heads and batch on y/z whatever the scheduler.
    split_lpt = engines.SdpaFwdKnobs(sched_policy=SCHED_LPT, tile_m=128, tile_n=128, cga=1, pack_gqa=False, split_kv=2)
    assert "split-KV combine" in engines.launch_grid_mismatch(caps, facts, split_lpt)
    for kind in ("A", "FALLBACK"):
        plans = [p for p in recommend(kind, facts, _OFFERED) if p.engine_id in _HALF_IDS]
        assert plans, kind
        assert all(p.knobs.sched_policy in (SCHED_LPT, SCHED_LPT_L2) and (p.knobs.split_kv or 1) == 1 for p in plans), [p.knobs for p in plans]
    control = _facts(b=65535, h_q=1, h_kv=1, s_q=128, s_kv=64, d_qk=64, d_v=64, causal=False)
    assert engines.mismatch(caps, control, natural) is None
    assert recommend("A", control, _OFFERED)[0].knobs.sched_policy == SCHED_NATURAL


@pytest.mark.L0
def test_packed_thd_split_keeps_batch_off_the_grid():
    """#1573: the packed THD combine launches ((t_q+3)//4, heads, 1), so only heads meet the 65535 cap."""
    caps = next(s for s in engines.ENGINE_SPECS if s.name == _F16).capabilities
    split = engines.SdpaFwdKnobs(sched_policy=SCHED_LPT, tile_m=128, tile_n=128, cga=1, pack_gqa=False, split_kv=2)
    thd = dict(s_q=8, s_kv=2048, causal=False, thd=True, max_total_seq_len_q=8)
    facts = _facts(b=65536, h_q=1, h_kv=1, **thd)
    assert engines.packed_thd_split(caps, facts, split)
    assert engines.launch_grid_mismatch(caps, facts, split) is None
    heads = _facts(b=1, h_q=65536, h_kv=65536, **thd)
    assert "packed split-KV combine" in engines.launch_grid_mismatch(caps, heads, split)


@pytest.mark.L0
@pytest.mark.parametrize(
    "engine_name,dtype,is_fp8",
    [
        ("sdpa_fwd_prefill_sm120", cudnn.data_type.HALF, False),
        ("sdpa_fwd_prefill_sm120_fp8", cudnn.data_type.FP8_E4M3, True),
    ],
)
def test_sm120_d192_keeps_sm120_cga_domain(engine_name, dtype, is_fp8):
    facts = _facts(
        s_q=256,
        s_kv=256,
        d_qk=192,
        d_v=128,
        dtype=dtype,
        dtype_o=cudnn.data_type.HALF,
        is_fp8=is_fp8,
        device_cc=(12, 0),
        device_sm_count=84,
    )
    plans = recommend("A", facts, _sm120_offered(engine_name, 20504))
    assert plans
    assert all(plan.knobs.cga == 1 for plan in plans)
    assert all(engines.mismatch(_sm120_owner_caps(192, 128, engine_name), facts, plan.knobs) is None for plan in plans)


@pytest.mark.L0
@pytest.mark.parametrize("d_qk,d_v", [(64, 64), (128, 128), (192, 128), (256, 256), (80, 112), (384, 320), (512, 512)], ids=lambda d: str(d))
def test_sm120_mxfp8_proposals_are_admissible_cga1_sets(d_qk, d_v):
    """The SM120 MXFP8 row rides the SM120 tile rule, and no rule measured on another row (the SM100
    MXFP8 d128 cga1 / cga2 choice) hands it a set outside its own domain."""
    name = "sdpa_fwd_prefill_sm120_mxfp8"
    facts = _facts(
        s_q=2048,
        s_kv=2048,
        d_qk=d_qk,
        d_v=d_v,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.BFLOAT16,
        is_mxfp8=True,
        device_cc=(12, 0),
        device_sm_count=84,
    )
    plans = recommend("A", facts, _sm120_offered(name, 20518))
    assert plans
    for plan in plans:
        assert plan.knobs.cga == 1
        assert engines.mismatch(_sm120_owner_caps(d_qk, d_v, name), facts, plan.knobs) is None


@pytest.mark.L0
def test_sm120_mxfp8_d256_admits_both_kv_tiles():
    """MXFP8 (256, 256) heads admit an explicit TILE_N of 64 or 128, and every proposal is a kernel-table
    tile that fits SMEM."""
    from cudnn.sdpa.fwd.config_sm120 import SMEM_CAPACITY_BYTES, smem_bytes, tile_domain

    name = "sdpa_fwd_prefill_sm120_mxfp8"
    for d_qk, d_v in ((256, 256), (240, 256)):
        caps = _sm120_owner_caps(d_qk, d_v, name)
        domain = tile_domain(d_qk, d_v, fp8=True)
        assert {(128, 128), (128, 64), (64, 128), (64, 64)} <= domain, (d_qk, d_v)
        for s_q, causal in ((2048, True), (16384, False)):
            facts = _facts(
                s_q=s_q,
                s_kv=s_q,
                h_q=32,
                h_kv=2,
                d_qk=d_qk,
                d_v=d_v,
                causal=causal,
                dtype=cudnn.data_type.FP8_E4M3,
                dtype_o=cudnn.data_type.BFLOAT16,
                is_mxfp8=True,
                device_cc=(12, 0),
                device_sm_count=188,
            )
            plans = recommend("A", facts, _sm120_offered(name, 20518))
            assert plans, (d_qk, d_v, s_q)
            for plan in plans:
                assert engines.mismatch(caps, facts, plan.knobs) is None
                assert (plan.knobs.tile_m, plan.knobs.tile_n) in domain
                assert smem_bytes(256, 256, plan.knobs.tile_m, plan.knobs.tile_n, itemsize=1, out_itemsize=2, mxfp8=True) <= SMEM_CAPACITY_BYTES
            for tile_n in (64, 128):
                assert engines.mismatch(caps, facts, engines.SdpaFwdKnobs(tile_m=128, tile_n=tile_n)) is None, (d_qk, d_v, tile_n)


@pytest.mark.L0
@pytest.mark.parametrize("d_qk,d_v", [(256, 256), (224, 224), (128, 128)], ids=lambda d: str(d))
def test_sm120_mxfp8_packed_sets_ride_the_rule_kv_tile(d_qk, d_v):
    """The packed GQA leg takes the tile rule's KV tile."""
    from cudnn.sdpa.fwd.heuristics import _sm120_tiles

    name = "sdpa_fwd_prefill_sm120_mxfp8"
    spec = next(spec for spec in engines.ENGINE_SPECS if spec.name == name)
    facts = _facts(
        s_q=32,
        s_kv=8192,
        h_q=32,
        h_kv=4,
        d_qk=d_qk,
        d_v=d_v,
        causal=True,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.BFLOAT16,
        is_mxfp8=True,
        device_cc=(12, 0),
        device_sm_count=188,
    )
    plans = recommend("A", facts, _sm120_offered(name, 20518))
    packed = [plan for plan in plans if plan.knobs.pack_gqa]
    assert packed, "a 32-token GQA-8 graph is packing-eligible"
    assert packed[0].knobs.tile_n == _sm120_tiles(spec.capabilities, facts)[1]
    assert all(engines.mismatch(_sm120_owner_caps(d_qk, d_v, name), facts, plan.knobs) is None for plan in plans)


@pytest.mark.L0
def test_sm120_d512_flavor_pins_its_one_cta_tile():
    """The d512 flavor is built for (64, 32) alone: the grid rule's tile_m and
    the largest-fitting tile_n both yield to the kernel table
    (config_sm120.tile_domain) on full and underfilled grids, and no runner-up
    proposes another tile. At d128 the same table keeps kv_tile 32 out."""
    offered = _SM120_HALF_OFFERED
    for d_qk, d_v in ((264, 264), (264, 512), (512, 264), (272, 320), (384, 448), (496, 504), (512, 512)):
        for s in (128, 16384):
            facts = _facts(s_q=s, s_kv=s, h_q=64, h_kv=1, d_qk=d_qk, d_v=d_v, device_cc=(12, 0), device_sm_count=188)
            plans = recommend("A", facts, offered)
            assert plans
            assert {(p.knobs.tile_m, p.knobs.tile_n) for p in plans} == {(64, 32)}
            assert all(engines.mismatch(_sm120_owner_caps(d_qk, d_v), facts, p.knobs) is None for p in plans)
    facts = _facts(d_qk=128, d_v=128, device_cc=(12, 0), device_sm_count=188)
    plans = recommend("A", facts, offered)
    assert plans and all(p.knobs.tile_n != 32 for p in plans)


@pytest.mark.L0
def test_sm120_d512_sliding_window_packs_gqa():
    """The d512 flavor packs the GQA group into its 64-row Q tile under a sliding
    window (the packed unit's key span shrinks from 64 + W to 1 + W tokens for
    MQA) and walks windowed units, packed or not, with plain LPT; a 128-head
    group cannot pack into 64 rows, MHA has nothing to pack, and without a
    window the decode rule (s_q < tile) and the L2 scheduler rule decide as
    before."""
    offered = _SM120_HALF_OFFERED
    spec = next(spec for spec in engines.ENGINE_SPECS if spec.name == "sdpa_fwd_prefill_sm120")

    def primary(**over):
        facts = _facts(**{**dict(s_q=16384, s_kv=16384, h_q=64, h_kv=1, d_qk=512, d_v=512, device_cc=(12, 0), device_sm_count=188), **over})
        plans = recommend("A", facts, offered)
        assert plans and engines.mismatch(_sm120_owner_caps(facts.d_qk, facts.d_v), facts, plans[0].knobs) is None
        return plans[0].knobs

    packed = primary(window_left=128)
    assert (packed.pack_gqa, packed.tile_m, packed.sched_policy) == (True, 64, SCHED_LPT)  # packed window units walk plain LPT
    assert primary(window_left=128, h_q=8, h_kv=1).pack_gqa is True
    for d_qk, d_v in ((264, 512), (512, 264), (320, 384)):
        packed = primary(window_left=128, d_qk=d_qk, d_v=d_v)
        assert (packed.pack_gqa, packed.tile_m, packed.tile_n, packed.sched_policy) == (True, 64, 32, SCHED_LPT)
    # G=128 does not fit the 64-row tile: a partial-PackGQA flavor packs a 64-head subgroup, the full contract stays unpacked;
    # windowed units walk LPT either way.
    pro = primary(window_left=128, h_q=128, h_kv=1)
    partial = (512, 512) in (spec.capabilities.pack_gqa_partial_d_shapes or ())
    assert (pro.pack_gqa, pro.sched_policy) == (partial, SCHED_LPT)
    assert primary(window_left=128, h_q=64, h_kv=64).pack_gqa is False  # MHA
    full_causal = primary()  # full causal prefill: decode rule only, L2 rule for the scheduler
    assert (full_causal.pack_gqa, full_causal.sched_policy) == (False, SCHED_LPT_L2)
    assert primary(window_left=128, d_qk=128, d_v=128).pack_gqa is False  # the rule is the d512 flavor's


def _sm120_spec(name="sdpa_fwd_prefill_sm120"):
    return next(spec for spec in engines.ENGINE_SPECS if spec.name == name)


# Each legacy SM120 row and the exact-shape owners it delegates to: (owner, id, shapes).
_SM120_OWNERS = {
    "sdpa_fwd_prefill_sm120": (
        ("sdpa_fwd_sm120_d512_paired", 20526, ((512, 512), (576, 512))),
        ("sdpa_fwd_sm120_d256_all_compute", 20537, (sm120_half.D256,)),
        ("sdpa_fwd_sm120_f16_general", 20544, sm120_half.SHAPES - {sm120_half.D256}),
        ("sdpa_fwd_sm120_decode_key_group", 20538, sm120_half.SHAPES),
    ),
    "sdpa_fwd_prefill_sm120_fp8": (
        ("sdpa_fwd_sm120_d512_fp8_paired", 20533, ((512, 512),)),
        ("sdpa_fwd_sm120_fp8_general", 20542, sm120_quant_general.SHAPES),
    ),
    "sdpa_fwd_prefill_sm120_mxfp8": (
        ("sdpa_fwd_sm120_d512_mxfp8_paired", 20534, ((512, 512),)),
        ("sdpa_fwd_sm120_mxfp8_general", 20543, sm120_quant_general.SHAPES),
    ),
}


def _sm120_offered(row, row_id):
    return {row: row_id, **{owner: owner_id for owner, owner_id, _ in _SM120_OWNERS[row]}}


_SM120_HALF_OFFERED = _sm120_offered("sdpa_fwd_prefill_sm120", 20505)


def _sm120_padded(row, f):
    """The native tile these head dims run on for ``row`` (padded heads included), via the owner contracts."""
    from cudnn.sdpa.fwd.kernels.sm120.d512_f16_paired import contract as half_wide
    from cudnn.sdpa.fwd.kernels.sm120.d512_fp8_paired import contract as fp8_wide
    from cudnn.sdpa.fwd.kernels.sm120.d512_mxfp8_paired import contract as mxfp8_wide

    general = sm120_half.padded_shape(f) if row == sm120_half.LEGACY_ROW else sm120_quant_general.padded_shape(f)
    wide = {"sdpa_fwd_prefill_sm120": half_wide, "sdpa_fwd_prefill_sm120_fp8": fp8_wide, "sdpa_fwd_prefill_sm120_mxfp8": mxfp8_wide}[row]
    return general or wide.padded_shape(f) or (f.d_qk, f.d_v)


def _sm120_owner_caps(d_qk, d_v, row="sdpa_fwd_prefill_sm120", tile_m=None):
    """Capabilities of the SM120 engine that owns these head dims, padded heads included (half tiles: the TILE_M-named owner)."""
    f = SdpaGraphFacts(d_qk=d_qk, d_v=d_v)
    if row == sm120_half.LEGACY_ROW and sm120_half.padded_shape(f) is not None:
        return _sm120_spec(sm120_half.select_geometry(f, engines.SdpaFwdKnobs(tile_m=tile_m)).implementation).capabilities
    shape = _sm120_padded(row, f)
    return _sm120_spec(next((owner for owner, _, shapes in _SM120_OWNERS.get(row, ()) if shape in shapes), row)).capabilities


# Graph facts of each SM120 row's input type.
_SM120_ROW_FACTS = {
    "sdpa_fwd_prefill_sm120": {},
    "sdpa_fwd_prefill_sm120_fp8": dict(dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.HALF, is_fp8=True),
    "sdpa_fwd_prefill_sm120_mxfp8": dict(dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16, is_mxfp8=True),
}


def _sm120_gqa6_facts(**over):
    """GQA 6 (24 / 4 heads) on an SM120 part, a 40-token causal prefill unless overridden."""
    return _facts(**{**dict(h_q=24, h_kv=4, s_q=40, s_kv=256, device_cc=(12, 0), device_sm_count=188), **over})


@pytest.mark.L0
@pytest.mark.parametrize("row", sorted(_SM120_ROW_FACTS))
def test_sm120_packs_a_gqa_ratio_the_tile_does_not_divide(row):
    """Every SM120 template packs any GQA group up to the tile (the rows past (tile_m // G) * G are dead), at
    D=128, 256 and 512, and declines a group past the tile. An unset tile_m is the adapter's own Q tile: 64 rows on
    the D=512 templates, so 96 / 1 is declined there and 64 / 1 admitted. SM100/SM90 retain a divisor-based packing rule; SM80 packs consecutive query/head rows across tile boundaries.
    """
    from cudnn.sdpa.fwd.config_sm100 import pack_gqa_supported
    from cudnn.sdpa.fwd.config_sm120 import tile_domain

    caps = _sm120_spec(row).capabilities
    quantized = bool(_SM120_ROW_FACTS[row])

    def reason(tile, **over):
        knobs = engines.SdpaFwdKnobs(sched_policy=SCHED_NATURAL, tile_m=tile[0], tile_n=tile[1], cga=1, pack_gqa=True, split_kv=1)
        facts = _sm120_gqa6_facts(**_SM120_ROW_FACTS[row], **over)
        return engines.mismatch(_sm120_owner_caps(facts.d_qk, facts.d_v, row, tile[0]), facts, knobs)

    for d in (128, 256, 512):
        for tile in sorted(tile_domain(d, d, quantized)):
            assert reason(tile, d_qk=d, d_v=d) is None, (d, tile)
            assert reason(tile, d_qk=d, d_v=d, h_q=20) is None, (d, tile)  # G = 5
            refused = reason(tile, d_qk=d, d_v=d, h_q=2 * tile[0], h_kv=1)
            if (d, d) in (caps.pack_gqa_partial_d_shapes or ()):
                assert refused is None, (d, tile, refused)  # partial PackGQA packs a tile-sized subgroup
            else:
                assert refused is not None and f"does not pack at tile_m={tile[0]}" in refused, (d, tile, refused)

    def unset(h_q, d):
        facts = _sm120_gqa6_facts(**{**_SM120_ROW_FACTS[row], **dict(h_q=h_q, h_kv=1, d_qk=d, d_v=d)})
        return engines.mismatch(_sm120_owner_caps(d, d, row), facts, engines.SdpaFwdKnobs(pack_gqa=True))

    refused = unset(96, 512)
    if engines.pack_gqa_partial(caps, _sm120_gqa6_facts(**{**_SM120_ROW_FACTS[row], **dict(h_q=96, h_kv=1, d_qk=512, d_v=512)})):
        assert refused is None, refused  # partial PackGQA packs a 32-head subgroup of the 96
    else:
        assert refused is not None and "does not pack at tile_m=64" in refused, refused
    assert unset(64, 512) is None
    assert unset(96, 256) is None  # 128 rows below D=512
    assert pack_gqa_supported(24, 4, 64, requires_divisible=False) and pack_gqa_supported(64, 1, 64, requires_divisible=False)
    assert not pack_gqa_supported(128, 1, 64, requires_divisible=False) and not pack_gqa_supported(24, 5, 64, requires_divisible=False)
    assert not pack_gqa_supported(24, 4, 64)  # the full-ratio contract the other rows keep
    assert caps.pack_gqa_requires_divisible is False
    for other in ("sdpa_fwd_prefill_sm100", "sdpa_fwd_sm90_f16_three_wg"):
        assert _sm120_spec(other).capabilities.pack_gqa_requires_divisible, other
    assert _sm120_spec("sdpa_fwd_prefill_sm80").capabilities.pack_gqa_requires_divisible is False


@pytest.mark.L0
@pytest.mark.parametrize("row", sorted(_SM120_ROW_FACTS))
def test_sm120_pack_gqa_leads_only_without_more_q_tiles(row):
    """When tile_q % G != 0 a packed tile holds tile_q // G tokens, its tail rows dead, so packing leads only while it launches no
    more Q tiles than the unpacked set: MQA 48 / 1 at S_q = 120 would launch 60 two-token tiles against 48 and
    71 / 1 at S_q = 100 one-token tiles 100 against 71; their decode steps, and G = 6 up to the tile's 6 x 21
    tokens, pack. A group that divides the tile keeps packing below it."""
    from cudnn.sdpa.fwd import heuristics

    spec = _sm120_spec(row)
    caps = spec.capabilities

    def points(**over):
        facts = _sm120_gqa6_facts(**_SM120_ROW_FACTS[row], **{**dict(causal=False, s_kv=4096), **over})
        return heuristics._pack_gqa_points(caps, facts, 128), facts

    for over, packs in (
        (dict(h_q=48, h_kv=1, s_q=120), False),
        (dict(h_q=48, h_kv=1, s_q=1), True),
        (dict(h_q=71, h_kv=1, s_q=100, d_qk=64, d_v=64), False),
        (dict(h_q=71, h_kv=1, s_q=1, d_qk=64, d_v=64), True),
        (dict(s_q=126), True),
        (dict(s_q=127), False),
        (dict(h_q=32, h_kv=8, s_q=127), True),
    ):
        got, facts = points(**over)
        assert got == ((True, False) if packs else (False, True)), (over, got)
        lead = heuristics._knob_sets(spec, facts)[0]
        assert lead.pack_gqa is packs, (over, lead)


@pytest.mark.L0
@pytest.mark.parametrize("row", sorted(_SM120_ROW_FACTS))
@pytest.mark.parametrize(
    "over",
    [
        dict(s_q=1, s_kv=131072, causal=False),
        dict(s_q=1, s_kv=32768, d_qk=256, d_v=256, causal=False),
        dict(s_q=1, s_kv=32768, d_qk=512, d_v=512, causal=False),
        dict(b=8, h_q=40, h_kv=8, s_q=4, s_kv=8192, bottom_right=True),
        dict(h_q=28, s_q=40, s_kv=4096),
        dict(s_q=2048, s_kv=2048),
    ],
)
def test_sm120_pack_gqa_tile_q_not_divisible_proposals_are_admissible(row, over):
    """Every set the heuristics propose for a group the tile does not divide is admissible, and a packed one holds
    all G heads of a token in its tile (G <= tile_m)."""
    from cudnn.sdpa.fwd import heuristics

    # The candidate policy domain: exact wide half resolves these sets to its explicit owner.
    spec = heuristics.sm100_legacy_policy_spec(row)
    facts = _sm120_gqa6_facts(**_SM120_ROW_FACTS[row], **over)
    sets = heuristics._knob_sets(spec, facts)
    assert sets
    for knobs in sets:
        assert engines.mismatch(spec.capabilities, facts, knobs) is None, knobs
        if knobs.pack_gqa:
            assert heuristics._pack_gqa_group(spec.capabilities, facts, knobs.tile_m, True) == facts.h_q // facts.h_kv <= knobs.tile_m, knobs


@pytest.mark.L0
def test_sm120_split_model_counts_whole_tokens_per_packed_tile():
    """The split model sees ceil(S_q / (tile_m // G)) Q tiles per packed head, the kernels' grid. That equals
    ceil(S_q x G / tile_m) whenever G divides the tile, and is the true count when a group does not: G = 6 holds
    10 tokens in a 64-row tile, so S_q = 31 takes 4 tiles (ceil(186 / 64) = 3)."""
    from cudnn.sdpa.fwd import heuristics

    caps = _sm120_spec().capabilities
    launch = heuristics._split_launch(caps, _sm120_gqa6_facts(s_q=31), 64, 128, 1, 6)
    assert (launch.q_tiles, launch.heads_q) == (4, 4)
    for g, s_q in ((4, 31), (8, 9), (2, 100)):
        launch = heuristics._split_launch(caps, _sm120_gqa6_facts(h_q=8 * g, h_kv=8, s_q=s_q), 64, 128, 1, g)
        assert launch.q_tiles == math.ceil(s_q * g / 64), (g, s_q)


@pytest.mark.L0
@pytest.mark.parametrize(
    "over",
    [dict(), dict(d_qk=256, d_v=256, s_kv=65536), dict(s_q=2, causal=True, bottom_right=True), dict(s_q=31, causal=True, bottom_right=True)],
)
def test_sm120_pack_gqa_sets_split_for_their_own_launch(monkeypatch, over):
    """The split chooser (mocked) sees each set's own launch -- G-head packed units, or G x as many unpacked -- so
    the unpacked runner of a packed lead carries its own answer, not the packed launch's split, and so does a tile
    runner: at S_q = 31 the 128-row packed lead launches two Q tiles per KV head, its 64-row runner four.  The decode
    tile's own chooser is mocked with the same rule over its unit count."""
    from cudnn.sdpa.fwd import heuristics

    def by_units(*, q_tiles, heads_q, batch, **_):
        return max(1, 256 // (q_tiles * heads_q * batch))

    monkeypatch.setattr(heuristics, "choose_split_kv", by_units)
    monkeypatch.setattr(heuristics, "choose_sm120_decode_split_kv", lambda *, units, **_: max(1, 256 // units))
    monkeypatch.setattr(heuristics, "_MAX_SETS_PER_ENGINE", 64)
    facts = _sm120_gqa6_facts(**{**dict(s_q=1, s_kv=16384, causal=False), **over})
    sets = heuristics._knob_sets(_sm120_spec(), facts)
    assert any(knobs.pack_gqa for knobs in sets) and any(not knobs.pack_gqa for knobs in sets), sets
    for knobs in sets:
        g = facts.h_q // facts.h_kv if knobs.pack_gqa else 1
        own = by_units(q_tiles=math.ceil(facts.s_q / (knobs.tile_m // g)), heads_q=facts.h_q // g, batch=facts.b)
        assert (knobs.split_kv or 1) in (own, 1), (knobs, own)


@pytest.mark.L0
def test_sm120_fp8_d512_flavor_and_tile_contract():
    """FP8 D512 has a dedicated 64x64 tile and a full-width shared-memory budget."""
    from cudnn.sdpa.fwd.config_sm120 import pick_flavor, smem_bytes, tile_domain

    assert pick_flavor(512, 512, fp8=True) == (512, 512)
    assert tile_domain(512, 512, fp8=True) == frozenset({(64, 64)})
    assert smem_bytes(512, 512, 64, 64, itemsize=1, out_itemsize=2) == 98328
    assert smem_bytes(272, 496, 64, 64, itemsize=1, out_itemsize=1) == 98328
    name = "sdpa_fwd_prefill_sm120_fp8"
    spec = next(spec for spec in engines.ENGINE_SPECS if spec.name == name)
    for d_qk, d_v in ((272, 272), (496, 512), (512, 496), (512, 512)):
        facts = _facts(
            d_qk=d_qk, d_v=d_v, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.FP8_E4M3, is_fp8=True, device_cc=(12, 0), device_sm_count=188
        )
        plans = recommend("A", facts, _sm120_offered(name, 20504))
        assert plans, (d_qk, d_v)
        assert {(plan.knobs.tile_m, plan.knobs.tile_n) for plan in plans} == {(64, 64)}
        assert all(engines.mismatch(_sm120_owner_caps(d_qk, d_v, name), facts, plan.knobs) is None for plan in plans)
    for d_qk, d_v in ((256, 512), (512, 256), (264, 512), (512, 528)):
        facts = _facts(
            d_qk=d_qk, d_v=d_v, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.FP8_E4M3, is_fp8=True, device_cc=(12, 0), device_sm_count=188
        )
        assert engines.mismatch(spec.capabilities, facts) is not None, (d_qk, d_v)
    for dim in (128, 256):
        assert pick_flavor(dim, dim, fp8=True) is None
        assert (128, 128) in tile_domain(dim, dim, fp8=True)


@pytest.mark.L0
def test_sm120_mxfp8_d512_flavor_and_tile_contract():
    """MXFP8 D512 runs the FP8 d512 CTA tile and adds the V scale tile plus the staged K scale words
    to its SMEM budget; every plan the ranking proposes, windowed or not, is one the row admits."""
    from cudnn.sdpa.fwd.config_sm120 import SMEM_CAPACITY_BYTES, pick_flavor, smem_bytes, tile_domain

    assert pick_flavor(512, 512, fp8=True) == (512, 512)
    assert tile_domain(512, 512, fp8=True) == frozenset({(64, 64)})
    assert smem_bytes(512, 512, 64, 64, itemsize=1, out_itemsize=2, mxfp8=True) == 101144 <= SMEM_CAPACITY_BYTES
    assert smem_bytes(272, 496, 64, 64, itemsize=1, out_itemsize=2, mxfp8=True) == 101144
    name = "sdpa_fwd_prefill_sm120_mxfp8"
    spec = next(spec for spec in engines.ENGINE_SPECS if spec.name == name)

    def facts(**over):
        return _facts(
            **{
                **dict(dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16, is_mxfp8=True, device_cc=(12, 0), device_sm_count=188),
                **over,
            }
        )

    for d_qk, d_v in ((272, 272), (496, 512), (512, 496), (512, 512), (384, 320)):
        f = facts(d_qk=d_qk, d_v=d_v)
        plans = recommend("A", f, _sm120_offered(name, 20518))
        assert plans, (d_qk, d_v)
        assert {(plan.knobs.tile_m, plan.knobs.tile_n) for plan in plans} == {(64, 64)}
        assert all(engines.mismatch(_sm120_owner_caps(d_qk, d_v, name), f, plan.knobs) is None for plan in plans)
    for d_qk, d_v in ((256, 512), (512, 256), (264, 512), (512, 528)):
        assert engines.mismatch(spec.capabilities, facts(d_qk=d_qk, d_v=d_v)) is not None, (d_qk, d_v)
    f = facts(s_q=16384, s_kv=16384, h_q=64, h_kv=1, d_qk=512, d_v=512, window_left=128)
    windowed = recommend("A", f, _sm120_offered(name, 20518))
    assert windowed and {(plan.knobs.tile_m, plan.knobs.tile_n) for plan in windowed} == {(64, 64)}
    assert all(engines.mismatch(_sm120_owner_caps(512, 512, name), f, plan.knobs) is None for plan in windowed)


@pytest.mark.L0
@pytest.mark.parametrize("dim", [256, 512])
def test_sm120_fp8_dense_layouts_and_split_output(dim):
    """Aligned FP8 pitches bind natively in both main and split-combine kernels."""
    from types import SimpleNamespace

    shape = (1, 4, 16, dim)
    head_major = (64 * dim, 16 * dim, dim, 1)
    padded = (64 * (dim + 16), 16 * (dim + 16), dim + 16, 1)
    query = SimpleNamespace(get_dim=lambda: shape, get_stride=lambda: padded, get_data_type=lambda: cudnn.data_type.FP8_E4M3)
    output = SimpleNamespace(get_dim=lambda: shape, get_stride=lambda: head_major, get_data_type=lambda: cudnn.data_type.BFLOAT16)
    facts = _facts(
        s_q=16,
        s_kv=32768,
        h_q=4,
        h_kv=1,
        d_qk=dim,
        d_v=dim,
        q_t=query,
        o_t=output,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.BFLOAT16,
        is_fp8=True,
        device_cc=(12, 0),
        device_sm_count=188,
    )
    name = "sdpa_fwd_prefill_sm120_fp8"
    knobs = engines.SdpaFwdKnobs(sched_policy=0, tile_m=64, tile_n=64, cga=1, pack_gqa=False, split_kv=2)
    assert engines.mismatch(_sm120_owner_caps(dim, dim, name), facts, knobs) is None
    plans = recommend("A", facts, _sm120_offered(name, 20504))
    assert plans and any((plan.knobs.split_kv or 1) > 1 for plan in plans)


@pytest.mark.L0
@pytest.mark.parametrize(
    ("mxfp8", "d_qk", "d_v", "expected_cga"),
    # Per-tensor FP8 d128 runs its unsplit leg at cga1 (one 256-row CTA, the
    # geometry cuDNN's fp8 kernel uses; B200: llama causal S=2K 1.18x -> 1.14x,
    # AR-DiT no-split 1.07x -> 1.05x); MXFP8 d128 keeps the cga2 pair on a dense
    # unsplit graph -- its cga1 serves only the packed-GQA banded leg while the
    # per-tile K/V walk is at most _SM100_MXFP8_D128_CGA1_MAX_WALK keys; the split
    # leg and the unpacked legs keep the pair (heuristics._auto_sched_cga).
    [(False, 128, 128, 1), (True, 128, 128, 2), (False, 256, 256, 1), (True, 256, 256, 1)],
    ids=["per_tensor-d128", "block_scale-d128", "per_tensor-d256", "block_scale-d256"],
)
def test_quantized_cga_follows_selected_native_flavor(mxfp8, d_qk, d_v, expected_cga):
    """Each selected owner must advertise the geometry it launches."""

    name = "sdpa_fwd_sm100_d256_fp8_single_q" if not mxfp8 and d_qk == 256 else engines.engine_name(mxfp8=mxfp8, fp8=not mxfp8)
    if mxfp8:
        from frost_test_utils import mxfp8_engine_name

        name = mxfp8_engine_name("sm100", d_qk, d_v)
    small_fp8 = not mxfp8 and d_qk == 128
    if small_fp8:
        name = "sdpa_fwd_sm100_d128_fp8_multi_q"
    facts = _facts(
        d_qk=d_qk,
        d_v=d_v,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.HALF,
        is_mxfp8=mxfp8,
        is_fp8=not mxfp8,
    )
    plans = recommend("A", facts, _SMALL_FP8 if small_fp8 else {name: 20510})
    assert plans
    unsplit = [plan for plan in plans if (plan.knobs.split_kv or 1) == 1]
    assert unsplit and {plan.knobs.cga for plan in unsplit} == {expected_cga}, [plan.knobs for plan in plans]
    if (d_qk, d_v) == (128, 128):
        # Both d128 quantized rows offer both widths (per-tensor: a dense graph runs
        # cga1 split or unsplit, the paged / THD legs keep the row's cga2; MXFP8: cga1
        # only for the short-walk packed banded leg, the split leg keeps the pair), so
        # the plan list may carry both.
        assert {plan.knobs.cga for plan in plans} <= {1, 2}
        if not mxfp8:
            assert all(
                plan.knobs.cga == 1 for plan in plans if (plan.knobs.split_kv or 1) > 1
            ), "a dense fp8 d128 split runs at cga1 (one 256-row CTA per unit, half the MMA of the pair)"
    else:
        assert {plan.knobs.cga for plan in plans} == {expected_cga}

    spec = next(spec for spec in engines.ENGINE_SPECS if spec.name == name)
    assert engines.mismatch(spec.capabilities, facts, engines.SdpaFwdKnobs(cga=expected_cga)) is None
    wrong_cga = 1 if expected_cga == 2 else 2
    if (d_qk, d_v) == (128, 128):
        assert engines.mismatch(spec.capabilities, facts, engines.SdpaFwdKnobs(cga=wrong_cga)) is None, "the quantized d128 rows build at both widths"
    else:
        reason = "requires TILE_CGA_M=1"
        assert reason in engines.mismatch(spec.capabilities, facts, engines.SdpaFwdKnobs(cga=wrong_cga))


@pytest.mark.L0
@pytest.mark.parametrize("batch", [1, 8, 128], ids=lambda b: f"b{b}")
def test_per_tensor_fp8_d128_paged_decode_runs_cga1_on_both_legs(batch):
    """The paged per-tensor FP8 d128 leg (the serving fp8 KV-cache decode) names
    cga1 on every plan it proposes, split or unsplit: the paged K/V walk is the
    same TMA path at either width, and the cga2 pair doubles the MMA on a
    decode shape.  An unnamed width (None) would hand the lowering its cga2
    default and feed the split model a one-CTA tile that launches as two."""
    from types import SimpleNamespace

    pool = SimpleNamespace(get_dim=lambda: [1024, 8, 128, 128], get_stride=lambda: [8 * 128 * 128, 128 * 128, 128, 1])
    facts = _facts(
        b=batch,
        h_q=64,
        h_kv=8,
        s_q=1,
        s_kv=131072,
        causal=False,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.BFLOAT16,
        is_fp8=True,
        has_paged_kv=True,
        page_size=128,
        padded=True,
        k_t=pool,
        v_t=pool,
    )
    plans = recommend("A", facts, _SMALL_FP8)
    assert plans, "paged per-tensor fp8 d128 decode must be served"
    assert all(plan.knobs.cga == 1 for plan in plans), [plan.knobs for plan in plans]
    if batch == 1:
        assert any((plan.knobs.split_kv or 1) > 1 for plan in plans), "one batch over 128k keys splits"


@pytest.mark.L0
def test_per_tensor_fp8_envelope_uses_d256_cga1():
    """Exact and aligned padded heads use the D256 flavor with CGA1."""
    owner = "sdpa_fwd_sm100_d256_fp8_single_q"
    for d in (256, 224):
        row = next(spec.capabilities for spec in engines.ENGINE_SPECS if spec.name == owner)
        facts = _facts(d_qk=d, d_v=d, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.HALF, is_fp8=True)
        plans = recommend("A", facts, {owner: 20524})
        assert plans
        assert {plan.knobs.cga for plan in plans} == {1}
        assert all(engines._selected_d_shape(row, facts, plan.knobs) == (256, 256) for plan in plans)
    misaligned = _facts(d_qk=225, d_v=224, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.HALF, is_fp8=True)
    assert not recommend("A", misaligned, {owner: 20524})


@pytest.mark.L0
def test_d256_fp8_config_requires_cga1():
    from cudnn.frost.tile_dsl.constants import DTYPE_E4M3, DTYPE_FP16
    from cudnn.sdpa.fwd.config_sm100 import TemplateParams, make_cfg_d256, make_cfg_d256_mxfp8

    params = TemplateParams(dtype_qkv=DTYPE_E4M3, dtype_o=DTYPE_FP16, cta_mma=1)
    cfg_pt = make_cfg_d256(params)[0]
    cfg_mx = make_cfg_d256_mxfp8(params)[0]
    assert cfg_pt.CGA_M == cfg_pt.CTA_MMA == 1
    assert cfg_mx.CGA_M == cfg_mx.CTA_MMA == 1
    with pytest.raises(ValueError, match="FP8/MXFP8 requires cta_mma=1"):
        make_cfg_d256(TemplateParams(dtype_qkv=DTYPE_E4M3, dtype_o=DTYPE_FP16, cta_mma=2))


@pytest.mark.L0
@pytest.mark.parametrize("mxfp8", [False, True], ids=["per_tensor", "block_scale"])
@pytest.mark.parametrize("sched_policy", [0, 1, 2], ids=["natural", "lpt", "lpt_l2"])
def test_d256_config_honors_explicit_scheduler(mxfp8, sched_policy):
    from cudnn.frost.tile_dsl.constants import DTYPE_E4M3, DTYPE_FP16
    from cudnn.sdpa.fwd.config_sm100 import TemplateParams, make_cfg_d256, make_cfg_d256_mxfp8

    params = TemplateParams(
        dtype_qkv=DTYPE_E4M3,
        dtype_o=DTYPE_FP16,
        window_right=0,
        sched_policy=sched_policy,
        cta_mma=1,
    )
    make_cfg = make_cfg_d256_mxfp8 if mxfp8 else make_cfg_d256
    assert make_cfg(params)[0].SCHEDULER_POLICY == sched_policy


@pytest.mark.L0
@pytest.mark.parametrize(
    ("mxfp8", "expected_sched"),
    [(False, 2), (True, 1)],
    ids=["per_tensor_lpt_l2", "block_scale_lpt"],
)
def test_d256_quantized_primary_uses_measured_scheduler(mxfp8, expected_sched):
    name = "sdpa_fwd_sm100_d256_mxfp8_single_q" if mxfp8 else "sdpa_fwd_sm100_d256_fp8_single_q"
    facts = _facts(
        s_q=8192,
        d_qk=256,
        d_v=256,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.HALF,
        is_mxfp8=mxfp8,
        is_fp8=not mxfp8,
    )
    plans = recommend("A", facts, {name: 20510})
    assert plans[0].knobs.cga == 1
    assert plans[0].knobs.split_kv == 1
    assert plans[0].knobs.sched_policy == expected_sched


@pytest.mark.L0
def test_rubin_mxfp8_row_names_its_thd_and_paged_gap(sm107_metadata_target):
    """The cc 10.7 MXFP8 row claims THD (at d256 only, #1488's thd_d_shapes) AND paged pools (d128 / d256 with dense
    queries), so its former gap clause has no live case and is gone; every decline reads the clause that governs it:
    THD at another head dim the generic THD-shape clause, a THD query over pools the paged MXFP8 clause, a page that
    does not hold whole 128-row SF atoms the page-size clause.  The SM100 MXFP8 row, which serves THD and pools, is
    untouched."""
    caps = {s.name: s.capabilities for s in engines.ENGINE_SPECS}
    rubin = engines.sm100_legacy_policy_spec(engines.engine_name(mxfp8=True, arch="sm107")).capabilities
    sm100 = caps["sdpa_fwd_sm100_d128_mxfp8_multi_q"]
    thd_leg = "THD (ragged) rides the packed native-tile leg on this engine (shapes [(256, 256)]); the head-dim envelope is dense-only"
    quant = dict(dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16, is_mxfp8=True)
    thd = dict(thd=True, padded=True, **quant)
    paged = dict(has_paged_kv=True, padded=True, page_size=128, **quant)
    paged64 = dict(has_paged_kv=True, padded=True, page_size=64, **quant)
    assert engines.mismatch(rubin, _facts(device_cc=(10, 7), **thd)) == thd_leg, "THD at d128: the THD-shape clause"
    assert engines.mismatch(rubin, _facts(device_cc=(10, 7), d_qk=256, d_v=256, **thd)) is None, "THD at d256 is served (#1488)"
    assert engines.mismatch(rubin, _facts(device_cc=(10, 7), **paged)) is None, "page-128 pools with dense queries are served"
    assert engines.mismatch(rubin, _facts(device_cc=(10, 7), d_qk=256, d_v=256, thd=True, **paged)) == "paged MXFP8 KV with THD queries is not wired"
    assert engines.mismatch(rubin, _facts(device_cc=(10, 7), **paged64)) == "paged MXFP8 KV needs page_size to be a multiple of 128; got 64"
    assert engines.mismatch(rubin, _facts(device_cc=(10, 7), **quant)) is None, "dense BSHD stays admitted"
    assert engines.mismatch(sm100, _facts(**thd)) is None
    assert engines.mismatch(sm100, _facts(**paged)) is None


@pytest.mark.L0
def test_sm100_mxfp8_row_serves_a_ragged_mask_free_kv_tail():
    """The SM100 MXFP8 row admits a dense, mask-free S_kv off the 128-key tile (skv_tail_via_padding); the lowering
    predicate selects that graph and not a covered causal tail or real per-batch lengths; the split gate keeps it
    unsplit."""
    caps = {s.name: s.capabilities for s in engines.ENGINE_SPECS}
    sm100 = caps["sdpa_fwd_sm100_d128_mxfp8_multi_q"]
    quant = dict(dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16, is_mxfp8=True)
    ragged = dict(s_q=2100, s_kv=2100, causal=False, **quant)
    assert sm100.skv_tail_via_padding
    assert engines.mismatch(sm100, _facts(**ragged)) is None
    assert engines._synth_kv_padding(sm100, _facts(**ragged))
    assert not engines._synth_kv_padding(sm100, _facts(**dict(ragged, causal=True)))
    assert not engines._synth_kv_padding(sm100, _facts(padded=True, **ragged))
    assert engines.mismatch(sm100, _facts(**dict(ragged, causal=True))) is None
    why = engines.mismatch(sm100, _facts(**ragged), engines.SdpaFwdKnobs(split_kv=2))
    assert why is not None and "split_kv" in why


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["A", "FALLBACK"])
def test_rubin_d256_mxfp8_masked_sets_stay_in_the_flavor_sched_domain(kind, sm107_metadata_target):
    """The measured D256 picker says LPT for a masked block-scale graph; the cc 10.7 MXFP8 row claims NATURAL only at
    (256, 256), so every proposed set must be clamped into that domain -- the FALLBACK block had no entry at all and
    the A block kept only its NATURAL runner (test_d256_quantized_primary_uses_measured_scheduler keeps the SM100 row's
    LPT, which that row's domain honours).  The width is the 2-CTA pair: the graph is a dense unsplit d256 MXFP8
    leg on cc 10.7 (config_sm100.d256_mxfp8_pair_leg)."""
    name = engines.engine_name(mxfp8=True, arch="sm107")
    owner = sm107_mxfp8.owner_of_shape((256, 256))
    spec = next(s for s in engines.ENGINE_SPECS if s.name == owner)
    facts = _facts(
        b=2,
        h_q=8,
        h_kv=2,
        s_q=4096,
        s_kv=4096,
        d_qk=256,
        d_v=256,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.BFLOAT16,
        is_mxfp8=True,
        device_cc=(10, 7),
        device_sm_count=216,
    )
    plans = recommend(kind, facts, {name: 20516, owner: 20567})
    assert plans, f"{kind}: the owner admits the graph (mismatch={engines.mismatch(spec.capabilities, facts)!r}) and must propose a set"
    assert {p.engine_id for p in plans} == {20567}
    assert all(engines.mismatch(spec.capabilities, facts, p.knobs) is None for p in plans)
    # the dense unsplit d256 MXFP8 graph leads with the 2-CTA pair (config_sm100.d256_mxfp8_pair_leg); the policy stays
    # clamped to NATURAL and the leg unsplit
    assert (plans[0].knobs.sched_policy, plans[0].knobs.cga, plans[0].knobs.split_kv) == (SCHED_NATURAL, 2, 1)


@pytest.mark.L0
def test_d128_mxfp8_causal_primary_uses_measured_scheduler():
    """sm100 d128 MXFP8, causal: the FIRST proposed policy is plain LPT and LPT_L2 stays in the ranking as the
    autotune runner (MEASURED on B200, 2026-09-22: LPT over the L2-budget arm's LPT_L2 +4.3..+10.4 % on six shapes,
    GQA 1 and 3, S=4K..32K, controls <= 0.35 %; O / Stats / Amax_O bitwise identical across policies).  The notch is
    an explicit oracle arm, not a domain effect (unlike d256: the d128 kernel serves LPT_L2), so the row's domain must
    still list all three.  Everything around it keeps the old proposal: the per-tensor FP8 d128 row measured
    shape-dependent and leads with LPT_L2; the sm100 d192x128 MXFP8 flavor leads with LPT_L2 on a
    GQA graph; the sm107 quantized d128 rows lead with plain LPT below _SM107_QUANT_D128_GQA_LPT_MAX_HEAD_BYTES per KV
    head on a GQA graph and keep the L2-budget arm above it; a mask-free d128 MXFP8 graph proposes NATURAL alone."""
    from cudnn.frost.tile_dsl.constants import SCHED_NATURAL
    from cudnn.sdpa.fwd.heuristics import _sched_points

    caps = {s.name: s.capabilities for s in engines.ENGINE_SPECS}
    mx_name, fp8_name = "sdpa_fwd_sm100_d128_mxfp8_multi_q", "sdpa_fwd_sm100_d128_fp8_multi_q"
    quant = dict(s_q=8192, h_q=24, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16)
    for h_kv in (8, 24):  # GQA 3 and no GQA, both measured
        mx = _facts(is_mxfp8=True, h_kv=h_kv, **quant)
        assert engines.effective_sched_policies(caps[mx_name], mx) == frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2}), "domain unchanged"
        assert _sched_points(caps[mx_name], mx) == [SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL], h_kv
        plans = recommend("A", mx, {mx_name: 20510})
        assert (plans[0].knobs.split_kv, plans[0].knobs.sched_policy) == (1, SCHED_LPT), plans[0].knobs
        assert SCHED_LPT_L2 in {p.knobs.sched_policy for p in plans}, "LPT_L2 must stay an autotune runner"
        # The per-tensor FP8 d128 row: 2 MiB per head here sits under
        # _SM100_D128_LPT_L2_MIN_BYTES, so it too leads with plain LPT (B200:
        # e4m3 64/64 S=2K cga1 LPT 1.19x vs LPT_L2 1.33x of cuDNN; 64/8 S=8K
        # packed equal); above 8 MiB per head it keeps the L2-budget arm.
        fp8 = _facts(is_fp8=True, h_kv=h_kv, **quant)
        assert _sched_points(caps[fp8_name], fp8) == [SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL], h_kv
        assert recommend("A", fp8, _SMALL_FP8)[0].knobs.sched_policy == SCHED_LPT
        fp8_long = _facts(is_fp8=True, h_kv=h_kv, **{**quant, "s_q": 65536, "s_kv": 65536})
        assert _sched_points(caps[fp8_name], fp8_long) == [SCHED_LPT_L2, SCHED_LPT, SCHED_NATURAL], h_kv
    # Scope: d128 only, SM100 row only, causal only.
    assert _sched_points(caps["sdpa_fwd_sm100_d192_mxfp8_multi_q"], _facts(is_mxfp8=True, h_kv=8, d_qk=192, d_v=128, **quant)) == [
        SCHED_LPT_L2,
        SCHED_LPT,
        SCHED_NATURAL,
    ]
    rubin_mx = caps[engines.engine_name(mxfp8=True, arch="sm107")]
    rubin_fp8 = caps[engines.engine_name(fp8=True, arch="sm107")]
    assert _sched_points(rubin_mx, _facts(is_mxfp8=True, h_kv=8, device_cc=(10, 7), **quant)) == [SCHED_LPT_L2, SCHED_LPT, SCHED_NATURAL]
    for s in (2048, 4096):
        short = {**quant, "s_q": s, "s_kv": s}
        assert _sched_points(rubin_mx, _facts(is_mxfp8=True, h_kv=8, device_cc=(10, 7), **short)) == [SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL], s
        assert _sched_points(rubin_fp8, _facts(is_fp8=True, h_kv=8, device_cc=(10, 7), **short)) == [SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL], s
        assert _sched_points(rubin_fp8, _facts(is_fp8=True, h_kv=24, device_cc=(10, 7), **short))[0] != SCHED_LPT_L2, s
    assert _sched_points(caps[mx_name], _facts(is_mxfp8=True, h_kv=8, causal=False, **quant)) == [SCHED_NATURAL]


@pytest.mark.L0
def test_sm100_d192_f16_causal_primary_follows_the_wave_count():
    """sm100 d192x128 f16/bf16 without GQA, causal: plain LPT leads while the grid is at most
    _SM100_D192_LPT_MAX_WAVES waves of 512-row pair units; above that LPT_L2 leads, except on cc 10.3 with more
    (batch, head) streams than SMs, where NATURAL leads; a mask-free graph proposes NATURAL alone; a GQA d192 graph
    keeps the L2-budget rule."""
    from cudnn.frost.tile_dsl.constants import SCHED_NATURAL
    from cudnn.sdpa.fwd.heuristics import _SM100_D192_LPT_MAX_WAVES, _sched_points

    caps = {s.name: s.capabilities for s in engines.ENGINE_SPECS}
    f16 = caps["sdpa_fwd_sm100_d192_multi_q"]
    d192 = dict(d_qk=192, d_v=128, dtype=cudnn.data_type.BFLOAT16, device_sm_count=148)

    def points(b, h, s, **over):
        return _sched_points(f16, _facts(b=b, h_q=h, h_kv=over.pop("h_kv", h), s_q=s, s_kv=s, **d192, **over))

    lpt, lpt_l2, natural = [SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL], [SCHED_LPT_L2, SCHED_LPT, SCHED_NATURAL], [SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2]
    assert _SM100_D192_LPT_MAX_WAVES == 12
    for cc in ((10, 0), (10, 3)):
        assert points(2, 64, 2048, device_cc=cc) == lpt  # 512 pair units / 74 clusters = 6.9 waves
        assert points(1, 64, 4096, device_cc=cc) == lpt  # 6.9 waves
        assert points(2, 96, 2048, device_cc=cc) == lpt  # 10.4 waves
        assert points(2, 64, 4096, device_cc=cc) == lpt_l2  # 13.8 waves, 128 streams
        assert points(1, 64, 16384, device_cc=cc) == lpt_l2  # 27.7 waves, 64 streams
        assert points(2, 64, 2048, device_cc=cc, causal=False) == [SCHED_NATURAL]
        assert points(2, 64, 2048, device_cc=cc, h_kv=8) == lpt_l2
    assert points(2, 128, 2048, device_cc=(10, 0)) == lpt_l2  # 13.8 waves, 256 streams
    assert points(2, 128, 2048, device_cc=(10, 3)) == natural
    assert points(2, 96, 4096, device_cc=(10, 0)) == lpt_l2  # 20.8 waves, 192 streams
    assert points(2, 96, 4096, device_cc=(10, 3)) == natural
    plans = recommend("A", _facts(b=2, h_q=64, h_kv=64, s_q=2048, s_kv=2048, **d192), _OFFERED)
    lead = next(p for p in plans if p.engine_id == 20531)
    assert (lead.knobs.split_kv, lead.knobs.cga, lead.knobs.sched_policy) == (1, 2, SCHED_LPT), lead.knobs


@pytest.mark.L0
def test_d512_mxfp8_primary_uses_measured_scheduler(sm107_metadata_target):
    from cudnn.sdpa.fwd.kernels.sm100 import d512_mxfp8_contract as d512_mxfp8

    name = engines.engine_name(mxfp8=True)
    offered = {name: 20510, d512_mxfp8.SLICE_RECOMPUTE: 20552, d512_mxfp8.RETAINED_P: 20553}
    base = dict(
        s_q=8192,
        d_qk=512,
        d_v=512,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.HALF,
        is_mxfp8=True,
    )

    causal = recommend("A", _facts(**base), offered)
    dense = recommend("A", _facts(causal=False, **base), offered)
    thd = recommend("A", _facts(thd=True, padded=True, **base), offered)

    assert (causal[0].knobs.cga, causal[0].knobs.sched_policy) == (1, 1)
    assert (dense[0].knobs.cga, dense[0].knobs.sched_policy) == (1, 0)
    assert (thd[0].knobs.cga, thd[0].knobs.sched_policy) == (1, 0)
    assert {plan.engine_id for plan in causal + dense + thd} == {20552}

    rubin_name = engines.engine_name(mxfp8=True, arch="sm107")
    rubin = recommend("A", _facts(device_cc=(10, 7), **base), {rubin_name: 20511, sm107_mxfp8.owner_of_shape((512, 512)): 20568})
    assert rubin
    assert all((plan.knobs.cga, plan.knobs.sched_policy) == (2, 0) for plan in rubin)
    assert {plan.engine_id for plan in rubin} == {20568}


@pytest.mark.L0
def test_assemble_strips_mode_dedups_and_our_proposals_lead():
    """Placement is the SHARED layer's job (engines/heuristics._assemble): a
    list WITHOUT the BACKEND marker keeps the historical order (ours lead the
    backend's entries inside each mode block), the delegating entry never
    leads an OPENSOURCE block, one config repeated across blocks keeps its
    first position, and no final entry carries a mode."""
    ours = [PlanConfig(20500, "set-a"), PlanConfig(20500, "set-b")]
    backend = [
        PlanConfig(-1, None),  # delegating (mode None)
        PlanConfig(7, {"k": 1}, cpp_index=0, mode=cudnn.heur_mode.A),
        PlanConfig(7, {"k": 1}, cpp_index=1, mode=cudnn.heur_mode.FALLBACK),  # same config, later block
    ]
    final = _assemble([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK], lambda kind: ours if kind == "A" else [], backend)
    assert all(p.mode is None for p in final), "mode must never reach final entries"
    assert [p.engine_id for p in final[:2]] == [20500, 20500], "our proposals lead the backend inside the block"
    assert sum(1 for p in final if p.engine_id == 7) == 1, "one backend config repeated across modes must dedup"
    assert next(p for p in final if p.engine_id == 7).cpp_index == 0, "first position wins"
    assert sum(1 for p in final if p.engine_id == -1) == 1
    # OPENSOURCE: ours + delegating, and never the backend's own entries.
    oss = _assemble([cudnn.heur_mode.OPENSOURCE], lambda kind: ours, backend)
    assert [p.engine_id for p in oss] == [20500, 20500, -1]


@pytest.mark.L0
def test_assemble_places_the_backend_block_where_the_marker_sits():
    """The BACKEND marker: ``[BACKEND, ours]`` puts the delegating entry and the
    mode's backend entries ahead of ours; ``[ours, BACKEND]`` is the historical
    order; the marker itself never reaches the list, a repeat is dropped, an
    OPENSOURCE block ignores it (python-only + delegating), FALLBACK expands to
    the FALLBACK entries, and with no backend entries the block is empty."""
    from cudnn.engines.heuristics import BACKEND, is_backend_block

    ours = [PlanConfig(20500, "set-a"), PlanConfig(20500, "set-b")]
    backend = [
        PlanConfig(-1, None),
        PlanConfig(7, {"k": 1}, cpp_index=0, mode=cudnn.heur_mode.A),
        PlanConfig(8, {"k": 2}, cpp_index=1, mode=cudnn.heur_mode.FALLBACK),
    ]
    trail = _assemble([cudnn.heur_mode.A], lambda kind: [BACKEND] + ours, backend)
    assert [p.engine_id for p in trail] == [-1, 7, 20500, 20500]
    lead = _assemble([cudnn.heur_mode.A], lambda kind: ours + [BACKEND], backend)
    assert [p.engine_id for p in lead] == [20500, 20500, -1, 7]
    assert not any(is_backend_block(p) for p in trail + lead)
    twice = _assemble([cudnn.heur_mode.A], lambda kind: [BACKEND, ours[0], BACKEND, ours[1]], backend)
    assert [p.engine_id for p in twice] == [-1, 7, 20500, 20500]
    oss = _assemble([cudnn.heur_mode.OPENSOURCE], lambda kind: [BACKEND] + ours, backend)
    assert [p.engine_id for p in oss] == [20500, 20500, -1], "OPENSOURCE stays python-only + delegating"
    both = _assemble([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK], lambda kind: [BACKEND] + ours if kind == "A" else [BACKEND, ours[0]], backend)
    assert [p.engine_id for p in both] == [-1, 7, 20500, 20500, 8], "FALLBACK block expands to the FALLBACK entries; dedup keeps first positions"
    alone = _assemble([cudnn.heur_mode.A], lambda kind: [BACKEND] + ours, [])
    assert [p.engine_id for p in alone] == [20500, 20500], "no backend entries: the block is empty and ours stay"


@pytest.mark.L0
def test_fallback_kind_is_least_demanding():
    for p in recommend("FALLBACK", _facts(), _OFFERED):
        assert p.knobs.split_kv == 1
        assert p.knobs.sched_policy == 0  # SCHED_NATURAL


# ---------------------------------------------------------------------------
# d128 decode-shaped launches (FlashInfer paged GQA decode, MTP S_q in [2, 8])
# ---------------------------------------------------------------------------
#
# The SM100 f16 row's d128 flavor: cga1 is the decode tile (one 128-row CTA per
# (batch, packed head) unit, PR #1094), cga2 the prefill pipeline (512 rows per
# cluster). The rules under test read the unit's live rows S_q * PACK_G: the
# width (one decode tile), the causal scheduler (NATURAL first while one cga2
# cluster covers the unit) and the split model's true CTA count plus its two
# combine corrections. The measured B200 numbers live in the heuristics module
# next to the rules; test_sdpa_fwd_decode_d128_sm100.py pins the decode tile's
# own selection and kernel.


def _decode_facts(**over):
    """FlashInfer's paged GQA decode graph: b=32, 64/4 heads, d128 bf16, 4k KV."""
    base = dict(b=32, h_q=64, h_kv=4, s_q=1, s_kv=4096, dtype=cudnn.data_type.BFLOAT16, causal=False, padded=True, has_paged_kv=True, page_size=16)
    base.update(over)
    return _facts(**base)


def _f16_plans(facts):
    plans = [p for p in recommend("A", facts, _OFFERED) if p.engine_id in _HALF_IDS]
    assert plans, "the f16 row must serve this graph"
    by_id = {_OFFERED[s.name]: s for s in engines.ENGINE_SPECS if s.name in _OFFERED}
    assert all(engines.mismatch(by_id[p.engine_id].capabilities, facts, p.knobs) is None for p in plans)
    return plans


_DENSE = dict(has_paged_kv=False, padded=False, page_size=0)


@pytest.mark.L0
@pytest.mark.parametrize(
    "over",
    [
        dict(),  # S_q=1, G=16 packed: 16 live rows
        dict(h_kv=8),  # G=8
        dict(h_q=8, h_kv=8),  # MHA, nothing to pack: 1 live row
        dict(h_q=96, h_kv=8),  # G=12 does not divide the tile -> packs 4 of 12 (partial PackGQA): 4 live rows per packed head
        dict(s_q=4, causal=True, bottom_right=True),  # MTP
        dict(s_q=8),  # 8 * 16 = 128 rows: exactly one decode tile
        dict(**_DENSE),  # dense decode
        dict(s_q=8, causal=True, bottom_right=True, window_left=255, has_paged_kv=False, padded=True, page_size=0),  # dense padded MTP + SWA
    ],
    ids=["fi_64_4", "fi_64_8", "mha", "partial_pack_96_8", "mtp4_br", "one_tile_exactly", "dense_decode", "dense_mtp_swa"],
)
def test_d128_decode_shaped_launch_leads_with_cga1(over):
    """S_q * PACK_G <= 128: every set rides the decode tile (cga1 -- the only
    width in this band, as test_sdpa_fwd_decode_d128_sm100 pins) and the lead
    walks the plain scheduler even under a causal band (the one-cluster rule;
    the LPT variants stay behind it as runners for autotune, as on every
    causal graph). A pinned cga2 is still honored (test_d128_cga_request_domain)."""
    plans = _f16_plans(_decode_facts(**over))
    lead = plans[0].knobs
    assert lead.cga == 1, lead
    assert lead.sched_policy == 0, lead  # SCHED_NATURAL, even under a causal band
    assert all(p.knobs.cga == 1 for p in plans), [p.knobs for p in plans]


@pytest.mark.L0
@pytest.mark.parametrize(
    "over",
    [
        dict(s_q=129),  # 129 rows overflow one decode tile unpacked too (16 * 129 packed)
        dict(s_q=300, h_q=8, h_kv=8),  # paged prefill, MHA
        dict(s_q=4096, s_kv=4096, b=1, h_q=32, h_kv=8, causal=True, **_DENSE),  # prefill
    ],
    ids=["past_one_tile", "paged_prefill", "prefill_4k"],
)
def test_d128_prefill_shaped_launch_keeps_cga2(over):
    """Above one decode tile's rows on every leg a paged plan list is cga2
    throughout; a dense one lists the decode tile as the other-width runner
    (issue #1518). (A packed leg that overflows while its unpacked runner-up
    fits is test_sdpa_fwd_decode_d128_sm100's per-candidate case.)"""
    facts = _decode_facts(**over)
    plans = _f16_plans(facts)
    assert {p.knobs.cga for p in plans} == ({2} if facts.has_paged_kv else {1, 2}), [p.knobs for p in plans]


@pytest.mark.L0
def test_d128_causal_scheduler_rule_stops_at_one_q_cluster():
    """The one-cluster NATURAL rule ends exactly where the LPT remaps gain rows
    to balance: at S_q * PACK_G <= 512 (one cga2 cluster) NATURAL leads with
    the LPT variants behind it as runners -- on the prefill tile here, past
    the decode tile's 128 rows -- and one row more restores the L2-budget
    rule's causal primary with its runners: plain LPT at this 2 MiB-per-head
    working set (_SM100_D128_LPT_L2_MIN_BYTES), LPT_L2 on a 32k cache; a 4k
    causal prefill is untouched."""
    one = _f16_plans(_decode_facts(s_q=32, causal=True, bottom_right=True))  # 32 * 16 = 512 rows
    assert one[0].knobs.sched_policy == 0, one[0].knobs
    assert {SCHED_LPT, SCHED_LPT_L2} <= {p.knobs.sched_policy for p in one}, [p.knobs for p in one]
    assert one[0].knobs.cga == 2, "512 packed rows are four decode tiles' worth: the prefill tile leads"
    two = _f16_plans(_decode_facts(s_q=33, causal=True, bottom_right=True))  # 528 rows: two clusters
    assert two[0].knobs.sched_policy == SCHED_LPT, two[0].knobs
    assert {SCHED_LPT_L2, 0} <= {p.knobs.sched_policy for p in two}, [p.knobs for p in two]
    two_long = _f16_plans(_decode_facts(s_q=33, s_kv=32768, causal=True, bottom_right=True))  # 16 MiB per head
    assert two_long[0].knobs.sched_policy == SCHED_LPT_L2, two_long[0].knobs
    prefill = _f16_plans(_decode_facts(s_q=4096, s_kv=4096, b=1, h_q=32, h_kv=8, causal=True, **_DENSE))
    assert (prefill[0].knobs.sched_policy, prefill[0].knobs.cga) == (SCHED_LPT, 2), prefill[0].knobs


@pytest.mark.L0
def test_d128_small_batch_units_split_only_where_the_combine_is_cheap():
    """On the decode tile the wave model sees the true CTA count, so a small
    batch splits finer than it did at cga2 -- right where the combine is one
    wave, wrong where the output rows make it many: the unsplit leg runs no
    combine and must not be charged one. Pinned to the B200 kernel times in
    the heuristics module: b=8 h=32/8 S_q=64 paged bottom-right (256 rows per
    unit -- one cga2 cluster, the prefill tile -- 16384 combine rows) and its
    dense causal twin lead UNSPLIT on the plain scheduler (their split 2
    measured 11% slower); S_q=16 at the same batch (64 rows: the decode tile,
    4096 combine rows) leads with the split that pays, no-split reachable
    behind it; the b=8 h=64/4 decode keeps its four splits; and the dense b=4
    h=32/8 S_q=128 causal launch -- a cga2 unit -- stops proposing the split 2
    that measured 29% slower than unsplit."""
    chunk = dict(b=8, h_q=32, h_kv=8, s_q=64, causal=True)
    for facts in (_decode_facts(bottom_right=True, **chunk), _decode_facts(**chunk, **_DENSE)):
        lead = _f16_plans(facts)[0].knobs
        assert (lead.split_kv, lead.pack_gqa, lead.sched_policy) == (1, True, 0), lead
    short = _f16_plans(_decode_facts(bottom_right=True, **{**chunk, "s_q": 16}))
    assert (short[0].knobs.cga, short[0].knobs.split_kv) == (1, 2), short[0].knobs
    assert any(p.knobs.cga == 1 and p.knobs.split_kv == 1 for p in short), [p.knobs for p in short]
    decode = _f16_plans(_decode_facts(b=8))[0].knobs
    assert (decode.cga, decode.split_kv) == (1, 4), decode
    two_ctas = _f16_plans(_decode_facts(b=4, h_q=32, h_kv=8, s_q=128, causal=True, **_DENSE))
    assert all(p.knobs.split_kv == 1 for p in two_ctas), [p.knobs for p in two_ctas]


@pytest.mark.L0
def test_d128_few_unit_long_kv_splits_to_the_combine_latency_floor():
    """b=1 with a handful of KV heads: the whole launch is a few decode-tile
    CTAs, so the split leg fills the wave with partials -- and once each split is a few
    KV tiles, the combine's serial walk over them costs more than the loop
    saves. The wave model prices that walk at a lone block's latency
    (choose_split_kv's COMBINE_FLOOR), so the lead stops one power of two short
    of the full wave where that is what measures (B200, paged bf16, kernel
    time, heuristic lead against the split one step finer): h=16/2 S_kv=32k
    32 splits at 39.7 us (64: 50.8); h=64/4 S_kv=4k 8 at 20.3 us (16: 22.3),
    the same at S_q=4 MTP (25.4 vs 28.3) and for h=32/8 (20.3 vs 23.6). Where
    the wave boundary already stops the split the lead is what it was:
    h=64/4 S_kv=32k 32 splits (43.0 us; the base cga2 split 16: 48.5), b=4
    h=64/4 S_kv=4k 8 (21.5 vs base 26.9) and b=8 4 (26.6 vs base 38.9)."""

    def lead(**over):
        knobs = _f16_plans(_decode_facts(**{"b": 1, **over}))[0].knobs
        assert knobs.cga == 1 and knobs.pack_gqa is True and knobs.sched_policy == 0, knobs
        return knobs.split_kv

    assert lead(h_q=16, h_kv=2, s_kv=32768) == 32
    assert lead(h_q=64, h_kv=4, s_kv=4096) == 8
    assert lead(h_q=64, h_kv=4, s_kv=4096, s_q=4, causal=True, bottom_right=True) == 8
    assert lead(h_q=32, h_kv=8, s_kv=4096) == 8
    assert lead(h_q=64, h_kv=4, s_kv=32768) == 32
    assert lead(b=4, h_q=64, h_kv=4, s_kv=4096) == 8
    assert lead(b=8, h_q=64, h_kv=4, s_kv=4096) == 4


@pytest.mark.L0
def test_unsplit_leg_accounting_moves_the_wide_head_flavors_too():
    """The unsplit leg paying no combine (choose_split_kv) is shared by every
    flavor's split leg, so the d192x128 and d256 f16 leads it moves belong to
    this change: few-unit 2k-KV chunks with thousands of output rows, whose
    split 2 the phantom combine wave-set used to buy. Measured B200 bf16 dense
    (heuristic lead against the old split 2 pinned): d256 b=1 h=64/4 S_q=128
    mask-free 51.7 vs 75.3 us; d192 b=1 h=32/8 S_q=256 causal 35.3 vs 60.9 us.
    Both stay on cga2 -- the cga1 rule is d128's alone -- and neither list
    proposes a split any more."""
    wide = dict(b=1, s_kv=2048, **_DENSE)
    d256 = _f16_plans(_decode_facts(d_qk=256, d_v=256, h_q=64, h_kv=4, s_q=128, **wide))
    d192 = _f16_plans(_decode_facts(d_qk=192, d_v=128, h_q=32, h_kv=8, s_q=256, causal=True, **wide))
    for plans in (d256, d192):
        assert (plans[0].knobs.cga, plans[0].knobs.split_kv) == (2, 1), plans[0].knobs
        assert all(p.knobs.split_kv == 1 for p in plans), [p.knobs for p in plans]


@pytest.mark.L0
def test_sm100_d192_half_proposals_are_admissible_and_transport_the_chooser(monkeypatch):
    """Every set the SM100 f16 row proposes for a dense half-input d192x128 MHA graph passes mismatch() and sits in
    the flavor's width domain at the sequence lengths around the 512-row pair geometry, masked or not; and the lead
    set carries exactly the width and scheduler select_d192_auto_knobs returns (transport, the chooser mocked both
    ways).  Which width wins where is the chooser's measured business, not a contract of this test."""
    from cudnn.sdpa.fwd import heuristics as heur

    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d192_multi_q")

    def facts(**over):
        base = dict(b=8, h_q=64, h_kv=64, d_qk=192, d_v=128, dtype=cudnn.data_type.BFLOAT16)
        base.update(over)
        return _facts(**base)

    for s in (128, 256, 384, 512, 768, 1024, 1280, 1792, 2048):
        for causal in (True, False):
            f = facts(s_q=s, s_kv=s, causal=causal)
            plans = [p for p in recommend("A", f, _OFFERED) if p.engine_id == 20531]
            assert plans, (s, causal)
            for p in plans:
                assert engines.mismatch(spec.capabilities, f, p.knobs) is None, (s, causal, p.knobs)
                assert p.knobs.cga in engines.effective_cgas(spec.capabilities, f), (s, causal, p.knobs)
    for forced in ((SCHED_LPT, 1), (SCHED_NATURAL, 2)):
        # The split leg keeps the real chooser's answer (the pair): only the unsplit lead is forced.
        monkeypatch.setattr(heur, "select_d192_auto_knobs", lambda params, _forced=forced, **kw: _forced if params.split_kv == 1 else (SCHED_NATURAL, 2))
        lead = [p for p in recommend("A", facts(s_q=640, s_kv=640), _OFFERED) if p.engine_id == 20531][0]
        assert (lead.knobs.sched_policy, lead.knobs.cga) == forced


@pytest.mark.L0
def test_d192_half_default_width_constructs_on_both_targets():
    """The width select_d192_auto_knobs returns for a dense causal half-input MHA graph constructs a configuration on
    the target it was asked about: the SM100 factory for cc 10.0 / 10.3, the SM107 factory for cc 10.7 -- whose d192
    tile has no single-CTA configuration, so the selector must leave that target on the pair."""
    from dataclasses import replace

    from cudnn.sdpa.fwd import config_sm100 as c100
    from cudnn.sdpa.fwd import config_sm107 as c107
    from cudnn.sdpa.fwd.heuristics import select_d192_auto_knobs

    for cc, cfgmod in (((10, 0), c100), ((10, 3), c100), ((10, 7), c107)):
        for s in (128, 256, 384, 512, 768, 1024):
            params = cfgmod.TemplateParams(window_right=0)  # top-left causal
            sched, cga = select_d192_auto_knobs(params, pertensor=False, s_q=s, s_kv=s, device_cc=cc)
            cfg, _ = cfgmod.make_cfg_d192(replace(params, cta_mma=cga, sched_policy=sched))
            assert cfg.CTA_MMA == cga, (cc, s)
            if cc == (10, 7):
                assert cga == 2, (cc, s)


@pytest.mark.L0
def test_sm100_d192_half_single_cta_ring_geometry():
    """The half-input single-CTA d192 tile runs K as three 16 KiB D-subtile slots over one stage and V double-buffered
    (208 KiB under the Q u O slab); the pair and the FP8 single-CTA tile keep one depth for both rings
    (config_sm100.CfgD192.STAGES_K / STAGES_V / K_SUB)."""
    from cudnn.frost.tile_dsl.constants import DTYPE_E4M3
    from cudnn.sdpa.fwd.config_sm100 import _SM100_MAX_DYN_SMEM, TemplateParams, _d192_smem_bytes, make_cfg_d192

    one, _ = make_cfg_d192(TemplateParams(cta_mma=1))
    assert (one.STAGES_KV, one.STAGES_K, one.STAGES_V, one.K_SUB) == (1, 1, 2, 3)
    assert _d192_smem_bytes(one) == 208 * 1024 <= _SM100_MAX_DYN_SMEM
    two, _ = make_cfg_d192(TemplateParams(cta_mma=2))
    assert (two.STAGES_KV, two.STAGES_K, two.STAGES_V, two.K_SUB) == (2, 2, 2, 1)
    fp8, _ = make_cfg_d192(TemplateParams(cta_mma=1, dtype_qkv=DTYPE_E4M3))
    assert (fp8.STAGES_KV, fp8.STAGES_K, fp8.STAGES_V, fp8.K_SUB) == (2, 2, 2, 1)


@pytest.mark.L0
def test_d128_cga_request_domain():
    """The f16 row admits cga1 AND cga2 on d128, split or not (cga1 is the
    decode tile, validated split and unsplit); a width the flavor has no
    configuration for is declined, as is cga1 on the f16 d256 flavor, whose
    kernel mandates CTA2. The fp8 d128 row keeps cga2 only
    (test_quantized_cga_follows_selected_native_flavor pins that side)."""
    spec = next(s for s in engines.ENGINE_SPECS if s.name == _F16)
    for facts in (_decode_facts(), _decode_facts(s_q=4096, s_kv=4096, b=1, h_q=32, h_kv=8, causal=True, **_DENSE)):
        for cga in (1, 2):
            assert engines.mismatch(spec.capabilities, facts, engines.SdpaFwdKnobs(cga=cga)) is None
            assert engines.mismatch(spec.capabilities, facts, engines.SdpaFwdKnobs(cga=cga, split_kv=2)) is None
        assert "one or two CTAs" in engines.mismatch(spec.capabilities, facts, engines.SdpaFwdKnobs(cga=4))
    spec = next(s for s in engines.ENGINE_SPECS if s.name == LOOKAHEAD)
    d256 = _decode_facts(d_qk=256, d_v=256)
    assert engines.mismatch(spec.capabilities, d256, engines.SdpaFwdKnobs(cga=2)) is None
    assert "requires TILE_CGA_M=2" in engines.mismatch(spec.capabilities, d256, engines.SdpaFwdKnobs(cga=1))


@pytest.mark.L0
def test_d128_width_rule_is_one_rule_for_graph_and_adapter():
    """select_d128_auto_cga is the rule behind both the graph path
    (_d128_decode_tile_fits derives pack_g from the candidate's packing) and
    the standalone adapter's default width (api_dsl.SdpaFwdDslSm100, which
    derives it from its pack_gqa request through pack_gqa_group_size): one
    decode tile's rows decide (cga_tile_m(128, 1) == _D128_DECODE_TILE_ROWS);
    a ragged graph keeps cga2 unless it is the decode tile's ragged-Q leg.
    (The adapter's cga DOMAIN is #1094's
    test_standalone_cga_domain_cga1_is_a_decode_tile_only_on_d128_f16.)"""
    from cudnn.sdpa.fwd.config_sm100 import cga_tile_m, pack_gqa_group_size
    from cudnn.sdpa.fwd.heuristics import _D128_DECODE_TILE_ROWS, _d128_decode_tile_fits, select_d128_auto_cga

    assert cga_tile_m(128, 1) == _D128_DECODE_TILE_ROWS == 128
    assert cga_tile_m(128, 2) == 512
    caps = next(s for s in engines.ENGINE_SPECS if s.name == _F16).capabilities
    cases = (
        (1, 64, 4, True),
        (8, 64, 4, True),
        (9, 64, 4, True),
        (9, 64, 4, False),
        (32, 96, 8, True),
        (33, 96, 8, True),
        (128, 8, 8, False),
        (129, 8, 8, False),
    )
    for s_q, h_q, h_kv, packed in cases:
        facts = _decode_facts(s_q=s_q, h_q=h_q, h_kv=h_kv)
        pack_g = pack_gqa_group_size(h_q // h_kv, 128, partial=True) if packed else 1
        want = 1 if _d128_decode_tile_fits(caps, facts, packed) else 2
        assert select_d128_auto_cga(s_q=s_q, pack_g=pack_g, thd=False) == want, (s_q, h_q, h_kv, packed, want)
        assert want == (1 if s_q * pack_g <= 128 else 2), (s_q, h_q, h_kv, packed, want)
    assert select_d128_auto_cga(s_q=1, pack_g=1, thd=True) == 2
    assert select_d128_auto_cga(s_q=1, pack_g=16, thd=True, thd_decode_leg=True) == 1
    assert select_d128_auto_cga(s_q=129, pack_g=1, thd=True, thd_decode_leg=True) == 2


# ---------------------------------------------------------------------------
# Executable tier — SM100 graph path
# ---------------------------------------------------------------------------


def _is_sm100() -> bool:
    # Pre-Rubin only: the executable tier drives the f16 family, which has no
    # Rubin lowering (Rubin serves per-tensor FP8 only).
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return major == 10 and minor <= 6


def _dsl_available() -> bool:
    try:
        import cutlass.experimental  # noqa: F401
    except ImportError:
        return False
    return True


def _build_decodeish_graph(*, causal=True):
    B, H, SQ, SKV, D = 1, 4, 128, 8192, 128
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.HALF,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    q = g.tensor(dim=(B, H, SQ, D), stride=(SQ * H * D, D, H * D, 1), data_type=cudnn.data_type.HALF, name="q")
    k = g.tensor(dim=(B, H, SKV, D), stride=(SKV * H * D, D, H * D, 1), data_type=cudnn.data_type.HALF, name="k")
    v = g.tensor(dim=(B, H, SKV, D), stride=(SKV * H * D, D, H * D, 1), data_type=cudnn.data_type.HALF, name="v")
    o, st = g.sdpa(name="sdpa", q=q, k=k, v=v, attn_scale=1.0 / math.sqrt(D), is_inference=False, use_causal_mask=causal)
    o.set_output(True).set_dim((B, H, SQ, D)).set_stride((SQ * H * D, D, H * D, 1))
    st.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    return g, (q, k, v, o, st), (B, H, SQ, SKV, D)


def _append_explicit_f16_plan(g, *, split_kv):
    engine = next(e for e in manifest.engines_for(g) if e.name == _F16)
    knobs = {
        cudnn.knob_type.TILE_M: 128,
        cudnn.knob_type.TILE_N: 128,
        cudnn.knob_type.TILE_CGA_M: 1,
        cudnn.knob_type.SCHED_POLICY: 0,
        cudnn.knob_type.SPLIT_KV: split_kv,
        cudnn.knob_type.PACK_GQA: 0,
    }
    g.create_execution_plan(engine.engine_id, knobs)
    index = g.get_execution_plan_count() - 1
    assert g.get_engine_and_knobs_at_index(index) == (engine.engine_id, knobs)
    return index


@pytest.mark.L1
@pytest.mark.skipif(not (_is_sm100() and _dsl_available()), reason="needs an SM100 device and nvidia-cutlass-dsl")
def test_explicit_split_kv_plan_matches_reference_and_roundtrips():
    """Issue F-2 regression: the split plan is graph-reachable, carves its
    slabs from the caller workspace, and recombines exactly."""
    g, (q, k, v, o, st), (B, H, SQ, SKV, D) = _build_decodeish_graph(causal=False)
    split_idx = _append_explicit_f16_plan(g, split_kv=2)
    g.select_plan(split_idx)
    g.check_support()
    g.build_plans()
    assert g.get_workspace_size() > 0, "the split plan must report its partial-slab workspace"

    torch.manual_seed(0)
    q_gpu = torch.randn(B, SQ, H, D, device="cuda", dtype=torch.float16).transpose(1, 2)
    k_gpu = torch.randn(B, SKV, H, D, device="cuda", dtype=torch.float16).transpose(1, 2)
    v_gpu = torch.randn(B, SKV, H, D, device="cuda", dtype=torch.float16).transpose(1, 2)
    o_gpu = torch.empty(B, SQ, H, D, device="cuda", dtype=torch.float16).transpose(1, 2)
    st_gpu = torch.empty(B, H, SQ, 1, device="cuda", dtype=torch.float32)
    ws = torch.empty(g.get_workspace_size(), device="cuda", dtype=torch.uint8)
    g.execute({q: q_gpu, k: k_gpu, v: v_gpu, o: o_gpu, st: st_gpu}, ws)
    torch.cuda.synchronize()

    s = torch.einsum("bhqd,bhkd->bhqk", q_gpu.float(), k_gpu.float()) / math.sqrt(D)
    torch.testing.assert_close(o_gpu, torch.einsum("bhqk,bhkd->bhqd", torch.softmax(s, dim=-1), v_gpu.float()).half(), atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(st_gpu.squeeze(-1), torch.logsumexp(s, dim=-1), atol=2e-3, rtol=2e-3)

    # Autotune replay: the split entry round-trips through (engine_id, knobs).
    eng_id, knobs = g.get_engine_and_knobs_at_index(split_idx)
    assert knobs[cudnn.knob_type.SPLIT_KV] == 2
    g2, (q2, k2, v2, o2, st2), _ = _build_decodeish_graph(causal=False)
    g2.create_execution_plan(eng_id, knobs)
    replay_idx = g2.get_execution_plan_count() - 1
    assert g2.get_engine_and_knobs_at_index(replay_idx) == (eng_id, knobs)
    g2.select_plan(replay_idx)
    g2.check_support()
    g2.build_plans()
    replay_o, replay_st = torch.empty_like(o_gpu), torch.empty_like(st_gpu)
    replay_ws = torch.empty(g2.get_workspace_size(), device="cuda", dtype=torch.uint8)
    g2.execute({q2: q_gpu, k2: k_gpu, v2: v_gpu, o2: replay_o, st2: replay_st}, replay_ws)
    torch.cuda.synchronize()
    torch.testing.assert_close(replay_o, o_gpu, atol=0, rtol=0)
    torch.testing.assert_close(replay_st, st_gpu, atol=0, rtol=0)


@pytest.mark.L1
@pytest.mark.skipif(not (_is_sm100() and _dsl_available()), reason="needs an SM100 device and nvidia-cutlass-dsl")
def test_explicit_natural_unsplit_plan_builds_and_matches_reference():
    """A pinned scheduler is honored regardless of the recommendation list."""
    g, (q, k, v, o, st), (B, H, SQ, SKV, D) = _build_decodeish_graph()
    nat_idx = _append_explicit_f16_plan(g, split_kv=1)
    g.select_plan(nat_idx)
    g.check_support()
    g.build_plans()
    eng_id, knobs = g.get_engine_and_knobs_at_index(nat_idx)
    assert knobs[cudnn.knob_type.SCHED_POLICY] == 0 and knobs[cudnn.knob_type.SPLIT_KV] == 1

    torch.manual_seed(0)
    q_gpu = torch.randn(B, SQ, H, D, device="cuda", dtype=torch.float16).transpose(1, 2)
    k_gpu = torch.randn(B, SKV, H, D, device="cuda", dtype=torch.float16).transpose(1, 2)
    v_gpu = torch.randn(B, SKV, H, D, device="cuda", dtype=torch.float16).transpose(1, 2)
    o_gpu = torch.empty(B, SQ, H, D, device="cuda", dtype=torch.float16).transpose(1, 2)
    st_gpu = torch.empty(B, H, SQ, 1, device="cuda", dtype=torch.float32)
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    g.execute({q: q_gpu, k: k_gpu, v: v_gpu, o: o_gpu, st: st_gpu}, ws)
    torch.cuda.synchronize()
    s = torch.einsum("bhqd,bhkd->bhqk", q_gpu.float(), k_gpu.float()) / math.sqrt(D)
    i = torch.arange(SQ, device="cuda").view(SQ, 1)
    j = torch.arange(SKV, device="cuda").view(1, SKV)
    s = s.masked_fill(j > i, float("-inf"))
    torch.testing.assert_close(o_gpu, torch.einsum("bhqk,bhkd->bhqd", torch.softmax(s, dim=-1), v_gpu.float()).half(), atol=5e-2, rtol=3e-2)


# --- Epilogue gate (PR-A): a FACT the heuristics must never trade against ------

# The REAL Rubin ids, derived from the manifest (recommend() only keys on ``offered.get(spec.name)``, so any
# labels would pass -- but a reader takes literals here for engine ids, and the file's older ``_OFFERED`` labels
# already predate the slot re-cut).  20515 = base + slot 15 (f16), 20514 = base + slot 14 (fp8) today.
_SDPA_FWD_FAMILY = next(f for f in manifest.MANIFEST if f.name == "frost_sdpa_fwd")
_RUBIN_F16, _RUBIN_FP8 = "sdpa_fwd_prefill_sm107", "sdpa_fwd_prefill_sm107_fp8"
# Keep the historical row for pure policy-model checks. Candidate checks use
# all registered implementation owners and re-admit every returned record.
_RUBIN_HALF_NAMES = {s.name for s in engines.ENGINE_SPECS if s.capabilities.sm_lo == 107 and not (s.capabilities.is_fp8 or s.capabilities.is_mxfp8)}
_RUBIN_OFFERED = {name: _SDPA_FWD_FAMILY.engine_id + _SDPA_FWD_FAMILY.slots[name].slot for name in (*_RUBIN_HALF_NAMES, _RUBIN_FP8)}
_RUBIN_HALF_IDS = {_RUBIN_OFFERED[name] for name in _RUBIN_HALF_NAMES}


@pytest.mark.L0
def test_heuristics_never_propose_split_or_pack_for_a_gated_graph(sm107_metadata_target):
    """The fused O * sigmoid(G) epilogue lives in the UNSPLIT, UNPACKED kernel:
    a split's combine would write the un-gated O and a packed tile interleaves
    (token, head) rows the gate's TMA box cannot address.  mismatch() declines
    both pairs, and -- rule 4, never PROPOSE a knob the row cannot honour -- the
    proposal helpers must not emit them either, so no plan is ever listed only
    to be filtered.  Pinned on the proposal helpers with a synthetic row that
    WOULD split / pack an ungated graph, then on the real Rubin rows."""
    import dataclasses

    from cudnn.sdpa.fwd.heuristics import _pack_gqa_eligible, _split_points

    gated = dict(has_epilogue_gate=True, epilogue_gate_dtype=cudnn.data_type.HALF, d_qk=256, d_v=256, device_cc=(10, 7))
    row = engines.sm100_legacy_policy_spec(_RUBIN_F16).capabilities
    permissive = dataclasses.replace(row, split_kv_supported=True, split_d_shapes=None, pack_gqas=frozenset({False, True}), pack_gqa_d_shapes=None)
    # Ungated: the underfilled causal grid (s_q=128, s_kv=8192, 148 SMs) asks for a split; gated: never.
    assert any(p > 1 for p in _split_points(permissive, _facts(d_qk=256, d_v=256, device_cc=(10, 7)), 128, 128, 2)), "the control must split"
    assert _split_points(permissive, _facts(**gated), 128, 128, 2) == [1]
    # Half nonpaged Rubin graphs cannot pack even without a gate. Use the
    # FP8 row with its D256 packing restriction relaxed for this paired probe.
    fp8 = dict(gated, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16, is_fp8=True, epilogue_gate_dtype=cudnn.data_type.BFLOAT16)
    pack_row = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == _RUBIN_FP8)
    pack_row = dataclasses.replace(pack_row, pack_gqa_d_shapes=None)
    pack_facts = _facts(h_q=8, h_kv=2, **fp8)
    assert _pack_gqa_eligible(pack_row, dataclasses.replace(pack_facts, has_epilogue_gate=False), 128) is True, "the control must pack"
    assert _pack_gqa_eligible(pack_row, pack_facts, 128) is False

    # The real rows: every emitted set is unsplit and unpacked, and admissible.
    for facts in (_facts(**gated), _facts(h_q=8, h_kv=2, **gated), _facts(causal=False, **gated)):
        plans = recommend("A", facts, _RUBIN_OFFERED)
        assert plans, "the Rubin f16 row serves the gated d256 graph"
        assert {p.engine_id for p in plans} == {_RUBIN_OFFERED["sdpa_fwd_sm107_d256_lookahead"]}
        for p in plans:
            assert (p.knobs.split_kv or 1) == 1 and not p.knobs.pack_gqa, p.knobs
            spec = next(s for s in engines.ENGINE_SPECS if _RUBIN_OFFERED.get(s.name) == p.engine_id)
            assert engines.mismatch(spec.capabilities, facts, p.knobs) is None
    fp8_owner = "sdpa_fwd_sm107_d256_fp8_single_q"
    offered = dict(_RUBIN_OFFERED, **{fp8_owner: _SDPA_FWD_FAMILY.offered_ids()[fp8_owner]})
    plans = recommend("A", _facts(h_q=8, h_kv=2, **fp8), offered)
    assert plans and {p.engine_id for p in plans} == {offered[fp8_owner]}
    assert all((p.knobs.split_kv or 1) == 1 and not p.knobs.pack_gqa for p in plans), [p.knobs for p in plans]
    # ...and a gated graph on a flavor that does not carry the gate proposes nothing at all.
    assert not recommend("A", _facts(**dict(gated, d_qk=128, d_v=128)), _RUBIN_OFFERED)
    # The ONE exception: a DECODE-shaped gated half graph (S_q x G <= 16 packed rows) splits on the d256 decode
    # tile, whose combine applies the gate -- the split proposal LEADS, floored at 2, packed; an unsplit set stays
    # unpacked (the prefill kernel's fused epilogue) and exists on a dense cache only.  The decode suite pins the
    # full contract; here the proposal helpers and the admissibility of every emitted set.
    decode = dict(
        gated,
        dtype=cudnn.data_type.BFLOAT16,
        epilogue_gate_dtype=cudnn.data_type.BFLOAT16,
        s_q=1,
        s_kv=4096,
        b=4,
        h_q=24,
        h_kv=2,
        causal=False,
        device_sm_count=204,
    )
    for cache in (dict(has_paged_kv=True, page_size=16, padded=True), dict(padded=False)):
        f = _facts(**decode, **cache)
        assert _pack_gqa_eligible(row, f, 128, 2) and not _pack_gqa_eligible(row, f, 128, 1) and _pack_gqa_eligible(row, f, 128), cache  # None = some plan
        points = _split_points(row, f, 128, 128, 2, pack_g=12)
        assert points[0] >= 2 and (1 in points) == (not f.has_paged_kv), (cache, points)
        plans = recommend("A", f, _RUBIN_OFFERED)
        assert plans and plans[0].knobs.pack_gqa is True and plans[0].knobs.split_kv >= 2, [p.knobs for p in plans]
        for p in plans:
            caps = next(s.capabilities for s in engines.ENGINE_SPECS if _RUBIN_OFFERED.get(s.name) == p.engine_id)
            assert engines.mismatch(caps, f, p.knobs) is None, (cache, p.knobs, engines.mismatch(caps, f, p.knobs))
            assert not (p.knobs.pack_gqa and (p.knobs.split_kv or 1) == 1), p.knobs
        assert any((p.knobs.split_kv or 1) == 1 for p in plans) == (not f.has_paged_kv), [p.knobs for p in plans]


@pytest.mark.L0
def test_rubin_gated_decode_tile_split_declines_execute_time_shape_overrides(sm107_metadata_target):
    """The gate-in-combine split binds G to the plan's declared (B, H_q, S_q, D_v) (prepared.CombineGate), while a graph
    that permits execute-time geometry (shape overrides) may change either at execute: the row never serves such a graph
    on the decode tile's split -- the facts-level predicate says so (one definition for mismatch, the heuristics and the
    adapter), mismatch names the overrides, the lowering-side admission agrees, and the proposal helpers emit no split or
    packed set for it (its unsplit plan keeps the fused-gate prefill kernel).  The same graph WITHOUT overrides rides the
    tile's split -- the control."""
    import dataclasses

    from cudnn.sdpa.fwd.engines import _prepared_decline_reason, d256_decode_tile_selected
    from cudnn.sdpa.fwd.heuristics import _pack_gqa_eligible, _split_points

    row = engines.sm100_legacy_policy_spec(_RUBIN_F16).capabilities
    gated = _decode_d256_facts(
        device_cc=(10, 7),
        device_sm_count=204,
        b=4,
        h_q=24,
        has_epilogue_gate=True,
        epilogue_gate_dtype=cudnn.data_type.BFLOAT16,
        has_paged_kv=False,
        page_size=0,
        padded=False,
    )
    assert d256_decode_tile_selected(row, gated, 12, 2) and engines.mismatch(row, gated, engines.SdpaFwdKnobs(pack_gqa=True, split_kv=2)) is None, "the control"
    assert _split_points(row, gated, 128, 128, 2, pack_g=12)[0] >= 2 and _pack_gqa_eligible(row, gated, 128, 2), "the control proposes the gated split"
    over = dataclasses.replace(gated, shape_overrides=True)
    assert not d256_decode_tile_selected(row, over, 12, 2) and not d256_decode_tile_selected(row, over, 1, 2) and not d256_decode_tile_selected(row, over, 12)
    why = engines.mismatch(row, over, engines.SdpaFwdKnobs(split_kv=2))
    assert why and "shape overrides" in why, why
    why = engines.mismatch(row, over, engines.SdpaFwdKnobs(pack_gqa=True, split_kv=2))
    assert why and "decode tile" in why, why  # the packed request falls at the row's PackGQA rule first (the tile is not selected)
    why = _prepared_decline_reason(row, over, 2)
    assert why and "shape overrides" in why, why
    assert "shape overrides" not in (_prepared_decline_reason(row, over, 1) or ""), "the unsplit question is not this decline"
    assert _split_points(row, over, 128, 128, 2, pack_g=12) == [1], _split_points(row, over, 128, 128, 2, pack_g=12)
    assert not _pack_gqa_eligible(row, over, 128, 2) and not _pack_gqa_eligible(row, over, 128)


# --- cc 10.7 dense d128 half: the shared decode tile and PackGQA (issue #1472) --------------------------------------


def _sm107_d128_facts(**over):
    """Issue #1472's verify cell on cc 10.7: dense bf16 d128 64/8 at S_q 8 over a 2056-token cache, bottom-right
    causal, an attention sink, 216 SMs (the board the levers were measured on)."""
    base = dict(
        b=128,
        h_q=64,
        h_kv=8,
        s_q=8,
        s_kv=2056,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.BFLOAT16,
        causal=True,
        bottom_right=True,
        has_sink=True,
        device_cc=(10, 7),
        device_sm_count=216,
    )
    base.update(over)
    return _facts(**base)


def _sm107_f16_plans(facts):
    """The cc 10.7 half row's proposals for ``facts``, each re-admitted by mismatch() (honored-or-never-listed)."""
    plans = [p for p in recommend("A", facts, _RUBIN_OFFERED) if p.engine_id in _RUBIN_HALF_IDS]
    assert plans, "the cc 10.7 half row must serve this graph"
    specs = {_RUBIN_OFFERED[s.name]: s for s in engines.ENGINE_SPECS if s.name in _RUBIN_HALF_NAMES}
    assert all(engines.mismatch(specs[p.engine_id].capabilities, facts, p.knobs) is None for p in plans), [p.knobs for p in plans]
    return plans


@pytest.mark.L0
@pytest.mark.parametrize(
    "over",
    [dict(), dict(h_kv=4, s_q=4, s_kv=2052), dict(s_q=1, causal=False, bottom_right=False), dict(s_q=16, h_kv=16), dict(padded=True), dict(h_q=8, h_kv=8)],
    ids=["issue_64_8_q8", "issue_64_4_q4", "plain_decode_q1", "q16_g4_one_tile", "padded_mtp", "mha_q8"],
)
def test_sm107_d128_decode_shaped_sets_ride_the_decode_tile(sm107_metadata_target, over):
    """S_q * pack_g <= 128 on the cc 10.7 half row (issue #1472): every proposed set runs the shared decode tile (cga1 --
    the tile-fit contract, as test_sdpa_fwd_decode_d128_sm100 pins on the SM100 row), none splits (the sink), a GQA
    graph lists BOTH packings (admission; which leads is the ranking's business), an MHA graph none packed, and a causal
    graph lists NATURAL and LPT both (which leads follows the measured tables,
    test_sm107_shared_d128_scheduler_follows_the_measured_tables; both reachable for autotune)."""
    facts = _sm107_d128_facts(**over)
    plans = _sm107_f16_plans(facts)
    assert all(p.knobs.cga == 1 for p in plans), [p.knobs for p in plans]
    assert all((p.knobs.split_kv or 1) == 1 for p in plans), [p.knobs for p in plans]
    packings = {bool(p.knobs.pack_gqa) for p in plans}
    assert packings == ({True, False} if facts.h_q != facts.h_kv else {False}), [p.knobs for p in plans]
    scheds = {p.knobs.sched_policy for p in plans}
    assert 0 in scheds, scheds  # SCHED_NATURAL
    if facts.causal:
        assert SCHED_LPT in scheds, scheds


@pytest.mark.L0
@pytest.mark.parametrize("s_q", [512, 129], ids=["q512", "q129"])
def test_sm107_d128_prefill_shaped_sets_list_both_widths(sm107_metadata_target, s_q):
    """Above one decode tile's rows on every leg (129 rows overflow the unpacked tile too) the cc 10.7 half row lists both
    widths (the decode tile and the cga2 prefill pipeline; which leads is the wave rule's business, issue #1518) and a
    packed set (the shared SM100 prefill body) next to the unpacked Rubin body."""
    plans = _sm107_f16_plans(_sm107_d128_facts(b=1, h_kv=4, s_q=s_q, s_kv=max(512, s_q)))
    assert {p.knobs.cga for p in plans} == {1, 2}, [p.knobs for p in plans]
    assert {bool(p.knobs.pack_gqa) for p in plans} == {True, False}, [p.knobs for p in plans]


@pytest.mark.L0
def test_sm107_d128_prefolded_graphs_keep_the_native_body(sm107_metadata_target):
    """The pre-folded scale (attn_scale_prefolded) is an arm of the Rubin prefill body only -- the shared SM100 bodies
    apply the scale in-kernel -- so a pre-folded dense d128 graph keeps the cga2 domain, proposes no packed set, and an
    explicit cga=1 or PackGQA pin is a typed decline (the heuristics never propose them; the cc 10.7 lever sweeps'
    FLOAT+fold cases keep their plan)."""
    from cudnn.sdpa.fwd.engines import effective_cgas

    spec = engines.sm100_legacy_policy_spec(_RUBIN_F16)
    facts = _sm107_d128_facts(attn_scale_prefolded=True)
    assert effective_cgas(spec.capabilities, facts) == frozenset({2})
    plans = _sm107_f16_plans(facts)
    assert all(p.knobs.cga == 2 and not p.knobs.pack_gqa for p in plans), [p.knobs for p in plans]
    assert "outside this engine's domain" in engines.mismatch(spec.capabilities, facts, engines.SdpaFwdKnobs(cga=1))
    assert "pre-folded" in engines.mismatch(spec.capabilities, facts, engines.SdpaFwdKnobs(pack_gqa=True))


@pytest.mark.L0
def test_sm107_d128_cga_and_pack_admission(sm107_metadata_target):
    """Explicit pins on the cc 10.7 half row (issue #1472): dense d128 half admits cga=1 (the shared decode tile) and
    cga=2, and PackGQA for every group that divides the 128-row tile (4 / 8 / 16; the d64 envelope too). Partial
    groups (96/8) also run on native cga=2; shared cga=1 retains its divisibility rule. Dense d256 packs within its route
    (S_q x G within two token units of the 32-column tile) and keeps its paged-THD-only PackGQA past it, THD nonpaged
    admits both native prefill widths and unsplit packing, and dense PAGED queries admit native cga=1 and cga=2
    since #2375 (the native D128 loader reads dense Q over page pools)."""
    from dataclasses import replace

    from cudnn.sdpa.fwd.engines import effective_cgas

    caps = engines.sm100_legacy_policy_spec(_RUBIN_F16).capabilities
    pack = engines.SdpaFwdKnobs(pack_gqa=True)
    for cga in (1, 2):
        assert engines.mismatch(caps, _sm107_d128_facts(), engines.SdpaFwdKnobs(cga=cga)) is None, cga
    for h_kv in (16, 8, 4):
        assert engines.mismatch(caps, _sm107_d128_facts(h_kv=h_kv), pack) is None, h_kv
    assert engines.mismatch(caps, _sm107_d128_facts(d_qk=64, d_v=64), pack) is None
    partial = _sm107_d128_facts(h_q=96, h_kv=8)
    assert engines.mismatch(caps, partial, pack) is None
    assert engines.mismatch(caps, partial, replace(pack, cga=2)) is None
    assert "divide" in engines.mismatch(caps, partial, replace(pack, cga=1))
    # dense d256 (64/8 at S_q 8 = 64 packed rows = ONE unit of the 64-column tile; S_q 16 = 128 rows = two units of it): the d256
    # decode tile packs the whole group, so the request is ADMITTED; past the route (S_q 17 = 136 rows, a third unit) the dense d256
    # prefill kernel runs unpacked and the packed request is a typed decline naming the decode tile among the routes
    assert engines.mismatch(caps, _sm107_d128_facts(d_qk=256, d_v=256), pack) is None
    assert engines.mismatch(caps, _sm107_d128_facts(d_qk=256, d_v=256, s_q=16), pack) is None
    past_route = engines.mismatch(caps, _sm107_d128_facts(d_qk=256, d_v=256, s_q=17), pack)
    assert past_route is not None and "decode tile" in past_route, past_route
    thd = _sm107_d128_facts(thd=True, padded=True)
    assert engines.mismatch(caps, thd, engines.SdpaFwdKnobs(cga=1)) is None
    assert engines.mismatch(caps, thd, pack) is None
    assert engines.mismatch(caps, replace(thd, h_q=96), pack) is None
    assert engines.mismatch(caps, thd, replace(pack, split_kv=2)) is not None
    assert effective_cgas(caps, _sm107_d128_facts(has_paged_kv=True, page_size=16, padded=True)) == frozenset({1, 2})  # #2375


@pytest.mark.L0
def test_sm107_d128_sink_free_decode_sets_are_admissible(sm107_metadata_target):
    """Sink-free small-batch long-KV decode on cc 10.7 (b=1, 64/8, S_q 1, 32k keys, no mask): the proposals ride the
    decode tile, a packed set is among them, and every set -- the split ones included (the shared dense combine on
    cc 10.7) -- passes mismatch().  The split COUNT is the wave model's choice and is not asserted."""
    facts = _sm107_d128_facts(b=1, s_q=1, s_kv=32768, causal=False, bottom_right=False, has_sink=False)
    plans = _sm107_f16_plans(facts)
    assert all(p.knobs.cga == 1 for p in plans), [p.knobs for p in plans]
    assert any(p.knobs.pack_gqa for p in plans), [p.knobs for p in plans]


@pytest.mark.L0
@pytest.mark.parametrize(
    "over, first_sched",
    [
        (dict(), SCHED_LPT),
        (dict(s_q=1, s_kv=32768), SCHED_LPT),  # b=128: no split; at b=1 the split leads, sink or not
        (dict(b=32, s_q=16, s_kv=8192), SCHED_LPT),
        (dict(b=8, s_q=1, s_kv=1024), 0),
        (dict(b=8, s_q=4, s_kv=4096, d_qk=128, d_v=128, window_left=128), 0),
        (dict(h_kv=4, s_q=16, s_kv=2048), 0),
        (dict(b=2, s_q=4096, s_kv=4096, window_left=1024), 0),
        (dict(b=2, s_q=4096, s_kv=4096, window_left=1024, has_sink=False), 0),
    ],
    ids=[
        "issue_cell_lpt",
        "long_cache_lpt",
        "q16_g8_one_tile_lpt",
        "short_cache_natural",
        "swa_decode_natural",
        "packed_cga2_band_natural",
        "swa_prefill_natural",
        "swa_prefill_sink_free_natural",
    ],
)
def test_sm107_shared_d128_scheduler_follows_the_measured_tables(sm107_metadata_target, over, first_sched):
    """The scheduler lead of the cc 10.7 shared dense d128 legs (issue #1472's tables, heuristics._SM107_DECODE_TILE_LPT_MIN_KV
    and the two cc 10.7 arms of _sched_points): the unsplit packed decode tile walks plain LPT first from a 2k cache on; a short
    cache, a sliding window (on the decode tile and on the packed cga2 prefill body alike) and the one-cluster packed cga2
    band keep NATURAL first.  The other policy is always listed as a runner and every proposed set stays admissible; the
    SM100 row's one-cluster NATURAL lead on the same decode shape is untouched."""
    facts = _sm107_d128_facts(**over)
    plans = _sm107_f16_plans(facts)
    first = plans[0].knobs
    if over.get("d_qk") == 128:
        # D128 still reaches the shared decode tile when packed. D64 has
        # its own native packed tile and is covered by the flavor contract test.
        caps = engines.sm100_legacy_policy_spec(_RUBIN_F16).capabilities
        assert any(p.knobs.pack_gqa for p in plans), [p.knobs for p in plans]
        assert any(not p.knobs.pack_gqa for p in plans), [p.knobs for p in plans]
        assert all(engines.mismatch(caps, facts, p.knobs) is None for p in plans), [p.knobs for p in plans]
        return
    assert first.pack_gqa is True, first
    assert first.sched_policy == first_sched, [p.knobs for p in plans]
    other = SCHED_LPT if first_sched == 0 else 0
    assert any(p.knobs.sched_policy == other for p in plans), [p.knobs for p in plans]
    sm100 = _facts(
        b=32, h_q=64, h_kv=4, s_q=4, s_kv=4096, dtype=cudnn.data_type.BFLOAT16, causal=True, bottom_right=True, padded=True, has_paged_kv=True, page_size=16
    )
    sm100_plans = [p for p in recommend("A", sm100, _OFFERED) if p.engine_id in _HALF_IDS]
    assert sm100_plans and sm100_plans[0].knobs.sched_policy in (None, 0), sm100_plans[0].knobs


@pytest.mark.L0
@pytest.mark.parametrize(
    "over, lpt",
    [
        (dict(b=1, s_q=4096, s_kv=4096), True),  # d128, 4.7 waves
        (dict(b=16, s_q=8192, s_kv=8192), False),  # d128, 152 waves
        (dict(b=16, s_q=8192, s_kv=8192, d_qk=64, d_v=64), True),  # the 1-CTA d64 flavor at any size
        (dict(b=1, s_q=4096, s_kv=4096, d_qk=256, d_v=256), False),  # d256 keeps NATURAL
        (dict(b=1, s_q=4096, s_kv=4096, window_left=1024), False),
        (dict(b=1, s_q=4096, s_kv=4096, has_sink=True), False),
        (dict(b=1, s_q=4096, s_kv=4096, causal=False, bottom_right=False), False),
    ],
    ids=["d128_few_waves", "d128_many_waves", "d64_any_size", "d256", "window", "sink", "no_mask"],
)
def test_sm107_unpacked_causal_thd_scheduler(sm107_metadata_target, over, lpt):
    """cc 10.7 half THD prefill without packing (MHA here): LPT leads on d64 and on d128 up to
    _SM107_THD_LPT_MAX_WAVES, NATURAL otherwise; the other policy stays listed for autotune (rubin_sched_thd study)."""
    from cudnn.sdpa.fwd.heuristics import _sched_points

    caps = engines.sm100_legacy_policy_spec(_RUBIN_F16).capabilities
    facts = _sm107_d128_facts(**{**dict(h_q=32, h_kv=32, thd=True, padded=True, has_sink=False), **over})
    points = _sched_points(caps, facts)
    assert points[0] == (SCHED_LPT if lpt else SCHED_NATURAL), points
    assert set(points) == {SCHED_LPT, SCHED_NATURAL}, points


def _decode_d256_facts(**over):
    """Qwen3.5 decode as served: 32/2 heads (packed 16:1), d=256, S_q=1, paged
    (page 16) over a 4096-key table, on a 148-SM SM100 part."""
    base = dict(
        b=32,
        h_q=32,
        h_kv=2,
        s_q=1,
        s_kv=4096,
        d_qk=256,
        d_v=256,
        dtype=cudnn.data_type.BFLOAT16,
        causal=False,
        padded=True,
        has_paged_kv=True,
        page_size=16,
        device_cc=(10, 0),
        device_sm_count=148,
    )
    base.update(over)
    return SdpaGraphFacts(**base)


@pytest.mark.L0
def test_decode_tile_split_points_lead_with_the_eager_safe_choice():
    """A d256 graph the decode tile serves gets the decode split model
    (choose_decode_tile_split_kv), not the prefill fit: the LEADING set is the
    choice that also pays for the split path's second launch (device-side only
    since the native binder issues both from C++), the captured caller's
    optimum follows as a runner-up where it differs, and no-split closes the
    list. The same graph one token wider (S_q=2: 32 packed rows, the
    compiled-but-unrouted 32-column tile) or longer (S_q=3: 48 rows) is the
    prefill tile's launch and keeps the prefill model, which does not split
    either shape at b=32."""

    def sets(**over):
        return [p.knobs for p in recommend("A", _decode_d256_facts(**over), _OFFERED) if p.engine_id in _HALF_IDS]

    serving = sets()
    assert serving[0].split_kv == 1 and serving[0].pack_gqa is True, serving[0]
    assert [k.split_kv for k in serving if k.split_kv > 1] == [2], serving
    small = sets(b=8)
    assert small[0].split_kv == 8, small[0]
    assert any(k.split_kv == 1 for k in small[1:]), small
    saturated = sets(b=128)
    assert all(k.split_kv == 1 for k in saturated), saturated
    long_kv = sets(s_kv=16384)
    assert long_kv[0].split_kv == 2, long_kv[0]
    # The 16-row MTP step (Qwen3-Next 16/2 at S_q=2 bottom-right: 8:1 packing)
    # is decode-shaped and follows the serving shape's policy.
    mtp16 = sets(h_q=16, s_q=2, causal=True, bottom_right=True)
    assert mtp16[0].split_kv == 1 and mtp16[0].pack_gqa is True, mtp16[0]
    assert [k.split_kv for k in mtp16 if k.split_kv > 1] == [2], mtp16
    # The 32-row MTP step (32/2 at S_q=2) is NOT routed onto the decode tile
    # (config_sm100.D256_DECODE_ROUTED_MAX_Q_ROWS): the prefill model, unsplit.
    mtp32 = sets(s_q=2, causal=True, bottom_right=True)
    assert mtp32[0].split_kv == 1 and mtp32[0].pack_gqa is True and all(k.split_kv == 1 for k in mtp32), mtp32
    prefill = sets(s_q=3)
    assert prefill[0].split_kv == 1 and all(k.split_kv == 1 for k in prefill), prefill
    # A caller that declared CUDA-graph replay (pygraph(is_cuda_graph_replay_expected=True)
    # -> facts.cuda_graph_replay) pays the second launch once at capture: the
    # captured optimum LEADS and the eager-safe choice follows as a runner-up
    # (after the tile / scheduler / packing runners, like any later split
    # point). The saturated, small-batch and long-cache verdicts do not move
    # (both models agree there already).
    replay = sets(cuda_graph_replay=True)
    assert replay[0].split_kv == 2 and replay[0].pack_gqa is True, replay[0]
    assert any(k.split_kv == 1 and k.pack_gqa is True for k in replay[1:]), replay
    assert [k.split_kv for k in replay if k.split_kv > 1] == [2], replay
    assert sets(b=8, cuda_graph_replay=True)[0].split_kv == 8
    assert all(k.split_kv == 1 for k in sets(b=128, cuda_graph_replay=True))
    assert sets(s_kv=16384, cuda_graph_replay=True)[0].split_kv == 2
    mtp16r = sets(h_q=16, s_q=2, causal=True, bottom_right=True, cuda_graph_replay=True)
    assert mtp16r[0].split_kv == 2 and any(k.split_kv == 1 and k.pack_gqa is True for k in mtp16r[1:]), mtp16r
    # The prefill tile's shapes have no launch term to waive: the hint moves nothing.
    assert all(k.split_kv == 1 for k in sets(s_q=3, cuda_graph_replay=True))


@pytest.mark.L0
def test_decode_tile_model_counts_the_whole_packed_group():
    """96/8 (G = 12) at d256: the prefill tile packs gcd(12, 128) = 4 heads per
    row-group (partial PackGQA), the decode tile packs all 12 (HEADS_PER_TILE =
    QH_PER_KH, no partial form), so its routing test and its split model count
    S_q x 12 like the adapter does: S_q = 1 is a 12-row decode launch of b x 8
    units, S_q = 2 (24 rows) is the prefill tile's graph unless the launch is big
    enough for the 32-column tile (config_sm100.d256_wide_decode_launch).  Fed the
    partial group the model would call S_q = 2 an 8-row decode launch and cost it
    with the decode model while the adapter lowers it onto the prefill tile."""
    from cudnn.sdpa.fwd.heuristics import _d256_decode_tile_selected, _decode_tile_pack_g, _pack_gqa_group

    # This tests central selection before an owner is chosen, using its retained union policy input.
    row = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == _LEGACY_F16)
    one, two = _decode_d256_facts(h_q=96, h_kv=8, s_q=1), _decode_d256_facts(h_q=96, h_kv=8, s_q=2, b=2)
    partial = _pack_gqa_group(row, one, 128, True)
    assert partial == 4, partial
    assert _decode_tile_pack_g(one, partial) == 12 and _decode_tile_pack_g(one, 1) == 1
    assert _d256_decode_tile_selected(row, one, _decode_tile_pack_g(one, partial))
    assert _d256_decode_tile_selected(row, two, partial), "the control: the partial group would admit the 24-row graph"
    assert not _d256_decode_tile_selected(row, two, _decode_tile_pack_g(two, partial))
    # The same S_q = 2 step in a launch big enough to be HBM-bound rides the 32-column tile.
    wide = _decode_d256_facts(h_q=96, h_kv=8, s_q=2, b=32, s_kv=8192)
    assert _d256_decode_tile_selected(row, wide, _decode_tile_pack_g(wide, partial))


@pytest.mark.L0
def test_rubin_decode_tile_packs_the_whole_group_and_takes_the_decode_split_model(sm107_metadata_target):
    """The Rubin half row's twin of the two SM100 decode-tile tests above, on cc 10.7 at 204 SMs:
    the row claims PackGQA at d256 for the decode tile ONLY (pack_gqa_d_shapes carries (256, 256);
    the d256 prefill kernel runs unpacked), so a decode-shaped graph -- paged OR dense, the dense
    cache no longer excluded -- leads PACKED with the decode split model's eager-safe choice (the
    captured optimum under cuda_graph_replay), every emitted set admissible by mismatch; the 24/2
    geometry (G = 12, which no prefill tile can pack: 128 % 12 != 0 and the Rubin row has no partial
    form) packs the WHOLE group, its group read as 12 so the model sees 2 x B units; the MTP steps
    ride the 32-column tile on this row (config_sm107.decode_d256_q_tile): 32/2 at S_q = 2 (32 rows)
    packs in ONE unit, 24/2 at S_q = 4 (48 rows) in TWO token units of two tokens, so the model sees
    2 x 2 x B units streaming the KV range -- the split picks follow; past the route (24/2 at S_q = 5:
    three units) there is no packed set and a packed request is a typed decline; a prefill-shaped
    dense d256 graph stays unpacked / unsplit; the padded dense cache and the sink keep the shared
    no-split rules."""
    from cudnn.sdpa.fwd.heuristics import _d256_decode_tile_selected, _pack_gqa_eligible, _pack_gqa_group

    row = engines.sm100_legacy_policy_spec(_RUBIN_F16).capabilities
    assert (256, 256) in row.pack_gqa_d_shapes and (256, 256) in row.split_d_shapes

    def facts(**over):
        return _decode_d256_facts(device_cc=(10, 7), device_sm_count=204, **over)

    def sets(**over):
        f = facts(**over)
        out = [p.knobs for p in _sm107_f16_plans(f)]
        assert out, over
        return out

    serving = sets()
    assert serving[0].pack_gqa is True and serving[0].split_kv == 1, serving[0]
    assert [k.split_kv for k in serving if k.split_kv > 1] == [2], serving
    replay = sets(cuda_graph_replay=True)
    assert replay[0].pack_gqa is True and replay[0].split_kv == 2 and any(k.split_kv == 1 and k.pack_gqa is True for k in replay[1:]), replay
    small = sets(b=8)
    assert small[0].pack_gqa is True and small[0].split_kv == 8 and any(k.split_kv == 1 for k in small[1:]), small
    assert sets(b=3)[0].split_kv == 16
    # b = 128: 256 units on 204 SMs are a wave and a quarter -- the eager lead stays unsplit (the second launch costs more
    # than the tail wave it would halve), the replaying caller's runner-up splits once (the wave term: measured on the
    # Rubin performance class at B 128 x kv 4K on the 64-column tile, split 2 ran the tile 11 % faster than unsplit).
    saturated = sets(b=128)
    assert saturated[0].split_kv == 1 and [k.split_kv for k in saturated if k.split_kv > 1] == [2], saturated
    assert sets(b=128, cuda_graph_replay=True)[0].split_kv == 2
    # The 24/2 geometry: the whole group, dense or paged.
    q24 = facts(h_q=24, b=3, s_kv=1000)
    assert _pack_gqa_eligible(row, q24, 128) and _pack_gqa_group(row, q24, 128, True) == 12
    assert _d256_decode_tile_selected(row, q24, 12) and _d256_decode_tile_selected(row, facts(h_q=24, s_q=2), 12)  # S_q = 2: the 32-column tile
    assert _d256_decode_tile_selected(row, facts(h_q=24, s_q=4), 12) and not _d256_decode_tile_selected(row, facts(h_q=24, s_q=5), 12)
    assert sets(h_q=24, b=3, s_kv=1000)[0].pack_gqa is True
    dense_padded = sets(h_q=24, b=3, s_kv=1000, has_paged_kv=False, page_size=0)
    assert dense_padded[0].pack_gqa is True and all(k.split_kv == 1 for k in dense_padded), dense_padded
    dense_unpadded = sets(h_q=24, b=3, s_kv=1024, has_paged_kv=False, page_size=0, padded=False)
    assert dense_unpadded[0].pack_gqa is True and any(k.split_kv > 1 for k in dense_unpadded), dense_unpadded
    # MTP: 16 rows pack and follow the serving policy; 32 rows (32/2 at S_q = 2) pack on the 32-column tile
    # in one unit (the Rubin route), 48 rows (24/2 at S_q = 4) in two TOKEN UNITS the model counts as streams.
    mtp16 = sets(h_q=16, s_q=2, causal=True, bottom_right=True)
    assert mtp16[0].pack_gqa is True and mtp16[0].split_kv == 1 and [k.split_kv for k in mtp16 if k.split_kv > 1] == [2], mtp16
    mtp32 = sets(s_q=2, causal=True, bottom_right=True)
    assert mtp32[0].pack_gqa is True, mtp32
    assert _pack_gqa_eligible(row, facts(s_q=2), 128) and _pack_gqa_group(row, facts(s_q=2), 128, True) == 16
    assert engines.mismatch(row, facts(s_q=2), engines.SdpaFwdKnobs(pack_gqa=True)) is None
    assert engines.mismatch(row, facts(s_q=2, has_paged_kv=False, page_size=0), engines.SdpaFwdKnobs(pack_gqa=True)) is None
    from cudnn.sdpa.fwd.config_sm100 import decode_d256_q_units
    from cudnn.sdpa.fwd.heuristics import _DECODE_TILE_SPLIT_LAUNCH_COST_CC107, _split_points, choose_decode_tile_split_kv
    from cudnn.sdpa.fwd.config_sm107 import decode_d256_q_tile as rubin_q_tile

    mtp4 = facts(h_q=24, s_q=4, causal=True, bottom_right=True)  # 24/2 at S_q = 4 over pages, bottom-right: ONE unit of the 64-column tile
    assert rubin_q_tile(4, 12, paged=True, masked=True) == 64 and decode_d256_q_units(4, 12, 64) == 1
    assert rubin_q_tile(4, 12, paged=True, masked=False) == 32 and decode_d256_q_units(4, 12, 32) == 2  # mask-free over pages: two 32-column units
    assert engines._facts_decode_form(mtp4) == (True, True)
    assert _pack_gqa_eligible(row, mtp4, 128) and _pack_gqa_group(row, mtp4, 128, True) == 12
    # the model's inputs as _split_points passes them: the arch line (the row's: cc 10.7, with its own eager charge), the combine
    # grid (B 32 x 24 heads x S_q 4 = 768 lean blocks) and the row's per-partial price
    want = choose_decode_tile_split_kv(
        units=32 * 2 * 1,
        kv_tiles=4096 // 128,
        sm_count=204,
        q_tile=64,
        launch_cost=_DECODE_TILE_SPLIT_LAUNCH_COST_CC107,
        device_cc=(10, 7),
        combine_grid=(32, 24, 4),
    )
    assert _split_points(row, mtp4, 128, 128, 2, pack_g=12)[0] == want, (_split_points(row, mtp4, 128, 128, 2, pack_g=12), want)
    assert sets(h_q=24, s_q=4, causal=True, bottom_right=True)[0].pack_gqa is True
    mtp8 = facts(h_q=24, s_q=8, causal=True, bottom_right=True)  # 96 rows: two units of the 64-column tile, the model's streams
    assert rubin_q_tile(8, 12, paged=True, masked=True) == 64 and decode_d256_q_units(8, 12, 64) == 2 and _pack_gqa_eligible(row, mtp8, 128)
    want8 = choose_decode_tile_split_kv(units=32 * 2 * 2, kv_tiles=4096 // 128, sm_count=204, q_tile=64, device_cc=(10, 7), combine_grid=(32, 24, 8))
    assert _split_points(row, mtp8, 128, 128, 2, pack_g=12)[0] == want8, (_split_points(row, mtp8, 128, 128, 2, pack_g=12), want8)
    # Past the route (a third token unit of the 64-column tile): no packed set, the packed request a typed decline.
    mtp11 = facts(h_q=24, s_q=11, causal=True, bottom_right=True)
    assert rubin_q_tile(11, 12, paged=True, masked=True) == 0 and not _pack_gqa_eligible(row, mtp11, 128)
    assert all(k.pack_gqa is not True for k in sets(h_q=24, s_q=11, causal=True, bottom_right=True))
    why = engines.mismatch(row, mtp11, engines.SdpaFwdKnobs(pack_gqa=True))
    assert why and "decode tile" in why, why
    # MHA, the sink, and a prefill-shaped dense graph: unpacked / unsplit as the shared rules say.
    assert all(k.pack_gqa is not True for k in sets(h_q=4, h_kv=4, b=3, s_kv=1000))
    sink = sets(h_q=16, b=3, s_kv=700, has_sink=True)
    assert sink[0].pack_gqa is True and all(k.split_kv == 1 for k in sink), sink
    prefill = facts(s_q=512, h_q=16, causal=True, has_paged_kv=False, page_size=0, padded=False)
    assert all(k.pack_gqa is not True and k.split_kv == 1 for k in sets(s_q=512, h_q=16, causal=True, has_paged_kv=False, page_size=0, padded=False))
    # Native unpacked prefill now supports an explicit split request; this
    # does not change the existing heuristic's unsplit recommendation above.
    assert engines.mismatch(row, prefill, engines.SdpaFwdKnobs(split_kv=2)) is None
    # The paged THD d256 packed graph is NOT the decode tile's (it has no THD scheduler): unsplit at CGA2 it is served by
    # the paged half prefill pipeline's own D256 PackGQA (config_sm100.supports_paged_d256_pack_gqa); a SPLIT packed
    # request has no route on either path and the decline names both.
    assert engines.mismatch(row, facts(thd=True), engines.SdpaFwdKnobs(pack_gqa=True)) is None
    assert engines.mismatch(row, facts(thd=True), engines.SdpaFwdKnobs(pack_gqa=True, cga=2, split_kv=1)) is None
    why = engines.mismatch(row, facts(thd=True), engines.SdpaFwdKnobs(pack_gqa=True, split_kv=2))
    assert why and "decode tile" in why and "paged half THD" in why, why


@pytest.mark.L0
def test_rubin_decode_width_is_64_exactly_when_two_32_column_units_would_be_needed():
    """The Rubin route's width pick, stated as the MEASURED rule rather than as a table lookup: a packed step rides
    the 64-column tile exactly when it would otherwise need two or more token units of the 32-column tile, one
    32-column unit when its rows fit one, the 16-column tile below that -- always ONE token unit inside the table.
    Measured on the Rubin performance class (212 SMs) at the 24/2 and 32/2 geometries: at S_q 2 (one 32-column
    unit) the 32-column tile is the faster kernel, at S_q 3 (two units) the 64-column one, because one 64-column
    unit streams a KV tile in about three quarters of the time of two 32-column units.  The table-driven rule
    (config_sm107.decode_d256_single_unit_q_tile: the narrowest width holding S_q x G rows) is the same statement,
    since ``S_q x G > 32`` is exactly ``ceil(S_q / (32 // G)) >= 2``; the cap at 32 (``max_q_tile=32``, the route
    before the 64-column width landed) is the negative control: two 32-column units at S_q 3 / 4."""
    from cudnn.sdpa.fwd.config_sm100 import decode_d256_q_units
    from cudnn.sdpa.fwd.config_sm107 import D256_DECODE_SINGLE_UNIT_Q_TILES, decode_d256_q_tile, decode_d256_single_unit_q_tile

    assert D256_DECODE_SINGLE_UNIT_Q_TILES == (16, 32, 64)
    for g in (2, 3, 4, 5, 6, 8, 12, 16, 24, 32):
        for s_q in range(1, 65):
            if s_q * g > 64:
                break  # past the one-unit table: the token-unit arm, pinned by the Rubin decode-tile test above
            got = decode_d256_q_tile(s_q, g, paged=True, masked=True)
            assert got == decode_d256_single_unit_q_tile(s_q, g, paged=True, masked=True), (g, s_q, got)
            assert decode_d256_q_units(s_q, g, got) == 1, (g, s_q, got)
            if s_q * g <= 16:
                assert got == 16, (g, s_q, got)
            else:
                units_of_32 = decode_d256_q_units(s_q, g, 32)
                assert got == (64 if units_of_32 >= 2 else 32), (g, s_q, got, units_of_32)
    # the measured cells by name: 24/2 (G 12) and 32/2 (G 16), S_q 1 .. 4
    assert [decode_d256_q_tile(s, 12, paged=True, masked=True) for s in (1, 2, 3, 4)] == [16, 32, 64, 64]
    assert [decode_d256_q_tile(s, 16, paged=True, masked=True) for s in (1, 2, 3, 4)] == [16, 32, 64, 64]
    assert decode_d256_q_units(2, 12, 32) == decode_d256_q_units(2, 16, 32) == 1
    assert decode_d256_q_units(3, 12, 32) == decode_d256_q_units(3, 16, 32) == decode_d256_q_units(4, 12, 32) == decode_d256_q_units(4, 16, 32) == 2
    # the negative control: capped at 32 the same steps run two 32-column units (the former route, value for value)
    for g in (12, 16):
        for s_q in (3, 4):
            assert decode_d256_q_tile(s_q, g, paged=True, masked=True, max_q_tile=32) == 32, (g, s_q)
    assert decode_d256_q_tile(2, 12, paged=True, masked=True, max_q_tile=32) == 32 and decode_d256_q_units(2, 12, 32) == 1
    # the facts-level twin the heuristics read agrees on the Rubin row and is 0 past 16 rows on the Blackwell row
    caps107 = engines.sm100_legacy_policy_spec(_RUBIN_F16).capabilities
    caps100 = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == _F16)
    assert [engines.decode_d256_q_tile_for_row(caps107, s, 12, paged=True, masked=True) for s in (1, 2, 3, 4)] == [16, 32, 64, 64]
    assert [engines.decode_d256_q_tile_for_row(caps100, s, 12, paged=True, masked=True) for s in (1, 2, 3, 4)] == [16, 0, 0, 0]


@pytest.mark.L0
@pytest.mark.parametrize("s_q", [1, 4, 128, 512])
def test_rubin_paged_thd_d256_keeps_its_packed_candidate(sm107_metadata_target, s_q):
    """The paged half THD d256 graph on cc 10.7 packs on the paged prefill pipeline (CGA2, unsplit;
    config_sm100.supports_paged_d256_pack_gqa) -- a route the Rubin d256 decode tile never touched, so the
    proposal helpers keep emitting its packed candidate exactly as they did before the tile's d256 PackGQA
    rule arrived (B = 32, 32/2 heads, page 128, 4096 keys, S_q from one token to a long prefill): one
    pack_gqa=True set at CGA2 unsplit, admissible, and no packed SPLIT (the route has none).  The explicit
    packed knobs passing mismatch() is not enough -- the candidate LIST is what a caller without knobs sees."""
    from cudnn.sdpa.fwd.heuristics import _pack_gqa_eligible

    row = engines.sm100_legacy_policy_spec(_RUBIN_F16).capabilities
    f = _decode_d256_facts(device_cc=(10, 7), device_sm_count=212, s_q=s_q, thd=True, page_size=128, causal=True, bottom_right=True)
    plans = [p.knobs for p in recommend("A", f, _RUBIN_OFFERED) if p.engine_id in _RUBIN_HALF_IDS]
    assert plans, "the Rubin half row serves the paged THD d256 graph"
    for k in plans:
        assert engines.mismatch(row, f, k) is None, (k, engines.mismatch(row, f, k))
    packed = [k for k in plans if k.pack_gqa is True]
    assert packed and all(k.cga == 2 and (k.split_kv or 1) == 1 for k in packed), plans
    assert _pack_gqa_eligible(row, f, 128) and _pack_gqa_eligible(row, f, 128, 1, 2), "the route: some plan / CGA2 unsplit"
    assert not _pack_gqa_eligible(row, f, 128, 2) and not _pack_gqa_eligible(row, f, 128, 1, 1), "no packed split, no CGA1 packing"
    assert engines.mismatch(row, f, engines.SdpaFwdKnobs(pack_gqa=True, cga=2, split_kv=1)) is None


@pytest.mark.L0
@pytest.mark.parametrize("d", [96, 128, 200, 256])
@pytest.mark.parametrize("paged", [False, True])
def test_thd_half_admits_explicit_live_worklist_policies(d, paged):
    """Policy support and candidate validity are independent of heuristic ranking."""
    facts = _facts(d_qk=d, d_v=d, s_q=2048, h_q=16, h_kv=2, thd=True, padded=True, has_paged_kv=paged, page_size=128)
    caps = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == (LOOKAHEAD if d > 128 else _F16))
    for policy in (0, SCHED_LPT, SCHED_LPT_L2):
        assert engines.mismatch(caps, facts, engines.SdpaFwdKnobs(sched_policy=policy)) is None
    plans = recommend("A", facts, _OFFERED)
    assert plans and all(engines.mismatch(caps, facts, p.knobs) is None for p in plans)


@pytest.mark.L0
@pytest.mark.parametrize("quant", ["fp8", "mxfp8"])
def test_quantized_thd_proposals_are_admissible(quant):
    name = f"sdpa_fwd_sm100_d128_{quant}_multi_q"
    facts = _facts(thd=True, padded=True, s_q=2048, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16, **{"is_" + quant: True})
    caps = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == name)
    plans = recommend("A", facts, {name: 20527 if quant == "fp8" else 20550})
    assert plans and all(engines.mismatch(caps, facts, p.knobs) is None for p in plans)


def _sm107_paged_thd_facts(**over):
    """The paged THD + sink serving contract on cc 10.7 (issue #1472's paged table): packed queries over page-16 HND pools,
    bottom-right causal, 2056-token caches, b128 64/8 with four tokens per request."""
    base = dict(
        b=128,
        h_q=64,
        h_kv=8,
        s_q=4,
        s_kv=2056,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.BFLOAT16,
        causal=True,
        bottom_right=True,
        has_sink=True,
        thd=True,
        padded=True,
        has_paged_kv=True,
        page_size=16,
        device_cc=(10, 7),
        device_sm_count=216,
    )
    base.update(over)
    return _facts(**base)


@pytest.mark.L0
@pytest.mark.parametrize(
    "over, cga",
    [
        (dict(), 1),
        (dict(s_q=1), 1),
        (dict(s_q=8), 1),
        (dict(has_sink=False), 1),
        (dict(h_kv=4), 1),
        (dict(b=24, h_kv=4, s_q=8), 2),
        (dict(dtype=cudnn.data_type.HALF), 1),
        (dict(page_size=128), 1),
    ],
    ids=["b128_64_8_q4_sink", "q1_sink", "q8_sink", "sink_free", "gqa16_b128", "gqa16_b24_one_wave", "f16_follows_bf16", "page128"],
)
def test_sm107_paged_thd_sink_sets_pack_and_order_like_their_sink_free_twins(sm107_metadata_target, over, cga):
    """The cc 10.7 paged THD plan ordering measured with and without an attention sink (issue #1472's paged table): the
    first proposal packs the group (GQA 8 and 16 alike), walks the live tiles LPT, and takes the two-slab cga1 tile where
    the wave rule prefers it (b128: 1024 / 512 units over 216 SMs) -- cga2 where one wave fits either way (b24 64/4: 96
    units); f16 follows bf16 (rubin_f16_prefill_20261127).  A sink changes none of that (the sink cells ranked like their
    sink-free twins), and every proposed set stays admissible."""
    from cudnn.sdpa.fwd.heuristics import _prefer_thd_pack_gqa, _sm107_paged_half

    facts = _sm107_paged_thd_facts(**over)
    spec = engines.sm100_legacy_policy_spec(_RUBIN_F16)
    assert _sm107_paged_half(spec.capabilities, facts) and _prefer_thd_pack_gqa(spec.capabilities, facts)
    plans = _sm107_f16_plans(facts)
    first = plans[0].knobs
    assert first.pack_gqa is True, first
    assert first.sched_policy == SCHED_LPT, first
    assert first.cga == cga, first
    assert first.split_kv in (None, 1), first
    # the unpacked set stays listed as a runner (autotune), never first
    assert any(p.knobs.pack_gqa is False for p in plans), [p.knobs for p in plans]


@pytest.mark.L0
def test_sm107_paged_thd_rules_do_not_move_the_sm100_row():
    """The cc 10.7 paged measurements do not move the SM100 line: a sink keeps the NATURAL lead and the cga2 width (its own
    measured family, #1468 / PR #1469's domain). Paged GQA16 packs first on SM100 by the SM100 row's own measurement
    (B200 full-prefill GQA16), not through the cc 10.7 half predicate."""
    from cudnn.sdpa.fwd.heuristics import _prefer_thd_pack_gqa, _sm107_paged_half

    caps = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == _F16)
    sm100 = dict(device_cc=(10, 0), device_sm_count=148)
    gqa16 = _sm107_paged_thd_facts(h_kv=4, has_sink=False, **sm100)
    assert not _sm107_paged_half(caps, gqa16) and _prefer_thd_pack_gqa(caps, gqa16)
    sink = _sm107_paged_thd_facts(**sm100)
    plans = [p for p in recommend("A", sink, _OFFERED) if p.engine_id in _HALF_IDS]
    assert plans and all(engines.mismatch(caps, sink, p.knobs) is None for p in plans)
    assert plans[0].knobs.sched_policy in (None, 0) and plans[0].knobs.cga == 2, plans[0].knobs


@pytest.mark.L0
@pytest.mark.parametrize(
    "over, packed_first",
    [
        (dict(), True),
        (dict(b=4, h_kv=4, s_q=1024, s_kv=1024), True),
        (dict(b=1, h_q=32, s_q=4096, s_kv=4096), True),
        (dict(b=1, h_kv=4, s_q=512, s_kv=512, has_sink=False), True),
        (dict(causal=False, bottom_right=False), False),
        (dict(h_q=8, h_kv=8), None),
    ],
    ids=["b2_64_8_s2048", "b4_64_4_s1024", "b1_32_8_s4096", "b1_64_4_s512_sink_free", "no_band", "mha"],
)
def test_sm107_dense_d128_gqa_packs_under_a_band_at_prefill_depth(sm107_metadata_target, over, packed_first):
    """The cc 10.7 shared dense d128 leg packs a GQA group under a diagonal band at any S_q (the SM100 rule,
    heuristics._sm100_banded_gqa_packs, measured on cc 10.7 at S 512-4096: packed 6-16 % ahead of the unpacked Rubin
    tile, with and without a sink); a mask-free graph keeps the unpacked lead, an MHA graph proposes no packed set."""
    facts = _sm107_d128_facts(**{**dict(b=2, s_q=2048, s_kv=2048), **over})
    plans = _sm107_f16_plans(facts)
    if packed_first is None:
        assert all(p.knobs.pack_gqa is not True for p in plans), [p.knobs for p in plans]
        return
    assert plans[0].knobs.pack_gqa is packed_first, [p.knobs for p in plans]
    assert {p.knobs.pack_gqa for p in plans} >= {True, False}, [p.knobs for p in plans]
    assert {p.knobs.cga for p in plans} == {1, 2}, [p.knobs for p in plans]


@pytest.mark.L0
@pytest.mark.parametrize(
    "over, first",
    [
        (dict(s_q=64), (False, 1)),
        (dict(s_q=128), (False, 1)),
        (dict(s_q=256), (True, None)),
        (dict(b=8, h_kv=4, s_q=128, s_kv=2048), (False, 1)),
        (dict(s_q=128, causal=True, bottom_right=True), (True, None)),
        (dict(b=128, s_q=8, s_kv=2056), (True, 1)),
    ],
    ids=["q64_unpacked_tile", "q128_unpacked_tile", "q256_packed_body", "gqa16_q128_unpacked_tile", "banded_q128_packs", "decode_fit_packs"],
)
def test_sm107_mask_free_d128_gqa_rides_the_unpacked_decode_tile_where_only_it_fits(sm107_metadata_target, over, first):
    """Mask-free cc 10.7 dense d128 GQA (the opt-in order; placement keeps the backend first): when one head's rows fit the
    shared decode tile while the packed unit overflows it (S_q <= 128 < S_q x G) the unpacked decode tile leads, unsplit
    (measured 32 us against the packed body's 91 / 98 at b2 64/8 q128 KV 4k); past the tile the packed body keeps the
    lead, a band packs first (_sm100_banded_gqa_packs) and a packed unit that fits the tile packs first.  The other packing
    stays listed.  ``None``: past one decode tile either width may lead (the wave rule, issue #1518)."""
    facts = _sm107_d128_facts(**{**dict(b=2, s_kv=4096, causal=False, bottom_right=False, has_sink=False), **over})
    plans = _sm107_f16_plans(facts)
    assert bool(plans[0].knobs.pack_gqa) == first[0], [p.knobs for p in plans]
    if first[1] is not None:
        assert plans[0].knobs.cga == first[1], [p.knobs for p in plans]
    if first[1] == 1:
        assert plans[0].knobs.split_kv in (None, 1), plans[0].knobs  # the decode tile's unsplit leg (its split arms measured slower)
    assert {bool(p.knobs.pack_gqa) for p in plans} == {True, False}, [p.knobs for p in plans]


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
@pytest.mark.parametrize("s_q", [2, 257])
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
def test_explicit_paged_prefill_cga1_domain_and_tile_geometry(dtype, s_q, cc):
    """An admitted unsplit plan uses both prefill slabs; split keeps its own tile."""
    from cudnn.sdpa.fwd.heuristics import _pack_gqa_tile_q

    caps = next(s for s in engines.ENGINE_SPECS if s.name == _F16).capabilities
    facts = _facts(dtype=dtype, device_cc=cc, s_q=s_q, h_q=16, h_kv=4, thd=True, padded=True, has_paged_kv=True, page_size=16)
    reason = engines.mismatch(caps, facts, engines.SdpaFwdKnobs(cga=1, split_kv=1, pack_gqa=True))
    if cc == (10, 0):
        assert reason is None, reason
        assert _pack_gqa_tile_q(caps, facts, 128, cga=1, split_kv=1) == 2 * 128
    else:
        assert reason is not None
    assert _pack_gqa_tile_q(caps, facts, 128, cga=1, split_kv=2) == 128


@pytest.mark.L0
@pytest.mark.parametrize(
    "b, h_q, h_kv, s_q, s_kv, causal",
    [
        (8, 8, 1, 576, 13568, True),  # past one 512-row Q tile
        (8, 8, 1, 640, 13568, False),
        (4, 32, 4, 768, 13568, True),
        (1, 64, 8, 2048, 2048, True),
        (8, 16, 16, 576, 8192, True),  # MHA: nothing to pack
    ],
)
def test_sm107_fp8_d128_proposes_admissible_pack_sets(sm107_metadata_target, b, h_q, h_kv, s_q, s_kv, causal):
    """Rubin per-tensor FP8 dense d128 past one Q tile: GQA graphs list a packed set (admission, not which set wins), MHA
    lists none, and every proposed set is admitted by mismatch()."""
    facts = _facts(
        b=b,
        h_q=h_q,
        h_kv=h_kv,
        s_q=s_q,
        s_kv=s_kv,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.BFLOAT16,
        is_fp8=True,
        causal=causal,
        bottom_right=causal,
        device_cc=(10, 7),
        device_sm_count=216,
    )
    name = "sdpa_fwd_sm107_d128_fp8_multi_q"
    offered = {name: _SDPA_FWD_FAMILY.offered_ids()[name]}
    plans = recommend("A", facts, offered)
    assert plans
    assert any(p.knobs.pack_gqa for p in plans) is (h_q != h_kv), [p.knobs for p in plans]
    spec = next(s for s in engines.ENGINE_SPECS if s.name == name)
    assert all(engines.mismatch(spec.capabilities, facts, p.knobs) is None for p in plans)
    import dataclasses

    from cudnn.sdpa.fwd.heuristics import _sm107_fp8_dense_d128

    assert _sm107_fp8_dense_d128(spec.capabilities, facts)
    assert not _sm107_fp8_dense_d128(spec.capabilities, dataclasses.replace(facts, has_paged_kv=True, page_size=16))
    assert not _sm107_fp8_dense_d128(spec.capabilities, dataclasses.replace(facts, padded=True))


@pytest.mark.L0
def test_sm107_paged_prefill_split_budget_spans_two_waves(sm107_metadata_target):
    """Past one Q tile the Rubin paged split budget is two waves of SMs: a mixed-length chunk whose declared capacity fills
    one wave still splits; at most one Q tile keeps the first-wave budget; far past two waves stays unsplit."""
    from types import SimpleNamespace

    from cudnn.sdpa.fwd.heuristics import paged_thd_split_choice

    caps = engines.sm100_legacy_policy_spec(_RUBIN_F16).capabilities
    base = dict(
        b=3,
        h_q=8,
        h_kv=2,
        s_q=864,
        s_kv=16384,
        dtype=cudnn.data_type.BFLOAT16,
        causal=True,
        bottom_right=True,
        thd=True,
        padded=True,
        has_paged_kv=True,
        page_size=16,
        k_t=SimpleNamespace(get_stride=lambda: (8192, 4096, 256, 1)),
        max_total_seq_len_q=3 * 864,
        device_cc=(10, 7),
        device_sm_count=216,
    )
    assert paged_thd_split_choice(caps, _facts(**base))[0] > 1
    assert paged_thd_split_choice(caps, _facts(**dict(base, b=4, h_q=32, h_kv=8, s_q=751, s_kv=21650, max_total_seq_len_q=4 * 751)))[0] == 1
    # MHA / group 2 keep the first-wave budget (the review's B3 32/32 and 32/16, Q 256, KV 16k, total 768 example)
    for h_kv in (32, 16):
        f = _facts(**dict(base, h_q=32, h_kv=h_kv, s_q=256, s_kv=16384, max_total_seq_len_q=768))
        assert paged_thd_split_choice(caps, f)[0] == 1, h_kv
    # The two-wave split stays the default; the first-wave split is listed second (review: B3 8/2, Q 256, KV 4096, total 768)
    f = _facts(**dict(base, s_q=256, s_kv=4096, max_total_seq_len_q=768))
    assert paged_thd_split_choice(caps, f)[0] == 8 and paged_thd_split_choice(caps, f, first_wave=True)[0] == 4
    plans = _sm107_f16_plans(f)
    assert [p.knobs.split_kv for p in plans[:2]] == [8, 4], [p.knobs for p in plans[:3]]
    spec = engines.sm100_legacy_policy_spec(_RUBIN_F16)
    assert all(engines.mismatch(spec.capabilities, f, p.knobs) is None for p in plans)


@pytest.mark.L0
def test_sm107_paged_short_cache_split_needs_its_second_wave(sm107_metadata_target):
    """On a short cache a Rubin paged d128 split that needs a second wave of CTAs keeps the launch unsplit unless it cuts the loop work well
    below the unsplit launch's: a 2-way split over two waves stays unsplit up to SM107_PAGED_SPLIT_WAVE_MAX_KV keys and splits past it;
    one-wave splits and two-wave splits that cut most of the loop still split."""
    from types import SimpleNamespace

    from cudnn.sdpa.fwd.heuristics import SM107_PAGED_SPLIT_WAVE_MAX_KV, paged_thd_split_choice

    spec = engines.sm100_legacy_policy_spec(_RUBIN_F16)
    caps = spec.capabilities
    # b 3, Q 512, 16 / 1: 192 packed tiles, so a 2-way split takes two waves to halve the loop.
    base = dict(
        b=3,
        h_q=16,
        h_kv=1,
        s_q=512,
        s_kv=2048,
        dtype=cudnn.data_type.BFLOAT16,
        causal=True,
        bottom_right=True,
        thd=True,
        padded=True,
        has_paged_kv=True,
        page_size=16,
        k_t=SimpleNamespace(get_stride=lambda: (2048, 2048, 128, 1)),
        max_total_seq_len_q=3 * 512,
        device_cc=(10, 7),
        device_sm_count=208,
    )
    for s_kv in (2048, SM107_PAGED_SPLIT_WAVE_MAX_KV):
        f = _facts(**dict(base, s_kv=s_kv))
        assert paged_thd_split_choice(caps, f) == (1, False), s_kv
        assert _sm107_f16_plans(f)[0].knobs.split_kv in (None, 1), s_kv
    assert paged_thd_split_choice(caps, _facts(**dict(base, s_kv=SM107_PAGED_SPLIT_WAVE_MAX_KV + 1)))[0] > 1
    # one wave (b 2, Q 96, 16 / 1: 24 packed tiles); two waves that cut the loop to under half (b 1, Q 320, 32 / 4 over 3072 keys: 80
    # packed tiles split 5 ways, 2 waves of 5 KV tiles against one of 24)
    for over in (dict(b=2, s_q=96, max_total_seq_len_q=2 * 96), dict(b=1, h_q=32, h_kv=4, s_q=320, s_kv=3072, max_total_seq_len_q=320)):
        f = _facts(**dict(base, **over))
        assert paged_thd_split_choice(caps, f)[0] > 1, over
        assert all(engines.mismatch(caps, f, p.knobs) is None for p in _sm107_f16_plans(f))


@pytest.mark.L0
def test_sm107_paged_split_ties_go_to_the_packed_grid(sm107_metadata_target):
    """A bounded one-tile Rubin paged chunk (Q bound 128) declares as many packed tiles as unpacked ones; the live tokens sit at or
    below the bound, so the equal-work tie goes to the packed grid at the same split -- on the main arm (G16 at one Q tile: a first-wave tie) and on the
    one-tile fallback (G8). The SM100 wave choice keeps its unpacked tie-break."""
    from types import SimpleNamespace

    from cudnn.sdpa.fwd.heuristics import _d128_thd_split_wave_choice, paged_thd_split_choice

    caps = engines.sm100_legacy_policy_spec(_RUBIN_F16).capabilities
    base = dict(
        s_q=128,
        dtype=cudnn.data_type.BFLOAT16,
        causal=True,
        bottom_right=True,
        thd=True,
        padded=True,
        has_paged_kv=True,
        page_size=16,
        shape_overrides=True,
        k_t=SimpleNamespace(get_stride=lambda: (8192, 4096, 256, 1)),
        device_cc=(10, 7),
        device_sm_count=216,
    )
    g16 = _facts(**dict(base, b=2, h_q=32, h_kv=2, s_kv=16384, max_total_seq_len_q=256))
    assert paged_thd_split_choice(caps, g16) == (3, True)
    assert [(p.knobs.pack_gqa, p.knobs.split_kv) for p in _sm107_f16_plans(g16)[:1]] == [(True, 3)]
    g8 = _facts(**dict(base, b=4, h_q=32, h_kv=4, s_kv=32768, max_total_seq_len_q=512))
    splits, pack = paged_thd_split_choice(caps, g8)
    assert pack and splits > 1
    assert _d128_thd_split_wave_choice(g8, extra_waves=3) == (splits, False)  # the default tie-break, unchanged for SM100


@pytest.mark.L0
def test_paged_gqa16_admits_split_and_prefers_packing(sm107_metadata_target):
    """GQA16 paged d128: Rubin's split domain admits group 16 (SM100 already did), and paged SM100 lists the packed set first."""
    from types import SimpleNamespace

    from cudnn.sdpa.fwd.heuristics import _prefer_thd_pack_gqa, paged_thd_split_choice

    kt = SimpleNamespace(get_stride=lambda: (2 * 16 * 128, 16 * 128, 128, 1))
    paged = dict(
        b=1, h_q=32, h_kv=2, d_qk=128, d_v=128, dtype=cudnn.data_type.BFLOAT16, causal=True, thd=True, padded=True, has_paged_kv=True, page_size=16, k_t=kt
    )
    rubin = engines.sm100_legacy_policy_spec(_RUBIN_F16).capabilities
    f = _facts(**paged, s_q=248, s_kv=32768, bottom_right=True, max_total_seq_len_q=248, device_cc=(10, 7), device_sm_count=216)
    assert paged_thd_split_choice(rubin, f)[0] > 1
    sm100 = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm100").capabilities
    assert _prefer_thd_pack_gqa(sm100, _facts(**paged, s_q=4096, s_kv=4096, max_total_seq_len_q=4096, device_cc=(10, 0), device_sm_count=148))


@pytest.mark.L0
def test_sm121_causal_scheduler_walks_naturally_past_one_stream_per_sm():
    """GB10 (cc 12.1, 48 SMs): a bf16 / f16 d64 / d128 causal dense prefill with more (batch, head) streams than SMs
    leads with the NATURAL walk, the LPT variants behind it as runners; up to one stream per SM, a sliding window, an FP8
    row and the cc 12.0 parts keep the L2-budget rule's LPT_L2."""
    offered = _sm120_offered("sdpa_fwd_prefill_sm120", 20504)

    def plans(**over):
        facts = _facts(**{**dict(b=8, h_q=16, h_kv=16, s_q=2048, s_kv=2048, causal=True, bottom_right=True, device_cc=(12, 1), device_sm_count=48), **over})
        out = recommend("A", facts, offered)
        assert out
        return out

    many = plans()  # 128 streams on 48 SMs
    assert many[0].knobs.sched_policy == SCHED_NATURAL, many[0].knobs
    assert {SCHED_LPT, SCHED_LPT_L2} <= {p.knobs.sched_policy for p in many}, [p.knobs for p in many]
    assert plans(d_qk=64, d_v=64, h_kv=4)[0].knobs.sched_policy == SCHED_NATURAL  # GQA counts query-head streams
    assert plans(b=3)[0].knobs.sched_policy == SCHED_LPT_L2  # 48 streams: one per SM
    assert plans(device_cc=(12, 0), device_sm_count=188)[0].knobs.sched_policy == SCHED_LPT_L2
    assert plans(device_cc=(12, 0), device_sm_count=36)[0].knobs.sched_policy == SCHED_LPT_L2


@pytest.mark.L0
def test_sm107_pt_fp8_d192_mha_causal_fp8_o_lists_the_single_cta(sm107_metadata_target):
    """The 107-line per-tensor FP8 d192x128 row lists both widths for a dense unsplit MHA causal graph with an fp8 O inside the
    K/V budget, and the auto pick takes the single CTA; a half-precision O, GQA, a mask-free graph or a larger K/V set keep cga2."""
    from cudnn.frost.tile_dsl.constants import SCHED_LPT
    from cudnn.sdpa.fwd.engines import effective_cgas
    from cudnn.sdpa.fwd.heuristics import _auto_sched_cga

    fp8_name = engines.engine_name(fp8=True, arch="sm107")
    spec = next(s for s in engines.ENGINE_SPECS if s.name == fp8_name)
    base = dict(
        is_fp8=True,
        b=2,
        h_q=64,
        h_kv=64,
        s_q=2048,
        s_kv=2048,
        d_qk=192,
        d_v=128,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.FP8_E4M3,
        device_cc=(10, 7),
        device_sm_count=212,
    )
    assert effective_cgas(spec.capabilities, _facts(**base)) == frozenset({1, 2})
    from cudnn.frost.tile_dsl.constants import SCHED_NATURAL

    assert _auto_sched_cga(spec, _facts(**base), split_kv=1, sched_policy=SCHED_NATURAL) == (SCHED_LPT, 1)
    for off in (dict(dtype_o=cudnn.data_type.BFLOAT16), dict(h_kv=8), dict(causal=False), dict(h_q=128, h_kv=128)):
        assert effective_cgas(spec.capabilities, _facts(**{**base, **off})) == frozenset({2}), off
    mx_name = engines.engine_name(mxfp8=True, arch="sm107")
    mx_spec = next(s for s in engines.ENGINE_SPECS if s.name == mx_name)
    mx = _facts(**{**base, "is_fp8": False, "is_mxfp8": True, "dtype_o": cudnn.data_type.BFLOAT16})
    assert effective_cgas(mx_spec.capabilities, mx) == frozenset({1, 2})
    assert _auto_sched_cga(mx_spec, mx, split_kv=1, sched_policy=SCHED_NATURAL) == (SCHED_LPT, 1)
    assert effective_cgas(mx_spec.capabilities, _facts(**{**base, "is_fp8": False, "is_mxfp8": True, "h_q": 128, "h_kv": 128})) == frozenset({2})


@pytest.mark.L0
def test_sm107_pt_fp8_d128_dense_legs_take_the_single_cta(sm107_metadata_target):
    """The 107-line per-tensor FP8 d128 row lists both widths on dense unsplit graphs inside the K/V budget and the auto pick takes
    the single CTA with the scheduler it was handed; THD and the larger K/V sets keep the pair."""
    from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_NATURAL
    from cudnn.sdpa.fwd.engines import effective_cgas
    from cudnn.sdpa.fwd.heuristics import _auto_sched_cga

    fp8_name = engines.engine_name(fp8=True, arch="sm107")
    spec = next(s for s in engines.ENGINE_SPECS if s.name == fp8_name)
    base = dict(
        is_fp8=True,
        b=2,
        h_q=64,
        h_kv=8,
        s_q=2048,
        s_kv=2048,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.FP8_E4M3,
        device_cc=(10, 7),
        device_sm_count=212,
    )
    for over, sched in (
        (dict(), SCHED_LPT),
        (dict(causal=False), SCHED_NATURAL),
        (dict(b=1, h_q=40, h_kv=40, s_q=7800, s_kv=7800, causal=False), SCHED_NATURAL),
    ):
        facts = _facts(**{**base, **over})
        assert effective_cgas(spec.capabilities, facts) == frozenset({1, 2}), over
        assert _auto_sched_cga(spec, facts, split_kv=1, sched_policy=sched) == (sched, 1), over
    assert effective_cgas(spec.capabilities, _facts(**{**base, "b": 8, "h_kv": 64})) == frozenset({2})
    mx_name = engines.engine_name(mxfp8=True, arch="sm107")
    mx_spec = next(s for s in engines.ENGINE_SPECS if s.name == mx_name)
    mx = _facts(**{**base, "is_fp8": False, "is_mxfp8": True, "dtype_o": cudnn.data_type.BFLOAT16})
    assert effective_cgas(mx_spec.capabilities, mx) == frozenset({1, 2})
    assert _auto_sched_cga(mx_spec, mx, split_kv=1, sched_policy=SCHED_LPT) == (SCHED_LPT, 1)


@pytest.mark.L0
@pytest.mark.parametrize("h_q", [2 * 66, 2 * 96, 2 * 128])
def test_sm120_partial_pack_candidates_use_the_packed_subgroup(h_q):
    """A partial-PackGQA SM120 half flavor packs a subgroup of a ratio larger than its 64-row tile (G 66 -> 2, 96 -> 32,
    128 -> 64): candidate generation scores the subgroup the kernel packs, so G 66 / 96 / 128 list admissible sets instead
    of dividing the tile by G (zero rows per head). Groups that fit the tile keep their full-ratio score."""
    import dataclasses

    from cudnn.sdpa.fwd.config_sm120 import WIDE_F16_FLAVORS
    from cudnn.sdpa.fwd.heuristics import _pack_gqa_group, _pack_gqa_points

    spec = _sm120_spec("sdpa_fwd_prefill_sm120")
    caps = dataclasses.replace(spec.capabilities, pack_gqa_partial_d_shapes=WIDE_F16_FLAVORS)
    shape = dict(b=2, h_kv=2, s_q=3, s_kv=65, d_qk=512, d_v=512, dtype=cudnn.data_type.HALF, causal=True, device_cc=(12, 0), device_sm_count=188)
    facts = SdpaGraphFacts(h_q=h_q, **shape)
    p = _pack_gqa_group(caps, facts, 64, True)
    assert 1 < p < h_q // 2 and (h_q // 2) % p == 0 and 64 % p == 0, p
    assert True in _pack_gqa_points(caps, facts, 64, 1, 1)
    for g in (6, 64):
        assert _pack_gqa_points(caps, SdpaGraphFacts(h_q=2 * g, **shape), 64, 1, 1) == _pack_gqa_points(
            spec.capabilities, SdpaGraphFacts(h_q=2 * g, **shape), 64, 1, 1
        )


@pytest.mark.L0
def test_sm107_paged_d64_prefix_splits_on_the_rubin_budget(sm107_metadata_target):
    """Study sm107_paged_d64_split_20261112: a Rubin paged bf16 D64 GQA prefix inside the measured bounds splits on the D128 Rubin
    budget (packed, one CTA, N128 -- the native split #2502 admits) and leads; outside them it keeps the unsplit default."""
    from types import SimpleNamespace

    from cudnn.sdpa.fwd import placement
    from cudnn.sdpa.fwd.heuristics import paged_thd_split_choice

    spec = engines.sm100_legacy_policy_spec(_RUBIN_F16)
    base = dict(
        b=1,
        h_q=64,
        h_kv=8,
        s_q=64,
        s_kv=32768,
        d_qk=64,
        d_v=64,
        dtype=cudnn.data_type.BFLOAT16,
        causal=True,
        bottom_right=True,
        thd=True,
        padded=True,
        has_paged_kv=True,
        page_size=16,
        k_t=SimpleNamespace(get_stride=lambda: (16 * 64 * 8, 16 * 64, 64, 1)),
        max_total_seq_len_q=None,
        device_cc=(10, 7),
        device_sm_count=208,
    )
    f = _facts(**base)
    splits, packed = paged_thd_split_choice(spec.capabilities, f)
    assert splits > 1 and packed
    first = _sm107_f16_plans(f)[0].knobs
    assert (first.split_kv, first.pack_gqa, first.cga, first.tile_n) == (splits, True, 1, 128)
    assert engines.mismatch(spec.capabilities, f, first) is None
    assert placement.place(spec, f) == placement.LEAD
    for over in (dict(h_q=40, h_kv=8), dict(b=17), dict(s_q=2048, s_kv=65536), dict(page_size=32), dict(has_sink=True), dict(window_left=127)):
        assert paged_thd_split_choice(spec.capabilities, _facts(**dict(base, **over)))[0] == 1, over


def _sm107_paged_prefix(d, h_q, h_kv, **over):
    """A paged bf16 prefill chunk on a 208-SM Rubin part (head-major page pool, page 16, exact total-Q)."""
    from types import SimpleNamespace

    base = dict(
        b=1,
        h_q=h_q,
        h_kv=h_kv,
        s_q=512,
        s_kv=131072,
        d_qk=d,
        d_v=d,
        dtype=cudnn.data_type.BFLOAT16,
        causal=True,
        bottom_right=True,
        thd=True,
        padded=True,
        has_paged_kv=True,
        page_size=16,
        k_t=SimpleNamespace(get_stride=lambda: (16 * d * h_kv, 16 * d, d, 1)),
        device_cc=(10, 7),
        device_sm_count=208,
    )
    base.update(over)
    base.setdefault("max_total_seq_len_q", base["b"] * base["s_q"])
    return _facts(**base)


@pytest.mark.L0
@pytest.mark.parametrize("d, h_q", [(128, 8), (256, 4)], ids=["d128", "d256"])
def test_sm107_paged_prefix_splits_over_long_caches(sm107_metadata_target, d, h_q):
    """Study paged_thd_long_kv_split_rubin_v2_20261127: on Rubin one request's paged D128 / D256 prefill chunk over a 128k cache splits
    and leads, as it does over a 32k cache; past the declared bound it keeps the unsplit plan."""
    from cudnn.sdpa.fwd import heuristics, placement

    spec = engines.sm100_legacy_policy_spec(_RUBIN_F16)
    facts = _sm107_paged_prefix(d, h_q, 1)
    splits, _ = heuristics.paged_thd_split_choice(spec.capabilities, facts)
    assert splits > 1
    assert _sm107_f16_plans(facts)[0].knobs.split_kv == splits
    assert placement.place(spec, facts) == placement.LEAD
    past = _sm107_paged_prefix(d, h_q, 1, s_kv=heuristics.SM107_PAGED_PREFIX_SPLIT_MAX_KV + 1)
    assert heuristics.paged_thd_split_choice(spec.capabilities, past)[0] == 1


@pytest.mark.L0
def test_sm107_paged_one_tile_extra_wave_split_stays_at_32k(sm107_metadata_target):
    """The one-tile extra-wave arm (a packed launch already past one wave, S_q <= 128) keeps its measured 32k caches: over 64k / 128k
    keys its 2-way split ran 1.09-1.11x the unsplit plan (llama3.1 64/8 b4, study paged_thd_long_kv_split_20261127)."""
    from cudnn.sdpa.fwd import heuristics

    spec = engines.sm100_legacy_policy_spec(_RUBIN_F16)
    choose = lambda kv: heuristics.paged_thd_split_choice(spec.capabilities, _sm107_paged_prefix(128, 64, 8, b=4, s_q=128, s_kv=kv))
    assert choose(32768)[0] > 1
    assert choose(65536) == (1, False)
    assert choose(131072) == (1, False)


def _sm100_paged_prefix(d, h_q, h_kv, **over):
    """FlashInfer's exact paged prefill declaration on a 148-SM cc 10.0 part (head-major page pool, page 16)."""
    from types import SimpleNamespace

    base = dict(
        b=1,
        h_q=h_q,
        h_kv=h_kv,
        s_q=64,
        s_kv=32768,
        d_qk=d,
        d_v=d,
        dtype=cudnn.data_type.BFLOAT16,
        causal=True,
        bottom_right=True,
        thd=True,
        padded=True,
        has_paged_kv=True,
        page_size=16,
        k_t=SimpleNamespace(get_stride=lambda: (16 * d * h_kv, 16 * d, d, 1)),
        device_cc=(10, 0),
        device_sm_count=148,
    )
    base.update(over)
    base.setdefault("max_total_seq_len_q", base["b"] * base["s_q"])
    return _facts(**base)


@pytest.mark.L0
@pytest.mark.parametrize(
    "over",
    [dict(page_size=64), dict(page_size=32), dict(s_kv=131072), dict(s_q=16), dict(b=16, s_q=32)],
    ids=["page64", "page32", "kv128k", "q16", "b16"],
)
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)], ids=["b200", "b300"])
def test_sm100_paged_d128_prefix_envelope_splits(over, cc):
    """B200 and B300 widen the paged D128 GQA split envelope (study sm103_paged_d128_envelope_20261112): pages 32 / 64, s_q from
    16, S_kv to 131072 and b to 16 split and lead."""
    from cudnn.sdpa.fwd import heuristics, placement
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm100")
    values = dict(s_q=128, page_size=16)
    values.update(over)
    facts = _sm100_paged_prefix(128, 32, 8, device_cc=cc, **values)
    assert heuristics.paged_thd_split_choice(spec.capabilities, facts)[0] > 1
    assert placement.place(spec, facts) == placement.LEAD


@pytest.mark.L0
@pytest.mark.parametrize(
    "d, b, h_q, h_kv, s_q, s_kv, splits",
    [
        (64, 3, 32, 8, 128, 32767, 3),  # FlashInfer case: unsplit PACK0 ran 2.4x the best packed split
        (64, 16, 32, 8, 32, 4095, 2),
        (256, 12, 64, 8, 128, 32768, 4),
        (64, 8, 64, 8, 128, 8192, 1),  # D64 at 128 rows over 64 KV tiles: no split
        (64, 4, 32, 8, 256, 65536, 1),  # several Q tiles: the D64 tail split reverted (equal-length check)
        (256, 4, 16, 2, 256, 8192, 1),
    ],
    ids=["d64_case102", "d64_q32", "d256_q128", "d64_q128_short_kv", "d64_q256", "d256_q256"],
)
def test_sm100_paged_packed_split_past_the_first_wave(d, b, h_q, h_kv, s_q, s_kv, splits):
    """Study sm100_paged_packed_split_waves_20261112: with no first-wave room the packed split still leads short queries."""
    from cudnn.sdpa.fwd import heuristics

    spec = engines.sm100_legacy_policy_spec(LOOKAHEAD if d == 256 else _LEGACY_F16)
    facts = _sm100_paged_prefix(d, h_q, h_kv, b=b, s_q=s_q, s_kv=s_kv, max_total_seq_len_q=None)
    assert heuristics.sm100_paged_packed_split_choice(spec.capabilities, facts) == splits
    b300 = _sm100_paged_prefix(d, h_q, h_kv, b=b, s_q=s_q, s_kv=s_kv, max_total_seq_len_q=None, device_cc=(10, 3))
    assert heuristics.sm100_paged_packed_split_choice(spec.capabilities, b300) == splits  # the B300 transfer qualified the same rule


@pytest.mark.L0
@pytest.mark.parametrize(
    "b, h_q, h_kv, s_q, s_kv",
    [(8, 64, 8, 128, 32767), (32, 8, 1, 128, 2049), (64, 16, 2, 128, 8191), (1, 32, 8, 16, 512), (16, 32, 4, 2048, 4096), (4, 64, 8, 128, 131072)],
    ids=["b8_g8_kv32k", "b32_g8_kv2k", "b64_g8_kv8k", "q16", "q2048", "b4_g8_kv128k"],
)
def test_b200_paged_d128_prefix_leads(b, h_q, h_kv, s_q, s_kv):
    """Study sm100_paged_d128_prefill_20261112: on cc 10.0 / 10.3 FlashInfer's exact paged D128 GQA prefix (S_q < S_kv) leads."""
    from cudnn.sdpa.fwd import placement

    facts = _sm100_paged_prefix(128, h_q, h_kv, b=b, s_q=s_q, s_kv=s_kv, max_total_seq_len_q=None)
    assert placement._sm100_paged_d128_prefix(facts)
    first = _f16_plans(facts)[0]
    assert placement.place(_spec_for_plan(first), facts, first.knobs) == placement.LEAD
    assert placement._sm100_paged_d128_prefix(_sm100_paged_prefix(128, h_q, h_kv, b=b, s_q=s_q, s_kv=s_kv, max_total_seq_len_q=None, device_cc=(10, 3)))


@pytest.mark.L0
@pytest.mark.parametrize(
    "b, h_q, h_kv, s_q, s_kv, total_q",
    [
        (16, 64, 8, 128, 65536, 16 * 128),
        (4, 64, 8, 128, 131072, 4 * 128),
        (8, 64, 8, 64, 32768, 8 * 48),
        (4, 32, 8, 512, 32768, 3 * 512),
        (1, 64, 4, 2048, 4096, 2048),
    ],
    ids=["b16_q128", "b4_q128_kv128k", "b8_q64_ragged", "g4_q512", "g16_q2048"],
)
def test_b200_paged_d128_prefix_leads_with_a_declared_total_q(b, h_q, h_kv, s_q, s_kv, total_q):
    """Study sm100_paged_d128_prefix_declq_20261117: a declared total-Q (exact or below b * S_q) leads the same prefixes on cc 10.0 /
    10.3; the backend's engine 8 ran 3.6-5.1x FROST's first plan at b 4-16, S_q 64-128."""
    from cudnn.sdpa.fwd import placement

    for cc, sms in (((10, 0), 148), ((10, 3), 160)):
        facts = _sm100_paged_prefix(128, h_q, h_kv, b=b, s_q=s_q, s_kv=s_kv, max_total_seq_len_q=total_q, device_cc=cc, device_sm_count=sms)
        assert placement._sm100_paged_d128_prefix(facts)
        first = _f16_plans(facts)[0]
        assert placement.place(_spec_for_plan(first), facts, first.knobs) == placement.LEAD


@pytest.mark.L0
@pytest.mark.parametrize(
    "over",
    [
        dict(s_q=64, s_kv=64),  # a square: tiny squares trail 1.3-2.0x
        dict(s_q=2049),  # past the measured S_q
        dict(device_cc=(10, 7), device_sm_count=208),
        dict(b=65),
        dict(s_kv=131073),
        dict(page_size=32),
        dict(h_q=32, h_kv=32),
    ],
    ids=["square", "q2049", "rubin", "b65", "kv_past_128k", "page32", "mha"],
)
def test_b200_paged_d128_prefix_rule_stays_inside_its_study(over):
    from cudnn.sdpa.fwd import placement

    values = dict(b=8, h_q=64, h_kv=8, s_q=128, s_kv=32767, max_total_seq_len_q=None)
    values.update(over)
    h_q, h_kv = values.pop("h_q"), values.pop("h_kv")
    assert not placement._sm100_paged_d128_prefix(_sm100_paged_prefix(128, h_q, h_kv, **values))


@pytest.mark.L0
@pytest.mark.parametrize("d, h_q, h_kv, s_q, cga", [(64, 32, 8, 64, 1), (256, 16, 8, 128, 2)], ids=["d64", "d256"])
def test_sm100_paged_d64_d256_prefix_defaults_to_the_packed_split(d, h_q, h_kv, s_q, cga):
    """A one-request prefix over a 32k cache packs to 16 tiles (D64 decode tile) / 8 pairs (D256) on 148 SMs, so the default is
    FROST's packed split over 9 partitions (B200: 941 -> 41 us D64, 371 -> 78 us D256 vs the previous default)."""
    from cudnn.sdpa.fwd import placement
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs

    facts = _sm100_paged_prefix(d, h_q, h_kv, s_q=s_q)
    first = next(p for p in recommend("A", facts, _OFFERED) if p.engine_id in _HALF_IDS)
    spec = _spec_for_plan(first)
    assert first.knobs == SdpaFwdKnobs(sched_policy=SCHED_NATURAL, tile_m=128, tile_n=128, cga=cga, pack_gqa=True, split_kv=9)
    assert engines.mismatch(spec.capabilities, facts, first.knobs) is None
    assert placement.place(spec, facts, _f16_plans(facts)[0].knobs) == placement.LEAD


@pytest.mark.L0
@pytest.mark.parametrize(
    "over",
    [
        dict(b=16, s_q=1024, s_kv=4096),  # the packed launch fills the part: no split
        dict(h_q=32, h_kv=32),  # MHA: nothing to pack
        dict(causal=False, bottom_right=False),
        dict(device_cc=(10, 7), device_sm_count=208),
        dict(s_kv=512),
        dict(dtype=cudnn.data_type.FP8_E4M3),
    ],
    ids=["full-grid", "mha", "mask-free", "rubin", "short-kv", "fp8"],
)
def test_sm100_paged_packed_split_stays_inside_its_domain(over):
    from cudnn.sdpa.fwd.heuristics import sm100_paged_packed_split_choice

    heads = dict(h_q=32, h_kv=8)
    heads.update({k: over.pop(k) for k in ("h_q", "h_kv") if k in over})
    for d in (64, 256):
        spec = engines.sm100_legacy_policy_spec(LOOKAHEAD if d == 256 else _LEGACY_F16)
        assert sm100_paged_packed_split_choice(spec.capabilities, _sm100_paged_prefix(d, heads["h_q"], heads["h_kv"], **over)) == 1, (d, over)


@pytest.mark.L0
@pytest.mark.parametrize(
    "d, h_q, h_kv, over, choice",
    [
        (64, 32, 32, dict(b=8, s_q=32, s_kv=32768), (3, False)),
        (128, 64, 64, dict(b=8, s_q=64, s_kv=4095), (2, False)),
        (128, 32, 16, dict(b=16, s_q=64, s_kv=4095), (2, True)),
        (256, 16, 8, dict(b=4, s_q=256, s_kv=65536), (4, True)),  # D256, several Q tiles
        (256, 16, 16, dict(b=4, s_q=32, s_kv=16384), (1, False)),  # D256 one Q tile: reverted (equal-length check)
        (128, 64, 8, dict(b=4, s_q=128, s_kv=65536), (1, False)),  # D128 several Q tiles: reverted (ran 1.25-1.33x equal-length)
        (64, 32, 4, dict(b=2, s_q=512, s_kv=16383), (1, False)),
    ],
    ids=["mha_d64", "mha_d128", "g2_d128_b16", "g2_d256_q256", "mha_d256_one_tile", "g8_d128_q128", "d64_q512"],
)
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)], ids=["b200", "b300"])
def test_sm100_paged_tail_split(d, h_q, h_kv, over, choice, cc):
    """Study sm100_paged_split_v2_20261112: a prefix the measured choosers leave unsplit still splits when its KV loop is long
    next to the wave load (MHA, group 2, several waves of units); the split leads and is the first FROST plan."""
    from cudnn.sdpa.fwd import heuristics, placement

    spec = engines.sm100_legacy_policy_spec(LOOKAHEAD if d == 256 else _LEGACY_F16)
    facts = _sm100_paged_prefix(d, h_q, h_kv, max_total_seq_len_q=None, device_cc=cc, **over)
    assert heuristics.paged_thd_split_choice(spec.capabilities, facts) == choice
    if choice[0] > 1:
        first = next(p for p in recommend("A", facts, _OFFERED) if p.engine_id in _HALF_IDS)
        assert placement.place(_spec_for_plan(first), facts, first.knobs) == placement.LEAD
        assert (first.knobs.split_kv, bool(first.knobs.pack_gqa)) == choice


@pytest.mark.L0
def test_sm100_paged_d256_mha_prefix_leads_unsplit():
    """Study sm100_paged_split_v2_20261112: the D256 pair tile ran 0.45-0.51 of the backend on every MHA prefix, split or not."""
    from cudnn.sdpa.fwd import heuristics, placement

    spec = next(s for s in engines.ENGINE_SPECS if s.name == LOOKAHEAD)
    facts = _sm100_paged_prefix(256, 16, 16, b=2, s_q=1024, s_kv=4096, max_total_seq_len_q=None)
    assert heuristics.paged_thd_split_choice(spec.capabilities, facts) == (1, False)
    assert placement.place(spec, facts, _f16_plans(facts)[0].knobs) == placement.LEAD


@pytest.mark.L0
@pytest.mark.parametrize(
    "over",
    [
        dict(device_cc=(10, 7), device_sm_count=208),
        dict(max_total_seq_len_q=8 * 64),  # a total-Q declaration was not measured
        dict(b=17),
        dict(s_kv=131073),
        dict(s_q=8),
        dict(dtype=cudnn.data_type.FP8_E4M3),
        dict(window_left=128),
    ],
    ids=["rubin", "total_q", "b17", "kv_past_128k", "q8", "fp8", "window"],
)
def test_sm100_paged_tail_split_stays_inside_its_study(over):
    from cudnn.sdpa.fwd import heuristics, placement

    spec = next(s for s in engines.ENGINE_SPECS if s.name == _F16)
    values = dict(b=8, s_q=64, s_kv=4095, max_total_seq_len_q=None)
    values.update(over)
    assert heuristics.sm100_paged_tail_split_choice(spec.capabilities, _sm100_paged_prefix(128, 64, 64, **values)) == (1, False), over
    assert not heuristics.sm100_paged_tail_split_domain(spec.capabilities, _sm100_paged_prefix(256, 16, 16, **values)), over


@pytest.mark.L0
@pytest.mark.parametrize("cc, sms", [((10, 0), 148), ((10, 3), 160)], ids=["b200", "b300"])
@pytest.mark.parametrize("d, h_q", [(64, 8), (256, 4)], ids=["d64", "d256"])
def test_sm100_paged_packed_split_reaches_long_caches(d, h_q, cc, sms):
    """Study paged_thd_long_kv_split_20261127: on cc 10.0 / 10.3 one request's prefill chunk over a 128k paged cache splits like a
    32k one and leads; past the declared bound it keeps the unsplit plan."""
    from cudnn.sdpa.fwd import heuristics, placement

    spec = engines.sm100_legacy_policy_spec(LOOKAHEAD if d == 256 else _LEGACY_F16)
    facts = _sm100_paged_prefix(d, h_q, 1, s_q=512, s_kv=131072, device_cc=cc, device_sm_count=sms)
    assert heuristics.paged_thd_split_choice(spec.capabilities, facts)[0] > 1
    first = next(p for p in recommend("A", facts, _OFFERED) if p.engine_id in _HALF_IDS)
    assert first.knobs.split_kv > 1 and first.knobs.pack_gqa
    assert placement.place(_spec_for_plan(first), facts, first.knobs) == placement.LEAD
    past = _sm100_paged_prefix(d, h_q, 1, s_q=512, s_kv=heuristics.SM100_PAGED_PACKED_SPLIT_KV[1] + 1, device_cc=cc, device_sm_count=sms)
    assert heuristics.paged_thd_split_choice(spec.capabilities, past) == (1, False)
