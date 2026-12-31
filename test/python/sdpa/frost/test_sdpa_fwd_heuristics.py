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
from types import SimpleNamespace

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


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize("cc", [(9, 0), (10, 0), (10, 3), (10, 7), (12, 0), (12, 1)], ids=lambda cc: f"cc{cc[0]}.{cc[1]}")
def test_sm80_bodies_row_lists_last_on_later_parts(monkeypatch, cc):
    """The SM80 forward bodies compiled for a later part list once, after every row written for that part, and alone
    where no such row serves the graph; the SM80 parts and Thor never list the row."""
    from cudnn.frost import buffers

    monkeypatch.setattr(engines, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: None)
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    offered = next(f for f in manifest.MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
    row = offered["sdpa_fwd_prefill_sm80_later_parts"]
    for over in (dict(), dict(d_qk=64, d_v=64, s_kv=512), dict(d_qk=256, d_v=256), dict(causal=False, s_q=512, s_kv=512)):
        for kind in ("A", "FALLBACK"):
            ids = [p.engine_id for p in recommend(kind, _facts(device_cc=cc, **over), offered)]
            assert len(ids) > 1 and ids[-1] == row and ids.count(row) == 1, (over, kind, ids)
    if cc[0] != 9:  # the rows written for cc 10.x and 12.x decline a zero attn_scale
        assert [p.engine_id for p in recommend("A", _facts(device_cc=cc, scale=0.0), offered)] == [row]
    for other in ((8, 0), (8, 9), (11, 0)):
        assert row not in [p.engine_id for p in recommend("A", _facts(device_cc=other), offered)]


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize("cc", [(8, 0), (8, 9), (9, 0), (10, 0), (10, 7), (12, 0)], ids=lambda cc: f"cc{cc[0]}.{cc[1]}")
def test_thd_record_without_port_tensors_gets_no_sm80_kernel_row(monkeypatch, cc):
    """A THD facts record built without port tensors has no layout for the SM80 THD rows to check: they decline it
    with a reason that names the tensor, and ``recommend`` returns without them."""
    from cudnn.frost import buffers

    monkeypatch.setattr(engines, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: None)
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    offered = next(f for f in manifest.MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
    facts = _facts(device_cc=cc, thd=True, h_kv=2, s_q=512, s_kv=512, d_qk=320, d_v=320, dtype=cudnn.data_type.BFLOAT16, bottom_right=True)
    sm80_thd_rows = {s.name: s for s in engines.ENGINE_SPECS if s.capabilities.sm_lo == s.capabilities.sm_hi == 80 and s.capabilities.phase == "prefill"}
    assert "sdpa_fwd_prefill_sm80_later_parts" in sm80_thd_rows
    reasons = {name: engines.mismatch(spec.capabilities, facts, None) for name, spec in sm80_thd_rows.items()}
    assert all(reasons.values()), reasons
    assert any("Q tensor" in reason for reason in reasons.values()), reasons
    ids = {p.engine_id for p in recommend("A", facts, offered)}
    assert not ids & {offered[name] for name in sm80_thd_rows if name in offered}


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
@pytest.mark.L0
def test_split_model_sees_the_launched_pack_group(monkeypatch):
    """The split-KV wave-cost model is fed the PACKED launch. The GLM decode shape
    (96/8, G = 12, S_q 1) rides the d128 DECODE tile (TILE_CGA_M=1, one CTA per
    tile), which packs the whole group: ``h_q // G`` = 8 packed heads of S_q x 12
    rows, the last 128 % 12 rows of a tile dead. Fed the divisor the prefill tile
    packs (4: 24 packed heads), the model would see a 3x larger grid and
    under-split the launch. Both launches the model compares -- the split leg and
    the unsplit runner-up -- carry the packed group; unpacked candidates carry all
    96 heads."""
    import cudnn.sdpa.fwd.heuristics as heur

    seen = []
    real = heur.choose_split_kv

    def recording(**kw):
        seen.append(kw)
        return real(**kw)

    monkeypatch.setattr(heur, "choose_split_kv", recording)
    for b in (1, 2, 4):
        seen.clear()
        facts = _facts(b=b, h_q=96, h_kv=8, s_q=1, s_kv=4096, causal=False, dtype=cudnn.data_type.BFLOAT16)
        f16 = [p for p in recommend("A", facts, _OFFERED) if p.engine_id in _HALF_IDS]
        assert seen, "the split leg never consulted the wave-cost model"
        assert {kw["heads_q"] for kw in seen} == {8, 96}
        for kw in seen:
            assert kw["q_tiles"] == 1
            assert kw["unsplit_launch"] is not None and kw["unsplit_launch"].heads_q == kw["heads_q"], kw["unsplit_launch"]
            # The combine still reduces the graph's own (S_q, H, B) rows.
            assert kw["combine_rows"] == 1 * 96 * b
        assert f16[0].knobs.pack_gqa is True and f16[0].knobs.cga == 1, (b, f16[0].knobs)
        # Exactly the split the model gives the 8-packed-head geometry on the decode tile, under whatever per-domain
        # constants the planner hands it.
        packed = [kw for kw in seen if kw["heads_q"] == 8]
        for kw in packed:
            assert (kw["batch"], kw["kv_tiles"], kw["sm_count"], kw["ctas_per_tile"]) == (b, 32, 148, 1), kw
        assert {real(**kw) for kw in packed} == {f16[0].knobs.split_kv}


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
@pytest.mark.L0
def test_recommend_every_set_is_admissible():
    facts = _facts()
    plans = recommend("A", facts, _OFFERED)
    assert plans, "an ordinary D128 graph gets at least one plan"
    for p in plans:
        spec = next(s for s in engines.ENGINE_SPECS if _OFFERED.get(s.name) == p.engine_id)
        assert engines.mismatch(spec.capabilities, facts, p.knobs) is None


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize(
    ("mxfp8", "d_qk", "d_v", "expected_cga"),
    # Per-tensor FP8 d128 runs its unsplit leg at cga1 (one 256-row CTA, the
    # geometry cuDNN's fp8 kernel uses; B200: llama causal S=2K 1.18x -> 1.14x,
    # AR-DiT no-split 1.07x -> 1.05x); MXFP8 d128 keeps the cga2 pair on this
    # sub-wave unsplit graph (the cga1 legs are covered by
    # test_sm100_mxfp8_d128_causal_cga_and_scheduler_per_class).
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
        # on some unsplit legs, the split leg keeps the pair), so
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


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)], ids=["cc100", "cc103"])
@pytest.mark.parametrize(
    ("b", "h_q", "h_kv", "s", "expected"),
    [
        (4, 32, 32, 4096, (1, SCHED_LPT_L2)),  # MHA whose cga1 grid fills a wave
        (1, 48, 8, 8192, (1, SCHED_LPT_L2)),  # a GQA ratio that does not divide the tile, full wave
        (1, 8, 8, 2048, (2, SCHED_LPT)),  # sub-wave MHA keeps the pair
        (2, 64, 8, 2048, (2, SCHED_LPT)),  # packed GQA, short walk: dense causal keeps the pair
    ],
    ids=["mha-wave", "gqa6-wave", "mha-subwave", "packed"],
)
def test_sm100_mxfp8_d128_causal_cga_and_scheduler_per_class(cc, b, h_q, h_kv, s, expected):
    """One cell per class of the SM100 MXFP8 d128 dense causal forward: the primary set's (cga, scheduler)."""
    from frost_test_utils import mxfp8_engine_name

    facts = _facts(
        b=b,
        h_q=h_q,
        h_kv=h_kv,
        s_q=s,
        s_kv=s,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.BFLOAT16,
        is_mxfp8=True,
        device_cc=cc,
    )
    plans = recommend("A", facts, {mxfp8_engine_name("sm100", 128, 128): 20510})
    assert plans and (plans[0].knobs.split_kv or 1) == 1
    assert (plans[0].knobs.cga, plans[0].knobs.sched_policy) == expected, plans[0].knobs


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


_DENSE = dict(has_paged_kv=False, padded=False, page_size=0)


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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
    o, st = g.sdpa(name="sdpa", q=q, k=k, v=v, attn_scale=1.0 / math.sqrt(D), generate_stats=True, use_causal_mask=causal)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
@pytest.mark.L0
def test_sm107_d128_sink_free_decode_sets_are_admissible(sm107_metadata_target):
    """Sink-free small-batch long-KV decode on cc 10.7 (b=1, 64/8, S_q 1, 32k keys, no mask): the proposals ride the
    decode tile, a packed set is among them, and every set -- the split ones included (the shared dense combine on
    cc 10.7) -- passes mismatch().  The split COUNT is the wave model's choice and is not asserted."""
    facts = _sm107_d128_facts(b=1, s_q=1, s_kv=32768, causal=False, bottom_right=False, has_sink=False)
    plans = _sm107_f16_plans(facts)
    assert all(p.knobs.cga == 1 for p in plans), [p.knobs for p in plans]
    assert any(p.knobs.pack_gqa for p in plans), [p.knobs for p in plans]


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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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
    assert reason is None, reason
    assert _pack_gqa_tile_q(caps, facts, 128, cga=1, split_kv=1) == 2 * 128
    assert _pack_gqa_tile_q(caps, facts, 128, cga=1, split_kv=2) == 128


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize("cc", [(10, 0), (10, 7)])
def test_paged_pool_the_binder_cannot_bind_is_declined_at_admission(cc):
    """A page pool is admitted only when the prepared launch's binder accepts its strides (config_sm100.paged_pool_layout):
    every row that serves a head-major pool serves the token-major one, and declines by name a pool whose page axis is
    not outermost (TE's SBHD cache) instead of failing at execute."""
    from types import SimpleNamespace

    pages, h_kv, page, d = 8, 2, 16, 128
    strides = {
        "hnd": (h_kv * page * d, page * d, d, 1),
        "nhd": (page * h_kv * d, d, h_kv * d, 1),
        "sbhd": (h_kv * d, d, pages * h_kv * d, 1),  # storage (page_size, n_pages, H, D)
    }

    def reasons(pool):
        desc = SimpleNamespace(get_dim=lambda: (pages, h_kv, page, d), get_stride=lambda: strides[pool], get_data_type=lambda: cudnn.data_type.BFLOAT16)
        sms = 148 if cc == (10, 0) else 208
        facts = _sm100_paged_prefix(d, 8, h_kv, k_t=desc, v_t=desc, paged_pool_counts=(pages, pages), device_cc=cc, device_sm_count=sms)
        rows = [s for s in engines.ENGINE_SPECS if s.capabilities.sm_lo <= cc[0] * 10 + cc[1] <= s.capabilities.sm_hi]
        return {s.name: engines.mismatch(s.capabilities, facts) for s in rows}

    served = sorted(name for name, why in reasons("hnd").items() if why is None)
    assert served
    nhd, sbhd = reasons("nhd"), reasons("sbhd")
    assert not [name for name in served if nhd[name] is not None and "page-pool" in nhd[name]]
    assert all(sbhd[name] is not None and "page-pool strides" in sbhd[name] for name in served), {name: sbhd[name] for name in served}


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize(
    "over",
    [
        dict(s_q=64, s_kv=64),  # a square: tiny squares trail 1.3-2.0x
        dict(s_q=4097),  # past the measured S_q
        dict(device_cc=(10, 7), device_sm_count=208),
        dict(b=65),
        dict(s_kv=131073),
        dict(page_size=8),
        dict(h_q=32, h_kv=32),
        # S_q 1-15 was studied on THD Q over S_kv >= 2048 only: dense Q (Q = 1 decode) and shorter caches keep their placement.
        dict(s_q=1, s_kv=16, thd=False, padded=False, max_total_seq_len_q=None),
        dict(s_q=1, s_kv=257, thd=False, padded=False, max_total_seq_len_q=None),
        dict(s_q=1, s_kv=8192, thd=False, padded=False, max_total_seq_len_q=None),
        dict(s_q=8, s_kv=8192, thd=False, padded=False, max_total_seq_len_q=None),
        dict(s_q=8, s_kv=2047),
    ],
    ids=["square", "q4097", "rubin", "b65", "kv_past_128k", "page8", "mha", "dense_q1_kv16", "dense_q1_kv257", "dense_q1_kv8192", "dense_q8", "thd_q8_kv2047"],
)
def test_b200_paged_d128_prefix_rule_stays_inside_its_study(over):
    from cudnn.sdpa.fwd import placement

    values = dict(b=8, h_q=64, h_kv=8, s_q=128, s_kv=32767, max_total_seq_len_q=None)
    values.update(over)
    h_q, h_kv = values.pop("h_q"), values.pop("h_kv")
    assert not placement._sm100_paged_d128_prefix(_sm100_paged_prefix(128, h_q, h_kv, **values))


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize("s_q,s_kv", [(1, 2048), (8, 2048), (15, 131072)])
def test_b200_paged_d128_prefix_rule_admits_short_thd_queries(s_q, s_kv):
    from cudnn.sdpa.fwd import placement

    assert placement._sm100_paged_d128_prefix(_sm100_paged_prefix(128, 32, 8, b=4, s_q=s_q, s_kv=s_kv, max_total_seq_len_q=None))


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize("page_size", [32, 128])
@pytest.mark.parametrize("cc,sms", [((10, 0), 148), ((10, 3), 152)])
def test_b200_paged_d128_prefix_rule_admits_pages_32_and_128(page_size, cc, sms):
    from cudnn.sdpa.fwd import placement

    facts = _sm100_paged_prefix(128, 32, 8, b=8, s_q=128, s_kv=32768, page_size=page_size, device_cc=cc, device_sm_count=sms)
    assert placement._sm100_paged_d128_prefix(facts)


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize(
    "h_kv,s_q,b,split",
    [
        (8, 8, 17, True),  # one packed tile per unit past b 16: the pair tile would leave rows idle
        (4, 16, 128, True),
        (8, 32, 17, True),  # rows = 128 exactly
        (8, 33, 17, False),  # past one packed tile: the b 16 envelope still holds
        (32, 8, 17, True),  # MHA splits unpacked past one wave on a 4K+ cache
        (4, 16, 256, False),  # split partials past a 128 MiB caller workspace
        (4, 1, 513, False),
    ],
    ids=["g4_b17", "g8_b128", "rows128", "rows132", "mha", "partials_past_128mib", "b513"],
)
def test_sm100_paged_d128_wide_batch_split_needs_one_packed_tile(h_kv, s_q, b, split):
    from cudnn.sdpa.fwd.heuristics import paged_thd_split_choice

    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_single_q")
    got = paged_thd_split_choice(spec.capabilities, _sm100_paged_prefix(128, 32, h_kv, b=b, s_q=s_q, s_kv=8192))
    assert (got[0] > 1) == split, got


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize(
    "h,b,s_q,s_kv,split",
    [
        (1, 64, 2, 8192, True),  # within one wave of units, past the b 16 bound
        (3, 512, 8, 16384, True),
        (32, 8, 8, 4096, True),  # past one wave from a 4K cache
        (32, 8, 8, 2048, False),  # past one wave on a shorter cache
        (1, 64, 129, 8192, False),  # past one Q tile
        (1, 513, 2, 8192, False),
        (64, 16, 128, 4096, False),  # 129 MiB of partials, past a 128 MiB caller workspace
        (64, 16, 112, 4096, True),
    ],
    ids=["one_wave_b64", "b512", "past_wave_4k", "past_wave_2k", "two_tiles", "b513", "b16_over_budget", "b16_within_budget"],
)
def test_sm100_paged_d128_one_tile_mha_splits(h, b, s_q, s_kv, split):
    from cudnn.sdpa.fwd.heuristics import paged_thd_split_choice

    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_single_q")
    got = paged_thd_split_choice(spec.capabilities, _sm100_paged_prefix(128, h, h, b=b, s_q=s_q, s_kv=s_kv, max_total_seq_len_q=None))
    assert (got[0] > 1) == split, got


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize(
    "h_q,h_kv,cc,split_kv,leads",
    [
        (8, 8, (10, 0), 4, True),
        (2, 1, (10, 3), 8, True),
        (8, 8, (10, 0), 1, False),  # unsplit candidate
        (80, 8, (10, 0), 4, False),  # group 10 trails the backend here
        (8, 8, (10, 7), 4, False),
    ],
    ids=["mha", "g2_cc103", "unsplit", "g10", "cc107"],
)
def test_sm100_paged_d128_q1_mha_group2_split_candidate_leads(h_q, h_kv, cc, split_kv, leads):
    from types import SimpleNamespace

    from cudnn.sdpa.fwd import placement

    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_single_q")
    facts = _sm100_paged_prefix(128, h_q, h_kv, b=4, s_q=1, s_kv=32768, device_cc=cc, max_total_seq_len_q=None)
    got = placement._place_sm100_f16(spec.capabilities, facts, SimpleNamespace(split_kv=split_kv)) == placement.LEAD
    assert got == leads


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize(
    "h_q,h_kv,s_q,s_kv,over,split",
    [
        (128, 8, 4, 4096, {}, True),
        (240, 15, 3, 131072, {}, True),
        (3, 1, 3, 65536, {}, True),
        (2, 2, 8, 8192, {}, True),
        (128, 8, 4, 131168, {}, True),
        (128, 8, 4, 131168, dict(device_cc=(10, 3), device_sm_count=160), True),
        (128, 8, 16, 4096, {}, False),  # past one packed tile: 4-64 heads
        (32, 8, 33, 131168, {}, False),  # past one packed tile: the 128K cache bound
        (128, 8, 4, 262145, {}, False),
        (512, 32, 4, 4096, {}, False),
    ],
    ids=["h128", "h240_kv128k", "h3", "mha_h2", "kv_past_128k", "kv_past_128k_cc103", "h128_two_tiles", "kv_past_128k_two_tiles", "kv_past_256k", "h512"],
)
def test_sm100_paged_d128_one_packed_tile_splits_at_any_head_count(h_q, h_kv, s_q, s_kv, over, split):
    from cudnn.sdpa.fwd.heuristics import paged_thd_split_choice

    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_single_q")
    got = paged_thd_split_choice(spec.capabilities, _sm100_paged_prefix(128, h_q, h_kv, b=2, s_q=s_q, s_kv=s_kv, **over))
    assert (got[0] > 1) == split, got


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize(
    "h_q,h_kv,b,s_q,s_kv,split_leads",
    [
        (128, 8, 4, 4, 131168, True),
        (128, 8, 4, 8, 262144, True),
        (128, 8, 4, 4, 262145, False),
        (128, 8, 4, 16, 131168, False),  # past one packed tile
        (128, 32, 16, 32, 131200, True),
        (128, 32, 32, 32, 131200, False),  # split partials past the caller workspace: the split declines
        (512, 32, 2, 4, 131200, False),  # past the split's heads
    ],
    ids=["kv131168", "kv256k", "kv_past_256k", "two_tiles", "partials_fit", "partials_past_budget", "h512"],
)
def test_b200_paged_d128_one_tile_past_128k_leads_only_its_split_candidate(h_q, h_kv, b, s_q, s_kv, split_leads):
    from types import SimpleNamespace

    from cudnn.sdpa.fwd import placement

    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_single_q")
    facts = _sm100_paged_prefix(128, h_q, h_kv, b=b, s_q=s_q, s_kv=s_kv, max_total_seq_len_q=None)
    assert not placement._sm100_paged_d128_prefix(facts)
    for knobs, leads in ((None, split_leads), (SimpleNamespace(split_kv=2), split_leads), (SimpleNamespace(split_kv=1), False)):
        assert (placement._place_sm100_f16(spec.capabilities, facts, knobs) == placement.LEAD) == leads, knobs


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize("b,s_q,s_kv", [(4, 128, 131072), (4, 128, 65536), (16, 16, 8192), (8, 64, 32768)])
def test_rubin_paged_d64_one_tile_gqa_chunk_that_fills_a_wave_splits(b, s_q, s_kv):
    from cudnn.sdpa.fwd.heuristics import paged_thd_split_choice

    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm107_shared_single_q")
    facts = _sm100_paged_prefix(64, 32, 8, b=b, s_q=s_q, s_kv=s_kv, device_cc=(10, 7), device_sm_count=212)
    assert paged_thd_split_choice(spec.capabilities, facts)[0] > 1
    assert paged_thd_split_choice(spec.capabilities, facts, first_wave=True)[0] == 1, "the first-wave score keeps one wave"


@pytest.mark.host_only(100)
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


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize(
    "over",
    [
        dict(device_cc=(10, 7), device_sm_count=208),
        dict(max_total_seq_len_q=8 * 64),  # a total-Q declaration was not measured
        dict(b=17),
        dict(s_kv=131073),
        dict(s_q=1025),
        dict(dtype=cudnn.data_type.FP8_E4M3),
        dict(window_left=128),
    ],
    ids=["rubin", "total_q", "b17", "kv_past_128k", "q_past_1024", "fp8", "window"],
)
def test_sm100_paged_tail_split_stays_inside_its_study(over):
    from cudnn.sdpa.fwd import heuristics, placement

    spec = next(s for s in engines.ENGINE_SPECS if s.name == _F16)
    values = dict(b=8, s_q=64, s_kv=4095, max_total_seq_len_q=None)
    values.update(over)
    assert heuristics.sm100_paged_tail_split_choice(spec.capabilities, _sm100_paged_prefix(128, 64, 64, **values)) == (1, False), over
    assert not heuristics.sm100_paged_tail_split_domain(spec.capabilities, _sm100_paged_prefix(256, 16, 16, **values)), over
