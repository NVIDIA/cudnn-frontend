# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed native and shared-decode records for SM107 small-head per-tensor FP8."""

from dataclasses import replace
import pytest
import cudnn
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts
from cudnn.sdpa.fwd import engines, heuristics
from cudnn.sdpa.fwd.kernels.sm107.d128_fp8_multi_q import contract as native
from cudnn.sdpa.fwd.kernels.sm107.d128_fp8_swap_ab import contract as swap
from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_swap_ab import contract as shared_swap

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]
SPECS = {s.name: s for s in engines.ENGINE_SPECS}
OFFERED = {native.LEGACY_ROW: 20514, native.NAME: 20563, swap.NAME: 20564}


def facts(**changes):
    values = dict(
        b=2,
        h_q=4,
        h_kv=2,
        s_q=128,
        s_kv=1024,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.BFLOAT16,
        is_fp8=True,
        uniform_dtype=True,
        device_cc=(10, 7),
        device_sm_count=208,
    )
    values.update(changes)
    return SdpaGraphFacts(**values)


@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("cga", [1, 2])
@pytest.mark.parametrize("dtype", [cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2])
def test_native_exact_identity_and_cluster(width, cga, dtype):
    f = facts(d_qk=width, d_v=width, dtype=dtype)
    assert "owned by" in engines.mismatch(SPECS[native.LEGACY_ROW].capabilities, f)
    geometry = native.Geometry(d_flavor=width, cga=cga)
    knobs = geometry.canonical_knobs(engines.SdpaFwdKnobs())
    assert engines.mismatch(SPECS[native.NAME].capabilities, f, knobs) is None
    assert (geometry.cluster_m, geometry.cta_group, knobs.tile_m) == (cga, cga, 128)
    assert engines.SdpaFwdKnobs.from_public(knobs.to_public()) == knobs


@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("mode", ["A", "FALLBACK"])
def test_native_candidates_keep_legacy_order_and_resolve_d64_default(width, mode):
    # S_q = 16 leaves the swap-AB decode domain, so every set resolves to the native body.
    f = facts(d_qk=width, d_v=width, h_q=2, h_kv=2, s_q=16)
    policy = engines.sm100_legacy_policy_spec(native.LEGACY_ROW)
    old = heuristics._knob_sets(policy, f) if mode == "A" else [heuristics._fallback_knobs(policy, f)]
    expected = []
    for k in old:
        if engines.mismatch(policy.capabilities, f, k) is None:
            cga = k.cga if k.cga is not None else 1 if width == 64 else 2
            expected.append(native.Geometry(d_flavor=width, cga=cga).canonical_knobs(k))
    plans = heuristics.recommend(mode, f, OFFERED)
    assert plans and {p.engine_id for p in plans} == {20563}
    assert [p.knobs for p in plans] == list(dict.fromkeys(expected))
    if width == 64:
        assert plans[0].knobs.cga == 1


@pytest.mark.parametrize("changes", [{"device_cc": (10, 0)}, {"d_qk": 96, "d_v": 88}, {"is_mxfp8": True}, {"has_paged_kv": True, "page_size": 16}])
def test_native_owner_declines_other_domains(changes):
    assert engines.mismatch(SPECS[native.NAME].capabilities, facts(**changes)) is not None


def test_thd_is_d128_two_cta_only():
    caps = SPECS[native.NAME].capabilities
    f = facts(thd=True, padded=True)
    assert engines.mismatch(caps, f, engines.SdpaFwdKnobs(cga=2)) is None
    assert engines.mismatch(caps, f, engines.SdpaFwdKnobs(cga=1)) is not None
    assert engines.mismatch(caps, replace(f, d_qk=64, d_v=64), engines.SdpaFwdKnobs(cga=2)) is not None


@pytest.mark.parametrize("pack,group,sq", [(False, 3, 8), (True, 2, 4), (True, 4, 2), (True, 8, 1)])
def test_swap_record_reuses_f20_with_its_own_rubin_domain(pack, group, sq):
    f = facts(h_q=2 * group, s_q=sq)
    g = swap.Geometry()
    assert g.kernel_file == shared_swap.KERNEL_FILE
    knobs = g.canonical_knobs(engines.SdpaFwdKnobs(pack_gqa=pack, split_kv=4))
    assert (g.query_tile, g.cluster_m, g.cta_group) == (16, 1, 1)
    assert engines.mismatch(SPECS[swap.NAME].capabilities, f, knobs) is None
    assert engines.effective_cgas(SPECS[swap.NAME].capabilities, f) == frozenset({1})
    assert engines.SdpaFwdKnobs.from_public(knobs.to_public()) == knobs
    assert engines.mismatch(SPECS[native.NAME].capabilities, f, knobs) is not None


@pytest.mark.parametrize(
    "changes",
    [
        {"device_cc": (10, 0)},
        {"s_q": 9},
        {"thd": True, "padded": True},
        {"softmax_precision": cudnn.data_type.HALF},
        {"o_block_scale": 32},
    ],
)
def test_swap_rejects_non_decode_domains(changes):
    assert engines.mismatch(SPECS[swap.NAME].capabilities, facts(s_q=1, **changes) if "s_q" not in changes else facts(**changes)) is not None


@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("pack", [True, False])
def test_paged_decode_takes_swap_with_its_group_packed(pack, width):
    """Paged D64 / D128 decode runs swap-AB with the GQA group packed. Unpacked, each query head's unit would re-read its KV
    head's pages, so the record declines and the selector keeps multi-Q; MHA has no group to pack."""
    f = facts(h_q=16, h_kv=2, s_q=1, d_qk=width, d_v=width, has_paged_kv=True, page_size=16, padded=True)
    knobs = engines.SdpaFwdKnobs(pack_gqa=pack, split_kv=1)
    reason = engines.mismatch(SPECS[swap.NAME].capabilities, f, knobs)
    geometry = heuristics.select_sm107_small_fp8_geometry(f, knobs)
    if pack:
        assert reason is None and geometry == swap.Geometry(d_flavor=width)
        # the policy's CGA 2 describes the multi-Q fallback on an auto pick
        assert heuristics.select_sm107_small_fp8_geometry(f, replace(knobs, cga=2)) == swap.Geometry(d_flavor=width)
    else:
        assert "packed" in reason and isinstance(geometry, native.Geometry)
    assert engines.mismatch(SPECS[swap.NAME].capabilities, replace(f, h_q=2), replace(knobs, pack_gqa=False)) is None


def _paged_decode(b, s_kv, window=None):
    return facts(
        b=b,
        h_q=8,
        h_kv=1,
        s_q=1,
        s_kv=s_kv,
        has_paged_kv=True,
        page_size=16,
        padded=True,
        window_left=window,
        causal=window is not None,
        bottom_right=window is not None,
    )


def _lead(f):
    knobs = heuristics._knob_sets(engines.sm100_legacy_policy_spec(native.LEGACY_ROW), f)[0]
    return heuristics.select_sm107_small_fp8_geometry(f, knobs), knobs.split_kv or 1


@pytest.mark.parametrize("b", [1, 4, 64])
@pytest.mark.parametrize("window", [511, 1023])
def test_paged_windowed_decode_takes_swap_unsplit(b, window):
    """A windowed paged decode takes swap-AB at any batch; a walk of a few KV tiles has nothing for a split to save."""
    geometry, split = _lead(_paged_decode(b, 131072, window))
    assert geometry == swap.Geometry(d_flavor=128)
    assert split == 1, split


def _paged_decode_graph(s_kv, mask, replay, b=1, h_q=8, h_kv=1, page=16, d=128):
    fp8, f32, i32 = cudnn.data_type.FP8_E4M3, cudnn.data_type.FLOAT, cudnn.data_type.INT32
    g = cudnn.pygraph(io_data_type=fp8, intermediate_data_type=f32, compute_data_type=f32, is_cuda_graph_replay_expected=replay)
    q = g.tensor(dim=(b, h_q, 1, d), stride=(h_q * d, d, h_q * d, 1), data_type=fp8, name="q")
    pages = s_kv // page
    pool = dict(dim=(b * pages, h_kv, page, d), stride=(h_kv * page * d, page * d, d, 1), data_type=fp8)
    table = dict(dim=(b, 1, pages, 1), stride=(pages, pages, 1, 1), data_type=i32)
    lengths = dict(dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i32)
    scales = {n: g.tensor(dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=f32, name=n) for n in ("dq", "dk", "dv", "ds", "ss", "so")}
    o, _, _, amax_o = g.sdpa_fp8(
        name="s",
        q=q,
        k=g.tensor(name="k", **pool),
        v=g.tensor(name="v", **pool),
        descale_q=scales["dq"],
        descale_k=scales["dk"],
        descale_v=scales["dv"],
        descale_s=scales["ds"],
        scale_s=scales["ss"],
        scale_o=scales["so"],
        attn_scale=0.1,
        generate_stats=False,
        use_padding_mask=True,
        seq_len_q=g.tensor(name="slq", **lengths),
        seq_len_kv=g.tensor(name="slk", **lengths),
        paged_attention_k_table=g.tensor(name="tk", **table),
        paged_attention_v_table=g.tensor(name="tv", **table),
        paged_attention_max_seq_len_kv=s_kv,
        **mask,
    )
    o.set_output(True).set_dim((b, h_q, 1, d)).set_stride((h_q * d, d, h_q * d, 1)).set_data_type(cudnn.data_type.BFLOAT16)
    amax_o.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(f32)
    return g


def _ranked(monkeypatch, s_kv, mask, replay):
    from cudnn.engines.heuristics import rank
    from cudnn.sdpa import graph_analyzer

    monkeypatch.setattr(graph_analyzer, "_device_cc", lambda: (10, 7))
    monkeypatch.setattr(graph_analyzer, "_device_sm_count", lambda: 208)
    g = _paged_decode_graph(s_kv, mask, replay)
    return [(p.engine_id, p.knobs.split_kv or 1) for p in rank(g, g._candidate_engines(), [])]


def _swap_splits(plans):
    splits = [split for engine_id, split in plans if engine_id == OFFERED[swap.NAME]]
    assert splits, plans
    return splits


@pytest.mark.parametrize(
    "mask",
    [dict(use_causal_mask=True), dict(diagonal_alignment=cudnn.diagonal_alignment.TOP_LEFT, right_bound=300)],
    ids=["top_left", "top_left_right_bound"],
)
@pytest.mark.parametrize("replay", [False, True])
def test_top_left_decode_leads_with_swap_ab_unsplit(monkeypatch, mask, replay):
    """A single-token top-left walk reads its first keys whatever the cache holds: the public plan order leads with swap-AB
    unsplit at every cache length, while bottom-right causal over the same caches splits, deeper on the longer one."""
    for s_kv in (8192, 131072):
        plans = _ranked(monkeypatch, s_kv, mask, replay)
        assert plans[0] == (OFFERED[swap.NAME], 1), (s_kv, plans[:3])
        assert set(_swap_splits(plans)) == {1}, s_kv
    bottom_right = [_swap_splits(_ranked(monkeypatch, s_kv, dict(use_causal_mask_bottom_right=True), replay))[0] for s_kv in (8192, 131072)]
    assert 1 < bottom_right[0] < bottom_right[1], bottom_right


@pytest.mark.parametrize("replay", [False, True])
def test_top_left_wide_band_splits_on_its_band(monkeypatch, replay):
    """A top-left band as wide as a short cache walks the same keys over any longer cache: swap-AB leads split, at the same
    depth whatever the cache holds."""
    mask = dict(diagonal_alignment=cudnn.diagonal_alignment.TOP_LEFT, right_bound=8191)
    leads = [_ranked(monkeypatch, s_kv, mask, replay)[0] for s_kv in (8192, 131072)]
    assert leads[0][0] == OFFERED[swap.NAME] and leads[0][1] > 1 and leads[0] == leads[1], leads


@pytest.mark.parametrize("b,h_kv,s_kv", [(24, 1, 1024), (48, 1, 1024), (96, 1, 1024), (160, 1, 1024)])
def test_paged_short_cache_decode_runs_unsplit_under_replay(b, h_kv, s_kv):
    """A cache of a few KV tiles runs unsplit even in a captured graph: the combine's fixed cost outweighs the split."""
    f = replace(_paged_decode(b, s_kv), h_q=8 * h_kv, h_kv=h_kv, cuda_graph_replay=True)
    assert _lead(f) == (swap.Geometry(d_flavor=128), 1)


@pytest.mark.parametrize("b,h_kv", [(64, 1), (16, 4)])
def test_paged_2048_key_decode_splits_under_replay(b, h_kv):
    """At 2048 keys the walk is long enough to repay the combine, so a captured graph leads with swap-AB split."""
    geometry, split = _lead(replace(_paged_decode(b, 2048), h_q=8 * h_kv, h_kv=h_kv, cuda_graph_replay=True))
    assert geometry == swap.Geometry(d_flavor=128) and split > 1, split


@pytest.mark.parametrize("s_kv", [8192, 32768, 131072])
def test_paged_full_cache_splits_at_batch_one_and_no_deeper_at_scale(s_kv):
    """On the full cache a long walk at batch 1 splits, and the largest batch splits no deeper. Between them the depth follows
    wave quantization, so it need not shrink at every step."""
    splits = []
    for b in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        geometry, split = _lead(_paged_decode(b, s_kv))
        assert geometry == swap.Geometry(d_flavor=128), b
        splits.append(split)
    assert splits[0] > 1 and splits[-1] <= splits[0], splits


@pytest.mark.parametrize("width", [64, 128])
def test_decode_defaults_to_swap_unless_swap_ab_is_zero(width):
    f = facts(d_qk=width, d_v=width, h_q=16, h_kv=2, s_q=1)
    knobs = engines.SdpaFwdKnobs(pack_gqa=True, split_kv=1)
    assert heuristics.select_sm107_small_fp8_geometry(f, knobs) == swap.Geometry(d_flavor=width)
    assert isinstance(heuristics.select_sm107_small_fp8_geometry(f, replace(knobs, swap_ab=0)), native.Geometry)
    assert isinstance(heuristics.select_sm107_small_fp8_geometry(f, replace(knobs, sched_policy=heuristics.SCHED_LPT_L2)), native.Geometry)
    assert isinstance(heuristics.select_sm107_small_fp8_geometry(replace(f, softmax_precision=cudnn.data_type.HALF), knobs), native.Geometry)


@pytest.mark.parametrize("owner", [native, swap])
@pytest.mark.parametrize("widths", [(128, 128), (80, 112)])
def test_fixed_lowering_bypasses_candidate_policy(owner, widths, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("fixed record entered candidate policy")

    monkeypatch.setattr(heuristics, "recommend", forbidden)
    calls = []
    monkeypatch.setattr(engines, "lower_dsl_prefill", lambda spec, f, k, *, selected_kernel: calls.append((k, selected_kernel)))
    spec = next(s for s in engines._sm107_small_fp8_specs() if s.name == owner.NAME)
    spec.lower(spec, facts(s_q=1, d_qk=widths[0], d_v=widths[1]), None)
    assert len(calls) == 1 and calls[0][1].implementation == owner.NAME
    assert calls[0][1].lowering_row_name == native.LEGACY_ROW
    assert calls[0][1].d_flavor == 128


@pytest.mark.parametrize("width", [64, 128])
def test_native_config_is_independent_of_legacy_factory_and_records(width, monkeypatch):
    from cudnn.sdpa.fwd import config_sm107 as legacy
    from cudnn.sdpa.fwd.kernels.sm107.d128_fp8_multi_q import config

    def forbidden(*args, **kwargs):
        raise AssertionError("native owner consulted legacy implementation state")

    for name in ("make_cfg_d64", "make_cfg_d128", "_make_cfg_d128_family", "CfgD64", "CfgD128"):
        monkeypatch.setattr(legacy, name, forbidden)
    cfg, _ = getattr(config, f"make_cfg_d{width}")(config.TemplateParams(dtype_qkv=0, dtype_o=2, cta_mma=1, d_flavor=width))
    assert type(cfg) is getattr(config, f"CfgD{width}")
    assert (cfg.TILE_K, cfg.TILE_O, cfg.CTA_MMA) == (width, width, 1)


@pytest.mark.parametrize("dq,dv,flavor", [(16, 32, 64), (48, 64, 64), (80, 112, 128), (128, 96, 128)])
def test_envelope_owner_uses_covering_geometry_and_preserves_thd_boundary(dq, dv, flavor, monkeypatch):
    f = facts(d_qk=dq, d_v=dv)
    assert "owned by" in engines.mismatch(SPECS[native.LEGACY_ROW].capabilities, f)
    assert engines.mismatch(SPECS[native.NAME].capabilities, f) is None
    assert engines.mismatch(SPECS[native.NAME].capabilities, replace(f, thd=True, padded=True)) is not None
    calls = []
    monkeypatch.setattr(engines, "lower_dsl_prefill", lambda s, f, k, *, selected_kernel: calls.append((k, selected_kernel)))
    spec = next(s for s in engines._sm107_small_fp8_specs() if s.name == native.NAME)
    spec.lower(spec, f, None)
    assert calls[0][1].d_flavor == flavor
    assert calls[0][0].cga == (1 if flavor == 64 else 2)


@pytest.mark.parametrize("b,split", [(1, 1), (1, 16), (4, 8), (64, 4), (128, 1)])
@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("opted_out", [False, True])
def test_swap_lowering_declares_pdl_with_an_admissible_release(b, split, sink, opted_out, monkeypatch):
    """The swap-AB lowering declares PDL on its tile and split combine unless opted out or a sink rides the split. The early
    release bound is the device's one wave whatever the graph's batch (the kernel compares its launched grid against it, so a
    plan run at a larger batch than its graph releases at exit), and is declared only with PDL."""
    from cudnn.frost import pdl

    # A process that read both policies marks its compiled cache "unknown" (pdl.cache_tag); keep this test's reads its own.
    monkeypatch.setattr(pdl, "_SEEN", set())
    if opted_out:
        monkeypatch.setenv("CUDNN_FRONTEND_DISABLE_PDL", "1")
    else:
        monkeypatch.delenv("CUDNN_FRONTEND_DISABLE_PDL", raising=False)
    calls = []
    monkeypatch.setattr(engines, "lower_dsl_prefill", lambda spec, f, k, *, selected_kernel: calls.append((k, selected_kernel)))
    spec = next(s for s in engines._sm107_small_fp8_specs() if s.name == swap.NAME)
    f = replace(_paged_decode(b, 4096), h_q=48, h_kv=8, has_sink=sink)
    spec.lower(spec, f, engines.SdpaFwdKnobs(pack_gqa=True, split_kv=split))
    (knobs, geometry), ctas = calls[0], b * f.h_kv * split
    assert not (geometry.use_pdl and (opted_out or sink))
    assert geometry.use_pdl or opted_out or sink or ctas > f.device_sm_count
    assert geometry.pdl_release_ctas == (f.device_sm_count if geometry.use_pdl else 0)
