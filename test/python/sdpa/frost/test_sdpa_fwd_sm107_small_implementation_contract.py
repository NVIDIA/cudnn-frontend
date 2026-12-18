# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Fixed native work items preserve local configurations and never swap bodies."""

from dataclasses import asdict, replace
import importlib

import pytest

from cudnn.sdpa.fwd import config_sm107 as legacy
from cudnn.sdpa.fwd.engines import SdpaFwdKnobs
from cudnn.sdpa.fwd.kernels.sm107.small_half_contract import BATCH_PAIR, MULTI_Q, Geometry, explicit_geometry, mismatch
from sdpa.frost.test_sdpa_fwd_d512_implementation_contract import facts as _facts

pytestmark = pytest.mark.L0


def facts(d=64, **kw):
    return _facts(device_cc=(10, 7), device_sm_count=208, d_qk=d, d_v=128 if d == 192 else d, **kw)


def biased(d=64, **kw):
    values = dict(b=4, s_q=128, s_kv=512, has_bias=True, bias_dim=(1, 32, 128, 512), has_kv_mask=True)
    values.update(kw)
    return facts(d, **values)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("name", [MULTI_Q, BATCH_PAIR])
@pytest.mark.parametrize("d", [32, 64])
@pytest.mark.parametrize("tile_n", [64, 128])
@pytest.mark.parametrize("with_mask", [False, True])
def test_fixed_body_preserves_complete_local_configuration(name, d, tile_n, with_mask):
    f = biased(d, has_kv_mask=with_mask)
    # D64's ordinary streamed-bias item requires the two-CTA geometry.
    cga = 2 if name == MULTI_Q and d == 64 else 1
    k = SdpaFwdKnobs(tile_n=tile_n, cga=cga)
    g = explicit_geometry(name, f, k)
    k = g.canonical_knobs(k)
    assert mismatch(name, f, k) is None
    assert SdpaFwdKnobs.from_public(k.to_public()) == k
    mode = legacy.sm107_bias_mode_pick(d, cga, f.s_kv, pair=name == BATCH_PAIR, tiles_q=g.softmax_wgs, global_lengths=True, natural=True)
    p = legacy.TemplateParams(
        d_flavor=d, cta_mma=cga, tile_n=tile_n, bias_mode=mode, kv_mask_form=1 if with_mask else 0, n_chunk=g.n_chunk, softmax_wgs=g.softmax_wgs
    )
    assert g.configure_params(p) == p
    folder = "small_f16_batch_pair" if name == BATCH_PAIR else "d128_f16_multi_q"
    module = importlib.import_module("cudnn.sdpa.fwd.kernels.sm107." + folder + ".config")
    old, old_tma = getattr(legacy, f"make_cfg_d{d}")(p)
    new, new_tma = getattr(module, f"make_cfg_d{d}")(p)
    assert asdict(new) == asdict(old)
    assert asdict(new_tma) == asdict(old_tma)
    assert (new.N_CHUNK > 0) == (name == BATCH_PAIR)
    assert new.SOFTMAX_WARPGROUPS == g.softmax_wgs


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("name,folder", [(MULTI_Q, "d128_f16_multi_q"), (BATCH_PAIR, "small_f16_batch_pair")])
@pytest.mark.parametrize("sq", [128, 256, 384, 512])
def test_explicit_host_keeps_work_item_across_default_selection_boundaries(monkeypatch, name, folder, sq):
    def forbidden(*a, **kw):
        raise AssertionError("explicit replay consulted the work-item selector")

    monkeypatch.setattr(legacy, "sm107_n_chunk_pick", forbidden)
    calls = []
    host = importlib.import_module("cudnn.sdpa.fwd.kernels.sm107." + folder + ".host")
    f = biased(32, s_q=sq, has_kv_mask=False)
    host.lower(object(), f, SdpaFwdKnobs(tile_n=128), lower_impl=lambda *a, **kw: calls.append((a, kw)), knob_type=SdpaFwdKnobs)
    args, kw = calls[0]
    g = kw["selected_kernel"]
    assert g.implementation == name
    assert g.kernel_file == f"sm107/{folder}/kernel.py"
    assert (g.n_chunk > 0) == (name == BATCH_PAIR)
    assert g.configure_params(legacy.TemplateParams(n_chunk=0 if name == BATCH_PAIR else 4)).n_chunk == g.n_chunk


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "changes", [dict(b=1), dict(has_bias=False), dict(bias_dim=(4, 32, 128, 512)), dict(thd=True), dict(has_paged_kv=True), dict(has_epilogue_gate=True)]
)
def test_pair_declines_incompatible_declarations(changes):
    assert mismatch(BATCH_PAIR, replace(biased(), **changes), None)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("changes", [dict(cga=2), dict(pack_gqa=True), dict(split_kv=3), dict(warp_spec_cfg=1), dict(tile_m=64)])
def test_pair_declines_conflicting_public_knobs(changes):
    assert mismatch(BATCH_PAIR, biased(), SdpaFwdKnobs(**changes))


@pytest.mark.cpu_only_test
def test_paged_d192_and_shared_single_q_boundaries():
    assert mismatch(MULTI_Q, facts(192), SdpaFwdKnobs(cga=2))
    f = facts(192, has_paged_kv=True, padded=True)
    g = explicit_geometry(MULTI_Q, f, SdpaFwdKnobs())
    k = g.canonical_knobs(SdpaFwdKnobs())
    assert mismatch(MULTI_Q, f, k) is None
    p = g.configure_params(legacy.TemplateParams(paged_kv=True, page_size=128, seq_kv_lens_present=True))
    from cudnn.sdpa.fwd.kernels.sm107.d192_f16_multi_q.config import make_cfg_d192

    assert [asdict(x) for x in make_cfg_d192(p)] == [asdict(x) for x in legacy.make_cfg_d192_paged(p)]
    assert mismatch(MULTI_Q, facts(128), SdpaFwdKnobs(cga=1))
    assert mismatch(MULTI_Q, facts(64, thd=True), SdpaFwdKnobs(cga=1, split_kv=3))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("qdtype,kvdtype", [("HALF", "FP8_E4M3"), ("BFLOAT16", "FP8_E5M2")])
@pytest.mark.parametrize("thd", [False, True])
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("cga", [1, 2])
@pytest.mark.parametrize("splits", [1, 5])
def test_mixed_kv_packed_split_has_one_fixed_owner(qdtype, kvdtype, thd, paged, cga, splits):
    import cudnn
    from cudnn.sdpa.fwd.kernels.sm107 import shared_half_contract as shared

    f = facts(
        128,
        dtype=getattr(cudnn.data_type, qdtype),
        kv_dtype=getattr(cudnn.data_type, kvdtype),
        uniform_dtype=False,
        uniform_qo_dtype=True,
        thd=thd,
        has_paged_kv=paged,
    )
    k = SdpaFwdKnobs(cga=cga, split_kv=splits)
    reason = mismatch(MULTI_Q, f, k)
    if thd and cga == 1 and splits > 1:
        assert reason and "shared SM100 single-Q body" in reason
        assert shared.mismatch(shared.SINGLE_Q, f, k) is None
    else:
        # Keep native mixed dense, unsplit THD and paired-CTA declarations.
        assert reason is None, reason


@pytest.mark.cpu_only_test
def test_three_group_chunk_and_padding_are_preserved():
    f = biased(32, s_kv=4096)
    k = SdpaFwdKnobs(tile_n=64)
    g = explicit_geometry(BATCH_PAIR, f, k)
    assert g.softmax_wgs == 3
    assert g.n_chunk > 0 and g.n_chunk % 3 == 0
    padded = explicit_geometry(BATCH_PAIR, replace(f, padded=True), k)
    tail = explicit_geometry(BATCH_PAIR, replace(f, s_kv=4097), k)
    assert padded.softmax_wgs == tail.softmax_wgs == 2
    assert padded.n_chunk % 2 == tail.n_chunk % 2 == 0


@pytest.mark.cpu_only_test
def test_geometry_rejects_opposite_work_item():
    with pytest.raises(ValueError, match="other work-item"):
        Geometry(MULTI_Q, 64, 1, 128, n_chunk=2)
    with pytest.raises(ValueError, match="other work-item"):
        Geometry(BATCH_PAIR, 64, 1, 128, n_chunk=0)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("name", [MULTI_Q, BATCH_PAIR])
def test_common_lowering_fixes_work_item_before_adapter_support(monkeypatch, name):
    from cudnn.sdpa.fwd import engines
    from cudnn.sdpa import graph_analyzer

    seen = {}

    class ConstructorReached(Exception):
        pass

    class Adapter:
        def __init__(self, *, n_chunk=None, softmax_wgs=None, **kwargs):
            seen.update(n_chunk=n_chunk, softmax_wgs=softmax_wgs)
            raise ConstructorReached

        def execute(self):
            pass

    monkeypatch.setattr(engines, "_adapter", lambda _: Adapter)
    monkeypatch.setattr(graph_analyzer, "tensor_desc_from_ir", lambda t, name: t)
    f = biased(32, s_kv=4096)
    g = explicit_geometry(name, f, SdpaFwdKnobs(tile_n=64))
    k = g.canonical_knobs(SdpaFwdKnobs())
    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm107")
    with pytest.raises(ConstructorReached):
        engines.lower_dsl_prefill(spec, f, k, selected_kernel=g)
    assert seen == dict(n_chunk=g.n_chunk, softmax_wgs=g.softmax_wgs)


def _shared_lookahead_wrapper_decline(d, paged, pack_gqa=False, cga=2):
    """The standalone wrapper's decline message for a half THD graph at width d (built from descriptors only), or None."""
    import torch

    from cudnn.api_base import TensorDesc
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    def desc(shape, stride, name, dtype=torch.bfloat16):
        return TensorDesc(dtype=dtype, shape=shape, stride=stride, stride_order=TensorDesc._compute_stride_order(shape, stride), device="cuda", name=name)

    b, h, kh, s, page, pages = 2, 8, 2, 256, 64, 16
    rows = (b, h, s, d)
    ragged = (s * h * d, d, h * d, 1)
    kv = (pages, kh, page, d) if paged else (b, kh, s, d)
    kv_stride = (kh * page * d, page * d, d, 1) if paged else (s * kh * d, d, kh * d, 1)
    paged_kw = dict(paged_page_size=page, paged_max_seq_len_kv=page * (pages // b), paged_table_stride=(pages // b, 1), paged_table_v_stride=(pages // b, 1))
    api = SdpaFwdDslSm100(
        desc(rows, ragged, "q"),
        desc(kv, kv_stride, "k"),
        desc(kv, kv_stride, "v"),
        desc(rows, ragged, "o"),
        None,
        is_causal=True,
        causal_bottom_right=True,
        thd=True,
        max_total_seq_len_q=b * s,
        seq_kv_lens_present=True,
        cga=cga,
        split_kv=1,
        pack_gqa=pack_gqa,
        **(paged_kw if paged else {}),
    )
    try:
        api.check_support()
    except NotImplementedError as exc:
        return str(exc)
    return None


@pytest.mark.parametrize("d", [192, 232, 256])
@pytest.mark.parametrize("envelope_rule", [True, False])
def test_paged_thd_widths_match_the_standalone_wrapper(monkeypatch, d, envelope_rule):
    """The graph row's THD width clause and the standalone wrapper's gate read one predicate (rule 8b'): half THD over
    page pools rides every D256 envelope on SM107. Switching the predicate off moves both sides together."""
    import torch

    from cudnn.frost import buffers
    from cudnn.sdpa.fwd import config_sm107, engines
    from cudnn.sdpa.fwd.kernels.sm107.shared_half_contract import LOOKAHEAD

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 7))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    if not envelope_rule:
        monkeypatch.setattr(config_sm107, "supports_paged_thd_envelope", lambda *a, **k: False)
    f = _facts(
        device_cc=(10, 7), device_sm_count=208, d_qk=d, d_v=d, b=2, h_q=8, h_kv=2, s_q=256, s_kv=512, thd=True, padded=True, has_paged_kv=True, page_size=64
    )
    spec = next(s for s in engines.ENGINE_SPECS if s.name == LOOKAHEAD)
    row = engines.mismatch(spec.capabilities, f, SdpaFwdKnobs(cga=2, split_kv=1, tile_m=128, tile_n=128, pack_gqa=False, sched_policy=0))
    wrapper = _shared_lookahead_wrapper_decline(d, paged=True)
    admitted = envelope_rule or d == 256
    assert (row is None) == (wrapper is None) == admitted, (row, wrapper)
    if not admitted:
        assert "rides the packed native-tile leg" in row and "THD/varlen on the Rubin (SM107) line" in wrapper


@pytest.mark.parametrize("d", [192, 512])
@pytest.mark.parametrize("pack_rule", [True, False])
def test_paged_thd_pack_gates_move_together(monkeypatch, d, pack_rule):
    """THD PackGQA over page pools on the D512 2x2 body and the shared D256 lookahead's envelopes: the graph row's
    mismatch, the heuristics' eligibility and the standalone wrapper's gate read one predicate (rule 8b')."""
    import torch

    from cudnn.frost import buffers
    from cudnn.sdpa.fwd import config_sm107, engines, heuristics
    from cudnn.sdpa.fwd.kernels.sm107.d512_f16_2x2.contract import NAME as TWO_BY_TWO
    from cudnn.sdpa.fwd.kernels.sm107.shared_half_contract import LOOKAHEAD

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 7))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    if not pack_rule:
        monkeypatch.setattr(config_sm107, "supports_paged_thd_pack_gqa", lambda *a, **k: False)
    f = _facts(
        device_cc=(10, 7), device_sm_count=208, d_qk=d, d_v=d, b=2, h_q=8, h_kv=2, s_q=256, s_kv=512, thd=True, padded=True, has_paged_kv=True, page_size=64
    )
    name, cga, tile_m = (TWO_BY_TWO, 4, 64) if d == 512 else (LOOKAHEAD, 2, 128)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == name)
    row = engines.mismatch(spec.capabilities, f, SdpaFwdKnobs(cga=cga, split_kv=1, tile_m=tile_m, tile_n=128, pack_gqa=True, sched_policy=0))
    eligible = heuristics._pack_gqa_eligible(spec.capabilities, f, tile_m, 1, cga)
    wrapper = _shared_lookahead_wrapper_decline(d, paged=True, pack_gqa=True, cga=None if d == 512 else 2)
    assert (row is None) == (wrapper is None) == eligible == pack_rule, (row, wrapper, eligible)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("d, packs_first", [(192, True), (232, False), (512, True)])
def test_paged_thd_pack_default_order_stays_on_measured_widths(monkeypatch, d, packs_first):
    """Rubin paged THD orders the packed set first only at the measured head pairs; another lookahead envelope width
    keeps packing admissible but ranks the unpacked set first."""
    import torch

    from cudnn.frost import buffers
    from cudnn.sdpa.fwd import engines, heuristics
    from cudnn.sdpa.fwd.kernels.sm107.d512_f16_2x2.contract import NAME as TWO_BY_TWO
    from cudnn.sdpa.fwd.kernels.sm107.shared_half_contract import LOOKAHEAD

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 7))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    f = _facts(
        device_cc=(10, 7), device_sm_count=208, d_qk=d, d_v=d, b=2, h_q=8, h_kv=2, s_q=256, s_kv=512, thd=True, padded=True, has_paged_kv=True, page_size=64
    )
    name, cga, tile_m = (TWO_BY_TWO, 4, 64) if d == 512 else (LOOKAHEAD, 2, 128)
    caps = next(s for s in engines.ENGINE_SPECS if s.name == name).capabilities
    assert heuristics._pack_gqa_eligible(caps, f, tile_m, 1, cga)
    assert heuristics._pack_gqa_points(caps, f, tile_m, cga, 1) == ((True, False) if packs_first else (False, True))
