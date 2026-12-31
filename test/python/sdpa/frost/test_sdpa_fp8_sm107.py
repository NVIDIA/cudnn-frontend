# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM107 (Rubin) routing of the per-tensor FP8 d128 SDPA kernel.

The adapter routes cc10.7 per-tensor-FP8 graphs to the SM107 sibling module
(``sm107/d128_fp8_multi_q/kernel.py``), which bakes the Rubin dense-FP8 K=64 MMA
geometry; Blackwell keeps the untouched SM100 module. These tests pin the
routing and both modules' derived constants — device-independent (everything
here happens before any compile). End-to-end coverage rides the existing
``test_sdpa_fwd_fp8_sm100.py`` suite, which exercises whichever SM10x part
is present (Rubin included) through the same adapter.
"""

import re

import pytest

from frost_test_utils import requires_dsl, requires_rubin

from cudnn.sdpa.fwd.api_dsl import _sm100_fp8_shapes
from cudnn.sdpa.fwd.config_sm100 import TemplateParams

pytestmark = [pytest.mark.L0, requires_dsl]

_E4M3, _BF16_OUT = 0, 2


class TestRaggedBackwardMetadata:
    """Keep the shared backward metadata regression in the SM107 CI selection."""

    from sdpa.graph.test_ragged_offset_multiplier import test_fp8_ragged_sm107_existing_route as _ragged

    test_offset_units_and_declared_totals = staticmethod(_ragged)


@pytest.mark.cpu_only_test
class TestServiceRegisterRelease:
    from service_register_release_checks import test_sm107_service_register_release as _release

    test_service_register_release = staticmethod(_release)


@pytest.mark.cpu_only_test
class TestNativeHalfRegisterRelease:
    """Cross-compile the half kernel through the selected SM107 CI entry."""

    from sm107_register_release_checks import test_service_warpgroup_has_one_register_release as _release

    test_service_warpgroup_has_one_register_release = staticmethod(_release)


@requires_rubin
@pytest.mark.L0
class TestBiasForwardRegressions:
    """Keep explicit-loader and native-layout regressions in the CI selection."""

    from sdpa.frost import test_sdpa_bias_max_form_sm107 as _max_form
    from sdpa.frost import test_sdpa_bias_tile_n_additive_sm107 as _tile_n

    test_default_loader = staticmethod(_max_form.test_the_default_pick_runs_the_hardware_form_on_the_kv_mask_only_plan_and_the_software_tree_with_a_bias)
    test_tile_n_reference = staticmethod(_tile_n.test_tile_n_64_cells_match_the_fp64_oracle_and_the_128_wide_rendering)
    test_bhsd_strides = staticmethod(_tile_n.test_bhsd_contiguous_activations_use_the_declared_strides)
    test_strided_outer_axes = staticmethod(_tile_n.test_strided_outer_axes_are_addressed_through_the_declared_strides)
    test_alignment_declines = staticmethod(_tile_n.test_non_16_byte_outer_strides_are_typed_declines_on_real_graphs)


@requires_rubin
@pytest.mark.L0
class TestHalfForwardOwnerRegressions:
    """Pin native half bodies without relying on standalone selection switches."""

    from sdpa.frost import test_sdpa_fwd_dsl_sm107 as _half
    from sdpa.frost import native_d128_dense_paged_sm107_checks as _small_paged
    from sdpa.frost import native_d512_paged_sm107_checks as _wide_paged
    from sdpa.frost import test_sdpa_fwd_d512_2x2_sm107 as _two_by_two
    from sdpa.frost import test_sdpa_single_sequence_setup_sm107 as _single
    from sdpa.frost import native_d128_dense_paged_determinism as _paged_determinism
    from sdpa.frost import native_d64_paged_thd_determinism as _paged_thd

    _d512_role_split = staticmethod(_half._d512_role_split)
    test_packed_sink_combine_counts_virtual_key_once = staticmethod(_half.test_packed_sink_combine_counts_virtual_key_once)
    test_role_split_reference = staticmethod(_half.test_d512_half_prefolded_scale_matches_the_oracle)
    test_role_split_dead_rows = staticmethod(_half.test_d512_half_prefolded_scale_keyless_and_dead_rows)
    test_role_split_masked_leading_tile = staticmethod(_half.test_d512_half_masked_leading_tile_keeps_rows_with_later_keys_finite)
    test_role_split_thd = staticmethod(_half.test_d512_half_prefolded_scale_thd)
    test_role_split_sink_stats = staticmethod(_half.test_d512_half_prefolded_scale_sink_and_stats)
    test_explicit_role_split = staticmethod(_two_by_two.test_two_by_two_role_split_untouched_when_twin_off)
    test_small_paged_boundaries = staticmethod(_small_paged.test_page_boundaries)
    test_wide_paged_boundaries = staticmethod(_wide_paged.test_boundaries)
    test_single_sequence_batch_bytes = staticmethod(_single.test_single_sequence_batch_bytes)
    test_d192_whole_group_replay_batch = staticmethod(_paged_determinism.test_d192_whole_group_replay_batch)
    test_wide_thd_batch_and_golden = staticmethod(_paged_thd.test_wide_thd_batch_and_golden)


@pytest.mark.L0
class TestSparseDecodeForwardRegressions:
    """Exercise the reference ABI and explicit decode body through the CI entry."""

    from sdpa.frost import test_sdpa_fwd_sparse_sm107 as _sparse
    from sdpa.frost import test_sdpa_fwd_decode_d256_sm107 as _decode

    test_sparse_dense_reference = staticmethod(_sparse.test_identity_vs_the_dense_kernel_below_the_bound)
    test_decode_qwen_token_tile = staticmethod(_decode.test_decode_graph_mtp_qwen_24_2_rides_the_32_column_tile_in_token_units)
    test_decode_independent_pool_layouts = staticmethod(_decode.test_paged_decode_independent_pool_layouts)
    test_decode_wide_output_replay = staticmethod(_decode.test_decode_64_column_tile_wide_output_replays)
    test_wide_tile_no_spill = staticmethod(_decode.test_sm107_decode_wide_tile_renderings_carry_no_spill)
    test_column_groups = staticmethod(_decode.test_decode_kernel_four_column_groups)
    test_source_twin = staticmethod(_decode.test_sm107_decode_body_matches_the_sm100_body)


@requires_rubin
class TestE4M3PeakedRowTailMass:
    """Keep the E4M3 peaked-row tail-mass regression in the SM107 CI selection."""

    from sdpa.frost import test_sdpa_fwd_fp8_peaked_row as _peaked

    test_keeps_tail_mass = staticmethod(_peaked.test_e4m3_peaked_row_keeps_tail_mass)


@requires_rubin
class TestSignedRuntimeScale:
    """Keep the signed and zero attn_scale regressions in the selected SM107 CI entry."""

    from sdpa.frost import test_sdpa_bwd_dsl_sm107 as _bwd
    from sdpa.frost import test_sdpa_fwd_dsl_sm107 as _fwd

    test_runtime_attn_scale = staticmethod(_bwd.test_runtime_attn_scale_on_the_sm107_lane)
    test_standalone_zero_attn_scale = staticmethod(_fwd.test_standalone_zero_attn_scale_on_the_sm107_lane)


@requires_rubin
class TestD256HalfSplitOrigins:
    """Keep the shared half D256 origin regression in the selected SM107 CI entry."""

    from sdpa.frost import test_sdpa_fwd_d256_split_origins_determinism as _origins

    test_matching_extension = staticmethod(_origins.test_split_origins_require_matching_extension)
    test_reference_replay_batch_and_golden = staticmethod(_origins.test_origins_reference_replay_batch_and_golden)


@requires_rubin
class TestD128Fp8PhysicalOrigins:
    """Exercise native data maps and independent Stats through the CI entry."""

    from sdpa.frost import native_fp8_origins_sm107_checks as _origins

    test_shared_physical_origins = staticmethod(_origins.test_shared_physical_origins)
    test_independent_origins_rebind_replay = staticmethod(_origins.test_independent_origins_rebind_replay)
    test_origins_without_total_hints = staticmethod(_origins.test_origins_without_total_hints)
    test_origin_golden = staticmethod(_origins.test_origin_golden)


@requires_rubin
class TestNativeFp8WholeGroupPack:
    """Whole-group PackGQA on the paged D64 / D128 / D256 per-tensor FP8 bodies (multi-Q, swap-AB and D256 single-Q): dead tail rows write nothing."""

    from sdpa.frost import native_fp8_decode_sm100 as _decode
    from sdpa.frost import native_fp8_decode_determinism as _determinism

    test_whole_group_pack = staticmethod(_decode.test_native_fp8_whole_group_pack)
    test_whole_group_replay_batch = staticmethod(_determinism.test_whole_group_replay_batch)


@requires_rubin
@pytest.mark.L0
class TestFp8ClusterReduceSm107:
    """The FP8 swap-AB split tile's in-launch reduction (CLUSTER_K_REDUCE) on the SM107 engine: one cell of each form, batch
    invariance and replay, the 64-row body's cluster bound against the device, and its persistent CTAs."""

    from sdpa.frost import sdpa_decode_cluster_reduce_sm100 as _checks

    test_reduction_smoke = staticmethod(_checks.test_fp8_reduction_smoke)
    test_batch_invariance_and_replay = staticmethod(_checks.test_fp8_batch_invariance_and_replay)
    test_body64_cluster_bound_fits_the_device = staticmethod(_checks.test_fp8_body64_cluster_bound_fits_the_device)
    test_body64_persistent_batch_invariance = staticmethod(_checks.test_fp8_body64_persistent_batch_invariance_and_replay)
    test_body64_persistent_warm_stress = staticmethod(_checks.test_fp8_body64_persistent_warm_stress)


@requires_rubin
@pytest.mark.L1
class TestFp8PersistentSm107:
    """The 64-row body's persistent CTAs at a chunk index past 32767 on the SM107 engine."""

    from sdpa.frost import sdpa_decode_cluster_reduce_sm100 as _checks

    test_body64_persistent_split_index = staticmethod(_checks.test_fp8_body64_persistent_split_index_past_int16)


@requires_rubin
class TestNativeFp8PagedSwapAB:
    """Paged D128 and D256 per-tensor FP8 decode on the swap-AB body: replay, batch-order and warm-refill bytes; the graph routes
    (D128 past eight rows, D64 in one unit)."""

    from sdpa.frost import native_fp8_decode_determinism as _determinism

    test_replay_batch = staticmethod(_determinism.test_replay_batch)
    test_golden = staticmethod(_determinism.test_golden)
    test_warm_refill = staticmethod(_determinism.test_warm_refill)
    test_whole_group_swap_ab_replay_batch = staticmethod(_determinism.test_whole_group_swap_ab_replay_batch)
    test_sixteen_live_swap_ab_replay_batch = staticmethod(_determinism.test_sixteen_live_swap_ab_replay_batch)
    test_wide_d128_swap_ab_replay_batch = staticmethod(_determinism.test_wide_d128_swap_ab_replay_batch)
    test_nonpositive_descale_swap_ab = staticmethod(_determinism.test_nonpositive_descale_swap_ab)
    test_large_logits_swap_ab = staticmethod(_determinism.test_large_logits_swap_ab)
    test_explicit_swap_ab_request_past_sixteen_rows = staticmethod(_determinism.test_explicit_swap_ab_request_past_sixteen_rows)

    from sdpa.frost import native_fp8_decode_sm100 as _decode

    test_wide_rows_route = staticmethod(_decode.test_d128_wide_rows_take_swap_ab_cc107)
    test_d64_sink_window_route = staticmethod(_decode.test_d64_paged_decode_takes_swap_ab_with_sink_and_window)


@requires_rubin
class TestD192Fp8PhysicalOrigins:
    """Native rank-4 maps keep physical offsets separate from logical lengths."""

    from sdpa.frost.sdpa_midwidth_quantized_origins import origin_checks as _origin_checks

    test_independent_origins_rebind_replay, test_origins_without_total_hints, test_origin_golden = _origin_checks("fp8", "sm107", [((192, 128), 2)])


@requires_rubin
class TestWideFp8PhysicalOrigins:
    """D256 and role-split D512 use independent sequence-local rank-4 maps."""

    from sdpa.frost.sdpa_midwidth_quantized_origins import origin_checks as _origin_checks

    test_independent_origins_rebind_replay, test_origins_without_total_hints, test_origin_golden = _origin_checks("fp8", "sm107", [(256, 1), (512, 4)])


@requires_rubin
class TestD256Mxfp8PhysicalOrigins:
    """Physical data maps retain the original logical scale-tile coordinates."""

    from sdpa.frost.sdpa_midwidth_quantized_origins import origin_checks as _origin_checks

    test_independent_origins_rebind_replay, test_origins_without_total_hints, test_origin_golden = _origin_checks("mxfp8", "sm107", [(256, 1)])


@pytest.fixture(autouse=True)
def _mock_target_for_cross_arch_contracts(monkeypatch):
    # This module tests Rubin metadata on non-Rubin hosts too. Match its fake
    # device with a fake compiler target; actual Rubin tests use the real build.
    import torch
    from cudnn.frost import buffers

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)


@pytest.mark.parametrize("dsl_version", ["4.8.0rc1", "0.3.0+internal"])
def test_sm107_missing_dsl_target_declines_before_compile(monkeypatch, dsl_version):
    import torch
    from cudnn.frost import buffers
    from cudnn.sdpa.fwd import engines

    dist = "nvidia-cutlass-dsl" if dsl_version == "4.8.0rc1" else "nvidia-cutlass-dsl-internal"
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, (dist, dsl_version)))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 7))
    caps = {spec.name: spec.capabilities for spec in engines.ENGINE_SPECS}
    error = engines.mismatch(caps["sdpa_fwd_sm107_d128_fp8_multi_q"], _fp8_facts(device_cc=(10, 7)))
    assert "sm_107a" in error and dsl_version in error
    assert engines.mismatch(caps["sdpa_fwd_sm100_d128_fp8_multi_q"], _fp8_facts()) is None
    with pytest.raises(NotImplementedError, match="sm_107a") as exc:
        _fp8_gate_api(dtype_o=torch.bfloat16, gate_dtype=None).check_support()
    assert dsl_version in str(exc.value)


def _load(rubin, **params):
    from cudnn.sdpa.fwd.api_dsl import _load_sm100_kernel_module

    return _load_sm100_kernel_module(
        (128, 128),
        TemplateParams(dtype_qkv=_E4M3, dtype_o=_BF16_OUT, **params),
        fp8=True,
        pertensor=True,
        rubin=rubin,
    )


@pytest.mark.cpu_only_test
def test_sm107_module_bakes_rubin_geometry():
    mod = _load(rubin=True)
    assert "sm107" in mod.__name__
    # Dense-FP8 K=64 steps + the 9-stage KV ring (GR100 SMEM).
    assert (mod.CFG.TILE_K_HW_BMM1, mod.CFG.TILE_K_HW_BMM2) == (64, 64)
    assert mod.CFG.STAGES_KV == 9
    assert mod.NUM_KPHASES_PV == 2  # TILE_N / 64 — in lockstep with the idesc


@pytest.mark.cpu_only_test
def test_sm100_module_unchanged():
    mod = _load(rubin=False)
    assert "sm100" in mod.__name__
    assert (mod.CFG.TILE_K_HW_BMM1, mod.CFG.TILE_K_HW_BMM2) == (32, 32)
    assert mod.CFG.STAGES_KV == 4
    assert mod.NUM_KPHASES_PV == 4


@pytest.mark.cpu_only_test
def test_sm107_per_tensor_fp8_native_shapes():
    """Blackwell and Rubin share the D64 through D512 flavors. Blackwell also serves absorbed MLA."""
    shared = frozenset({(64, 64), (128, 128), (192, 128), (256, 256), (512, 512)})
    assert _sm100_fp8_shapes(pertensor=True, device_cc=(10, 7)) == shared
    for cc in ((10, 0), (10, 3)):
        assert _sm100_fp8_shapes(pertensor=True, device_cc=cc) == shared | {(576, 512)}


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cga", [1, 2])
@pytest.mark.parametrize("dtype", [0, 1])
def test_sm107_fp8_d64_loader_binds_native_geometry(cga, dtype):
    from cudnn.sdpa.fwd.api_dsl import _load_sm100_kernel_module

    # A default record must not silently load the D128 envelope under a D64 key.
    module = _load_sm100_kernel_module((64, 64), TemplateParams(dtype_qkv=dtype, dtype_o=_BF16_OUT, cta_mma=cga), fp8=True, pertensor=True, rubin=True)
    assert module.PARAMS.d_flavor == 64
    assert (module.CFG.TILE_K, module.CFG.TILE_O, module.CFG.TILE_K_HW_BMM1) == (64, 64, 64)
    assert module.CFG.CTA_MMA == cga


@pytest.mark.cpu_only_test
def test_per_tensor_fp8_rows_split_per_arch_line():
    """The per-tensor FP8 rows are split at the Rubin boundary — each row
    declares exactly what its own lowering carries, with no knob x arch
    notches: kernel flavors, HALF softmax, and split/LPT capabilities are row DATA."""
    import cudnn as _c
    from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL
    from cudnn.sdpa.fwd import engines

    caps = {s.name: s.capabilities for s in engines.ENGINE_SPECS}
    sm100 = caps["sdpa_fwd_sm100_d128_fp8_multi_q"]
    sm100_envelopes = caps[engines.engine_name(arch="sm100", fp8=True)]
    sm107 = caps[engines.engine_name(arch="sm107", fp8=True)]

    # Arch ranges tile the SM100 family at the Rubin boundary, no overlap.
    assert (sm100.sm_lo, sm100.sm_hi) == (100, 106)
    assert (sm107.sm_lo, sm107.sm_hi) == (107, 109)
    assert sm100.d_shapes == frozenset({(64, 64), (128, 128)})
    assert sm107.d_shapes == frozenset({(64, 64), (128, 128), (192, 128), (256, 256), (512, 512)})
    assert sm100_envelopes.d_shapes == sm107.d_shapes | {(576, 512)}
    assert dict(sm107.cgas_by_d_shape)[(64, 64)] == frozenset({1, 2})
    assert (64, 64) in sm107.split_d_shapes and (64, 64) in sm107.pack_gqa_d_shapes
    assert (64, 64) not in sm107.thd_d_shapes
    # Both rows share the D512 floor. On Blackwell, the D576 floor prevents narrower
    # pairs from selecting the exact MLA flavor through the envelope matcher.
    assert dict(sm107.d_envelope_floors) == {(512, 512): 256}
    assert dict(sm100_envelopes.d_envelope_floors) == {(512, 512): 256, (576, 512): 512}
    assert sm100.d_envelope_floors == ()

    # The f16x2 exponent arm is Rubin-row data, not a notch.
    assert sm100.softmax_precisions == frozenset({_c.data_type.FLOAT})
    assert sm107.softmax_precisions == frozenset({_c.data_type.FLOAT, _c.data_type.HALF})

    # Both fp8 rows now wire the split path (the SM107 sibling carries the same
    # make_split_helpers plumbing as its SM100 twin) and the LPT/LPT_L2 remap
    # (issue #653) — every SM107 decode call site threads qh_per_kh/seqlen_kv,
    # so the sched domain is the same on both rows.
    assert sm107.split_kv_supported is True
    assert sm100.split_kv_supported is True
    # The Rubin ROW-WIDE floor is NATURAL, and every LPT variant is claimed PER
    # FLAVOR through `sched_policies_by_d_shape`: plain LPT at (256, 256) and
    # (192, 128) since 2026-09-11, LPT + LPT_L2 at (192, 128) and (128, 128)
    # since 2026-09-14 (LPT_L2's decode needs qh_per_kh / seqlen_kv at every
    # call site, which the d128 and d192x128 kernels thread and the d256 /
    # d512 kernels do not). D512 now counts LPT Q tiles in CGA units;
    # its two role pairs share rows, and both packed/unpacked plans use it.
    assert sm107.sched_policies == frozenset({SCHED_NATURAL})
    assert dict(sm107.sched_policies_by_d_shape) == {
        (512, 512): frozenset({SCHED_NATURAL, SCHED_LPT}),
        (64, 64): frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2}),
        (256, 256): frozenset({SCHED_NATURAL, SCHED_LPT}),
        (192, 128): frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2}),
        (128, 128): frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2}),
    }
    assert sm100.sched_policies_by_d_shape == ()
    assert sm100.sched_policies == frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2})

    # Both d128 cells carry the write_thd_meta THD leg.
    assert sm100.thd and sm107.thd and sm100.cu_seq_len and sm107.cu_seq_len


@pytest.mark.cpu_only_test
def test_sm107_row_ranks_lpt_first_for_a_few_wave_causal_grid():
    """A causal per-tensor FP8 graph ranks [LPT, LPT_L2, NATURAL] on the SM100
    row: the L2-budget rule leads with LPT_L2 only from 8 MiB of K+V per head
    (heuristics._SM100_D128_LPT_L2_MIN_BYTES), and this head is 1 MiB, so its
    K/V stays L2-resident under any walk and plain LPT keeps the balance.  The
    Rubin d128 flavor claims the same three
    policies since 2026-09-14, but these facts have h_q == h_kv -- no K/V
    sharing for LPT_L2 to group -- and a 1.2-wave grid, so the Rubin rule leads
    with plain LPT and keeps the other two as autotune runners (measured on the
    perf node: see heuristics._sched_points).  The d256 ranking is pinned in
    test_sdpa_fwd_dsl_sm107.py.  Pure -- facts pin the device, and nothing
    here compiles."""
    import cudnn as _c
    from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd import engines, heuristics

    def facts(cc):
        return ga.SdpaGraphFacts(
            b=1,
            h_q=8,
            h_kv=8,
            s_q=4096,
            s_kv=4096,
            d_qk=128,
            d_v=128,
            dtype=_c.data_type.FP8_E4M3,
            dtype_o=_c.data_type.BFLOAT16,
            is_fp8=True,
            causal=True,
            device_cc=cc,
        )

    caps = {s.name: s.capabilities for s in engines.ENGINE_SPECS}
    sm100 = caps["sdpa_fwd_sm100_d128_fp8_multi_q"]
    sm107 = caps[engines.engine_name(arch="sm107", fp8=True)]

    # One head's K+V here is 4096 * 256 * 1 B = 1 MiB, under the SM100 d128 /
    # d64 rows' 8 MiB floor for LPT_L2's head grouping, so plain LPT leads there
    # (LPT_L2 stays the first autotune runner).  The Rubin row's d128 domain is
    # {NATURAL, LPT, LPT_L2} too, but h_q == h_kv: LPT_L2 has nothing to group,
    # and 1 x 8 x 16 tiles over 106 clusters is 1.2 waves, so the Rubin rule
    # leads with LPT as well.  Both rows keep every domain member in the ranking
    # (autotune), and neither proposes anything outside it.
    assert heuristics._sched_points(sm107, facts((10, 7))) == [SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL]
    assert heuristics._sched_points(sm100, facts((10, 0))) == [SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL]

    # Both d128 remap specializations template-LOAD (the decode is correct
    # since #1001 and bit-identical to NATURAL -- the Rubin e2e below).
    assert _load(rubin=True, sched_policy=SCHED_LPT).CFG.SCHEDULER_POLICY == SCHED_LPT
    assert _load(rubin=True, sched_policy=SCHED_LPT_L2).CFG.SCHEDULER_POLICY == SCHED_LPT_L2


@pytest.mark.cpu_only_test
def test_softmax_half_declines_by_row_domain():
    """The sdpa(softmax_precision=HALF) op attribute is a graph FACT: the sm100
    row declines it through its capability domain; the sm107 row admits it.
    Pure — facts pin the device."""
    import cudnn as _c
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd import engines

    def facts(cc, softmax_precision=None):
        return ga.SdpaGraphFacts(
            b=1,
            h_q=4,
            h_kv=4,
            s_q=256,
            s_kv=256,
            d_qk=128,
            d_v=128,
            dtype=_c.data_type.FP8_E4M3,
            dtype_o=_c.data_type.BFLOAT16,
            is_fp8=True,
            device_cc=cc,
            softmax_precision=softmax_precision,
        )

    caps = {s.name: s.capabilities for s in engines.ENGINE_SPECS}
    sm100 = caps["sdpa_fwd_sm100_d128_fp8_multi_q"]
    sm107 = caps["sdpa_fwd_sm107_d128_fp8_multi_q"]
    half = _c.data_type.HALF

    assert "softmax_precision" in engines.mismatch(sm100, facts((10, 0), half), None)
    assert engines.mismatch(sm107, facts((10, 7), half), None) is None
    # It is not a tuning knob: the knob vocabulary has no such axis.
    assert "softmax_precision" not in engines.SdpaFwdKnobs.__dataclass_fields__
    # And the rows keep their arch lanes regardless of the attribute.
    assert "on SM107" in engines.mismatch(sm107, facts((10, 0)), None)
    assert "SM100-106" in engines.mismatch(caps[engines.engine_name(fp8=True)], facts((10, 7)), None)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("rubin", [True, False], ids=["sm107", "sm100"])
def test_fp8_thd_leg_loads(rubin):
    """The write_thd_meta THD leg (issue #552) is baked into BOTH fp8 d128
    siblings: a THD specialization template-loads with the flag folded in and
    exports the envelope tile constant the adapter's plan-time grid derives
    from. End-to-end THD numerics ride test_sdpa_fwd_fp8_sm100.py on whichever
    SM10x part is present (Rubin included) through the same adapter."""
    mod = _load(rubin=rubin, thd_varlen=True, seq_kv_lens_present=True)
    assert mod.CFG.THD_VARLEN == 1
    assert mod.CFG.SEQ_KV_LENS_PRESENT == 1  # THD overloads the metadata buffer
    assert mod.CGA_TILE_M == mod.CFG.TILES_Q * mod.CFG.TILE_M * mod.CFG.CTA_MMA


@pytest.mark.cpu_only_test
def test_mxfp8_thd_leg_loads():
    """The FROST THD contract is baked into the Rubin d256 MXFP8 body: a THD specialization template-loads with the
    flag folded in, the metadata overload set, the persistent claim-counter grid declared (THD_PERSISTENT -- the
    adapter sizes the THD grid at min(envelope, resident) only for a module that declares it), the cga1 envelope tile
    constant the adapter's plan-time grid derives from, and the setup-launch / persistent-scheduler helpers imported --
    the static tell of the port.  The three other Rubin MXFP8 flavors keep the pre-upstream arm and the config declines
    them, typed, before a body is rendered (the row declines them first through thd_d_shapes; reaching the config's
    raise is an engine-row bug, not a user error).  End-to-end THD numerics ride test_sdpa_fwd_mxfp8_sm100.py's d256
    THD cells on Rubin through the same adapter."""
    from cudnn.sdpa.fwd.api_dsl import _load_sm100_kernel_module
    from cudnn.sdpa.fwd.config_sm107 import SM107_MXFP8_THD_SHAPES

    def load(flavor, cta_mma):
        params = TemplateParams(dtype_qkv=_E4M3, dtype_o=_BF16_OUT, cta_mma=cta_mma, thd_varlen=True, seq_kv_lens_present=True)
        return _load_sm100_kernel_module(flavor, params, fp8=True, pertensor=False, rubin=True)

    assert SM107_MXFP8_THD_SHAPES == frozenset({(256, 256)})
    mod = load((256, 256), cta_mma=1)  # THD runs at cga1 (effective_cgas keeps the d256 MXFP8 pair to the dense unsplit legs)
    assert "sm107" in mod.__name__ and "mxfp8" in mod.__name__
    assert mod.CFG.THD_VARLEN == 1
    assert mod.CFG.SEQ_KV_LENS_PRESENT == 1  # THD overloads the metadata buffer
    assert mod.CFG.CTA_MMA == 1
    assert mod.THD_PERSISTENT is True
    assert mod.CGA_TILE_M == mod.CFG.TILES_Q * mod.CFG.TILE_M * mod.CFG.CTA_MMA == 128  # the setup launch's cga_tile_m at cga1
    for name in ("scheduler_warp_loop_persistent", "THD_SETUP_THREADS", "tma_tensormap_acquire", "compile_prepared"):
        assert hasattr(mod, name), name
    for flavor, cta_mma in (((128, 128), 2), ((192, 128), 2), ((512, 512), 2)):
        with pytest.raises(ValueError, match="THD/varlen on the SM107 MXFP8 line is served by"):
            load(flavor, cta_mma=cta_mma)


@pytest.mark.cpu_only_test
def test_softmax_f16_module_derivation():
    """softmax_precision=HALF folds to the SM107 sibling's f16x2 exponent
    path (SOFTMAX_F16=1); the SM100 module refuses the flag outright."""
    from cudnn.sdpa.fwd.api_dsl import _load_sm100_kernel_module

    mod = _load_sm100_kernel_module(
        (128, 128),
        TemplateParams(dtype_qkv=_E4M3, dtype_o=_BF16_OUT, softmax_f16=True),
        fp8=True,
        pertensor=True,
        rubin=True,
    )
    assert "sm107" in mod.__name__
    assert mod.SOFTMAX_F16 == 1
    # Default stays the f32 exponent chain.
    assert _load(rubin=True).SOFTMAX_F16 == 0
    with pytest.raises(ValueError, match="softmax_f16"):
        _load_sm100_kernel_module(
            (128, 128),
            TemplateParams(dtype_qkv=_E4M3, dtype_o=_BF16_OUT, softmax_f16=True),
            fp8=True,
            pertensor=True,
            rubin=False,
        )


@pytest.mark.cpu_only_test
def test_softmax_f16_rejects_half_inputs():
    """Config-validator backstop: f16/bf16 inputs never run the f16x2
    softmax (their softmax is the f32 pipeline already)."""
    from cudnn.sdpa.fwd.config_sm100 import make_cfg_d128

    _FP16 = 3
    with pytest.raises(ValueError, match="softmax_f16"):
        make_cfg_d128(TemplateParams(dtype_qkv=_FP16, softmax_f16=True))


@pytest.mark.cpu_only_test
def test_softmax_precision_is_never_a_heuristic_axis():
    """HALF is numerics-changing, so it is not a tuning axis at all: the
    heuristics' knob vocabulary has no softmax field, and the only way to get
    the f16x2 arm is the sdpa(softmax_precision=HALF) op attribute, which a
    row admits or declines through its capability domain (never degraded)."""
    import cudnn as _c
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd import heuristics
    from cudnn.sdpa.fwd.engines import Capabilities, SdpaFwdKnobs, mismatch

    assert "softmax_precision" not in SdpaFwdKnobs.__dataclass_fields__
    assert not hasattr(heuristics, "_softmax_points")

    base = dict(
        b=1, h_q=4, h_kv=4, s_q=256, s_kv=256, d_qk=128, d_v=128, dtype=_c.data_type.FP8_E4M3, dtype_o=_c.data_type.BFLOAT16, is_fp8=True, device_cc=(10, 7)
    )
    lit = Capabilities(
        sm_lo=100, sm_hi=119, phase="prefill", d_shapes=frozenset({(128, 128)}), softmax_precisions=frozenset({_c.data_type.FLOAT, _c.data_type.HALF})
    )
    dark = Capabilities(sm_lo=100, sm_hi=119, phase="prefill", d_shapes=frozenset({(128, 128)}))
    # No request: every row runs its f32 pipeline, nothing to gate.
    for caps in (lit, dark):
        assert "softmax_precision" not in (mismatch(caps, ga.SdpaGraphFacts(**base), None) or "")
    # An explicit HALF request: honored by the row that carries the arm, declined by the one that does not.
    half = ga.SdpaGraphFacts(**base, softmax_precision=_c.data_type.HALF)
    # The row that carries the arm reaches the same verdict as for no request,
    # i.e. the softmax gate (which runs before every other gate) passed. Compared
    # with the no-request verdict rather than asserted None so the unit stays
    # device- and DSL-independent (the later gates need both).
    assert mismatch(lit, half, None) == mismatch(lit, ga.SdpaGraphFacts(**base), None)
    assert "softmax_precision" in mismatch(dark, half, None)


@requires_dsl
def test_softmax_precision_knob_gate():
    """Vocabulary and arch gate: unknown dtypes raise; HALF is declined
    everywhere except per-tensor FP8 on cc10.7; FLOAT is accepted on the
    per-tensor FP8 path (it is the pipeline that path already runs)."""
    import torch
    import cudnn as _c

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("needs an fp8-admitted SM10x part")

    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    B, H, S, D = 1, 1, 256, 128
    dev = "cuda"
    q8 = torch.zeros(B, H, S, D, device=dev, dtype=torch.float8_e4m3fn)
    o = torch.empty(B, H, S, D, device=dev, dtype=torch.bfloat16)
    lse = torch.empty(B, H, S, device=dev, dtype=torch.float32)

    def mk(precision):
        return SdpaFwdDslSm100(
            sample_q=q8, sample_k=q8, sample_v=q8, sample_o=o, sample_lse=lse, scale_softmax=0.1, pertensor_fp8=True, softmax_precision=precision
        )

    with pytest.raises(ValueError, match="softmax_precision"):
        mk(_c.data_type.BFLOAT16).check_support()

    assert mk(_c.data_type.FLOAT).check_support()  # the pipeline this path runs

    if torch.cuda.get_device_capability() == (10, 7):
        assert mk(_c.data_type.HALF).check_support()
    else:
        with pytest.raises(ValueError, match="HALF"):
            mk(_c.data_type.HALF).check_support()


@requires_dsl
def test_fp8_softmax_f16_e2e():
    """Rubin e2e: the f16x2 exponent path against the FLOAT run of the same
    problem — same kernel family, same quantized-P contract, so the two
    agree to fp8-quantization noise."""
    import torch
    import cudnn as _c

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("softmax_precision=HALF serves cc10.7 only")

    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    torch.manual_seed(0)
    B, H, S, D = 2, 4, 512, 128
    dev = "cuda"
    Q8, K8, V8 = ((torch.randn(B, H, S, D, device=dev) * 0.5).to(torch.float8_e4m3fn) for _ in range(3))
    lse = torch.empty(B, H, S, device=dev, dtype=torch.float32)
    outs = {}
    for precision in (_c.data_type.FLOAT, _c.data_type.HALF):
        out = torch.empty(B, H, S, D, device=dev, dtype=torch.bfloat16)
        api = SdpaFwdDslSm100(
            sample_q=Q8, sample_k=K8, sample_v=V8, sample_o=out, sample_lse=lse, scale_softmax=D**-0.5, pertensor_fp8=True, softmax_precision=precision
        )
        assert api.check_support()
        api.compile()
        workspace = torch.empty(api.scratch_workspace_bytes(), device=out.device, dtype=torch.uint8)
        api.execute(q_tensor=Q8, k_tensor=K8, v_tensor=V8, o_tensor=out, lse_tensor=lse, workspace=workspace)
        torch.cuda.synchronize()
        outs[precision] = out.float()

    ref = torch.softmax(Q8.float() @ K8.float().transpose(-1, -2) * D**-0.5, dim=-1) @ V8.float()
    for precision, out in outs.items():
        err = (out - ref).abs().max().item()
        assert err <= 0.1 * ref.abs().max().item(), f"{precision}: max err {err} vs fp32 reference"
    xerr = (outs[_c.data_type.HALF] - outs[_c.data_type.FLOAT]).abs().max().item()
    assert xerr <= 0.05 * ref.abs().max().item(), f"HALF-vs-FLOAT softmax divergence {xerr}"


def _fp8_d128_leading_tile_operands(b, hq, hkv, s_q, s_kv, d, *, seed=0):
    """Q / K / V drawn INSIDE the fp8 range (std 1.5 / 1.5 / 1.0) and bound with UNIT descales -- the operating point at which the
    per-tensor kernel's folded scale_log2 = attn_scale * log2 e overflows a finite mask sentinel to -inf at attn_scale 1 (the
    quantizer's amax / 448 descales keep it finite).  BSHD-physical storage under BHSD views; the float64 copies for the oracle."""
    import torch

    gen = torch.Generator(device="cuda").manual_seed(seed)

    def draw(h, s, std):
        x8 = (torch.randn(b, s, h, d, device="cuda", generator=gen) * std).to(torch.float8_e4m3fn).transpose(1, 2)
        return x8, x8.double()

    return draw(hq, s_q, 1.5), draw(hkv, s_kv, 1.5), draw(hkv, s_kv, 1.0)


def _fp8_d128_leading_tile_oracle(qd, kd, vd, *, scale, bottom_right, window_left, q_lens=None, kv_lens=None):
    """float64 softmax(scale * Q K^T) V and the natural-log LSE composing the kernel's mask: the causal diagonal (top-left, or
    bottom-right anchored at (q_len[b], kv_len[b])), a left window of ``window_left`` past keys riding it, and per-batch Q / KV
    padding.  Dead (row >= q_len[b]) and keyless rows come out as O = 0 / LSE = -inf."""
    import torch

    b, hq, s_q, _ = qd.shape
    hkv, s_kv = kd.shape[1], kd.shape[2]
    rep = hq // hkv
    logits = (qd @ kd.repeat_interleave(rep, 1).transpose(-1, -2)) * scale
    i = torch.arange(s_q, device=qd.device).view(1, 1, s_q, 1)
    j = torch.arange(s_kv, device=qd.device).view(1, 1, 1, s_kv)
    ql = (q_lens.to(torch.int64) if q_lens is not None else torch.full((b,), s_q, dtype=torch.int64, device=qd.device)).view(b, 1, 1, 1)
    kl = (kv_lens.to(torch.int64) if kv_lens is not None else torch.full((b,), s_kv, dtype=torch.int64, device=qd.device)).view(b, 1, 1, 1)
    diag = i + (kl - ql) if bottom_right else i
    masked = (i >= ql) | (j >= kl) | (j > diag) | (j < diag - window_left)
    logits = logits.masked_fill(masked, float("-inf"))
    lse = torch.logsumexp(logits, dim=-1)
    o = torch.softmax(logits, dim=-1).nan_to_num(0.0) @ vd.repeat_interleave(rep, 1)
    return o, lse


def _run_fp8_d128_leading_tile(q8, k8, v8, *, precision, scale, bottom_right, window_left, q_lens=None, kv_lens=None):
    """One launch of the per-tensor FP8 d128 kernel on cc 10.7 with unit descales; NaN-poisoned outputs; -> (O, LSE)."""
    import torch

    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, hq, s_q, _ = q8.shape
    d_v = v8.shape[-1]
    out = torch.full((b, s_q, hq, d_v), float("nan"), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    lse = torch.full((b, hq, s_q), float("nan"), device="cuda", dtype=torch.float32)
    api = SdpaFwdDslSm100(
        sample_q=q8,
        sample_k=k8,
        sample_v=v8,
        sample_o=out,
        sample_lse=lse,
        is_causal=True,
        causal_bottom_right=bottom_right,
        window_size_left=window_left,
        scale_softmax=scale,
        seq_kv_lens_present=kv_lens is not None,
        seq_q_lens_present=q_lens is not None,
        pertensor_fp8=True,
        softmax_precision=precision,
    )
    assert api.check_support()
    api.compile()
    assert api._k_mod.__file__.endswith("sm107/d128_fp8_multi_q/kernel.py"), api._k_mod.__file__
    unit = torch.ones(1, device="cuda", dtype=torch.float32)
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), device="cuda", dtype=torch.uint8)
    kw = dict(descale_q=unit, descale_k=unit, descale_v=unit, workspace=ws)
    if q_lens is not None:
        kw["seq_q_lens"] = q_lens
    if kv_lens is not None:
        kw["seq_kv_lens"] = kv_lens
    api.execute(q_tensor=q8, k_tensor=k8, v_tensor=v8, o_tensor=out, lse_tensor=lse, **kw)
    torch.cuda.synchronize()
    return out, lse


def _check_fp8_d128_leading_tile(out, lse, ref_o, ref_lse, *, tag):
    """Every O cell written and finite; LSE finite where the oracle's is and -inf exactly where it is; dead rows O = 0 exactly;
    live rows within 0.1 * max|ref| (bf16 O) and the LSE within 1e-4 natural (the Stats leg's exact f32 denominator)."""
    import torch

    assert torch.isfinite(out.float()).all(), f"{tag}: {int((~torch.isfinite(out.float())).sum())} non-finite / unwritten O cells"
    live = torch.isfinite(ref_lse)
    assert not torch.isnan(lse).any(), f"{tag}: unwritten LSE rows"
    assert torch.equal(torch.isneginf(lse), ~live), f"{tag}: LSE = -inf exactly on the dead rows, nowhere else"
    dead_rows = (~live).unsqueeze(-1).expand_as(out)
    assert (out[dead_rows] == 0).all(), f"{tag}: dead rows must be EXACTLY 0 (a select, not residue * 0)"
    scale = ref_o.abs().max().item()
    err = (out.double() - ref_o).abs().max().item()
    assert err <= 0.1 * scale, f"{tag}: O max err {err} vs oracle (scale {scale})"
    lse_err = (lse.double()[live] - ref_lse[live]).abs().max().item()
    assert lse_err <= 1e-4, f"{tag}: LSE max err {lse_err} vs oracle (natural log)"


@pytest.mark.parametrize("half_softmax", [False, True], ids=["f32-exp", "f16x2-exp"])
def test_fp8_d128_masked_leading_tile_keeps_rows_with_later_keys_finite(half_softmax):
    """Rubin e2e: a row whose FIRST KV tile is fully masked while a LATER tile holds its keys, on the per-tensor FP8 d128
    kernel -- top-left causal with a 34-key band at S = 256 (rows 161..255: no key in tile 0, their 34 keys in tile 1) under
    UNIT descales and attn_scale 1.  The kernel folds descale_q * descale_k into scale_log2, so here scale_log2 = log2 e > 1
    overflowed the scaled mask sentinel to -inf; taken as the running max it read -inf - (-inf) = NaN into P and into the
    Sigma denominator (with the quantizer's descales the same tile published P = 1 instead, wiped by the next live tile's
    alpha = 0 -- a multiply by zero).  The running-max step now keeps a tile that is dead ahead of the first live key out of
    the state (total_max kept, alpha = 1, P = 0): O and LSE finite and at the float64 oracle on both softmax arms."""
    import torch
    import cudnn as _c

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the sm107 FP8 kernels serve cc10.7 only")
    precision = _c.data_type.HALF if half_softmax else _c.data_type.FLOAT
    (q8, qd), (k8, kd), (v8, vd) = _fp8_d128_leading_tile_operands(1, 8, 2, 256, 256, 128)
    out, lse = _run_fp8_d128_leading_tile(q8, k8, v8, precision=precision, scale=1.0, bottom_right=False, window_left=33)
    ref_o, ref_lse = _fp8_d128_leading_tile_oracle(qd, kd, vd, scale=1.0, bottom_right=False, window_left=33)
    assert torch.isfinite(ref_lse).all(), "geometry: every row keeps 34 keys"
    _check_fp8_d128_leading_tile(out, lse, ref_o, ref_lse, tag=f"d128 fp8 leading tile half_softmax={half_softmax}")


@pytest.mark.parametrize("half_softmax", [False, True], ids=["f32-exp", "f16x2-exp"])
def test_fp8_d128_masked_leading_tile_bottom_right_padded_keeps_rows_with_later_keys_finite(half_softmax):
    """The padded bottom-right twin on the per-tensor FP8 d128 kernel: per-batch lengths Q 65 / KV 193 on a 256 x 256 problem,
    bottom-right causal (the diagonal 128 keys back) with a 34-key band at attn_scale 1 under unit descales -- rows 33..64 see
    KV tile 0 fully masked and their keys in tile 1, rows 0..32 keep keys in tile 0, rows 65..255 are padded (O = 0 and LSE =
    -inf through the dead-row select).  The fp64 oracle composes the same padding, diagonal and window."""
    import torch
    import cudnn as _c

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the sm107 FP8 kernels serve cc10.7 only")
    precision = _c.data_type.HALF if half_softmax else _c.data_type.FLOAT
    (q8, qd), (k8, kd), (v8, vd) = _fp8_d128_leading_tile_operands(1, 8, 2, 256, 256, 128, seed=1)
    q_lens = torch.tensor([65], dtype=torch.int32, device="cuda")
    kv_lens = torch.tensor([193], dtype=torch.int32, device="cuda")
    out, lse = _run_fp8_d128_leading_tile(q8, k8, v8, precision=precision, scale=1.0, bottom_right=True, window_left=33, q_lens=q_lens, kv_lens=kv_lens)
    ref_o, ref_lse = _fp8_d128_leading_tile_oracle(qd, kd, vd, scale=1.0, bottom_right=True, window_left=33, q_lens=q_lens, kv_lens=kv_lens)
    assert torch.isfinite(ref_lse[..., :65]).all() and torch.isneginf(ref_lse[..., 65:]).all(), "geometry: rows 0..64 have keys, the rest are padded"
    _check_fp8_d128_leading_tile(out, lse, ref_o, ref_lse, tag=f"d128 fp8 bottom-right padded leading tile half_softmax={half_softmax}")


@pytest.mark.cpu_only_test
def test_fp8_rows_serve_dense_envelope():
    """BOTH per-tensor FP8 rows (sm100 and sm107) serve the dense head-dim
    ENVELOPE of their kernel flavors (TMA zero-padding — exact in FP8;
    d % 16 at 1 byte/elem, and arch-independent since the descales are
    scalars). THD stays native-tile (the packed THD compile key carries no
    head-dim entries) and MXFP8 stays exact-native (d_pad_multiple=0)."""
    from cudnn.sdpa.fwd import engines

    caps = {s.name: s.capabilities for s in engines.ENGINE_SPECS}
    for arch in ("sm100", "sm107"):
        row = caps[engines.engine_name(arch=arch, fp8=True)]
        assert row.d_pad_multiple == 16, arch
    # Native D64 is dense-only; THD retains the four D128-and-larger flavors.
    rubin_fp8 = caps[engines.engine_name(arch="sm107", fp8=True)]
    assert rubin_fp8.thd_d_shapes == rubin_fp8.d_shapes - {(64, 64)}
    assert caps[engines.engine_name(fp8=True)].thd_d_shapes == frozenset({(128, 128), (192, 128), (256, 256), (512, 512)})

    # The row and the STANDALONE wrapper enforce the same fact at two places
    # (rule 8b'), so they now share ONE constant instead of two copies kept in
    # step by hand -- which is what failed when the row was widened first and a
    # d192 THD graph died with a bare NotImplementedError inside check_support.
    # Assert IDENTITY with the shared object, not equality with a literal: a
    # literal here would just be a third copy to drift.
    from cudnn.sdpa.fwd.api_dsl import _SM107_FP8_THD_SHAPES
    from cudnn.sdpa.fwd.config_sm107 import SM107_FP8_THD_SHAPES

    assert rubin_fp8.thd_d_shapes is SM107_FP8_THD_SHAPES
    assert _SM107_FP8_THD_SHAPES is SM107_FP8_THD_SHAPES
    # Every THD shape must also be a shape the row SERVES at all.
    assert SM107_FP8_THD_SHAPES <= rubin_fp8.d_shapes
    assert caps[engines.engine_name(arch="sm100", fp8=True)].thd_d_shapes == frozenset({(128, 128), (192, 128), (256, 256), (512, 512)})
    assert caps[engines.engine_name(mxfp8=True)].d_pad_multiple == 0


def _fp8_facts(**kw):
    import cudnn
    from cudnn.sdpa import graph_analyzer as ga

    base = dict(
        b=2,
        h_q=4,
        h_kv=4,
        s_q=384,
        s_kv=384,
        d_qk=80,
        d_v=80,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.BFLOAT16,
        is_fp8=True,
        device_cc=(10, 0),
    )
    base.update(kw)
    return ga.SdpaGraphFacts(**base)


@pytest.mark.cpu_only_test
def test_sm107_mxfp8_thd_shapes_match_the_row():
    """The Rubin MXFP8 row's THD shape set is ONE object with the standalone adapter's Rubin THD gate and
    the config constant (rule 8b'), the config's flavor-name twin spells the same shapes, and mismatch()
    ADMITS a THD graph exactly at those shapes while DECLINING every other native MXFP8 shape with the
    typed thd_d_shapes text -- iterating the row's own d_shapes rather than naming a literal, so a
    widening of either side alone is caught (the FP8 envelope-floor pin's lesson)."""
    import cudnn
    from cudnn.sdpa.fwd import engines
    from cudnn.sdpa.fwd.api_dsl import _SM107_MXFP8_THD_SHAPES
    from cudnn.sdpa.fwd.config_sm107 import _MXFP8_THD_FLAVORS, SM107_MXFP8_THD_SHAPES

    caps = {s.name: s.capabilities for s in engines.ENGINE_SPECS}
    rubin = engines.sm100_legacy_policy_spec(engines.engine_name(arch="sm107", mxfp8=True)).capabilities
    assert rubin.thd and rubin.cu_seq_len and rubin.thd_padded_stats
    assert rubin.thd_d_shapes is SM107_MXFP8_THD_SHAPES
    assert _SM107_MXFP8_THD_SHAPES is SM107_MXFP8_THD_SHAPES
    assert SM107_MXFP8_THD_SHAPES <= rubin.d_shapes
    # The config's flavor-name twin (what _validate_params declines by) names exactly the same shapes.
    assert {f"sm107 d{dq}{'' if dq == dv else f'xd{dv}'} mxfp8" for dq, dv in SM107_MXFP8_THD_SHAPES} == _MXFP8_THD_FLAVORS
    # Dense stays served everywhere; THD is admitted exactly at the served shapes and declined, typed, elsewhere.
    for dq, dv in sorted(rubin.d_shapes):
        dense = _fp8_facts(is_fp8=False, is_mxfp8=True, dtype=cudnn.data_type.FP8_E4M3, device_cc=(10, 7), d_qk=dq, d_v=dv)
        assert engines.mismatch(rubin, dense) is None, (dq, dv, engines.mismatch(rubin, dense))
        thd = _fp8_facts(is_fp8=False, is_mxfp8=True, dtype=cudnn.data_type.FP8_E4M3, device_cc=(10, 7), d_qk=dq, d_v=dv, thd=True)
        verdict = engines.mismatch(rubin, thd)
        if (dq, dv) in SM107_MXFP8_THD_SHAPES:
            assert verdict is None, (dq, dv, verdict)
        else:
            assert verdict is not None and "THD (ragged) rides the packed native-tile leg" in verdict, (dq, dv, verdict)
    # The SM100 row is untouched: THD on all four of its d >= 128 flavors.
    assert caps[engines.engine_name(mxfp8=True)].thd_d_shapes == frozenset({(128, 128), (192, 128), (256, 256), (512, 512)})


def _mxfp8_api(d=256, dv=None, *, h=8, h_kv=None, s=512, gate=False, **kw):
    """A d x dv block-scale MXFP8 SdpaFwdDslSm100 (the standalone wrapper) built from descriptors only."""
    import torch

    from cudnn.api_base import TensorDesc
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    dv = d if dv is None else dv
    h_kv = h if h_kv is None else h_kv

    def desc(shape, dtype, name):
        b, hh, ss, dd = shape
        stride = (ss * hh * dd, dd, hh * dd, 1)
        return TensorDesc(dtype=dtype, shape=shape, stride=stride, stride_order=TensorDesc._compute_stride_order(shape, stride), device="cuda", name=name)

    e4m3 = torch.float8_e4m3fn
    return SdpaFwdDslSm100(
        desc((1, h, s, d), e4m3, "q"),
        desc((1, h_kv, s, d), e4m3, "k"),
        desc((1, h_kv, s, dv), e4m3, "v"),
        desc((1, h, s, dv), torch.bfloat16, "o"),
        None,
        pertensor_fp8=False,
        dtype_o=torch.bfloat16,
        sample_gate=desc((1, h, s, dv), torch.bfloat16, "gate") if gate else None,
        **kw,
    )


def test_sm107_mxfp8_thd_check_support_declines_typed(monkeypatch):
    """Standalone twin of the Rubin MXFP8 row's THD claims (rule 8b'), on a fake cc 10.7 device: THD is ADMITTED at
    (256, 256) -- the per-batch lengths form and the cu_seqlens form -- and DECLINED, typed, at the three MXFP8 shapes
    whose body keeps the pre-upstream THD arm, and at (256, 256) when combined with split-KV, PackGQA or the fused
    epilogue gate: each a NotImplementedError out of check_support(), never a bare TypeError out of compile().  The
    dense twins at (256, 256) stay admitted."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 7))
    assert _mxfp8_api(thd=True).check_support()
    assert _mxfp8_api(thd=True, cu_seq_q_lens=True, cu_seq_kv_lens=True).check_support()
    for d, dv in ((128, 128), (192, 128), (512, 512)):
        with pytest.raises(NotImplementedError, match=r"THD/varlen on the Rubin \(SM107\) line") as exc:
            _mxfp8_api(d, dv, thd=True).check_support()
        assert "MXFP8 [(256, 256)]" in str(exc.value) and f"got (D_QK={d}, D_V={dv}) on the MXFP8 path" in str(exc.value)
    with pytest.raises(NotImplementedError, match="split_kv > 1"):
        _mxfp8_api(thd=True, split_kv=2).check_support()
    with pytest.raises(NotImplementedError, match="PackGQA"):
        _mxfp8_api(thd=True, h_kv=2, pack_gqa=True).check_support()
    # THD x gate: served on the f16/bf16 d256 prefill (its host maps G in the packed form Q / O take); the MXFP8 THD
    # body has no THD gate descriptor and is declined BY NAME -- the former "dense-only" decline is inverted, not
    # deleted, and the cell pins the same token the fwd suite's inverted THD x gate cell pins.
    with pytest.raises(NotImplementedError, match="quantized .* THD bodies"):
        _mxfp8_api(thd=True, gate=True).check_support()
    assert _mxfp8_api().check_support()
    assert _mxfp8_api(gate=True).check_support()


@pytest.mark.cpu_only_test
def test_sm107_standalone_adapter_lowers_the_owner_geometry(monkeypatch):
    """The standalone wrapper lowers what the graph owners record (rule 8b'), on a fake cc 10.7 device: MXFP8 D64 (20565)
    defaults to and accepts only two CTAs and admits the pre-folded scale; per-tensor FP8 paged D192/V128 (20561) runs the
    D128-family body at its D192 flavor, two CTAs only."""
    import dataclasses

    import torch
    from cudnn.frost import buffers
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100, _sm100_kernel_choice, supported_cgas_for
    from cudnn.sdpa.fwd.kernels.sm107.d128_fp8_multi_q.config import make_cfg_d192_paged
    from test_sdpa_fwd_dsl_sm107 import _desc, _fake_cc

    _fake_cc(monkeypatch, (10, 7))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)

    assert supported_cgas_for((64, 64), fp8=True, device_cc=(10, 7), pertensor=False) == (2,)
    for prefolded in (False, True):
        api = _mxfp8_api(64, softmax_scale_prefolded=prefolded)
        assert api.check_support()
        assert api.template_params().cta_mma == 2
    with pytest.raises(ValueError, match="cga"):
        _mxfp8_api(64, cga=1).check_support()

    e4m3 = torch.float8_e4m3fn
    pool = _desc((64, 2, 16, 192), e4m3, "k")

    def paged(cga, window=None):
        return SdpaFwdDslSm100(
            _desc((2, 8, 4, 192), e4m3, "q"),
            pool,
            dataclasses.replace(pool, shape=(64, 2, 16, 128), stride=(16 * 2 * 128, 128, 2 * 128, 1), name="v"),
            _desc((2, 8, 4, 128), torch.bfloat16, "o"),
            None,
            is_causal=True,
            causal_bottom_right=True,
            seq_kv_lens_present=True,
            paged_page_size=16,
            paged_max_seq_len_kv=512,
            window_size_left=window,
            pertensor_fp8=True,
            dtype_o=torch.bfloat16,
            cga=cga,
        )

    for cga, window in ((None, None), (None, 127), (2, 127)):
        api = paged(cga, window)
        assert api.check_support()
        filename, params, _ = _sm100_kernel_choice((192, 128), api.template_params(), fp8=True, pertensor=True, rubin=True)
        assert filename == "sm107/d128_fp8_multi_q/kernel.py"
        assert (params.d_flavor, params.cta_mma, params.paged_kv) == (192, 2, True)
        cfg, _ = make_cfg_d192_paged(params)
        assert (cfg.TILE_K, cfg.TILE_O) == (192, 128)
    with pytest.raises(ValueError, match="cga"):
        paged(1).check_support()


@pytest.mark.host_only(107)
def test_sm107_standalone_adapter_compiles_the_owner_body():
    """compile() on cc 10.7, with no graph selection injected, builds the bodies the owners lower: MXFP8 D64 at two CTAs with the
    pre-folded scale traced, and per-tensor FP8 paged D192/V128 on the D128-family file at its D192 flavor."""
    import dataclasses

    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the SM107 bodies compile on cc 10.7 only")
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100
    from test_sdpa_fwd_dsl_sm107 import _desc

    api = _mxfp8_api(64, softmax_scale_prefolded=True)
    assert api.check_support()
    api.compile()
    assert api._k_mod.__file__.endswith("sm107/d128_mxfp8_multi_q/kernel.py"), api._k_mod.__file__
    assert (api._k_mod.CFG.TILE_K, api._k_mod.CFG.CTA_MMA, api._k_mod.SCALE_PREFOLDED) == (64, 2, 1)

    e4m3 = torch.float8_e4m3fn
    pool = _desc((64, 2, 16, 192), e4m3, "k")
    api = SdpaFwdDslSm100(
        _desc((2, 8, 4, 192), e4m3, "q"),
        pool,
        dataclasses.replace(pool, shape=(64, 2, 16, 128), stride=(16 * 2 * 128, 128, 2 * 128, 1), name="v"),
        _desc((2, 8, 4, 128), torch.bfloat16, "o"),
        None,
        is_causal=True,
        causal_bottom_right=True,
        seq_kv_lens_present=True,
        paged_page_size=16,
        paged_max_seq_len_kv=512,
        pertensor_fp8=True,
        dtype_o=torch.bfloat16,
    )
    assert api.check_support()
    api.compile()
    assert api._k_mod.__file__.endswith("sm107/d128_fp8_multi_q/kernel.py"), api._k_mod.__file__
    assert (api._k_mod.CFG.TILE_K, api._k_mod.CFG.TILE_O, api._k_mod.CFG.CTA_MMA, api._k_mod.CFG.PAGED_KV) == (192, 128, 2, 1)


@pytest.mark.cpu_only_test
def test_fp8_envelope_mismatch_rules():
    """Honest eligibility for the fp8 envelope: mismatch() admits dense d80 on
    the d128 rows of both arch lines, enforces d % 16, and keeps THD
    native-tile — no plan may enter the ranked list only to die at build in
    the adapter."""
    from cudnn.sdpa.fwd import engines

    caps = {s.name: s.capabilities for s in engines.ENGINE_SPECS}
    sm100 = caps[engines.engine_name(fp8=True)]
    d192 = caps["sdpa_fwd_sm100_d192_fp8_multi_q"]
    small = caps["sdpa_fwd_sm100_d128_fp8_multi_q"]
    d256 = caps["sdpa_fwd_sm100_d256_fp8_single_q"]
    d512 = caps["sdpa_fwd_sm100_d512_fp8_role_split"]
    assert engines.mismatch(small, _fp8_facts()) is None
    assert engines.mismatch(small, _fp8_facts(d_qk=96, d_v=64)) is None
    # D192 and D256 serve their aligned dense head envelopes.
    assert engines.mismatch(d192, _fp8_facts(d_qk=192, d_v=128)) is None
    assert "owned by" in engines.mismatch(sm100, _fp8_facts(d_qk=192, d_v=128))
    assert engines.mismatch(d256, _fp8_facts(d_qk=256, d_v=256)) is None
    for dq, dv in ((16, 144), (224, 16), (160, 160), (224, 208)):
        for arch, cc in (("sm100", (10, 0)), ("sm107", (10, 7))):
            row = caps[f"sdpa_fwd_{arch}_d256_fp8_single_q"]
            facts = _fp8_facts(device_cc=cc, d_qk=dq, d_v=dv)
            assert engines.mismatch(row, facts) is None, (arch, dq, dv)
            assert engines._selected_d_shape(row, facts) == (256, 256)
    for dq, dv in ((160, 96), (176, 128), (192, 96)):
        assert engines.mismatch(d192, _fp8_facts(d_qk=dq, d_v=dv)) is None
    assert engines._selected_d_shape(sm100, _fp8_facts(d_qk=192, d_v=128)) == (192, 128)
    assert engines._selected_d_shape(sm100, _fp8_facts(d_qk=256, d_v=256)) == (256, 256)
    assert "no kernel-flavor envelope" in engines.mismatch(sm100, _fp8_facts(d_qk=272, d_v=256))
    assert engines.mismatch(small, _fp8_facts(d_qk=88, d_v=88)) is not None
    assert "dense-only" in engines.mismatch(small, _fp8_facts(thd=True, padded=True))
    assert engines.mismatch(small, _fp8_facts(d_qk=128, d_v=128, thd=True, padded=True)) is None
    for d in (64, 128):
        assert "owned by" in engines.mismatch(sm100, _fp8_facts(d_qk=d, d_v=d))
    # SM100 carries THD at each native per-tensor FP8 shape.
    assert engines.mismatch(d192, _fp8_facts(d_qk=192, d_v=128, thd=True, padded=True)) is None
    assert engines.mismatch(d256, _fp8_facts(d_qk=256, d_v=256)) is None
    assert engines.mismatch(d256, _fp8_facts(d_qk=256, d_v=256, thd=True, padded=True)) is None
    # d512 is a NATIVE shape (accepted exactly, dense and THD) and serves the
    # (256, 512] envelope band on BOTH head dims -- at most 2x zero-padding.
    assert engines.mismatch(d512, _fp8_facts(d_qk=512, d_v=512)) is None
    assert engines.mismatch(d512, _fp8_facts(d_qk=512, d_v=512, thd=True, padded=True)) is None
    for d in (256, 512):
        assert "owned by" in engines.mismatch(sm100, _fp8_facts(d_qk=d, d_v=d))
    assert engines.mismatch(d512, _fp8_facts(d_qk=384, d_v=448)) is None
    assert engines.mismatch(d512, _fp8_facts(d_qk=464, d_v=368)) is None
    assert engines.mismatch(d512, _fp8_facts(d_qk=272, d_v=272)) is None
    # Straddling the d512 floor declines rather than routing onto that kernel.
    assert "no kernel-flavor envelope" in engines.mismatch(sm100, _fp8_facts(d_qk=512, d_v=256))
    assert "no kernel-flavor envelope" in engines.mismatch(sm100, _fp8_facts(d_qk=384, d_v=128))
    # THD stays native-tile: the (256, 512] envelope band is dense-only.
    assert "dense-only" in engines.mismatch(d512, _fp8_facts(d_qk=384, d_v=448, thd=True, padded=True))
    # d % 16 still applies inside the band (TMA 16-byte global-stride rule).
    assert engines.mismatch(d512, _fp8_facts(d_qk=392, d_v=392)) is not None
    # The Rubin row serves the same dense envelope (the ViT d=72-in-80 case).
    sm107 = caps[engines.engine_name(arch="sm107", fp8=True)]
    native_small = caps["sdpa_fwd_sm107_d128_fp8_multi_q"]
    assert engines.mismatch(native_small, _fp8_facts(device_cc=(10, 7))) is None
    # Native SM107 serves the same aligned dense D192 envelope.
    native192 = caps["sdpa_fwd_sm107_d192_fp8_multi_q"]
    assert engines.mismatch(native192, _fp8_facts(device_cc=(10, 7), d_qk=192, d_v=128)) is None
    assert "owned by" in engines.mismatch(sm107, _fp8_facts(device_cc=(10, 7), d_qk=192, d_v=128))
    assert engines._selected_d_shape(sm107, _fp8_facts(device_cc=(10, 7), d_qk=192, d_v=128)) == (192, 128)
    for dq, dv in ((160, 96), (176, 128), (192, 96)):
        assert engines.mismatch(native192, _fp8_facts(device_cc=(10, 7), d_qk=dq, d_v=dv)) is None, (dq, dv)
    assert "dense-only" in engines.mismatch(native_small, _fp8_facts(device_cc=(10, 7), thd=True, padded=True))
    # INVERTED: the Rubin line gained a d512 per-tensor FP8 kernel, so the
    # native d512 shape is now SERVED rather than declined, and the (256, 512]
    # floor applies here exactly as on the SM100 row.
    native512 = caps["sdpa_fwd_sm107_d512_fp8_role_split"]
    assert engines.mismatch(native512, _fp8_facts(device_cc=(10, 7), d_qk=512, d_v=512)) is None
    assert "owned by" in engines.mismatch(sm107, _fp8_facts(device_cc=(10, 7), d_qk=512, d_v=512))
    assert engines.mismatch(native512, _fp8_facts(device_cc=(10, 7), d_qk=384, d_v=448)) is None
    # ...and straddling the floor declines on BOTH rows, identically.
    assert "no kernel-flavor envelope" in engines.mismatch(sm107, _fp8_facts(device_cc=(10, 7), d_qk=512, d_v=256))
    assert "no kernel-flavor envelope" in engines.mismatch(sm100, _fp8_facts(d_qk=512, d_v=256))


# --- KV split on Rubin -------------------------------------------------------


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("pertensor", [True, False], ids=["fp8", "mxfp8"])
def test_sm107_quantized_d512_o_store_levers(pertensor):
    """The quantized d512 kernels stream their O TMA store per published chunk and pipeline the epilogue's TMEM readout behind
    two bool module constants, ``O_STORE_STREAM`` / ``O_EPI_PIPELINE`` (both shipped True; either False is develop's form), through
    the library op ``tile_dsl.tma.tma_store_subtile`` and the shared ``o_epilogue_convert_store`` -- no in-file copy of either.
    The full source + SASS pins live in test_sdpa_fwd_dsl_sm107.py (test_sm107_d512_o_store_*); this row keeps the fp8 suite's
    d512 coverage honest about the levers its kernels carry."""
    from cudnn.sdpa.fwd.api_dsl import _load_sm100_kernel_module

    mod = _load_sm100_kernel_module((512, 512), TemplateParams(dtype_qkv=_E4M3, dtype_o=_E4M3, cta_mma=2), fp8=True, pertensor=pertensor, rubin=True)
    assert "sm107" in mod.__name__ and "d512" in mod.__name__
    assert mod.O_STORE_STREAM is True and mod.O_EPI_PIPELINE is True
    with open(mod.__file__, encoding="utf-8") as fh:
        code = "\n".join(ln for ln in fh.read().splitlines() if not ln.lstrip().startswith("#"))
    assert code.count("O_STORE_STREAM: bool = ") == 1 and code.count("O_EPI_PIPELINE: bool = ") == 1
    assert "tma_store_subtile(" in code and "o_epilogue_convert_store(" in code
    assert "def _tma_store_subtile" not in code and "def _o_epi_convert_store" not in code
    # fp8 O: an O block is 64 fp32 registers, so the pipelined batch must be ONE block (2 = 256 live registers = spills)
    assert "O_EPI_LD_BATCH_FP32 = 64" in code and re.search(r"max\(\s*1,\s*O_EPI_LD_BATCH_FP32 // O_EPI_BLOCK_SIZE\s*\)", code)


@pytest.mark.cpu_only_test
def test_sm107_split_is_wired_only_for_supported_flavors():
    """Config and engine admission agree on the flavors with FP32 partials."""
    from cudnn.sdpa.fwd import config_sm107 as cfg

    def tp(**kw):
        return cfg.TemplateParams(split_kv=4, **kw)

    # The wired cell builds.
    cfg.make_cfg_d128(tp(dtype_qkv=_E4M3, dtype_o=_BF16_OUT))
    cfg.make_cfg_d192(tp(dtype_qkv=_E4M3, dtype_o=_BF16_OUT))
    cfg.make_cfg_d256(tp(dtype_qkv=_E4M3, dtype_o=_BF16_OUT))
    cfg.make_cfg_d128(tp(dtype_qkv=_BF16_OUT, dtype_o=_BF16_OUT))
    cfg.make_cfg_d192(tp(dtype_qkv=_BF16_OUT, dtype_o=_BF16_OUT))
    cfg.make_cfg_d256(tp(dtype_qkv=_BF16_OUT, dtype_o=_BF16_OUT))
    cfg.make_cfg_d128_mxfp8(tp(dtype_qkv=_E4M3, dtype_o=_BF16_OUT))

    cfg.make_cfg_d512(tp(dtype_qkv=_E4M3, dtype_o=_BF16_OUT))

    # Block-scaled Rubin cells still refuse split.
    unwired = [
        ("d192 mxfp8", cfg.make_cfg_d192_mxfp8, dict(dtype_qkv=_E4M3, dtype_o=_BF16_OUT)),
        ("d256 mxfp8", cfg.make_cfg_d256_mxfp8, dict(dtype_qkv=_E4M3, dtype_o=_BF16_OUT)),
    ]
    for name, make, params in unwired:
        with pytest.raises(ValueError, match="split_kv > 1 is not wired"):
            make(tp(**params))
        assert make(cfg.TemplateParams(**params)) is not None, f"{name}: unsplit must still build"


@pytest.mark.parametrize("mask,sq,skv", [("causal", 17, 385), ("bottom_right", 129, 2049), ("window", 513, 1025)])
def test_sm107_d192_split_masked_tails(mask, sq, skv):
    """Exercise dead splits, tail tiles and repeated scheduler waves against FP64."""
    import math

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 required")
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    torch.manual_seed(192107)
    b, h, hk, d, dv = 2, 16, 4, 192, 128
    q, k, v = [
        (torch.randn(b, seq, heads, dim, device="cuda") * 0.5).to(torch.float8_e4m3fn).transpose(1, 2)
        for seq, heads, dim in ((sq, h, d), (skv, hk, d), (skv, hk, dv))
    ]
    out = torch.empty((b, sq, h, dv), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    lse = torch.empty((b, h, sq), device="cuda")
    api = SdpaFwdDslSm100(
        sample_q=q,
        sample_k=k,
        sample_v=v,
        sample_o=out,
        sample_lse=lse,
        pertensor_fp8=True,
        pack_gqa=False,
        split_kv=8,
        cga=2,
        is_causal=True,
        causal_bottom_right=mask != "causal",
        window_size_left=255 if mask == "window" else None,
        scale_softmax=d**-0.5,
        stats_log2=True,
    )
    assert api.check_support()
    api.compile()
    ws = torch.empty(api.scratch_workspace_bytes(), device="cuda", dtype=torch.uint8)
    rows = torch.arange(sq, device="cuda")[:, None]
    cols = torch.arange(skv, device="cuda")[None, :]
    diagonal = rows + (skv - sq if mask != "causal" else 0)
    masked = cols > diagonal
    if mask == "window":
        masked = masked | (cols < diagonal - 255)
    for _ in range(2):
        q.copy_((torch.randn_like(q, dtype=torch.float32) * 0.5).to(q.dtype))
        ws.fill_(255)
        out.fill_(float("nan"))
        lse.fill_(float("nan"))
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=out, lse_tensor=lse, workspace=ws)
        scores = q.double() @ k.double().repeat_interleave(h // hk, dim=1).transpose(-1, -2) / math.sqrt(d)
        scores.masked_fill_(masked, -float("inf"))
        ref = scores.softmax(-1) @ v.double().repeat_interleave(h // hk, dim=1)
        # Use the existing FP8 split budget: P is quantized as well as Q/K/V.
        # The norm bound also rejects missing/zero output despite a small scale.
        torch.testing.assert_close(out.double(), ref, atol=0.05, rtol=0.03)
        assert (out.double() - ref).norm() / ref.norm() < 0.06
        torch.testing.assert_close(lse.double(), scores.logsumexp(-1) * math.log2(math.e), atol=2e-5, rtol=2e-5)


@pytest.mark.cpu_only_test
def test_sm107_block_scaled_o_is_wired_only_for_the_d128_kernels():
    """config_sm107 admits a block-scaled O (DTYPE_O 4 = NVFP4 / 5 = MXFP8 output)
    for the two Rubin kernels that carry the epilogue, prefill_d128_fp8 and
    prefill_d128_mxfp8, and refuses it for every sibling: the d192xd128 flavors
    share the d128 config FAMILY (and "sm107 d192xd128" contains "d128"), so the
    gate must key on the kernel the family builds, not on the flavor name."""
    from cudnn.sdpa.fwd import config_sm107 as cfg

    unwired = [
        ("d192xd128", cfg.make_cfg_d192),
        ("d192xd128 mxfp8", cfg.make_cfg_d192_mxfp8),
        ("d256", cfg.make_cfg_d256),
        ("d512", cfg.make_cfg_d512),
    ]
    for dtype_o in (4, 5):
        assert cfg.make_cfg_d128(cfg.TemplateParams(dtype_qkv=_E4M3, dtype_o=dtype_o)) is not None
        assert cfg.make_cfg_d128_mxfp8(cfg.TemplateParams(dtype_qkv=_E4M3, dtype_o=dtype_o)) is not None
        for name, make in unwired:
            with pytest.raises(ValueError, match="wired in the d128 kernels"):
                make(cfg.TemplateParams(dtype_qkv=_E4M3, dtype_o=dtype_o))
        # Half inputs never carry a block-scaled O, whichever kernel.
        with pytest.raises(ValueError, match="requires FP8 inputs"):
            cfg.make_cfg_d128(cfg.TemplateParams(dtype_qkv=_BF16_OUT, dtype_o=dtype_o))


def test_sm107_split_matches_unsplit_on_rubin():
    """End-to-end split numerics on cc10.7 silicon.

    The one executing test in this otherwise device-independent module: the
    SM107 kernel's split path -- and the fp32 partial store it now takes
    unconditionally -- has no other hardware coverage, since the split-KV suite
    is marked pre-Rubin."""
    import math

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("cc10.7 (Rubin) part required")

    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, h_q, s_q, s_kv, d, dev = 1, 8, 512, 8192, 128, "cuda"
    torch.manual_seed(0)

    def run(split):
        def mk(*sh):
            return (torch.randn(*sh, device=dev) * 0.5).to(torch.float8_e4m3fn)

        torch.manual_seed(0)
        q, k, v = mk(b, h_q, s_q, d), mk(b, 1, s_kv, d), mk(b, 1, s_kv, d)
        o = torch.zeros(b, h_q, s_q, d, device=dev, dtype=torch.float16)
        one = torch.ones(1, dtype=torch.float32, device=dev)
        api = SdpaFwdDslSm100(
            sample_q=q, sample_k=k, sample_v=v, sample_o=o, dtype_o=torch.float16, split_kv=split, pertensor_fp8=True, scale_softmax=1.0 / math.sqrt(d)
        )
        assert api.check_support()
        api.compile()
        wsb = api.scratch_workspace_bytes()
        ws = torch.empty(wsb, dtype=torch.uint8, device=dev) if wsb else None
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, workspace=ws, descale_q=one, descale_k=one, descale_v=one, scale_o=one)
        torch.cuda.synchronize()
        return api, o.float().clone(), (q, k, v)

    _, base, _ = run(1)
    for split in (2, 4, 8):
        api, got, (q, k, v) = run(split)
        assert api._fp32_partial_split(), "the Rubin split must take the fp32-partial path"
        assert not torch.isnan(got).any(), f"split={split}: NaN"
        qf = q.double()
        kf, vf = (t.double().repeat_interleave(h_q, dim=1) for t in (k, v))
        ref = torch.softmax(qf @ kf.transpose(-1, -2) / math.sqrt(d), dim=-1) @ vf
        assert (got.double() - ref).abs().max().item() <= 5e-2, f"split={split}: off the oracle"
        assert (got - base).abs().max().item() <= 5e-2, f"split={split}: diverges from unsplit"


@requires_dsl
@pytest.mark.parametrize("d_qk, d_v", [(256, 256), (192, 128), (128, 128)])
@pytest.mark.parametrize("causal, b, s", [(True, 2, 1000), (False, 1, 1024)])
def test_fp8_lpt_is_bit_identical_to_natural_on_the_claimed_flavors(d_qk, d_v, causal, b, s):
    """Rubin e2e for the FP8 (256, 256), (192, 128) and (128, 128) scheduler
    claims: the same quantized problem under EVERY policy the row claims for
    the flavor (LPT on all three; LPT_L2 on (192, 128) and (128, 128)) and under
    SCHED_NATURAL.  The scheduler only reorders whole (batch, head, q-tile)
    work items -- each tile's KV loop is unchanged -- so O must be
    BIT-IDENTICAL across the policies (measured 0.0 on every case), and all
    stay within the module's fp32 oracle bound.  S=1000 causal covers a KV
    tail; dense needs S % 128 == 0."""
    import torch
    import cudnn as _c

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the sm107 FP8 kernels serve cc10.7 only")
    from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_NATURAL
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd import engines
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    caps = {sp.name: sp.capabilities for sp in engines.ENGINE_SPECS}[engines.engine_name(arch="sm107", fp8=True)]
    facts = ga.SdpaGraphFacts(
        b=b,
        h_q=8,
        h_kv=2,
        s_q=s,
        s_kv=s,
        d_qk=d_qk,
        d_v=d_v,
        dtype=_c.data_type.FP8_E4M3,
        dtype_o=_c.data_type.BFLOAT16,
        is_fp8=True,
        causal=causal,
        device_cc=(10, 7),
    )
    policies = sorted(engines.effective_sched_policies(caps, facts))
    assert {SCHED_NATURAL, SCHED_LPT} <= set(policies), policies

    torch.manual_seed(0)
    hq, hkv = 8, 2
    dev = "cuda"
    fmax = 448.0

    def quant(x):
        dsc = (x.abs().amax().clamp_min(1e-8) / fmax).item()
        return (x / dsc).clamp(-fmax, fmax).to(torch.float8_e4m3fn), torch.full((1,), dsc, device=dev, dtype=torch.float32)

    q8, dq = quant(torch.randn(b, hq, s, d_qk, device=dev) * 0.5)
    k8, dk = quant(torch.randn(b, hkv, s, d_qk, device=dev) * 0.5)
    v8, dv = quant(torch.randn(b, hkv, s, d_v, device=dev) * 0.5)
    outs = {}
    for pol in policies:
        out = torch.full((b, hq, s, d_v), 1.5e30, device=dev, dtype=torch.bfloat16)  # sentinel: an unclaimed tile stays visible
        api = SdpaFwdDslSm100(
            sample_q=q8, sample_k=k8, sample_v=v8, sample_o=out, scale_softmax=d_qk**-0.5, is_causal=causal, pertensor_fp8=True, sched_policy=pol
        )
        assert api.check_support()
        api.compile()
        workspace = torch.empty(api.scratch_workspace_bytes(), device=out.device, dtype=torch.uint8)
        api.execute(q_tensor=q8, k_tensor=k8, v_tensor=v8, o_tensor=out, descale_q=dq, descale_k=dk, descale_v=dv, workspace=workspace)
        torch.cuda.synchronize()
        outs[pol] = out.clone()
    rep = hq // hkv
    qf, kf, vf = q8.float() * dq, (k8.float() * dk).repeat_interleave(rep, 1), (v8.float() * dv).repeat_interleave(rep, 1)
    logits = qf @ kf.transpose(-1, -2) * d_qk**-0.5
    if causal:
        logits = logits.masked_fill(~torch.tril(torch.ones(s, s, dtype=torch.bool, device=dev)), float("-inf"))
    ref = torch.softmax(logits, dim=-1) @ vf
    scale = ref.abs().max().item()
    for pol, out in outs.items():
        assert torch.isfinite(out).all(), f"policy {pol}: non-finite / unwritten cells"
        err = (out.float() - ref).abs().max().item()
        assert err <= 0.1 * scale, f"policy {pol}: max err {err} vs fp32 reference (scale {scale})"
    for pol in policies:
        if pol != SCHED_NATURAL:
            assert torch.equal(
                outs[pol], outs[SCHED_NATURAL]
            ), f"policy {pol} must be bit-identical to NATURAL -- a different tile walk, the same per-tile math"


@pytest.mark.parametrize("d_qk, d_v", [(128, 128), (192, 128)])
@pytest.mark.parametrize("causal", [False, True], ids=["dense", "causal"])
@pytest.mark.parametrize("half_softmax", [False, True], ids=["f32-exp", "f16x2-exp"])
def test_fp8_stats_is_the_exact_softmax_lse(d_qk, d_v, causal, half_softmax):
    """Rubin e2e: the PUBLISHED Stats is the fp32 log-sum-exp of the problem the
    kernel actually saw (cuDNN's definition -- its fp8 backward recomputes
    P = exp(S - Stats) from it), NOT the log of the fp8-QUANTIZED P sum that
    normalizes O.  The d128 / d192x128 fp8 kernels sum P in the MMA (Sigma,
    #580) for O; until 2026-09-15 that quantized sum also fed the LSE: max
    1.3e-2 / rms 2.9e-3 off the exact value on test_mhas_v2
    fp8_bwd_ragged test31 (212-SM dataset; native cuDNN: 2e-5), enough to flip
    one fp8 dS rounding in the native backward and lose a dK row.  No P scale
    fixes it (3 mantissa bits) -- only the fp32 register row-sum, which the
    stats-requested specialization now carries.  Two claims:
    (1) LSE within 1e-4 of the exact fp32 log-sum-exp (this would read >1e-3
        on most rows with the quantized sum);
    (2) O is BIT-IDENTICAL with and without Stats -- the row-sum only feeds the
        LSE, Sigma normalizes O in both specializations.
    The softmax_precision=HALF arm (f16x2 exponent, d128 and d192x128) holds the same
    bound: its Stats denominator is a separate fp32 exponent of the same
    arguments (summing its f16 P measured rms 3.6e-4 off the exact value --
    the f16 exp-argument rounding and MUFU EX2.F16x2's 2^-9.9 do not average
    out), while O keeps the f16x2 P."""
    import torch
    import cudnn as _c

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the sm107 FP8 kernels serve cc10.7 only")
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    precision = _c.data_type.HALF if half_softmax else _c.data_type.FLOAT

    torch.manual_seed(0)
    b, hq, hkv, s = 2, 8, 2, 1024
    dev = "cuda"
    fmax = 448.0

    def quant(x):
        dsc = (x.abs().amax().clamp_min(1e-8) / fmax).item()
        return (x / dsc).clamp(-fmax, fmax).to(torch.float8_e4m3fn), torch.full((1,), dsc, device=dev, dtype=torch.float32)

    q8, dq = quant(torch.randn(b, hq, s, d_qk, device=dev) * 0.5)
    k8, dk = quant(torch.randn(b, hkv, s, d_qk, device=dev) * 0.5)
    v8, dv = quant(torch.randn(b, hkv, s, d_v, device=dev) * 0.5)
    outs = {}
    lse = torch.full((b, hq, s), float("nan"), device=dev, dtype=torch.float32)
    for with_stats in (True, False):
        out = torch.full((b, hq, s, d_v), 1.5e30, device=dev, dtype=torch.bfloat16)
        api = SdpaFwdDslSm100(
            sample_q=q8,
            sample_k=k8,
            sample_v=v8,
            sample_o=out,
            sample_lse=lse if with_stats else None,
            scale_softmax=d_qk**-0.5,
            is_causal=causal,
            pertensor_fp8=True,
            softmax_precision=precision,
        )
        assert api.check_support()
        api.compile()
        workspace = torch.empty(api.scratch_workspace_bytes(), device=out.device, dtype=torch.uint8)
        api.execute(
            q_tensor=q8,
            k_tensor=k8,
            v_tensor=v8,
            o_tensor=out,
            lse_tensor=lse if with_stats else None,
            descale_q=dq,
            descale_k=dk,
            descale_v=dv,
            workspace=workspace,
        )
        torch.cuda.synchronize()
        outs[with_stats] = out.clone()
    assert torch.equal(outs[True], outs[False]), "O must not depend on whether Stats is requested (Sigma normalizes O in both specializations)"
    # The exact LSE of the problem the kernel saw: dequantized fp8 Q/K, fp64 logits.  fp64, not fp32: the
    # DLFW containers run fp32 matmul in TF32 (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1, and torch's own default
    # on Blackwell+), a ~3e-4 relative error per logit that a 1024-column log-sum-exp averages down to
    # ~2e-5 but a causal row with one valid column keeps whole -- 1.3e-4 on the sm107 CI lane, read as a
    # kernel failure (2026-09-15).  cf. fp8_ref.compute_ref's ``dtype`` note.
    rep = hq // hkv
    logits = (q8.double() * dq.double()) @ (k8.double() * dk.double()).repeat_interleave(rep, 1).transpose(-1, -2) * d_qk**-0.5
    if causal:
        logits = logits.masked_fill(~torch.tril(torch.ones(s, s, dtype=torch.bool, device=dev)), float("-inf"))
    lse_ref = torch.logsumexp(logits, dim=-1).float()
    assert torch.isfinite(lse).all(), "unwritten LSE rows"
    err = (lse - lse_ref).abs()
    assert (
        err.max().item() <= 1e-4
    ), f"Stats is not the exact log-sum-exp: max |dLSE| {err.max().item():.3e}, rms {err.pow(2).mean().sqrt().item():.3e} (quantized-sum LSE reads ~1e-3..1e-2)"


# ============================================================================

# Fused epilogue gate on the per-tensor FP8 d256 kernel (PR-A, 2026-09-15)
#
# ``sm107/d256_fp8_single_q/kernel.py`` carries O := O * sigmoid(G) behind
# ``TemplateParams.epilogue_gate`` with a bf16 G (``GATE_STORAGE_DTYPE``), and
# ``Amax_O`` became a COMPILE-TIME fact (``compile(has_amax=False)`` folds the
# |o| tree and the atomic out) and, when requested, is the amax of the UNGATED
# normalised O -- the sdpa node's output, which precedes the gate, so G cannot
# move it (the kernel folds |h| = |u/2| and doubles once per tile, exact).  The
# quantized O itself is the gated value.  The row-level claims are pinned in
# test_sdpa_fwd_dsl_sm107.py; this file carries the FP8-specific adapter
# declines (CPU) and the Rubin e2e behind them.
# ============================================================================


_D256 = (256, 256)
# The d256 O bound of the shared fp8 suite (test_sdpa_fwd_fp8_sm100._half_atol at
# d_v=256): the d256 cell computes exp2 with the degree-1/2 emulation on part of
# every tile, ~40 % of its P values sit one fp8 step off an exact-exp2 cast.
_D256_O_ATOL = 7.5e-2
# Amax_O is an in-kernel atomicMax over the fp32 pre-cast values (same bound as _check).
_AMAX_ATOL = 0.03
# "O is zero" bound for a G that drives sigmoid(G) to exactly 0: the kernel's
# h*tanh(g/2) + h saturates to 0 (tanh.approx returns -1 for |x| >> 9).  Amax_O is
# NOT bounded by it -- it is the UNGATED O's amax (~0.09 on the probe's data).
_AMAX_ZERO = 1e-3


def _load_d256(**params):
    from cudnn.sdpa.fwd.api_dsl import _load_sm100_kernel_module

    # cta_mma=1 is what the adapter pins for FP8 d256 (supported_cgas_for((256, 256), fp8=True) == (1,)); dtype_o overridable.
    tp = dict(dtype_qkv=_E4M3, dtype_o=_BF16_OUT, cta_mma=1)
    tp.update(params)
    return _load_sm100_kernel_module(_D256, TemplateParams(**tp), fp8=True, pertensor=True, rubin=True)


@pytest.mark.cpu_only_test
def test_fp8_d256_gate_module_is_a_separate_specialization():
    """The gate is a module-cache key on the FP8 d256 kernel too: gate-on is a
    DIFFERENT module (digest included) with CFG.EPILOGUE_GATE == 1 and the bf16
    gate storage the row's ``epilogue_gate_dtypes`` promises; gate-off is the
    module every pre-gate caller loads.  ``has_amax`` is a compile() kwarg, not
    a module knob: both specializations expose it."""
    import inspect

    off, on = _load_d256(), _load_d256(epilogue_gate=True)
    assert off is not on and off.FROST_SOURCE_DIGEST != on.FROST_SOURCE_DIGEST
    assert (off.CFG.EPILOGUE_GATE, on.CFG.EPILOGUE_GATE) == (0, 1)
    assert on.CFG.GATE_BPE == 2
    import cutlass

    assert on.GATE_STORAGE_DTYPE is cutlass.BFloat16, "the FP8 kernel stages a bf16 G (row: epilogue_gate_dtypes={BFLOAT16})"
    for mod in (off, on):
        params = inspect.signature(mod.compile_prepared).parameters
        assert "has_amax" in params and params["has_amax"].default is True
        assert "gate_stride" not in params
        assert "gate_strides" in inspect.signature(mod._host_prepared).parameters
        assert not hasattr(mod, "AMAX_O"), "Amax_O is a compile-time fact (has_amax), not a module knob"
    # The e4m3-O geometry must NOT leak into the gate's: with a 1-byte O the two
    # TMA walks differ (O: 2 subtiles of 128; bf16 G: 4 of 64).
    e4m3_out = _load_d256(epilogue_gate=True, dtype_o=_E4M3)
    assert e4m3_out.CFG.BPE_O == 1 and e4m3_out.CFG.GATE_BPE == 2
    assert e4m3_out._GG.tma_iters == 4 and e4m3_out._GG.tma_granu_elems == 64 and e4m3_out._GG.tx_bytes == 64 * 1024
    assert e4m3_out._GG == on._GG, "the gate geometry derives from GATE_BPE, never from O's byte width"


def _fp8_gate_api(*, dtype_o, gate_dtype, pertensor=True, **kw):
    """A d256 per-tensor-FP8 SdpaFwdDslSm100 built from descriptors only."""
    import torch

    from cudnn.api_base import TensorDesc
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    def desc(shape, dtype, name):
        b, h, s, d = shape
        stride = (s * h * d, d, h * d, 1)
        return TensorDesc(dtype=dtype, shape=shape, stride=stride, stride_order=TensorDesc._compute_stride_order(shape, stride), device="cuda", name=name)

    shape = (1, 8, 512, 256)
    q = desc(shape, torch.float8_e4m3fn, "q")
    api = SdpaFwdDslSm100(
        q,
        desc(shape, torch.float8_e4m3fn, "k"),
        desc(shape, torch.float8_e4m3fn, "v"),
        desc(shape, dtype_o, "o"),
        None,
        pertensor_fp8=pertensor,
        dtype_o=dtype_o,
        sample_gate=desc(shape, gate_dtype, "gate") if gate_dtype is not None else None,
        **kw,
    )
    return api


def test_fp8_gate_check_support_declines_typed(monkeypatch):
    """Standalone twin of the FP8 row's gate claims (rule 8b'): a bf16 G is
    accepted with every O dtype the row lists; a half-precision G and the Amax_O
    fold-out on the wrong path are typed declines; the MXFP8 path is admitted at
    d256 with a bf16 G (PR-B) and declines a half G like the per-tensor path."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 7))
    for dto in (torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2):
        api = _fp8_gate_api(dtype_o=dto, gate_dtype=torch.bfloat16)
        assert api.check_support(), dto
        assert api.template_params().epilogue_gate is True
        assert api.template_params().dtype_o == {torch.float16: 3, torch.bfloat16: 2, torch.float8_e4m3fn: 0, torch.float8_e5m2: 1}[dto]
    api = _fp8_gate_api(dtype_o=torch.bfloat16, gate_dtype=torch.bfloat16, has_amax_o=False)
    assert api.check_support() and api.has_amax_o is False
    assert _fp8_gate_api(dtype_o=torch.bfloat16, gate_dtype=None, has_amax_o=False).check_support(), "has_amax_o=False needs no gate"
    with pytest.raises(ValueError, match="GATE"):
        _fp8_gate_api(dtype_o=torch.bfloat16, gate_dtype=torch.float16).check_support()
    # MXFP8 (PR-B): the Rubin d256 block-scale kernel carries the same gate seams, so the
    # block-scale path is ADMITTED on the FP8 row's terms (cc 10.7, exactly (256, 256), bf16 G)
    # -- the mxfp8 row claims it (engines._sm107_mxfp8_spec epilogue_gate=True); a half G is
    # still the typed dtype decline, gate or no gate.
    api = _fp8_gate_api(dtype_o=torch.bfloat16, gate_dtype=torch.bfloat16, pertensor=False)
    assert api.check_support() and api.template_params().epilogue_gate is True
    with pytest.raises(ValueError, match="GATE"):
        _fp8_gate_api(dtype_o=torch.bfloat16, gate_dtype=torch.float16, pertensor=False).check_support()
    # The cga knob domain at (256, 256) FP8 is {1} and the gate does not widen it.
    with pytest.raises(ValueError, match="cga"):
        _fp8_gate_api(dtype_o=torch.bfloat16, gate_dtype=torch.bfloat16, cga=2).check_support()


# --- Rubin e2e ------------------------------------------------------------------


def _rubin_only():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the gated per-tensor FP8 d256 kernel serves cc10.7 only")


def _quant_e4m3(x, dev):
    import torch

    fmax = 448.0
    dsc = (x.abs().amax().clamp_min(1e-8) / fmax).item()
    return (x / dsc).clamp(-fmax, fmax).to(torch.float8_e4m3fn), torch.full((1,), dsc, device=dev, dtype=torch.float32)


def _fp8_gate_problem(b, hq, hkv, s, d, *, seed=0):
    """Quantized BSHD-physical Q/K/V (+ descales), a bf16 gate, and the fp32 dequantized operands."""
    import torch

    torch.manual_seed(seed)
    dev = "cuda"
    q8, dq = _quant_e4m3(torch.randn(b, s, hq, d, device=dev) * 0.5, dev)
    k8, dk = _quant_e4m3(torch.randn(b, s, hkv, d, device=dev) * 0.5, dev)
    v8, dv = _quant_e4m3(torch.randn(b, s, hkv, d, device=dev) * 0.5, dev)
    gate = (torch.randn(b, s, hq, d, device=dev) * 2.0).to(torch.bfloat16).transpose(1, 2)
    q8, k8, v8 = q8.transpose(1, 2), k8.transpose(1, 2), v8.transpose(1, 2)
    deq = (q8.float() * dq, k8.float() * dk, v8.float() * dv)
    return q8, k8, v8, (dq, dk, dv), gate, deq


def _fp8_gate_reference(deq, gate, *, causal, scale):
    """softmax(QK^T)V on the dequantized operands, times sigmoid(gate) when a gate is given (None = ungated)."""
    import torch

    qf, kf, vf = deq
    rep = qf.shape[1] // kf.shape[1]
    logits = qf @ kf.repeat_interleave(rep, 1).transpose(-1, -2) * scale
    if causal:
        s = qf.shape[2]
        logits = logits.masked_fill(~torch.tril(torch.ones(s, s, dtype=torch.bool, device=qf.device)), float("-inf"))
    o = torch.softmax(logits, dim=-1) @ vf.repeat_interleave(rep, 1)
    return o * torch.sigmoid(gate.float()) if gate is not None else o


def _run_fp8_gated(q8, k8, v8, descales, gate, *, dtype_o, causal, sched_policy=None, has_amax_o=True, amax_o=None, gate_on=True):
    """Build, compile, launch TWICE (two-launch trick), sentinel-check; return (api, O)."""
    import torch

    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, hq, s, d = q8.shape
    # Sentinel: e4m3 SATURATES 1.5e30 to 448 (its max finite), bf16 holds ~1.4954e30 -- neither is NaN,
    # so an unwritten cell is caught by comparing against the CAST value, not by isfinite.
    out = torch.full((b, s, hq, d), 1.5e30, device=q8.device, dtype=torch.float32).to(dtype_o).transpose(1, 2)
    sentinel = out[0, 0, 0, 0].float().item()
    api = SdpaFwdDslSm100(
        q8,
        k8,
        v8,
        out,
        None,
        is_causal=causal,
        scale_softmax=d**-0.5,
        pertensor_fp8=True,
        dtype_o=dtype_o,
        sched_policy=sched_policy,
        has_amax_o=has_amax_o,
        **({"sample_gate": gate} if gate_on else {}),
    )
    assert api.check_support()
    api.compile()
    dq, dk, dv = descales
    size = api.scratch_workspace_bytes()
    workspace = torch.empty(size, dtype=torch.uint8, device=q8.device) if size else None
    kw = dict(descale_q=dq, descale_k=dk, descale_v=dv, workspace=workspace)
    if gate_on:
        kw["gate"] = gate
    if amax_o is not None:
        kw["amax_o"] = amax_o
    api.execute(q8, k8, v8, out, **kw)
    torch.cuda.synchronize()
    first = out.clone()
    api.execute(q8, k8, v8, out, **kw)
    torch.cuda.synchronize()
    assert torch.equal(out, first), "two-launch delta on O: a first-launch race"
    assert torch.isfinite(out.float()).all() and not (out.float() == sentinel).any(), "unwritten (sentinel) or non-finite O cells"
    return api, out


@pytest.mark.parametrize("out_key", ["bf16", "e4m3"])
def test_fp8_d256_gate_matches_the_e4m3_oracle(out_key):
    """Rubin e2e for the FP8 row's gate claim: e4m3 in, bf16 AND e4m3 out, a
    bf16 G; O == softmax(QK^T)V * sigmoid(G) on the DEQUANTIZED operands within
    the shared d256 bound (plus the O-quantization floor for an fp8 O), and
    NATURAL / LPT -- both claimed at (256, 256) -- are BITWISE identical."""
    import torch

    from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_NATURAL

    _rubin_only()
    dtype_o = {"bf16": torch.bfloat16, "e4m3": torch.float8_e4m3fn}[out_key]
    b, hq, hkv, s, d = 2, 8, 2, 512, 256
    q8, k8, v8, descales, gate, deq = _fp8_gate_problem(b, hq, hkv, s, d)
    _, out_nat = _run_fp8_gated(q8, k8, v8, descales, gate, dtype_o=dtype_o, causal=True, sched_policy=SCHED_NATURAL)
    _, out_lpt = _run_fp8_gated(q8, k8, v8, descales, gate, dtype_o=dtype_o, causal=True, sched_policy=SCHED_LPT)
    assert torch.equal(out_lpt, out_nat), "LPT must be bit-identical to NATURAL -- a different tile walk, the same per-tile math"
    ref = _fp8_gate_reference(deq, gate, causal=True, scale=d**-0.5)
    atol = _D256_O_ATOL
    if dtype_o == torch.float8_e4m3fn:
        atol = max(atol, 3.0 * (ref - ref.to(dtype_o).float()).abs().max().item())
    diff = (out_nat.float() - ref).abs().max().item()
    assert diff <= atol, f"max|O-ref|={diff:.4f} > {atol:.4f}"


def test_fp8_d256_has_amax_false_is_bitwise_and_writes_nothing():
    """``has_amax_o=False`` folds the |o| tree and the atomic OUT of the kernel
    (+4-7 % on this row): O is BITWISE the has_amax=True O, the specialization
    accepts no ``amax_o`` at execute (typed), and the legacy specialization's
    slot is written -- so a caller can tell the two apart by contract, never by
    a silently unwritten buffer."""
    import torch

    _rubin_only()
    b, hq, hkv, s, d = 1, 8, 2, 512, 256
    q8, k8, v8, descales, gate, deq = _fp8_gate_problem(b, hq, hkv, s, d)
    slot = torch.full((1,), -1.0, device="cuda", dtype=torch.float32)
    api_on, out_on = _run_fp8_gated(q8, k8, v8, descales, gate, dtype_o=torch.bfloat16, causal=True, has_amax_o=True, amax_o=slot)
    assert api_on.has_amax_o is True and slot.item() >= 0.0, "the legacy specialization writes the requested Amax_O"
    api_off, out_off = _run_fp8_gated(q8, k8, v8, descales, gate, dtype_o=torch.bfloat16, causal=True, has_amax_o=False)
    assert api_off.has_amax_o is False
    assert torch.equal(out_on, out_off), "folding Amax_O out must not touch O"
    untouched = torch.full((1,), -1.0, device="cuda", dtype=torch.float32)
    dq, dk, dv = descales
    with pytest.raises(ValueError, match="has_amax_o"):
        api_off.execute(q8, k8, v8, out_off, descale_q=dq, descale_k=dk, descale_v=dv, gate=gate, amax_o=untouched)
    assert untouched.item() == -1.0
    # The two are different kernel specializations (has_amax is a compile() kwarg), not a runtime branch.
    import inspect

    assert "has_amax" in inspect.signature(api_off._k_mod.compile_prepared).parameters


def test_fp8_d256_amax_is_the_pre_gate_value():
    """``Amax_O`` is an output of the sdpa NODE, which on the graph PRECEDES the
    sigmoid/mul tail: it must be the amax of the UNGATED, dead-row-selected fp32
    O in scale_o units (scale_o = 1 here) and independent of G, while the
    quantized O itself IS the gated value.  A random G cannot tell the two
    apart (the top |O| cells carry sigmoid(G) ~ 1, so the gated and un-gated
    amax differ by ~0.005 -- inside the 0.03 bound), so the discrimination is
    STRUCTURAL: G = -1e4 (sigmoid == 0) zeroes O yet must leave Amax_O at the
    un-gated ~0.09 (a gated-value reduction reports ~0); G = +1e4 (sigmoid == 1)
    reproduces it; and all three gated runs equal the UNGATED specialization's
    Amax_O bit-for-bit (the kernel folds |h| = |u/2| and doubles once per tile,
    exact in fp32).  The random-G run also pins O against the gated reference."""
    import torch

    _rubin_only()
    b, hq, hkv, s, d = 2, 8, 2, 512, 256
    q8, k8, v8, descales, gate, deq = _fp8_gate_problem(b, hq, hkv, s, d)
    ungated_ref = _fp8_gate_reference(deq, None, causal=False, scale=d**-0.5)
    ungated_amax = ungated_ref.abs().max().item()
    assert ungated_amax > 2 * _AMAX_ATOL, f"un-gated amax {ungated_amax:.4f} too small to be told from zero -- reshape the probe"

    def _amax(g, *, gate_on=True):
        slot = torch.full((1,), -1.0, device="cuda", dtype=torch.float32)  # -1 so "written" is visible even when the amax is 0
        _, out = _run_fp8_gated(q8, k8, v8, descales, g, dtype_o=torch.bfloat16, causal=False, amax_o=slot, gate_on=gate_on)
        return slot.item(), out

    # sigmoid(G) == 0: every gated O cell is 0, yet Amax_O is the UN-gated amax (a gated-value reduction would report ~0).
    amax_neg, out_neg = _amax(torch.full_like(gate, -1e4))
    assert out_neg.float().abs().max().item() <= _AMAX_ZERO, "O itself must be the gated (zero) value"
    assert (
        abs(amax_neg - ungated_amax) <= _AMAX_ATOL
    ), f"Amax_O {amax_neg:.4f} with sigmoid(G) == 0 vs un-gated ref {ungated_amax:.4f}: the kernel reduced the GATED O"
    # sigmoid(G) == 1: the gated value IS the un-gated one, and so is Amax_O.
    amax_pos, out_pos = _amax(torch.full_like(gate, 1e4))
    assert abs(amax_pos - ungated_amax) <= _AMAX_ATOL, f"Amax_O {amax_pos:.4f} with sigmoid(G) == 1 vs un-gated ref {ungated_amax:.4f}"
    assert (out_pos.float() - ungated_ref).abs().max().item() <= _D256_O_ATOL
    # An ordinary G: O is the gated value within the shared bound; Amax_O is unchanged.
    amax_rand, out = _amax(gate)
    assert (out.float() - _fp8_gate_reference(deq, gate, causal=False, scale=d**-0.5)).abs().max().item() <= _D256_O_ATOL
    # G-independence and agreement with the UNGATED specialization are bit-exact, not tolerance-bound.
    amax_ungated_kernel, out_ungated = _amax(gate, gate_on=False)
    assert (out_ungated.float() - ungated_ref).abs().max().item() <= _D256_O_ATOL
    assert amax_neg == amax_pos == amax_rand == amax_ungated_kernel, (
        f"Amax_O must be G-independent and equal the ungated kernel's: -1e4 {amax_neg:.6f}, +1e4 {amax_pos:.6f}, "
        f"random {amax_rand:.6f}, ungated {amax_ungated_kernel:.6f}"
    )


# Keep prepared-runtime probes in the explicit SM107 CI entry point.
import torch
import test_sdpa_prepared_fp8 as _prepared_fp8_checks
from test_sdpa_fwd_dsl_sm107 import (
    test_sm107_half_split_direct_template_stats_base,
    test_sm107_half_split_masked_tails,
    test_sm107_half_split_prepared_rebind_capture,
)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7), reason="SM107 required")
class TestPreparedSm107Fp8:
    @pytest.mark.parametrize("d,dv,split", [(128, 128, 1), (192, 128, 1), (256, 256, 1), (512, 512, 1), (128, 128, 4), (192, 128, 4)])
    @pytest.mark.parametrize("thd", [False, True])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
    def test_sm107_prepared_fp8_routes(self, d, dv, split, thd, dtype):
        if thd and split > 1:
            pytest.skip("THD split is not served")
        g, vp, ws, bufs, tensors = _prepared_fp8_checks._case(d=d, dv=dv, split_kv=split, thd=thd, output_dtype=dtype, arch="sm107")
        assert g._compiled_plans[g._plan_index]._prepared is not None
        g.execute(vp, ws)
        _prepared_fp8_checks._check(bufs, thd=thd)
        with _prepared_fp8_checks._cuda_graph() as graph:
            with torch.cuda.graph(graph):
                g.execute(vp, ws)
            bufs["descale_v"].fill_(0.3)
            bufs["scale_o"].fill_(1.9)
            bufs["o"].fill_(float("nan"))
            bufs["amax_o"].fill_(999)
            graph.replay()
            _prepared_fp8_checks._check(bufs, thd=thd)

    @pytest.mark.parametrize("d", [256, 512])
    def test_sm107_fp8_stats_nonunit_row_stride(self, d):
        g, vp, ws, bufs, tensors = _prepared_fp8_checks._case(d=d, dv=d)
        b, h, sq = bufs["lse"].shape
        storage = torch.full((b, h, sq, 2), 12345.0, device="cuda")
        bufs["lse"] = storage[..., 0]
        vp[tensors["lse"]] = bufs["lse"].unsqueeze(-1)
        bufs["lse"].fill_(float("nan"))
        g.execute(vp, ws)
        _prepared_fp8_checks._check(bufs, thd=False)
        assert (storage[..., 1] == 12345).all()
        with _prepared_fp8_checks._cuda_graph() as captured:
            with torch.cuda.graph(captured):
                g.execute(vp, ws)
            bufs["lse"].fill_(float("nan"))
            captured.replay()
            _prepared_fp8_checks._check(bufs, thd=False)
            assert (storage[..., 1] == 12345).all()

    @pytest.fixture(autouse=True)
    def _sm107_case(self, monkeypatch):
        original = _prepared_fp8_checks._case

        def case(**kwargs):
            kwargs.setdefault("arch", "sm107")
            return original(**kwargs)

        monkeypatch.setattr(_prepared_fp8_checks, "_case", case)

    @pytest.mark.parametrize("thd", [False, True])
    @pytest.mark.parametrize("stats,amax", [(True, True), (False, False)])
    @pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    @pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
    @pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2])
    def test_sm107_fp8_rebind(self, thd, stats, amax, dtype, d, dv, output_dtype, monkeypatch):
        _prepared_fp8_checks.test_prepared_fp8_rebind_scales_and_buffers(thd, stats, amax, dtype, d, dv, output_dtype, monkeypatch)

    @pytest.mark.parametrize("thd", [False, True])
    @pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2])
    def test_sm107_fp8_capture(self, thd, d, dv, dtype, monkeypatch):
        _prepared_fp8_checks.test_prepared_fp8_capture_replay_reads_current_scales(thd, monkeypatch, d, dv, dtype)

    @pytest.mark.gpu_exclusive
    @pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    @pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
    def test_sm107_fp8_physical_thd_stride_int64(self, dtype, d, dv):
        _prepared_fp8_checks.test_prepared_fp8_thd_output_row_stride_above_int32(dtype, d, dv)

    @pytest.mark.parametrize("thd", [False, True])
    @pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
    def test_sm107_fp8_override_and_adapter(self, thd, d, dv, monkeypatch):
        with monkeypatch.context() as patch:
            _prepared_fp8_checks.test_prepared_fp8_bounded_batch_override(thd, patch, d, dv)
        _prepared_fp8_checks.test_prepared_fp8_graph_and_adapter_bind_the_same_frame(thd, monkeypatch, d, dv)

    @pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
    def test_sm107_fp8_kv_and_input_strides(self, d, dv, monkeypatch):
        with monkeypatch.context() as patch:
            _prepared_fp8_checks.test_prepared_fp8_dense_kv_override(d, dv, patch)
        _prepared_fp8_checks.test_prepared_fp8_dense_input_strides(d, dv)
        _prepared_fp8_checks.test_prepared_fp8_empty_thd_resets_amax_without_attention(d, dv, monkeypatch)

    @pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    @pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2])
    @pytest.mark.parametrize("splits", [2, 4])
    @pytest.mark.parametrize("d", [128, 192])
    def test_sm107_fp8_split_rebind(self, d, dtype, output_dtype, splits, monkeypatch):
        import test_sdpa_prepared_fp8_split as split

        split.test_prepared_fp8_split_rebind("sm107", d, 128, dtype, output_dtype, splits, monkeypatch)

    @pytest.mark.parametrize("stats,amax", [(True, True), (False, False)])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
    @pytest.mark.parametrize("d", [128, 192])
    def test_sm107_fp8_split_capture(self, d, stats, amax, dtype):
        import test_sdpa_prepared_fp8_split as split

        split.test_prepared_fp8_split_capture("sm107", d, 128, stats, amax, dtype)

    @pytest.mark.parametrize("d", [128, 192])
    def test_sm107_fp8_split_overrides(self, d, monkeypatch):
        import test_sdpa_prepared_fp8_split as split

        split.test_prepared_fp8_split_runtime_kv_and_strides("sm107", d, 128, monkeypatch)

    @pytest.mark.gpu_exclusive
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
    @pytest.mark.parametrize("d", [128, 192])
    def test_sm107_fp8_split_physical_stride_int64(self, d, dtype):
        import test_sdpa_prepared_fp8_split as split

        split.test_prepared_fp8_split_output_stride_int64("sm107", d, 128, dtype)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
    @pytest.mark.parametrize("d", [128, 192])
    def test_sm107_fp8_split_omitted_scales(self, d, dtype):
        import test_sdpa_prepared_fp8_split as split

        # The shared SM100 API owns both arch lines and selects SM107 at runtime.
        split.test_prepared_fp8_split_standalone_default_scales("sm100", d, 128, dtype)

    @pytest.mark.parametrize("d,dv", [(64, 64), (112, 96), (384, 320)])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
    def test_sm107_fp8_dense_envelopes(self, d, dv, dtype):
        g, vp, ws, bufs, _ = _prepared_fp8_checks._case(d=d, dv=dv, sq=16, skv=256, output_dtype=dtype, override=True)
        assert g._compiled_plans[g._plan_index]._prepared is not None
        g.execute(vp, ws)
        _prepared_fp8_checks._check(bufs, thd=False, sq=16, skv=256)


# MXFP8 probes share fixtures but are collected by the SM107 CI entry point.
import test_sdpa_prepared_mxfp8 as _prepared_mxfp8_checks


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7), reason="SM107 required")
class TestPreparedSm107Mxfp8:
    @pytest.fixture(autouse=True)
    def _sm107_mxfp8_case(self, monkeypatch):
        original = _prepared_mxfp8_checks._case

        def case(**kwargs):
            kwargs.setdefault("arch", "sm107")
            return original(**kwargs)

        monkeypatch.setattr(_prepared_mxfp8_checks, "_case", case)

    @pytest.mark.parametrize("stats,amax", [(True, True), (False, False)])
    @pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    @pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
    @pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2])
    def test_sm107_mxfp8_rebind(self, stats, amax, dtype, d, dv, output_dtype):
        _prepared_mxfp8_checks.test_prepared_mxfp8_rebind_scales_and_buffers(False, stats, amax, dtype, d, dv, output_dtype)

    @pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
    def test_sm107_mxfp8_capture(self, d, dv, dtype):
        _prepared_mxfp8_checks.test_prepared_mxfp8_capture_reads_current_scales(False, 1, d, dv, dtype)

    @pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
    @pytest.mark.parametrize("carrier", [torch.uint8, torch.int32])
    def test_sm107_mxfp8_sf_storage(self, d, dv, carrier):
        _prepared_mxfp8_checks.test_prepared_mxfp8_sf_physical_permutation(False, d, dv, carrier)

    @pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
    def test_sm107_mxfp8_strides_and_adapter(self, d, dv, monkeypatch):
        _prepared_mxfp8_checks.test_prepared_mxfp8_strided_dense_inputs(d, dv)
        _prepared_mxfp8_checks.test_prepared_mxfp8_graph_and_adapter_bind_same_frame(False, d, dv, monkeypatch)

    def test_sm107_mxfp8_no_allocation_or_sync(self, monkeypatch):
        _prepared_mxfp8_checks.test_prepared_mxfp8_execute_has_no_allocation_or_sync(False, 1, monkeypatch)

    @pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
    @pytest.mark.parametrize("layout", ["padded", "batch_inner"])
    def test_sm107_mxfp8_runtime_stats_layout(self, d, dv, layout):
        _prepared_mxfp8_checks.test_prepared_mxfp8_runtime_stats_layout_keeps_generic_branch(d, dv, layout)

    # THD at (256, 256) -- the Rubin MXFP8 row's THD shape set (config_sm107.SM107_MXFP8_THD_SHAPES): the shared
    # prepared-MXFP8 cells with thd=True, mirroring the per-tensor FP8 class above.  The packed per-sequence-tile-padded
    # scale factors reach the binder as the exact packed layout here (the suite's _quantize_seq concatenation).
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
    def test_sm107_mxfp8_thd_routes(self, dtype):
        g, vp, ws, bufs, tensors = _prepared_mxfp8_checks._case(d=256, dv=256, thd=True, output_dtype=dtype)
        assert g._compiled_plans[g._plan_index]._prepared is not None
        g.execute(vp, ws)
        _prepared_mxfp8_checks._check(bufs, thd=True)
        with _prepared_mxfp8_checks._cuda_graph() as graph:
            with torch.cuda.graph(graph):
                g.execute(vp, ws)
            _prepared_mxfp8_checks._change_scales(bufs)
            bufs["o"].fill_(float("nan"))
            bufs["lse"].fill_(float("nan"))
            bufs["amax_o"].fill_(999)
            graph.replay()
            _prepared_mxfp8_checks._check(bufs, thd=True)

    @pytest.mark.parametrize("stats,amax", [(True, True), (False, False)])
    @pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    @pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2])
    def test_sm107_mxfp8_thd_rebind(self, stats, amax, dtype, output_dtype):
        _prepared_mxfp8_checks.test_prepared_mxfp8_rebind_scales_and_buffers(True, stats, amax, dtype, 256, 256, output_dtype)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
    def test_sm107_mxfp8_thd_capture(self, dtype):
        _prepared_mxfp8_checks.test_prepared_mxfp8_capture_reads_current_scales(True, 1, 256, 256, dtype)

    @pytest.mark.parametrize("carrier", [torch.uint8, torch.int32])
    def test_sm107_mxfp8_thd_sf_storage(self, carrier):
        _prepared_mxfp8_checks.test_prepared_mxfp8_sf_physical_permutation(True, 256, 256, carrier)

    def test_sm107_mxfp8_thd_graph_and_adapter_bind_same_frame(self, monkeypatch):
        _prepared_mxfp8_checks.test_prepared_mxfp8_graph_and_adapter_bind_same_frame(True, 256, 256, monkeypatch)

    def test_sm107_mxfp8_thd_no_allocation_or_sync(self, monkeypatch):
        """The THD twin of the dense no-allocation / no-sync cell at the one THD shape this row serves (the shared cell
        is pinned to d128, which the Rubin MXFP8 row declines under THD)."""
        g, vp, ws, bufs, _ = _prepared_mxfp8_checks._case(thd=True, d=256, dv=256, skv=512)
        g.execute(vp, ws)
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        with monkeypatch.context() as m:
            for name in ("empty", "zeros", "ones", "empty_like", "zeros_like", "ones_like"):
                m.setattr(torch, name, lambda *a, **kw: pytest.fail("execute allocated a tensor"))
            torch.cuda.set_sync_debug_mode("error")
            try:
                g.execute(vp, ws)
            finally:
                torch.cuda.set_sync_debug_mode("default")
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
        torch.cuda.synchronize()
        _prepared_mxfp8_checks._check(bufs, thd=True, skv=512)

    def test_sm107_mxfp8_thd_sf_binder_rejects_typed(self):
        """The packed scale-factor binder's two shape rules surface as typed ValueErrors at execute, on a plan that just
        ran: a K / V pair with different packed tile counts, and a buffer whose byte count is not a whole number of
        H x 1024-byte tile rows; the original buffers then execute again."""
        g, vp, ws, bufs, ts = _prepared_mxfp8_checks._case(thd=True, d=256, dv=256)
        g.execute(vp, ws)
        torch.cuda.synchronize()
        _prepared_mxfp8_checks._check(bufs, thd=True)
        sf_v = bufs["sf_v"]
        vp[ts["sf_v"]] = torch.cat([sf_v, torch.zeros_like(sf_v[:, :, :1])], dim=2)  # one slack tile on V only
        with pytest.raises(ValueError, match="same packed tile count"):
            g.execute(vp, ws)
        vp[ts["sf_v"]] = sf_v
        sf_q = bufs["sf_q"]
        vp[ts["sf_q"]] = sf_q.reshape(-1)[: sf_q.numel() - 512]  # half a tile short of a whole tile row
        with pytest.raises(ValueError, match="whole packed tile rows"):
            g.execute(vp, ws)
        vp[ts["sf_q"]] = sf_q
        bufs["o"].fill_(float("nan"))
        g.execute(vp, ws)
        torch.cuda.synchronize()
        _prepared_mxfp8_checks._check(bufs, thd=True)

    @pytest.mark.gpu_exclusive
    @pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
    def test_sm107_mxfp8_physical_output_stride_int64(self, d, dv, dtype):
        torch.cuda.empty_cache()
        if torch.cuda.mem_get_info()[0] < 18 * 2**30:
            pytest.skip("physical output-stride regression needs 18 GiB free")
        try:
            g, vp, ws, bufs, _ = _prepared_mxfp8_checks._case(
                d=d,
                dv=dv,
                b=1,
                hq=1,
                hk=1,
                sq=2,
                skv=128,
                output_dtype=dtype,
                output_padding=2**32,
                explicit_plan=True,
            )
        except torch.OutOfMemoryError:
            pytest.skip("physical output-stride storage unavailable")
        assert bufs["o"].stride(2) > 2**32
        assert g._compiled_plans[g._plan_index]._prepared is not None
        bufs["o"].fill_(float("nan"))
        g.execute(vp, ws)
        _prepared_mxfp8_checks._check(bufs, thd=False, b=1, sq=2, skv=128)
        with _prepared_mxfp8_checks._cuda_graph() as graph:
            with torch.cuda.graph(graph):
                g.execute(vp, ws)
            _prepared_mxfp8_checks._change_scales(bufs)
            bufs["o"].fill_(float("nan"))
            graph.replay()
            _prepared_mxfp8_checks._check(bufs, thd=False, b=1, sq=2, skv=128)


import test_sdpa_prepared_block_output as _prepared_block_output_checks


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7), reason="architecture-specific block-output CI entry")
class TestPreparedBlockOutput:
    test_artifact_reload = staticmethod(_prepared_block_output_checks.test_block_output_artifact_reloads_in_fresh_process)
    test_rebind_and_replay = staticmethod(_prepared_block_output_checks.test_block_scaled_prepared_rebind_and_replay)
    test_invalid_storage = staticmethod(_prepared_block_output_checks.test_block_scaled_sf_rejects_bad_runtime_facts_after_cache_warmup)
    test_padded_capacity = staticmethod(_prepared_block_output_checks.test_block_scaled_sf_token_major_uses_observed_capacity)
    test_graph_adapter_parity = staticmethod(_prepared_block_output_checks.test_block_scaled_graph_and_adapter_bind_same_frame)
    test_scale_presence = staticmethod(_prepared_block_output_checks.test_block_scaled_mxfp8_scale_presence_matches_compilation)


import test_sdpa_prepared_quantized_gate as _prepared_quantized_gate_checks


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7), reason="architecture-specific quantized-gate CI entry")
class TestPreparedQuantizedGate:
    from test_sdpa_prepared_quantized_artifact_cache import test_quantized_variant_artifact_reloads_in_fresh_process as _cache_reload

    test_artifact_reload = staticmethod(_cache_reload)
    test_rebind_and_replay = staticmethod(_prepared_quantized_gate_checks.test_quantized_gate_prepared_rebind_and_replay)
    test_batch_override = staticmethod(_prepared_quantized_gate_checks.test_quantized_gate_bounded_batch_override)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("rubin", [False, True])
def test_fp8_d256_compile_cli_uses_prepared_entry(rubin, monkeypatch):
    import sys
    from cudnn.sdpa.fwd.api_dsl import _load_sm100_kernel_module

    mod = _load_sm100_kernel_module(_D256, TemplateParams(dtype_qkv=_E4M3, dtype_o=_BF16_OUT, cta_mma=1), fp8=True, pertensor=True, rubin=rubin)
    calls = []

    def compile_prepared():
        calls.append(True)
        return "compiled pointer entry"

    monkeypatch.setattr(mod, "compile_prepared", compile_prepared)
    monkeypatch.setattr(sys, "argv", ["compile-probe", "--b", "2", "--sq", "512", "--validate"])
    assert mod._main() == 0
    assert calls == [True]


# Retain native stride coverage in the explicitly selected architecture CI entry.
import native_forward_mxfp8_cases as _native_mxfp8_checks


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7), reason="SM107 required")
class TestNativeSm107Mxfp8Strides:
    test_mixed_layout = staticmethod(_native_mxfp8_checks.test_sm107_d256_mxfp8_strided_preserves_each_native_operand)
    test_pointer_rebind = staticmethod(_native_mxfp8_checks.test_mxfp8_native_uses_pointer_host_and_current_scales)
    test_fp8_output = staticmethod(_native_mxfp8_checks.test_mxfp8_native_fp8_output_without_optional_outputs)
    test_invalid_scales = staticmethod(_native_mxfp8_checks.test_mxfp8_native_sf_rejects_before_launch)
    test_wide_stride = staticmethod(_native_mxfp8_checks.test_mxfp8_native_physical_wide_batch_stride)
    test_pv_bf16 = staticmethod(_native_mxfp8_checks.test_native_pv_bf16_keeps_v_width_and_omits_sf_v)
    test_artifact_reload = staticmethod(_native_mxfp8_checks.test_mxfp8_native_artifact_reloads_without_jit)
    test_block_output = staticmethod(_native_mxfp8_checks.test_mxfp8_native_block_output_matches_native_graph)
    test_compile_cli = staticmethod(_native_mxfp8_checks.test_mxfp8_compile_cli_uses_prepared_entry)


@pytest.mark.parametrize("d", [128, 192, 512])
def test_sm107_fp8_direct_split_keeps_partial_stats_natural(d, monkeypatch):
    """Bypass adapter flag normalization and check the template/combiner log-base contract."""
    import math
    from dataclasses import replace
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 required")
    b, h, sq, sk, dv, splits = 1, 2, 16, 512, (512 if d == 512 else 128), 4
    q = torch.full((b, sq, h, d), 0.5, device="cuda", dtype=torch.float8_e4m3fn).transpose(1, 2)
    chunks = torch.arange(sk, device="cuda") // 128 + 1
    k = (chunks.view(1, sk, 1, 1) * 0.5).expand(b, sk, 1, d).to(q.dtype).contiguous().transpose(1, 2)
    v = (chunks.view(1, sk, 1, 1) * 0.125).expand(b, sk, 1, dv).to(q.dtype).contiguous().transpose(1, 2)
    out = torch.empty((b, sq, h, dv), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    lse = torch.empty((b, h, sq), device="cuda")
    api = SdpaFwdDslSm100(q, k, v, out, lse, pertensor_fp8=True, pack_gqa=False, split_kv=splits, cga=2, stats_log2=True)
    assert api.check_support()
    # Direct template callers can set this flag; the ordinary adapter clears it
    # for partials and would otherwise hide a missing kernel-entry guard.
    params = replace(api.template_params(), stats_log2=True)
    monkeypatch.setattr(api, "template_params", lambda: params)
    api.compile()
    assert api._k_mod.CFG.STATS_LOG2
    workspace = torch.full((api.scratch_workspace_bytes(),), 255, device="cuda", dtype=torch.uint8)
    api.execute(q, k, v, out, lse_tensor=lse, workspace=workspace)
    offset = api._dense_spec.combine.lse_offset
    partial_lse = workspace[offset : offset + splits * b * h * sq * 4].view(torch.float32).view(splits, b, h, sq)
    scores = q.double() @ k.double().repeat_interleave(h, 1).transpose(-1, -2) / math.sqrt(d)
    for split in range(splits):
        torch.testing.assert_close(partial_lse[split].double(), scores[..., split * 128 : (split + 1) * 128].logsumexp(-1), atol=2e-4, rtol=2e-5)
    ref = scores.softmax(-1) @ v.double().repeat_interleave(h, 1)
    torch.testing.assert_close(out.double(), ref, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(lse.double(), scores.logsumexp(-1) * math.log2(math.e), atol=2e-4, rtol=2e-5)


@pytest.mark.parametrize(
    "d,pack,accepted", [(128, True, True), (192, False, True), (192, True, True), (256, True, True), (512, True, True), (512, False, True)]
)
def test_sm107_fp8_split_standalone_pack_domain(d, pack, accepted):
    """Native per-tensor FP8 packed splits share adapter admission."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 required")
    dv = d if d >= 256 else 128
    q, k, v = [
        torch.empty((1, s, h, width), device="cuda", dtype=torch.float8_e4m3fn).transpose(1, 2) for s, h, width in ((16, 4, d), (512, 1, d), (512, 1, dv))
    ]
    out = torch.empty((1, 16, 4, dv), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    api = SdpaFwdDslSm100(q, k, v, out, pertensor_fp8=True, split_kv=4, pack_gqa=pack, cga=1 if d == 256 else 2)
    if accepted:
        assert api.check_support()
    else:
        with pytest.raises(NotImplementedError, match="split_kv"):
            api.check_support()


# --- d256 MXFP8: the 2-CTA pair on the dense legs (cc 10.7) ------------------
# (in this module, which the cc 10.7 CI lane collects; the helpers come from test_sdpa_fwd_dsl_sm107)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_sm107_d256_mxfp8_dense_legs_run_the_two_cta_pair():
    """d256 MXFP8 on cc 10.7 serves both CTA widths and runs the 2-CTA pair on the dense unsplit legs, where it measured
    8-13 % faster (dense) / 6-7 % (causal) than one CTA with a bitwise-identical O; THD (the pair's untested arm),
    split-KV and paged graphs stay at cga1.  ONE predicate (config_sm100.d256_mxfp8_pair_leg) drives the row domain,
    the ranking and the standalone adapter -- pin all three, plus the per-tensor FP8 row, which keeps cga1."""
    from dataclasses import replace

    from test_sdpa_fwd_dsl_sm107 import _caps, _mxfp8_facts

    from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_NATURAL
    from cudnn.sdpa.fwd import engines, heuristics
    from cudnn.sdpa.fwd.api_dsl import supported_cgas_for
    from cudnn.sdpa.fwd.config_sm100 import TemplateParams, d256_mxfp8_pair_leg

    base = dict(device_cc=(10, 7), pertensor=False, thd=False, paged=False, split_kv=1)
    assert d256_mxfp8_pair_leg(**base)
    for off in (dict(pertensor=True), dict(thd=True), dict(paged=True), dict(split_kv=2), dict(device_cc=(10, 0))):
        assert not d256_mxfp8_pair_leg(**{**base, **off}), off
    # the standalone adapter admits both widths for MXFP8 on cc 10.7 only
    assert supported_cgas_for((256, 256), fp8=True, device_cc=(10, 7), pertensor=False) == (1, 2)
    assert supported_cgas_for((256, 256), fp8=True, device_cc=(10, 7), pertensor=True) == (1,)
    assert supported_cgas_for((256, 256), fp8=True, device_cc=(10, 0), pertensor=False) == (1,)
    # the per-tensor d192x128 kernel lists the single CTA on the 107 line with an fp8 O only
    assert supported_cgas_for((192, 128), fp8=True, device_cc=(10, 7), pertensor=True, fp8_o=True) == (1, 2)
    assert supported_cgas_for((192, 128), fp8=True, device_cc=(10, 7), pertensor=True) == (2,)
    assert supported_cgas_for((192, 128), fp8=True, device_cc=(10, 7), pertensor=False) == (1, 2)
    assert supported_cgas_for((128, 128), fp8=True, device_cc=(10, 7), pertensor=True) == (1, 2)
    assert supported_cgas_for((128, 128), fp8=True, device_cc=(10, 7), pertensor=False) == (1, 2)
    # the row domain, narrowed per graph
    caps = _caps("sdpa_fwd_prefill_sm107_mxfp8")
    assert dict(caps.cgas_by_d_shape)[(256, 256)] == frozenset({1, 2})
    assert dict(_caps("sdpa_fwd_prefill_sm107_fp8").cgas_by_d_shape)[(256, 256)] == frozenset({1})
    dense = _mxfp8_facts(d_qk=256, d_v=256)
    assert engines.effective_cgas(caps, dense) == frozenset({1, 2})
    assert engines.effective_cgas(caps, _mxfp8_facts(d_qk=256, d_v=256, causal=True)) == frozenset({1, 2})
    assert engines.effective_cgas(caps, _mxfp8_facts(d_qk=256, d_v=256, thd=True)) == frozenset({1})
    assert engines.effective_cgas(caps, dense, split_kv=2) == frozenset({1})
    # the knob selector and the ranking pick the pair exactly on the pair legs
    tp = TemplateParams(dtype_qkv=0, dtype_o=2)
    at = dict(s_q=4096, s_kv=4096, device_cc=(10, 7))
    assert heuristics.select_d256_auto_knobs(tp, pertensor=False, **at) == (SCHED_NATURAL, 2)
    assert heuristics.select_d256_auto_knobs(replace(tp, window_right=0), pertensor=False, **at) == (SCHED_LPT, 2)
    assert heuristics.select_d256_auto_knobs(tp, pertensor=True, **at) == (SCHED_NATURAL, 1)
    assert heuristics.select_d256_auto_knobs(replace(tp, thd_varlen=True), pertensor=False, **at) == (SCHED_NATURAL, 1)
    assert heuristics.select_d256_auto_knobs(tp, pertensor=False, paged=True, **at) == (SCHED_NATURAL, 1)
    assert heuristics.select_d256_auto_knobs(tp, pertensor=False, s_q=4096, s_kv=4096) == (SCHED_NATURAL, 1), "no device given: the one-CTA default"
    spec = {s.name: s for s in engines.ENGINE_SPECS}["sdpa_fwd_prefill_sm107_mxfp8"]
    assert heuristics._auto_sched_cga(spec, dense, split_kv=1, sched_policy=SCHED_NATURAL)[1] == 2
    assert heuristics._auto_sched_cga(spec, _mxfp8_facts(d_qk=256, d_v=256, thd=True), split_kv=1, sched_policy=SCHED_NATURAL)[1] == 1


@pytest.mark.L0
@pytest.mark.parametrize("causal", [False, True])
def test_sm107_d256_mxfp8_pair_is_bitwise_the_one_cta_build(causal):
    """cc 10.7 e2e: the same block-scaled d256 problem at cga1, at cga2 and with the knob unset (which must pick the
    pair).  The pair halves the K/V slabs per CTA and runs the collective MMA; the per-row arithmetic is unchanged, so O
    and LSE must be BIT-IDENTICAL across the widths and within the fp32 oracle bound."""
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the sm107 MXFP8 kernels serve cc10.7 only")
    from sdpa.mxfp8_quant import quantize_to_mxfp8

    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, hq, hkv, s, d = 1, 4, 2, 2048, 256
    torch.manual_seed(0)
    dev = "cuda"
    qf = torch.randn(b, hq, s, d, device=dev) * 0.5
    kf = torch.randn(b, hkv, s, d, device=dev) * 0.5
    vf = torch.randn(b, hkv, s, d, device=dev) * 0.5

    def mx(x, h, columnwise):
        """Block-scale ``x`` to MXFP8 (row-wise, or column-wise for V): the E4M3 data as a BHSD view over BSHD storage plus its swizzled SF."""
        data_d, _, swz_d, data_s, _, swz_s = quantize_to_mxfp8(x.contiguous(), b, h, s, d, 32, torch.float8_e4m3fn, with_ref=False)
        data, swz = (data_s, swz_s) if columnwise else (data_d, swz_d)
        return data.permute(0, 2, 1, 3).contiguous().transpose(1, 2), swz.contiguous()

    q8, sfq = mx(qf, hq, False)
    k8, sfk = mx(kf, hkv, False)
    v8, sfv = mx(vf, hkv, True)
    outs = {}
    for cga in (1, 2, None):
        out = torch.full((b, s, hq, d), 1.5e30, device=dev, dtype=torch.bfloat16).transpose(1, 2)  # sentinel: an unclaimed tile stays visible
        lse = torch.full((b, hq, s), float("nan"), device=dev, dtype=torch.float32)
        api = SdpaFwdDslSm100(q8, k8, v8, out, lse, scale_softmax=d**-0.5, is_causal=causal, pertensor_fp8=False, dtype_o=torch.bfloat16, cga=cga)
        assert api.check_support()
        assert api.template_params().cta_mma == (cga or 2), (cga, api.template_params().cta_mma)
        api.compile()
        ws = torch.empty(max(api.scratch_workspace_bytes(), 1), device=dev, dtype=torch.uint8)
        api.execute(q8, k8, v8, out, lse_tensor=lse, sf_q=sfq, sf_k=sfk, sf_v=sfv, workspace=ws)
        torch.cuda.synchronize()
        outs[cga] = (out.clone(), lse.clone())
    rep = hq // hkv
    logits = qf @ kf.repeat_interleave(rep, 1).transpose(-1, -2) * d**-0.5
    if causal:
        logits = logits.masked_fill(~torch.tril(torch.ones(s, s, dtype=torch.bool, device=dev)), float("-inf"))
    ref = torch.softmax(logits, dim=-1) @ vf.repeat_interleave(rep, 1)
    scale = ref.abs().max().item()
    for cga, (o, l) in outs.items():
        assert torch.isfinite(o).all() and torch.isfinite(l).all(), f"cga {cga}: unwritten cells"
        err = (o.float() - ref).abs().max().item()
        assert err <= 0.1 * scale, f"cga {cga}: max err {err} vs fp32 reference (scale {scale})"
    assert torch.equal(outs[1][0], outs[2][0]) and torch.equal(outs[1][1], outs[2][1]), "O / LSE must be bit-identical across the CTA widths"
    assert torch.equal(outs[None][0], outs[2][0]) and torch.equal(outs[None][1], outs[2][1]), "the unset knob must be the pair"


@requires_rubin
class TestDenseFp8SwapAB:
    from sdpa.frost import native_fp8_dense_swap_ab as _dense

    test_rebind_capture = staticmethod(_dense.test_rebind_capture)
    test_public_choice = staticmethod(_dense.test_public_choice)
    test_d64_decode = staticmethod(_dense.test_d64_decode)
    test_d64_sink_endpoints = staticmethod(_dense.test_d64_sink_endpoints)
    test_standalone_current_lengths_and_logbase = staticmethod(_dense.test_standalone_current_lengths_and_logbase)
    test_domain = staticmethod(_dense.test_domain)
    test_invalid_plan_then_recovery = staticmethod(_dense.test_invalid_plan_then_recovery)
    test_replay_batch = staticmethod(_dense.test_replay_batch)
    test_golden = staticmethod(_dense.test_golden)
    test_warm_refill = staticmethod(_dense.test_warm_refill)


@requires_rubin
class TestNativeD128Fp8Cga1Split:
    """Single-CTA dense split coverage through the selected Rubin CI entry."""

    from native_fp8_cga1_split_sm107_checks import (
        test_dense_split_domain as _domain,
        test_rebind_and_capture as _capture,
        test_replay_and_batch_invariance as _bytes,
        test_golden as _golden,
        test_warm_refilled_ring as _warm,
    )

    test_rebind_and_capture = staticmethod(_capture)
    test_dense_split_domain = staticmethod(_domain)
    test_replay_and_batch_invariance = staticmethod(_bytes)
    test_golden = staticmethod(_golden)
    test_warm_refilled_ring = staticmethod(_warm)


@requires_rubin
class TestNativeFp8SinkSplit:
    """Keep the native regressions in the explicitly selected SM107 CI entry."""

    from sdpa_fp8_sink_split_sm107 import (
        test_native_fp8_sink_split_rebind_replay as _rebind,
        test_native_fp8_sink_split_standalone as _standalone,
        test_native_fp8_sink_keeps_independent_split_domain as _domain,
    )

    test_rebind_and_replay = staticmethod(_rebind)
    test_standalone = staticmethod(_standalone)
    test_split_domain = staticmethod(_domain)


@requires_rubin
class TestNativeD192Fp8Pack:
    """Expose packing and decline regressions through the selected CI file."""

    from sdpa_fp8_d192_pack_sm107 import (
        test_native_d192_fp8_pack_rebind_replay as _rebind,
        test_native_d192_pack_retains_thd_padding_decline as _decline,
    )

    test_rebind_and_replay = staticmethod(_rebind)
    test_thd_padding_decline = staticmethod(_decline)


@requires_rubin
class TestNativeD192Fp8HeadPadding:
    """Run both dense-envelope suites from the selected SM107 CI entry."""

    from sdpa_fp8_d192_padding import test_fp8_d192_padded_heads_rebind_replay as _rebind
    from test_sdpa_fwd_fp8_sm100 import _check_fp8_d192_head_envelope_masks as _masks

    test_rebind_and_replay = staticmethod(_rebind)
    test_masks = staticmethod(_masks)


@requires_rubin
class TestNativeD256Fp8HeadPadding:
    """Collect the native D256 dense envelope through the selected CI entry."""

    from sdpa_fp8_d256_padding import test_dense_rebind_replay as _dense, test_dense_masks as _masks, test_dense_half_softmax as _half

    test_dense_rebind_replay = staticmethod(_dense)
    test_dense_masks = staticmethod(_masks)
    test_dense_half_softmax = staticmethod(_half)


@requires_rubin
class TestNativeD256Fp8Pack:
    """Run native D256 packing through the selected architecture CI entry."""

    from sdpa_fp8_d256_pack_sm107 import (
        test_native_d256_pack_rebind_replay as _dense,
        test_native_d256_pack_half_softmax as _half,
        test_native_d256_pack_large_group_adapter as _adapter,
        test_native_d256_pack_declines as _declines,
        test_native_d256_whole_group_pack as _whole,
    )

    test_rebind_and_replay = staticmethod(_dense)
    test_half_softmax = staticmethod(_half)
    test_large_group_adapter = staticmethod(_adapter)
    test_declines = staticmethod(_declines)
    test_whole_group_pack = staticmethod(_whole)


@requires_rubin
class TestNativeD256Fp8Split:
    """Native split partials and the shared final combine preserve one contract."""

    from sdpa_fp8_d256_split_sm107 import (
        test_native_d256_split_rebind_replay as _replay,
        test_native_d256_split_half_adapter as _adapter,
        test_native_d256_split_nomask_optional as _optional,
        test_native_d256_split_omitted_scales as _scales,
        test_native_d256_split_scalar_kv_tail as _tail,
    )

    test_rebind_and_replay = staticmethod(_replay)
    test_half_adapter = staticmethod(_adapter)

    test_nomask_optional = staticmethod(_optional)
    test_omitted_scales = staticmethod(_scales)

    test_scalar_kv_tail = staticmethod(_tail)


@requires_rubin
class TestSmallFp8Implementation:
    """Native and shared-decode public records through current bindings."""

    from sm107_small_fp8_engine_checks import (
        test_public_record_rebuild_rebind_and_retained_capture as _record,
        test_retired_fp8_recipe_is_rejected_without_silent_substitution as _retired,
        test_native_small_fp8_refilled_stage_warm_stress as _warm,
    )

    test_public_record = staticmethod(_record)
    test_retired_record = staticmethod(_retired)
    test_warm_stress = staticmethod(_warm)


@requires_rubin
class TestMidFp8Implementation:
    """Public recipes retain native D192/D256 owners through binding/capture."""

    from sm107_mid_fp8_engine_checks import (
        test_public_record_rebuild_rebind_and_retained_capture as _record,
        test_retired_fp8_recipe_is_rejected_without_silent_substitution as _retired,
        test_mid_fp8_refilled_stage_warm_stress as _warm,
        test_d256_pair_admission as _pair_admission,
        test_d256_pair_body_reference_and_replay as _pair_replay,
        test_d256_pair_refilled_stage_warm_stress as _pair_warm,
        test_d256_pair_release_dependence as _pair_release,
        test_d256_pair_batch_invariance as _pair_batch,
        test_d192_cga1_causal_public_record as _cga1,
        test_wide_envelopes_keep_the_adapter_block_output_decline as _block_output,
    )

    test_public_record = staticmethod(_record)
    test_retired_record = staticmethod(_retired)
    test_warm_stress = staticmethod(_warm)
    test_d256_pair_admission = staticmethod(_pair_admission)
    test_d256_pair_replay = staticmethod(_pair_replay)
    test_d256_pair_warm_stress = staticmethod(_pair_warm)
    test_d256_pair_release_dependence = staticmethod(_pair_release)
    test_d256_pair_batch_invariance = staticmethod(_pair_batch)
    test_cga1 = staticmethod(_cga1)
    test_block_output_decline = staticmethod(_block_output)


@requires_rubin
class TestD512Fp8Implementation:
    """A public recipe fixes the role-split body through binding and capture."""

    from sm107_d512_fp8_engine_checks import (
        test_public_record_rebuild_rebind_and_retained_capture as _record,
        test_retired_fp8_recipe_is_rejected_without_silent_substitution as _retired,
        test_independent_thd_origins as _origins,
        test_d512_fp8_refilled_stage_warm_stress as _warm,
    )

    test_public_record = staticmethod(_record)
    test_retired_record = staticmethod(_retired)
    test_thd_origins = staticmethod(_origins)
    test_warm_stress = staticmethod(_warm)


@requires_rubin
class TestNativeD512Fp8Pack:
    """Collect native role-split D512 packing and scheduling on the target architecture."""

    from sdpa_fp8_d512_pack_sm107 import (
        test_native_d512_pack_rebind_replay as _dense,
        test_native_d512_pack_half_adapter as _half,
        test_native_d512_unpacked_lpt as _lpt,
        test_native_d512_pack_declines as _declines,
    )

    test_rebind_and_replay = staticmethod(_dense)
    test_half_adapter = staticmethod(_half)
    test_unpacked_lpt = staticmethod(_lpt)
    test_declines = staticmethod(_declines)


@requires_rubin
class TestNativeD512Fp8Split:
    """Native split partials and the shared final combine preserve one contract."""

    from sdpa_fp8_d512_split_sm107 import (
        test_native_d512_split_rebind_replay as _replay,
        test_native_d512_split_half_adapter as _adapter,
        test_native_d512_split_nomask_optional as _optional,
        test_native_d512_split_omitted_scales as _scales,
        test_native_d512_split_scalar_kv_tail as _tail,
    )

    test_rebind_and_replay = staticmethod(_replay)
    test_half_adapter = staticmethod(_adapter)

    test_nomask_optional = staticmethod(_optional)
    test_omitted_scales = staticmethod(_scales)

    test_scalar_kv_tail = staticmethod(_tail)


@requires_rubin
class TestNativeD64Fp8Narrow:
    """The N64 option preserves the existing per-tensor D64 graph contract."""

    from sdpa_fp8_d64_narrow_sm107 import narrow_rebind_replay, narrow_standalone

    test_rebind_replay = staticmethod(narrow_rebind_replay)
    test_standalone = staticmethod(narrow_standalone)


import native_forward_fp8_cases as _native_fp8_checks


@pytest.mark.L0
@requires_dsl
class TestNativeFp8Strides:
    test_fp8_native_uses_pointer_host_and_current_storage = staticmethod(_native_fp8_checks.test_fp8_native_uses_pointer_host_and_current_storage)
    test_native_default_stream_is_resolved_for_q_device = staticmethod(_native_fp8_checks.test_native_default_stream_is_resolved_for_q_device)
    test_native_default_stream_with_another_device_current = staticmethod(_native_fp8_checks.test_native_default_stream_with_another_device_current)
    test_fp8_native_strided_stats = staticmethod(_native_fp8_checks.test_fp8_native_strided_stats)
    test_native_physical_wide_batch_stride = staticmethod(_native_fp8_checks.test_native_physical_wide_batch_stride)
    test_native_artifact_reloads_without_jit = staticmethod(_native_fp8_checks.test_native_artifact_reloads_without_jit)
    test_native_block_output_matches_native_graph = staticmethod(_native_fp8_checks.test_native_block_output_matches_native_graph)
    test_native_invalid_operand_is_rejected_before_any_launch = staticmethod(_native_fp8_checks.test_native_invalid_operand_is_rejected_before_any_launch)
    test_native_amax_alias_checks_original_operand = staticmethod(_native_fp8_checks.test_native_amax_alias_checks_original_operand)
    test_native_sf_alias_checks_original_operand = staticmethod(_native_fp8_checks.test_native_sf_alias_checks_original_operand)
    test_native_paged_qo_preserves_kv_pool_views = staticmethod(_native_fp8_checks.test_native_paged_qo_preserves_kv_pool_views)
    test_sm107_d256_strided_preserves_each_native_operand = staticmethod(_native_fp8_checks.test_sm107_d256_strided_preserves_each_native_operand)


@pytest.mark.L0
@requires_dsl
@requires_rubin
class TestNativeD64Half:
    """Native D64 regressions collected by the SM107 CI entrypoint."""

    import native_d64_sm107_test_utils as _checks

    test_independent_origins = staticmethod(_checks.test_native_d64_independent_origins)
    test_ragged_replay = staticmethod(_checks.test_native_d64_ragged_replay)
    test_dense_pack_replay = staticmethod(_checks.test_native_d64_dense_pack_replay)
    test_dense_split_replay = staticmethod(_checks.test_native_d64_dense_split_replay)
    test_dense_unsplit_replay = staticmethod(_checks.test_native_d64_dense_unsplit_replay)
    test_standalone_compact_thd = staticmethod(_checks.test_native_d64_standalone_compact_thd)


@pytest.mark.L0
@requires_dsl
@requires_rubin
class TestNativeD192PagedHalf:
    """Half paged regressions collected by the SM107 CI entrypoint."""

    import native_d192_paged_sm107_test_utils as _checks

    test_dense_replay = staticmethod(_checks.test_dense_replay)
    test_independent_origins = staticmethod(_checks.test_independent_origins)


@pytest.mark.L0
@requires_rubin
class TestNativeD256PrefillHalfSplit:
    """Collect half D256 split regressions through the selected SM107 CI entry."""

    from test_sdpa_d256_prefill_split_sm107 import (
        test_native_d256_prefill_split_admission as _admission,
        test_native_d256_prefill_partial_workspace_dtype as _workspace_dtype,
        test_native_d256_prefill_split_replay as _replay,
        test_native_d256_prefill_split_graph as _graph,
    )

    test_admission = staticmethod(_admission)
    test_workspace_dtype = staticmethod(_workspace_dtype)
    test_replay = staticmethod(_replay)
    test_graph = staticmethod(_graph)


@pytest.mark.L0
@requires_dsl
@requires_rubin
class TestD192Lpt:
    """Native D192 work scheduling through retained dense and ragged replay."""

    import sdpa_d192_lpt as _checks

    test_dense_replay = staticmethod(_checks.test_dense_replay)
    test_ragged_replay = staticmethod(_checks.test_ragged_replay)
    test_paged_independent_origins = staticmethod(_checks.test_paged_independent_origins)
    test_paged_replay = staticmethod(_checks.test_paged_replay)


@pytest.mark.L0
@requires_dsl
@requires_rubin
class TestNativeClusterSplit:
    """Run native regression coverage from the architecture CI entrypoint."""

    import sdpa_cluster_split_sm107 as _checks

    test_cluster_split_standalone_rebind_and_retained_replay = staticmethod(_checks.test_cluster_split_standalone_rebind_and_retained_replay)
    test_cluster_split_graph_contract = staticmethod(_checks.test_cluster_split_graph_contract)


@pytest.mark.L0
@requires_dsl
@requires_rubin
class TestD192PhysicalOrigins:
    """Independent Q/K/V/O/Stats offsets through the native CI entrypoint."""

    import sdpa_d192_origins as _checks

    test_independent_origins = staticmethod(_checks.test_independent_origins)
    test_split_independent_origins = staticmethod(_checks.test_split_independent_origins)
    test_split_origins_require_matching_extension = staticmethod(_checks.test_split_origins_require_matching_extension)


@pytest.mark.L0
@requires_dsl
@requires_rubin
class TestD64ThdSplit:
    """Nonpaged D64 split and physical origins through the native CI entrypoint."""

    import sdpa_d64_thd_split as _checks

    test_explicit_contract_and_template = staticmethod(_checks.test_explicit_contract_and_template)
    test_origins_and_replay = staticmethod(_checks.test_origins_and_replay)
    test_proper_divisor_pack_replay = staticmethod(_checks.test_proper_divisor_pack_replay)
    test_standalone_compact_replay = staticmethod(_checks.test_standalone_compact_replay)


@pytest.mark.L0
@requires_dsl
@requires_rubin
class TestNativeScalarTailSplit:
    """Run native regression coverage from the architecture CI entrypoint."""

    import sdpa_scalar_tail_split as _checks

    test_half_scalar_tail_explicit_candidate_admission = staticmethod(_checks.test_half_scalar_tail_explicit_candidate_admission)
    test_half_scalar_tail_graph_overrides_and_replay = staticmethod(_checks.test_half_scalar_tail_graph_overrides_and_replay)


@pytest.mark.L0
@requires_dsl
@requires_rubin
class TestNativePagedNarrow:
    """Paged THD N64 admission and native lifecycle through the CI entry."""

    import native_d128_paged_narrow_sm107_test_utils as _checks

    test_admission_and_record = staticmethod(_checks.test_admission_and_record)
    test_origins_rebind_and_replay = staticmethod(_checks.test_origins_rebind_and_replay)


@pytest.mark.L0
@requires_dsl
@requires_rubin
class TestNativeD256PhysicalOrigins:
    """Exercise native unsplit physical origins from the architecture CI entry."""

    from native_d256_origins_sm107_checks import test_native_d256_independent_origins

    test_native_d256_independent_origins = staticmethod(test_native_d256_independent_origins)


@pytest.mark.L0
@requires_dsl
@requires_rubin
class TestNativeSingleQ:
    """Explicit one-Q configuration through the native CI entry."""

    import native_single_q_sm107_checks as _checks

    test_one_q_origins = staticmethod(_checks.test_one_q_origins)
    test_one_q_public_identity_and_domain = staticmethod(_checks.test_one_q_public_identity_and_domain)
    test_one_q_forced_rescale = staticmethod(_checks.test_one_q_forced_rescale)


@pytest.mark.L0
@requires_dsl
@requires_rubin
class TestNativeSingleQPaged:
    """Exercise explicit paged one-Q topology from the architecture CI entry."""

    from native_single_q_paged_sm107_checks import test_paged_one_q_origins

    test_paged_one_q_origins = staticmethod(test_paged_one_q_origins)


@pytest.mark.L0
@requires_dsl
@requires_rubin
class TestNativeCausalZeroTail:
    """Run causal suffix and phase-reuse checks in the native CI entry."""

    from native_causal_zero_tail_sm107_checks import test_causal_tail_origins_and_replay

    test_causal_tail_origins_and_replay = staticmethod(test_causal_tail_origins_and_replay)


@requires_rubin
class TestNativeD512Fp8Paged:
    """Native page loads retain split/pack, dynamic binding and replay contracts."""

    from test_sdpa_fwd_paged_sm100 import (
        test_paged_graph_fp8_d512_boundaries as _bounds,
        test_paged_graph_fp8_d512_head_envelope as _envelope,
    )
    from test_sdpa_fp8_d512_paged_determinism import (
        test_fp8_d512_paged_replay_and_batch_invariance as _repeat,
        test_fp8_d512_paged_golden as _golden,
    )
    from sdpa_fp8_d512_paged_sm107 import paged_capture, native_paged_contract, paged_half_softmax, paged_half_golden

    test_boundaries = staticmethod(_bounds)
    test_head_envelope = staticmethod(_envelope)
    test_replay_and_batch_invariance = staticmethod(_repeat)
    test_golden = staticmethod(_golden)
    test_strides_and_capture = staticmethod(paged_capture)
    test_contract = staticmethod(native_paged_contract)
    test_half_softmax = staticmethod(paged_half_softmax)
    test_half_golden = staticmethod(paged_half_golden)


@requires_rubin
class TestNativeSmallMidFp8Paged:
    """The D64/D128/D192xD128 multi-Q and D256 single-Q bodies over page pools, through the shared paged FP8 harness."""

    from test_sdpa_fwd_paged_sm100 import (
        test_paged_graph_fp8_matches_reference as _reference,
        test_paged_graph_fp8_output_dtypes as _outputs,
        test_paged_graph_fp8_long_kv_heuristic_splits as _long_kv,
        test_paged_graph_fp8_d64_envelope as _d64,
        test_paged_graph_fp8_causal_s_q as _causal,
        test_paged_graph_fp8_sliding_window as _window,
        test_paged_graph_fp8_sink as _sink,
        test_paged_graph_fp8_d256_page_boundaries as _d256_pages,
        test_paged_graph_fp8_d256_persistent_batch_lengths as _d256_persistent,
    )

    test_reference = staticmethod(_reference)
    test_output_dtypes = staticmethod(_outputs)
    test_long_kv_splits = staticmethod(_long_kv)
    test_d64 = staticmethod(_d64)
    test_causal = staticmethod(_causal)
    test_sliding_window = staticmethod(_window)
    test_sink = staticmethod(_sink)
    test_d256_page_boundaries = staticmethod(_d256_pages)
    test_d256_persistent_batch_lengths = staticmethod(_d256_persistent)

    from test_sdpa_fp8_d512_paged_determinism import test_fp8_paged_replay_and_batch_invariance as _determinism

    test_replay_and_batch_invariance = staticmethod(_determinism)

    @pytest.mark.L0
    @pytest.mark.parametrize("d", [128, 192, 256])
    def test_half_softmax(self, d):
        import cudnn
        from test_sdpa_fwd_paged_sm100 import _run_graph_fp8

        d_v = 128 if d == 192 else d
        _run_graph_fp8(3, 8, 2, d, 16, 5, [65, 0, 33], True, s_q=2, causal="bottom_right", softmax_precision=cudnn.data_type.HALF, d_v=d_v)

    @pytest.mark.L0
    def test_d96_envelope(self):
        from test_sdpa_fwd_paged_sm100 import _run_graph_fp8

        _run_graph_fp8(2, 8, 2, 96, 16, 4, [50, 33], False, s_q=4)

    @staticmethod
    def _d192_sinks(h, sink):
        return torch.linspace(-4.0, 4.0, h, device="cuda", dtype=torch.float32).view(1, h, 1, 1) if sink else None

    @pytest.mark.L0
    @pytest.mark.parametrize("split", [1, 4])
    @pytest.mark.parametrize("sink", [False, True], ids=["nosink", "sink"])
    def test_d192_window_decode(self, split, sink):
        """D192/V128 pools run the D128-family body at its D192 flavor (cga2): GQA 16:4 windowed decode, split and unsplit."""
        from test_sdpa_fwd_paged_sm100 import _run_graph_fp8

        _run_graph_fp8(
            3,
            16,
            4,
            192,
            64,
            256,
            [16000, 300, 9000],
            True,
            d_v=128,
            s_q=1,
            causal="bottom_right",
            window_left=128,
            sinks=self._d192_sinks(16, sink),
            explicit_split=split,
            out_dt=torch.bfloat16,
            stats=True,
        )

    @pytest.mark.L0
    def test_d192_default_walk(self):
        """Unpinned: the D192/V128 FP8 owner is ranked first over pools and serves the graph."""
        from test_sdpa_fwd_paged_sm100 import _run_graph_fp8

        _run_graph_fp8(
            8,
            16,
            4,
            192,
            64,
            64,
            [4000, 100, 513, 2048, 1, 0, 3000, 64],
            True,
            d_v=128,
            s_q=1,
            causal="bottom_right",
            window_left=128,
            sinks=self._d192_sinks(16, True),
            pin=False,
            stats=False,
        )

    @pytest.mark.L1
    @pytest.mark.parametrize("page_size", [16, 32, 64, 128, 256])
    @pytest.mark.parametrize("hnd", [False, True], ids=["NHD", "HND"])
    def test_d192_pages(self, page_size, hnd):
        from test_sdpa_fwd_paged_sm100 import _run_graph_fp8

        _run_graph_fp8(5, 8, 2, 192, page_size, -(-1100 // page_size), [300, 77, 0, 1, 1024], hnd, d_v=128, stats=True)

    @pytest.mark.L1
    @pytest.mark.parametrize("align", ["top_left", "bottom_right"])
    @pytest.mark.parametrize("out_dt", [torch.float8_e4m3fn, torch.float16], ids=["e4m3", "f16"])
    @pytest.mark.parametrize("pack", [False, True], ids=["unpacked", "packed"])
    def test_d192_causal_mtp(self, align, out_dt, pack):
        from test_sdpa_fwd_paged_sm100 import _run_graph_fp8

        _run_graph_fp8(6, 16, 2, 192, 32, 128, [0, 1, 17, 130, 1000, 4065], True, d_v=128, s_q=4, causal=align, out_dt=out_dt, explicit_pack=pack, stats=True)

    @pytest.mark.L0
    def test_d192_replay_and_batch_invariance(self):
        from test_sdpa_fp8_d512_paged_determinism import _check_replay_and_batch_invariance, _runner

        run, _ = _runner(d=192, d_v=128, page=16, split=2, hnd=True, in_key="e4m3", dtype=torch.bfloat16)
        _check_replay_and_batch_invariance(run)

    @pytest.mark.L0
    @pytest.mark.gpu_exclusive
    @pytest.mark.xdist_group("gpu_exclusive")
    def test_d192_refilled_ring_warm_stress(self):
        from test_sdpa_fwd_paged_sm100 import _run_graph_fp8
        from warm_stress import StressCase, assert_warm_stress

        b = 160
        g, vp, ws, bufs, _ = _run_graph_fp8(b, 8, 2, 192, 64, 32, [2048] * b, True, d_v=128, s_q=4, explicit_pack=True, explicit_split=1, return_case=True)
        # Sixteen KV tiles traverse the four-slot ring four times within each work item.
        assert_warm_stress(
            StressCase(
                "SM107 D192/V128 FP8 page pools",
                lambda: g.execute(vp, ws),
                {"o": bufs["o"].transpose(1, 2), "stats": bufs["lse"], "amax_o": bufs["amax_o"]},
                thread_blocks=b * 2 * 2,
                refills_per_launch=4,
            ),
            warm=256,
            poisoned=256,
        )


# D512 backward is included by this explicitly selected SM107 CI file.
import d512_fp8_bwd_checks as d512_checks


@requires_rubin
class TestD512Fp8Backward:
    @pytest.fixture
    def d512(self, monkeypatch):
        from cudnn.frost.buffers import cutedsl_state
        from cudnn.sdpa.bwd.d512_fp8_contract import environment_error

        error = environment_error(torch.cuda.get_device_capability(), cutedsl_state()[1])
        if error is not None:
            pytest.skip(error)
        import test_sdpa_bwd_fp8_sm107 as fp8

        monkeypatch.setattr(fp8, "_D", 512)
        monkeypatch.setattr(fp8, "_ENGINE", "sdpa_bwd_d512_fp8")
        return fp8

    test_unsupported_graphs_decline = staticmethod(d512_checks.test_unsupported_graphs_decline)
    test_graph_numerics = staticmethod(d512_checks.test_graph_numerics)
    test_replay_batch_and_golden = staticmethod(d512_checks.test_replay_batch_and_golden)
    test_non_reciprocal_s_scales = staticmethod(d512_checks.test_non_reciprocal_s_scales)


# Architecture CI entry for the shared exact-D512 block-scale contract.
import d512_mxfp8_bwd_checks as d512_mx_checks


@requires_rubin
class TestD512Mxfp8Backward:
    @pytest.fixture
    def d512_mx(self, monkeypatch):
        from cudnn.frost.buffers import cutedsl_state
        from cudnn.sdpa.bwd.d512_fp8_contract import environment_error

        error = environment_error(torch.cuda.get_device_capability(), cutedsl_state()[1])
        if error is not None:
            pytest.skip(error)
        import test_sdpa_bwd_mxfp8_sm100 as mx

        monkeypatch.setattr(mx, "_ENGINE", "sdpa_bwd_d512_mxfp8")
        original = mx._plan_index
        monkeypatch.setattr(mx, "_plan_index", lambda graph: original(graph, "sdpa_bwd_d512_mxfp8"))
        return mx

    test_graph_numerics = staticmethod(d512_mx_checks.test_graph_numerics)
    test_declines_unsupported = staticmethod(d512_mx_checks.test_declines_unsupported)
    test_replay_batch_and_golden = staticmethod(d512_mx_checks.test_replay_batch_and_golden)


# Half D512 THD backward on the cc 10.7 row: one case per variant, run on the row's own stage-2 arm.
import test_sdpa_bwd_sm107_d512_determinism as _d512_half_det
import test_sdpa_bwd_thd_origins_sm100 as _thd_origins
import test_sdpa_bwd_thd_sm100 as _thd_bwd

stage2_datapath = _thd_bwd.stage2_datapath  # fixture of the re-exported tests


@requires_rubin
class TestD512HalfThdBackward:
    test_packed = staticmethod(_thd_bwd.test_graph_thd_self_attention)
    test_stats_packings = staticmethod(_thd_bwd.test_graph_thd_stats_packings)
    test_gqa = staticmethod(_thd_bwd.test_graph_thd_gqa)
    test_bottom_right = staticmethod(_thd_bwd.test_graph_thd_causal_bottom_right)
    test_head_chunk_claim_reset = staticmethod(_thd_bwd.test_graph_thd_forced_head_chunks_publish_live_and_reseed_the_claim_counter)
    test_ragged_offsets_rebind_and_replay = staticmethod(_thd_origins.test_origins_rebind_and_replay)
    test_ragged_offsets_replay_and_batch_invariance = staticmethod(_d512_half_det.test_thd_origins_replay_and_batch_invariance)
    test_ragged_offsets_golden = staticmethod(_d512_half_det.test_thd_origins_golden)


@pytest.mark.L0
@requires_dsl
@requires_rubin
class TestMixedFp8Kv:
    """Native mixed K/V coverage in the architecture CI's selected entry."""

    from mixed_kv_sm107_cases import (
        d512_mqa,
        d512_replay_batch_golden,
        d512_admission,
        d512_dense_paged,
        d512_standalone,
        d256_admission,
        graph_admission,
        d256_standalone,
        d256_single_q,
        d256_replay_batch_golden,
        d256_dense_paged,
        d64_admission,
        d64_dense_paged,
        d64_thd_origins,
        d64_standalone,
        d64_replay_batch_golden,
        d64_thd_batch_golden,
        d64_single_q,
        native_resources,
        dense_paged,
        paged_origins,
        thd_origins,
        thd_uniform_control,
        thd_cga1_origins,
        single_q,
        single_q_unsplit,
        single_q_sink,
        compact_split,
        dense_paged_native,
        uniform_control,
    )

    test_d512_mqa = staticmethod(d512_mqa)
    test_d512_replay_batch_golden = staticmethod(d512_replay_batch_golden)
    test_d512_admission = staticmethod(d512_admission)
    test_d512_dense_paged = staticmethod(d512_dense_paged)
    test_d512_standalone = staticmethod(d512_standalone)
    test_d256_dense_paged = staticmethod(d256_dense_paged)
    test_d256_single_q = staticmethod(d256_single_q)
    test_d256_replay_batch_golden = staticmethod(d256_replay_batch_golden)
    test_d256_admission = staticmethod(d256_admission)
    test_d256_standalone = staticmethod(d256_standalone)
    test_d64_admission = staticmethod(d64_admission)
    test_d64_dense_paged = staticmethod(d64_dense_paged)
    test_d64_thd_origins = staticmethod(d64_thd_origins)
    test_d64_standalone = staticmethod(d64_standalone)
    test_d64_replay_batch_golden = staticmethod(d64_replay_batch_golden)
    test_d64_thd_batch_golden = staticmethod(d64_thd_batch_golden)
    test_d64_single_q = staticmethod(d64_single_q)
    test_graph_admission = staticmethod(graph_admission)
    test_native_resources = staticmethod(native_resources)
    test_dense_paged = staticmethod(dense_paged)
    test_paged_origins = staticmethod(paged_origins)
    test_thd_origins = staticmethod(thd_origins)
    test_thd_uniform_control = staticmethod(thd_uniform_control)
    test_thd_cga1_origins = staticmethod(thd_cga1_origins)
    test_single_q = staticmethod(single_q)
    test_single_q_unsplit = staticmethod(single_q_unsplit)
    test_single_q_sink = staticmethod(single_q_sink)
    test_compact_split = staticmethod(compact_split)
    test_dense_paged_native = staticmethod(dense_paged_native)
    test_uniform_control = staticmethod(uniform_control)


@requires_rubin
@pytest.mark.L0
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("group", [32, 64])
def test_coalesced_split_replay_batch_golden(dtype_name, group):
    from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
    from native_d128_dense_paged_determinism import _runner

    run, inputs = _runner(dtype_name, dtype_name, 2, 4, 128, head_dim=512, num_q_heads=2 * group)
    target = assert_replays(lambda: run([0]), repeats=4)
    for order in ([1, 0, 2], [2, 1, 0], [0, 1, 0, 2, 3], [4, 0, 3], [1] * 16 + [0] + [2] * 16):
        actual = snapshot(run(order))
        for row, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise({name: actual[name][row : row + 1] for name in target}, target, f"batch row {row}")
    run([0, 1, 2, 3, 4], capture=True)
    actual = assert_replays(lambda: run([0, 1, 2]), repeats=3)
    assert_golden(f"sdpa-half-d512-paged-coalesced-{dtype_name}-g{group}-split4", inputs, actual)


import sdpa_bwd_fp8_d192_sm107 as _d192_bwd_checks

ds_knob = _d192_bwd_checks.ds_knob
test_stage3_tile_rule_fp8_d192 = pytest.mark.cpu_only_test(_d192_bwd_checks.test_stage3_tile_rule_fp8_d192)


@requires_rubin
class TestNativeFp8D192Bwd:
    """Run the D192/V128 per-tensor fp8 backward pair checks in the native CI entry."""

    test_native_stage3 = staticmethod(_d192_bwd_checks.test_d192_native_stage3_matches_the_oracle_and_the_d256_row)


import d192_fp8_pair_checks as _d192_pair_checks


@requires_rubin
class TestNativeFp8D192Pair:
    """Run the ``sdpa_bwd_sm100_d192_fp8`` kernel pair checks in the native CI entry."""

    @pytest.fixture
    def sm100_row(self, monkeypatch):
        import test_sdpa_bwd_fp8_sm107 as fp8

        monkeypatch.setattr(fp8, "_ENGINE", "sdpa_bwd_sm100_d192_fp8")
        monkeypatch.setattr(fp8, "_D", 192)
        return fp8

    test_dense = staticmethod(_d192_pair_checks.test_dense)
    test_causal = staticmethod(_d192_pair_checks.test_causal)
    test_non_tile_multiple_seqlens = staticmethod(_d192_pair_checks.test_non_tile_multiple_seqlens)
    test_amax_subsets = staticmethod(_d192_pair_checks.test_amax_subsets)
    test_repeated_launches_are_bitwise = staticmethod(_d192_pair_checks.test_repeated_launches_are_bitwise)
    test_causal_empty_kv_tiles = staticmethod(_d192_pair_checks.test_causal_empty_kv_tiles)
    test_negative_scale_declined_at_check = staticmethod(_d192_pair_checks.test_negative_scale_declined_at_check)
    test_explicit_attn_scale = staticmethod(_d192_pair_checks.test_explicit_attn_scale)
