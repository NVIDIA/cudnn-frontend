# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select a stable PR witness for each axis value and specified parameter interaction."""

from collections import defaultdict
from pathlib import Path

# Keys use the collected class and method so that architecture-specific re-exports keep their own coverage.
_INTERACTIONS = {
    "test_sdpa_bias_sm90.py::test_sm90_bias_rebind_capture": "engine+dtype broadcast+bias_fp32 mask",
    "test_sdpa_fp8_sm107.py::TestMixedFp8Kv::test_d256_dense_paged": "qdtype+kvdtype layout+splits",
    "test_sdpa_fp8_sm107.py::TestMixedFp8Kv::test_d512_dense_paged": "qdtype+kvdtype layout+splits",
    "test_sdpa_fp8_sm107.py::TestMixedFp8Kv::test_d64_dense_paged": "qdtype+kvdtype layout+splits cga+layout",
    "test_sdpa_fp8_sm107.py::TestMixedFp8Kv::test_dense_paged_native": "qdtype+kvdtype cga+splits",
    "test_sdpa_fp8_sm107.py::TestNativeD192Fp8HeadPadding::test_rebind_and_replay": "d+dv dtype+output split+pack",
    "test_sdpa_fp8_sm107.py::TestNativeD512Fp8Pack::test_rebind_and_replay": "case dtype+output",
    "test_sdpa_fp8_sm107.py::TestNativeD512Fp8Split::test_rebind_and_replay": "case+split dtype+output split+pack",
    "test_sdpa_fp8_sm107.py::TestPreparedSm107Fp8::test_sm107_fp8_rebind": "d+dv+thd dtype+output_dtype stats+amax",
    "test_sdpa_fwd_bi.py::test_phases_agree_fp8_kv": "d+kv_dtype dtype+kv_dtype",
    "test_sdpa_fwd_dsl_sm100.py::test_dsl_sm100_combo": "flavor+dtype+mask+layout flavor+d512_arm heads+sink",
    "test_sdpa_fwd_fp8_sm100.py::TestD192Fp8HeadPadding::test_rebind_and_replay": "d+dv dtype+output split+pack",
    "test_sdpa_fwd_fp8_sm100.py::TestD256Fp8HeadPadding::test_dense_rebind_replay": "d+dv dtype+output",
    "test_sdpa_fwd_fp8_sm100.py::TestD256Fp8HeadPadding::test_paged_rebind_replay": "d+dv dtype+output k_hnd+v_hnd page+split",
    "test_sdpa_fwd_paged_sm100.py::test_paged_independent_pool_layouts": "d+d_v k_hnd+v_hnd dtype+cga split+s_q",
    "test_sdpa_fwd_small_mxfp8_explicit_engines.py::test_public_record_rebuild_rebind_and_retained_capture": "dim+cga thd+split dtype+output",
    "test_sdpa_prepared_fp8.py::test_prepared_fp8_rebind_scales_and_buffers": "d+dv+thd dtype+output_dtype stats+amax",
    "test_sdpa_prepared_fp8_paged.py::test_prepared_fp8_paged_rebind": "dtype+in_key hnd+split d",
    "test_sdpa_prepared_mxfp8.py::test_prepared_mxfp8_rebind_scales_and_buffers": "d+dv+thd dtype+output_dtype stats+amax",
    "test_sdpa_prepared_sm120_fp8.py::test_sm120_fp8_rebind_scales_and_buffers": "dtype+output_dtype d+dv+thd",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind": "d+dtype ql+splits packed+hnd window+causal",
    "test_sdpa_prepared_thd.py::test_packed_thd_grid_capture_changes_lengths": "geometry page+hnd dtype+hnd",
    "test_sdpa_prepared_thd.py::test_paged_thd_split_capture_lengths_and_stats": "geometry dtype+hnd stats_layout+stats_log2",
    "test_sdpa_prepared_thd.py::test_thd_lpt_paged_capture_changes_full_and_prefix_lengths": "d+cga page+hnd dtype+hnd",
}

# These THD configurations keep distinct page, layout and scheduler cases across the two serving architectures.
_THD_WITNESSES = {
    "test_sdpa_prepared_thd.py::test_paged_thd_split_capture_lengths_and_stats[d128_split-NH-False-3-128-dtype1-True]",
    "test_sdpa_prepared_thd.py::test_paged_thd_split_capture_lengths_and_stats[d128_split_gqa-NH-False-2-128-dtype1-True]",
    "test_sdpa_prepared_thd.py::test_paged_thd_split_capture_lengths_and_stats[d256_packed_gqa-NH-False-1-128-dtype0-True]",
    "test_sdpa_prepared_thd.py::test_paged_thd_split_capture_lengths_and_stats[d256_packed_gqa-padded-False-1-128-dtype1-False]",
    "test_sdpa_prepared_thd.py::test_paged_thd_split_capture_lengths_and_stats[d256_split_b1-NH-True-3-16-dtype1-False]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[128-None-False-None-19-1-False-dtype0-False]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[128-None-False-None-19-1-False-dtype1-False]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[256-2-False-None-19-3-False-dtype0-False]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[256-2-False-None-19-3-False-dtype0-True]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[256-2-False-None-19-3-False-dtype1-False]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[256-2-False-None-19-3-False-dtype1-True]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[256-2-True-None-19-3-False-dtype0-False]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[256-2-True-None-19-3-False-dtype0-True]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[256-2-True-None-19-3-False-dtype1-False]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[256-2-True-None-19-3-False-dtype1-True]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[256-None-False-None-19-1-False-dtype1-False]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[256-None-True-None-19-1-False-dtype0-True]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[64-1-True-15-19-3-True-dtype1-True]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[single-query-prefill-dtype0-False]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[single-query-prefill-dtype0-True]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[single-query-prefill-dtype1-False]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[single-query-prefill-dtype1-True]",
    "test_sdpa_prepared_thd.py::test_thd_lpt_paged_capture_changes_full_and_prefix_lengths[128-1-16-dtype1-False]",
    "test_sdpa_prepared_thd.py::test_thd_lpt_paged_capture_changes_full_and_prefix_lengths[128-2-128-dtype0-False]",
    "test_sdpa_prepared_thd.py::test_thd_lpt_paged_capture_changes_full_and_prefix_lengths[128-2-16-dtype1-False]",
    "test_sdpa_prepared_thd.py::test_thd_lpt_paged_capture_changes_full_and_prefix_lengths[64-2-128-dtype0-True]",
}

# Retain each directly observed public-plan witness independently of the parameter cover.
_PLAN_WITNESSES = {
    "test_sdpa_fwd_dsl_sm100.py::test_dsl_sm100_combo[two_by_two-dsv4-bf16-gqa-nosink-dense-swa_br]",
    "test_sdpa_fwd_dsl_sm100.py::test_dsl_sm100_combo[two_by_two-dsv4-bf16-mha-sink-dense-band]",
    "test_sdpa_prepared_thd.py::test_paged_thd_split_capture_lengths_and_stats[d128_split_mixed-HN-True-3-128-dtype0-True]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[128-1-False-None-19-1-False-dtype0-False]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[64-1-False-None-19-3-True-dtype1-False]",
    "test_sdpa_prepared_thd.py::test_native_paged_thd_capture_and_rebind[64-1-True-15-19-3-True-dtype0-False]",
    "test_sdpa_prepared_thd.py::test_thd_lpt_paged_capture_changes_full_and_prefix_lengths[128-1-128-dtype0-False]",
    "test_sdpa_prepared_thd.py::test_thd_lpt_paged_capture_changes_full_and_prefix_lengths[256-2-128-dtype0-False]",
    "test_sdpa_prepared_thd.py::test_thd_lpt_paged_capture_changes_full_and_prefix_lengths[256-2-16-dtype0-False]",
    "test_sdpa_fp8_sm107.py::TestMixedFp8Kv::test_d64_dense_paged[2-dense-1-qdtype0-kvdtype0]",
    "test_sdpa_fp8_sm107.py::TestMixedFp8Kv::test_dense_paged_native[2-1-qdtype0-kvdtype0]",
    "test_sdpa_bias_sm90.py::test_sm90_bias_rebind_capture[sdpa_fwd_sm90_f16_three_wg-dtype0-False-broadcast0-none]",
    "test_sdpa_fwd_paged_sm100.py::test_paged_independent_pool_layouts[256-256-2-3-2-dtype1-1-False-True]",
    "test_sdpa_fwd_small_mxfp8_explicit_engines.py::test_public_record_rebuild_rebind_and_retained_capture[192-1-True-1-output0-dtype0]",
}


def _grid_cover(cases, interactions, smoke):
    groups = [tuple(group.split("+")) for group in interactions.split()]
    keys = {}
    kept = set()
    for item in cases:
        params = item.callspec.params
        node = item.nodeid.removeprefix("sdpa/frost/")
        # A case may have additional fixture parameters, e.g. the D512 dispatch arm.
        spans = [(name,) for name in params] + groups
        cells = {(span, tuple(repr(params[name]) for name in span)) for span in spans}
        if item.originalname == "test_dsl_sm100_combo":
            if item.module._sm100_combo_l0(params["dtype"], params["heads"], params["sink"], params["layout"], params["mask"]):
                cells.update({("sm100", cell) for cell in cells})
            if params["flavor"] == 64 and params["layout"] == "thd":
                kept.add(node)
        if item.nodeid in smoke or node in _THD_WITNESSES:
            kept.add(node)
        keys[node] = cells

    remaining = set().union(*keys.values())
    for node in kept:
        remaining.difference_update(keys[node])
    while remaining:
        best = min(keys, key=lambda node: (-len(keys[node] & remaining), node))
        kept.add(best)
        remaining.difference_update(keys[best])
    return kept | _PLAN_WITNESSES


def select_pr_grids(config, items):
    from sdpa.ci_mode import mhas_random_fraction

    if mhas_random_fraction() == 1:
        return

    by_function = defaultdict(list)
    for item in items:
        name = item.nodeid.partition("[")[0].removeprefix("sdpa/frost/")
        if name in _INTERACTIONS:
            by_function[name].append(item)
    if not by_function:
        return

    tier_dir = Path(__file__).resolve().parents[2] / "tiers"
    smoke = {line.strip() for path in tier_dir.glob("smoke_cc*.txt") for line in path.read_text().splitlines()}
    drop = set()
    for name, cases in by_function.items():
        kept = _grid_cover(cases, _INTERACTIONS[name], smoke)
        drop.update(item for item in cases if item.nodeid.removeprefix("sdpa/frost/") not in kept and item.get_closest_marker("L0") is not None)
    if drop:
        config.hook.pytest_deselected(items=[item for item in items if item in drop])
        items[:] = [item for item in items if item not in drop]
