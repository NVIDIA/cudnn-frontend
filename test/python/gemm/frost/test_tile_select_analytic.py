# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline (no-GPU) checks for the analytic tile/cluster selection.

There is ONE selection path for every graph type, so these cover the support constraints
that used to sit around the old N-bucket rule rather than a single branch of it.
Selection is pure geometry, so every invariant is checkable on CPU:
  * whatever it returns must be a real CATALOG entry;
  * it must never emit a geometry the kernel templates cannot run
    (2-CTA needs an even cluster M; block-scale needs 128-multiples);
  * multi-GEMM must stay inside the shared N budget, on cta_group=1;
  * N-major B must get a per-CTA N extent that is a whole number of swizzle groups;
  * ``K`` is optional, and omitting it must still resolve to a runnable config.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from gemm_test_utils import requires_sm100_tree
from cudnn.gemm.frost.tile_config import as_mma_tile_k, as_pipeline, by_name, select_config
from gemm_test_utils import requires_sm100

MS = (1, 4, 16, 32, 64, 96, 128, 129, 256, 512, 1024, 4096)
NS = (32, 64, 128, 256, 512, 1024, 4096, 8192, 10240)
KS = (256, 1024, 2048, 4096, 8192)


def _plain_strategy_chain(M=128, N=128, K=4096, batch=1):
    from cudnn.gemm.frost.fusion_ir import FusionChain, MatmulSpec, OutputSpec

    return FusionChain(
        matmul=MatmulSpec(M=M, N=N, K=K, batch=batch, a_batch=batch, b_batch=batch),
        output_specs=[OutputSpec(source_ref=-1, dtype="bf16")],
    )


def _strategy_device(arch=100, name="NVIDIA B200", sm_count=148):
    from cudnn.gemm.frost.planning import DeviceProperties

    return DeviceProperties(arch=arch, name=name, sm_count=sm_count, l2_bytes=132644864)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_every_cost_profile_lies_inside_the_published_planner_envelope():
    """``tile_config`` publishes the planner's shape envelope (``PLANNER_MN_BOUNDS`` / ``PLANNER_K_BOUNDS`` / ``PLANNER_MAX_BATCH``, the
    ``CostProfile`` defaults) for host-side resolvers that must not import this module -- the gated attention block's projection driver names
    the engine's baseline pick directly for a shape outside it.  A profile with WIDER bounds would let ``profile_for`` claim a shape such a
    resolver reads as baseline-only, so every profile stays inside the envelope, and ``planner_may_claim`` agrees with ``profile_for`` at the
    envelope's edges on a plain chain a calibrated profile owns."""
    from cudnn.gemm.frost import planning
    from cudnn.gemm.frost.tile_config import PLANNER_K_BOUNDS, PLANNER_MAX_BATCH, PLANNER_MN_BOUNDS, planner_may_claim

    assert planning._PROFILES
    for key, profile in planning._PROFILES.items():
        assert PLANNER_MN_BOUNDS[0] <= profile.mn_bounds[0] <= profile.mn_bounds[1] <= PLANNER_MN_BOUNDS[1], key
        assert PLANNER_K_BOUNDS[0] <= profile.k_bounds[0] <= profile.k_bounds[1] <= PLANNER_K_BOUNDS[1], key
        assert profile.max_batch <= PLANNER_MAX_BATCH, key
    config = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma")
    device = _strategy_device()
    (lo, hi), (klo, khi) = PLANNER_MN_BOUNDS, PLANNER_K_BOUNDS
    cells = (
        (lo, lo, klo, 1),
        (hi, hi, khi, PLANNER_MAX_BATCH),
        (lo - 1, lo, klo, 1),
        (lo, hi + 1, klo, 1),
        (lo, lo, klo - 1, 1),
        (hi, hi, khi + 1, 1),
        (lo, lo, klo, PLANNER_MAX_BATCH + 1),
    )
    for M, N, K, batch in cells:
        claimed = planning.profile_for(_plain_strategy_chain(M=M, N=N, K=K, batch=batch), config, device) is not None
        assert claimed is planner_may_claim(M, N, K, batch), (M, N, K, batch)
    assert sum(planner_may_claim(*c) for c in cells) == 2


@pytest.fixture(params=["b200", "rubin"])
def calibrated_device(request):
    if request.param == "rubin":
        return replace(_strategy_device(107, "NVIDIA Graphics Device", 208), l2_bytes=125829120)
    return _strategy_device()


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("dtype,block_size,sf_dtype", [("fp4_e2m1", 16, "fp8_e4m3"), ("fp4_e2m1", 32, "fp8_e8m0"), ("fp8_e4m3", 32, "fp8_e8m0")])
def test_block_scale_joint_profile_and_legal_geometry(calibrated_device, dtype, block_size, sf_dtype):
    from cudnn.gemm.frost import planning
    from cudnn.gemm.frost.tile_config import as_mma_tile_k

    chain = _block_scaled_chain(M=128, N=256, K=4096, quantized=False)
    chain = replace(
        chain,
        matmul=replace(chain.matmul, a_dtype=dtype, b_dtype=dtype),
        block_scale=replace(
            chain.block_scale,
            a_dtype=dtype,
            b_dtype=dtype,
            block_size_a=(1, block_size),
            block_size_b=(block_size, 1),
            sf_dtype_a=sf_dtype,
            sf_dtype_b=sf_dtype,
        ),
    )
    device = calibrated_device
    baseline = select_config(128, 256, 1, K=4096, block_scale=True, sm_count=device.sm_count)
    baseline = as_mma_tile_k(baseline, 64 if device.arch == 107 else 32)
    profile = planning.profile_for(chain, baseline, device)
    assert profile is not None
    configs = planning.candidate_configs(chain, baseline, device, profile)
    assert {cfg.swap_ab for cfg in configs} == {False, True}
    assert all(cfg.mma_tile_m % 128 == cfg.mma_tile_n % 128 == 0 for cfg in configs)
    assert all(cfg.mma_tile_k_bytes == baseline.mma_tile_k_bytes for cfg in configs)
    assert any(cfg.split_k_slices == 3 for cfg in configs)
    assert len(planning.select_strategies(chain, baseline, device=device, probe=lambda chain, config: None)) == 8


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_block_scale_cost_accounts_for_padded_scale_storage_and_staging():
    from cudnn.gemm.frost.planning import cost_features, split_candidates

    chain = _block_scaled_chain(M=160, N=192, K=1088, quantized=False)
    config = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma")
    nv = cost_features(chain, config, _strategy_device())
    mx = cost_features(replace(chain, block_scale=replace(chain.block_scale, block_size_a=(1, 32), block_size_b=(32, 1))), config, _strategy_device())
    assert nv.scale_input_mb == 2 * 256 * 68 / 1e6
    assert mx.scale_input_mb == 2 * 256 * 36 / 1e6
    assert nv.scale_stage_kb == 2 * mx.scale_stage_kb
    assert nv.input_mb == mx.input_mb == 1088 * (160 + 192) / 2e6
    assert list(split_candidates(chain, config)) == [1, 2, 3, 4, 5]


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "a_dtype,b_dtype", [("fp4_e2m1", "fp4_e2m1"), ("fp8_e4m3", "fp8_e4m3"), ("fp8_e5m2", "fp8_e5m2"), ("fp8_e4m3", "fp8_e5m2"), ("fp8_e5m2", "fp8_e4m3")]
)
@pytest.mark.parametrize("out_dtype", ["bf16", "fp16"])
def test_block_scale_profiles_share_widths_and_preserve_unmeasured_paths(calibrated_device, a_dtype, b_dtype, out_dtype):
    from cudnn.gemm.frost import planning

    reference = _block_scaled_chain(M=128, N=256, K=4096, quantized=False)
    fp4 = a_dtype == "fp4_e2m1"
    bs = reference.block_scale
    if not fp4:
        bs = replace(bs, a_dtype="fp8_e4m3", b_dtype="fp8_e4m3", block_size_a=(1, 32), block_size_b=(32, 1), sf_dtype_a="fp8_e8m0", sf_dtype_b="fp8_e8m0")
        reference = replace(reference, matmul=replace(reference.matmul, a_dtype=bs.a_dtype, b_dtype=bs.b_dtype), block_scale=bs)
    chain = replace(
        reference,
        matmul=replace(reference.matmul, a_dtype=a_dtype, b_dtype=b_dtype, out_dtype=out_dtype),
        block_scale=replace(bs, a_dtype=a_dtype, b_dtype=b_dtype, sf_dtype_a="fp8_e8m0", sf_dtype_b="fp8_e8m0", block_size_a=(1, 32), block_size_b=(32, 1)),
        output_specs=[replace(reference.output_specs[0], dtype=out_dtype)],
    )
    baseline = select_config(128, 256, 1, K=4096, block_scale=True, sm_count=148)
    device = calibrated_device
    profile = planning.profile_for(reference, baseline, device)
    assert profile is not None
    assert planning.profile_for(chain, baseline, device) is profile
    if not fp4:
        assert planning.profile_for(replace(chain, block_scale=None), baseline, device) is not profile
    outside = [
        replace(chain, block_scale=replace(chain.block_scale, fake_dequant_a=True)),
        replace(chain, block_scale=replace(chain.block_scale, sfa_reorder=None)),
        replace(chain, matmul=replace(chain.matmul, accum_dtype="int32")),
        replace(
            chain,
            matmul=replace(chain.matmul, a_dtype="fp4_e2m1", b_dtype="fp8_e4m3"),
            block_scale=replace(chain.block_scale, a_dtype="fp4_e2m1", b_dtype="fp8_e4m3"),
        ),
    ]
    assert all(planning.select_strategies(view, baseline, device=device, probe=lambda chain, config: None) == [baseline] for view in outside)
    assert all(planning.profile_for(chain, baseline, _strategy_device(arch=arch)) is None for arch in (103, 110, 120))


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("input_dtype,output_dtype", [("bf16", "fp16"), ("fp16", "bf16"), ("fp16", "fp16")])
def test_same_bit_widths_share_strategy_parameters(calibrated_device, input_dtype, output_dtype):
    from cudnn.gemm.frost.planning import profile_for, select_strategies

    reference = _plain_strategy_chain(M=256, N=256, K=16384)
    chain = replace(
        reference,
        matmul=replace(reference.matmul, a_dtype=input_dtype, b_dtype=input_dtype, out_dtype=output_dtype),
        output_specs=[replace(reference.output_specs[0], dtype=output_dtype)],
    )
    config = select_config(256, 256, 1, K=16384, sm_count=148)
    device = calibrated_device
    assert profile_for(reference, config, device) is not None
    assert profile_for(chain, config, device) is profile_for(reference, config, device)
    assert select_strategies(chain, config, device=device, probe=lambda chain, config: None) == select_strategies(
        reference, config, device=device, probe=lambda chain, config: None
    )


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("a_dtype", ["fp8_e4m3", "fp8_e5m2"])
@pytest.mark.parametrize("b_dtype", ["fp8_e4m3", "fp8_e5m2"])
@pytest.mark.parametrize("output_dtype", ["bf16", "fp16"])
def test_fp8_formats_share_parameters_but_not_integer_accumulation(calibrated_device, a_dtype, b_dtype, output_dtype):
    from cudnn.gemm.frost.planning import profile_for, select_strategies

    plain = _plain_strategy_chain()
    reference = replace(plain, matmul=replace(plain.matmul, a_dtype="fp8_e4m3", b_dtype="fp8_e4m3"))
    chain = replace(
        reference,
        matmul=replace(reference.matmul, a_dtype=a_dtype, b_dtype=b_dtype, out_dtype=output_dtype),
        output_specs=[replace(reference.output_specs[0], dtype=output_dtype)],
    )
    config = select_config(128, 128, 1, K=4096, sm_count=148)
    device = calibrated_device
    profile = profile_for(reference, config, device)
    assert profile is not None
    assert profile_for(chain, config, device) is profile
    assert profile is not profile_for(plain, config, device)
    assert select_strategies(chain, config, device=device, probe=lambda chain, config: None) == select_strategies(
        reference, config, device=device, probe=lambda chain, config: None
    )
    integer = replace(chain, matmul=replace(chain.matmul, a_dtype="int8", b_dtype="int8", accum_dtype="int32"))
    assert profile_for(integer, config, device) is None


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "arch,pipeline,name,calibrated",
    [
        (100, "sm100", "NVIDIA B200", True),
        (103, "sm100", "NVIDIA B200", False),
        (107, "sm100", "NVIDIA B200", False),
        (107, "sm100", "NVIDIA Graphics Device", True),
        (107, "sm100", "NVIDIA VR NVL72", True),
        (100, "sm100", "NVIDIA Graphics Device", False),
        (107, "sm103", "NVIDIA Graphics Device", False),
        (100, "sm103", "NVIDIA B200", False),
        (120, "sm120", "NVIDIA B200", False),
        (100, "sm100", "different SKU", False),
    ],
)
def test_strategy_profiles_do_not_alias_gpu_arch_and_pipeline(arch, pipeline, name, calibrated):
    from cudnn.gemm.frost.planning import profile_for

    config = (
        by_name("CONFIG_sm103_128x128x384_128x128x48_cluster1x1_1ctamma")
        if pipeline == "sm103"
        else as_pipeline(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"), pipeline)
    )
    assert (profile_for(_plain_strategy_chain(), config, _strategy_device(arch, name)) is not None) == calibrated


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_strategy_device_facts_follow_build_device(monkeypatch):
    from cudnn.frost import device
    from cudnn.gemm.frost.planning import current_device_properties

    monkeypatch.setattr(device, "is_available", lambda: True)
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: (10, 7) if ordinal == 1 else (10, 0))
    monkeypatch.setattr(device, "device_name", lambda ordinal: f"device-{ordinal}")
    monkeypatch.setattr(device, "multiprocessor_count", lambda ordinal: 208 if ordinal == 1 else 148)
    monkeypatch.setattr(device, "l2_cache_bytes", lambda ordinal: 1 << (26 + ordinal))
    with device.build_device(1):
        facts = current_device_properties()
    assert (facts.arch, facts.name, facts.sm_count, facts.l2_bytes) == (107, "device-1", 208, 1 << 27)
    monkeypatch.setattr(device, "is_available", lambda: False)
    assert current_device_properties() is None


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_joint_candidates_include_every_integer_and_both_orientations(calibrated_device):
    from cudnn.gemm.frost.planning import candidate_configs, profile_for

    chain = _plain_strategy_chain(M=256, N=256, K=16384)
    baseline = replace(select_config(256, 256, 1, K=16384, sm_count=148), split_k_slices=4)
    device = calibrated_device
    configs = candidate_configs(chain, baseline, device, profile_for(chain, baseline, device))
    assert baseline in configs
    assert len(configs) == len(set(configs)) <= 193
    for swap in (False, True):
        assert {c.split_k_slices for c in configs if c.swap_ab == swap} == set(range(1, 33))
    assert replace(baseline, split_k_slices=13) in configs


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("K,batch,maximum", [(64, 1, 1), (129, 1, 3), (1024, 1, 16), (16384, 1, 32), (16384, 24000, 2), (16384, 60000, 1)])
def test_split_candidates_respect_k_tiles_and_grid_z(K, batch, maximum):
    from cudnn.gemm.frost.planning import split_candidates

    chain = _plain_strategy_chain(K=K, batch=batch)
    config = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma")
    assert list(split_candidates(chain, config)) == list(range(1, maximum + 1))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_dtype_width_changes_k_partition_and_input_traffic_only():
    from cudnn.gemm.frost.planning import cost_features, split_candidates

    f16 = _plain_strategy_chain(K=2048)
    f8 = replace(f16, matmul=replace(f16.matmul, a_dtype="fp8_e4m3", b_dtype="fp8_e5m2"))
    config = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma_splitK4")
    f16_cost = cost_features(f16, config, _strategy_device())
    f8_cost = cost_features(f8, config, _strategy_device())
    assert max(split_candidates(f16, config)) == 32
    assert max(split_candidates(f8, config)) == 16
    assert f16_cost.k_steps == 2 * f8_cost.k_steps
    assert f16_cost.input_mb == 2 * f8_cost.input_mb
    assert f16_cost.partial_cache_mb == f8_cost.partial_cache_mb
    assert f16_cost.reduce_steps == f8_cost.reduce_steps
    integer = replace(f8, matmul=replace(f8.matmul, a_dtype="int8", b_dtype="int8", accum_dtype="int32"))
    assert list(split_candidates(integer, config)) == [1]


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_candidate_geometry_preserves_pipeline_and_mma_k_width():
    from cudnn.gemm.frost.planning import candidate_configs, profile_for
    from cudnn.gemm.frost.tile_config import as_mma_tile_k

    chain = _plain_strategy_chain()
    baseline = as_mma_tile_k(select_config(128, 128, 1, K=4096, sm_count=148), 64)
    device = _strategy_device()
    configs = candidate_configs(chain, baseline, device, profile_for(chain, baseline, device))
    assert {cfg.pipeline for cfg in configs} == {baseline.pipeline}
    assert {cfg.mma_tile_k_bytes for cfg in configs} == {64}


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_strategy_cost_counts_cluster_padding_batch_and_integer_k():
    from cudnn.gemm.frost.planning import cost_features

    chain = _plain_strategy_chain(M=129, N=129, K=257, batch=3)
    config = by_name("CONFIG_sm100_64x32x128_64x32x32_cluster2x4_2ctamma_splitK3")
    features = cost_features(chain, config, _strategy_device(sm_count=32))
    assert features.waves == 9
    assert features.k_steps == 18
    assert features.partial_cache_mb == pytest.approx(2 * 4 * 3 * 3 * 129 * 129 / 1e6)
    assert features.partial_spill_mb == 0
    small_cache = cost_features(chain, config, replace(_strategy_device(sm_count=32), l2_bytes=0))
    assert small_cache.partial_spill_mb == features.partial_cache_mb
    assert small_cache.partial_cache_mb == 0


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_strategy_cost_uses_transformed_output_layout():
    from cudnn.gemm.frost.fusion_ir import swap_ab
    from cudnn.gemm.frost.planning import cost_features

    chain = _plain_strategy_chain(M=128, N=256)
    config = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma")
    original = cost_features(chain, config, _strategy_device())
    swapped = cost_features(swap_ab(chain), replace(config, swap_ab=True), _strategy_device())
    assert original.m_store == 0 and swapped.m_store > 0
    assert original.input_mb == swapped.input_mb


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_joint_selection_reuses_support_probe_on_original_chain():
    from cudnn.gemm.frost.planning import select_strategy

    chain = _plain_strategy_chain(M=128, N=4096, K=8192)
    baseline = select_config(128, 4096, 1, K=8192, sm_count=148)
    seen = []

    def probe(original, config):
        assert original is chain
        seen.append(config)
        if not config.swap_ab or config.split_k_slices == 4:
            raise NotImplementedError("candidate rejected by the engine")

    selected = select_strategy(chain, baseline, device=_strategy_device(), probe=probe)
    assert selected.swap_ab and selected.split_k_slices != 4
    assert any(c.split_k_slices == 4 for c in seen)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_joint_selection_does_not_hide_probe_bugs():
    from cudnn.gemm.frost.planning import select_strategy

    def probe(chain, config):
        raise RuntimeError("unsupported support probe")

    with pytest.raises(RuntimeError, match="unsupported support probe"):
        select_strategy(_plain_strategy_chain(), select_config(128, 128, 1), device=_strategy_device(), probe=probe)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("arch", [103, 110, 120])
def test_uncalibrated_architecture_preserves_existing_recommendation(arch):
    from cudnn.gemm.frost.planning import select_strategies, select_strategy

    baseline = replace(select_config(128, 128, 1, K=4096), split_k_slices=18)

    def probe(chain, config):
        pytest.fail("an uncalibrated profile must not start candidate search")

    assert select_strategy(_plain_strategy_chain(), baseline, device=_strategy_device(arch), probe=probe) is baseline
    assert select_strategies(_plain_strategy_chain(), baseline, device=_strategy_device(arch), probe=probe) == [baseline]


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_shortlist_covers_strategies_and_keeps_first_choice():
    from cudnn.gemm.frost.planning import profile_for, rank_candidates, select_strategies, select_strategy

    chain = _plain_strategy_chain(M=256, N=256, K=16384)
    baseline = replace(select_config(256, 256, 1, K=16384, sm_count=148), split_k_slices=4)
    device = _strategy_device()
    configs = select_strategies(chain, baseline, device=device, probe=lambda chain, config: None)
    assert len(configs) == len(set(configs)) == 8
    assert configs[0] == select_strategy(chain, baseline, device=device, probe=lambda chain, config: None)
    assert {cfg.swap_ab for cfg in configs} == {False, True}
    assert len({replace(cfg, split_k_slices=1, swap_ab=False) for cfg in configs}) >= 2
    assert any(cfg.split_k_slices & (cfg.split_k_slices - 1) for cfg in configs)
    ranked = rank_candidates(chain, configs[1:], device, profile_for(chain, baseline, device))
    assert configs[1:] == [cfg for _, cfg in ranked]


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_shortlist_returns_only_supported_configs_without_padding():
    from cudnn.gemm.frost.planning import select_strategies

    chain = _plain_strategy_chain()
    baseline = select_config(128, 128, 1, K=4096, sm_count=148)
    allowed = {replace(baseline, split_k_slices=slices) for slices in (7, 13)}
    seen = set()

    def probe(original, config):
        assert original is chain
        assert config not in seen
        seen.add(config)
        if config not in allowed:
            raise NotImplementedError("unsupported config")

    assert set(select_strategies(chain, baseline, device=_strategy_device(), probe=probe)) == allowed
    allowed.clear()
    seen.clear()
    with pytest.raises(NotImplementedError, match="no supported joint strategy"):
        select_strategies(chain, baseline, device=_strategy_device(), probe=probe)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_strategy_profile_preserves_unmeasured_graph_paths(calibrated_device):
    from cudnn.gemm.frost.fusion_ir import FusionOp, OutputSpec
    from cudnn.gemm.frost.planning import profile_for

    chain = _plain_strategy_chain()
    baseline = select_config(128, 128, 1)
    outside = [
        replace(chain, ops=[FusionOp("relu", parent_idx=-1)]),
        replace(chain, matmul=replace(chain.matmul, a_dtype="fp32", b_dtype="fp32")),
        replace(chain, matmul=replace(chain.matmul, b_major="n")),
        replace(chain, matmul=replace(chain.matmul, out_dtype="fp32"), output_specs=[OutputSpec(source_ref=-1, dtype="fp32")]),
        replace(chain, output_specs=[OutputSpec(source_ref=-1, dtype="bf16", stride=(128 * 128, 1, 128))]),
        _plain_strategy_chain(K=256),
        _plain_strategy_chain(M=16),
        _plain_strategy_chain(N=8192),
        _plain_strategy_chain(K=32768),
        _plain_strategy_chain(batch=9),
        _block_scaled_chain(M=128),
        _block_scaled_chain(M=128, moe_groups=4),
    ]
    assert all(profile_for(view, baseline, calibrated_device) is None for view in outside)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_shared_width_profile_does_not_override_dtype_support(monkeypatch):
    from cudnn.gemm.frost import kernel_registry, planning
    from cudnn.gemm.frost.sm100 import compiler

    monkeypatch.setattr(compiler, "_current_arch", lambda: 100)
    reference = _plain_strategy_chain()
    chain = replace(reference, matmul=replace(reference.matmul, a_dtype="fp16", b_dtype="bf16"))
    config = select_config(128, 128, 1, K=4096, sm_count=148)
    assert planning.profile_for(chain, config, _strategy_device()) is not None

    def probe(original, candidate):
        reason = kernel_registry.mma_arch_reject(original, kernel_registry.GraphType.MATMUL, candidate.pipeline)
        if reason:
            raise NotImplementedError(reason)

    with pytest.raises(NotImplementedError, match="no supported joint strategy"):
        planning.select_strategies(chain, config, device=_strategy_device(), probe=probe)


@pytest.mark.L0
@pytest.mark.parametrize("family", ["sm100", "sm120"])
def test_both_compilers_delegate_joint_selection_but_replay_and_dynamic_bypass_it(monkeypatch, family):
    """Preserve shape facts and exact replay across both compiler-family facades."""
    import importlib

    from cudnn.gemm.frost import planning
    from cudnn.gemm.frost.knobs import GemmKnobs

    compiler = importlib.import_module(f"cudnn.gemm.frost.{family}.compiler")
    calls = []
    shape_facts = []

    def select(chain, baseline, *, probe, shapes_fixed):
        """Record shape facts passed from the compiler to shared strategy selection."""
        assert probe == compiler.probe_chain
        calls.append(baseline)
        shape_facts.append(shapes_fixed)
        return replace(baseline, split_k_slices=3)

    monkeypatch.setattr(planning, "select_strategy", select)
    chain = _plain_strategy_chain()
    assert compiler.plan_config(chain, shapes_fixed=True).split_k_slices == 3
    assert len(calls) == 1
    assert compiler.plan_config(chain, dynamic_shapes=True, shapes_fixed=True).split_k_slices == 1
    config = replace(calls[0], split_k_slices=7, swap_ab=True)
    assert compiler.plan_config(None, knobs=GemmKnobs.from_config(config)) == config
    assert len(calls) == 1
    monkeypatch.setattr(
        planning,
        "select_strategies",
        lambda chain, baseline, *, probe, shapes_fixed: [select(chain, baseline, probe=probe, shapes_fixed=shapes_fixed), baseline],
    )
    assert compiler.plan_configs(chain, shapes_fixed=True)[0].split_k_slices == 3
    assert len(calls) == 2
    dynamic = compiler.plan_configs(chain, dynamic_shapes=True, shapes_fixed=True)
    assert len(dynamic) == 1 and dynamic[0].split_k_slices == 1
    assert len(calls) == 2
    assert shape_facts == [True, True]


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("family", ["sm100", "sm120"])
@pytest.mark.parametrize("dynamic,override", [(False, False), (False, True), (True, False), (True, True)])
def test_planner_graph_shape_facts(family, dynamic, override):
    """Distinguish fixed declarations from dynamic and override-enabled graphs."""
    import importlib
    from types import SimpleNamespace

    compiler = importlib.import_module(f"cudnn.gemm.frost.{family}.compiler")
    graph = SimpleNamespace(_cpp_graph_kwargs={"is_dynamic_shape_enabled": dynamic, "is_override_shape_enabled": override})
    assert compiler._graph_dynamic_shapes(graph) == dynamic
    assert compiler._graph_shapes_fixed(graph) == (not dynamic and not override)


@pytest.mark.L0
@pytest.mark.parametrize("family", ["sm100", "sm120"])
@pytest.mark.parametrize("block_scale", [False, True])
def test_moe_planning_skips_split_k_selection(monkeypatch, family, block_scale):
    import importlib

    from cudnn.gemm.frost import kernel_registry, planning
    from cudnn.gemm.frost.fusion_ir import MoeSpec

    compiler = importlib.import_module(f"cudnn.gemm.frost.{family}.compiler")
    chain = (
        _block_scaled_chain(M=128, N=128, K=4096, quantized=False, moe_groups=4)
        if block_scale
        else replace(_plain_strategy_chain(), moe=MoeSpec(num_experts=4, num_groups=4))
    )

    def unexpected_split_k(*args, **kwargs):
        pytest.fail("MoE planning must not invoke split-K selection")

    monkeypatch.setattr(kernel_registry, "preferred_strategy", lambda chain, config: as_pipeline(config, family))
    monkeypatch.setattr(compiler, "_auto_split_k", unexpected_split_k)
    monkeypatch.setattr(planning, "split_candidates", unexpected_split_k)
    config = compiler.plan_config(chain)
    assert config.split_k_slices == 1
    assert compiler.plan_configs(chain) == [config]
    assert "MoE grouped matmul" in compiler._splitk_reject_reason(chain, replace(config, split_k_slices=2))


@pytest.mark.L0
@pytest.mark.parametrize(
    "batch,M,N,K", [(1, 128, 128, 1024), (1, 128, 4096, 8192), (1, 256, 256, 16384), (3, 96, 160, 4096), (1, 192, 160, 2112), (1, 129, 96, 8192)]
)
@requires_sm100
def test_joint_planner_runs_real_support_gates(monkeypatch, batch, M, N, K):
    from cudnn.gemm.frost import planning, tile_config
    from cudnn.gemm.frost.sm100 import compiler

    monkeypatch.setattr(planning, "current_device_properties", _strategy_device)
    monkeypatch.setattr(tile_config, "_sm_count", lambda: 148)
    monkeypatch.setattr(compiler, "_sm_count", lambda: 148)
    monkeypatch.setattr(compiler, "_current_arch", lambda: 100)
    chain = _plain_strategy_chain(M=M, N=N, K=K, batch=batch)
    config = compiler.plan_config(chain)
    configs = compiler.plan_configs(chain)
    assert len(configs) == len(set(configs)) == 8
    assert configs[0] == config
    for config in configs:
        compiler.probe_chain(chain, config)
        assert by_name(config.name) == config


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_swap_ab_is_a_named_tile_config_option():
    base = by_name("CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma")
    swapped = replace(base, swap_ab=True)
    assert swapped.name == f"{base.name}_swapAB"
    assert swapped.geometry_name.endswith("_swapAB")
    assert by_name(swapped.name) == swapped
    assert as_pipeline(swapped, "sm120").swap_ab is True


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_swap_ab_transforms_the_fusion_ir_without_moving_storage():
    from cudnn.gemm.frost.fusion_ir import FusionChain, FusionOp, MatmulSpec, OutputSpec, TensorRef, swap_ab

    chain = FusionChain(
        matmul=MatmulSpec(M=64, N=192, K=128, batch=3, a_batch=1, b_batch=3, a_major="m", b_major="n", a_dtype="fp16", b_dtype="bf16"),
        aux_tensors=[TensorRef("bias", (1, 1, 192), (192, 192, 1), "fp32", "per_col")],
        ops=[FusionOp("gen_index", parent_idx=-1, attrs=(("axis", 2.0),))],
        output_specs=[OutputSpec(source_ref=0, dtype="bf16")],
        mainloop_a_ops=[FusionOp("relu", parent_idx=-1)],
    )

    swapped = swap_ab(chain)
    assert (swapped.matmul.M, swapped.matmul.N, swapped.matmul.a_batch, swapped.matmul.b_batch) == (192, 64, 3, 1)
    assert (swapped.matmul.a_major, swapped.matmul.b_major) == ("m", "n")
    assert (swapped.matmul.a_dtype, swapped.matmul.b_dtype) == ("bf16", "fp16")
    assert swapped.aux_tensors[0].bcast_mode == "per_row"
    assert swapped.ops[0].attrs == (("axis", 1.0),)
    assert swapped.output_specs[0].dim == (3, 192, 64)
    assert swapped.output_specs[0].stride == (64 * 192, 1, 192)
    assert swapped.out_major == "m"
    assert not swapped.mainloop_a_ops and swapped.mainloop_b_ops == chain.mainloop_a_ops


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("block_scale", [False, True])
def test_analytic_selection_is_always_runnable(block_scale):
    for M in MS:
        for N in NS:
            for K in KS:
                cfg = select_config(M, N, 1, K=K, block_scale=block_scale)
                assert by_name(cfg.name) is cfg, f"{cfg.name} not in CATALOG"
                if cfg.cta_group == 2:
                    assert cfg.cga_size_m % 2 == 0, f"2-CTA needs even cluster M: {cfg.name}"
                if block_scale:
                    assert cfg.cta_tile_m % 128 == 0 and cfg.cta_tile_n % 128 == 0


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_omitting_k_is_accepted():
    """K is optional for callers that do not have it to hand: the small-K bias goes
    neutral and everything else still resolves to a real CATALOG entry."""
    for M in MS:
        for N in NS:
            for num_gemms in (1, 2, 4):
                cfg = select_config(M, N, num_gemms)
                assert by_name(cfg.name) is cfg
                if cfg.cta_group == 2:
                    assert cfg.cga_size_m % 2 == 0


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_multi_gemm_budget_and_constraints():
    """One selection path, but the multi-GEMM support constraints still hold: the N
    tile is capped by the shared 256-wide budget, and only the 1ctamma template
    implements multi-GEMM."""
    for ng in (2, 4, 8):
        cap = max(32, min(256, 256 // ng))
        for M in (64, 512, 4096):
            cfg = select_config(M, 8192, ng, K=4096)
            assert cfg.cta_tile_n <= cap
            assert cfg.cta_group == 1, "multi-GEMM is 1ctamma-only"


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("M", [384, 768, 1408])
def test_terminal_quant_strategy_can_select_one_cta(M):
    """The strategy override selects a runnable 1-CTA config without pinning a
    private tile or cluster identity."""
    config = select_config(M, 5120, 1, K=2048, block_scale=True, sm_count=148, force_cta_group=1)
    assert config.cta_group == 1
    assert by_name(config.name) is config


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_force_cta_group_rejects_invalid_or_unsupported_values():
    """Invalid overrides and a 2-CTA multi-GEMM request fail explicitly."""
    for value in (True, 0, 3):
        with pytest.raises(ValueError, match="force_cta_group"):
            select_config(384, 5120, 1, force_cta_group=value)
    with pytest.raises(NotImplementedError, match="multi-GEMM is 1ctamma-only"):
        select_config(384, 5120, 2, force_cta_group=2)


def _block_scaled_chain(*, M, N=5120, K=2048, batch=1, quantized=True, moe_groups=None):
    """Build the semantic IR consumed by the planner, without GPU storage."""
    from cudnn.gemm.frost.fusion_ir import (
        BlockQuantizeSpec,
        BlockScaleSpec,
        FusionChain,
        MatmulSpec,
        MoeSpec,
        OutputSpec,
        gemm_source,
    )

    if moe_groups is not None and batch != 1:
        raise ValueError("MoE analyzer IR always has batch=1")
    matmul = MatmulSpec(
        M=M,
        N=N,
        K=K,
        batch=batch,
        a_batch=1,
        b_batch=batch,
        a_dtype="fp4_e2m1",
        b_dtype="fp4_e2m1",
    )
    block_scale = BlockScaleSpec(
        a_dtype="fp4_e2m1",
        b_dtype="fp4_e2m1",
        block_size_a=(1, 16),
        block_size_b=(16, 1),
        sf_dtype_a="fp8_e4m3",
        sf_dtype_b="fp8_e4m3",
        sfa_reorder="F8_128x4",
        sfb_reorder="F8_128x4",
        dequant_compute_a="fp32",
        dequant_compute_b="fp32",
        dequant_out_a="fp32",
        dequant_out_b="fp32",
    )
    source = gemm_source(0)
    quants = [BlockQuantizeSpec(source_ref=source, block_size=16, scale_dtype="fp8_e4m3")] if quantized else []
    output = OutputSpec(source_ref=source, dtype="fp4_e2m1", quant_idx=0) if quantized else OutputSpec(source_ref=source, dtype="bf16")
    moe = None if moe_groups is None else MoeSpec(num_experts=moe_groups, num_groups=moe_groups)
    return FusionChain(matmul=matmul, block_scale=block_scale, moe=moe, quants=quants, output_specs=[output])


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("tokens", [1, 8, 9, 16, 17, 32])
@pytest.mark.parametrize("shapes_fixed", [False, True])
def test_small_m_block_scale_plan_uses_token_width_and_one_wave(tokens, shapes_fixed):
    """A small-M block-scaled plan swaps A and B onto a 1-CTA tile wide enough for the tokens, splits within one wave, never
    enables cluster reduction, keeps the baseline as the runner, and round-trips through the public knobs."""
    from cudnn.gemm.frost import planning
    from cudnn.gemm.frost.knobs import GemmKnobs

    chain = _block_scaled_chain(M=tokens, N=5120, K=8192, quantized=False)
    baseline = by_name("CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma")
    device = _strategy_device()
    configs = planning.select_strategies(chain, baseline, device=device, shapes_fixed=shapes_fixed, probe=lambda chain, config: None)
    chosen = configs[0]
    assert chosen.swap_ab and not chosen.cluster_k_reduce
    assert chosen.cta_tile_n >= tokens and chosen.cta_group == 1 and chosen.cluster_shape == (1, 1, 1)
    assert -(-5120 // chosen.cta_tile_m) * chosen.split_k_slices <= device.sm_count
    assert configs == [chosen, baseline]
    assert planning.select_strategy(chain, baseline, device=device, shapes_fixed=shapes_fixed, probe=lambda chain, config: None) == chosen
    assert GemmKnobs.from_public(GemmKnobs.from_config(chosen).to_public()).to_config() == chosen


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("shapes_fixed,extra", [(False, 0), (False, 1), (True, 8192)])
def test_small_m_override_rule_bounds_weight_tiles(shapes_fixed, extra):
    """Override-shape proposals stay within the weight-grid envelope (_SMALL_M_WIDE_TILE_MAX_WEIGHT_TILES); fixed shapes do not hedge."""
    from cudnn.gemm.frost import planning

    weight_n = planning._SMALL_M_WIDE_TILE_MAX_WEIGHT_TILES * 128 + extra
    chain = _block_scaled_chain(M=8, N=weight_n, quantized=False)
    baseline = by_name("CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma")
    selected = planning.select_strategy(chain, baseline, device=_strategy_device(), shapes_fixed=shapes_fixed, probe=lambda chain, config: None)
    if not shapes_fixed and extra:
        assert selected == baseline
    else:
        assert selected.swap_ab and selected.cta_tile_n >= 8


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("shapes_fixed", [False, True])
def test_small_m_other_gpus_retain_incumbent_and_offer_candidate(shapes_fixed):
    """Offer narrow-token geometry without replacing an unqualified device incumbent."""
    from cudnn.gemm.frost import planning

    chain = _block_scaled_chain(M=8, N=4096, K=4096, quantized=False)
    baseline = by_name("CONFIG_sm100_128x128x128_128x128x64_cluster2x4_2ctamma")
    device = _strategy_device(107, "NVIDIA Graphics Device", 208)
    configs = planning.select_strategies(chain, baseline, device=device, shapes_fixed=shapes_fixed, probe=lambda chain, config: None)
    assert len(configs) == 2 and configs[0] == baseline
    assert configs[1].swap_ab and configs[1].cta_tile_n >= 8
    assert planning.select_strategy(chain, baseline, device=device, shapes_fixed=shapes_fixed, probe=lambda chain, config: None) == baseline


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("K", [256, 512, 768, 1024, 8192])
def test_small_m_split_k_respects_k_tiles(K):
    """Bound automatic split-K by the available K tiles, without cluster reduction."""
    from cudnn.gemm.frost import planning

    chain = _block_scaled_chain(M=8, N=128, K=K, quantized=False)
    baseline = by_name("CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma")
    selected = planning.select_strategy(chain, baseline, device=_strategy_device(), shapes_fixed=True, probe=lambda chain, config: None)
    k_tiles = -(-(K // 2) // selected.cta_tile_k_bytes)  # fp4: two elements per byte
    assert 1 <= selected.split_k_slices <= max(1, k_tiles) and not selected.cluster_k_reduce


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("reject", ["candidate", "baseline", "both", "bug"])
def test_small_m_plan_support_probe_and_fallback(reject):
    """Honor candidate rejection and propagate unexpected support-probe failures."""
    from cudnn.gemm.frost import planning

    chain = _block_scaled_chain(M=8, quantized=False)
    baseline = by_name("CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma")

    def probe(original, config):
        """Exercise support-probe acceptance and typed candidate rejection."""
        assert original is chain
        if reject == "bug":
            raise RuntimeError("probe bug")
        if reject == "both" or (config.swap_ab and reject == "candidate") or (config == baseline and reject == "baseline"):
            raise NotImplementedError("test rejection")

    if reject == "bug":
        with pytest.raises(RuntimeError, match="probe bug"):
            planning.select_strategies(chain, baseline, device=_strategy_device(), shapes_fixed=True, probe=probe)
    else:
        selected = planning.select_strategies(chain, baseline, device=_strategy_device(), shapes_fixed=True, probe=probe)
        if reject in ("candidate", "both"):
            assert selected == [baseline]
        else:
            assert len(selected) == 1 and selected[0].swap_ab


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("case", ["plain", "large_m", "batch", "moe", "quant", "fake_sf", "compact_sf", "n_major_b", "sm103", "sm120"])
def test_small_m_rule_preserves_other_paths(case):
    """Leave ineligible graph structures, layouts and pipeline families unchanged."""
    from cudnn.gemm.frost import planning

    chain = _block_scaled_chain(M=8, quantized=False)
    baseline = by_name("CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma")
    if case == "plain":
        chain = replace(chain, block_scale=None)
    elif case == "large_m":
        chain = replace(chain, matmul=replace(chain.matmul, M=33))
    elif case == "batch":
        chain = _block_scaled_chain(M=8, batch=2, quantized=False)
    elif case == "moe":
        chain = _block_scaled_chain(M=8, moe_groups=2, quantized=False)
    elif case == "quant":
        chain = _block_scaled_chain(M=8)
    elif case in ("fake_sf", "compact_sf"):
        chain = replace(chain, block_scale=replace(chain.block_scale, **({"fake_dequant_a": True} if case == "fake_sf" else {"sfa_reorder": None})))
    elif case == "n_major_b":
        chain = replace(chain, matmul=replace(chain.matmul, b_major="n"))
    elif case == "sm103":
        baseline = by_name("CONFIG_sm103_128x128x384_128x128x48_cluster1x1_1ctamma")
    else:
        baseline = as_pipeline(baseline, case)
    assert planning.select_strategies(chain, baseline, device=_strategy_device(), shapes_fixed=True, probe=lambda chain, config: None) == [baseline]


@requires_sm100_tree
@pytest.mark.L0
@pytest.mark.parametrize("rows", ["small", "edge", "past_edge"])
@requires_sm100
def test_planner_bounds_terminal_quant_one_cta_to_measured_total_rows(monkeypatch, rows):
    """The terminal-quant 1-CTA override applies up to _TERMINAL_QUANT_ONE_CTA_MAX_M declared rows and not past it."""
    from cudnn.gemm.frost import compiler, kernel_registry
    from cudnn.gemm.frost.sm100 import compiler as sm100_compiler

    edge = sm100_compiler._TERMINAL_QUANT_ONE_CTA_MAX_M
    M = {"small": 384, "edge": edge, "past_edge": 4096}[rows]
    monkeypatch.setattr(kernel_registry, "preferred_strategy", lambda _chain, config: config)
    config = compiler.plan_config(_block_scaled_chain(M=M))
    assert (config.cta_group == 1) == (M <= edge)


@requires_sm100_tree
@pytest.mark.L0
@requires_sm100
def test_planner_uses_total_m_not_unobservable_moe_row_distribution(monkeypatch):
    """A low average cannot extend the override past total M; naturally M-starved
    grouped problems may still select 1-CTA through the ordinary heuristic."""
    from cudnn.gemm.frost import compiler, kernel_registry

    monkeypatch.setattr(kernel_registry, "preferred_strategy", lambda _chain, config: config)
    assert compiler.plan_config(_block_scaled_chain(M=2816, moe_groups=2)).cta_group == 2
    assert compiler.plan_config(_block_scaled_chain(M=2816, moe_groups=23)).cta_group == 1


@requires_sm100_tree
@pytest.mark.L0
@requires_sm100
def test_planner_counts_every_dense_batch_row(monkeypatch):
    """A small per-batch M does not bypass the total declared-row boundary."""
    from cudnn.gemm.frost import compiler, kernel_registry

    monkeypatch.setattr(kernel_registry, "preferred_strategy", lambda _chain, config: config)
    assert compiler.plan_config(_block_scaled_chain(M=384, batch=3)).cta_group == 1
    assert compiler.plan_config(_block_scaled_chain(M=384, batch=4)).cta_group == 2


@requires_sm100_tree
@pytest.mark.L0
@requires_sm100
def test_non_quantizing_graph_keeps_default_cta_policy(monkeypatch):
    """A block-scaled graph without a materialized quantizer is unaffected."""
    from cudnn.gemm.frost import compiler, kernel_registry

    monkeypatch.setattr(kernel_registry, "preferred_strategy", lambda _chain, config: config)
    config = compiler.plan_config(_block_scaled_chain(M=384, N=2048, K=5120, quantized=False))
    assert config.cta_group == 2


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_n_major_b_lifts_the_n_tile():
    """N-major B is TMA-loaded a swizzle group at a time, so the per-CTA N extent must
    be a whole number of groups -- under the analytic tile choice too."""
    for eb in (1, 2):
        group_elems = 128 // eb
        for M in (64, 512):
            cfg = select_config(M, 8192, 1, K=4096, b_n_major=True, b_elem_bytes=eb)
            assert cfg.cta_tile_n % (group_elems * cfg.cta_group) == 0


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_new_pipeline_must_register_its_hardware_facts():
    """A family that registers a config class but forgets a per-pipeline table
    must raise, not inherit another family's value: the tables are hardware
    facts, and a wrong MMA-inst K renders a descriptor that is silently wrong."""
    import dataclasses

    from cudnn.gemm.frost import tile_config as tc

    @dataclasses.dataclass(frozen=True)
    class ConfigSmFake(tc.TileConfig):
        pass

    tc._CONFIG_CLASS_BY_PIPELINE["sm_fake"] = ConfigSmFake
    try:
        with pytest.raises(NotImplementedError, match="MMA-inst K width not known for pipeline"):
            tc.as_pipeline(tc.DEFAULT_CONFIG, "sm_fake")
    finally:
        del tc._CONFIG_CLASS_BY_PIPELINE["sm_fake"]


def _dense_fp8_chain(M, N, K):
    chain = _plain_strategy_chain(M=M, N=N, K=K)
    return replace(chain, matmul=replace(chain.matmul, a_dtype="fp8_e4m3", b_dtype="fp8_e4m3"))


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "m,n,k", [(256, 256, 256), (512, 4096, 8192), (1000, 17408, 4096), (4096, 17408, 4096), (16, 32, 256), (129, 10240, 1024), (8192, 8192, 8192)]
)
def test_dense_fp8_auto_pick_keeps_the_k_width_select_config_chose(monkeypatch, m, n, k):
    """The auto path's K-width re-stamp (``preferred_strategy``) must agree with the geometry
    ``select_config`` picked. On the parts that issue the dense-FP8 64-byte-K MMA, select_config
    emits it only for a 128-tall CTA in a 2-CTA pair -- the envelope the kernel exists for
    (``compiler._check_mma_k_dim``: dense K64 needs mma_tile_m == 128 per CTA). Re-stamping K64
    onto every dense fp8 pick made a small-M pick unrenderable, and since plan_config probes
    its ONE pick, the whole graph lost its frost_gemm plan (the gated attention block's fp8
    projection GEMMs on sm_107, 19 CI cases, 2026-09-22)."""
    from cudnn.gemm.frost import compiler as C
    from cudnn.gemm.frost.kernel_registry import dense_k64_envelope, preferred_strategy

    chain = _dense_fp8_chain(m, n, k)
    monkeypatch.setattr(C, "_current_arch", lambda: 107)
    pick = select_config(m, n, 1, K=k, b_elem_bytes=1, sm_count=208)
    config = preferred_strategy(chain, pick)
    C._check_mma_k_dim(chain, config)  # the ONE pick the auto path probes must be renderable
    assert config.mma_tile_k_bytes == pick.mma_tile_k_bytes
    assert config.mma_tile_k_bytes == (64 if dense_k64_envelope(pick) else 32)
    assert (config.cta_tile_mn, config.cga_size_mn, config.cta_group) == (pick.cta_tile_mn, pick.cga_size_mn, pick.cta_group)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_dense_fp8_auto_pick_takes_the_64_byte_mma_k_inside_its_envelope(monkeypatch):
    """The 64-byte-K form is still TAKEN where it belongs (a machine-filling 128-tall pair on
    sm_107), and never on older Blackwell; a 64-tall pick keeps 32 on both."""
    from cudnn.gemm.frost import compiler as C
    from cudnn.gemm.frost.kernel_registry import dense_k64_envelope, preferred_strategy

    monkeypatch.setattr(C, "_current_arch", lambda: 107)
    wide = _dense_fp8_chain(8192, 8192, 8192)
    wide_pick = select_config(8192, 8192, 1, K=8192, b_elem_bytes=1, sm_count=208)
    assert dense_k64_envelope(wide_pick) and wide_pick.mma_tile_k_bytes == 64
    assert preferred_strategy(wide, wide_pick).mma_tile_k_bytes == 64
    small = _dense_fp8_chain(256, 256, 256)
    small_pick = select_config(256, 256, 1, K=256, b_elem_bytes=1, sm_count=208)
    assert not dense_k64_envelope(small_pick) and small_pick.mma_tile_k_bytes == 32
    assert preferred_strategy(small, small_pick).mma_tile_k_bytes == 32
    # A pick re-stamped to K64 by hand (a forced tile) is still corrected back where the kernel does not exist.
    assert preferred_strategy(small, as_mma_tile_k(small_pick, 64)).mma_tile_k_bytes == 32

    monkeypatch.setattr(C, "_current_arch", lambda: 100)
    assert preferred_strategy(wide, select_config(8192, 8192, 1, K=8192, b_elem_bytes=1, sm_count=148)).mma_tile_k_bytes == 32


def _rtx5090_device():
    """An NVIDIA GeForce RTX 5090 (CC 12.0, 170 SMs, 96 MiB L2): a CC 12.x part no cost profile names."""
    return replace(_strategy_device(120, "NVIDIA GeForce RTX 5090", 170), l2_bytes=96 << 20)


def _cc12x_device(arch):
    """The RTX 5090's geometry under SM version ``arch`` (120 or 121): the sm120 small-M rules gate on the CC 12.x family
    (``family_for_arch``) and on ``_calibrated`` -- a profile keyed on the exact SM version AND the name -- so neither part is calibrated."""
    return _rtx5090_device() if arch == 120 else replace(_rtx5090_device(), arch=arch, name=f"unprofiled CC 12.{arch - 120} part")


def _rtx_pro_6000_device():
    """The CC 12.0 part the sm120 cost profiles were fitted on (188 SMs)."""
    return replace(_strategy_device(120, "NVIDIA RTX PRO 6000 Blackwell Server Edition", 188), l2_bytes=96 << 20)


# NVFP4 decode GEMMs as (N, K).
_SM120_DECODE_GEMMS = ((34816, 5120), (5120, 17408), (248320, 5120))


def _same_geometry(config, name):
    """``config`` is the named catalog geometry at whatever split-K the planner chose."""
    return replace(config, split_k_slices=1) == replace(by_name(name), split_k_slices=1)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("N,K", _SM120_DECODE_GEMMS)
@pytest.mark.parametrize("M", [1, 6, 24, 32])
def test_uncalibrated_sm120_part_plans_the_small_m_block_scale_tile(M, N, K):
    """On a CC 12.x part without a cost profile, a block-scaled fp4 GEMM of up to 32 tokens plans the family's small-M tile first
    (split-K within one wave of CTAs), with the auto pick second; the plan survives the public knob round trip."""
    from cudnn.gemm.frost import planning
    from cudnn.gemm.frost.knobs import GemmKnobs

    chain = _block_scaled_chain(M=M, N=N, K=K, quantized=False)
    device = _rtx5090_device()
    baseline = select_config(M, N, 1, K=K, block_scale=True, sm_count=device.sm_count, _pipeline="sm120")
    assert baseline.pipeline == "sm120"
    assert planning.profile_for(chain, baseline, device) is None  # no cost model claims a decode shape on this part
    configs = planning.select_strategies(chain, baseline, device=device, shapes_fixed=True, probe=lambda chain, config: None)
    chosen = configs[0]
    assert _same_geometry(chosen, planning._SM120_SMALL_M_BLOCK_SCALE_GEOMETRY)
    assert chosen.pipeline == "sm120" and chosen.cta_tile_m >= M and not chosen.swap_ab and not chosen.cluster_k_reduce
    assert chosen.split_k_slices == 1 or -(-N // chosen.cta_tile_n) * chosen.split_k_slices <= device.sm_count
    assert configs == [chosen, baseline]
    assert planning.select_strategy(chain, baseline, device=device, shapes_fixed=True, probe=lambda chain, config: None) == chosen
    assert GemmKnobs.from_public(GemmKnobs.from_config(chosen).to_public()).to_config() == chosen


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_sm120_small_m_rule_leaves_calibrated_and_other_parts_byte_identical():
    """The rule is scoped to an uncalibrated CC 12.x part: the RTX PRO 6000 keeps its cost profile AND its 128-row small-M pick, a
    B200 handed an sm120 baseline is untouched, an unnamed CC 10.x part plans exactly as its named sibling did, and on the RTX 5090
    a wide-N dense FP8 GEMM, MXFP8, 33 tokens and a wide-N override-shape graph keep the auto pick."""
    from cudnn.gemm.frost import planning

    accept = lambda chain, config: None  # noqa: E731
    rtx5090, rtx_pro = _rtx5090_device(), _rtx_pro_6000_device()
    assert not planning._calibrated(rtx5090) and planning._calibrated(rtx_pro)
    assert not planning._calibrated(_strategy_device(100, rtx_pro.name, 188))  # a name is calibrated for its own SM version only
    decode = _block_scaled_chain(M=8, N=34816, K=5120, quantized=False)
    baseline = select_config(8, 34816, 1, K=5120, block_scale=True, sm_count=170, _pipeline="sm120")
    plans = planning.select_strategies(decode, baseline, device=rtx5090, shapes_fixed=True, probe=accept)
    assert len(plans) == 2 and _same_geometry(plans[0], planning._SM120_SMALL_M_BLOCK_SCALE_GEOMETRY) and plans[1] == baseline
    # the calibrated part: its profile still resolves on an in-envelope shape, and the decode pick is the baseline as before
    in_envelope = _plain_strategy_chain(M=256, N=256, K=4096)
    assert planning.profile_for(in_envelope, select_config(256, 256, 1, K=4096, sm_count=188, _pipeline="sm120"), rtx_pro) is not None
    assert planning.select_strategies(decode, baseline, device=rtx_pro, shapes_fixed=True, probe=accept) == [baseline]
    # an sm120 baseline on a B200 and the sm100 swap-AB rule on an unnamed CC 10.x part: unchanged
    assert planning.select_strategies(decode, baseline, device=_strategy_device(), shapes_fixed=True, probe=accept) == [baseline]
    sm100 = by_name("CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma")
    chain = _block_scaled_chain(M=8, N=5120, K=8192, quantized=False)
    unnamed = planning.select_strategies(chain, sm100, device=_strategy_device(100, "different SKU"), shapes_fixed=True, probe=accept)
    assert unnamed == planning.select_strategies(chain, sm100, device=_strategy_device(), shapes_fixed=True, probe=accept)
    assert unnamed[0].swap_ab and unnamed[0].pipeline == "sm100"
    # on the RTX 5090: dense FP8 is the fp8 rule's domain (its own tests below) -- a wide-N fp8 GEMM whose weight tiles alone fill the SMs
    # keeps the auto pick, as do MXFP8 (8-bit block-scaled data) and 33 tokens
    fp8 = _dense_fp8_chain(1, 16384, 5120)
    fp8_baseline = select_config(1, 16384, 1, K=5120, b_elem_bytes=1, sm_count=170, _pipeline="sm120")
    assert planning.select_strategies(fp8, fp8_baseline, device=rtx5090, shapes_fixed=True, probe=accept) == [fp8_baseline]
    bs = decode.block_scale
    mxfp8 = replace(
        decode,
        matmul=replace(decode.matmul, a_dtype="fp8_e4m3", b_dtype="fp8_e4m3"),
        block_scale=replace(
            bs, a_dtype="fp8_e4m3", b_dtype="fp8_e4m3", block_size_a=(1, 32), block_size_b=(32, 1), sf_dtype_a="fp8_e8m0", sf_dtype_b="fp8_e8m0"
        ),
    )
    assert planning.select_strategies(mxfp8, baseline, device=rtx5090, shapes_fixed=True, probe=accept) == [baseline]
    wide = replace(decode, matmul=replace(decode.matmul, M=33))
    assert planning.select_strategies(wide, baseline, device=rtx5090, shapes_fixed=True, probe=accept) == [baseline]
    # override-enabled shapes: the sm100 weight-grid hedge applies -- a grid past the hedge declines, one inside takes the rule
    assert -(-34816 // 128) > planning._SMALL_M_WIDE_TILE_MAX_WEIGHT_TILES >= -(-5120 // 128)
    assert planning.select_strategies(decode, baseline, device=rtx5090, shapes_fixed=False, probe=accept) == [baseline]
    down = _block_scaled_chain(M=8, N=5120, K=17408, quantized=False)
    down_baseline = select_config(8, 5120, 1, K=17408, block_scale=True, sm_count=170, _pipeline="sm120")
    assert _same_geometry(
        planning.select_strategies(down, down_baseline, device=rtx5090, shapes_fixed=False, probe=accept)[0], planning._SM120_SMALL_M_BLOCK_SCALE_GEOMETRY
    )

    # a typed rejection of the 32-row tile keeps the baseline; a probe bug propagates
    def reject(original, config):
        assert original is decode
        if config.cta_tile_m == 32:
            raise NotImplementedError("test rejection")

    assert planning.select_strategies(decode, baseline, device=rtx5090, shapes_fixed=True, probe=reject) == [baseline]
    with pytest.raises(RuntimeError, match="probe bug"):
        planning.select_strategies(decode, baseline, device=rtx5090, shapes_fixed=True, probe=lambda c, cfg: (_ for _ in ()).throw(RuntimeError("probe bug")))


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("arch", [120, 121])
@pytest.mark.parametrize("N,K", _SM120_DECODE_GEMMS)
def test_sm120_compiler_plans_the_small_m_block_scale_tile_through_its_real_gates(monkeypatch, arch, N, K):
    """End to end through the sm120 compiler on an uncalibrated CC 12.x part: ``plan_config`` returns the small-M tile, the shortlist is
    [narrow, auto pick], and every entry passes the compiler's real support probe (device facts pinned to the RTX 5090: 170 SMs, the SM
    12.x SMEM opt-in; arch 121 = a CC 12.1 part of the same geometry, which the family gate admits alike)."""
    from cudnn.gemm.frost import compiler as facade
    from cudnn.gemm.frost import planning, tile_config
    from cudnn.gemm.frost.sm120 import compiler as C120

    device = _cc12x_device(arch)
    monkeypatch.setattr(planning, "current_device_properties", lambda: device)
    monkeypatch.setattr(tile_config, "_sm_count", lambda: device.sm_count)
    monkeypatch.setattr(C120, "_sm_count", lambda: device.sm_count)
    monkeypatch.setattr(C120, "_current_arch", lambda device=None: arch)
    monkeypatch.setattr(facade, "_current_arch", lambda device=None: arch)
    monkeypatch.setattr(tile_config, "_sm_smem_budget_bytes", lambda device=None: 99 * 1024)
    chain = _block_scaled_chain(M=1, N=N, K=K, quantized=False)
    config = C120.plan_config(chain, shapes_fixed=True)
    assert _same_geometry(config, planning._SM120_SMALL_M_BLOCK_SCALE_GEOMETRY)
    configs = C120.plan_configs(chain, shapes_fixed=True)
    assert configs[0] == config and len(configs) == 2 and configs[1].pipeline == "sm120"
    for cfg in configs:
        C120.probe_chain(chain, cfg)
        assert by_name(cfg.name) == cfg
    dynamic = C120.plan_config(chain, dynamic_shapes=True, shapes_fixed=True)  # dynamic shapes bypass the planner and the auto split-K
    assert (dynamic.pipeline, dynamic.split_k_slices) == ("sm120", 1) and not _same_geometry(dynamic, planning._SM120_SMALL_M_BLOCK_SCALE_GEOMETRY)


# Dense fp8 decode GEMMs as (N, K): a 40-weight-tile projection, and two wide-N GEMMs whose weight tiles alone fill more than half of 170 SMs.
_SM120_FP8_PROJECTION = (5120, 6144)
_SM120_FP8_WIDE_GEMMS = ((16384, 5120), (14336, 5120))
# Every fp8 pair moves the same bytes per element and is admitted alike.
_SM120_FP8_PAIRS = [("fp8_e4m3", "fp8_e4m3"), ("fp8_e5m2", "fp8_e5m2"), ("fp8_e4m3", "fp8_e5m2")]


def _unprofiled_sm120_device(sm_count):
    """A CC 12.0 part no cost profile names, at a given SM count (188 is the RTX PRO 6000's geometry under another name)."""
    return replace(_strategy_device(120, "unprofiled CC 12.0 part", sm_count), l2_bytes=96 << 20)


def _sm120_fp8_baseline(M, N, K, sm_count=170):
    return select_config(M, N, 1, K=K, b_elem_bytes=1, sm_count=sm_count, _pipeline="sm120")


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("M", [1, 2, 4, 6, 8, 16])
@pytest.mark.parametrize("a_dtype,b_dtype", _SM120_FP8_PAIRS)
def test_uncalibrated_sm120_part_plans_the_16_row_tile_for_small_m_fp8(M, a_dtype, b_dtype):
    """On a CC 12.x part without a cost profile, the dense fp8 projection GEMM of up to 16 tokens plans the small-M fp8 tile with a
    one-wave split-K first and the auto pick second; the plan survives the public knob round trip, and the synthesized (non-catalog)
    geometry names itself canonically."""
    from cudnn.gemm.frost import planning
    from cudnn.gemm.frost.knobs import GemmKnobs
    from cudnn.gemm.frost.tile_config import CATALOG

    N, K = _SM120_FP8_PROJECTION
    chain = _dense_fp8_chain(M, N, K)
    chain = replace(chain, matmul=replace(chain.matmul, a_dtype=a_dtype, b_dtype=b_dtype))
    device = _rtx5090_device()
    baseline = _sm120_fp8_baseline(M, N, K, device.sm_count)
    assert baseline.pipeline == "sm120"
    assert planning.profile_for(chain, baseline, device) is None  # no cost model claims a decode shape on this part
    configs = planning.select_strategies(chain, baseline, device=device, shapes_fixed=True, probe=lambda chain, config: None)
    chosen = configs[0]
    assert _same_geometry(chosen, planning._SM120_SMALL_M_FP8_GEOMETRY)
    assert chosen.pipeline == "sm120" and chosen.cta_tile_m >= M and not chosen.swap_ab and not chosen.cluster_k_reduce
    assert chosen.split_k_slices >= 2 and -(-N // chosen.cta_tile_n) * chosen.split_k_slices <= device.sm_count  # one wave
    assert configs == [chosen, baseline]
    assert planning.select_strategy(chain, baseline, device=device, shapes_fixed=True, probe=lambda chain, config: None) == chosen
    assert GemmKnobs.from_public(GemmKnobs.from_config(chosen).to_public()).to_config() == chosen
    assert chosen.name not in {config.name for config in CATALOG} and by_name(chosen.name) == chosen


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_sm120_small_m_fp8_rule_leaves_wide_shapes_calibrated_and_other_parts_byte_identical():
    """The fp8 rule is scoped to an uncalibrated CC 12.x part and to the GEMMs that need split-K to fill it: the wide-N fp8 GEMMs (128 and 112
    weight tiles on 170 SMs) keep the auto pick at every token count, the RTX PRO 6000 keeps its cost profile AND its pick, a B200 handed an
    sm120 baseline and an unnamed CC 10.x part plan exactly as before, and on the RTX 5090 bf16 data, 17 tokens, a batch of two, a shallow K
    and a block-scaled fp8 (MXFP8) GEMM keep the auto pick.  Override-shape graphs take the block-scale rule's weight-grid hedge.  A typed
    rejection of the 16-row tile keeps the baseline; a probe bug propagates."""
    from cudnn.gemm.frost import planning

    accept = lambda chain, config: None  # noqa: E731
    rtx5090, rtx_pro = _rtx5090_device(), _rtx_pro_6000_device()
    N, K = _SM120_FP8_PROJECTION
    projection, baseline = _dense_fp8_chain(8, N, K), _sm120_fp8_baseline(8, N, K)
    narrow = planning.select_strategies(projection, baseline, device=rtx5090, shapes_fixed=True, probe=accept)[0]
    assert _same_geometry(narrow, planning._SM120_SMALL_M_FP8_GEOMETRY)
    assert planning.select_strategies(projection, baseline, device=rtx5090, shapes_fixed=True, probe=accept) == [narrow, baseline]
    # the wide-N GEMMs: the weight tiles alone fill more than half the SMs, so no split of two fits in one wave -- the auto pick stays
    for wide_n, wide_k in _SM120_FP8_WIDE_GEMMS:
        assert 170 // -(-wide_n // 128) == 1
        for M in (1, 8, 16):
            wide, wide_baseline = _dense_fp8_chain(M, wide_n, wide_k), _sm120_fp8_baseline(M, wide_n, wide_k)
            assert planning._sm120_small_m_fp8_config(wide, wide_baseline, rtx5090, True) is None
            assert planning.select_strategies(wide, wide_baseline, device=rtx5090, shapes_fixed=True, probe=accept) == [wide_baseline]
    # the calibrated part: its fp8 profile still resolves on an in-envelope shape, and the projection keeps the auto pick
    in_envelope = _dense_fp8_chain(256, 256, 4096)
    assert planning.profile_for(in_envelope, _sm120_fp8_baseline(256, 256, 4096, 188), rtx_pro) is not None
    pro_baseline = _sm120_fp8_baseline(8, N, K, 188)
    assert planning.select_strategies(projection, pro_baseline, device=rtx_pro, shapes_fixed=True, probe=accept) == [pro_baseline]
    # an sm120 baseline on a B200, and the sm100 baseline on an unnamed CC 10.x part: unchanged
    assert planning.select_strategies(projection, baseline, device=_strategy_device(), shapes_fixed=True, probe=accept) == [baseline]
    sm100 = select_config(8, N, 1, K=K, b_elem_bytes=1, sm_count=148)
    unnamed = planning.select_strategies(projection, sm100, device=_strategy_device(100, "different SKU"), shapes_fixed=True, probe=accept)
    assert unnamed == planning.select_strategies(projection, sm100, device=_strategy_device(), shapes_fixed=True, probe=accept) == [sm100]
    # on the RTX 5090: bf16 data, 17 tokens, a batch of two, a shallow K and the block-scaled fp8 (MXFP8) GEMM keep the auto pick
    bf16 = _plain_strategy_chain(M=8, N=N, K=K)
    bf16_baseline = select_config(8, N, 1, K=K, sm_count=170, _pipeline="sm120")
    assert planning.select_strategies(bf16, bf16_baseline, device=rtx5090, shapes_fixed=True, probe=accept) == [bf16_baseline]
    batched = replace(projection, matmul=replace(projection.matmul, batch=2, a_batch=2, b_batch=2))
    for chain, chain_baseline in (
        (_dense_fp8_chain(17, N, K), _sm120_fp8_baseline(17, N, K)),
        (batched, baseline),
        (_dense_fp8_chain(8, N, 1024), _sm120_fp8_baseline(8, N, 1024)),
    ):
        assert planning._sm120_small_m_fp8_config(chain, chain_baseline, rtx5090, True) is None
        assert planning.select_strategies(chain, chain_baseline, device=rtx5090, shapes_fixed=True, probe=accept) == [chain_baseline]
    decode = _block_scaled_chain(M=8, N=N, K=K, quantized=False)
    bs = decode.block_scale
    mxfp8 = replace(
        decode,
        matmul=replace(decode.matmul, a_dtype="fp8_e4m3", b_dtype="fp8_e4m3"),
        block_scale=replace(
            bs, a_dtype="fp8_e4m3", b_dtype="fp8_e4m3", block_size_a=(1, 32), block_size_b=(32, 1), sf_dtype_a="fp8_e8m0", sf_dtype_b="fp8_e8m0"
        ),
    )
    mx_baseline = select_config(8, N, 1, K=K, block_scale=True, sm_count=170, _pipeline="sm120")
    assert planning.select_strategies(mxfp8, mx_baseline, device=rtx5090, shapes_fixed=True, probe=accept) == [mx_baseline]
    # override-shape graphs: a weight grid inside the hedge passes it, one past it declines (and takes the rule once the shapes are fixed)
    assert -(-N // 128) <= planning._SMALL_M_WIDE_TILE_MAX_WEIGHT_TILES < -(-8192 // 128)
    assert planning.select_strategies(projection, baseline, device=rtx5090, shapes_fixed=False, probe=accept) == [narrow, baseline]
    mid, mid_baseline = _dense_fp8_chain(8, 8192, K), _sm120_fp8_baseline(8, 8192, K)
    assert planning.select_strategies(mid, mid_baseline, device=rtx5090, shapes_fixed=False, probe=accept) == [mid_baseline]
    fixed = planning.select_strategies(mid, mid_baseline, device=rtx5090, shapes_fixed=True, probe=accept)
    assert len(fixed) == 2 and _same_geometry(fixed[0], planning._SM120_SMALL_M_FP8_GEOMETRY) and fixed[1] == mid_baseline

    # a typed rejection of the 16-row tile keeps the baseline; a probe bug propagates
    def reject(original, config):
        assert original is projection
        if config.cta_tile_m == 16:
            raise NotImplementedError("test rejection")

    assert planning.select_strategies(projection, baseline, device=rtx5090, shapes_fixed=True, probe=reject) == [baseline]
    with pytest.raises(RuntimeError, match="probe bug"):
        planning.select_strategies(
            projection, baseline, device=rtx5090, shapes_fixed=True, probe=lambda c, cfg: (_ for _ in ()).throw(RuntimeError("probe bug"))
        )


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("sm_count", [170, 188, 84])
@pytest.mark.parametrize(
    "N,K", [(5120, 6144), (5120, 2048), (6144, 6144), (8192, 6144), (10240, 6144), (12288, 6144), (16384, 5120), (2048, 6144), (1024, 6144), (1024, 1024)]
)
def test_sm120_small_m_fp8_split_k_fills_one_wave_on_any_sm_count(sm_count, N, K):
    """The slice count is a power of two of at least _SM120_SMALL_M_FP8_MIN_SLICES, within the K tiles and one wave of SMs; where no
    such count exists the rule declines and the auto pick stays."""
    from cudnn.gemm.frost import planning

    device = _unprofiled_sm120_device(sm_count)
    assert not planning._calibrated(device)
    chain, baseline = _dense_fp8_chain(4, N, K), _sm120_fp8_baseline(4, N, K, sm_count)
    config = planning._sm120_small_m_fp8_config(chain, baseline, device, True)
    if config is None:
        assert planning.select_strategies(chain, baseline, device=device, shapes_fixed=True, probe=lambda c, cfg: None) == [baseline]
        return
    weight_tiles, k_tiles = -(-N // config.cta_tile_n), -(-K // config.cta_tile_k_bytes)  # fp8: one element per byte
    s = config.split_k_slices
    assert _same_geometry(config, planning._SM120_SMALL_M_FP8_GEOMETRY)
    assert s >= planning._SM120_SMALL_M_FP8_MIN_SLICES and s & (s - 1) == 0 and s <= k_tiles and weight_tiles * s <= sm_count  # one wave
    assert planning.select_strategies(chain, baseline, device=device, shapes_fixed=True, probe=lambda c, cfg: None) == [config, baseline]


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("arch", [120, 121])
@pytest.mark.parametrize("M", [1, 8, 16])
def test_sm120_compiler_plans_the_small_m_fp8_tile_through_its_real_gates(monkeypatch, arch, M):
    """End to end through the sm120 compiler on an uncalibrated CC 12.x part (device facts pinned to the RTX 5090: 170 SMs, the SM 12.x SMEM
    opt-in; arch 121 = a CC 12.1 part of the same geometry, which the family gate admits alike): ``plan_config`` returns the small-M fp8 tile
    for the projection GEMM, the shortlist is [narrow, the auto pick with its own auto split-K], every entry passes the compiler's real support
    probe, an override-shape graph plans the same, the wide-N GEMMs plan their auto pick alone, and dynamic shapes bypass the planner and the
    auto split-K."""
    from cudnn.gemm.frost import compiler as facade
    from cudnn.gemm.frost import planning, tile_config
    from cudnn.gemm.frost.sm120 import compiler as C120

    device = _cc12x_device(arch)
    monkeypatch.setattr(planning, "current_device_properties", lambda: device)
    monkeypatch.setattr(tile_config, "_sm_count", lambda: device.sm_count)
    monkeypatch.setattr(C120, "_sm_count", lambda: device.sm_count)
    monkeypatch.setattr(C120, "_current_arch", lambda device=None: arch)
    monkeypatch.setattr(facade, "_current_arch", lambda device=None: arch)
    monkeypatch.setattr(tile_config, "_sm_smem_budget_bytes", lambda device=None: 99 * 1024)
    N, K = _SM120_FP8_PROJECTION
    chain = _dense_fp8_chain(M, N, K)
    narrow = C120.plan_config(chain, shapes_fixed=True)
    assert _same_geometry(narrow, planning._SM120_SMALL_M_FP8_GEOMETRY)
    configs = C120.plan_configs(chain, shapes_fixed=True)
    assert configs[0] == narrow and len(configs) == 2
    assert configs[1] == C120._baseline_config(chain)
    for cfg in configs:
        C120.probe_chain(chain, cfg)
        assert by_name(cfg.name) == cfg
    assert C120.plan_configs(chain, shapes_fixed=False) == configs  # an override-shape graph: 40 weight tiles pass the hedge
    for wide_n, wide_k in _SM120_FP8_WIDE_GEMMS:
        wide = _dense_fp8_chain(M, wide_n, wide_k)
        plans = C120.plan_configs(wide, shapes_fixed=True)
        assert plans == [C120._baseline_config(wide)]
    dynamic = C120.plan_config(chain, dynamic_shapes=True, shapes_fixed=True)
    assert (dynamic.pipeline, dynamic.split_k_slices) == ("sm120", 1) and not _same_geometry(dynamic, planning._SM120_SMALL_M_FP8_GEOMETRY)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_sm120_small_m_rules_gate_on_the_cc_12_x_family_not_the_exact_sm_version():
    """Both rules key on ``family_for_arch`` (every SM 12.x -> the sm120 tree) and on ``_calibrated`` (a profile keyed on the exact SM version
    AND the reported name), so a CC 12.1 part no profile names takes them with exactly the picks a CC 12.0 part gets.  A CC 12.1 part reporting the RTX PRO 6000's name is still uncalibrated
    (its profiles are keyed on SM 12.0), and a CC 10.x part reporting an unknown name never reaches either rule."""
    from cudnn.gemm.frost import planning
    from cudnn.gemm.frost.arch_family import family_for_arch

    accept = lambda chain, config: None  # noqa: E731
    cc120, cc121 = _cc12x_device(120), _cc12x_device(121)
    assert family_for_arch(121) == "sm120" and not planning._calibrated(cc121)
    assert not planning._calibrated(replace(cc121, name=_rtx_pro_6000_device().name))
    for N, K in _SM120_DECODE_GEMMS:
        chain = _block_scaled_chain(M=8, N=N, K=K, quantized=False)
        baseline = select_config(8, N, 1, K=K, block_scale=True, sm_count=170, _pipeline="sm120")
        plans = planning.select_strategies(chain, baseline, device=cc121, shapes_fixed=True, probe=accept)
        assert plans == planning.select_strategies(chain, baseline, device=cc120, shapes_fixed=True, probe=accept)
        assert len(plans) == 2 and _same_geometry(plans[0], planning._SM120_SMALL_M_BLOCK_SCALE_GEOMETRY) and plans[1] == baseline
    N, K = _SM120_FP8_PROJECTION
    chain, baseline = _dense_fp8_chain(8, N, K), _sm120_fp8_baseline(8, N, K)
    plans = planning.select_strategies(chain, baseline, device=cc121, shapes_fixed=True, probe=accept)
    assert plans == planning.select_strategies(chain, baseline, device=cc120, shapes_fixed=True, probe=accept)
    assert len(plans) == 2 and _same_geometry(plans[0], planning._SM120_SMALL_M_FP8_GEOMETRY) and plans[1] == baseline
    assert planning._sm120_small_m_fp8_config(chain, baseline, replace(cc121, arch=103), True) is None


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("a_dtype,b_dtype", _SM120_FP8_PAIRS)
def test_sm120_small_m_fp8_k_floor_matches_the_compiler_auto_split_k(a_dtype, b_dtype):
    """The rule's depth floor (_SM120_SMALL_M_FP8_MIN_K_BYTES per row of A) is the sm120 auto split-K's own: at the last declining K
    and the first accepting one, the rule and the compiler's auto split-K flip together."""
    from cudnn.gemm.frost import planning
    from cudnn.gemm.frost.sm120 import compiler as C120

    floor = planning._SM120_SMALL_M_FP8_MIN_K_BYTES
    accept = lambda chain, config: None  # noqa: E731
    device = _rtx5090_device()
    N = _SM120_FP8_PROJECTION[0]
    underfilled = by_name("CONFIG_sm120_32x64x128_16x16x32_cluster1x1_warps2x4")
    for K in (floor - 1, floor):
        chain = _dense_fp8_chain(8, N, K)
        chain = replace(chain, matmul=replace(chain.matmul, a_dtype=a_dtype, b_dtype=b_dtype))
        baseline = _sm120_fp8_baseline(8, N, K)
        assert baseline.split_k_slices == 1
        config = planning._sm120_small_m_fp8_config(chain, baseline, device, True)
        assert (config is None) == (K < floor)
        assert (C120._auto_split_k(chain, underfilled, sm_count=device.sm_count).split_k_slices == 1) == (K < floor)
        expected = [baseline] if config is None else [config, baseline]
        assert planning.select_strategies(chain, baseline, device=device, shapes_fixed=True, probe=accept) == expected


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_sm120_small_m_fp8_override_shape_hedge_flips_at_the_weight_tile_bound():
    """An override-shape graph takes the block-scale rule's weight-grid hedge at the same constant: a grid of exactly
    _SMALL_M_WIDE_TILE_MAX_WEIGHT_TILES weight tiles passes it, one more declines it -- and takes the same plan once the shapes are fixed."""
    from cudnn.gemm.frost import planning

    bound = planning._SMALL_M_WIDE_TILE_MAX_WEIGHT_TILES
    accept = lambda chain, config: None  # noqa: E731
    device = _rtx5090_device()
    K = _SM120_FP8_PROJECTION[1]
    for N, unfixed_takes_it in ((bound * 128, True), (bound * 128 + 1, False)):
        chain, baseline = _dense_fp8_chain(8, N, K), _sm120_fp8_baseline(8, N, K)
        fixed = planning.select_strategies(chain, baseline, device=device, shapes_fixed=True, probe=accept)
        assert len(fixed) == 2 and _same_geometry(fixed[0], planning._SM120_SMALL_M_FP8_GEOMETRY), N
        unfixed = planning.select_strategies(chain, baseline, device=device, shapes_fixed=False, probe=accept)
        assert unfixed == (fixed if unfixed_takes_it else [baseline])
