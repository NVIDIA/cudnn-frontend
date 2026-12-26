# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage reuse and paired-CTA TMA completion for canonical NVFP4 Hadamard fprop."""

import importlib

import pytest
import torch

from determinism_utils import assert_bitwise, assert_replays, snapshot
from gemm.cutedsl.test_grouped_gemm_glu_branch_layout import canonicalize_c, make_problem, select_experts, snapshot_inputs
from gemm.cutedsl.test_grouped_gemm_glu_hadamard_layout import invoke, prepare, reference

pytestmark = pytest.mark.L0


@pytest.fixture(autouse=True)
def require_supported_arch():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("Canonical Hadamard requires SM100/103/107")


@pytest.mark.parametrize("discrete,tmem", [(False, False), (True, False), (False, True)], ids=["dense-smem", "discrete-smem", "dense-tmem"])
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
@pytest.mark.parametrize("k", [1792, 4096], ids=["K1792", "K4096"])
def test_hadamard_sfb_stage_reuse(discrete, tmem, dynamic, k):
    # Different K lengths exercise different ring phases at expert/tile changes.
    # Nonuniform scales distinguish stale stages and missing gate/up quarters.
    problem = make_problem(f=256, k=k, counts=(256, 0, 768), precision="nvfp4")
    original = snapshot_inputs(problem)
    args, owners = prepare(problem, discrete=discrete, tmem=tmem)
    args["use_dynamic_sched"] = dynamic
    legacy_args, legacy_owners = prepare(problem, layout="interleaved_32", discrete=discrete, tmem=tmem)
    legacy_args["use_dynamic_sched"] = dynamic
    expected = invoke(legacy_args)
    expected["c_tensor"] = canonicalize_c(expected["c_tensor"])
    actual = assert_replays(lambda: invoke(args), repeats=4)
    assert_bitwise(actual, expected)
    reference(problem, actual)
    assert_bitwise(snapshot_inputs(problem), original, "input bytes")


def test_hadamard_fp32_bias_replay_and_expert_order():
    # FP32 bias takes two warp-wide copies per 256-column tile. If one were skipped, half of the
    # tile's bias would be whatever the shared memory held before, which varies between calls.
    problem = make_problem(f=256, counts=(256, 512, 768), precision="nvfp4")
    problem[0]["bias_tensor"] = problem[0]["bias_tensor"].t().float().t()
    original = snapshot_inputs(problem)
    args, owners = prepare(problem)
    actual = assert_replays(lambda: invoke(args), repeats=4)
    reference(problem, actual)
    order = (2, 0, 1)
    reordered = select_experts(problem, order)
    reordered_args, reordered_owners = prepare(reordered)
    result = invoke(reordered_args)
    start = 0
    for position, expert in enumerate(order):
        count = problem[4][expert]
        original_start = sum(problem[4][:expert])
        for name in ("c_tensor", "d_tensor"):
            assert_bitwise({name: result[name][start : start + count]}, {name: actual[name][original_start : original_start + count]}, f"order={order}")
        for name in ("amax_tensor", "post_rht_amax_tensor"):
            assert_bitwise({name: result[name][position]}, {name: actual[name][expert]}, f"order={order}")
        start += count
    assert_bitwise(snapshot_inputs(problem), original, "input bytes")


@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@pytest.mark.parametrize("delayed_cta", [0, 1], ids=["leader-late", "follower-late"])
def test_hadamard_sfb_asymmetric_arrival(monkeypatch, discrete, delayed_cta):
    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    api = importlib.import_module("cudnn.gemm.cutedsl.grouped.glu_hadamard.api")
    original_copy = cute.copy

    @dsl_user_op
    def pause(*, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [],
            "nanosleep.u32 20000;",
            "~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def delay_producer():
        if cute.arch.block_idx_in_cluster() == delayed_cta:
            pause()

    def delayed_copy(atom, src, dst, **kwargs):
        # Delay actual TMA producers, including SFB, rather than a removed
        # shared-memory permutation. The AB barrier must cover both CTAs.
        if "tma_bar_ptr" in kwargs:
            delay_producer()
        return original_copy(atom, src, dst, **kwargs)

    problem = make_problem(f=256, k=4096, counts=(256, 0, 768), precision="nvfp4")
    args, owners = prepare(problem, discrete=discrete)
    expected = snapshot(invoke(args))
    reference(problem, expected)
    # Isolate wrapper caches so a precompiled, uninstrumented kernel cannot
    # satisfy this test, and delayed kernels cannot escape into later cases.
    monkeypatch.setattr(api, "_cache_of_GroupedGemmGluHadamardSm100Objects", {})
    monkeypatch.setattr(cute, "copy", delayed_copy)
    actual = assert_replays(lambda: invoke(args), repeats=4)
    assert_bitwise(actual, expected, "asymmetric CTA arrival")


@pytest.mark.parametrize("discrete,tmem", [(False, False), (True, False), (False, True)], ids=["dense-smem", "discrete-smem", "dense-tmem"])
def test_hadamard_sfb_warm_stress(monkeypatch, discrete, tmem):
    """Warm stress of the canonical GLU + Hadamard kernel over its refilled AB/SFB ring.

    Any differing byte fails. The warm-stress calibration control (the unsafe twin ring of ``stress_validation``) is not
    launched in this suite, so by ``assert_warm_stress``'s rule a clean run reports a skip (a coverage gap), not a pass."""
    import cutlass
    from warm_stress import StressCase, Validation, assert_warm_stress

    monkeypatch.delenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", raising=False)
    # K=4096 refills the AB/SFB ring; the M/N grid also spans persistent tiles.
    problem = make_problem(f=1024, k=4096, counts=(1024, 0, 2048), precision="nvfp4")
    args, owners = prepare(problem, discrete=discrete, tmem=tmem)
    actual = invoke(args)
    reference(problem, actual)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            captured = invoke(args)
        clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(2)
        report = assert_warm_stress(
            StressCase(
                f"canonical Hadamard SFB M=[1024,0,2048] N=2048 K=4096 discrete={discrete} tmem={tmem}",
                launch=graph.replay,
                outputs=captured,
                thread_blocks=2 * clusters,
                refills_per_launch=1,
            ),
            validation=Validation(False, "the calibration control is not run in this suite"),
        )
        print(report.text())
    finally:
        graph.reset()


@pytest.mark.parametrize("case", ["quant", "dense-smem", "discrete-smem", "dense-tmem"])
def test_warm_stress_resets_graph_on_skip(monkeypatch, case):
    import warm_stress

    graphs = []
    resets = []
    original_reset = torch.cuda.CUDAGraph.reset

    def skip_stress(stress_case, **kwargs):
        graphs.append(stress_case.launch.__self__)
        pytest.skip("Exercise the warm-stress budget skip cleanup")

    def record_reset(graph):
        resets.append(graph)
        original_reset(graph)

    monkeypatch.setattr(warm_stress, "assert_warm_stress", skip_stress)
    monkeypatch.setattr(torch.cuda.CUDAGraph, "reset", record_reset)
    try:
        with pytest.raises(pytest.skip.Exception, match="budget skip cleanup"):
            if case == "quant":
                module = importlib.import_module("gemm.cutedsl.test_grouped_gemm_glu_hadamard_quant_determinism")
                module.test_colwise_scale_warm_stress(monkeypatch)
            else:
                test_hadamard_sfb_warm_stress(monkeypatch, discrete=case == "discrete-smem", tmem=case == "dense-tmem")
        assert len(graphs) == 1
        assert graphs[0] in resets, "The skipped stress test must reset its captured graph"
    finally:
        # The RED control must also leave the CUDA context clean on old code.
        for graph in graphs:
            original_reset(graph)
