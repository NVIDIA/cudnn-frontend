# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileContributor: Wentao Guo, Phuong Nguyen

"""SM90 (Hopper) BF16 grouped GEMM wgrad through cudnn.ops.grouped_gemm_wgrad_backward."""

import cutlass
import pytest
import torch

from cudnn.tensor_adapter import has_wgmma
import cudnn

from gemm.cutedsl.test_grouped_gemm_sm90 import override_schedule
from gemm.cutedsl.test_grouped_gemm_wgrad_bf16_utils import (
    assert_grouped_gemm_wgrad_close,
    grouped_gemm_wgrad_bf16_reference,
    make_grouped_gemm_wgrad_bf16_problem,
)
from test_utils import operand_and_current_gpus

pytestmark = pytest.mark.L0


@pytest.fixture(autouse=True)
def require_sm90(request):
    if "operand_gpu_not_current" in request.fixturenames:
        return  # reports both GPUs' capabilities itself and builds no kernel: any GPU runs it
    if not torch.cuda.is_available() or not has_wgmma(torch.cuda.get_device_capability()[0]):
        pytest.skip("The SM90 grouped GEMM wgrad needs a cc 9.0 device")


@pytest.fixture
def operand_gpu_not_current(monkeypatch):
    """Operands on an SM90 GPU while an SM100 GPU is current (see test_utils.OperandGpuNotCurrent)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    from test_utils import OperandGpuNotCurrent
    from cudnn.gemm.cutedsl.grouped.wgrad import api
    from cudnn.gemm.cutedsl.grouped.wgrad._bf16_api import GroupedGemmWgradBf16API

    return lambda operand, current: OperandGpuNotCurrent(monkeypatch, operand, current, [GroupedGemmWgradBf16API], [api])


def run_wrapper(problem, schedule=None, **overrides):
    """``schedule`` forces the SM90 schedule ("cooperative" / "pingpong"); None keeps the heuristic."""
    kwargs = dict(
        a_tensor=problem["a"],
        b_tensor=problem["b"],
        sfa_tensor=None,
        sfb_tensor=None,
        offsets_tensor=problem["offsets"],
        wgrad_tensor=problem["output"],
        acc_dtype=torch.float32,
        wgrad_dtype=problem["output_dtype"],
    )
    kwargs.update(overrides)
    with override_schedule(schedule):
        return cudnn.ops.grouped_gemm_wgrad_backward(**kwargs)["wgrad_tensor"]


# id: (group_k_list, m, n, a_major, b_major, wgrad dtype, mma_tiler_mn, cluster_shape_mn); None takes the SM90 default.
CASES = {
    "default": ((256, 0, 256), 256, 256, "m", "n", torch.bfloat16, None, None),
    "kmajor-fp32": ((512, 256), 256, 512, "k", "k", torch.float32, None, None),
    "edge-n192": ((256, 512, 0, 256), 384, 192, "m", "n", torch.bfloat16, (128, 192), (2, 1)),
    "fp16-128x128-c11": ((0, 256, 768), 512, 256, "m", "n", torch.float16, (128, 128), (1, 1)),
    "64x256-c12": ((256,) * 8, 320, 512, "m", "n", torch.bfloat16, (64, 256), (1, 2)),
    "experts32": ((0, 256, 512, 1024) * 8, 512, 256, "m", "k", torch.bfloat16, None, None),
    "one-tile-cluster": ((256, 256), 128, 128, "k", "n", torch.bfloat16, None, (2, 1)),
    "long-k": ((4096, 256), 256, 256, "m", "n", torch.bfloat16, None, None),
}


@pytest.mark.parametrize("case", list(CASES))
def test_sm90_wgrad_matches_reference(case):
    group_k_list, m, n, a_major, b_major, dtype, tile, cluster = CASES[case]
    # A nonzero initial value checks that every tile, including empty experts' zeros, is overwritten.
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=group_k_list, m=m, n=n, a_major=a_major, b_major=b_major, output_dtype=dtype, initial_value=3.0)
    actual = run_wrapper(problem, mma_tiler_mn=tile, cluster_shape_mn=cluster)
    torch.cuda.synchronize()
    assert actual is problem["output"]
    assert_grouped_gemm_wgrad_close(actual, grouped_gemm_wgrad_bf16_reference(problem))


def test_sm90_wgrad_class_api_reuses_compile_across_token_counts():
    # The private class behind grouped_gemm_wgrad_backward on SM90.
    from cudnn.gemm.cutedsl.grouped.wgrad.api import _GroupedGemmWgradSm90

    sample = make_grouped_gemm_wgrad_bf16_problem(group_k_list=(256, 256), m=256, n=256, a_major="m", b_major="n")
    op = _GroupedGemmWgradSm90(
        sample_a=sample["a"],
        sample_b=sample["b"],
        sample_sfa=None,
        sample_sfb=None,
        sample_offsets=sample["offsets"],
        sample_wgrad=sample["output"],
        acc_dtype=torch.float32,
    )
    assert op.check_support()
    op.compile()
    for group_k_list in ((256, 256), (0, 1024), (768, 0)):
        problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=group_k_list, m=256, n=256, a_major="m", b_major="n", initial_value=-1.0)
        op.execute(
            a_tensor=problem["a"],
            b_tensor=problem["b"],
            sfa_tensor=None,
            sfb_tensor=None,
            offsets_tensor=problem["offsets"],
            wgrad_tensor=problem["output"],
        )
        torch.cuda.synchronize()
        assert_grouped_gemm_wgrad_close(problem["output"], grouped_gemm_wgrad_bf16_reference(problem))


def one_cluster_margin(cluster):
    """The CUDNNFE_CLUSTER_OVERLAP_MARGIN that leaves one persistent cluster: every CTA then runs all its slot's tiles."""
    return str(cutlass.utils.HardwareInfo().get_max_active_clusters(cluster[0] * cluster[1]) - 1)


# 3 M tiles x 1 N tile per expert: 15 tiles per CTA of the one cluster (8 for MMA group 0, 7 for group 1), two
# zero-token experts and one whose 2048 tokens wrap the A/B stages several times.
PINGPONG_GROUPS = (256, 0, 768, 0, 2048)


def test_sm90_wgrad_pingpong_one_cluster(monkeypatch):
    # Pingpong runs one configuration: 128x192 tiles on (2, 1) clusters (M 640: 3 cluster M tiles per expert).
    monkeypatch.setenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", one_cluster_margin((2, 1)))
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=PINGPONG_GROUPS, m=640, n=192, a_major="m", b_major="n", initial_value=3.0)
    actual = run_wrapper(problem, mma_tiler_mn=(128, 192), cluster_shape_mn=(2, 1), schedule="pingpong")
    torch.cuda.synchronize()
    assert_grouped_gemm_wgrad_close(actual, grouped_gemm_wgrad_bf16_reference(problem))


@pytest.mark.parametrize("tile,cluster", [((128, 256), (2, 1)), ((128, 192), (1, 2)), ((128, 128), (1, 1))], ids=["128x256-c21", "128x192-c12", "128x128-c11"])
def test_sm90_wgrad_cooperative_one_cluster(monkeypatch, tile, cluster):
    # One cluster makes each CTA reuse its tile_info stages many times (the case racecheck needs).
    monkeypatch.setenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", one_cluster_margin(cluster))
    m = 640 if cluster == (2, 1) else 384
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=PINGPONG_GROUPS, m=m, n=tile[1], a_major="m", b_major="n", initial_value=3.0)
    actual = run_wrapper(problem, mma_tiler_mn=tile, cluster_shape_mn=cluster, schedule="cooperative")
    torch.cuda.synchronize()
    assert_grouped_gemm_wgrad_close(actual, grouped_gemm_wgrad_bf16_reference(problem))


# id: (group_k_list, m, n, a_major, b_major, wgrad dtype, mma_tiler_mn, cluster_shape_mn, one cluster); None takes the
# pingpong tile (128, 192) and the (2, 1) cluster.
PINGPONG_CASES = {
    "default-ragged": ((0, 256, 512, 1024) * 4, 512, 384, "m", "n", torch.bfloat16, None, None, False),
    "kmajor-even-tiles": ((256, 0, 768, 512), 640, 192, "k", "k", torch.bfloat16, None, None, True),
    "fp32": ((512, 0, 256), 256, 576, "m", "k", torch.float32, (128, 192), (2, 1), False),
    "fp16-one-cluster": ((0, 768, 256), 640, 384, "k", "n", torch.float16, (128, 192), (2, 1), True),
}


@pytest.mark.parametrize("case", list(PINGPONG_CASES))
def test_sm90_wgrad_pingpong_matches_reference(monkeypatch, case):
    group_k_list, m, n, a_major, b_major, dtype, tile, cluster, one_cluster = PINGPONG_CASES[case]
    if one_cluster:
        monkeypatch.setenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", one_cluster_margin(cluster or (2, 1)))
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=group_k_list, m=m, n=n, a_major=a_major, b_major=b_major, output_dtype=dtype, initial_value=3.0)
    actual = run_wrapper(problem, mma_tiler_mn=tile, cluster_shape_mn=cluster, schedule="pingpong")
    torch.cuda.synchronize()
    assert_grouped_gemm_wgrad_close(actual, grouped_gemm_wgrad_bf16_reference(problem))


@pytest.mark.parametrize("tokens", [256, 0], ids=["buffer-256", "zero-tokens"])
@pytest.mark.parametrize("schedule", ["cooperative", "pingpong"])
def test_sm90_wgrad_all_experts_empty(schedule, tokens):
    # Every expert has 0 tokens (total K = 0), over a 256-token buffer or true (M, 0) / (0, N) inputs: dW is all zeros.
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=(tokens, 0, 0), m=256, n=384, a_major="m", b_major="n", initial_value=3.0)
    problem["offsets"].zero_()
    actual = run_wrapper(problem, schedule=schedule)
    torch.cuda.synchronize()
    assert actual is problem["output"]
    assert torch.count_nonzero(actual) == 0


@pytest.mark.parametrize(
    "overrides,error,match",
    [
        (dict(accumulate_on_output=True), ValueError, "accumulate_on_output"),
        (dict(output_mode="discrete"), ValueError, "output_mode"),
        (dict(input_order="tensor_ragged"), ValueError, "input_order"),
        (dict(mma_tiler_mn=(256, 128)), ValueError, "mma_tiler_mn"),
        (dict(sf_vec_size=32), ValueError, "sf_vec_size"),
        (dict(cluster_shape_mn=(4, 4)), ValueError, "Unsupported BF16 grouped GEMM wgrad configuration"),
        (dict(sf_fp8_dtype_override="e5m3"), ValueError, "sf_fp8_dtype_override"),
        (dict(scheduler_counter_tensor="counter"), ValueError, "scheduler_counter_tensor"),
        (dict(descriptor_workspace="workspace"), ValueError, "descriptor_workspace"),
        (dict(streaming_signal="signal", streaming_signal_rows=256), ValueError, "streaming_signal is not supported"),
        (dict(streaming_signal_rows=256), ValueError, "streaming_signal_rows"),
        (dict(schedule="pingpong", mma_tiler_mn=(128, 256)), ValueError, "pingpong runs only"),
        (dict(schedule="pingpong", mma_tiler_mn=(128, 128)), ValueError, "pingpong runs only"),
        (dict(schedule="pingpong", mma_tiler_mn=(128, 160)), ValueError, "pingpong runs only"),
        (dict(schedule="pingpong", mma_tiler_mn=(64, 256), cluster_shape_mn=(1, 2)), ValueError, "pingpong runs only"),
        (dict(schedule="pingpong", mma_tiler_mn=(128, 192), cluster_shape_mn=(1, 2)), ValueError, "pingpong runs only"),
        (dict(schedule="stream-k"), ValueError, "SM90 schedule override must be"),
    ],
    ids=[
        "accumulate",
        "discrete",
        "ragged",
        "tile-m-256",
        "sf-vec-size",
        "cluster-16",
        "sf-fp8-override",
        "scheduler-counter",
        "descriptor-workspace",
        "streaming-signal",
        "streaming-signal-rows",
        "pingpong-128x256",
        "pingpong-128x128",
        "pingpong-128x160",
        "pingpong-64x256-c12",
        "pingpong-128x192-c12",
        "schedule-name",
    ],
)
def test_sm90_wgrad_rejects_unsupported(overrides, error, match):
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=(256, 256), m=256, n=256)
    if overrides.get("output_mode") == "discrete":
        ptrs = torch.tensor([t.data_ptr() for t in problem["output"]], dtype=torch.int64, device="cuda")
        overrides = dict(overrides, wgrad_tensor=None, wgrad_ptrs=ptrs)
    if overrides.get("scheduler_counter_tensor") == "counter":
        overrides = dict(overrides, atomic_counter_claim=True, scheduler_counter_tensor=torch.zeros(1, dtype=torch.int32, device="cuda"))
    if overrides.get("descriptor_workspace") == "workspace":
        overrides = dict(overrides, descriptor_workspace=torch.empty(1024, dtype=torch.uint8, device="cuda"))
    if overrides.get("streaming_signal") == "signal":
        overrides = dict(overrides, streaming_signal=torch.full((2,), -1, dtype=torch.int32, device="cuda"))
    with pytest.raises(error, match=match):
        run_wrapper(problem, **overrides)


def test_sm90_wgrad_sm100_default_tile_selects_the_sm90_tile():
    # mma_tiler_mn=(256, 256), the default and an SM100 tile, runs the SM90 default tile: the bytes of mma_tiler_mn=None.
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=(256, 0, 512), m=256, n=384, a_major="m", b_major="n", initial_value=3.0)
    expected = run_wrapper(problem, mma_tiler_mn=None).clone()
    problem["output"].fill_(3.0)
    actual = run_wrapper(problem, mma_tiler_mn=(256, 256))
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)
    assert_grouped_gemm_wgrad_close(actual, grouped_gemm_wgrad_bf16_reference(problem))


def test_sm90_wgrad_rejects_scale_factors():
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=(256, 256), m=256, n=256)
    scales = torch.ones(1, dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="sfa_tensor"):
        run_wrapper(problem, sfa_tensor=scales, sfb_tensor=scales)


@pytest.mark.parametrize("operand", ["a_tensor", "b_tensor"])
def test_sm90_wgrad_rejects_negative_view_warm(operand):
    # A negative view reads as its unresolved values; it is rejected on the cold call and on the memoized one.
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=(256, 256), m=256, n=256)
    run_wrapper(problem)
    with pytest.raises(ValueError, match="negative view"):
        run_wrapper(problem, **{operand: torch._neg_view(problem[operand[0]])})


@pytest.mark.parametrize(
    "overrides,match",
    [
        (dict(use_pdl=True), "use_pdl"),
        (dict(launch_pdl_dependents_at_entry=True), "launch_pdl_dependents_at_entry"),
        (dict(use_pdl=True, pdl_mode="trigger_then_wait_at_exit"), "pdl_mode"),
        (dict(atomic_counter_claim=True, sample_scheduler_counter="counter"), "sample_scheduler_counter"),
        (dict(streaming_signal_rows=256), "streaming_signal_rows"),
    ],
    ids=["use-pdl", "pdl-dependents-at-entry", "pdl-mode", "sample-scheduler-counter", "streaming-signal-rows"],
)
def test_sm90_wgrad_class_rejects_unsupported(overrides, match):
    # The private class behind grouped_gemm_wgrad_backward names each option the SM90 kernel does not implement.
    from cudnn.gemm.cutedsl.grouped.wgrad.api import _GroupedGemmWgradSm90

    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=(256, 256), m=256, n=256, a_major="m", b_major="n")
    if overrides.get("sample_scheduler_counter") == "counter":
        overrides = dict(overrides, sample_scheduler_counter=torch.zeros(1, dtype=torch.int32, device="cuda"))
    with pytest.raises(ValueError, match=match):
        _GroupedGemmWgradSm90(
            sample_a=problem["a"],
            sample_b=problem["b"],
            sample_sfa=None,
            sample_sfb=None,
            sample_offsets=problem["offsets"],
            sample_wgrad=problem["output"],
            acc_dtype=torch.float32,
            **overrides,
        ).check_support()


def test_sm90_wgrad_accepts_atomic_counter_claim():
    # The SM90 kernel always claims tiles from its own atomic counter, so atomic_counter_claim=True runs the same kernel.
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=(256, 0, 512), m=256, n=256, a_major="m", b_major="n", initial_value=3.0)
    actual = run_wrapper(problem, atomic_counter_claim=True)
    torch.cuda.synchronize()
    assert_grouped_gemm_wgrad_close(actual, grouped_gemm_wgrad_bf16_reference(problem))


def test_sm90_wgrad_backward_matches_sm100_wrapper_signature():
    # grouped_gemm_wgrad_backward takes grouped_gemm_wgrad_wrapper_sm100's parameters in its order, with its defaults.
    import inspect

    backward = inspect.signature(cudnn.ops.grouped_gemm_wgrad_backward).parameters
    wrapper = inspect.signature(cudnn.grouped_gemm_wgrad_wrapper_sm100).parameters
    assert list(backward) == list(wrapper)
    assert all(backward[name].default == wrapper[name].default and backward[name].kind == wrapper[name].kind for name in backward)


def test_sm90_wgrad_rejects_sm100_names():
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=(256, 256), m=256, n=256, a_major="m", b_major="n")
    with pytest.raises(RuntimeError, match="requires SM100"):
        cudnn.grouped_gemm_wgrad_wrapper_sm100(
            a_tensor=problem["a"],
            b_tensor=problem["b"],
            sfa_tensor=None,
            sfb_tensor=None,
            offsets_tensor=problem["offsets"],
            wgrad_tensor=problem["output"],
            acc_dtype=torch.float32,
            wgrad_dtype=problem["output_dtype"],
        )


@pytest.mark.parametrize("operand,current", [((9, 0), (10, 0)), ((10, 0), (9, 0))], ids=["sm90-operands", "sm100-operands"])
def test_wgrad_runs_on_the_operand_gpu(operand_gpu_not_current, operand, current):
    """The architecture, support checks, compile, default stream and launch follow a_tensor's GPU, not the current one;
    the caller's current device is restored."""
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=(256, 512), m=256, n=256, a_major="m", b_major="n")
    gpus = operand_gpu_not_current(operand, current)
    run_wrapper(problem)
    assert torch.cuda.current_device() == gpus.other
    assert gpus.events == gpus.expected_events()


# The module's autouse check reads the current GPU; this test picks its two GPUs by capability itself.
@pytest.mark.parametrize("require_sm90", [pytest.param(None, id="sm90-operands")])
def test_wgrad_on_another_gpu():
    """Operands on an SM90 GPU while another GPU (any architecture) is current give the bytes of the same call with the
    SM90 GPU current, and the other GPU stays current. Skips unless both exist (see test_utils.operand_and_current_gpus).
    """
    operand, current = operand_and_current_gpus(lambda capability: has_wgmma(capability[0]), "SM90")
    with torch.cuda.device(operand):
        problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=(256, 512), m=256, n=256, a_major="m", b_major="n", initial_value=3.0)
        expected = run_wrapper(problem).clone()
        problem["output"].fill_(3.0)
    with torch.cuda.device(current):
        actual = run_wrapper(problem)
        assert torch.cuda.current_device() == current
    torch.cuda.synchronize(operand)
    assert actual.device == problem["a"].device
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
