# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileContributor: Wentao Guo, Phuong Nguyen

"""SM90 (Hopper) BF16 grouped GEMM wgrad: grouped_gemm_wgrad_wrapper_sm90 / GroupedGemmWgradSm90."""

import cutlass
import pytest
import torch

from cudnn.tensor_adapter import has_wgmma
import cudnn

from determinism_utils import assert_bitwise, snapshot
from gemm.cutedsl.test_grouped_gemm_sm90 import override_schedule
from gemm.cutedsl.test_grouped_gemm_wgrad_bf16_utils import (
    assert_grouped_gemm_wgrad_close,
    grouped_gemm_wgrad_bf16_reference,
    make_grouped_gemm_wgrad_bf16_problem,
)

pytestmark = pytest.mark.L0


@pytest.fixture(autouse=True)
def require_sm90():
    if not torch.cuda.is_available() or not has_wgmma(torch.cuda.get_device_capability()[0]):
        pytest.skip("The SM90 grouped GEMM wgrad needs a cc 9.0 device")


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
        return cudnn.grouped_gemm_wgrad_wrapper_sm90(**kwargs)["wgrad_tensor"]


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
    sample = make_grouped_gemm_wgrad_bf16_problem(group_k_list=(256, 256), m=256, n=256, a_major="m", b_major="n")
    op = cudnn.GroupedGemmWgradSm90(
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
        (dict(accumulate_on_output=True), NotImplementedError, "accumulate_on_output"),
        (dict(output_mode="discrete"), NotImplementedError, "dense output"),
        (dict(input_order="tensor_ragged"), NotImplementedError, "Tensor2D"),
        (dict(mma_tiler_mn=(256, 128)), ValueError, "Unsupported BF16 grouped GEMM wgrad configuration"),
        (dict(cluster_shape_mn=(4, 4)), ValueError, "Unsupported BF16 grouped GEMM wgrad configuration"),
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
        "cluster-16",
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
    with pytest.raises(error, match=match):
        run_wrapper(problem, **overrides)


def test_sm90_wgrad_names_match_sm100_signatures():
    import inspect

    assert inspect.signature(cudnn.grouped_gemm_wgrad_wrapper_sm90) == inspect.signature(cudnn.grouped_gemm_wgrad_wrapper_sm100)
    for method in ("__init__", "check_support", "compile", "execute"):
        assert inspect.signature(getattr(cudnn.GroupedGemmWgradSm90, method)) == inspect.signature(getattr(cudnn.GroupedGemmWgradSm100, method))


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


# ---------------------------------------------------------------------------
# Kernel class options (MoEGroupedGemmWgradBF16KernelSm90; the SM90 wrapper does not take them)
# ---------------------------------------------------------------------------

# (mma_tiler_mn, cluster_shape_mn) per schedule: pingpong runs only on 128x192 tiles and (2, 1) clusters. A one-CTA
# cluster claims without the cluster broadcast, a (2, 1) pair through it.
KERNEL_CONFIGS = {"cooperative": ((128, 256), (2, 1)), "cooperative-c11": ((128, 128), (1, 1)), "pingpong": ((128, 192), (2, 1))}
KERNEL_GROUPS = (256, 0, 1024, 256, 0, 0, 512, 2048)
KERNEL_M, KERNEL_N = 1024, 768


def kernel_problem():
    return make_grouped_gemm_wgrad_bf16_problem(group_k_list=KERNEL_GROUPS, m=KERNEL_M, n=KERNEL_N, a_major="m", b_major="n")


def sm90_kernel(schedule, **options):
    from cudnn.gemm.cutedsl.grouped.wgrad.moe_grouped_gemm_wgrad_sm90 import MoEGroupedGemmWgradBF16KernelSm90

    tile, cluster = KERNEL_CONFIGS[schedule]
    return MoEGroupedGemmWgradBF16KernelSm90(
        mma_tiler_mn=tile, cluster_shape_mn=cluster, expert_cnt=len(KERNEL_GROUPS), pingpong=schedule == "pingpong", **options
    )


def max_active_clusters(schedule):
    _, (cluster_m, cluster_n) = KERNEL_CONFIGS[schedule]
    return cutlass.utils.HardwareInfo().get_max_active_clusters(cluster_m * cluster_n)


def compile_sm90_kernel(kernel, problem, workspace, clusters, scheduler_counter=None):
    """Dense output, compiled as the wrapper does, plus ``scheduler_counter``."""
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    def operand(tensor, align):
        return from_dlpack(tensor, assumed_align=align, enable_tvm_ffi=True)

    return cute.compile(
        kernel,
        operand(problem["a"], 16),
        operand(problem["b"], 16),
        operand(problem["output"], 16),
        operand(problem["offsets"], 4),
        operand(workspace, 128),
        clusters,
        make_fake_stream(use_tvm_ffi_env_stream=False),
        None,
        operand(scheduler_counter, 4) if isinstance(scheduler_counter, torch.Tensor) else scheduler_counter,
        options="--enable-tvm-ffi",
    )


def sm90_launcher(problem, schedule, scheduler_counter=None, workspace=None, **options):
    """The kernel class compiled with ``options`` on every persistent cluster; the call launches it on torch's current
    stream, into ``output`` and through ``workspace`` (default: one of its own)."""
    from cuda.bindings import driver as cuda

    kernel = sm90_kernel(schedule, **options)
    own_workspace = torch.zeros(kernel.get_workspace_bytes(), dtype=torch.uint8, device="cuda") if workspace is None else workspace
    compiled = compile_sm90_kernel(kernel, problem, own_workspace, max_active_clusters(schedule), scheduler_counter)

    def launch(output, workspace=own_workspace):
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled(problem["a"], problem["b"], output, problem["offsets"], workspace, stream, None, scheduler_counter)

    return launch


def plain_launch_bytes(problem, launch):
    """The default kernel's output (``launch``): every tile written (no NaN left) and close to the reference."""
    output = torch.full_like(problem["output"], float("nan"))
    launch(output)
    torch.cuda.synchronize()
    expected = snapshot({"wgrad": output})
    assert_grouped_gemm_wgrad_close(expected["wgrad"], grouped_gemm_wgrad_bf16_reference(problem))
    return expected


@pytest.mark.parametrize(
    "schedule, use_pdl, at_entry",
    [("cooperative", True, False), ("cooperative", False, True), ("cooperative", True, True), ("pingpong", True, True)],
    ids=["pdl", "dependents_at_entry", "both", "pingpong-both"],
)
def test_sm90_wgrad_pdl_matches_plain_launch(schedule, use_pdl, at_entry):
    """use_pdl and launch_pdl_dependents_at_entry change only how the kernels launch: the bytes equal the default
    kernel's."""
    problem = kernel_problem()
    expected = plain_launch_bytes(problem, sm90_launcher(problem, schedule))
    output = torch.full_like(problem["output"], float("nan"))
    sm90_launcher(problem, schedule, use_pdl=use_pdl, launch_pdl_dependents_at_entry=at_entry)(output)
    torch.cuda.synchronize()
    assert_bitwise({"wgrad": output}, expected, f"use_pdl={use_pdl} launch_pdl_dependents_at_entry={at_entry} vs default")


def test_sm90_wgrad_pdl_waits_for_its_predecessor():
    """With use_pdl the helper kernel launches as the programmatic dependent of the kernel before it and waits for it,
    and the main kernel waits for the helper. Here that predecessor is ``EarlyReleaseWriter`` writing A: it releases its
    dependents first and writes A last, so a read of A in front of the waits takes other bytes. The bytes equal the
    default kernel's with use_pdl on and off, eager and replayed from a CUDA graph. The positive control (a dependent
    copy without a wait behind the same writer) shows the early start reproduces."""
    from pdl_dependent_copy import DependentCopy, EarlyReleaseWriter

    problem = kernel_problem()
    plain = sm90_launcher(problem, "cooperative")
    expected = plain_launch_bytes(problem, plain)
    a_flat = problem["a"].as_strided((problem["a"].numel(),), (1,))
    a_bytes = a_flat.clone()
    pdl = sm90_launcher(problem, "cooperative", use_pdl=True)
    output = torch.full_like(problem["output"], float("nan"))

    writer = EarlyReleaseWriter(torch.device("cuda"), passes=1)
    unwaited = DependentCopy(torch.device("cuda"), wait=False)
    seen = torch.empty_like(a_flat)
    chains = {"plain": lambda: (writer(a_bytes, a_flat), plain(output)), "use_pdl": lambda: (writer(a_bytes, a_flat), pdl(output))}

    def control():
        writer(a_bytes, a_flat)
        unwaited(a_flat, seen)

    def run(chain):
        a_flat.zero_()
        output.fill_(float("nan"))
        torch.cuda.synchronize()
        chain()
        torch.cuda.synchronize()

    for chain in (*chains.values(), control):  # warm every launch
        run(chain)
    early_starts = 0
    for mode in ("eager", "graph"):
        graphs = {}
        if mode == "graph":
            for key, chain in (*chains.items(), ("control", control)):
                graphs[key] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graphs[key]):
                    chain()
        try:
            for _ in range(3):
                run(graphs["control"].replay if graphs else control)
                early_starts += not torch.equal(seen, a_bytes)
                for key, chain in chains.items():
                    run(graphs[key].replay if graphs else chain)
                    assert_bitwise({"wgrad": output}, expected, f"{key} behind a writer of A, {mode}")
        finally:
            for graph in graphs.values():
                graph.reset()
    if early_starts == 0:
        pytest.skip("the outputs match, but the early start of a dependent did not reproduce on this device (a coverage gap)")


def cluster_tiles(schedule, experts):
    """Output tiles of a whole cluster: the unit a claim takes."""
    (tile_m, tile_n), (cluster_m, cluster_n) = KERNEL_CONFIGS[schedule]
    return experts * -(-KERNEL_M // (tile_m * cluster_m)) * -(-KERNEL_N // (tile_n * cluster_n))


@pytest.mark.parametrize("schedule", ["cooperative", "cooperative-c11"])
def test_sm90_wgrad_caller_scheduler_counter(schedule):
    """With a caller's scheduler_counter the clusters claim from it and nothing resets it: a launch claims the tiles
    from the counter's value to the end of the tile list, and each cluster takes one final empty claim, so the counter
    ends at tiles + clusters. Launches that share the counter split one tile list, and the bytes equal the default
    kernel's. The workspace counter is neither reset nor claimed from."""
    problem = kernel_problem()
    expected = plain_launch_bytes(problem, sm90_launcher(problem, schedule))
    clusters = max_active_clusters(schedule)
    tiles = cluster_tiles(schedule, len(KERNEL_GROUPS))
    expert_tiles = cluster_tiles(schedule, 1)
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    workspaces = [torch.full((sm90_kernel(schedule).get_workspace_bytes(),), 0xA5, dtype=torch.uint8, device="cuda") for _ in range(3)]
    poison = workspaces[0].clone()
    launch = sm90_launcher(problem, schedule, counter, workspaces[0], atomic_counter_claim=True)
    current = torch.cuda.current_stream()

    def claims():
        torch.cuda.synchronize()
        return int(counter.item())

    # From zero, one launch claims every tile.
    output = torch.full_like(problem["output"], float("nan"))
    launch(output)
    assert claims() == tiles + clusters
    assert_bitwise({"wgrad": output}, expected, "caller counter vs workspace counter")

    # Not reset: every claim is past the last tile, so nothing is written.
    output.fill_(float("nan"))
    launch(output)
    assert claims() == tiles + 2 * clusters
    assert torch.isnan(output).all(), "a launch on an exhausted caller counter wrote tiles"

    # Preset to the first tile of expert 2: experts 0 and 1 stay unwritten.
    counter.fill_(2 * expert_tiles)
    launch(output)
    assert claims() == tiles + clusters
    assert torch.isnan(output[:2]).all(), "tiles in front of the caller counter's value were written"
    assert_bitwise({"wgrad": output[2:]}, {"wgrad": expected["wgrad"][2:]}, "caller counter from expert 2 vs workspace counter")

    # One reset shared by three launches on three streams: each tile is written by exactly one of them.
    counter.zero_()
    outputs = [torch.full_like(problem["output"], float("nan")) for _ in workspaces]
    streams = [torch.cuda.Stream() for _ in workspaces]
    for output, workspace, stream in zip(outputs, workspaces, streams):
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            launch(output, workspace)
    for stream in streams:
        current.wait_stream(stream)
    assert claims() == tiles + len(workspaces) * clusters
    written = torch.stack([~torch.isnan(output) for output in outputs])
    assert torch.equal(written.sum(0), torch.ones_like(written[0], dtype=torch.int64)), "a tile was written by two launches or by none"
    merged = torch.where(written[0], outputs[0], torch.where(written[1], outputs[1], outputs[2]))
    assert_bitwise({"wgrad": merged}, expected, "three launches sharing a caller counter vs workspace counter")
    for workspace in workspaces:
        assert torch.equal(workspace, poison), "the workspace counter was written"


def test_sm90_wgrad_caller_scheduler_counter_helper_launch_and_pdl():
    """The helper kernel only resets the workspace counter, so with a caller's scheduler_counter it is not launched:
    one kernel per call, two with the workspace counter. With use_pdl the main kernel then waits for the kernel right
    before it. Here that predecessor is ``EarlyReleaseWriter`` resetting the counter: it releases its dependents first
    and reaches the counter last, from a value past the last tile, so a claim in front of the wait would write nothing.
    The bytes equal the default kernel's with use_pdl on and off, eager and replayed from a CUDA graph. The positive
    control (a dependent copy without a wait behind the same writer) shows the early start reproduces."""
    from launch_records import kernel_records
    from pdl_dependent_copy import DependentCopy, EarlyReleaseWriter

    problem = kernel_problem()
    expected = plain_launch_bytes(problem, sm90_launcher(problem, "cooperative"))
    counter_buf = torch.zeros((1 << 20) + 1, dtype=torch.int32, device="cuda")
    counter = counter_buf[-1:]
    reset = torch.zeros_like(counter_buf)
    exhausted = torch.full_like(counter_buf, cluster_tiles("cooperative", len(KERNEL_GROUPS)))
    plain = sm90_launcher(problem, "cooperative", counter, atomic_counter_claim=True)
    pdl = sm90_launcher(problem, "cooperative", counter, atomic_counter_claim=True, use_pdl=True)
    own_counter = sm90_launcher(problem, "cooperative", atomic_counter_claim=True)
    output = torch.full_like(problem["output"], float("nan"))
    for name, launch, kernels in (("caller counter", plain, 1), ("caller counter, use_pdl", pdl, 1), ("workspace counter", own_counter, 2)):
        records = kernel_records(lambda: launch(output))
        if not records:
            pytest.skip("the profiler recorded no kernel launch on this node")
        assert len(records) == kernels, f"{name}: {[r.name for r in records]}"

    writer = EarlyReleaseWriter(torch.device("cuda"), passes=1)
    unwaited = DependentCopy(torch.device("cuda"), wait=False)
    seen = torch.empty_like(counter_buf)
    chains = {"plain": lambda: (writer(reset, counter_buf), plain(output)), "use_pdl": lambda: (writer(reset, counter_buf), pdl(output))}

    def control():
        writer(reset, counter_buf)
        unwaited(counter_buf, seen)

    def run(chain):
        counter_buf.copy_(exhausted)
        output.fill_(float("nan"))
        torch.cuda.synchronize()
        chain()
        torch.cuda.synchronize()

    for chain in (*chains.values(), control):  # warm every launch
        run(chain)
    early_starts = 0
    for mode in ("eager", "graph"):
        graphs = {}
        if mode == "graph":
            for key, chain in (*chains.items(), ("control", control)):
                graphs[key] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graphs[key]):
                    chain()
        try:
            for _ in range(3):
                run(graphs["control"].replay if graphs else control)
                early_starts += not torch.equal(seen, reset)
                for key, chain in chains.items():
                    run(graphs[key].replay if graphs else chain)
                    assert_bitwise({"wgrad": output}, expected, f"{key} behind a counter reset, {mode}: caller counter vs workspace counter")
        finally:
            for graph in graphs.values():
                graph.reset()
    if early_starts == 0:
        pytest.skip("the outputs match, but the early start of a dependent did not reproduce on this device (a coverage gap)")


@pytest.mark.parametrize(
    "claim, dtype, shape",
    [(False, torch.int32, (1,)), (True, torch.int64, (1,)), (True, torch.int32, (0,)), (True, torch.int32, (2,)), (True, torch.int32, None)],
    ids=["without_claim", "int64", "empty", "two_elements", "dynamic_shape"],
)
def test_sm90_wgrad_scheduler_counter_rejections(claim, dtype, shape):
    """A caller's scheduler_counter needs atomic_counter_claim, int32 and a static shape of one element (every claim adds
    to it); the kernel refuses it when it traces."""
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_tensor

    problem = kernel_problem()
    kernel = sm90_kernel("cooperative", atomic_counter_claim=claim)
    workspace = torch.zeros(kernel.get_workspace_bytes(), dtype=torch.uint8, device="cuda")
    if shape is None:
        scheduler_counter = make_fake_tensor(cutlass.Int32, (cute.sym_int(),), stride=(1,), assumed_align=4)
    else:
        scheduler_counter = torch.zeros(shape, dtype=dtype, device="cuda")
    with pytest.raises(ValueError, match="scheduler_counter"):
        compile_sm90_kernel(kernel, problem, workspace, 1, scheduler_counter)
