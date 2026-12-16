# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Streaming signal options of the BF16 grouped GEMM kernels (plain and GLU).

Each signal path must give the same bits as the stock dynamic scheduler: the tile math is the same, only the order
in which tiles run and the readiness waits differ.

L0 keeps one case per behaviour, chosen to reuse the kernels the determinism suite compiles; the remaining routings,
release orders and chunk shapes are L1.
"""

import os

import pytest
import torch

from determinism_utils import assert_bitwise
from gemm.cutedsl._streaming_signal import BIG_EXPERT, MANY_EXPERTS_64, ROWS_ALIGNMENT, SMALL_EXPERTS_64, compile_once, kernel_args, launch_args
from gemm.cutedsl._streaming_signal import make_kernel as build_kernel
from gemm.cutedsl._streaming_signal import make_problem, new_buffers, signal_ready, spin_before_pdl_launch
from gemm.cutedsl._streaming_signal import CHAIN_ENQUEUED, DEADLOCK_REPRO_ENV, TOPOLOGY_CHILD_ENV, topology_in_child

EXPERTS = 4
HIDDEN = 512
FFN = 512


@pytest.fixture(autouse=True)
def require_sm10x():
    """Every test here: an SM10x GPU (compute capability 10.x) with tcgen05, and a CuTe DSL that is new enough and
    targets the device."""
    skip_unless_sm10x()


def skip_unless_sm10x(device=None):
    """Skip unless ``device`` (default: the current GPU) is SM10x with tcgen05 and the CuTe DSL is new enough and
    targets it."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_state, cutedsl_too_old
    from cudnn.tensor_adapter import has_tcgen05

    cc = torch.cuda.get_device_capability(device)
    if cc[0] != 10 or not has_tcgen05(cc[0]):
        pytest.skip("an SM10x GPU (compute capability 10.x) is required")
    if cutedsl_too_old(cutedsl_state()[1]):
        pytest.skip(f"the CuTe DSL is older than the library floor: {cutedsl_state()[1]}")
    reason = cutedsl_arch_requirement_error(cc)
    if reason is not None:
        pytest.skip(reason)


def levels(cases, l0, ids):
    """``cases`` as pytest params: L0 for those in ``l0``, L1 for the rest."""
    return [pytest.param(*case, marks=pytest.mark.L0 if case in l0 else pytest.mark.L1, id=ids(*case)) for case in cases]


def kernel_classes():
    from cudnn.gemm.cutedsl.grouped.unfused.moe_grouped_gemm import MoEGroupedGemmBf16Kernel
    from cudnn.gemm.cutedsl.grouped.glu.moe_grouped_gemm_glu_bias import MoEGroupedGemmGluBiasBf16Kernel

    return MoEGroupedGemmBf16Kernel, MoEGroupedGemmGluBiasBf16Kernel


def make_kernel(glu, one_cta=False, experts=EXPERTS, **options):
    return build_kernel(glu, experts, one_cta, **options)


def run(kernel, problem, glu, prepare_workspace=None, max_active_clusters=None, stream=None, defer_launch=False):
    """Compile ``kernel`` on ``problem`` (once per construction and layout) and launch it, or with ``defer_launch`` leave
    the launch to the caller; returns (C, D, workspace, launch), ``launch`` None once launched.  ``prepare_workspace(ws)``
    runs on the launch stream first."""
    import cuda.bindings.driver as cuda

    buffers = new_buffers(kernel, problem, glu)
    c, d, workspace = buffers
    stream = stream or torch.cuda.current_stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        if prepare_workspace is not None:
            prepare_workspace(workspace)
    compiled = compile_once(kernel, problem, glu, buffers, max_active_clusters)
    runtime_args = launch_args(kernel_args(problem, glu, *buffers))
    cu_stream = cuda.CUstream(stream.cuda_stream)

    def launch():
        spin_before_pdl_launch(kernel, stream)
        compiled(*runtime_args, cu_stream)

    if defer_launch:
        return c, d, workspace, launch
    launch()
    return c, d, workspace, None


def plain_reference(problem):
    a, b, alpha, prob = problem["a"].float(), problem["b"].float(), problem["alpha"], problem["prob"][:, 0, 0]
    out = torch.zeros(problem["rows"], problem["n"], device="cuda")
    begin = 0
    for expert, end in enumerate(problem["offsets"].tolist()):
        out[begin:end] = alpha[expert] * (a[begin:end] @ b[expert].T)
        begin = end
    return out, out * prob[:, None]


def valid_rows(problem):
    return int(problem["offsets"][-1].item())


# Rows per expert.  More than 32 experts take the batch opener several lane rounds; an expert of more than 16 M tiles
# (EXPERT_BATCH_MAX_M_TILES) needs several batches; with many small experts one opening publishes several batches.
ROUTINGS = {
    "uneven": [700, 0, 256, 1],
    "one_expert": [1300, 0, 0, 0],
    "many_experts_64": MANY_EXPERTS_64,
    "many_experts_128_small": [(256, 300, 512, 600, 768)[i % 5] for i in range(128)],
    "small_experts_64": SMALL_EXPERTS_64,
    "big_expert": BIG_EXPERT,
    "mostly_empty": [700 if i == 5 else 300 if i == 31 else 0 for i in range(32)],
    "rows_not_aligned": [255, 257, 511, 1025],
}


def experts_of(routing):
    return len(ROUTINGS[routing])


MATCH_CASES = [(glu, variant, routing) for glu in (False, True) for variant in ("signal", "signal_layout_pdl") for routing in sorted(ROUTINGS)]
MATCH_L0 = {
    (False, "signal", "many_experts_64"),
    (True, "signal", "big_expert"),
    (False, "signal_layout_pdl", "big_expert"),
    (False, "signal", "small_experts_64"),
    (True, "signal", "small_experts_64"),
}


@pytest.mark.parametrize(
    "glu, variant, routing", levels(MATCH_CASES, MATCH_L0, lambda glu, variant, routing: f"{'glu' if glu else 'plain'}-{variant}-{routing}")
)
def test_signal_consumer_matches_dynamic(glu, variant, routing):
    n = 2 * FFN if glu else FFN
    problem = make_problem(ROUTINGS[routing], n, HIDDEN, seed=len(routing))
    capacity = problem["rows"] // ROWS_ALIGNMENT
    options = dict(use_dynamic_sched=True, streaming_signal_capacity=capacity)
    if variant == "signal_layout_pdl":
        options.update(device_layout=True, use_pdl=True, launch_pdl_dependents_at_entry=True)
    experts = experts_of(routing)
    stock_c, stock_d, _, _ = run(make_kernel(glu, experts=experts, use_dynamic_sched=True), problem, glu)
    signal_kernel = make_kernel(glu, experts=experts, **options)
    c, d, _, _ = run(signal_kernel, problem, glu, prepare_workspace=signal_ready(signal_kernel))
    torch.cuda.synchronize()
    rows = valid_rows(problem)
    assert torch.equal(c[:rows], stock_c[:rows])
    assert torch.equal(d[:rows], stock_d[:rows])
    if not glu:
        c_ref, d_ref = plain_reference(problem)
        torch.testing.assert_close(c[:rows].float(), c_ref[:rows], atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(d[:rows].float(), d_ref[:rows], atol=2e-2, rtol=2e-2)


@pytest.mark.L0
@pytest.mark.parametrize("glu", [False, True], ids=["plain", "glu"])
def test_ab_stages_fill_the_target_shared_memory(glu):
    """The A/B stages are sized for the compile target's shared memory (SM107 has more than SM100/SM103): the kernel's
    shared storage fits the target's capacity, and one more A/B stage would not. Compile only, so a DSL target other
    than the device's is checked without a launch."""
    from cudnn._cutlass_compat import get_smem_capacity_in_bytes

    n = 2 * FFN if glu else FFN
    problem = make_problem(ROUTINGS["uneven"], n, HIDDEN)
    kernel = make_kernel(glu, use_dynamic_sched=True, streaming_signal_capacity=problem["rows"] // ROWS_ALIGNMENT)
    # A fresh compile: the trace sets the kernel's shared storage.
    kernel.test_compile_key = (kernel.test_compile_key, object())
    compile_once(kernel, problem, glu, new_buffers(kernel, problem, glu), max_active_clusters=1)
    # Per CTA and stage: the CTA's A rows and its share of the B rows, one K tile each.
    ctas_per_mma = kernel.mma_tiler[0] // kernel.cta_tile_shape_mnk[0]
    stage_bytes = (kernel.cta_tile_shape_mnk[0] + kernel.mma_tiler[1] // ctas_per_mma) * kernel.mma_tiler[2] * problem["a"].element_size()
    used = kernel.shared_storage.size_in_bytes()
    capacity = get_smem_capacity_in_bytes()
    assert used <= capacity < used + stage_bytes, (kernel.num_ab_stage, used, capacity, stage_bytes)


NO_ROWS_CASES = [(device_layout, experts) for device_layout in (False, True) for experts in (EXPERTS, 64)]


@pytest.mark.parametrize("device_layout, experts", levels(NO_ROWS_CASES, {(True, EXPERTS)}, lambda device_layout, experts: f"{device_layout}-{experts}"))
def test_signal_consumer_with_no_rows_exits(device_layout, experts):
    problem = make_problem([0] * experts, FFN, HIDDEN)
    kernel = make_kernel(False, experts=experts, use_dynamic_sched=True, streaming_signal_capacity=1, device_layout=device_layout)
    run(kernel, problem, False, prepare_workspace=signal_ready(kernel))
    torch.cuda.synchronize()


PRODUCER_ROUTINGS = {"four_experts": [700, 300, 256, 513], "many_experts_64": ROUTINGS["many_experts_64"], "big_expert": ROUTINGS["big_expert"]}


def release_order(order, capacity):
    """The order in which the producer releases the M tiles."""
    if order == "in_order":
        return list(range(capacity))
    if order == "reverse":
        return list(reversed(range(capacity)))
    return torch.randperm(capacity, generator=torch.Generator().manual_seed(capacity)).tolist()


PRODUCER_CASES = [(glu, routing, order) for glu in (False, True) for routing in sorted(PRODUCER_ROUTINGS) for order in ("in_order", "reverse", "random")]


@pytest.mark.parametrize(
    "glu, routing, order",
    levels(PRODUCER_CASES, {(False, "many_experts_64", "reverse")}, lambda glu, routing, order: f"{'glu' if glu else 'plain'}-{routing}-{order}"),
)
def test_signal_consumer_waits_for_producer(glu, routing, order):
    """The GEMM starts while every signal[] entry reads not-ready and A holds NaN; a later kernel on another stream writes A one
    M tile at a time, in ``order``, and then marks it ready.  Reading any tile early would carry NaN into D."""
    n = 2 * FFN if glu else FFN
    tokens_per_expert = PRODUCER_ROUTINGS[routing]
    experts = len(tokens_per_expert)
    problem = make_problem(tokens_per_expert, n, HIDDEN, seed=7)
    rows = problem["rows"]
    capacity = rows // ROWS_ALIGNMENT
    final_a = problem["a"].clone()
    problem["a"].fill_(float("nan"))
    kernel = make_kernel(glu, experts=experts, use_dynamic_sched=True, streaming_signal_capacity=capacity)
    stock_c, stock_d, _, _ = run(make_kernel(glu, experts=experts, use_dynamic_sched=True), dict(problem, a=final_a), glu)
    torch.cuda.synchronize()

    from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import reset_streaming_signal_workspace, streaming_signal_workspace_offsets

    gemm_stream, producer_stream = torch.cuda.Stream(), torch.cuda.Stream()
    holder = {}

    def prepare(workspace):
        reset_streaming_signal_workspace(workspace, kernel)
        signal_word = streaming_signal_workspace_offsets(kernel)["signal"] // 4
        holder["signal"] = workspace.view(torch.int32)[signal_word : signal_word + capacity]

    # A few clusters only, so the producer kernels find free SMs while the GEMM waits.
    c, d, workspace, launch = run(kernel, problem, glu, max_active_clusters=4, stream=gemm_stream, defer_launch=True)
    # One launch with every M tile ready loads the GEMM's module: under lazy loading a first launch waits for running work.
    with torch.cuda.stream(gemm_stream):
        reset_streaming_signal_workspace(workspace, kernel, all_complete=True)
    launch()
    torch.cuda.synchronize()
    c.fill_(float("nan"))
    d.fill_(float("nan"))
    gemm_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(gemm_stream):
        prepare(workspace)
    producer_stream.wait_stream(gemm_stream)
    # Producer launches go before the GEMM's, so no host launch has to wait for the spinning GEMM.  The sleep makes
    # the GEMM start waiting before the first row lands.
    with torch.cuda.stream(producer_stream):
        torch.cuda._sleep(50_000_000)
        for tile in release_order(order, capacity):
            rows_of_tile = slice(tile * ROWS_ALIGNMENT, (tile + 1) * ROWS_ALIGNMENT)
            problem["a"][rows_of_tile].copy_(final_a[rows_of_tile])
            holder["signal"][tile].fill_(tile)
    launch()
    torch.cuda.synchronize()
    valid = valid_rows(problem)
    assert torch.equal(c[:valid], stock_c[:valid])
    assert torch.equal(d[:valid], stock_d[:valid])


def _dependent_behind_streaming_gemm(producer_is_pdl_primary):
    """The streaming GEMM releasing its dependents (at entry or after its last claim, by ``producer_is_pdl_primary``),
    its producer on another stream, and a dependent grid behind it that fills every SM and waits.  Released at entry,
    the dependent can take the SMs the producer needs while the GEMM waits on it: a deadlock.  Run in a child only."""
    from pdl_dependent_copy import DependentCopy
    from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import reset_streaming_signal_workspace, streaming_signal_workspace_offsets

    tokens_per_expert = PRODUCER_ROUTINGS["four_experts"]
    problem = make_problem(tokens_per_expert, FFN, HIDDEN, seed=7)
    capacity = problem["rows"] // ROWS_ALIGNMENT
    final_a = problem["a"].clone()
    experts = len(tokens_per_expert)
    stock_c, stock_d, _, _ = run(make_kernel(False, experts=experts, use_dynamic_sched=True), problem, False)
    kernel = make_kernel(
        False,
        experts=experts,
        use_dynamic_sched=True,
        streaming_signal_capacity=capacity,
        use_pdl=True,
        launch_pdl_dependents_at_entry=True,
        producer_is_pdl_primary=producer_is_pdl_primary,
    )
    gemm_stream, producer_stream = torch.cuda.Stream(), torch.cuda.Stream()
    c, d, workspace, launch = run(kernel, problem, False, max_active_clusters=4, stream=gemm_stream, defer_launch=True)
    signal_word = streaming_signal_workspace_offsets(kernel)["signal"] // 4
    signal = workspace.view(torch.int32)[signal_word : signal_word + capacity]
    dependent = DependentCopy(torch.device("cuda"))
    # Far more 256-thread blocks than the device holds: the resident ones sit in their wait and take every free SM.
    dependent_src = torch.zeros(torch.cuda.get_device_properties(0).multi_processor_count * 64 * 256, dtype=torch.uint8, device="cuda")
    dependent_dst = torch.empty_like(dependent_src)
    # Load every module first (lazy loading makes a first launch wait for running work): the GEMM, the dependent, the producer's.
    with torch.cuda.stream(gemm_stream):
        reset_streaming_signal_workspace(workspace, kernel, all_complete=True)
        launch()
        dependent(dependent_src, dependent_dst)
    with torch.cuda.stream(producer_stream):
        problem["a"][:ROWS_ALIGNMENT].copy_(final_a[:ROWS_ALIGNMENT])
        signal[0].fill_(0)
    torch.cuda.synchronize()
    c.fill_(float("nan"))
    d.fill_(float("nan"))
    problem["a"].fill_(float("nan"))
    gemm_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(gemm_stream):
        reset_streaming_signal_workspace(workspace, kernel)
    producer_stream.wait_stream(gemm_stream)
    # The sleep holds the producer back until the dependent could have filled the device.
    with torch.cuda.stream(producer_stream):
        torch.cuda._sleep(50_000_000)
        for tile in range(capacity):
            rows_of_tile = slice(tile * ROWS_ALIGNMENT, (tile + 1) * ROWS_ALIGNMENT)
            problem["a"][rows_of_tile].copy_(final_a[rows_of_tile])
            signal[tile].fill_(tile)
    with torch.cuda.stream(gemm_stream):
        launch()
        dependent(dependent_src, dependent_dst)
    print(CHAIN_ENQUEUED, flush=True)
    torch.cuda.synchronize()
    valid = valid_rows(problem)
    assert torch.equal(c[:valid], stock_c[:valid])
    assert torch.equal(d[:valid], stock_d[:valid])


@pytest.mark.L0
def test_dependent_launch_leaves_the_producer_its_sms(request):
    """``launch_pdl_dependents_at_entry`` behind the signal scheduler (``producer_is_pdl_primary`` False), with the
    producer on another stream and a dependent grid that fills every SM and waits: the GEMM releases only after its last
    claim, so the producer keeps its SMs and the chain ends, with the stock kernel's bytes."""
    if os.environ.get(TOPOLOGY_CHILD_ENV) == "1":
        _dependent_behind_streaming_gemm(producer_is_pdl_primary=False)
        return
    killed, seconds, out = topology_in_child(request)
    stage = "the chain (deadlock)" if CHAIN_ENQUEUED in out else "setup"
    assert not killed, f"child killed in {stage}, {seconds:.0f} s after the chain was enqueued\n{out[-4000:]}"
    assert "1 passed" in out, out[-8000:]


@pytest.mark.L1
@pytest.mark.skipif(os.environ.get(DEADLOCK_REPRO_ENV) != "1", reason=f"deliberate deadlock: set {DEADLOCK_REPRO_ENV}=1 to run it")
def test_entry_release_with_a_cross_stream_producer_deadlocks(request):
    """The misuse ``producer_is_pdl_primary`` guards against: the entry release with the producer on another stream.
    The dependent grid takes the producer's SMs and the chain never ends; the child is killed at the deadline, and the
    device stays usable for this process."""
    if os.environ.get(TOPOLOGY_CHILD_ENV) == "1":
        _dependent_behind_streaming_gemm(producer_is_pdl_primary=True)
        return
    killed, seconds, out = topology_in_child(request)
    assert CHAIN_ENQUEUED in out, f"the child never enqueued the chain (setup failed or timed out)\n{out[-4000:]}"
    if not killed:
        assert "1 passed" in out, f"the child failed instead of deadlocking:\n{out[-8000:]}"
        pytest.skip(f"inconclusive: the chain completed {seconds:.0f} s after enqueue; the dependent did not take the producer's SMs")


@pytest.mark.L0
@pytest.mark.parametrize("producer_is_pdl_primary", [True, False], ids=["entry_release", "release_after_last_claim"])
def test_tail_gemm_on_the_base_counter(producer_is_pdl_primary):
    """A base GEMM behind its producer as that producer's PDL dependent (one stream), and a tail GEMM on the base's claim
    counter launched as the base's PDL dependent, each into its own NaN-poisoned C and D.  ``producer_is_pdl_primary``
    places the base's release at entry, so the tail may claim while the base still does (whether it gets a tile is up to
    the launch overlap, so only logged); without it the base releases after its last claim and the tail gets none.
    Either way every output element is written by exactly one of the two, each tile index is claimed once, and the
    merged bytes equal the stock kernel's."""
    import cuda.bindings.driver as cuda
    from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import reset_streaming_signal_workspace, streaming_signal_workspace_offsets

    tokens_per_expert = MANY_EXPERTS_64
    experts = len(tokens_per_expert)
    problem = make_problem(tokens_per_expert, FFN, HIDDEN, seed=5)
    capacity = problem["rows"] // ROWS_ALIGNMENT
    stock_c, stock_d, _, _ = run(make_kernel(False, experts=experts, use_dynamic_sched=True), problem, False)
    signal_options = dict(experts=experts, use_dynamic_sched=True, streaming_signal_capacity=capacity, use_pdl=True)
    base = make_kernel(False, launch_pdl_dependents_at_entry=True, producer_is_pdl_primary=producer_is_pdl_primary, **signal_options)
    assert (base.pdl_release_at_entry, base.pdl_release_after_last_claim) == (producer_is_pdl_primary, not producer_is_pdl_primary)
    tail = make_kernel(False, **signal_options)
    base_c, base_d, workspace = new_buffers(base, problem, False)
    tail_c, tail_d, _ = new_buffers(tail, problem, False)
    # One cluster for the base, several for the tail: with the entry release the tail can outpace the base.
    base_clusters, tail_clusters = 1, 4
    base_launch = compile_once(base, problem, False, (base_c, base_d, workspace), max_active_clusters=base_clusters)
    tail_launch = compile_once(tail, problem, False, (tail_c, tail_d, workspace), max_active_clusters=tail_clusters)
    base_args = launch_args(kernel_args(problem, False, base_c, base_d, workspace))
    tail_args = launch_args(kernel_args(problem, False, tail_c, tail_d, workspace))
    signal_word = streaming_signal_workspace_offsets(base)["signal"] // 4
    signal = workspace.view(torch.int32)[signal_word : signal_word + capacity]
    ready = torch.arange(capacity, dtype=torch.int32, device="cuda")
    stream = torch.cuda.current_stream()
    cu_stream = cuda.CUstream(stream.cuda_stream)
    for _ in range(2):  # the first pass loads every module (lazy loading makes a first launch wait for running work)
        for x in (base_c, base_d, tail_c, tail_d):
            x.fill_(float("nan"))
        reset_streaming_signal_workspace(workspace, base)
        # The producer: one kernel (not a copy, which would be no programmatic primary) that marks every M tile ready.
        torch.add(ready, 0, out=signal)
        base_launch(*base_args, cu_stream)
        tail_launch(*tail_args, cu_stream)
        torch.cuda.synchronize()
    valid = valid_rows(problem)
    for base_out, tail_out, name in ((base_c, tail_c, "C"), (base_d, tail_d, "D")):
        written_twice_or_never = torch.isnan(base_out[:valid]) == torch.isnan(tail_out[:valid])
        assert not written_twice_or_never.any(), f"{name}: {int(written_twice_or_never.sum())} elements written by both or by neither"
    tail_rows = int((~torch.isnan(tail_d[:valid])).any(dim=1).sum())
    print(f"tail rows: {tail_rows} of {valid}")
    if not producer_is_pdl_primary:
        # Every base CTA releases only on END, so the counter is past the last tile before the tail can start.
        assert tail_rows == 0, "the tail took tiles the base released only after its last claim"
    # Each cluster claims until its first index past the last tile: the counter ends at the tiles plus one per cluster.
    claims = (valid // ROWS_ALIGNMENT) * -(-FFN // 256)
    counter = int(workspace.view(torch.int32)[streaming_signal_workspace_offsets(base)["counter"] // 4])
    assert claims + 2 <= counter <= claims + base_clusters + tail_clusters, (counter, claims)
    c = torch.where(torch.isnan(base_c), tail_c, base_c)
    d = torch.where(torch.isnan(base_d), tail_d, base_d)
    assert torch.equal(c[:valid], stock_c[:valid])
    assert torch.equal(d[:valid], stock_d[:valid])


@pytest.mark.parametrize("glu", levels([(False,), (True,)], {(True,)}, lambda glu: "glu" if glu else "plain"))
def test_device_layout_waits_for_producer(glu):
    """The GEMM starts while the layout reads -1, every signal[] entry reads not-ready and A holds NaN; a later kernel on
    another stream writes the layout, then A one M tile at a time with its signal[] entry.  The GLU also lets its dependent launch at entry."""
    n = 2 * FFN if glu else FFN
    # Many experts: the layout has 65 entries to wait for, and the stock kernel is the one the other tests built.
    experts = len(MANY_EXPERTS_64)
    problem = make_problem(MANY_EXPERTS_64, n, HIDDEN, seed=11)
    capacity = problem["rows"] // ROWS_ALIGNMENT
    final_a, final_layout = problem["a"].clone(), problem["layout"].clone()
    options = dict(use_dynamic_sched=True, streaming_signal_capacity=capacity, device_layout=True)
    if glu:
        options["launch_pdl_dependents_at_entry"] = True
    kernel = make_kernel(glu, experts=experts, **options)
    stock_c, stock_d, _, _ = run(make_kernel(glu, experts=experts, use_dynamic_sched=True), problem, glu)
    torch.cuda.synchronize()

    from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import reset_streaming_signal_workspace, streaming_signal_workspace_offsets

    gemm_stream, producer_stream = torch.cuda.Stream(), torch.cuda.Stream()
    c, d, workspace, launch = run(kernel, problem, glu, max_active_clusters=4, stream=gemm_stream, defer_launch=True)
    # One launch with the layout written and every M tile ready loads the module (lazy loading waits for running work).
    with torch.cuda.stream(gemm_stream):
        reset_streaming_signal_workspace(workspace, kernel, all_complete=True)
    launch()
    torch.cuda.synchronize()
    signal_word = streaming_signal_workspace_offsets(kernel)["signal"] // 4
    signal = workspace.view(torch.int32)[signal_word : signal_word + capacity]
    c.fill_(float("nan"))
    d.fill_(float("nan"))
    problem["a"].fill_(float("nan"))
    problem["layout"].fill_(-1)
    gemm_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(gemm_stream):
        reset_streaming_signal_workspace(workspace, kernel)
    producer_stream.wait_stream(gemm_stream)
    # Producer launches go before the GEMM's; the sleep makes the GEMM wait on the layout first.
    with torch.cuda.stream(producer_stream):
        torch.cuda._sleep(50_000_000)
        problem["layout"].copy_(final_layout)
        for tile in range(capacity):
            rows_of_tile = slice(tile * ROWS_ALIGNMENT, (tile + 1) * ROWS_ALIGNMENT)
            problem["a"][rows_of_tile].copy_(final_a[rows_of_tile])
            signal[tile].fill_(tile)
    launch()
    torch.cuda.synchronize()
    valid = valid_rows(problem)
    assert torch.equal(c[:valid], stock_c[:valid])
    assert torch.equal(d[:valid], stock_d[:valid])


# (D columns N, N chunk C): whole chunks; N < C (one chunk); N == C; a partial last chunk (columns 512..767).
OUTPUT_CHUNKS = {"n1024_c256": (2 * HIDDEN, 256), "n768_c1024": (768, 1024), "n768_c768": (768, 768), "n768_c512": (768, 512)}
# (N and chunk, routing): every chunk shape on the uneven routing; many experts and a big expert on two of them.
OUTPUT_CASES = [(n_and_chunk, "uneven") for n_and_chunk in sorted(OUTPUT_CHUNKS)] + [
    (n_and_chunk, routing) for n_and_chunk in ("n1024_c256", "n768_c512") for routing in ("many_experts_64", "big_expert")
]


NOTIFY_CASES = [(beside, one_cta, chunk, routing) for beside in (1, 1000) for one_cta in (False, True) for chunk, routing in OUTPUT_CASES]
# A partial last chunk at cluster (2, 1), whole chunks at (1, 1), and N < C (one chunk).
NOTIFY_L0 = {(1, False, "n768_c512", "many_experts_64"), (1, True, "n1024_c256", "uneven"), (1000, False, "n768_c1024", "uneven")}


@pytest.mark.parametrize(
    "clusters_beside_consumer, one_cta, n_and_chunk, routing",
    levels(NOTIFY_CASES, NOTIFY_L0, lambda beside, one_cta, chunk, routing: f"{beside}-{'cluster11' if one_cta else 'cluster21'}-{chunk}-{routing}"),
)
def test_output_notify_publishes_every_chunk(clusters_beside_consumer, one_cta, n_and_chunk, routing):
    from cudnn.gemm.cutedsl.grouped.moe_streaming_output_chunk_tile_scheduler import (
        StreamingOutputNotifyConfig,
        StreamingOutputNotifyMode,
        streaming_output_notify_capacity,
        streaming_output_notify_offsets,
    )

    n, chunk = OUTPUT_CHUNKS[n_and_chunk]
    experts = experts_of(routing)
    problem = make_problem(ROUTINGS[routing], n, FFN, seed=3)
    capacity = streaming_output_notify_capacity(chunk, n)
    assert capacity == len(range(0, n, chunk))
    notify = StreamingOutputNotifyConfig(StreamingOutputNotifyMode.N_CHUNK, chunk, capacity, clusters_beside_consumer=clusters_beside_consumer)
    stock_c, stock_d, _, _ = run(make_kernel(False, one_cta, experts=experts, use_dynamic_sched=True), problem, False)
    kernel = make_kernel(False, one_cta, experts=experts, use_dynamic_sched=True, streaming_output_notify=notify, launch_pdl_dependents_at_entry=True)
    c, d, workspace, _ = run(kernel, problem, False)
    torch.cuda.synchronize()
    valid = valid_rows(problem)
    assert torch.equal(c[:valid], stock_c[:valid])
    assert torch.equal(d[:valid], stock_d[:valid])
    offset = streaming_output_notify_offsets(kernel)["signal"]
    signal = workspace[offset : offset + 4 * capacity].view(torch.int32)
    assert signal.tolist() == list(range(capacity))


@pytest.mark.L0
@pytest.mark.parametrize("variant", ["signal", "output_notify"])
def test_signal_schedulers_take_int64_offsets(variant):
    """int64 padded offsets give the bits of int32 ones on the input signal and output notify schedulers."""
    from cudnn.gemm.cutedsl.grouped.moe_streaming_output_chunk_tile_scheduler import (
        StreamingOutputNotifyConfig,
        StreamingOutputNotifyMode,
        streaming_output_notify_capacity,
    )

    routing = "many_experts_64"
    problem = make_problem(ROUTINGS[routing], FFN, HIDDEN, seed=7)
    if variant == "signal":
        options = dict(use_dynamic_sched=True, streaming_signal_capacity=problem["rows"] // ROWS_ALIGNMENT)
    else:
        notify = StreamingOutputNotifyConfig(StreamingOutputNotifyMode.N_CHUNK, 256, streaming_output_notify_capacity(256, FFN), clusters_beside_consumer=1)
        options = dict(use_dynamic_sched=True, streaming_output_notify=notify, launch_pdl_dependents_at_entry=True)
    outputs = []
    for offsets in (problem["offsets"], problem["offsets"].long()):
        kernel = make_kernel(False, experts=experts_of(routing), **options)
        prepare = signal_ready(kernel) if variant == "signal" else None
        c, d, _, _ = run(kernel, dict(problem, offsets=offsets), False, prepare_workspace=prepare)
        outputs.append((c, d))
    torch.cuda.synchronize()
    rows = valid_rows(problem)
    (c32, d32), (c64, d64) = outputs
    assert_bitwise({"c": c64[:rows], "d": d64[:rows]}, {"c": c32[:rows], "d": d32[:rows]}, "int64 offsets")


@pytest.mark.L0
def test_signal_slot_release_warm_stress():
    """The claim slot each cluster broadcasts is released only after every lane read it (consume-then-arrive slot release):
    back-to-back and shared-memory-poisoned launches of a shape with many claims per cluster, every byte against stock.
    Any differing byte fails.  The warm-stress calibration control (the unsafe twin ring of ``stress_validation``) is not
    launched in this suite, so by ``assert_warm_stress``'s rule a clean run reports a skip (a coverage gap), not a pass."""
    from warm_stress import StressCase, Validation, assert_warm_stress

    routing = ROUTINGS["big_expert"]
    problem = make_problem(routing, FFN, HIDDEN, seed=13)
    clusters = 4
    stock_c, stock_d, _, _ = run(make_kernel(False, experts=len(routing), use_dynamic_sched=True), problem, False)
    kernel = make_kernel(False, experts=len(routing), use_dynamic_sched=True, streaming_signal_capacity=problem["rows"] // ROWS_ALIGNMENT)
    c, d, workspace, launch = run(kernel, problem, False, prepare_workspace=signal_ready(kernel), max_active_clusters=clusters, defer_launch=True)
    reset_workspace = signal_ready(kernel)
    claims = (problem["rows"] // ROWS_ALIGNMENT) * (FFN // 256)
    assert_warm_stress(
        StressCase(
            "streaming signal scheduler, big expert, 4 clusters",
            launch=launch,
            outputs={"c": c, "d": d},
            thread_blocks=2 * clusters,
            refills_per_launch=claims // clusters,
            reference={"c": stock_c, "d": stock_d},
            reset=lambda: reset_workspace(workspace),
        ),
        validation=Validation(False, "the calibration control (the unsafe twin ring) is not run in this suite"),
        warm=500,
        poisoned=500,
        budget_s=30.0,
    )


@pytest.mark.L0
def test_caller_initialized_scheduler_contract():
    """Only an explicitly caller-initialized dense dynamic launch may omit its reset helper."""
    import cutlass
    from cudnn.gemm.cutedsl.grouped.moe_streaming_output_chunk_tile_scheduler import StreamingOutputNotifyConfig, StreamingOutputNotifyMode
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode

    plain_class, _ = kernel_classes()
    common = dict(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vectorized_f32=True,
        generate_c=True,
        enable_bias=False,
        expert_cnt=EXPERTS,
    )
    for invalid in ({}, {"use_dynamic_sched": True, "weight_mode": MoEWeightMode.DISCRETE}, {"use_dynamic_sched": True, "streaming_signal_capacity": 4}):
        with pytest.raises(ValueError, match="caller_initialized_scheduler requires"):
            plain_class(**common, caller_initialized_scheduler=True, **invalid)
    notify = StreamingOutputNotifyConfig(StreamingOutputNotifyMode.N_CHUNK, 256, 4, clusters_beside_consumer=1)
    with pytest.raises(ValueError, match="caller_reset=True"):
        plain_class(**common, use_dynamic_sched=True, caller_initialized_scheduler=True, streaming_output_notify=notify)
    # Preserve the original guard: the default dense helper cannot be the asynchronous predecessor.
    with pytest.raises(ValueError, match="helper_kernel"):
        plain_class(**common, use_dynamic_sched=True, use_pdl=True)
    notify.caller_reset = True
    for output in (None, notify):
        stock = plain_class(**common, use_dynamic_sched=True, streaming_output_notify=output)
        for use_pdl in (False, True):
            caller = plain_class(**common, use_dynamic_sched=True, streaming_output_notify=output, use_pdl=use_pdl, caller_initialized_scheduler=True)
            assert caller.get_workspace_bytes() == stock.get_workspace_bytes()


@pytest.mark.L0
@pytest.mark.parametrize("glu", [False, True], ids=["plain", "glu"])
def test_elected_exit_join_contract(glu):
    """Only independent static dense kernels can release all but their first cluster at exit."""
    import cutlass
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode

    stock = make_kernel(glu, use_pdl=True)
    assert not stock.pdl_elected_exit_join
    with pytest.raises(ValueError, match="pdl_elected_exit_join requires"):
        type(stock)(
            acc_dtype=cutlass.Float32,
            use_2cta_instrs=True,
            mma_tiler_mn=(256, 256),
            cluster_shape_mn=(2, 1),
            vectorized_f32=True,
            generate_c=True,
            enable_bias=False,
            expert_cnt=EXPERTS,
            weight_mode=MoEWeightMode.DISCRETE,
            use_pdl=True,
            pdl_elected_exit_join=True,
        )
    for invalid in (
        {"use_pdl": False},
        {"use_pdl": True, "use_dynamic_sched": True},
        {"use_pdl": True, "use_dynamic_sched": True, "streaming_signal_capacity": 4},
    ):
        with pytest.raises(ValueError, match="pdl_elected_exit_join requires"):
            make_kernel(glu, pdl_elected_exit_join=True, **invalid)
    for entry_release in (False, True):
        selected = make_kernel(glu, use_pdl=True, pdl_elected_exit_join=True, launch_pdl_dependents_at_entry=entry_release)
        assert selected.pdl_elected_exit_join
        assert selected.pdl_release_at_entry == entry_release
        assert selected.get_workspace_bytes() == stock.get_workspace_bytes()


@pytest.mark.L0
def test_streaming_options_reject_invalid():
    from cudnn.gemm.cutedsl.grouped.moe_streaming_output_chunk_tile_scheduler import StreamingOutputNotifyConfig, StreamingOutputNotifyMode

    with pytest.raises(ValueError, match="use_dynamic_sched"):
        make_kernel(False, streaming_signal_capacity=4)
    with pytest.raises(ValueError, match="device_layout"):
        make_kernel(False, use_dynamic_sched=True, device_layout=True)
    # The GLU's entry trigger needs neither a producer nor use_pdl (rejected here, behind the helper kernel).
    make_kernel(True, use_dynamic_sched=True, launch_pdl_dependents_at_entry=True)
    for glu in (False, True):
        with pytest.raises(ValueError, match="producer_is_pdl_primary"):
            make_kernel(glu, use_dynamic_sched=True, launch_pdl_dependents_at_entry=True, producer_is_pdl_primary=True)
        with pytest.raises(ValueError, match="producer_is_pdl_primary"):
            make_kernel(glu, use_dynamic_sched=True, streaming_signal_capacity=4, producer_is_pdl_primary=True)
    from cudnn.gemm.cutedsl.grouped.moe_streaming_input_block_tile_scheduler import pdl_release_placement

    # (signal scheduler, launch at entry, producer is the PDL primary) -> (release at entry, release after the last claim)
    assert pdl_release_placement(False, False, False) == (False, False)
    assert pdl_release_placement(False, True, False) == (True, False)
    assert pdl_release_placement(True, False, False) == (False, False)
    assert pdl_release_placement(True, True, False) == (False, True)
    assert pdl_release_placement(True, True, True) == (True, False)
    notify = StreamingOutputNotifyConfig(StreamingOutputNotifyMode.N_CHUNK, 256, 4, clusters_beside_consumer=1)
    with pytest.raises(ValueError, match="use_dynamic_sched"):
        make_kernel(False, streaming_output_notify=notify)
    with pytest.raises(AssertionError):
        make_kernel(False, use_dynamic_sched=True, streaming_signal_capacity=4, streaming_output_notify=notify)
    import cutlass

    plain_class, _ = kernel_classes()
    with pytest.raises(ValueError, match="cluster"):
        plain_class(
            cutlass.Float32,
            True,
            (256, 256),
            (2, 2),
            True,
            True,
            False,
            EXPERTS,
            use_dynamic_sched=True,
            streaming_signal_capacity=4,
        )
