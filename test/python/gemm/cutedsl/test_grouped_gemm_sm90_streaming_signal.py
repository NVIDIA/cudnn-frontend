# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Streaming input signal of the SM90 BF16 grouped GEMM kernels: plain and GLU forward (cooperative and pingpong) and
dGLU backward (cooperative), cluster (2, 1), through ``cudnn.ops.grouped_gemm_forward``,
``cudnn.ops.grouped_gemm_glu_forward`` and ``cudnn.ops.grouped_gemm_dglu_backward``.

Each signal path must give the same bytes as the stock dynamic scheduler: the tile math is the same, only the order
in which tiles run and the readiness waits differ.  The dGLU with ``use_pdl`` accumulates dprob atomically (deterministic
dprob is rejected there), so its dprob is compared within ``ATOMIC_DPROB_TOLERANCE``.

L0 keeps one case per behaviour and kernel; the remaining routings, variants and release orders are L1, and so is the
slot-release warm stress (500 warm and 500 poisoned launches per schedule).
"""

import pytest
import torch

from gemm.cutedsl import _streaming_signal_sm90 as sig
from gemm.cutedsl._streaming_signal_sm90 import require_sm90  # noqa: F401  (autouse fixture)
from gemm.cutedsl._streaming_signal_sm90 import Gemm, assert_same_bytes, capacity_of, levels, make_kernel, make_problem, signal_options


def case_id(kind, schedule, *rest):
    return "-".join([sig.KIND_IDS[kind], schedule, *rest])


MATCH_CASES = [
    (kind, schedule, variant, routing)
    for kind, schedule in sig.KIND_SCHEDULES
    for variant in ("signal", "signal_layout_pdl")
    for routing in sorted(sig.ROUTINGS)
]
MATCH_L0 = {
    ("plain", "cooperative", "signal", "many_experts_64"),
    ("plain", "pingpong", "signal_layout_pdl", "big_expert"),
    ("glu", "cooperative", "signal_layout_pdl", "many_experts_64"),
    ("glu", "pingpong", "signal", "many_experts_64"),
    ("dglu", "cooperative", "signal", "many_experts_64"),
    ("dglu", "cooperative", "signal_layout_pdl", "big_expert"),
}


@pytest.mark.parametrize("kind, schedule, variant, routing", levels(MATCH_CASES, MATCH_L0, case_id))
def test_signal_consumer_matches_dynamic(kind, schedule, variant, routing):
    """Every M tile ready: the signal consumer's outputs are the stock dynamic scheduler's, byte for byte."""
    tokens = sig.ROUTINGS[routing]
    problem = make_problem(kind, tokens, seed=len(routing))
    want = Gemm(kind, len(tokens), schedule)(problem)
    gemm = Gemm(kind, len(tokens), schedule, **signal_options(kind, capacity_of(problem), variant))
    got = gemm(problem)
    torch.cuda.synchronize()
    assert_same_bytes(got, want, f"{kind} {schedule} {variant} {routing} vs stock", gemm)


PRODUCER_ROUTINGS = ("many_experts_64", "big_expert")
PRODUCER_CASES = [
    (kind, schedule, routing, order) for kind, schedule in sig.KIND_SCHEDULES for routing in PRODUCER_ROUTINGS for order in ("in_order", "reverse", "random")
]
PRODUCER_L0 = {
    ("plain", "pingpong", "many_experts_64", "reverse"),
    ("glu", "cooperative", "big_expert", "random"),
    ("dglu", "cooperative", "many_experts_64", "reverse"),
}


@pytest.mark.parametrize("kind, schedule, routing, order", levels(PRODUCER_CASES, PRODUCER_L0, case_id))
def test_signal_consumer_waits_for_producer(kind, schedule, routing, order):
    """The GEMM starts while every signal[] entry reads not-ready and A holds NaN; a producer on another stream writes A
    one M tile at a time, in ``order``, and then marks it ready.  Reading any tile early would carry NaN into the outputs."""
    tokens = sig.ROUTINGS[routing]
    problem = make_problem(kind, tokens, seed=7)
    want = Gemm(kind, len(tokens), schedule)(problem)
    # A few clusters only, so the producer kernels find free SMs while the GEMM waits.
    gemm = Gemm(kind, len(tokens), schedule, clusters=4, streaming_signal_capacity=capacity_of(problem))
    got = sig.run_with_producer(gemm, problem, problem["a"].clone(), [order])[order]
    assert_same_bytes(got, want, f"{kind} {schedule} {routing} {order} release vs stock", gemm)


@pytest.mark.parametrize(
    "kind, schedule",
    levels([("plain", "cooperative"), ("glu", "pingpong"), ("plain", "pingpong"), ("glu", "cooperative")], {("glu", "pingpong")}, case_id),
)
def test_device_layout_waits_for_producer(kind, schedule):
    """The GEMM starts while the layout reads -1, every signal[] entry reads not-ready and A holds NaN; the producer writes
    the layout (65 entries), then A one M tile at a time with its signal[] entry."""
    tokens = sig.ROUTINGS["many_experts_64"]
    problem = make_problem(kind, tokens, seed=11)
    want = Gemm(kind, len(tokens), schedule)(problem)
    gemm = Gemm(kind, len(tokens), schedule, clusters=4, **signal_options(kind, capacity_of(problem), "signal_layout_pdl"))
    got = sig.run_with_producer(gemm, problem, problem["a"].clone(), ["in_order"], final_layout=problem["layout"].clone())["in_order"]
    assert_same_bytes(got, want, f"{kind} {schedule} device layout vs stock", gemm)


NO_ROWS_CASES = [(kind, device_layout) for kind in ("plain", "glu", "dglu") for device_layout in (False, True) if not (kind == "dglu" and device_layout)]


@pytest.mark.parametrize(
    "kind, device_layout",
    levels(NO_ROWS_CASES, {("plain", True), ("dglu", False)}, lambda kind, device_layout: f"{sig.KIND_IDS[kind]}-device_layout_{device_layout}"),
)
def test_signal_consumer_with_no_rows_exits(kind, device_layout):
    """No expert has a row: every cluster ends on its first claim, with or without the producer-written layout."""
    experts = 4
    problem = make_problem(kind, [0] * experts)
    options = dict(streaming_signal_capacity=1, **({"device_layout": True} if device_layout else {}))
    Gemm(kind, experts, **options)(problem)
    torch.cuda.synchronize()


@pytest.mark.L1
@pytest.mark.parametrize("schedule", ["cooperative", "pingpong"])
def test_signal_slot_release_warm_stress(schedule):
    """The claim slot each cluster broadcasts is released only after every value read from it is consumed:
    back-to-back and shared-memory-poisoned launches of a shape with many claims per cluster, every byte against stock.
    ``grouped_gemm_forward`` writes the listed C and D itself (``c_tensor`` / ``d_tensor``).
    The warm-stress helper's calibration control (a deliberately unsafe kernel) is not launched: any differing byte fails,
    and a clean run is reported as a skip (a coverage gap) whose text carries the stress counts."""
    from warm_stress import StressCase, Validation, assert_warm_stress

    tokens = sig.ROUTINGS["big_expert"]
    problem = make_problem("plain", tokens, seed=13)
    clusters = 4
    want = Gemm("plain", len(tokens), schedule)(problem)
    gemm = Gemm("plain", len(tokens), schedule, clusters=clusters, streaming_signal_capacity=capacity_of(problem))
    workspace = gemm.new_workspace()
    assert sig.valid_rows(problem) == problem["rows"], "every row belongs to an expert, so the reference covers the buffers"
    outputs = {name: torch.empty(value.shape, device="cuda", dtype=value.dtype) for name, value in want.items()}
    tile_n = sig.SCHEDULES[schedule][0][1]
    claims = capacity_of(problem) * -(-sig.FFN // tile_n)

    def reset():
        gemm.reset(workspace, all_complete=True)

    reset()
    assert_warm_stress(
        StressCase(
            f"SM90 streaming signal scheduler, {schedule}, big expert, {clusters} clusters",
            launch=lambda: gemm.call(problem, workspace, c=outputs["c"], d=outputs["d"]),
            outputs=outputs,
            thread_blocks=2 * clusters,
            refills_per_launch=claims // clusters,
            reference={name: value.contiguous() for name, value in want.items()},
            reset=reset,
        ),
        validation=Validation(False, "the calibration control is not run in this suite"),
        warm=500,
        poisoned=500,
        budget_s=30.0,
    )


@pytest.mark.L0
def test_streaming_options_reject_invalid():
    import cutlass
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode

    for kind in ("plain", "glu"):
        with pytest.raises(ValueError, match="device_layout"):
            make_kernel(kind, 4, device_layout=True)
    for kind in sig.KINDS:
        # Without a producer the host launch puts helper_kernel (the claim counter reset) right before the GEMM, which
        # waits for its programmatic primary only at exit: use_pdl is rejected there and kept with streaming_signal_capacity.
        with pytest.raises(ValueError, match="helper_kernel"):
            make_kernel(kind, 4, use_pdl=True)
        make_kernel(kind, 4, streaming_signal_capacity=4, use_pdl=True)
    for kind in sig.KINDS:
        common = dict(acc_dtype=cutlass.Float32, use_2cta_instrs=False, vectorized_f32=False, expert_cnt=4, weight_mode=MoEWeightMode.DENSE)
        common.update(use_dynamic_sched=True, streaming_signal_capacity=4)
        extra = dict(act_func="dswiglu") if kind == "dglu" else dict(generate_c=True, enable_bias=False)
        if kind == "glu":
            extra["act_func"] = "swiglu"
        cls = sig.kernel_class(kind)
        # One signal[] entry is the cluster's two 128-row CTA tiles: other clusters and tile M are rejected.
        for tile, cluster in (((128, 128), (1, 1)), ((128, 128), (1, 2)), ((128, 128), (2, 2))):
            with pytest.raises(ValueError, match="cluster"):
                cls(mma_tiler_mn=tile, cluster_shape_mn=cluster, **common, **extra)
        if kind != "dglu":
            with pytest.raises(ValueError, match="CTA tile M 128"):
                cls(mma_tiler_mn=(64, 128), cluster_shape_mn=(2, 1), **common, **extra)
    # A valid one builds, and the signal workspace follows the claim counter.
    from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import streaming_signal_workspace_offsets

    kernel = make_kernel("plain", 4, "pingpong", streaming_signal_capacity=8)
    offsets = streaming_signal_workspace_offsets(kernel)
    assert offsets["counter"] == 0 and offsets["signal"] == 4 and offsets["state"] % 128 == 0
    assert make_kernel("plain", 4).get_workspace_bytes() == 4
    # The kernel-free byte map the cudnn.ops functions size the caller's workspace with is every kernel's.
    for kind in sig.KINDS:
        kernel = make_kernel(kind, 4, streaming_signal_capacity=8)
        assert streaming_signal_workspace_offsets(kernel) == streaming_signal_workspace_offsets(streaming_signal_capacity=8, num_experts=4)
        assert kernel.get_workspace_bytes() == streaming_signal_workspace_offsets(kernel)["total_bytes"]


@pytest.mark.L0
@pytest.mark.parametrize("kind", sig.KINDS, ids=lambda kind: sig.KIND_IDS[kind])
def test_ops_streaming_capacity_covers_allocated_rows(kind):
    """streaming_signal_capacity counts A's allocated rows, ceil(rows / 256) entries, not the routed ones: a smaller one
    raises ValueError naming the parameter before anything is built or launched, and the exact and an oversized
    capacity give the stock dynamic scheduler's bytes."""
    tokens = sig.ROUTINGS["uneven"]
    problem = make_problem(kind, tokens, rows=7 * sig.ROWS_ALIGNMENT)  # 5 M tiles routed, 7 allocated
    assert capacity_of(problem) == 7
    for capacity in (5, 6):
        with pytest.raises(ValueError, match=f"streaming_signal_capacity={capacity} does not cover a_tensor's 1792 allocated rows"):
            Gemm(kind, len(tokens), streaming_signal_capacity=capacity)(problem)
    want = Gemm(kind, len(tokens))(problem)
    for capacity in (7, 9):
        gemm = Gemm(kind, len(tokens), streaming_signal_capacity=capacity)
        assert_same_bytes(gemm(problem), want, f"{kind} capacity {capacity} vs stock", gemm)


@pytest.mark.L0
@pytest.mark.parametrize("kind", sig.KINDS, ids=lambda kind: sig.KIND_IDS[kind])
def test_signal_consumer_rejects_negative_view_warm(kind):
    # A negative view reads as its unresolved values; it is rejected on the memoized signal call too.
    problem = make_problem(kind, sig.ROUTINGS["uneven"])
    gemm = Gemm(kind, len(sig.ROUTINGS["uneven"]), streaming_signal_capacity=capacity_of(problem))
    gemm(problem)
    with pytest.raises(ValueError, match="negative view"):
        gemm(dict(problem, a=torch._neg_view(problem["a"])))


@pytest.mark.L0
def test_class_streaming_capacity_covers_sample_and_live_rows():
    """cudnn.GroupedGemmSm90 checks streaming_signal_capacity as cudnn.ops.grouped_gemm_forward does: against sample_a
    when it is built, and against each execute's A, since a built plan may run with more rows than its sample. Both
    refusals come before any launch: the compiled kernel is a stub that fails the test."""
    import cudnn

    tokens = sig.ROUTINGS["uneven"]
    small, grown = (make_problem("plain", tokens, rows=tiles * sig.ROWS_ALIGNMENT) for tiles in (7, 9))

    def outputs(problem):
        c = torch.empty(problem["rows"], sig.gemm_n("plain"), dtype=torch.bfloat16, device="cuda")
        return c, c.clone()

    def build(capacity):
        c, d = outputs(small)
        op = cudnn.GroupedGemmSm90(
            sample_a=small["a"],
            sample_c=c,
            sample_d=d,
            sample_padded_offsets=sig.aligned_offsets(small),
            sample_alpha=small["alpha"],
            sample_b=small["b"],
            sample_prob=small["prob"].view(-1),
            mma_tiler_mn=sig.SCHEDULES["cooperative"][0],
            cluster_shape_mn=(2, 1),
            generate_c=True,
            streaming_signal_capacity=capacity,
        )
        assert op.check_support()
        return op

    with pytest.raises(ValueError, match="streaming_signal_capacity=6 does not cover a_tensor's 1792 allocated rows"):
        build(6)
    op = build(7)

    def launch(*args, **kwargs):
        raise AssertionError("launched with a capacity that does not cover A")

    op._implementation._compiled_kernel = launch
    c, d = outputs(grown)
    workspace = Gemm("plain", len(tokens), streaming_signal_capacity=7).new_workspace()
    with pytest.raises(ValueError, match="streaming_signal_capacity=7 does not cover a_tensor's 2304 allocated rows"):
        op.execute(
            a_tensor=grown["a"],
            c_tensor=c,
            d_tensor=d,
            padded_offsets=sig.aligned_offsets(grown),
            alpha_tensor=grown["alpha"],
            b_tensor=grown["b"],
            prob_tensor=grown["prob"].view(-1),
            _workspace=workspace,
        )


@pytest.mark.L0
@pytest.mark.parametrize("kind", sig.KINDS, ids=lambda kind: sig.KIND_IDS[kind])
def test_ops_streaming_options_reject_invalid(kind):
    """Through the cudnn.ops functions: an option the SM90 kernels do not implement, a missing, stray or short caller
    workspace, and the kernels' own option checks raise ValueError naming the parameter."""
    problem = make_problem(kind, sig.ROUTINGS["uneven"])
    experts, capacity = len(sig.ROUTINGS["uneven"]), capacity_of(problem)

    def call(workspace="new", **options):
        gemm = Gemm(kind, experts, **options)
        return gemm.call(problem, gemm.new_workspace() if workspace == "new" else workspace)

    if kind != "plain":
        with pytest.raises(ValueError, match="compact_sfa_sf_warp"):
            call(streaming_signal_capacity=capacity, compact_sfa_sf_warp=True)
    with pytest.raises(ValueError, match="streaming_signal_capacity requires a caller-owned streaming_signal_workspace"):
        call(workspace=None, streaming_signal_capacity=capacity)
    with pytest.raises(ValueError, match="streaming_signal_workspace is passed without streaming_signal_capacity"):
        call(workspace=torch.zeros(1024, device="cuda", dtype=torch.uint8))
    with pytest.raises(ValueError, match="streaming_signal_workspace holds 128 bytes"):
        call(workspace=torch.zeros(128, device="cuda", dtype=torch.uint8), streaming_signal_capacity=capacity)
    # Without a producer the claim counter reset is the launch right before the GEMM: use_pdl is rejected there.
    with pytest.raises(ValueError, match="helper_kernel"):
        call(use_pdl=True)
    if kind == "dglu":
        with pytest.raises(ValueError, match="deterministic dprob"):
            call(streaming_signal_capacity=capacity, use_pdl=True, deterministic=True)
    else:
        with pytest.raises(ValueError, match="device_layout requires streaming_signal_capacity"):
            call(device_layout=True)
