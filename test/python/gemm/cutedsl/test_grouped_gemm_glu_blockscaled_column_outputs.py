# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The MXFP8 GLU kernel (SM100) without its column outputs.

d_col and sfd_col None: the row-quantized D and row SFD only, byte-equal to the kernel that also writes the column
pair; the column pair is not written, and C is staged once when that buys another A/B stage.  The outputs are E4M3 D
with its SFD (the EP layer's FC1 output), which the streaming signal suite (BF16 D) does not cover.
"""

import pytest
import torch

from gemm.cutedsl import _streaming_signal_blockscaled as bs
from gemm.cutedsl._streaming_signal import signal_ready
from gemm.cutedsl._streaming_signal_blockscaled import require_sm10x  # noqa: F401  (autouse fixture)

#: E4M3 NaN codes and E8M0 NaN scales: an output the kernel should write but does not stays poisoned.
NAN_CODE, NAN_SCALE = 0x7F, 0xFF
#: Position of the compile-time b_major_mode in the kernel's arguments.
B_MAJOR_ARG = 6


@pytest.fixture
def require_sm100():
    if bs.is_rubin():
        pytest.skip("the SM100 kernels")


def make_kernel(experts, **options):
    """The MXFP8 SwiGLU kernel with SFD (K-major dense weights, 2-CTA 256 x 256, cluster (2, 1), dynamic scheduler);
    ``options`` are further construction arguments (the streaming ones, discrete_col_sfd)."""
    import cutlass
    from cudnn.gemm.cutedsl.grouped.glu.moe_blockscaled_grouped_gemm_glu_bias import BlockScaledMoEGroupedGemmGluBiasKernel
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode

    construction = dict(
        sf_vec_size=bs.SF_VEC_SIZE,
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vectorized_f32=True,
        expert_cnt=experts,
        weight_mode=MoEWeightMode.DENSE,
        generate_sfd=True,
        discrete_col_sfd=False,
        act_func="swiglu",
        use_dynamic_sched=True,
    )
    construction.update(options)
    return BlockScaledMoEGroupedGemmGluBiasKernel(**construction)


def glu_buffers(problem, kernel):
    """C, D, D_col, SFD_row, SFD_col, norm_const and the workspace: NaN C, poisoned E4M3 codes and E8M0 scales."""
    rows, n = problem["rows"], problem["n"]
    width = n // 2

    def codes():
        return torch.full((rows, width), NAN_CODE, device="cuda", dtype=torch.uint8)

    def scales():
        return torch.full((rows * width // bs.SF_VEC_SIZE,), NAN_SCALE, device="cuda", dtype=torch.uint8)

    return dict(
        c=torch.full((rows, n), float("nan"), device="cuda", dtype=torch.bfloat16),
        d=codes(),
        d_col=codes(),
        sfd_row=scales(),
        sfd_col=scales(),
        norm_const=torch.ones(1, device="cuda", dtype=torch.float32),
        workspace=torch.zeros(max(kernel.get_workspace_bytes(), 1), device="cuda", dtype=torch.uint8),
    )


def glu_args(problem, buf, col, compact):
    import cutlass
    from cutlass.cute.nvgpu import OperandMajorMode
    from cutlass.cute.runtime import from_dlpack

    def tensor(x):
        return from_dlpack(x, assumed_align=16)

    def e4m3(x):
        return tensor(x.view(torch.float8_e4m3fn))

    def e8m0(x):
        return tensor(x.view(torch.float8_e8m0fnu))

    n, k = problem["n"], problem["k"]
    head = [tensor(problem["a"]), tensor(problem["b"]), e8m0(problem["sfb"])]
    head += [cutlass.Int32(n), cutlass.Int32(k), cutlass.Int64(k), OperandMajorMode.K, from_dlpack(buf["workspace"], assumed_align=128).iterator]
    offsets, alpha, prob = from_dlpack(problem["offsets"], assumed_align=4), tensor(problem["alpha"]), tensor(problem["prob"])
    sfa = e8m0(problem["a_exp"] if compact else problem["sfa"])
    d_col = e4m3(buf["d_col"]) if col else None
    sfd_col = e8m0(buf["sfd_col"]) if col else None
    # (c, d, d_col, sfa, sfd_row, sfd_col, amax, norm_const, offsets, alpha, prob, bias)
    return head + [tensor(buf["c"]), e4m3(buf["d"]), d_col, sfa, e8m0(buf["sfd_row"]), sfd_col, None, tensor(buf["norm_const"]), offsets, alpha, prob, None]


COMPILED = {}


def run_glu(problem, col=True, kernel=None, **options):
    """One launch with E4M3 D and SFD (and the column pair unless ``col`` is False); returns the outputs by name.
    ``options`` are the kernel's construction arguments.

    With ``kernel`` (built from ``options``), that instance is compiled for this call (no compile cache), to check state
    across its compiles.
    """
    import cutlass.cute as cute
    from cutlass.utils import HardwareInfo

    fresh = kernel is None
    if fresh:
        kernel = make_kernel(len(problem["layout"]) - 1, **options)
    buf = glu_buffers(problem, kernel)
    args = glu_args(problem, buf, col, bool(options.get("compact_sfa_sf_warp")))
    clusters = HardwareInfo().get_max_active_clusters(2)
    key = (tuple(sorted(options.items())), col, problem["rows"], problem["n"])
    if not fresh:
        key = (key, object())
    if key not in COMPILED:
        COMPILED[key] = cute.compile(kernel, *args, clusters, bs.cu_stream())
    if options.get("streaming_signal_capacity"):
        signal_ready(kernel)(buf["workspace"])
    COMPILED[key](*[x for i, x in enumerate(args) if i != B_MAJOR_ARG], bs.cu_stream())
    torch.cuda.synchronize()
    rows = bs.valid_rows(problem)
    names = ["d", "sfd_row", "c"] + (["d_col", "sfd_col"] if col else [])
    return {name: buf[name][:rows] if name in ("c", "d", "d_col") else buf[name] for name in names}


def assert_equal_bytes(got, want, label):
    for name in got:
        a, b = got[name], want[name]
        if a.dtype == torch.bfloat16:
            a, b = a.view(torch.uint8), b.view(torch.uint8)
        assert torch.equal(a, b), f"{label}: {name} differs"


#: (scheduler variant, routing): the stock dynamic scheduler, and the signal scheduler with compact SFA.
VARIANTS = ("dynamic", "compact_signal")
CASES = [(variant, routing) for variant in VARIANTS for routing in sorted(bs.ROUTINGS)]
L0 = {("dynamic", "uneven"), ("compact_signal", "many_experts_64")}


@pytest.mark.parametrize("variant, routing", bs.levels(CASES, L0, lambda variant, routing: f"{variant}-{routing}"))
def test_glu_without_column_outputs_matches_row_outputs(variant, routing, require_sm100):
    problem = bs.make_problem("glu", bs.ROUTINGS[routing], seed=3)
    options = bs.variant_options("glu", problem, variant)
    want = run_glu(problem, **options)
    assert not torch.isnan(want["c"].float()).any()
    got = run_glu(problem, col=False, **options)
    assert_equal_bytes(got, want, f"no column outputs {variant} {routing}")


@pytest.mark.L0
@pytest.mark.parametrize("first_col", [False, True], ids=["row_only_first", "columns_first"])
def test_glu_discrete_col_sfd_survives_both_compile_orders(first_col, require_sm100):
    """One instance with per-expert column scales (discrete_col_sfd) compiled without, then with, the column outputs
    (and the reverse order) writes the same bytes as a fresh instance for each call."""
    problem = bs.make_problem("glu", bs.ROUTINGS["uneven"], seed=5)
    options = dict(bs.variant_options("glu", problem, "dynamic"), discrete_col_sfd=True)
    want = {col: run_glu(problem, col=col, **options) for col in (True, False)}
    kernel = make_kernel(len(problem["layout"]) - 1, **options)
    for col in (first_col, not first_col):
        got = run_glu(problem, col=col, kernel=kernel, **options)
        assert_equal_bytes(got, want[col], f"discrete_col_sfd, column outputs {col}, first {first_col}")
        assert kernel.discrete_col_sfd and kernel.use_discrete_col_sfd == col
