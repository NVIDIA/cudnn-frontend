# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The MXFP8 dGLU kernel without its column outputs.

d_col and sfd_col None: dD, its row SFD, dprob and (SM100) h with its column scales are byte-equal to the kernel that
also writes the column pair, the column-free launch replays bitwise and leaves the column buffers untouched. Giving
only one of d_col and sfd_col raises. A caller whose weight takes no gradient leaves out the operand of that weight
gradient: the column pair feeds the FC1 one, h the FC2 one.

Direction: bprop only (the dGLU is a backward kernel). Batch invariance is that of the full kernel: leaving out the
column pair does not change which tiles run.
"""

import pytest
import torch

from determinism_utils import assert_bitwise
from gemm.cutedsl._streaming_signal import BIG_EXPERT, MANY_EXPERTS_64, ROWS_ALIGNMENT, padded
from gemm.cutedsl.test_grouped_gemm_streaming_signal import levels

HIDDEN = 512
N = 512
SF_VEC_SIZE = 32
#: Scale-factor atom: 128 rows x 4 scales, 512 bytes (tcgen05 block-scaled MMA layout).
SF_ATOM_COLS = 4
#: E4M3 NaN codes and E8M0 NaN scales: an output the kernel should write but does not stays poisoned.
NAN_CODE, NAN_SCALE = 0x7F, 0xFF
ROUTINGS = {"uneven": [700, 0, 256, 1], "many_experts_64": MANY_EXPERTS_64, "big_expert": BIG_EXPERT}
#: Positions of the compile-time b_major_mode, d_col and sfd_col_tensor in the kernel's arguments.
B_MAJOR_ARG, D_COL_ARG, SFD_COL_ARG = 6, 10, 13


@pytest.fixture(autouse=True)
def require_sm10x():
    """Every test here: an SM10x GPU with tcgen05 and a CuTe DSL that is new enough and targets the device."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_state, cutedsl_too_old
    from cudnn.tensor_adapter import has_tcgen05

    cc = torch.cuda.get_device_capability()
    if cc[0] != 10 or not has_tcgen05(cc[0]):
        pytest.skip("an SM10x GPU (compute capability 10.x) is required")
    if cutedsl_too_old(cutedsl_state()[1]):
        pytest.skip(f"the CuTe DSL is older than the library floor: {cutedsl_state()[1]}")
    reason = cutedsl_arch_requirement_error(cc)
    if reason is not None:
        pytest.skip(reason)


def is_rubin():
    return tuple(torch.cuda.get_device_capability()) == (10, 7)


def swizzle_sf(scales):
    """Row-major scales [rows, cols] (rows % 128 == 0, cols % 4 == 0) -> the flat SF-atom bytes the kernel reads."""
    rows, cols = scales.shape
    return scales.view(rows // 128, 4, 32, cols // 4, 4).permute(0, 3, 2, 1, 4).contiguous().view(-1)


def mxfp8_codes(rows, k, generator):
    """E4M3 codes [rows, k] and E8M0 exponents (2^-3 .. 2^3), padded to whole SF atoms with 2^0."""
    codes = (torch.randn(rows, k, generator=generator, device="cuda") * 2).to(torch.float8_e4m3fn)
    cols = -(-k // (SF_VEC_SIZE * SF_ATOM_COLS)) * SF_ATOM_COLS
    exponents = torch.full((rows, cols), 127, dtype=torch.uint8, device="cuda")
    exponents[:, : k // SF_VEC_SIZE] = torch.randint(124, 131, (rows, k // SF_VEC_SIZE), generator=generator, device="cuda", dtype=torch.uint8)
    return codes, exponents


def make_problem(tokens_per_expert, seed=0):
    """Expert-major rows padded to ROWS_ALIGNMENT: A [rows, k] and B [experts, n, k] with their SF atoms, C [rows, 2n],
    alpha and beta [experts], prob [rows, 1, 1] and the inclusive row ends."""
    experts = len(tokens_per_expert)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    rows = max(sum(padded(tokens) for tokens in tokens_per_expert), ROWS_ALIGNMENT)
    a, a_exp = mxfp8_codes(rows, HIDDEN, generator)
    b, b_exp = mxfp8_codes(experts * N, HIDDEN, generator)
    b_exp = b_exp.view(experts, N, -1)
    ends = torch.tensor([padded(tokens) for tokens in tokens_per_expert], device="cuda", dtype=torch.int64).cumsum(0).to(torch.int32)
    return dict(
        a=a,
        sfa=swizzle_sf(a_exp),
        b=b.view(experts, N, HIDDEN),
        sfb=torch.cat([swizzle_sf(b_exp[e]) for e in range(experts)]),
        c=(torch.randn(rows, 2 * N, generator=generator, device="cuda") * 2).to(torch.bfloat16),
        alpha=torch.rand(experts, generator=generator, device="cuda") + 0.5,
        beta=torch.rand(experts, generator=generator, device="cuda") + 0.5,
        prob=torch.rand(rows, 1, 1, generator=generator, device="cuda"),
        offsets=ends,
        rows=rows,
    )


def make_kernel(experts):
    """The dense-weight MXFP8 dSwiGLU kernel of this GPU (SM107: the Rubin kernel), dynamic scheduler, cluster (2, 1)."""
    import cutlass
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode

    options = dict(
        sf_vec_size=SF_VEC_SIZE,
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vectorized_f32=True,
        discrete_col_sfd=True,
        expert_cnt=experts,
        weight_mode=MoEWeightMode.DENSE,
        use_dynamic_sched=True,
        act_func="dswiglu",
    )
    if is_rubin():
        from cudnn.gemm.cutedsl.grouped.dglu.moe_blockscaled_grouped_gemm_dglu_rubin import BlockScaledMoEGroupedGemmDgluKernel

        return BlockScaledMoEGroupedGemmDgluKernel(**options)
    from cudnn.gemm.cutedsl.grouped.dglu.moe_blockscaled_grouped_gemm_dglu_dbias import BlockScaledMoEGroupedGemmDgluDbiasKernel

    return BlockScaledMoEGroupedGemmDgluDbiasKernel(**options, deterministic=True)


def dglu_buffers(problem, kernel):
    """D, D_col [rows, 2N], SFD_row, SFD_col, h [rows, N], SFH_col (poisoned), dprob, norm_const and the workspace."""
    rows = problem["rows"]

    def codes(cols):
        return torch.full((rows, cols), NAN_CODE, device="cuda", dtype=torch.uint8)

    def scales(cols):
        return torch.full((rows * cols // SF_VEC_SIZE,), NAN_SCALE, device="cuda", dtype=torch.uint8)

    return dict(
        d=codes(2 * N),
        d_col=codes(2 * N),
        sfd_row=scales(2 * N),
        sfd_col=scales(2 * N),
        h=codes(N),
        sfh_col=scales(N),
        # The deterministic SM100 kernel writes one dprob slot per 256-wide N tile.
        dprob=torch.zeros(rows, 1 if is_rubin() else N // 256, 1, device="cuda", dtype=torch.float32),
        norm_const=torch.ones(1, device="cuda", dtype=torch.float32),
        workspace=torch.zeros(max(kernel.get_workspace_bytes(), 1), device="cuda", dtype=torch.uint8),
    )


def dglu_args(problem, buf, col, h):
    """The kernel's arguments before max_active_clusters, and its h keyword arguments."""
    import cutlass
    from cutlass.cute.nvgpu import OperandMajorMode
    from cutlass.cute.runtime import from_dlpack

    def tensor(x):
        return from_dlpack(x, assumed_align=16)

    def e4m3(x):
        return tensor(x.view(torch.float8_e4m3fn))

    def e8m0(x):
        return tensor(x.view(torch.float8_e8m0fnu))

    head = [tensor(problem["a"]), tensor(problem["b"].permute(1, 2, 0)), e8m0(problem["sfb"])]
    head += [cutlass.Int32(N), cutlass.Int32(HIDDEN), cutlass.Int64(HIDDEN), OperandMajorMode.K, from_dlpack(buf["workspace"], assumed_align=128).iterator]
    d_col = e4m3(buf["d_col"]) if col else None
    sfd_col = e8m0(buf["sfd_col"]) if col else None
    # (c, d, d_col, sfa, sfd_row, sfd_col, amax, norm_const, padded_offsets, alpha, beta, prob, dprob)
    tail = [tensor(problem["c"]), e4m3(buf["d"]), d_col, e8m0(problem["sfa"]), e8m0(buf["sfd_row"]), sfd_col, None, tensor(buf["norm_const"])]
    tail += [from_dlpack(problem["offsets"], assumed_align=4), tensor(problem["alpha"]), tensor(problem["beta"]), tensor(problem["prob"]), tensor(buf["dprob"])]
    # The Rubin dGLU also takes linear_offset before dbias.
    args = head + tail + ([cutlass.Float32(0.0), None] if is_rubin() else [None])
    h_kwargs = dict(h_tensor=e4m3(buf["h"]), sfh_col_tensor=e8m0(buf["sfh_col"])) if h else {}
    return args, h_kwargs


def cu_stream():
    import cuda.bindings.driver as cuda

    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


COMPILED = {}


def run_dglu(problem, col=True, h=False, buffers=None, kernel=None):
    """One launch on fresh poisoned outputs (``buffers`` when given) with E4M3 dD and its SFD (the column pair unless
    ``col`` is False, h with ``h``), compiled from ``kernel`` when given, else from a fresh instance; returns the
    outputs by name."""
    import cutlass.cute as cute
    from cutlass.utils import HardwareInfo

    experts = len(problem["offsets"])
    key = (experts, col, h, problem["rows"], kernel)
    kernel = make_kernel(experts) if kernel is None else kernel
    buf = dglu_buffers(problem, kernel) if buffers is None else buffers
    args, h_kwargs = dglu_args(problem, buf, col, h)
    if key not in COMPILED:
        COMPILED[key] = cute.compile(kernel, *args, HardwareInfo().get_max_active_clusters(2), cu_stream(), **h_kwargs)
    COMPILED[key](*[x for i, x in enumerate(args) if i != B_MAJOR_ARG], cu_stream(), *h_kwargs.values())
    torch.cuda.synchronize()
    rows = int(problem["offsets"][-1].item())
    names = ["d", "sfd_row", "dprob"] + (["h", "sfh_col"] if h else []) + (["d_col", "sfd_col"] if col else [])
    return {name: buf[name][:rows] if name in ("d", "d_col", "h", "dprob") else buf[name] for name in names}


CASES = [(routing, h) for routing in sorted(ROUTINGS) for h in (False, True)]
L0 = {("uneven", False), ("uneven", True), ("many_experts_64", True)}


@pytest.mark.parametrize("routing, h", levels(CASES, L0, lambda routing, h: f"bprop-mxfp8-{routing}-{'h' if h else 'no_h'}"))
def test_dglu_without_column_outputs_matches_row_outputs(routing, h):
    if h and is_rubin():
        pytest.skip("h: the SM100 kernel")
    problem = make_problem(ROUTINGS[routing], seed=5)
    want = run_dglu(problem, h=h)
    assert not torch.isnan(want["d"].view(torch.float8_e4m3fn).float()).any()
    buf = dglu_buffers(problem, make_kernel(len(problem["offsets"])))
    got = run_dglu(problem, col=False, h=h, buffers=buf)
    assert bool((buf["d_col"] == NAN_CODE).all()) and bool((buf["sfd_col"] == NAN_SCALE).all()), "column buffers written"
    replay = run_dglu(problem, col=False, h=h)
    label = f"no column outputs {routing} h={h}"
    if is_rubin():
        # The Rubin kernel sums dprob with atomics.
        replay.pop("dprob")
        torch.testing.assert_close(got.pop("dprob"), want.pop("dprob"), rtol=1e-4, atol=1e-4, msg=lambda m: f"{label}: dprob: {m}")
    assert_bitwise(replay, {name: got[name] for name in replay}, "column-free replay")
    for name in ("d_col", "sfd_col"):
        want.pop(name)
    assert_bitwise(got, want, label)


@pytest.mark.L0
@pytest.mark.parametrize("order", [(False, True), (True, False)], ids=["without_then_with", "with_then_without"])
def test_dglu_column_outputs_across_compiles(order):
    """One kernel instance compiled without and with the column pair, in either order, writes what a fresh instance
    writes for each, column layout included."""
    problem = make_problem(ROUTINGS["uneven"], seed=5)
    kernel = make_kernel(len(problem["offsets"]))
    for col in order:
        got = run_dglu(problem, col=col, kernel=kernel)
        want = run_dglu(problem, col=col)
        label = f"compile order {order} col={col}"
        if is_rubin():
            # The Rubin kernel sums dprob with atomics.
            torch.testing.assert_close(got.pop("dprob"), want.pop("dprob"), rtol=1e-4, atol=1e-4, msg=lambda m: f"{label}: dprob: {m}")
        assert_bitwise(got, want, label)


@pytest.mark.L0
@pytest.mark.parametrize("given", ["d_col", "sfd_col"])
def test_dglu_column_outputs_come_in_pairs(given):
    """d_col without sfd_col_tensor, or sfd_col_tensor without d_col, raises at trace time."""
    import cutlass.cute as cute
    from cutlass.utils import HardwareInfo

    problem = make_problem(ROUTINGS["uneven"])
    kernel = make_kernel(len(problem["offsets"]))
    buf = dglu_buffers(problem, kernel)
    args, _ = dglu_args(problem, buf, col=True, h=False)
    args[SFD_COL_ARG if given == "d_col" else D_COL_ARG] = None
    with pytest.raises(ValueError, match="d_col and sfd_col_tensor: give both or neither"):
        cute.compile(kernel, *args, HardwareInfo().get_max_active_clusters(2), cu_stream())


@pytest.mark.L0
def test_dglu_wrapper_without_column_outputs():
    """cudnn.ops.grouped_gemm_dglu_backward with generate_d_col=False returns d_col and sfd_col as None and the row
    outputs and dprob of the full launch."""
    import cudnn

    problem = make_problem(ROUTINGS["uneven"], seed=5)
    rows = int(problem["offsets"][-1].item())
    # The SM100 kernel's deterministic dprob compares bitwise; the Rubin kernel sums dprob with atomics.
    deterministic = not is_rubin()

    def run(generate_d_col):
        outputs = cudnn.ops.grouped_gemm_dglu_backward(
            a_tensor=problem["a"],
            c_tensor=problem["c"],
            sfa_tensor=problem["sfa"].view(torch.float8_e8m0fnu),
            padded_offsets=problem["offsets"],
            alpha_tensor=problem["alpha"],
            beta_tensor=problem["beta"],
            prob_tensor=problem["prob"],
            dprob_tensor=torch.zeros(problem["rows"], 1, 1, device="cuda", dtype=torch.float32),
            b_tensor=problem["b"],
            sfb_tensor=problem["sfb"].view(torch.float8_e8m0fnu),
            norm_const_tensor=torch.ones(1, device="cuda", dtype=torch.float32),
            d_dtype=torch.float8_e4m3fn,
            sf_vec_size=SF_VEC_SIZE,
            act_func="dswiglu",
            deterministic=deterministic,
            generate_d_col=generate_d_col,
        )
        torch.cuda.synchronize()
        return outputs

    want = run(True)
    got = run(False)
    assert want["d_col_tensor"] is not None and want["sfd_col_tensor"] is not None
    assert got["d_col_tensor"] is None and got["sfd_col_tensor"] is None
    assert list(got.keys()) == list(want.keys())
    got_rows = {"d": got["d_row_tensor"][:rows], "sfd_row": got["sfd_row_tensor"], "dprob": got["dprob_tensor"][:rows]}
    want_rows = {"d": want["d_row_tensor"][:rows], "sfd_row": want["sfd_row_tensor"], "dprob": want["dprob_tensor"][:rows]}
    if not deterministic:
        torch.testing.assert_close(got_rows.pop("dprob"), want_rows.pop("dprob"), rtol=1e-4, atol=1e-4)
    assert_bitwise(got_rows, want_rows, "wrapper without column outputs")


@pytest.mark.L0
def test_dglu_without_column_outputs_rejections():
    """generate_d_col=False with BF16 inputs or a non-MXFP8 D raises, and so does an execute whose d_col_tensor
    presence does not match the plan."""
    import cudnn

    problem = make_problem(ROUTINGS["uneven"], seed=5)
    rows = problem["rows"]
    common = dict(
        c_tensor=problem["c"],
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        beta_tensor=problem["beta"],
        prob_tensor=problem["prob"],
        dprob_tensor=torch.zeros(rows, 1, 1, device="cuda", dtype=torch.float32),
        generate_d_col=False,
    )
    with pytest.raises(ValueError, match="generate_d_col"):
        cudnn.ops.grouped_gemm_dglu_backward(
            a_tensor=problem["a"].to(torch.bfloat16),
            sfa_tensor=None,
            b_tensor=problem["b"].to(torch.bfloat16),
            sfb_tensor=None,
            d_dtype=torch.bfloat16,
            **common,
        )
    # MXFP4 A/B with a BF16 D: no column scales to skip.
    with pytest.raises(ValueError, match="sample_d_col"):
        cudnn.ops.grouped_gemm_dglu_backward(
            a_tensor=problem["a"].view(torch.uint8)[:, : HIDDEN // 2].contiguous().view(torch.float4_e2m1fn_x2),
            sfa_tensor=problem["sfa"].view(torch.float8_e8m0fnu),
            b_tensor=problem["b"].view(torch.uint8)[..., : HIDDEN // 2].contiguous().view(torch.float4_e2m1fn_x2),
            sfb_tensor=problem["sfb"].view(torch.float8_e8m0fnu),
            d_dtype=torch.bfloat16,
            sf_vec_size=SF_VEC_SIZE,
            **common,
        )

    d = torch.empty(rows, 2 * N, device="cuda", dtype=torch.float8_e4m3fn)
    tensors = dict(
        a_tensor=problem["a"],
        c_tensor=problem["c"],
        d_row_tensor=d,
        d_col_tensor=None,
        sfa_tensor=problem["sfa"].view(torch.float8_e8m0fnu),
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        beta_tensor=problem["beta"],
        prob_tensor=problem["prob"],
        dprob_tensor=common["dprob_tensor"],
        b_tensor=problem["b"],
        sfb_tensor=problem["sfb"].view(torch.float8_e8m0fnu),
        sfd_row_tensor=torch.empty(rows * 2 * N // SF_VEC_SIZE, device="cuda", dtype=torch.float8_e8m0fnu),
        sfd_col_tensor=None,
        norm_const_tensor=torch.ones(1, device="cuda", dtype=torch.float32),
    )
    api = cudnn.GroupedGemmDgluSm100(
        **{"sample_" + name.removesuffix("_tensor"): value for name, value in tensors.items()},
        sf_vec_size=SF_VEC_SIZE,
        discrete_col_sfd=True,
    )
    assert api.check_support()
    with pytest.raises(ValueError, match="d_col_tensor"):
        api.execute(**{**tensors, "d_col_tensor": torch.empty_like(d)})


@pytest.mark.L0
@pytest.mark.parametrize(
    "capability,error,match",
    [((9, 0), ValueError, "sfa_tensor"), ((12, 0), RuntimeError, "grouped_gemm_dglu_backward requires an SM90 or SM100")],
    ids=["sm90-block-scaled", "sm120"],
)
def test_dglu_backward_rejects_other_gpus(monkeypatch, capability, error, match):
    """cudnn.ops.grouped_gemm_dglu_backward runs on SM100-family GPUs and, for BF16 only, on SM90: block-scaled inputs on
    SM90 raise ValueError naming the parameter, other GPUs RuntimeError."""
    import cudnn
    from cudnn.gemm.cutedsl.grouped.dglu import api

    monkeypatch.setattr(api, "get_compute_capability", lambda device_index=None: capability)
    problem = make_problem(ROUTINGS["uneven"], seed=5)
    with pytest.raises(error, match=match):
        cudnn.ops.grouped_gemm_dglu_backward(
            a_tensor=problem["a"],
            c_tensor=problem["c"],
            sfa_tensor=problem["sfa"].view(torch.float8_e8m0fnu),
            padded_offsets=problem["offsets"],
            alpha_tensor=problem["alpha"],
            beta_tensor=problem["beta"],
            prob_tensor=problem["prob"],
            dprob_tensor=torch.zeros(problem["rows"], 1, 1, device="cuda", dtype=torch.float32),
            b_tensor=problem["b"],
            sfb_tensor=problem["sfb"].view(torch.float8_e8m0fnu),
            norm_const_tensor=torch.ones(1, device="cuda", dtype=torch.float32),
            d_dtype=torch.float8_e4m3fn,
            sf_vec_size=SF_VEC_SIZE,
        )
