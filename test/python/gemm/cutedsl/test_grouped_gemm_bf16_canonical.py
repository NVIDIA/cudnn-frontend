# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical layouts for the BF16 grouped GEMM backends."""

import pytest
import torch

from gemm.cutedsl.test_grouped_gemm_bf16_utils import make_grouped_gemm_bf16_problem
from gemm.cutedsl.test_grouped_gemm_dglu_bf16_utils import make_grouped_gemm_dglu_bf16_problem
from gemm.cutedsl.test_grouped_gemm_glu_bf16_utils import make_grouped_gemm_glu_bf16_problem
from gemm.cutedsl.test_grouped_gemm_wgrad_bf16_utils import make_grouped_gemm_wgrad_bf16_problem

pytestmark = pytest.mark.L0


# The SM90 cases of test_warp_role_barriers_are_subset_barriers compile for sm_90a and launch nothing, so an SM90 GPU
# runs them too.
SM90_BARRIER_CASES = ("sm90_", "wgrad_sm90_")


@pytest.fixture(autouse=True)
def require_sm100(request):
    operation = getattr(request.node, "callspec", None)
    operation = operation.params.get("operation", "") if operation is not None else ""
    if str(operation).startswith(SM90_BARRIER_CASES) and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100 is required")


def assert_same(name, actual, expected):
    assert torch.equal(actual.reshape(-1).view(torch.int16), expected.reshape(-1).view(torch.int16)), name


def glu_call(problem, canonical):
    import cudnn

    a, b, prob = problem["a"], problem["b"], problem["prob"]
    if canonical:
        a, b, prob = a.squeeze(-1), problem["b_reference"], prob.view(-1)
    return cudnn.grouped_gemm_glu_wrapper_sm100(
        a_tensor=a,
        sfa_tensor=None,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        b_tensor=b,
        prob_tensor=prob,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        generate_c=True,
    )


def test_glu_canonical_matches_legacy():
    problem = make_grouped_gemm_glu_bf16_problem()
    m, n = problem["a"].shape[0], problem["n"]
    legacy = glu_call(problem, canonical=False)
    for _ in range(2):
        canonical = glu_call(problem, canonical=True)
        assert canonical["c_tensor"].shape == (m, n) and canonical["d_tensor"].shape == (m, n // 2)
        assert_same("c", canonical["c_tensor"], legacy["c_tensor"])
        assert_same("d", canonical["d_tensor"], legacy["d_tensor"])


def gemm_call(problem, layout, d_tensor=None):
    import cudnn

    a, b, prob = problem["a"], problem["b"], problem["prob"]
    b_major = "k"
    if layout != "legacy":
        a, b, prob = a.squeeze(-1), problem["b_storage"], prob.view(-1)
    if layout == "canonical_n":
        b, b_major = b.transpose(1, 2).contiguous(), "n"
    return cudnn.grouped_gemm_wrapper_sm100(
        a_tensor=a,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        b_tensor=b,
        b_major=b_major,
        prob_tensor=prob,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        d_tensor=d_tensor,
        generate_c=True,
    )


@pytest.mark.parametrize("layout", ["canonical", "canonical_n"])
def test_gemm_canonical_matches_legacy(layout):
    problem = make_grouped_gemm_bf16_problem()
    m, n = problem["a"].shape[0], problem["n"]
    legacy = gemm_call(problem, "legacy")
    for _ in range(2):
        canonical = gemm_call(problem, layout)
        assert canonical["c_tensor"].shape == (m, n) and canonical["d_tensor"].shape == (m, n)
        assert_same("c", canonical["c_tensor"], legacy["c_tensor"])
        assert_same("d", canonical["d_tensor"], legacy["d_tensor"])
    d_out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    assert gemm_call(problem, layout, d_tensor=d_out)["d_tensor"] is d_out
    assert_same("caller d", d_out, legacy["d_tensor"])


def dglu_call(problem, layout):
    import cudnn

    a, b, c, prob = problem["a"], problem["b"], problem["c"], problem["prob"]
    dprob = torch.zeros_like(problem["dprob"])
    b_major = "k"
    if layout != "legacy":
        a, b, c, prob, dprob = a.squeeze(-1), problem["b_reference"], c.squeeze(-1), prob.view(-1), dprob.view(-1)
    if layout == "canonical_n":
        b, b_major = b.transpose(1, 2).contiguous(), "n"
    return cudnn.grouped_gemm_dglu_wrapper_sm100(
        a_tensor=a,
        c_tensor=c,
        sfa_tensor=None,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        beta_tensor=problem["beta"],
        prob_tensor=prob,
        dprob_tensor=dprob,
        b_tensor=b,
        b_major=b_major,
        d_dtype=torch.bfloat16,
    )


@pytest.mark.parametrize("layout", ["canonical", "canonical_n"])
def test_dglu_canonical_matches_legacy(layout):
    problem = make_grouped_gemm_dglu_bf16_problem()
    m = problem["a"].shape[0]
    legacy = dglu_call(problem, "legacy")
    for _ in range(2):
        canonical = dglu_call(problem, layout)
        assert canonical["d_row_tensor"].shape == (m, 2 * problem["n"]) and canonical["dprob_tensor"].shape == (m,)
        assert_same("d_row", canonical["d_row_tensor"], legacy["d_row_tensor"])
        # dprob accumulates with atomic float adds; ordering differs between launches.
        torch.testing.assert_close(canonical["dprob_tensor"].reshape(-1), legacy["dprob_tensor"].reshape(-1), rtol=1e-4, atol=1e-4)


def wgrad_call(problem, layout):
    import cudnn

    return cudnn.grouped_gemm_wgrad_wrapper_sm100(
        a_tensor=problem["a"],
        b_tensor=problem["b"],
        sfa_tensor=None,
        sfb_tensor=None,
        offsets_tensor=problem["offsets"],
        output_mode="dense",
        acc_dtype=torch.float32,
        wgrad_dtype=problem["output_dtype"],
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
    )


@pytest.mark.parametrize(
    "make_problem,call",
    [
        (make_grouped_gemm_glu_bf16_problem, lambda problem, layout: glu_call(problem, layout == "canonical")),
        (make_grouped_gemm_bf16_problem, gemm_call),
        (make_grouped_gemm_dglu_bf16_problem, dglu_call),
        (make_grouped_gemm_wgrad_bf16_problem, wgrad_call),
    ],
    ids=["glu", "gemm", "dglu", "wgrad"],
)
@pytest.mark.parametrize("layout", ["legacy", "canonical"])
def test_execute_does_not_read_offsets_to_host(make_problem, call, layout):
    problem = make_problem()
    call(problem, layout)
    # A new offsets tensor of the same shape reuses the compiled kernel and must not be copied to the host.
    problem["offsets"] = problem["offsets"].clone()
    torch.cuda.set_sync_debug_mode("error")
    try:
        call(problem, layout)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_class_api_rejects_layout_mismatch():
    import cudnn

    problem = make_grouped_gemm_bf16_problem()
    m, n = problem["a"].shape[0], problem["n"]
    a, prob = problem["a"].squeeze(-1), problem["prob"].view(-1)
    c, d = (torch.empty((m, n), dtype=torch.bfloat16, device="cuda") for _ in range(2))
    api = cudnn.GroupedGemmSm100(
        sample_a=a,
        sample_c=c,
        sample_d=d,
        sample_padded_offsets=problem["offsets"],
        sample_alpha=problem["alpha"],
        sample_b=problem["b_storage"],
        sample_prob=prob,
    )
    assert api.check_support()
    api.compile()
    kwargs = dict(c_tensor=c, d_tensor=d, padded_offsets=problem["offsets"], alpha_tensor=problem["alpha"], b_tensor=problem["b_storage"], prob_tensor=prob)
    api.execute(a_tensor=a, **kwargs)
    with pytest.raises(ValueError, match="layout mismatch"):
        api.execute(a_tensor=problem["a"], **kwargs)


CAPACITY_PROBE = """
import json
import cutlass
from cudnn.gemm.cutedsl.grouped.dglu.moe_grouped_gemm_dglu_dbias import MoEGroupedGemmDgluDbiasBf16Kernel
from cudnn.gemm.cutedsl.grouped.glu.moe_grouped_gemm_glu_bias import MoEGroupedGemmGluBiasBf16Kernel
from cudnn.gemm.cutedsl.grouped.unfused.moe_grouped_gemm import MoEGroupedGemmBf16Kernel
from cudnn.gemm.cutedsl.grouped.wgrad.moe_grouped_gemm_wgrad import MoEGroupedGemmWgradBF16Kernel

common = dict(acc_dtype=cutlass.Float32, use_2cta_instrs=True, mma_tiler_mn=(256, 256), cluster_shape_mn=(2, 1), expert_cnt=2)
print(json.dumps({
    "gemm": MoEGroupedGemmBf16Kernel(**common, vectorized_f32=False, generate_c=True, enable_bias=False).num_smem_capacity,
    "glu": MoEGroupedGemmGluBiasBf16Kernel(**common, vectorized_f32=False).num_smem_capacity,
    "dglu": MoEGroupedGemmDgluDbiasBf16Kernel(**common, vectorized_f32=False).num_smem_capacity,
    "wgrad": MoEGroupedGemmWgradBF16Kernel(**common).smem_capacity,
}))
"""


@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a", "sm_107a"])
def test_kernels_size_shared_memory_for_the_compile_target(arch):
    """The BF16 kernels take the shared memory of the DSL compile target (SM107: 334848 B), not of the device.

    Each target is constructed in its own process; nothing is compiled or launched."""
    import json
    import os
    import subprocess
    import sys

    from cudnn._cutlass_compat import get_smem_capacity_in_bytes
    from cudnn.frost.buffers import cutedsl_arch_requirement_error

    if arch == "sm_107a" and cutedsl_arch_requirement_error((10, 7)):
        pytest.skip(cutedsl_arch_requirement_error((10, 7)))
    env = dict(os.environ, CUTE_DSL_ARCH=arch, PYTHONPATH=os.pathsep.join(sys.path))
    proc = subprocess.run([sys.executable, "-c", CAPACITY_PROBE], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-4000:]
    capacities = json.loads(proc.stdout.strip().splitlines()[-1])
    expected = get_smem_capacity_in_bytes(arch[: -len("a")])
    assert capacities == dict.fromkeys(("gemm", "glu", "dglu", "wgrad"), expected)


BARRIER_PROBE = """
import collections
import json
import os
import re
import sys
from unittest import mock

import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack, make_fake_stream

import cudnn
from cudnn.gemm.cutedsl.grouped.wgrad.moe_grouped_gemm_wgrad import MoEGroupedGemmWgradBF16Kernel
from cudnn.gemm.cutedsl.grouped.wgrad.moe_grouped_gemm_wgrad_wide import MoEGroupedGemmWgradWideBF16Kernel
from gemm.cutedsl import _streaming_signal as ss
from gemm.cutedsl.test_grouped_gemm_bf16_utils import make_grouped_gemm_bf16_problem
from gemm.cutedsl.test_grouped_gemm_dglu_bf16_utils import make_grouped_gemm_dglu_bf16_problem
from gemm.cutedsl.test_grouped_gemm_glu_bf16_utils import make_grouped_gemm_glu_bf16_problem
from gemm.cutedsl.test_grouped_gemm_wgrad_bf16_utils import make_grouped_gemm_wgrad_bf16_problem

operation, glu_layout = sys.argv[1:]
found = {"aligned": collections.Counter(), "unaligned": collections.Counter()}
compile_ = cute.compile


# Raised once a block-scaled GEMM kernel is compiled: its target need not be this GPU, so it is not launched.
class CompiledOnly(BaseException):
    pass


def count_barriers(*args, **kwargs):
    compiled = compile_(*args, **kwargs)
    # Only the GEMM kernel; the occupancy query compiles a probe kernel too.
    if hasattr(args[0], "threads_per_cta"):
        found["cta_threads"] = args[0].threads_per_cta
        found["kernel"] = type(args[0]).__module__.rsplit(".", 1)[-1]
        for op, aligned, operands in re.findall(r"^\\s*(?:@!?%\\w+\\s+)?(bar|barrier)\\.(?:sync|arrive)(\\.aligned)?\\s+([^;]*);", compiled.__ptx__, re.M):
            found["aligned" if op == "bar" or aligned else "unaligned"][re.sub(r"\\s", "", operands)] += 1
        if operation.startswith("blockscaled_"):
            raise CompiledOnly
    return compiled


class Options:
    def getoption(self, name, default=None):
        return default


class Request:
    config = Options()


def blockscaled(kind, precision):
    from gemm.cutedsl.test_grouped_gemm_dswiglu_utils import allocate_grouped_gemm_dswiglu_tensors
    from gemm.cutedsl.test_grouped_gemm_swiglu_utils import allocate_grouped_gemm_input_tensors, grouped_gemm_swiglu_init

    if kind.startswith("wgrad"):
        from gemm.cutedsl import test_grouped_gemm_wgrad as wgrad

        # The stock kernel (discrete output), global descriptors (dense output), and A reuse (short experts, wide dW).
        groups, n, output_mode = {"wgrad": ((256, 256), 768, "discrete"), "wgrad_dense": ((256, 256), 768, "dense"), "wgrad_reuse": ((768, 768), 3072, "dense")}[kind]
        wgrad._global_desc_run(wgrad._global_desc_problem(groups, len(groups), seed=0, n=n), output_mode)
        return
    ab_dtype, sf_dtype, sf_vec_size, d_dtype = {
        "mxfp8": (torch.float8_e4m3fn, torch.float8_e8m0fnu, 32, torch.float8_e4m3fn),
        "nvfp4": (torch.float4_e2m1fn_x2, torch.float8_e4m3fn, 16, torch.bfloat16),
    }[precision]
    cfg = grouped_gemm_swiglu_init(Request(), ab_dtype, torch.bfloat16, d_dtype, "n", torch.float32, (256, 256), (2, 1), sf_vec_size, sf_dtype)
    inputs = allocate_grouped_gemm_input_tensors(
        n=cfg["n"], k=cfg["k"], l=cfg["l"], group_m_list=cfg["group_m_list"], ab_dtype=ab_dtype, sf_dtype=sf_dtype, sf_vec_size=sf_vec_size, m_aligned=cfg["m_aligned"]
    )
    common = dict(
        a_tensor=inputs["a_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        b_tensor=inputs["b_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        norm_const_tensor=torch.ones(1, device="cuda") if d_dtype == torch.float8_e4m3fn else None,
        d_dtype=d_dtype,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=sf_vec_size,
    )
    if kind == "glu":
        cudnn.grouped_gemm_glu_wrapper_sm100(**common, prob_tensor=inputs["prob_tensor"], c_dtype=torch.bfloat16)
    elif kind == "dglu":
        inputs, outputs = allocate_grouped_gemm_dswiglu_tensors(
            tensor_m=inputs["tensor_m"],
            n=cfg["n"],
            l=cfg["l"],
            ab_dtype=ab_dtype,
            c_dtype=torch.bfloat16,
            d_dtype=d_dtype,
            cd_major="n",
            sf_dtype=sf_dtype,
            sf_vec_size=sf_vec_size,
            input_tensors=inputs,
        )
        cudnn.grouped_gemm_dglu_wrapper_sm100(
            **common, c_tensor=inputs["c_tensor"], beta_tensor=inputs["beta_tensor"], prob_tensor=inputs["prob_tensor"], dprob_tensor=outputs["dprob_tensor"]
        )
    else:
        cudnn.grouped_gemm_quant_wrapper_sm100(**common)


cute.compile = count_barriers
if operation.startswith("blockscaled_"):
    # blockscaled_<kernel>_<precision>, for the CUTE_DSL_ARCH target: sm_107a builds the Rubin kernels.
    kind, precision = operation[len("blockscaled_") :].rsplit("_", 1)
    device_type = "rubin" if os.environ["CUTE_DSL_ARCH"] == "sm_107a" else "blackwell"
    try:
        # The occupancy query loads a kernel built for the target, so it is answered without the GPU.
        with mock.patch("cudnn.api_base.get_device_type", return_value=device_type), mock.patch(
            "cutlass.utils.HardwareInfo.get_max_active_clusters", side_effect=lambda cluster_size: 148 // cluster_size
        ):
            blockscaled(kind, precision)
    except CompiledOnly:
        pass
elif operation == "glu":
    p = make_grouped_gemm_glu_bf16_problem()
    cudnn.grouped_gemm_glu_wrapper_sm100(
        a_tensor=p["a"].squeeze(-1),
        sfa_tensor=None,
        padded_offsets=p["offsets"],
        alpha_tensor=p["alpha"],
        b_tensor=p["b_reference"],
        prob_tensor=p["prob"].view(-1),
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        generate_c=True,
        glu_layout=glu_layout,
    )
elif operation == "dglu":
    p = make_grouped_gemm_dglu_bf16_problem()
    cudnn.grouped_gemm_dglu_wrapper_sm100(
        a_tensor=p["a"].squeeze(-1),
        c_tensor=p["c"].squeeze(-1),
        sfa_tensor=None,
        padded_offsets=p["offsets"],
        alpha_tensor=p["alpha"],
        beta_tensor=p["beta"],
        prob_tensor=p["prob"].view(-1),
        dprob_tensor=torch.zeros_like(p["prob"].view(-1)),
        b_tensor=p["b_reference"],
        b_major="k",
        d_dtype=torch.bfloat16,
        glu_layout=glu_layout,
    )
elif operation == "gemm":
    p = make_grouped_gemm_bf16_problem()
    cudnn.grouped_gemm_wrapper_sm100(
        a_tensor=p["a"].squeeze(-1),
        padded_offsets=p["offsets"],
        alpha_tensor=p["alpha"],
        b_tensor=p["b_storage"],
        prob_tensor=p["prob"].view(-1),
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        generate_c=True,
    )
elif operation == "wgrad":
    p = make_grouped_gemm_wgrad_bf16_problem()
    cudnn.grouped_gemm_wgrad_wrapper_sm100(
        a_tensor=p["a"],
        b_tensor=p["b"],
        sfa_tensor=None,
        sfb_tensor=None,
        offsets_tensor=p["offsets"],
        output_mode="dense",
        acc_dtype=torch.float32,
        wgrad_dtype=p["output_dtype"],
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
    )
elif operation.startswith("sm90_"):
    # The SM90 kernel with the input signal, built by the private SM90 class behind its cudnn.ops function and compiled
    # for sm_90a (CUTE_DSL_ARCH) from CPU samples: the device is reported as SM90 with 132 SMs and nothing runs.
    import cutlass

    cutlass.utils.HardwareInfo.__init__ = lambda self, *args, **kwargs: None
    cutlass.utils.HardwareInfo.get_max_active_clusters = lambda self, cluster_size: 132 // cluster_size
    from cudnn.gemm.cutedsl.grouped.dglu import _bf16_api as dglu_bf16
    from cudnn.gemm.cutedsl.grouped.dglu.api import _GroupedGemmDgluSm90
    from cudnn.gemm.cutedsl.grouped.glu import _bf16_api as glu_bf16
    from cudnn.gemm.cutedsl.grouped.glu.api import _GroupedGemmGluSm90
    from cudnn.gemm.cutedsl.grouped.unfused import _bf16_api as unfused_bf16
    from cudnn.gemm.cutedsl.grouped.unfused.api import _GroupedGemmSm90

    def host_workspace(framework, nbytes, device):
        raw = torch.empty(max(int(nbytes), 1) + 128, dtype=torch.uint8)
        start = (-raw.data_ptr()) % 128
        return raw[start : start + max(int(nbytes), 1)]

    for module in (unfused_bf16, glu_bf16, dglu_bf16):
        module.get_compute_capability = lambda *args, **kwargs: (9, 0)
        module.cuda_is_available = lambda: True
        if hasattr(module, "allocate_byte_workspace"):
            module.allocate_byte_workspace = host_workspace
    m, k, n, experts = 1024, 512, 512, 4
    a, prob = torch.zeros(m, k, dtype=torch.bfloat16), torch.ones(m)
    offsets, alpha = torch.arange(1, experts + 1, dtype=torch.int32) * 256, torch.ones(experts)
    common = dict(sample_a=a, sample_padded_offsets=offsets, sample_alpha=alpha, sample_prob=prob, mma_tiler_mn=(128, 256))
    common.update(cluster_shape_mn=(2, 1), use_dynamic_sched=True, streaming_signal_capacity=m // 256)
    if operation == "sm90_gemm_signal":
        c = torch.zeros(m, n, dtype=torch.bfloat16)
        op = _GroupedGemmSm90(sample_c=c, sample_d=c.clone(), sample_b=torch.zeros(experts, n, k, dtype=torch.bfloat16), generate_c=True, **common)
    elif operation == "sm90_glu_signal":
        c, d = torch.zeros(m, 2 * n, dtype=torch.bfloat16), torch.zeros(m, n, dtype=torch.bfloat16)
        op = _GroupedGemmGluSm90(
            sample_c=c,
            sample_d=d,
            sample_sfa=None,
            sample_d_col=None,
            sample_b=torch.zeros(experts, 2 * n, k, dtype=torch.bfloat16),
            sample_sfb=None,
            sample_bias=None,
            sample_sfd_row=None,
            sample_sfd_col=None,
            sample_amax=None,
            sample_norm_const=None,
            generate_c=True,
            **common,
        )
    else:
        c, d = torch.zeros(m, 2 * n, dtype=torch.bfloat16), torch.zeros(m, 2 * n, dtype=torch.bfloat16)
        op = _GroupedGemmDgluSm90(
            sample_c=c,
            sample_d_row=d,
            sample_d_col=None,
            sample_sfa=None,
            sample_beta=torch.ones(experts),
            sample_dprob=torch.zeros(m, 1, 1),
            sample_b=torch.zeros(experts, n, k, dtype=torch.bfloat16),
            **common,
        )
    assert op.check_support()
    op.compile()
elif operation == "dglu_signal":
    # The BF16 dGLU's input signal through the wrapper, every M tile ready (the wrapper builds the kernel).
    from gemm.cutedsl import _streaming_signal_blockscaled as bs

    p = bs.make_problem("dglu_bf16", [700, 0, 256, 1])
    bs.Gemm("dglu_bf16", 4, **bs.variant_options("dglu_bf16", p, "signal"))(p)
elif operation in ("wgrad_wide_counter", "wgrad_wide_counter_pdl", "wgrad_ready_signal"):
    p = make_grouped_gemm_wgrad_bf16_problem(m=256, n=512)
    if operation == "wgrad_ready_signal":
        # The stock kernel waiting on a producer's readiness signal, at the CLC preset.
        kernel = MoEGroupedGemmWgradBF16Kernel(
            use_2cta_instrs=True, mma_tiler_mn=(256, 256), cluster_shape_mn=(2, 1), expert_cnt=p["experts"], streaming_signal_rows=256
        )
        extra = (None, torch.full((sum(p["group_k_list"]) // 256,), -1, dtype=torch.int32, device="cuda"))
    else:
        # The wide kernel claiming from a caller's scheduler_counter, as launches that split one wgrad do.
        kernel = MoEGroupedGemmWgradWideBF16Kernel(expert_cnt=p["experts"], atomic_counter_claim=True, use_pdl=operation.endswith("_pdl"))
        extra = (torch.zeros(1, dtype=torch.int32, device="cuda"),)
    workspace = torch.zeros(max(kernel.get_workspace_bytes(), 128), dtype=torch.uint8, device="cuda")

    def operand(tensor, align):
        return None if tensor is None else from_dlpack(tensor, assumed_align=align, enable_tvm_ffi=True)

    cute.compile(
        kernel,
        operand(p["a"], 16),
        operand(p["b"], 16),
        operand(p["output"], 16),
        operand(p["offsets"], 4),
        operand(workspace, 128),
        1,
        make_fake_stream(use_tvm_ffi_env_stream=False),
        None,
        *(operand(tensor, 4) for tensor in extra),
        options="--enable-tvm-ffi",
    )
else:
    glu = operation == "glu_signal"
    p = ss.make_problem([700, 0, 256, 1], 1024 if glu else 512, 512)
    kernel = ss.make_kernel(glu, 4, use_dynamic_sched=True, streaming_signal_capacity=p["rows"] // ss.ROWS_ALIGNMENT)
    ss.compile_once(kernel, p, glu, ss.new_buffers(kernel, p, glu))
print(json.dumps(found))
"""

# Named barriers each kernel reaches from warp-role branches in the unaligned form: {barrier id: participating threads}.
ROLE_BARRIERS = {
    "glu": {2: 128, 3: 160, 4: 32},
    "dglu": {2: 128, 3: 160, 4: 32},
    "gemm": {2: 128, 3: 160, 4: 32},
    "wgrad": {1: 128, 2: 160},
    # The streaming signal scheduler's batch opener adds barrier 9 on the scheduler warp.
    "gemm_signal": {2: 128, 3: 160, 4: 32, 9: 32},
    "glu_signal": {2: 128, 3: 160, 4: 32, 9: 32},
    "dglu_signal": {2: 128, 3: 160, 4: 32, 9: 32},
    # SM90, cooperative schedule: the epilogue barrier of both MMA warp groups (2) and the scheduler warp's (4), plus the
    # batch opener's 9.
    "sm90_gemm_signal": {2: 256, 4: 32, 9: 32},
    "sm90_glu_signal": {2: 256, 4: 32, 9: 32},
    "sm90_dglu_signal": {2: 256, 4: 32, 9: 32},
    "wgrad_wide_counter": {1: 256, 2: 288},
    "wgrad_wide_counter_pdl": {1: 256, 2: 288},
    # The readiness wait adds no named barrier.
    "wgrad_ready_signal": {1: 128, 2: 160},
    # The block-scaled kernels, any precision: only the TMEM-allocation wait of the MMA and epilogue warps (two sites, one in
    # wgrad_dense and wgrad_reuse). Their epilogue and scheduler barriers are aligned, see BLOCKSCALED_ALIGNED_BARRIERS.
    "blockscaled_glu": {3: 160},
    "blockscaled_dglu": {3: 160},
    "blockscaled_quant": {3: 160},
    "blockscaled_wgrad": {2: 160},
    "blockscaled_wgrad_dense": {2: 160},
    "blockscaled_wgrad_reuse": {2: 160},
}

# Role barriers of the block-scaled kernels that stay aligned: {barrier id: participating threads}.
BLOCKSCALED_ALIGNED_BARRIERS = {
    "blockscaled_glu": {2: 128, 4: 32},
    "blockscaled_dglu": {2: 128, 4: 32},
    "blockscaled_quant": {2: 128, 4: 32},
    "blockscaled_wgrad": {1: 128},
    "blockscaled_wgrad_dense": {1: 128},
    "blockscaled_wgrad_reuse": {1: 128},
}

# The module of the kernel each block-scaled operation builds for (sm_100a, sm_107a).
BLOCKSCALED_KERNELS = {
    "blockscaled_glu": ("moe_blockscaled_grouped_gemm_glu_bias", "moe_blockscaled_grouped_gemm_glu_rubin"),
    "blockscaled_dglu": ("moe_blockscaled_grouped_gemm_dglu_dbias", "moe_blockscaled_grouped_gemm_dglu_rubin"),
    "blockscaled_quant": ("grouped_gemm_quant", "moe_blockscaled_grouped_gemm_quant_rubin"),
    "blockscaled_wgrad": ("moe_blockscaled_grouped_gemm_wgrad", "moe_blockscaled_grouped_gemm_wgrad_rubin"),
    "blockscaled_wgrad_dense": ("moe_blockscaled_grouped_gemm_wgrad_dense", "moe_blockscaled_grouped_gemm_wgrad_dense_rubin"),
    "blockscaled_wgrad_reuse": ("moe_blockscaled_grouped_gemm_wgrad_reuse", "moe_blockscaled_grouped_gemm_wgrad_reuse_rubin"),
}


def role_barrier_pairs(operands):
    """Every distinct (barrier id, participating threads) pair of the ``barrier.sync id, threads`` operand strings."""
    return {tuple(int(value) for value in operand.split(",")) for operand in operands}


def test_role_barrier_pairs_keep_every_count():
    """Two participant counts on one barrier id are both kept, so they cannot pass for the expected pair."""
    expected = set(ROLE_BARRIERS["glu"].items())
    assert role_barrier_pairs(["2,128", "3,160", "4,32"]) == expected
    assert role_barrier_pairs(["2,128", "3,128", "3,160", "4,32"]) != expected
    assert role_barrier_pairs(["2,128", "3,160", "4,32", "4,64"]) != expected


@pytest.mark.parametrize(
    "operation, glu_layout, arch",
    [
        pytest.param(operation, glu_layout, None, id=f"{operation}-{glu_layout}")
        for operation, glu_layout in [("glu", "interleaved_32"), ("glu", "gate_then_up"), ("dglu", "interleaved_32"), ("dglu", "gate_then_up")]
        + [
            (operation, "interleaved_32")
            for operation in (
                "gemm",
                "wgrad",
                "gemm_signal",
                "glu_signal",
                "dglu_signal",
                "sm90_gemm_signal",
                "sm90_glu_signal",
                "sm90_dglu_signal",
                "wgrad_wide_counter",
                "wgrad_wide_counter_pdl",
                "wgrad_ready_signal",
            )
        ]
    ]
    + [
        pytest.param(f"{operation}_{precision}", "interleaved_32", arch, id=f"{operation}_{precision}-{arch}")
        for operation, precisions in (
            ("blockscaled_glu", ("mxfp8", "nvfp4")),
            ("blockscaled_dglu", ("mxfp8", "nvfp4")),
            ("blockscaled_quant", ("mxfp8", "nvfp4")),
            ("blockscaled_wgrad", ("mxfp8",)),
            ("blockscaled_wgrad_dense", ("mxfp8",)),
            ("blockscaled_wgrad_reuse", ("mxfp8",)),
        )
        for precision in precisions
        for arch in ("sm_100a", "sm_107a")
    ],
)
def test_warp_role_barriers_are_subset_barriers(operation, glu_layout, arch, tmp_path):
    """A named barrier reached from a warp-role branch is the unaligned ``barrier.sync``; the aligned ``bar.sync``
    appears only for the whole CTA and, in the block-scaled kernels, for the epilogue and scheduler barriers.

    Compiled in a fresh process, so no cache skips the compile. The block-scaled kernels are compiled for ``arch``
    (sm_107a builds the SM107 kernels) and not launched."""
    import json
    import os
    import subprocess
    import sys

    from cudnn.frost.buffers import cutedsl_arch_requirement_error

    env = dict(
        os.environ,
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="1",
        CUTE_DSL_DISABLE_FILE_CACHING="1",
        CUTE_DSL_KEEP_PTX="1",
        CUTE_DSL_DUMP_DIR=str(tmp_path),
        PYTHONPATH=os.pathsep.join(sys.path),
    )
    if operation.startswith("sm90_"):
        env.update(CUTE_DSL_ARCH="sm_90a", CUDA_VISIBLE_DEVICES="")
    kind = operation
    if arch is not None:
        if arch == "sm_107a" and cutedsl_arch_requirement_error((10, 7)):
            pytest.skip(cutedsl_arch_requirement_error((10, 7)))
        env["CUTE_DSL_ARCH"] = arch
        kind = operation.rsplit("_", 1)[0]
    proc = subprocess.run([sys.executable, "-c", BARRIER_PROBE, operation, glu_layout], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-4000:]
    found = json.loads(proc.stdout.strip().splitlines()[-1])
    cta_threads = found["cta_threads"]
    expected = ROLE_BARRIERS[kind]
    aligned_role = {f"{bar},{count}" for bar, count in BLOCKSCALED_ALIGNED_BARRIERS.get(kind, {}).items()}
    assert all(operands.split(",")[1:] in ([], [str(cta_threads)]) or operands in aligned_role for operands in found["aligned"]), found
    assert aligned_role <= set(found["aligned"]), found
    assert role_barrier_pairs(found["unaligned"]) == set(expected.items()), found
    if arch is not None:
        assert found["kernel"] == BLOCKSCALED_KERNELS[kind][arch == "sm_107a"], found
