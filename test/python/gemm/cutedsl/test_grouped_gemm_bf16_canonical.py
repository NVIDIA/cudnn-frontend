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


@pytest.fixture(autouse=True)
def require_sm100():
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


TMEM_ALLOC_PROBE = """
import collections
import json
import re
import sys

import cutlass.cute as cute
import torch

import cudnn
from gemm.cutedsl.test_grouped_gemm_dglu_bf16_utils import make_grouped_gemm_dglu_bf16_problem
from gemm.cutedsl.test_grouped_gemm_glu_bf16_utils import make_grouped_gemm_glu_bf16_problem

operation, glu_layout = sys.argv[1:]
barriers = collections.Counter()
compile_ = cute.compile


def count_barriers(*args, **kwargs):
    compiled = compile_(*args, **kwargs)
    barriers.update(" ".join(found) for found in re.findall(r"^\\s*(bar\\.sync|barrier\\.sync)\\s+(\\d+, \\d+);", compiled.__ptx__, re.M))
    return compiled


cute.compile = count_barriers
if operation == "glu":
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
else:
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
print(json.dumps(barriers))
"""


@pytest.mark.parametrize("glu_layout", ["interleaved_32", "gate_then_up"])
@pytest.mark.parametrize("operation", ["glu", "dglu"])
def test_tmem_alloc_wait_is_a_subset_barrier(operation, glu_layout, tmp_path):
    """The MMA and epilogue warps wait for the TMEM allocation at two different statements, so that named barrier
    (id 3, 160 threads) is the unaligned ``barrier.sync``, never ``bar.sync``.

    Compiled in a fresh process, so no cache skips the compile."""
    import json
    import os
    import subprocess
    import sys

    env = dict(
        os.environ,
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="1",
        CUTE_DSL_DISABLE_FILE_CACHING="1",
        CUTE_DSL_KEEP_PTX="1",
        CUTE_DSL_DUMP_DIR=str(tmp_path),
        PYTHONPATH=os.pathsep.join(sys.path),
    )
    proc = subprocess.run([sys.executable, "-c", TMEM_ALLOC_PROBE, operation, glu_layout], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-4000:]
    barriers = json.loads(proc.stdout.strip().splitlines()[-1])
    assert barriers.get("barrier.sync 3, 160") == 2 and "bar.sync 3, 160" not in barriers, barriers
