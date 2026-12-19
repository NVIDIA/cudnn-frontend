# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Canonical NVFP4 SwiGLU + nonquant Hadamard forward qualification.

The API exposes pre-RHT D and pre/post-RHT amax; it has no backward entry point.
"""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_replays
from gemm.cutedsl.test_grouped_gemm_glu_branch_layout import (
    canonicalize_c,
    make_problem,
    pack_scales,
    physical_outputs,
    select_experts,
    snapshot_inputs,
    unpack_fp4,
)


@pytest.fixture(autouse=True)
def require_canonical_glu_device():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("Canonical GLU branches require SM100/103/107")


def prepare(problem, *, layout="gate_then_up", discrete=False, tmem=False):
    options, b, sb, _, _ = problem
    args = {name: value for name, value in options.items() if name not in ("norm_const_tensor", "generate_c")}
    if layout == "interleaved_32":
        n = b.shape[1]
        order = torch.arange(n, device=b.device).view(2, n // 64, 32).permute(1, 0, 2).reshape(-1)
        b = b.view(torch.uint8).index_select(1, order).view(b.dtype)
        sb = sb.view(torch.uint8).index_select(1, order).view(sb.dtype)
        if args["bias_tensor"] is not None:
            args["bias_tensor"] = args["bias_tensor"].t().index_select(1, order).t()
    scales = pack_scales(sb)
    owners = (b, scales)
    if discrete:
        args.update(
            b_ptrs=torch.tensor([b[i].data_ptr() for i in range(b.shape[0])], device="cuda", dtype=torch.int64),
            sfb_ptrs=torch.tensor([scales.data_ptr() + i * scales.numel() // b.shape[0] for i in range(b.shape[0])], device="cuda", dtype=torch.int64),
            n=b.shape[1],
            b_dtype=b.dtype,
        )
    else:
        args.update(b_tensor=b, sfb_tensor=scales)
    args.update(glu_layout=layout, mma_tiler_mn=(256, 256), cluster_shape_mn=(2, 1), use_tmem_post_rht_amax=tmem, use_dynamic_sched=True)
    return args, owners


def invoke(args):
    from cudnn import grouped_gemm_glu_hadamard_wrapper_sm100

    return dict(grouped_gemm_glu_hadamard_wrapper_sm100(**args))


def reference(problem, actual):
    options, b, sb, sa, counts = problem
    k = options["a_tensor"].shape[1] * 2
    a_deq = unpack_fp4(options["a_tensor"]) * sa[0].float().repeat_interleave(16, dim=1)[:, :k]
    b_deq = unpack_fp4(b) * sb.float().repeat_interleave(16, dim=2)[:, :, :k]
    h = torch.ones((1, 1), dtype=torch.float32, device=b.device)
    for _ in range(4):
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    f, start = b.shape[1] // 2, 0
    for expert, count in enumerate(counts):
        end = start + count
        if count:
            pre = (a_deq[start:end].double() @ b_deq[expert].double().t()) * options["alpha_tensor"][expert].double()
            if options["bias_tensor"] is not None:
                pre += options["bias_tensor"][:, expert].double()
            out = torch.nn.functional.silu(pre[:, :f]) * pre[:, f:]
            if options["prob_tensor"] is not None:
                out *= options["prob_tensor"][start:end, None]
            torch.testing.assert_close(actual["c_tensor"][start:end].float(), pre.float(), rtol=0.01, atol=0.005)
            torch.testing.assert_close(actual["d_tensor"][start:end].float(), out.float(), rtol=0.015, atol=0.005)
            torch.testing.assert_close(actual["amax_tensor"][expert, 0], actual["d_tensor"][start:end].abs().max().float(), rtol=0, atol=0)
            # The NVFP4 consumer rounds both stored D and its 16-token RHT to BF16.
            stored_d = actual["d_tensor"][start:end].float().t().contiguous().view(f, count // 16, 16)
            rht_amax = ((stored_d @ h) * 0.25).to(torch.bfloat16).float().abs().max()
            torch.testing.assert_close(actual["post_rht_amax_tensor"][expert, 0], rht_amax, rtol=1e-4, atol=1e-4)
        else:
            assert actual["amax_tensor"][expert, 0] == 0
            assert actual["post_rht_amax_tensor"][expert, 0] == 0
        start = end


@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@pytest.mark.parametrize("tmem", [False, True], ids=["smem_rht", "tmem_rht"])
@pytest.mark.parametrize("f,k", [(128, 512), (1024, 4096)])
@pytest.mark.L0
def test_hadamard_canonical_reference_legacy_replay(discrete, tmem, f, k):
    problem = make_problem(f=f, k=k, precision="nvfp4")
    original = snapshot_inputs(problem)
    args, owners = prepare(problem, discrete=discrete, tmem=tmem)
    old_args, old_owners = prepare(problem, layout="interleaved_32", discrete=discrete, tmem=tmem)
    expected = invoke(old_args)
    expected["c_tensor"] = canonicalize_c(expected["c_tensor"])
    if discrete and tmem:
        # The old option remains available; canonical rejects this compiler
        # combination before launch instead of substituting another RHT path.
        reference(problem, expected)
        with pytest.raises(NotImplementedError, match="discrete weights and use_tmem_post_rht_amax=True"):
            invoke(args)
        assert_bitwise(snapshot_inputs(problem), original, "input bytes")
        return
    actual = invoke(args)
    assert_bitwise(actual, expected)
    reference(problem, actual)
    assert_replays(lambda: invoke(args), repeats=3)
    assert_bitwise(snapshot_inputs(problem), original, "input bytes")


@pytest.mark.L0
def test_hadamard_canonical_no_bias():
    problem = make_problem(f=128, counts=(256,), precision="nvfp4")
    problem[0]["bias_tensor"] = None
    args, owners = prepare(problem, discrete=True)
    old_args, old_owners = prepare(problem, layout="interleaved_32", discrete=True)
    expected = invoke(old_args)
    expected["c_tensor"] = canonicalize_c(expected["c_tensor"])
    actual = invoke(args)
    assert_bitwise(actual, expected)
    reference(problem, actual)


@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@pytest.mark.L0
def test_hadamard_canonical_changed_graph_inputs(discrete):
    problem = make_problem(f=128, counts=(256, 0, 256), precision="nvfp4")
    args, owners = prepare(problem, discrete=discrete)
    invoke(args)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            captured = invoke(args)
        for name, tensor in (("A", args["a_tensor"]), ("SFA", args["sfa_tensor"]), ("B", owners[0]), ("SFB", owners[1])):
            tensor.view(torch.uint8).bitwise_xor_(1)
            expected = invoke(args)
            graph.replay()
            torch.cuda.synchronize()
            assert_bitwise(captured, expected, "changed graph " + name)
        for value in (0.75, 0.25, 0.75):
            args["prob_tensor"].fill_(value)
            graph.replay()
            saved = {name: tensor.clone() for name, tensor in captured.items()}
            assert_bitwise(saved, invoke(args), "changed graph probabilities")
    finally:
        graph.reset()


@pytest.mark.L0
def test_hadamard_canonical_expert_batch_invariance():
    problem = make_problem(f=128, counts=(256, 512, 768, 256), precision="nvfp4")
    original = snapshot_inputs(problem)
    args, owners = prepare(problem)
    packed = invoke(args)
    for selected in ((2,), (3, 0, 2), (1, 0, 1, 3)):
        selected_problem = select_experts(problem, selected)
        selected_args, selected_owners = prepare(selected_problem)
        result = invoke(selected_args)
        start = 0
        for position, expert in enumerate(selected):
            count = problem[4][expert]
            original_start = sum(problem[4][:expert])
            for name in ("c_tensor", "d_tensor"):
                assert_bitwise({name: result[name][start : start + count]}, {name: packed[name][original_start : original_start + count]})
            for name in ("amax_tensor", "post_rht_amax_tensor"):
                assert_bitwise({name: result[name][position]}, {name: packed[name][expert]})
            start += count
    # A different neighboring expert must not alter the retained expert's bytes.
    changed_problem = select_experts(problem, (0, 1))
    changed_problem[0]["a_tensor"][256:].view(torch.uint8).zero_()
    changed_args, changed_owners = prepare(changed_problem)
    changed = invoke(changed_args)
    for name in ("c_tensor", "d_tensor"):
        assert_bitwise({name: changed[name][:256]}, {name: packed[name][:256]})
    for name in ("amax_tensor", "post_rht_amax_tensor"):
        assert_bitwise({name: changed[name][0]}, {name: packed[name][0]})
    assert_bitwise(snapshot_inputs(problem), original, "input bytes")


@pytest.mark.L0
def test_hadamard_canonical_reference_and_replay():
    problem = make_problem(f=128, k=512, counts=(256,), precision="nvfp4")
    args, owners = prepare(problem)
    reference(problem, invoke(args))
    assert_replays(lambda: invoke(args), repeats=4)


def check_interleave128_case(f, k, discrete, tmem, bias=True, prob=True):
    problem = make_problem(f=f, k=k, counts=(256, 0, 768), precision="nvfp4")
    if not bias:
        problem[0]["bias_tensor"] = None
    if not prob:
        problem[0]["prob_tensor"].fill_(1.0)
    original = snapshot_inputs(problem)
    args, owners = prepare(problem, discrete=discrete, tmem=tmem)
    actual = invoke(args)
    reference(problem, actual)
    old_args, old_owners = prepare(problem, layout="interleaved_32", discrete=discrete, tmem=tmem)
    expected = invoke(old_args)
    expected["c_tensor"] = canonicalize_c(expected["c_tensor"])
    assert_bitwise(actual, expected, "interleave128 K tail")
    assert_replays(lambda: invoke(args), repeats=3)
    assert_bitwise(snapshot_inputs(problem), original, "interleave128 input bytes")


@pytest.mark.L0
@pytest.mark.parametrize("f,k,discrete,tmem", [(128, 544, False, True), (384, 544, True, False)])
def test_hadamard_interleave128_boundaries(f, k, discrete, tmem):
    check_interleave128_case(f, k, discrete, tmem)


@pytest.mark.L1
@pytest.mark.parametrize("f,k", [(128, 544), (256, 576), (384, 1056)])
@pytest.mark.parametrize("discrete,tmem", [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize("bias,prob", [(True, True), (False, False)])
def test_hadamard_interleave128_feature_matrix(f, k, discrete, tmem, bias, prob):
    check_interleave128_case(f, k, discrete, tmem, bias, prob)


@pytest.mark.L0
@pytest.mark.parametrize("discrete,tmem", [(False, True), (True, False)])
def test_hadamard_interleave128_warm_stress(monkeypatch, discrete, tmem):
    """Warm stress of the canonical GLU + Hadamard kernel (interleave128) over its refilled input stages.

    Any differing byte fails. The warm-stress calibration control (the unsafe twin ring of ``stress_validation``) is not
    launched in this suite, so by ``assert_warm_stress``'s rule a clean run reports a skip (a coverage gap), not a pass."""
    import cutlass
    from warm_stress import StressCase, Validation, assert_warm_stress

    monkeypatch.delenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", raising=False)
    problem = make_problem(f=1024, k=4096, counts=(4096, 0, 8192), precision="nvfp4")
    args, owners = prepare(problem, discrete=discrete, tmem=tmem)
    actual = invoke(args)
    reference(problem, actual)
    old_args, old_owners = prepare(problem, layout="interleaved_32", discrete=discrete, tmem=tmem)
    expected = invoke(old_args)
    expected["c_tensor"] = canonicalize_c(expected["c_tensor"])
    assert_bitwise(actual, expected, "warm-shape legacy32")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            captured = invoke(args)
        outputs = physical_outputs(captured)
        clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(2)
        assert_warm_stress(
            StressCase(
                f"canonical GLU Hadamard interleave128 discrete={discrete} tmem={tmem} M=[4096,0,8192] F=1024 K=4096",
                launch=graph.replay,
                outputs=outputs,
                thread_blocks=2 * clusters,
                refills_per_launch=1,
            ),
            validation=Validation(False, "the calibration control is not run in this suite"),
        )
    finally:
        graph.reset()
