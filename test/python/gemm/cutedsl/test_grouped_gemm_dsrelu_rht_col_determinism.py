# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Repeatability, neighbor isolation and stage-reuse stress of the dSReLU kernel's fused colwise RHT NVFP4 quantization.

The fused path adds four RHT warps (and, with ``generate_rht_amax``, four amax warps) that read the BF16 activation tile the
activation warps stage in shared memory, so the cases here cover what a shared-memory stage hand-off can break: byte-identical
replays under scheduling pressure, expert outputs that do not depend on the data of their neighbors, and a warm stress on a
shape that refills the stage many times within one launch (``python/cudnn/AGENTS.md`` Rule 11).
"""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_replays
from gemm.cutedsl.test_grouped_gemm_dsrelu_rht_col import N, _build
from gemm.cutedsl.test_grouped_gemm_glu_hadamard_quant import _check_colwise_rht, _rht_ref
from test_utils import torch_fork_set_rng

pytestmark = pytest.mark.L0

# Names of the tensors one fused call returns that the kernel writes (dprob through the fixed-order reduction of deterministic=True).
# ``amax_tensor`` is the pre-transform amax the BF16 wrapper path returns next to the fused outputs; like ``rht_amax_tensor`` it keeps its
# ``-inf`` initialization for an empty expert and nowhere else.
OUTPUTS = ("d_row_tensor", "dprob_tensor", "amax_tensor", "rht_col_tensor", "sfrht_col_tensor", "rht_amax_tensor")
INF_SENTINELS = {"amax_tensor": -torch.inf, "rht_amax_tensor": -torch.inf}


@pytest.fixture(autouse=True)
def require_supported_arch():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("dSReLU grouped GEMM needs SM100/SM103")


def _stream():
    """The launch stream at the time of the call: under a graph capture it is the capture stream."""
    from cuda.bindings import driver as cuda

    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _problem(group_m_list):
    """Inputs, the independent post-RHT reference of the recomputed activation and the global encode scale."""
    from cudnn import grouped_gemm_dsrelu_wrapper_sm100

    inputs, _ = _build(group_m_list)
    tensor_m = inputs["tensor_m"]
    common = dict(
        a_tensor=inputs["a_tensor"],
        b_tensor=inputs["b_tensor"],
        c_tensor=inputs["c_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        prob_tensor=inputs["prob_tensor"],
        acc_dtype=torch.float32,
        d_dtype=torch.bfloat16,
        mma_tiler_mn=(256, 256),
        tanh_clamp_scale=16.0,
        deterministic=True,
    )
    unfused = grouped_gemm_dsrelu_wrapper_sm100(**common, current_stream=_stream())
    torch.cuda.synchronize()
    rht_ref = _rht_ref(unfused["d_srelu_tensor"].view(tensor_m, N, 1), rowwise=False).cpu()
    norm_const = 2688.0 / rht_ref.float().abs().max().item()
    return dict(
        inputs=inputs,
        common=common,
        tensor_m=tensor_m,
        group_m_list=list(group_m_list),
        padded=list(inputs["aligned_group_m_list"]),
        rht_ref=rht_ref,
        norm_const=norm_const,
        norm=torch.tensor([norm_const], dtype=torch.float32, device="cuda"),
    )


def _invoke(problem, **extra):
    from cudnn import grouped_gemm_dsrelu_wrapper_sm100

    out = grouped_gemm_dsrelu_wrapper_sm100(
        **problem["common"], rht_norm_const_tensor=problem["norm"], generate_rht_amax=True, current_stream=_stream(), **extra
    )
    torch.cuda.synchronize()
    return out


def _bytes(out):
    """The written tensors, FP4 data and E4M3 scales as raw bytes (the finite check of the snapshot has no FP4 dtype)."""
    return {name: out[name].view(torch.uint8) if out[name].dtype in (torch.float4_e2m1fn_x2, torch.float8_e4m3fn) else out[name] for name in OUTPUTS}


def _check_reference(problem, out):
    _check_colwise_rht(
        problem["inputs"],
        {
            "rht_rowwise_tensor": None,
            "sfrht_rowwise_tensor": None,
            "rht_colwise_tensor": out["rht_col_tensor"],
            "sfrht_colwise_tensor": out["sfrht_col_tensor"],
        },
        problem["rht_ref"],
        problem["norm_const"],
        None,
    )


@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
@pytest.mark.parametrize("group_m_list", [[512, 768], [300, 1000, 17, 0, 256]], ids=["aligned", "ragged_with_empty_expert"])
def test_fused_rht_col_replays_bitwise(group_m_list, dynamic):
    """Fresh outputs, scheduling pressure from a concurrent stream, byte-identical results; inputs untouched."""
    problem = _problem(group_m_list)
    original = {k: v.clone() for k, v in problem["inputs"].items() if isinstance(v, torch.Tensor) and v.dtype != torch.float4_e2m1fn_x2}
    original_bytes = {k: v.view(torch.uint8).clone() for k, v in problem["inputs"].items() if isinstance(v, torch.Tensor) and v.dtype == torch.float4_e2m1fn_x2}
    replayed = assert_replays(lambda: _bytes(_invoke(problem, use_dynamic_sched=dynamic)), repeats=4, allowed_inf=INF_SENTINELS)
    # the replayed bytes are also right: an independent decode of the data and scales, and the amax of every nonempty expert
    out = _invoke(problem, use_dynamic_sched=dynamic)
    assert_bitwise(_bytes(out), replayed, "reference run")
    _check_reference(problem, out)
    # both amax outputs keep -inf for the empty experts and are finite for every other one (the allowance above is per tensor, this is per expert)
    empty = torch.tensor([m == 0 for m in problem["padded"]], device="cuda")
    for name in ("amax_tensor", "rht_amax_tensor"):
        assert torch.equal(torch.isinf(out[name].view(-1)), empty), f"{name}: -inf is only valid for the empty experts, got {out[name].view(-1).tolist()}"
    for k, v in original.items():
        assert_bitwise({k: problem["inputs"][k]}, {k: v}, "input bytes")
    for k, v in original_bytes.items():
        assert_bitwise({k: problem["inputs"][k].view(torch.uint8)}, {k: v}, "input bytes")


@torch_fork_set_rng(seed=0)
def test_fused_rht_col_expert_ignores_neighbor_data():
    """Rewriting the activations, C operand and probabilities of the neighbors leaves one expert's outputs byte-identical.

    The global encode scale and the weights stay fixed; only the neighbors' rows change. Packing an expert alone, reordering and
    duplicating experts are not covered (the support page lists batch invariance as unverified).
    """
    group_m_list = [300, 520, 17]
    problem = _problem(group_m_list)
    inputs, padded = problem["inputs"], problem["padded"]
    target = 1
    starts = [sum(padded[:e]) for e in range(len(padded))]

    def expert_slices(out, e):
        lo, hi = starts[e], starts[e] + padded[e]
        return {
            "d_row": out["d_row_tensor"][lo:hi],
            "dprob": out["dprob_tensor"][lo:hi],
            "amax": out["amax_tensor"][e],
            "rht_col": out["rht_col_tensor"].view(torch.uint8)[N * lo // 2 : N * hi // 2],
            "sfrht_col": out["sfrht_col_tensor"].view(torch.uint8)[N * lo // 16 : N * hi // 16],
            "rht_amax": out["rht_amax_tensor"][e],
        }

    first = _invoke(problem)
    before = {e: {k: v.clone() for k, v in expert_slices(first, e).items()} for e in range(len(padded))}

    generator = torch.Generator(device="cuda").manual_seed(1234)
    for e in range(len(padded)):
        if e == target:
            continue
        lo, hi = starts[e], starts[e] + padded[e]
        inputs["a_tensor"].view(torch.uint8)[lo:hi] = torch.randint(
            0, 256, inputs["a_tensor"].view(torch.uint8)[lo:hi].shape, dtype=torch.uint8, device="cuda", generator=generator
        )
        inputs["c_tensor"][lo:hi] = torch.randn(inputs["c_tensor"][lo:hi].shape, dtype=torch.float32, device="cuda", generator=generator).to(
            inputs["c_tensor"].dtype
        )
        inputs["prob_tensor"][lo:hi] = 0.5 + 1.5 * torch.rand(inputs["prob_tensor"][lo:hi].shape, dtype=torch.float32, device="cuda", generator=generator)
    second = _invoke(problem)
    after = {e: expert_slices(second, e) for e in range(len(padded))}

    assert_bitwise(after[target], before[target], f"expert {target} after its neighbors changed")
    for e in range(len(padded)):
        if e != target:
            assert not torch.equal(after[e]["d_row"], before[e]["d_row"]), f"expert {e}: the rewritten neighbor data did not reach its dgrad output"
            assert not torch.equal(after[e]["rht_col"], before[e]["rht_col"]), f"expert {e}: the rewritten neighbor data did not reach its quantized operand"


@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize("amax", [False, True], ids=["rht", "rht_amax"])
def test_fused_rht_col_warm_stress(monkeypatch, amax):
    """Warm and poisoned back-to-back launches of the graph-captured wrapper, every output byte compared after every launch.

    The two D stages the epilogue warps hand to the RHT (and amax) warps are refilled every subtile; this shape runs several
    256-wide tiles per persistent CTA. A pass is a rate bound for this shape on this GPU (``warm_stress.py``), not a proof: the
    proof of the stage order is the disassembly of the kernel (Rule 11).
    """
    import cutlass
    from warm_stress import StressCase, assert_warm_stress

    monkeypatch.delenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", raising=False)
    problem = _problem([4096, 0, 8192])
    names = OUTPUTS if amax else tuple(n for n in OUTPUTS if n != "rht_amax_tensor")

    def launch():
        from cudnn import grouped_gemm_dsrelu_wrapper_sm100

        return grouped_gemm_dsrelu_wrapper_sm100(**problem["common"], rht_norm_const_tensor=problem["norm"], generate_rht_amax=amax, current_stream=_stream())

    actual = launch()
    torch.cuda.synchronize()
    _check_reference(problem, actual)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            captured = launch()
        clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(2)
        report = assert_warm_stress(
            StressCase(
                f"dSReLU fused RHT colwise quant M=[4096,0,8192] N={N} amax={amax}",
                launch=graph.replay,
                outputs={
                    name: (captured[name].view(torch.uint8) if captured[name].dtype in (torch.float4_e2m1fn_x2, torch.float8_e4m3fn) else captured[name])
                    for name in names
                },
                thread_blocks=2 * clusters,
                refills_per_launch=7,  # eight 32-column subtiles per 256-wide tile reuse the two D stages
            )
        )
        print(report.text())
    finally:
        graph.reset()
