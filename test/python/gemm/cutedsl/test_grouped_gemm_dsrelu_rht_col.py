# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the dSReLU backward kernel's fused colwise RHT + NVFP4 quantization of the recomputed activation.

The kernel recomputes the weighted squared-ReLU activation (the FC2 wgrad operand) next to the FC2 dgrad. With
``sample_rht_col`` it also applies the 16-token Hadamard transform to it and quantizes to NVFP4 in the epilogue, writing
the flat per-expert data / swizzled-scale layout the wgrad kernel consumes, so the BF16 activation never reaches gmem.
A consumer such as TE's NVFP4 recipe randomizes the transform with a sign mask and gives every expert its own global encode scale;
``TE_SIGN_MASK`` and ``_per_expert_norms`` reproduce that configuration.
"""

import pytest
import torch

from gemm.cutedsl.test_grouped_gemm_dsrelu_utils import (
    allocate_grouped_gemm_dsrelu_tensors,
    allocate_grouped_gemm_input_tensors,
)
from gemm.cutedsl.test_grouped_gemm_glu_hadamard_quant import _check_colwise_rht, _rht_ref
from test_utils import torch_fork_set_rng

N = 768  # three 256-wide MMA tiles
K = 512
# TE's default NVFP4 wgrad sign mask (bit i set: token i of each 16-token block is negated before the Hadamard transform)
TE_SIGN_MASK = 0xD7E8

# The wrapper's result, in unpacking order: nine fields with or without the fusion's outputs appended after them.
_DEFAULT_KEYS = (
    "d_row_tensor",
    "d_col_tensor",
    "d_srelu_tensor",
    "dprob_tensor",
    "dbias_tensor",
    "amax_tensor",
    "sfd_row_tensor",
    "sfd_col_tensor",
    "sfd_col_d_srelu_tensor",
)
_FUSED_KEYS = _DEFAULT_KEYS + ("rht_col_tensor", "sfrht_col_tensor", "rht_amax_tensor")


def _build(group_m_list, n=N):
    ab, sf_dtype = torch.float4_e2m1fn_x2, torch.float8_e4m3fn
    inputs = allocate_grouped_gemm_input_tensors(
        n=n, k=K, l=len(group_m_list), group_m_list=group_m_list, ab_dtype=ab, b_major="k", sf_dtype=sf_dtype, sf_vec_size=16, m_aligned=256
    )
    inputs, outputs = allocate_grouped_gemm_dsrelu_tensors(
        tensor_m=inputs["tensor_m"],
        n=n,
        l=len(group_m_list),
        ab_dtype=ab,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        cd_major="n",
        sf_dtype=sf_dtype,
        sf_vec_size=16,
        input_tensors=inputs,
    )
    return inputs, outputs


def _rht_buffers(tensor_m, n, experts, norm_const=1.0, amax=False):
    """The fused outputs for a ``tensor_m`` x ``n`` call: flat NVFP4 data, flat E4M3 scales, the global encode scale of each expert (and the amax)."""
    rht = dict(
        rht_col=torch.empty_strided((tensor_m * n // 2,), (1,), dtype=torch.float4_e2m1fn_x2, device="cuda"),
        sfrht_col=torch.empty_strided((tensor_m * n // 16,), (1,), dtype=torch.float8_e4m3fn, device="cuda"),
        norm=torch.full((experts,), norm_const, dtype=torch.float32, device="cuda"),
    )
    if amax:
        rht["amax"] = torch.full((experts, 1), float("-inf"), dtype=torch.float32, device="cuda")
    return rht


def _signed_rht_ref(act, sign_mask):
    """``_rht_ref`` of the randomized transform: token ``i`` of every 16-token block negated (bit ``i`` of ``sign_mask``) before H16."""
    signs = torch.tensor([-1.0 if (sign_mask >> i) & 1 else 1.0 for i in range(16)], dtype=act.dtype, device=act.device)
    return _rht_ref(act * signs.repeat(act.shape[0] // 16).view(-1, 1, 1), rowwise=False)


def _per_expert_norms(inputs, rht_ref):
    """One global encode scale per expert, ``2688 / post-RHT amax`` over its padded rows; 1.0 for an empty or all-zero expert."""
    norms, start = [], 0
    for padded_m in inputs["aligned_group_m_list"]:
        amax = rht_ref[start : start + padded_m].float().abs().max().item() if padded_m else 0.0
        norms.append(2688.0 / amax if amax > 0 else 1.0)
        start += padded_m
    return norms


def _check_rht_per_expert(inputs, rht_col, sfrht_col, rht_ref, norms):
    """``_check_colwise_rht`` with one global encode scale per expert: each expert's slice of the flat buffers on its own."""
    n = rht_ref.shape[1]
    data, scales = rht_col.view(torch.uint8), sfrht_col.view(torch.uint8)
    start = 0
    for e, padded_m in enumerate(inputs["aligned_group_m_list"]):
        end = start + padded_m
        if padded_m:
            _check_colwise_rht(
                {"aligned_group_m_list": [padded_m]},
                {
                    "rht_rowwise_tensor": None,
                    "sfrht_rowwise_tensor": None,
                    "rht_colwise_tensor": data[n * start // 2 : n * end // 2],
                    "sfrht_colwise_tensor": scales[n * start // 16 : n * end // 16].view(torch.float8_e4m3fn),
                },
                rht_ref[start:end],
                norms[e],
                None,
            )
        start = end


def _make_api(inputs, outputs, clamp_scale, rht, cluster_shape_mn=None, **extra):
    """The op, constructed only: ``check_support`` and ``compile`` are the caller's."""
    from cudnn import GroupedGemmDsreluSm100

    kw = {}
    if rht is not None:
        kw = dict(sample_rht_col=rht["rht_col"], sample_sfrht_col=rht["sfrht_col"], sample_rht_norm_const=rht["norm"], sample_rht_amax=rht.get("amax"))
    return GroupedGemmDsreluSm100(
        sample_a=inputs["a_tensor"],
        sample_b=inputs["b_tensor"],
        sample_c=inputs["c_tensor"],
        sample_d_row=outputs["d_row_tensor"],
        sample_d_col=outputs["d_row_tensor"],  # not written for BF16 D
        sample_d_srelu=None if rht is not None else outputs["d_srelu_tensor"],
        sample_sfa=inputs["sfa_tensor"],
        sample_sfb=inputs["sfb_tensor"],
        sample_padded_offsets=inputs["padded_offsets_tensor"],
        sample_alpha=inputs["alpha_tensor"],
        sample_prob=inputs["prob_tensor"],
        sample_dprob=outputs["dprob_tensor"],
        sample_amax=outputs.get("amax_tensor"),
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=16,
        tanh_clamp_scale=clamp_scale,
        **kw,
        **extra,
    )


def _api(inputs, outputs, clamp_scale, rht, cluster_shape_mn=None, **extra):
    api = _make_api(inputs, outputs, clamp_scale, rht, cluster_shape_mn, **extra)
    assert api.check_support()
    api.compile()
    return api


def _run(api, inputs, outputs, rht):

    kw = {}
    if rht is not None:
        kw = dict(rht_col_tensor=rht["rht_col"], sfrht_col_tensor=rht["sfrht_col"], rht_norm_const_tensor=rht["norm"], rht_amax_tensor=rht.get("amax"))
    outputs["dprob_tensor"].zero_()
    api.execute(
        a_tensor=inputs["a_tensor"],
        b_tensor=inputs["b_tensor"],
        c_tensor=inputs["c_tensor"],
        d_row_tensor=outputs["d_row_tensor"],
        d_col_tensor=outputs["d_row_tensor"],
        d_srelu_tensor=None if rht is not None else outputs["d_srelu_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        prob_tensor=inputs["prob_tensor"],
        dprob_tensor=outputs["dprob_tensor"],
        amax_tensor=outputs.get("amax_tensor"),
        current_stream=_stream(),
        **kw,
    )
    torch.cuda.synchronize()


def _require_sm10x():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("dSReLU grouped GEMM needs SM100/SM103")


def _stream():
    """The launch stream at the time of the call: under a graph capture it is the capture stream."""
    from cuda.bindings import driver as cuda

    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _wrapper_args(inputs, **extra):
    """Dense-weight wrapper arguments shared by the calls here (TE's clamp scale); ``current_stream`` is the caller's."""
    return dict(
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
        **extra,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize("clamp_scale", [None, 16.0], ids=["unclamped", "tanh16"])
@pytest.mark.parametrize(
    "group_m_list",
    [[512, 768], [300, 1000, 17, 0, 256]],
    ids=["aligned", "ragged_with_empty_expert"],
)
def test_dsrelu_fused_rht_col_quant(group_m_list, clamp_scale):
    _require_sm10x()
    try:
        from cudnn import GroupedGemmDsreluSm100  # noqa: F401
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    inputs, outputs = _build(group_m_list)
    tensor_m = inputs["tensor_m"]

    # Unfused kernel: BF16 activation out. It is also the exact BF16 input the RHT warps see.
    base = _api(inputs, outputs, clamp_scale, None)
    _run(base, inputs, outputs, None)
    d_row_ref = outputs["d_row_tensor"].clone()
    act = outputs["d_srelu_tensor"].view(tensor_m, N, 1).clone()

    rht_ref = _rht_ref(act, rowwise=False)  # (tensor_m, N) bf16, 16-token blocks per feature
    rht_norm_const = 2688.0 / rht_ref.float().abs().max().item()
    rht = dict(
        rht_col=torch.empty_strided((tensor_m * N // 2,), (1,), dtype=torch.float4_e2m1fn_x2, device="cuda"),
        sfrht_col=torch.empty_strided((tensor_m * N // 16,), (1,), dtype=torch.float8_e4m3fn, device="cuda"),
        norm=torch.full((len(group_m_list),), rht_norm_const, dtype=torch.float32, device="cuda"),
        amax=torch.full((len(group_m_list), 1), float("-inf"), dtype=torch.float32, device="cuda"),
    )

    outputs["d_row_tensor"].zero_()
    fused = _api(inputs, outputs, clamp_scale, rht)
    _run(fused, inputs, outputs, rht)

    # the dgrad half of the kernel is untouched by the fusion
    assert torch.equal(outputs["d_row_tensor"], d_row_ref), "d_row (dH1) changed when the RHT quantization was fused"

    # post-RHT amax of the dgrad output, per expert (over the expert's padded rows, which the kernel also processes)
    dh1_rht = _rht_ref(d_row_ref.view(tensor_m, N, 1), rowwise=False).float()
    start = 0
    expected = []
    for padded_m in inputs["aligned_group_m_list"]:
        expected.append(dh1_rht[start : start + padded_m].abs().max().item() if padded_m else float("-inf"))
        start += padded_m
    got = rht["amax"].view(-1).cpu()
    for e, (g, x) in enumerate(zip(got.tolist(), expected)):
        if x == float("-inf"):
            assert g == float("-inf"), f"expert {e}: empty expert must leave its amax untouched, got {g}"
        else:
            assert abs(g - x) <= 2e-2 * x, f"expert {e}: post-RHT amax of dH1 {g} vs reference {x}"

    _check_colwise_rht(
        inputs,
        {
            "rht_rowwise_tensor": None,
            "sfrht_rowwise_tensor": None,
            "rht_colwise_tensor": rht["rht_col"],
            "sfrht_colwise_tensor": rht["sfrht_col"],
        },
        rht_ref.cpu(),
        rht_norm_const,
        None,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsrelu_fused_rht_col_quant_te_config():
    """The configuration TE's NVFP4 recipe needs: randomized transform, one global encode scale per expert, ``use_dsrelu_reuse``.

    The quantized activation and the post-RHT amax of dH1 are checked against the sign-randomized reference. A kernel that drops the mask
    produces an orthogonal transform the wgrad's other operand was not quantized with (relative error of order 1 against this reference).
    """
    _require_sm10x()
    group_m_list = [300, 1000, 17, 0, 256]
    inputs, outputs = _build(group_m_list)
    tensor_m = inputs["tensor_m"]

    base = _api(inputs, outputs, 16.0, None, use_dsrelu_reuse=True)
    _run(base, inputs, outputs, None)
    d_row_ref = outputs["d_row_tensor"].clone()
    rht_ref = _signed_rht_ref(outputs["d_srelu_tensor"].view(tensor_m, N, 1).clone(), TE_SIGN_MASK)
    norms = _per_expert_norms(inputs, rht_ref)
    assert len(set(norms)) > 2, "the experts should not share one encode scale, or the per-expert read is not exercised"

    rht = _rht_buffers(tensor_m, N, len(group_m_list), amax=True)
    rht["norm"] = torch.tensor(norms, dtype=torch.float32, device="cuda")
    outputs["d_row_tensor"].zero_()
    _run(_api(inputs, outputs, 16.0, rht, use_dsrelu_reuse=True, rht_sign_mask=TE_SIGN_MASK), inputs, outputs, rht)

    assert torch.equal(outputs["d_row_tensor"], d_row_ref), "d_row (dH1) changed when the RHT quantization was fused"
    dh1_rht = _signed_rht_ref(d_row_ref.view(tensor_m, N, 1), TE_SIGN_MASK).float()
    got, start = rht["amax"].view(-1).tolist(), 0
    for e, padded_m in enumerate(inputs["aligned_group_m_list"]):
        if padded_m:
            want = dh1_rht[start : start + padded_m].abs().max().item()
            assert abs(got[e] - want) <= 2e-2 * want, f"expert {e}: post-RHT amax of dH1 {got[e]} vs signed reference {want}"
        else:
            assert got[e] == float("-inf"), f"expert {e}: empty expert must leave its amax untouched, got {got[e]}"
        start += padded_m
    _check_rht_per_expert(inputs, rht["rht_col"], rht["sfrht_col"], rht_ref.cpu(), norms)


@pytest.mark.L0
@pytest.mark.parametrize(
    "case, match",
    [
        ("mask_negative", "16-bit integer"),
        ("mask_too_wide", "16-bit integer"),
        ("mask_without_rht", "requires sample_rht_col"),
        ("norm_length", "RHT_norm_const"),
    ],
)
def test_dsrelu_fused_rht_col_rejects_bad_mask_and_norm(case, match):
    _require_sm10x()
    inputs, outputs = _build([256, 256])
    rht = _rht_buffers(inputs["tensor_m"], N, 2)
    extra = {}
    if case == "mask_negative":
        extra["rht_sign_mask"] = -1
    elif case == "mask_too_wide":
        extra["rht_sign_mask"] = 1 << 16
    elif case == "mask_without_rht":
        rht, extra["rht_sign_mask"] = None, TE_SIGN_MASK
    else:
        rht["norm"] = torch.ones(1, dtype=torch.float32, device="cuda")  # one shared scale for two experts
    with pytest.raises(ValueError, match=match):
        _make_api(inputs, outputs, 16.0, rht, **extra).check_support()


@pytest.mark.L0
def test_dsrelu_fused_rht_col_requires_all_three_outputs():
    _require_sm10x()
    inputs, outputs = _build([256])
    rht = dict(
        rht_col=torch.empty_strided((inputs["tensor_m"] * N // 2,), (1,), dtype=torch.float4_e2m1fn_x2, device="cuda"),
        sfrht_col=None,
        norm=torch.tensor([1.0], dtype=torch.float32, device="cuda"),
    )
    from cudnn import GroupedGemmDsreluSm100

    api = GroupedGemmDsreluSm100(
        sample_a=inputs["a_tensor"],
        sample_b=inputs["b_tensor"],
        sample_c=inputs["c_tensor"],
        sample_d_row=outputs["d_row_tensor"],
        sample_d_col=outputs["d_row_tensor"],
        sample_sfa=inputs["sfa_tensor"],
        sample_sfb=inputs["sfb_tensor"],
        sample_padded_offsets=inputs["padded_offsets_tensor"],
        sample_alpha=inputs["alpha_tensor"],
        sample_prob=inputs["prob_tensor"],
        sample_dprob=outputs["dprob_tensor"],
        sample_amax=outputs.get("amax_tensor"),
        sample_rht_col=rht["rht_col"],
        sample_rht_norm_const=rht["norm"],
        tanh_clamp_scale=16.0,
    )
    with pytest.raises(ValueError, match="provided together"):
        api.check_support()


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsrelu_fused_rht_col_wrapper():
    """The wrapper allocates the outputs, skips the BF16 activation and returns the fused RHT quantization."""
    _require_sm10x()
    from cudnn import grouped_gemm_dsrelu_wrapper_sm100

    group_m_list = [300, 1000, 17, 256]
    inputs, outputs = _build(group_m_list)
    tensor_m = inputs["tensor_m"]
    common = _wrapper_args(inputs, current_stream=_stream())
    ref_out = grouped_gemm_dsrelu_wrapper_sm100(**common)
    torch.cuda.synchronize()
    # Without the fusion the result keeps the nine fields it had before it existed: TupleDict unpacks every inserted value, so an
    # unpacking written against them (the three fused keys would make it a ValueError) still works.
    assert tuple(ref_out.keys()) == _DEFAULT_KEYS
    d_row, d_col, d_srelu, dprob, dbias, amax, sfd_row, sfd_col, sfd_col_d_srelu = ref_out
    assert d_row is ref_out["d_row_tensor"] and d_srelu is ref_out["d_srelu_tensor"] and amax is ref_out["amax_tensor"]
    rht_ref = _rht_ref(ref_out["d_srelu_tensor"].view(tensor_m, N, 1), rowwise=False)
    rht_norm_const = 2688.0 / rht_ref.float().abs().max().item()

    out = grouped_gemm_dsrelu_wrapper_sm100(
        **common,
        rht_norm_const_tensor=torch.full((len(group_m_list),), rht_norm_const, dtype=torch.float32, device="cuda"),
        generate_rht_amax=True,
    )
    torch.cuda.synchronize()
    assert tuple(out.keys()) == _FUSED_KEYS, "the fused outputs are appended after the nine default fields"
    assert out["d_srelu_tensor"] is None, "the fused path must not write the BF16 activation"
    assert torch.equal(out["d_row_tensor"], ref_out["d_row_tensor"])
    assert out["rht_amax_tensor"].shape == (len(group_m_list), 1)
    # and the amax-free call still works (cache key distinguishes the two)
    out2 = grouped_gemm_dsrelu_wrapper_sm100(
        **common, rht_norm_const_tensor=torch.full((len(group_m_list),), rht_norm_const, dtype=torch.float32, device="cuda")
    )
    torch.cuda.synchronize()
    assert tuple(out2.keys()) == _FUSED_KEYS
    assert out2["rht_amax_tensor"] is None
    # The mask is a trace-time constant: with the same norm signature as out2, only the cache key keeps the two kernels apart.
    signed_ref = _signed_rht_ref(ref_out["d_srelu_tensor"].view(tensor_m, N, 1), TE_SIGN_MASK)
    signed_norm = 2688.0 / signed_ref.float().abs().max().item()
    out3 = grouped_gemm_dsrelu_wrapper_sm100(
        **common,
        rht_norm_const_tensor=torch.full((len(group_m_list),), signed_norm, dtype=torch.float32, device="cuda"),
        rht_sign_mask=TE_SIGN_MASK,
    )
    torch.cuda.synchronize()
    _check_rht_per_expert(inputs, out3["rht_col_tensor"], out3["sfrht_col_tensor"], signed_ref.cpu(), [signed_norm] * len(group_m_list))
    for o in (out, out2):
        _check_colwise_rht(
            inputs,
            {
                "rht_rowwise_tensor": None,
                "sfrht_rowwise_tensor": None,
                "rht_colwise_tensor": o["rht_col_tensor"],
                "sfrht_colwise_tensor": o["sfrht_col_tensor"],
            },
            rht_ref.cpu(),
            rht_norm_const,
            None,
        )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsrelu_fused_rht_col_wrapper_discrete():
    """Same fusion through the discrete (per-expert pointer) weight mode."""
    _require_sm10x()
    from cudnn import grouped_gemm_dsrelu_wrapper_sm100
    from gemm.cutedsl.test_discrete_grouped_gemm_swiglu_utils import allocate_discrete_input_tensors

    group_m_list = [300, 1000, 17, 256]
    ab, sf_dtype = torch.float4_e2m1fn_x2, torch.float8_e4m3fn
    inputs = allocate_discrete_input_tensors(
        n=N, k=K, num_experts=len(group_m_list), group_m_list=group_m_list, ab_dtype=ab, sf_dtype=sf_dtype, sf_vec_size=16, m_aligned=256, b_major="k"
    )
    inputs, _ = allocate_grouped_gemm_dsrelu_tensors(
        tensor_m=inputs["tensor_m"],
        n=N,
        l=len(group_m_list),
        ab_dtype=ab,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        cd_major="n",
        sf_dtype=sf_dtype,
        sf_vec_size=16,
        input_tensors=inputs,
    )
    tensor_m = inputs["tensor_m"]
    common = dict(
        a_tensor=inputs["a_tensor"],
        c_tensor=inputs["c_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        prob_tensor=inputs["prob_tensor"],
        b_ptrs=inputs["b_ptrs_tensor"],
        sfb_ptrs=inputs["sfb_ptrs_tensor"],
        n=N,
        b_dtype=inputs["b_list"][0].dtype,
        b_major="k",
        acc_dtype=torch.float32,
        d_dtype=torch.bfloat16,
        mma_tiler_mn=(256, 256),
        tanh_clamp_scale=16.0,
        current_stream=_stream(),
    )
    ref_out = grouped_gemm_dsrelu_wrapper_sm100(**common)
    torch.cuda.synchronize()
    rht_ref = _rht_ref(ref_out["d_srelu_tensor"].view(tensor_m, N, 1), rowwise=False)
    rht_norm_const = 2688.0 / rht_ref.float().abs().max().item()
    out = grouped_gemm_dsrelu_wrapper_sm100(
        **common,
        rht_norm_const_tensor=torch.full((len(group_m_list),), rht_norm_const, dtype=torch.float32, device="cuda"),
        generate_rht_amax=True,
    )
    torch.cuda.synchronize()
    assert out["d_srelu_tensor"] is None
    assert torch.equal(out["d_row_tensor"], ref_out["d_row_tensor"])
    _check_colwise_rht(
        inputs,
        {
            "rht_rowwise_tensor": None,
            "sfrht_rowwise_tensor": None,
            "rht_colwise_tensor": out["rht_col_tensor"],
            "sfrht_colwise_tensor": out["sfrht_col_tensor"],
        },
        rht_ref.cpu(),
        rht_norm_const,
        None,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsrelu_fused_rht_col_feeds_wgrad():
    """End to end: the fused output is the B operand of the FC2 wgrad GEMM (``input_order="tensor_ragged"``).

    The wgrad kernel has to read the data / swizzled-scale layout the dSReLU epilogue wrote exactly as the independent decoder of
    ``_check_colwise_rht`` does, and the weight gradient it produces has to track the unquantized post-RHT activation to NVFP4 accuracy.
    The operand is quantized as TE's recipe consumes it (``TE_SIGN_MASK``, one global scale per expert, read back as per-expert
    ``global_scale_b``). Operand A (the FC2 output gradient in the real pipeline) is an arbitrary NVFP4 tensor here.
    """
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("dSReLU grouped GEMM and the block-scaled wgrad kernel need SM100/SM103")
    from cudnn import grouped_gemm_wgrad_wrapper_sm100
    from gemm.cutedsl.test_grouped_gemm_glu_hadamard_quant import _blocked_sf_to_flat
    from gemm.cutedsl.test_grouped_gemm_wgrad_utils import (
        _wgrad_assemble_scales_2d2d,
        _wgrad_create_fp4_tensor,
        _wgrad_create_scale_tensor,
        _wgrad_independent_reference,
        wgrad_to_ragged_layout,
    )
    from gemm.graph.test_low_precision_matmul import float4_e2m1fn_x2_to_float32

    hidden = 384  # FC2 output width: the wgrad GEMM's M, three 128-wide tiles
    group_m_list = [300, 1000, 17, 256]
    inputs, outputs = _build(group_m_list)
    tensor_m = inputs["tensor_m"]
    group_k_list = list(inputs["aligned_group_m_list"])  # per-expert padded token counts = the wgrad K of each expert
    experts = len(group_k_list)
    assert sum(group_k_list) == tensor_m and all(k % 256 == 0 for k in group_k_list)

    base = _api(inputs, outputs, 16.0, None)
    _run(base, inputs, outputs, None)
    # unquantized post-RHT activation (tokens, N)
    rht_ref = _signed_rht_ref(outputs["d_srelu_tensor"].view(tensor_m, N, 1).clone(), TE_SIGN_MASK)
    norms = _per_expert_norms(inputs, rht_ref)
    rht = _rht_buffers(tensor_m, N, experts)
    rht["norm"] = torch.tensor(norms, dtype=torch.float32, device="cuda")
    fused = _api(inputs, outputs, 16.0, rht, rht_sign_mask=TE_SIGN_MASK)
    _run(fused, inputs, outputs, rht)

    # Independent decode of the fused operand: unscaled e2m1 values (tokens, N) and the per-expert logical scales (N, tokens_e / 16).
    values = float4_e2m1fn_x2_to_float32(rht["rht_col"].view(torch.uint8).cpu()).reshape(-1)
    sf_all = rht["sfrht_col"].cpu().reshape(-1)
    logical_b = torch.empty(tensor_m, N, dtype=torch.float32)
    raw_scale_b = []
    start = 0
    for k in group_k_list:
        logical_b[start : start + k] = values[N * start : N * (start + k)].reshape(N, k).t()
        raw_scale_b.append(_blocked_sf_to_flat(sf_all[N * start // 16 : N * (start + k) // 16].reshape(N, k // 16), N, k).cuda())
        start += k
    logical_b = logical_b.cuda()

    # Operand A: random NVFP4 data and scales, repacked into the expert-ragged physical layout.
    a_fp4, logical_a = _wgrad_create_fp4_tensor((hidden, tensor_m), packed_dim=-1, return_logical=True)
    raw_scale_a = [_wgrad_create_scale_tensor((hidden, k // 16), torch.float8_e4m3fn) for k in group_k_list]
    global_scale_a = torch.randint(1, 3, (experts,), dtype=torch.float32, device="cuda")
    # Each expert's decode scale is the inverse of the encode scale the kernel read for it.
    global_scale_b = torch.tensor([1.0 / x for x in norms], dtype=torch.float32, device="cuda")
    offsets = torch.tensor([sum(group_k_list[: i + 1]) for i in range(experts)], dtype=torch.int32, device="cuda")

    result = grouped_gemm_wgrad_wrapper_sm100(
        a_tensor=wgrad_to_ragged_layout(a_fp4, group_k_list, k_dim=1),
        # the fused buffers already are the expert-ragged blocks (N, tokens_e): view them as the K-major (tokens, N) operand
        b_tensor=rht["rht_col"].view(N, tensor_m // 2).permute(1, 0),
        sfa_tensor=_wgrad_assemble_scales_2d2d(raw_scale_a, hidden),
        sfb_tensor=rht["sfrht_col"].view(N, tensor_m // 16),
        offsets_tensor=offsets,
        output_mode="dense",
        global_scale_a=global_scale_a,
        global_scale_b=global_scale_b,
        acc_dtype=torch.float32,
        wgrad_dtype=torch.bfloat16,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        sf_vec_size=16,
        input_order="tensor_ragged",
    )
    torch.cuda.synchronize()
    wgrad = result["wgrad_tensor"].float()
    assert wgrad.shape == (experts, hidden, N)

    # (1) the wgrad kernel reads the layout the way the independent decoder does
    ref = _wgrad_independent_reference(logical_a, logical_b, raw_scale_a, raw_scale_b, group_k_list, 16, torch.bfloat16, global_scale_a, global_scale_b).float()
    print(f"fused -> wgrad: max |dW - decoded-operand reference| = {(wgrad - ref).abs().max().item():.4g} (max |dW| {ref.abs().max().item():.4g})")
    torch.testing.assert_close(wgrad, ref, rtol=2e-2, atol=1e-2 * ref.abs().max().item())

    # (2) and the gradient tracks the unquantized post-RHT activation: only the NVFP4 error of the fused operand separates them
    true_rows = []
    start = 0
    for e, k in enumerate(group_k_list):
        a_dq = logical_a[:, start : start + k] * raw_scale_a[e].float().repeat_interleave(16, dim=1) * global_scale_a[e]
        true_rows.append(a_dq @ rht_ref[start : start + k].float())
        start += k
    true = torch.stack(true_rows)
    rel = ((wgrad - true).norm() / true.norm()).item()
    print(f"fused -> wgrad: relative Frobenius error vs the unquantized post-RHT activation = {rel:.4f}")
    assert rel < 0.25, f"wgrad from the fused NVFP4 operand deviates {rel:.3f} (relative Frobenius) from the unquantized post-RHT reference"


# ---- Bounds of the flat stores -------------------------------------------------------------------------------------------------------------
# The RHT warps store the quantized data and scales through raw addresses; nothing clips them the way TMA bounds clip the BF16 outputs. What the
# host has to guarantee is therefore tested here: which n the scheduler's whole-cluster tiling can cover, and what each call's buffers hold.


@pytest.mark.L0
@pytest.mark.parametrize(
    "n, cluster_shape_mn",
    [(256, (2, 2)), (768, (2, 2)), (768, (2, 4)), (384, (2, 1))],
    ids=["one_tile_in_a_two_wide_cluster", "three_tiles_in_two_wide_clusters", "three_tiles_in_a_four_wide_cluster", "partial_tile"],
)
def test_dsrelu_fused_rht_col_declines_n_the_clusters_cannot_cover(n, cluster_shape_mn):
    """The scheduler hands out whole clusters: for these shapes CTAs that start at or past n would run the RHT warps, and their flat
    stores (unlike the BF16 outputs) are not clipped, so ``check_support`` has to decline instead of letting them write."""
    _require_sm10x()
    inputs, outputs = _build([256], n=n)
    rht = _rht_buffers(inputs["tensor_m"], n, 1)
    api = _make_api(inputs, outputs, 16.0, rht, cluster_shape_mn)
    with pytest.raises(ValueError, match="multiple of the MMA tile N times the cluster N"):
        api.check_support()


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsrelu_fused_rht_col_quant_wide_cluster():
    """Positive control of the decline above: n = 512 is exactly one two-wide cluster of 256-wide tiles, and is quantized correctly."""
    _require_sm10x()
    n, cluster_shape_mn = 512, (2, 2)
    inputs, outputs = _build([512, 300], n=n)
    tensor_m = inputs["tensor_m"]

    base = _api(inputs, outputs, 16.0, None, cluster_shape_mn)
    _run(base, inputs, outputs, None)
    d_row_ref = outputs["d_row_tensor"].clone()
    rht_ref = _rht_ref(outputs["d_srelu_tensor"].view(tensor_m, n, 1).clone(), rowwise=False)
    rht_norm_const = 2688.0 / rht_ref.float().abs().max().item()

    rht = _rht_buffers(tensor_m, n, 2, rht_norm_const)
    outputs["d_row_tensor"].zero_()
    _run(_api(inputs, outputs, 16.0, rht, cluster_shape_mn), inputs, outputs, rht)
    assert torch.equal(outputs["d_row_tensor"], d_row_ref), "d_row (dH1) changed when the RHT quantization was fused"
    _check_colwise_rht(
        inputs,
        {"rht_rowwise_tensor": None, "sfrht_rowwise_tensor": None, "rht_colwise_tensor": rht["rht_col"], "sfrht_colwise_tensor": rht["sfrht_col"]},
        rht_ref.cpu(),
        rht_norm_const,
        None,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsrelu_fused_rht_col_execute_checks_the_live_shape():
    """``execute`` validates every call against its own ``valid_m`` and ``n`` before the kernel is launched.

    The compiled kernel keeps both symbolic and binds the flat outputs' extents independently of them, so an output left over from a smaller call
    would be overrun. One op is compiled for (M=256, n=512); each short output on its own (data, scales, amax), a norm of the wrong length and an n that leaves half of the
    last tile outside the matrix are rejected, and the kernel (replaced by a spy for these calls) is never launched. An output with room to spare
    is accepted and only its prefix is written.
    """
    _require_sm10x()
    n = 512
    inputs, outputs = _build([256], n=n)
    tensor_m = inputs["tensor_m"]
    small = _rht_buffers(tensor_m, n, 1, amax=True)
    api = _api(inputs, outputs, 16.0, small)

    launches = []
    compiled = api._compiled_kernel
    api._compiled_kernel = lambda *args, **kwargs: launches.append(1)
    try:
        big_inputs, big_outputs = _build([256, 256], n=n)  # twice the rows, two experts
        full = _rht_buffers(big_inputs["tensor_m"], n, 2, amax=True)
        wrong = dict(small, amax=full["amax"][:1], norm=torch.ones(1, dtype=torch.float32, device="cuda"))  # one scale for two experts
        for short in ("rht_col", "sfrht_col", "amax", "norm"):
            rht = dict(full)
            rht[short] = wrong[short]
            name = {"amax": "rht_amax_tensor", "norm": "rht_norm_const_tensor"}.get(short, f"{short}_tensor")
            with pytest.raises(ValueError, match=rf"^{name} holds"):
                _run(api, big_inputs, big_outputs, rht)
        odd_inputs, odd_outputs = _build([256], n=384)
        with pytest.raises(ValueError, match="multiple of the MMA tile N times the cluster N"):
            _run(api, odd_inputs, odd_outputs, _rht_buffers(odd_inputs["tensor_m"], 384, 1, amax=True))
    finally:
        api._compiled_kernel = compiled
    assert not launches, "execute() launched the kernel for a call it rejects"

    roomy = _rht_buffers(2 * tensor_m, n, 1, amax=True)
    used = {"rht_col": tensor_m * n // 2, "sfrht_col": tensor_m * n // 16}
    for name in used:
        roomy[name].view(torch.uint8).fill_(0xA5)
    _run(api, inputs, outputs, roomy)
    for name, count in used.items():
        written = roomy[name].view(torch.uint8)
        assert bool((written[count:] == 0xA5).all()), f"{name}: the kernel wrote past valid_m * n"
        assert not bool((written[:count] == 0xA5).all()), f"{name}: the kernel did not write its output"


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsrelu_fused_rht_col_wrapper_declines_n_after_the_kernel_is_cached(monkeypatch):
    """The dense wrapper compiles with a symbolic ``n`` and keys its cache without it, so the kernel compiled for n=512 would also serve n=384.

    That is a way around ``check_support``, which ran on the first call's shapes only: every wrapper call is checked, not just the compiling one.
    """
    _require_sm10x()
    from cudnn import grouped_gemm_dsrelu_wrapper_sm100
    from cudnn.gemm.cutedsl.grouped.dsrelu import api as dsrelu_api

    monkeypatch.setenv("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "1")
    dsrelu_api._cache_of_GroupedGemmDsreluSm100Objects.clear()
    norm = torch.ones(2, dtype=torch.float32, device="cuda")

    def call(n):
        inputs, _ = _build([512, 512], n=n)  # M = 1024
        out = grouped_gemm_dsrelu_wrapper_sm100(
            **_wrapper_args(inputs, current_stream=_stream()), cluster_shape_mn=(2, 1), deterministic=False, rht_norm_const_tensor=norm
        )
        torch.cuda.synchronize()
        return out

    call(512)
    assert len(dsrelu_api._cache_of_GroupedGemmDsreluSm100Objects) == 1
    with pytest.raises(ValueError, match="multiple of the MMA tile N times the cluster N"):
        call(384)
    assert len(dsrelu_api._cache_of_GroupedGemmDsreluSm100Objects) == 1, "the rejected call compiled or cached a kernel"
    call(512)  # the cached kernel still serves the valid shape


@pytest.mark.L0
def test_dsrelu_fused_rht_col_wrapper_zero_m_keeps_the_result_arity():
    """A zero-token call returns the same fields as a regular one: nine by default, the fused outputs appended only with the fusion."""
    _require_sm10x()
    from cudnn import grouped_gemm_dsrelu_wrapper_sm100

    inputs, _ = _build([0, 0])
    assert inputs["a_tensor"].shape[0] == 0
    plain = grouped_gemm_dsrelu_wrapper_sm100(**_wrapper_args(inputs, current_stream=_stream()))
    assert tuple(plain.keys()) == _DEFAULT_KEYS
    fused = grouped_gemm_dsrelu_wrapper_sm100(
        **_wrapper_args(inputs, current_stream=_stream()), rht_norm_const_tensor=torch.ones(2, dtype=torch.float32, device="cuda"), generate_rht_amax=True
    )
    assert tuple(fused.keys()) == _FUSED_KEYS
    assert fused["rht_col_tensor"].numel() == 0 and fused["sfrht_col_tensor"].numel() == 0
    assert fused["rht_amax_tensor"].shape == (2, 1)
