# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Utilities and parameterization for Grouped GEMM dSwiGLU backward tests.
Contains test configuration fixtures, tensor creation, and reference implementations.
"""

import torch
import functools

import pytest
from typing import Optional, Tuple, List, Dict, Any
from core.cutedsl.test_fe_api_utils import (
    ceil_div,
    compute_reference_amax,
    create_and_permute_tensor,
    create_scale_factor_tensor,
    create_sf_layout_tensor,
    cvt_sf_MKL_to_M32x4xrm_K4xrk_L,
)
from gemm.cutedsl.test_grouped_gemm_swiglu_utils import (
    RUBIN_MXFP8_DEFAULTS,
    make_mxfp8_constant_scales,
    make_rubin_mxfp8_glu_problem,
    check_mxfp8_quantized_output,
    get_dtype_rcp_limits,
)

# =============================================================================
# Parameterization Marks
# =============================================================================

GROUPED_GEMM_DSWIGLU_COMMON_MARKS = [
    pytest.mark.parametrize("cd_major", ["n"]),
    pytest.mark.parametrize("acc_dtype", [torch.float32]),
    pytest.mark.parametrize("mma_tiler_mn", [(256, 256), (128, 256)]),
    pytest.mark.parametrize("cluster_shape_mn", [(2, 1), (1, 1)]),
    pytest.mark.parametrize("vector_f32", [True, False]),
]

GROUPED_GEMM_DSWIGLU_FP8_TYPE_MARKS = [
    pytest.mark.parametrize(
        "ab_dtype",
        [
            torch.float8_e4m3fn,
            # torch.float8_e5m2,
        ],
    ),
    pytest.mark.parametrize(
        "c_dtype",
        [
            torch.float8_e4m3fn,
            # torch.float8_e5m2,
            # torch.float16,
            torch.bfloat16,
            # torch.float32,
        ],
    ),
    pytest.mark.parametrize(
        "d_dtype",
        [
            torch.float8_e4m3fn,
            # torch.float8_e5m2,
        ],
    ),
    pytest.mark.parametrize("b_major", ["k", "n"]),
]

GROUPED_GEMM_DSWIGLU_FP4_TYPE_MARKS = [
    pytest.mark.parametrize(
        "ab_dtype",
        [
            torch.float4_e2m1fn_x2,
            # torch.uint8,
        ],
    ),
    pytest.mark.parametrize(
        "c_dtype",
        [
            # torch.float16,
            torch.bfloat16,
            # torch.float32,
        ],
    ),
    pytest.mark.parametrize(
        "d_dtype",
        [
            # torch.float16,
            torch.bfloat16,
            torch.float32,
        ],
    ),
    pytest.mark.parametrize("b_major", ["k"]),
]

GROUPED_GEMM_DSWIGLU_PARAM_MARKS_FP8 = (
    GROUPED_GEMM_DSWIGLU_FP8_TYPE_MARKS
    + GROUPED_GEMM_DSWIGLU_COMMON_MARKS
    + [
        pytest.mark.parametrize("sf_vec_size,sf_dtype", [(32, torch.float8_e8m0fnu)]),
        pytest.mark.parametrize("discrete_col_sfd", [True, False]),
    ]
)

GROUPED_GEMM_DSWIGLU_PARAM_MARKS_FP4_BASE = (
    GROUPED_GEMM_DSWIGLU_FP4_TYPE_MARKS
    + GROUPED_GEMM_DSWIGLU_COMMON_MARKS
    + [
        pytest.mark.parametrize("discrete_col_sfd", [False]),
    ]
)

GROUPED_GEMM_DSWIGLU_PARAM_MARKS_FP4_WITH_E5M3 = GROUPED_GEMM_DSWIGLU_PARAM_MARKS_FP4_BASE + [
    pytest.mark.parametrize(
        "sf_vec_size,sf_dtype,sf_fp8_dtype_override",
        [
            (16, torch.float8_e8m0fnu, None),
            (16, torch.float8_e4m3fn, None),
            (32, torch.float8_e8m0fnu, None),
            (32, torch.float8_e4m3fn, None),
            (16, torch.float8_e4m3fn, "e5m3"),
        ],
        ids=["v16_e8m0", "v16_e4m3", "v32_e8m0", "v32_e4m3", "v16_e5m3"],
    ),
]

GROUPED_GEMM_DSWIGLU_PARAM_MARKS_FP4 = GROUPED_GEMM_DSWIGLU_PARAM_MARKS_FP4_BASE + [
    pytest.mark.parametrize(
        "sf_vec_size,sf_dtype",
        [
            (16, torch.float8_e8m0fnu),
            (16, torch.float8_e4m3fn),
            (32, torch.float8_e8m0fnu),
            (32, torch.float8_e4m3fn),
        ],
    ),
]

GROUPED_GEMM_DSWIGLU_PARAM_MARKS_DBIAS_FP8 = (
    GROUPED_GEMM_DSWIGLU_FP8_TYPE_MARKS
    + GROUPED_GEMM_DSWIGLU_COMMON_MARKS
    + [
        pytest.mark.parametrize("sf_vec_size,sf_dtype", [(32, torch.float8_e8m0fnu)]),
        pytest.mark.parametrize("discrete_col_sfd", [True, False]),
    ]
)

GROUPED_GEMM_DSWIGLU_PARAM_MARKS_DBIAS_FP4 = (
    GROUPED_GEMM_DSWIGLU_FP4_TYPE_MARKS
    + GROUPED_GEMM_DSWIGLU_COMMON_MARKS
    + [
        pytest.mark.parametrize(
            "sf_vec_size,sf_dtype",
            [
                (16, torch.float8_e8m0fnu),
                (16, torch.float8_e4m3fn),
                (32, torch.float8_e8m0fnu),
            ],
        ),
        pytest.mark.parametrize("discrete_col_sfd", [False]),
    ]
)


def with_grouped_gemm_dswiglu_params_fp4(func=None, *, with_e5m3: bool = False):
    """Decorator to apply grouped GEMM dSwiGLU FP4 test parameters."""
    if func is None:
        return functools.partial(with_grouped_gemm_dswiglu_params_fp4, with_e5m3=with_e5m3)
    param_marks = GROUPED_GEMM_DSWIGLU_PARAM_MARKS_FP4_WITH_E5M3 if with_e5m3 else GROUPED_GEMM_DSWIGLU_PARAM_MARKS_FP4
    for mark in reversed(param_marks):
        func = mark(func)
    return func


def with_grouped_gemm_dswiglu_params_fp8(func):
    """Decorator to apply grouped GEMM dSwiGLU FP8 test parameters."""
    for mark in reversed(GROUPED_GEMM_DSWIGLU_PARAM_MARKS_FP8):
        func = mark(func)
    return func


def with_grouped_gemm_dswiglu_params_dbias_fp4(func):
    """Decorator to apply grouped GEMM dSwiGLU dense dbias FP4 test parameters."""
    for mark in reversed(GROUPED_GEMM_DSWIGLU_PARAM_MARKS_DBIAS_FP4):
        func = mark(func)
    return func


def with_grouped_gemm_dswiglu_params_dbias_fp8(func):
    """Decorator to apply grouped GEMM dSwiGLU dense dbias FP8 test parameters."""
    for mark in reversed(GROUPED_GEMM_DSWIGLU_PARAM_MARKS_DBIAS_FP8):
        func = mark(func)
    return func


# =============================================================================
# Tensor Allocation
# =============================================================================
def allocate_grouped_gemm_dswiglu_tensors(
    tensor_m: int,
    n: int,
    l: int,
    ab_dtype: torch.dtype,
    c_dtype: torch.dtype,
    d_dtype: torch.dtype,
    cd_major: str,
    sf_dtype: torch.dtype,
    sf_vec_size: int = 16,
    generate_dbias: bool = False,
    input_tensors: Optional[Dict] = None,
    output_tensors: Optional[Dict] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Allocate backward tensors for grouped GEMM dSwiGLU backward.

    :return: Newly allocated input and output tensors. Modifies input_tensors and output_tensors dictionaries in place if provided.
    """

    # D has same shape as C - contains interleaved ab and dswiglu in 32-column blocks
    _, c_tensor = create_and_permute_tensor(
        1, tensor_m, n * 2, cd_major == "m", c_dtype
    )  # Note: c_tensor is an input tensor rather than an output tensor but is being kept as an output tensor to eventually merge with the forward allocation
    _, d_row_tensor = create_and_permute_tensor(1, tensor_m, n * 2, cd_major == "m", d_dtype)
    _, d_col_tensor = create_and_permute_tensor(1, tensor_m, n * 2, cd_major == "m", d_dtype)
    dprob_tensor = torch.zeros((tensor_m, 1, 1), dtype=torch.float32).cuda()

    _input_tensors = {
        "c_tensor": c_tensor,
    }
    _output_tensors = {
        "d_row_tensor": d_row_tensor,
        "d_col_tensor": d_col_tensor,
        "dprob_tensor": dprob_tensor,
        "dbias_tensor": None,
        "sfd_row_tensor": None,
        "sfd_col_tensor": None,
        "amax_tensor": None,
    }

    if d_dtype in [torch.bfloat16, torch.float16]:
        # amax shape for dswiglu is (l, 2, 1) - two amax values per expert
        _output_tensors["amax_tensor"] = torch.full((l, 2, 1), float("-inf"), dtype=torch.float32).cuda()

    if generate_dbias:
        _output_tensors["dbias_tensor"] = torch.zeros((l, n * 2, 1), dtype=torch.bfloat16).cuda()

    if ab_dtype in [torch.float8_e4m3fn, torch.float8_e5m2] and sf_dtype in [
        torch.float8_e8m0fnu,
        torch.float8_e4m3fn,
    ]:  # generate_sfd
        sfd_row_ref, sfd_row_tensor = create_scale_factor_tensor(1, tensor_m, n * 2, sf_vec_size, sf_dtype)
        _output_tensors["sfd_row_tensor"] = sfd_row_tensor
        _output_tensors["sfd_row_ref"] = sfd_row_ref

        sfd_col_ref, sfd_col_tensor = create_scale_factor_tensor(1, n * 2, tensor_m, sf_vec_size, sf_dtype)
        _output_tensors["sfd_col_tensor"] = sfd_col_tensor
        _output_tensors["sfd_col_ref"] = sfd_col_ref

    if input_tensors is not None:
        input_tensors.update(_input_tensors)
        _input_tensors = input_tensors
    if output_tensors is not None:
        output_tensors.update(_output_tensors)
        _output_tensors = output_tensors
    return _input_tensors, _output_tensors


# =============================================================================
# Reference Implementations
# =============================================================================


def compute_reference_row_quant(src, d_dtype, sf_dtype, vec_size, norm_const) -> (torch.Tensor, torch.Tensor):
    """
    Compute reference quantized value on CPU.

    Args:
        src: torch.Tensor, source tensor
        dst_type: Type[cutlass.Numeric], destination type
        vec_size: int, vector size

    Returns:
        torch.Tensor: quantized reference tensor
        torch.Tensor: scale factor tensor
    """

    try:
        from cutlass.cute.runtime import from_dlpack
        import cutlass.cute as cute
        from cudnn.datatypes import _convert_to_cutlass_data_type
    except ImportError:
        pytest.skip("CUTLASS not available for scale factor conversion")

    m = src.shape[0]
    n = src.shape[1]
    l = src.shape[2]

    # 1. Compute reference SFD (m, sfn, l) in fp32
    sfn = ceil_div(n, vec_size)
    n_aligned = ceil_div(n, 128) * 128
    sfn_aligned = n_aligned // vec_size
    sfm = ceil_div(m, 128) * 128
    if sfn_aligned != sfn:
        zeros = torch.zeros(
            src.shape[0],
            n_aligned - n,
            src.shape[2],
            dtype=src.dtype,
            device=src.device,
        )
        src_sf = torch.cat([src, zeros], dim=1)
        src_reshaped = src_sf.permute(2, 0, 1).contiguous()
    else:
        src_reshaped = src.permute(2, 0, 1).contiguous()
    src_reshaped = src_reshaped.view(l, sfm, sfn_aligned, vec_size)
    # Take abs max over vec_size dimension
    src_reshaped, _ = torch.abs(src_reshaped).max(dim=3)  # (l, m, sfn)
    # Multiply by norm_const and rcp_limits
    src_sfd_f32 = src_reshaped * norm_const * get_dtype_rcp_limits(d_dtype)
    # Permute to (m, sfn, l)
    src_sfd_f32 = src_sfd_f32.permute(1, 2, 0)
    # Convert fp32 -> f8 -> fp32 for src_sfd_f32
    src_sfd_f8_torch = torch.empty(*(l, sfm, sfn_aligned), dtype=torch.uint8, device=src.device).permute(1, 2, 0)
    src_sfd_f8 = from_dlpack(src_sfd_f8_torch, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    src_sfd_f8.element_type = _convert_to_cutlass_data_type(sf_dtype)
    src_sfd_f32_device = src_sfd_f32.to(src.device)
    ref_sfd_f32_tensor = from_dlpack(src_sfd_f32_device, assumed_align=16).mark_layout_dynamic(leading_dim=1)

    # 2. Convert sfd from fp32 to scale factor
    cute.testing.convert(ref_sfd_f32_tensor, src_sfd_f8)
    cute.testing.convert(src_sfd_f8, ref_sfd_f32_tensor)
    src_sfd_f32 = src_sfd_f32_device.cpu()
    # ref_sfd_f32 for fp32 reference check
    ref_sfd_f32, _ = create_sf_layout_tensor(l, sfm, n, vec_size)
    cvt_sf_MKL_to_M32x4xrm_K4xrk_L(
        from_dlpack(src_sfd_f32),
        from_dlpack(ref_sfd_f32),
    )

    # 3. Quantized output with scale factor
    # Compute reciprocal of src_sfd_f32 and multiply by norm_const
    src_sfd_f32_rcp = norm_const * src_sfd_f32.to(src.device).reciprocal()
    # Expand the sfn dimension by repeating each value sf_vec_size times
    # src_sfd_f32_rcp: (m, sfn, l) -> (m, sfn, sf_vec_size, l) -> (m, n, l)
    src_sfd_f32_rcp_expanded = src_sfd_f32_rcp.unsqueeze(2).expand(sfm, sfn_aligned, vec_size, l)
    src_sfd_f32_rcp_expanded = src_sfd_f32_rcp_expanded.reshape(sfm, sfn_aligned * vec_size, l)
    # Trim to exact n dimension if needed
    src_sfd_f32_rcp_expanded = src_sfd_f32_rcp_expanded[:, :n, :]
    # Apply scale to reference output: ref = ref * src_sfd_f32_rcp
    src_d_f32_torch = torch.einsum("mnl,mnl->mnl", src, src_sfd_f32_rcp_expanded)
    # Convert to d_dtype, then convert back to fp32 for reference check
    src_d_f8_torch = torch.empty(*(l, m, n), dtype=torch.uint8, device=src.device).permute(1, 2, 0)
    src_d_f8 = from_dlpack(src_d_f8_torch, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    src_d_f8.element_type = _convert_to_cutlass_data_type(d_dtype)
    src_d_f32_torch = src_d_f32_torch.to(src.device)
    src_d_f32 = from_dlpack(src_d_f32_torch, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    cute.testing.convert(src_d_f32, src_d_f8)
    cute.testing.convert(src_d_f8, src_d_f32)

    return (ref_sfd_f32, src_d_f32_torch)


def run_grouped_gemm_dswiglu_ref(
    a_ref: torch.Tensor,
    b_ref: torch.Tensor,
    c_ref: torch.Tensor,  # C tensor (intermediate from forward pass) in float32
    sfa_ref: torch.Tensor,
    sfb_ref: torch.Tensor,
    alpha_tensor: torch.Tensor,
    beta_tensor: torch.Tensor,
    prob_tensor: torch.Tensor,
    aligned_group_m_list: List[int],
    valid_m: int,
    generate_dbias: bool = False,
    generate_amax: bool = False,
    generate_sfd: bool = False,
    norm_const_tensor: Optional[torch.Tensor] = None,
    c_dtype: torch.dtype = torch.bfloat16,
    d_dtype: torch.dtype = torch.float32,
    sf_vec_size: int = 16,
    sf_dtype: torch.dtype = torch.float8_e8m0fnu,
    act_func: str = "dswiglu",
    situ_beta1: float = 4.0,
    situ_beta2: float = 25.0,
    geglu_alpha: float = 1.702,
    glu_clamp_min: float = -7.0,
    glu_clamp_max: float = 7.0,
    linear_offset: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Run reference implementation for grouped GEMM dGLU backward.

    Based on the reference in continugous_blockscaled_grouped_gemm_dswiglu_quant_fusion.py

    The dSwiGLU backward pass computes:
    1. GEMM: ref = alpha^2 * (SFA * A) @ (SFB * B)^T per group
    2. Deinterleave C tensor with 32-column swizzling into gate/input
       (gate in even blocks, input in odd blocks)
    3. Compute sigmoid and swish derivatives
    4. dprob = sum over chunks of (swish * c_input * ref)
    5. d2 = ref * prob * swish
    6. d1 = ref * prob * c_input * sig * (1 + c_gate * (1 - sig))
    7. Interleave d1 and d2 back into swizzled [M, 2N, L] layout

    :param a_ref: A tensor (tensor_m, k, 1) in float32
    :param b_ref: B tensor (n, k, l) in float32
    :param c_ref: C tensor (tensor_m, 2*n_out, 1) from forward pass in float32
    :param sfa_ref: Scale factor A tensor (tensor_m, k, 1) in float32
    :param sfb_ref: Scale factor B tensor (n, k, l) in float32
    :param alpha_tensor: Per-group alpha scaling (l,)
    :param beta_tensor: Per-group beta scaling (l,)
    :param prob_tensor: Per-row probability scaling (tensor_m, 1, 1)
    :param aligned_group_m_list: Aligned M values per group
    :param valid_m: Total valid M dimension
    :param generate_amax: Generate AMAX tensor
    :param generate_sfd: Generate SFD tensor
    :param norm_const_tensor: Normalization constant tensor (1,)
    :param c_dtype: Intermediate C tensor dtype
    :param d_dtype: Output D tensor dtype
    :param sf_vec_size: Scale factor vector size
    :param sf_dtype: Scale factor dtype
    :param act_func: Activation function (``"dswiglu"``, ``"dgeglu"`` or ``"dsituglu"``)
    :param situ_beta1: Gate tanh scale for dSiTU-GLU
    :param situ_beta2: Up-branch tanh scale for dSiTU-GLU
    :return: Dictionary of reference tensors
    """
    n, k, l = b_ref.shape
    ref_tensors = {}

    # Step 1: Compute GEMM per group with scale factors
    ref = torch.empty((1, valid_m, n), dtype=torch.float32, device=a_ref.device)
    start = 0
    for i, group_m in enumerate(aligned_group_m_list):
        end = start + group_m
        res_a = torch.einsum(
            "mk,mk->mk",
            a_ref[start:end, :, 0],
            sfa_ref[start:end, :, 0],
        )
        res_b = torch.einsum("nk,nk->nk", b_ref[:, :, i], sfb_ref[:, :, i])
        ref[0, start:end, :] = torch.einsum("mk,nk->mn", res_a * alpha_tensor[i].item(), res_b * alpha_tensor[i].item())
        start = end
    ref = ref.permute((1, 2, 0))  # shape [M, N, 1]

    # Step 2: Handle C tensor with 32-column swizzling
    # C is [M, N, 1] with blocks of 32 alternating gate/input
    c_full = torch.empty((valid_m, n * 2, 1), dtype=torch.float32, device=a_ref.device)
    start = 0
    for i, group_m in enumerate(aligned_group_m_list):
        end = start + group_m
        c_full[start:end, :, 0] = c_ref[start:end, :, 0] * (1.0 if act_func == "dgeglu" else beta_tensor[i].item())
        start = end

    group = 32
    assert n % 2 == 0, "N must be divisible by 2 (contains up and gate)"
    num_blocks_n = n // group

    # Build block indices for 2N and N
    cols_2n = torch.arange(n * 2, dtype=torch.long, device=a_ref.device)
    block_cols_2n = cols_2n.view((n * 2) // group, group)
    dest_idx_glu = block_cols_2n[0::2].reshape(-1)  # even blocks in 2N hold glu
    dest_idx_ab = block_cols_2n[1::2].reshape(-1)  # odd blocks in 2N hold ab

    cols_n = torch.arange(n, dtype=torch.long, device=a_ref.device)
    block_cols_n = cols_n.view(num_blocks_n, group)
    src_idx_n = block_cols_n.reshape(-1)

    # Deinterleave C into input/gate halves by 32-wide blocks
    c_input = c_full.index_select(dim=1, index=dest_idx_ab)  # shape [M, N, L]
    c_gate = c_full.index_select(dim=1, index=dest_idx_glu)  # shape [M, N, L]
    sig = torch.sigmoid(c_gate)
    if act_func == "dsituglu":
        gate_tanh = torch.tanh(c_gate / situ_beta1)
        up_tanh = torch.tanh(c_input / situ_beta2)
        gate_value = situ_beta1 * gate_tanh * sig
        up_value = situ_beta2 * up_tanh
        gate_grad = (1.0 - gate_tanh.square()) * sig
        gate_grad = gate_grad + situ_beta1 * gate_tanh * sig * (1.0 - sig)
        up_grad = 1.0 - up_tanh.square()
        ref_dprob = gate_value * up_value * ref
        prob = prob_tensor.expand(-1, n, -1)
        ab = ref * prob * gate_value * up_grad
        dswiglu = ref * prob * up_value * gate_grad
    elif act_func == "dgeglu":
        gate = c_gate.clamp(max=glu_clamp_max)
        up = c_input.clamp(min=glu_clamp_min, max=glu_clamp_max)
        sig = torch.sigmoid(geglu_alpha * gate)
        gated = gate * sig
        ref_dprob = ref * gated * (up + linear_offset)
        ab = ref * prob_tensor * gated * ((c_input >= glu_clamp_min) & (c_input <= glu_clamp_max))
        dswiglu = ref * prob_tensor * (up + linear_offset) * sig * (1 + geglu_alpha * gate * (1 - sig)) * (c_gate <= glu_clamp_max)
    else:
        swish = c_gate * sig
        ref_dprob = swish * c_input * ref
        prob = prob_tensor.expand(-1, n, -1)
        ab = ref * prob * swish
        dswiglu = ref * prob * c_input * sig * (1 + c_gate * (1 - sig))

    # Step 3: Compute dprob reference
    chunk_sums = [torch.sum(chunk, dim=1, keepdim=True) for chunk in torch.split(ref_dprob, 32, dim=1)]
    ref_dprob = torch.sum(torch.cat(chunk_sums, dim=1), dim=1, keepdim=True)  # (m, 1, l)
    ref_tensors["dprob_ref"] = ref_dprob

    # Step 5: Interleave [dswiglu, ab] back into swizzled [M, N, 1] by 32-wide blocks
    ref_d = torch.empty_like(c_full)
    # Place AB blocks at even positions
    ref_d.index_copy_(dim=1, index=dest_idx_ab, source=ab.index_select(dim=1, index=src_idx_n))
    # Place dswiglu blocks at odd positions
    ref_d.index_copy_(
        dim=1,
        index=dest_idx_glu,
        source=dswiglu.index_select(dim=1, index=src_idx_n),
    )

    ref_tensors["d_ref"] = ref_d.clone()

    if generate_dbias:
        ref_dbias = torch.zeros((l, n * 2, 1), dtype=torch.bfloat16, device=a_ref.device)
        start = 0
        for i, group_m in enumerate(aligned_group_m_list):
            end = start + group_m
            ref_dbias[i, :, 0] = ref_d[start:end, :, 0].sum(dim=0).to(torch.bfloat16)
            start = end
        ref_tensors["dbias_ref"] = ref_dbias

    # Step 6: Generate amax for FP4/BF16 output
    if generate_amax:
        ref_amax = torch.empty((l, 2, 1), dtype=torch.float32, device=a_ref.device)
        start = 0
        for i, group_m in enumerate(aligned_group_m_list):
            end = start + group_m
            if group_m == 0:
                # No kernel tile contributes to an empty expert's reduction.
                ref_amax[i].fill_(float("-inf"))
                continue
            ref_amax[i, 0] = torch.tensor(compute_reference_amax(dswiglu[start:end, :, 0].clone()))
            ref_amax[i, 1] = torch.tensor(compute_reference_amax(ab[start:end, :, 0].clone()))
            start = end
        ref_tensors["amax_ref"] = ref_amax

    # Step 7: Generate SFD for FP8 output
    if generate_sfd:
        norm_const = norm_const_tensor[0].item()
        ref_tensors["d_boundary"] = e8m0_boundary(ref_d, d_dtype, sf_vec_size, norm_const)
        sfd_row_ref_f32, d_ref_f32 = compute_reference_row_quant(ref_d, d_dtype, sf_dtype, sf_vec_size, norm_const)
        ref_tensors["sfd_row_ref"] = sfd_row_ref_f32.clone()
        ref_tensors["d_ref"] = d_ref_f32.clone()

        ref_d_col = ref_d.permute(2, 1, 0).contiguous().permute(1, 2, 0)
        ref_tensors["d_col_boundary"] = e8m0_boundary(ref_d_col, d_dtype, sf_vec_size, norm_const)
        sfd_col_ref_f32, d_col_ref_f32 = compute_reference_row_quant(ref_d_col, d_dtype, sf_dtype, sf_vec_size, norm_const)
        ref_tensors["sfd_col_ref"] = sfd_col_ref_f32.clone()
        ref_tensors["d_col_ref"] = d_col_ref_f32.clone()

    return ref_tensors


# =============================================================================
# Reference Checking
# =============================================================================


def e8m0_boundary(src: torch.Tensor, d_dtype: torch.dtype, vec_size: int, norm_const: float) -> torch.Tensor:
    """The power of two that the scale of each ``vec_size`` block along dim 1 sits on before E8M0 rounding, else 0.

    "On" is within 2**-16 (log2). E8M0 rounds up, so there the kernel's approximate math and the fp32 reference may land
    on either side: one gets this power of two, the other the next one.
    """
    amax = src.abs().unflatten(1, (-1, vec_size)).amax(dim=2).double()
    log_scale = torch.log2(amax * norm_const * get_dtype_rcp_limits(d_dtype))
    power = log_scale.round()
    return torch.where((log_scale - power).abs() <= 2.0**-16, torch.exp2(power), 0.0).float()


def scales_by_block(sf: torch.Tensor) -> torch.Tensor:
    """Undo the (32, 4, m / 128, 4, n / 128, l) scale factor layout: one scale per block, (m, n / 32, l)."""
    return sf.permute(2, 1, 0, 4, 3, 5).flatten(3, 4).flatten(0, 2).float().cpu()


def assert_mxfp8_close(codes, codes_ref, scales, scales_ref, boundary, atol, rtol, code_atol, code_rtol) -> None:
    """Compare FP8 codes (m, n, l) and their E8M0 scales (m, n / vec_size, l), blocked along dim 1.

    Only a block on a power of two (``boundary``, see ``e8m0_boundary``) may sit one exponent away from the
    reference, and only by crossing it: its scale is the other one of ``boundary`` and ``2 * boundary``, and all its
    codes move the other way.
    """
    boundary = boundary.cpu()
    blocks, blocks_ref = (t.cpu().float().unflatten(1, (boundary.shape[1], -1)) for t in (codes, codes_ref))
    scale_shift = torch.ones(boundary.shape)
    for shift, crossed in ((0.5, boundary), (2.0, 2 * boundary)):
        flipped = (scales_ref * shift == crossed) & torch.isclose(blocks * shift, blocks_ref, atol=code_atol, rtol=code_rtol).all(dim=2)
        scale_shift[flipped] = shift
    torch.testing.assert_close(blocks * scale_shift.unsqueeze(2), blocks_ref, atol=code_atol, rtol=code_rtol)

    # An all-zero block has the smallest scale, whose exact value does not matter.
    zero = scales_ref <= 2.0**-126
    torch.testing.assert_close(scales[zero], scales_ref[zero], atol=atol, rtol=rtol)
    torch.testing.assert_close(scales[~zero], (scales_ref * scale_shift)[~zero], atol=0, rtol=0)


def check_ref_grouped_gemm_dswiglu(
    inputs: Dict[str, Any],
    outputs: Dict[str, Any],
    cfg: Dict[str, Any],
    atol: float = 1e-1,
    rtol: float = 1e-2,
    skip_ref: bool = False,
) -> None:
    """Check grouped GEMM dSwiGLU result against reference.

    :param inputs: Dictionary of input tensors
    :param outputs: Dictionary of output tensors
    :param cfg: Configuration dictionary
    :param atol: Absolute tolerance
    :param rtol: Relative tolerance
    :param skip_ref: Skip reference check if True
    """
    if skip_ref:
        print("Skipping reference check for config: ", cfg)
        return

    # Run reference
    ref_tensors = run_grouped_gemm_dswiglu_ref(
        a_ref=inputs["a_ref"].to(torch.float32),
        b_ref=inputs["b_ref"].to(torch.float32),
        c_ref=inputs["c_tensor"].to(torch.float32),
        sfa_ref=inputs["sfa_ref"].to(torch.float32),
        sfb_ref=inputs["sfb_ref"].to(torch.float32),
        alpha_tensor=inputs["alpha_tensor"],
        beta_tensor=inputs["beta_tensor"],
        prob_tensor=inputs["prob_tensor"],
        aligned_group_m_list=inputs["aligned_group_m_list"],
        valid_m=inputs["valid_m"],
        generate_dbias=(outputs.get("dbias_tensor") is not None),
        generate_amax=(outputs.get("amax_tensor") is not None),
        generate_sfd=(outputs.get("sfd_row_tensor") is not None),
        norm_const_tensor=inputs.get("norm_const_tensor"),
        c_dtype=cfg["c_dtype"],
        d_dtype=cfg["d_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        sf_dtype=cfg["sf_dtype"],
        act_func=cfg.get("act_func", "dswiglu"),
        situ_beta1=cfg.get("situ_beta1", 4.0),
        situ_beta2=cfg.get("situ_beta2", 25.0),
        geglu_alpha=cfg.get("geglu_alpha", 1.702),
        glu_clamp_min=cfg.get("glu_clamp_min", -7.0),
        glu_clamp_max=cfg.get("glu_clamp_max", 7.0),
        linear_offset=cfg.get("linear_offset", 1.0),
    )

    torch.cuda.synchronize()

    # Check dprob output
    if ref_tensors.get("dprob_ref") is not None and outputs.get("dprob_tensor") is not None:
        dprob_gpu = outputs["dprob_tensor"][: inputs["valid_m"]]
        dprob_ref = ref_tensors["dprob_ref"]
        torch.testing.assert_close(
            dprob_gpu.cpu().float(),
            dprob_ref.cpu().float(),
            atol=atol,
            rtol=rtol,
        )

    if ref_tensors.get("dbias_ref") is not None and outputs.get("dbias_tensor") is not None:
        max_m = max(inputs["aligned_group_m_list"])
        use_2cta_instrs = cfg["mma_tiler_mn"][0] == 256
        num_tiles_per_expert = max_m // (cfg["mma_tiler_mn"][0] // (2 if use_2cta_instrs else 1))
        dbias_ref = ref_tensors["dbias_ref"].cpu().float()
        # Mirror the standalone kernel's BF16 atomicAdd tolerance scaling.
        dbias_atol = dbias_ref.abs().max().item() * 0.008 * (num_tiles_per_expert**0.5)
        dbias_atol = max(dbias_atol, atol)
        torch.testing.assert_close(
            outputs["dbias_tensor"].cpu().float(),
            dbias_ref,
            atol=dbias_atol,
            rtol=rtol,
        )

    if cfg["d_dtype"] in [torch.float32, torch.float16, torch.bfloat16]:
        # Check amax
        if ref_tensors.get("amax_ref") is not None and outputs.get("amax_tensor") is not None:
            amax_gpu = outputs["amax_tensor"]
            amax_ref = ref_tensors["amax_ref"]
            torch.testing.assert_close(
                amax_gpu.cpu(),
                amax_ref.cpu(),
                atol=atol,
                rtol=rtol,
            )

        # Check D tensor
        if ref_tensors.get("d_ref") is not None:
            d_gpu = outputs["d_row_tensor"][: inputs["valid_m"]]
            d_ref = ref_tensors["d_ref"]
            torch.testing.assert_close(
                d_gpu.cpu().float(),
                d_ref.cpu().to(cfg["d_dtype"]).to(torch.float32),
                atol=atol,
                rtol=rtol,
            )

    elif cfg["d_dtype"] in [torch.float8_e4m3fn, torch.float8_e5m2]:
        # FP8 outputs can differ by one quantization bucket from the exact
        # reference because the kernel uses fast approximate sigmoid/reciprocal
        # math before the final FP8 conversion. Use dtype-aware tolerances for
        # the quantized D comparisons while keeping stricter checks for SFD.
        if cfg["d_dtype"] == torch.float8_e4m3fn:
            fp8_d_atol = max(atol, 0.125)
            fp8_d_rtol = max(rtol, 0.125)
        else:
            fp8_d_atol = max(atol, 0.25)
            fp8_d_rtol = max(rtol, 0.25)

        if ref_tensors.get("sfd_row_ref") is not None:  # generate_sfd
            tolerances = dict(atol=atol, rtol=rtol, code_atol=fp8_d_atol, code_rtol=fp8_d_rtol)
            # Check D (row) and sfd_row
            assert_mxfp8_close(
                outputs["d_row_tensor"],
                ref_tensors["d_ref"].to(cfg["d_dtype"]),
                scales_by_block(outputs["sfd_row_tensor"]),
                scales_by_block(ref_tensors["sfd_row_ref"]),
                ref_tensors["d_boundary"],
                **tolerances,
            )

            # Check d_col and sfd_col
            if cfg["discrete_col_sfd"]:
                group_n_tile_list = [group // 128 for group in inputs["aligned_group_m_list"]]
                m_tile = ref_tensors["sfd_col_ref"].shape[2]

                sfd_col_torch_gpu_f8 = outputs["sfd_col_tensor"].cpu().to(torch.float32)
                sfd_col_ref_f32 = ref_tensors["sfd_col_ref"].cpu().to(torch.float32)

                sfd_col_gpu = torch.empty_like(sfd_col_ref_f32)  # in the layout of the reference
                res_real_idx = 0
                cumsum_n = 0
                total_n = sum(group_n_tile_list)
                for n_tile in group_n_tile_list:
                    for m_idx in range(m_tile):
                        for n_idx in range(n_tile):
                            res_real_m_idx = res_real_idx // total_n
                            res_real_n_idx = res_real_idx % total_n

                            ref_real_n_idx = n_idx + cumsum_n
                            sfd_col_gpu[:, :, m_idx, :, ref_real_n_idx, :] = sfd_col_torch_gpu_f8[:, :, res_real_m_idx, :, res_real_n_idx, :]
                            res_real_idx += 1
                    cumsum_n += n_tile
            else:
                sfd_col_gpu = outputs["sfd_col_tensor"]
            assert_mxfp8_close(
                outputs["d_col_tensor"].permute(1, 0, 2),
                ref_tensors["d_col_ref"].to(cfg["d_dtype"]),
                scales_by_block(sfd_col_gpu),
                scales_by_block(ref_tensors["sfd_col_ref"]),
                ref_tensors["d_col_boundary"],
                **tolerances,
            )
        else:
            # Non-generate_sfd path
            if ref_tensors.get("d_ref") is not None:
                d_gpu = outputs["d_row_tensor"][: inputs["valid_m"]]
                d_ref = ref_tensors["d_ref"][: inputs["valid_m"]]
                torch.testing.assert_close(
                    d_gpu.cpu().float(),
                    d_ref.cpu().to(cfg["d_dtype"]).to(torch.float32),
                    atol=fp8_d_atol,
                    rtol=fp8_d_rtol,
                )
    else:
        raise NotImplementedError(f"Unsupported dtype: {cfg['d_dtype']}")

    if outputs.get("h_tensor") is not None:
        check_ref_dglu_h(inputs, outputs, cfg, atol=atol, rtol=rtol)


def allocate_dglu_h_tensors(tensor_m: int, n: int, d_dtype: torch.dtype, sf_vec_size: int = 32) -> Dict[str, torch.Tensor]:
    """The optional dSwiGLU h output: h (tensor_m, n, 1) in D's dtype and its column scales, one E8M0 scale per 32-row
    block of a column, set to NaN so that a scale the kernel does not write fails the check."""
    _, h_tensor = create_and_permute_tensor(1, tensor_m, n, False, d_dtype)
    sfh_col_tensor = torch.full((tensor_m * n // sf_vec_size,), 0xFF, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
    return {"h_tensor": h_tensor, "sfh_col_tensor": sfh_col_tensor}


def check_ref_dglu_h(inputs: Dict[str, Any], outputs: Dict[str, Any], cfg: Dict[str, Any], atol: float = 1e-1, rtol: float = 1e-2) -> None:
    """Reconstruct the selected activation and check the per-expert column scales and codes."""
    rows, n = inputs["valid_m"], cfg["n"]
    group_rows = inputs["aligned_group_m_list"]
    c = inputs["c_tensor"][:rows, :, 0].float().view(rows, n // 32, 2, 32)
    gate, up = c.unbind(2)
    if cfg.get("act_func") == "dgeglu":
        gate = gate.clamp(max=cfg["glu_clamp_max"])
        up = up.clamp(min=cfg["glu_clamp_min"], max=cfg["glu_clamp_max"])
        activation = gate * torch.sigmoid(cfg["geglu_alpha"] * gate) * (up + cfg["linear_offset"])
    else:
        beta = inputs["beta_tensor"].repeat_interleave(torch.tensor(group_rows, device=inputs["beta_tensor"].device)).view(rows, 1, 1)
        gate, up = gate * beta, up * beta
        if cfg.get("act_func") == "dsituglu":
            b1, b2 = cfg["situ_beta1"], cfg["situ_beta2"]
            activation = b1 * torch.tanh(gate / b1) * torch.sigmoid(gate) * (b2 * torch.tanh(up / b2))
        else:
            activation = gate * torch.sigmoid(gate) * up
    h = activation.reshape(rows, n)
    if inputs["prob_tensor"] is not None:
        h = h * inputs["prob_tensor"][:rows].view(rows, 1)
    norm_const = inputs["norm_const_tensor"][0].item()
    sf_ref, h_ref = compute_reference_row_quant(h.t().contiguous().unsqueeze(-1), cfg["d_dtype"], cfg["sf_dtype"], cfg["sf_vec_size"], norm_const)
    # Both scale layouts to (n, rows / 32): the reference's for the whole (n, rows) operand, the kernel's per expert.
    sf_ref = sf_ref[..., 0].permute(2, 1, 0, 4, 3).reshape(n, rows // 32)
    experts = outputs["sfh_col_tensor"].float().split([m * n // 32 for m in group_rows])
    sf = torch.cat([e.view(n // 128, m // 128, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(n, m // 32) for e, m in zip(experts, group_rows)], dim=1)
    torch.testing.assert_close(sf.cpu(), sf_ref.cpu(), atol=0, rtol=0)
    fp8_atol, fp8_rtol = (max(atol, 0.125), max(rtol, 0.125)) if cfg["d_dtype"] == torch.float8_e4m3fn else (max(atol, 0.25), max(rtol, 0.25))
    h_gpu = outputs["h_tensor"].reshape(rows, n).t().float()
    torch.testing.assert_close(h_gpu.cpu(), h_ref[:, :, 0].to(cfg["d_dtype"]).float().cpu(), atol=fp8_atol, rtol=fp8_rtol)


# =============================================================================
# Focused Rubin MXFP8 clamped dGLU regression helpers
# =============================================================================


def make_rubin_mxfp8_dglu_problem(*, discrete):
    # Reuse the already-tested forward fixture's exactly representable C,
    # including +/-L and out-of-range values in alternating 32-column blocks.
    p = make_rubin_mxfp8_glu_problem(discrete=discrete, with_prob=True)
    p["c"].copy_(p["c_ref"].bfloat16())
    p["n"] //= 2
    total_m, experts = p["c"].shape[0], len(p["aligned_m"])
    _, b = create_and_permute_tensor(experts, p["n"], p["k"], False, torch.float8_e4m3fn)
    values = torch.zeros_like(b, dtype=torch.float32)
    levels = torch.tensor([0.25, 0.5, 1.0, 2.0], device="cuda")
    cols = torch.arange(p["n"], device="cuda")[:, None]
    selectors = torch.arange(32, device="cuda")[None, :]
    for expert in range(experts):
        values[:, :32, expert] = levels[(cols + selectors + expert) % len(levels)]
    b.copy_(values.to(b.dtype))
    p["b"] = b
    p["sfb"] = make_mxfp8_constant_scales(experts, p["n"], p["k"], 2.0)
    if discrete:
        p["b_list"] = [b[:, :, expert].clone(memory_format=torch.contiguous_format) for expert in range(experts)]
        p["sfb_list"] = [make_mxfp8_constant_scales(1, p["n"], p["k"], 2.0) for _ in range(experts)]
        p["b_ptrs"] = torch.tensor([weight.data_ptr() for weight in p["b_list"]], device="cuda", dtype=torch.int64)
        p["sfb_ptrs"] = torch.tensor([sf.data_ptr() for sf in p["sfb_list"]], device="cuda", dtype=torch.int64)
    # dGeGLU C is already scaled by the forward operation. beta is deliberately
    # nonunit: applying it again would corrupt the activation and its derivative.
    p["beta"] = torch.tensor([0.5, 2.0, 4.0], device="cuda")
    p["dprob"] = torch.zeros((total_m, 1, 1), dtype=torch.float32, device="cuda")
    p["amax"] = torch.empty((experts, 2, 1), dtype=torch.float32, device="cuda")
    # Unlike the forward API, MXFP8 dGLU requires quantized FP8 D outputs.
    dtype = torch.float8_e4m3fn
    _, p["d_row"] = create_and_permute_tensor(1, total_m, p["n"] * 2, False, dtype)
    _, p["d_col"] = create_and_permute_tensor(1, total_m, p["n"] * 2, False, dtype)
    p["sfd_row"] = make_mxfp8_constant_scales(1, total_m, p["n"] * 2, 1.0)
    p["sfd_col"] = make_mxfp8_constant_scales(1, p["n"] * 2, total_m, 1.0)
    p["norm"] = torch.ones(1, device="cuda")
    return p


def rubin_mxfp8_dglu_reference(p, parameters):
    params = RUBIN_MXFP8_DEFAULTS | parameters
    m = p["c"].shape[0]
    upstream = torch.empty((m, p["n"]), device="cuda", dtype=torch.float32)
    start = 0
    for expert, padded in enumerate(p["aligned_m"]):
        a = p["a"][start : start + padded, :, 0].float() * 0.5
        b = (p["b_list"][expert] if p["discrete"] else p["b"][:, :, expert]).float() * 2.0
        # The dGLU contract scales BOTH GEMM operands by alpha. This is distinct
        # from activation geglu_alpha and is required for dC and dprob alike.
        upstream[start : start + padded] = (a @ b.T) * p["alpha"][expert].square()
        start += padded
    with torch.enable_grad():
        c = p["c"].squeeze(-1).float().detach().requires_grad_()
        probability = p["prob"].squeeze(-1).float().detach().requires_grad_()
        pairs = c.reshape(m, p["n"] // 32, 2, 32)
        gate = pairs[:, :, 0, :].reshape(m, p["n"])
        up = pairs[:, :, 1, :].reshape(m, p["n"])
        # FE retains derivative 1 at the clamp boundaries. Select the original
        # input at equality explicitly: torch.clamp uses derivative 0 in PyTorch 2.14+.
        gate = torch.where(gate > params["glu_clamp_max"], params["glu_clamp_max"], gate)
        up = torch.where(up < params["glu_clamp_min"], params["glu_clamp_min"], up)
        up = torch.where(up > params["glu_clamp_max"], params["glu_clamp_max"], up)
        unweighted = gate * torch.sigmoid(params["geglu_alpha"] * gate) * (up + params["linear_offset"])
        output = unweighted * probability
        dc, dprob = torch.autograd.grad(output, (c, probability), grad_outputs=upstream)
        dprob_scale = (unweighted.detach() * upstream).abs().sum(dim=1, keepdim=True)
    return dc.unsqueeze(-1), dprob.unsqueeze(-1), dprob_scale.unsqueeze(-1)


def _check_rubin_mxfp8_dprob(p, expected, scale):
    rows = p["valid_rows"]
    error = (p["dprob"][rows] - expected[rows]).abs()
    bound = scale[rows] * 2e-5 + 1e-6
    assert torch.all(error <= bound), f"dprob max error {error.max().item()}, max allowed bound {bound.max().item()}"
    # Routing probability zero must zero dC but must NOT zero dprob.
    zero_prob = p["prob"][rows, 0, 0] == 0
    assert torch.any(expected[rows][zero_prob].abs() > 1.0)


def _check_rubin_mxfp8_dglu_amax(p, expected):
    grouped = expected.squeeze(-1).reshape(-1, p["n"] // 32, 2, 32)
    start = 0
    for expert, padded in enumerate(p["aligned_m"]):
        for branch in range(2):
            maximum = grouped[start : start + padded, :, branch, :].abs().max()
            torch.testing.assert_close(p["amax"][expert, branch, 0], maximum, rtol=2e-5, atol=1e-7)
        start += padded


def check_rubin_mxfp8_dglu_quantized(p, parameters):
    expected, dprob, dprob_scale = rubin_mxfp8_dglu_reference(p, parameters)
    _check_rubin_mxfp8_dprob(p, dprob, dprob_scale)
    if p["amax"] is not None:
        _check_rubin_mxfp8_dglu_amax(p, expected)
    check_mxfp8_quantized_output(expected, row_output=p["d_row"], col_output=p["d_col"], row_scales=p["sfd_row"], col_scales=p["sfd_col"])
