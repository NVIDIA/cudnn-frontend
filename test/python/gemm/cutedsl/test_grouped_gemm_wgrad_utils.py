# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Utilities for grouped GEMM wgrad FE API tests."""

from typing import Any, Dict, Optional, Tuple

import pytest
import torch
from core.cutedsl.test_fe_api_utils import ceil_div


def _skip_unless_e5m3_supported():
    """E5M3 scales need Rubin plus an internal cutlass-dsl build.

    Shared by the glu, dglu, quant and wgrad e5m3 guard tests -- those are the
    only four APIs that expose ``sf_fp8_dtype_override``.
    """
    try:
        import cutlass

        from cudnn.api_base import get_device_type
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")
    if get_device_type() != "rubin":
        pytest.skip("e5m3 scale factors require Rubin (SM107)")
    if not hasattr(cutlass, "FloatNV8E5M3FNU"):
        pytest.skip("cutlass-dsl build does not provide FloatNV8E5M3FNU")


GROUPED_GEMM_WGRAD_PARAM_MARKS_FP4 = [
    pytest.mark.parametrize("ab_dtype", [torch.float4_e2m1fn_x2]),
    pytest.mark.parametrize("wgrad_dtype", [torch.bfloat16]),
    pytest.mark.parametrize("acc_dtype", [torch.float32]),
    pytest.mark.parametrize("mma_tiler_mn", [(128, 128), (256, 256)]),
    pytest.mark.parametrize("cluster_shape_mn", [(1, 1), (2, 1)]),
    pytest.mark.parametrize("sf_vec_size", [16]),
    pytest.mark.parametrize("sf_dtype", [torch.float8_e4m3fn]),
    pytest.mark.parametrize("sf_fp8_dtype_override", [None, "e5m3"], ids=["sf_e4m3", "sf_e5m3"]),
]

GROUPED_GEMM_WGRAD_PARAM_MARKS_FP8 = [
    pytest.mark.parametrize("ab_dtype", [torch.float8_e4m3fn]),
    pytest.mark.parametrize("wgrad_dtype", [torch.bfloat16]),
    pytest.mark.parametrize("acc_dtype", [torch.float32]),
    pytest.mark.parametrize("mma_tiler_mn", [(128, 128), (256, 256)]),
    pytest.mark.parametrize("cluster_shape_mn", [(1, 1), (2, 1)]),
    pytest.mark.parametrize("sf_vec_size", [32]),
    pytest.mark.parametrize("sf_dtype", [torch.float8_e8m0fnu]),
]


def with_grouped_gemm_wgrad_params_fp4(func):
    for mark in reversed(GROUPED_GEMM_WGRAD_PARAM_MARKS_FP4):
        func = mark(func)
    return func


def with_grouped_gemm_wgrad_params_fp8(func):
    for mark in reversed(GROUPED_GEMM_WGRAD_PARAM_MARKS_FP8):
        func = mark(func)
    return func


def _wgrad_round_up(a: int, b: int) -> int:
    return ceil_div(a, b) * b


def _wgrad_create_fp8_tensor(shape: tuple, data_dtype: torch.dtype) -> torch.Tensor:
    elem_cnt = 1
    for s in shape:
        elem_cnt *= s
    return torch.randint(-1, 2, (elem_cnt,), dtype=torch.bfloat16, device="cuda").to(data_dtype).reshape(shape)


def _wgrad_create_fp4_tensor(
    logical_shape: tuple,
    packed_dim: int = -1,
    *,
    return_logical: bool = False,
):
    fp4_nibble_map = {0: 0x0, 1: 0x2, -1: 0xA}
    ndim = len(logical_shape)
    packed_dim = packed_dim % ndim
    assert logical_shape[packed_dim] % 2 == 0

    idx_tensor = torch.randint(-1, 2, logical_shape, dtype=torch.int8, device="cuda")
    nibbles = torch.zeros_like(idx_tensor, dtype=torch.uint8, device="cuda")
    for val, nib in fp4_nibble_map.items():
        nibbles[idx_tensor == val] = nib

    need_perm = packed_dim != ndim - 1
    if need_perm:
        perm_to_last = list(range(ndim))
        perm_to_last[packed_dim], perm_to_last[-1] = perm_to_last[-1], perm_to_last[packed_dim]
        nibbles = nibbles.permute(perm_to_last).contiguous()

    packed_uint8 = (nibbles[..., 1::2] << 4) | nibbles[..., ::2]
    tensor = packed_uint8.view(torch.float4_e2m1fn_x2)

    if need_perm:
        inv_perm = list(range(ndim))
        inv_perm[packed_dim], inv_perm[-1] = inv_perm[-1], inv_perm[packed_dim]
        tensor = tensor.permute(inv_perm)
    if return_logical:
        return tensor, idx_tensor.to(torch.float32)
    return tensor


def _wgrad_create_scale_tensor(shape: tuple, scale_dtype: torch.dtype) -> torch.Tensor:
    elem_cnt = 1
    for s in shape:
        elem_cnt *= s
    return torch.randint(1, 3, (elem_cnt,), dtype=torch.float32, device="cuda").to(scale_dtype).reshape(shape)


def _wgrad_to_blocked(scale_2d: torch.Tensor) -> torch.Tensor:
    rows, cols = scale_2d.shape
    row_blocks = ceil_div(rows, 128)
    col_blocks = ceil_div(cols, 4)
    padded_rows = row_blocks * 128
    padded_cols = col_blocks * 4

    if (rows, cols) == (padded_rows, padded_cols):
        padded = scale_2d
    else:
        padded = torch.zeros((padded_rows, padded_cols), dtype=scale_2d.dtype, device=scale_2d.device)
        padded[:rows, :cols] = scale_2d

    blocks = padded.view(row_blocks, 128, col_blocks, 4).permute(0, 2, 1, 3)
    rearranged = blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)
    return rearranged.flatten()


def _wgrad_cat_byte_reinterpretable(tensors: list, dim: int = 0) -> torch.Tensor:
    first = tensors[0]
    if first.is_floating_point() and first.element_size() == 1:
        return torch.cat([t.view(torch.uint8) for t in tensors], dim=dim).view(first.dtype)
    return torch.cat(tensors, dim=dim)


def _wgrad_assemble_scales_2d2d(raw_scales: list, non_k_size: int) -> torch.Tensor:
    flat_parts = [_wgrad_to_blocked(scale) for scale in raw_scales]
    all_flat = _wgrad_cat_byte_reinterpretable(flat_parts, dim=0)
    return all_flat.reshape(_wgrad_round_up(non_k_size, 128), -1)


def _wgrad_independent_reference(
    logical_a: torch.Tensor,
    logical_b: torch.Tensor,
    raw_scale_a: list,
    raw_scale_b: list,
    group_k_list: list,
    sf_vec_size: int,
    output_dtype: torch.dtype,
    global_scale_a: torch.Tensor | None = None,
    global_scale_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference grouped WGrad without the architecture-specific grouped kernel."""
    outputs = []
    token_offset = 0
    for expert_idx, tokens_i in enumerate(group_k_list):
        token_end = token_offset + tokens_i
        scale_a = raw_scale_a[expert_idx].float().repeat_interleave(sf_vec_size, dim=1)[:, :tokens_i]
        scale_b = raw_scale_b[expert_idx].float().repeat_interleave(sf_vec_size, dim=1)[:, :tokens_i].T
        a_i = logical_a[:, token_offset:token_end].float() * scale_a
        b_i = logical_b[token_offset:token_end, :].float() * scale_b
        output_i = a_i @ b_i
        if global_scale_a is not None:
            assert global_scale_b is not None
            output_i = output_i * global_scale_a[expert_idx] * global_scale_b[expert_idx]
        outputs.append(output_i.to(output_dtype))
        token_offset = token_end
    return torch.stack(outputs)


def wgrad_to_ragged_layout(mat_2d: torch.Tensor, group_k_list: list, k_dim: int) -> torch.Tensor:
    """Repack a Tensor2D input into expert-major physical layout."""
    ndim = mat_2d.dim()
    k_dim = k_dim % ndim
    k_is_packed_axis = mat_2d.dtype == torch.float4_e2m1fn_x2 and mat_2d.stride()[k_dim] == 1
    expected_storage = sum(group_k_list) // 2 if k_is_packed_axis else sum(group_k_list)
    assert expected_storage == mat_2d.shape[k_dim]

    if mat_2d.stride()[k_dim] != 1:
        return mat_2d

    if k_dim != ndim - 1:
        perm = list(range(ndim))
        perm[k_dim], perm[-1] = perm[-1], perm[k_dim]
        mat_perm = mat_2d.permute(perm).contiguous()
    else:
        mat_perm = mat_2d.contiguous()

    if mat_perm.dtype == torch.float4_e2m1fn_x2:
        view = mat_perm.view(torch.uint8)
        parts = []
        offset = 0
        for k in group_k_list:
            assert k % 2 == 0
            k_bytes = k // 2
            parts.append(view[..., offset : offset + k_bytes].contiguous().reshape(-1))
            offset += k_bytes
        ragged = torch.cat(parts, dim=0).view(view.shape).view(torch.float4_e2m1fn_x2)
    else:
        parts = []
        offset = 0
        for k in group_k_list:
            parts.append(mat_perm[..., offset : offset + k].contiguous().reshape(-1))
            offset += k
        ragged = torch.cat(parts, dim=0).view(mat_perm.shape)

    if k_dim != ndim - 1:
        inv_perm = list(range(ndim))
        inv_perm[k_dim], inv_perm[-1] = inv_perm[-1], inv_perm[k_dim]
        ragged = ragged.permute(inv_perm)

    return ragged


def grouped_gemm_wgrad_init(
    ab_dtype: torch.dtype,
    wgrad_dtype: torch.dtype,
    acc_dtype: torch.dtype,
    mma_tiler_mn: Tuple[int, int],
    cluster_shape_mn: Tuple[int, int],
    sf_vec_size: int,
    sf_dtype: torch.dtype,
) -> Dict[str, Any]:
    major, minor = torch.cuda.get_device_capability()
    compute_capability = major * 10 + minor
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(major):
        pytest.skip(f"Environment not supported: requires compute capability >= 100, found {compute_capability}")

    group_k_list = [256, 384]
    if compute_capability == 107 and ab_dtype == torch.float4_e2m1fn_x2:
        # The upstream Rubin FP4 wgrad contract requires each expert K to be
        # a multiple of its fixed 256-token padding granularity.
        group_k_list = [256, 512]

    return {
        "m": 384,
        "n": 640,
        "l": 2,
        "group_k_list": group_k_list,
        "ab_dtype": ab_dtype,
        "wgrad_dtype": wgrad_dtype,
        "acc_dtype": acc_dtype,
        "mma_tiler_mn": mma_tiler_mn,
        "cluster_shape_mn": cluster_shape_mn,
        "sf_vec_size": sf_vec_size,
        "sf_dtype": sf_dtype,
        "tolerance": 0.1 if ab_dtype != torch.float4_e2m1fn_x2 else 0.2,
    }


def allocate_grouped_gemm_wgrad_tensors(cfg: Dict[str, Any], pad_tokens: int = 0, expert_scales: Optional[list] = None) -> Dict[str, Any]:
    """Operands and reference for ``cfg``. ``pad_tokens`` adds A/B tokens after the last offset (zero scale columns);
    ``expert_scales`` gives every scale factor of expert e the value ``expert_scales[e]`` (default: random 1 or 2)."""
    m, n, l = cfg["m"], cfg["n"], cfg["l"]
    major, minor = torch.cuda.get_device_capability()
    compute_capability = major * 10 + minor
    group_k_list = cfg["group_k_list"]
    tokens_sum = sum(group_k_list) + pad_tokens
    ab_dtype = cfg["ab_dtype"]
    sf_dtype = cfg["sf_dtype"]
    sf_vec_size = cfg["sf_vec_size"]

    is_fp4 = ab_dtype == torch.float4_e2m1fn_x2
    if is_fp4:
        a_tensor, logical_a = _wgrad_create_fp4_tensor(
            (m, tokens_sum),
            packed_dim=-1,
            return_logical=True,
        )
        b_tensor, logical_b = _wgrad_create_fp4_tensor(
            (tokens_sum, n),
            packed_dim=0,
            return_logical=True,
        )
        has_global_scale = sf_vec_size == 16
    else:
        a_tensor = _wgrad_create_fp8_tensor((m, tokens_sum), ab_dtype)
        b_tensor = _wgrad_create_fp8_tensor((tokens_sum, n), ab_dtype).T.contiguous().T
        logical_a = a_tensor.float()
        logical_b = b_tensor.float()
        has_global_scale = False

    offsets_tensor = torch.tensor([sum(group_k_list[: i + 1]) for i in range(l)], dtype=torch.int32, device="cuda")

    def expert_scale(rows: int, expert_idx: int) -> torch.Tensor:
        shape = (rows, ceil_div(group_k_list[expert_idx], sf_vec_size))
        if expert_scales is None:
            return _wgrad_create_scale_tensor(shape, sf_dtype)
        return torch.full(shape, expert_scales[expert_idx], dtype=torch.float32, device="cuda").to(sf_dtype)

    def assemble_scales(raw_scales: list, rows: int) -> torch.Tensor:
        # Each expert's scale factors are their own block of whole 128x4 atoms. With every non-empty expert starting on
        # an atom boundary (4 * sf_vec_size tokens), the blocks plus zero columns for the trailing tokens make up exactly
        # the (round_up(rows, 128), round_up(ceil(tokens / sf_vec_size), 4)) tensor the API expects.
        scale_cols = _wgrad_round_up(ceil_div(tokens_sum, sf_vec_size), 4)
        tail_cols = scale_cols - sum(_wgrad_round_up(scale.shape[1], 4) for scale in raw_scales)
        tail = [torch.zeros((rows, tail_cols), dtype=sf_dtype, device="cuda")] if tail_cols > 0 else []
        scales = _wgrad_assemble_scales_2d2d(raw_scales + tail, rows)
        assert scales.shape[1] == scale_cols, f"groups {group_k_list}: a non-empty expert does not start on a {4 * sf_vec_size}-token scale-factor atom"
        return scales

    raw_scale_a = [expert_scale(m, expert_idx) for expert_idx in range(len(group_k_list))]
    raw_scale_b = [expert_scale(n, expert_idx) for expert_idx in range(len(group_k_list))]
    sfa_tensor = assemble_scales(raw_scale_a, m)
    sfb_tensor = assemble_scales(raw_scale_b, n)

    global_scale_a = torch.randint(1, 3, (l,), dtype=torch.float32, device="cuda") if has_global_scale else None
    global_scale_b = torch.randint(1, 3, (l,), dtype=torch.float32, device="cuda") if has_global_scale else None

    ref_result = None
    if compute_capability == 107 or pad_tokens or expert_scales is not None:
        # torch.nn.functional.scaled_grouped_mm currently launches an
        # architecture-incompatible TMA/TMEM kernel on Rubin and reports the
        # failure only at the next CUDA synchronization point. Layouts with
        # trailing tokens or per-expert scales also use this reference.
        ref_result = _wgrad_independent_reference(
            logical_a,
            logical_b,
            raw_scale_a,
            raw_scale_b,
            group_k_list,
            sf_vec_size,
            cfg["wgrad_dtype"],
            global_scale_a,
            global_scale_b,
        )
    else:
        try:
            from torch.nn.functional import scaled_grouped_mm, ScalingType, SwizzleType

            scale_a_arg = sfa_tensor
            scale_b_arg = sfb_tensor
            recipe_a = ScalingType.BlockWise1x32
            recipe_b = ScalingType.BlockWise1x32
            if has_global_scale:
                scale_a_arg = [sfa_tensor, global_scale_a]
                scale_b_arg = [sfb_tensor, global_scale_b]
                recipe_a = [ScalingType.BlockWise1x16, ScalingType.TensorWise]
                recipe_b = [ScalingType.BlockWise1x16, ScalingType.TensorWise]

            ref_result = scaled_grouped_mm(
                a_tensor,
                b_tensor,
                scale_a=scale_a_arg,
                scale_recipe_a=recipe_a,
                scale_b=scale_b_arg,
                scale_recipe_b=recipe_b,
                swizzle_a=SwizzleType.SWIZZLE_32_4_4,
                swizzle_b=SwizzleType.SWIZZLE_32_4_4,
                offs=offsets_tensor,
                output_dtype=cfg["wgrad_dtype"],
            )
        except (ImportError, ValueError, RuntimeError) as exc:
            if not isinstance(exc, ImportError) and "No gemm implementation was found" not in str(exc):
                raise
            ref_result = None
    # Keep a reference-kernel failure from being reported later as a failure
    # in GroupedGemmWgradSm100.check_support() or execute().
    torch.cuda.synchronize()

    return {
        "a_tensor": a_tensor,
        "b_tensor": b_tensor,
        "sfa_tensor": sfa_tensor,
        "sfb_tensor": sfb_tensor,
        "offsets_tensor": offsets_tensor,
        "global_scale_a": global_scale_a,
        "global_scale_b": global_scale_b,
        "ref_result": ref_result,
    }


def allocate_grouped_gemm_wgrad_output(cfg: Dict[str, Any], accumulate_on_output: bool = False) -> torch.Tensor:
    shape = (cfg["l"], cfg["m"], cfg["n"])
    if accumulate_on_output:
        return torch.zeros(shape, dtype=cfg["wgrad_dtype"], device="cuda")
    return torch.empty(shape, dtype=cfg["wgrad_dtype"], device="cuda")


def check_ref_grouped_gemm_wgrad(wgrad_tensor: torch.Tensor, ref_result: torch.Tensor, tolerance: float = 0.1) -> None:
    if ref_result is None:
        return
    torch.testing.assert_close(
        wgrad_tensor.to(torch.float32).cpu(),
        ref_result.to(torch.float32).cpu(),
        atol=tolerance,
        rtol=tolerance,
    )
