# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public wrappers for the CuTe DSL block-sparse attention kernels."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Optional, Union

import torch

from cudnn.api_base import TupleDict

if TYPE_CHECKING:
    from ._bwd_metadata import BsaBackwardMetadata
    from .kpage import KPageLayout


def _validate_layout(layout: str) -> None:
    if layout not in {"bhsd", "bshd"}:
        raise ValueError(f"layout must be 'bhsd' or 'bshd', got {layout!r}")


def _as_bhsd(t: Optional[torch.Tensor], layout: str) -> Optional[torch.Tensor]:
    """View a tensor of the given layout as BHSD."""
    return t if t is None or layout == "bhsd" else t.transpose(1, 2)


def _canonical_shapes(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layout: str):
    _validate_layout(layout)
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must all be rank-4 tensors")
    if layout == "bhsd":
        b, h_q, s_q, d_qk = q.shape
        b_k, h_kv, s_k, d_k = k.shape
        b_v, h_v, s_v, d_v = v.shape
    else:
        b, s_q, h_q, d_qk = q.shape
        b_k, s_k, h_kv, d_k = k.shape
        b_v, s_v, h_v, d_v = v.shape
    if min(b, h_q, h_kv, s_q, s_k, d_qk, d_v) < 1:
        raise ValueError("q, k, and v dimensions must all be positive")
    if (b_k, b_v) != (b, b):
        raise ValueError("q, k, and v batch dimensions must match")
    if (h_v, s_v) != (h_kv, s_k):
        raise ValueError("k and v head and sequence dimensions must match")
    if d_k != d_qk:
        raise ValueError("q and k head dimensions must match")
    if h_q % h_kv != 0:
        raise ValueError("the number of query heads must be divisible by the number of KV heads")
    if q.dtype not in {torch.float16, torch.bfloat16} or q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k, and v must have the same float16 or bfloat16 dtype")
    if any(t.stride(-1) != 1 for t in (q, k, v)):
        raise ValueError("q, k, and v must have a contiguous head dimension")
    if not all(t.is_cuda for t in (q, k, v)):
        raise RuntimeError("block sparse attention requires CUDA tensors")
    if any(t.device != q.device for t in (k, v)):
        raise ValueError("q, k, and v must be on the same CUDA device")
    return b, h_q, h_kv, s_q, s_k, d_qk, d_v


def _validate_sparse_metadata(
    q2k_block_index: torch.Tensor,
    q2k_block_nums: Optional[torch.Tensor],
    block_sizes: Optional[torch.Tensor],
    *,
    expected_prefix: tuple[int, int, int],
    num_kv_blocks: int,
    device: torch.device,
    allowed_block_size_ranks: tuple[int, ...],
) -> None:
    if q2k_block_index.ndim != 4 or q2k_block_index.dtype != torch.int32:
        raise ValueError("q2k_block_index must be a rank-4 int32 tensor")
    if tuple(q2k_block_index.shape[:3]) != expected_prefix:
        raise ValueError("q2k_block_index shape prefix must be " f"{expected_prefix}, got {tuple(q2k_block_index.shape[:3])}")
    if q2k_block_index.shape[-1] < 1:
        raise ValueError("q2k_block_index must have a non-empty KV-block capacity")
    if not q2k_block_index.is_cuda or q2k_block_index.device != device:
        raise ValueError("q2k_block_index must be on the same CUDA device as q")
    if q2k_block_nums is not None:
        if q2k_block_nums.ndim != 3 or q2k_block_nums.dtype != torch.int32:
            raise ValueError("q2k_block_nums must be a rank-3 int32 tensor")
        if tuple(q2k_block_nums.shape) != expected_prefix:
            raise ValueError(f"q2k_block_nums shape must be {expected_prefix}, got {tuple(q2k_block_nums.shape)}")
        if not q2k_block_nums.is_cuda or q2k_block_nums.device != device:
            raise ValueError("q2k_block_nums must be on the same CUDA device as q")
    if block_sizes is not None:
        if block_sizes.dtype != torch.int32:
            raise ValueError("block_sizes must have dtype int32")
        if block_sizes.ndim not in allowed_block_size_ranks:
            raise ValueError(f"block_sizes rank must be one of {allowed_block_size_ranks}, got {block_sizes.ndim}")
        expected_shapes = {
            1: (num_kv_blocks,),
            2: (expected_prefix[0], num_kv_blocks),
            3: (expected_prefix[0], expected_prefix[1], num_kv_blocks),
        }
        if tuple(block_sizes.shape) != expected_shapes[block_sizes.ndim]:
            raise ValueError(f"block_sizes shape must be {expected_shapes[block_sizes.ndim]}, " f"got {tuple(block_sizes.shape)}")
        if not block_sizes.is_cuda or block_sizes.device != device:
            raise ValueError("block_sizes must be on the same CUDA device as q")


def _device_arch(tensor: torch.Tensor) -> int:
    return _device_arch_for_index(tensor.device.index)


@lru_cache(maxsize=None)
def _device_arch_for_index(device_index: int) -> int:
    major, minor = torch.cuda.get_device_capability(device_index)
    return major * 10 + minor


def _validate_fixed_block_count(
    block_sparse_num: int,
    capacity: int,
    *,
    require_even: bool,
) -> None:
    minimum = 2 if require_even else 1
    if block_sparse_num < minimum or block_sparse_num > capacity:
        raise ValueError(f"block_sparse_num must be in [{minimum}, {capacity}], got {block_sparse_num}")
    if require_even and block_sparse_num % 2:
        raise ValueError("block_sparse_num must be even for this backend")


def _validate_backward_tensors(
    do_tensor: torch.Tensor,
    q_tensor: torch.Tensor,
    o_tensor: torch.Tensor,
    lse_tensor: torch.Tensor,
    dq_tensor: Optional[torch.Tensor],
    dk_tensor: Optional[torch.Tensor],
    dv_tensor: Optional[torch.Tensor],
    k_tensor: torch.Tensor,
    v_tensor: torch.Tensor,
) -> None:
    if do_tensor.shape != o_tensor.shape or o_tensor.shape != q_tensor.shape:
        raise ValueError("do_tensor, o_tensor, and q_tensor must have identical shapes")
    if do_tensor.dtype != q_tensor.dtype or o_tensor.dtype != q_tensor.dtype:
        raise ValueError("do_tensor and o_tensor must have the same dtype as q_tensor")
    if lse_tensor.dtype != torch.float32:
        raise ValueError("lse_tensor must have dtype float32")
    tensors = (do_tensor, o_tensor, lse_tensor)
    if not all(t.is_cuda and t.device == q_tensor.device for t in tensors):
        raise ValueError("do_tensor, o_tensor, and lse_tensor must be on the same CUDA device as q")
    if do_tensor.stride(-1) != 1 or o_tensor.stride(-1) != 1:
        raise ValueError("do_tensor and o_tensor must have a contiguous head dimension")
    expected_outputs = (
        (dq_tensor, q_tensor, "dq_tensor"),
        (dk_tensor, k_tensor, "dk_tensor"),
        (dv_tensor, v_tensor, "dv_tensor"),
    )
    for output, reference, name in expected_outputs:
        if output is None:
            continue
        if output.shape != reference.shape or output.dtype != reference.dtype:
            raise ValueError(f"{name} must match the corresponding input shape and dtype")
        if not output.is_cuda or output.device != q_tensor.device or output.stride(-1) != 1:
            raise ValueError(f"{name} must be on the same CUDA device as q with a contiguous head dimension")


def _validate_sage_inputs(
    q_tensor: torch.Tensor,
    k_tensor: torch.Tensor,
    v_tensor: torch.Tensor,
) -> tuple[int, int, int, int]:
    if any(tensor.ndim != 4 for tensor in (q_tensor, k_tensor, v_tensor)):
        raise ValueError("Sage q, k, and v must be rank-4 BHSD tensors")
    batch, heads, seqlen_q, head_dim = q_tensor.shape
    seqlen_k = k_tensor.shape[2]
    if min(batch, heads, seqlen_q, seqlen_k) < 1:
        raise ValueError("Sage q, k, and v dimensions must be positive")
    if head_dim != 128 or k_tensor.shape != (batch, heads, seqlen_k, 128) or v_tensor.shape != k_tensor.shape:
        raise ValueError("Sage q, k, and v must use matching BHSD shapes with D=128")
    if any(tensor.dtype != torch.bfloat16 for tensor in (q_tensor, k_tensor, v_tensor)):
        raise ValueError("Sage q, k, and v must use bfloat16")
    if any(not tensor.is_cuda or tensor.device != q_tensor.device for tensor in (q_tensor, k_tensor, v_tensor)):
        raise ValueError("Sage q, k, and v must be on the same CUDA device")
    if any(not tensor.is_contiguous() for tensor in (q_tensor, k_tensor, v_tensor)):
        raise ValueError("Sage q, k, and v must use contiguous BHSD storage")
    return batch, heads, seqlen_q, seqlen_k


def block_sparse_attention_forward(
    q_tensor: torch.Tensor,
    k_tensor: torch.Tensor,
    v_tensor: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: Optional[int] = None,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    *,
    sparse_block_size: Optional[int] = None,
    allow_empty_block_nums: bool = False,
    softmax_scale: Optional[float] = None,
    pack_gqa: Optional[bool] = None,
    layout: str = "bhsd",
    kv_splits: int | str = 1,
    use_clc: Optional[bool] = None,
    kpage: Union[bool, "KPageLayout"] = False,
) -> TupleDict:
    """Run non-causal block-sparse scaled dot-product attention.

    The sparse pattern is supplied as a list of KV block ids for every query
    block.  This wrapper only dispatches to Python CuTe DSL kernels; the former
    SM100 C++/AOT extension is intentionally not part of this package.

    Callers must satisfy the "Sparse metadata" value ranges in
    ``docs/operations/sparse_attention/bsa.md``.

    ``kpage`` selects the KPage kernels, which gather the valid 16-row pages
    of partially occupied K/V blocks into full MMA tiles: SM100/SM103 blk128,
    or blk64 for the forward; SM90 blk64 forward, where adjacent query blocks
    also share each K/V tile of their common KV blocks, and SM90 blk128, which
    runs that kernel on the metadata's 64-row halves (padding halves dropped).
    Pass ``True`` to build the page layout from the metadata on this call, or
    a :class:`KPageLayout` from :func:`kpage_prepare_layout` to reuse one.
    Building a layout synchronizes the host with the stream, so prefer one
    layout built per sparse pattern and passed to every call that uses it.
    See "KPage" in ``docs/operations/sparse_attention/bsa.md`` for the contract.

    On SM120, BF16 blk64 accepts ``kv_splits=4`` for long KV lists and
    small query grids. The default of one keeps a single CTA per query tile.
    """

    batch, num_q_heads, num_kv_heads, seqlen_q, seqlen_k, head_dim, value_dim = _canonical_shapes(q_tensor, k_tensor, v_tensor, layout)
    arch = _device_arch(q_tensor)
    arch_family = arch // 10
    if arch_family not in {9, 10, 11, 12}:
        raise RuntimeError(f"block sparse attention requires SM90-SM120, found SM{arch}")

    if sparse_block_size is None:
        sparse_block_size = 64 if arch_family in {9, 12} else 128
    if sparse_block_size not in {64, 128}:
        raise ValueError("sparse_block_size must be 64 or 128")
    if kpage is not False:
        if pack_gqa is True or kv_splits != 1 or use_clc is not None:
            raise NotImplementedError("kpage does not take pack_gqa, kv_splits, or use_clc")
    if arch_family == 9:
        if kv_splits != "auto" and (isinstance(kv_splits, str) or not 1 <= int(kv_splits) <= 256):
            raise ValueError("SM90 kv_splits must be 'auto' or an integer in [1, 256]")

    if arch_family == 9:
        if head_dim not in {64, 96, 128} or value_dim not in {64, 96, 128}:
            raise NotImplementedError("SM90 forward supports QK and V dimensions 64, 96, or 128")
        if sparse_block_size == 64 and seqlen_q % 64:
            raise NotImplementedError("SM90 forward requires seqlen_q to be a multiple of 64")
    elif arch_family == 12:
        if head_dim != 128 or value_dim != 128:
            raise NotImplementedError("SM120 forward requires QK and V dimensions of 128")
        if kv_splits != 1 and not (
            arch == 120 and sparse_block_size == 64 and q_tensor.dtype == torch.bfloat16 and isinstance(kv_splits, int) and kv_splits == 4
        ):
            raise NotImplementedError("SM120 split-KV requires BF16, sparse_block_size=64 and kv_splits=4 on compute capability 12.0")
    elif sparse_block_size == 64:
        if q_tensor.dtype != torch.bfloat16 or head_dim != 128 or value_dim != 128:
            raise NotImplementedError("SM100/SM110 blk64 forward requires BF16 and QK=V=128")
        if num_q_heads != num_kv_heads:
            raise NotImplementedError("SM100/SM110 blk64 forward supports MHA only")
    elif (head_dim, value_dim) not in {(64, 64), (96, 96), (128, 128)}:
        raise NotImplementedError("SM100/SM110 blk128 forward supports (QK, V) dimensions " f"(64, 64), (96, 96), or (128, 128); got ({head_dim}, {value_dim})")

    gqa_ratio = num_q_heads // num_kv_heads
    if pack_gqa is True and not (arch_family in {10, 11} and sparse_block_size == 128):
        raise NotImplementedError("pack_gqa is available only on the SM100/SM110 blk128 path")
    if pack_gqa is True and 128 % gqa_ratio:
        raise ValueError("pack_gqa=True requires the GQA ratio to divide 128")
    pack_gqa_effective = (
        arch_family in {10, 11}
        and sparse_block_size == 128
        and (gqa_ratio > 1 if pack_gqa is None else bool(pack_gqa))
        and 128 % gqa_ratio == 0
        and kpage is False  # kpage metadata is per query head
    )
    if pack_gqa_effective:
        metadata_heads = num_kv_heads
        metadata_q_blocks = (seqlen_q * gqa_ratio + sparse_block_size - 1) // sparse_block_size
    else:
        metadata_heads = num_q_heads
        metadata_q_blocks = (seqlen_q + sparse_block_size - 1) // sparse_block_size
    expected_prefix = (batch, metadata_heads, metadata_q_blocks)
    num_kv_blocks = (seqlen_k + sparse_block_size - 1) // sparse_block_size
    allowed_block_size_ranks = (1, 2, 3) if arch_family in {9, 12} else (1,)
    _validate_sparse_metadata(
        q2k_block_index,
        q2k_block_nums,
        block_sizes,
        expected_prefix=expected_prefix,
        num_kv_blocks=num_kv_blocks,
        device=q_tensor.device,
        allowed_block_size_ranks=allowed_block_size_ranks,
    )

    if block_sparse_num is None:
        block_sparse_num = int(q2k_block_index.shape[-1])
    if q2k_block_nums is None:
        require_even = arch_family in {10, 11} and sparse_block_size == 128 and kpage is False
        _validate_fixed_block_count(
            block_sparse_num,
            q2k_block_index.shape[-1],
            require_even=require_even,
        )

    if kpage is not False:
        from . import _kpage_api

        q_bhsd, k_bhsd, v_bhsd = (_as_bhsd(t, layout) for t in (q_tensor, k_tensor, v_tensor))
        layout_obj = _kpage_api.resolve_layout(
            kpage,
            q_bhsd,
            k_bhsd,
            v_bhsd,
            q2k_block_index,
            block_sparse_num,
            block_sizes,
            q2k_block_nums,
            arch=arch,
            sparse_block_size=sparse_block_size,
            allow_empty_block_nums=allow_empty_block_nums,
        )
        with torch.cuda.device(q_tensor.device):
            out, lse = _kpage_api.forward(q_bhsd, k_bhsd, v_bhsd, layout_obj, softmax_scale)
        return TupleDict(o_tensor=_as_bhsd(out, layout), lse_tensor=lse)

    with torch.cuda.device(q_tensor.device):
        from . import _interface

        if sparse_block_size == 64 and arch_family in {10, 11}:
            out, lse = _interface.bsa_attn_fwd_blk64_cutedsl(
                q_tensor,
                k_tensor,
                v_tensor,
                q2k_block_index,
                block_sizes,
                q2k_block_nums=q2k_block_nums,
                softmax_scale=softmax_scale,
                layout=layout,
                block_sparse_num=block_sparse_num,
                allow_empty_block_nums=allow_empty_block_nums,
                use_clc=use_clc,
                kv_splits=kv_splits,
            )
        else:
            if kv_splits != 1 and arch_family in (10, 11):
                raise NotImplementedError("SM100/SM110 kv_splits requires sparse_block_size=64")
            if use_clc is not None:
                raise NotImplementedError("use_clc is currently exposed only by the SM100/SM110 blk64 CuTe DSL path")
            out, lse = _interface.bsa_attn_fwd(
                q_tensor,
                k_tensor,
                v_tensor,
                q2k_block_index,
                block_sparse_num,
                block_sizes,
                q2k_block_nums=q2k_block_nums,
                sparse_block_size=sparse_block_size,
                allow_empty_block_nums=allow_empty_block_nums,
                softmax_scale=softmax_scale,
                pack_gqa=pack_gqa,
                return_lse=True,
                layout=layout,
                kv_splits=kv_splits,
            )

    return TupleDict(o_tensor=out, lse_tensor=lse)


def block_sparse_attention_fp8_forward(
    q_tensor: torch.Tensor,
    k_tensor: torch.Tensor,
    v_tensor: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: Optional[int] = None,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    *,
    softmax_scale: Optional[float] = None,
    sparse_block_size: int = 64,
    kv_splits: int = 1,
    k_quant_block_size: int = 16,
) -> TupleDict:
    """Run Sage FP8 BSA, including native sparse_block_size=128 on SM90, SM100/SM103 and SM120.

    Q uses one scale per token/head. ``k_quant_block_size=1`` selects the
    same granularity for K on SM120 blk128; the default keeps one scale per
    16 tokens. V retains per-channel scales shared across batch and sequence.
    This is a quantization-recipe choice, not an autotuning parameter.
    """
    batch, heads, seqlen_q, seqlen_k = _validate_sage_inputs(q_tensor, k_tensor, v_tensor)
    # Sage FP8 folds the softmax scale into its per-group Q*K dequantization scales, so a zero or negative scale turns
    # a fully masked group's -inf maximum into NaN/+inf. NaN is rejected as well.
    if softmax_scale is not None and not softmax_scale > 0.0:
        raise ValueError(f"Sage FP8 softmax_scale must be positive, got {softmax_scale}")
    arch = _device_arch(q_tensor)
    arch_family = arch // 10
    if type(k_quant_block_size) is not int or k_quant_block_size not in (1, 16):
        raise ValueError("k_quant_block_size must be 1 or 16")
    if k_quant_block_size == 1 and (arch_family != 12 or sparse_block_size != 128):
        raise NotImplementedError("per-token K scaling requires SM120 blk128")
    if k_quant_block_size == 1:
        from packaging.version import Version
        from cudnn.frost.buffers import cutedsl_state

        installed, version = cutedsl_state()
        if not installed:
            raise RuntimeError("SM120 per-token FP8 BSA requires nvidia-cutlass-dsl >= 4.8.0")
        if version is not None and version[0] == "nvidia-cutlass-dsl" and Version(version[1]).release < (4, 8, 0):
            raise RuntimeError(f"SM120 per-token FP8 BSA requires nvidia-cutlass-dsl >= 4.8.0; found {version[1]}")
    if not isinstance(sparse_block_size, int) or sparse_block_size not in (64, 128):
        raise ValueError("Sage FP8 sparse_block_size must be 64 or 128")
    if arch_family not in {9, 10, 11, 12}:
        raise RuntimeError(f"Sage FP8 block sparse attention requires SM90-SM120, found SM{arch}")
    native_sm100_blk128 = sparse_block_size == 128 and arch in {100, 103}
    if sparse_block_size == 128 and arch_family not in {9, 12} and not native_sm100_blk128:
        raise NotImplementedError("Sage FP8 native blk128 requires SM90, SM100/SM103, or SM120")
    if type(kv_splits) is not int or not 1 <= kv_splits <= 256:
        raise ValueError("kv_splits must be an integer in [1, 256]")
    if kv_splits != 1 and not native_sm100_blk128:
        raise NotImplementedError("Explicit FP8 kv_splits requires SM100/SM103 blk128")
    if (
        native_sm100_blk128
        and softmax_scale is not None
        and (not isinstance(softmax_scale, (int, float)) or not math.isfinite(softmax_scale) or softmax_scale <= 0)
    ):
        raise ValueError("SM100/SM103 FP8 blk128 softmax_scale must be a positive finite host scalar")
    if arch_family in {10, 11} and not native_sm100_blk128:
        if seqlen_q % 64 or seqlen_k % 64:
            raise NotImplementedError("SM100/SM110 Sage FP8 requires Sq and Sk to be multiples of 64")
        if q2k_block_nums is not None or block_sizes is not None:
            raise NotImplementedError("q2k_block_nums and block_sizes are supported by Sage FP8 only on SM120")

    if arch_family == 9:
        if seqlen_q % sparse_block_size or seqlen_k % sparse_block_size:
            raise NotImplementedError(f"SM90 Sage FP8 requires Sq and Sk to be multiples of {sparse_block_size}")
        if q2k_block_nums is not None or block_sizes is not None:
            raise NotImplementedError("SM90 Sage FP8 supports only fixed counts and full blocks")
        if softmax_scale is not None and (not isinstance(softmax_scale, (int, float)) or not math.isfinite(softmax_scale)):
            raise ValueError("softmax_scale must be a finite host scalar")
        if block_sparse_num is not None and not isinstance(block_sparse_num, int):
            raise ValueError("block_sparse_num must be a host integer")

    expected_prefix = (batch, heads, (seqlen_q + sparse_block_size - 1) // sparse_block_size)
    _validate_sparse_metadata(
        q2k_block_index,
        q2k_block_nums,
        block_sizes,
        expected_prefix=expected_prefix,
        num_kv_blocks=(seqlen_k + sparse_block_size - 1) // sparse_block_size,
        device=q_tensor.device,
        allowed_block_size_ranks=(1, 2, 3) if arch_family == 12 or native_sm100_blk128 else (1,),
    )
    if block_sparse_num is None:
        block_sparse_num = int(q2k_block_index.shape[-1])
    if q2k_block_nums is None:
        _validate_fixed_block_count(
            block_sparse_num,
            q2k_block_index.shape[-1],
            require_even=False,
        )

    with torch.cuda.device(q_tensor.device):
        from . import _interface

        forward = _interface.bsa_fp8_blk128_fwd if sparse_block_size == 128 else _interface.bsa_fp8_blk64_fwd
        kwargs = {"kv_splits": kv_splits} if native_sm100_blk128 else {}
        if sparse_block_size == 128:
            kwargs["k_quant_block_size"] = k_quant_block_size
        out = forward(
            q_tensor,
            k_tensor,
            v_tensor,
            q2k_block_index,
            block_sparse_num,
            softmax_scale,
            block_sizes=block_sizes,
            q2k_block_nums=q2k_block_nums,
            **kwargs,
        )
    return TupleDict(o_tensor=out)


def block_sparse_attention_nvfp4_forward(
    q_tensor: torch.Tensor,
    k_tensor: torch.Tensor,
    v_tensor: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: Optional[int] = None,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    *,
    softmax_scale: Optional[float] = None,
    sparse_block_size: int = 128,
    kv_splits: int = 1,
) -> TupleDict:
    """Run SM100/SM103 NVFP4 Q/K + Sage FP8 P/V block-sparse attention with native blk128.

    Q and K are quantized to block-scaled NVFP4 (E2M1 with one E4M3 scale per 16 head-dim elements;
    K is centered by its per-(batch, head) token mean). P and V use Sage FP8 (E4M3 with per-channel
    V scales shared across batch and sequence).
    """
    batch, heads, seqlen_q, seqlen_k = _validate_sage_inputs(q_tensor, k_tensor, v_tensor)
    if softmax_scale is not None and (
        isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float)) or not math.isfinite(softmax_scale) or softmax_scale <= 0.0
    ):
        raise ValueError(f"NVFP4 BSA softmax_scale must be a positive finite host scalar, got {softmax_scale}")
    if type(sparse_block_size) is not int or sparse_block_size != 128:
        raise ValueError("NVFP4 BSA currently supports only sparse_block_size=128")
    if type(kv_splits) is not int or not 1 <= kv_splits <= 256:
        raise ValueError("kv_splits must be an integer in [1, 256]")
    arch = _device_arch(q_tensor)
    if arch not in {100, 103}:
        raise NotImplementedError(f"NVFP4 block sparse attention requires SM100 or SM103, found SM{arch}")

    expected_prefix = (batch, heads, (seqlen_q + sparse_block_size - 1) // sparse_block_size)
    _validate_sparse_metadata(
        q2k_block_index,
        q2k_block_nums,
        block_sizes,
        expected_prefix=expected_prefix,
        num_kv_blocks=(seqlen_k + sparse_block_size - 1) // sparse_block_size,
        device=q_tensor.device,
        allowed_block_size_ranks=(1, 2, 3),
    )
    if block_sparse_num is None:
        block_sparse_num = int(q2k_block_index.shape[-1])
    if q2k_block_nums is None:
        _validate_fixed_block_count(
            block_sparse_num,
            q2k_block_index.shape[-1],
            require_even=False,
        )

    with torch.cuda.device(q_tensor.device):
        from . import _interface

        out = _interface.bsa_nvfp4_blk128_fwd(
            q_tensor,
            k_tensor,
            v_tensor,
            q2k_block_index,
            block_sparse_num,
            softmax_scale,
            block_sizes=block_sizes,
            q2k_block_nums=q2k_block_nums,
            kv_splits=kv_splits,
        )
    return TupleDict(o_tensor=out)


def block_sparse_attention_backward(
    do_tensor: torch.Tensor,
    q_tensor: torch.Tensor,
    k_tensor: torch.Tensor,
    v_tensor: torch.Tensor,
    o_tensor: torch.Tensor,
    lse_tensor: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: Optional[int] = None,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    *,
    softmax_scale: Optional[float] = None,
    dq_tensor: Optional[torch.Tensor] = None,
    dk_tensor: Optional[torch.Tensor] = None,
    dv_tensor: Optional[torch.Tensor] = None,
    bucket_size_blocks: Optional[int] = None,
    sparse_block_size: Optional[int] = None,
    layout: str = "bhsd",
    kpage: Union[bool, "KPageLayout"] = False,
    metadata: Optional["BsaBackwardMetadata"] = None,
) -> TupleDict:
    """Compute explicit dQ, dK, and dV for block-sparse attention.

    Callers must satisfy the "Sparse metadata" value ranges in
    ``docs/operations/sparse_attention/bsa.md``.

    ``kpage`` selects the KPage backward (see ``block_sparse_attention_forward``);
    it takes ``block_sizes`` and requires ``do_tensor`` to be zero on padding
    rows.  The forward may have run with or without ``kpage``.

    ``metadata`` takes the :class:`BsaBackwardMetadata` that
    :func:`block_sparse_attention_backward_metadata` built from these metadata
    tensors (SM90 blk64 only): the backward then launches no metadata kernels.
    It must describe the same tensors, shapes and ``bucket_size_blocks``;
    an object built from other metadata, or from these tensors before an
    in-place change, is rejected with ``ValueError``.
    """

    batch, num_q_heads, num_kv_heads, seqlen_q, seqlen_k, head_dim, value_dim = _canonical_shapes(q_tensor, k_tensor, v_tensor, layout)
    arch = _device_arch(q_tensor)
    arch_family = arch // 10
    if arch_family not in {9, 10, 11}:
        raise RuntimeError(f"block sparse attention backward requires SM90-SM110, found SM{arch}")
    if q_tensor.dtype != torch.bfloat16:
        raise NotImplementedError("block sparse attention backward requires BF16")
    if num_q_heads != num_kv_heads and kpage is False:
        raise NotImplementedError("block sparse attention backward supports MHA only; kpage=True supports GQA")
    if head_dim != value_dim:
        raise NotImplementedError("block sparse attention backward requires equal QK and V dimensions")

    if sparse_block_size is None:
        sparse_block_size = 64 if arch_family == 9 else 128
    if sparse_block_size not in {64, 128}:
        raise ValueError("sparse_block_size must be 64 or 128")
    if kpage is not False:
        if bucket_size_blocks is not None:
            raise NotImplementedError("kpage does not take bucket_size_blocks; use kpage_prepare_layout(bwd_kv_groups=...)")
        if sparse_block_size != 128:
            raise NotImplementedError("the KPage backward requires sparse_block_size=128 (the blk64 KPage path is forward only)")
        if metadata is not None:
            raise NotImplementedError("metadata (block_sparse_attention_backward_metadata) and kpage are exclusive; a KPageLayout already holds its metadata")
    if metadata is not None and (arch_family != 9 or sparse_block_size != 64):
        raise NotImplementedError("block_sparse_attention_backward_metadata serves the SM90 blk64 backward only")
    if arch_family == 9 and head_dim != 128:
        raise NotImplementedError("SM90 backward requires head_dim=128")
    if sparse_block_size == 64 and head_dim != 128:
        raise NotImplementedError("blk64 backward requires head_dim=128")
    if sparse_block_size == 128 and head_dim not in {64, 128}:
        raise NotImplementedError("SM100/SM110 blk128 backward requires head_dim=64 or 128")
    if arch_family != 9 and arch not in (100, 103) and sparse_block_size == 128 and block_sizes is not None and kpage is False:
        raise NotImplementedError(f"SM{arch} blk128 backward does not yet support block_sizes; use full physical KV blocks and pass block_sizes=None")

    expected_prefix = (
        batch,
        num_q_heads,
        (seqlen_q + sparse_block_size - 1) // sparse_block_size,
    )
    _validate_sparse_metadata(
        q2k_block_index,
        q2k_block_nums,
        block_sizes,
        expected_prefix=expected_prefix,
        num_kv_blocks=(seqlen_k + sparse_block_size - 1) // sparse_block_size,
        device=q_tensor.device,
        allowed_block_size_ranks=(1,) if arch in (100, 103) and sparse_block_size == 128 else (1, 2),
    )
    if block_sparse_num is None:
        block_sparse_num = int(q2k_block_index.shape[-1])
    if q2k_block_nums is None:
        _validate_fixed_block_count(
            block_sparse_num,
            q2k_block_index.shape[-1],
            require_even=arch_family != 9 and sparse_block_size == 128,
        )

    expected_lse_shape = (batch, num_q_heads, seqlen_q)
    if tuple(lse_tensor.shape) != expected_lse_shape:
        raise ValueError(f"lse_tensor shape must be {expected_lse_shape}, got {tuple(lse_tensor.shape)}")
    _validate_backward_tensors(
        do_tensor,
        q_tensor,
        o_tensor,
        lse_tensor,
        dq_tensor,
        dk_tensor,
        dv_tensor,
        k_tensor,
        v_tensor,
    )

    if kpage is not False:
        from . import _kpage_api

        do_bhsd, q_bhsd, k_bhsd, v_bhsd, o_bhsd = (_as_bhsd(t, layout) for t in (do_tensor, q_tensor, k_tensor, v_tensor, o_tensor))
        dq_bhsd, dk_bhsd, dv_bhsd = (_as_bhsd(t, layout) for t in (dq_tensor, dk_tensor, dv_tensor))
        layout_obj = _kpage_api.resolve_layout(
            kpage,
            q_bhsd,
            k_bhsd,
            v_bhsd,
            q2k_block_index,
            block_sparse_num,
            block_sizes,
            q2k_block_nums,
            arch=arch,
            sparse_block_size=sparse_block_size,
            allow_empty_block_nums=True,
            extra=(do_bhsd, o_bhsd, lse_tensor, dq_bhsd, dk_bhsd, dv_bhsd),
        )
        with torch.cuda.device(q_tensor.device):
            dq, dk, dv = _kpage_api.backward(do_bhsd, q_bhsd, k_bhsd, v_bhsd, o_bhsd, lse_tensor, layout_obj, softmax_scale, dq_bhsd, dk_bhsd, dv_bhsd)
        dq, dk, dv = (given if given is not None else _as_bhsd(t, layout) for given, t in zip((dq_tensor, dk_tensor, dv_tensor), (dq, dk, dv)))
        return TupleDict(dq_tensor=dq, dk_tensor=dk, dv_tensor=dv)

    with torch.cuda.device(q_tensor.device):
        from . import _interface

        dq, dk, dv = _interface.bsa_attn_bwd(
            do_tensor,
            q_tensor,
            k_tensor,
            v_tensor,
            o_tensor,
            lse_tensor,
            q2k_block_index,
            block_sparse_num,
            block_sizes,
            q2k_block_nums=q2k_block_nums,
            softmax_scale=softmax_scale,
            dq=dq_tensor,
            dk=dk_tensor,
            dv=dv_tensor,
            bucket_size_blocks=bucket_size_blocks,
            sparse_block_size=sparse_block_size,
            layout=layout,
            metadata=metadata,
        )
    return TupleDict(dq_tensor=dq, dk_tensor=dk, dv_tensor=dv)


def block_sparse_attention_backward_metadata(
    q2k_block_index: torch.Tensor,
    block_sparse_num: Optional[int] = None,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    *,
    seqlen_q: int,
    seqlen_k: int,
    sparse_block_size: int = 64,
    bucket_size_blocks: Optional[int] = None,
) -> "BsaBackwardMetadata":
    """Build the metadata of the SM90 blk64 ``block_sparse_attention_backward`` once, for reuse through ``metadata=``.

    The positional arguments have the same meaning as in
    ``block_sparse_attention_backward``.  The backward's metadata kernels
    (the bucketed K-to-Q CSR build and, on the paired-KV path, the pair
    bitsets, matching, refinement and partitioned CSR) depend on these tensors
    and on ``seqlen_q`` / ``seqlen_k`` only, never on Q/K/V/dO, so a mask that
    serves several backward passes (every layer of a training step, or the
    backward of the forward that has just been launched) pays for them once,
    off the backward's critical path.  The kernels run on the current stream
    of the metadata's device and nothing synchronizes the host, so the call
    can be issued on a side stream while the forward runs; order the stream
    that runs the backward after it with an event as usual.  The backward
    records the object's tensors on its own stream when it consumes them, so
    the object may be released as soon as that call returns, even when it
    was built on another stream.

    The returned :class:`BsaBackwardMetadata` fixes the batch, the heads, the
    sequence lengths and ``bucket_size_blocks`` (``None`` selects the SM90
    default, as in the backward) and remembers the storage, shape, strides
    and in-place version counters of the metadata tensors, which it keeps
    alive.  ``block_sparse_attention_backward(..., metadata=obj)`` requires
    the same tensors unchanged and rejects anything else with ``ValueError``;
    rebuild the object after an in-place change of the metadata.  Only
    ``sparse_block_size=64`` on SM90 is served.
    """
    if not isinstance(q2k_block_index, torch.Tensor) or not q2k_block_index.is_cuda:
        raise ValueError("q2k_block_index must be a CUDA tensor")
    arch = _device_arch(q2k_block_index)
    if arch // 10 != 9 or sparse_block_size != 64:
        raise NotImplementedError(
            f"block_sparse_attention_backward_metadata serves the SM90 blk64 backward only (sparse_block_size=64); found SM{arch}, {sparse_block_size}"
        )
    if seqlen_q < 1 or seqlen_k < 1:
        raise ValueError(f"seqlen_q and seqlen_k must be positive, got {seqlen_q} and {seqlen_k}")
    if q2k_block_index.ndim != 4:
        raise ValueError("q2k_block_index must be a rank-4 int32 tensor")
    batch, num_heads = int(q2k_block_index.shape[0]), int(q2k_block_index.shape[1])
    expected_prefix = (batch, num_heads, (seqlen_q + sparse_block_size - 1) // sparse_block_size)
    _validate_sparse_metadata(
        q2k_block_index,
        q2k_block_nums,
        block_sizes,
        expected_prefix=expected_prefix,
        num_kv_blocks=(seqlen_k + sparse_block_size - 1) // sparse_block_size,
        device=q2k_block_index.device,
        allowed_block_size_ranks=(1, 2),
    )
    if block_sparse_num is None:
        block_sparse_num = int(q2k_block_index.shape[-1])
    if q2k_block_nums is None:
        _validate_fixed_block_count(block_sparse_num, q2k_block_index.shape[-1], require_even=False)

    with torch.cuda.device(q2k_block_index.device):
        from . import _interface

        return _interface.sm90_blk64_prepare_backward(
            q2k_block_index,
            block_sparse_num,
            block_sizes,
            q2k_block_nums,
            seqlen_q=seqlen_q,
            seqlen_k=seqlen_k,
            bucket_size_blocks=bucket_size_blocks,
        )


def kpage_prepare_layout(
    q2k_block_index: torch.Tensor,
    block_sparse_num: Optional[int] = None,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    *,
    q_block_sizes: Optional[torch.Tensor] = None,
    seqlen_q: Optional[int] = None,
    seqlen_k: Optional[int] = None,
    validate: bool = True,
    allow_empty_block_nums: bool = False,
    bwd_kv_groups: Optional[int] = None,
    with_backward: bool = False,
    sparse_block_size: int = 128,
) -> "KPageLayout":
    """Build a reusable :class:`KPageLayout` from BSA sparse metadata (``sparse_block_size`` 128, or 64 for the forward).

    The positional arguments have the same meaning as in
    ``block_sparse_attention_forward``: ``block_sizes[j]`` is the number of
    valid keys of KV block ``j`` and every query row is valid.  The layout
    depends on the metadata only, so it can be passed as ``kpage=`` to any
    number of forward and backward calls that use the same metadata tensors.

    ``q_block_sizes`` (int32, one entry per query block) marks query rows at
    or past ``q_block_sizes[i]`` in block ``i`` as padding: they are skipped
    and their ``o``, ``lse`` and ``dq`` rows are written as zero.  This is the
    page-compacted counterpart of ``block_sizes`` for inputs whose query side
    carries the same per-block padding, e.g. ``q_block_sizes=block_sizes``.
    ``seqlen_q`` / ``seqlen_k`` are needed only when the sequences are not
    multiples of 128 (the rows past them become padding of the final block,
    as on the base path) or when ``block_sizes`` is omitted and the key
    sequence is not as long as the query sequence.  ``validate=False`` skips
    the metadata contract check (it is read back with the table sizes, so the
    build synchronizes the host once either way);
    ``allow_empty_block_nums`` has the forward meaning (query blocks with
    ``q2k_block_nums == 0`` get ``O = 0``, ``LSE = -inf`` and ``dQ = 0``).
    ``with_backward=True`` builds the backward tables here instead of on the
    first backward call.  ``bwd_kv_groups`` (SM100/SM103 only) overrides the
    number of Q groups the backward walk of each K/V tile is split into.  On
    SM90 a blk128 layout holds the metadata rewritten as 64-row halves, with
    halves that hold no valid row dropped, for the blk64 kernels.  With
    ``sparse_block_size=64`` the layout serves the forward only and takes no
    ``q_block_sizes``, ``with_backward`` or ``bwd_kv_groups``; it is built for
    the architecture of the metadata's device (SM90 or SM100/SM103).
    """
    from . import _kpage_api

    return _kpage_api.prepare_layout(
        q2k_block_index,
        block_sparse_num,
        block_sizes,
        q2k_block_nums,
        q_block_sizes=q_block_sizes,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        validate=validate,
        allow_empty_block_nums=allow_empty_block_nums,
        bwd_kv_groups=bwd_kv_groups,
        with_backward=with_backward,
        sparse_block_size=sparse_block_size,
    )


__all__ = [
    "block_sparse_attention_forward",
    "block_sparse_attention_fp8_forward",
    "block_sparse_attention_nvfp4_forward",
    "block_sparse_attention_backward",
    "block_sparse_attention_backward_metadata",
    "kpage_prepare_layout",
]
