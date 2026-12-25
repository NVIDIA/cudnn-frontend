# Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT AND Apache-2.0
# BSA attention interface for SM90/SM100 block-sparse kernels.

import math
from functools import lru_cache
from typing import Optional, Tuple

import torch

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32
from cutlass.cute.runtime import from_dlpack
from cudnn.block_sparse_attention.csrc.utils.cute_dsl_utils import _install_constexpr_tvm_ffi_converter

_install_constexpr_tvm_ffi_converter()

from cudnn.block_sparse_attention.csrc.fwd.sm100_blk128.bsa_fwd_sm100 import (
    BlockSparseAttnForwardSm100Blk128,
)
from cudnn.block_sparse_attention.csrc.fwd.sm90_blk64.bsa_fwd_sm90 import (
    BlockSparseAttnForwardSm90Blk64,
    SM90_FWD_BLOCK_SIZE,
)
from cudnn.block_sparse_attention.csrc.fwd.sm120_blk64.bsa_fwd_sm120 import (
    BlockSparseAttnForwardSm120Blk64,
    SM120_FWD_BLOCK_SIZE,
)
from cudnn.block_sparse_attention.csrc.fwd.sm120_blk128.bsa_fwd_sm120 import (
    BlockSparseAttnForwardSm120Blk128,
    SM120_BLK128_FWD_BLOCK_SIZE,
)

try:
    from cudnn.block_sparse_attention.csrc.fwd.sm100_blk64.bsa_fwd_combine import BlockSparseAttnForwardCombine
except ImportError:
    BlockSparseAttnForwardCombine = None
from cudnn.block_sparse_attention.csrc.fwd.sm100_blk64.bsa_fwd_sm100 import BlockSparseAttnForwardSm100Blk64
from cudnn.block_sparse_attention.csrc.bwd.sm100_blk64.bsa_bwd_sm100 import (
    BlockSparseAttnBackwardSm100Blk64,
    SM100_BWD_HEAD_DIM,
    SM100_BLK64_BWD_SPARSE_BLOCK_SIZE,
    sm100_bwd_auto_bucketed_k2q_size_blocks,
    sm100_bwd_default_bucketed_k2q_size_blocks,
)

from cudnn.block_sparse_attention.csrc.bwd.sm100_blk64.bsa_bwd_sm100_paired import MixedKvBackwardSm100

try:
    from cudnn.block_sparse_attention.csrc.bwd.sm100_blk128.bsa_bwd_sm100 import (
        SM100_BWD_HEAD_DIM as SM100_BLK128_BWD_HEAD_DIM,
        SM100_BLK128_BWD_SPARSE_BLOCK_SIZE,
        bsa_sm100_blk128_bwd_bucketed_k2q_csr,
        sm100_blk128_bwd_default_bucketed_k2q_size_blocks,
    )

    _SM100_BLK128_BWD_IMPORT_ERROR = None
except ImportError as exc:
    _SM100_BLK128_BWD_IMPORT_ERROR = exc
    SM100_BLK128_BWD_HEAD_DIM = 128
    SM100_BLK128_BWD_SPARSE_BLOCK_SIZE = 128

    def bsa_sm100_blk128_bwd_bucketed_k2q_csr(*args, **kwargs):
        raise ImportError(
            "SM100 blk128 backward is unavailable because its optional " "CuTe dependencies failed to import."
        ) from _SM100_BLK128_BWD_IMPORT_ERROR

    def sm100_blk128_bwd_default_bucketed_k2q_size_blocks(*args, **kwargs):
        raise ImportError(
            "SM100 blk128 backward is unavailable because its optional " "CuTe dependencies failed to import."
        ) from _SM100_BLK128_BWD_IMPORT_ERROR


from cudnn.block_sparse_attention.csrc.bwd.sm90_blk64.bsa_bwd_sm90_paired import MixedKvBackwardSm90, PairedKvMetadataSm90
from cudnn.block_sparse_attention._bwd_metadata import BsaBackwardMetadata, metadata_source, source_mismatch
from cudnn._torch_stream import record_streams
from cudnn.block_sparse_attention.csrc.bwd.sm90_blk64.bsa_bwd_sm90 import (
    BlockSparseAttnBackwardSm90Blk64,
    SM90_BWD_HEAD_DIM,
    SM90_BWD_SPARSE_BLOCK_SIZE,
    sm90_bwd_auto_bucketed_k2q_size_blocks,
    sm90_bwd_default_bucketed_k2q_size_blocks,
)
from cudnn.block_sparse_attention.csrc.bwd.bucketed_k2q_csr import build_bucketed_k2q_csr_cutedsl


@lru_cache(maxsize=None)
def _get_device_arch_for_device(device_index: int):
    major, minor = torch.cuda.get_device_capability(device_index)
    return major * 10 + int(minor)


def _get_device_arch():
    return _get_device_arch_for_device(torch.cuda.current_device())


@lru_cache(maxsize=None)
def _get_device_sm_count_for_device(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _sm100_blk128_bwd_auto_bucket_size_blocks(*, num_q_blocks: int, num_kv_blocks: int, batch_size: int, num_heads: int, num_sms: int) -> int:
    """Keep the large bucket only when its logical grid retains enough parallel work."""
    default_bucket = sm100_blk128_bwd_default_bucketed_k2q_size_blocks(num_q_blocks, num_heads)
    tasks_per_group = batch_size * num_heads * num_kv_blocks
    default_tasks = tasks_per_group * _ceil_div_int(num_q_blocks, default_bucket)
    large_bucket_tasks = tasks_per_group * _ceil_div_int(num_q_blocks, 2048)
    # Each (batch, head, KV block, Q group) is one CTA. Preserve a wave of work,
    # or the default grid when it is smaller. Physical blocks can still be empty.
    return 2048 if large_bucket_tasks >= min(num_sms, default_tasks) else default_bucket


_CUTLASS_DSL_VERSIONS: dict[str, tuple[int, int, int]] = {}


def _cutlass_dsl_version() -> tuple[int, int, int]:
    """Return the installed CUTLASS DSL version without adding a dependency."""
    version = getattr(cutlass, "__version__", None)
    # The entry points gate on the version before every launch: parse a given version string once.
    if isinstance(version, str) and version in _CUTLASS_DSL_VERSIONS:
        return _CUTLASS_DSL_VERSIONS[version]
    try:
        parts = str(version).split(".")
        parsed = []
        for index in range(3):
            digits = ""
            for character in parts[index]:
                if not character.isdigit():
                    break
                digits += character
            if not digits:
                raise ValueError
            parsed.append(int(digits))
    except (IndexError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Cannot parse CUTLASS DSL version {version!r}") from exc
    if isinstance(version, str):
        _CUTLASS_DSL_VERSIONS[version] = tuple(parsed)
    return tuple(parsed)


def _require_sage_fp8_cutedsl() -> None:
    """Gate the Sage FP8 kernels for environments that force a DSL below the package floor."""
    if _cutlass_dsl_version() < (4, 6, 1):
        raise RuntimeError(
            "Sage FP8 block-sparse attention requires nvidia-cutlass-dsl>=4.6.1; " "the BF16/FP16 BSA paths remain available on older DSL builds"
        )


def maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def _bshd_tma_compatible(t: torch.Tensor) -> bool:
    """Check pointer and active outer-stride alignment before avoiding staging."""
    return (
        t.stride(-1) == 1
        and t.data_ptr() % 16 == 0
        and all(size <= 1 or (stride > 0 and stride * t.element_size() % 16 == 0) for size, stride in zip(t.shape[:-1], t.stride()[:-1]))
    )


# The paired-KV backward rebuilds its pairing metadata on every call and splits each KV block's edges between two
# kernels that share an FP32 dK/dV workspace. Below this many (batch, head, KV block) tasks that fixed cost is not
# recovered (measured 1.33-1.38x slower on 4K/1K-token problems); production-scale masks start well above it.
_BLK64_PAIRED_KV_MIN_KV_TASKS = 1024


def _blk64_use_paired_kv(q2k_block_index: torch.Tensor, q2k_block_nums: Optional[torch.Tensor], num_kv_blocks: int, pair_bytes: int) -> bool:
    """Paired KV needs variable-count metadata it can rewrite, and enough KV tasks to amortize building it."""
    batch, heads = q2k_block_index.shape[:2]
    return (
        q2k_block_nums is not None
        and num_kv_blocks >= 2
        and q2k_block_index.is_contiguous()
        and q2k_block_nums.is_contiguous()
        and pair_bytes <= 64 * 1024 * 1024
        and batch * heads * num_kv_blocks >= _BLK64_PAIRED_KV_MIN_KV_TASKS
    )


def _to_cute_tensor(
    t: torch.Tensor,
    assumed_align: Optional[int] = 16,
    leading_dim: int = -1,
    fully_dynamic: bool = False,
    enable_tvm_ffi: bool = True,
) -> cute.Tensor:
    tensor = from_dlpack(
        t.detach(),
        assumed_align=assumed_align,
        enable_tvm_ffi=enable_tvm_ffi,
    )
    if fully_dynamic:
        return tensor.mark_layout_dynamic()
    if leading_dim == -1:
        leading_dim = t.ndim - 1
    return tensor.mark_layout_dynamic(leading_dim=leading_dim)


def _to_cute_tensor_dynamic_compact_shape(
    t: torch.Tensor,
    mode: int | tuple[int, ...],
    assumed_align: int = 16,
    leading_dim: int = -1,
    divisibility: int = 1,
    stride_order: tuple[int, ...] | None = None,
    enable_tvm_ffi: bool = True,
) -> cute.Tensor:
    tensor = _to_cute_tensor(
        t,
        assumed_align=assumed_align,
        leading_dim=leading_dim,
        enable_tvm_ffi=enable_tvm_ffi,
    )
    if isinstance(mode, int):
        mode = (mode,)
    stride_order = t.dim_order() if stride_order is None else stride_order
    for mode_i in mode:
        tensor = tensor.mark_compact_shape_dynamic(
            mode=mode_i,
            stride_order=stride_order,
            divisibility=divisibility,
        )
    return tensor


def _to_sm90_bwd_cute_tensor(t: torch.Tensor, assumed_align: int = 16, enable_tvm_ffi: bool = True) -> cute.Tensor:
    return _to_cute_tensor(
        t,
        assumed_align=assumed_align,
        enable_tvm_ffi=enable_tvm_ffi,
    )


torch2cute_dtype_map = {
    torch.float16: cutlass.Float16,
    torch.bfloat16: cutlass.BFloat16,
    torch.float8_e4m3fn: cutlass.Float8E4M3FN,
    torch.float32: cutlass.Float32,
}

_SM100_BLK64_INT32_MAX = torch.iinfo(torch.int32).max


def _sm100_blk64_require_int32(name: str, value: int) -> int:
    value = int(value)
    if value < 0 or value > _SM100_BLK64_INT32_MAX:
        raise ValueError(f"SM100 blk64 {name}={value} must fit in int32 " f"(<= {_SM100_BLK64_INT32_MAX})")
    return value


def _sm100_blk64_round_up_to_block(name: str, value: int, block: int = 64) -> int:
    value = _sm100_blk64_require_int32(name, value)
    rounded = ((value + block - 1) // block) * block
    return _sm100_blk64_require_int32(f"{name}_rounded", rounded)


def _validate_sm100_blk64_int32_bounds(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    block_sizes: Optional[torch.Tensor],
    q2k_block_nums: Optional[torch.Tensor],
) -> None:
    """Guard values that the SM100 blk64 C++/CUDA path stores or casts as int32."""
    batch, num_heads, seqlen_q, head_dim = q.shape
    seqlen_k = k.shape[2]
    num_m_blocks = (seqlen_q + 63) // 64

    for tensor_name, tensor in (("q", q), ("k", k), ("v", v)):
        _sm100_blk64_require_int32(f"{tensor_name}.shape[0]", tensor.shape[0])
        _sm100_blk64_require_int32(f"{tensor_name}.shape[1]", tensor.shape[1])
        _sm100_blk64_require_int32(f"{tensor_name}.shape[2]", tensor.shape[2])
        _sm100_blk64_require_int32(f"{tensor_name}.shape[3]", tensor.shape[3])
        _sm100_blk64_require_int32(f"{tensor_name}.stride(1)", tensor.stride(1))
        _sm100_blk64_require_int32(f"{tensor_name}.stride(2)", tensor.stride(2))
        _sm100_blk64_require_int32(f"{tensor_name}.stride(3)", tensor.stride(3))

    _sm100_blk64_round_up_to_block("seqlen_k", seqlen_k)
    _sm100_blk64_require_int32("num_m_blocks", num_m_blocks)
    _sm100_blk64_require_int32("block_indices_stride", q2k_block_index.shape[-1])
    _sm100_blk64_require_int32("total_q_tiles", batch * num_heads * num_m_blocks)
    _sm100_blk64_require_int32("block_sparse_num", block_sparse_num)

    if block_sizes is not None and block_sizes.numel() > 0:
        _sm100_blk64_require_int32("block_sizes.numel", block_sizes.numel())
    if q2k_block_nums is not None and q2k_block_nums.numel() > 0:
        _sm100_blk64_require_int32("q2k_block_nums.numel", q2k_block_nums.numel())


def _sm100_blk64_requires_int64_kv_strides(
    k: torch.Tensor,
    v: torch.Tensor,
) -> bool:
    """Return whether the rank-6 Int32 TMA coordinate basis is unsafe."""
    coord_stride_limit = 1 << 27
    for tensor in (k, v):
        batch, heads, seqlen_k, _ = tensor.shape
        stride_b, stride_h, stride_s, stride_d = map(int, tensor.stride())
        rank6_shape = (64, 64, 2, heads, (seqlen_k + 63) // 64, batch)
        rank6_stride = (
            stride_s,
            stride_d,
            64 * stride_d,
            stride_h,
            64 * stride_s,
            stride_b,
        )
        if any(stride < 0 or stride > _SM100_BLK64_INT32_MAX for stride in rank6_stride):
            return True
        # Rank-6 to rank-5 TMA lowering groups sparse-block and batch bases.
        # Its BF16 dynamic scale overflows when either active basis reaches 2^27.
        block_stride = rank6_stride[4]
        batch_stride = rank6_stride[5]
        if rank6_shape[4] > 1 and block_stride >= coord_stride_limit:
            return True
        if rank6_shape[5] > 1 and batch_stride >= coord_stride_limit:
            return True
    return False


def _sm100_blk64_require_int32_sage_q_strides(q: torch.Tensor) -> None:
    """Decline a Sage FP8 Q whose batch stride does not fit the Int32 stride leaf.

    The Sage Q view takes Int32 strides (there is no Int64 variant like K/V's exact layout) and
    `_validate_sm100_blk64_int32_bounds` skips stride(0), so a batch stride >= 2**31 elements would silently truncate.
    """
    _sm100_blk64_require_int32("sage_fp8 q.stride(0)", q.stride(0))


def _sm100_blk64_has_partial_kv_tail(
    k: torch.Tensor,
    v: torch.Tensor,
) -> bool:
    """Return whether the final physical KV block is shorter than 64 rows."""
    return k.shape[2] % 64 != 0 or v.shape[2] % 64 != 0


@lru_cache(maxsize=256)
def _layout_compile_key_from_metadata(shape: tuple, stride: tuple):
    # dim_order is expensive Python metadata processing. Cache its exact
    # result without retaining tensors or device storage. Runtime extents in
    # this bounded metadata cache do not enter the kernel compile key.
    metadata = torch.empty_strided(shape, stride, device="meta")
    return (tuple(metadata.dim_order()), tuple(s == 0 for s in stride))


def _tensor_layout_compile_key(t: torch.Tensor):
    return _layout_compile_key_from_metadata(tuple(t.shape), tuple(t.stride()))


def _tensor_static_compile_key(t: torch.Tensor):
    """Capture the static tensor type used by unmarked CuTe DLPack tensors."""
    return (t.dtype, tuple(t.shape), tuple(t.stride()))


def _tensor_dynamic_layout_compile_key(t: torch.Tensor, leading_dim: int = -1):
    """Match the static rank/dtype/broadcast parts of mark_layout_dynamic()."""
    if leading_dim == -1:
        leading_dim = t.ndim - 1
    return (
        t.dtype,
        t.ndim,
        int(leading_dim),
        int(t.stride(leading_dim)),
        tuple(s == 0 for s in t.stride()),
    )


def _dynamic_tensors_compile_key(
    namespace: str,
    config: tuple,
    tensors: tuple[Optional[torch.Tensor], ...],
    leading_dims: Optional[tuple[int, ...]] = None,
):
    if leading_dims is None:
        leading_dims = tuple(-1 for _ in tensors)
    assert len(tensors) == len(leading_dims)
    return (
        namespace,
        *config,
        *(_tensor_dynamic_layout_compile_key(tensor, leading_dim) if tensor is not None else None for tensor, leading_dim in zip(tensors, leading_dims)),
    )


def _sm90_bwd_compile_key(
    arch: int,
    dtype: torch.dtype,
    head_dim: int,
    has_block_sizes: bool,
    stages: tuple[int, int, int],
    tensors: tuple[torch.Tensor, ...],
):
    return (
        "sm90_bucketed_k2q",
        int(arch),
        dtype,
        int(head_dim),
        bool(has_block_sizes),
        *stages,
        *((tensor.dtype, _tensor_layout_compile_key(tensor)) for tensor in tensors),
    )


def _ceil_div_int(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _ceil_log2_int(x: int) -> int:
    x = int(x)
    assert x >= 1
    return (x - 1).bit_length()


def _bsa_fwd_blk64_kv_bucketed_combine_compile_key(
    arch: int,
    dtype,
    head_dim: int,
    combine_tile_m: int,
    combine_k_block_size: int,
    log_max_splits: int,
    combine_num_threads: int,
    combine_stages: int,
):
    return (
        int(arch),
        dtype,
        cutlass.Float32,
        int(head_dim),
        int(combine_tile_m),
        int(combine_k_block_size),
        int(log_max_splits),
        int(combine_num_threads),
        int(combine_stages),
        "bshd_nonvarlen_seqlen_dynamic",
    )


def _to_cute_tensor_with_dynamic_modes(
    t: torch.Tensor,
    dynamic_modes: int | tuple[int, ...],
    assumed_align: int = 16,
    leading_dim: int = -1,
    divisibility: int = 1,
) -> cute.Tensor:
    return _to_cute_tensor_dynamic_compact_shape(
        t,
        mode=dynamic_modes,
        assumed_align=assumed_align,
        leading_dim=leading_dim,
        divisibility=divisibility,
    )


def _sm100_blk64_auto_kv_splits(
    q: torch.Tensor,
    q2k_block_index: torch.Tensor,
    fixed_block_sparse_num: int,
    max_kv_splits: int = 16,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
) -> int:
    """Choose splits assuming approximately uniform, independent KV indices across Q blocks.

    This metadata-only policy cannot detect shared or local KV neighborhoods.
    Such high-reuse masks should use explicitly benchmarked split counts.
    """
    if not q.is_cuda:
        return 1

    kv_blocks = int(fixed_block_sparse_num)
    if kv_blocks <= 0:
        kv_blocks = int(q2k_block_index.shape[-1])
    if kv_blocks <= 1:
        return 1

    batch, heads, seqlen_q, _ = q.shape
    total_q_tiles = batch * heads * _ceil_div_int(seqlen_q, 64)
    if total_q_tiles >= 512:
        # The large-Q region was measured on BF16 MHA D128 with random indices.
        # Capacity is not row work for variable counts. Small Q extents, dense
        # masks and cache-sized per-head K/V regressed despite long KV rows.
        if (
            fixed_block_sparse_num <= 0
            or kv_blocks < 512
            or seqlen_q < 262144
            or q.dtype != torch.bfloat16
            or q.shape[-1] != 128
            or k is None
            or v is None
            or k.shape[1] != heads
            or v.shape[1] != heads
            or k.shape[-1] != 128
            or v.shape[-1] != 128
            or kv_blocks * 8 > _ceil_div_int(k.shape[2], 64)
        ):
            return 1
        # Device properties are host metadata; never inspect device indices or
        # counts to estimate reuse. Unknown cache size keeps the conservative path.
        l2_bytes = getattr(torch.cuda.get_device_properties(q.device), "L2_cache_size", 0)
        kv_bytes_per_head = k.shape[2] * k.shape[-1] * k.element_size() + v.shape[2] * v.shape[-1] * v.element_size()
        if l2_bytes <= 0:
            return 1
        if kv_blocks >= 900 and kv_bytes_per_head > 2 * l2_bytes and (heads >= 4 or (heads == 1 and kv_blocks >= 1024)):
            splits = 8
        elif heads >= 4 and kv_bytes_per_head > l2_bytes:
            splits = 4
        else:
            return 1
        return max(1, min(splits, int(max_kv_splits), kv_blocks))

    if kv_blocks >= 900:
        splits = 8
    elif kv_blocks >= 450:
        splits = 4
    elif kv_blocks >= 256:
        splits = 2
    else:
        splits = 1
    return max(1, min(int(splits), int(max_kv_splits), kv_blocks))


def _sm100_blk64_auto_fp8_kv_splits(
    topk_num: int,
    heads: int = 4,
    seqlen_q: int = 64,
    batch_size: int = 1,
) -> int:
    """Choose Sage FP8 splits for short-Q launch parallelism."""
    topk_num = int(topk_num)
    heads = int(heads)
    q_tiles = batch_size * heads * _ceil_div_int(seqlen_q, 64)
    if q_tiles >= 512:
        return 4 if topk_num >= 900 else 1
    if topk_num < 128:
        return 1
    if heads == 8:
        if topk_num < 256:
            return 4
        if topk_num < 500:
            return 8
    elif 224 <= topk_num < 400:
        return 8
    return 16


def _build_sm100_blk64_kv_split_offsets(
    q2k_block_nums: Optional[torch.Tensor],
    uniform_block_sparse_num: int,
    batch_size: int,
    num_heads: int,
    num_q_blocks: int,
    kv_splits: int,
    device: torch.device,
) -> torch.Tensor:
    """Build 8-block-aligned split offsets for the blk64 forward kernels."""
    assert 1 <= kv_splits <= 256, "kv_splits must be in [1, 256]"
    if q2k_block_nums is not None and q2k_block_nums.numel() > 0:
        valid_kv = q2k_block_nums.to(torch.int32).contiguous().clamp_min(0)
    else:
        valid_kv = torch.full(
            (batch_size, num_heads, num_q_blocks),
            int(uniform_block_sparse_num),
            dtype=torch.int32,
            device=device,
        )

    split_ids = torch.arange(
        kv_splits + 1,
        dtype=torch.int64,
        device=device,
    )
    valid_kv_i64 = valid_kv.to(torch.int64)
    avg_blocks = valid_kv_i64 // kv_splits
    aligned_base = (avg_blocks // 8) * 8
    use_even_split = aligned_base == 0
    remainder = valid_kv_i64 - aligned_base * kv_splits

    even_offsets = (valid_kv_i64[..., None] * split_ids + kv_splits - 1) // kv_splits
    aligned_offsets = aligned_base[..., None] * split_ids + torch.minimum(remainder[..., None], split_ids * 8)
    aligned_offsets = torch.minimum(aligned_offsets, valid_kv_i64[..., None])
    return (
        torch.where(
            use_even_split[..., None],
            even_offsets,
            aligned_offsets,
        )
        .to(torch.int32)
        .contiguous()
    )


def _blk64_split_workspace_bytes(
    q: torch.Tensor,
    value_dim: int,
    kv_splits: int,
    output_dtype: Optional[torch.dtype] = None,
) -> int:
    """Estimate live split-KV partial, combine-output, and offset storage."""
    batch, num_heads, seqlen_q, _ = q.shape
    num_q_blocks = _ceil_div_int(seqlen_q, 64)
    rows = batch * num_heads * seqlen_q
    output_element_size = q.element_size() if output_dtype is None else output_dtype.itemsize
    partial_bytes = kv_splits * rows * (value_dim + 1) * 4
    final_bytes = rows * (value_dim * output_element_size + 4)
    offset_bytes = batch * num_heads * num_q_blocks * (kv_splits + 1) * 4
    return int(partial_bytes + final_bytes + offset_bytes)


def _resolve_blk64_split_workspace(
    q: torch.Tensor,
    value_dim: int,
    kv_splits: int,
    allow_fallback: bool,
    output_dtype: Optional[torch.dtype] = None,
) -> int:
    """Fit split-KV workspace to currently available CUDA allocator capacity."""
    kv_splits = int(kv_splits)
    if kv_splits <= 1 or not q.is_cuda:
        return kv_splits

    free_bytes, total_bytes = torch.cuda.mem_get_info(q.device)
    reclaimable_bytes = max(
        0,
        torch.cuda.memory_reserved(q.device) - torch.cuda.memory_allocated(q.device),
    )
    reserve_bytes = max(512 << 20, int(total_bytes * 0.05))
    budget_bytes = max(0, free_bytes + reclaimable_bytes - reserve_bytes)

    candidate = kv_splits
    while candidate > 1:
        required_bytes = _blk64_split_workspace_bytes(q, value_dim, candidate, output_dtype)
        if required_bytes <= budget_bytes:
            return candidate
        if not allow_fallback:
            required_gib = required_bytes / (1 << 30)
            budget_gib = budget_bytes / (1 << 30)
            raise RuntimeError(
                f"blk64 split-KV kv_splits={kv_splits} requires about "
                f"{required_gib:.2f} GiB of live workspace, but only "
                f"{budget_gib:.2f} GiB is available after the safety reserve; "
                "lower kv_splits"
            )
        candidate //= 2
    return 1


def _infer_sm100_bwd_sparse_block_size(
    *,
    batch_size: int,
    num_heads: int,
    seqlen_q: int,
    seqlen_k: int,
    q2k_block_index: torch.Tensor,
    block_sizes: Optional[torch.Tensor],
) -> int:
    candidates = []
    for block_size in (SM100_BLK64_BWD_SPARSE_BLOCK_SIZE, SM100_BLK128_BWD_SPARSE_BLOCK_SIZE):
        num_q_blocks = _ceil_div_int(seqlen_q, block_size)
        num_kv_blocks = _ceil_div_int(seqlen_k, block_size)
        if q2k_block_index.shape[:3] != (batch_size, num_heads, num_q_blocks):
            continue
        if block_sizes is not None and block_sizes.numel() > 0:
            if block_sizes.ndim == 1 and block_sizes.shape != (num_kv_blocks,):
                continue
            if block_sizes.ndim == 2 and block_sizes.shape != (batch_size, num_kv_blocks):
                continue
        candidates.append(block_size)

    assert candidates, "Could not infer SM100 bwd sparse block size from q2k/block_sizes shapes"
    # Preserve the legacy blk64 path for tiny ambiguous shapes.
    return SM100_BLK64_BWD_SPARSE_BLOCK_SIZE if SM100_BLK64_BWD_SPARSE_BLOCK_SIZE in candidates else candidates[0]


def _empty_bwd_workspace_with_zeroed_accum(
    *,
    batch_size: int,
    num_heads: int,
    seqlen_q: int,
    seqlen_k: int,
    head_dim: int,
    round_q_to: int,
    round_k_to: int,
    round_d_to: int,
    zero_dq_accum: bool,
    device: torch.device,
    zero_kv_accum: bool = True,
    include_dkv_accum: bool = True,
) -> torch.Tensor:
    q_rounded = ((seqlen_q + round_q_to - 1) // round_q_to) * round_q_to
    k_rounded = ((seqlen_k + round_k_to - 1) // round_k_to) * round_k_to
    d_rounded = ((head_dim + round_d_to - 1) // round_d_to) * round_d_to
    elems_per_bh = 2 * q_rounded + q_rounded * d_rounded
    if include_dkv_accum:
        elems_per_bh += 2 * k_rounded * d_rounded
    workspace = torch.empty(
        (
            batch_size,
            num_heads,
            elems_per_bh,
        ),
        dtype=torch.float32,
        device=device,
    )
    # The (B, H, elems_per_bh) allocation shape is NOT how the kernels read this
    # buffer. They split the raw pointer field-major across all N = B * H entries:
    #   [all N dPsum][all N LSE][all N dQ accum]
    # followed by dK/dV accumulators when include_dkv_accum is true.
    # so the flat start of each field is N * (per-BH elements of the preceding
    # fields), and the accumulator tail must be zeroed on the flattened view.
    # Rewriting this as workspace[..., accum_offset:].zero_() (per-(B,H) rows)
    # would zero the wrong bytes for B * H > 1.
    accum_offset = 2 * q_rounded
    if not zero_dq_accum:
        accum_offset += q_rounded * d_rounded
    flat_accum_offset = batch_size * num_heads * accum_offset
    flat_accum_end = workspace.numel() if zero_kv_accum else batch_size * num_heads * (2 * q_rounded + q_rounded * d_rounded)
    if flat_accum_offset < flat_accum_end:
        workspace.reshape(-1)[flat_accum_offset:flat_accum_end].zero_()
    return workspace


def _sm90_blk64_auto_kv_splits(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    fixed_block_sparse_num: int,
    max_kv_splits: int = 16,
) -> int:
    """Choose SM90 blk64 splits from the K/V footprint of one head, gated by head count and list length.

    The non-split kernel walks each Q tile's list in lockstep only while a wave starts together; once CTAs
    retire and refill, the resident CTAs sit at random list positions and together touch the whole head's
    K/V. When that far exceeds L2 the kernel turns DRAM-bound. Lists are ascending, so a split is a KV
    range, and the split grid orders all Q tiles of one split before the next: the resident working set
    becomes kv_bytes_per_head / splits, at the cost of FP32 partials and a combine pass.

    Measured on H100 (50 MiB L2) BF16 MHA D128 with fixed counts: independent random indices
    (H 1-40, 32-256 MiB K/V per head, 128-1024 blocks per row) and video-generation top-k masks. Splitting pays only once a head's K/V clearly exceeds L2, and the
    threshold rises as heads fall: 64 MiB gains with 16+ heads (+11-28%) but loses with 1-4 heads and is
    mixed at 8 (a 61 MiB, 8-head video mask lost 7%); with 1-3 heads even 112-128 MiB loses or barely
    gains. Above the threshold the best split keeps about L2 / 2 per split (128 MiB: 4-8, +27-67%;
    256 MiB: 8-16, +9-86%; a 357 MiB video mask: 16, +78-84%) while a split still holds at least 32 blocks of
    each row. 32 MiB per head never gained. This metadata-only policy cannot see shared or local KV
    neighborhoods. Unmeasured regimes return 1: GQA, variable counts, Q tiles per head below the resident
    CTA count, density above 25%.
    """
    if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16):
        return 1
    kv_blocks = int(fixed_block_sparse_num)
    batch, heads, seqlen_q, _ = q.shape
    num_kv_blocks = _ceil_div_int(k.shape[2], 64)
    if kv_blocks < 32 or k.shape[1] != heads or kv_blocks * 4 > num_kv_blocks:
        return 1
    props = torch.cuda.get_device_properties(q.device)
    l2_bytes = getattr(props, "L2_cache_size", 0)
    # SM90 blk64 keeps up to 3 CTAs resident per SM (min_blocks_per_mp); fewer Q tiles per head would put
    # several heads in one wave, a footprint this policy does not model.
    if l2_bytes <= 0 or _ceil_div_int(seqlen_q, 64) < 3 * props.multi_processor_count:
        return 1
    kv_bytes_per_head = k.shape[2] * k.shape[-1] * k.element_size() + v.shape[2] * v.shape[-1] * v.element_size()
    min_bytes = l2_bytes if heads >= 16 else (3 * l2_bytes // 2 if heads >= 4 else 4 * l2_bytes)
    if kv_bytes_per_head <= min_bytes:
        return 1
    splits = 1
    while kv_bytes_per_head > splits * l2_bytes // 2 and splits < max_kv_splits and kv_blocks // (splits * 2) >= 32:
        splits *= 2
    return splits


def _bsa_attn_fwd_sm90_blk64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    kv_splits: int = 1,
    allow_empty_block_nums: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Launch the SM90 blk64 sparse forward kernel on BHSD tensors."""
    assert q.dtype in (torch.float16, torch.bfloat16), "SM90 blk64 fwd supports fp16/bf16"
    assert q.dtype == k.dtype == v.dtype
    assert q.is_cuda and k.is_cuda and v.is_cuda
    assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4

    batch, num_q_heads, seqlen_q, head_dim = q.shape
    batch_k, num_kv_heads, seqlen_k, head_dim_k = k.shape
    assert batch_k == batch and head_dim_k == head_dim
    assert v.shape[:3] == (batch, num_kv_heads, seqlen_k)
    assert head_dim in (64, 96, 128), "SM90 blk64 fwd supports QK dim 64, 96, or 128"
    assert v.shape[-1] in (64, 96, 128), "SM90 blk64 fwd supports value dim 64, 96, or 128"
    assert q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
    kv_splits = int(kv_splits)
    assert 1 <= kv_splits <= 256, "kv_splits must be in [1, 256]"
    is_split_kv = kv_splits > 1
    # Empty rows only exist with variable counts; keep the fixed-count and split
    # specializations on the branch-free non-empty kernel.
    allow_empty_block_nums = bool(allow_empty_block_nums) and q2k_block_nums is not None and not is_split_kv
    assert seqlen_q % SM90_FWD_BLOCK_SIZE == 0, "SM90 blk64 fwd requires seqlen_q to be a multiple of 64"
    assert num_q_heads % num_kv_heads == 0, "num_q_heads must be divisible by num_kv_heads"

    gqa_ratio = num_q_heads // num_kv_heads
    num_q_blocks = seqlen_q // SM90_FWD_BLOCK_SIZE
    num_kv_blocks = (seqlen_k + SM90_FWD_BLOCK_SIZE - 1) // SM90_FWD_BLOCK_SIZE
    assert q2k_block_index.dtype == torch.int32
    assert q2k_block_index.shape[:3] == (batch, num_q_heads, num_q_blocks)

    # Variable row lengths (non-split): each head runs its Q tiles longest list first, so the grid's tail is
    # short rows (P7). Fixed counts and split-KV keep the identity order.
    has_tile_order = q2k_block_nums is not None and not is_split_kv
    if q2k_block_nums is None:
        assert block_sparse_num >= 1
        q2k_block_nums = torch.full(
            (batch, num_q_heads, num_q_blocks),
            block_sparse_num,
            dtype=torch.int32,
            device=q.device,
        )
    else:
        assert q2k_block_nums.dtype == torch.int32
        assert q2k_block_nums.shape == (batch, num_q_heads, num_q_blocks)
        q2k_block_nums = q2k_block_nums.contiguous()
    # Stable descending argsort per (b, h): equal lengths keep their natural order (adjacent tiles share K/V in
    # L2). Issued here so its small kernels run while the host prepares the launch.
    tile_order = torch.argsort(q2k_block_nums, dim=-1, descending=True, stable=True).to(torch.int32) if has_tile_order else None

    has_block_sizes = block_sizes is not None
    if has_block_sizes:
        assert block_sizes.dtype == torch.int32
        # The kernel reads block sizes with plain loads, so 1-D and 2-D inputs are broadcast as stride-0 views
        # instead of being expanded into a fresh (batch, heads, kv_blocks) copy (one extra kernel) on every call.
        block_sizes = maybe_contiguous(block_sizes)
        if block_sizes.ndim == 1:
            assert block_sizes.shape == (num_kv_blocks,)
            block_sizes_bh = block_sizes[None, None, :].expand(batch, num_q_heads, -1)
        elif block_sizes.ndim == 2:
            assert block_sizes.shape == (batch, num_kv_blocks)
            block_sizes_bh = block_sizes[:, None, :].expand(-1, num_q_heads, -1)
        else:
            assert block_sizes.shape == (batch, num_q_heads, num_kv_blocks)
            block_sizes_bh = block_sizes.contiguous()

    if softmax_scale is None:
        softmax_scale = head_dim**-0.5
    if is_split_kv:
        assert out is None, "SM90 split-KV writes FP32 partials before combine"
        out = torch.empty(
            (batch, kv_splits * num_q_heads, seqlen_q, v.shape[-1]),
            dtype=torch.float32,
            device=q.device,
        )
        lse = torch.empty(
            (batch, kv_splits * num_q_heads, seqlen_q),
            dtype=torch.float32,
            device=q.device,
        )
        split_offsets = _build_sm100_blk64_kv_split_offsets(
            q2k_block_nums,
            0,
            batch,
            num_q_heads,
            num_q_blocks,
            kv_splits,
            q.device,
        )
    else:
        if out is None:
            out = torch.empty((batch, num_q_heads, seqlen_q, v.shape[-1]), dtype=q.dtype, device=q.device)
        else:
            assert out.shape == (batch, num_q_heads, seqlen_q, v.shape[-1])
            assert out.dtype == q.dtype and out.is_cuda
        lse = torch.empty((batch, num_q_heads, seqlen_q), dtype=torch.float32, device=q.device)
        split_offsets = None

    q2k_block_index = q2k_block_index.contiguous()

    q_t = q.permute(2, 3, 1, 0)
    k_t = k.permute(2, 3, 1, 0)
    v_t = v.permute(3, 2, 1, 0)
    out_t = out.permute(2, 3, 1, 0)
    lse_t = lse.permute(2, 1, 0)
    q2k_t = q2k_block_index.permute(3, 2, 1, 0)
    q2k_nums_t = q2k_block_nums.permute(2, 1, 0)
    # An unused block-size, split-offset or tile-order slot aliases the counts tensor; the kernel never reads it
    # through that slot.
    block_sizes_t = block_sizes_bh.permute(2, 1, 0) if has_block_sizes else q2k_nums_t
    split_offsets_t = split_offsets.permute(3, 2, 1, 0) if split_offsets is not None else q2k_nums_t
    tile_order_t = tile_order.permute(2, 1, 0) if has_tile_order else q2k_nums_t
    tensors = (q_t, k_t, v_t, out_t, lse_t, q2k_t, q2k_nums_t, block_sizes_t, split_offsets_t, tile_order_t)
    # The launch records no autograd and DLPack export rejects tensors that require grad, so detach such views.
    tensors = tuple(t.detach() if t.requires_grad else t for t in tensors)
    leading_dims = (1, 1, 0, 1, 0, 0, 0, 0, 0, 0)

    # NaN takes the masking-safe nonpositive path as well (as on SM100).
    softmax_scale = float(softmax_scale)
    nonpositive_scale = not (softmax_scale > 0.0)
    compile_key = _dynamic_tensors_compile_key(
        "sm90_blk64_fwd",
        (
            _get_device_arch(),
            q.dtype,
            head_dim,
            v.shape[-1],
            gqa_ratio,
            SM90_FWD_BLOCK_SIZE,
            has_block_sizes,
            kv_splits,
            allow_empty_block_nums,
            nonpositive_scale,
            has_tile_order,
        ),
        tensors,
        leading_dims=leading_dims,
    )
    compiled = bsa_attn_fwd.compile_cache.get(compile_key)
    if compiled is None:
        # Only a cache miss builds the kernel object and the CuTe tensor views; every call hands the torch tensors
        # straight to the tvm-ffi entry point (the SM90 blk128 forward pattern), which keys the layout classes above.
        fwd_kernel = BlockSparseAttnForwardSm90Blk64(
            gqa_ratio=gqa_ratio,
            head_dim=head_dim,
            value_dim=v.shape[-1],
            blocksparse_blocksize_q=SM90_FWD_BLOCK_SIZE,
            blocksparse_blocksize_k=SM90_FWD_BLOCK_SIZE,
            dtype=torch2cute_dtype_map[q.dtype],
            acc_dtype=cutlass.Float32,
            has_block_sizes=has_block_sizes,
            num_splits=kv_splits,
            allow_empty_block_nums=allow_empty_block_nums,
            nonpositive_scale=nonpositive_scale,
            has_tile_order=has_tile_order,
        )
        aligns = (128, 128, 128, 128, 4, None, None, None, None, None)
        compiled = cute.compile(
            fwd_kernel,
            *(_to_cute_tensor(t, assumed_align=align, leading_dim=dim) for t, align, dim in zip(tensors, aligns, leading_dims)),
            softmax_scale,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        bsa_attn_fwd.compile_cache[compile_key] = compiled

    current_stream = cuda.CUstream(torch.cuda.current_stream(torch.cuda.current_device()).cuda_stream)
    with torch.cuda.nvtx.range("bsa_attn_fwd_sm90_blk64_kernel"):
        compiled(*tensors, softmax_scale, current_stream)

    if is_split_kv:
        return _combine_blk64_kv_bucketed_partials(q, out, lse, kv_splits)
    return out, lse


def _bsa_attn_fwd_sm120(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    sparse_block_size: int,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    kv_splits: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Launch a native SM120 sparse forward kernel on BHSD tensors."""
    assert sparse_block_size in (SM120_FWD_BLOCK_SIZE, SM120_BLK128_FWD_BLOCK_SIZE)
    kernel_cls = BlockSparseAttnForwardSm120Blk64 if sparse_block_size == SM120_FWD_BLOCK_SIZE else BlockSparseAttnForwardSm120Blk128

    assert q.dtype in (torch.float16, torch.bfloat16), "SM120 fwd supports fp16/bf16"
    assert q.dtype == k.dtype == v.dtype
    assert q.is_cuda and k.is_cuda and v.is_cuda
    assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4

    batch, num_q_heads, seqlen_q, head_dim = q.shape
    batch_k, num_kv_heads, seqlen_k, head_dim_k = k.shape
    assert batch_k == batch and head_dim_k == head_dim
    assert v.shape[:3] == (batch, num_kv_heads, seqlen_k)
    assert head_dim == 128, "SM120 fwd currently requires QK dim 128"
    assert v.shape[-1] == 128, "SM120 fwd currently requires value dim 128"
    assert q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
    assert num_q_heads % num_kv_heads == 0, "num_q_heads must be divisible by num_kv_heads"

    gqa_ratio = num_q_heads // num_kv_heads
    num_q_blocks = _ceil_div_int(seqlen_q, sparse_block_size)
    num_kv_blocks = _ceil_div_int(seqlen_k, sparse_block_size)
    assert q2k_block_index.dtype == torch.int32
    assert q2k_block_index.shape[:3] == (batch, num_q_heads, num_q_blocks)

    has_block_nums = q2k_block_nums is not None and q2k_block_nums.numel() > 0
    if not has_block_nums:
        assert block_sparse_num >= 1
        assert block_sparse_num <= q2k_block_index.shape[-1]
    else:
        assert q2k_block_nums.dtype == torch.int32
        assert q2k_block_nums.shape == (batch, num_q_heads, num_q_blocks)
        q2k_block_nums = q2k_block_nums.contiguous()

    has_block_sizes = block_sizes is not None and block_sizes.numel() > 0
    block_sizes_mode = 0
    if has_block_sizes:
        assert block_sizes.dtype == torch.int32
        if block_sizes.ndim == 1:
            assert block_sizes.shape == (num_kv_blocks,)
            block_sizes_t = block_sizes.contiguous()
            block_sizes_mode = 1
        elif block_sizes.ndim == 2:
            assert block_sizes.shape == (batch, num_kv_blocks)
            block_sizes_t = block_sizes.contiguous().permute(1, 0)
            block_sizes_mode = 2
        else:
            assert block_sizes.shape == (batch, num_q_heads, num_kv_blocks)
            block_sizes_t = block_sizes.contiguous().permute(2, 1, 0)
            block_sizes_mode = 3

    use_fa4_blk128 = (
        sparse_block_size == SM120_BLK128_FWD_BLOCK_SIZE and not has_block_nums and not has_block_sizes and seqlen_k % SM120_BLK128_FWD_BLOCK_SIZE == 0
    )
    if use_fa4_blk128 or kv_splits != 1:
        from cudnn.frost.buffers import cutedsl_requirement_error

        requirement_error = cutedsl_requirement_error("SM120 FA4-style blk128 forward" if use_fa4_blk128 else "SM120 blk64 cluster split-KV")
        if requirement_error is not None:
            raise RuntimeError(requirement_error)
    if use_fa4_blk128:
        from cudnn.block_sparse_attention.csrc.fwd.sm120_blk128.bsa_fwd_sm120_fa4 import (
            BlockSparseAttnForwardSm120Blk128Fa4,
        )

        kernel_cls = BlockSparseAttnForwardSm120Blk128Fa4

    if softmax_scale is None:
        softmax_scale = head_dim**-0.5
    if out is None:
        out = torch.empty((batch, num_q_heads, seqlen_q, v.shape[-1]), dtype=q.dtype, device=q.device)
    else:
        assert out.shape == (batch, num_q_heads, seqlen_q, v.shape[-1])
        assert out.dtype == q.dtype and out.is_cuda

    lse = torch.empty((batch, num_q_heads, seqlen_q), dtype=torch.float32, device=q.device)

    q2k_block_index = q2k_block_index.contiguous()

    q_t = q.permute(2, 3, 1, 0)
    k_t = k.permute(2, 3, 1, 0)
    v_t = v.permute(3, 2, 1, 0)
    out_t = out.permute(2, 3, 1, 0)
    lse_t = lse.permute(2, 1, 0)
    q2k_t = q2k_block_index.permute(3, 2, 1, 0)
    q2k_nums_t = q2k_block_nums.permute(2, 1, 0) if has_block_nums else q2k_t

    q_cute = from_dlpack(q_t.detach(), assumed_align=128)
    k_cute = from_dlpack(k_t.detach(), assumed_align=128)
    v_cute = from_dlpack(v_t.detach(), assumed_align=128)
    out_cute = from_dlpack(out_t.detach(), assumed_align=128)
    lse_cute = from_dlpack(lse_t.detach(), assumed_align=4)
    q2k_cute = from_dlpack(q2k_t.detach())
    q2k_nums_cute = from_dlpack(q2k_nums_t.detach())
    block_sizes_cute = from_dlpack(block_sizes_t.detach()) if has_block_sizes else q2k_nums_cute

    current_stream = cuda.CUstream(torch.cuda.current_stream(torch.cuda.current_device()).cuda_stream)
    fwd_kernel = kernel_cls(
        gqa_ratio=gqa_ratio,
        head_dim=head_dim,
        value_dim=v.shape[-1],
        blocksparse_blocksize_q=sparse_block_size,
        blocksparse_blocksize_k=sparse_block_size,
        dtype=torch2cute_dtype_map[q.dtype],
        acc_dtype=cutlass.Float32,
        has_block_sizes=has_block_sizes,
        has_block_nums=has_block_nums,
        block_sizes_mode=block_sizes_mode,
        **({"kv_splits": kv_splits} if kv_splits != 1 else {}),
    )

    compile_key = (
        f"sm120_blk{sparse_block_size}_{'fa4' if use_fa4_blk128 else 'general'}",
        kv_splits,
        _get_device_arch(),
        q.dtype,
        head_dim,
        v.shape[-1],
        gqa_ratio,
        sparse_block_size,
        _tensor_static_compile_key(q_t),
        _tensor_static_compile_key(k_t),
        _tensor_static_compile_key(v_t),
        _tensor_static_compile_key(out_t),
        _tensor_static_compile_key(lse_t),
        _tensor_static_compile_key(q2k_t),
        _tensor_static_compile_key(q2k_nums_t) if has_block_nums else None,
        has_block_nums,
        has_block_sizes,
        block_sizes_mode,
        _tensor_static_compile_key(block_sizes_t) if has_block_sizes else None,
    )
    args = (
        q_cute,
        k_cute,
        v_cute,
        out_cute,
        lse_cute,
        q2k_cute,
        q2k_nums_cute,
        block_sparse_num,
        block_sizes_cute,
        softmax_scale,
    )
    if compile_key not in bsa_attn_fwd.compile_cache:
        bsa_attn_fwd.compile_cache[compile_key] = cute.compile(
            fwd_kernel,
            *args,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        )

    with torch.cuda.nvtx.range(f"bsa_attn_fwd_sm120_blk{sparse_block_size}_kernel"):
        bsa_attn_fwd.compile_cache[compile_key](*args, current_stream)

    return out, lse


def _bsa_attn_fwd_sm120_blk64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Launch the native SM120 blk64 sparse forward kernel."""
    return _bsa_attn_fwd_sm120(
        q,
        k,
        v,
        q2k_block_index,
        block_sparse_num,
        SM120_FWD_BLOCK_SIZE,
        block_sizes=block_sizes,
        q2k_block_nums=q2k_block_nums,
        softmax_scale=softmax_scale,
        out=out,
    )


def _sm90_blk128_leading_dim(t):
    return next((i for i, stride in enumerate(t.stride()) if stride == 1), None)


def _sm90_blk128_tensor_key(t):
    # Match mark_layout_dynamic: extents and non-unit strides are runtime values.
    return None if t is None else (t.dtype, t.ndim, _sm90_blk128_leading_dim(t), tuple(s == 0 for s in t.stride()))


def _to_sm90_blk128_dynamic_tensor(t, assumed_align):
    if t is None:
        return None
    return from_dlpack(t.detach(), assumed_align=assumed_align, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=_sm90_blk128_leading_dim(t))


def _validate_sm90_blk128_tma(**tensors):
    for name, t in tensors.items():
        if t.stride(-1) != 1 or t.data_ptr() % 16 or any(s % 8 for n, s in zip(t.shape[:-1], t.stride()[:-1]) if n > 1):
            raise NotImplementedError(f"SM90 blk128 requires 16-byte aligned rows for {name}; got shape={tuple(t.shape)}, strides={t.stride()}")


def _require_sm90_blk128_cutedsl():
    if _cutlass_dsl_version() < (4, 6, 2):
        raise RuntimeError(f"SM90 blk128 BSA requires nvidia-cutlass-dsl>=4.6.2; found {cutlass.__version__}")


def _bsa_attn_fwd_sm90_blk128(q, k, v, indices, count, sizes=None, counts=None, scale=None, layout="bhsd", splits=1):
    _require_sm90_blk128_cutedsl()
    from .csrc.fwd.sm90_blk128.bsa_fwd_sm90 import BlockSparseAttnForwardSm90Blk128

    _validate_sm90_blk128_tma(q=q, k=k, v=v)
    q, k, v = (q, k, v) if layout == "bhsd" else (q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    b, h, sq, d = q.shape
    dv = v.shape[-1]
    variable = counts is not None
    # Variable list lengths without KV splits: each head runs its Q tiles longest list first, so the grid's tail is
    # short lists and lists nested in each other are walked together (P7 of the SM90 blk64 forward). The stable
    # descending argsort per (b, h) keeps equal lengths in their natural order; it stays on the device (no host
    # synchronization, CUDA-graph safe) and is issued here so its small kernels run while the host prepares the launch.
    has_tile_order = variable and splits == 1
    if has_tile_order and counts.shape[-1] != (sq + 127) // 128:
        # The order ranks every length it is given and the grid has one CTA per Q tile of q: a length for a tile
        # that q does not have would take the CTA of a real tile, whose output rows would then stay unwritten.
        raise ValueError(f"q2k_block_nums must hold one list length per Q tile: expected {(sq + 127) // 128}, got {counts.shape[-1]}")
    order = torch.argsort(counts, dim=-1, descending=True, stable=True) if has_tile_order else None
    if splits == 1:
        out = torch.empty((b, h, sq, dv) if layout == "bhsd" else (b, sq, h, dv), device=q.device, dtype=q.dtype)
        out_bh = out if layout == "bhsd" else out.transpose(1, 2)
    else:
        out_bh = torch.empty((b, h * splits, sq, dv), device=q.device, dtype=torch.float32)
    lse = torch.empty((b, h * splits, sq), device=q.device, dtype=torch.float32)
    args = (
        q.permute(2, 3, 1, 0),
        k.permute(2, 3, 1, 0),
        v.permute(3, 2, 1, 0),
        out_bh.permute(2, 3, 1, 0),
        lse.permute(2, 1, 0),
        indices.permute(3, 2, 1, 0),
        counts.permute(2, 1, 0) if counts is not None else indices,
        sizes if sizes is not None else indices,
        # An unused tile-order slot aliases the index tensor, like the count and size slots; the kernel never reads it.
        order.permute(2, 1, 0) if has_tile_order else indices,
    )
    stages = 1 if not variable and (count + splits - 1) // splits <= 1 else 2
    has_kv_tail = k.shape[2] % 128 != 0
    scale_nonpositive = scale is not None and scale <= 0
    key = (
        q.device.index,
        d,
        dv,
        h // k.shape[1],
        scale_nonpositive,
        variable,
        sizes.ndim if sizes is not None else 0,
        splits,
        stages,
        has_kv_tail,
        has_tile_order,
        *map(_sm90_blk128_tensor_key, args),
    )
    stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    if key not in _bsa_attn_fwd_sm90_blk128.compile_cache:
        kernel = BlockSparseAttnForwardSm90Blk128(
            d,
            dv,
            h // k.shape[1],
            variable,
            sizes.ndim if sizes is not None else 0,
            splits,
            stages,
            scale_nonpositive,
            has_kv_tail,
            has_tile_order=has_tile_order,
        )
        _bsa_attn_fwd_sm90_blk128.compile_cache[key] = cute.compile(
            kernel,
            *(_to_sm90_blk128_dynamic_tensor(t, 16 if i < 4 else 4) for i, t in enumerate(args)),
            cutlass.Float32(1.0),
            cutlass.Int32(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
    with torch.cuda.nvtx.range("cudnn_bsa_sm90_blk128_fwd"):
        # The launch records no autograd and DLPack export rejects tensors that require grad, so detach such views.
        _bsa_attn_fwd_sm90_blk128.compile_cache[key](*(t.detach() if t.requires_grad else t for t in args), d**-0.5 if scale is None else scale, count, stream)
    if splits > 1:
        out, lse = _combine_blk64_kv_bucketed_partials(q, out_bh, lse, splits)
        if layout == "bshd":
            out = out.transpose(1, 2).contiguous()
    return out, lse


_bsa_attn_fwd_sm90_blk128.compile_cache = {}


def _bsa_attn_bwd_sm90_blk128(do, q, k, v, o, lse, indices, count, sizes=None, counts=None, scale=None, dq=None, dk=None, dv=None, bucket=None):
    _require_sm90_blk128_cutedsl()
    from .csrc.bwd.sm90_blk128.bsa_bwd_sm90 import BlockSparseAttnBackwardSm90Blk128

    _validate_sm90_blk128_tma(q=q, k=k, v=v, o=o, do=do)
    b, h, sq, d = q.shape
    sk = k.shape[2]
    bucket = 256 if bucket is None else bucket
    if bucket <= 0:
        raise ValueError("bucket_size_blocks must be positive")
    if indices.shape[2] != (sq + 127) // 128:
        # The CSR lists one Q128 row per row of this tensor. The kernel's compute warps look for a missing second Q64
        # half only when ceil(sq / 64) is odd, so a row past the last Q128 block would leave them waiting for a Q stage
        # that the loader warps skip (a hang); a missing row would silently drop its edges.
        raise ValueError(f"q2k_block_index must list {(sq + 127) // 128} query blocks for seqlen_q={sq} and sparse_block_size=128, got {tuple(indices.shape)}")
    # One Q group stores dK/dV directly and needs no FP32 dK/dV accumulators. Several groups reduce into them, so they
    # must start at zero: that memset (1 GB, 0.3 ms on a 255k-token, 4-head problem) depends on nothing the CSR build
    # produces and is the first device work of the call. The host side of the CSR build then runs under it instead of
    # ahead of it with an idle GPU. The group count is the CSR builder's own formula (checked below).
    num_q_groups = (indices.shape[2] + bucket - 1) // bucket
    direct_kv = num_q_groups == 1
    workspace = _empty_bwd_workspace_with_zeroed_accum(
        batch_size=b,
        num_heads=h,
        seqlen_q=sq,
        seqlen_k=sk,
        head_dim=d,
        round_q_to=128,
        round_k_to=128,
        round_d_to=32,
        zero_dq_accum=False,
        device=q.device,
        zero_kv_accum=not direct_kv,
        include_dkv_accum=not direct_kv,
    )
    offsets, edges, _, _ = build_bucketed_k2q_csr_cutedsl(
        indices, count, (sk + 127) // 128, bucket_size_blocks=bucket, q2k_block_nums=counts, parallel_offsets=True
    )
    if offsets.shape[2] != num_q_groups:
        # Not an assert, which `python -O` removes: the workspace above was sized and zeroed for num_q_groups, and a
        # multi-group kernel on a workspace without dK/dV accumulators would reduce out of bounds.
        raise RuntimeError(f"the bucketed K2Q CSR has {offsets.shape[2]} Q groups, but the backward workspace was prepared for {num_q_groups}")
    dq = torch.empty_like(q) if dq is None else dq
    dk = torch.empty_like(k) if dk is None else dk
    dv = torch.empty_like(v) if dv is None else dv
    _validate_sm90_blk128_tma(dq=dq, dk=dk, dv=dv)
    if sizes is not None and sizes.ndim == 1:
        sizes = sizes[None, :].expand(b, -1)
    args = (do, o, q, k, v, lse, dq, dk, dv, offsets, edges, sizes, workspace)
    scale_nonpositive = scale is not None and scale <= 0
    has_kv_tail = sk % 128 != 0
    key = (q.device.index, d, scale_nonpositive, direct_kv, has_kv_tail, *map(_sm90_blk128_tensor_key, args))
    shape = (sq, sk, d, (h, b))
    stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    if key not in _bsa_attn_bwd_sm90_blk128.compile_cache:
        kernel = BlockSparseAttnBackwardSm90Blk128(
            cutlass.BFloat16 if q.dtype == torch.bfloat16 else cutlass.Float16, d, d, scale_nonpositive, direct_kv, has_kv_tail
        )
        cargs = tuple(_to_sm90_blk128_dynamic_tensor(t, 4 if i in (5, 9, 10, 11) else 16) for i, t in enumerate(args))
        _bsa_attn_bwd_sm90_blk128.compile_cache[key] = cute.compile(
            kernel, shape, *cargs, cutlass.Float32(1.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False), options="--enable-tvm-ffi"
        )
    with torch.cuda.nvtx.range("cudnn_bsa_sm90_blk128_bwd"):
        _bsa_attn_bwd_sm90_blk128.compile_cache[key](shape, *args, d**-0.5 if scale is None else scale, stream)
    return dq, dk, dv


_bsa_attn_bwd_sm90_blk128.compile_cache = {}


def _require_sm90_fp8_blk128_cutedsl() -> None:
    if _cutlass_dsl_version() < (4, 6, 2):
        raise RuntimeError(f"SM90 FP8 blk128 requires nvidia-cutlass-dsl>=4.6.2; found {cutlass.__version__}")


def _bsa_attn_fwd_sm90_fp8(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    softmax_scale: Optional[float],
    sparse_block_size: int,
    compile_cache: dict,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run Hopper FP8 QK/PV with BHSD Q/K and pretransposed BHDS V."""
    if sparse_block_size == 128:
        _require_sm90_fp8_blk128_cutedsl()
    else:
        _require_sage_fp8_cutedsl()

    if any(t.ndim != 4 for t in (q_fp8, k_fp8, v_fp8)):
        raise ValueError("SM90 FP8 Q/K/V must be rank-4 tensors")
    batch, heads, sq, dim = q_fp8.shape
    sk = k_fp8.shape[2]
    if min(batch, heads, sq, sk) < 1 or dim != 128 or sq % sparse_block_size or sk % sparse_block_size:
        raise ValueError(f"SM90 FP8 requires positive B/H/Sq/Sk, D=128 and Sq/Sk multiples of {sparse_block_size}")
    if k_fp8.shape != (batch, heads, sk, 128) or v_fp8.shape != (batch, heads, 128, sk):
        raise ValueError("SM90 FP8 requires MHA BHSD Q/K and BHDS V")
    for tensor in (q_fp8, k_fp8, v_fp8):
        if tensor.dtype != torch.float8_e4m3fn or not tensor.is_contiguous():
            raise ValueError("SM90 FP8 Q/K/V must be contiguous E4M3 in their declared layouts")
    for tensor, shape in ((q_scale, (batch, heads, sq)), (k_scale, (batch, heads, sk // 16)), (v_scale, (heads, 128))):
        if tensor.dtype != torch.float32 or tensor.shape != shape or not tensor.is_contiguous():
            raise ValueError(f"SM90 FP8 scales must be contiguous FP32 with shape {shape}")
    if q2k_block_index.ndim != 4 or q2k_block_index.dtype != torch.int32 or q2k_block_index.shape[:3] != (batch, heads, sq // sparse_block_size):
        raise ValueError(f"SM90 FP8 indices must be int32 with shape (B,H,Sq/{sparse_block_size},capacity)")
    if not isinstance(block_sparse_num, int) or not 1 <= block_sparse_num <= q2k_block_index.shape[-1]:
        raise ValueError("SM90 FP8 block_sparse_num must be a positive integer within index capacity")
    tensors = (q_fp8, k_fp8, v_fp8, q_scale, k_scale, v_scale, q2k_block_index)
    if any(not t.is_cuda or t.device != q_fp8.device for t in tensors):
        raise ValueError("SM90 FP8 tensors must share one CUDA device")
    if any(t.data_ptr() % 16 for t in (q_fp8, k_fp8, v_fp8)):
        raise ValueError("SM90 FP8 Q/K/V must have 16-byte aligned storage")
    if torch.cuda.get_device_capability(q_fp8.device)[0] != 9:
        raise ValueError("SM90 FP8 requires a Hopper device")
    if softmax_scale is None:
        softmax_scale = 128**-0.5
    if not isinstance(softmax_scale, (int, float)) or not math.isfinite(softmax_scale):
        raise ValueError("softmax_scale must be a finite host scalar")

    with torch.cuda.device(q_fp8.device):
        out = torch.empty((batch, heads, sq, 128), dtype=torch.bfloat16, device=q_fp8.device)
        lse = torch.empty((batch, heads, sq), dtype=torch.float32, device=q_fp8.device)
        runtime_tensors = (
            q_fp8.permute(2, 3, 1, 0),
            k_fp8.permute(2, 3, 1, 0),
            v_fp8.permute(2, 3, 1, 0),
            out.permute(2, 3, 1, 0),
            lse.permute(2, 1, 0),
            q2k_block_index.permute(3, 2, 1, 0),
            q_scale.permute(2, 1, 0),
            k_scale.permute(2, 1, 0),
            v_scale.permute(1, 0),
        )
        # Sparse indices are scalar loads, so they can use their native
        # strides, including prefix slices, stepped views and broadcasts.
        # mark_layout_dynamic requires an explicitly selected leading axis
        # to have stride 1; if none exists, leave every stride dynamic.
        indices = runtime_tensors[5]
        index_leading_dim = next((i for i, stride in enumerate(indices.stride()) if stride == 1), None)
        leading_dims = (1, 1, 1, 1, 0, index_leading_dim, 0, 0, 0)
        cute_tensors = tuple(
            _to_cute_tensor(
                t,
                assumed_align=16 if i < 4 else 4,
                leading_dim=leading_dims[i],
                fully_dynamic=i == 5 and index_leading_dim is None,
                enable_tvm_ffi=False,
            )
            for i, t in enumerate(runtime_tensors)
        )
        num_sms = torch.cuda.get_device_properties(q_fp8.device).multi_processor_count
        # Record only static layout properties. In particular, changing a
        # stepped view from stride 2 to 3 must not compile another kernel.
        indices_layout_key = (indices.dtype, indices.ndim, index_leading_dim, tuple(stride == 0 for stride in indices.stride()))
        key = _dynamic_tensors_compile_key(
            f"sm90_fp8_blk{sparse_block_size}_bhds",
            (_get_device_arch(), num_sms, indices_layout_key),
            runtime_tensors[:5] + runtime_tensors[6:],
            leading_dims=leading_dims[:5] + leading_dims[6:],
        )
        args = (*cute_tensors[:6], Int32(block_sparse_num), *cute_tensors[6:], Float32(softmax_scale))
        if key not in compile_cache:
            if sparse_block_size == 128:
                from .csrc.fwd.sm90_blk128.bsa_fwd_sm90_fp8 import BlockSparseAttnForwardFp8Sm90Blk128

                kernel = BlockSparseAttnForwardFp8Sm90Blk128()
            else:
                from .csrc.fwd.sm90_blk64.bsa_fwd_sm90_fp8 import BlockSparseAttnForwardFp8Sm90Blk64

                kernel = BlockSparseAttnForwardFp8Sm90Blk64(num_sms)
            compile_cache[key] = cute.compile(kernel, *args, cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False))
        stream = cuda.CUstream(torch.cuda.current_stream(q_fp8.device).cuda_stream)
        with torch.cuda.nvtx.range(f"bsa_attn_fwd_sm90_fp8_blk{sparse_block_size}_kernel"):
            compile_cache[key](*args, stream)
    return out, lse


def _bsa_attn_fwd_sm90_fp8_blk64(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    softmax_scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run Hopper FP8 blk64 with BHSD Q/K and explicitly BHDS V."""
    return _bsa_attn_fwd_sm90_fp8(
        q_fp8,
        k_fp8,
        v_fp8,
        q_scale,
        k_scale,
        v_scale,
        q2k_block_index,
        block_sparse_num,
        softmax_scale,
        64,
        _bsa_attn_fwd_sm90_fp8_blk64.compile_cache,
    )


_bsa_attn_fwd_sm90_fp8_blk64.compile_cache = {}


def _bsa_attn_fwd_sm90_fp8_blk128(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    softmax_scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run Hopper FP8 blk128 with BHSD Q/K and explicitly BHDS V."""
    return _bsa_attn_fwd_sm90_fp8(
        q_fp8,
        k_fp8,
        v_fp8,
        q_scale,
        k_scale,
        v_scale,
        q2k_block_index,
        block_sparse_num,
        softmax_scale,
        128,
        _bsa_attn_fwd_sm90_fp8_blk128.compile_cache,
    )


_bsa_attn_fwd_sm90_fp8_blk128.compile_cache = {}


def _bsa_attn_fwd_sm120_fp8(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    softmax_scale: float,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    *,
    sparse_block_size: int = 64,
    v_block_size: int = 0,
    k_quant_block_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Launch native SM120 Sage FP8 with unchanged 64- or 128-block metadata."""
    _require_sage_fp8_cutedsl()
    if type(k_quant_block_size) is not int or k_quant_block_size not in (1, 16):
        raise ValueError("k_quant_block_size must be 1 or 16")
    if k_quant_block_size == 1 and sparse_block_size != 128:
        raise NotImplementedError("per-token K scaling requires SM120 blk128")
    assert sparse_block_size in (64, 128)
    assert v_block_size in (0, 128)
    assert v_block_size == 0 or sparse_block_size == 128
    if sparse_block_size == 128:
        from cudnn.block_sparse_attention.csrc.fwd.sm120_blk128.bsa_fwd_sm120_fp8 import (
            BlockSparseAttnForwardFp8Sm120Blk128 as Kernel,
        )
    else:
        from cudnn.block_sparse_attention.csrc.fwd.sm120_blk64.bsa_fwd_sm120_fp8 import (
            BlockSparseAttnForwardFp8Sm120Blk64 as Kernel,
        )

    batch, num_heads, seqlen_q, head_dim = q_fp8.shape
    seqlen_k = k_fp8.shape[2]
    assert q_fp8.dtype == torch.float8_e4m3fn
    assert k_fp8.dtype == q_fp8.dtype and v_fp8.dtype == q_fp8.dtype
    assert k_fp8.shape == (batch, num_heads, seqlen_k, head_dim)
    if v_block_size == 128:
        assert v_fp8.shape == (batch, num_heads, _ceil_div_int(seqlen_k, 128), head_dim, 128)
        assert v_fp8.is_contiguous()
    else:
        assert v_fp8.shape == k_fp8.shape
    assert q_scale.shape == (batch, num_heads, seqlen_q)
    assert k_scale.shape == (batch, num_heads, _ceil_div_int(seqlen_k, k_quant_block_size))
    assert v_scale.shape == (num_heads, head_dim)

    num_q_blocks = _ceil_div_int(seqlen_q, sparse_block_size)
    num_kv_blocks = _ceil_div_int(seqlen_k, sparse_block_size)
    assert q2k_block_index.dtype == torch.int32
    assert q2k_block_index.shape[:3] == (batch, num_heads, num_q_blocks)
    q2k_block_index = q2k_block_index.contiguous()

    has_block_nums = q2k_block_nums is not None and q2k_block_nums.numel() > 0
    if has_block_nums:
        assert q2k_block_nums.dtype == torch.int32
        assert q2k_block_nums.shape == (batch, num_heads, num_q_blocks)
        q2k_block_nums = q2k_block_nums.contiguous()
        fixed_block_sparse_num = 0
    else:
        assert 1 <= block_sparse_num <= q2k_block_index.shape[-1]
        fixed_block_sparse_num = int(block_sparse_num)

    has_block_sizes = block_sizes is not None and block_sizes.numel() > 0
    block_sizes_mode = 0
    if has_block_sizes:
        assert block_sizes.dtype == torch.int32
        if block_sizes.ndim == 1:
            assert block_sizes.shape == (num_kv_blocks,)
            block_sizes_t = block_sizes.contiguous()
            block_sizes_mode = 1
        elif block_sizes.ndim == 2:
            assert block_sizes.shape == (batch, num_kv_blocks)
            block_sizes_t = block_sizes.contiguous().permute(1, 0)
            block_sizes_mode = 2
        else:
            assert block_sizes.ndim == 3
            assert block_sizes.shape == (batch, num_heads, num_kv_blocks)
            block_sizes_t = block_sizes.contiguous().permute(2, 1, 0)
            block_sizes_mode = 3

    out = torch.empty(
        (batch, num_heads, seqlen_q, head_dim),
        dtype=torch.bfloat16,
        device=q_fp8.device,
    )
    lse = torch.empty(
        (batch, num_heads, seqlen_q),
        dtype=torch.float32,
        device=q_fp8.device,
    )

    q_t = q_fp8.permute(2, 3, 1, 0)
    k_t = k_fp8.permute(2, 3, 1, 0)
    v_t = v_fp8.permute(3, 4, 2, 1, 0) if v_block_size == 128 else v_fp8.permute(3, 2, 1, 0)
    out_t = out.permute(2, 3, 1, 0)
    lse_t = lse.permute(2, 1, 0)
    q_scale_t = q_scale.permute(2, 1, 0)
    k_scale_t = k_scale.permute(2, 1, 0)
    v_scale_t = v_scale.permute(1, 0)
    q2k_t = q2k_block_index.permute(3, 2, 1, 0)
    q2k_nums_t = q2k_block_nums.permute(2, 1, 0) if has_block_nums else q2k_t
    if not has_block_sizes:
        block_sizes_t = q2k_nums_t

    runtime_tensors = (
        q_t,
        k_t,
        v_t,
        out_t,
        lse_t,
        q_scale_t,
        k_scale_t,
        v_scale_t,
        q2k_t,
        q2k_nums_t,
        block_sizes_t,
    )
    cute_tensors = tuple(
        _to_cute_tensor(
            tensor,
            assumed_align=(128 if index < 4 else 4 if index in (4, 5, 6, 7) else None),
            leading_dim=(1 if index in (0, 1, 3) or (index == 2 and v_block_size == 128) else 0),
            enable_tvm_ffi=False,
        )
        for index, tensor in enumerate(runtime_tensors)
    )
    current_stream = cuda.CUstream(torch.cuda.current_stream(torch.cuda.current_device()).cuda_stream)
    tile_m = sparse_block_size
    wave_split = 0
    # Short loops benefit from consuming each K32 probability chunk promptly.
    # Long fixed-count loops amortize conversion/synchronization over K64.
    # This is a scheduling choice, not a change to the N128 softmax reduction.
    p_tile_size = 32
    if sparse_block_size == 128 and k_quant_block_size == 1 and v_block_size == 128 and not has_block_nums and fixed_block_sparse_num >= 128:
        p_tile_size = 64
    k_scale_tma = (
        sparse_block_size == 128
        and k_quant_block_size == 1
        and v_block_size == 128
        and k_scale_t.dtype == torch.float32
        and k_scale_t.data_ptr() % 16 == 0
        and k_scale_t.stride(0) == 1
        and all(stride > 0 and stride % 4 == 0 for stride in k_scale_t.stride()[1:])
    )
    if sparse_block_size == 128 and k_quant_block_size == 1 and v_block_size == 128 and not has_block_nums and not has_block_sizes:
        num_sms = _get_device_sm_count_for_device(q_fp8.device.index)
        num_query_tiles = num_q_blocks * batch * num_heads
        # Split a short, sparse wave into twice as many M64 CTAs. Longer
        # loops retain M128 so K/V loads are amortized over more query rows.
        if fixed_block_sparse_num <= 4 and num_sms <= num_query_tiles <= 2 * num_sms:
            tile_m = 64
        elif fixed_block_sparse_num >= 16 and num_sms < num_query_tiles <= num_sms + num_sms // 2:
            # A small final wave wastes most SMs at M128. Split only that
            # wave; full M64 dispatch repeats too many K/V loads in dense loops.
            wave_split = num_sms
    fwd_kernel = Kernel(
        gqa_ratio=1,
        head_dim=head_dim,
        value_dim=head_dim,
        blocksparse_blocksize_q=sparse_block_size,
        blocksparse_blocksize_k=sparse_block_size,
        dtype=cutlass.Float8E4M3FN,
        acc_dtype=cutlass.Float32,
        has_block_sizes=has_block_sizes,
        has_block_nums=has_block_nums,
        block_sizes_mode=block_sizes_mode,
        **({"v_block_size": v_block_size} if v_block_size else {}),
        **(
            {"k_quant_block_size": k_quant_block_size, "tile_m": tile_m, "wave_split": wave_split, "k_scale_tma": k_scale_tma, "_p_tile_size": p_tile_size}
            if sparse_block_size == 128
            else {}
        ),
    )
    compile_options = getattr(fwd_kernel, "_compile_options", "")
    if has_block_nums or fixed_block_sparse_num < getattr(fwd_kernel, "_compile_min_blocks", 0):
        compile_options = ""
    compile_key = _dynamic_tensors_compile_key(
        f"sm120_fp8_blk{sparse_block_size}",
        (
            _get_device_arch(),
            v_block_size,
            k_quant_block_size,
            tile_m,
            wave_split,
            k_scale_tma,
            p_tile_size,
            head_dim,
            has_block_nums,
            has_block_sizes,
            block_sizes_mode,
            compile_options,
        ),
        runtime_tensors,
        leading_dims=(1, 1, 1 if v_block_size == 128 else 0, 1, 0, 0, 0, 0, 0, 0, 0),
    )
    args = (
        *cute_tensors[:10],
        fixed_block_sparse_num,
        cute_tensors[10],
        softmax_scale,
    )
    if compile_key not in _bsa_attn_fwd_sm120_fp8.compile_cache:
        _bsa_attn_fwd_sm120_fp8.compile_cache[compile_key] = cute.compile(
            fwd_kernel,
            *args,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            **({"options": compile_options} if compile_options else {}),
        )

    with torch.cuda.nvtx.range(f"bsa_attn_fwd_sm120_fp8_blk{sparse_block_size}_kernel"):
        _bsa_attn_fwd_sm120_fp8.compile_cache[compile_key](
            *args,
            current_stream,
        )
    return out, lse


_bsa_attn_fwd_sm120_fp8.compile_cache = {}


def _bsa_attn_fwd_sm120_fp8_blk64(*args, **kwargs):
    """Keep the existing private blk64 launch entry point."""
    return _bsa_attn_fwd_sm120_fp8(*args, **kwargs)


_bsa_attn_fwd_sm120_fp8_blk64.compile_cache = _bsa_attn_fwd_sm120_fp8.compile_cache


def _combine_blk64_kv_bucketed_partials(
    q: torch.Tensor,
    o_partial_phys: torch.Tensor,
    lse_partial_phys: torch.Tensor,
    kv_splits: int,
    output_dtype: Optional[torch.dtype] = None,
    layout: str = "bhsd",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Combine KV-bucketed partial outputs using the shared CuTeDSL combine kernel."""
    if BlockSparseAttnForwardCombine is None:
        raise ImportError("BlockSparseAttnForwardCombine is unavailable. Ensure local CuTe " "helpers are importable.")

    kv_splits = int(kv_splits)
    assert 1 <= kv_splits <= 256, "kv_splits must be in [1, 256]"

    batch, num_heads, seqlen_q, _ = q.shape
    head_dim = o_partial_phys.shape[-1]
    if o_partial_phys.dtype != torch.float32:
        raise TypeError("KV-bucketed blk64 fwd requires fp32 O partial")
    output_dtype = q.dtype if output_dtype is None else output_dtype

    split_heads = kv_splits * num_heads
    o_partial = o_partial_phys.as_strided(
        (kv_splits, batch, seqlen_q, num_heads, head_dim),
        (
            num_heads * seqlen_q * head_dim,
            seqlen_q * split_heads * head_dim,
            head_dim,
            seqlen_q * head_dim,
            1,
        ),
    )
    lse_partial = lse_partial_phys.as_strided(
        (kv_splits, batch, seqlen_q, num_heads),
        (
            num_heads * seqlen_q,
            seqlen_q * split_heads,
            1,
            seqlen_q,
        ),
    )
    out_shape = (batch, num_heads, seqlen_q, head_dim) if layout == "bhsd" else (batch, seqlen_q, num_heads, head_dim)
    out = torch.empty(
        out_shape,
        dtype=output_dtype,
        device=q.device,
    )
    out_bshd = out.transpose(1, 2) if layout == "bhsd" else out
    lse = torch.empty(
        (batch, num_heads, seqlen_q),
        dtype=torch.float32,
        device=q.device,
    )
    lse_bsh = lse.transpose(1, 2)
    dtype = torch2cute_dtype_map[output_dtype]
    log_max_splits = _ceil_log2_int(kv_splits)
    # Baseline combine geometry; a single configuration is easier to maintain.
    combine_tile_m = 16
    combine_k_block_size = 64
    combine_num_threads = 128
    combine_stages = 4

    current_stream = cuda.CUstream(torch.cuda.current_stream(torch.cuda.current_device()).cuda_stream)
    compile_key = _bsa_fwd_blk64_kv_bucketed_combine_compile_key(
        _get_device_arch(),
        dtype,
        head_dim,
        combine_tile_m,
        combine_k_block_size,
        log_max_splits,
        combine_num_threads,
        combine_stages,
    ) + (layout, q.device.index)
    if compile_key not in _combine_blk64_kv_bucketed_partials.compile_cache:
        combine_kernel = BlockSparseAttnForwardCombine(
            dtype=dtype,
            head_dim=head_dim,
            tile_m=combine_tile_m,
            k_block_size=combine_k_block_size,
            log_max_splits=log_max_splits,
            num_threads=combine_num_threads,
            stages=combine_stages,
        )
        args = (
            _to_cute_tensor_dynamic_compact_shape(
                o_partial,
                mode=(0, 1, 2, 3),
                stride_order=(1, 0, 3, 2, 4),
            ),
            _to_cute_tensor_dynamic_compact_shape(
                lse_partial,
                mode=(0, 1, 2, 3),
                assumed_align=4,
                leading_dim=2,
                stride_order=(1, 0, 3, 2),
            ),
            _to_cute_tensor_dynamic_compact_shape(
                out_bshd,
                mode=(0, 1, 2),
                stride_order=(0, 2, 1, 3) if layout == "bhsd" else (0, 1, 2, 3),
            ),
            _to_cute_tensor_dynamic_compact_shape(
                lse_bsh,
                mode=(0, 1, 2),
                assumed_align=4,
                leading_dim=1,
                stride_order=(0, 2, 1),
            ),
            None,
            None,
            None,
            None,
            None,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        )
        _combine_blk64_kv_bucketed_partials.compile_cache[compile_key] = cute.compile(
            combine_kernel,
            *args,
            options="--enable-tvm-ffi",
        )

    _combine_blk64_kv_bucketed_partials.compile_cache[compile_key](
        o_partial,
        lse_partial,
        out_bshd,
        lse_bsh,
        None,
        None,
        None,
        None,
        None,
        current_stream,
    )

    return out, lse


_combine_blk64_kv_bucketed_partials.compile_cache = {}


def choose_blk64_use_clc(
    q: torch.Tensor,
    block_sparse_num: int,
    q2k_block_nums: Optional[torch.Tensor] = None,
    layout: str = "bhsd",
) -> bool:
    """Select the measured-fastest blk64 scheduler for the common wrapper path.

    The CuTe DSL blk64 API accepts an explicit scheduler request. This helper selects interface defaults: callers can pass ``use_clc=True`` or ``False`` to force a path, or
    leave it as ``None`` to use this shape-based policy.
    """
    if q2k_block_nums is not None and q2k_block_nums.numel() > 0:
        return True

    if layout == "bshd":
        batch, seqlen_q, h, _ = q.shape
    else:
        assert layout == "bhsd", f"layout must be 'bhsd' or 'bshd', got {layout!r}"
        batch, h, seqlen_q, _ = q.shape

    num_m_blocks = (seqlen_q + 63) // 64
    total_tiles = batch * h * num_m_blocks
    large_long_topk = total_tiles >= 8192 and block_sparse_num >= 256
    if large_long_topk:
        return True

    if h == 1:
        return False

    enough_tiles = num_m_blocks >= 128 and total_tiles >= 512
    light_tile = block_sparse_num <= (64 if h == 2 else 128)
    return enough_tiles and light_tile


def choose_blk64_cutedsl_use_clc(
    q: torch.Tensor,
    block_sparse_num: int,
    q2k_block_nums: Optional[torch.Tensor] = None,
    layout: str = "bhsd",
) -> bool:
    """Select the measured scheduler policy for the SM100 blk64 CuTe DSL wrapper."""
    return choose_blk64_use_clc(q, block_sparse_num, q2k_block_nums, layout)


def bsa_attn_fwd_blk64_cutedsl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sizes: Optional[torch.Tensor],
    q2k_block_nums: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    layout: str = "bhsd",
    block_sparse_num: int = 0,
    allow_empty_block_nums: bool = False,
    use_clc: Optional[bool] = None,
    kv_splits: int | str = 1,
    q_scale: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run the SM100/SM110 blk64 CuTe DSL kernel, including Sage FP8."""
    is_sage_fp8 = q_scale is not None
    if is_sage_fp8:
        _require_sage_fp8_cutedsl()
        assert k_scale is not None and v_scale is not None, "FP8 requires Q/K/V scales"
        assert q.dtype == torch.float8_e4m3fn, "FP8 inputs must use float8_e4m3fn"
        assert k.dtype == q.dtype and v.dtype == q.dtype
        assert q_scale.dtype == k_scale.dtype == v_scale.dtype == torch.float32
        assert q2k_block_nums is None, "SM100 FP8 requires a uniform top-k"
        assert block_sizes is None, "SM100 FP8 requires full 64-token KV blocks"
        assert layout == "bhsd", "Sage FP8 currently requires BHSD layout"
    else:
        assert k_scale is None and v_scale is None, "Q/K/V scales must be provided together"
        assert q.dtype == torch.bfloat16, "blk64 CuTe DSL requires BF16"
    assert q.is_cuda and k.is_cuda and v.is_cuda
    assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4
    auto_kv_splits = isinstance(kv_splits, str)
    if auto_kv_splits:
        assert kv_splits == "auto", "kv_splits string value must be 'auto'"
        kv_splits_i = 1
    else:
        kv_splits_i = int(kv_splits)
        assert kv_splits_i >= 1, "kv_splits must be >= 1"

    if layout == "bhsd":
        q_bhsd, k_bhsd, v_bhsd = [maybe_contiguous(t) for t in (q, k, v)]
    else:
        assert layout == "bshd", f"layout must be 'bhsd' or 'bshd', got {layout!r}"
        q_bhsd = q.transpose(1, 2) if _bshd_tma_compatible(q) else q.transpose(1, 2).contiguous()
        k_bhsd = k.transpose(1, 2) if _bshd_tma_compatible(k) else k.transpose(1, 2).contiguous()
        v_bhsd = v.transpose(1, 2) if _bshd_tma_compatible(v) else v.transpose(1, 2).contiguous()

    batch_size, num_head, seqlen_q, head_dim = q_bhsd.shape
    seqlen_k = k_bhsd.shape[2]
    num_head_kv = k_bhsd.shape[1]
    head_dim_v = v_bhsd.shape[-1]

    assert head_dim == 128 and head_dim_v == 128, "blk64 CuTeDSL requires D=DV=128"
    assert num_head == num_head_kv, "blk64 CuTeDSL currently supports MHA only"
    assert k_bhsd.shape == (batch_size, num_head_kv, seqlen_k, head_dim)
    assert v_bhsd.shape == (batch_size, num_head_kv, seqlen_k, head_dim_v)
    if is_sage_fp8:
        assert seqlen_q % 64 == 0 and seqlen_k % 64 == 0, "SM100 FP8 requires Sq and Sk to be multiples of 64"
        q_scale = maybe_contiguous(q_scale)
        k_scale = maybe_contiguous(k_scale)
        v_scale = maybe_contiguous(v_scale)
        assert q_scale.shape == (batch_size, num_head, seqlen_q)
        assert k_scale.shape == (batch_size, num_head, _ceil_div_int(seqlen_k, 16))
        assert v_scale.shape == (num_head, head_dim_v)
    assert q2k_block_index.dtype == torch.int32
    q2k_block_index = maybe_contiguous(q2k_block_index)
    has_block_sizes = block_sizes is not None and block_sizes.numel() > 0
    if has_block_sizes:
        block_sizes = maybe_contiguous(block_sizes)
        assert block_sizes.dtype == torch.int32
    else:
        block_sizes = None
    num_q_blocks = (seqlen_q + 63) // 64
    has_variable_block_nums = q2k_block_nums is not None and q2k_block_nums.numel() > 0
    if has_variable_block_nums:
        q2k_block_nums = maybe_contiguous(q2k_block_nums)
        assert q2k_block_nums.dtype == torch.int32
        assert q2k_block_nums.shape == (
            batch_size,
            num_head,
            num_q_blocks,
        ), (
            "q2k_block_nums must be shaped " f"(B, H, ceil(S_q/64)); got {tuple(q2k_block_nums.shape)}"
        )
        uniform_block_sparse_num = 0
    else:
        if block_sparse_num <= 0:
            block_sparse_num = int(q2k_block_index.shape[-1])
        assert q2k_block_index.shape[-1] >= block_sparse_num, (
            f"q2k_block_index last dim ({q2k_block_index.shape[-1]}) must be " f">= block_sparse_num ({block_sparse_num})"
        )
        uniform_block_sparse_num = int(block_sparse_num)
        q2k_block_nums = None

    _validate_sm100_blk64_int32_bounds(
        q_bhsd,
        k_bhsd,
        v_bhsd,
        q2k_block_index,
        uniform_block_sparse_num,
        block_sizes,
        q2k_block_nums,
    )
    if is_sage_fp8:
        assert q_bhsd.is_contiguous() and k_bhsd.is_contiguous() and v_bhsd.is_contiguous(), "Sage FP8 requires fully contiguous BHSD Q/K/V tensors"
        _sm100_blk64_require_int32_sage_q_strides(q_bhsd)
    use_int64_kv_strides = _sm100_blk64_requires_int64_kv_strides(k_bhsd, v_bhsd)
    use_exact_kv_layout = use_int64_kv_strides or _sm100_blk64_has_partial_kv_tail(k_bhsd, v_bhsd)

    if softmax_scale is None:
        softmax_scale = head_dim**-0.5

    dtype = torch2cute_dtype_map[q_bhsd.dtype]
    output_dtype = torch.bfloat16 if is_sage_fp8 else q_bhsd.dtype
    arch = _get_device_arch()
    sparse_block_size = 64
    qhead_per_kvhead = 1
    tile_m = 64
    tile_n = 256
    if auto_kv_splits:
        if is_sage_fp8:
            kv_splits_i = _sm100_blk64_auto_fp8_kv_splits(
                uniform_block_sparse_num,
                num_head,
                seqlen_q,
                batch_size=batch_size,
            )
        else:
            kv_splits_i = _sm100_blk64_auto_kv_splits(
                q_bhsd,
                q2k_block_index,
                uniform_block_sparse_num,
                k=k_bhsd,
                v=v_bhsd,
            )
    kv_splits_i = _resolve_blk64_split_workspace(
        q_bhsd,
        head_dim_v,
        kv_splits_i,
        allow_fallback=auto_kv_splits,
        output_dtype=output_dtype,
    )
    allow_empty_block_nums = (has_variable_block_nums and allow_empty_block_nums) or kv_splits_i > 1
    if use_clc is None:
        if kv_splits_i > 1:
            use_clc_scheduler = False
        else:
            use_clc_scheduler = choose_blk64_cutedsl_use_clc(
                q_bhsd,
                uniform_block_sparse_num,
                q2k_block_nums if has_variable_block_nums else None,
                layout="bhsd",
            )
    else:
        use_clc_scheduler = bool(use_clc)
    is_persistent = use_clc_scheduler
    pack_gqa = False
    input_layout = "bhsd_native"
    # Short/medium KV lists on the persistent (CLC) scheduler are dominated by the per-tile ramp, which short_tile_opt shortens.
    # Near-dense lists (capacity of the sparse index >= 90% of the KV blocks, known on the host without a sync) hide the ramp, and
    # the static one-tile-per-CTA scheduler has no ramp to overlap (the shared first softmax step is a net loss there): both keep
    # the original schedule.
    short_tile_opt = is_persistent and int(q2k_block_index.shape[-1]) * 10 < ((seqlen_k + sparse_block_size - 1) // sparse_block_size) * 9

    split_offsets = None
    if kv_splits_i > 1:
        # Fixed-count static kernels derive aligned split boundaries in-kernel.
        # Variable counts and CLC scheduling need explicit per-row offsets.
        if has_variable_block_nums or use_clc_scheduler:
            split_offsets = _build_sm100_blk64_kv_split_offsets(
                q2k_block_nums,
                uniform_block_sparse_num,
                batch_size,
                num_head,
                num_q_blocks,
                kv_splits_i,
                q_bhsd.device,
            )
        out_bhsd = torch.empty(
            (batch_size, kv_splits_i * num_head, seqlen_q, head_dim_v),
            dtype=torch.float32,
            device=q_bhsd.device,
        )
        lse = torch.empty(
            (batch_size, kv_splits_i * num_head, seqlen_q),
            dtype=torch.float32,
            device=q_bhsd.device,
        )
    else:
        out_shape = (batch_size, num_head, seqlen_q, head_dim_v) if layout == "bhsd" else (batch_size, seqlen_q, num_head, head_dim_v)
        out = torch.empty(
            out_shape,
            dtype=output_dtype,
            device=q_bhsd.device,
        )
        out_bhsd = out if layout == "bhsd" else out.transpose(1, 2)
        lse = torch.empty(
            (batch_size, num_head, seqlen_q),
            dtype=torch.float32,
            device=q_bhsd.device,
        )

    current_stream = cuda.CUstream(torch.cuda.current_stream(torch.cuda.current_device()).cuda_stream)

    # NaN takes the masking-safe nonpositive path as well. Sage FP8 folds the scale into its dequantization scales and
    # accepts positive scales only, so it never takes this path.
    nonpositive_scale = not is_sage_fp8 and not (float(softmax_scale) > 0.0)
    compile_key = _dynamic_tensors_compile_key(
        "sm100_blk64_fwd",
        (
            dtype,
            head_dim,
            head_dim_v,
            qhead_per_kvhead,
            pack_gqa,
            tile_m,
            tile_n,
            sparse_block_size,
            arch,
            has_variable_block_nums,
            allow_empty_block_nums,
            has_block_sizes,
            kv_splits_i,
            out_bhsd.dtype,
            is_persistent,
            use_clc_scheduler,
            input_layout,
            use_exact_kv_layout,
            use_int64_kv_strides,
            is_sage_fp8,
            nonpositive_scale,
            short_tile_opt,
        ),
        (
            q_bhsd,
            k_bhsd,
            v_bhsd,
            out_bhsd,
            lse,
            q2k_block_index,
            block_sizes,
            q2k_block_nums,
            split_offsets,
            q_scale,
            k_scale,
            v_scale,
        ),
    )

    if compile_key not in bsa_attn_fwd_blk64_cutedsl.compile_cache:
        q_tensor, k_tensor, v_tensor, o_tensor = [_to_cute_tensor(t) for t in (q_bhsd, k_bhsd, v_bhsd, out_bhsd)]
        lse_tensor = _to_cute_tensor(lse, assumed_align=4)
        block_index_tensor = _to_cute_tensor(q2k_block_index)
        block_sizes_tensor = _to_cute_tensor(block_sizes) if has_block_sizes else None
        block_nums_tensor = _to_cute_tensor(q2k_block_nums) if has_variable_block_nums else None
        split_offsets_tensor = _to_cute_tensor(split_offsets) if split_offsets is not None else None
        q_scale_tensor = _to_cute_tensor(q_scale, assumed_align=4) if is_sage_fp8 else None
        k_scale_tensor = _to_cute_tensor(k_scale, assumed_align=4) if is_sage_fp8 else None
        v_scale_tensor = _to_cute_tensor(v_scale, assumed_align=4) if is_sage_fp8 else None

        bsa_fwd = BlockSparseAttnForwardSm100Blk64(
            head_dim,
            head_dim_v,
            qhead_per_kvhead=qhead_per_kvhead,
            pack_gqa=pack_gqa,
            m_block_size=tile_m,
            n_block_size=tile_n,
            sparse_block_size=sparse_block_size,
            is_persistent=is_persistent,
            use_clc_scheduler=use_clc_scheduler,
            allow_empty_block_nums=allow_empty_block_nums,
            has_block_sizes=has_block_sizes,
            num_splits=kv_splits_i,
            use_exact_kv_layout=use_exact_kv_layout,
            use_int64_kv_strides=use_int64_kv_strides,
            nonpositive_scale=nonpositive_scale,
            short_tile_opt=short_tile_opt,
        )

        bsa_attn_fwd_blk64_cutedsl.compile_cache[compile_key] = cute.compile(
            bsa_fwd,
            q_tensor,
            k_tensor,
            v_tensor,
            o_tensor,
            lse_tensor,
            q_scale_tensor,
            k_scale_tensor,
            v_scale_tensor,
            softmax_scale,
            block_index_tensor,
            block_sizes_tensor,
            uniform_block_sparse_num,
            block_nums_tensor,
            split_offsets_tensor,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    with torch.cuda.nvtx.range("bsa_attn_fwd_blk64_cutedsl_kernel"):
        bsa_attn_fwd_blk64_cutedsl.compile_cache[compile_key](
            q_bhsd.detach(),
            k_bhsd.detach(),
            v_bhsd.detach(),
            out_bhsd.detach(),
            lse,
            q_scale.detach() if is_sage_fp8 else None,
            k_scale.detach() if is_sage_fp8 else None,
            v_scale.detach() if is_sage_fp8 else None,
            softmax_scale,
            q2k_block_index.detach(),
            block_sizes.detach() if has_block_sizes else None,
            uniform_block_sparse_num,
            q2k_block_nums.detach() if has_variable_block_nums else None,
            split_offsets.detach() if split_offsets is not None else None,
            current_stream,
        )

    if kv_splits_i > 1:
        out, lse = _combine_blk64_kv_bucketed_partials(
            q_bhsd,
            out_bhsd,
            lse,
            kv_splits_i,
            output_dtype=output_dtype,
            layout=layout,
        )
        # Keep split_offsets alive through the combine launch on the same stream.
        _ = split_offsets

    return out, lse


bsa_attn_fwd_blk64_cutedsl.compile_cache = {}

bsa_attn_fwd_blk64 = bsa_attn_fwd_blk64_cutedsl


def _require_sm100_fp8_blk128_cutedsl() -> None:
    if _cutlass_dsl_version() < (4, 6, 2):
        raise RuntimeError(f"SM100 FP8 blk128 requires nvidia-cutlass-dsl>=4.6.2; found {cutlass.__version__}")


def _bsa_attn_fwd_sm100_fp8_blk128(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    block_index: torch.Tensor,
    topk: int,
    softmax_scale: Optional[float],
    block_sizes: Optional[torch.Tensor],
    block_nums: Optional[torch.Tensor],
    kv_splits: int = 1,
) -> torch.Tensor:
    _require_sm100_fp8_blk128_cutedsl()
    assert type(kv_splits) is int and 1 <= kv_splits <= 256, "kv_splits must be an integer in [1, 256]"
    assert q.ndim == k.ndim == v.ndim == 4
    batch, heads, sq, dim = q.shape
    assert batch > 0 and heads > 0 and sq > 0 and dim == 128
    assert k.shape[:2] == (batch, heads) and k.shape[-1] == 128
    assert v.shape == k.shape and k.shape[2] > 0
    assert q.dtype == k.dtype == v.dtype == torch.float8_e4m3fn
    assert q.is_cuda and k.device == v.device == q.device
    with torch.cuda.device(q.device):
        # Match the public blk64 contract for valid views while retaining compact
        # native descriptors. Already contiguous quantizer outputs are unchanged.
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        arch = _get_device_arch_for_device(q.device.index)
        assert arch in (100, 103), "FP8 blk128 requires SM100/SM103"
        sk = k.shape[2]
        q_blocks, kv_blocks = _ceil_div_int(sq, 128), _ceil_div_int(sk, 128)
        assert block_index.ndim == 4 and block_index.shape[:3] == (batch, heads, q_blocks)
        assert block_index.dtype == torch.int32 and block_index.device == q.device
        assert block_index.shape[-1] >= 1
        block_index = block_index.contiguous()
        has_block_nums = block_nums is not None and block_nums.numel() > 0
        if has_block_nums:
            assert block_nums.dtype == torch.int32 and block_nums.device == q.device
            assert block_nums.shape == (batch, heads, q_blocks)
            block_nums = block_nums.contiguous()
        else:
            block_nums = None
            assert 1 <= int(topk) <= block_index.shape[-1]

        block_sizes_mode = 0
        if block_sizes is not None and block_sizes.numel() > 0:
            assert block_sizes.dtype == torch.int32 and block_sizes.device == q.device
            shapes = {1: (kv_blocks,), 2: (batch, kv_blocks), 3: (batch, heads, kv_blocks)}
            assert block_sizes.ndim in shapes and block_sizes.shape == shapes[block_sizes.ndim]
            block_sizes_mode = block_sizes.ndim
            block_sizes = block_sizes.contiguous()
        else:
            block_sizes = None
        # Quantization already returns these shapes. Avoid allocating three view
        # objects on each eager call, while retaining flattened/noncontiguous input.
        q_scale = (q_scale if q_scale.shape == (batch, heads, sq) else q_scale.reshape(batch, heads, -1)).contiguous()
        k_scale = (k_scale if k_scale.shape == (batch, heads, _ceil_div_int(sk, 16)) else k_scale.reshape(batch, heads, -1)).contiguous()
        v_scale = (v_scale if v_scale.shape == (heads, 128) else v_scale.reshape(heads, 128)).contiguous()
        assert q_scale.shape == (batch, heads, sq)
        assert k_scale.shape == (batch, heads, _ceil_div_int(sk, 16))
        for scale in (q_scale, k_scale, v_scale):
            assert scale.dtype == torch.float32 and scale.device == q.device
        softmax_scale = dim**-0.5 if softmax_scale is None else softmax_scale
        out = torch.empty(
            (batch, heads * kv_splits, sq, dim),
            device=q.device,
            dtype=torch.float32 if kv_splits > 1 else torch.bfloat16,
        )
        lse = torch.empty((batch, heads * kv_splits, sq), device=q.device, dtype=torch.float32) if kv_splits > 1 else None
        # Every extent/stride except D is dynamic; ranks and layouts are validated
        # above. Keep this cache separate from blk64 and from half-precision blk128.
        cache_key = (arch, q.device.index, has_block_nums, block_sizes_mode, kv_splits)
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        if cache_key not in _bsa_attn_fwd_sm100_fp8_blk128.compile_cache:
            from .csrc.fwd.sm100_blk128.bsa_fwd_sm100_fp8_fused_pv import BlockSparseAttnForwardFp8FusedPvSm100Blk128

            kernel = BlockSparseAttnForwardFp8FusedPvSm100Blk128(
                128,
                allow_empty_block_nums=has_block_nums,
                has_block_sizes=block_sizes_mode != 0,
                block_sizes_mode=block_sizes_mode,
                num_splits=kv_splits,
            )
            q_c, k_c, v_c, o_c = [_to_cute_tensor_with_dynamic_modes(t, dynamic_modes=(0, 1, 2)) for t in (q, k, v, out)]

            def metadata(t):
                return _to_cute_tensor_with_dynamic_modes(t, dynamic_modes=tuple(range(t.ndim)), assumed_align=4) if t is not None else None

            _bsa_attn_fwd_sm100_fp8_blk128.compile_cache[cache_key] = cute.compile(
                kernel,
                q_c,
                k_c,
                v_c,
                o_c,
                metadata(lse),
                metadata(q_scale),
                metadata(k_scale),
                metadata(v_scale),
                softmax_scale,
                metadata(block_index),
                metadata(block_sizes),
                int(topk),
                metadata(block_nums),
                stream,
                # The DSL default (--opt-level 3) makes this kernel ~2.4x slower on SM103 (B1 H40 S128k topk256: 98.8 ms vs 41.9 ms).
                options="--enable-tvm-ffi --opt-level 2",
            )
        with torch.cuda.nvtx.range("bsa_attn_fwd_sm100_fp8_blk128_kernel"):
            _bsa_attn_fwd_sm100_fp8_blk128.compile_cache[cache_key](
                q,
                k,
                v,
                out,
                lse,
                q_scale,
                k_scale,
                v_scale,
                softmax_scale,
                block_index,
                block_sizes,
                int(topk),
                block_nums,
                stream,
            )
        if kv_splits > 1:
            out, _ = _combine_blk64_kv_bucketed_partials(q, out, lse, kv_splits, output_dtype=torch.bfloat16)
        return out


_bsa_attn_fwd_sm100_fp8_blk128.compile_cache = {}


def _require_sm100_nvfp4_blk128_cutedsl() -> None:
    if _cutlass_dsl_version() < (4, 8, 0):
        raise RuntimeError(f"SM100 NVFP4 blk128 requires nvidia-cutlass-dsl>=4.8.0; found {cutlass.__version__}")


def _bsa_attn_fwd_sm100_nvfp4_blk128(
    q_fp4: torch.Tensor,
    k_fp4: torch.Tensor,
    v_fp8: torch.Tensor,
    q_sf: torch.Tensor,
    k_sf: torch.Tensor,
    v_scale: torch.Tensor,
    block_index: torch.Tensor,
    topk: int,
    softmax_scale: Optional[float],
    block_sizes: Optional[torch.Tensor],
    block_nums: Optional[torch.Tensor],
    kv_splits: int = 1,
) -> torch.Tensor:
    _require_sm100_nvfp4_blk128_cutedsl()
    assert type(kv_splits) is int and 1 <= kv_splits <= 256, "kv_splits must be an integer in [1, 256]"
    assert q_fp4.ndim == k_fp4.ndim == v_fp8.ndim == 4
    batch, heads, sq, q_packed_dim = q_fp4.shape
    assert batch > 0 and heads > 0 and sq > 0 and q_packed_dim == 64
    assert k_fp4.shape[:2] == (batch, heads) and k_fp4.shape[-1] == 64 and k_fp4.shape[2] > 0
    sk = k_fp4.shape[2]
    assert v_fp8.shape == (batch, heads, sk, 128)
    assert q_fp4.dtype == k_fp4.dtype == torch.uint8
    assert v_fp8.dtype == torch.float8_e4m3fn
    assert q_fp4.is_cuda and k_fp4.device == v_fp8.device == q_fp4.device
    with torch.cuda.device(q_fp4.device):
        q_fp4, k_fp4, v_fp8 = [t.clone() if t.data_ptr() % 16 != 0 else t for t in (q_fp4.contiguous(), k_fp4.contiguous(), v_fp8.contiguous())]
        arch = _get_device_arch_for_device(q_fp4.device.index)
        assert arch in (100, 103), "NVFP4 blk128 requires SM100/SM103"
        q_blocks, kv_blocks = _ceil_div_int(sq, 128), _ceil_div_int(sk, 128)
        assert q_sf.dtype == k_sf.dtype == torch.float8_e4m3fn
        assert q_sf.device == k_sf.device == q_fp4.device
        q_sf = (q_sf if q_sf.shape == (batch, heads, q_blocks, 1024) else q_sf.reshape(batch, heads, q_blocks, 1024)).contiguous()
        k_sf = (k_sf if k_sf.shape == (batch, heads, kv_blocks, 1024) else k_sf.reshape(batch, heads, kv_blocks, 1024)).contiguous()
        if q_sf.data_ptr() % 16 != 0:
            q_sf = q_sf.clone()
        if k_sf.data_ptr() % 16 != 0:
            k_sf = k_sf.clone()
        assert v_scale.dtype == torch.float32 and v_scale.device == q_fp4.device
        v_scale = (v_scale if v_scale.shape == (heads, 128) else v_scale.reshape(heads, 128)).contiguous()
        assert block_index.ndim == 4 and block_index.shape[:3] == (batch, heads, q_blocks)
        assert block_index.dtype == torch.int32 and block_index.device == q_fp4.device
        assert block_index.shape[-1] >= 1
        block_index = block_index.contiguous()
        has_block_nums = block_nums is not None and block_nums.numel() > 0
        if has_block_nums:
            assert block_nums.dtype == torch.int32 and block_nums.device == q_fp4.device
            assert block_nums.shape == (batch, heads, q_blocks)
            block_nums = block_nums.contiguous()
        else:
            block_nums = None
            assert 1 <= int(topk) <= block_index.shape[-1]

        block_sizes_mode = 0
        if block_sizes is not None and block_sizes.numel() > 0:
            assert block_sizes.dtype == torch.int32 and block_sizes.device == q_fp4.device
            shapes = {1: (kv_blocks,), 2: (batch, kv_blocks), 3: (batch, heads, kv_blocks)}
            assert block_sizes.ndim in shapes and block_sizes.shape == shapes[block_sizes.ndim]
            block_sizes_mode = block_sizes.ndim
            block_sizes = block_sizes.contiguous()
        else:
            block_sizes = None

        softmax_scale = 128**-0.5 if softmax_scale is None else float(softmax_scale)
        out = torch.empty(
            (batch, heads * kv_splits, sq, 128),
            device=q_fp4.device,
            dtype=torch.float32 if kv_splits > 1 else torch.bfloat16,
        )
        lse = torch.empty((batch, heads * kv_splits, sq), device=q_fp4.device, dtype=torch.float32) if kv_splits > 1 else None
        cache_key = (arch, q_fp4.device.index, has_block_nums, block_sizes_mode, kv_splits)
        stream = cuda.CUstream(torch.cuda.current_stream(q_fp4.device).cuda_stream)
        if cache_key not in _bsa_attn_fwd_sm100_nvfp4_blk128.compile_cache:
            from .csrc.fwd.sm100_blk128.bsa_fwd_sm100_nvfp4 import BlockSparseAttnForwardNvfp4Sm100Blk128

            kernel = BlockSparseAttnForwardNvfp4Sm100Blk128(
                128,
                allow_empty_block_nums=has_block_nums,
                has_block_sizes=block_sizes_mode != 0,
                block_sizes_mode=block_sizes_mode,
                num_splits=kv_splits,
            )
            q_c, k_c, v_c, o_c = [_to_cute_tensor_with_dynamic_modes(t, dynamic_modes=(0, 1, 2)) for t in (q_fp4, k_fp4, v_fp8, out)]
            q_sf_c, k_sf_c = [_to_cute_tensor_with_dynamic_modes(t, dynamic_modes=(0, 1, 2)) for t in (q_sf, k_sf)]

            def metadata(t):
                return _to_cute_tensor_with_dynamic_modes(t, dynamic_modes=tuple(range(t.ndim)), assumed_align=4) if t is not None else None

            _bsa_attn_fwd_sm100_nvfp4_blk128.compile_cache[cache_key] = cute.compile(
                kernel,
                q_c,
                k_c,
                v_c,
                o_c,
                metadata(lse),
                metadata(v_scale),
                q_sf_c,
                k_sf_c,
                softmax_scale,
                metadata(block_index),
                metadata(block_sizes),
                int(topk),
                metadata(block_nums),
                stream,
                options="--enable-tvm-ffi --opt-level 2",
            )
        with torch.cuda.nvtx.range("bsa_attn_fwd_sm100_nvfp4_blk128_kernel"):
            _bsa_attn_fwd_sm100_nvfp4_blk128.compile_cache[cache_key](
                q_fp4,
                k_fp4,
                v_fp8,
                out,
                lse,
                v_scale,
                q_sf,
                k_sf,
                softmax_scale,
                block_index,
                block_sizes,
                int(topk),
                block_nums,
                stream,
            )
        if kv_splits > 1:
            out, _ = _combine_blk64_kv_bucketed_partials(q_fp4, out, lse, kv_splits, output_dtype=torch.bfloat16)
        return out


_bsa_attn_fwd_sm100_nvfp4_blk128.compile_cache = {}


def bsa_nvfp4_blk128_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    softmax_scale: Optional[float] = None,
    *,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    kv_splits: int = 1,
) -> torch.Tensor:
    """Quantize BF16 BHSD inputs to NVFP4 Q/K + Sage FP8 V and launch SM100/SM103 blk128 BSA."""
    _require_sm100_nvfp4_blk128_cutedsl()
    arch = _get_device_arch_for_device(q.device.index)
    if arch not in (100, 103):
        raise NotImplementedError(f"NVFP4 blk128 BSA requires SM100 or SM103; found SM{arch}")
    from cudnn.block_sparse_attention._nvfp4_quant import _quantize_nvfp4_qk_sage_v_bhsd

    quantized = _quantize_nvfp4_qk_sage_v_bhsd(q, k, v)
    return _bsa_attn_fwd_sm100_nvfp4_blk128(
        *quantized,
        q2k_block_index,
        block_sparse_num,
        softmax_scale,
        block_sizes,
        q2k_block_nums,
        kv_splits,
    )


def bsa_fp8_blk128_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    softmax_scale: Optional[float] = None,
    *,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    kv_splits: int = 1,
    k_quant_block_size: int = 16,
) -> torch.Tensor:
    """Quantize BF16 inputs and launch native SM90, SM100/SM103, or SM120 FP8 blk128."""
    arch = _get_device_arch_for_device(q.device.index)
    arch_family = arch // 10
    if type(k_quant_block_size) is not int or k_quant_block_size not in (1, 16):
        raise ValueError("k_quant_block_size must be 1 or 16")
    if k_quant_block_size == 1 and arch_family != 12:
        raise NotImplementedError("per-token K scaling requires SM120 blk128")
    if arch in (100, 103):
        _require_sm100_fp8_blk128_cutedsl()
        from cudnn.block_sparse_attention._fp8_quant import _quantize_sage_bhsd

        quantized = _quantize_sage_bhsd(q, k, v)
        return _bsa_attn_fwd_sm100_fp8_blk128(
            *quantized,
            q2k_block_index,
            block_sparse_num,
            softmax_scale,
            block_sizes,
            q2k_block_nums,
            kv_splits,
        )
    if kv_splits != 1:
        raise NotImplementedError("Explicit FP8 kv_splits requires SM100/SM103 blk128")
    if arch_family == 9:
        _require_sm90_fp8_blk128_cutedsl()
        if block_sizes is not None or q2k_block_nums is not None:
            raise NotImplementedError("SM90 Sage FP8 supports only fixed counts and full blocks")
        from cudnn.block_sparse_attention._fp8_quant import _quantize_sage_bhsd

        quantized = _quantize_sage_bhsd(q, k, v, v_layout="bhds")
        out, _ = _bsa_attn_fwd_sm90_fp8_blk128(*quantized, q2k_block_index, block_sparse_num, softmax_scale)
        return out
    _require_sage_fp8_cutedsl()
    if arch_family != 12:
        raise NotImplementedError("Sage FP8 native blk128 requires SM90, SM100/SM103, or SM120")
    from cudnn.block_sparse_attention._fp8_quant import _quantize_sage_bhsd

    quantized = _quantize_sage_bhsd(q, k, v, v_block_size=128, k_quant_block_size=k_quant_block_size)
    out, _ = _bsa_attn_fwd_sm120_fp8(
        *quantized,
        q2k_block_index,
        block_sparse_num,
        128**-0.5 if softmax_scale is None else softmax_scale,
        block_sizes=block_sizes,
        q2k_block_nums=q2k_block_nums,
        sparse_block_size=128,
        v_block_size=128,
        k_quant_block_size=k_quant_block_size,
    )
    return out


def bsa_fp8_blk64_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    softmax_scale: Optional[float] = None,
    *,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Quantize BF16 BHSD inputs privately and launch Sage FP8 blk64 BSA."""
    _require_sage_fp8_cutedsl()
    from cudnn.block_sparse_attention._fp8_quant import _quantize_sage_bhsd

    arch_family = _get_device_arch_for_device(q.device.index) // 10
    if arch_family == 9:
        if block_sizes is not None or q2k_block_nums is not None:
            raise NotImplementedError("SM90 FP8 supports only fixed counts and full blocks")
        quantized = _quantize_sage_bhsd(q, k, v, v_layout="bhds")
        return _bsa_fp8_blk64_fwd_quantized(*quantized, q2k_block_index, block_sparse_num, softmax_scale, v_layout="bhds")
    quantized = _quantize_sage_bhsd(q, k, v)
    return _bsa_fp8_blk64_fwd_quantized(
        *quantized,
        q2k_block_index,
        block_sparse_num,
        softmax_scale,
        block_sizes=block_sizes,
        q2k_block_nums=q2k_block_nums,
    )


def _bsa_fp8_blk64_fwd_quantized(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    softmax_scale: Optional[float] = None,
    *,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    v_layout: str = "bhsd",
) -> torch.Tensor:
    """Launch Sage FP8 blk64 BSA from private quantized inputs."""
    _require_sage_fp8_cutedsl()
    arch_family = _get_device_arch_for_device(q_fp8.device.index) // 10
    if arch_family == 9:
        if v_layout != "bhds":
            raise ValueError("SM90 FP8 requires v_layout='bhds'")
        if block_sizes is not None or q2k_block_nums is not None:
            raise NotImplementedError("SM90 FP8 supports only fixed counts and full blocks")
        out, _ = _bsa_attn_fwd_sm90_fp8_blk64(q_fp8, k_fp8, v_fp8, q_scale, k_scale, v_scale, q2k_block_index, block_sparse_num, softmax_scale)
        return out
    if v_layout != "bhsd":
        raise ValueError("SM100/SM110/SM120 FP8 requires v_layout='bhsd'")
    assert q_fp8.dim() == k_fp8.dim() == v_fp8.dim() == 4
    batch, heads, seqlen_q, head_dim = q_fp8.shape
    seqlen_k = k_fp8.shape[2]
    assert head_dim == 128 and k_fp8.shape == (batch, heads, seqlen_k, 128)
    assert v_fp8.shape == k_fp8.shape
    assert q_fp8.dtype == torch.float8_e4m3fn
    assert k_fp8.dtype == q_fp8.dtype and v_fp8.dtype == q_fp8.dtype
    assert q_fp8.is_cuda and k_fp8.is_cuda and v_fp8.is_cuda
    assert k_fp8.device == q_fp8.device and v_fp8.device == q_fp8.device

    q_scale = q_scale.reshape(batch, heads, -1)
    k_scale = k_scale.reshape(batch, heads, -1)
    v_scale = v_scale.reshape(heads, 128)
    assert q_scale.dtype == k_scale.dtype == v_scale.dtype == torch.float32
    assert q_scale.shape[-1] == seqlen_q
    assert k_scale.shape[-1] == _ceil_div_int(seqlen_k, 16)
    assert q_scale.device == k_scale.device == v_scale.device == q_fp8.device
    if softmax_scale is None:
        softmax_scale = 128**-0.5

    arch_family = _get_device_arch() // 10
    assert arch_family in (10, 11, 12), "FP8 blk64 BSA only supports SM100/SM110/SM120"
    if arch_family == 12:
        out, _ = _bsa_attn_fwd_sm120_fp8_blk64(
            q_fp8,
            k_fp8,
            v_fp8,
            q_scale.contiguous(),
            k_scale.contiguous(),
            v_scale.contiguous(),
            q2k_block_index,
            block_sparse_num,
            softmax_scale,
            block_sizes=block_sizes,
            q2k_block_nums=q2k_block_nums,
        )
        return out

    assert q2k_block_nums is None, "SM100/SM110 FP8 does not support q2k_block_nums"
    assert block_sizes is None, "SM100/SM110 FP8 does not support block_sizes"
    out, _ = bsa_attn_fwd_blk64_cutedsl(
        q_fp8,
        k_fp8,
        v_fp8,
        q2k_block_index,
        None,
        softmax_scale=softmax_scale,
        layout="bhsd",
        block_sparse_num=block_sparse_num,
        use_clc=False,
        kv_splits="auto",
        q_scale=q_scale.contiguous(),
        k_scale=k_scale.contiguous(),
        v_scale=v_scale.contiguous(),
    )
    return out


def bsa_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    allow_empty_block_nums: bool = True,
    softmax_scale: Optional[float] = None,
    pack_gqa: Optional[bool] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    layout: str = "bhsd",
    kv_splits: int | str = 1,
    sparse_block_size: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward pass for BSA block-sparse attention (SM90/SM100, non-causal, non-varlen).

    Args:
        q: Query tensor. Shape is (batch, num_heads, seqlen_q, head_dim)
            when layout="bhsd" (default), or (batch, seqlen_q, num_heads,
            head_dim) when layout="bshd".
        k: Key tensor. Shape follows q layout, using num_heads_kv and seqlen_k.
        v: Value tensor. Shape follows q layout, using num_heads_kv, seqlen_k,
            and head_dim_v.
        q2k_block_index: Block sparse index tensor (batch, num_heads, num_q_blocks, max_kv_blocks), int32.
            For each (batch, head, q_block), the first block_sparse_num entries are the KV block indices to attend to.
        block_sparse_num: Number of KV blocks each Q block attends to. SM90 and
            SM120 accept any positive value; SM100/SM110 blk128 requires an
            even value >= 2. Ignored when q2k_block_nums is provided.
        block_sizes: Actual token count per KV block (num_kv_blocks,), int32. Used for masking padding positions.
            When None, block_size masking is skipped (assumes all blocks are full).
        q2k_block_nums: Per-(batch, head, q_block) number of KV blocks to attend to,
            (batch, num_heads, num_q_blocks) int32, each value >= 0.
            When None, uses fixed block_sparse_num for all Q blocks.
        sparse_block_size: Sparse Q/KV block size. SM90 supports 64 or 128, SM120
            supports 64 or 128, and this SM100/SM110 path supports 128.
        allow_empty_block_nums: When True (default), q2k_block_nums may contain 0 (empty tiles
            produce O=0, LSE=-inf). When False, all values must be >= 1, enabling compile-time
            elimination of empty-tile branches for better performance (~2-3%).
        softmax_scale: Softmax scale (default: 1/sqrt(head_dim))
        pack_gqa: Whether to pack GQA heads
        return_lse: Whether to return log-sum-exp
        out: Pre-allocated output tensor
        lse: Pre-allocated LSE tensor
        layout: "bhsd" (default) or "bshd". Output follows the same layout as input.
    """
    assert layout in ("bhsd", "bshd"), f"layout must be 'bhsd' or 'bshd', got {layout!r}"
    q, k, v = [maybe_contiguous(t) for t in (q, k, v)]
    if layout == "bhsd":
        batch_size, num_head, seqlen_q, head_dim = q.shape
        batch_k, num_head_kv, seqlen_k, head_dim_k = k.shape
        batch_v, num_head_kv_v, seqlen_k_v, head_dim_v = v.shape
    else:
        batch_size, seqlen_q, num_head, head_dim = q.shape
        batch_k, seqlen_k, num_head_kv, head_dim_k = k.shape
        batch_v, seqlen_k_v, num_head_kv_v, head_dim_v = v.shape

    assert batch_k == batch_size and batch_v == batch_size
    assert seqlen_k_v == seqlen_k and num_head_kv_v == num_head_kv
    assert head_dim_k == head_dim
    assert q.dtype in [torch.float16, torch.bfloat16], "inputs must be float16 or bfloat16"
    assert q.dtype == k.dtype == v.dtype, "inputs must have the same dtype"

    assert all(t.is_cuda for t in (q, k, v)), "inputs must be on CUDA device"

    arch = _get_device_arch()
    assert arch // 10 in [9, 10, 11, 12], "BSA only supports SM90/SM100/SM110/SM120"
    assert num_head % num_head_kv == 0
    if sparse_block_size is None:
        sparse_block_size = 64 if arch // 10 in (9, 12) else 128
    if arch // 10 == 9 and sparse_block_size == 128:
        if out is not None or lse is not None:
            raise NotImplementedError("SM90 blk128 forward allocates its outputs")
        if isinstance(kv_splits, str):
            assert kv_splits == "auto", "SM90 kv_splits string value must be 'auto'"
            # The automatic split policy was measured on the SM90 blk64 kernel only; blk128 declines to one split.
            kv_splits = 1
        result = _bsa_attn_fwd_sm90_blk128(q, k, v, q2k_block_index, block_sparse_num, block_sizes, q2k_block_nums, softmax_scale, layout, int(kv_splits))
        return result if return_lse else result[0]
    if arch // 10 == 9:
        assert sparse_block_size == 64, "SM90 fwd only supports sparse_block_size=64 or 128"
    elif arch // 10 == 12:
        assert sparse_block_size in (64, 128), "SM120 fwd only supports sparse_block_size=64 or 128"
    else:
        assert sparse_block_size == 128, "this SM100/SM110 fwd path requires sparse_block_size=128"

    # Block-sparse parameter validation
    assert q2k_block_index.dtype == torch.int32, "q2k_block_index must be int32"
    q2k_block_index = maybe_contiguous(q2k_block_index)
    has_block_sizes = block_sizes is not None
    if has_block_sizes:
        assert block_sizes.dtype == torch.int32, "block_sizes must be int32"
        block_sizes = maybe_contiguous(block_sizes)
    if q2k_block_nums is not None:
        q2k_block_nums = maybe_contiguous(q2k_block_nums)
        assert q2k_block_nums.dtype == torch.int32, "q2k_block_nums must be int32"
        assert q2k_block_nums.ndim == 3, f"q2k_block_nums must be 3D (batch, num_heads, num_q_blocks), got {q2k_block_nums.ndim}D"
    else:
        if arch // 10 in (9, 12):
            assert block_sparse_num >= 1, f"block_sparse_num={block_sparse_num} must be >= 1 on SM90/SM120"
        else:
            assert block_sparse_num >= 2 and block_sparse_num % 2 == 0, f"block_sparse_num={block_sparse_num} must be even and >= 2"
        assert (
            q2k_block_index.shape[-1] >= block_sparse_num
        ), f"q2k_block_index last dim ({q2k_block_index.shape[-1]}) must be >= block_sparse_num ({block_sparse_num})"

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)

    if arch // 10 == 9:
        assert q.dtype in (torch.float16, torch.bfloat16), "SM90 blk64 fwd supports fp16/bf16"
        assert head_dim in (64, 96, 128), "SM90 blk64 fwd supports QK dim 64, 96, or 128"
        assert head_dim_v in (64, 96, 128), "SM90 blk64 fwd supports value dim 64, 96, or 128"
        assert num_head % num_head_kv == 0, "num_q_heads must be divisible by num_kv_heads"
        assert seqlen_q % SM90_FWD_BLOCK_SIZE == 0, "SM90 blk64 fwd requires seqlen_q to be a multiple of 64"
        num_q_blocks_sm90 = seqlen_q // SM90_FWD_BLOCK_SIZE
        assert q2k_block_index.shape[:3] == (batch_size, num_head, num_q_blocks_sm90), (
            f"SM90 blk64 fwd expects q2k_block_index shape prefix " f"{(batch_size, num_head, num_q_blocks_sm90)}, got {tuple(q2k_block_index.shape[:3])}"
        )
        if layout == "bhsd":
            q_bhsd, k_bhsd, v_bhsd = q, k, v
        else:
            q_bhsd, k_bhsd, v_bhsd = (
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
            )
        if isinstance(kv_splits, str):
            assert kv_splits == "auto", "SM90 kv_splits string value must be 'auto'"
            kv_splits = 1
            # Split-KV writes FP32 partials, so it cannot honor a caller-provided output.
            if out is None and q2k_block_nums is None:
                kv_splits = _sm90_blk64_auto_kv_splits(q_bhsd, k_bhsd, v_bhsd, block_sparse_num)
                kv_splits = _resolve_blk64_split_workspace(q_bhsd, head_dim_v, kv_splits, allow_fallback=True)
        sm90_is_split_kv = int(kv_splits) > 1
        if out is None and not sm90_is_split_kv:
            out_shape = (batch_size, num_head, seqlen_q, head_dim_v) if layout == "bhsd" else (batch_size, seqlen_q, num_head, head_dim_v)
            out = torch.empty(out_shape, dtype=q.dtype, device=q.device)
        elif out is not None:
            assert not sm90_is_split_kv, "SM90 split-KV does not accept a preallocated output"
            expected_out_shape = (batch_size, num_head, seqlen_q, head_dim_v) if layout == "bhsd" else (batch_size, seqlen_q, num_head, head_dim_v)
            assert out.shape == expected_out_shape
            assert out.dtype == q.dtype and out.is_cuda
            assert out.stride(-1) == 1, "SM90 blk64 fwd requires output head_dim to be contiguous"
        out_bhsd = None if sm90_is_split_kv else (out if layout == "bhsd" else out.transpose(1, 2))
        _out_bhsd, lse_sm90 = _bsa_attn_fwd_sm90_blk64(
            q_bhsd,
            k_bhsd,
            v_bhsd,
            q2k_block_index,
            block_sparse_num,
            block_sizes=block_sizes,
            q2k_block_nums=q2k_block_nums,
            softmax_scale=softmax_scale,
            out=out_bhsd,
            kv_splits=kv_splits,
            allow_empty_block_nums=allow_empty_block_nums,
        )
        if sm90_is_split_kv:
            out = _out_bhsd if layout == "bhsd" else _out_bhsd.transpose(1, 2).contiguous()
        if lse is not None:
            lse.copy_(lse_sm90)
        else:
            lse = lse_sm90
        return out, lse

    if arch // 10 == 12:
        assert q.dtype in (torch.float16, torch.bfloat16), "SM120 fwd supports fp16/bf16"
        assert head_dim == 128, "SM120 fwd currently requires QK dim 128"
        assert head_dim_v == 128, "SM120 fwd currently requires value dim 128"
        assert num_head % num_head_kv == 0, "num_q_heads must be divisible by num_kv_heads"
        num_q_blocks_sm120 = _ceil_div_int(seqlen_q, sparse_block_size)
        assert q2k_block_index.shape[:3] == (batch_size, num_head, num_q_blocks_sm120), (
            f"SM120 blk{sparse_block_size} fwd expects q2k_block_index shape prefix "
            f"{(batch_size, num_head, num_q_blocks_sm120)}, got {tuple(q2k_block_index.shape[:3])}"
        )
        if out is None:
            out_shape = (batch_size, num_head, seqlen_q, head_dim_v) if layout == "bhsd" else (batch_size, seqlen_q, num_head, head_dim_v)
            out = torch.empty(out_shape, dtype=q.dtype, device=q.device)
        else:
            expected_out_shape = (batch_size, num_head, seqlen_q, head_dim_v) if layout == "bhsd" else (batch_size, seqlen_q, num_head, head_dim_v)
            assert out.shape == expected_out_shape
            assert out.dtype == q.dtype and out.is_cuda
            assert out.stride(-1) == 1, "SM120 fwd requires output head_dim to be contiguous"
        if layout == "bhsd":
            q_bhsd, k_bhsd, v_bhsd = q, k, v
        else:
            q_bhsd, k_bhsd, v_bhsd = (
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
            )
        out_bhsd = out if layout == "bhsd" else out.transpose(1, 2)
        block_sizes_sm120 = None if block_sizes is None or block_sizes.numel() == 0 else block_sizes
        block_nums_sm120 = None if q2k_block_nums is None or q2k_block_nums.numel() == 0 else q2k_block_nums
        fixed_block_sparse_num = block_sparse_num if block_nums_sm120 is None else 0
        _out_bhsd, lse_sm120 = _bsa_attn_fwd_sm120(
            q_bhsd,
            k_bhsd,
            v_bhsd,
            q2k_block_index,
            fixed_block_sparse_num,
            sparse_block_size,
            block_sizes=block_sizes_sm120,
            q2k_block_nums=block_nums_sm120,
            softmax_scale=softmax_scale,
            out=out_bhsd,
            kv_splits=kv_splits,
        )
        if lse is not None:
            lse.copy_(lse_sm120)
        else:
            lse = lse_sm120
        return out, lse

    if arch // 10 in (10, 11) and (head_dim, head_dim_v) not in {
        (64, 64),
        (96, 96),
        (128, 128),
    }:
        raise NotImplementedError(
            "SM100/SM110 blk128 forward supports (QK, V) dimensions " f"(64, 64), (96, 96), or (128, 128); got ({head_dim}, {head_dim_v})"
        )

    qhead_per_kvhead = num_head // num_head_kv

    out_torch_dtype = q.dtype
    device = q.device
    lse_shape = (batch_size, num_head, seqlen_q)
    requires_grad = q.requires_grad or k.requires_grad or v.requires_grad

    if out is None:
        out_shape = (batch_size, num_head, seqlen_q, head_dim_v) if layout == "bhsd" else (batch_size, seqlen_q, num_head, head_dim_v)
        out = torch.empty(out_shape, dtype=out_torch_dtype, device=device)
    else:
        expected_out_shape = (batch_size, num_head, seqlen_q, head_dim_v) if layout == "bhsd" else (batch_size, seqlen_q, num_head, head_dim_v)
        assert out.shape == expected_out_shape

    if lse is None:
        lse = torch.empty(lse_shape, dtype=torch.float32, device=device) if requires_grad or return_lse else None

    dtype = torch2cute_dtype_map[q.dtype]

    current_stream = cuda.CUstream(torch.cuda.current_stream(torch.cuda.current_device()).cuda_stream)

    has_variable_block_nums = q2k_block_nums is not None
    if layout == "bhsd":
        q_kernel, k_kernel, v_kernel, out_kernel = q, k, v, out
    else:
        q_kernel, k_kernel, v_kernel, out_kernel = (
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            out.transpose(1, 2),
        )

    # Normalize the auto setting without constructing a kernel on cache hits.
    effective_pack_gqa = qhead_per_kvhead > 1 if pack_gqa is None else pack_gqa
    effective_pack_gqa = effective_pack_gqa and BlockSparseAttnForwardSm100Blk128.tile_m % qhead_per_kvhead == 0
    compile_key = _dynamic_tensors_compile_key(
        "sm100_blk128_fwd",
        (
            dtype,
            head_dim,
            head_dim_v,
            qhead_per_kvhead,
            lse is None,
            BlockSparseAttnForwardSm100Blk128.tile_m,
            BlockSparseAttnForwardSm100Blk128.tile_n,
            effective_pack_gqa,
            arch,
            BlockSparseAttnForwardSm100Blk128.use_clc_scheduler_default,
            BlockSparseAttnForwardSm100Blk128.is_persistent_default,
            has_variable_block_nums,
            allow_empty_block_nums and has_variable_block_nums,
            has_block_sizes,
            "bhsd_kernel_boundary",
        ),
        (
            q_kernel,
            k_kernel,
            v_kernel,
            out_kernel,
            lse,
            q2k_block_index,
            block_sizes,
            q2k_block_nums,
        ),
    )

    if compile_key not in bsa_attn_fwd.compile_cache:
        bsa_fwd_kernel = BlockSparseAttnForwardSm100Blk128(
            head_dim,
            head_dim_v,
            qhead_per_kvhead=qhead_per_kvhead,
            pack_gqa=pack_gqa,
            allow_empty_block_nums=allow_empty_block_nums and has_variable_block_nums,
            has_block_sizes=has_block_sizes,
        )
        q_tensor, k_tensor, v_tensor, o_tensor = [
            _to_cute_tensor_with_dynamic_modes(t, dynamic_modes=(0, 1, 2)) for t in (q_kernel, k_kernel, v_kernel, out_kernel)
        ]
        lse_tensor = (
            _to_cute_tensor_with_dynamic_modes(
                lse,
                dynamic_modes=(0, 1, 2),
                assumed_align=4,
            )
            if lse is not None
            else None
        )
        block_index_tensor = _to_cute_tensor_with_dynamic_modes(
            q2k_block_index,
            dynamic_modes=(0, 1, 2, 3),
        )
        block_sizes_tensor = _to_cute_tensor_with_dynamic_modes(block_sizes, dynamic_modes=0) if has_block_sizes else None
        block_nums_tensor = _to_cute_tensor_with_dynamic_modes(q2k_block_nums, dynamic_modes=(0, 1, 2)) if has_variable_block_nums else None

        bsa_attn_fwd.compile_cache[compile_key] = cute.compile(
            bsa_fwd_kernel,
            q_tensor,
            k_tensor,
            v_tensor,
            o_tensor,
            lse_tensor,
            softmax_scale,
            block_index_tensor,
            block_sizes_tensor,
            block_sparse_num,
            block_nums_tensor,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    with torch.cuda.nvtx.range("bsa_attn_fwd_kernel"):
        bsa_attn_fwd.compile_cache[compile_key](
            q_kernel.detach(),
            k_kernel.detach(),
            v_kernel.detach(),
            out_kernel.detach(),
            lse,
            softmax_scale,
            q2k_block_index.detach(),
            block_sizes.detach() if has_block_sizes else None,
            block_sparse_num,
            q2k_block_nums.detach() if has_variable_block_nums else None,
            current_stream,
        )

    return out, lse


bsa_attn_fwd.compile_cache = {}


def bsa_attn_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    dq: Optional[torch.Tensor] = None,
    dk: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
    bucket_size_blocks: Optional[int] = None,
    sparse_block_size: Optional[int] = None,
    layout: str = "bhsd",
    metadata: Optional[BsaBackwardMetadata] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward pass for BSA block-sparse attention.

    Paired with ``bsa_attn_fwd``, this recomputes
    dQ, dK, dV from stored ``out``/``lse`` and the upstream ``dout`` gradient.

    Args:
        dout: Upstream gradient w.r.t. ``out``. Shape follows ``layout``.
        q, k, v: Forward inputs. Shape is (batch, num_heads, seqlen, head_dim)
            when ``layout="bhsd"`` (default), or (batch, seqlen, num_heads,
            head_dim) when ``layout="bshd"``.
        out: Forward output (same shape/dtype as ``q``).
        lse: Forward log-sum-exp (batch, num_heads, seqlen_q), float32.
        q2k_block_index: Same tensor used for the forward
            (batch, num_heads, num_q_blocks, max_kv_blocks), int32.
        block_sparse_num: Same as forward.
        block_sizes: Same as forward (optional, shape ``(num_kv_blocks,)`` int32).
            When None, all KV blocks are treated as full ``sparse_block_size``.
        q2k_block_nums: Optional per-Q-block variable block count (same semantics
            as forward).
        softmax_scale: Softmax scale (default: 1/sqrt(head_dim)).
        dq, dk, dv: Optional pre-allocated output buffers matching the shapes of
            q/k/v. When None, fresh zero-initialized tensors are allocated.
        bucket_size_blocks: Optional number of Q blocks per bucketed k2q CSR
            group. ``None`` selects the architecture default.
        sparse_block_size: Explicit sparse block size. SM90 requires 64;
            SM100/SM110 accepts 64 or 128. When omitted, legacy direct callers
            retain shape-based inference on SM100/SM110.
        layout: "bhsd" (default) or "bshd". Output gradients follow the same
            layout as the inputs.
        metadata: Optional prebuilt backward metadata from
            ``block_sparse_attention_backward_metadata`` (SM90 blk64 only). It
            must have been built from these metadata tensors; the backward
            then skips the CSR and pairing kernels.

    Returns:
        (dq, dk, dv): Gradients w.r.t. q, k, v in the same layout as the inputs.

    Notes:
        * BF16 MHA only (num_heads == num_heads_kv). SM90 and SM100/SM110
          blk64 require head_dim 128; SM100/SM110 blk128 accepts 64 or 128.
          No GQA/MQA, causal/local masking, or varlen is supported.
        * SM90 uses blk64. SM100/SM110 supports blk64 and blk128; blk128 routes
          to FA4's SM100 128x128 backward kernel with BSA block-sparse metadata.
    """
    assert layout in ("bhsd", "bshd"), f"layout must be 'bhsd' or 'bshd', got {layout!r}"
    q, k, v, out, dout = [maybe_contiguous(t) for t in (q, k, v, out, dout)]
    lse = maybe_contiguous(lse)

    assert q.dtype == torch.bfloat16, "bwd only supports bfloat16"
    assert q.dtype == k.dtype == v.dtype == out.dtype == dout.dtype
    assert lse.dtype == torch.float32
    assert all(t.is_cuda for t in (q, k, v, out, dout, lse))

    if layout == "bhsd":
        batch_size, num_heads, seqlen_q, head_dim = q.shape
        batch_k, num_heads_kv, seqlen_k, head_dim_k = k.shape
        batch_v, num_heads_v, seqlen_v, head_dim_v = v.shape
        q_bwd, k_bwd, v_bwd, out_bwd, dout_bwd = q, k, v, out, dout
        dq_bwd, dk_bwd, dv_bwd = dq, dk, dv
    else:
        batch_size, seqlen_q, num_heads, head_dim = q.shape
        batch_k, seqlen_k, num_heads_kv, head_dim_k = k.shape
        batch_v, seqlen_v, num_heads_v, head_dim_v = v.shape
        q_bwd, k_bwd, v_bwd, out_bwd, dout_bwd = (
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            out.transpose(1, 2),
            dout.transpose(1, 2),
        )
        dq_bwd = dq.transpose(1, 2) if dq is not None else None
        dk_bwd = dk.transpose(1, 2) if dk is not None else None
        dv_bwd = dv.transpose(1, 2) if dv is not None else None

    arch = _get_device_arch()
    assert arch // 10 in [9, 10, 11], "BSA bwd only supports SM90/SM100/SM110"
    if arch // 10 == 9:
        bwd_head_dim = SM90_BWD_HEAD_DIM
        if sparse_block_size is None:
            sparse_block_size = SM90_BWD_SPARSE_BLOCK_SIZE
        assert sparse_block_size in (64, 128), "SM90 bwd only supports sparse_block_size=64 or 128"
        assert head_dim == bwd_head_dim, f"sm90 bwd only supports head_dim={bwd_head_dim}, got {head_dim}"
    else:
        bwd_head_dim = SM100_BWD_HEAD_DIM
        if sparse_block_size is None:
            sparse_block_size = _infer_sm100_bwd_sparse_block_size(
                batch_size=batch_size,
                num_heads=num_heads,
                seqlen_q=seqlen_q,
                seqlen_k=seqlen_k,
                q2k_block_index=q2k_block_index,
                block_sizes=block_sizes,
            )
        assert sparse_block_size in {
            SM100_BLK64_BWD_SPARSE_BLOCK_SIZE,
            SM100_BLK128_BWD_SPARSE_BLOCK_SIZE,
        }, "SM100/SM110 bwd only supports sparse_block_size=64 or 128"
        assert bwd_head_dim == SM100_BLK128_BWD_HEAD_DIM
        # blk128 bwd path now supports head_dim in {64, 128}; blk64 bwd path
        # still only supports head_dim=128. Force blk128 path for D=64.
        if head_dim == 64:
            assert sparse_block_size == SM100_BLK128_BWD_SPARSE_BLOCK_SIZE, (
                "head_dim=64 bwd only supports the SM100 blk128 path; pass " "q2k_block_index sized to sparse_block_size=128"
            )
        else:
            assert head_dim == bwd_head_dim, f"sm100 bwd only supports head_dim in {{64, {bwd_head_dim}}}, got {head_dim}"
    assert num_heads == num_heads_kv, "bwd does not support GQA/MQA"
    assert batch_k == batch_size and batch_v == batch_size
    assert num_heads_v == num_heads_kv
    assert seqlen_v == seqlen_k
    assert head_dim_k == head_dim and head_dim_v == head_dim
    expected_q_shape = (batch_size, num_heads, seqlen_q, head_dim) if layout == "bhsd" else (batch_size, seqlen_q, num_heads, head_dim)
    expected_kv_shape = (batch_size, num_heads, seqlen_k, head_dim) if layout == "bhsd" else (batch_size, seqlen_k, num_heads, head_dim)
    assert q.shape == out.shape == dout.shape == expected_q_shape
    assert k.shape == v.shape == expected_kv_shape
    if dq is not None:
        assert dq.shape == expected_q_shape and dq.dtype == q.dtype
        assert dq.is_cuda
    if dk is not None:
        assert dk.shape == expected_kv_shape and dk.dtype == k.dtype
        assert dk.is_cuda
    if dv is not None:
        assert dv.shape == expected_kv_shape and dv.dtype == v.dtype
        assert dv.is_cuda
    assert lse.shape == (batch_size, num_heads, seqlen_q)

    num_q_blocks = (seqlen_q + sparse_block_size - 1) // sparse_block_size
    num_kv_blocks = (seqlen_k + sparse_block_size - 1) // sparse_block_size

    assert q2k_block_index.dtype == torch.int32
    assert q2k_block_index.shape[:3] == (batch_size, num_heads, num_q_blocks), (
        f"q2k_block_index has shape {tuple(q2k_block_index.shape)}, expected " f"(b={batch_size}, h={num_heads}, num_q_blocks={num_q_blocks}, max_kv_blocks)"
    )
    if q2k_block_nums is not None:
        assert q2k_block_nums.dtype == torch.int32
        assert q2k_block_nums.shape == (batch_size, num_heads, num_q_blocks)
    else:
        assert q2k_block_index.shape[-1] >= block_sparse_num, (
            f"q2k_block_index last dim ({q2k_block_index.shape[-1]}) must be >= " f"block_sparse_num ({block_sparse_num})"
        )

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)

    if metadata is not None and not (arch // 10 == 9 and sparse_block_size == SM90_BWD_SPARSE_BLOCK_SIZE):
        raise NotImplementedError("prepared backward metadata serves the SM90 blk64 backward only")

    if arch // 10 == 9 and sparse_block_size == 128:
        result = _bsa_attn_bwd_sm90_blk128(
            dout_bwd,
            q_bwd,
            k_bwd,
            v_bwd,
            out_bwd,
            lse,
            q2k_block_index,
            block_sparse_num,
            block_sizes,
            q2k_block_nums,
            softmax_scale,
            dq_bwd,
            dk_bwd,
            dv_bwd,
            bucket_size_blocks,
        )
        return tuple(t.transpose(1, 2) for t in result) if layout == "bshd" else result

    if arch // 10 != 9 and sparse_block_size == SM100_BLK128_BWD_SPARSE_BLOCK_SIZE:
        if bucket_size_blocks is None or bucket_size_blocks <= 0:
            if arch in (100, 103) and num_q_blocks >= 1500:
                bucket_size_blocks = _sm100_blk128_bwd_auto_bucket_size_blocks(
                    num_q_blocks=num_q_blocks,
                    num_kv_blocks=num_kv_blocks,
                    batch_size=batch_size,
                    num_heads=num_heads,
                    num_sms=_get_device_sm_count_for_device(q.device.index),
                )
            else:
                bucket_size_blocks = sm100_blk128_bwd_default_bucketed_k2q_size_blocks(num_q_blocks, num_heads)
        bucketed_k2q_offsets, bucketed_k2q_indices, _num_q_groups, _max_k2q_rows_per_group = _build_bucketed_k2q_csr(
            q2k_block_index,
            block_sparse_num,
            num_kv_blocks,
            bucket_size_blocks=bucket_size_blocks,
            q2k_block_nums=q2k_block_nums,
            parallel_offsets=arch in (100, 103),
        )
        dq_out, dk_out, dv_out = bsa_sm100_blk128_bwd_bucketed_k2q_csr(
            dout_bwd,
            q_bwd,
            k_bwd,
            v_bwd,
            out_bwd,
            lse,
            bucketed_k2q_offsets,
            bucketed_k2q_indices,
            softmax_scale=softmax_scale,
            dq=dq_bwd,
            dk=dk_bwd,
            dv=dv_bwd,
            block_sizes=maybe_contiguous(block_sizes),
        )
        if layout == "bshd":
            return (
                dq_out.transpose(1, 2),
                dk_out.transpose(1, 2),
                dv_out.transpose(1, 2),
            )
        return dq_out, dk_out, dv_out

    if bucket_size_blocks is None:
        if metadata is not None:
            # A prepared object fixes the Q bucket it was built with; an explicit value must match it (checked below).
            bucket_size_blocks = getattr(metadata, "bucket_size_blocks", None)
        else:
            bucket_size_blocks = (
                sm90_bwd_auto_bucketed_k2q_size_blocks(num_q_blocks) if arch // 10 == 9 else sm100_bwd_auto_bucketed_k2q_size_blocks(num_q_blocks)
            )

    dq_out, dk_out, dv_out = _bsa_attn_bwd_bucketed_k2q_csr(
        dout_bwd,
        q_bwd,
        k_bwd,
        v_bwd,
        out_bwd,
        lse,
        q2k_block_index,
        block_sparse_num,
        block_sizes=block_sizes,
        q2k_block_nums=q2k_block_nums,
        softmax_scale=softmax_scale,
        dq=dq_bwd,
        dk=dk_bwd,
        dv=dv_bwd,
        bucket_size_blocks=bucket_size_blocks,
        metadata=metadata,
    )
    if layout == "bshd":
        return (
            dq_out.transpose(1, 2),
            dk_out.transpose(1, 2),
            dv_out.transpose(1, 2),
        )
    return dq_out, dk_out, dv_out


def _build_bucketed_k2q_csr(
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    num_kv_blocks: int,
    *,
    bucket_size_blocks: int = 1152,
    q2k_block_nums: Optional[torch.Tensor] = None,
    parallel_offsets: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Build bucketed K-to-Q CSR metadata with CuTe DSL kernels.

    The offsets have shape ``(B, H, num_q_groups, num_kv_blocks + 1)``.
    Each corresponding slice in ``bucketed_k2q_indices`` stores the global
    Q-block ids attending that KV block.
    """
    return build_bucketed_k2q_csr_cutedsl(
        q2k_block_index,
        block_sparse_num,
        num_kv_blocks,
        bucket_size_blocks=bucket_size_blocks,
        q2k_block_nums=q2k_block_nums,
        parallel_offsets=parallel_offsets,
    )


def _sm90_blk64_bwd_metadata(
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    block_sizes: Optional[torch.Tensor],
    q2k_block_nums: Optional[torch.Tensor],
    *,
    seqlen_q: int,
    seqlen_k: int,
    bucket_size_blocks: Optional[int],
    run_pairing: bool,
) -> BsaBackwardMetadata:
    """Build the SM90 blk64 backward metadata: the bucketed K2Q CSR, the block_sizes view, the pairing decision and tensors.

    Everything here depends on the sparse metadata and the sequence lengths only. With ``run_pairing`` the paired-KV
    metadata kernels run as well (``block_sparse_attention_backward_metadata``); the default backward passes False and
    launches them after its workspace memset, where they ran before the metadata/compute split.
    """
    source = metadata_source(q2k_block_index, block_sparse_num, block_sizes, q2k_block_nums)
    keep_alive = (q2k_block_index, block_sizes, q2k_block_nums)
    device = q2k_block_index.device
    sparse_block_size = SM90_BWD_SPARSE_BLOCK_SIZE
    batch_size, num_heads, num_q_blocks = q2k_block_index.shape[:3]
    assert num_q_blocks == (seqlen_q + sparse_block_size - 1) // sparse_block_size
    num_kv_blocks = (seqlen_k + sparse_block_size - 1) // sparse_block_size
    if bucket_size_blocks is None or bucket_size_blocks <= 0:
        bucket_size_blocks = sm90_bwd_default_bucketed_k2q_size_blocks(num_q_blocks)

    assert q2k_block_index.dtype == torch.int32
    if q2k_block_nums is not None:
        q2k_block_nums = maybe_contiguous(q2k_block_nums)
        assert q2k_block_nums.dtype == torch.int32
        assert q2k_block_nums.shape == (batch_size, num_heads, num_q_blocks)

    bucketed_k2q_offsets, bucketed_k2q_indices, num_q_groups, _max_k2q_rows_per_group = _build_bucketed_k2q_csr(
        q2k_block_index,
        block_sparse_num,
        num_kv_blocks,
        bucket_size_blocks=bucket_size_blocks,
        q2k_block_nums=q2k_block_nums,
        parallel_offsets=True,
    )

    block_sizes_sm90 = None
    if block_sizes is not None:
        assert block_sizes.dtype == torch.int32
        if block_sizes.ndim == 1:
            assert block_sizes.shape == (num_kv_blocks,)
            block_sizes_sm90 = block_sizes.unsqueeze(0).expand(batch_size, -1).contiguous()
        else:
            assert block_sizes.shape == (batch_size, num_kv_blocks)
            block_sizes_sm90 = block_sizes.contiguous()

    pair_words = (num_q_blocks + 31) // 32
    pair_count = (num_kv_blocks + 1) // 2
    # Bytes of the pairing metadata the gate weighs: bitsets, duplicates, flags and owners, residuals, the (pair, Q group)
    # task records and the per-KV64-block dK/dV arrival bookkeeping.
    pair_bytes = (
        batch_size
        * num_heads
        * (num_kv_blocks * pair_words + 2 * pair_count + num_kv_blocks + num_q_groups * num_kv_blocks + 8 * num_q_groups * pair_count + 2 * num_kv_blocks)
        * 4
    )
    # On SM90 fixed-count lists pair as well (measured faster on long video masks): a full per-row
    # count describes the same edges, so build it whenever the task count could pass the gate.
    pair_nums = q2k_block_nums
    if pair_nums is None and batch_size * num_heads * num_kv_blocks >= _BLK64_PAIRED_KV_MIN_KV_TASKS:
        pair_nums = torch.full((batch_size, num_heads, num_q_blocks), block_sparse_num, dtype=torch.int32, device=device)
    use_paired_kv = _blk64_use_paired_kv(q2k_block_index, pair_nums, num_kv_blocks, pair_bytes)
    pair_tensors = None
    if use_paired_kv:
        pair_tensors = (
            torch.empty((batch_size, num_heads, num_kv_blocks, pair_words), dtype=torch.int32, device=device),
            torch.empty((batch_size, num_heads, pair_count), dtype=torch.int32, device=device),
            torch.empty((batch_size, num_heads, num_kv_blocks + pair_count), dtype=torch.int32, device=device),
            torch.empty((batch_size, num_heads, num_q_groups, num_kv_blocks), dtype=torch.int32, device=device),
            # Per (pair, Q group) task record written by the partition kernel and read by the main kernel's _task.
            torch.empty((batch_size, num_heads, num_q_groups, pair_count, 8), dtype=torch.int32, device=device),
        )
    # Per-KV64-block dK/dV arrival bookkeeping of the paired kernel (row 0: arrival tickets, row 1: first-store flags),
    # which replaces zeroing the FP32 dK/dV workspace. It is per-call state: the default backward hands the kernels
    # these fresh zeros, a backward over a reused prepared object a copy of this zeroed template.
    pair_sync = torch.zeros((batch_size, num_heads, 2, num_kv_blocks), dtype=torch.int32, device=device) if use_paired_kv else None
    has_kv_tail = seqlen_k % sparse_block_size != 0
    # A single Q bucket gives each CTA a whole dK/dV tile, which it then stores directly.
    direct_kv = not use_paired_kv and num_q_groups == 1 and not has_kv_tail
    meta = BsaBackwardMetadata(
        device=device,
        batch_size=batch_size,
        num_heads=num_heads,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        bucket_size_blocks=bucket_size_blocks,
        num_q_groups=num_q_groups,
        use_paired_kv=use_paired_kv,
        direct_kv=direct_kv,
        has_kv_tail=has_kv_tail,
        _offsets=bucketed_k2q_offsets,
        _indices=bucketed_k2q_indices,
        _block_sizes=block_sizes_sm90,
        _q2k_block_index=q2k_block_index,
        _pair_nums=pair_nums,
        _pair_tensors=pair_tensors,
        _pair_sync=pair_sync,
        _source=source,
        _keep_alive=keep_alive,
        _pairing_ready=not use_paired_kv,
    )
    if run_pairing and not meta._pairing_ready:
        _sm90_blk64_run_pairing(meta)
    return meta


def _sm90_blk64_run_pairing(meta: BsaBackwardMetadata) -> None:
    """Launch the paired-KV metadata kernels (clear, scatter, match, refine, partition) on the metadata device's current stream."""
    assert meta.use_paired_kv and not meta._pairing_ready
    tensors = (meta._offsets, meta._indices, meta._q2k_block_index, meta._pair_nums, *meta._pair_tensors)
    compile_key = ("sm90_paired_kv_metadata", int(meta.bucket_size_blocks), *((tensor.dtype, _tensor_layout_compile_key(tensor)) for tensor in tensors))
    if compile_key not in _sm90_blk64_run_pairing.compile_cache:
        _sm90_blk64_run_pairing.compile_cache[compile_key] = cute.compile(
            PairedKvMetadataSm90(meta.bucket_size_blocks),
            *(_to_sm90_bwd_cute_tensor(tensor, assumed_align=4) for tensor in tensors),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
    current_stream = cuda.CUstream(torch.cuda.current_stream(meta.device.index).cuda_stream)
    _sm90_blk64_run_pairing.compile_cache[compile_key](*tensors, current_stream)
    meta._pairing_ready = True


_sm90_blk64_run_pairing.compile_cache = {}


def sm90_blk64_prepare_backward(
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    block_sizes: Optional[torch.Tensor],
    q2k_block_nums: Optional[torch.Tensor],
    *,
    seqlen_q: int,
    seqlen_k: int,
    bucket_size_blocks: Optional[int] = None,
) -> BsaBackwardMetadata:
    """``block_sparse_attention_backward_metadata``: build the SM90 blk64 backward metadata, pairing kernels included, on the current stream."""
    return _sm90_blk64_bwd_metadata(
        q2k_block_index,
        block_sparse_num,
        block_sizes,
        q2k_block_nums,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        bucket_size_blocks=bucket_size_blocks,
        run_pairing=True,
    )


def _check_sm90_bwd_metadata(
    meta,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    block_sizes: Optional[torch.Tensor],
    q2k_block_nums: Optional[torch.Tensor],
    *,
    batch_size: int,
    num_heads: int,
    seqlen_q: int,
    seqlen_k: int,
    bucket_size_blocks: Optional[int],
    device: torch.device,
) -> None:
    """Reject a prepared backward object that does not describe this call's metadata tensors, shape, bucket or device."""
    if not isinstance(meta, BsaBackwardMetadata):
        raise TypeError(f"metadata must be a BsaBackwardMetadata from block_sparse_attention_backward_metadata, got {type(meta).__name__}")
    if meta.device != device:
        raise ValueError(f"the backward metadata was prepared on {meta.device}, q is on {device}")
    if (meta.batch_size, meta.num_heads, meta.seqlen_q, meta.seqlen_k) != (batch_size, num_heads, seqlen_q, seqlen_k):
        raise ValueError(
            f"the backward metadata describes {meta.batch_size} x {meta.num_heads} heads x {meta.seqlen_q} query / {meta.seqlen_k} key tokens, "
            f"the call has {batch_size} x {num_heads} x {seqlen_q} / {seqlen_k}"
        )
    if bucket_size_blocks is not None and bucket_size_blocks > 0 and bucket_size_blocks != meta.bucket_size_blocks:
        raise ValueError(f"the backward metadata was prepared with bucket_size_blocks={meta.bucket_size_blocks}, the call asks for {bucket_size_blocks}")
    mismatch = source_mismatch(meta._source, metadata_source(q2k_block_index, block_sparse_num, block_sizes, q2k_block_nums))
    if mismatch is not None:
        raise ValueError(f"the backward metadata was prepared from other sparse metadata: {mismatch}; pass the tensors it was built from or prepare it again")


def _bsa_attn_bwd_bucketed_k2q_csr(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: int,
    block_sizes: Optional[torch.Tensor] = None,
    q2k_block_nums: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    dq: Optional[torch.Tensor] = None,
    dk: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
    bucket_size_blocks: Optional[int] = None,
    metadata: Optional[BsaBackwardMetadata] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bucketed k2q CSR backward pass for BSA block-sparse attention.

    This has the same tensor contract as :func:`bsa_attn_bwd`, but builds a
    compact bucketed k2q CSR task layout and runs the blk64 backward
    kernel. Task construction is performed on GPU with CuTe DSL kernels
    on every call, so this path is suitable when the sparse pattern changes
    each backward. On SM90 a prebuilt ``metadata`` (``sm90_blk64_prepare_backward``)
    replaces that construction.
    """
    q, k, v, out, dout = [maybe_contiguous(t) for t in (q, k, v, out, dout)]
    lse = maybe_contiguous(lse)

    assert q.dtype == torch.bfloat16, "bucketed k2q CSR bwd only supports bfloat16"
    assert q.dtype == k.dtype == v.dtype == out.dtype == dout.dtype
    assert lse.dtype == torch.float32
    assert all(t.is_cuda for t in (q, k, v, out, dout, lse))

    batch_size, num_heads, seqlen_q, head_dim = q.shape
    num_heads_kv, seqlen_k = k.shape[1], k.shape[2]
    arch = _get_device_arch()
    assert arch // 10 in [9, 10, 11], "BSA bucketed k2q CSR bwd only supports SM90/SM100/SM110"
    if arch // 10 == 9:
        bwd_head_dim = SM90_BWD_HEAD_DIM
        sparse_block_size = SM90_BWD_SPARSE_BLOCK_SIZE
    else:
        bwd_head_dim = SM100_BWD_HEAD_DIM
        sparse_block_size = SM100_BLK64_BWD_SPARSE_BLOCK_SIZE
    assert head_dim == bwd_head_dim
    assert num_heads == num_heads_kv, "bucketed k2q CSR bwd does not support GQA/MQA"
    assert k.shape == v.shape == (batch_size, num_heads, seqlen_k, head_dim)
    assert out.shape == (batch_size, num_heads, seqlen_q, head_dim)
    assert dout.shape == out.shape
    assert lse.shape == (batch_size, num_heads, seqlen_q)

    num_q_blocks = (seqlen_q + sparse_block_size - 1) // sparse_block_size
    num_kv_blocks = (seqlen_k + sparse_block_size - 1) // sparse_block_size
    if metadata is not None:
        # Checked against the caller's tensors before anything below could replace them with contiguous copies.
        assert arch // 10 == 9, "prepared backward metadata serves the SM90 blk64 backward only"
        _check_sm90_bwd_metadata(
            metadata,
            q2k_block_index,
            block_sparse_num,
            block_sizes,
            q2k_block_nums,
            batch_size=batch_size,
            num_heads=num_heads,
            seqlen_q=seqlen_q,
            seqlen_k=seqlen_k,
            bucket_size_blocks=bucket_size_blocks,
            device=q.device,
        )
        bucket_size_blocks = metadata.bucket_size_blocks
    if bucket_size_blocks is None or bucket_size_blocks <= 0:
        bucket_size_blocks = (
            sm90_bwd_default_bucketed_k2q_size_blocks(num_q_blocks) if arch // 10 == 9 else sm100_bwd_default_bucketed_k2q_size_blocks(num_q_blocks)
        )

    assert q2k_block_index.dtype == torch.int32
    assert q2k_block_index.shape[:3] == (batch_size, num_heads, num_q_blocks)
    if q2k_block_nums is not None:
        q2k_block_nums = maybe_contiguous(q2k_block_nums)
        assert q2k_block_nums.dtype == torch.int32
        assert q2k_block_nums.shape == (batch_size, num_heads, num_q_blocks)

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)

    if arch // 10 == 9:
        # The metadata (CSR, block_sizes view, pairing decision and tensors) is a function of the mask and the sequence
        # lengths only: a prepared object skips its kernels; the default path builds it here and launches the pairing
        # kernels after the workspace memset, exactly where they ran before the metadata/compute split.
        meta = metadata
        if meta is None:
            meta = _sm90_blk64_bwd_metadata(
                q2k_block_index,
                block_sparse_num,
                block_sizes,
                q2k_block_nums,
                seqlen_q=seqlen_q,
                seqlen_k=seqlen_k,
                bucket_size_blocks=bucket_size_blocks,
                run_pairing=False,
            )
        if dq is None:
            dq = torch.empty_like(q)
        if dk is None:
            dk = torch.empty_like(k)
        if dv is None:
            dv = torch.empty_like(v)

        block_sizes_sm90 = meta._block_sizes
        use_paired_kv = meta.use_paired_kv
        # NaN takes the masking-safe nonpositive path as well (as on SM100).
        scale_nonpositive = not (softmax_scale > 0)
        has_kv_tail = meta.has_kv_tail
        direct_kv = meta.direct_kv

        dtype = torch2cute_dtype_map[q.dtype]
        workspace = _empty_bwd_workspace_with_zeroed_accum(
            batch_size=batch_size,
            num_heads=num_heads,
            seqlen_q=seqlen_q,
            seqlen_k=seqlen_k,
            head_dim=head_dim,
            round_q_to=BlockSparseAttnBackwardSm90Blk64.tile_m,
            round_k_to=BlockSparseAttnBackwardSm90Blk64.tile_n,
            round_d_to=32,
            zero_dq_accum=False,
            include_dkv_accum=not direct_kv,
            # The paired kernel's first arriver stores each dK/dV block instead of reduce-adding onto zeros.
            zero_kv_accum=not use_paired_kv,
            device=q.device,
        )
        if not meta._pairing_ready:
            _sm90_blk64_run_pairing(meta)
        # The compute entry reads the partitioned CSR through the (pair, Q group) task records only (the pair bitsets,
        # duplicates, flags and residuals feed the metadata kernels), plus the per-KV64-block dK/dV arrival bookkeeping
        # (pair_sync).
        pair_tensors = meta._pair_tensors[4:] if use_paired_kv else ()
        pair_sync = meta._pair_sync
        if metadata is not None:
            # A prepared object may have been built on another stream (R1): record the tensors the kernels below read on
            # this launch's stream, so the caching allocator does not hand their blocks to that other stream's next
            # allocation while the main kernel still reads them, and the caller may release the object right after this call.
            record_streams((meta._offsets, meta._indices, meta._block_sizes, *pair_tensors, pair_sync), None, q.device)
            if use_paired_kv:
                # The arrival tickets and first-store flags are per-call state: a reused prepared object hands the kernels
                # a copy of its zeroed template. The default path, which built the object for this call, uses it directly.
                pair_sync = pair_sync.clone()
        if use_paired_kv:
            pair_tensors = (*pair_tensors, pair_sync)

        current_stream = cuda.CUstream(torch.cuda.current_stream(torch.cuda.current_device()).cuda_stream)
        stage_kernel = BlockSparseAttnBackwardSm90Blk64(dtype, head_dim, head_dim, direct_kv=direct_kv, nonpositive_scale=scale_nonpositive)
        problem_shape = (seqlen_q, seqlen_k, head_dim, (num_heads, batch_size))

        compile_key = _sm90_bwd_compile_key(
            arch,
            q.dtype,
            head_dim,
            block_sizes_sm90 is not None,
            (
                stage_kernel.dQaccum_stage,
                stage_kernel.PdS_stage,
                stage_kernel.Q_stage,
            ),
            (dout, out, q, k, v, dq, dk, dv, lse),
        ) + ((meta.bucket_size_blocks, scale_nonpositive, has_kv_tail) if use_paired_kv else (None, direct_kv, scale_nonpositive))

        if compile_key not in _bsa_attn_bwd_bucketed_k2q_csr.compile_cache:
            # Building the paired kernel enumerates its matchings, so it happens only on a cache miss.
            bwd_kernel = MixedKvBackwardSm90(dtype, head_dim, scale_nonpositive, has_kv_tail) if use_paired_kv else stage_kernel
            _bsa_attn_bwd_bucketed_k2q_csr.compile_cache[compile_key] = cute.compile(
                bwd_kernel,
                problem_shape,
                _to_sm90_bwd_cute_tensor(dout),
                _to_sm90_bwd_cute_tensor(out),
                _to_sm90_bwd_cute_tensor(q),
                _to_sm90_bwd_cute_tensor(k),
                _to_sm90_bwd_cute_tensor(v),
                _to_sm90_bwd_cute_tensor(lse, assumed_align=4),
                _to_sm90_bwd_cute_tensor(dq),
                _to_sm90_bwd_cute_tensor(dk),
                _to_sm90_bwd_cute_tensor(dv),
                _to_sm90_bwd_cute_tensor(meta._offsets, assumed_align=4),
                _to_sm90_bwd_cute_tensor(meta._indices, assumed_align=4),
                (_to_sm90_bwd_cute_tensor(block_sizes_sm90, assumed_align=4) if block_sizes_sm90 is not None else None),
                _to_sm90_bwd_cute_tensor(workspace),
                Float32(softmax_scale),
                *(_to_sm90_bwd_cute_tensor(t, assumed_align=4) for t in pair_tensors),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
                options="--enable-tvm-ffi",
            )

        _bsa_attn_bwd_bucketed_k2q_csr.compile_cache[compile_key](
            problem_shape,
            dout,
            out,
            q,
            k,
            v,
            lse,
            dq,
            dk,
            dv,
            meta._offsets,
            meta._indices,
            block_sizes_sm90,
            workspace,
            softmax_scale,
            *pair_tensors,
            current_stream,
        )

        return dq, dk, dv

    assert metadata is None
    bucketed_k2q_offsets, bucketed_k2q_indices, num_q_groups, _max_k2q_rows_per_group = _build_bucketed_k2q_csr(
        q2k_block_index,
        block_sparse_num,
        num_kv_blocks,
        bucket_size_blocks=bucket_size_blocks,
        q2k_block_nums=q2k_block_nums,
        parallel_offsets=True,
    )

    has_block_sizes = block_sizes is not None
    if not has_block_sizes:
        variable_block_sizes = torch.empty((1, 1), dtype=torch.int32, device=q.device)
    else:
        assert block_sizes.dtype == torch.int32
        if block_sizes.ndim == 1:
            assert block_sizes.shape == (num_kv_blocks,)
            variable_block_sizes = block_sizes.unsqueeze(0).expand(batch_size, -1).contiguous()
        else:
            assert block_sizes.shape == (batch_size, num_kv_blocks)
            variable_block_sizes = block_sizes.contiguous()

    if dq is None:
        dq = torch.empty_like(q)
    if dk is None:
        dk = torch.empty_like(k)
    if dv is None:
        dv = torch.empty_like(v)

    pair_words = (num_q_blocks + 31) // 32
    pair_count = (num_kv_blocks + 1) // 2
    pair_bytes = batch_size * num_heads * (num_kv_blocks * pair_words + 2 * pair_count + num_kv_blocks + num_q_groups * num_kv_blocks) * 4
    use_paired_kv = _blk64_use_paired_kv(q2k_block_index, q2k_block_nums, num_kv_blocks, pair_bytes)
    # Paired and residual tasks share dK/dV, so they still need FP32 accumulation.
    # One Q group in the regular path gives each KV block one unique CTA owner. For aligned
    # physical KV64 tiles, that owner can scale/convert dK and dV directly
    # instead of using FP32 atomic workspaces and postprocessing.
    use_dkv_postprocess = use_paired_kv or num_q_groups > 1 or seqlen_k % sparse_block_size != 0
    workspace = _empty_bwd_workspace_with_zeroed_accum(
        batch_size=batch_size,
        num_heads=num_heads,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        head_dim=head_dim,
        round_q_to=8,
        round_k_to=8,
        round_d_to=8,
        zero_dq_accum=True,
        device=q.device,
        include_dkv_accum=use_dkv_postprocess,
    )

    problem_shape = (seqlen_q, seqlen_k, head_dim, (num_heads, batch_size))
    current_stream = cuda.CUstream(torch.cuda.current_stream(torch.cuda.current_device()).cuda_stream)

    pair_tensors = ()
    if use_paired_kv:
        pair_bits = torch.empty((batch_size, num_heads, num_kv_blocks, pair_words), dtype=torch.int32, device=q.device)
        pair_duplicates = torch.empty((batch_size, num_heads, pair_count), dtype=torch.int32, device=q.device)
        pair_flags = torch.empty((batch_size, num_heads, num_kv_blocks + pair_count), dtype=torch.int32, device=q.device)
        pair_residuals = torch.empty((batch_size, num_heads, num_q_groups, num_kv_blocks), dtype=torch.int32, device=q.device)
        pair_tensors = (q2k_block_index, q2k_block_nums, pair_bits, pair_duplicates, pair_flags, pair_residuals)

    compile_key = (
        "sm100_bucketed_k2q",
        use_paired_kv,
        bucket_size_blocks if use_paired_kv else None,
        q.dtype,
        head_dim,
        sparse_block_size,
        arch,
        has_block_sizes,
        use_dkv_postprocess,
        _tensor_layout_compile_key(dout),
        _tensor_layout_compile_key(out),
        _tensor_layout_compile_key(q),
        _tensor_layout_compile_key(k),
        _tensor_layout_compile_key(v),
        _tensor_layout_compile_key(dq),
        _tensor_layout_compile_key(dk),
        _tensor_layout_compile_key(dv),
        _tensor_layout_compile_key(lse),
    )

    def convert_to_cute_tensor(t: torch.Tensor, enable_tvm_ffi: bool = True) -> cute.Tensor:
        return (
            from_dlpack(t.detach(), assumed_align=16, enable_tvm_ffi=enable_tvm_ffi)
            .mark_layout_dynamic()
            .mark_compact_shape_dynamic(mode=3, stride_order=t.dim_order(), divisibility=128)
        )

    if compile_key not in _bsa_attn_bwd_bucketed_k2q_csr.compile_cache:
        dO_t = convert_to_cute_tensor(dout)
        O_t = convert_to_cute_tensor(out)
        Q_t = convert_to_cute_tensor(q)
        K_t = convert_to_cute_tensor(k)
        V_t = convert_to_cute_tensor(v)
        dQ_t = convert_to_cute_tensor(dq)
        dK_t = convert_to_cute_tensor(dk)
        dV_t = convert_to_cute_tensor(dv)
        LSE_t = _to_cute_tensor(lse, leading_dim=2)
        bucketed_k2q_offsets_t = _to_cute_tensor(bucketed_k2q_offsets, leading_dim=3)
        bucketed_k2q_indices_t = _to_cute_tensor(bucketed_k2q_indices, leading_dim=2)
        var_bs_t = _to_cute_tensor(variable_block_sizes, leading_dim=1)
        ws_t = _to_cute_tensor(workspace, fully_dynamic=True)

        if use_paired_kv:
            bwd_kernel = MixedKvBackwardSm100(sparse_block_size, has_block_sizes, bucket_size_blocks)
        else:
            bwd_kernel = BlockSparseAttnBackwardSm100Blk64(
                sparse_block_size=sparse_block_size,
                has_block_sizes=has_block_sizes,
                force_dkv_postprocess=use_dkv_postprocess,
            )

        _bsa_attn_bwd_bucketed_k2q_csr.compile_cache[compile_key] = cute.compile(
            bwd_kernel,
            problem_shape,
            dO_t,
            O_t,
            Q_t,
            K_t,
            V_t,
            LSE_t,
            dQ_t,
            dK_t,
            dV_t,
            bucketed_k2q_offsets_t,
            bucketed_k2q_indices_t,
            var_bs_t,
            ws_t,
            softmax_scale,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            *(_to_cute_tensor(t, assumed_align=4) for t in pair_tensors),
            options="--enable-tvm-ffi",
        )

    with torch.cuda.nvtx.range("bsa_attn_bwd_bucketed_k2q_csr_kernel"):
        _bsa_attn_bwd_bucketed_k2q_csr.compile_cache[compile_key](
            problem_shape,
            dout,
            out,
            q,
            k,
            v,
            lse,
            dq,
            dk,
            dv,
            bucketed_k2q_offsets,
            bucketed_k2q_indices,
            variable_block_sizes,
            workspace,
            softmax_scale,
            current_stream,
            *pair_tensors,
        )

    return dq, dk, dv


_bsa_attn_bwd_bucketed_k2q_csr.compile_cache = {}
