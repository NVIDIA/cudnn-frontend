# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""APIBase wrappers for sparse and dense indexer backward.

Combines backend-specific CuTe-DSL kernels:

* ScoreGradSm90 or ScoreGradSm100 -- in-place score-grad precompute (kernel 1).
* IndexerBackwardSm90 or IndexerBackwardSm100 -- warp-specialized backward (kernel 2).
* DenseIndexerBackward uses the dense full-KV score-grad + GEMM factories.

In ordinary execution, a bf16 ``dIndexK`` output receives a trailing pure-torch
cast from its FP32 accumulator (kernel 3); an fp32 ``dIndexK`` buffer is the
accumulator itself. The ordinary fp32 accumulator behind a bf16 ``dIndexK`` is
carved from the caller's workspace; the SM100 kernel accumulates that
private buffer in a column-permuted layout which the same cast restores.
Deterministic execution instead uses a compile-time-selected set of
CTA-private FP32 dK planes and a fixed-order reduction that converts directly to
the requested output dtype.
``scratch_workspace_bytes()`` reports the selected policy's exact size for
``execute(..., workspace=)``; the plans own no device memory (Rule 8, R2).
"""

from __future__ import annotations

from collections import OrderedDict
import math
from numbers import Integral
import threading
from typing import Optional

import torch
import cuda.bindings.driver as cuda

from cudnn._torch_stream import contiguous_on_stream, copy_into_on_stream, device_context, record_streams
from cudnn.api_base import APIBase, TupleDict, WorkspaceCarver, ws_align
from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_requirement_error, memset_zero_async
from cudnn.tensor_adapter import canonicalize_unit_dim_strides
from cudnn.deepseek_sparse_attention.utils.runtime import (
    resolve_stream as _resolve_stream,
    torch_stream_context as _torch_stream_context,
    validate_q_causal_offsets,
)

from ._policy import (
    DEFAULT_DK_PLANES,
    INDEXER_BACKWARD_SM100_CAPABILITIES,
    deterministic_dk_producer_ctas,
    deterministic_dk_workspace_bytes,
    validate_deterministic_dk_plane_policy,
)

_CACHE_MAXSIZE = 256
_CACHE_LOCK = threading.Lock()
_TENSOR_ALIGN_BYTES = 16
_GRAD_LOSS_ALIGN_BYTES = 4


def _indexer_backward_sm100_factory():
    """Import the SM100 sparse backward kernel module lazily (Rule 7)."""
    from .indexer_backward_sm100 import indexer_backward_sm100

    return indexer_backward_sm100


def _indexer_backward_sm90_factory():
    """Import the SM90 sparse backward kernel module lazily (Rule 7)."""
    from .indexer_backward_sm90 import indexer_backward_sm90

    return indexer_backward_sm90


def _dense_indexer_backward_sm100_factory():
    """Import the SM100 dense backward kernel module lazily (Rule 7)."""
    from .dense_indexer_backward_sm100 import dense_indexer_backward_sm100

    return dense_indexer_backward_sm100


def _dense_indexer_backward_sm90_factory():
    """Import the SM90 dense backward kernel module lazily (Rule 7)."""
    from .dense_indexer_backward_sm90 import dense_indexer_backward_sm90

    return dense_indexer_backward_sm90


def _check_stored_values(tensor: torch.Tensor, name: str) -> None:
    """Reject lazy negative views and storage-free zero tensors before raw pointer launch (Rule 1)."""
    if tensor.is_neg():
        raise ValueError(f"{name} is a lazy negative view (Tensor.is_neg()); call resolve_neg() before execute()")
    if tensor._is_zerotensor():
        raise ValueError(f"{name} is a zero tensor without backing storage; pass materialized storage to execute()")


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _canonical_contiguous_stride(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [0] * len(shape)
    running = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = running
        running *= shape[i]
    return tuple(strides)


def _canonicalize_contiguous_view(tensor: torch.Tensor) -> torch.Tensor:
    """Zero-copy canonical row-major stride view for a validated contiguous tensor."""
    shape = tuple(tensor.shape)
    if tuple(tensor.stride()) == _canonical_contiguous_stride(shape):
        return tensor
    return tensor.view(-1).view(shape)


def _device_sm_count(device: torch.device) -> int:
    return int(torch.cuda.get_device_properties(device).multi_processor_count)


def _use_persistent_regime(
    capability: tuple[int, int],
    topk: int,
    total_rows: int,
    deterministic: bool,
    sm_count: Optional[int],
) -> bool:
    """Mirror IndexerBackwardSm100's persistent-grid specialization (False on SM90)."""
    if capability[0] == 9:
        return False
    if deterministic:
        return True
    return topk in (128, 256, 384, 512) and (topk == 512 or (sm_count is not None and total_rows > sm_count))


def _validate_grad_loss_tensor(grad_loss: torch.Tensor, device: torch.device) -> torch.Tensor:
    if not torch.is_tensor(grad_loss):
        raise TypeError("grad_loss must be a torch.Tensor")
    if grad_loss.numel() != 1 or grad_loss.dtype != torch.float32 or grad_loss.device != device:
        raise ValueError(f"grad_loss must be a single-element float32 tensor on {device}")
    _check_stored_values(grad_loss, "grad_loss")
    if grad_loss.data_ptr() % _GRAD_LOSS_ALIGN_BYTES != 0:
        raise ValueError(f"grad_loss must be {_GRAD_LOSS_ALIGN_BYTES}-byte aligned; got data_ptr=0x{grad_loss.data_ptr():x}")
    return grad_loss.detach().view(1)


def _validate_workspace_disjoint(workspace: torch.Tensor, required: int, owner: str, **operands: torch.Tensor) -> None:
    """Reject missing, undersized, or aliased live scratch before any operand is mutated.

    Only the ``required``-byte prefix is live scratch. This permits disjoint
    views of one allocation and avoids treating empty tensors as aliases.
    """
    WorkspaceCarver(workspace, required, owner)
    _check_stored_values(workspace, "workspace")
    workspace_begin = workspace.data_ptr()
    workspace_end = workspace_begin + required
    for name, tensor in operands.items():
        if tensor is None or tensor.numel() == 0:
            continue
        tensor_begin = tensor.data_ptr()
        tensor_end = tensor_begin + tensor.numel() * tensor.element_size()
        if workspace_begin < tensor_end and tensor_begin < workspace_end:
            raise ValueError(f"{owner} workspace must not overlap {name}")


def _validate_deterministic_workspace_disjoint(workspace: torch.Tensor, required: int, **operands: torch.Tensor) -> None:
    """Reject overlap between the live deterministic scratch and any operand."""
    _validate_workspace_disjoint(workspace, required, "deterministic IndexerBackward", **operands)


def _contiguous_input(tensor: torch.Tensor, stream) -> torch.Tensor:
    # Wrapper-surface staging on the launch stream; the original is record_stream'ed there first (R1).
    return contiguous_on_stream(tensor, stream, tensor.device)


def _contiguous_mutable(tensor: torch.Tensor, stream) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    if tensor.is_contiguous():
        return tensor, None
    return contiguous_on_stream(tensor, stream, tensor.device), tensor


def _contiguous_output(tensor: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    if tensor.is_contiguous():
        return tensor, None
    return torch.empty_like(tensor, memory_format=torch.contiguous_format), tensor


def _copy_back_if_needed(tensor: torch.Tensor, original: Optional[torch.Tensor], stream) -> None:
    if original is not None:
        copy_into_on_stream(original, tensor, stream, original.device)  # R1 staging: the destination is recorded first


def _max_from_cu_seqlens(cu_seqlens: torch.Tensor, name: str) -> int:
    if cu_seqlens is None:
        raise ValueError(f"{name} is required")
    if cu_seqlens.dtype != torch.int32 or cu_seqlens.ndim != 1 or not cu_seqlens.is_cuda:
        raise ValueError(f"{name} must be a 1D CUDA int32 tensor")
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    return int(lengths.max().item()) if lengths.numel() else 0


def _dense_shapes(
    index_q: torch.Tensor,
    weights: torch.Tensor,
    index_k: torch.Tensor,
    attn_score: torch.Tensor,
    attn_l1norm: torch.Tensor,
    index_score: torch.Tensor,
    index_lse: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
) -> tuple[bool, int, int, int, int, int, int, int]:
    is_thd_q = cu_seqlens_q is not None
    is_thd_k = cu_seqlens_k is not None
    if is_thd_q != is_thd_k:
        raise ValueError("DenseIndexerBackward THD mode requires both cu_seqlens_q and cu_seqlens_k")
    is_thd = is_thd_q

    if is_thd:
        if index_q.ndim != 3 or weights.ndim != 2 or index_k.ndim != 2:
            raise ValueError("THD dense indexer backward expects q=(T_q,H,D), w=(T_q,H), k=(T_k,D)")
        total_q, heads, head_dim = index_q.shape
        total_k, head_dim_k = index_k.shape
        if head_dim != head_dim_k:
            raise ValueError("index_q and index_k head dimensions must match")
        batch = int(cu_seqlens_q.shape[0]) - 1
        max_q = int(max_seqlen_q) if max_seqlen_q is not None else _max_from_cu_seqlens(cu_seqlens_q, "cu_seqlens_q")
        max_k = int(max_seqlen_k) if max_seqlen_k is not None else _max_from_cu_seqlens(cu_seqlens_k, "cu_seqlens_k")
        expected_score_shape = (total_q, max_k)
        expected_denom_shape = (total_q,)
        if weights.shape != (total_q, heads):
            raise ValueError(f"weights shape mismatch: expected {(total_q, heads)}, got {tuple(weights.shape)}")
        if attn_score.shape != expected_score_shape or index_score.shape != expected_score_shape:
            raise ValueError("THD dense score tensors must have shape " f"{expected_score_shape}, got {tuple(attn_score.shape)} and {tuple(index_score.shape)}")
        if attn_l1norm.shape != expected_denom_shape or index_lse.shape != expected_denom_shape:
            raise ValueError("THD dense denom tensors must have shape " f"{expected_denom_shape}, got {tuple(attn_l1norm.shape)} and {tuple(index_lse.shape)}")
        return True, batch, total_q, total_k, heads, head_dim, max_q, max_k

    if index_q.ndim != 4 or weights.ndim != 3 or index_k.ndim != 3:
        raise ValueError("BSHD dense indexer backward expects q=(B,S_q,H,D), w=(B,S_q,H), k=(B,S_k,D)")
    batch, seqlen_q, heads, head_dim = index_q.shape
    batch_k, seqlen_k, head_dim_k = index_k.shape
    if batch != batch_k or head_dim != head_dim_k:
        raise ValueError("index_q and index_k batch/head dimensions must match")
    if weights.shape != (batch, seqlen_q, heads):
        raise ValueError(f"weights shape mismatch: expected {(batch, seqlen_q, heads)}, got {tuple(weights.shape)}")
    expected_score_shape = (batch, seqlen_q, seqlen_k)
    expected_denom_shape = (batch, seqlen_q)
    if attn_score.shape != expected_score_shape or index_score.shape != expected_score_shape:
        raise ValueError("BSHD dense score tensors must have shape " f"{expected_score_shape}, got {tuple(attn_score.shape)} and {tuple(index_score.shape)}")
    if attn_l1norm.shape != expected_denom_shape or index_lse.shape != expected_denom_shape:
        raise ValueError("BSHD dense denom tensors must have shape " f"{expected_denom_shape}, got {tuple(attn_l1norm.shape)} and {tuple(index_lse.shape)}")
    return False, batch, batch * seqlen_q, batch * seqlen_k, heads, head_dim, seqlen_q, seqlen_k


def _check_execute_signature(wrapper_name: str, *entries) -> None:
    """Validate runtime tensors against the descriptors captured at plan-build
    time, before any kernel launch.

    Each entry is ``(tensor, descriptor, name)``. Guards against reusing a
    directly-built/exported plan with a tensor whose dtype, shape, or
    stride/layout differs from what it was compiled for — kernel 1 overwrites
    ``attn_score`` in place, so a mismatch must raise *before* the pipeline
    starts (no fail-dirty).
    """
    for tensor, desc, name in entries:
        if desc is None:
            continue
        if tensor.dtype != desc.dtype:
            raise ValueError(
                f"{name} dtype mismatch: this plan was compiled for {desc.dtype}, got {tensor.dtype}. Build a new plan (or use {wrapper_name}) for a different signature."
            )
        tensor_shape = tuple(tensor.shape)
        desc_shape = tuple(desc.shape)
        if tensor_shape != desc_shape:
            raise ValueError(f"{name} shape mismatch: this plan was compiled for {desc_shape}, got {tensor_shape}.")
        # Compare layouts with the same unit-dim canonicalization the framework
        # uses for compile-equality (extent-1 dims carry an unobservable stride):
        # the compiled kernel bakes in the sample stride/layout.
        tensor_stride = tuple(tensor.stride())
        if tensor_stride != tuple(desc.stride) and canonicalize_unit_dim_strides(tensor_shape, tensor_stride) != canonicalize_unit_dim_strides(
            desc_shape, tuple(desc.stride)
        ):
            raise ValueError(f"{name} stride/layout mismatch: this plan was compiled for stride {tuple(desc.stride)}, got {tensor_stride}.")


class IndexerBackward(APIBase):
    """End-to-end indexer backward (staged pipeline).

    Given the forward-computed ``AttnScore`` (target distribution) and
    ``IndexScore`` (predict distribution) along with the sparse top-K indices,
    produces the gradients ``d_index_q``, ``d_weights``, ``d_index_k``.

    ``grad_scale = loss_coeff / (B * S_q)`` is a runtime scalar passed at
    ``execute`` time alongside ``grad_loss`` — the kernel consumes both as
    multiplicative factors inside the score-grad precompute. Neither is
    part of the compile cache, so changing them across iterations reuses
    the same compiled kernel.

    Staged pipeline that ``execute`` runs, in order:

    1. Runtime validation of all tensors against this plan's compiled
       specialization (dtype, device, positive ``(B, S_q, S_k)`` extents,
       fixed ``(H, D, topk)``, cross-tensor shapes, contiguity, 16-byte
       pointer alignment, stored-value guards, and—for SM100-family
       non-deterministic ``topk in {128, 256, 384}``—the persistent-grid
       regime), *before* any kernel launch — kernel 1 overwrites
       ``attn_score`` in place, so a mismatched reuse must raise here to avoid
       a fail-dirty.
    2. Kernel 1 — in-place score-grad precompute (overwrites ``attn_score``
       with ``grad_signal`` and reads ``index_score`` without modifying it).
    3. fp32 dK accumulator zero-init — on SM100 ordinary execution folds this
       clear into kernel 1, so the atomic-add epilogue starts from zero without
       a separate launch; SM90 issues a memset on the launch stream before
       kernel 1. An fp32 ``d_index_k`` buffer is the target directly; a bf16
       ``d_index_k`` buffer instead accumulates into a ``B * S_k * D`` fp32
       view carved from the caller's ``workspace`` and receives a trailing cast
       (kernel 3; on SM100 the private accumulator is column-permuted and the
       cast restores the natural order). ``scratch_workspace_bytes(batch, seqlen_k)``
       is the size to allocate (omitting both arguments returns the
       construction-time sample size); ``execute`` raises ``ValueError`` when
       required scratch is missing, undersized, or aliases an operand, before
       ``attn_score`` is touched.
    4. Kernel 2 — warp-specialized backward GEMM producing the gradients.

    A compiled plan can be reused across runtime ``(B, S_q, S_k)`` shapes that
    share its compiled specialization (same device, dtypes, ``H``, ``D``,
    ``topk``, ``sm_scale``, ``block_I``, ``topk_indices_global``,
    ``deterministic``, ``deterministic_dk_planes``, and SM100 non-deterministic
    ``topk in {128, 256, 384}`` persistent-grid regime ``B * S_q > sm_count``).

    On SM100, and in deterministic mode on SM90, the kernel accepts compact H32
    inputs and outputs. It executes an M64 tile internally: TMA
    zero-fills the out-of-bounds Q rows, the kernel zero-fills the matching
    weights, and stores are clipped to the caller's H32 tensors. No caller-side
    H32→H64 padding or output slicing is required.

    ``deterministic=True`` is an SM90/SM100/SM103/SM107 request-or-fail policy for
    H=32 or H=64, D=128,
    block_I=128, and 128-multiple top-k in [128, 2048]. It allocates one
    CTA-private FP32 dK plane for each of up to ``deterministic_dk_planes``
    fixed producers. SM90 submits bounded one-row waves; SM100-family kernels
    use fixed grid-stride row ownership.
    The plane count is a compile-time specialization selected from
    ``{96, 128, 148}`` (default 96). A final kernel folds the planes in CTA
    order.
    dQ/dW remain single-writer. The deterministic scratch is
    ``deterministic_dk_planes * B * S_k * D * 4`` bytes,
    independent of output dtype. Its live byte range must not overlap any input
    or output and is validated before the scratch is cleared. As with a top-k
    result, valid indices within each query row must be unique; duplicate
    scatter targets inside one row are outside the deterministic contract. A
    warmed plan with caller-owned outputs and scratch is CUDA Graph compatible.

    The plan owns no device memory; executions that share one workspace buffer
    must not overlap on the device (``indexer_backward_wrapper`` allocates a
    fresh one per call). The workspace must live on ``index_q.device``.
    """

    def __init__(
        self,
        sample_index_q: torch.Tensor,  # (B, S_q, H, D) BF16
        sample_weights: torch.Tensor,  # (B, S_q, H) BF16
        sample_index_k: torch.Tensor,  # (B, S_k, D) BF16
        sample_d_index_q: torch.Tensor,  # (B, S_q, H, D); same shape/dtype as index_q (bf16)
        sample_d_weights: torch.Tensor,  # (B, S_q, H); bf16 (the kernel's dW store rounds to bf16)
        sample_d_index_k: torch.Tensor,  # (B, S_k, D); bf16 or fp32 (both arches; fp32 receives the fp32 accumulator directly)
        sample_attn_score: torch.Tensor,  # (B, S_q, topk) FP32 — target
        sample_index_score: torch.Tensor,  # (B, S_q, topk) FP32 — predict
        sample_topk_indices: torch.Tensor,  # (B, S_q, topk) INT32
        sm_scale: float = 1.0,
        block_I: int = 128,
        topk_indices_global: bool = False,
        *,
        deterministic: bool = False,
        deterministic_dk_planes: int = DEFAULT_DK_PLANES,
    ):
        """Capture a shape-specialized plan and its execution policy.

        ``deterministic`` and ``deterministic_dk_planes`` are keyword-only: the
        slot after ``topk_indices_global`` used to hold the removed ``backend``
        selector, and a stale positional caller must fail loudly instead of
        binding its backend string to ``deterministic``.
        """
        super().__init__()
        self.iq_desc = self._make_tensor_desc(sample_index_q, name="sample_index_q")
        self.w_desc = self._make_tensor_desc(sample_weights, name="sample_weights")
        self.ik_desc = self._make_tensor_desc(sample_index_k, name="sample_index_k")
        self.diq_desc = self._make_tensor_desc(sample_d_index_q, name="sample_d_index_q")
        self.dw_desc = self._make_tensor_desc(sample_d_weights, name="sample_d_weights")
        self.dik_desc = self._make_tensor_desc(sample_d_index_k, name="sample_d_index_k")
        self.attn_desc = self._make_tensor_desc(sample_attn_score, name="sample_attn_score")
        self.idx_score_desc = self._make_tensor_desc(sample_index_score, name="sample_index_score")
        self.topk_desc = self._make_tensor_desc(sample_topk_indices, name="sample_topk_indices")

        # Validate ranks explicitly before deriving the plan dimensions below,
        # so a wrong-rank tensor surfaces as a clean ValueError instead of a
        # cryptic tuple-unpack/indexing error. The remaining tensors' ranks are
        # covered by the semantic shape validation in ``check_support``
        # (``_validate_plan_shapes_and_layout``).
        if sample_index_q.ndim != 4:
            raise ValueError(f"IndexerBackward sample_index_q must be 4D (B, S_q, H, D), got {sample_index_q.ndim}D shape {tuple(sample_index_q.shape)}")
        if sample_index_k.ndim != 3:
            raise ValueError(f"IndexerBackward sample_index_k must be 3D (B, S_k, D), got {sample_index_k.ndim}D shape {tuple(sample_index_k.shape)}")
        if sample_topk_indices.ndim != 3:
            raise ValueError(
                f"IndexerBackward sample_topk_indices must be 3D (B, S_q, topk), got {sample_topk_indices.ndim}D shape {tuple(sample_topk_indices.shape)}"
            )

        b, s_q, h, d = sample_index_q.shape
        s_k = sample_index_k.shape[1]
        topk = sample_topk_indices.shape[-1]
        self.batch = b
        self.seqlen = s_q
        self.seqlen_k = s_k
        self.heads = h
        self.head_dim = d
        self.topk = topk
        self.sm_scale = float(sm_scale)
        self.block_I = int(block_I)
        self.topk_indices_global = bool(topk_indices_global)
        self.deterministic = bool(deterministic)
        self.deterministic_dk_planes = validate_deterministic_dk_plane_policy(self.deterministic, deterministic_dk_planes)
        self._plan_layout_validated = False
        self._device_cap: Optional[tuple[int, int]] = None
        self._sm_count: Optional[int] = None
        self._use_persistent: Optional[bool] = None

    def _validate_plan_shapes_and_layout(self) -> None:
        """Semantic shape + layout validation of the plan's tensor descriptors.

        Runs before kernel 1 overwrites ``attn_score`` in place. Enforces:

          index_q      (B, S_q, H, D)      weights   (B, S_q, H)
          index_k      (B, S_k, D)         d_index_q == index_q.shape
          d_weights   == weights.shape     d_index_k == index_k.shape
          attn_score / index_score / topk_indices == (B, S_q, topk)

        Non-compact (non-contiguous) layouts are also rejected here: the SM100
        kernel flattens ``index_k`` / ``d_index_k`` to ``(B*S_k, D)`` with a
        hard-coded ``(D, 1)`` stride and the backend GEMM/score-grad caches do
        not key the layout, so a consistently non-contiguous plan would be
        addressed as if it were compact.
        """
        b, s_q, h, d = self.batch, self.seqlen, self.heads, self.head_dim
        s_k, topk = self.seqlen_k, self.topk
        if b <= 0 or s_q <= 0 or s_k <= 0:
            raise ValueError(f"IndexerBackward requires positive (B, S_q, S_k), got ({b}, {s_q}, {s_k})")
        q_shape = (b, s_q, h, d)
        w_shape = (b, s_q, h)
        k_shape = (b, s_k, d)
        score_shape = (b, s_q, topk)

        def _require_shape(desc, name, expected):
            actual = tuple(desc.shape)
            if actual != tuple(expected):
                raise ValueError(f"IndexerBackward {name} shape mismatch: expected {tuple(expected)}, got {actual}")

        checks = (
            (self.iq_desc, "index_q", q_shape),
            (self.w_desc, "weights", w_shape),
            (self.ik_desc, "index_k", k_shape),
            (self.diq_desc, "d_index_q", q_shape),
            (self.dw_desc, "d_weights", w_shape),
            (self.dik_desc, "d_index_k", k_shape),
            (self.attn_desc, "attn_score", score_shape),
            (self.idx_score_desc, "index_score", score_shape),
            (self.topk_desc, "topk_indices", score_shape),
        )
        for desc, name, expected in checks:
            _require_shape(desc, name, expected)
        for desc, name, _ in checks:
            if not desc.is_contiguous():
                raise ValueError(
                    f"IndexerBackward requires contiguous (compact row-major) tensors; {name} has shape "
                    f"{tuple(desc.shape)} with non-compact stride {tuple(desc.stride)}. The kernel addresses "
                    "index_k/d_index_k with a hard-coded compact (D, 1) stride and the backend caches do not key the layout."
                )

        self._plan_layout_validated = True

    def check_support(self) -> bool:
        """Validate the common tensor contract and kernel envelope."""
        if self.deterministic:
            deterministic_dk_producer_ctas(self.batch * self.seqlen, self.deterministic_dk_planes)
        self._value_error_if(
            self.iq_desc.device.type != "cuda",
            f"IndexerBackward requires CUDA tensors, got index_q on {self.iq_desc.device}",
        )
        all_descs = (
            ("index_q", self.iq_desc),
            ("weights", self.w_desc),
            ("index_k", self.ik_desc),
            ("d_index_q", self.diq_desc),
            ("d_weights", self.dw_desc),
            ("d_index_k", self.dik_desc),
            ("attn_score", self.attn_desc),
            ("index_score", self.idx_score_desc),
            ("topk_indices", self.topk_desc),
        )
        prefix = "deterministic IndexerBackward" if self.deterministic else "IndexerBackward"
        for name, desc in all_descs:
            self._value_error_if(
                desc.device != self.iq_desc.device,
                f"{prefix} requires all tensors on one device: {name} is on {desc.device}, index_q on {self.iq_desc.device}",
            )
        capability = tuple(torch.cuda.get_device_capability(self.iq_desc.device))
        major, _ = capability
        self._value_error_if(
            self.deterministic and major != 9 and capability not in INDEXER_BACKWARD_SM100_CAPABILITIES,
            f"deterministic IndexerBackward requires SM90 or capability in {INDEXER_BACKWARD_SM100_CAPABILITIES}, found {capability}",
        )
        # The SM100 kernel is a TCGEN05/TMEM design; admit only the SM100-family
        # devices it is validated on rather than every major >= 10.
        self._runtime_error_if(
            major != 9 and capability not in INDEXER_BACKWARD_SM100_CAPABILITIES,
            f"IndexerBackward requires SM90 or capability in {INDEXER_BACKWARD_SM100_CAPABILITIES}, found {capability}",
        )
        # Rule 7: decline a CuTe DSL below the runtime floor, or one without the
        # sm_107a target on SM107, by version here, before kernel 1 touches
        # attn_score and before any kernel module is imported.
        dsl_error = cutedsl_requirement_error("IndexerBackward") or cutedsl_arch_requirement_error(capability)
        self._runtime_error_if(dsl_error is not None, dsl_error)
        if major == 9:
            # The deterministic Hopper kernel can stage a compact H32 input in its M64 tile.
            self._value_error_if(
                self.heads != 64 and not (self.deterministic and self.heads == 32),
                f"SM90 IndexerBackward requires H=64 or deterministic H=32, got H={self.heads}",
            )
        else:
            # TCGEN05 takes M in {64, 128}; H128 exceeds the SMEM budget, so
            # only H64 and the compact H32 (zero-padded to M64) are served.
            self._value_error_if(
                self.heads not in (32, 64),
                f"SM100 IndexerBackward requires H=32 or H=64, got H={self.heads}",
            )
        # The reduce warpgroup's TMEM fragment map and dK scratch layouts
        # cover exactly 128 columns.
        self._value_error_if(
            self.head_dim != 128,
            f"IndexerBackward requires D=128, got D={self.head_dim}",
        )
        # The TMEM S/dK tiles and the SM90 staging buffers are sized for
        # 128-wide top-k blocks, and the kernels iterate whole blocks only.
        self._value_error_if(
            self.block_I != 128,
            f"IndexerBackward requires block_I=128, got block_I={self.block_I}",
        )
        self._value_error_if(
            self.topk <= 0 or self.topk % self.block_I != 0,
            f"IndexerBackward requires a positive top-k that is a multiple of block_I={self.block_I}, got topk={self.topk}",
        )
        # The relu gate reads the scaled score, which matches the forward's
        # ``sm_scale * sum(relu(q.k) * w)`` only for a positive scale.
        self._value_error_if(
            not (math.isfinite(self.sm_scale) and self.sm_scale > 0.0),
            f"IndexerBackward requires a finite sm_scale > 0, got sm_scale={self.sm_scale}",
        )
        if self.deterministic:
            self._value_error_if(
                self.topk > 2048,
                f"deterministic IndexerBackward requires topk <= 2048, got topk={self.topk}",
            )
        self._check_dtype(self.iq_desc, torch.bfloat16, name="index_q")
        self._check_dtype(self.w_desc, torch.bfloat16, name="weights")
        self._check_dtype(self.ik_desc, torch.bfloat16, name="index_k")
        self._check_dtype(self.attn_desc, torch.float32, name="attn_score")
        self._check_dtype(self.idx_score_desc, torch.float32, name="index_score")
        self._check_dtype(self.topk_desc, torch.int32, name="topk_indices")
        # Output-dtype contract, validated here — before compile()/execute(),
        # i.e. before kernel 1 overwrites ``attn_score`` (``index_score`` is
        # read-only; no fail-dirty on a bad output dtype). ``d_index_q`` is
        # bf16-only (TMA store of the input dtype). ``d_index_k`` accepts bf16 or fp32 on both
        # arches (the GEMM accumulates dK in fp32; a bf16 buffer gets a
        # trailing cast). ``d_weights`` is bf16-only: the kernel's dW store
        # rounds the fp32 accumulator to bf16, so an fp32 buffer cannot be
        # produced faithfully and is rejected rather than silently filled with
        # bf16-precision values.
        self._check_dtype(self.diq_desc, torch.bfloat16, name="d_index_q")
        self._check_dtype(
            self.dw_desc,
            torch.bfloat16,
            name="d_weights",
            extra_error_msg="the kernel's dW store rounds to bf16; fp32 output is not supported",
        )
        self._check_dtype(
            self.dik_desc,
            [torch.bfloat16, torch.float32],
            name="d_index_k",
            extra_error_msg="fp32 buffers receive the fp32 accumulator directly",
        )
        # Semantic shape relationships + compact-layout requirement, validated
        # here (before compile()/execute(), i.e. before kernel 1 overwrites
        # ``attn_score``). Guards a directly-built / first-call plan whose output
        # or score shapes are inconsistent, or whose layout is non-compact.
        self._validate_plan_shapes_and_layout()
        sm_count = None if major == 9 or self.deterministic or self.topk not in (128, 256, 384) else _device_sm_count(self.iq_desc.device)
        self._device_cap = capability
        self._sm_count = sm_count
        self._use_persistent = _use_persistent_regime(capability, self.topk, self.batch * self.seqlen, self.deterministic, sm_count)
        self._is_supported = True
        return True

    def compile(self) -> None:
        """Compile the kernels on the sample tensors' CUDA device."""
        self._ensure_support_checked()
        if self._compiled_kernel is not None:
            return
        # The build happens here, not on the first execute: ``precompile``
        # compiles every kernel the plan launches from fake operands (R11), so
        # a compile failure can never surface after kernel 1 has overwritten
        # ``attn_score``. ``grad_scale`` and ``sm_scale`` stay runtime
        # arguments. Both ordinary and deterministic plans build under the
        # plan's declared device (Rule 4 & Rule 5).
        if not self._plan_layout_validated:
            self._validate_plan_shapes_and_layout()
        capability = tuple(torch.cuda.get_device_capability(self.iq_desc.device))
        major, _ = capability
        if self._use_persistent is None:
            sm_count = None if major == 9 or self.deterministic or self.topk not in (128, 256, 384) else _device_sm_count(self.iq_desc.device)
            self._device_cap = capability
            self._sm_count = sm_count
            self._use_persistent = _use_persistent_regime(capability, self.topk, self.batch * self.seqlen, self.deterministic, sm_count)
        kernel_factory = _indexer_backward_sm90_factory() if major == 9 else _indexer_backward_sm100_factory()
        extra = {"deterministic": True, "deterministic_dk_planes": self.deterministic_dk_planes} if self.deterministic else {}
        with device_context(self.iq_desc.device):
            self._compiled_kernel = kernel_factory(
                self.batch,
                self.seqlen,
                self.seqlen_k,
                self.heads,
                self.head_dim,
                self.topk,
                sm_scale=self.sm_scale,
                block_I=self.block_I,
                topk_indices_global=self.topk_indices_global,
                **extra,
            )
            self._compiled_kernel.precompile(self.dik_desc.dtype)

    def scratch_workspace_bytes(self, batch: Optional[int] = None, seqlen_k: Optional[int] = None) -> int:
        """Return caller-owned scratch bytes for the selected dK policy.

        Defaults to the construction-time sample extents ``(self.batch, self.seqlen_k)``
        when omitted; pass runtime ``(batch, seqlen_k)`` to size scratch for another
        shape sharing this plan's compiled specialization. Deterministic execution
        uses ``deterministic_dk_planes`` dense FP32 CTA planes regardless of output
        dtype; ordinary execution needs one dense accumulator only for a bf16
        ``d_index_k``.
        """
        resolved_batch = self.batch if batch is None else _validate_positive_int(batch, "batch")
        resolved_seqlen_k = self.seqlen_k if seqlen_k is None else _validate_positive_int(seqlen_k, "seqlen_k")
        if self.deterministic:
            return deterministic_dk_workspace_bytes(resolved_batch, resolved_seqlen_k, self.head_dim, self.deterministic_dk_planes)
        return 0 if self.dik_desc.dtype == torch.float32 else ws_align(resolved_batch * resolved_seqlen_k * self.head_dim * 4)

    def _validate_runtime_tensors(
        self,
        index_q: torch.Tensor,
        weights: torch.Tensor,
        index_k: torch.Tensor,
        d_index_q: torch.Tensor,
        d_weights: torch.Tensor,
        d_index_k: torch.Tensor,
        attn_score: torch.Tensor,
        index_score: torch.Tensor,
        topk_indices: torch.Tensor,
    ):
        """Validate runtime tensors against this plan's compiled specialization."""
        device = self.iq_desc.device
        for tensor, name, expected_ndim in (
            (index_q, "index_q", 4),
            (weights, "weights", 3),
            (index_k, "index_k", 3),
            (d_index_q, "d_index_q", 4),
            (d_weights, "d_weights", 3),
            (d_index_k, "d_index_k", 3),
            (attn_score, "attn_score", 3),
            (index_score, "index_score", 3),
            (topk_indices, "topk_indices", 3),
        ):
            if tensor is None:
                raise ValueError(f"IndexerBackward {name} is required")
            if tensor.ndim != expected_ndim:
                raise ValueError(f"IndexerBackward {name} must be {expected_ndim}D, got {tensor.ndim}D shape {tuple(tensor.shape)}")

        b, s_q, h, d = (int(x) for x in index_q.shape)
        s_k = int(index_k.shape[1])
        topk = int(topk_indices.shape[-1])
        if self.deterministic:
            deterministic_dk_producer_ctas(b * s_q, self.deterministic_dk_planes)
        elif b <= 0 or s_q <= 0:
            raise ValueError(f"IndexerBackward requires positive (B, S_q), got ({b}, {s_q})")
        if s_k <= 0:
            raise ValueError(f"IndexerBackward requires positive S_k, got {s_k}")
        if h != self.heads:
            raise ValueError(f"IndexerBackward heads mismatch: this plan was compiled for H={self.heads}, got {h}")
        if d != self.head_dim:
            raise ValueError(f"IndexerBackward head_dim mismatch: this plan was compiled for D={self.head_dim}, got {d}")
        if topk != self.topk:
            raise ValueError(f"IndexerBackward topk mismatch: this plan was compiled for topk={self.topk}, got {topk}")

        q_shape = (b, s_q, h, d)
        w_shape = (b, s_q, h)
        k_shape = (b, s_k, d)
        score_shape = (b, s_q, topk)

        entries = (
            (index_q, self.iq_desc, "index_q", q_shape),
            (weights, self.w_desc, "weights", w_shape),
            (index_k, self.ik_desc, "index_k", k_shape),
            (d_index_q, self.diq_desc, "d_index_q", q_shape),
            (d_weights, self.dw_desc, "d_weights", w_shape),
            (d_index_k, self.dik_desc, "d_index_k", k_shape),
            (attn_score, self.attn_desc, "attn_score", score_shape),
            (index_score, self.idx_score_desc, "index_score", score_shape),
            (topk_indices, self.topk_desc, "topk_indices", score_shape),
        )
        canonical = []
        for tensor, desc, name, expected_shape in entries:
            if tensor.dtype != desc.dtype:
                raise ValueError(
                    f"{name} dtype mismatch: this plan was compiled for {desc.dtype}, got {tensor.dtype}. "
                    "Build a new plan (or use indexer_backward_wrapper) for a different signature."
                )
            if tensor.device != device:
                raise ValueError(f"{name} must be on {device}, got {tensor.device}")
            actual_shape = tuple(tensor.shape)
            if actual_shape != expected_shape:
                raise ValueError(f"{name} shape mismatch: expected {expected_shape}, got {actual_shape}.")
            if not tensor.is_contiguous():
                raise ValueError(
                    f"{name} stride/layout mismatch: IndexerBackward requires contiguous tensors, "
                    f"got shape {actual_shape} with stride {tuple(tensor.stride())}."
                )
            _check_stored_values(tensor, name)
            if tensor.data_ptr() % _TENSOR_ALIGN_BYTES != 0:
                raise ValueError(f"{name} must be {_TENSOR_ALIGN_BYTES}-byte aligned; got data_ptr=0x{tensor.data_ptr():x}")
            canonical.append(_canonicalize_contiguous_view(tensor))

        if self._use_persistent is not None:
            runtime_use_persistent = _use_persistent_regime(self._device_cap, self.topk, b * s_q, self.deterministic, self._sm_count)
            if runtime_use_persistent != self._use_persistent:
                raise ValueError(
                    f"IndexerBackward shape (B={b}, S_q={s_q}) has use_persistent={runtime_use_persistent}, "
                    f"but this plan was compiled with use_persistent={self._use_persistent}"
                )

        return (b, s_q, s_k, *canonical)

    def execute(
        self,
        index_q: torch.Tensor,
        weights: torch.Tensor,
        index_k: torch.Tensor,
        d_index_q: torch.Tensor,
        d_weights: torch.Tensor,
        d_index_k: torch.Tensor,
        attn_score: torch.Tensor,
        index_score: torch.Tensor,
        topk_indices: torch.Tensor,
        grad_loss: torch.Tensor,
        loss_coeff: float = 1.0,
        current_stream: Optional[cuda.CUstream] = None,
        workspace: Optional[torch.Tensor] = None,
    ) -> None:
        """Run a compiled plan using caller-owned tensors and scratch.

        This method allocates no device storage and revalidates runtime tensors
        against this plan's compiled specialization before launching. Runtime
        ``(B, S_q, S_k)`` may vary as long as the compiled specialization matches
        (including SM100 non-deterministic ``topk in {128, 256, 384}``
        ``B * S_q > sm_count``). It overwrites ``attn_score`` with the score
        gradient and preserves ``index_score``. ``workspace`` must cover
        ``scratch_workspace_bytes(B, S_k)`` and its live prefix must be disjoint
        from every operand. A warmed plan with stable outputs and workspace is
        safe to capture and replay on ``current_stream``.
        """
        self._logger.debug("Entering execute")
        # Stage 1: runtime validation against the compiled specialization BEFORE
        # any kernel launch — kernel 1 overwrites ``attn_score`` in place, so
        # any mismatch must raise here (no fail-dirty).
        if not self._plan_layout_validated:
            self._validate_plan_shapes_and_layout()
        (
            b,
            s_q,
            s_k,
            index_q,
            weights,
            index_k,
            d_index_q,
            d_weights,
            d_index_k,
            attn_score,
            index_score,
            topk_indices,
        ) = self._validate_runtime_tensors(
            index_q,
            weights,
            index_k,
            d_index_q,
            d_weights,
            d_index_k,
            attn_score,
            index_score,
            topk_indices,
        )
        device = self.iq_desc.device
        grad_loss_tensor = _validate_grad_loss_tensor(grad_loss, device)
        required = self.scratch_workspace_bytes(b, s_k)
        if workspace is not None:
            if not torch.is_tensor(workspace):
                raise TypeError(f"IndexerBackward workspace must be a torch.Tensor; got {type(workspace).__name__}")
            if workspace.device != device:
                raise ValueError(f"IndexerBackward workspace must be on index_q's device {device}, got {workspace.device}")
            _check_stored_values(workspace, "workspace")
        if self.deterministic:
            _validate_deterministic_workspace_disjoint(
                workspace,
                required,
                index_q=index_q,
                weights=weights,
                index_k=index_k,
                d_index_q=d_index_q,
                d_weights=d_weights,
                d_index_k=d_index_k,
                attn_score=attn_score,
                index_score=index_score,
                topk_indices=topk_indices,
                grad_loss=grad_loss_tensor,
            )
        elif required:
            _validate_workspace_disjoint(
                workspace,
                required,
                "IndexerBackward",
                index_q=index_q,
                weights=weights,
                index_k=index_k,
                d_index_q=d_index_q,
                d_weights=d_weights,
                d_index_k=d_index_k,
                attn_score=attn_score,
                index_score=index_score,
                topk_indices=topk_indices,
                grad_loss=grad_loss_tensor,
            )
        if self._compiled_kernel is None:
            raise RuntimeError("IndexerBackward.compile() must be called before execute()")
        # ``grad_scale`` is forwarded as a runtime ``Float32`` arg using the
        # runtime row count ``B * S_q``.
        grad_scale = float(loss_coeff) / (int(b) * int(s_q))
        with device_context(device):
            self._compiled_kernel(
                index_q,
                weights,
                index_k,
                d_index_q,
                d_weights,
                d_index_k,
                attn_score,
                index_score,
                topk_indices,
                grad_loss_tensor,
                grad_scale,
                current_stream,
                workspace=workspace,
            )
        record_streams(
            (index_q, weights, index_k, d_index_q, d_weights, d_index_k, attn_score, index_score, topk_indices, grad_loss_tensor, workspace),
            current_stream,
            device,
        )


class DenseIndexerBackward(APIBase):
    """Dense full-KV indexer backward.

    Consumes raw dense attention/indexer score tensors and their denominators,
    computes the dense KL score gradient, then runs the indexer GEMM backward
    to produce ``d_index_q``, ``d_weights``, and ``d_index_k``.

    The dK epilogue reduce-adds into an fp32 target zeroed on the launch
    stream: an fp32 ``d_index_k`` in place, a bf16 ``d_index_k`` through an
    fp32 accumulator carved from the caller's ``workspace``
    (``scratch_workspace_bytes()``; ``execute(..., workspace=)``) followed by
    a trailing cast. ``execute`` raises ``ValueError`` when the workspace is
    required and absent, before any buffer is mutated.
    """

    def __init__(
        self,
        sample_index_q: torch.Tensor,
        sample_weights: torch.Tensor,
        sample_index_k: torch.Tensor,
        sample_d_index_q: torch.Tensor,
        sample_d_weights: torch.Tensor,
        sample_d_index_k: torch.Tensor,
        sample_attn_score: torch.Tensor,
        sample_attn_l1norm: torch.Tensor,
        sample_index_score: torch.Tensor,
        sample_index_lse: torch.Tensor,
        sm_scale: float = 1.0,
        block_I: int = 128,
        ratio: int = 1,
        is_thd: bool = False,
        batch: Optional[int] = None,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_k: Optional[int] = None,
        has_q_causal_offsets: bool = False,
    ):
        super().__init__()
        self.iq_desc = self._make_tensor_desc(sample_index_q, name="sample_index_q")
        self.w_desc = self._make_tensor_desc(sample_weights, name="sample_weights")
        self.ik_desc = self._make_tensor_desc(sample_index_k, name="sample_index_k")
        self.diq_desc = self._make_tensor_desc(sample_d_index_q, name="sample_d_index_q")
        self.dw_desc = self._make_tensor_desc(sample_d_weights, name="sample_d_weights")
        self.dik_desc = self._make_tensor_desc(sample_d_index_k, name="sample_d_index_k")
        self.attn_desc = self._make_tensor_desc(sample_attn_score, name="sample_attn_score")
        self.attn_denom_desc = self._make_tensor_desc(sample_attn_l1norm, name="sample_attn_l1norm")
        self.idx_score_desc = self._make_tensor_desc(sample_index_score, name="sample_index_score")
        self.idx_lse_desc = self._make_tensor_desc(sample_index_lse, name="sample_index_lse")

        self.sm_scale = float(sm_scale)
        self.block_I = int(block_I)
        self.ratio = int(ratio)
        self.is_thd = bool(is_thd)
        self.has_q_causal_offsets = bool(has_q_causal_offsets)

        if self.is_thd:
            total_q, heads, head_dim = sample_index_q.shape
            total_k = sample_index_k.shape[0]
            if batch is None or max_seqlen_q is None or max_seqlen_k is None:
                raise ValueError("THD dense indexer backward requires batch and max_seqlen_q/k")
            self.batch = int(batch)
            self.normalization_tokens = int(total_q)
            self.total_k = int(total_k)
            self.max_seqlen_q = int(max_seqlen_q)
            self.max_seqlen_k = int(max_seqlen_k)
        else:
            b, seqlen_q, heads, head_dim = sample_index_q.shape
            self.batch = int(b)
            self.normalization_tokens = int(b * seqlen_q)
            self.total_k = int(b * sample_index_k.shape[1])
            self.max_seqlen_q = int(seqlen_q)
            self.max_seqlen_k = int(sample_index_k.shape[1])
        self.heads = int(heads)
        self.head_dim = int(head_dim)

    def check_support(self) -> bool:
        capability = torch.cuda.get_device_capability()
        major, _ = capability
        # Same admission as IndexerBackward: SM90 and the SM100-family devices
        # the dense kernel is validated on, not every tcgen05 part.
        self._runtime_error_if(
            major != 9 and capability not in INDEXER_BACKWARD_SM100_CAPABILITIES,
            f"DenseIndexerBackward requires SM90 or capability in {INDEXER_BACKWARD_SM100_CAPABILITIES}, found {capability}",
        )
        # Rule 7: decline a CuTe DSL below the runtime floor, or one without the
        # sm_107a target on SM107, by version before any score buffer moves.
        dsl_error = cutedsl_requirement_error("DenseIndexerBackward") or cutedsl_arch_requirement_error(capability)
        self._runtime_error_if(dsl_error is not None, dsl_error)
        self._check_dtype(self.iq_desc, torch.bfloat16, name="index_q")
        self._check_dtype(self.w_desc, torch.bfloat16, name="weights")
        self._check_dtype(self.ik_desc, torch.bfloat16, name="index_k")
        self._check_dtype(self.diq_desc, torch.bfloat16, name="d_index_q")
        self._check_dtype(self.dw_desc, torch.bfloat16, name="d_weights")
        self._check_dtype(self.dik_desc, [torch.bfloat16, torch.float32], name="d_index_k")
        self._check_dtype(self.attn_desc, torch.float32, name="attn_score")
        self._check_dtype(self.attn_denom_desc, torch.float32, name="attn_l1norm")
        self._check_dtype(self.idx_score_desc, torch.float32, name="index_score")
        self._check_dtype(self.idx_lse_desc, torch.float32, name="index_lse")
        if major == 9:
            # Only the D128 x I128 tile is validated on SM90.
            self._value_error_if(
                self.head_dim != 128 or self.block_I != 128,
                f"SM90 DenseIndexerBackward requires D=128 and block_I=128, got D={self.head_dim}, block_I={self.block_I}",
            )
        else:
            # TCGEN05 takes M in {64, 128} (block_I is the dK GEMM's M); D64
            # and block_I=64 run through the kernel's coordinate-store paths.
            self._value_error_if(
                self.head_dim not in (64, 128),
                f"SM100 DenseIndexerBackward requires D in (64, 128), got D={self.head_dim}",
            )
            self._value_error_if(
                self.block_I not in (64, 128),
                f"SM100 DenseIndexerBackward requires block_I in (64, 128), got block_I={self.block_I}",
            )
        self._value_error_if(self.ratio < 1, f"ratio must be >= 1, got {self.ratio}")
        # Both dense kernels use the head count as the MMA M and are built for
        # H64 only (SM100: H96 is no legal TCGEN05 M, H128 exceeds the launch
        # resources; SM90: WGMMA M is 64).
        self._value_error_if(self.heads != 64, f"DenseIndexerBackward requires heads == 64, got {self.heads}")
        # Cross-tensor shape contract (the wrapper's ``_dense_shapes``, restated on the
        # descriptors): a directly built plan may pair tensors that each match their own
        # descriptor yet disagree with each other, and the kernel sizes its grid and the
        # dK store from index_q / index_k, not from the gradient buffers -- a smaller
        # d_index_k would be written past its end. Rejected here, before compile.
        t_q, t_k, h, d = self.normalization_tokens, self.total_k, self.heads, self.head_dim
        if self.is_thd:
            q_shape, w_shape, k_shape = (t_q, h, d), (t_q, h), (t_k, d)
            score_shape, denom_shape = (t_q, self.max_seqlen_k), (t_q,)
        else:
            b, s_q, s_k = self.batch, self.max_seqlen_q, self.max_seqlen_k
            q_shape, w_shape, k_shape = (b, s_q, h, d), (b, s_q, h), (b, s_k, d)
            score_shape, denom_shape = (b, s_q, s_k), (b, s_q)
        for name, desc, shape in (
            ("index_q", self.iq_desc, q_shape),
            ("weights", self.w_desc, w_shape),
            ("index_k", self.ik_desc, k_shape),
            ("d_index_q", self.diq_desc, q_shape),
            ("d_weights", self.dw_desc, w_shape),
            ("d_index_k", self.dik_desc, k_shape),
            ("attn_score", self.attn_desc, score_shape),
            ("attn_l1norm", self.attn_denom_desc, denom_shape),
            ("index_score", self.idx_score_desc, score_shape),
            ("index_lse", self.idx_lse_desc, denom_shape),
        ):
            self._check_tensor_shape(desc, shape, name=name)
        self._is_supported = True
        return True

    def compile(self) -> None:
        self._ensure_support_checked()
        if self._compiled_kernel is not None:
            return
        major, _ = torch.cuda.get_device_capability()
        kernel_factory = _dense_indexer_backward_sm90_factory() if major == 9 else _dense_indexer_backward_sm100_factory()
        self._compiled_kernel = kernel_factory(
            self.batch,
            self.max_seqlen_q,
            self.max_seqlen_k,
            self.heads,
            self.head_dim,
            sm_scale=self.sm_scale,
            block_I=self.block_I,
            ratio=self.ratio,
            is_varlen=self.is_thd,
            has_q_causal_offsets=self.has_q_causal_offsets,
        )

    def scratch_workspace_bytes(self) -> int:
        """Bytes of caller scratch ``execute`` carves (R2): the fp32 dK
        accumulator behind a bf16 ``d_index_k``; zero for an fp32 ``d_index_k``."""
        if self.dik_desc.dtype == torch.float32:
            return 0
        return ws_align(math.prod(self.dik_desc.shape) * 4)

    def execute(
        self,
        index_q: torch.Tensor,
        weights: torch.Tensor,
        index_k: torch.Tensor,
        d_index_q: torch.Tensor,
        d_weights: torch.Tensor,
        d_index_k: torch.Tensor,
        attn_score: torch.Tensor,
        attn_l1norm: torch.Tensor,
        index_score: torch.Tensor,
        index_lse: torch.Tensor,
        grad_loss: torch.Tensor,
        loss_coeff: float = 1.0,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        cu_seqlens_k: Optional[torch.Tensor] = None,
        q_causal_offsets: Optional[torch.Tensor] = None,
        current_stream: Optional[cuda.CUstream] = None,
        workspace: Optional[torch.Tensor] = None,
    ) -> None:
        launch_stream = _resolve_stream(current_stream)
        # A directly-built plan may be handed tensors it was not compiled for:
        # validate every runtime tensor against its descriptor before the carve
        # and the first (in-place) kernel.
        _check_execute_signature(
            "dense_indexer_backward_wrapper",
            (index_q, self.iq_desc, "index_q"),
            (weights, self.w_desc, "weights"),
            (index_k, self.ik_desc, "index_k"),
            (d_index_q, self.diq_desc, "d_index_q"),
            (d_weights, self.dw_desc, "d_weights"),
            (d_index_k, self.dik_desc, "d_index_k"),
            (attn_score, self.attn_desc, "attn_score"),
            (attn_l1norm, self.attn_denom_desc, "attn_l1norm"),
            (index_score, self.idx_score_desc, "index_score"),
            (index_lse, self.idx_lse_desc, "index_lse"),
        )
        grad_loss_tensor = _validate_grad_loss_tensor(grad_loss, index_q.device)
        grad_scale = float(loss_coeff) / max(int(self.normalization_tokens), 1)

        # Both dense factories reduce-add dK into a pre-zeroed fp32 target.
        if d_index_k.dtype == torch.float32:
            d_index_k_f32 = d_index_k
        else:
            carver = WorkspaceCarver(workspace, self.scratch_workspace_bytes(), "DenseIndexerBackward")
            if workspace.device != index_q.device:
                raise ValueError(f"DenseIndexerBackward workspace must be on index_q's device {index_q.device}, got {workspace.device}")
            d_index_k_f32 = carver.take(d_index_k.numel(), torch.float32).view(d_index_k.shape)
        memset_zero_async(d_index_k_f32.data_ptr(), d_index_k_f32.numel() * 4, launch_stream)

        self._compiled_kernel(
            index_q,
            weights,
            index_k,
            d_index_q,
            d_weights,
            d_index_k_f32,
            attn_score,
            attn_l1norm,
            index_score,
            index_lse,
            grad_loss_tensor,
            grad_scale,
            cu_seqlens_q,
            cu_seqlens_k,
            q_causal_offsets,
            current_stream,
        )

        if d_index_k_f32 is not d_index_k:
            copy_into_on_stream(d_index_k, d_index_k_f32, current_stream, d_index_k.device)


_cache_of_IndexerBackwardObjects: OrderedDict = OrderedDict()


def _sparse_cache_get(key):
    """Fetch a cached sparse plan, refreshing LRU recency when backed by an OrderedDict."""
    with _CACHE_LOCK:
        cache = _cache_of_IndexerBackwardObjects
        if key not in cache:
            return None
        if isinstance(cache, OrderedDict):
            cache.move_to_end(key)
        return cache[key]


def _sparse_cache_put(key, value) -> None:
    """Insert a sparse plan as most recent, evicting LRU entries past ``_CACHE_MAXSIZE``."""
    with _CACHE_LOCK:
        cache = _cache_of_IndexerBackwardObjects
        cache[key] = value
        if isinstance(cache, OrderedDict):
            cache.move_to_end(key)
            while len(cache) > _CACHE_MAXSIZE:
                cache.popitem(last=False)


def indexer_backward_wrapper(
    index_q: torch.Tensor,
    weights: torch.Tensor,
    index_k: torch.Tensor,
    attn_score: torch.Tensor,
    index_score: torch.Tensor,
    topk_indices: torch.Tensor,
    grad_loss: torch.Tensor,
    sm_scale: float = 1.0,
    loss_coeff: float = 1.0,
    block_I: int = 128,
    topk_indices_global: bool = False,
    d_index_q: Optional[torch.Tensor] = None,
    d_weights: Optional[torch.Tensor] = None,
    d_index_k: Optional[torch.Tensor] = None,
    stream: Optional[cuda.CUstream] = None,
    *,
    workspace: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    deterministic_dk_planes: int = DEFAULT_DK_PLANES,
) -> TupleDict:
    """High-level wrapper. Returns ``{'d_index_q', 'd_weights', 'd_index_k'}``.

    ``index_score`` contains the predict softmax aligned slot-for-slot with
    ``topk_indices``; the fused softmax returned by compressed indexer forward
    can be passed directly. The kernel overwrites ``attn_score`` with
    ``grad_signal`` during the score-grad precompute stage and treats
    ``index_score`` as read-only.

    Args:
        topk_indices_global: whether ``topk_indices`` already contains global
            flat KV ids. The cudnn top-k wrapper returns local per-batch ids by
            default, so this wrapper defaults to ``False`` and lets the kernel
            validate each local id and add the batch offset internally. On
            SM100, both conventions use the same optimized Gather4 path;
            converting local ids in a separate launch is unnecessary for this
            backward kernel.
        sm_scale: indexer softmax scale baked into the forward via the
            weights-scaling trick.
        loss_coeff: coefficient scaling the KL-divergence loss in the
            forward (``indexer_loss = loss_coeff * kl.mean()``).
        index_score: FP32 predict probabilities over the selected indexer
            logits. The caller must use the same valid-slot mask when
            constructing ``attn_score`` so target and predict describe
            identical slots. This buffer is preserved.
        grad_loss: single-element float32 tensor on the same CUDA device as
            ``index_q``. The kernel reads its value at runtime, including on
            CUDA Graph replay.
        workspace: keyword-only, optional reusable uint8 buffer of at least
            ``IndexerBackward.scratch_workspace_bytes(batch, seqlen_k)`` bytes on
            ``index_q.device`` (the ordinary fp32 dK accumulator behind a
            bf16 ``d_index_k``, or the deterministic CTA planes); an fp32
            ``d_index_k`` needs zero ordinary bytes. When omitted
            the wrapper allocates it per call on the launch stream. Calls
            sharing one buffer must not overlap on the device. The live
            scratch prefix must not overlap any input or output; ``execute``
            rejects such aliases before mutating ``attn_score`` or clearing
            the planes.
        deterministic: keyword-only opt-in for bitwise-reproducible gradients
            on SM90/SM100/SM103/SM107. Fixed-owner producer CTAs accumulate into
            CTA-private FP32 planes; a fixed CTA-order reduction writes
            ``d_index_k``; SM90 also folds dW in fixed lane and warp order.
            Requires H in {32, 64},
            D=128, block_I=128, and topk % 128 == 0 with 128 <= topk <= 2048. A
            warmed plan with preallocated outputs
            and workspace remains CUDA Graph compatible. Valid top-k indices
            within each query row must be unique.
        deterministic_dk_planes: compile-time deterministic producer-grid and
            FP32-plane specialization, one of ``{96, 128, 148}`` (default
            ``96``). The caller-owned workspace is this many times the dense
            FP32 dK size. Values other than 96 require ``deterministic=True``.
    """
    deterministic_dk_planes = validate_deterministic_dk_plane_policy(deterministic, deterministic_dk_planes)
    # Validate ranks explicitly before any allocation or the dimension
    # derivation below, so a wrong-rank tensor surfaces as a clean ValueError
    # instead of a cryptic tuple-unpack/indexing error (or a mis-shaped
    # ``empty_like`` allocation). The remaining tensors' ranks are covered by
    # the plan's semantic shape validation in ``check_support``.
    if index_q.ndim != 4:
        raise ValueError(f"indexer_backward index_q must be 4D (B, S_q, H, D), got {index_q.ndim}D shape {tuple(index_q.shape)}")
    if index_k.ndim != 3:
        raise ValueError(f"indexer_backward index_k must be 3D (B, S_k, D), got {index_k.ndim}D shape {tuple(index_k.shape)}")
    if topk_indices.ndim != 3:
        raise ValueError(f"indexer_backward topk_indices must be 3D (B, S_q, topk), got {topk_indices.ndim}D shape {tuple(topk_indices.shape)}")

    b, s_q, h, d = (int(x) for x in index_q.shape)
    s_k = int(index_k.shape[1])
    topk = int(topk_indices.shape[-1])
    if deterministic:
        deterministic_dk_producer_ctas(b * s_q, deterministic_dk_planes)
    elif b <= 0 or s_q <= 0:
        raise ValueError(f"indexer_backward requires positive (B, S_q), got ({b}, {s_q})")
    if s_k <= 0:
        raise ValueError(f"indexer_backward requires positive S_k, got {s_k}")
    if not index_q.is_cuda:
        raise ValueError(f"indexer_backward requires CUDA tensors, got index_q on {index_q.device}")
    sm_scale_float = float(sm_scale)
    if not (math.isfinite(sm_scale_float) and sm_scale_float > 0.0):
        raise ValueError(f"IndexerBackward requires a finite sm_scale > 0, got sm_scale={sm_scale}")

    with device_context(index_q.device), _torch_stream_context(stream, index_q.device):
        if d_index_q is None:
            d_index_q = torch.empty_like(index_q)
        if d_weights is None:
            d_weights = torch.empty_like(weights)
        if d_index_k is None:
            d_index_k = torch.empty_like(index_k)

    capability = tuple(torch.cuda.get_device_capability(index_q.device))
    sm_count = None if capability[0] == 9 or deterministic or topk not in (128, 256, 384) else _device_sm_count(index_q.device)
    use_persistent = _use_persistent_regime(capability, topk, b * s_q, bool(deterministic), sm_count)

    # Key only on compiled specialization (Rule 4): runtime (B, S_q, S_k) are
    # omitted, keeping only the SM100 non-deterministic short-topk
    # ``use_persistent`` regime bit. ``grad_scale = loss_coeff / (B * S_q)`` is
    # a runtime arg. Output dtypes are keyed so ``check_support``'s output-dtype
    # contract cannot be bypassed on a hit; CUDA device is keyed per Rule 4.
    key = (
        index_q.device,
        index_q.dtype,
        weights.dtype,
        index_k.dtype,
        d_index_q.dtype,
        d_weights.dtype,
        d_index_k.dtype,
        h,
        d,
        topk,
        use_persistent,
        sm_scale_float,
        int(block_I),
        bool(topk_indices_global),
        bool(deterministic),
        deterministic_dk_planes,
    )
    obj = _sparse_cache_get(key)
    if obj is None:
        obj = IndexerBackward(
            sample_index_q=index_q,
            sample_weights=weights,
            sample_index_k=index_k,
            sample_d_index_q=d_index_q,
            sample_d_weights=d_weights,
            sample_d_index_k=d_index_k,
            sample_attn_score=attn_score,
            sample_index_score=index_score,
            sample_topk_indices=topk_indices,
            sm_scale=sm_scale,
            block_I=block_I,
            topk_indices_global=topk_indices_global,
            deterministic=deterministic,
            deterministic_dk_planes=deterministic_dk_planes,
        )
        assert obj.check_support()
        obj.compile()
        _sparse_cache_put(key, obj)

    if workspace is None:
        ws_bytes = obj.scratch_workspace_bytes(b, s_k)
        if ws_bytes:
            # R1/R2: per-call scratch allocated on the launch stream, so the
            # caching allocator orders its reuse against that stream.
            with device_context(index_q.device), _torch_stream_context(stream, index_q.device):
                workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=index_q.device)

    obj.execute(
        index_q,
        weights,
        index_k,
        d_index_q,
        d_weights,
        d_index_k,
        attn_score,
        index_score,
        topk_indices,
        loss_coeff=loss_coeff,
        grad_loss=grad_loss,
        current_stream=stream,
        workspace=workspace,
    )
    return TupleDict(d_index_q=d_index_q, d_weights=d_weights, d_index_k=d_index_k)


_cache_of_DenseIndexerBackwardObjects: dict = {}


def dense_indexer_backward_wrapper(
    index_q: torch.Tensor,
    weights: torch.Tensor,
    index_k: torch.Tensor,
    attn_score: torch.Tensor,
    attn_l1norm: torch.Tensor,
    index_score: torch.Tensor,
    index_lse: torch.Tensor,
    grad_loss: torch.Tensor,
    sm_scale: float = 1.0,
    loss_coeff: float = 1.0,
    block_I: int = 128,
    ratio: int = 1,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    q_causal_offsets: Optional[torch.Tensor] = None,
    d_index_q: Optional[torch.Tensor] = None,
    d_weights: Optional[torch.Tensor] = None,
    d_index_k: Optional[torch.Tensor] = None,
    stream: Optional[cuda.CUstream] = None,
    workspace: Optional[torch.Tensor] = None,
) -> TupleDict:
    """Dense full-KV indexer backward. Returns ``{'d_index_q', 'd_weights', 'd_index_k'}``.

    ``attn_score`` and ``index_score`` are raw dense scores from
    ``dense_attn_score_recompute_wrapper`` and
    ``dense_indexer_score_recompute_wrapper`` respectively. They are consumed
    in-place by the score-gradient precompute stage.

    ``grad_loss`` must be a single-element float32 tensor on the same CUDA
    device as ``index_q``. The kernel reads its value at runtime, including on
    CUDA Graph replay.

    ``workspace`` is an optional reusable uint8 buffer of at least
    ``DenseIndexerBackward.scratch_workspace_bytes()`` bytes on
    ``index_q.device`` (the fp32 dK accumulator behind a bf16 ``d_index_k``;
    zero bytes for an fp32 ``d_index_k``). When omitted it is allocated per
    call on the launch stream. Calls sharing one buffer must not overlap.
    """
    current_stream = stream  # the SM90 closures take the caller's stream too (Rule 5)

    with _torch_stream_context(current_stream, index_q.device):
        cu_seqlens_q = _contiguous_input(cu_seqlens_q, current_stream) if cu_seqlens_q is not None else None
        cu_seqlens_k = _contiguous_input(cu_seqlens_k, current_stream) if cu_seqlens_k is not None else None

        index_q_exec = _contiguous_input(index_q, current_stream)
        weights_exec = _contiguous_input(weights, current_stream)
        index_k_exec = _contiguous_input(index_k, current_stream)
        attn_l1norm_exec = _contiguous_input(attn_l1norm, current_stream)
        index_lse_exec = _contiguous_input(index_lse, current_stream)
        attn_score_exec, attn_score_original = _contiguous_mutable(attn_score, current_stream)
        index_score_exec, index_score_original = _contiguous_mutable(index_score, current_stream)

        (
            is_thd,
            batch,
            total_q,
            total_k,
            heads,
            head_dim,
            max_q,
            max_k,
        ) = _dense_shapes(
            index_q_exec,
            weights_exec,
            index_k_exec,
            attn_score_exec,
            attn_l1norm_exec,
            index_score_exec,
            index_lse_exec,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
        )
        q_causal_offsets = validate_q_causal_offsets(q_causal_offsets, int(batch), index_q_exec.device, stream=current_stream)

        if d_index_q is None:
            d_index_q = torch.empty_like(index_q_exec)
        if d_weights is None:
            d_weights = torch.empty_like(weights_exec)
        if d_index_k is None:
            d_index_k = torch.empty_like(index_k_exec)

        d_index_q_result = d_index_q
        d_weights_result = d_weights
        d_index_k_result = d_index_k
        d_index_q_exec, d_index_q_original = _contiguous_output(d_index_q)
        d_weights_exec, d_weights_original = _contiguous_output(d_weights)
        d_index_k_exec, d_index_k_original = _contiguous_output(d_index_k)

    key = (
        index_q.dtype,
        weights.dtype,
        index_k.dtype,
        d_index_k.dtype,
        is_thd,
        batch,
        heads,
        head_dim,
        max_q,
        max_k,
        total_q if is_thd else None,
        total_k if is_thd else None,
        float(sm_scale),
        int(block_I),
        int(ratio),
        q_causal_offsets is not None,
    )
    obj = _cache_of_DenseIndexerBackwardObjects.get(key)
    if obj is None:
        obj = DenseIndexerBackward(
            sample_index_q=index_q_exec,
            sample_weights=weights_exec,
            sample_index_k=index_k_exec,
            sample_d_index_q=d_index_q_exec,
            sample_d_weights=d_weights_exec,
            sample_d_index_k=d_index_k_exec,
            sample_attn_score=attn_score_exec,
            sample_attn_l1norm=attn_l1norm_exec,
            sample_index_score=index_score_exec,
            sample_index_lse=index_lse_exec,
            sm_scale=sm_scale,
            block_I=block_I,
            ratio=ratio,
            is_thd=is_thd,
            batch=batch,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            has_q_causal_offsets=q_causal_offsets is not None,
        )
        assert obj.check_support()
        obj.compile()
        _cache_of_DenseIndexerBackwardObjects[key] = obj

    if workspace is None:
        ws_bytes = obj.scratch_workspace_bytes()
        if ws_bytes:
            # R1/R2: per-call scratch allocated on the launch stream.
            with torch.cuda.device(index_q_exec.device), _torch_stream_context(current_stream):
                workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=index_q_exec.device)

    obj.execute(
        index_q_exec,
        weights_exec,
        index_k_exec,
        d_index_q_exec,
        d_weights_exec,
        d_index_k_exec,
        attn_score_exec,
        attn_l1norm_exec,
        index_score_exec,
        index_lse_exec,
        loss_coeff=loss_coeff,
        grad_loss=grad_loss,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        q_causal_offsets=q_causal_offsets,
        current_stream=current_stream,
        workspace=workspace,
    )
    with _torch_stream_context(current_stream, index_q_exec.device):
        _copy_back_if_needed(attn_score_exec, attn_score_original, current_stream)
        _copy_back_if_needed(index_score_exec, index_score_original, current_stream)
        _copy_back_if_needed(d_index_q_exec, d_index_q_original, current_stream)
        _copy_back_if_needed(d_weights_exec, d_weights_original, current_stream)
        _copy_back_if_needed(d_index_k_exec, d_index_k_original, current_stream)

    return TupleDict(d_index_q=d_index_q_result, d_weights=d_weights_result, d_index_k=d_index_k_result)
