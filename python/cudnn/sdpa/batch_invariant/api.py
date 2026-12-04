# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Torch-facing entry points of the batch-invariant attention class.

Three operations, each a plan and a forward:

=============================  ==============================  ===================================================
plan                           forward                         K / V
=============================  ==============================  ===================================================
:func:`decode_paged_plan`      :func:`decode_paged_forward`    paged cache, ``q_len_per_req`` tokens per request
:func:`prefill_paged_plan`     :func:`prefill_paged_forward`   paged cache, packed query rows (``qo_indptr``)
:func:`prefill_ragged_plan`    :func:`prefill_ragged_forward`  K / V packed along the token axis (``kv_indptr``)
=============================  ==============================  ===================================================

A token's output bits depend on its own query, its request's keys and values up to its position, its head and the class
arguments alone: never on the batch it is planned in, its position in the batch, its neighbours, the plan's work split or
the SM count. The three operations compute the same bits for the same token, so a request decoded token by token, prefilled
in chunks, or prefilled at once over a paged or a ragged cache reproduces one set of bits.

A plan reads the batch metadata on the host (device metadata is copied back once) and uploads the work tables; a forward
validates its tensors against the plan and launches the kernels on the current stream. A plan is reused by every forward of
its batch (every layer of a step). Plans are immutable, except a plan built with ``cuda_graph=True`` (the paged
operations): its launch is fixed, the captured kernels read the caller's page-table buffers in place, and
:meth:`BatchInvariantAttentionPlan.replan` writes the next batch into it, so one CUDA-graph capture of the forward replays
every later batch.

Inputs outside the class raise :class:`~cudnn.sdpa.batch_invariant.support.BatchInvariantUnsupportedError` (a
``ValueError``); nothing falls back to another kernel. The class runs on SM100, SM103 and SM107 with CuTe DSL >= 4.8.0;
SM107 also needs a DSL that compiles with CUDA 13.4 or newer. A DSL outside these bounds raises ``ImportError`` naming the
version before any kernel module is imported.
"""

from __future__ import annotations

from typing import Optional

import torch

from cudnn._tupledict import TupleDict

from .support import ATTENTION_ARCHS, check_device, resolve_device

#: The workspace a ``cuda_graph=True`` plan allocates when none is given: the fixed launch keeps its split-KV partials in
#: it for every later batch, and a later batch whose partials do not fit is planned with fused units (the same bits).
DEFAULT_GRAPH_WORKSPACE_BYTES = 128 << 20
_KINDS = {"decode_paged": "decode", "prefill_paged": "prefill", "prefill_ragged": "ragged"}
_CLASS = "attention.bf16"


class BatchInvariantAttentionPlan:
    """A plan of the batch-invariant attention class for one batch, built by :func:`decode_paged_plan`,
    :func:`prefill_paged_plan` or :func:`prefill_ragged_plan` and run by the matching ``*_forward``.

    Two forwards of one plan must be stream-ordered (the split-KV partials in the workspace are single-use per launch). A
    plan's table uploads are queued on the stream current at planning; a forward on another stream must wait for it."""

    __slots__ = ("op", "_delegate", "_options")

    def __init__(self, op: str, delegate, options: dict):
        self.op = op
        self._delegate = delegate
        self._options = options

    @property
    def device(self) -> torch.device:
        """The CUDA device the plan runs on."""
        return self._delegate.device

    @property
    def cuda_graph(self) -> bool:
        """Whether the plan's launch is fixed (``cuda_graph=True``): :meth:`replan` writes new batches into it."""
        return self._delegate.graph

    @property
    def workspace(self) -> torch.Tensor:
        """The workspace the plan keeps its split-KV partials in."""
        return self._delegate.workspace

    def replan(
        self,
        *,
        qo_indptr: Optional[torch.Tensor] = None,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_last_page_len: torch.Tensor,
        custom_mask: Optional[torch.Tensor] = None,
        non_blocking: bool = True,
    ) -> "BatchInvariantAttentionPlan":
        """Write the next batch of a ``cuda_graph=True`` plan into its fixed launch and page-table buffers; returns ``self``.

        Only the batch metadata changes: ``qo_indptr`` (the prefill plan; ``None`` for decode), ``kv_indptr``,
        ``kv_indices``, ``kv_last_page_len`` and, on a prefill plan built with ``custom_mask_buffer``, ``custom_mask``. The
        batch size (decode) or the request slots and the row capacity (prefill), and every class argument of the first plan,
        stay. A forward captured into a CUDA graph after any plan of this object replays the latest one, with the bits of
        an eager forward on the same batch. A replan that raises leaves the last plan in place."""
        if not self.cuda_graph:
            raise RuntimeError(f"{self.op}_plan: replan() needs a plan built with cuda_graph=True; build a new plan instead")
        if self.op == "decode_paged" and (qo_indptr is not None or custom_mask is not None):
            raise ValueError("decode_paged_plan: replan() takes the KV metadata only (no qo_indptr, no custom_mask)")
        if self.op == "prefill_paged" and qo_indptr is None:
            raise ValueError("prefill_paged_plan: replan() needs qo_indptr")
        with torch.cuda.device(self.device):
            self._delegate.plan(
                qo_indptr=qo_indptr,
                kv_indptr=kv_indptr,
                kv_indices=kv_indices,
                kv_last_page_len=kv_last_page_len,
                custom_mask=custom_mask,
                non_blocking=non_blocking,
                **self._options,
            )
        return self


def _plan_device(tensors) -> torch.device:
    """The plan's device: the first CUDA tensor's among ``tensors`` (the workspace first), else the current device."""
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.device.type == "cuda":
            return resolve_device(t.device)
    return resolve_device("cuda")


def _check_ints(op: str, **values) -> None:
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{op}_plan: {name} must be an int, got {type(value).__name__}")


def _build_plan(
    op: str,
    *,
    qo_indptr,
    kv_indptr,
    kv_indices,
    kv_last_page_len,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    q_len_per_req: int,
    causal: bool,
    window_left: int,
    sm_scale: Optional[float],
    custom_mask,
    packed_custom_mask,
    kv_data_type,
    use_token_head_sf: bool,
    v_sf_swizzled: bool,
    has_sinks: Optional[bool],
    kv_layout: str,
    workspace: Optional[torch.Tensor],
    cuda_graph: bool,
    graph_buffers: dict,
    non_blocking: bool,
) -> BatchInvariantAttentionPlan:
    _check_ints(
        op,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        q_len_per_req=q_len_per_req,
        window_left=window_left,
    )
    given = [name for name, value in graph_buffers.items() if value is not None]
    if not cuda_graph and given:
        raise ValueError(f"{op}_plan: {', '.join(given)} need cuda_graph=True (they are the buffers of a fixed launch)")
    buffers = [graph_buffers.get(name) for name in ("kv_indptr_buffer", "kv_indices_buffer", "kv_last_page_len_buffer")]
    device = _plan_device((workspace, *buffers, kv_indptr, kv_indices, kv_last_page_len, qo_indptr))
    check_device(device, _CLASS, ATTENTION_ARCHS)
    from .delegate import BatchInvariantAttention  # imported after the device and DSL gate (it imports the engine)

    with torch.cuda.device(device):
        owned = workspace is None
        if owned:
            # a fixed launch keeps its partials for every later batch; an eager plan grows its own to the batch's need
            workspace = torch.empty(DEFAULT_GRAPH_WORKSPACE_BYTES if cuda_graph else 16, dtype=torch.uint8, device=device)
        state = BatchInvariantAttention(workspace, kv_layout, _KINDS[op], use_cuda_graph=cuda_graph, grow_workspace=owned)
        if cuda_graph:
            required = ["kv_indptr_buffer", "kv_indices_buffer", "kv_last_page_len_buffer"]
            if op == "prefill_paged":
                required.insert(0, "qo_indptr_buffer")
            missing = [name for name in required if graph_buffers.get(name) is None]
            if missing:
                raise ValueError(f"{op}_plan: cuda_graph=True needs {', '.join(missing)} (the buffers the captured kernels read)")
            state.bind_graph_buffers(
                *buffers,
                qo_indptr_buffer=graph_buffers.get("qo_indptr_buffer"),
                max_total_num_rows=graph_buffers.get("max_total_num_rows"),
                custom_mask_buffer=graph_buffers.get("custom_mask_buffer"),
            )
        options = dict(
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            page_size=page_size,
            causal=causal,
            window_left=window_left,
            kv_data_type=kv_data_type,
            sm_scale=sm_scale,
            q_len_per_req=q_len_per_req,
            use_token_head_sf=use_token_head_sf,
            v_sf_swizzled=v_sf_swizzled,
            has_sinks=has_sinks,
        )
        state.plan(
            qo_indptr=qo_indptr,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            kv_last_page_len=kv_last_page_len,
            custom_mask=custom_mask,
            packed_custom_mask=packed_custom_mask,
            non_blocking=non_blocking,
            **options,
        )
    return BatchInvariantAttentionPlan(op, state, options)


def _forward(
    op: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: BatchInvariantAttentionPlan,
    *,
    out: Optional[torch.Tensor],
    lse: Optional[torch.Tensor],
    return_lse: bool,
    lse_base: str,
    lse_layout: str,
    sinks: Optional[torch.Tensor],
    k_scale,
    v_scale,
    kv_cache_sf,
    enable_pdl: Optional[bool],
) -> TupleDict:
    if not isinstance(plan, BatchInvariantAttentionPlan):
        raise TypeError(f"{op}_forward: plan must come from {op}_plan, got {type(plan).__name__}")
    if plan.op != op:
        raise ValueError(f"{op}_forward: the plan was built by {plan.op}_plan")
    with torch.cuda.device(plan.device):
        result = plan._delegate.run(
            q,
            k,
            v,
            out=out,
            return_lse=return_lse,
            lse=lse,
            sinks=sinks,
            kv_cache_sf=kv_cache_sf,
            k_scale=k_scale,
            v_scale=v_scale,
            enable_pdl=enable_pdl,
            lse_base=lse_base,
            lse_layout=lse_layout,
        )
    if return_lse:
        o, lse_out = result
        return TupleDict(out=o, lse=lse_out)
    return TupleDict(out=result, lse=None)


def decode_paged_plan(
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    *,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    q_len_per_req: int = 1,
    causal: bool = True,
    window_left: int = -1,
    sm_scale: Optional[float] = None,
    kv_data_type: Optional[torch.dtype] = None,
    use_token_head_sf: bool = False,
    v_sf_swizzled: bool = False,
    has_sinks: Optional[bool] = None,
    kv_layout: str = "NHD",
    workspace: Optional[torch.Tensor] = None,
    cuda_graph: bool = False,
    kv_indptr_buffer: Optional[torch.Tensor] = None,
    kv_indices_buffer: Optional[torch.Tensor] = None,
    kv_last_page_len_buffer: Optional[torch.Tensor] = None,
    non_blocking: bool = True,
) -> BatchInvariantAttentionPlan:
    """Plan a batch of decode steps over a paged KV cache for :func:`decode_paged_forward`.

    Args:
        kv_indptr, kv_indices, kv_last_page_len: the page table as a CSR triple (int32, host or device): request ``r`` owns
            the pages ``kv_indices[kv_indptr[r]:kv_indptr[r + 1]]`` and its last page holds ``kv_last_page_len[r]`` keys. A
            request without pages is a null request: its rows are zeros with an LSE of ``-inf`` (the LSE of the sink alone
            with sinks).
        num_qo_heads, num_kv_heads: the head counts; ``num_qo_heads`` is a multiple of ``num_kv_heads``, at most 128 query
            heads per KV head.
        head_dim: 64, 128 or 256, for queries, keys and values alike.
        page_size: the tokens per page, a power of two up to 128.
        q_len_per_req: the query tokens of every request, the last ones of its sequence (speculative or multi-token decode
            above 1).
        causal: with ``q_len_per_req > 1``, ``True`` is the causal class (token ``i`` of a request sees the keys up to its
            own position, bottom-right aligned) and ``False`` the non-causal class (every token sees the request's whole key
            range). A single token sees all its keys either way.
        window_left: under the causal class, each token sees at most ``window_left`` keys before its own (``-1``: no
            window). The non-causal class takes no window.
        sm_scale: the softmax scale, ``1 / sqrt(head_dim)`` when ``None``.
        kv_data_type: the KV cache dtype: ``torch.bfloat16`` (``None``), ``torch.float8_e4m3fn`` / ``torch.float8_e5m2``
            (the fp8-KV classes: per-tensor ``k_scale`` / ``v_scale`` at the forward) or ``torch.uint8`` (the packed NVFP4
            cache, ``head_dim // 2`` bytes per row, with its e4m3 block scales in ``kv_cache_sf``). Queries and outputs are
            bf16 in every class.
        use_token_head_sf: with an fp8 cache, the token-head-scale class: one float32 scale per token and KV head for K and
            for V in ``kv_cache_sf``.
        v_sf_swizzled: the NVFP4 V block scales are in the 4-token swizzle (a page size that is a multiple of 4) instead of
            the linear layout. The bytes cannot tell the two layouts apart.
        has_sinks: whether every forward of the plan brings ``sinks`` (``None``: each forward chooses).
        kv_layout: ``"NHD"`` (``(num_pages, page_size, num_kv_heads, head_dim)`` caches) or ``"HND"`` (``(num_pages,
            num_kv_heads, page_size, head_dim)``).
        workspace: a 16-byte-aligned CUDA buffer for the split-KV partials; allocated by the plan when ``None`` (the batch's
            exact size, or ``DEFAULT_GRAPH_WORKSPACE_BYTES`` with ``cuda_graph``). A smaller buffer plans fused units, which
            cost parallelism, never bits.
        cuda_graph: fix the launch for CUDA-graph capture. The batch size is ``kv_last_page_len_buffer.numel()`` for the
            plan's lifetime and :meth:`BatchInvariantAttentionPlan.replan` writes each later batch.
        kv_indptr_buffer, kv_indices_buffer, kv_last_page_len_buffer: with ``cuda_graph``, the contiguous int32 CUDA buffers
            the captured kernels read the page table from (every plan copies its metadata into them unless the metadata is
            these buffers); ``kv_indices_buffer`` is the page capacity.
        non_blocking: queue the table uploads without waiting for them.

    Returns:
        The :class:`BatchInvariantAttentionPlan`.
    """
    return _build_plan(
        "decode_paged",
        qo_indptr=None,
        kv_indptr=kv_indptr,
        kv_indices=kv_indices,
        kv_last_page_len=kv_last_page_len,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        q_len_per_req=q_len_per_req,
        # a single token per request is the causal class whatever ``causal`` says: it sees all its keys either way
        causal=True if q_len_per_req <= 1 else bool(causal),
        window_left=window_left,
        sm_scale=sm_scale,
        custom_mask=None,
        packed_custom_mask=None,
        kv_data_type=kv_data_type,
        use_token_head_sf=use_token_head_sf,
        v_sf_swizzled=v_sf_swizzled,
        has_sinks=has_sinks,
        kv_layout=kv_layout,
        workspace=workspace,
        cuda_graph=cuda_graph,
        graph_buffers=dict(
            kv_indptr_buffer=kv_indptr_buffer,
            kv_indices_buffer=kv_indices_buffer,
            kv_last_page_len_buffer=kv_last_page_len_buffer,
        ),
        non_blocking=non_blocking,
    )


def decode_paged_forward(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    plan: BatchInvariantAttentionPlan,
    *,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    lse_base: str = "log2",
    lse_layout: str = "NH",
    sinks: Optional[torch.Tensor] = None,
    k_scale=None,
    v_scale=None,
    kv_cache_sf=None,
    enable_pdl: Optional[bool] = None,
) -> TupleDict:
    """Batch-invariant paged decode attention over the batch ``plan`` (from :func:`decode_paged_plan`) describes.

    Args:
        q: bf16 ``(batch * q_len_per_req, num_qo_heads, head_dim)`` (or ``(batch, q_len_per_req, num_qo_heads,
            head_dim)``), the tokens of each request in order. A non-contiguous ``q`` is copied first (placement, not
            values).
        k_cache, v_cache: the paged caches of the plan's ``kv_data_type`` and ``kv_layout``, unit stride along the head
            dim, 16-byte-aligned base and outer strides.
        plan: the batch's plan.
        out: an optional contiguous bf16 output of ``(total_q, num_qo_heads, head_dim)``, written in place.
        lse, return_lse: with ``return_lse``, also return the fp32 LSE of each row's softmax (written to ``lse`` when given).
            The output bits are the same with and without it.
        lse_base: ``"log2"`` (base 2) or ``"ln"`` (base e).
        lse_layout: ``"NH"`` (``(total_q, num_qo_heads)``) or ``"HN"`` (``(num_qo_heads, total_q)``, a copy of the same
            bits).
        sinks: an fp32 ``(num_qo_heads,)`` tensor of per-head sink logits: one virtual key of zero value per head, in
            natural-log units of the scaled score; the LSE includes it.
        k_scale, v_scale: the per-tensor scales of the fp8-KV classes (a number or a one-element tensor; a device tensor is
            read back once per tensor version, before any CUDA-graph capture); ``None`` or ``1.0`` for the other classes.
        kv_cache_sf: ``(k_sf, v_sf)``: the NVFP4 block scales (e4m3 bytes, the cache's leading dims with ``head_dim // 16``
            per row) or the token-head scales (float32, the cache's shape minus the head dim).
        enable_pdl: launch with programmatic dependent launch (the device's support when ``None``).

    Returns:
        ``TupleDict(out=..., lse=...)``; ``lse`` is ``None`` without ``return_lse``.
    """
    return _forward(
        "decode_paged",
        q,
        k_cache,
        v_cache,
        plan,
        out=out,
        lse=lse,
        return_lse=return_lse,
        lse_base=lse_base,
        lse_layout=lse_layout,
        sinks=sinks,
        k_scale=k_scale,
        v_scale=v_scale,
        kv_cache_sf=kv_cache_sf,
        enable_pdl=enable_pdl,
    )


def prefill_paged_plan(
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    *,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    causal: bool = True,
    window_left: int = -1,
    sm_scale: Optional[float] = None,
    custom_mask: Optional[torch.Tensor] = None,
    packed_custom_mask: Optional[torch.Tensor] = None,
    kv_data_type: Optional[torch.dtype] = None,
    use_token_head_sf: bool = False,
    v_sf_swizzled: bool = False,
    has_sinks: Optional[bool] = None,
    kv_layout: str = "NHD",
    workspace: Optional[torch.Tensor] = None,
    cuda_graph: bool = False,
    qo_indptr_buffer: Optional[torch.Tensor] = None,
    kv_indptr_buffer: Optional[torch.Tensor] = None,
    kv_indices_buffer: Optional[torch.Tensor] = None,
    kv_last_page_len_buffer: Optional[torch.Tensor] = None,
    max_total_num_rows: Optional[int] = None,
    custom_mask_buffer: Optional[torch.Tensor] = None,
    non_blocking: bool = True,
) -> BatchInvariantAttentionPlan:
    """Plan a batch of prefill (or chunked-prefill) requests over a paged KV cache for :func:`prefill_paged_forward`.

    Args:
        qo_indptr: the packed query offsets (int32, host or device): request ``r`` has the query rows
            ``qo_indptr[r]:qo_indptr[r + 1]``, the last tokens of its sequence.
        kv_indptr, kv_indices, kv_last_page_len: the page table as a CSR triple, as in :func:`decode_paged_plan`.
        num_qo_heads, num_kv_heads, head_dim, page_size: as in :func:`decode_paged_plan`.
        causal: ``True`` is the causal class (a row sees the keys up to its bottom-right aligned position; ``kv_len >=
            q_len`` per request), ``False`` the non-causal class (every row sees its request's whole key range; a key for
            every request with query rows).
        window_left: under the causal class or a custom mask, each row sees at most ``window_left`` keys before its own
            position (``-1``: no window).
        sm_scale: the softmax scale, ``1 / sqrt(head_dim)`` when ``None``.
        custom_mask, packed_custom_mask: the explicit-key-set class (bf16 KV, no sinks): one bool per (query row, key) of
            each request, flattened request by request (``sum(q_len * kv_len)`` elements), or its little-endian packed
            bytes. A row sees its own mask row ANDed with the window, ``causal`` is not read, a row without a visible key
            outputs zeros and an LSE of ``-inf``. The mask is snapshotted at planning.
        kv_data_type, use_token_head_sf, v_sf_swizzled, has_sinks, kv_layout, workspace: as in :func:`decode_paged_plan`.
        cuda_graph: fix the launch for CUDA-graph capture. The request slots are ``kv_last_page_len_buffer.numel()`` and the
            query rows at most ``max_total_num_rows`` (the first plan's when ``None``) for the plan's lifetime; a slot may
            have no query rows (the padding of a captured batch). A captured forward runs over the capture's ``q`` / ``out``,
            whose first ``qo_indptr[-1]`` rows are each plan's. :meth:`BatchInvariantAttentionPlan.replan` writes each later
            batch.
        qo_indptr_buffer, kv_indptr_buffer, kv_indices_buffer, kv_last_page_len_buffer: with ``cuda_graph``, the contiguous
            int32 CUDA buffers the captured kernels read the metadata from.
        max_total_num_rows: with ``cuda_graph``, the query-row capacity.
        custom_mask_buffer: with ``cuda_graph``, a contiguous uint8 CUDA buffer that selects the explicit-key-set class for
            the plan's lifetime: every plan brings a ``custom_mask``, whose key bits are packed into this buffer on the device.
        non_blocking: queue the table uploads without waiting for them.

    Returns:
        The :class:`BatchInvariantAttentionPlan`.
    """
    return _build_plan(
        "prefill_paged",
        qo_indptr=qo_indptr,
        kv_indptr=kv_indptr,
        kv_indices=kv_indices,
        kv_last_page_len=kv_last_page_len,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        q_len_per_req=1,
        causal=bool(causal),
        window_left=window_left,
        sm_scale=sm_scale,
        custom_mask=custom_mask,
        packed_custom_mask=packed_custom_mask,
        kv_data_type=kv_data_type,
        use_token_head_sf=use_token_head_sf,
        v_sf_swizzled=v_sf_swizzled,
        has_sinks=has_sinks,
        kv_layout=kv_layout,
        workspace=workspace,
        cuda_graph=cuda_graph,
        graph_buffers=dict(
            kv_indptr_buffer=kv_indptr_buffer,
            kv_indices_buffer=kv_indices_buffer,
            kv_last_page_len_buffer=kv_last_page_len_buffer,
            qo_indptr_buffer=qo_indptr_buffer,
            max_total_num_rows=max_total_num_rows,
            custom_mask_buffer=custom_mask_buffer,
        ),
        non_blocking=non_blocking,
    )


def prefill_paged_forward(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    plan: BatchInvariantAttentionPlan,
    *,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    lse_base: str = "log2",
    lse_layout: str = "NH",
    sinks: Optional[torch.Tensor] = None,
    k_scale=None,
    v_scale=None,
    kv_cache_sf=None,
    enable_pdl: Optional[bool] = None,
) -> TupleDict:
    """Batch-invariant paged prefill attention over the batch ``plan`` (from :func:`prefill_paged_plan`) describes.

    Args:
        q: bf16 ``(total_q, num_qo_heads, head_dim)``, the packed query rows of ``qo_indptr``.
        k_cache, v_cache: the paged caches, as in :func:`decode_paged_forward`.
        plan: the batch's plan.
        out, lse, return_lse, lse_base, lse_layout, sinks, k_scale, v_scale, kv_cache_sf, enable_pdl: as in
            :func:`decode_paged_forward`.

    Returns:
        ``TupleDict(out=..., lse=...)``; ``lse`` is ``None`` without ``return_lse``.
    """
    return _forward(
        "prefill_paged",
        q,
        k_cache,
        v_cache,
        plan,
        out=out,
        lse=lse,
        return_lse=return_lse,
        lse_base=lse_base,
        lse_layout=lse_layout,
        sinks=sinks,
        k_scale=k_scale,
        v_scale=v_scale,
        kv_cache_sf=kv_cache_sf,
        enable_pdl=enable_pdl,
    )


def prefill_ragged_plan(
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    *,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    causal: bool = True,
    window_left: int = -1,
    sm_scale: Optional[float] = None,
    custom_mask: Optional[torch.Tensor] = None,
    packed_custom_mask: Optional[torch.Tensor] = None,
    kv_data_type: Optional[torch.dtype] = None,
    use_token_head_sf: bool = False,
    has_sinks: Optional[bool] = None,
    kv_layout: str = "NHD",
    workspace: Optional[torch.Tensor] = None,
    non_blocking: bool = True,
) -> BatchInvariantAttentionPlan:
    """Plan a batch of prefill requests over packed (ragged) K / V for :func:`prefill_ragged_forward`.

    A ragged plan is eager: capture its forward after the plan, and build a new plan (and capture) for another batch.

    Args:
        qo_indptr, kv_indptr: the packed query and KV offsets (int32, host or device): request ``r`` has the query rows
            ``qo_indptr[r]:qo_indptr[r + 1]`` and the keys and values ``kv_indptr[r]:kv_indptr[r + 1]``.
        num_qo_heads, num_kv_heads, head_dim: as in :func:`decode_paged_plan`.
        causal, window_left, sm_scale, custom_mask, packed_custom_mask: as in :func:`prefill_paged_plan`.
        kv_data_type, use_token_head_sf, has_sinks, workspace: as in :func:`decode_paged_plan` (the NVFP4 V block scales are
            linear).
        kv_layout: ``"NHD"`` (``(total_kv, num_kv_heads, head_dim)``) or ``"HND"`` (``(num_kv_heads, total_kv, head_dim)``).
        non_blocking: queue the table uploads without waiting for them.

    Returns:
        The :class:`BatchInvariantAttentionPlan`.
    """
    return _build_plan(
        "prefill_ragged",
        qo_indptr=qo_indptr,
        kv_indptr=kv_indptr,
        kv_indices=None,
        kv_last_page_len=None,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=1,
        q_len_per_req=1,
        causal=bool(causal),
        window_left=window_left,
        sm_scale=sm_scale,
        custom_mask=custom_mask,
        packed_custom_mask=packed_custom_mask,
        kv_data_type=kv_data_type,
        use_token_head_sf=use_token_head_sf,
        v_sf_swizzled=False,
        has_sinks=has_sinks,
        kv_layout=kv_layout,
        workspace=workspace,
        cuda_graph=False,
        graph_buffers={},
        non_blocking=non_blocking,
    )


def prefill_ragged_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: BatchInvariantAttentionPlan,
    *,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    lse_base: str = "log2",
    lse_layout: str = "NH",
    sinks: Optional[torch.Tensor] = None,
    k_scale=None,
    v_scale=None,
    kv_cache_sf=None,
    enable_pdl: Optional[bool] = None,
) -> TupleDict:
    """Batch-invariant ragged prefill attention over the batch ``plan`` (from :func:`prefill_ragged_plan`) describes.

    Args:
        q: bf16 ``(total_q, num_qo_heads, head_dim)``, the packed query rows of ``qo_indptr``.
        k, v: the packed keys and values of the plan's ``kv_data_type`` and ``kv_layout`` (at least ``kv_indptr[-1]``
            tokens), unit stride along the head dim, 16-byte-aligned base and outer strides.
        plan: the batch's plan.
        out, lse, return_lse, lse_base, lse_layout, sinks, k_scale, v_scale, kv_cache_sf, enable_pdl: as in
            :func:`decode_paged_forward` (the NVFP4 block scales of packed K / V are ``(total_kv, num_kv_heads, head_dim //
            16)`` in the ``"NHD"`` layout).

    Returns:
        ``TupleDict(out=..., lse=...)``; ``lse`` is ``None`` without ``return_lse``.
    """
    return _forward(
        "prefill_ragged",
        q,
        k,
        v,
        plan,
        out=out,
        lse=lse,
        return_lse=return_lse,
        lse_base=lse_base,
        lse_layout=lse_layout,
        sinks=sinks,
        k_scale=k_scale,
        v_scale=v_scale,
        kv_cache_sf=kv_cache_sf,
        enable_pdl=enable_pdl,
    )


__all__ = [
    "BatchInvariantAttentionPlan",
    "DEFAULT_GRAPH_WORKSPACE_BYTES",
    "decode_paged_plan",
    "decode_paged_forward",
    "prefill_paged_plan",
    "prefill_paged_forward",
    "prefill_ragged_plan",
    "prefill_ragged_forward",
]
