# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Eager, context-parallel packed CSA indexer selection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
import torch.distributed as dist

from cudnn._torch_stream import record_streams

from ._layout import CsaCPSelectionPlan
from ._metadata import _range_indices, as_boundaries
from ._planner import THDPlannerConfig, THDSelectionCostModel
from ._routing import _permutations


@dataclass(frozen=True)
class _Plan:
    layout: CsaCPSelectionPlan
    group: object
    device: torch.device
    heads: int
    dim: int
    weight_dtype: torch.dtype
    send_order: torch.Tensor | None
    send_inverse: torch.Tensor | None
    receive_order: torch.Tensor | None
    receive_inverse: torch.Tensor | None
    key_rows: slice | torch.Tensor
    windows: tuple
    buffers: tuple
    workspace_bytes: int

    @property
    def policy(self):
        return self.layout.policy

    @property
    def candidate_costs(self):
        return self.layout.candidate_costs

    @property
    def cost_source(self):
        if not self.candidate_costs:
            return "fixed"
        return "calibrated" if self.layout.cost_model is not None else "heuristic"

    @property
    def source_offsets(self):
        return self.layout.source_offsets


class _Result(NamedTuple):
    block_ids: torch.Tensor
    scores: torch.Tensor


def _workspace(layout, key_rows, heads, dim, weight_dtype, send_order, receive_order):
    exchange = layout.exchange
    rows, k = exchange.target_rows, layout.top_k
    specs = []
    if layout.selection:
        specs.append(("candidates", (layout.selection.candidate_workspace_floats,), torch.float32))
    if isinstance(key_rows, torch.Tensor):
        specs.append(("keys", (key_rows.numel(), 1, dim), torch.bfloat16))
    if not exchange.identity:
        specs.extend(
            [
                ("q", (rows, heads, dim), torch.bfloat16),
                ("weights", (rows, heads), weight_dtype),
                ("ids", (rows, k), torch.int32),
                ("scores", (rows, k), torch.float32),
            ]
        )
        # The same permutation is used to pack outgoing Q/W and unpack incoming IDs/scores.
        row_bytes = max(heads * dim * 2, heads * weight_dtype.itemsize, k * 4)
        if send_order is not None:
            specs.append(("source_staging", (exchange.source_rows * row_bytes,), torch.uint8))
        if receive_order is not None:
            specs.append(("target_staging", (rows * row_bytes,), torch.uint8))
    offset = 0
    buffers = []
    for name, shape, dtype in specs:
        offset = (offset + 255) // 256 * 256
        nbytes = math.prod(shape) * dtype.itemsize
        buffers.append((name, offset, nbytes, dtype, shape))
        offset += nbytes
    return tuple(buffers), offset


def prepare_selection_cp(
    global_cu_seqlens_cpu,
    *,
    group,
    ratio=4,
    top_k_blocks=512,
    num_index_heads=64,
    index_head_dim=128,
    weight_dtype=torch.bfloat16,
    policy="contiguous",
    cost_model=None,
    rank_domain_ids=None,
    candidate_budget_bytes=512 << 20,
    max_tokens_per_rank=None,
    min_chunk_tokens=0,
    device=None,
):
    """Prepare packed BF16 CSA selection for an explicit NCCL process group.

    Every rank supplies identical strictly increasing host token offsets starting at zero.
    Documents consist of complete ratio-4 blocks, with at least one block per source rank.
    The initial geometry is H=64, D=128, one pooled KV head and 1..2048 selected blocks.
    weight_dtype is BF16 or FP32. device defaults to the current CUDA device.

    policy is contiguous, zigzag, or auto. Auto uses a relative-work heuristic. Optional
    rank_domain_ids is a host sequence of nonnegative integer labels in group order.
    Use the same label for ranks sharing a fast interconnect. With no hint
    each rank is its own domain. Alternatively supply calibrated cost_model coefficients
    (including group-relative rank_node_ids). Payload bytes are derived
    from the input/output types. max_tokens_per_rank bounds destination rows (default:
    twice the largest source shard). min_chunk_tokens limits new adaptive fragments.
    candidate_budget_bytes bounds compact FP32 logits in each window.

    Returns a reusable plan with source_offsets (tokens), policy, candidate_costs,
    and workspace_bytes. cost_source is fixed, heuristic, or calibrated. Auto
    reports (layout name, relative cost) pairs with
    contiguous set to 1.0 for this pack and cost model. Lower costs are cheaper.
    Fixed policies return an empty tuple of costs. Prepare outside the layer loop
    and order GPU metadata preparation before use on another stream.
    """
    if group is None or not dist.is_initialized() or dist.get_backend(group) != "nccl":
        raise ValueError("an explicit, initialized NCCL process group is required")
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    if rank < 0:
        raise ValueError("caller must belong to the selection process group")
    if any(type(x) is not int for x in (ratio, num_index_heads, index_head_dim, top_k_blocks)):
        raise TypeError("ratio, num_index_heads, index_head_dim and top_k_blocks must be integers")
    if (ratio, num_index_heads, index_head_dim) != (4, 64, 128):
        raise ValueError("packed CSA selection requires ratio=4, num_index_heads=64 and index_head_dim=128")
    if weight_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("weight_dtype must be float32 or bfloat16")
    if type(min_chunk_tokens) is not int or min_chunk_tokens < 0 or min_chunk_tokens % ratio:
        raise ValueError("min_chunk_tokens must be a nonnegative multiple of ratio")
    boundaries = as_boundaries(global_cu_seqlens_cpu, name="global_cu_seqlens_cpu")
    # Reject infeasible budgets on every rank before entering any payload collective.
    minimum = max(b - a for a, b in zip(boundaries, boundaries[1:])) // ratio * 4
    if type(candidate_budget_bytes) is not int or candidate_budget_bytes < max(4, minimum):
        raise ValueError(f"candidate_budget_bytes must hold at least {max(4,minimum)} bytes for one row")
    model = None
    if cost_model is not None:
        if not isinstance(cost_model, Mapping):
            raise TypeError("cost_model must be a mapping of calibrated model coefficients")
        payload = num_index_heads * (index_head_dim * 2 + weight_dtype.itemsize) + top_k_blocks * 8
        args = dict(cost_model)
        if args.pop("bytes_per_query", payload) != payload:
            raise ValueError("cost_model.bytes_per_query differs from the selection payload")
        args["rank_node_ids"] = tuple(args["rank_node_ids"])
        model = THDSelectionCostModel(bytes_per_query=payload, **args)
    layout = CsaCPSelectionPlan.from_cu_seqlens(
        boundaries,
        rank=rank,
        world_size=world,
        top_k=top_k_blocks,
        config=THDPlannerConfig(block_size=ratio, min_chunk_tokens=min_chunk_tokens),
        policy=policy,
        cost_model=model,
        rank_domain_ids=rank_domain_ids,
        weight_bytes=weight_dtype.itemsize,
        max_tokens_per_rank=max_tokens_per_rank,
        candidate_budget_bytes=candidate_budget_bytes,
    )
    device = torch.device("cuda" if device is None else device)
    if device.type != "cuda":
        raise ValueError("selection requires a CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    exchange = layout.exchange
    send, send_inv = _permutations(exchange.send_ranges, exchange.source_rows, device)
    recv, recv_inv = _permutations(exchange.receive_ranges, exchange.target_rows, device)
    ranges = layout.key_ranges
    key_rows = slice(0, 0)
    if ranges:
        if all(x[1] == y[0] for x, y in zip(ranges, ranges[1:])):
            key_rows = slice(ranges[0][0], ranges[-1][1])
        else:
            key_rows = _range_indices(ranges, device)

    def metadata(values, dtype=torch.int32):
        return torch.tensor(values, device=device, dtype=dtype)

    windows = tuple(
        (
            w,
            metadata(w.cu_seqlens_q),
            metadata(w.cu_seqlens_k),
            metadata(w.q_causal_offsets) if any(w.q_causal_offsets) else None,
            metadata(w.candidate_offsets, torch.int64),
        )
        for w in (layout.selection.windows if layout.selection else ())
    )
    buffers, size = _workspace(layout, key_rows, num_index_heads, index_head_dim, weight_dtype, send, recv)
    return _Plan(layout, group, device, num_index_heads, index_head_dim, weight_dtype, send, send_inv, recv, recv_inv, key_rows, windows, buffers, size)


def _staging(buffer, like):
    return buffer[: like.numel() * like.element_size()].view(like.dtype).view(like.shape)


def _exchange(x, out, plan, scratch, reverse=False):
    e = plan.layout.exchange
    if reverse:
        order, inverse = plan.receive_order, plan.send_inverse
        src, dst = "target_staging", "source_staging"
        send, recv = e.receive_counts, e.send_counts
    else:
        order, inverse = plan.send_order, plan.receive_inverse
        src, dst = "source_staging", "target_staging"
        send, recv = e.send_counts, e.receive_counts
    if order is not None:
        x = torch.index_select(x, 0, order, out=_staging(scratch[src], x))
    received = out if inverse is None else _staging(scratch[dst], out)
    dist.all_to_all_single(received, x, list(recv), list(send), group=plan.group)
    if inverse is not None:
        torch.index_select(received, 0, inverse, out=out)
    return out


def _validate(tensor, name, shape, dtype, device, alignment=16):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.layout != torch.strided
        or tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(f"{name} must be contiguous {dtype} {tuple(shape)} on {device}")
    if tensor.numel() and tensor.data_ptr() % alignment:
        raise ValueError(f"{name} must be {alignment}-byte aligned")


def _reject_aliases(writes, reads):
    def span(t):
        return t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()

    occupied = [span(t) for t in reads if t.numel()]
    for tensor in writes:
        if tensor is None or tensor.numel() == 0:
            continue
        start, end = span(tensor)
        if any(start < b and a < end for a, b in occupied):
            raise ValueError("workspace, writable outputs and inputs must not overlap")
        occupied.append((start, end))


@torch.no_grad()
def selection_cp_forward(qi, global_kbar, weights, *, plan, workspace, out_block_ids=None, out_scores=None, sm_scale=1.0, deterministic=False):
    """Select causal pooled blocks and return source-ordered (block_ids, scores).

    qi is contiguous BF16 [source_rows,64,128], global_kbar is contiguous BF16
    [global_blocks,1,128] in document order, and weights is [source_rows,64]
    with the plan's dtype. Operands and outputs must be 16-byte aligned. All ranks
    enter in matching order with identical scalar options, including empty destinations.
    workspace is a disjoint, contiguous 256-byte aligned uint8 vector on plan.device
    of at least plan.workspace_bytes. Each concurrent call needs separate scratch.

    Outputs of shape [source_rows,top_k_blocks] are document-local int32 IDs and
    corresponding FP32 raw scores. Invalid pairs are (-1,-inf). Slot order is
    unspecified. deterministic selects lower IDs on exact boundary ties.
    Omitted outputs are allocated and retained across workspace reuse. Supplied
    outputs are written in place and returned. Execution uses the current stream.
    This eager discrete operation has no autograd or distributed graph-capture contract.
    """
    if not isinstance(plan, _Plan):
        raise TypeError("plan must be returned by prepare_selection_cp")
    if type(deterministic) is not bool or isinstance(sm_scale, bool) or not isinstance(sm_scale, (int, float)) or not math.isfinite(sm_scale):
        raise ValueError("deterministic must be bool and sm_scale a finite host scalar")
    layout, device = plan.layout, plan.device
    e = layout.exchange
    n, k = e.source_rows, layout.top_k
    _validate(qi, "qi", (n, plan.heads, plan.dim), torch.bfloat16, device)
    _validate(weights, "weights", (n, plan.heads), plan.weight_dtype, device)
    _validate(global_kbar, "global_kbar", (layout.global_cu_seqlens[-1] // layout.block_size, 1, plan.dim), torch.bfloat16, device)
    if not isinstance(workspace, torch.Tensor) or workspace.ndim != 1 or workspace.numel() < plan.workspace_bytes:
        raise ValueError(f"workspace requires at least {plan.workspace_bytes} bytes in a uint8 vector")
    _validate(workspace, "workspace", workspace.shape, torch.uint8, device, 256)
    shape = (n, k)
    for tensor, name, dtype in ((out_block_ids, "out_block_ids", torch.int32), (out_scores, "out_scores", torch.float32)):
        if tensor is not None:
            _validate(tensor, name, shape, dtype, device)
    _reject_aliases((workspace, out_block_ids, out_scores), (qi, global_kbar, weights))
    from cudnn.deepseek_sparse_attention import indexer_forward_top_k_wrapper

    with torch.cuda.device(device):
        record_streams(
            (
                qi,
                global_kbar,
                weights,
                workspace,
                out_block_ids,
                out_scores,
                plan.send_order,
                plan.send_inverse,
                plan.receive_order,
                plan.receive_inverse,
                plan.key_rows if isinstance(plan.key_rows, torch.Tensor) else None,
            ),
            None,
            device,
        )
        record_streams((tensor for _, *metadata in plan.windows for tensor in metadata), None, device)
        if out_block_ids is None:
            out_block_ids = torch.empty(shape, dtype=torch.int32, device=device)
        if out_scores is None:
            out_scores = torch.empty(shape, dtype=torch.float32, device=device)
        scratch = {name: workspace[offset : offset + length].view(dtype).view(dims) for name, offset, length, dtype, dims in plan.buffers}
        ids, scores = out_block_ids, out_scores
        if not e.identity:
            qi = _exchange(qi, scratch["q"], plan, scratch)
            weights = _exchange(weights, scratch["weights"], plan, scratch)
            ids, scores = scratch["ids"], scratch["scores"]
        keys = global_kbar[plan.key_rows] if isinstance(plan.key_rows, slice) else torch.index_select(global_kbar, 0, plan.key_rows, out=scratch["keys"])
        for w, cu_q, cu_k, offsets, cand_offsets in plan.windows:
            rows = slice(w.query_start, w.query_end)
            indexer_forward_top_k_wrapper(
                qi[rows],
                keys[w.key_start : w.key_end],
                weights[rows],
                top_k=k,
                ratio=layout.block_size,
                qhead_per_kv_head=plan.heads,
                sm_scale=float(sm_scale),
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=w.max_seqlen_q,
                max_seqlen_k=w.max_seqlen_k,
                q_causal_offsets=offsets,
                cand_batch_offsets=cand_offsets,
                topk_indices_global=False,
                cand_buffer=scratch["candidates"],
                out_indices=ids[rows],
                out_logits=scores[rows],
                return_softmax=False,
                deterministic=deterministic,
            )
        if not e.identity:
            _exchange(ids, out_block_ids, plan, scratch, reverse=True)
            _exchange(scores, out_scores, plan, scratch, reverse=True)
    return _Result(out_block_ids, out_scores)
