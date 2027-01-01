# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimental explicit distributed KDA. Ranks call forward/backward in matching order."""

import hashlib
import sys
from array import array
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

from cudnn._api import cudnn_api


@dataclass(frozen=True)
class Layout:
    offsets: tuple
    preceding: range
    following: range

    @classmethod
    def from_bounds(cls, bounds, size, rank):
        if not 0 <= rank < size or len(bounds) < 2 or bounds[0] != 0 or any(a >= b for a, b in zip(bounds, bounds[1:])):
            raise ValueError("expected strictly increasing packed boundaries starting at zero and a valid rank")
        slab, remainder = divmod(bounds[-1], size)
        if not slab or remainder:
            raise ValueError("packed stream must divide into nonempty equal slabs")
        return cls._from_validated(bounds, slab, rank)

    @classmethod
    def _from_validated(cls, bounds, slab, rank):
        lo, hi = rank * slab, (rank + 1) * slab
        first, stop = bisect_right(bounds, lo), bisect_left(bounds, hi)
        offsets = (0, *(x - lo for x in bounds[first:stop]), slab)
        return cls(offsets, range(bounds[first - 1] // slab, rank), range(rank + 1, (bounds[stop] - 1) // slab + 1))


def _select_strategy(bounds, size):
    """Choose once, using the same global layout on every CP rank."""
    slab = bounds[-1] // size
    crossings = 0
    long_end = False
    for start, stop in zip(bounds, bounds[1:]):
        first, last = start // slab, (stop - 1) // slab
        if first == last:
            continue
        head = (first + 1) * slab - start
        tail = stop - last * slab
        crossings += 1
        if 2 * max(head, tail) > slab:
            # One short document crossing one edge needs only its ordinary KDA
            # boundary states. The other ranks can process local documents.
            if last > first + 1 or stop - start > slab:
                return "pieces"
            long_end = True
        if long_end and crossings > 1:
            return "pieces"
    return "doc_boundary"


def _prefer_short_chain(bounds, size):
    """Limit neighbor propagation to short dependency chains at calibrated slab sizes."""
    slab = bounds[-1] // size
    # The collective grows with the group, while each hop serializes state transfer.
    # Larger slabs leave less time for propagation behind the endpoint kernels.
    # Use global offsets only: every rank must choose the same communication pattern.
    limit = {(32, 8192): 4, (32, 16384): 2, (64, 4096): 10, (64, 8192): 10}.get((size, slab))
    if limit is None:
        return False
    longest = max((stop - 1) // slab - start // slab for start, stop in zip(bounds, bounds[1:]))
    return 0 < longest <= limit


def _auto_boundary_split(bounds, size):
    """Choose a document grouping for adjacent-rank exchange from the packed offsets."""
    slab = bounds[-1] // size
    short_edges = 0
    for start, stop in zip(bounds, bounds[1:]):
        if start // slab == (stop - 1) // slab:
            continue
        left, right = slab - start % slab, (stop - 1) % slab + 1
        if 4 * max(left, right) <= slab:
            short_edges += 1
        if max(left, right) >= 2 * min(left, right):
            # With few documents, a midpoint usually leaves work on both sides.
            # Denser packs favor a shorter first group for backward's outgoing gradient.
            return 0.5 if len(bounds) - 1 <= 4 * size else 0.25
    # Short independent ends on every edge can otherwise require three KDA
    # launches per rank. Limit grouping to packs averaging at most two docs per quarter-slab.
    if short_edges == size - 1 and size > 1 and len(bounds) - 1 <= 8 * size:
        return 0.25
    return None


def _fragmented(bounds):
    documents = len(bounds) - 1
    return documents > 256 or (documents > 16 and 16 * documents >= bounds[-1] - bounds[0])


def _local_batches(bounds, limit=256):
    """Batch fragmented local documents, omitting periodic state for single-chunk documents."""
    if len(bounds) - 1 <= limit and not _fragmented(bounds):
        yield bounds, False
        return
    for start in range(0, len(bounds) - 1, limit):
        batch = bounds[start : start + limit + 1]
        lengths = [b - a for a, b in zip(batch, batch[1:])]
        long = [n for n in lengths if n > 16]
        if not long:
            yield batch, True
            continue
        # At chunk cadence the ordinary graph reserves T // 16 + N rows.
        # Coalesce mixed documents when their total stays within twice the
        # long documents' budget. Otherwise isolate checkpoint-free runs.
        all_rows = sum(lengths) // 16 + len(lengths)
        long_rows = sum(long) // 16 + len(long)
        if all_rows <= 2 * long_rows:
            yield batch, False
            continue
        first = 0
        for i in range(1, len(lengths)):
            if (lengths[i] <= 16) != (lengths[first] <= 16):
                yield batch[first : i + 1], lengths[first] <= 16
                first = i
        yield batch[first:], lengths[first] <= 16


@dataclass
class Plan:
    layout: Layout
    group: object
    ranks: tuple
    cu: torch.Tensor
    strategy: str
    ready: object = None
    offset_tensors: tuple = ()
    rank_blocks: object = None
    compact_pieces: object = None
    piece_exchange: object = None
    doc_boundary: object = None
    sent_bytes: int = 0
    received_bytes: int = 0
    closed: bool = False
    hopper: bool = False
    graphs: dict = field(default_factory=dict, repr=False)

    # A None boundary selects the prepared piece exchange for that head count.
    boundaries_by_heads: dict = field(default_factory=dict, repr=False)

    def boundary_for_heads(self, heads):
        return self.boundaries_by_heads.get(heads, self.doc_boundary)

    def strategy_for_heads(self, heads):
        """Communication route selected for this output head count."""
        if self.boundary_for_heads(heads) is not None:
            return "doc_boundary"
        if self.piece_exchange is None and self.compact_pieces is not None and self.compact_pieces.uses_head_exchange(heads):
            return "head_exchange"
        return "pieces" if self.piece_exchange is not None else self.strategy

    def close(self):
        """Drop private communication streams after the last backward."""
        for boundary in (self.doc_boundary, *self.boundaries_by_heads.values()):
            if boundary is not None:
                boundary.links.clear()
        self.graphs.clear()
        self.closed = True


@cudnn_api(stability="experimental")
def prepare_kda_cp(global_cu_seqlens_cpu, cp_group, *, head_exchange=False):
    """Collectively prepare an eager KDA plan for equal contiguous THD shards on SM90 and SM100.

    This setup step builds a shared plan for both forward and backward.
    All members of the NCCL process group supply identical 1D CPU int32 or int64
    document offsets, strictly increasing from zero to the global token count.
    Set the current CUDA device before calling. Preparation initializes the
    communicator and confirms that all ranks built their plans from matching
    offsets. Each forward must use the same output head count on all ranks.
    SM90 requires NVRTC and CUDA toolkit headers and uses compact pieces
    for all packs. On SM100, eligible short chains can use neighbor exchange
    with 64 output heads.
    Set head_exchange=True on every rank to shard compact
    crossing scans by output head using two all-to-alls per direction when
    there is at least one head per rank. Neighbor routes keep priority.
    Inspect plan.strategy_for_heads(Hout) for the route used.
    Interior neighbor shards also select local cuts by head count. Close the
    plan after its last explicit backward.
    """
    return _prepare_kda_cp(global_cu_seqlens_cpu, cp_group, head_exchange=head_exchange)


def _prepare_kda_cp(global_cu_seqlens_cpu, cp_group, *, strategy=None, pieces_per_rank=None, boundary_split=None, head_exchange=False):
    """Shared preparation with schedule overrides for benchmarks and reference checks."""
    # Reserve the NCCL vote before building the route so a local preparation
    # failure can still participate. The first byte is the success flag.
    size = dist.get_world_size(cp_group)
    vote = torch.zeros((size + 1, 17), device="cuda", dtype=torch.uint8)
    local, gathered = vote[:1], vote[1:]
    try:
        strategy = _prepare_strategy(strategy, pieces_per_rank, boundary_split)
        if type(head_exchange) is not bool:
            raise ValueError("head_exchange must be a bool")
        if global_cu_seqlens_cpu.device.type != "cpu" or global_cu_seqlens_cpu.ndim != 1 or global_cu_seqlens_cpu.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected 1D CPU integer document offsets")
        bounds = global_cu_seqlens_cpu.tolist()
        plan = _prepare_local(bounds, cp_group, strategy, pieces_per_rank, boundary_split, head_exchange)
        # Equal offsets in either supported integer dtype have the same signature.
        offsets = array("q", bounds)
        if sys.byteorder != "little":
            offsets.byteswap()
        signature = hashlib.blake2b(repr((strategy, pieces_per_rank, boundary_split, head_exchange, plan.hopper)).encode("ascii"), digest_size=16)
        signature.update(offsets)
        local.copy_(torch.tensor([[1, *signature.digest()]], dtype=torch.uint8, device="cpu"))
    finally:
        dist.all_gather_into_tensor(gathered, local, group=cp_group)
    reports = gathered.tolist()
    if any(report[0] == 0 for report in reports):
        raise RuntimeError("KDA CP preparation failed on another rank")
    if any(report != reports[0] for report in reports[1:]):
        raise ValueError("KDA CP ranks must supply identical document offsets, preparation options and device family")
    return plan


def _prepare_strategy(strategy=None, pieces_per_rank=None, boundary_split=None):
    if pieces_per_rank is not None and (type(pieces_per_rank) is not int or pieces_per_rank < 1):
        raise ValueError("pieces_per_rank must be a positive integer")
    if strategy is None:
        strategy = "auto" if pieces_per_rank is None else ("baseline" if pieces_per_rank == 1 else "pieces")
    if strategy not in ("auto", "baseline", "pieces", "doc_boundary"):
        raise ValueError("expected auto, baseline, pieces or doc_boundary")
    if strategy == "baseline" and pieces_per_rank not in (None, 1):
        raise ValueError("baseline requires one rank summary")
    if strategy == "pieces" and pieces_per_rank == 1:
        raise ValueError("pieces requires at least two pieces per rank; use baseline for a single rank summary")
    if boundary_split is not None and (strategy != "doc_boundary" or type(boundary_split) is not float or not 0 < boundary_split < 1):
        raise ValueError("boundary_split requires doc_boundary and a float between 0 and 1")
    return strategy


def _check_cp_runtime():
    """Check the local scan and compilation prerequisites before the readiness vote."""
    from .frost.engine import check_frost_la_runtime

    sm = check_frost_la_runtime("KDA CP", state_chain_only=True)
    if sm == 90:
        try:
            from .cake import compiler

            compiler.nvrtc_version()
            compiler.cuda_include_dirs()
        except (ImportError, OSError, RuntimeError) as exc:
            raise NotImplementedError(f"KDA CP on SM90 requires NVRTC and CUDA headers: {exc}") from exc
    return sm


def _prepare_local(bounds, cp_group, strategy, pieces_per_rank, boundary_split, head_exchange):
    hopper = _check_cp_runtime() == 90
    size, rank = dist.get_world_size(cp_group), dist.get_rank(cp_group)
    layout = Layout.from_bounds(bounds, size, rank)
    if layout.offsets[-1] > torch.iinfo(torch.int32).max:
        raise ValueError("local token slab exceeds int32 offsets")
    automatic = strategy == "auto"
    if hopper:
        if not automatic or pieces_per_rank is not None:
            raise ValueError("SM90 KDA CP requires the automatic compact piece schedule")
        strategy = "pieces"
    elif automatic:
        strategy = _select_strategy(bounds, size)
        if strategy == "pieces" and pieces_per_rank == 1:
            strategy = "baseline"
    cu = torch.tensor(layout.offsets, device="cuda", dtype=torch.int32)
    ranks = tuple(dist.get_global_rank(cp_group, i) for i in range(size))
    plan = Plan(layout, cp_group, ranks, cu, strategy, hopper=hopper)
    if strategy == "pieces":
        from ._kimi_cp_pieces import CrossingPieceExchange, PieceExchange, PiecePartition

        if hopper:
            plan.compact_pieces = CrossingPieceExchange(bounds, size, rank, cu.device, head_exchange=head_exchange, hopper=True)
        elif automatic and pieces_per_rank is None:
            partition = PiecePartition(bounds, size, 2)
            alternative = partition.compact_route(bounds)
            slab = layout.offsets[-1]
            # When an interior doc has a long tail (> 35% slab on >=16K slabs), doc_boundary
            # serializes bwd(tail) ahead of bwd(middle), whereas CrossingPieceExchange runs in parallel.
            long_interior_tail = slab >= 16384 and any(
                (b - 1) // slab > a // slab + 1 and (b - 1) % slab + 1 > int(0.35 * slab) for a, b in zip(bounds, bounds[1:])
            )
            if alternative == "doc_boundary" and not long_interior_tail:
                plan.strategy = strategy = "doc_boundary"
                # Keep the edge fragments separate: the cost bound used their true lengths.
                automatic = False
            elif slab >= 4096 or alternative == "baseline":
                plan.compact_pieces = CrossingPieceExchange(bounds, size, rank, cu.device, head_exchange=head_exchange)
                if _prefer_short_chain(bounds, size):
                    from ._kimi_cp_boundary import BoundaryExchange

                    plan.boundaries_by_heads[64] = BoundaryExchange(plan, cu.device, batched=True, middle_pieces=None)
            else:
                plan.piece_exchange = PieceExchange(bounds, size, rank, 2, cu.device, partition=partition)
        else:
            count = pieces_per_rank or 2
            partition = PiecePartition(bounds, size, count)
            plan.piece_exchange = PieceExchange(bounds, size, rank, count, cu.device, partition=partition)
    if strategy == "doc_boundary":
        from ._kimi_cp_boundary import BoundaryExchange

        # Use the same NCCL submission mode on both ends; non-middle ranks can pair send+recv.
        slab = layout.offsets[-1]
        no_interior = all((b - 1) // slab - a // slab <= 1 for a, b in zip(bounds, bounds[1:]))
        # Each packed sequence can need an additional FP32 state row (256 BF16
        # token rows per head). Keep at least 1K tokens per row on this rank.
        split = _auto_boundary_split(bounds, size) if automatic and no_interior else boundary_split
        if automatic and split is not None and len(layout.offsets) - 1 <= slab // 1024:
            # On large slabs (>=16K), skip packing local docs into a crossing edge if the nearest
            # cut would bloat a small crossing fragment (< 50% slab) into > 80% of the rank's tokens.
            offs = layout.offsets
            left, right = bool(layout.preceding), bool(layout.following)
            lopsided = False
            if slab >= 16384 and (left or right) and len(offs) > 2:
                cut = min(range(1, len(offs) - 1), key=lambda i: abs(offs[i] - split * slab))
                left_len, right_len = offs[cut], slab - offs[cut]
                if (right and right_len > int(0.80 * slab) and (slab - offs[-2]) < slab // 2) or (left and left_len > int(0.80 * slab) and offs[1] < slab // 2):
                    lopsided = True
            if not lopsided:
                boundary_split = split
        plan.doc_boundary = BoundaryExchange(plan, cu.device, batched=True, fraction=boundary_split, middle_pieces=pieces_per_rank)
        if automatic and split is not None and pieces_per_rank is None:
            from ._kimi_cp_schedule import packed_schedule

            # Only global inputs may choose between collectives.
            alternative, cuts = packed_schedule(bounds, size, split)
            if alternative == "isolated" and boundary_split is not None:
                plan.boundaries_by_heads[64] = BoundaryExchange(plan, cu.device, batched=True, links=plan.doc_boundary.links)
            if alternative == "pieces":
                from ._kimi_cp_pieces import PieceExchange

                plan.piece_exchange = PieceExchange(bounds, size, rank, 1, cu.device, extra_cuts=cuts)
                plan.boundaries_by_heads[64] = None
    if strategy == "baseline" and _fragmented(layout.offsets):
        from ._kimi_cp_pieces import RankSummaryBlocks

        plan.rank_blocks = RankSummaryBlocks(layout.offsets, cu.device)
    plan.offset_tensors = (cu,)
    if plan.rank_blocks is not None:
        plan.offset_tensors += tuple(block.cu for block in plan.rank_blocks.blocks)
    if plan.doc_boundary is not None:
        plan.offset_tensors += tuple(run.cu for run in plan.doc_boundary.runs)
    for boundary in plan.boundaries_by_heads.values():
        if boundary is not None:
            plan.offset_tensors += tuple(run.cu for run in boundary.runs)
    if plan.piece_exchange is not None:
        plan.compact_pieces = plan.piece_exchange.compact
        if plan.compact_pieces is not None:
            plan.offset_tensors += tuple(b.cu for b in plan.compact_pieces.blocks if b.cu is not None)
        else:
            plan.offset_tensors += (plan.piece_exchange.cu,)
    elif plan.compact_pieces is not None:
        plan.offset_tensors += tuple(b.cu for b in plan.compact_pieces.blocks if b.cu is not None)
    plan.ready = torch.cuda.current_stream(cu.device).record_event()
    return plan


@dataclass
class Saved:
    inputs: tuple
    plan: Plan
    seed: torch.Tensor | None
    checkpoints: object
    scale: float
    cadence: int
    stream: torch.cuda.Stream
    piece_transitions: torch.Tensor | None = None
    frames: dict | None = None
    beta_dtype: torch.dtype | None = None
    gate: dict = field(default_factory=dict, repr=False)
    raw_qk: tuple = field(default=(), repr=False)
    raw_gate: torch.Tensor | None = field(default=None, repr=False)
    ready: torch.cuda.Event = field(init=False)

    def __post_init__(self):
        self.ready = self.stream.record_event()


def _rank_boundary(plan, inputs, reverse, scale, cadence, gate, dout=None):
    from . import ops

    q, k, v, g, beta = inputs
    if reverse:
        keep_context = len(plan.layout.offsets) == 2
        summary = ops.kimi_delta_attention_summary_bwd(
            q,
            k,
            g,
            beta,
            dout,
            plan.cu[:2],
            scale=scale,
            plan_name="kda_summary_frost",
            output_transition=True,
            output_context=keep_context,
            **gate,
            checkpoint_every_n_tokens=cadence,
        )
        h, m = summary[:2]
        context = summary[2] if keep_context else None
        peers = plan.layout.following
    else:
        h, m = ops.kimi_delta_attention_summary(k, v, g, beta, plan.cu[-2:], plan_name="kda_summary_frost", **gate)
        peers = plan.layout.preceding
        context = None
    outputs = []
    for local in (h, m):
        wire = local.new_empty((len(plan.ranks), *local.shape[1:]))
        dist.all_gather_into_tensor(wire, local.contiguous(), group=plan.group)
        plan.sent_bytes += local.nbytes * (len(plan.ranks) - 1)
        plan.received_bytes += wire.nbytes - local.nbytes
        outputs.append(wire[peers.start : peers.stop])
    return outputs[0], outputs[1], context


def _qk_l2norm(x, grad=None):
    # The KDA norm adds epsilon to the squared length. Reconstruct the FP32
    # projection in backward rather than projecting with rounded BF16 values.
    value = x.float()
    inv = torch.rsqrt(value.square().sum(-1, keepdim=True) + 1e-6)
    unit = value * inv
    if grad is None:
        return unit.to(x.dtype)
    grad = grad.float()
    return ((grad - unit * (unit * grad).sum(-1, keepdim=True)) * inv).to(x.dtype)


def _hopper_gate(g, gate, grad=None):
    # The Hopper summaries and both local passes must see the same FP32 log
    # decay. Recompute the sigmoid when differentiating the original logits.
    if not gate:
        return g.float() if grad is None else (grad.to(g.dtype),)
    bound = gate["gate_lower_bound"]
    bound = -5.0 if bound is None else float(bound)
    a_log, bias = gate["a_log"], gate["dt_bias"]
    shifted = g.float() if bias is None else g.float() + bias
    amplitude = 1.0 if a_log is None else a_log.exp()[:, None]
    prob = torch.sigmoid(shifted * amplitude)
    if grad is None:
        return prob.mul_(bound)
    dg = torch.ops.aten.sigmoid_backward(grad, prob).mul_(bound).mul_(amplitude)
    if a_log is None and bias is None:
        return (dg.to(g.dtype),)
    da = None if a_log is None else (dg * shifted).sum((0, 2))
    db = None if bias is None else dg.sum(0)
    return dg.to(g.dtype), da, db


@torch.no_grad()
def kda_cp_forward(
    q, k, v, g, beta, *, plan, scale=None, checkpoint_every_n_tokens=None, safe_gate=True, gate_lower_bound=None, a_log=None, dt_bias=None, use_qk_l2norm=False
):
    """Run explicit THD forward and return (output, per-invocation saved state).

    Accepts matching FP16 or BF16 Q/K/V, gate logits (or log gates with safe_gate=False) and activated beta, equal 128-wide
    heads, and checkpoint intervals divisible by 16 (default 16, zero disables periodic checkpoints). The smaller of Hq and Hv must divide the
    larger. Hk must equal either count, and output and dO have max(Hq, Hv) heads.
    SM90 requires BF16 Q/K/V with equal head counts up to 65535 and no periodic checkpoints
    (the default on SM90). Set use_qk_l2norm=True for raw Q/K, including the
    normalization derivative in backward. Otherwise supply normalized Q/K.
    Lazy negative views are materialized before communication.
    Inputs remain live and unmodified through backward. Each process issues calls
    on its current CUDA stream in group order.
    """
    if plan.closed:
        raise ValueError("KDA CP plan is closed")
    tensors = (q, k, v, g, beta)
    if any(x.ndim != dims or x.device != plan.cu.device or x.shape[0] != plan.layout.offsets[-1] for x, dims in zip(tensors, (3, 3, 3, 3, 2))):
        raise ValueError("KDA tensors must have the expected THD/TH rank and match the plan's local slab and device")
    heads = max(q.shape[1], v.shape[1])
    if not min(q.shape[1], v.shape[1]) or heads % min(q.shape[1], v.shape[1]) or k.shape[1] not in (q.shape[1], v.shape[1]):
        raise ValueError("KDA requires compatible Q/K/V head counts")
    if g.shape[1] != heads or beta.shape[1] != heads or any(x.shape[2] != 128 for x in tensors[:4]):
        raise ValueError("KDA CP expects 128-wide heads and one gate and beta per output head")
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype or beta.dtype not in (q.dtype, torch.float32):
        raise ValueError("expected matching half-precision Q/K/V and IO-precision or FP32 beta")
    if g.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("expected FP16, BF16 or FP32 gates")
    if type(safe_gate) is not bool:
        raise TypeError("safe_gate must be a bool")
    if type(use_qk_l2norm) is not bool:
        raise TypeError("use_qk_l2norm must be a bool")
    if plan.hopper and (q.dtype != torch.bfloat16 or q.shape[1] != v.shape[1]):
        raise ValueError("SM90 KDA CP requires BF16 Q/K/V with equal head counts")
    if plan.hopper and heads > 65535:
        raise ValueError("SM90 KDA CP supports at most 65535 heads")
    gate = {}
    if safe_gate:
        for name, param, shape in (("a_log", a_log, (heads,)), ("dt_bias", dt_bias, (heads, 128))):
            if param is not None and (param.device != q.device or param.dtype != torch.float32 or tuple(param.shape) != shape or not param.is_contiguous()):
                raise ValueError(f"{name} must be contiguous FP32 on the input device with shape {shape}")
        gate = dict(safe_gate=True, gate_lower_bound=gate_lower_bound, a_log=a_log, dt_bias=dt_bias)
    elif any(x is not None for x in (a_log, dt_bias, gate_lower_bound)):
        raise ValueError("gate parameters require safe_gate=True")
    scale = k.shape[-1] ** -0.5 if scale is None else scale
    cadence = checkpoint_every_n_tokens
    if cadence is None:
        cadence = 0 if plan.hopper else 16
    if type(cadence) is not int or cadence < 0 or cadence % 16:
        raise ValueError("checkpoint cadence must be zero or a positive multiple of 16")
    if plan.hopper and cadence:
        raise ValueError("SM90 KDA CP requires checkpoint_every_n_tokens=0 or None")
    current = torch.cuda.current_stream(plan.cu.device)
    current.wait_event(plan.ready)
    for tensor in (*tensors, *plan.offset_tensors, *(p for p in (a_log, dt_bias) if p is not None)):
        tensor.record_stream(current)
    # Normalize TMA operands before any receive is posted. Aligned THD views without a negative bit
    # keep their storage. The scalar beta and dbeta adapters require four-byte alignment.
    q, k, v, g = (_aligned_thd(x) for x in tensors[:4])
    if beta.dtype != torch.float32 and (plan.hopper or heads % 2):
        # A token cut can start on an odd halfword, including in the gradient
        # destination. FP32 rows keep all subviews aligned in both directions.
        beta = beta.to(dtype=torch.float32, memory_format=torch.contiguous_format)
    elif beta.is_neg() or beta.data_ptr() % 4:
        beta = beta.clone(memory_format=torch.contiguous_format)
    else:
        beta = beta.contiguous()
    if a_log is not None:
        gate["a_log"] = a_log.resolve_neg()
    if dt_bias is not None:
        # FROST vector-loads the bias with a 16-byte alignment assumption.
        gate["dt_bias"] = _aligned_thd(dt_bias)
    raw_qk = (q, k) if use_qk_l2norm else ()
    if use_qk_l2norm:
        q, k = _qk_l2norm(q), _qk_l2norm(k)
    raw_gate = g if plan.hopper else None
    if plan.hopper:
        # The Hopper kernels and state-only reverse scan index packed rows.
        # Pack once for summaries and local passes, including preactivated inputs.
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        g = _hopper_gate(g, gate).contiguous()
    out, saved = _forward((q, k, v, g, beta), plan, scale, cadence, {} if plan.hopper else gate)
    saved.gate = gate
    saved.raw_qk = raw_qk
    saved.raw_gate = raw_gate
    return out, saved


def _forward(tensors, plan, scale, cadence, gate):
    from . import ops

    boundary = plan.boundary_for_heads(tensors[3].shape[1])
    if boundary is not None:
        return boundary.forward(tensors, plan, scale, cadence, gate)
    if plan.compact_pieces is not None:
        return plan.compact_pieces.forward(tensors, plan, scale, cadence, gate=gate)
    if plan.piece_exchange is not None:
        out, seed, ckpt, transitions = plan.piece_exchange.forward(tensors, plan, scale, cadence, gate)
        return out, Saved(tensors, plan, seed, ckpt, scale, cadence, torch.cuda.current_stream(plan.cu.device), transitions)
    rows, trans, _ = _rank_boundary(plan, tensors, False, scale, cadence, gate)
    if plan.rank_blocks is not None:
        return plan.rank_blocks.forward(tensors, plan, scale, cadence, rows, trans, gate=gate)
    out, _, ckpt, seed = ops.kimi_delta_attention(
        *tensors, plan.cu, scale, plan_name="kda_frost", preceding_state_update=rows, preceding_transition=trans, checkpoint_every_n_tokens=cadence, **gate
    )
    return out, Saved(tensors, plan, seed, ckpt, scale, cadence, torch.cuda.current_stream(plan.cu.device))


def _aligned_thd(tensor):
    # A contiguous view may still have a misaligned storage offset.
    unit = 16 // tensor.element_size()
    strides = tensor.stride()
    if tensor.is_neg() or tensor.data_ptr() % 16 or strides[-1] != 1 or 0 in strides or any(s % unit for s in strides[:-1]):
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor


@torch.no_grad()
def kda_cp_backward(dO, saved):
    """Differentiate this forward and accumulate optional gate parameter gradients over the local slab.

    Materialize lazy negative or incompatible dO views before communication.
    """
    plan = saved.plan
    if plan.closed:
        raise ValueError("KDA CP plan is closed")
    if (
        dO.dtype != saved.inputs[0].dtype
        or dO.device != plan.cu.device
        or dO.shape != (saved.inputs[0].shape[0], saved.inputs[3].shape[1], saved.inputs[2].shape[-1])
    ):
        raise ValueError("dO must match the local KDA output")
    current = torch.cuda.current_stream(plan.cu.device)
    dO.record_stream(current)
    for tensor in (*saved.inputs, *saved.raw_qk, *(p for p in (saved.raw_gate, saved.gate.get("a_log"), saved.gate.get("dt_bias")) if p is not None)):
        tensor.record_stream(current)
    if current != saved.stream:
        current.wait_event(saved.ready)
        for tensor in (*plan.offset_tensors, saved.seed, saved.checkpoints, saved.piece_transitions):
            if tensor is not None:
                tensor.record_stream(current)
        for frame in (saved.frames or {}).values():
            for tensor in frame:
                if tensor is not None:
                    tensor.record_stream(current)
    dO = _aligned_thd(dO)
    if plan.hopper:
        dO = dO.contiguous()
    parameter_grads = None
    if not plan.hopper and (saved.gate.get("a_log") is not None or saved.gate.get("dt_bias") is not None):
        parameter_grads = [None, None]
    grads = _backward(dO, saved, parameter_grads)
    if plan.hopper:
        dg, *params = _hopper_gate(saved.raw_gate, saved.gate, grads[3])
        grads = (*grads[:3], dg, grads[4], *params)
    elif parameter_grads is not None:
        grads = (*grads, *parameter_grads)
    if saved.raw_qk:
        q, k = saved.raw_qk
        return _qk_l2norm(q, grads[0]), _qk_l2norm(k, grads[1]), *grads[2:]
    return grads


def _accumulate_gate_grads(acc, result):
    if acc is not None:
        for i, grad in enumerate(result[6:8]):
            if grad.numel():
                if acc[i] is None:
                    acc[i] = grad
                else:
                    acc[i].add_(grad)


def _backward(dO, saved, parameter_grads):
    plan = saved.plan
    boundary = plan.boundary_for_heads(saved.inputs[3].shape[1])
    if boundary is not None:
        return boundary.backward(dO, saved, parameter_grads)
    if plan.compact_pieces is not None:
        gate = {} if plan.hopper else saved.gate
        return plan.compact_pieces.backward(saved.inputs, plan, saved.scale, saved.cadence, dO, saved, gate=gate, parameter_grads=parameter_grads)
    if saved.piece_transitions is not None:
        return plan.piece_exchange.backward(dO, saved, parameter_grads)
    rows, trans, ctx = _rank_boundary(plan, saved.inputs, True, saved.scale, saved.cadence, saved.gate, dO)
    if plan.rank_blocks is not None:
        return plan.rank_blocks.backward(
            saved.inputs, plan, saved.scale, saved.cadence, rows, trans, dO, saved, gate=saved.gate, parameter_grads=parameter_grads
        )
    result = torch.ops.cudnn.kimi_delta_attention_bwd(
        dO,
        *saved.inputs,
        plan.cu,
        saved.scale,
        composed_initial_state=saved.seed if saved.seed.numel() else None,
        following_state_grad=rows,
        following_transition=trans,
        state_checkpoints=saved.checkpoints if saved.checkpoints.numel() else None,
        checkpoint_every_n_tokens=saved.cadence,
        plan_name="kda_frost",
        context=ctx,
        **saved.gate,
    )
    _accumulate_gate_grads(parameter_grads, result)
    return result[:5]
