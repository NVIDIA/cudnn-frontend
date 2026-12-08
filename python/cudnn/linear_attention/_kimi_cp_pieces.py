# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordered per-document scans over KDA summaries of contiguous token pieces."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .kimi_cp import _accumulate_gate_grads, _local_batches


class PieceScan:
    def __init__(self, counts, spans, device):
        self.counts = counts
        self.capacity = max(counts)
        self.spans = spans
        self.device = device
        self.chains = {}

    def gather(self, x, plan):
        if len(self.counts) == 1:
            return x
        if x.shape[0] < self.capacity:
            padded = x.new_zeros((self.capacity, *x.shape[1:]))
            padded[: x.shape[0]].copy_(x)
            x = padded
        out = x.new_empty((len(self.counts) * self.capacity, *x.shape[1:]))
        dist.all_gather_into_tensor(out, x.contiguous(), group=plan.group)
        remote_bytes = x.nbytes * (len(self.counts) - 1)
        plan.sent_bytes += remote_bytes
        plan.received_bytes += remote_bytes
        if min(self.counts) != self.capacity:
            out = torch.cat([block[:count] for block, count in zip(out.split(self.capacity), self.counts)])
        return out

    def fold(self, updates, transitions, reverse):
        from .frost.common.piece_chain import build_state_chain, run_state_chain

        local = []
        for lo, hi, first, stop in self.spans:
            h = updates[lo:hi]
            count, heads, v, k = h.shape
            key = (heads, v, k, count, reverse)
            if key not in self.chains:
                self.chains[key] = build_state_chain(
                    heads_out=heads,
                    dim_v=v,
                    dim_k=k,
                    pieces=count,
                    reverse=reverse,
                    transpose=reverse,
                    has_seed=False,
                    has_tail=False,
                    emit_summary=False,
                    device=self.device.index,
                    opt_level=2,
                )
            states = torch.empty_like(h)
            run_state_chain(self.chains[key], 1, h, transitions[lo:hi], states, None, None, None, torch.cuda.current_stream(self.device).cuda_stream)
            local.append(states[first:stop])
        return local[0] if len(local) == 1 else torch.cat(local)


class PiecePartition:
    """Global CPU cuts and padded gather geometry, shared by route selection and execution."""

    def __init__(self, bounds, size, pieces_per_rank, extra_cuts=()):
        slab = bounds[-1] // size
        # Keep the original document boundaries and add cuts on KDA chunk boundaries.
        pieces_per_rank = min(pieces_per_rank, slab)
        cuts = set(bounds).union(extra_cuts)
        for r in range(size):
            start = r * slab
            stop = start + slab
            inner = bounds[bisect_right(bounds, start) : bisect_left(bounds, stop)]
            local = {start, *inner}
            for j in range(1, pieces_per_rank):
                nominal = start + j * slab // pieces_per_rank
                doc_start = max(start, bounds[bisect_right(bounds, nominal) - 1])
                local.add(doc_start + (nominal - doc_start) // 16 * 16)
            # A nominal cut can round onto an existing boundary. Fill missing cuts
            # only when the original placement did not provide the requested count.
            if len(local) < pieces_per_rank:
                available = (cut for lo, hi in zip((start, *inner), (*inner, stop)) for cut in range(lo + 16, hi, 16))
                for cut in available:
                    local.add(cut)
                    if len(local) == pieces_per_rank:
                        break
            cuts.update(local)
        cuts = sorted(cuts)
        rank_bases = [bisect_left(cuts, r * slab) for r in range(size + 1)]
        self.counts = [hi - lo for lo, hi in zip(rank_bases, rank_bases[1:])]
        self.cuts = cuts
        self.rank_bases = rank_bases
        self.slab = slab
        # One FP32 128 x 128 state row per head occupies 256 BF16 token rows.
        self.compact = len(bounds) > 2 and size * max(self.counts) * 256 > slab

    def compact_route(self, bounds):
        """Choose how to avoid one group-wide gather per crossing document."""
        if not self.compact:
            return None
        slab = self.slab
        endpoints = [slab - start % slab + (stop - 1) % slab + 1 for start, stop in zip(bounds, bounds[1:]) if start // slab != (stop - 1) // slab]
        if len(endpoints) < 2:
            return None
        # Each document serializes its producer and consumer. Interior ranks
        # precompute summaries and can forward a state before finishing local KDA.
        return "doc_boundary" if max(endpoints) <= slab else "baseline"


class PieceExchange(PieceScan):
    def __init__(self, bounds, size, rank, pieces_per_rank, device, *, extra_cuts=(), partition=None):
        part = partition if partition is not None else PiecePartition(bounds, size, pieces_per_rank, extra_cuts)
        cuts, rank_bases, slab = part.cuts, part.rank_bases, part.slab
        self.counts = part.counts
        self.capacity = max(self.counts)
        self.device = device
        first, stop = rank_bases[rank : rank + 2]
        self.cu = torch.tensor([t - rank * slab for t in cuts[first : stop + 1]], device=device, dtype=torch.int32)
        self.spans = []
        # Each tuple selects a full document and this rank's rows within that document.
        for start, end in zip(bounds, bounds[1:]):
            lo, hi = bisect_left(cuts, start), bisect_left(cuts, end)
            if lo < stop and first < hi:
                self.spans.append((lo, hi, max(first, lo) - lo, min(stop, hi) - lo))
        self.chains = {}
        # A padded FP32 matrix collective would be larger than a local BF16 THD
        # slab per head. Isolate split documents before allocating any state rows.
        self.compact = None
        if part.compact:
            self.compact = CompactPieces(bounds, cuts, rank_bases, rank, device)

    def forward(self, inputs, plan, scale, cadence, gate):
        from . import ops

        q, k, v, g, beta = inputs
        h, m = ops.kimi_delta_attention_summary(k, v, g, beta, self.cu, plan_name="kda_summary_frost", **gate)
        seed = self.fold(self.gather(h, plan), self.gather(m, plan), False)
        # A view into a document-wide fold would retain remote ranks' entry states until backward.
        if seed.untyped_storage().nbytes() > seed.nbytes:
            seed = seed.clone()
        out = ops.kimi_delta_attention(q, k, v, g, beta, self.cu, scale, initial_state=seed, plan_name="kda_frost", checkpoint_every_n_tokens=cadence, **gate)
        return out[0], seed, out[2] if cadence else None, m

    def backward(self, dout, saved, parameter_grads):
        from . import ops

        q, k, _, g, beta = saved.inputs
        grad = ops.kimi_delta_attention_summary_bwd(
            q, k, g, beta, dout, self.cu, scale=saved.scale, plan_name="kda_summary_frost", checkpoint_every_n_tokens=saved.cadence, **saved.gate
        )
        end = self.fold(self.gather(grad, saved.plan), self.gather(saved.piece_transitions, saved.plan), True)
        result = torch.ops.cudnn.kimi_delta_attention_bwd(
            dout,
            *saved.inputs,
            self.cu,
            saved.scale,
            initial_state=saved.seed,
            plan_name="kda_frost",
            d_final_state=end,
            state_checkpoints=saved.checkpoints,
            checkpoint_every_n_tokens=saved.cadence,
            **saved.gate,
        )
        _accumulate_gate_grads(parameter_grads, result)
        return result[:5]


@dataclass
class PieceBlock:
    tokens: slice
    cu: torch.Tensor | None
    scan: PieceScan | None
    single_chunk: bool = False


class RankSummaryBlocks:
    """Apply one rank-level exchange to bounded local batches on a fragmented slab."""

    def __init__(self, bounds, device):
        self.blocks = []
        for batch, short in _local_batches(bounds):
            cu = torch.tensor([x - batch[0] for x in batch], dtype=torch.int32, device=device)
            self.blocks.append(PieceBlock(slice(batch[0], batch[-1]), cu, None, short))

    def apply(self, inputs, plan, scale, cadence, rows, transitions, dout=None, saved=None, *, gate, parameter_grads=None):
        from .kimi_cp import Saved
        from .ops.kda import _run_kda_bwd_into, run_kda_fwd

        reverse = dout is not None
        q, k, v, g, beta = inputs
        outputs = tuple(x.new_empty(x.shape) for x in inputs) if reverse else (q.new_empty((len(q), g.shape[1], v.shape[2])),)
        frames = {}
        for i, block in enumerate(self.blocks):
            local = tuple(x[block.tokens] for x in inputs)
            interval = 0 if block.single_chunk else cadence
            if reverse:
                seed, checkpoints = saved.frames[i]
                last = i == len(self.blocks) - 1
                result = _run_kda_bwd_into(
                    tuple(x[block.tokens] for x in outputs),
                    dout[block.tokens],
                    *local,
                    block.cu,
                    scale,
                    composed_initial_state=seed,
                    state_checkpoints=checkpoints,
                    checkpoint_every_n_tokens=interval,
                    following_state_grad=rows if last else None,
                    following_transition=transitions if last else None,
                    plan_name="kda_frost",
                    **gate,
                )
                _accumulate_gate_grads(parameter_grads, result)
            else:
                out = run_kda_fwd(
                    *local,
                    block.cu,
                    scale,
                    preceding_state_update=rows if i == 0 else None,
                    preceding_transition=transitions if i == 0 else None,
                    checkpoint_every_n_tokens=interval,
                    output_buffer=outputs[0][block.tokens],
                    **gate,
                    plan_name="kda_frost",
                )
                frames[i] = (out[3] if out[3].numel() else None, out[2] if interval else None)
        if reverse:
            return outputs
        return outputs[0], Saved(inputs, plan, None, None, scale, cadence, torch.cuda.current_stream(plan.cu.device), frames=frames)


class CompactPieces:
    """Exchange only pieces of crossing documents when padded state rows dominate the slab."""

    def __init__(self, bounds, cuts, bases, rank, device):
        self.blocks = []
        self.forward_summary_tokens = self.backward_summary_tokens = 0
        start, stop = bases[rank : rank + 2]
        origin = cuts[start]
        ordinary = []

        def append(local, scan, single_chunk=False):
            if local:
                cu = torch.tensor([x - local[0] for x in local], dtype=torch.int32, device=device)
                tokens = slice(local[0] - origin, local[-1] - origin)
            else:
                cu, tokens = None, slice(0, 0)
            self.blocks.append(PieceBlock(tokens, cu, scan, single_chunk))

        for a, b in zip(bounds, bounds[1:]):
            lo, hi = bisect_left(cuts, a), bisect_left(cuts, b)
            left, right = max(start, lo), min(stop, hi)
            if hi - lo == 1:
                if left < right:
                    if not ordinary:
                        ordinary.append(a)
                    ordinary.append(b)
                continue
            crossed = bisect_right(bases, lo) != bisect_right(bases, hi - 1)
            if not crossed and left >= right:
                continue
            if ordinary:
                for batch, short in _local_batches(ordinary):
                    append(batch, None, short)
                ordinary = []
            counts = [max(0, min(y, hi) - max(x, lo)) for x, y in zip(bases, bases[1:])] if crossed else [hi - lo]
            spans = [(0, hi - lo, left - lo, right - lo)] if left < right else []
            append(cuts[left : right + 1] if spans else [], PieceScan(counts, spans, device))
        if ordinary:
            for batch, short in _local_batches(ordinary):
                append(batch, None, short)

    def apply(self, inputs, plan, scale, cadence, dout=None, saved=None, *, gate, parameter_grads=None):
        from . import ops
        from .kimi_cp import Saved
        from .ops.kda import _run_kda_bwd_into, run_kda_fwd

        reverse = dout is not None
        q, k, v, g, _ = inputs
        outputs = tuple(x.new_empty(x.shape) for x in inputs) if reverse else (q.new_empty((len(q), g.shape[1], v.shape[2])),)
        # Empty contributions maintain collective order even on ranks outside a crossing document.
        empty = g.new_empty((0, g.shape[1], v.shape[2], k.shape[2]), dtype=torch.float32)
        frames = {}
        for i, block in enumerate(self.blocks):
            interval = 0 if block.single_chunk else cadence
            q, k, v, g, beta = (x[block.tokens] for x in inputs)
            seed, checkpoints, m = saved.frames.get(i, (None, None, None)) if reverse else (None, None, None)
            boundary = None
            if block.scan is not None:
                update = empty
                if block.cu is None:
                    m = empty
                elif reverse:
                    update = ops.kimi_delta_attention_summary_bwd(
                        q, k, g, beta, dout[block.tokens], block.cu, scale=scale, plan_name="kda_summary_frost", checkpoint_every_n_tokens=interval, **gate
                    )
                    self.backward_summary_tokens += len(q)
                else:
                    update, m = ops.kimi_delta_attention_summary(k, v, g, beta, block.cu, plan_name="kda_summary_frost", **gate)
                    self.forward_summary_tokens += len(q)
                rows, trans = block.scan.gather(update, plan), block.scan.gather(m, plan)
                if block.cu is None:
                    continue
                boundary = block.scan.fold(rows, trans, reverse)
            if reverse:
                result = _run_kda_bwd_into(
                    tuple(x[block.tokens] for x in outputs),
                    dout[block.tokens],
                    q,
                    k,
                    v,
                    g,
                    beta,
                    block.cu,
                    scale,
                    initial_state=seed,
                    d_final_state=boundary,
                    state_checkpoints=checkpoints,
                    checkpoint_every_n_tokens=interval,
                    plan_name="kda_frost",
                    **gate,
                )
                _accumulate_gate_grads(parameter_grads, result)
            else:
                if boundary is not None and boundary.untyped_storage().nbytes() > boundary.nbytes:
                    boundary = boundary.clone()
                out = run_kda_fwd(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    block.cu,
                    scale,
                    initial_state=boundary,
                    checkpoint_every_n_tokens=interval,
                    plan_name="kda_frost",
                    output_buffer=outputs[0][block.tokens],
                    **gate,
                )
                frames[i] = (boundary, out[2] if interval else None, m)
        if reverse:
            return outputs
        return outputs[0], Saved(inputs, plan, None, None, scale, cadence, torch.cuda.current_stream(plan.cu.device), frames=frames)
