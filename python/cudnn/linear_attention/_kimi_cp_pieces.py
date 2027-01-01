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

    def gather_pair(self, h, m, plan):
        """Pack [h, m] into one all_gather_into_tensor when shapes match."""
        if len(self.counts) == 1:
            return h, m
        if h.shape != m.shape or h.dtype != m.dtype:
            return self.gather(h, plan), self.gather(m, plan)
        cap = self.capacity
        if h.shape[0] == cap:
            packed = torch.cat((h, m), dim=0)
        else:
            packed = h.new_zeros((2 * cap, *h.shape[1:]))
            if h.shape[0]:
                packed[: h.shape[0]].copy_(h)
                packed[cap : cap + m.shape[0]].copy_(m)
        out = h.new_empty((len(self.counts), 2, cap, *h.shape[1:]))
        dist.all_gather_into_tensor(out.view(len(self.counts) * 2 * cap, *h.shape[1:]), packed, group=plan.group)
        remote_bytes = packed.nbytes * (len(self.counts) - 1)
        plan.sent_bytes += remote_bytes
        plan.received_bytes += remote_bytes
        if min(self.counts) == cap:
            h_all = out[:, 0].reshape(-1, *h.shape[1:]).contiguous()
            m_all = out[:, 1].reshape(-1, *m.shape[1:]).contiguous()
        else:
            h_all = torch.cat([out[r, 0, :c] for r, c in enumerate(self.counts)])
            m_all = torch.cat([out[r, 1, :c] for r, c in enumerate(self.counts)])
        return h_all, m_all

    def _scan_into(self, h, transitions, states, reverse):
        from .frost.common.piece_chain import build_state_chain, run_state_chain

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
        run_state_chain(self.chains[key], 1, h, transitions, states, None, None, None, torch.cuda.current_stream(self.device).cuda_stream)

    def fold(self, updates, transitions, reverse):
        local = []
        for lo, hi, first, stop in self.spans:
            states = torch.empty_like(updates[lo:hi])
            self._scan_into(updates[lo:hi], transitions[lo:hi], states, reverse)
            local.append(states[first:stop])
        return local[0] if len(local) == 1 else torch.cat(local)

    def forward_seeds(self, h, m, plan):
        updates, transitions = self.gather_pair(h, m, plan)
        if not self.spans:
            return None, None
        return self.fold(updates, transitions, False), transitions

    def backward_seeds(self, g, transitions, plan):
        updates = self.gather(g, plan)
        return self.fold(updates, transitions, True) if self.spans else None


class HeadExchange(PieceScan):
    """Transpose summary rows from [local rank, all heads] to [all ranks, owned heads]."""

    def __init__(self, counts, spans, device, documents, heads, rank):
        super().__init__(counts, spans, device)
        self.documents = documents
        size = len(counts)
        self.splits = None
        if heads % size:
            # Spread extra heads across the group instead of concentrating
            # the longest scans and heaviest receives on the first nodes.
            cuts = [r * heads // size for r in range(size + 1)]
            self.splits = [b - a for a, b in zip(cuts, cuts[1:])]
            self.owned = [self.splits[rank]] * size

    def _exchange(self, x, plan, *, return_seeds=False):
        if self.splits is None:
            out = torch.empty_like(x)
            dist.all_to_all_single(out, x, group=plan.group)
            local_bytes = x.nbytes // len(self.counts)
        else:
            # One split unit is a whole head. The inverse transpose returns
            # each contiguous head range to its original token rank.
            send, recv = (self.owned, self.splits) if return_seeds else (self.splits, self.owned)
            x = x.view(-1, *x.shape[-2:])
            out = x.new_empty((sum(recv), *x.shape[1:]))
            dist.all_to_all_single(out, x, output_split_sizes=recv, input_split_sizes=send, group=plan.group)
            local_bytes = self.owned[0] * x[0].nbytes
        plan.sent_bytes += x.nbytes - local_bytes
        plan.received_bytes += out.nbytes - local_bytes
        return out

    def _return_seeds(self, updates, transitions, plan, reverse):
        # A junction shares one wire row. Visit documents so the nonzero
        # incoming state overwrites the adjacent document's zero initial state.
        states = torch.zeros_like(updates)
        for lo, hi in self.documents if reverse else reversed(self.documents):
            self._scan_into(updates[lo:hi], transitions[lo:hi], states[lo:hi], reverse)
        incoming = self._exchange(states, plan, return_seeds=True).view(1, -1, *states.shape[2:])
        if not self.spans:
            return None
        if len(self.spans) == 1:
            return incoming
        zero = torch.zeros_like(incoming)
        return torch.cat((zero, incoming) if reverse else (incoming, zero))

    def forward_seeds(self, h, m, plan):
        # Even a rank with no crossing fragment owns heads for every document.
        # Keep its shard of M for backward and send only G on the reverse pass.
        _, heads, v, k = h.shape
        packed = torch.cat((h[0], m[0]), dim=1) if len(h) else h.new_zeros((heads, v + k, k))
        rows = self._exchange(packed, plan).view(len(self.counts), -1, v + k, k)
        updates, transitions = (x.contiguous() for x in rows.split((v, k), dim=2))
        return self._return_seeds(updates, transitions, plan, False), transitions

    def backward_seeds(self, g, transitions, plan):
        row = g[0].contiguous() if len(g) else g.new_zeros(g.shape[1:])
        updates = self._exchange(row, plan).view(len(self.counts), -1, *row.shape[1:])
        return self._return_seeds(updates, transitions, plan, True)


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
        first, stop = rank_bases[rank : rank + 2]
        spans = []
        # Each tuple selects a full document and this rank's rows within that document.
        for start, end in zip(bounds, bounds[1:]):
            lo, hi = bisect_left(cuts, start), bisect_left(cuts, end)
            if lo < stop and first < hi:
                spans.append((lo, hi, max(first, lo) - lo, min(stop, hi) - lo))
        super().__init__(part.counts, spans, device)
        self.cu = torch.tensor([t - rank * slab for t in cuts[first : stop + 1]], device=device, dtype=torch.int32)
        # A padded FP32 matrix collective would be larger than a local BF16 THD
        # slab per head. Isolate split documents before allocating any state rows.
        self.compact = None
        if part.compact:
            self.compact = CompactPieces(bounds, cuts, rank_bases, rank, device)

    def forward(self, inputs, plan, scale, cadence, gate):
        from . import ops

        q, k, v, g, beta = inputs
        h, m = ops.kimi_delta_attention_summary(k, v, g, beta, self.cu, plan_name="kda_summary_frost", **gate)
        h_all, m_all = self.gather_pair(h, m, plan)
        seed = self.fold(h_all, m_all, False)
        # A view into a document-wide fold would retain remote ranks' entry states until backward.
        if seed.untyped_storage().nbytes() > seed.nbytes:
            seed = seed.clone()
        out = ops.kimi_delta_attention(q, k, v, g, beta, self.cu, scale, initial_state=seed, plan_name="kda_frost", checkpoint_every_n_tokens=cadence, **gate)
        return out[0], seed, out[2] if cadence else None, m_all

    def backward(self, dout, saved, parameter_grads):
        from . import ops

        q, k, _, g, beta = saved.inputs
        grad = ops.kimi_delta_attention_summary_bwd(
            q, k, g, beta, dout, self.cu, scale=saved.scale, plan_name="kda_summary_frost", checkpoint_every_n_tokens=saved.cadence, **saved.gate
        )
        end = self.fold(self.gather(grad, saved.plan), saved.piece_transitions, True)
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

    def forward(self, inputs, plan, scale, cadence, rows, transitions, *, gate):
        from .kimi_cp import Saved
        from .ops.kda import run_kda_fwd

        q, _, v, g, _ = inputs
        output = q.new_empty((len(q), g.shape[1], v.shape[2]))
        frames = {}
        for i, block in enumerate(self.blocks):
            local = tuple(x[block.tokens] for x in inputs)
            interval = 0 if block.single_chunk else cadence
            out = run_kda_fwd(
                *local,
                block.cu,
                scale,
                preceding_state_update=rows if i == 0 else None,
                preceding_transition=transitions if i == 0 else None,
                checkpoint_every_n_tokens=interval,
                output_buffer=output[block.tokens],
                **gate,
                plan_name="kda_frost",
            )
            frames[i] = (out[3] if out[3].numel() else None, out[2] if interval else None)
        return output, Saved(inputs, plan, None, None, scale, cadence, torch.cuda.current_stream(plan.cu.device), frames=frames)

    def backward(self, inputs, plan, scale, cadence, rows, transitions, dout, saved, *, gate, parameter_grads=None):
        from .ops.kda import _run_kda_bwd_into

        outputs = tuple(x.new_empty(x.shape) for x in inputs)
        for i, block in enumerate(self.blocks):
            local = tuple(x[block.tokens] for x in inputs)
            interval = 0 if block.single_chunk else cadence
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
        return outputs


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

    def forward(self, inputs, plan, scale, cadence, *, gate):
        from . import ops
        from .kimi_cp import Saved
        from .ops.kda import run_kda_fwd

        q, k, v, g, _ = inputs
        output = q.new_empty((len(q), g.shape[1], v.shape[2]))
        # Empty contributions maintain collective order even on ranks outside a crossing document.
        empty = g.new_empty((0, g.shape[1], v.shape[2], k.shape[2]), dtype=torch.float32)
        frames = {}
        for i, block in enumerate(self.blocks):
            interval = 0 if block.single_chunk else cadence
            q, k, v, g, beta = (x[block.tokens] for x in inputs)
            m = None
            boundary = None
            if block.scan is not None:
                if block.cu is None:
                    update = empty
                    m_local = empty
                else:
                    update, m_local = ops.kimi_delta_attention_summary(k, v, g, beta, block.cu, plan_name="kda_summary_frost", **gate)
                    self.forward_summary_tokens += len(q)
                rows, trans = block.scan.gather_pair(update, m_local, plan)
                m = trans
                if block.cu is None:
                    continue
                boundary = block.scan.fold(rows, trans, False)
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
                output_buffer=output[block.tokens],
                **gate,
            )
            frames[i] = (boundary, out[2] if interval else None, m)
        return output, Saved(inputs, plan, None, None, scale, cadence, torch.cuda.current_stream(plan.cu.device), frames=frames)

    def backward(self, inputs, plan, scale, cadence, dout, saved, *, gate, parameter_grads=None):
        from . import ops
        from .ops.kda import _run_kda_bwd_into

        _, k, v, g, _ = inputs
        outputs = tuple(x.new_empty(x.shape) for x in inputs)
        # Empty contributions maintain collective order even on ranks outside a crossing document.
        empty = g.new_empty((0, g.shape[1], v.shape[2], k.shape[2]), dtype=torch.float32)
        for i, block in enumerate(self.blocks):
            interval = 0 if block.single_chunk else cadence
            q, k, v, g, beta = (x[block.tokens] for x in inputs)
            seed, checkpoints, m = saved.frames.get(i, (None, None, None))
            boundary = None
            if block.scan is not None:
                update = empty
                if block.cu is not None:
                    update = ops.kimi_delta_attention_summary_bwd(
                        q, k, g, beta, dout[block.tokens], block.cu, scale=scale, plan_name="kda_summary_frost", checkpoint_every_n_tokens=interval, **gate
                    )
                    self.backward_summary_tokens += len(q)
                rows = block.scan.gather(update, plan)
                if block.cu is None:
                    continue
                boundary = block.scan.fold(rows, m, True)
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
        return outputs


def _fragment_cuts(length, pieces):
    chunks = (length + 15) // 16
    pieces = max(1, min(chunks, pieces))
    return [16 * (i * chunks // pieces) for i in range(pieces)] + [length]


class CrossingPieceExchange:
    """Crossing-only compact piece exchange with wave-optimal cuts and saved transitions.

    Only crossing fragments run summary kernels. Each rank contributes one
    row per direction, [H, M] in forward and G in backward. The scan discards
    padding before saving M with AllGather. Head exchange keeps a shard of M.
    """

    def __init__(self, bounds, size, rank, device, *, head_exchange=False, hopper=False):
        self.local_engine = "kda_hopper_cuda" if hopper else "kda_frost"
        self.summary_engine = "kda_summary_hopper_cuda" if hopper else "kda_summary_frost"
        self.head_exchange = head_exchange
        self.bounds = tuple(bounds)
        self.size = size
        self.rank = rank
        self.device = device
        self.slab = bounds[-1] // size
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count if device.type == "cuda" else 148
        self.forward_summary_tokens = 0
        self.backward_summary_tokens = 0

        # Each active rank has one row after PieceScan removes collective padding.
        self.crossing_docs = []
        self.frag_counts = [0] * size
        for a, b in zip(bounds, bounds[1:]):
            first, last = a // self.slab, (b - 1) // self.slab
            if first != last:
                self.crossing_docs.append((a, b))
                for r in range(first, last + 1):
                    self.frag_counts[r] = 1

        # Only the slab endpoints can cross a rank boundary. Everything
        # between the first and last local document boundaries is independent.
        self.hopper = hopper
        self.blocks = self._local_blocks(256)
        self.max_local_sequences = max((len(b.cu) - 1 for b in self.blocks), default=0)

        self._by_heads = {}
        self._by_heads_ready = {}
        self._local_chains = {}

    def _local_blocks(self, limit):
        lo = self.rank * self.slab
        start = bisect_left(self.bounds, lo)
        stop = bisect_right(self.bounds, lo + self.slab)
        if stop - start < 2:
            return []
        local = [x - lo for x in self.bounds[start:stop]]
        blocks = []
        for batch, short in _local_batches(local, limit):
            cu = torch.tensor([x - batch[0] for x in batch], dtype=torch.int32, device=self.device)
            blocks.append(PieceBlock(slice(batch[0], batch[-1]), cu, None, short))
        return blocks

    def _get_local_chain(self, heads, v, k, pieces, reverse, has_seed, has_tail, emit_summary, emit_states):
        from .frost.common.piece_chain import build_state_chain

        key = (heads, v, k, pieces, reverse, has_seed, has_tail, emit_summary, emit_states)
        chain = self._local_chains.get(key)
        if chain is None:
            chain = build_state_chain(
                heads_out=heads,
                dim_v=v,
                dim_k=k,
                pieces=pieces,
                reverse=reverse,
                transpose=reverse,
                has_seed=has_seed,
                has_tail=has_tail,
                emit_summary=emit_summary,
                emit_states=emit_states,
                device=self.device.index if self.device.index is not None else torch.cuda.current_device(),
                opt_level=2,
            )
            self._local_chains[key] = chain
        return chain

    def uses_head_exchange(self, heads):
        return self.head_exchange and self.size > 1 and heads >= self.size and bool(self.crossing_docs)

    def _schedule_for_heads(self, heads):
        sched = self._by_heads.get(heads)
        if sched is not None:
            ready = self._by_heads_ready.get(heads)
            if ready is not None:
                init_stream, ready_event = ready
                current = torch.cuda.current_stream(self.device)
                if current != init_stream:
                    current.wait_event(ready_event)
            return sched
        from ._kimi_cp_boundary import _middle_piece_count

        # Hopper backward launches one grid.y slot per (sequence, head).
        # Keep the usual blocks when they fit. Cache smaller batches per head
        # count so backward reuses exactly the same cuts as its forward.
        limit = 65535 // heads if self.hopper else None
        blocks = self.blocks
        if limit is not None and self.max_local_sequences > limit:
            blocks = self._local_blocks(limit)

        slab, rank = self.slab, self.rank
        # The exclusive scan needs only the fragment continuing to the next
        # rank in its direction. Two documents meeting on one rank can share
        # that wire slot: neither scan consumes its last update, and the first
        # transition acts on a zero seed. Only interior ranks need the saved M.
        frag_spans = []
        frag_piece_counts = []
        rank_frags = []
        for a, b in self.crossing_docs:
            first, last = a // slab, (b - 1) // slab
            if not first <= rank <= last:
                continue
            lo = max(a - rank * slab, 0)
            hi = min(b - rank * slab, slab)
            length = hi - lo
            pieces = _middle_piece_count(length, heads, self.sms) if length >= 4096 else 1
            if limit is not None:
                pieces = min(pieces, limit)
            cuts = _fragment_cuts(length, pieces)
            rank_frags.append((lo, hi, cuts))
            # All ranks in this document are active, so only its global row base shifts.
            padding = self.frag_counts[:first].count(0)
            frag_spans.append((first - padding, last + 1 - padding, rank - first, rank - first + 1))
            frag_piece_counts.append(len(cuts) - 1)

        # Merge adjacent fragments only when the combined scan fits.
        crossing_runs = []
        for f_lo, f_hi, cuts in rank_frags:
            np = len(cuts) - 1
            if crossing_runs and crossing_runs[-1][1] == f_lo and (limit is None or crossing_runs[-1][3] + np <= limit):
                prev_lo, prev_hi, prev_cuts, prev_np = crossing_runs[-1]
                shift = f_lo - prev_lo
                merged_cuts = prev_cuts + [shift + c for c in cuts[1:]]
                crossing_runs[-1] = (prev_lo, f_hi, merged_cuts, prev_np + np)
            else:
                crossing_runs.append((f_lo, f_hi, list(cuts), np))

        run_objs = []
        for f_lo, f_hi, merged_cuts, np in crossing_runs:
            cu = torch.tensor(merged_cuts, dtype=torch.int32, device=self.device)
            run_objs.append((slice(f_lo, f_hi), cu, np))

        if self.uses_head_exchange(heads):
            documents = [(a // slab, (b - 1) // slab + 1) for a, b in self.crossing_docs]
            scan = HeadExchange(self.frag_counts, frag_spans, self.device, documents, heads, rank)
        else:
            scan = PieceScan(self.frag_counts, frag_spans, self.device)
        sched = (scan, run_objs, tuple(frag_piece_counts), blocks)
        self._by_heads[heads] = sched
        if self.device.type == "cuda" and (run_objs or blocks is not self.blocks):
            init_stream = torch.cuda.current_stream(self.device)
            self._by_heads_ready[heads] = (init_stream, init_stream.record_event())
        return sched

    def _reduce_local_frags(self, vals, trans, frag_piece_counts, reverse, stream_id):
        """Reduce only the outgoing fragment. Local expansion still uses both fragments."""
        pieces = frag_piece_counts[0] if reverse else frag_piece_counts[-1]
        rows = slice(None, pieces) if reverse else slice(-pieces, None)
        if pieces == 1:
            return vals[rows], None if reverse else trans[rows]

        from .frost.common.piece_chain import run_state_chain

        heads, v, k = vals.shape[1:]
        chain = self._get_local_chain(heads, v, k, pieces, reverse, False, True, not reverse, False)
        tail = vals.new_empty((1, heads, v, k))
        summary = None if reverse else trans.new_empty((1, heads, k, k))
        run_state_chain(chain, 1, vals[rows], trans[rows], None, None, tail, summary, stream_id)
        return tail, summary

    def _expand_local_frags(self, vals, trans, frag_seeds, frag_piece_counts, reverse, stream_id):
        from .frost.common.piece_chain import run_state_chain

        heads, v, k = vals.shape[1], vals.shape[2], vals.shape[3]
        out_parts = []
        off = 0
        for idx, np in enumerate(frag_piece_counts):
            seed_i = frag_seeds[idx : idx + 1]
            vh = vals[off : off + np]
            vm = trans[off : off + np]
            off += np
            if np == 1:
                out_parts.append(seed_i)
            else:
                chain = self._get_local_chain(heads, v, k, np, reverse, True, False, False, True)
                states = torch.empty_like(vh)
                run_state_chain(chain, 1, vh, vm, states, seed_i, None, None, stream_id)
                out_parts.append(states)
        return out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=0)

    def forward(self, inputs, plan, scale, cadence, *, gate):
        from . import ops
        from .kimi_cp import Saved
        from .ops.kda import run_kda_fwd

        q, k, v, g, _ = inputs
        heads = g.shape[1]
        scan, crossing_runs, frag_piece_counts, blocks = self._schedule_for_heads(heads)
        current = torch.cuda.current_stream(self.device)
        stream_id = current.cuda_stream
        for _, cu, _ in crossing_runs:
            cu.record_stream(current)

        output = q.new_empty((len(q), heads, v.shape[2]))
        frames = {}

        # ---- 1. Hierarchical crossing exchange: one row per rank and direction --
        crossing_boundary = None
        m_frag_all = None
        h_loc = m_loc = None
        if scan.capacity > 0:
            if crossing_runs:
                h_parts, m_parts = [], []
                for tok_slice, cu, _ in crossing_runs:
                    _, rk, rv, rg, rbeta = (x[tok_slice] for x in inputs)
                    h_p, m_p = ops.kimi_delta_attention_summary(rk, rv, rg, rbeta, cu, plan_name=self.summary_engine, **gate)
                    h_parts.append(h_p)
                    m_parts.append(m_p)
                    self.forward_summary_tokens += len(rk)
                h_loc = h_parts[0] if len(h_parts) == 1 else torch.cat(h_parts, dim=0)
                m_loc = m_parts[0] if len(m_parts) == 1 else torch.cat(m_parts, dim=0)
                h_frag, m_frag = self._reduce_local_frags(h_loc, m_loc, frag_piece_counts, False, stream_id)
            else:
                h_frag = g.new_empty((0, heads, v.shape[2], k.shape[2]), dtype=torch.float32)
                m_frag = g.new_empty((0, heads, k.shape[2], k.shape[2]), dtype=torch.float32)
            frag_seeds, m_frag_all = scan.forward_seeds(h_frag, m_frag, plan)
            if crossing_runs:
                crossing_boundary = self._expand_local_frags(h_loc, m_loc, frag_seeds, frag_piece_counts, False, stream_id)
                if crossing_boundary.untyped_storage().nbytes() > crossing_boundary.nbytes:
                    crossing_boundary = crossing_boundary.clone()
                frames["m_loc"] = (m_loc,)

        # ---- 2. Run local batches (zero summaries, zero communication) ---------------
        for i, block in enumerate(blocks):
            if blocks is not self.blocks:
                block.cu.record_stream(current)
            interval = 0 if block.single_chunk else cadence
            rq, rk, rv, rg, rbeta = (x[block.tokens] for x in inputs)
            out = run_kda_fwd(
                rq,
                rk,
                rv,
                rg,
                rbeta,
                block.cu,
                scale,
                initial_state=None,
                checkpoint_every_n_tokens=interval,
                plan_name=self.local_engine,
                output_buffer=output[block.tokens],
                **gate,
            )
            frames[i] = (None, out[2] if interval else None)

        # ---- 3. Run crossing fragment(s) with exact boundary states ------------------
        row_off = 0
        base_idx = len(blocks)
        for j, (tok_slice, cu, np) in enumerate(crossing_runs):
            rq, rk, rv, rg, rbeta = (x[tok_slice] for x in inputs)
            bnd = crossing_boundary[row_off : row_off + np]
            row_off += np
            if bnd.untyped_storage().nbytes() > bnd.nbytes:
                bnd = bnd.clone()
            out = run_kda_fwd(
                rq,
                rk,
                rv,
                rg,
                rbeta,
                cu,
                scale,
                initial_state=bnd,
                checkpoint_every_n_tokens=cadence,
                plan_name=self.local_engine,
                output_buffer=output[tok_slice],
                **gate,
            )
            frames[base_idx + j] = (bnd, out[2] if cadence else None)

        return output, Saved(inputs, plan, None, None, scale, cadence, current, piece_transitions=m_frag_all, frames=frames)

    def backward(self, inputs, plan, scale, cadence, dout, saved, *, gate, parameter_grads=None):
        from . import ops
        from .ops.kda import _run_kda_bwd_into

        _, k, v, g, _ = inputs
        heads = g.shape[1]
        scan, crossing_runs, frag_piece_counts, blocks = self._schedule_for_heads(heads)
        current = torch.cuda.current_stream(self.device)
        stream_id = current.cuda_stream
        for _, cu, _ in crossing_runs:
            cu.record_stream(current)

        outputs = tuple(x.new_empty(x.shape) for x in inputs)

        # ---- 1. Hierarchical crossing exchange: one row per rank and direction --
        crossing_boundary = None
        m_frag_all = saved.piece_transitions
        m_loc = saved.frames["m_loc"][0] if "m_loc" in saved.frames else None
        g_loc = None
        if scan.capacity > 0:
            if crossing_runs:
                g_parts = []
                for tok_slice, cu, _ in crossing_runs:
                    rq, rk, _, rg, rbeta = (x[tok_slice] for x in inputs)
                    # Forward already saved M. Let Hopper use the ordinary backward's
                    # state-only scan for G, with direct FP32 fallback for unsupported grids.
                    g_parts.append(
                        ops.kimi_delta_attention_summary_bwd(
                            rq,
                            rk,
                            rg,
                            rbeta,
                            dout[tok_slice],
                            cu,
                            scale=scale,
                            plan_name=None if plan.hopper else self.summary_engine,
                            batch_invariant=plan.hopper,
                            checkpoint_every_n_tokens=cadence,
                            **gate,
                        )
                    )
                    self.backward_summary_tokens += len(rq)
                g_loc = g_parts[0] if len(g_parts) == 1 else torch.cat(g_parts, dim=0)
                g_frag, _ = self._reduce_local_frags(g_loc, m_loc, frag_piece_counts, True, stream_id)
            else:
                g_frag = g.new_empty((0, heads, v.shape[2], k.shape[2]), dtype=torch.float32)
            frag_ends = scan.backward_seeds(g_frag, m_frag_all, plan)
            if crossing_runs:
                crossing_boundary = self._expand_local_frags(g_loc, m_loc, frag_ends, frag_piece_counts, True, stream_id)

        # ---- 2. Run local batches (zero summaries, zero communication) ---------------
        for i, block in enumerate(blocks):
            if blocks is not self.blocks:
                block.cu.record_stream(current)
            interval = 0 if block.single_chunk else cadence
            rq, rk, rv, rg, rbeta = (x[block.tokens] for x in inputs)
            _, checkpoints = saved.frames[i]
            result = _run_kda_bwd_into(
                tuple(x[block.tokens] for x in outputs),
                dout[block.tokens],
                rq,
                rk,
                rv,
                rg,
                rbeta,
                block.cu,
                scale,
                initial_state=None,
                d_final_state=None,
                state_checkpoints=checkpoints,
                checkpoint_every_n_tokens=interval,
                plan_name=self.local_engine,
                **gate,
            )
            _accumulate_gate_grads(parameter_grads, result)

        # ---- 3. Run crossing fragment(s) with exact boundary states ------------------
        row_off = 0
        base_idx = len(blocks)
        for j, (tok_slice, cu, np) in enumerate(crossing_runs):
            rq, rk, rv, rg, rbeta = (x[tok_slice] for x in inputs)
            bnd = crossing_boundary[row_off : row_off + np]
            row_off += np
            seed, checkpoints = saved.frames[base_idx + j]
            result = _run_kda_bwd_into(
                tuple(x[tok_slice] for x in outputs),
                dout[tok_slice],
                rq,
                rk,
                rv,
                rg,
                rbeta,
                cu,
                scale,
                initial_state=seed,
                d_final_state=bnd,
                state_checkpoints=checkpoints,
                checkpoint_every_n_tokens=cadence,
                plan_name=self.local_engine,
                **gate,
            )
            _accumulate_gate_grads(parameter_grads, result)

        return outputs
