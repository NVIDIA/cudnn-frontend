# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordered per-document scans over KDA summaries of contiguous token pieces."""

from bisect import bisect_left, bisect_right

import torch
import torch.distributed as dist


class PieceExchange:
    def __init__(self, bounds, size, rank, pieces_per_rank, device):
        slab = bounds[-1] // size
        # Keep the original document boundaries and add cuts on KDA chunk boundaries.
        pieces_per_rank = min(pieces_per_rank, slab)
        cuts = set(bounds)
        for r in range(size):
            start = r * slab
            cuts.add(start)
            for j in range(1, pieces_per_rank):
                nominal = start + j * slab // pieces_per_rank
                doc_start = max(start, bounds[bisect_right(bounds, nominal) - 1])
                cuts.add(doc_start + (nominal - doc_start) // 16 * 16)
        cuts = sorted(cuts)
        rank_bases = [bisect_left(cuts, r * slab) for r in range(size + 1)]
        self.counts = [hi - lo for lo, hi in zip(rank_bases, rank_bases[1:])]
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

    def gather(self, x, plan):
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

    def forward(self, inputs, plan, scale, cadence):
        from . import ops

        q, k, v, g, beta = inputs
        h, m = ops.kimi_delta_attention_summary(k, v, g, beta, self.cu, plan_name="kda_summary_frost")
        seed = self.fold(self.gather(h, plan), self.gather(m, plan), False)
        # A view into a document-wide fold would retain remote ranks' entry states until backward.
        if seed.untyped_storage().nbytes() > seed.nbytes:
            seed = seed.clone()
        out = ops.kimi_delta_attention(q, k, v, g, beta, self.cu, scale, initial_state=seed, plan_name="kda_frost", checkpoint_every_n_tokens=cadence)
        return out[0], seed, out[2] if cadence else None, m

    def backward(self, dout, saved):
        from . import ops

        q, k, _, g, beta = saved.inputs
        grad = ops.kimi_delta_attention_summary_bwd(
            q, k, g, beta, dout, self.cu, scale=saved.scale, plan_name="kda_summary_frost", checkpoint_every_n_tokens=saved.cadence
        )
        end = self.fold(self.gather(grad, saved.plan), self.gather(saved.piece_transitions, saved.plan), True)
        return torch.ops.cudnn.kimi_delta_attention_bwd(
            dout,
            *saved.inputs,
            self.cu,
            saved.scale,
            initial_state=saved.seed,
            plan_name="kda_frost",
            d_final_state=end,
            state_checkpoints=saved.checkpoints,
            checkpoint_every_n_tokens=saved.cadence,
        )[:5]
