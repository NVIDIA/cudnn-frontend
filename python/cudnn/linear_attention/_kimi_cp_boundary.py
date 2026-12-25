# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KDA over contiguous document fragments. Only a live document crosses an adjacent CP edge."""

from dataclasses import dataclass

import torch
import torch.distributed as dist

from .kimi_cp import _local_batches


def document_runs(layout, fraction=None):
    """Return token-ordered runs, optionally packing whole documents with crossing ends."""
    bounds = layout.offsets
    left, right = bool(layout.preceding), bool(layout.following)
    if left and right and len(bounds) == 2:
        return [("middle", bounds)]
    # One FP32 state row costs as much as 256 BF16 token rows per head.
    # Limit temporary rows for fragmented layouts. Never split a local document.
    if fraction is not None and (left or right) and 2 < len(bounds) <= 1 + max(16, bounds[-1] // 256):
        cut = min(range(1, len(bounds) - 1), key=lambda i: abs(bounds[i] - fraction * bounds[-1]))
        return [("end" if left else "local", bounds[: cut + 1]), ("start" if right else "local", bounds[cut:])]
    runs = []
    if left:
        runs.append(("end", bounds[:2]))
    local = bounds[int(left) : len(bounds) - int(right)]
    if len(local) > 1:
        runs.append(("local", local))
    if right:
        runs.append(("start", bounds[-2:]))
    return runs


@dataclass
class Run:
    role: str
    tokens: slice
    cu: torch.Tensor
    single_chunk: bool = False


def _pad_state(state, run, *, last=False):
    """Only the crossing document has a nonzero seed or terminal gradient."""
    if state is None or run.cu.numel() == 2:
        return state
    rows = state.new_zeros((run.cu.numel() - 1, *state.shape[1:]))
    (rows[-1:] if last else rows[:1]).copy_(state)
    return rows


def _middle_offsets(tokens, pieces):
    # Every interior piece starts on a complete 16-token KDA chunk.
    chunks = (tokens + 15) // 16
    pieces = min(chunks, pieces)
    return [16 * (i * chunks // pieces) for i in range(pieces)] + [tokens]


def _middle_piece_count(tokens, heads, sms):
    # Pick a chunk-aligned piece count up to 2 waves of SM100 head tiles (which is
    # also 1 full wave for 2-CTA/SM bprop_summary), maximizing SM wave efficiency.
    max_p = max(1, min(8, tokens // 1024))
    if max_p == 1:
        return 1
    cap = min(max_p, max(1, (2 * sms) // heads))
    # Limit to <= 4 pieces for large head counts (>= 64) to keep state-chain tiny.
    if heads >= 64:
        cap = min(cap, 4)
    if cap == 1:
        return 1
    eff_1 = heads / (((heads + sms - 1) // sms) * sms)
    best_eff = eff_1
    effs = [(1, eff_1)]
    for p in range(2, cap + 1):
        if tokens < p * 4096 and p * heads > sms:
            continue
        tiles = p * heads
        waves = (tiles + sms - 1) // sms
        eff = tiles / (waves * sms)
        effs.append((p, eff))
        if eff > best_eff:
            best_eff = eff
    # Only split beyond 1 piece if wave efficiency improves meaningfully (or fills 2-CTA wave cleanly).
    if best_eff <= eff_1 + 0.05:
        return 1
    return max(p for p, eff in effs if eff >= best_eff - 0.02)


class BoundaryExchange:
    def __init__(self, plan, device, *, batched, fraction=None, middle_pieces=1, links=None):
        self.batched = batched
        self.fraction = fraction
        self.runs = []
        self.by_role = {}
        self.local_runs = []
        self.middle_runs = {}
        self.middle_sms = None
        for role, bounds in document_runs(plan.layout, fraction):
            if role == "local":
                for batch, short in _local_batches(bounds):
                    offsets = [x - batch[0] for x in batch]
                    run = Run(role, slice(batch[0], batch[-1]), torch.tensor(offsets, device=device, dtype=torch.int32), short)
                    self.local_runs.append(run)
                    self.runs.append(run)
                continue
            tokens = slice(bounds[0], bounds[-1])
            offsets = [x - bounds[0] for x in bounds]
            counts = (1,)
            if role == "middle":
                if middle_pieces is None:
                    self.middle_sms = torch.cuda.get_device_properties(device).multi_processor_count
                    max_count = min(8, max(1, offsets[-1] // 1024))
                    counts = tuple(range(1, max_count + 1))
                else:
                    counts = (middle_pieces,)
            for count in counts:
                cuts = _middle_offsets(offsets[-1], count) if role == "middle" else offsets
                run = Run(role, tokens, torch.tensor(cuts, device=device, dtype=torch.int32))
                self.runs.append(run)
                if role == "middle":
                    self.middle_runs[len(cuts) - 1] = run
                self.by_role.setdefault(role, run)
        self.device = device
        rank = dist.get_rank(plan.group)
        self.links = {} if links is None else links
        # Use the existing CP group. Creating overlapping NCCL groups here would require participation outside this plan.
        for direction, needed in ((-1, plan.layout.preceding), (1, plan.layout.following)):
            if needed and links is None:
                peer = plan.ranks[rank + direction]
                self.links[direction] = (peer, plan.group, torch.cuda.Stream(device=device))
        self.forward_summary_tokens = 0
        self.backward_summary_tokens = 0

    @property
    def _batch_pair(self):
        return self.batched and ("middle" not in self.by_role) and (-1 in self.links) and (1 in self.links)

    def middle_run(self, heads):
        run = self.by_role.get("middle")
        if run is None or self.middle_sms is None:
            return run
        return self.middle_runs[_middle_piece_count(run.tokens.stop - run.tokens.start, heads, self.middle_sms)]

    def execution_runs(self, heads, *, reverse=False):
        first, last = ("end", "start") if reverse else ("start", "end")
        if first in self.by_role:
            yield self.by_role[first]
        yield from self.local_runs
        middle = self.middle_run(heads)
        if middle is not None:
            yield middle
        if last in self.by_role:
            yield self.by_role[last]

    def exchange(self, direction, incoming, outgoing, plan):
        """Post ready messages together on a stream ordered after the producer."""
        jobs = []
        peer = group = stream = None
        if incoming is not None:
            peer, group, stream = self.links[-direction]
            jobs.append(dist.P2POp(dist.irecv, incoming, peer, group))
            plan.received_bytes += incoming.nbytes
        if outgoing is not None:
            peer, group, stream = self.links[direction]
            jobs.append(dist.P2POp(dist.isend, outgoing, peer, group))
            plan.sent_bytes += outgoing.nbytes
        if not jobs or stream is None:
            return []
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            if self.batched:
                works = dist.batch_isend_irecv(jobs)
            else:
                (job,) = jobs
                works = [job.op(job.tensor, peer, group)]
            for job in jobs:
                job.tensor.record_stream(stream)
        return works

    def receive(self, direction, inputs, plan):
        if direction not in self.links:
            return None, ()
        _, k, v, g, _ = inputs
        state = torch.empty((1, g.shape[1], v.shape[2], k.shape[2]), device=self.device, dtype=torch.float32)
        if self._batch_pair and -direction in self.links:
            # Different documents cross the two edges. Post the receive when the send is ready.
            return state, ()
        return state, self.exchange(-direction, state, None, plan)

    def compose(self, update, transition, seed, reverse):
        from .frost.common.piece_chain import build_state_chain, run_state_chain

        pieces, heads, v, k = update.shape
        chain = build_state_chain(
            heads_out=heads,
            dim_v=v,
            dim_k=k,
            pieces=pieces,
            reverse=reverse,
            transpose=reverse,
            has_seed=True,
            has_tail=True,
            emit_summary=False,
            emit_states=pieces > 1,
            device=self.device.index,
            opt_level=2,
        )
        states = torch.empty_like(update) if pieces > 1 else None
        tail = torch.empty_like(seed)
        run_state_chain(chain, 1, update, transition, states, seed, tail, None, torch.cuda.current_stream(self.device).cuda_stream)
        return tail, states if states is not None else seed

    def forward(self, inputs, plan, scale, cadence, gate):
        from . import ops
        from .kimi_cp import Saved
        from .ops.kda import run_kda_fwd

        seed, recv = self.receive(-1, inputs, plan)
        q, _, v, g, _ = inputs
        output = q.new_empty((len(q), g.shape[1], v.shape[-1]))
        frames = {}
        m = None
        send = ()
        for run in self.execution_runs(g.shape[1]):
            role = run.role
            interval = 0 if run.single_chunk else cadence
            q, k, v, g, beta = (x[run.tokens] for x in inputs)
            if role == "middle":
                h, m = ops.kimi_delta_attention_summary(k, v, g, beta, run.cu, plan_name="kda_summary_frost", **gate)
                self.forward_summary_tokens += len(k)
            incoming = None
            if role in ("middle", "end"):
                for work in recv:
                    work.wait()
                incoming = seed
            if role == "middle":
                tail, incoming = self.compose(h, m, seed, False)
                send = self.exchange(1, None, tail, plan)
            result = run_kda_fwd(
                q,
                k,
                v,
                g,
                beta,
                run.cu,
                scale,
                plan_name="kda_frost",
                initial_state=incoming if role == "middle" else _pad_state(incoming, run),
                output_final_state=role == "start",
                checkpoint_every_n_tokens=interval,
                output_buffer=output[run.tokens],
                **gate,
            )
            if role == "start":
                if self._batch_pair and seed is not None:
                    recv = self.exchange(1, seed, result[1][-1:], plan)
                else:
                    send = self.exchange(1, None, result[1][-1:], plan)
            frames[run.tokens.start] = (incoming, result[2] if interval else None)
        for work in send:
            work.wait()
        return output, Saved(inputs, plan, None, None, scale, cadence, torch.cuda.current_stream(self.device), piece_transitions=m, frames=frames)

    def backward(self, dout, saved, parameter_grads):
        from .kimi_cp import _accumulate_gate_grads
        from . import ops
        from .ops.kda import _run_kda_bwd_into

        plan = saved.plan
        end, recv = self.receive(1, saved.inputs, plan)
        grads = tuple(x.new_empty(x.shape) for x in saved.inputs)
        send = ()
        for run in self.execution_runs(saved.inputs[3].shape[1], reverse=True):
            role = run.role
            interval = 0 if run.single_chunk else saved.cadence
            q, k, v, g, beta = (x[run.tokens] for x in saved.inputs)
            dy = dout[run.tokens]
            seed, checkpoints = saved.frames[run.tokens.start]
            if role == "middle":
                grad = ops.kimi_delta_attention_summary_bwd(
                    q, k, g, beta, dy, run.cu, scale=saved.scale, plan_name="kda_summary_frost", checkpoint_every_n_tokens=saved.cadence, **saved.gate
                )
                self.backward_summary_tokens += len(q)
            terminal = None
            if role in ("start", "middle"):
                for work in recv:
                    work.wait()
                terminal = end
            if role == "middle":
                tail, terminal = self.compose(grad, saved.piece_transitions, end, True)
                send = self.exchange(-1, None, tail, plan)
            result = _run_kda_bwd_into(
                tuple(x[run.tokens] for x in grads),
                dy,
                q,
                k,
                v,
                g,
                beta,
                run.cu,
                saved.scale,
                initial_state=seed if role == "middle" else _pad_state(seed, run),
                plan_name="kda_frost",
                d_final_state=terminal if role == "middle" else _pad_state(terminal, run, last=True),
                state_checkpoints=checkpoints,
                checkpoint_every_n_tokens=interval,
                **saved.gate,
            )
            _accumulate_gate_grads(parameter_grads, result)
            if role == "end":
                if self._batch_pair and end is not None:
                    recv = self.exchange(-1, end, result[5][:1], plan)
                else:
                    send = self.exchange(-1, None, result[5][:1], plan)
        for work in send:
            work.wait()
        return grads
