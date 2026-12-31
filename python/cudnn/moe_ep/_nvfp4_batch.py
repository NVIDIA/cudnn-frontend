# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Windowed expert dgrad. A 256-row segment belongs to exactly one expert."""

import torch
from cuda.bindings import driver as cuda

from ._nvfp4 import mma_operand
from ._nvfp4_pack import DualPack, GatherSwizzleX, RecomputePreScaleAndPackA, SwiGLUBackward, SwiGLUBackwardExactDguAndPackA
from ._nvfp4_peer import PeerDgradStore, PeerKernels


class WindowDgrad:
    def __init__(
        self,
        state,
        tiles,
        n,
        k,
        input_type,
        data_name,
        scale_name,
        activation=None,
        peers=None,
        peer_store=None,
        persistent=False,
        local_pre=False,
        fused_grouped_a=False,
        fused_grouped_out=False,
        track_dgu_amax=False,
        indexed_by_base=False,
    ):
        rows = tiles * 256
        gemm = state.gemms[256, n, k]
        self.gemm = gemm
        self.direct = gemm.compile_dgrad(state.topology.experts_per_rank, n, k, tiles, live=state.bounded_groups, peer_store=peer_store)
        device = state.device
        if peer_store is None:
            self.out = torch.empty((1, rows, n), dtype=torch.float32, device=device).permute(1, 2, 0)
        elif state.exchange.dx.nbytes >= rows * n * 4:
            # The GEMM needs the logical C layout. The custom store owns the
            # writes, so the local rank's symmetric route plane can back this view.
            self.out = state.exchange.dx.view(torch.uint8).reshape(-1)[: rows * n * 4].view(torch.float32).view(1, rows, n).permute(1, 2, 0)
        else:
            self.out = torch.empty((1, rows, n), dtype=torch.float32, device=device).permute(1, 2, 0)
        self.pack = DualPack(
            k,
            rows,
            input_type,
            device,
            state.write_window,
            data_name,
            scale_name,
            activation=activation,
            peers=peers,
            masked=state.bounded_groups,
            persistent=persistent,
            stochastic_rounding=state.path.stochastic_rounding,
            rht_wgrad=state.path.rht_wgrad,
            rht_sign_mask=state.path.rht_sign_mask,
            local_pre=local_pre,
            fused_grouped_a=fused_grouped_a,
            fused_grouped_out=fused_grouped_out,
            windowed_grouped=state.windowed_wgrad,
            track_dgu_amax=track_dgu_amax,
            indexed_by_base=indexed_by_base,
        )

    def run(self, x, norm, bank, experts, table, base, offset, mma_ready=None, dest=None, rng_state=None, *, grouped_a=None, group_ends=None):
        self.pack.run(x, norm, table, base, offset, rng_state=rng_state, grouped_a=grouped_a, experts=experts, group_ends=group_ends)
        return self.multiply(bank, experts, mma_ready, dest)

    def multiply(self, bank, experts, mma_ready=None, dest=None, packed=None, route=()):
        bank_data, bank_sf = bank if isinstance(bank, tuple) else (bank, self.gemm.expert_sf)
        payload, sf = (self.pack.payload, self.pack.sf) if packed is None else packed
        out = self.out if dest is None else dest
        if mma_ready is not None:
            mma_ready.record(torch.cuda.current_stream())
        self.direct(
            mma_operand(payload),
            bank_data,
            sf,
            bank_sf,
            out,
            self.gemm.amax,
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
            experts,
            *route,
        )
        return out.squeeze(-1)


class BackwardWindow:
    def __init__(self, state, tiles):
        self.tiles = tiles
        h, i, rows, device = state.h, state.i, tiles * 256, state.device
        peers = (state.topology.ep_size, state.max_tokens, state.k) if state.bounded_groups or state.window >= 64 else None
        self.fc2 = WindowDgrad(
            state,
            tiles,
            i,
            h,
            torch.bfloat16,
            "fc2_b",
            "fc2_sfb",
            peers=peers,
            persistent=state.long_recv_overlap,
            fused_grouped_out=state.fused_grouped_out,
        )
        self.recompute_fc1 = state.recompute_fc1
        self.exact_dgu = state.exact_dgu
        field = 0 if self.recompute_fc1 else state.read_window.names.index("fc1_preact")
        activation = (state.path.gate_up_clamp, field, state.read_window.count) if (i % 256 == 0 and not self.exact_dgu) else None
        direct_return = state.direct_return
        peer_store = PeerDgradStore(state.topology.ep_size, state.max_tokens * state.k, h) if direct_return else None
        self.fc1 = WindowDgrad(
            state,
            tiles,
            h,
            2 * i,
            torch.bfloat16 if self.exact_dgu else torch.float32,
            "fc1_b",
            "fc1_sfb",
            activation=activation,
            peer_store=peer_store,
            local_pre=self.recompute_fc1,
            fused_grouped_a=state.fused_recomp_grouped,
            fused_grouped_out=state.fused_grouped_out,
            track_dgu_amax=(state.path.dgu_norm is None and not self.exact_dgu),
            indexed_by_base=self.exact_dgu,
        )
        self.activation = None
        self.exact_swiglu = None
        if self.exact_dgu:
            if state.direct_pack_a:
                self.exact_swiglu = SwiGLUBackwardExactDguAndPackA(
                    i,
                    rows,
                    state.path.gate_up_clamp,
                    field,
                    state.read_window.count,
                    state.write_window,
                    device,
                    masked=state.bounded_groups,
                    rht_wgrad=state.path.rht_wgrad,
                    rht_sign_mask=state.path.rht_sign_mask,
                    fused_grouped_a=state.fused_grouped_out,
                    windowed_grouped=state.windowed_wgrad,
                )
            else:
                self.exact_swiglu = SwiGLUBackward(
                    i,
                    state.path.gate_up_clamp,
                    device,
                    rows,
                    record_field=field,
                    fields=state.read_window.count,
                    track_dgu_amax=True,
                    indexed_out=True,
                    out_bf16=True,
                    masked=state.bounded_groups,
                )
        elif activation is None:
            self.activation = SwiGLUBackward(
                i,
                state.path.gate_up_clamp,
                device,
                rows,
                record_field=None if self.recompute_fc1 else field,
                fields=0 if self.recompute_fc1 else state.read_window.count,
                track_dgu_amax=state.path.dgu_norm is None,
            )
        self.recomp_gather = None
        self.recomp_gathered = None
        self.recomp_pack_a = None
        self.recomp_pre_deint = None
        self.recomp_da_scaled = None
        if self.recompute_fc1:
            self.recomp_gather = GatherSwizzleX(h, rows, device, indirect_k=state.k if state.compact_fc1_a else 0, masked=state.bounded_groups)
            self.gathered = [torch.cuda.Event() for _ in range(2)]
            self.recomp_gathered = [
                (self.recomp_gather.payload, self.recomp_gather.sf),
                (torch.empty_like(self.recomp_gather.payload), torch.zeros_like(self.recomp_gather.sf)),
            ]
            self.recomp_gemm = state.recomp_fc1_gemm
            self.recomp_direct = self.recomp_gemm.compile_dgrad(state.topology.experts_per_rank, 2 * i, h, tiles, live=state.bounded_groups)
            self.recomp_pre = torch.empty((1, rows, 2 * i), dtype=torch.float32, device=device).permute(1, 2, 0)
            if self.activation is not None:
                self.recomp_pre_deint = torch.empty((rows, 2 * i), dtype=torch.float32, device=device)
                self.recomp_da_scaled = torch.empty((rows, i), dtype=torch.float32, device=device)
                self.recomp_pack_a = RecomputePreScaleAndPackA(
                    i,
                    rows,
                    state.path.gate_up_clamp,
                    state.write_window,
                    rht_wgrad=state.path.rht_wgrad,
                    rht_sign_mask=state.path.rht_sign_mask,
                )
        self.packed = None
        if peers is None:
            self.dy = [torch.empty((rows, h), dtype=torch.bfloat16, device=device) for _ in range(2)]
        else:
            pack = self.fc2.pack
            self.packed = [(pack.payload, pack.sf), (torch.empty_like(pack.payload), torch.zeros_like(pack.sf))]
        self.p = [torch.empty(rows, dtype=torch.float32, device=device) for _ in range(2)]
        self.dp = [torch.empty_like(p) for p in self.p]
        k = PeerKernels(state.max_tokens, h, state.k)
        self.notify = None
        if direct_return:
            self.notify = state.exchange.compile_notification(k, rows)
            self.dx_peers = state.exchange.ptrs + k.dx
        else:
            self.get, self.put = state.exchange.compile_transfer(k, rows, scale_dx=True)
        self.received = [torch.cuda.Event() for _ in self.p]
        self.mma_ready = [torch.cuda.Event() for _ in self.p]
        self.ready = [torch.cuda.Event() for _ in self.p]
        self.sent = [torch.cuda.Event() for _ in self.p]
        self.dx = [self.fc1.out, self.fc1.out if direct_return else torch.empty_like(self.fc1.out)]

    def run(
        self,
        state,
        record,
        divisors,
        banks,
        overlap,
        experts,
        width,
        *,
        fc1_fwd_bank=None,
        fc1_fwd_sf=None,
        fc1_interleaved=False,
    ):
        # Separate pairs of receive and return buffers allow both transfers
        # to run alongside dgrad. Join the writer before reusing a window.
        main = torch.cuda.current_stream()
        exchange = state.exchange
        reader = exchange.get_stream if overlap else main
        writer = exchange.put_stream if overlap else main
        reader.wait_stream(main)
        writer.wait_stream(main)
        t = self.tiles
        norm_slots = state.norm_slots
        rows = t * 256
        groups = width // t
        base = state.bounds if state.bounded_groups else state.run_base
        rng_state = state.rng_state
        g_ends = state.window_ends if state.windowed_wgrad else (state.group_ends if (state.fused_recomp_grouped or state.fused_grouped_out) else None)

        def receive(group):
            buffer = group % 2
            slots = record.route_slots[group * rows : (group + 1) * rows]
            if self.packed is None:
                self.get(exchange.ptrs, slots, self.dy[buffer], self.p[buffer], cuda.CUstream(reader.cuda_stream))
            else:
                # For long wide batches where dgrad reserves 12 communication SMs,
                # cap overlapped receive CTAs to 256 so swiglu_pack and FC1 dgrad
                # co-schedule without SM starvation.
                max_ctas = 256 if (overlap and group > 0 and state.long_recv_overlap) else 0
                self.fc2.pack.receive(
                    exchange.ptrs,
                    slots,
                    self.p[buffer],
                    self.packed[buffer],
                    norm_slots["dy"],
                    state.write_window.external,
                    base,
                    group * t,
                    cuda.CUstream(reader.cuda_stream),
                    max_ctas=max_ctas,
                    rng_state=rng_state,
                    grouped_a=state.grouped[1].a if state.fused_grouped_out else None,
                    experts=experts[group * t : (group + 1) * t] if state.fused_grouped_out else None,
                    group_ends=g_ends if state.fused_grouped_out else None,
                )
            self.received[buffer].record(reader)
            if self.recompute_fc1:
                self.recomp_gather.run(state.recomp_x_ptrs, slots, base, group * t, out=self.recomp_gathered[buffer], stream=reader)
                self.gathered[buffer].record(reader)

        def publish(group, dx):
            slots = record.route_slots[group * rows : (group + 1) * rows]
            stream = cuda.CUstream(writer.cuda_stream)
            if self.notify is None:
                self.put(exchange.ptrs, slots, dx, self.dp[group % 2], exchange.gen, divisors[:1], stream)
            else:
                self.notify(exchange.ptrs, slots, self.dp[group % 2], stream)
            self.sent[group % 2].record(writer)

        receive(0)
        for group in range(groups):
            buffer = group % 2
            offset = group * t
            e = experts[offset : offset + t]
            route = (base, offset) if state.bounded_groups else ()
            main.wait_event(self.received[buffer])
            if self.packed is None:
                da = self.fc2.run(
                    self.dy[buffer],
                    norm_slots["dy"],
                    banks[1],
                    e,
                    state.write_window.external,
                    base,
                    offset,
                    self.mma_ready[buffer],
                    rng_state=rng_state,
                    grouped_a=state.grouped[1].a if state.fused_grouped_out else None,
                    group_ends=g_ends if state.fused_grouped_out else None,
                )
            else:
                da = self.fc2.multiply(banks[1], e, self.mma_ready[buffer], packed=self.packed[buffer], route=route)
            if group + 1 < groups:
                # The previous group's FC1 recompute and activation precede
                # this event on main. The reader can reuse both of that
                # group's buffers while the current FC2 MMA runs.
                reader.wait_event(self.mma_ready[buffer])
                receive(group + 1)
            if group >= 2:
                # The previous owner of this dX/dp buffer may still be returning it.
                main.wait_event(self.sent[buffer])

            slots_g = record.route_slots[group * rows : (group + 1) * rows]
            pre_source = state.read_window.external
            if self.recompute_fc1:
                main.wait_event(self.gathered[buffer])
                rx, rxsf = self.recomp_gathered[buffer]
                self.recomp_direct(
                    mma_operand(rx),
                    fc1_fwd_bank,
                    rxsf,
                    fc1_fwd_sf,
                    self.recomp_pre,
                    self.recomp_gemm.amax,
                    cuda.CUstream(main.cuda_stream),
                    e,
                    *route,
                )
                pre_2d = self.recomp_pre.squeeze(-1)
                if self.activation is not None:
                    if fc1_interleaved:
                        self.recomp_pre_deint.view(rows, 2, (2 * state.i) // 32, 16).copy_(pre_2d.view(rows, (2 * state.i) // 32, 2, 16).transpose(1, 2))
                        pre_2d = self.recomp_pre_deint
                    self.recomp_pack_a.run(
                        pre_2d,
                        self.p[buffer],
                        slots_g,
                        e,
                        state.recomp_alpha,
                        norm_slots["a_wgrad"],
                        state.write_window.external,
                        base if state.bounded_groups else state.recomp_bounds,
                        offset,
                    )
                pre_source = pre_2d

            if self.activation is None:
                self.fc1.pack.run_swiglu(
                    pre_source,
                    da,
                    self.p[buffer],
                    slots_g,
                    divisors[1:2],
                    norm_slots["dgu"],
                    state.write_window.external,
                    base,
                    offset,
                    self.dp[buffer],
                    rng_state=rng_state,
                    recomp_experts=e if (self.recompute_fc1 or state.fused_grouped_out) else None,
                    recomp_alpha=state.recomp_alpha if self.recompute_fc1 else None,
                    a_norm=norm_slots["a_wgrad"] if self.recompute_fc1 else None,
                    interleaved_pre=fc1_interleaved,
                    grouped_b=state.grouped[1].b if state.fused_recomp_grouped else None,
                    grouped_a=state.grouped[0].a if state.fused_grouped_out else None,
                    group_ends=g_ends,
                    dgu_amax_out=state._dgu_amax,
                )
                if self.notify is not None:
                    route = (*route, (self.dx_peers, slots_g, divisors[:1]))
                dx = self.fc1.multiply(banks[0], e, dest=self.dx[buffer], route=route)
            else:
                if self.recompute_fc1:
                    torch.div(da, divisors[1], out=self.recomp_da_scaled)
                    dgu = self.activation.run(pre_source, self.recomp_da_scaled, self.p[buffer], self.dp[buffer], slots_g, dgu_amax_out=state._dgu_amax)
                else:
                    dgu = self.activation.run(
                        pre_source, da, self.p[buffer], self.dp[buffer], slots_g, base.view(1), offset, divisors[1:2], dgu_amax_out=state._dgu_amax
                    )
                dx = self.fc1.run(
                    dgu,
                    norm_slots["dgu"],
                    banks[0],
                    e,
                    state.write_window.external,
                    base,
                    offset,
                    dest=self.dx[buffer],
                    rng_state=rng_state,
                    grouped_a=state.grouped[0].a if state.fused_grouped_out else None,
                    group_ends=g_ends if state.fused_grouped_out else None,
                )
            self.ready[buffer].record(main)
            writer.wait_event(self.ready[buffer])
            publish(group, dx)
        main.wait_stream(writer)

    def run_pass1(self, state, record, divisors, banks, overlap, experts, width):
        """Pass 1 of exact dGU current scaling: FC2 dgrad + SwiGLU backward -> BF16 dGU + exact amax + dp (+ direct A pack)."""
        main = torch.cuda.current_stream()
        exchange = state.exchange
        reader = exchange.get_stream if overlap else main
        reader.wait_stream(main)
        t = self.tiles
        norm_slots = state.norm_slots
        rows = t * 256
        groups = width // t
        base = state.bounds if state.bounded_groups else state.run_base
        rng_state = state.rng_state
        g_ends = state.window_ends if state.windowed_wgrad else (state.group_ends if state.fused_grouped_out else None)

        def receive(group):
            buffer = group % 2
            slots = record.route_slots[group * rows : (group + 1) * rows]
            if self.packed is None:
                self.get(exchange.ptrs, slots, self.dy[buffer], self.p[buffer], cuda.CUstream(reader.cuda_stream))
            else:
                max_ctas = 256 if (overlap and group > 0 and state.long_recv_overlap) else 0
                self.fc2.pack.receive(
                    exchange.ptrs,
                    slots,
                    self.p[buffer],
                    self.packed[buffer],
                    norm_slots["dy"],
                    state.write_window.external,
                    base,
                    group * t,
                    cuda.CUstream(reader.cuda_stream),
                    max_ctas=max_ctas,
                    rng_state=rng_state,
                    grouped_a=state.grouped[1].a if state.fused_grouped_out else None,
                    experts=experts[group * t : (group + 1) * t] if state.fused_grouped_out else None,
                    group_ends=g_ends if state.fused_grouped_out else None,
                )
            self.received[buffer].record(reader)

        receive(0)
        for group in range(groups):
            buffer = group % 2
            offset = group * t
            e = experts[offset : offset + t]
            route = (base, offset) if state.bounded_groups else ()
            main.wait_event(self.received[buffer])
            if self.packed is None:
                da = self.fc2.run(
                    self.dy[buffer],
                    norm_slots["dy"],
                    banks[1],
                    e,
                    state.write_window.external,
                    base,
                    offset,
                    self.mma_ready[buffer],
                    rng_state=rng_state,
                    grouped_a=state.grouped[1].a if state.fused_grouped_out else None,
                    group_ends=g_ends if state.fused_grouped_out else None,
                )
            else:
                da = self.fc2.multiply(banks[1], e, self.mma_ready[buffer], packed=self.packed[buffer], route=route)
            if group + 1 < groups:
                reader.wait_event(self.mma_ready[buffer])
                receive(group + 1)
            slots_g = record.route_slots[group * rows : (group + 1) * rows]
            if state.direct_pack_a:
                self.exact_swiglu.run(
                    state.read_window.external,
                    da,
                    self.p[buffer],
                    slots_g,
                    divisors[1:2],
                    norm_slots["a_wgrad"],
                    state._exact_dgu,
                    state.write_window.external,
                    base,
                    offset,
                    state._exact_dp,
                    state._dgu_amax,
                    experts=e if state.fused_grouped_out else None,
                    grouped_b=state.grouped[1].b if state.fused_grouped_out else None,
                    group_ends=g_ends,
                )
            else:
                self.exact_swiglu.run(
                    state.read_window.external,
                    da,
                    self.p[buffer],
                    state._exact_dp,
                    slots_g,
                    base,
                    offset,
                    divisors[1:2],
                    dgu_amax_out=state._dgu_amax,
                    dgu_out=state._exact_dgu,
                )

    def run_pass2(self, state, record, divisors, banks, overlap, experts, width):
        """Pass 2 of exact dGU current scaling: pack BF16 dGU with exact dgu_norm -> FC1 dgrad -> publish dX/dp."""
        main = torch.cuda.current_stream()
        exchange = state.exchange
        writer = exchange.put_stream if overlap else main
        writer.wait_stream(main)
        t = self.tiles
        norm_slots = state.norm_slots
        rows = t * 256
        groups = width // t
        base = state.bounds if state.bounded_groups else state.run_base
        rng_state = state.rng_state
        g_ends = state.window_ends if state.windowed_wgrad else (state.group_ends if state.fused_grouped_out else None)

        def publish(group, dx, dp_slice):
            slots = record.route_slots[group * rows : (group + 1) * rows]
            stream = cuda.CUstream(writer.cuda_stream)
            if self.notify is None:
                self.put(exchange.ptrs, slots, dx, dp_slice, exchange.gen, divisors[:1], stream)
            else:
                self.notify(exchange.ptrs, slots, dp_slice, stream)
            self.sent[group % 2].record(writer)

        for group in range(groups):
            buffer = group % 2
            offset = group * t
            e = experts[offset : offset + t]
            route = (base, offset) if state.bounded_groups else ()
            if group >= 2:
                main.wait_event(self.sent[buffer])
            slots_g = record.route_slots[group * rows : (group + 1) * rows]
            dp_g = state.window_dp[group * rows : (group + 1) * rows]
            self.fc1.pack.run(
                state._exact_dgu,
                norm_slots["dgu"],
                state.write_window.external,
                base,
                offset,
                rng_state=rng_state,
                grouped_a=state.grouped[0].a if state.fused_grouped_out else None,
                experts=e if state.fused_grouped_out else None,
                group_ends=g_ends if state.fused_grouped_out else None,
            )
            if self.notify is not None:
                route = (*route, (self.dx_peers, slots_g, divisors[:1]))
            dx = self.fc1.multiply(banks[0], e, dest=self.dx[buffer], route=route)
            self.ready[buffer].record(main)
            writer.wait_event(self.ready[buffer])
            publish(group, dx, dp_g)
        main.wait_stream(writer)
