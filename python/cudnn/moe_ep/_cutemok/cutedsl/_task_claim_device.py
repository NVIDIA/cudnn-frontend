# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device operations of the claim-first role and task scheduler (protocol: ``_task_claim``)."""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as _pipeline
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from ._task_claim import CLAIM_RESPONSE_BYTES, COMM_ROLE_INTERLEAVE

assert CLAIM_RESPONSE_BYTES == 16  # one st.async .v4.b32 per CTA

#: The claim response's transport: CUTLASS's PipelineClcFetchAsync, used only for its mbarrier protocol (rank 0's
#: producer_acquire arms CLAIM_RESPONSE_BYTES on every CTA's full barrier, claim_and_broadcast completes them,
#: each CTA's consumer_wait / consumer_release); no Cluster Launch Control instruction is issued.
ClaimPipeline = _pipeline.PipelineClcFetchAsync


@dsl_user_op
def _cluster_sync_release_acquire(*, loc=None, ip=None) -> None:
    """``barrier.cluster.arrive.release`` + ``barrier.cluster.wait.acquire`` (non-aligned)."""
    llvm.inline_asm(
        None,
        [],
        "barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;",
        "~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_and_broadcast_role(counter_address: Int64, role_slot, cluster_size: int, *, loc=None, ip=None) -> None:
    """One thread of CTA rank 0: atomically claim the cluster's role index from ``counter_address`` and store it into
    every CTA's dedicated ``role_slot`` in distributed shared memory."""
    lines = [
        "{",
        ".reg .b32 ticket, dst;",
        "atom.relaxed.gpu.global.add.s32 ticket, [$0], 1;",
    ]
    for rank in range(cluster_size):
        lines += [
            f"mapa.shared::cluster.u32 dst, $1, {rank};",
            "st.shared::cluster.s32 [dst], ticket;",
        ]
    lines.append("}")
    llvm.inline_asm(
        None,
        [
            Int64(counter_address).ir_value(loc=loc, ip=ip),
            role_slot.toint(loc=loc, ip=ip).ir_value(),
        ],
        "\n".join(lines),
        "l,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_volatile_shared_i32(slot, *, loc=None, ip=None) -> Int32:
    result = llvm.inline_asm(
        T.i32(),
        [slot.toint(loc=loc, ip=ip).ir_value()],
        "ld.volatile.shared.s32 $0, [$1];",
        "=r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Int32(result)


@cute.jit
def role_logical(arrival: Int32, comm_clusters: Int32) -> Int32:
    """The logical role of launch arrival ``arrival``: itself, or with COMM_ROLE_INTERLEAVE arrivals 0, 2, ..,
    2 comm - 2 are communication roles 0 .. comm - 1, the odd ones below 2 comm compute roles comm, comm + 1, ..,
    every later arrival compute (logical = arrival).  Distinct roles; a grid of fewer than 2 comm clusters hands out
    only its first ceil(grid / 2) communication roles (a partial grid: correct, its speed no target), and one running
    communication cluster does the whole stream."""
    role = arrival
    if cutlass.const_expr(COMM_ROLE_INTERLEAVE):
        if arrival < Int32(2) * comm_clusters:
            role = arrival >> Int32(1)
            if (arrival & Int32(1)) != Int32(0):
                role = comm_clusters + (arrival >> Int32(1))
    return cute.arch.make_warp_uniform(role)


@cute.jit
def claim_role(counter_address: Int64, role_slot, cta_rank: Int32, thread: Int32, cluster_size: int, comm_clusters: Int32) -> Int32:
    """Every thread of every CTA in the cluster: claim this cluster's unique launch-arrival index from the
    per-launch zeroed ``role_counter`` at ``counter_address`` and return its logical role (``role_logical``), the
    same warp-uniform Int32 in every CTA.

    The first cluster barrier guarantees every CTA of the cluster is running before CTA 0 writes into peers'
    ``role_slot``; the second publishes the claimed role cluster-wide.  ``role_slot`` is a dedicated 4-byte shared
    memory word (disjoint from ``claim_response``) written once per launch."""
    _cluster_sync_release_acquire()
    if cta_rank == Int32(0):
        if thread == Int32(0):
            _atom_add_and_broadcast_role(counter_address, role_slot, cluster_size)
    _cluster_sync_release_acquire()
    return role_logical(cute.arch.make_warp_uniform(_ld_volatile_shared_i32(role_slot)), comm_clusters)


@dsl_user_op
def claim_and_broadcast(counter_address: Int64, response, full_barrier, cluster_size: int, *, loc=None, ip=None) -> Int32:
    """One thread of CTA rank 0: claim = the counter's old value after adding one (relaxed, GPU scope: only
    the counter's own order matters); store {claim, 0, 0, 0} into ``response`` of every CTA of the cluster with
    ``st.async``, completing CLAIM_RESPONSE_BYTES on that CTA's ``full_barrier`` (both are this CTA's shared
    addresses, mapped to each rank).  Returns the claim."""
    lines = [
        "{",
        ".reg .b32 one, zero, rsp, bar;",
        "mov.b32 one, 1;",
        "mov.b32 zero, 0;",
        "atom.relaxed.gpu.global.add.s32 $0, [$1], one;",
    ]
    for rank in range(cluster_size):
        lines += [
            f"mapa.shared::cluster.u32 rsp, $2, {rank};",
            f"mapa.shared::cluster.u32 bar, $3, {rank};",
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [rsp], {$0, zero, zero, zero}, [bar];",
        ]
    lines.append("}")
    result = llvm.inline_asm(
        T.i32(),
        [
            Int64(counter_address).ir_value(loc=loc, ip=ip),
            response.toint(loc=loc, ip=ip).ir_value(),
            full_barrier.toint(loc=loc, ip=ip).ir_value(),
        ],
        "\n".join(lines),
        "=&r,l,r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Int32(result)


@dsl_user_op
def read_claim(response, *, loc=None, ip=None) -> Int32:
    """The claim in this CTA's ``response`` (after the full barrier's phase completed), then
    ``fence.proxy.async.shared::cta``: the read is ordered before the next claim's async write into the slot."""
    result = llvm.inline_asm(
        T.i32(),
        [response.toint(loc=loc, ip=ip).ir_value()],
        "ld.shared.b32 $0, [$1];\nfence.proxy.async.shared::cta;",
        "=r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Int32(result)


def first_claiming_role(comm_clusters, comm_clusters_claim: bool) -> Int32:
    """First role index that runs compute tasks: 0 when communication clusters join compute once their stream ends
    (``comm_clusters_claim = True``, all four megakernels), or ``comm_clusters`` otherwise."""
    return Int32(0) if comm_clusters_claim else Int32(comm_clusters)


__all__ = ["ClaimPipeline", "claim_and_broadcast", "claim_role", "first_claiming_role", "read_claim", "role_logical"]
