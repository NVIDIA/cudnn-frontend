# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordered role and task hand-out for the CuTe MoK megakernels (claim-first; replaces the CLC scheduler).

The CLC version takes a cluster's role from its hardware cluster index (the first ``num_comm_sms / 2`` clusters
communicate) and every compute task from ``clusterlaunchcontrol.try_cancel``.  Both rely on properties the hardware
does not guarantee: clusters are not launched in index order (on B300 a cluster past the first resident wave can
start before a lower one when other kernels hold SMs), and a CLC request can fail while tasks remain.  If a
communication cluster or a producer task is left to a cluster that only starts once an SM frees, while every
resident cluster spins on what it produces, the kernel never finishes.

Here every role and task index comes from one global counter, zeroed with the launch's counters:

* every cluster claims its first index when it starts (``claim_role``): indices ``[0, comm_clusters)`` are the
  communication roles, so the communication clusters are always the first clusters running, whatever order the
  hardware launches the grid in;
* a compute cluster claims its next task while it runs the current one (``claim_next``, depth 1);
* an index at or past the true task count ends the cluster.

Claims happen only in running clusters and are strictly increasing, so every claimed index belongs to a running
cluster and every communication role is running before any compute task is claimed.  A compute task depends on lower
compute indices and on the communication stream, which in turn waits for compute tasks (a forward push for its routed
Down), so progress needs the communication clusters and at least one compute cluster resident at once:
``comm_clusters + 1`` clusters of the launch (``num_comm_sms + 2`` SMs, one CTA per SM).  Then the lowest unfinished
compute task is always executing and every producer of it has been claimed by a running cluster: no scheduling
deadlock, whatever the launch or claim order.  The host check (fewer communication SMs than the device has)
guarantees that residency on an otherwise idle device only.  A kernel on another stream that holds SMs can lower it;
that delays the launch until those SMs free, and deadlocks it only if that kernel waits, directly or through a peer
rank, on this one.  The grid is a fixed persistent size (``WORKER_CLUSTERS_PER_SM_PAIR`` clusters per SM pair);
nothing is cancelled or drained.

CTA 0 of the cluster claims (one atomic) and hands the index to CTA 1 through distributed shared memory: a store to
CTA 1's slot and a release.cluster arrival on CTA 1's ``full`` mbarrier; CTA 1 acquires it, reads the slot and
arrives on CTA 0's ``empty`` mbarrier, which CTA 0 waits for before it overwrites the slot (one slot, depth 1).  The
MXFP8 megakernels, whose every warp reads the index, use two slots (``ring_publish`` / ``ring_read``, depth 2).
A reader credits ``empty`` through ``consume_then_arrive_on_peer`` (``python/cudnn/AGENTS.md`` Rule 11): the arrive's
address depends on the index it loaded, and the arrive is a CTA-scope release, as CUTLASS's ``consumer_release`` (a
cluster-scope release would make an epilogue warp wait for its global stores at every task).

Each megakernel takes a release-zero argument (last, the host passes the literal 0) and wraps it once with
``release_zero`` (re-exported from ``cudnn.frost.tile_dsl.consume``) for the readers' credits.

Private device module of the megakernels.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from cudnn.frost.tile_dsl.consume import consume_then_arrive_on_peer, release_zero

#: Persistent clusters per pair of SMs: two waves of the one-CTA-per-SM clusters, so a cluster that finishes its
#: tasks early (or a communication cluster) is replaced without a gap.
WORKER_CLUSTERS_PER_SM_PAIR = 2


def worker_clusters(num_sms: int, cluster_size: int = 2) -> int:
    """The persistent grid in clusters for a device of ``num_sms`` SMs (more than any communication cluster count)."""
    return WORKER_CLUSTERS_PER_SM_PAIR * (num_sms // cluster_size)


_SM_COUNTS: dict = {}


def device_worker_clusters(cluster_size: int = 2) -> int:
    """``worker_clusters`` of the device the launch paths run on (``_host_common.current_device_index``), at trace time;
    the SM count is read once per device."""
    import torch

    from ._host_common import current_device_index

    device = current_device_index()
    if device not in _SM_COUNTS:
        _SM_COUNTS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return worker_clusters(_SM_COUNTS[device], cluster_size)


@dsl_user_op
def _cluster_sync_release_acquire(*, loc=None, ip=None) -> None:
    """``barrier.cluster.arrive.release`` + ``barrier.cluster.wait.acquire`` (non-aligned: callers may have diverged)."""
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
def _atom_add_relaxed_gpu(address: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "atom.relaxed.gpu.global.add.s32 $0, [$1], 1;",
            "=r,l,~{memory}",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_cluster(smem_addr: Int32, cta: Int32, value: Int32, *, loc=None, ip=None) -> None:
    """Store ``value`` to the shared-memory word at this CTA's address ``smem_addr`` in CTA ``cta`` of the cluster."""
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), Int32(cta).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b32 r;\nmapa.shared::cluster.u32 r, $0, $1;\nst.shared::cluster.s32 [r], $2;\n}",
        "r,r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_arrive_release_cluster(mbar_addr: Int32, cta: Int32, *, loc=None, ip=None) -> None:
    """One arrival, release at cluster scope, on the mbarrier at ``mbar_addr`` in CTA ``cta`` of the cluster."""
    llvm.inline_asm(
        None,
        [Int32(mbar_addr).ir_value(loc=loc, ip=ip), Int32(cta).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b32 r;\nmapa.shared::cluster.u32 r, $0, $1;\nmbarrier.arrive.release.cluster.shared::cluster.b64 _, [r];\n}",
        "r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_wait_acquire_cluster(mbar_addr: Int32, parity: Int32, *, loc=None, ip=None) -> None:
    """Wait for the phase of parity ``parity`` of this CTA's mbarrier, acquire at cluster scope."""
    llvm.inline_asm(
        None,
        [Int32(mbar_addr).ir_value(loc=loc, ip=ip), Int32(parity).ir_value(loc=loc, ip=ip)],
        "{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [$0], $1;\n"
        "@P1 bra.uni DONE;\nbra.uni LAB_WAIT;\nDONE:\n}",
        "r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_i32(smem_addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.volatile.shared.s32 $0, [$1];",
            "=r,r,~{memory}",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def claim_role(counter_address: Int64, role_slot: Int32, cta_rank: Int32, thread: Int32) -> Int32:
    """Every thread of both CTAs: claim this cluster's first index (its role) and return it, the same in both CTAs.

    The first cluster barrier makes sure both CTAs run (and, for the caller, that the mbarriers initialized before
    it are visible cluster-wide) before CTA 0 writes into CTA 1's shared memory; the second publishes the index."""
    _cluster_sync_release_acquire()
    if cta_rank == Int32(0):
        if thread == Int32(0):
            ticket = _atom_add_relaxed_gpu(counter_address)
            _st_shared_cluster(role_slot, Int32(0), ticket)
            _st_shared_cluster(role_slot, Int32(1), ticket)
    _cluster_sync_release_acquire()
    return cute.arch.make_warp_uniform(_ld_shared_i32(role_slot))


@cute.jit
def init_claim_barriers(full_mbar, empty_mbar, thread: Int32, empty_arrivals: cutlass.Constexpr = 1) -> None:
    """Thread 0 of each CTA: the slot's full barrier (one arrival: the publisher) and empty barrier (``empty_arrivals``:
    every reader; only CTA 0's is used)."""
    if thread == Int32(0):
        cute.arch.mbarrier_init(full_mbar, 1)
        cute.arch.mbarrier_init(empty_mbar, empty_arrivals)
    cute.arch.mbarrier_init_fence()


@cute.jit
def claim_next(counter_address: Int64, slot: Int32, full_mbar, empty_mbar, cta_rank: Int32, claim_iter: Int32, zero) -> Int32:
    """The scheduler warp of each CTA (the whole warp, converged): the cluster's next task index.

    ``full_mbar`` / ``empty_mbar``: the slot's mbarriers (shared-memory pointers); ``zero``: ``release_zero(<the kernel's
    release-zero argument>)``.  ``claim_iter`` counts this cluster's earlier ``claim_next`` calls (0 for the first): CTA 0
    waits until CTA 1 has read the previous index before it stores the next one; CTA 1 waits for the phase that stores
    it and credits CTA 0's empty barrier through ``consume_then_arrive_on_peer`` (module docstring)."""
    ticket = Int32(0)
    if cute.arch.lane_idx() == Int32(0):
        if cta_rank == Int32(0):
            if claim_iter > Int32(0):
                _mbar_wait_acquire_cluster(Int32(empty_mbar.toint()), (claim_iter - Int32(1)) & Int32(1))
            ticket = _atom_add_relaxed_gpu(counter_address)
            _st_shared_cluster(slot, Int32(1), ticket)
            _mbar_arrive_release_cluster(Int32(full_mbar.toint()), Int32(1))
        else:
            _mbar_wait_acquire_cluster(Int32(full_mbar.toint()), claim_iter & Int32(1))
            ticket = _ld_shared_i32(slot)
    consume_then_arrive_on_peer(empty_mbar, Int32(0), ticket, zero, pred=(cute.arch.lane_idx() == Int32(0)) & (cta_rank != Int32(0)))
    return cute.arch.shuffle_sync(ticket, 0)


@cute.jit
def claim_publish(counter_address: Int64, slot: Int32, full_mbar, empty_mbar, claim_iter: Int32) -> None:
    """One warp of CTA 0 (the publisher; lane 0 acts): claim the cluster's next task index and publish it to the slot of
    both CTAs, for every warp of the cluster to read (``claim_read``).  Kernels whose warps all decode the task
    themselves (the MXFP8 megakernels) use this pair instead of ``claim_next``: the publisher waits until every reader
    took the previous index (CTA 0's empty barrier, initialized with one arrival per reader warp)."""
    if cute.arch.lane_idx() == Int32(0):
        if claim_iter > Int32(0):
            _mbar_wait_acquire_cluster(Int32(empty_mbar.toint()), (claim_iter - Int32(1)) & Int32(1))
        ticket = _atom_add_relaxed_gpu(counter_address)
        _st_shared_cluster(slot, Int32(0), ticket)
        _st_shared_cluster(slot, Int32(1), ticket)
        _mbar_arrive_release_cluster(Int32(full_mbar.toint()), Int32(0))
        _mbar_arrive_release_cluster(Int32(full_mbar.toint()), Int32(1))
    cute.arch.sync_warp()


@cute.jit
def claim_read(slot: Int32, full_mbar, empty_mbar, claim_iter: Int32, zero) -> Int32:
    """Every warp of both CTAs (converged): the index ``claim_publish`` published for this iteration.  Lane 0 loads it and
    credits CTA 0's empty barrier through ``consume_then_arrive_on_peer`` (module docstring); ``zero`` as ``claim_next``."""
    ticket = Int32(0)
    if cute.arch.lane_idx() == Int32(0):
        _mbar_wait_acquire_cluster(Int32(full_mbar.toint()), claim_iter & Int32(1))
        ticket = _ld_shared_i32(slot)
    consume_then_arrive_on_peer(empty_mbar, Int32(0), ticket, zero, pred=cute.arch.lane_idx() == Int32(0))
    return cute.arch.shuffle_sync(ticket, 0)


# The publish / read pair with two slots (a ring of depth 2), for the MXFP8 megakernels.  With one slot the publisher
# claims task t + 1 at the start of task t and every warp needs it at the end of task t: the atomic's round trip and
# the wait for the slowest reader of the previous index sit on the critical path of every task, and the MXFP8 tasks
# are short.  With two slots the publisher claims task t + 2 at the start of task t,
# into the slot task t's index has left (read by every warp at the end of task t - 1); the index has a whole task of
# slack.  Published index j (0, 1, ...: the j-th task after the role) uses slot j % 2 in its use j / 2: words
# ``slots + 8 * (j % 2)`` (``slots + 4`` stays the role word), full barrier ``ring_mbar + j % 2``, empty barrier
# ``ring_mbar + 2 + j % 2`` (``ring_mbar``: the ring's four mbarriers, a shared-memory pointer).  A cluster still runs its tasks in claim order, so the argument above holds for any
# depth; at most one claimed index (at or past the true task count) is left unread when a cluster ends.
CLAIM_RING_MBARRIERS = 4


@cute.jit
def init_claim_ring(ring_mbar, thread: Int32, empty_arrivals: cutlass.Constexpr) -> None:
    """Thread 0 of each CTA: the ring's two full barriers (``ring_mbar + 0, 1``; one arrival) and two empty barriers
    (``ring_mbar + 2, 3``; ``empty_arrivals``, every reader warp of both CTAs: only CTA 0's are used)."""
    if thread == Int32(0):
        for s in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(ring_mbar + s, 1)
            cute.arch.mbarrier_init(ring_mbar + 2 + s, empty_arrivals)
    cute.arch.mbarrier_init_fence()


@cute.jit
def ring_publish(counter_address: Int64, slots: Int32, ring_mbar, j: Int32) -> None:
    """The publisher warp of CTA 0: claim and publish index ``j`` of the ring (``claim_publish`` on slot ``j % 2``)."""
    s = j & Int32(1)
    claim_publish(counter_address, slots + Int32(8) * s, ring_mbar + s, ring_mbar + Int32(2) + s, j >> Int32(1))


@cute.jit
def ring_read(slots: Int32, ring_mbar, j: Int32, zero) -> Int32:
    """Every warp of both CTAs (converged): index ``j`` of the ring (``claim_read`` on slot ``j % 2``)."""
    s = j & Int32(1)
    return claim_read(slots + Int32(8) * s, ring_mbar + s, ring_mbar + Int32(2) + s, j >> Int32(1), zero)


__all__ = [
    "CLAIM_RING_MBARRIERS",
    "WORKER_CLUSTERS_PER_SM_PAIR",
    "claim_next",
    "claim_publish",
    "claim_read",
    "claim_role",
    "device_worker_clusters",
    "init_claim_barriers",
    "init_claim_ring",
    "release_zero",
    "ring_publish",
    "ring_read",
    "worker_clusters",
]
