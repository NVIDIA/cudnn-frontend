# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device operations of the atomic task claim (protocol: ``_task_claim``)."""

import cutlass.pipeline as _pipeline
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from ._task_claim import CLAIM_RESPONSE_BYTES

assert CLAIM_RESPONSE_BYTES == 16  # one st.async .v4.b32 per CTA

#: The claim response's transport: CUTLASS's PipelineClcFetchAsync, used only for its mbarrier protocol (rank 0's
#: producer_acquire arms CLAIM_RESPONSE_BYTES on every CTA's full barrier, claim_and_broadcast completes them,
#: each CTA's consumer_wait / consumer_release); no Cluster Launch Control instruction is issued.
ClaimPipeline = _pipeline.PipelineClcFetchAsync


@dsl_user_op
def claim_and_broadcast(counter_address: Int64, response, full_barrier, last_claim: Int32, cluster_size: int, *, loc=None, ip=None) -> Int32:
    """One thread of CTA rank 0: claim = the counter's old value after adding one (relaxed, GPU scope: only
    the counter's own order matters); store {claim, 0, 0, 0} into ``response`` of every CTA of the cluster with
    ``st.async``, completing CLAIM_RESPONSE_BYTES on that CTA's ``full_barrier`` (both are this CTA's shared
    addresses, mapped to each rank); when the claim is ``last_claim``, store 0 back into the counter (see the
    ``_task_claim`` docstring).  Returns the claim."""
    lines = [
        "{",
        ".reg .b32 one, zero, rsp, bar;",
        ".reg .pred last;",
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
    lines += [
        "setp.eq.s32 last, $0, $4;",
        "@last st.relaxed.gpu.global.b32 [$1], zero;",
        "}",
    ]
    result = llvm.inline_asm(
        T.i32(),
        [
            Int64(counter_address).ir_value(loc=loc, ip=ip),
            response.toint(loc=loc, ip=ip).ir_value(),
            full_barrier.toint(loc=loc, ip=ip).ir_value(),
            Int32(last_claim).ir_value(loc=loc, ip=ip),
        ],
        "\n".join(lines),
        "=&r,l,r,r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Int32(result)


@dsl_user_op
def read_claim(response, *, loc=None, ip=None) -> Int32:
    """The claim in this CTA's ``response`` (after the full barrier's phase completed), then
    ``fence.proxy.async.shared::cta``: the read is ordered before the next claim's write into the slot, as
    after a claim response."""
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


def claim_range(tasks, grid_clusters, comm_clusters, comm_clusters_claim: bool):
    """(first claiming cluster, the claim that resets the counter) of a launch (``_task_claim``).  Every claiming
    cluster ends with one failing claim, so the reset claim is tasks + claiming clusters - 1.
    ``comm_clusters_claim`` (compile time, a kernel parameter): the communication clusters claim compute tasks too,
    once their stream is done (first claiming cluster 0), or they do not (first claiming cluster ``comm_clusters``).
    All four megakernels enable it: the backward kernels' Wgrad and the forward kernels' 3-stage shared-Down suffix
    can outlast the communication stream."""
    first = Int32(0) if comm_clusters_claim else Int32(comm_clusters)
    return first, Int32(tasks) + Int32(grid_clusters) - first - Int32(1)


__all__ = ["ClaimPipeline", "claim_and_broadcast", "claim_range", "read_claim"]
