# SPDX-License-Identifier: BSD-3-Clause
import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm, nvvm


@dsl_user_op
def sync_unaligned(
    barrier_id: int | Int32,
    num_threads: int | Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Wait on a CTA named barrier from divergent warp-role control flow."""

    nvvm.barrier_cta_sync(
        Int32(barrier_id).ir_value(loc=loc, ip=ip),
        thread_count=Int32(num_threads).ir_value(loc=loc, ip=ip),
        aligned=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_acquire(lock_ptr: cute.Pointer, *, loc=None, ip=None) -> cutlass.Int32:
    lock_ptr_i64 = lock_ptr.toint(loc=loc, ip=ip).ir_value()
    state = llvm.inline_asm(
        T.i32(),
        [lock_ptr_i64],
        "ld.global.acquire.gpu.b32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return cutlass.Int32(state)


@dsl_user_op
def red_release(lock_ptr: cute.Pointer, *, loc=None, ip=None) -> None:
    lock_ptr_i64 = lock_ptr.toint(loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [lock_ptr_i64],
        "red.release.gpu.global.add.s32 [$0], 1;",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def wait_eq(lock_ptr: cute.Pointer, thread_idx: int | Int32, flag_offset: int, val: Int32) -> None:
    flag_ptr = lock_ptr + flag_offset
    if thread_idx == 0:
        read_val = Int32(0)
        while read_val != val:
            read_val = ld_acquire(flag_ptr)


@cute.jit
def arrive_inc(lock_ptr: cute.Pointer, thread_idx: int | Int32, flag_offset: int) -> None:
    flag_ptr = lock_ptr + flag_offset
    if thread_idx == 0:
        red_release(flag_ptr)


@dsl_user_op
def arrive_cluster_relay(mbar_ptr: cute.Pointer, *, loc=None, ip=None) -> None:
    """Publish completed local shared memory to the cluster leader CTA's mbarrier.

    Uses a shared-memory-restricted cluster release fence paired with a relaxed
    cluster-scoped arrival instead of a general release arrival, which PTXAS
    lowers to a GPU-scoped memory drain on SM100. Do not use this helper for a
    relay that publishes global-memory writes.
    """
    llvm.inline_asm(
        None,
        [Int32(mbar_ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b32 leader;
            mapa.shared::cluster.u32 leader, $0, 0;
            fence.release.sync_restrict::shared::cta.cluster;
            mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [leader];
        }""",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wait_cluster_relay(mbar_ptr: cute.Pointer, phase: int | Int32, *, loc=None, ip=None) -> None:
    """Wait on a local mbarrier with shared-memory-restricted cluster acquire semantics.

    Uses a relaxed cluster wait with a suspend tick hint followed by a
    shared-memory-restricted cluster acquire fence, pairing symmetrically with
    :func:`arrive_cluster_relay` while avoiding L1 cache invalidations
    (``CCTL.IVALL``) and unthrottled spin loops on SM100.
    """
    llvm.inline_asm(
        None,
        [
            Int32(mbar_ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            Int32(phase).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .pred done;
        wait_relay:
            mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 done, [$0], $1, 10000000;
            @!done bra wait_relay;
            fence.acquire.sync_restrict::shared::cluster.cluster;
        }""",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
