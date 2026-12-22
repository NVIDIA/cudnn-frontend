# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""AB pipeline with a runtime ring length that can grow once (SM-specialized Rubin dgrad dispatch).

The SMEM layout and the mbarriers hold ``total`` AB stages (with the dFC1 B-reuse unit ring of the Rubin dgrad
kernel, one stage = one operand unit). dFC2-role CTAs cycle through their own shorter ring (the stages after it hold
their preact / dFC2-output buffers). dFC1-role CTAs start with ``base`` stages while their dispatch slots occupy the
last ones, and grow the ring to ``total`` once the dispatch of both CTAs of the pair is done ("stream release").

Credits. A dFC1-role producer starts one phase early (producer phase 0), so every stage first needs one empty-barrier
credit: the scheduler warp grants stages ``[0, base)`` at kernel start (``OperandUnitRing.grant``), the transfer warps
grant the lent stages ``[base, total)`` once their pull is drained (their SMEM reads done and fenced against the async
proxy), then raise their CTA's flag in both CTAs of the pair (``OperandUnitRing.raise_flag``).

Grow. The ring length is loop-carried in the participant state (``RingState``), so the k-loops are the plain ones.
The grow is decided per work tile at the tile prologue (right after ``reset()``), where every participant (TMA-A /
TMA-B of both CTAs, MMA of the leader) stands at the same ring position, and applied only when that position has
phase 0: the extra stages then join the current round, the producer's empty wait (parity 0) consumes the grant
credit and the consumer's full wait (parity 0) the first fill; with phase 1 the grow waits for a later tile.

Agreement. The leader's MMA (the slowest party; a producer is at most one ring ahead) decides. At the prologue of
tile t it reads its decision for t and posts the one for t + 1 (both flags up) into mailbox slot (t + 1) % 2 of both
CTAs. A producer reads slot t % 2 at its tile t prologue and spins until it holds sequence number t: the MMA posts it
at its tile t - 1 prologue, which needs nothing from the producer's tile t loads (no deadlock), and can rewrite that
slot only at its tile t + 1 prologue, which needs the producer's tile t loads (no lost decision). Tile 0 never grows.

Mailbox (4 SMEM words, ``OperandUnitRing.MAILBOX_BYTES``): [0], [1] slots = 2 * t + grow (init -2), [2] this CTA's
flag, [3] the peer CTA's flag (init 0). ``ctl`` (per participant, loop-carried): t >= 0 = the next tile of a ring that
can still grow, -1 = plain (dFC2-role CTAs), -2 - t = grown at tile t.
"""

from cutlass._mlir.dialects import llvm
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, T, dsl_user_op
import cutlass.pipeline as pipeline

from ....helpers.ptx_helpers import special_register_u32


@dsl_user_op
def _ld_shared(address: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(address).ir_value(loc=loc, ip=ip)],
            "ld.volatile.shared.u32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared(address: Int32, value: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(address).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "st.volatile.shared.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_peer(address: Int32, value: Int32, cta_rank: Int32, *, loc=None, ip=None) -> None:
    """Relaxed cluster-scope store to the same SMEM word in CTA ``cta_rank`` of the cluster."""
    llvm.inline_asm(
        None,
        [
            Int32(address).ir_value(loc=loc, ip=ip),
            Int32(value).ir_value(loc=loc, ip=ip),
            Int32(cta_rank).ir_value(loc=loc, ip=ip),
        ],
        "{\n.reg .u32 ra;\nmapa.shared::cluster.u32 ra, $0, $2;\nst.relaxed.cluster.shared::cluster.u32 [ra], $1;\n}",
        "r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_cluster(*, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [], "fence.acq_rel.cluster;", "", has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


class RingState(pipeline.PipelineState):
    """``PipelineState`` whose wrap point (``stages``) is a loop-carried runtime value."""

    def __get_mlir_types__(self):
        return super().__get_mlir_types__() + [self._stages.type]

    def __extract_mlir_values__(self):
        return super().__extract_mlir_values__() + [self._stages.ir_value()]

    def __new_from_mlir_values__(self, values):
        return RingState(Int32(values[3]), Int32(values[0]), Int32(values[1]), Int32(values[2]))


class OperandUnitRing:
    """Runtime-growable AB operand unit ring shared between the GEMM producers and SM-specialized dispatch."""

    MAILBOX_BYTES = 16

    def __init__(self, full_stages: int = 0, *, pair: bool = False) -> None:
        self.full_stages = full_stages
        self.pair = pair

    @staticmethod
    def make_participants(producer, consumer, ring_stages, producer_phase):
        """Wrap ``make_participants`` producer/consumer with a runtime ring length (``RingState``); call at kernel
        top level, before any warp-role region."""
        pipe = producer._PipelineProducer__pipeline
        new_producer = pipeline.PipelineProducer(
            pipe, RingState(ring_stages, Int32(0), Int32(0), producer_phase), producer._PipelineProducer__group
        )
        cpipe = consumer._PipelineConsumer__pipeline
        new_consumer = pipeline.PipelineConsumer(
            cpipe, RingState(ring_stages, Int32(0), Int32(0), Int32(0)), consumer._PipelineConsumer__group
        )
        return new_producer, new_consumer

    @staticmethod
    def fence_cluster() -> None:
        _fence_cluster()

    @staticmethod
    def _peer_rank() -> Int32:
        """The other CTA of the pair, read where used so it does not stay live across warp-role regions."""
        return special_register_u32("cluster_ctarank") ^ Int32(1)

    @cute.jit
    def init_mailbox(self, mbox: Int32) -> None:
        """Initialize the 4-word SMEM grow mailbox (one thread per CTA, before the cluster init barrier)."""
        _st_shared(mbox, Int32(-2))
        _st_shared(mbox + Int32(4), Int32(-2))
        _st_shared(mbox + Int32(8), Int32(0))
        _st_shared(mbox + Int32(12), Int32(0))

    @cute.jit
    def grant(self, ab_empty_mbar: cute.Pointer, first: int, last: int) -> None:
        """Issue one empty-barrier credit for AB stages ``[first, last)`` (call from one thread)."""
        for stage in cutlass.range_constexpr(first, last):
            cute.arch.mbarrier_arrive(ab_empty_mbar + stage)

    @cute.jit
    def raise_flag(self, mbox: Int32, pair: cutlass.Constexpr) -> None:
        """Grant thread: raise this CTA's flag in both CTAs of the pair (own word [2], peer's word [3])."""
        _st_shared(mbox + Int32(8), Int32(1))
        if cutlass.const_expr(pair):
            _st_peer(mbox + Int32(12), Int32(1), self._peer_rank())

    @cute.jit
    def _tile_step(
        self,
        ctl: Int32,
        stages: Int32,
        phase: Int32,
        mbox: Int32,
        full_stages: Int32,
        decide: cutlass.Constexpr,
        pair: cutlass.Constexpr,
    ):
        """Return ``(ctl, ring_length)`` after one tile prologue (see module docstring)."""
        new_ctl = ctl
        new_stages = stages
        if ctl >= Int32(0):
            grow = Int32(0)
            if ctl > Int32(0):
                slot = mbox + Int32(4) * (ctl & Int32(1))
                word = _ld_shared(slot)
                while (word != ctl * Int32(2)) & (word != ctl * Int32(2) + Int32(1)):
                    word = _ld_shared(slot)
                grow = word & Int32(1)
            if phase != Int32(0):
                grow = Int32(0)
            if cutlass.const_expr(decide):
                if grow == Int32(0):
                    granted = Int32(0)
                    if _ld_shared(mbox + Int32(8)) != Int32(0):
                        granted = Int32(1)
                        if cutlass.const_expr(pair):
                            if _ld_shared(mbox + Int32(12)) == Int32(0):
                                granted = Int32(0)
                    post = (ctl + Int32(1)) * Int32(2) + granted
                    post_slot = mbox + Int32(4) * ((ctl + Int32(1)) & Int32(1))
                    _st_shared(post_slot, post)
                    if cutlass.const_expr(pair):
                        _st_peer(post_slot, post, self._peer_rank())
            new_ctl = ctl + Int32(1)
            if grow != Int32(0):
                new_ctl = Int32(-2) - ctl
                new_stages = full_stages
        return new_ctl, new_stages

    def advance_tile(self, participant, ctl, mbox, *, decide: bool = False):
        """At a work tile prologue, right after ``reset()``: grow the ring to ``self.full_stages`` if the MMA decided
        so and the ring position has phase 0. Returns ``(participant, ctl)``."""
        attr = (
            "_PipelineProducer__state"
            if isinstance(participant, pipeline.PipelineProducer)
            else "_PipelineConsumer__state"
        )
        state = getattr(participant, attr)
        new_ctl, new_stages = self._tile_step(
            ctl, state.stages, state.phase, mbox, Int32(self.full_stages), decide, self.pair
        )
        setattr(participant, attr, RingState(new_stages, state.count, state.index, state.phase))
        return participant, new_ctl

    @cute.jit
    def producer_tail(self, producer) -> None:
        """``producer.tail()`` for a runtime ring length: wait until the consumer released every ring stage."""
        pipe = producer._PipelineProducer__pipeline
        state = producer._PipelineProducer__state.clone()
        ring_stages = state.stages
        index = state.index
        phase = state.phase
        for _ in cutlass.range(0, ring_stages, 1, unroll=1):
            pipe.sync_object_empty.wait(index, phase)
            index = index + Int32(1)
            if index == ring_stages:
                index = Int32(0)
                phase = phase ^ Int32(1)


__all__ = ["OperandUnitRing", "RingState"]
