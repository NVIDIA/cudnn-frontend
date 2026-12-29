# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gated DeltaNet (GDN) chunked prefill for Hopper (sm90): one fused 4-warpgroup CuTe DSL kernel.

Layout follows the "3WG summary" sheet of gdn_fwd_mma_placement_sm90.xlsx and the warp-role style of
cuDNN FROST's Blackwell gdn_prefill_f16.py.  One CTA = (64-wide d_v slice, head, sequence); chunks of 64.

Notation (paper orientation, S is d_v x d_k, decays written explicitly):
    gl2_i  = log2-domain inclusive cumsum of g inside the chunk;  gam_i = 2^gl2_i
    A      = K K^T                                            (#1, WG3)
    L      = strict_lower( beta_i * 2^(gl2_i - gl2_j) * A )   (A epilogue, bf16 -> SMEM)
    T      = (I + L)^-1 diag(beta)                            (WG3 warps 12-13: 16x16 substitution + mma.sync)
    B^T    = S K^T                                            (#5, WG1, A = S from registers)
    R^T    = V^T - gam_j * B^T
    N^T    = R^T T^T                                          (#6, WG1, A = R^T from registers)
    S      = gam_C * S + (N^T * 2^(gl2_C - gl2_j)) K          (#7, WG1, A = N^T from registers)
    P      = tril( scale * 2^(gl2_i - gl2_j) * Q K^T )         (#2, WG0, kept in registers)
    O      = scale * gam_i * (Q S^T) + P N                    (#3 + #4, WG0, same accumulator)

Warpgroups (512 threads; setmaxnreg 160 / 216 / 56 / 80, persistent 144 / 216 / 72 / 80):
    WG0 (warps 0-3)   : output for chunk c (Q K^T just in time -> P, Q S^T + P N, TMA store)
    WG1 (warps 4-7)   : state chain for chunk c (fp32 S in registers, bf16 copy -> SMEM for WG0)
    WG2 (warps 8-11)  : warp 8 TMA loads (K, Q, V) ; warp 9 the gate scan ; warp 10 the bf16 state-checkpoint TMA
                        stores (cfg.ckpt_tma) ; warp 11 idle
    WG3 (warps 12-15) : A = K K^T -> L for this CTA's chunks (wgmma, all four warps), then T on warps 12-13;
                        L never leaves the warpgroup (H100 vs 3 warpgroups: 1.04-1.06x long sequences,
                        1.07-1.11x persistent short sequences)

Cluster split: the two CTAs of a cluster are the two d_v halves of one head and share L and T, so CTA dv_split_idx builds
L and inverts (I + L) only for chunks c % 2 == dv_split_idx and bulk-copies each finished T stage into the peer's same stage
(cp.async.bulk shared::cluster).  In a latency-bound launch P is shared the same way: CTA co % 2 runs Q K^T and
the P epilogue for chunk co and bulk-copies bf16 P to the peer, and P N reads P from shared memory in both CTAs.

Scope: d_k = d_v = 128, bf16 q/k/v/o, scalar natural-log decay g [T, HO] fp32, beta [T, HO] (fp32 or 16-bit),
fp32 [N, HO, d_v, d_k] state, GQA / GVA by head ratio.  q and k are read as given (with a q/k L2 norm, the engine
hands the normalized copies FROST's pre-pass writes), so the kernel computes no norm.
Every exponent reaching exp2 is a non-positive difference of in-chunk cumulative log-decays, so strong gates can
only underflow.  Sequence lengths: see :func:`run`.
"""

import os

os.environ.setdefault("CUTE_DSL_ARCH", "sm_90a")

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.typing import AddressSpace  # cutlass.address_space was removed in CuTe DSL 4.9
from cutlass.cutlass_dsl import T, dsl_user_op
import cutlass.utils.hopper_helpers as hh
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.utils import LayoutEnum, SmemAllocator
from cudnn.frost import buffers
from cudnn.frost.device import current_device, multiprocessor_count
import cuda.bindings.driver as cudadrv
from functools import partial
from typing import NamedTuple
import cutlass.pipeline as pipeline

BF16 = cutlass.BFloat16
F16 = cutlass.Float16
# L, W and the inverse's mma.sync operands: bf16, not fp16.  L_ij carries the in-chunk decay 2^(gl2_i - gl2_j), which
# for strong gates falls below fp16's normal range (6e-5) and flushes to zero; bf16 has fp32's exponent range (as
# FROST's tinv pass).  The transition M = gam_C prod(I - beta k k^T) is built from exactly those entries.
LW = cutlass.BFloat16
F32 = cutlass.Float32
I32 = cutlass.Int32

LOG2E = 1.4426950408889634
BT = 64  # chunk
DK = 128
DV = 128
VS = 64  # d_v slice per CTA
D_AHEAD = 2  # WG0 builds A for chunk c+2 while writing the output of chunk c (enough lead for the split inverse)

NK = 4  # K (+ gates) stages: chunks c..c+2 live plus a spare, so K(c) lands a full iteration early (H100 1.02-1.06x)
NQ = 2
NV = 2
NL = 1
NT = 2  # T ring: stage s holds the chunks of parity s, produced by cluster CTA s (fixed at 2)
NS = 2
NN = 1  # one stage: frees memory for the inverse's fp32 diagonal-block scratch (measured neutral)
LD = 20  # row stride (floats) of sLd: 16 + 4 padding, rows stay 16-byte aligned
NO = 1
LS = 72  # padded 16-bit row stride of L / W

REG_WG0 = 160
REG_WG1 = 216
REG_WG2 = 56  # TMA warp + gate warp only (the inverse moved to WG3)
REG_WG3 = 80  # K K^T -> L and the inverse
# persistent: the producer warps carry every per-item value across the item loop; with 128 registers the gate warp
# re-loads kernel-parameter pointers (LDC) every chunk, so WG2 gets 16 of WG0's (WG0's output path loses ~1-5% at 144)
REG_WG0_PERSIST = 144
REG_WG2_PERSIST = 72
REG_WG3_PERSIST = 80


class GdnPrefillCfg(NamedTuple):
    """Compile-time launch configuration (hashable: part of the compile-cache key)."""

    q_head_group: int  # output heads per q head (HO // Hq): output head h reads q head h // q_head_group
    k_head_group: int  # HO // Hk
    v_head_group: int  # HO // Hv
    share_p_in_cluster: bool  # build P = Q K^T once per cluster (by chunk parity) instead of in both CTAs
    num_splits: int  # context-parallel pieces per sequence (0: uncut)
    no_initial_state: bool  # every chain starts from zero, nothing loaded
    num_heads_out: int  # HO
    persistent: bool  # CTA pairs walk the work items (sequence slot, head); False: one item per CTA pair
    # g as given, FROST's gate flags (frost/kernel/gdn_prefill_f16.py): safe_gate: raw logits -exp(a_log) softplus(g +
    # dt_bias) (a_log = 0 / dt_bias = 0 when absent); else log_gate: natural-log decay; else linear alpha
    safe_gate: bool = False
    log_gate: bool = True
    has_a_log: bool = False
    has_dt_bias: bool = False
    beta_mode: int = 0  # beta as given: 0 as is, 1 sigmoid(b), 2 2 * sigmoid(b) (allow_neg_eigval)
    state_indices: bool = False  # initial / final states are rows state_indices[n] of the caller's pools
    ckpt_chunks: int = 0  # state checkpoints: S at the start of every ckpt_chunks-th chunk (0: none)
    ckpt_tma: bool = False  # bf16 checkpoints: warp 10 TMA-stores WG1's bf16 S copy (sS); else WG1 stores from registers


def uniform_state(st):
    """The same pipeline state with its counters marked warp-uniform (carried through the persistent item loop the
    compiler loses that, and TMA / barrier operands built from them turn into per-thread waterfall loops)."""
    return pipeline.PipelineState(
        st.stages, cute.arch.make_warp_uniform(st.count), cute.arch.make_warp_uniform(st.index), cute.arch.make_warp_uniform(st.phase)
    )


class WorkItems:
    """The work items this CTA pair runs.  Item position k -> head k % HO and sequence slot k // HO (plain), or, persistent,
    slot mOrder[k // HO] with mOrder the sequences longest first (lpt_order): pair p walks the positions in snake order
    p, 2P - 1 - p, 2P + p, ... so every pair gets a near-equal share of the work (FROST's LPT order; the snake makes the
    static walk as good as a dynamic ticket here, and both CTAs of the pair see the same items without a broadcast)."""

    def __init__(self, begin, end, stride, rounds, mCuSeqlens, mOrder, num_slots, mStateIdx=None, mPieceRows=None):
        self.num_slots = num_slots  # sequence slots (sequences x splits), a launch argument
        self.mPieceRows = mPieceRows  # [N + 1] int32 first slot of each sequence (FROST's main_rows; cfg.num_splits), else unread
        self.mStateIdx = mStateIdx  # [N] int32 pool rows (cfg.state_indices), else unread
        self.begin = begin
        self.end = end
        self.stride = stride
        self.rounds = rounds
        self.mCuSeqlens = mCuSeqlens
        self.mOrder = mOrder


@cute.jit
def item_at(work, j, cfg: cutlass.Constexpr):
    """Position of round j's item for this pair (snake over the longest-first order when persistent)."""
    k = work.begin
    if cutlass.const_expr(cfg.persistent):
        odd = j % 2
        k = j * work.stride + work.begin + odd * (work.stride - 1 - 2 * work.begin)
    return k


@cute.jit
def slot_of(work, k, cfg: cutlass.Constexpr):
    s = k // cfg.num_heads_out
    if cutlass.const_expr(cfg.persistent and cfg.num_splits == 0):  # CP slots come from the (balanced) piece table
        s = work.mOrder[s]
    return s


@cute.jit
def ckpt_row_base(mCu: cute.Tensor, b, every_n, lane):
    """First state-checkpoint row of sequence b: the rows of the sequences before it, (len - 1) // every_n + 1 each (none
    when empty), summed by the whole warp (FROST's emit_checkpoint_seq_descs running prefix, lanes striding the batch)."""
    s = I32(0)
    for j in cutlass.range(lane, b, 32, unroll=1):
        lj = mCu[j + 1] - mCu[j]
        if lj > 0:
            s = s + (lj - 1) // every_n + 1
    for step in cutlass.range_constexpr(5):
        s = s + cute.arch.shuffle_sync_bfly(s, offset=1 << step)
    return cute.arch.make_warp_uniform(s)


@cute.kernel
def lpt_order_kernel(mCu: cute.Tensor, mOrder: cute.Tensor, n: cutlass.Int32):
    """order[rank] = sequence, longest first (ties by index): thread i ranks sequence i against all n."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    i = bid * 256 + tid
    if i < n:
        li = mCu[i + 1] - mCu[i]
        r = I32(0)
        for j in cutlass.range(n, unroll=4):
            lj = mCu[j + 1] - mCu[j]
            if lj > li:
                r = r + 1
            elif lj == li:
                if j < i:
                    r = r + 1
        mOrder[r] = i


@cute.jit
def lpt_order_launch(mCu: cute.Tensor, mOrder: cute.Tensor, n: cutlass.Int32, stream: cudadrv.CUstream):
    lpt_order_kernel(mCu, mOrder, n).launch(grid=[(n + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


class SeqlenInfo:
    """Per-CTA sequence span and state rows (as FlashAttention-CuTe's SeqlenInfo), built once in the kernel prologue by
    :func:`make_seqlen_info` and handed to every role.

    token_start, token_end   this CTA's tokens [token_start, token_end) of the packed THD tensors
    num_chunks               chunks of BT tokens; last_chunk_len real tokens in the last one
    init_state_row           row of the initial-state tensor this chain starts from (unread if zero_init_state)
    final_state_row          row of the final-state tensor it writes (if write_final_state); H rows in summary mode
    transition_row           summary mode: row of the M (transition) summary
    """

    def __init__(self, token_start, token_end, num_chunks, last_chunk_len, init_state_row, final_state_row, transition_row, zero_init_state, write_final_state):
        self.token_start = token_start
        self.token_end = token_end
        self.num_chunks = num_chunks
        self.last_chunk_len = last_chunk_len
        self.init_state_row = init_state_row
        self.final_state_row = final_state_row
        self.transition_row = transition_row
        self.zero_init_state = zero_init_state
        self.write_final_state = write_final_state


@cute.jit
def piece_sequence(mPieceRows: cute.Tensor, slot_row):
    """The sequence owning the piece slot whose first row is ``slot_row`` = slot * HO: the largest b with main_rows[b] <=
    slot_row (FROST's main_rows are row bases slot * HO; every sequence, an empty one included, takes at least one slot,
    so they strictly increase)."""
    lo = I32(0)
    hi = I32(cute.size(mPieceRows) - 1)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mPieceRows[mid] <= slot_row:
            lo = mid
        else:
            hi = mid
    return lo


@cute.jit
def make_seqlen_info(
    slot_idx, num_slots, mCuSeqlens: cute.Tensor, cfg: cutlass.Constexpr, is_summary: cutlass.Constexpr, mStateIdx=None, mCuPieces=None, mPieceRows=None
):
    """varlen THD: slot slot_idx is sequence slot_idx, tokens [cu[slot_idx], cu[slot_idx + 1]).  With splits
    (cfg.num_splits = P > 0, context parallelism) the slot is one of FROST's piece-table slots, read straight from the
    table ``piece_chain.run_piece_table`` builds on the device (FROST's equal-span layout: every slot spans the same
    number of chunks, so a sequence takes slots in proportion to its length): tokens [cu_pieces[slot], cu_pieces[slot +
    1]), sequence b = the one whose slots main_rows[b] / HO .. main_rows[b + 1] / HO - 1 hold it (FROST's row bases,
    slot * HO), its first piece at main_rows[b] / HO and its last at main_rows[b + 1] / HO - 1.  Only the filled slots
    are run (the item count main_rows[N] = filled slots x HO is read on the device), so there are no dead slots.  State rows are slot rows: summary starts every piece from zero and writes H / M to rows slot / num_slots + slot; the main pass reads its entry state from row slot
    and only a sequence's last piece writes the caller's final state.  With cfg.state_indices the caller's state rows are
    state_indices[n] instead of n (pool addressing); the slot rows of the CP buffers are unchanged."""
    init_state_row = slot_idx
    final_state_row = slot_idx
    transition_row = slot_idx + num_slots
    zero_init_state = cutlass.Boolean(cfg.no_initial_state)  # no initial state: every chain starts from zero
    write_final_state = cutlass.Boolean(True)
    if cutlass.const_expr(cfg.num_splits > 0):
        seq_idx = piece_sequence(mPieceRows, slot_idx * cfg.num_heads_out)
        token_start = mCuPieces[slot_idx]
        token_end = mCuPieces[slot_idx + 1]
        first_slot = mPieceRows[seq_idx] // cfg.num_heads_out  # FROST's row bases are slot * HO
        next_first_slot = mPieceRows[seq_idx + 1] // cfg.num_heads_out
        pool_row = seq_idx
        if cutlass.const_expr(cfg.state_indices):
            pool_row = mStateIdx[seq_idx]
        if cutlass.const_expr(is_summary):
            zero_init_state = cutlass.Boolean(True)  # every piece's H from zero (FROST's): the state chain folds in the seed
            final_state_row = slot_idx
            transition_row = num_slots + slot_idx
            if next_first_slot - first_slot == 1:
                # a single-piece sequence (first and last piece): its summary is never read, so it does no work and
                # writes nothing, as FROST's piece table gives such a sequence no summary rows; the main pass runs it
                # from the caller's state
                token_end = token_start
                write_final_state = cutlass.Boolean(False)
        else:
            init_state_row = slot_idx
            final_state_row = pool_row
            write_final_state = slot_idx == next_first_slot - 1  # a sequence's last piece
    else:
        token_start = mCuSeqlens[slot_idx]
        token_end = mCuSeqlens[slot_idx + 1]
        if cutlass.const_expr(cfg.state_indices):
            init_state_row = mStateIdx[slot_idx]
            final_state_row = init_state_row
    num_chunks = (token_end - token_start + (BT - 1)) // BT
    last_chunk_len = token_end - token_start - (num_chunks - 1) * BT
    # warp-uniform: TMA coordinates and barrier addresses need uniform registers (inside the persistent item loop
    # the compiler cannot prove it and converts with R2UR at every use otherwise)
    return SeqlenInfo(
        cute.arch.make_warp_uniform(token_start),
        cute.arch.make_warp_uniform(token_end),
        cute.arch.make_warp_uniform(num_chunks),
        cute.arch.make_warp_uniform(last_chunk_len),
        cute.arch.make_warp_uniform(init_state_row),
        cute.arch.make_warp_uniform(final_state_row),
        cute.arch.make_warp_uniform(transition_row),
        zero_init_state,
        write_final_state,
    )


# fp32 wgmma accumulator -> bf16 register A operand, as in kda_prefill_sm90 (kept local: that module needs a newer
# CuTe DSL than this kernel does, and importing it would tie this engine's availability to it).
def c2a_layout(c, a):
    return cute.make_layout(
        (a, c.shape[1], (c.shape[2], cute.size(c, mode=[0]) // cute.size(a))),
        stride=(c.stride[0], c.stride[1], (c.stride[2], cute.size(a, mode=[2]) * c.stride[0][2])),
    )


@cute.jit
def acc_to_a(acc, a_shape):
    operand = cute.make_rmem_tensor_like(c2a_layout(acc.layout, a_shape), BF16)
    as_acc = cute.make_tensor(operand.iterator, acc.layout)
    as_acc.store(acc.load().to(BF16))
    return operand


@cute.jit
def gemm_issue(mma, acc, a, b, nk: cutlass.Constexpr):
    """Issue the wgmma k-blocks and commit, without waiting (the caller overlaps work, then wait_group)."""
    warpgroup.fence()
    for kb in cutlass.range_constexpr(nk):
        cute.gemm(mma, acc, a[None, None, kb], b[None, None, kb], acc)
    warpgroup.commit_group()


@cute.jit
def gemm_k(mma, acc, a, b, nk: cutlass.Constexpr):
    warpgroup.fence()
    for kb in cutlass.range_constexpr(nk):
        cute.gemm(mma, acc, a[None, None, kb], b[None, None, kb], acc)
    warpgroup.commit_group()
    warpgroup.wait_group(0)


@cute.jit
def stsm_store(mma, tid, acc, sdst, trans: cutlass.Constexpr, dt: cutlass.Constexpr = BF16):
    """Accumulator fragment of `mma` (fp32) -> 16-bit shared tile `sdst` with stmatrix (x4)."""
    tcm = cute.make_tiled_copy_C(cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(trans, 4), dt), mma)
    thm = tcm.get_slice(tid)
    rb = cute.make_rmem_tensor_like(acc, dt)
    rb.store(acc.load().to(dt))
    cute.copy(tcm, thm.retile(rb), thm.partition_D(sdst))


def stage_view(sX, idx, n=None):
    """Stage idx of a staged shared tensor with its alignment restated (a runtime stage index otherwise hides it);
    n = the stage stride in elements (default: the stage size, for compact layouts)."""
    s0 = sX[None, None, 0]
    if n is None:
        n = cute.size(s0)
    return cute.make_tensor(s0.iterator + cute.assume(idx * n, divby=n), s0.layout)


@dsl_user_op
def bulk_copy_to_peer(src_ptr, nbytes: int, mbar_ptr, peer_rank, *, loc=None, ip=None):
    """cp.async.bulk shared::cta -> shared::cluster: nbytes at src_ptr to the same offset in CTA peer_rank, with
    complete_tx on the peer's copy of mbar_ptr."""
    dsmem_ty = llvm.PointerType.get(AddressSpace.dsmem)
    rank = I32(peer_rank).ir_value(loc=loc, ip=ip)
    dst = nvvm.mapa(dsmem_ty, src_ptr.to_llvm_ptr(loc=loc, ip=ip), rank, loc=loc, ip=ip)
    mbar = nvvm.mapa(dsmem_ty, mbar_ptr.to_llvm_ptr(loc=loc, ip=ip), rank, loc=loc, ip=ip)
    llvm.inline_asm(
        None,
        [
            llvm.ptrtoint(T.i32(), dst, loc=loc, ip=ip),
            llvm.ptrtoint(T.i32(), src_ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip),
            I32(nbytes).ir_value(loc=loc, ip=ip),
            llvm.ptrtoint(T.i32(), mbar, loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def inv_block(
    mma16,
    thr16,
    cZ,
    sL,
    sW,
    sT,
    sBe,
    sl,
    st,
    sk,
    lane,
    bi,
    bj,
):
    """W_ij = -W_ii * sum_{k=j}^{i-1} L_ik W_kj  (bf16 mma.sync), T_ij = W_ij diag(beta_j) -> bf16 sT."""
    vWi = cute.make_tensor(sW.iterator + cute.assume((bi * 16) * LS + bi * 16, divby=8), cute.make_layout((16, 16), stride=(LS, 1)))
    accY = mma16.make_fragment_C(thr16.partition_C(vWi))
    accY.fill(0.0)
    tcAt = cute.make_tiled_copy_A(cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), LW), mma16)
    thrAt = tcAt.get_slice(lane)
    tcB = cute.make_tiled_copy_B(cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), LW), mma16)
    thrB = tcB.get_slice(lane)
    for bk in cutlass.range(bj, bi, unroll=1):
        # Y^T += W_kj^T L_ik^T:  A = W_kj^T (W_kj read column-major), B = L_ik^T as (N, K) = L_ik row-major
        vWt = cute.make_tensor(sW.iterator + cute.assume((bk * 16) * LS + bj * 16, divby=8), cute.make_layout((16, 16), stride=(1, LS)))
        vL = cute.make_tensor(sL[None, None, sl].iterator + cute.assume((bi * 16) * LS + bk * 16, divby=8), cute.make_layout((16, 16), stride=(LS, 1)))
        ra = mma16.make_fragment_A(thr16.partition_A(vWt))
        rb = mma16.make_fragment_B(thr16.partition_B(vL))
        cute.copy(tcAt, thrAt.partition_S(vWt), thrAt.retile(ra))
        cute.copy(tcB, thrB.partition_S(vL), thrB.retile(rb))
        cute.gemm(mma16, accY, ra, rb, accY)
    # Z^T = Y^T W_ii^T: the Y^T accumulator is the A fragment (same register order for a 16x16 m16n8k16 tile),
    # B = W_ii^T as (N, K) = W_ii row-major
    ra = mma16.make_fragment_A(thr16.partition_A(vWi))
    for e in cutlass.range_constexpr(cute.size(accY)):
        ra[e] = accY[e].to(LW)
    rb = mma16.make_fragment_B(thr16.partition_B(vWi))
    cute.copy(tcB, thrB.partition_S(vWi), thrB.retile(rb))
    accZ = mma16.make_fragment_C(thr16.partition_C(vWi))
    accZ.fill(0.0)
    cute.gemm(mma16, accZ, ra, rb, accZ)
    # accZ[e] = Z^T[m, n]:  W_ij = -Z, T_ij[n, m] = W_ij[n, m] beta_j[m]
    rZ = cute.make_rmem_tensor_like(accZ, LW)
    rT = cute.make_rmem_tensor_like(accZ, BF16)
    for e in cutlass.range_constexpr(cute.size(accZ)):
        xv = F32(0.0) - accZ[e]
        rZ[e] = xv.to(LW)
        rT[e] = (xv * sBe[bj * 16 + cZ[e][0], sk]).to(BF16)
    # destinations viewed transposed ((m, n) -> block element (n, m)), to match the Z^T fragment
    vWo = cute.make_tensor(sW.iterator + cute.assume((bi * 16) * LS + bj * 16, divby=8), cute.make_layout((16, 16), stride=(1, LS)))
    vTb = cute.local_tile(stage_view(sT, st), (16, 16), (bi, bj))
    vTo = cute.make_tensor(vTb.iterator, cute.select(vTb.layout, mode=[1, 0]))
    tcm = cute.make_tiled_copy_C(cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(True, 4), LW), mma16)
    thm = tcm.get_slice(lane)
    tcmb = cute.make_tiled_copy_C(cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(True, 4), BF16), mma16)
    thmb = tcmb.get_slice(lane)
    cute.arch.sync_warp()
    cute.copy(tcm, thm.retile(rZ), thm.partition_D(vWo))
    cute.copy(tcmb, thmb.retile(rT), thmb.partition_D(vTo))
    cute.arch.sync_warp()


def gate_log2(graw, head_idx, mALog, mDtBias, cfg):
    """log2-domain decay of one token from the gate input as given: FROST's gate load (frost/kernel/gdn_prefill_f16.py),
    branch for branch and operation for operation, on its flags (cfg.safe_gate, cfg.log_gate)."""
    graw = graw.to(F32)  # g may be fp32, bf16 or fp16
    if cfg.safe_gate:
        from cudnn.frost.tile_dsl.pointwise import softplus  # imported at trace time: only the safe-gate builds need it

        a = F32(0.0) - F32(LOG2E)  # no a_log: exp(0) = 1
        if cfg.has_a_log:
            a = F32(0.0) - cute.math.exp2(mALog[head_idx].to(F32) * F32(LOG2E), fastmath=True) * F32(LOG2E)
        bias = F32(0.0)
        if cfg.has_dt_bias:
            bias = mDtBias[head_idx].to(F32)
        return softplus(graw + bias) * a
    if cfg.log_gate:
        return graw * F32(LOG2E)
    return cute.math.log2(graw + F32(1e-10), fastmath=True)  # linear alpha in [0, 1]: alpha = 0 is a finite full reset


def beta_act(b, bm):
    """beta of one token from the beta input as given (bm = GdnPrefillCfg.beta_mode): FROST's in-kernel beta
    (common/gdn2_operands.py), sigmoid by the tanh identity (one MUFU.TANH, no division), times 2 for allow_neg_eigval,
    rounded to the bf16 io dtype as FROST and FLA's fused_beta_sigmoid store it."""
    if bm == 0:
        return b
    from cudnn.frost.tile_dsl.pointwise import sigmoid  # imported at trace time: only the sigmoid-beta builds need it

    return (sigmoid(b) * (F32(2.0) if bm == 2 else F32(1.0))).to(BF16).to(F32)


@cute.jit
def gate_stage(mG, mBeta, sG, sBe, t0, token_end, head_idx, s, lane, mALog, mDtBias, cfg: cutlass.Constexpr):
    """All 32 lanes: log2-domain inclusive cumsum of g and beta for one chunk into gate stage s (no arrive).

    Tokens at or past ``token_end`` (the ragged tail of the last chunk) read g = 0 and beta = 0: the decay stops at the last
    real token and beta = 0 zeroes their columns of T = (I + L)^-1 diag(beta), so they never reach N or the state.
    """
    cute.arch.sync_warp()
    t = t0 + lane
    x0 = F32(0.0)
    x1 = F32(0.0)
    b0 = F32(0.0)
    b1 = F32(0.0)
    if t < token_end:
        x0 = gate_log2(mG[t, head_idx], head_idx, mALog, mDtBias, cfg)
        b0 = beta_act(mBeta[t, head_idx].to(F32), cfg.beta_mode)
    if t + 32 < token_end:
        x1 = gate_log2(mG[t + 32, head_idx], head_idx, mALog, mDtBias, cfg)
        b1 = beta_act(mBeta[t + 32, head_idx].to(F32), cfg.beta_mode)
    for off in cutlass.range_constexpr(5):
        src = cutlass.max(lane - (1 << off), 0)
        y0 = cute.arch.shuffle_sync(x0, src)
        y1 = cute.arch.shuffle_sync(x1, src)
        if lane >= (1 << off):
            x0 = x0 + y0
            x1 = x1 + y1
    tot = cute.arch.shuffle_sync(x0, 31)
    sG[lane, s] = x0
    sG[lane + 32, s] = x1 + tot
    sBe[lane, s] = b0
    sBe[lane + 32, s] = b1


@cute.jit
def producer_warps(
    atom_k,
    atom_q,
    atom_v,
    PROD,
    tK,
    tQ,
    tV,
    dv_split_idx,
    sK,
    sQ,
    sV,
    pipe_q,
    pipe_v,
    mG,
    mBeta,
    sG,
    sBe,
    lane,
    work,
    pipe_k,
    pipe_g,
    cfg: cutlass.Constexpr,
    is_summary: cutlass.Constexpr = False,
    mALog=None,
    mDtBias=None,
    part: cutlass.Constexpr = "both",  # "tma": K / Q / V loads only (warp 8); "gates": the gate ring only (warp 9)
):
    """Warp 8: TMA loads of K(c+D_AHEAD), Q(c+1), V(c+1) and the gate scan of chunk c+D_AHEAD (whole warp)."""
    cpasync.prefetch_descriptor(atom_k)
    cpasync.prefetch_descriptor(atom_q)
    cpasync.prefetch_descriptor(atom_v)
    pK = pipeline.make_pipeline_state(PROD, NK)
    pG = pipeline.make_pipeline_state(PROD, NK)
    pQ = pipeline.make_pipeline_state(PROD, NQ)
    pV = pipeline.make_pipeline_state(PROD, NV)
    chunk_base = I32(0)  # chunks of earlier work items: keeps the ring stages and the cluster T / P parities global
    for jr in cutlass.range(work.rounds, unroll=1):
        w = item_at(work, jr, cfg)
        if w < work.end:
            pK = uniform_state(pK)
            pG = uniform_state(pG)
            pQ = uniform_state(pQ)
            pV = uniform_state(pV)
            head_idx = cute.arch.make_warp_uniform(w % cfg.num_heads_out)
            seqlen = make_seqlen_info(slot_of(work, w, cfg), work.num_slots, work.mCuSeqlens, cfg, is_summary, work.mStateIdx, work.mOrder, work.mPieceRows)
            token_start, token_end, num_chunks = seqlen.token_start, seqlen.token_end, seqlen.num_chunks
            # ---------------- TMA + gates (whole warp): Q(c+1), K(c+D_AHEAD) + gates of c+D_AHEAD, V(c+1)
            # GQA / GVA: output head head_idx reads q / k / v head head_idx // group (a TMA coordinate, no copies)
            # varlen: chunk c of this sequence starts at token token_start + 64 c (any token offset; TMA zero-fills past the end)
            gKh = cute.local_tile(cute.domain_offset((token_start, 0), tK[None, None, head_idx // cfg.k_head_group]), (BT, DK), (None, 0))
            gQh = cute.local_tile(cute.domain_offset((token_start, 0), tQ[None, None, head_idx // cfg.q_head_group]), (BT, DK), (None, 0))
            gVh = cute.local_tile(cute.domain_offset((token_start, 0), tV[None, None, head_idx // cfg.v_head_group]), (BT, VS), (None, dv_split_idx))
            cta1 = cute.make_layout(1)
            aKs, aKg = cpasync.tma_partition(atom_k, 0, cta1, cute.group_modes(sK, 0, 2), cute.group_modes(gKh, 0, 2))
            aQs, aQg = cpasync.tma_partition(atom_q, 0, cta1, cute.group_modes(sQ, 0, 2), cute.group_modes(gQh, 0, 2))
            aVs, aVg = cpasync.tma_partition(atom_v, 0, cta1, cute.group_modes(sV, 0, 2), cute.group_modes(gVh, 0, 2))
            for c in cutlass.range_constexpr(D_AHEAD):
                if c < num_chunks:
                    if cutlass.const_expr(part != "gates"):
                        pipe_k.producer_acquire(pK)
                        cute.copy(atom_k, aKg[(None, c)], aKs[(None, pK.index)], tma_bar_ptr=pipe_k.producer_get_barrier(pK))
                        pK.advance()
                    if cutlass.const_expr(part != "tma"):
                        pipe_g.producer_acquire(pG)
                        gate_stage(mG, mBeta, sG, sBe, token_start + c * BT, token_end, head_idx, pG.index, lane, mALog, mDtBias, cfg)
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            pipe_g.producer_commit(pG)
                        pG.advance()
            if cutlass.const_expr(part != "gates"):
                if num_chunks > 0:
                    if cutlass.const_expr(not is_summary):
                        pipe_q.producer_acquire(pQ)
                        cute.copy(atom_q, aQg[(None, 0)], aQs[(None, pQ.index)], tma_bar_ptr=pipe_q.producer_get_barrier(pQ))
                        pQ.advance()
                    pipe_v.producer_acquire(pV)
                    cute.copy(atom_v, aVg[(None, 0)], aVs[(None, pV.index)], tma_bar_ptr=pipe_v.producer_get_barrier(pV))
                    pV.advance()
            for c in cutlass.range(num_chunks, unroll=1):
                cq = c + 1
                if cutlass.const_expr(not is_summary and part != "gates"):
                    if cq < num_chunks:
                        pipe_q.producer_acquire(pQ)
                        cute.copy(atom_q, aQg[(None, cq)], aQs[(None, pQ.index)], tma_bar_ptr=pipe_q.producer_get_barrier(pQ))
                        pQ.advance()
                ck = c + D_AHEAD
                if ck < num_chunks:
                    if cutlass.const_expr(part != "gates"):
                        pipe_k.producer_acquire(pK)
                        cute.copy(atom_k, aKg[(None, ck)], aKs[(None, pK.index)], tma_bar_ptr=pipe_k.producer_get_barrier(pK))
                        pK.advance()
                    if cutlass.const_expr(part != "tma"):
                        pipe_g.producer_acquire(pG)
                        gate_stage(mG, mBeta, sG, sBe, token_start + ck * BT, token_end, head_idx, pG.index, lane, mALog, mDtBias, cfg)
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            pipe_g.producer_commit(pG)
                        pG.advance()
                cv = c + 1
                if cutlass.const_expr(part != "gates"):
                    if cv < num_chunks:
                        pipe_v.producer_acquire(pV)
                        cute.copy(atom_v, aVg[(None, cv)], aVs[(None, pV.index)], tma_bar_ptr=pipe_v.producer_get_barrier(pV))
                        pV.advance()
            chunk_base = cute.arch.make_warp_uniform(chunk_base + seqlen.num_chunks)


@cute.jit
def inverse_warp_group(
    warp,
    lane,
    twg,
    CONS,
    copy_f32,
    mma_ss,
    mma16,
    pipe_k,
    pipe_g,
    sK,
    sG,
    sBe,
    sW,
    sT,
    sL,
    sLd,
    work,
    cfg: cutlass.Constexpr,
    is_summary: cutlass.Constexpr,
    dv_split_idx,
    bTx,
):
    """WG3 (warps 12-15): for this CTA's chunks (cluster split), A = K K^T (wgmma) -> L (bf16, SMEM), then
    T = (I + L)^-1 diag(beta) on warps 12-13 by 16x16 substitution and mma.sync block substitution."""
    inverse_sync = pipeline.NamedBarrier(barrier_id=1, num_threads=64)  # the two inverse warps (12, 13)
    wg3_sync = pipeline.NamedBarrier(barrier_id=3, num_threads=128)  # the 128 threads of WG3
    w2 = warp - 12
    thr16 = mma16.get_slice(lane)
    cZ = thr16.partition_C(cute.make_identity_tensor((16, 16)))
    blk = w2 * 2 + lane // 16
    col = lane % 16
    r0 = blk * 16
    thr_ss = mma_ss.get_slice(0)
    thr_tc = cute.make_tiled_copy_C(copy_f32, mma_ss).get_slice(twg)
    accA = cute.make_rmem_tensor(thr_ss.partition_C(cute.make_identity_tensor((BT, BT))).shape, F32)
    tAccA = thr_tc.retile(accA)
    cA = thr_tc.partition_D(cute.make_identity_tensor((BT, BT)))
    if w2 == 0:
        # strictly-upper 16x16 blocks of T are always zero: clear them once in this CTA's own stage (the peer's
        # stage arrives whole, zeros included, by bulk copy)
        for bi in cutlass.range_constexpr(4):
            for bj in cutlass.range_constexpr(bi + 1, 4):
                for it in cutlass.range_constexpr(8):
                    e = it * 32 + lane
                    sT[bi * 16 + e // 16, bj * 16 + e % 16, dv_split_idx] = BF16(0.0)
    cK = pipeline.make_pipeline_state(CONS, NK)
    cG = pipeline.make_pipeline_state(CONS, NK)
    sl = 0
    chunk_base = I32(0)  # chunks of earlier work items: keeps the ring stages and the cluster T parities global
    for jr in cutlass.range(work.rounds, unroll=1):
        w = item_at(work, jr, cfg)
        if w < work.end:
            # every role must see the same chunk count: in summary mode a single-piece sequence runs no chunks
            seqlen = make_seqlen_info(slot_of(work, w, cfg), work.num_slots, work.mCuSeqlens, cfg, is_summary, work.mStateIdx, work.mOrder, work.mPieceRows)
            st = dv_split_idx
            num_chunks = seqlen.num_chunks
            for c in cutlass.range(num_chunks, unroll=1):
                gc = chunk_base + c  # global chunk index of this CTA pair: T stage gc % 2, gate stage gc % NK
                if (gc % 2) == dv_split_idx:  # cluster split: this CTA builds L and T only for its own chunks
                    pipe_k.consumer_wait(cK)
                    pipe_g.consumer_wait(cG)
                    ska = cK.index
                    sga = cG.index
                    sk = sga
                    # ---- A = K K^T -> L (all four warps; K and the gates stay valid: WG0 / WG1 release them only
                    # after T of this chunk has been used)
                    tKa = mma_ss.make_fragment_A(thr_ss.partition_A(sK[None, None, ska]))
                    tKb = mma_ss.make_fragment_B(thr_ss.partition_B(sK[None, None, ska]))
                    accA.fill(0.0)
                    gemm_k(mma_ss, accA, tKa, tKb, DK // 16)
                    for e in cutlass.range_constexpr(cute.size(tAccA)):
                        i = cA[e][0]
                        j = cA[e][1]
                        f = F32(0.0)
                        if j < i:
                            f = sBe[i, sga] * cute.math.exp2(sG[i, sga] - sG[j, sga], fastmath=True)
                        tAccA[e] = tAccA[e] * f
                    stsm_store(mma_ss, twg, accA, stage_view(sL, sl, BT * LS), False, LW)
                    wg3_sync.arrive_and_wait()  # L complete before the inverse warps read it
                    if warp < 14:
                        cute.arch.mbarrier_wait(bTx + 2 + dv_split_idx, ((gc // 2) & 1) ^ 1)  # both CTAs' WG1 are done with stage dv_split_idx
                        # (1) diagonal 16x16 blocks: warp 10 blocks 0-1, warp 11 blocks 2-3, one column per lane
                        # this warp's 32 rows (two blocks) to fp32 once: lane -> one row, 16 values
                        rw = w2 * 32 + lane
                        cv16 = cute.make_rmem_tensor(cute.make_layout(16), LW)
                        cute.autovec_copy(
                            cute.make_tensor(sL[None, None, sl].iterator + cute.assume(rw * LS + (rw // 16) * 16, divby=8), cute.make_layout(16)), cv16
                        )
                        cv32 = cute.make_rmem_tensor(cute.make_layout(16), F32)
                        cv32.store(cv16.load().to(F32))
                        cute.autovec_copy(cv32, cute.make_tensor(sLd.iterator + cute.assume(rw * LD, divby=4), cute.make_layout(16)))
                        cute.arch.sync_warp()
                        x = [F32(0.0)] * 16
                        for r in cutlass.range_constexpr(16):
                            nq = max(((r + 3) // 4) * 4, 4)  # the first r entries of row r, in 16-byte pieces
                            rowv = cute.make_tensor(sLd.iterator + cute.assume((r0 + r) * LD, divby=4), cute.make_layout(nq))
                            rr = cute.make_rmem_tensor(cute.make_layout(nq), F32)
                            cute.autovec_copy(rowv, rr)
                            va = F32(0.0)
                            vb = F32(0.0)
                            if col == r:
                                va = F32(1.0)
                            for q in cutlass.range_constexpr(0, r, 2):
                                va = va - rr[q] * x[q]
                            for q in cutlass.range_constexpr(1, r, 2):
                                vb = vb - rr[q] * x[q]
                            x[r] = va + vb
                        bcol = sBe[r0 + col, sk]
                        for r in cutlass.range_constexpr(16):
                            sW[r0 + r, r0 + col] = x[r].to(LW)
                            sT[r0 + r, r0 + col, st] = (x[r] * bcol).to(BF16)
                        inverse_sync.arrive_and_wait()
                        # (2) off-diagonal block columns are independent given the diagonal blocks:
                        #     warp 10: column 0 ; warp 11: columns 1 and 2
                        # one runtime loop (one copy of the code) over this warp's three blocks, in dependency order
                        for t in cutlass.range(3, unroll=1):
                            bi = t + 1
                            bj = I32(0)
                            if w2 == 1:
                                bi = I32(2)
                                if t > 0:
                                    bi = I32(3)
                                bj = I32(1)
                                if t == 2:
                                    bj = I32(2)
                            inv_block(mma16, thr16, cZ, sL, sW, sT, sBe, sl, st, sk, lane, bi, bj)
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        # both warps are done with sW before the next chunk's diagonal blocks overwrite it
                        inverse_sync.arrive_and_wait()
                        # both warps' T writes are fenced to the async proxy: publish locally, then copy into the peer's stage
                        if w2 == 0:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(bTx + dv_split_idx)
                                bulk_copy_to_peer(stage_view(sT, dv_split_idx).iterator, BT * BT * 2, bTx + dv_split_idx, 1 - dv_split_idx)
                    wg3_sync.arrive_and_wait()  # the inverse is done with L before the next chunk's L overwrites it
                cK.advance()
                cG.advance()
            chunk_base = cute.arch.make_warp_uniform(chunk_base + seqlen.num_chunks)


@cute.jit
def state_warp_group(
    copy_f32,
    mma_st,
    twg,
    mma_rs,
    CONS,
    PROD,
    a_shape,
    pipe_s,
    pipe_k,
    pipe_v,
    pipe_g,
    pipe_n,
    sG,
    mIS,
    dv_split_idx,
    mFS,
    sS,
    sK,
    sT,
    sN,
    sKt,
    sV,
    work,
    is_summary: cutlass.Constexpr,  # CP summary mode: H / M piece summaries, no output
    bTx,
    cfg: cutlass.Constexpr,
    mCkpt=None,
):
    """WG1: state chain for chunk c (S fp32 in registers); hands the S copy and N to WG0."""

    thr_st = mma_st.get_slice(0)
    thr_rs = mma_rs.get_slice(0)
    tcS = cute.make_tiled_copy_C(copy_f32, mma_st)
    thr_tcS = tcS.get_slice(twg)
    tcN = cute.make_tiled_copy_C(copy_f32, mma_rs)
    thr_tcN = tcN.get_slice(twg)

    accS = cute.make_rmem_tensor(thr_st.partition_C(cute.make_identity_tensor((VS, DK))).shape, F32)
    accB = cute.make_rmem_tensor(thr_rs.partition_C(cute.make_identity_tensor((VS, BT))).shape, F32)
    tAccS = thr_tcS.retile(accS)
    tAccB = thr_tcN.retile(accB)
    cB = thr_tcN.partition_D(cute.make_identity_tensor((VS, BT)))

    cK = pipeline.make_pipeline_state(CONS, NK)
    cG = pipeline.make_pipeline_state(CONS, NK)
    cV = pipeline.make_pipeline_state(CONS, NV)
    pS = pipeline.make_pipeline_state(PROD, NS)
    pN = pipeline.make_pipeline_state(PROD, NN)
    chunk_base = I32(0)  # chunks of earlier work items: keeps the ring stages and the cluster T / P parities global
    for jr in cutlass.range(work.rounds, unroll=1):
        w = item_at(work, jr, cfg)
        if w < work.end:
            head_idx = cute.arch.make_warp_uniform(w % cfg.num_heads_out)
            seqlen = make_seqlen_info(slot_of(work, w, cfg), work.num_slots, work.mCuSeqlens, cfg, is_summary, work.mStateIdx, work.mOrder, work.mPieceRows)
            num_chunks, init_state_row, final_state_row = seqlen.num_chunks, seqlen.init_state_row, seqlen.final_state_row
            zero_init_state, write_final_state = seqlen.zero_init_state, seqlen.write_final_state
            if zero_init_state:
                accS.fill(0.0)  # a later piece's H chain starts from zero
            else:
                gIS = cute.local_tile(mIS[init_state_row, head_idx, None, None], (VS, DK), (dv_split_idx, 0))  # a pool may pad its V stride
                cute.autovec_copy(thr_tcS.partition_D(gIS), tAccS)

            if cutlass.const_expr(cfg.ckpt_chunks > 0 and not cfg.ckpt_tma):
                ckpt_base = ckpt_row_base(work.mCuSeqlens, slot_of(work, w, cfg), cfg.ckpt_chunks * BT, twg % 32)
            for c in cutlass.range(num_chunks, unroll=1):
                if cutlass.const_expr(cfg.ckpt_chunks > 0 and not cfg.ckpt_tma):
                    # state checkpoint (fp32 / fp16 rows): S at token c * BT (the incoming state for c == 0), from registers
                    if c % cfg.ckpt_chunks == 0:
                        gCk = cute.make_tensor(
                            mCkpt[ckpt_base + c // cfg.ckpt_chunks, head_idx, None, None].iterator + dv_split_idx * VS * DK,
                            cute.make_layout((VS, DK), stride=(DK, 1)),
                        )
                        if cutlass.const_expr(mCkpt.element_type == F32):
                            cute.autovec_copy(tAccS, thr_tcS.partition_D(gCk))
                        else:
                            rCk = cute.make_rmem_tensor_like(tAccS, mCkpt.element_type)
                            rCk.store(tAccS.load().to(mCkpt.element_type))
                            cute.autovec_copy(rCk, thr_tcS.partition_D(gCk))
                # (1) bf16 copy of S: register A operand for #5, and SMEM copy for WG0's Q S^T
                aS = acc_to_a(accS, a_shape)
                if cutlass.const_expr(not is_summary):
                    pipe_s.producer_acquire(pS)
                    stsm_store(mma_st, twg, accS, stage_view(sS, pS.index), False)
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        pipe_s.producer_commit(pS)
                    pS.advance()
                # (2) #5  B^T = S K^T
                pipe_k.consumer_wait(cK)
                sk = cK.index
                tKb = mma_rs.make_fragment_B(thr_rs.partition_B(sK[None, None, sk]))
                accB.fill(0.0)
                gemm_k(mma_rs, accB, aS, tKb, DK // 16)
                # (3) R^T = V^T - gam_j B^T
                pipe_v.consumer_wait(cV)
                pipe_g.consumer_wait(cG)
                sv = cV.index
                sg = cG.index
                # V^T (d, j) of this chunk in the accumulator's layout, by ldmatrix
                tcv = cute.make_tiled_copy_C(cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), BF16), mma_rs)
                thv = tcv.get_slice(twg)
                sVt = cute.make_tensor(sV.iterator, cute.select(sV.layout, mode=[1, 0, 2]))
                rv = cute.make_rmem_tensor_like(accB, BF16)
                cute.copy(tcv, thv.partition_S(stage_view(sVt, sv, cute.size(sV[None, None, 0]))), thv.retile(rv))
                tRv = thr_tcN.retile(rv)
                for e in cutlass.range_constexpr(cute.size(tAccB)):
                    j = cB[e][1]
                    gj = cute.math.exp2(sG[j, sg], fastmath=True)
                    tAccB[e] = tRv[e].to(F32) - gj * tAccB[e]
                # the V reads above are generic-proxy loads and the next TMA load into this stage is an async-proxy write:
                # fence before releasing the stage (compute-sanitizer racecheck: WAR, missing fence.proxy.async)
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                pipe_v.consumer_release(cV)
                cV.advance()
                aR = acc_to_a(accB, a_shape)
                # (4) #6  N^T = R^T T^T
                # cluster split: stage c % 2 comes from CTA c % 2 (local, or the peer's bulk copy: arm its 8 KB here)
                gc = chunk_base + c
                stT = gc % 2
                if stT != dv_split_idx:
                    if twg == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(bTx + stT, BT * BT * 2)
                cute.arch.mbarrier_wait(bTx + stT, (gc // 2) & 1)
                tTb = mma_rs.make_fragment_B(thr_rs.partition_B(sT[None, None, stT]))
                accB.fill(0.0)
                gemm_k(mma_rs, accB, aR, tTb, BT // 16)
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(bTx + 2 + stT, peer_cta_rank_in_cluster=stT)  # stage stT lives in CTA stT
                # (5) N^T -> SMEM for WG0 ; N^T * 2^(gl2_C - gl2_j) -> register A operand of #7
                if cutlass.const_expr(not is_summary):
                    pipe_n.producer_acquire(pN)
                    stsm_store(mma_rs, twg, accB, stage_view(sN, pN.index), False)
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        pipe_n.producer_commit(pN)
                    pN.advance()
                glast = sG[BT - 1, sg]
                for e in cutlass.range_constexpr(cute.size(tAccB)):
                    dj = cute.math.exp2(glast - sG[cB[e][1], sg], fastmath=True)
                    tAccB[e] = tAccB[e] * dj
                aN = acc_to_a(accB, a_shape)
                # (6) #7  S = gam_C S + (N^T dec) K
                gC = cute.math.exp2(glast, fastmath=True)
                for e in cutlass.range_constexpr(cute.size(tAccS)):
                    tAccS[e] = tAccS[e] * gC
                tKt = mma_st.make_fragment_B(thr_st.partition_B(sKt[None, None, sk]))
                gemm_k(mma_st, accS, aN, tKt, BT // 16)
                cute.arch.sync_warp()
                pipe_k.consumer_release(cK)
                with cute.arch.elect_one():
                    pipe_g.consumer_release(cG)
                cK.advance()
                cG.advance()

            if write_final_state:
                gFS = cute.local_tile(mFS[final_state_row, head_idx, None, None], (VS, DK), (dv_split_idx, 0))
                cute.autovec_copy(tAccS, thr_tcS.partition_D(gFS))
            chunk_base = cute.arch.make_warp_uniform(chunk_base + seqlen.num_chunks)


@cute.jit
def checkpoint_warp(atom_ck, tCk, sS, pipe_s, CONS, work, dv_split_idx, lane, cfg: cutlass.Constexpr):
    """Warp 10 (cfg.ckpt_tma): one more consumer of the S ring.  At each checkpoint chunk it TMA-stores the bf16 copy of
    S that WG1 already wrote for WG0 (the state at the chunk's first token) to row ckpt_base + c // ckpt_chunks, and
    releases the stage once the store has read it; WG1 does no checkpoint work."""
    cpasync.prefetch_descriptor(atom_ck)
    # tile r of tCk ((rows x HO x DV) x DK) is the d_v slice r % 2 of (checkpoint row, head) r // 2
    gCk = cute.local_tile(tCk, (VS, DK), (None, 0))
    aSs, aCg = cpasync.tma_partition(atom_ck, 0, cute.make_layout(1), cute.group_modes(sS, 0, 2), cute.group_modes(gCk, 0, 2))
    cS = pipeline.make_pipeline_state(CONS, NS)
    for jr in cutlass.range(work.rounds, unroll=1):
        w = item_at(work, jr, cfg)
        if w < work.end:
            head_idx = cute.arch.make_warp_uniform(w % cfg.num_heads_out)
            slot = slot_of(work, w, cfg)
            seqlen = make_seqlen_info(slot, work.num_slots, work.mCuSeqlens, cfg, False, work.mStateIdx, work.mOrder, work.mPieceRows)
            ckpt_base = ckpt_row_base(work.mCuSeqlens, slot, cfg.ckpt_chunks * BT, lane)
            for c in cutlass.range(seqlen.num_chunks, unroll=1):
                pipe_s.consumer_wait(cS)
                with cute.arch.elect_one():
                    if c % cfg.ckpt_chunks == 0:
                        row = ckpt_base + c // cfg.ckpt_chunks
                        cute.copy(atom_ck, aSs[(None, cS.index)], aCg[(None, (row * cfg.num_heads_out + head_idx) * (DV // VS) + dv_split_idx)])
                        nvvm.cp_async_bulk_commit_group()
                        nvvm.cp_async_bulk_wait_group(0, read=True)  # the stage is read out before WG1 may rewrite it
                    pipe_s.consumer_release(cS)
                cS.advance()
    with cute.arch.elect_one():
        nvvm.cp_async_bulk_wait_group(0, read=False)  # every checkpoint row written before the CTA retires


@cute.jit
def output_warp_group(
    copy_f32,
    mma_ss,
    twg,
    atom_o,
    warp,
    CONS,
    mma_rs,
    tO,
    dv_split_idx,
    sO,
    a_shape,
    pipe_q,
    pipe_k,
    pipe_g,
    pipe_s,
    pipe_n,
    sQ,
    sK,
    sS,
    sN,
    sG,
    mO,
    work,
    is_summary: cutlass.Constexpr,  # CP summary mode: H / M piece summaries, no output
    scale: cutlass.Constexpr,
    cfg: cutlass.Constexpr,
    sP,
    bPx,
    mma_st,
    sKt,
    sT,
    mFS,
    bTx,
):
    """WG0: output O = Q S^T + P N for chunk c (P = Q K^T just in time), TMA store of O."""
    wg0_sync = pipeline.NamedBarrier(barrier_id=2, num_threads=128)  # the 128 threads of WG0
    o_store = pipeline.PipelineTmaStore.create(num_stages=NO, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread))

    # P cluster split (P built by CTA co % 2, shared through the P ring): a latency-bound launch only
    psplit = cfg.share_p_in_cluster and not is_summary
    thr_ss = mma_ss.get_slice(0)
    thr_rs = mma_rs.get_slice(0)
    tc = cute.make_tiled_copy_C(copy_f32, mma_ss)
    thr_tc = tc.get_slice(twg)
    accA = cute.make_rmem_tensor(thr_ss.partition_C(cute.make_identity_tensor((BT, BT))).shape, F32)
    accO = cute.make_rmem_tensor(thr_ss.partition_C(cute.make_identity_tensor((BT, VS))).shape, F32)
    tAccA = thr_tc.retile(accA)
    tAccO = thr_tc.retile(accO)
    cA = thr_tc.partition_D(cute.make_identity_tensor((BT, BT)))
    if warp == 0:
        cpasync.prefetch_descriptor(atom_o)

    # WG0 waits on and releases each chunk's K / gate stage in its output role (WG3 reads the same stages for L and T
    # without a release: WG0 and WG1 release a chunk only after its T has been used).
    cKo = pipeline.make_pipeline_state(CONS, NK)
    cGo = pipeline.make_pipeline_state(CONS, NK)
    cQ = pipeline.make_pipeline_state(CONS, NQ)
    cS = pipeline.make_pipeline_state(CONS, NS)
    cN = pipeline.make_pipeline_state(CONS, NN)
    aP = cute.make_rmem_tensor(c2a_layout(accA.layout, a_shape), BF16)
    aPv = cute.make_tensor(aP.iterator, accA.layout)
    if cutlass.const_expr(is_summary):
        thr_st = mma_st.get_slice(0)
        thr_tcSm = cute.make_tiled_copy_C(copy_f32, mma_st).get_slice(twg)
        thr_tcBm = cute.make_tiled_copy_C(copy_f32, mma_rs).get_slice(twg)
        accSm = cute.make_rmem_tensor(thr_st.partition_C(cute.make_identity_tensor((VS, DK))).shape, F32)
        accBm = cute.make_rmem_tensor(thr_rs.partition_C(cute.make_identity_tensor((VS, BT))).shape, F32)
        tAccSm = thr_tcSm.retile(accSm)
        tAccBm = thr_tcBm.retile(accBm)
        cSm = thr_tcSm.partition_D(cute.make_identity_tensor((VS, DK)))
        cBm = thr_tcBm.partition_D(cute.make_identity_tensor((VS, BT)))
    chunk_base = I32(0)  # chunks of earlier work items: keeps the ring stages and the cluster T / P parities global
    for jr in cutlass.range(work.rounds, unroll=1):
        w = item_at(work, jr, cfg)
        if w < work.end:
            head_idx = cute.arch.make_warp_uniform(w % cfg.num_heads_out)
            seqlen = make_seqlen_info(slot_of(work, w, cfg), work.num_slots, work.mCuSeqlens, cfg, is_summary, work.mStateIdx, work.mOrder, work.mPieceRows)
            token_start, last_chunk_len, num_chunks = seqlen.token_start, seqlen.last_chunk_len, seqlen.num_chunks
            transition_row = seqlen.transition_row
            gOh = cute.local_tile(cute.domain_offset((token_start, 0), tO[None, None, head_idx]), (BT, VS), (None, dv_split_idx))
            cO = thr_tc.partition_D(cute.make_identity_tensor((BT, VS)))
            aOs, aOg = cpasync.tma_partition(atom_o, 0, cute.make_layout(1), cute.group_modes(sO, 0, 2), cute.group_modes(gOh, 0, 2))
            if cutlass.const_expr(is_summary):
                for e in cutlass.range_constexpr(cute.size(tAccSm)):  # M starts as the identity rows of this d_v slice
                    mv = F32(0.0)
                    if dv_split_idx * VS + cSm[e][0] == cSm[e][1]:
                        mv = F32(1.0)
                    tAccSm[e] = mv
            for c in cutlass.range(num_chunks + D_AHEAD, unroll=1):
                co = c - D_AHEAD
                if co >= 0:  # K / gates of chunk co
                    pipe_k.consumer_wait(cKo)
                    pipe_g.consumer_wait(cGo)
                # ---- output part 1 for chunk co: #2  Q K^T just in time -> P (registers)
                out_on = co >= 0
                if cutlass.const_expr(is_summary):
                    out_on = cutlass.Boolean(False)  # summary mode: no output
                if out_on:
                    sk = cKo.index
                    sg = cGo.index
                    pipe_q.consumer_wait(cQ)
                    own_p = cutlass.Boolean(True)
                    if cutlass.const_expr(psplit):
                        own_p = ((chunk_base + co) % 2) == dv_split_idx  # cluster split: P of chunk co is built by CTA (global) co % 2
                        if own_p:
                            cute.arch.mbarrier_wait(bPx + 2 + dv_split_idx, (((chunk_base + co) // 2) & 1) ^ 1)  # both CTAs' P N are done with it
                    if own_p:
                        tQa = mma_ss.make_fragment_A(thr_ss.partition_A(sQ[None, None, cQ.index]))
                        tKb = mma_ss.make_fragment_B(thr_ss.partition_B(sK[None, None, sk]))
                        accA.fill(0.0)
                        gemm_issue(mma_ss, accA, tQa, tKb, DK // 16)
                        warpgroup.wait_group(0)
                        for e in cutlass.range_constexpr(cute.size(tAccA)):
                            i = cA[e][0]
                            j = cA[e][1]
                            f = F32(0.0)
                            if j <= i:
                                f = F32(scale) * cute.math.exp2(sG[i, sg] - sG[j, sg], fastmath=True)
                            tAccA[e] = tAccA[e] * f
                        if cutlass.const_expr(not psplit):
                            aPv.store(accA.load().to(BF16))
                        else:
                            stsm_store(mma_ss, twg, accA, stage_view(sP, dv_split_idx), False)
                        if cutlass.const_expr(psplit):
                            # all 128 threads' P stores fenced to the async proxy: publish locally, copy to the peer
                            cute.arch.fence_view_async_shared()
                            wg0_sync.arrive_and_wait()
                            if twg == 0:
                                cute.arch.mbarrier_arrive(bPx + dv_split_idx)
                                bulk_copy_to_peer(stage_view(sP, dv_split_idx).iterator, BT * BT * 2, bPx + dv_split_idx, 1 - dv_split_idx)
                # ---- summary mode: M (transition) chain step for chunk co -- WG1's state step with V = 0, no S / N handoff
                if cutlass.const_expr(is_summary):
                    if co >= 0:
                        aSm = acc_to_a(accSm, a_shape)
                        pipe_k.consumer_wait(cKo)
                        skm = cKo.index
                        tKm = mma_rs.make_fragment_B(thr_rs.partition_B(sK[None, None, skm]))
                        accBm.fill(0.0)
                        gemm_k(mma_rs, accBm, aSm, tKm, DK // 16)
                        pipe_g.consumer_wait(cGo)
                        sgm = cGo.index
                        for e in cutlass.range_constexpr(cute.size(tAccBm)):
                            gjm = cute.math.exp2(sG[cBm[e][1], sgm], fastmath=True)
                            tAccBm[e] = F32(0.0) - gjm * tAccBm[e]
                        aRm = acc_to_a(accBm, a_shape)
                        stT = (chunk_base + co) % 2  # T of chunk co: WG1 armed the peer copy's bytes; WG0 only waits
                        cute.arch.mbarrier_wait(bTx + stT, ((chunk_base + co) // 2) & 1)
                        tTm = mma_rs.make_fragment_B(thr_rs.partition_B(sT[None, None, stT]))
                        accBm.fill(0.0)
                        gemm_k(mma_rs, accBm, aRm, tTm, BT // 16)
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(bTx + 2 + stT, peer_cta_rank_in_cluster=stT)
                        glm = sG[BT - 1, sgm]
                        for e in cutlass.range_constexpr(cute.size(tAccBm)):
                            djm = cute.math.exp2(glm - sG[cBm[e][1], sgm], fastmath=True)
                            tAccBm[e] = tAccBm[e] * djm
                        aNm = acc_to_a(accBm, a_shape)
                        gCm = cute.math.exp2(glm, fastmath=True)
                        for e in cutlass.range_constexpr(cute.size(tAccSm)):
                            tAccSm[e] = tAccSm[e] * gCm
                        tKtm = mma_st.make_fragment_B(thr_st.partition_B(sKt[None, None, skm]))
                        gemm_k(mma_st, accSm, aNm, tKtm, BT // 16)
                        cute.arch.sync_warp()
                        pipe_k.consumer_release(cKo)
                        with cute.arch.elect_one():
                            pipe_g.consumer_release(cGo)
                        cKo.advance()
                        cGo.advance()
                # ---- output part 2 for chunk co: #3 + #4, epilogue, TMA store
                if out_on:
                    sg = cGo.index
                    so = co % NO
                    pipe_s.consumer_wait(cS)
                    tQa = mma_ss.make_fragment_A(thr_ss.partition_A(sQ[None, None, cQ.index]))
                    tSb = mma_ss.make_fragment_B(thr_ss.partition_B(sS[None, None, cS.index]))
                    accO.fill(0.0)
                    gemm_k(mma_ss, accO, tQa, tSb, DK // 16)
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        pipe_s.consumer_release(cS)
                    pipe_q.consumer_release(cQ)
                    cS.advance()
                    cQ.advance()
                    for e in cutlass.range_constexpr(cute.size(tAccO)):
                        fo = F32(scale) * cute.math.exp2(sG[cA[e][0], sg], fastmath=True)
                        tAccO[e] = tAccO[e] * fo
                    pipe_n.consumer_wait(cN)
                    if cutlass.const_expr(not psplit):
                        tNb = mma_rs.make_fragment_B(thr_rs.partition_B(sN[None, None, cN.index]))
                        gemm_k(mma_rs, accO, aP, tNb, BT // 16)
                    else:
                        # cluster split: P of chunk co sits in P stage co % 2 (local, or the peer's bulk copy: arm its 8 KB)
                        spp = (chunk_base + co) % 2
                        if spp != dv_split_idx:
                            if twg == 0:
                                cute.arch.mbarrier_arrive_and_expect_tx(bPx + spp, BT * BT * 2)
                        cute.arch.mbarrier_wait(bPx + spp, ((chunk_base + co) // 2) & 1)
                        tPa = mma_ss.make_fragment_A(thr_ss.partition_A(sP[None, None, spp]))
                        tNb = mma_ss.make_fragment_B(thr_ss.partition_B(sN[None, None, cN.index]))
                        gemm_k(mma_ss, accO, tPa, tNb, BT // 16)
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        pipe_n.consumer_release(cN)
                        if cutlass.const_expr(psplit):
                            cute.arch.mbarrier_arrive(bPx + 2 + spp, peer_cta_rank_in_cluster=spp)  # stage lives in CTA spp
                        pipe_g.consumer_release(cGo)
                    pipe_k.consumer_release(cKo)
                    cN.advance()
                    cKo.advance()
                    cGo.advance()
                    if warp == 0:
                        with cute.arch.elect_one():
                            o_store.producer_acquire()  # the O stage is free: its previous TMA store has read it
                    wg0_sync.arrive_and_wait()
                    # a full chunk goes out by TMA; the ragged last chunk is stored row by row so it cannot overwrite the
                    # first tokens of the next sequence (its rows past the end are garbage from the padded tail)
                    tail = cutlass.Boolean(False)
                    if co == num_chunks - 1:
                        if last_chunk_len < BT:
                            tail = cutlass.Boolean(True)
                    rOb = cute.make_rmem_tensor_like(tAccO, BF16)
                    rOb.store(tAccO.load().to(BF16))
                    if not tail:
                        stsm_store(mma_ss, twg, accO, stage_view(sO, so), False)
                    else:
                        t0o = token_start + co * BT
                        for e in cutlass.range_constexpr(cute.size(rOb)):
                            if cO[e][0] < last_chunk_len:
                                mO[t0o + cO[e][0], dv_split_idx * VS + cO[e][1], head_idx] = rOb[e]
                    cute.arch.fence_view_async_shared()
                    wg0_sync.arrive_and_wait()
                    if not tail:
                        if warp == 0:
                            with cute.arch.elect_one():
                                cute.copy(atom_o, aOs[(None, so)], aOg[(None, co)])
                                o_store.producer_commit()
            if cutlass.const_expr(is_summary):
                gFM = cute.make_tensor(mFS[transition_row, head_idx, None, None].iterator + dv_split_idx * VS * DK, cute.make_layout((VS, DK), stride=(DK, 1)))
                cute.autovec_copy(tAccSm, thr_tcSm.partition_D(gFM))
            chunk_base = cute.arch.make_warp_uniform(chunk_base + seqlen.num_chunks)
    if warp == 0:
        with cute.arch.elect_one():
            cute.arch.cp_async_bulk_wait_group(0, read=False)  # all O stores complete (o_store.producer_tail only waits for the reads)


@cute.kernel
def hopper_gdn_prefill(
    atom_k: cute.CopyAtom,
    tK: cute.Tensor,
    atom_q: cute.CopyAtom,
    tQ: cute.Tensor,
    atom_v: cute.CopyAtom,
    tV: cute.Tensor,
    atom_o: cute.CopyAtom,
    tO: cute.Tensor,
    atom_ck: cute.CopyAtom,  # bf16 checkpoint rows (cfg.ckpt_tma), else None
    tCk: cute.Tensor,
    mO: cute.Tensor,
    mG: cute.Tensor,
    mBeta: cute.Tensor,
    mCuSeqlens: cute.Tensor,
    mIS: cute.Tensor,
    mFS: cute.Tensor,
    mOrder: cute.Tensor,
    mALog: cute.Tensor,
    mDtBias: cute.Tensor,
    mStateIdx: cute.Tensor,
    mCkpt: cute.Tensor,
    mPieceRows: cute.Tensor,
    num_slots: cutlass.Int32,  # sequence slots: sequences x splits (launch argument, not a compile key)
    mma_ss: cute.TiledMma,
    mma_rs: cute.TiledMma,
    mma_st: cute.TiledMma,
    mma16: cute.TiledMma,
    sK_l: cute.ComposedLayout,
    sQ_l: cute.ComposedLayout,
    sS_l: cute.ComposedLayout,
    sT_l: cute.ComposedLayout,
    sN_l: cute.ComposedLayout,
    sO_l: cute.ComposedLayout,
    sV_l: cute.ComposedLayout,
    sP_l: cute.ComposedLayout,
    scale: cutlass.Constexpr,
    is_summary: cutlass.Constexpr,  # CP summary mode: H / M piece summaries, no output
    cfg: cutlass.Constexpr,  # (q_ratio, k_ratio, v_ratio, p_split, pieces)
):
    tidx, _, _ = cute.arch.thread_idx()
    dv_split_idx, by_, bz_ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    wg = warp // 4
    lane = tidx % 32
    twg = tidx % 128

    # ------------------------------------------------------------------ SMEM
    smem = SmemAllocator()
    bK = smem.allocate_array(cutlass.Int64, 2 * NK, byte_alignment=16)
    bG = smem.allocate_array(cutlass.Int64, 2 * NK, byte_alignment=16)
    bQ = smem.allocate_array(cutlass.Int64, 2 * NQ, byte_alignment=16)
    bV = smem.allocate_array(cutlass.Int64, 2 * NV, byte_alignment=16)
    bS = smem.allocate_array(cutlass.Int64, 2 * NS, byte_alignment=16)
    bN = smem.allocate_array(cutlass.Int64, 2 * NN, byte_alignment=16)
    bTx = smem.allocate_array(cutlass.Int64, 4, byte_alignment=16)  # cluster-split T ring: full[0:2], empty[2:4]
    bPx = smem.allocate_array(cutlass.Int64, 4, byte_alignment=16)  # cluster-split P ring: full[0:2], empty[2:4]
    sK = smem.allocate_tensor(BF16, sK_l.outer, byte_alignment=1024, swizzle=sK_l.inner)
    sQ = smem.allocate_tensor(BF16, sQ_l.outer, byte_alignment=1024, swizzle=sQ_l.inner)
    sS = smem.allocate_tensor(BF16, sS_l.outer, byte_alignment=1024, swizzle=sS_l.inner)
    sT = smem.allocate_tensor(BF16, sT_l.outer, byte_alignment=1024, swizzle=sT_l.inner)
    sN = smem.allocate_tensor(BF16, sN_l.outer, byte_alignment=1024, swizzle=sN_l.inner)
    sV = smem.allocate_tensor(BF16, sV_l.outer, byte_alignment=1024, swizzle=sV_l.inner)
    sO = smem.allocate_tensor(BF16, sO_l.outer, byte_alignment=1024, swizzle=sO_l.inner)
    sP = smem.allocate_tensor(BF16, sP_l.outer, byte_alignment=1024, swizzle=sP_l.inner)
    sL = smem.allocate_tensor(LW, cute.make_layout((BT, BT, NL), stride=(LS, 1, BT * LS)), byte_alignment=128)
    sW = smem.allocate_tensor(LW, cute.make_layout((BT, BT), stride=(LS, 1)), byte_alignment=128)
    sLd = smem.allocate_tensor(F32, cute.make_layout((BT, 16), stride=(LD, 1)), byte_alignment=128)
    sG = smem.allocate_tensor(F32, cute.make_layout((BT, NK), stride=(1, BT)), byte_alignment=128)
    sBe = smem.allocate_tensor(F32, cute.make_layout((BT, NK), stride=(1, BT)), byte_alignment=128)

    # K viewed as the MN-major B operand of S += N^T K  (N = d_k, K = tokens): same bytes, modes swapped
    sKt = cute.make_tensor(sK.iterator, cute.select(sK.layout, mode=[1, 0, 2]))

    # ------------------------------------------------------------------ pipelines
    # Counts are in warps: a TMA pipeline's consumer_release signals from lane 0 of each calling warp, and for the
    # thread pipelines every role does sync_warp() and lets lane 0 commit / release for its warp.
    TG = partial(pipeline.CooperativeGroup, pipeline.Agent.Thread)
    WG0_W, WG1_W = 4, 4
    pipe_k = pipeline.PipelineTmaAsync.create(
        num_stages=NK,
        producer_group=TG(1),
        consumer_group=TG(WG0_W + WG1_W),  # K: read by WG0 and WG1
        tx_count=BT * DK * 2,
        barrier_storage=bK,
        defer_sync=True,
    )
    pipe_g = pipeline.PipelineAsync.create(num_stages=NK, producer_group=TG(1), consumer_group=TG(WG0_W + WG1_W), barrier_storage=bG, defer_sync=True)
    pipe_q = pipeline.PipelineTmaAsync.create(
        num_stages=NQ, producer_group=TG(1), consumer_group=TG(WG0_W), tx_count=BT * DK * 2, barrier_storage=bQ, defer_sync=True
    )
    pipe_v = pipeline.PipelineTmaAsync.create(
        num_stages=NV, producer_group=TG(1), consumer_group=TG(WG1_W), tx_count=BT * VS * 2, barrier_storage=bV, defer_sync=True
    )
    pipe_s = pipeline.PipelineAsync.create(  # S: read by WG0, and by the checkpoint warp (cfg.ckpt_tma)
        num_stages=NS, producer_group=TG(WG1_W), consumer_group=TG(WG0_W + int(cfg.ckpt_tma)), barrier_storage=bS, defer_sync=True
    )
    pipe_n = pipeline.PipelineAsync.create(num_stages=NN, producer_group=TG(WG1_W), consumer_group=TG(WG0_W), barrier_storage=bN, defer_sync=True)
    PROD = pipeline.PipelineUserType.Producer
    CONS = pipeline.PipelineUserType.Consumer
    if warp == 0:
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(bTx + i, 1)
                cute.arch.mbarrier_init(bTx + 2 + i, 2 * (WG1_W + WG0_W) if is_summary else 2 * WG1_W)
                cute.arch.mbarrier_init(bPx + i, 1)
                cute.arch.mbarrier_init(bPx + 2 + i, 2 * WG0_W)
    cute.arch.mbarrier_init_fence()
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()

    # work items w = slot * HO + head: one per CTA pair (grid [2, HO, slots]), or, persistent, a strided walk over all of
    # them (grid [2, pairs, 1]: pair by_ runs items by_, by_ + pairs, ...; both CTAs of the pair see the same items)
    num_items = cfg.num_heads_out * num_slots
    if cutlass.const_expr(cfg.num_splits > 0):
        num_items = mPieceRows[cute.size(mPieceRows) - 1]  # FROST's main_rows[N] = filled slots x HO, read on the device
    if cutlass.const_expr(cfg.persistent):
        _, n_pairs, _ = cute.arch.grid_dim()
        work = WorkItems(by_, num_items, n_pairs, (num_items + n_pairs - 1) // n_pairs, mCuSeqlens, mOrder, num_slots, mStateIdx, mPieceRows)
    else:
        work = WorkItems(bz_ * cfg.num_heads_out + by_, num_items, num_items, 1, mCuSeqlens, mOrder, num_slots, mStateIdx, mPieceRows)
    a_shape = mma_rs.tv_layout_A.shape[1]
    # set once here, before the role dispatch: a .set() inside a role function would mutate the shared TiledMma
    # in one warpgroup's branch region and break SSA dominance for the other roles
    mma_ss.set(warpgroup.Field.ACCUMULATE, True)
    mma_rs.set(warpgroup.Field.ACCUMULATE, True)
    mma_st.set(warpgroup.Field.ACCUMULATE, True)
    copy_f32 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F32)

    # =================================================================== WG2: producers
    if wg == 2:
        cute.arch.warpgroup_reg_dealloc(REG_WG2_PERSIST if cfg.persistent else REG_WG2)
        if warp == 8:
            producer_warps(
                atom_k,
                atom_q,
                atom_v,
                PROD,
                tK,
                tQ,
                tV,
                dv_split_idx,
                sK,
                sQ,
                sV,
                pipe_q,
                pipe_v,
                mG,
                mBeta,
                sG,
                sBe,
                lane,
                work,
                pipe_k,
                pipe_g,
                cfg,
                is_summary,
                mALog,
                mDtBias,
                "tma",
            )
        elif warp == 9:
            producer_warps(
                atom_k,
                atom_q,
                atom_v,
                PROD,
                tK,
                tQ,
                tV,
                dv_split_idx,
                sK,
                sQ,
                sV,
                pipe_q,
                pipe_v,
                mG,
                mBeta,
                sG,
                sBe,
                lane,
                work,
                pipe_k,
                pipe_g,
                cfg,
                is_summary,
                mALog,
                mDtBias,
                "gates",
            )  # the gate scan on its own warp (as FROST's gate producer)
        elif warp == 10:
            if cutlass.const_expr(cfg.ckpt_tma):
                checkpoint_warp(atom_ck, tCk, sS, pipe_s, CONS, work, dv_split_idx, lane, cfg)

    # =================================================================== WG3: K K^T -> L, inverse
    elif wg == 3:
        cute.arch.warpgroup_reg_dealloc(REG_WG3_PERSIST if cfg.persistent else REG_WG3)
        inverse_warp_group(
            warp, lane, twg, CONS, copy_f32, mma_ss, mma16, pipe_k, pipe_g, sK, sG, sBe, sW, sT, sL, sLd, work, cfg, is_summary, dv_split_idx, bTx
        )

    # =================================================================== WG1: state chain
    elif wg == 1:
        cute.arch.warpgroup_reg_alloc(REG_WG1)
        state_warp_group(
            copy_f32,
            mma_st,
            twg,
            mma_rs,
            CONS,
            PROD,
            a_shape,
            pipe_s,
            pipe_k,
            pipe_v,
            pipe_g,
            pipe_n,
            sG,
            mIS,
            dv_split_idx,
            mFS,
            sS,
            sK,
            sT,
            sN,
            sKt,
            sV,
            work,
            is_summary,
            bTx,
            cfg,
            mCkpt,
        )

    # =================================================================== WG0: scores + output
    else:
        cute.arch.warpgroup_reg_alloc(REG_WG0_PERSIST if cfg.persistent else REG_WG0)  # 512 threads start at 128
        output_warp_group(
            copy_f32,
            mma_ss,
            twg,
            atom_o,
            warp,
            CONS,
            mma_rs,
            tO,
            dv_split_idx,
            sO,
            a_shape,
            pipe_q,
            pipe_k,
            pipe_g,
            pipe_s,
            pipe_n,
            sQ,
            sK,
            sS,
            sN,
            sG,
            mO,
            work,
            is_summary,
            scale,
            cfg,
            sP,
            bPx,
            mma_st,
            sKt,
            sT,
            mFS,
            bTx,
        )

    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()


@cute.jit
def host(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mO: cute.Tensor,
    mG: cute.Tensor,
    mBeta: cute.Tensor,
    mCuSeqlens: cute.Tensor,
    mIS: cute.Tensor,
    mFS: cute.Tensor,
    mOrder: cute.Tensor,
    mALog: cute.Tensor,
    mDtBias: cute.Tensor,
    mStateIdx: cute.Tensor,
    mCkpt: cute.Tensor,
    mPieceRows: cute.Tensor,
    num_slots: cutlass.Int32,  # sequence slots (sequences x splits)
    n_pairs: cutlass.Int32,  # persistent: CTA pairs walking the items (unused otherwise)
    scale: cutlass.Constexpr,
    is_summary: cutlass.Constexpr,  # CP summary mode: H / M piece summaries, no output
    cfg: cutlass.Constexpr,
    stream: cudadrv.CUstream,
):
    # q / k / v / o arrive as [T, H, D]: TMA walks them as (T, D, H)
    mQ, mK, mV, mO = (cute.make_tensor(x.iterator, cute.select(x.layout, mode=[0, 2, 1])) for x in (mQ, mK, mV, mO))
    K_MAJ = cute.nvgpu.OperandMajorMode.K
    MN_MAJ = cute.nvgpu.OperandMajorMode.MN
    mma_ss = hh.make_trivial_tiled_mma(BF16, BF16, K_MAJ, K_MAJ, F32, (1, 1, 1), tiler_mn=(64, 64))
    mma_rs = hh.make_trivial_tiled_mma(BF16, BF16, K_MAJ, K_MAJ, F32, (1, 1, 1), tiler_mn=(64, 64), a_source=warpgroup.OperandSource.RMEM)
    mma_st = hh.make_trivial_tiled_mma(BF16, BF16, K_MAJ, MN_MAJ, F32, (1, 1, 1), tiler_mn=(64, 128), a_source=warpgroup.OperandSource.RMEM)
    mma16 = cute.make_tiled_mma(cute.nvgpu.warp.MmaF16BF16Op(LW, F32, (16, 8, 16)))

    sK_l = hh.make_smem_layout_b(LayoutEnum.ROW_MAJOR, (64, BT, DK), BF16, NK)
    sQ_l = hh.make_smem_layout_a(LayoutEnum.ROW_MAJOR, (BT, 64, DK), BF16, NQ)
    sS_l = hh.make_smem_layout_b(LayoutEnum.ROW_MAJOR, (64, VS, DK), BF16, NS)
    sT_l = hh.make_smem_layout_b(LayoutEnum.ROW_MAJOR, (64, BT, BT), BF16, NT)
    sN_l = hh.make_smem_layout_b(LayoutEnum.ROW_MAJOR, (64, VS, BT), BF16, NN)
    sO_l = hh.make_smem_layout_a(LayoutEnum.ROW_MAJOR, (BT, 64, VS), BF16, NO)
    sP_l = hh.make_smem_layout_a(LayoutEnum.ROW_MAJOR, (BT, VS, BT), BF16, 2)  # P ring (cluster split)
    sV_l = hh.make_smem_layout_a(LayoutEnum.ROW_MAJOR, (BT, 64, VS), BF16, NV)

    g2s = cpasync.CopyBulkTensorTileG2SOp()
    atom_k, tK = cpasync.make_tiled_tma_atom(g2s, mK, cute.slice_(sK_l, (None, None, 0)), (BT, DK))
    atom_q, tQ = cpasync.make_tiled_tma_atom(g2s, mQ, cute.slice_(sQ_l, (None, None, 0)), (BT, DK))
    atom_v, tV = cpasync.make_tiled_tma_atom(g2s, mV, cute.slice_(sV_l, (None, None, 0)), (BT, VS))
    atom_o, tO = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mO, cute.slice_(sO_l, (None, None, 0)), (BT, VS))
    atom_ck, tCk = None, None
    if cutlass.const_expr(cfg.ckpt_tma):
        # packed [rows, HO, DV, DK] checkpoint rows as one (rows * HO * DV, DK) matrix: stored from the S stage's layout
        mCk2 = cute.make_tensor(mCkpt.iterator, cute.make_layout((mCkpt.shape[0] * (cfg.num_heads_out * DV), DK), stride=(DK, 1)))
        atom_ck, tCk = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mCk2, cute.slice_(sS_l, (None, None, 0)), (VS, DK))

    hopper_gdn_prefill(
        atom_k,
        tK,
        atom_q,
        tQ,
        atom_v,
        tV,
        atom_o,
        tO,
        atom_ck,
        tCk,
        mO,
        mG,
        mBeta,
        mCuSeqlens,
        mIS,
        mFS,
        mOrder,
        mALog,
        mDtBias,
        mStateIdx,
        mCkpt,
        mPieceRows,
        num_slots,
        mma_ss,
        mma_rs,
        mma_st,
        mma16,
        sK_l,
        sQ_l,
        sS_l,
        sT_l,
        sN_l,
        sO_l,
        sV_l,
        sP_l,
        scale,
        is_summary,
        cfg,
    ).launch(
        grid=[DV // VS, n_pairs if cfg.persistent else cfg.num_heads_out, 1 if cfg.persistent else num_slots],
        block=[512, 1, 1],
        cluster=[2, 1, 1],
        stream=stream,
    )


_CACHE = {}


_CUTE_DTYPE = {"bfloat16": BF16, "float16": F16, "float32": F32, "int32": I32, "int64": cutlass.Int64}


def cute_dtype(t):
    """The CuTe element type of a buffer: a variant-pack operand, a workspace carve or a torch tensor (dtype by name)."""
    return _CUTE_DTYPE[buffers.dtype_name(t)]


def is_packed(x) -> bool:
    return buffers.is_contiguous(list(x.shape), list(x.stride()))


def fake_rows(x, align):
    """Compile-time stand-in for a packed row-major tensor whose leading (token / row) extent is a launch value: the
    other extents are static and the compact row-major strides follow from them, as the kernel bakes them (QSA's
    make_fake_compact_tensor form)."""
    rank = len(x.shape)
    return cute.runtime.make_fake_compact_tensor(
        cute_dtype(x), (cute.sym_int(),) + tuple(int(e) for e in x.shape[1:]), stride_order=tuple(reversed(range(rank))), assumed_align=align
    )


def fake_1d(x, align=4):
    return cute.runtime.make_fake_tensor(cute_dtype(x), (cute.sym_int(),), (1,), assumed_align=align)


def fake_strided(x, align=16, div=None):
    """Compile-time stand-in for a tensor read through the caller's strides: a launch-value leading extent, static
    inner extents, unit last stride and the other strides launch values (64-bit), each a multiple of 16 bytes -- the
    contract the engine checks (q / k / v slices of a fused qkv buffer, a padded state pool), which lets the compiler
    keep 16-byte vector accesses."""
    div = 16 // x.element_size() if div is None else div
    stride = tuple(cute.sym_int64(divisibility=div) for _ in range(len(x.shape) - 1)) + (1,)
    return cute.runtime.make_fake_tensor(cute_dtype(x), (cute.sym_int(),) + tuple(int(e) for e in x.shape[1:]), stride, assumed_align=align)


def run(
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
    initial_state,
    o,
    final_state,
    scale,
    stream_ptr,
    summary=False,
    pieces=0,
    persistent=None,
    safe_gate=False,
    log_gate=True,
    a_log=None,
    dt_bias=None,
    beta_mode=0,
    state_indices=None,
    piece_table=None,
    state_checkpoints=None,
    checkpoint_every=0,
    order_buf=None,
):
    """Destination-passing forward: writes ``o`` and ``final_state`` in place.

    q: [T, Hq, 128], k: [T, Hk, 128], v: [T, Hv, 128] bf16 (THD, packed); g: [T, HO] fp32 natural-log decay;
    beta: [T, HO]; cu_seqlens: [N + 1] int32 sequence boundaries (any lengths, including 0);
    initial_state / final_state: [N, HO, 128 (d_v), 128 (d_k)] fp32; o: [T, HO, 128] bf16, with HO = max(Hq, Hk, Hv) and
    every head count dividing HO (output head h reads q / k / v head h // (HO / H)).  q and k are read as given (the
    engine applies a q/k L2 norm beforehand: FROST's pre-pass writes normalized copies).

    ``summary=True`` (context parallelism): no output; final_state is [2N, HO, 128, 128] and receives
    each sequence's two FROST piece summaries from one launch, H (the final state from initial_state, rows [0, N)) and
    M (the transition, rows [N, 2N), such that the true final state is S_in @ M + H for any incoming state S_in).

    ``pieces=P > 0`` (context parallelism): the batch runs as the filled slots of ``piece_table`` = (cu_pieces int32
    [N * P + 1], main_rows int32 [N + 1] row bases slot * HO), FROST's piece table built on the device by
    ``piece_chain.run_piece_table`` (equal-span chunk-aligned pieces, a sequence taking slots in proportion to its
    length; main_rows[N] / HO slots filled).  State rows are slot rows: with ``summary`` final_state is [2 * N * P] (H at row
    slot, M at row N * P + slot) and every piece starts from zero (initial_state is not read); without, initial_state holds
    every slot's entry state ([N * P]) and a sequence's last piece writes final_state ([N]).

    ``state_checkpoints`` (with ``checkpoint_every``, a multiple of 64): [rows, HO, 128, 128] fp32 / bf16 / fp16 receives
    each sequence's state at tokens 0, checkpoint_every, 2 * checkpoint_every, ... before its end (row 0: the incoming
    state), (len - 1) // checkpoint_every + 1 rows per non-empty sequence, packed in sequence order (each sequence's
    first row is summed in the kernel).  bf16 rows go out by TMA from the kernel's bf16 copy of S.  Not with pieces.

    Operands are any DLPack buffers (the engine's variant-pack views and workspace carves; torch tensors in direct
    calls).  ``order_buf`` (int32 [N]) holds the persistent launch's longest-first order, written on the device here (the
    engine carves it from its workspace).

    ``initial_state=None``: every sequence starts from the zero state, which the kernel builds itself (no load).

    Empty sequences (any number, including all of them) pass their state through inside the kernel, as FROST's do.
    """
    assert not (pieces and q.shape[0] == 0), "pieces need tokens"
    T, Hq = q.shape[0], q.shape[1]
    if T == 0:
        # no tokens at all: the kernel reads none of the token tensors (every sequence has 0 chunks), but a TMA
        # descriptor needs a non-empty box, so they are stood in for by one-row buffers (no device work); the engine
        # hands one-row workspace carves, a direct torch caller gets one-row allocations here
        def one_row(x):
            return None if x is None else x.new_empty((1, *x.shape[1:]))

        q, k, v, o, g, beta = (one_row(x) for x in (q, k, v, o, g, beta))
    Hk, Hv = k.shape[1], v.shape[1]
    HO = max(Hq, Hk, Hv)
    nseq = cu_seqlens.shape[0] - 1
    # share_p_in_cluster: share P across the cluster only when the launch leaves SMs idle (CTAs <= half the SMs), where the
    # per-CTA chain latency dominates (H100: 4/16 at B=1 +4-5%); on a full GPU the extra handoff costs ~1%
    device = current_device()
    n_sm = multiprocessor_count(device)
    num_slots = piece_table[0].shape[0] - 1 if pieces else nseq  # slot capacity; the kernel runs main_rows[N] / HO of them
    # persistent: min(items, SMs / 2) CTA pairs walk the (slot, head) items, a launch argument like the slot count
    n_pairs = min(HO * num_slots, n_sm // 2) if persistent else 0
    cfg = GdnPrefillCfg(
        q_head_group=HO // Hq,
        k_head_group=HO // Hk,
        v_head_group=HO // Hv,
        share_p_in_cluster=(DV // VS) * HO * num_slots <= n_sm // 2,
        num_splits=int(pieces),
        no_initial_state=initial_state is None,
        num_heads_out=HO,
        persistent=bool(persistent) and n_pairs > 0,
        safe_gate=bool(safe_gate),
        log_gate=bool(log_gate),
        has_a_log=a_log is not None,
        has_dt_bias=dt_bias is not None,
        beta_mode=int(beta_mode),
        state_indices=state_indices is not None,
        ckpt_chunks=int(checkpoint_every) // BT if state_checkpoints is not None else 0,
        ckpt_tma=state_checkpoints is not None and buffers.dtype_name(state_checkpoints) == "bfloat16",
    )
    assert not (cfg.ckpt_chunks and (pieces or summary)), "state checkpoints run uncut"
    stream = cudadrv.CUstream(stream_ptr)
    order, piece_rows = cu_seqlens, cu_seqlens
    if pieces:  # context parallelism: FROST's device-built piece table (piece_chain.run_piece_table)
        assert piece_table is not None and piece_table[0].shape[0] == nseq * pieces + 1, "pieces need their piece table"
        order, piece_rows = piece_table
    if cfg.persistent and not pieces:  # sequences longest first, on the device (FROST's plan step); allocation only on the host
        assert order_buf is not None, "the persistent launch needs its [N] order buffer"
        order = order_buf
        okey = ("lpt", device)
        ofn = _CACHE.get(okey)
        if ofn is None:
            ofn = cute.compile(lpt_order_launch, fake_1d(cu_seqlens), fake_1d(order), I32(nseq), stream, options="--enable-tvm-ffi")
            _CACHE[okey] = ofn
        ofn(cu_seqlens, order, nseq, stream)
    # every operand in launch order; an absent one is stood in for by a tensor of the same rank that the kernel never reads
    tensors = (
        q,
        k,
        v,
        o,
        g,
        beta,
        cu_seqlens,
        final_state if initial_state is None else initial_state,
        final_state,
        order,
        a_log if a_log is not None else cu_seqlens,  # per-head a_log [HO] (safe gate) or unread
        dt_bias if dt_bias is not None else cu_seqlens,  # per-head dt_bias [HO] or unread
        state_indices if state_indices is not None else cu_seqlens,  # [N] pool rows or unread
        state_checkpoints if cfg.ckpt_chunks else final_state,  # checkpoint rows or unread
        piece_rows,  # [N + 1] FROST's main_rows (pieces) or unread
    )
    is_summary = bool(summary)
    # the key holds what the kernel bakes: head counts, dtypes, the configuration; never the token, sequence or slot
    # counts or a state pool's strides (launch arguments and dynamic layouts, as FROST's kernels)
    # packed q / k / v (the common case) compile with static strides; a strided view (a fused qkv slice) takes the
    # launch-value-stride variant, which costs 1-2.5% (H100, mha64 / h64)
    qkv_packed = all(is_packed(x) for x in (q, k, v))
    gb_packed = is_packed(g) and is_packed(beta)  # a padded g / beta (read one element at a time) takes launch-value strides
    # a padded initial state (an input, only read) takes launch-value strides, as a state pool's rows do
    seed_packed = is_packed(tensors[7]) and not cfg.state_indices
    key = (Hq, Hk, Hv, float(scale), tuple(buffers.dtype_name(t) for t in tensors), cfg, device, is_summary, qkv_packed, gb_packed, seed_packed)
    fn = _CACHE.get(key)
    if fn is None:
        # compile-time stand-ins (no device data): dtype, static extents and strides, and the launch-value ones
        state_fake = fake_strided if cfg.state_indices else fake_rows
        cargs = (
            *((fake_rows(x, 16) if qkv_packed else fake_strided(x)) for x in (q, k, v)),
            fake_rows(o, 16),
            *((fake_rows(x, 4) if gb_packed else fake_strided(x, align=x.element_size(), div=1)) for x in (g, beta)),
            fake_1d(cu_seqlens),
            fake_rows(tensors[7], 16) if seed_packed else fake_strided(tensors[7], 16),
            state_fake(tensors[8], 16),
            fake_1d(order),
            fake_1d(tensors[10]),
            fake_1d(tensors[11]),
            fake_1d(tensors[12]),
            fake_rows(tensors[13], 16) if cfg.ckpt_chunks else state_fake(tensors[13], 16),  # rows, or the unread final state
            fake_1d(piece_rows),
        )
        fn = cute.compile(host, *cargs, I32(num_slots), I32(max(n_pairs, 1)), float(scale), is_summary, cfg, stream, options="--enable-tvm-ffi")
        _CACHE[key] = fn
    fn(*tensors, num_slots, max(n_pairs, 1), stream)
