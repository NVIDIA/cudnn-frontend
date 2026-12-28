# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batch-invariant selected-key sparse attention forward (SM100 family), Hq in {32, 96}, D=256, one K/V head.

Inputs: Q [R,Hq,256] BF16, K/V [Tk,1,256] BF16 (token pitch a multiple of 8 elements), indices [R,TopK] int32 naming
key rows, lengths [R] int32. Slot j of row r is live when j < lengths[r]. Outputs: out [R,Hq,256] BF16 and the natural
log-sum-exp lse [R,Hq] FP32 of the scaled scores (scale 1/16).

Numerical contract (identical bits for any row count and either launch mode; the chunk size C is per Hq route:
C = 512 for Hq32, 256 for Hq96):
- Slots form absolute chunks of C from slot 0; a row folds max(ceil(len / C), 1) chunks in chunk order.
- Per chunk and head: S = K.Q (BF16 MMA, FP32 accumulate), m_c = max over live slots of S (unscaled), with
  c = scale * log2(e); p = ex2(rn(rn(S - m_c) * c)) for live slots, else 0, so the max slot gets exactly 1; l_c sums p
  per thread over the chunk's 128-slot tiles in order, then a five-step butterfly, then (w0 + w1) + (w2 + w3) over the
  lane-quarter warps; O_c = BF16(p) . V with FP32 accumulate, started fresh per chunk.
- Fold (``_fold``): top = max(M, m_c); a1 = ex2(rn(rn(M - top) * c)), a2 = ex2(rn(rn(m_c - top) * c)) (0 for an empty
  side); L = fma(l_c, a2, L * a1); O = fma(O_c, a2, O * a1); M = top. Maxes stay unscaled, so no weight carries the
  rounding of rn(max * c). Finish (``_finish``): (inv, lse) = bi_arith.finalize(rn(M * c), L); out = BF16(O * inv).
  A row with no live slot gives out 0 and lse -inf.
- WALK: a persistent grid walks contiguous row ranges and folds every chunk on chip (registers for Hq32; TMEM for the
  running O and shared memory for the running M / L at Hq96). SPLIT: one CTA per (row, chunk) stores (m_c, l_c, O_c)
  and a fixup kernel folds them with the same ``_fold`` / ``_finish``.
"""

import cuda.bindings.driver as cuda
import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import tcgen05, OperandMajorMode
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack, make_fake_stream

from cudnn.frost.tile_dsl import fp_rn
from cudnn.sdpa.fwd.kernels.sm100 import bi_arith

I32 = cutlass.Int32
F32 = cutlass.Float32

D = 256
MT = 128  # slots per tile (TMEM lanes)
NHG = 4  # 128-thread head groups
NT = 128 * NHG
REP = 8
SCALE = 0.0625
C1 = SCALE * 1.4426950408889634
NEG = float("-inf")
GD = 128  # head-dim depth of one gathered granule (128 slots x 128 d, 32 KiB)
AHEAD_WALK = 2  # granules issued ahead of the one being consumed (a pipeline knob; bits do not depend on it)
AHEAD_SPLIT = 3
AHEAD_WALK_ONE = 3  # Hq32 walk with one chunk per row: items are short, so a deeper issue keeps the ring full
WALK, SPLIT = 0, 1
FIX_NT = 256

# Per-route geometry: (heads, tiles per chunk, ring slots, TMEM columns, dynamic shared memory bytes).
# Hq32: S = CT * 32 columns, O_c = 2 * 32 after them; M / L / O live in registers.
# Hq96: S = 2 * 96 columns, O_c aliases S (softmax reads S twice, so S is dead before PV), running O at 2 * 96.
_GEOM = {
    32: (32, 4, 5, 256, (5 * MT * GD + 32 * D + 4 * 32 * MT) * 2 + 2 * 32 * 4 * 4 + 5 * 8 + 4096),
    96: (96, 2, 4, 512, 232448),
}

SUPPORTED_HQ = (32, 96)
SUPPORTED_TOPK = (512, 1024, 2048)


@cute.jit
def _merge_coeffs(M, mc):
    """``(top, a1, a2)`` with ``a1 = ex2(rn(M - top) * c)`` (0 while the row is empty) and ``a2 = ex2(rn(mc - top) * c)``
    (0 for an empty chunk). The maxes are unscaled, so a chunk's weight is not rounded through rn(max * c)."""
    top = cute.arch.fmax(M, mc)
    # branch-free: an empty side gives -inf - top (or NaN when both are empty); fmax maps NaN to -inf, so ex2 gives 0
    a1 = fp_rn.ex2(fp_rn.mul(cute.arch.fmax(fp_rn.add(M, -top), F32(NEG)), F32(C1)))
    a2 = fp_rn.ex2(fp_rn.mul(cute.arch.fmax(fp_rn.add(mc, -top), F32(NEG)), F32(C1)))
    return top, a1, a2


@cute.jit
def _fold(M, L, O, mc, lc, oc, NO: cutlass.Constexpr):
    """Merge one chunk's (mc, lc, oc[NO]) into the running (M, L, O[NO]); returns the new M, L."""
    top, a1, a2 = _merge_coeffs(M, mc)
    L = fp_rn.fma(lc, a2, fp_rn.mul(L, a1))
    for i in cutlass.range_constexpr(NO):
        O[i] = fp_rn.fma(oc[i], a2, fp_rn.mul(O[i], a1))
    return top, L


@cute.jit
def _finish(M, L):
    inv, lse = bi_arith.finalize(fp_rn.mul(M, F32(C1)), L, None, False)
    return inv, lse


@cute.jit
def _imin(a, limit: cutlass.Constexpr):
    # Caps a row length at top-k, so a longer ``lengths`` entry reads no index slot past top-k.
    r = a
    if a > limit:
        r = I32(limit)
    return r


@cute.jit
def _load_indices(mIdx, t, c, rIdx, tidx, CT: cutlass.Constexpr):
    """The key rows this thread copies in each of the chunk's tiles: rIdx[kt * 4 + i] is slot c*C + kt*MT + r_i."""
    for kt in cutlass.range_constexpr(CT):
        for i in cutlass.range_constexpr(MT * 16 // NT):
            rIdx[kt * 4 + i] = mIdx[t, c * (MT * CT) + kt * MT + ((i * NT + tidx) >> 4)]


@cute.jit
def _gather_granule(cpa, mX8, rIdx, kt: cutlass.Constexpr, hh: cutlass.Constexpr, sX8, slot, tidx, IS_V: cutlass.Constexpr):
    """128 slots x depth half ``hh`` of tile ``kt`` of K (QK operand layout) or V (transposed PV operand layout)."""
    for i in cutlass.range_constexpr(MT * 16 // NT):
        c = i * NT + tidx
        r = c >> 4
        q = (c >> 3) & 1
        ch = c & 7
        gi = rIdx[kt * 4 + i]
        if cutlass.const_expr(IS_V):
            cute.copy(cpa, mX8[gi, (hh * 2 + q) * 8 + ch, None], sX8[slot, q, ch, r, None])
        else:
            cute.copy(cpa, mX8[gi, (hh * 2 + q) * 8 + ch, None], sX8[slot, q, r, ch, None])


@cute.jit
def _issue(cpa, mK8, mV8, mQ8, rIdx, t, u: cutlass.Constexpr, sK8, sV8, sQ8, slot, tidx, WITH_Q, CT: cutlass.Constexpr, HG: cutlass.Constexpr):
    """Issue granule ``u`` of the item whose indices are ``rIdx``: u < 2*CT are K granules, the rest V granules."""
    if WITH_Q:
        _gather_q(cpa, mQ8, t, sQ8, tidx, HG)
    if cutlass.const_expr(u < 2 * CT):
        _gather_granule(cpa, mK8, rIdx, u >> 1, u & 1, sK8, slot, tidx, False)
    else:
        _gather_granule(cpa, mV8, rIdx, (u - 2 * CT) >> 1, u & 1, sV8, slot, tidx, True)


@cute.jit
def _gather_q(cpa, mQ8, t, sQ8, tidx, HG: cutlass.Constexpr):
    for i in cutlass.range_constexpr(HG * D // 8 // NT):
        c = i * NT + tidx
        dc = c % 32
        cute.copy(cpa, mQ8[t, c, None], sQ8[dc // 8, c // 32, dc % 8, None])


@cute.jit
def _warp_sum_scatter(x, lane, N: cutlass.Constexpr):
    """Warp sums of x[0 .. N) with the xor tree 16, 8, 4, 2, 1 (each add is own + partner, as in a full butterfly, so
    the bits match it). Offsets 16 / 8 / 4 halve the values a lane keeps: lane L ends with the sums of entries
    _scatter_base(L, N) + k, k < N // 8, valid in every lane."""
    n = N
    for off in cutlass.range_constexpr(5):
        o = 16 >> off
        if cutlass.const_expr(off < 3):
            half = n // 2
            up = (lane & o) != 0
            for k in cutlass.range_constexpr(half):
                keep = cutlass.select_(up, x[half + k], x[k])
                send = cutlass.select_(up, x[k], x[half + k])
                x[k] = fp_rn.add(keep, cute.arch.shuffle_sync_bfly(send, offset=o, mask=-1, mask_and_clamp=31))
            n = half
        else:
            for k in cutlass.range_constexpr(n):
                x[k] = fp_rn.add(x[k], cute.arch.shuffle_sync_bfly(x[k], offset=o, mask=-1, mask_and_clamp=31))


@cute.jit
def _scatter_base(lane, N: cutlass.Constexpr):
    return ((lane >> 4) & 1) * (N // 2) + ((lane >> 3) & 1) * (N // 4) + ((lane >> 2) & 1) * (N // 8)


@cute.jit
def _pidx(kt, h, row, HG: cutlass.Constexpr):
    """Flat REP-vector index of P^T[kt][row, h .. h + REP) in the MN-major operand layout (32-head swizzle atoms)."""
    return (kt * (HG * MT) + (h // 32) * (32 * MT) + row * 32 + h % 32) // REP


@cute.kernel
def _bi_kernel(mQ8, mK8, mV8, mIdx, mVlen, mO, mLse, mPm, mPl, mPO, tmma_qk, tmma_pv, TQ: I32, NBLK: I32, MODE: cutlass.Constexpr, HQ: cutlass.Constexpr):
    HG, CT, NS, TCOLS, _ = _GEOM[HQ]
    CHUNK = MT * CT
    HPG = HG // NHG  # heads per thread
    NSUB = HPG // REP  # REP-head subgroups per thread
    NGI = 4 * CT  # granules per item: K tiles x 2 depth halves, then V tiles x 2 depth halves
    P_STAGE = HG * MT
    BIG = HG != 32  # Hq96 layout: O_c aliases S, running O in TMEM, running M / L in shared memory
    O_COL = 0 if BIG else CT * HG
    OR_COL = 2 * HG  # running O (BIG only)
    NCH = mIdx.shape[1] // CHUNK
    AHEAD = AHEAD_WALK if MODE == WALK else AHEAD_SPLIT
    if cutlass.const_expr(MODE == WALK and NCH == 1 and not BIG):
        AHEAD = AHEAD_WALK_ONE

    tidx, _, _ = cute.arch.thread_idx()
    blk, _, _ = cute.arch.block_idx()
    warp_id = tidx // 32
    lane = tidx % 32
    sub = tidx % MT
    hgi = tidx // MT
    lg = sub // 32
    h0g = hgi * HPG

    # ---------------- work assignment ----------------
    t = I32(0)
    c = I32(0)
    n_items = I32(0)
    q_end = I32(0)
    if cutlass.const_expr(MODE == SPLIT):
        t = blk // NCH
        c = blk % NCH
        vl = _imin(mVlen[t], NCH * CHUNK)
        nch_t = (vl + (CHUNK - 1)) // CHUNK
        if nch_t < 1:
            nch_t = 1
        if c < nch_t:
            n_items = I32(1)
        q_end = t + 1
    else:
        t = (blk * TQ) // NBLK
        q_end = ((blk + 1) * TQ) // NBLK
        for r in cutlass.range(t, q_end):
            vl = _imin(mVlen[r], NCH * CHUNK)
            nr = (vl + (CHUNK - 1)) // CHUNK
            if nr < 1:
                nr = 1
            n_items = n_items + nr

    # ---------------- shared memory ----------------
    # One ring of NS granules (128 slots x 128 d each) holds K granules in the QK operand layout and V granules in
    # the transposed PV operand layout; both are 32 KiB with the same 128B swizzle.
    a_l = sm100_utils.make_smem_layout_a(tmma_qk, (MT, HG, GD), cutlass.BFloat16, NS)
    b_l = sm100_utils.make_smem_layout_b(tmma_qk, (MT, HG, D), cutlass.BFloat16, 1)
    va_l = sm100_utils.make_smem_layout_a(tmma_pv, (MT, HG, MT), cutlass.BFloat16, NS)
    pb_l = sm100_utils.make_smem_layout_b(tmma_pv, (MT, HG, MT), cutlass.BFloat16, CT)

    smem = utils.SmemAllocator()
    sK = smem.allocate_tensor(cutlass.BFloat16, a_l.outer, byte_alignment=1024, swizzle=a_l.inner)
    sQ = smem.allocate_tensor(cutlass.BFloat16, b_l.outer, byte_alignment=1024, swizzle=b_l.inner)
    sP = smem.allocate_tensor(cutlass.BFloat16, pb_l.outer, byte_alignment=1024, swizzle=pb_l.inner)
    sRedM = smem.allocate_tensor(F32, cute.make_layout((HG, 4), stride=(4, 1)), byte_alignment=16)
    sRedS = sRedM
    if cutlass.const_expr(not BIG):
        sRedS = smem.allocate_tensor(F32, cute.make_layout((HG, 4), stride=(4, 1)), byte_alignment=16)
    mbart = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NS), byte_alignment=16)
    mbar = mbart.iterator

    kp = sK.iterator
    sK8 = cute.make_tensor(kp, cute.make_layout((NS, 2, MT, 8, 8), stride=(MT * GD, MT * 64, 64, 8, 1)))
    sQ8 = cute.make_tensor(sQ.iterator, cute.make_layout((4, HG, 8, 8), stride=(HG * 64, 64, 8, 1)))
    sV = cute.make_tensor(kp, va_l.outer)
    sV8 = cute.make_tensor(kp, cute.make_layout((NS, 2, 8, MT, 8), stride=(MT * MT, MT * 64, 8, 64, 1)))
    sPv = cute.make_tensor(sP.iterator, cute.make_layout((CT * P_STAGE // REP, REP), stride=(REP, 1)))

    cpa = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), cutlass.BFloat16, num_bits_per_copy=128)

    if tidx == 0:
        for i in cutlass.range_constexpr(NS):
            cute.arch.mbarrier_init(mbar + i, 1)
    cute.arch.mbarrier_init_fence()

    tbar = pipeline.NamedBarrier(barrier_id=1, num_threads=NT)
    tmem = utils.TmemAllocator(barrier_for_retrieve=tbar)
    tmem.allocate(TCOLS)
    tmem.wait_for_alloc()
    tptr = tmem.retrieve_ptr(F32)

    accS_shape = tmma_qk.partition_shape_C((MT, HG))
    fakeS = tmma_qk.make_fragment_C(cute.append(accS_shape, CT))
    tS = cute.make_tensor(tptr, fakeS.layout)
    fakeO = tmma_pv.make_fragment_C(accS_shape)
    tO0 = cute.make_tensor(tptr + O_COL, fakeO.layout)
    tO1 = cute.make_tensor(tptr + (O_COL + HG), fakeO.layout)

    tCrK = tmma_qk.make_fragment_A(sK)
    tCrQ = tmma_qk.make_fragment_B(sQ)
    tCrV = tmma_pv.make_fragment_A(sV)
    tCrP = tmma_pv.make_fragment_B(sP)

    ldop = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(REP)), F32)
    tprobe = cute.make_tensor(tptr, cute.make_layout((MT, REP), stride=(65536, 1)))
    tld = tcgen05.make_tmem_copy(ldop, tprobe)
    thr_ld = tld.get_slice(sub)
    cId = cute.make_identity_tensor((MT, REP))
    tCrd = thr_ld.partition_D(cId)
    frg = cute.make_fragment_like(tCrd, F32)
    row = tCrd[0][0]
    stop = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(REP)), F32)
    tst = tcgen05.make_tmem_copy(stop, tprobe)
    thr_st = tst.get_slice(sub)
    sfrg = cute.make_rmem_tensor(thr_st.partition_S(cId).shape, F32)

    pv4 = cute.make_rmem_tensor((4,), F32)
    ob = cute.make_rmem_tensor((REP,), cutlass.BFloat16)
    rCur = cute.make_rmem_tensor((CT * 4,), I32)
    rNxt = cute.make_rmem_tensor((CT * 4,), I32)
    if cutlass.const_expr(BIG):
        mc = cute.make_rmem_tensor((REP,), F32)
        mr = cute.make_rmem_tensor((REP,), F32)  # negated unscaled chunk max
        lc = cute.make_rmem_tensor((HPG,), F32)  # per-thread sums, live until published after the exp pass
        oc = cute.make_rmem_tensor((2 * REP,), F32)
        Ow = cute.make_rmem_tensor((2 * REP,), F32)
        sv = mc
        Mr = mc
        Lr = mc
        Or = mc
    else:
        sv = cute.make_rmem_tensor((CT * HPG,), F32)
        mc = cute.make_rmem_tensor((HPG,), F32)
        mr = cute.make_rmem_tensor((HPG,), F32)  # negated unscaled chunk max
        lc = cute.make_rmem_tensor((HPG,), F32)
        oc = cute.make_rmem_tensor((2 * HPG,), F32)
        Mr = cute.make_rmem_tensor((HPG,), F32)
        Lr = cute.make_rmem_tensor((HPG,), F32)
        Or = cute.make_rmem_tensor((2 * HPG,), F32)
        Ow = oc

    # ---------------- prologue: Q and the first AHEAD granules of the first item ----------------
    if n_items > 0:
        _load_indices(mIdx, t, c, rCur, tidx, CT)
    for u in cutlass.range_constexpr(AHEAD):
        if n_items > 0:
            _issue(cpa, mK8, mV8, mQ8, rCur, t, u, sK8, sV8, sQ8, u, tidx, u == 0, CT, HG)
        cute.arch.cp_async_commit_group()

    vlen = _imin(mVlen[t], NCH * CHUNK)
    nch = (vlen + (CHUNK - 1)) // CHUNK
    if nch < 1:
        nch = 1
    G = I32(0)  # granules consumed so far; granule G lives in ring slot G % NS
    # Hq96: thread h < HG owns head h's chunk max, running M and running L (one scalar fold per head)
    mch_h = F32(NEG)
    Mh = F32(NEG)
    Lh = F32(0.0)

    for it in cutlass.range(n_items):
        if cutlass.const_expr(not BIG):
            if c == 0:
                for j in cutlass.range_constexpr(HPG):
                    Mr[j] = F32(NEG)
                    Lr[j] = F32(0.0)
                    Or[j] = F32(0.0)
                    Or[HPG + j] = F32(0.0)
        # next item (walk only)
        tn = t
        cn = c + 1
        has_next = it + 1 < n_items
        if cn >= nch:
            tn = t + 1
            cn = 0
        cbase = c * CHUNK
        if cutlass.const_expr(MODE == WALK):
            if has_next:
                _load_indices(mIdx, tn, cn, rNxt, tidx, CT)

        for g in cutlass.range_constexpr(NGI):
            # ---- issue granule g + AHEAD once the MMA that last read its slot has completed ----
            gi = G + AHEAD
            if gi >= NS:
                cute.arch.mbarrier_wait(mbar + (gi - NS) % NS, ((gi - NS) // NS) % 2)
            if cutlass.const_expr(g + AHEAD < NGI):
                _issue(cpa, mK8, mV8, mQ8, rCur, t, g + AHEAD, sK8, sV8, sQ8, gi % NS, tidx, False, CT, HG)
            else:
                if cutlass.const_expr(MODE == WALK):
                    if has_next:
                        _issue(cpa, mK8, mV8, mQ8, rNxt, tn, g + AHEAD - NGI, sK8, sV8, sQ8, gi % NS, tidx, g + AHEAD == NGI and tn != t, CT, HG)
            cute.arch.cp_async_commit_group()

            if cutlass.const_expr(g == 2 * CT):
                # ---------------- softmax of the chunk (S complete once the last QK granule's MMA is) ----------------
                cute.arch.mbarrier_wait(mbar + (G - 1) % NS, ((G - 1) // NS) % 2)
                if cutlass.const_expr(BIG):
                    # max pass: S read straight from TMEM, REP heads at a time
                    for sg in cutlass.range_constexpr(NSUB):
                        for j in cutlass.range_constexpr(REP):
                            mc[j] = F32(NEG)
                        for kt in cutlass.range_constexpr(CT):
                            live = cbase + kt * MT + row < vlen
                            tv = cute.make_tensor(tptr + (kt * HG + h0g + sg * REP), cute.make_layout((MT, REP), stride=(65536, 1)))
                            cute.copy(tld, thr_ld.partition_S(tv), frg)
                            for j in cutlass.range_constexpr(REP):
                                if live:
                                    mc[j] = cute.arch.fmax(mc[j], frg[j])
                        for j in cutlass.range_constexpr(REP):
                            mc[j] = cute.arch.warp_redux_sync(mc[j], "fmax", nan=True)
                        if lane == 0:
                            for j in cutlass.range_constexpr(REP):
                                sRedM[h0g + sg * REP + j, lg] = mc[j]
                    cute.arch.barrier()
                    # exp pass: S read again, P to shared memory, per-thread sums kept until published
                    for sg in cutlass.range_constexpr(NSUB):
                        for j in cutlass.range_constexpr(REP):
                            h = h0g + sg * REP + j
                            cute.autovec_copy(sRedM[h, None], pv4)
                            mr[j] = F32(0.0) - cute.arch.fmax(cute.arch.fmax(pv4[0], pv4[1]), cute.arch.fmax(pv4[2], pv4[3]))
                            lc[sg * REP + j] = F32(0.0)
                        for kt in cutlass.range_constexpr(CT):
                            live = cbase + kt * MT + row < vlen
                            tv = cute.make_tensor(tptr + (kt * HG + h0g + sg * REP), cute.make_layout((MT, REP), stride=(65536, 1)))
                            cute.copy(tld, thr_ld.partition_S(tv), frg)
                            for j in cutlass.range_constexpr(0, REP, 2):
                                p0 = F32(0.0)
                                p1 = F32(0.0)
                                if live:
                                    x0, x1 = cute.arch.add_packed_f32x2((frg[j], frg[j + 1]), (mr[j], mr[j + 1]))
                                    x0, x1 = cute.arch.mul_packed_f32x2((x0, x1), (F32(C1), F32(C1)))
                                    p0 = fp_rn.ex2(x0)
                                    p1 = fp_rn.ex2(x1)
                                lc[sg * REP + j] = fp_rn.add(lc[sg * REP + j], p0)
                                lc[sg * REP + j + 1] = fp_rn.add(lc[sg * REP + j + 1], p1)
                                ob[j] = p0.to(cutlass.BFloat16)
                                ob[j + 1] = p1.to(cutlass.BFloat16)
                            cute.autovec_copy(ob, sPv[_pidx(kt, h0g + sg * REP, row, HG), None])
                    _warp_sum_scatter(lc, lane, HPG)
                    # every thread has read the max partials: head h's owner keeps its chunk max, then the sum
                    # partials replace the max partials in the same scratch
                    cute.arch.barrier()
                    if tidx < HG:
                        cute.autovec_copy(sRedM[tidx, None], pv4)
                        mch_h = cute.arch.fmax(cute.arch.fmax(pv4[0], pv4[1]), cute.arch.fmax(pv4[2], pv4[3]))
                    cute.arch.barrier()
                    if lane & 3 == 0:
                        for j in cutlass.range_constexpr(HPG // 8):
                            sRedM[h0g + _scatter_base(lane, HPG) + j, lg] = lc[j]
                else:
                    for j in cutlass.range_constexpr(HPG):
                        mc[j] = F32(NEG)
                    for kt in cutlass.range_constexpr(CT):
                        live = cbase + kt * MT + row < vlen
                        tv = cute.make_tensor(tptr + (kt * HG + h0g), cute.make_layout((MT, REP), stride=(65536, 1)))
                        cute.copy(tld, thr_ld.partition_S(tv), frg)
                        for j in cutlass.range_constexpr(HPG):
                            sv[kt * HPG + j] = frg[j]
                            if live:
                                mc[j] = cute.arch.fmax(mc[j], frg[j])
                    for j in cutlass.range_constexpr(HPG):
                        mc[j] = cute.arch.warp_redux_sync(mc[j], "fmax", nan=True)
                    if lane == 0:
                        for j in cutlass.range_constexpr(HPG):
                            sRedM[h0g + j, lg] = mc[j]
                    cute.arch.barrier()
                    for j in cutlass.range_constexpr(HPG):
                        cute.autovec_copy(sRedM[h0g + j, None], pv4)
                        mx = cute.arch.fmax(cute.arch.fmax(pv4[0], pv4[1]), cute.arch.fmax(pv4[2], pv4[3]))
                        mc[j] = mx
                        mr[j] = F32(0.0) - mx
                    for j in cutlass.range_constexpr(HPG):
                        lc[j] = F32(0.0)
                    for kt in cutlass.range_constexpr(CT):
                        live = cbase + kt * MT + row < vlen
                        for j in cutlass.range_constexpr(0, HPG, 2):
                            p0 = F32(0.0)
                            p1 = F32(0.0)
                            if live:
                                x0, x1 = cute.arch.add_packed_f32x2((sv[kt * HPG + j], sv[kt * HPG + j + 1]), (mr[j], mr[j + 1]))
                                x0, x1 = cute.arch.mul_packed_f32x2((x0, x1), (F32(C1), F32(C1)))
                                p0 = fp_rn.ex2(x0)
                                p1 = fp_rn.ex2(x1)
                            lc[j] = fp_rn.add(lc[j], p0)
                            lc[j + 1] = fp_rn.add(lc[j + 1], p1)
                            ob[j] = p0.to(cutlass.BFloat16)
                            ob[j + 1] = p1.to(cutlass.BFloat16)
                        pidx = (kt * P_STAGE + row * 32 + h0g) // REP
                        cute.autovec_copy(ob, sPv[pidx, None])
                    _warp_sum_scatter(lc, lane, HPG)
                    if lane & 3 == 0:
                        for j in cutlass.range_constexpr(HPG // 8):
                            sRedS[h0g + _scatter_base(lane, HPG) + j, lg] = lc[j]
                cute.arch.fence_view_async_tmem_load()

            # ---- consume granule g ----
            cute.arch.cp_async_wait_group(AHEAD)
            cute.arch.fence_view_async_shared()
            cute.arch.barrier()
            slot = G % NS
            if warp_id == 0:
                if cutlass.const_expr(g < 2 * CT):
                    for kb in cutlass.range_constexpr(GD // 16):
                        tmma_qk.set(tcgen05.Field.ACCUMULATE, not (g % 2 == 0 and kb == 0))
                        cute.gemm(
                            tmma_qk,
                            tS[None, None, None, g // 2],
                            tCrK[None, None, kb, slot],
                            tCrQ[None, None, (g % 2) * (GD // 16) + kb, 0],
                            tS[None, None, None, g // 2],
                        )
                else:
                    v = g - 2 * CT
                    for kb in cutlass.range_constexpr(MT // 16):
                        tmma_pv.set(tcgen05.Field.ACCUMULATE, not (v // 2 == 0 and kb == 0))
                        if cutlass.const_expr(v % 2 == 0):
                            cute.gemm(tmma_pv, tO0, tCrV[None, None, kb, slot], tCrP[None, None, kb, v // 2], tO0)
                        else:
                            cute.gemm(tmma_pv, tO1, tCrV[None, None, kb, slot], tCrP[None, None, kb, v // 2], tO1)
                with cute.arch.elect_one():
                    tcgen05.commit(mbar + slot)
            G = G + 1

        # ---------------- O_c complete: fold or store ----------------
        cute.arch.mbarrier_wait(mbar + (G - 1) % NS, ((G - 1) // NS) % 2)
        if cutlass.const_expr(BIG):
            # head owners fold the scalars and publish (a1, a2, inv) in the scratch row of their head
            if tidx < HG:
                cute.autovec_copy(sRedM[tidx, None], pv4)
                lch = fp_rn.add(fp_rn.add(pv4[0], pv4[1]), fp_rn.add(pv4[2], pv4[3]))
                if cutlass.const_expr(MODE == SPLIT):
                    mPm[t, c, tidx] = mch_h
                    mPl[t, c, tidx] = lch
                else:
                    if c == 0:
                        Mh = F32(NEG)
                        Lh = F32(0.0)
                    top, a1, a2 = _merge_coeffs(Mh, mch_h)
                    Mh, Lh = _fold(Mh, Lh, pv4, mch_h, lch, pv4, 0)
                    sRedM[tidx, 0] = a1
                    sRedM[tidx, 1] = a2
                    if c == nch - 1:
                        inv, lse = _finish(Mh, Lh)
                        sRedM[tidx, 2] = inv
                        mLse[t, tidx] = lse
            cute.arch.barrier()
            for sg in cutlass.range_constexpr(NSUB):
                for ai in cutlass.range_constexpr(2):
                    tv = cute.make_tensor(tptr + (O_COL + ai * HG + h0g + sg * REP), cute.make_layout((MT, REP), stride=(65536, 1)))
                    cute.copy(tld, thr_ld.partition_S(tv), frg)
                    for j in cutlass.range_constexpr(REP):
                        oc[ai * REP + j] = frg[j]
                if cutlass.const_expr(MODE == WALK):
                    if c != 0:
                        for ai in cutlass.range_constexpr(2):
                            tv = cute.make_tensor(tptr + (OR_COL + ai * HG + h0g + sg * REP), cute.make_layout((MT, REP), stride=(65536, 1)))
                            cute.copy(tld, thr_ld.partition_S(tv), frg)
                            for j in cutlass.range_constexpr(REP):
                                Ow[ai * REP + j] = frg[j]
                cute.arch.fence_view_async_tmem_load()
                for j in cutlass.range_constexpr(REP):
                    h = h0g + sg * REP + j
                    if cutlass.const_expr(MODE == SPLIT):
                        mPO[t, c, h, row] = oc[j]
                        mPO[t, c, h, MT + row] = oc[REP + j]
                    else:
                        cute.autovec_copy(sRedM[h, None], pv4)
                        o0 = F32(0.0)
                        o1 = F32(0.0)
                        if c != 0:
                            o0 = Ow[j]
                            o1 = Ow[REP + j]
                        # the O half of _fold, element for element
                        o0 = fp_rn.fma(oc[j], pv4[1], fp_rn.mul(o0, pv4[0]))
                        o1 = fp_rn.fma(oc[REP + j], pv4[1], fp_rn.mul(o1, pv4[0]))
                        if c == nch - 1:
                            mO[t, h, row] = fp_rn.mul(o0, pv4[2]).to(cutlass.BFloat16)
                            mO[t, h, MT + row] = fp_rn.mul(o1, pv4[2]).to(cutlass.BFloat16)
                        Ow[j] = o0
                        Ow[REP + j] = o1
                if cutlass.const_expr(MODE == WALK):
                    if c != nch - 1:
                        for ai in cutlass.range_constexpr(2):
                            for j in cutlass.range_constexpr(REP):
                                sfrg[j] = Ow[ai * REP + j]
                            tv = cute.make_tensor(tptr + (OR_COL + ai * HG + h0g + sg * REP), cute.make_layout((MT, REP), stride=(65536, 1)))
                            cute.copy(tst, sfrg, thr_st.partition_D(tv))
            cute.arch.fence_view_async_tmem_store()
            cute.arch.fence_view_async_tmem_load()
        else:
            for j in cutlass.range_constexpr(HPG):
                cute.autovec_copy(sRedS[h0g + j, None], pv4)
                lc[j] = fp_rn.add(fp_rn.add(pv4[0], pv4[1]), fp_rn.add(pv4[2], pv4[3]))

            for ai in cutlass.range_constexpr(2):
                tv = cute.make_tensor(tptr + (O_COL + ai * HG + h0g), cute.make_layout((MT, REP), stride=(65536, 1)))
                cute.copy(tld, thr_ld.partition_S(tv), frg)
                for j in cutlass.range_constexpr(HPG):
                    oc[ai * HPG + j] = frg[j]
            cute.arch.fence_view_async_tmem_load()

            if cutlass.const_expr(MODE == SPLIT):
                for j in cutlass.range_constexpr(HPG):
                    mPO[t, c, h0g + j, row] = oc[j]
                    mPO[t, c, h0g + j, MT + row] = oc[HPG + j]
                if sub == 0:
                    for j in cutlass.range_constexpr(HPG):
                        mPm[t, c, h0g + j] = mc[j]
                        mPl[t, c, h0g + j] = lc[j]
            else:
                for j in cutlass.range_constexpr(HPG):
                    pair = cute.make_rmem_tensor((2,), F32)
                    po = cute.make_rmem_tensor((2,), F32)
                    pair[0] = Or[j]
                    pair[1] = Or[HPG + j]
                    po[0] = oc[j]
                    po[1] = oc[HPG + j]
                    Mr[j], Lr[j] = _fold(Mr[j], Lr[j], pair, mc[j], lc[j], po, 2)
                    Or[j] = pair[0]
                    Or[HPG + j] = pair[1]
                if c == nch - 1:
                    for j in cutlass.range_constexpr(HPG):
                        inv, lse = _finish(Mr[j], Lr[j])
                        mO[t, h0g + j, row] = fp_rn.mul(Or[j], inv).to(cutlass.BFloat16)
                        mO[t, h0g + j, MT + row] = fp_rn.mul(Or[HPG + j], inv).to(cutlass.BFloat16)
                        if sub == 0:
                            mLse[t, h0g + j] = lse
        # sRedM / sRedS, S and O_c TMEM are reused by the next item
        cute.arch.barrier()

        # after the last item tn may be TQ: read no length past the CTA's rows
        if has_next and tn != t:
            t = tn
            vlen = _imin(mVlen[t], NCH * CHUNK)
            nch = (vlen + (CHUNK - 1)) // CHUNK
            if nch < 1:
                nch = 1
        c = cn
        for k in cutlass.range_constexpr(CT * 4):
            rCur[k] = rNxt[k]

    cute.arch.cp_async_wait_group(0)
    tmem.relinquish_alloc_permit()
    cute.arch.barrier()
    tmem.free(tptr)


@cute.kernel
def _fixup_kernel(mVlen, mO, mLse, mPm, mPl, mPO, NCH: cutlass.Constexpr, HQ: cutlass.Constexpr):
    """One CTA per (row, head), one thread per d; the chunk partials are loaded together, then folded in order."""
    HG, CT, _, _, _ = _GEOM[HQ]
    CHUNK = MT * CT
    tidx, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    t = bid // HG
    h = bid % HG
    vlen = _imin(mVlen[t], NCH * CHUNK)
    nch = (vlen + (CHUNK - 1)) // CHUNK
    if nch < 1:
        nch = 1
    pm = cute.make_rmem_tensor((NCH,), F32)
    pl = cute.make_rmem_tensor((NCH,), F32)
    po = cute.make_rmem_tensor((NCH,), F32)
    for c in cutlass.range_constexpr(NCH):
        if c < nch:
            pm[c] = mPm[t, c, h]
            pl[c] = mPl[t, c, h]
            po[c] = mPO[t, c, h, tidx]
    O = cute.make_rmem_tensor((1,), F32)
    oc = cute.make_rmem_tensor((1,), F32)
    M = F32(NEG)
    L = F32(0.0)
    O[0] = F32(0.0)
    for c in cutlass.range_constexpr(NCH):
        if c < nch:
            oc[0] = po[c]
            M, L = _fold(M, L, O, pm[c], pl[c], oc, 1)
    inv, lse = _finish(M, L)
    mO[t, h, tidx] = fp_rn.mul(O[0], inv).to(cutlass.BFloat16)
    if tidx == 0:
        mLse[t, h] = lse


@cute.jit
def _launch(
    rawQ8,
    rawK8,
    rawV8,
    rawIdx,
    rawVlen,
    rawO,
    rawLse,
    rawPm,
    rawPl,
    rawPO,
    q_token_stride: I32,
    k_token_stride: I32,
    v_token_stride: I32,
    TQ: I32,
    TK: I32,
    NBLK: I32,
    stream: cuda.CUstream,
    TOPK: cutlass.Constexpr,
    MODE: cutlass.Constexpr,
    HQ: cutlass.Constexpr,
):
    HG, CT, _, _, SMEM = _GEOM[HQ]
    CHUNK = MT * CT
    q_token_stride = cute.assume(q_token_stride, 8)
    k_token_stride = cute.assume(k_token_stride, 8)
    v_token_stride = cute.assume(v_token_stride, 8)
    NCH = TOPK // CHUNK
    mQ8 = cute.make_tensor(rawQ8.iterator, cute.make_layout((TQ, HG * D // 8, 8), stride=(q_token_stride, 8, 1)))
    mK8 = cute.make_tensor(rawK8.iterator, cute.make_layout((TK, D // 8, 8), stride=(k_token_stride, 8, 1)))
    mV8 = cute.make_tensor(rawV8.iterator, cute.make_layout((TK, D // 8, 8), stride=(v_token_stride, 8, 1)))
    mIdx = cute.make_tensor(rawIdx.iterator, cute.make_layout((TQ, TOPK), stride=(TOPK, 1)))
    mVlen = cute.make_tensor(rawVlen.iterator, cute.make_layout((TQ,), stride=(1,)))
    mO = cute.make_tensor(rawO.iterator, cute.make_layout((TQ, HG, D), stride=(HG * D, D, 1)))
    mLse = cute.make_tensor(rawLse.iterator, cute.make_layout((TQ, HG), stride=(HG, 1)))
    mPm = cute.make_tensor(rawPm.iterator, cute.make_layout((TQ, NCH, HG), stride=(NCH * HG, HG, 1)))
    mPl = cute.make_tensor(rawPl.iterator, cute.make_layout((TQ, NCH, HG), stride=(NCH * HG, HG, 1)))
    mPO = cute.make_tensor(rawPO.iterator, cute.make_layout((TQ, NCH, HG, D), stride=(NCH * HG * D, HG * D, D, 1)))
    tmma_qk = sm100_utils.make_trivial_tiled_mma(
        cutlass.BFloat16, cutlass.BFloat16, OperandMajorMode.K, OperandMajorMode.K, F32, tcgen05.CtaGroup.ONE, (MT, HG)
    )
    tmma_pv = sm100_utils.make_trivial_tiled_mma(
        cutlass.BFloat16, cutlass.BFloat16, OperandMajorMode.MN, OperandMajorMode.MN, F32, tcgen05.CtaGroup.ONE, (MT, HG)
    )
    grid = NBLK if cutlass.const_expr(MODE == WALK) else TQ * NCH
    _bi_kernel(mQ8, mK8, mV8, mIdx, mVlen, mO, mLse, mPm, mPl, mPO, tmma_qk, tmma_pv, TQ, NBLK, MODE, HQ).launch(
        grid=[grid, 1, 1], block=[NT, 1, 1], smem=SMEM, stream=stream
    )
    if cutlass.const_expr(MODE == SPLIT):
        _fixup_kernel(mVlen, mO, mLse, mPm, mPl, mPO, NCH, HQ).launch(grid=[TQ * HG, 1, 1], block=[FIX_NT, 1, 1], stream=stream)


_cache = {}


def _dynamic_tensor(tensor, alignment):
    return from_dlpack(tensor.detach(), assumed_align=alignment, enable_tvm_ffi=True).mark_layout_dynamic()


@torch.no_grad()
def run(q, k, v, selected_indices, valid_lengths, out, lse, teacher=None, softmax_max=None, softmax_inv_sum=None, *, mode="walk"):
    """Writes ``out`` and ``lse`` only; the training teacher / softmax statistics are not produced."""
    tq, hq, _ = q.shape
    topk = selected_indices.shape[-1]
    if hq not in SUPPORTED_HQ or topk not in SUPPORTED_TOPK or q.shape[2] != D:
        raise ValueError(f"BI selected forward supports Hq in {SUPPORTED_HQ}, TopK in {SUPPORTED_TOPK}, D={D}")
    if mode not in ("walk", "split"):
        raise ValueError(f"mode must be 'walk' or 'split', got {mode!r}")
    if q.stride(1) != D or q.stride(2) != 1 or k.stride(2) != 1 or v.stride(2) != 1:
        raise ValueError("Q/K/V head and dimension storage must be contiguous")
    if not out.is_contiguous() or not lse.is_contiguous():
        raise ValueError("out and lse must be contiguous")
    MODE = WALK if mode == "walk" else SPLIT
    nch = topk // (MT * _GEOM[hq][1])
    tk = k.shape[0]
    nsm = torch.cuda.get_device_properties(q.device).multi_processor_count
    nblk = min(nsm, tq)
    if MODE == SPLIT:
        pm = torch.empty((tq, nch, hq), device=q.device, dtype=torch.float32)
        pl = torch.empty_like(pm)
        po = torch.empty((tq, nch, hq, D), device=q.device, dtype=torch.float32)
    else:
        pm = pl = po = lse
    q8 = q.as_strided((tq, hq * D // 8, 8), (q.stride(0), 8, 1))
    k8 = k.as_strided((tk, D // 8, 8), (k.stride(0), 8, 1))
    v8 = v.as_strided((tk, D // 8, 8), (v.stride(0), 8, 1))
    args = tuple(t.detach() for t in (q8, k8, v8, selected_indices, valid_lengths, out, lse, pm, pl, po))
    scalars = (I32(q.stride(0)), I32(k.stride(0)), I32(v.stride(0)), I32(tq), I32(tk), I32(nblk))
    key = (q.device.index, MODE, hq, topk)
    fn = _cache.get(key)
    if fn is None:
        dl = [_dynamic_tensor(t, a) for t, a in zip(args, (16, 16, 16, 16, 4, 16, 16, 16, 16, 16))]
        fn = cute.compile(
            _launch,
            *dl,
            *scalars,
            stream=make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
            TOPK=topk,
            MODE=MODE,
            HQ=hq,
        )
        _cache[key] = fn
    fn(*args, *scalars)
    return out, lse
