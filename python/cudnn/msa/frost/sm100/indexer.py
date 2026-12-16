# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MSA indexer forward for SM100/SM103: block-max scoring, top-16 selection and the selected-set LSE.

Contract (``cudnn.msa.ops``): ``qi [Tq, H, 128]`` and ``ki [Tk, 1, 128]`` bf16, dense; ``H`` in 1, 2, 4, 8, 16. For query
token ``i`` at position ``pos`` and index head ``r``, key ``j <= pos`` scores ``qi[i, r] . ki[j] * scale``; a block scores
the max over its visible keys. Output ``block_ids [H, Tq, 16]`` int32: the own block ``pos // 128`` plus the 15
highest-scoring earlier blocks (lower id first among equal scores), ascending, then ``-1``; ``lse [Tq, H]`` fp32: the
natural log of the summed ``exp(score)`` over the visible keys of the selected blocks, ``-inf`` for ``pos < 0``.

Pipeline (one stream, programmatic dependent launch between kernels):

1. ``_prep_kernel``: zero the bucket counters; order the (segment, 128-row tile) work items heaviest first.
2. ``_main_kernel``: per work item, Q rows ``(token, head)`` as ``[Tq * H, 128]`` against 256-key stages (TMA ring,
   tcgen05 MMA into a TMEM ring); one row per epilogue thread keeps the block max of every earlier block and a running
   top-15 in registers, then reserves each selected (row, block) pair a position in its (document, block) bucket.
3. ``_scan_kernel``: exclusive prefix sums of the bucket counts and of their 128-pair tiles.
4. ``_scatter_kernel``: write every pair into its bucket and one record per 128-pair tile.
5. ``_rescore_kernel`` (persistent): per tile, gather the 128 pairs' Q rows and the shared key block, re-score with one
   MMA and store each pair's (block max, sum of exp(score - max)) over its visible keys.
6. ``_combine_kernel``: per row, the LSE from its 16 slot statistics in slot order.

Constraints: ``softmax_scale > 0`` (block maxima are taken before scaling); finite inputs; ``Tq * H * 32 < 2**31``
(Int32 pair and statistic indices). Bucket positions come from atomics, but every pair's statistics are computed alone
and combined in slot order, so the outputs are deterministic and independent of the other documents in the pack.
"""

import hashlib
from functools import lru_cache
from pathlib import Path

import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
from cutlass.experimental import primitives as prims
from cutlass.cute.runtime import make_fake_compact_tensor
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda_driver

from cudnn.frost.compiled_cache import compile_cached, template_key
from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero
from cudnn.frost.tile_dsl.pointwise import fmax_f32

FROST_SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]

Float32 = cutlass.Float32
Int32 = cutlass.Int32
Int64 = cutlass.Int64

BLK = 128  # keys per block
DIM = 128  # index head dim
NSLOT = 16  # selected blocks per row (own block + 15)
NPICK = NSLOT - 1
TILE_M = 128  # rows per CTA tile
KSTAGES = 3  # SMEM ring depth (stages of two key blocks)
ASTAGES = 2  # TMEM accumulator ring depth (256 columns each)
TMEM_COLS = 512
BOX_ELEMS = 128 * 64  # one TMA box: 128 rows x 64 bf16 (128 B swizzle period)
TILE_ELEMS = 2 * BOX_ELEMS
TILE_BYTES = TILE_ELEMS * 2
NTHREADS = 256
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
NEG_INF = float("-inf")

_IDESC = prims.Tcgen05InstrDesc.build(c_dtype=Float32, a_dtype=cutlass.BFloat16, b_dtype=cutlass.BFloat16, m_dim=TILE_M, n_dim=BLK)
# ranking pass: one MMA covers two consecutive key blocks (N = 256)
_IDESC2 = prims.Tcgen05InstrDesc.build(c_dtype=Float32, a_dtype=cutlass.BFloat16, b_dtype=cutlass.BFloat16, m_dim=TILE_M, n_dim=2 * BLK)
KBOX2_ELEMS = 2 * BLK * 64  # one 256-key x 64-dim TMA box
KST2_ELEMS = 2 * KBOX2_ELEMS  # one ranking-pass stage: 256 keys x 128 dims


def _fmax3(a, b, c):
    """``max(max(a, b), c)``: the dependent pair ptxas fuses into one ``FMNMX3``."""
    return fmax_f32(fmax_f32(Float32(a), Float32(b)), Float32(c))


def _fmax2(a, b):
    return fmax_f32(Float32(a), Float32(b))


def _fsel(c, a, b):
    return Float32(cutlass.select_(c, a, b))


def _isel(c, a, b):
    return Int32(cutlass.select_(c, a, b))


def _bucket_base(key_start, root):
    """First (document, block) bucket of the document whose keys start at ``key_start`` (``root`` its first segment):
    documents with disjoint key ranges get disjoint bucket ranges, and ``Tk // 128 + B`` buckets cover a pack."""
    return key_start // BLK + root


def _sorting_network(n):
    """Comparator pairs of Batcher's odd-even merge sort of ``n`` (a power of two) values."""
    pairs = []

    def merge(lo, hi, r):
        step = r * 2
        if step < hi - lo:
            merge(lo, hi, step)
            merge(lo + r, hi, step)
            pairs.extend((i, i + r) for i in range(lo + r, hi - r, step))
        else:
            pairs.append((lo, lo + r))

    def sort(lo, hi):
        if hi - lo >= 1:
            mid = lo + (hi - lo) // 2
            sort(lo, mid)
            sort(mid + 1, hi)
            merge(lo, hi, 1)

    sort(0, n - 1)
    return tuple(pairs)


_SORT16 = _sorting_network(NSLOT)
_EMPTY_KEY = 2**31 - 1


def _sort_ids(ids):
    """The ``NSLOT`` block ids ascending with every ``-1`` last (63 compare-exchanges, straight-line)."""
    keys = [_isel(i < 0, Int32(_EMPTY_KEY), i) for i in ids]
    for a, b in _SORT16:
        lo = cutlass.min(keys[a], keys[b])
        keys[b] = cutlass.max(keys[a], keys[b])
        keys[a] = lo
    return [_isel(k == _EMPTY_KEY, Int32(-1), k) for k in keys]


def _tree_max(vals):
    """Max of a python list of Float32 using 3-input FMNMX in a log-depth tree."""
    vals = list(vals)
    while len(vals) > 1:
        nxt = []
        i = 0
        n = len(vals)
        while i < n:
            if n - i >= 3:
                nxt.append(_fmax3(vals[i], vals[i + 1], vals[i + 2]))
                i += 3
            elif n - i == 2:
                nxt.append(_fmax2(vals[i], vals[i + 1]))
                i += 2
            else:
                nxt.append(vals[i])
                i += 1
        vals = nxt
    return vals[0]


def _tree_sum(vals):
    vals = list(vals)
    while len(vals) > 1:
        nxt = [vals[i] + vals[i + 1] for i in range(0, len(vals) - 1, 2)]
        if len(vals) % 2:
            nxt.append(vals[-1])
        vals = nxt
    return vals[0]


def _block_max(chunks, lim, masked):
    """Raw max over the 128 scores of one row/block; reads every score register.

    chunks: 4 Vectors of 32 fp32 raw dot products (columns 0..127).
    masked: python bool; when True only columns <= lim are visible.
    """
    xs = []
    for ch in range(4):
        v = chunks[ch]
        for j in range(32):
            x = v[j]
            if masked:
                x = _fsel(Int32(ch * 32 + j) <= lim, x, Float32(NEG_INF))
            xs.append(x)
    return _tree_max(xs)


def _block_sum(chunks, m, lim, masked, c2):
    """sum exp2((x - m) * c2) over the visible scores of one row/block (``m`` from :func:`_block_max`)."""
    mc = m * c2
    terms = []
    for ch in range(4):
        e = cute.exp2(chunks[ch] * c2 - mc, fastmath=True)
        for j in range(32):
            if masked:
                terms.append(_fsel(Int32(ch * 32 + j) <= lim, e[j], Float32(0.0)))
            else:
                terms.append(e[j])
    return _tree_sum(terms)


RS_STAGES = 3
RS_ACC = 2
RS_THREADS = 288  # warps 0-3 loaders, 4-7 epilogue, 8 MMA
HIST_CAP = 4096
SCAN_THREADS = 1024
ROW_THREADS = 256


COST_CAP = 4096
PREP_THREADS = 1024


@cute.kernel
def _prep_kernel(
    cu_q: cute.Tensor,
    cu_k: cute.Tensor,
    frag: cute.Tensor,
    order: cute.Tensor,
    cnt: cute.Tensor,
    nseg: Int32,
    nbkt: Int32,
    maxb: Int32,
    H: cutlass.Constexpr,
):
    """Zero the bucket counters and counting-sort every (segment, tile) work item of the ranking
    pass by its number of key blocks, heaviest first; order[0] = number of work items."""
    TOK = TILE_M // H
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = tidx // 32
    hist = cutlass.Array(Int32, COST_CAP, space=cutlass.AddressSpace.smem, alignment=16)
    for i in cutlass.range(tidx, nbkt, PREP_THREADS):
        cnt[i] = Int32(0)
    for i in cutlass.range(tidx, COST_CAP, PREP_THREADS):
        hist[i] = Int32(0)
    prims.barrier_cta_sync(0)
    hist_ptr = hist.data_ptr()
    for sg in cutlass.range(warp, nseg, PREP_THREADS // 32):
        q0 = cu_q[sg]
        qlen = cu_q[sg + 1] - q0
        kvlen = cu_k[sg + 1] - cu_k[frag[sg]]
        ntl = (qlen + TOK - 1) // TOK
        for tl in cutlass.range(lane, ntl, 32):
            pos_last = kvlen - qlen + cutlass.min(tl * TOK + TOK, qlen) - 1
            cost = cutlass.min(cutlass.max(pos_last, Int32(0)) // BLK, Int32(COST_CAP - 1))
            cute.arch.atomic_add(hist_ptr + (COST_CAP - 1 - cost), Int32(1))
    prims.barrier_cta_sync(0)
    # exclusive scan of hist (descending cost order) in place, one warp
    if warp == 0:
        carry = Int32(0)
        # costs are < maxb (the blocks of Tk keys), so hist slots below COST_CAP - 1 - maxb are empty
        cstart = (cutlass.max(Int32(COST_CAP - 1) - maxb, Int32(0)) // 32) * 32
        for c0 in cutlass.range(cstart, COST_CAP, 32):
            v = hist[c0 + lane]
            incl = v
            for k in cutlass.range_constexpr(5):
                off = 1 << k
                tv = cute.arch.shuffle_sync_up(incl, off)
                incl = _isel(lane >= off, incl + tv, incl)
            hist[c0 + lane] = carry + incl - v
            carry = carry + cute.arch.shuffle_sync(incl, 31)
        if lane == 0:
            order[0] = carry
    prims.barrier_cta_sync(0)
    for sg in cutlass.range(warp, nseg, PREP_THREADS // 32):
        q0 = cu_q[sg]
        qlen = cu_q[sg + 1] - q0
        kvlen = cu_k[sg + 1] - cu_k[frag[sg]]
        ntl = (qlen + TOK - 1) // TOK
        for tl in cutlass.range(lane, ntl, 32):
            pos_last = kvlen - qlen + cutlass.min(tl * TOK + TOK, qlen) - 1
            cost = cutlass.min(cutlass.max(pos_last, Int32(0)) // BLK, Int32(COST_CAP - 1))
            p = cute.arch.atomic_add(hist_ptr + (COST_CAP - 1 - cost), Int32(1))
            order[2 + 2 * p] = sg
            order[3 + 2 * p] = tl
    cute.arch.griddepcontrol_launch_dependents()


_prep_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.kernel
def _main_kernel(
    tma_q: cutlass.GridConstant[cuda.TensorMap],
    tma_k: cutlass.GridConstant[cuda.TensorMap],
    cu_q: cute.Tensor,
    cu_k: cute.Tensor,
    frag: cute.Tensor,
    order: cute.Tensor,
    out_ids: cute.Tensor,
    rowpos: cute.Tensor,
    rowroot: cute.Tensor,
    cnt: cute.Tensor,
    pairpos: cute.Tensor,
    tq_total: Int32,
    scale: Float32,
    rz_arg: Int32,
    H: cutlass.Constexpr,
):
    """Block-max scoring of every earlier block + running top-15 per (token, head) row."""
    TOK = TILE_M // H
    ROWS = TOK * H

    warp_idx = cute.arch.warp_idx()
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    bx, _, _ = cute.arch.block_idx()

    rz = release_zero(rz_arg)
    cute.arch.griddepcontrol_wait()
    nwork = order[0]
    seg = Int32(0)
    tile = Int32(0)
    if bx < nwork:
        seg = order[2 + 2 * bx]
        tile = order[3 + 2 * bx]
    else:
        prims.exit()
    q0 = cu_q[seg]
    qlen = cu_q[seg + 1] - q0
    root = frag[seg]
    kv0 = cu_k[root]
    kvlen = cu_k[seg + 1] - kv0
    tok_lo = tile * TOK
    ntok = cutlass.min(Int32(TOK), qlen - tok_lo)
    pos_first = kvlen - qlen + tok_lo
    pos_last = pos_first + ntok - 1
    # Rows only rank blocks strictly before their own block, so the last needed block is
    # (own block of the last token) - 1.
    nb = Int32(0)
    if ntok > 0:
        if pos_last >= 0:
            nb = pos_last // BLK

    sQ = cutlass.Array(cutlass.BFloat16, TILE_ELEMS, space=cutlass.AddressSpace.smem, alignment=1024)
    # K ring as 32-bit words (TMA and the MMA descriptor only see bytes); after the last MMA it is
    # reused as the bucket histogram.
    sK = cutlass.Array(Int32, KSTAGES * KST2_ELEMS // 2, space=cutlass.AddressSpace.smem, alignment=1024)
    bars = cutlass.Array(Int64, 1 + 2 * KSTAGES + 2 * ASTAGES, space=cutlass.AddressSpace.smem, alignment=8)
    tmem_slot = cutlass.Array(Int32, 1, space=cutlass.AddressSpace.smem, alignment=4)
    q_full = bars.subview(0)
    k_full = bars.subview(1)
    k_empty = bars.subview(1 + KSTAGES)
    acc_full = bars.subview(1 + 2 * KSTAGES)
    acc_empty = bars.subview(1 + 2 * KSTAGES + ASTAGES)

    if warp_idx == 0:
        if prims.elect_sync():
            prims.mbarrier_init(q_full, 1)
            for s in cutlass.range_constexpr(KSTAGES):
                prims.mbarrier_init(k_full.subview(s), 1)
                prims.mbarrier_init(k_empty.subview(s), 1)
            for a in cutlass.range_constexpr(ASTAGES):
                prims.mbarrier_init(acc_full.subview(a), 1)
                prims.mbarrier_init(acc_empty.subview(a), 4)
            prims.prefetch_tensormap(tma_q.get_ptr())
            prims.prefetch_tensormap(tma_k.get_ptr())
    prims.fence_mbarrier_init()
    if warp_idx == 1:
        prims.tcgen05_alloc(tmem_slot, TMEM_COLS, group="cta_1")
        prims.tcgen05_relinquish_alloc_permit(group="cta_1")
    prims.barrier_cta_sync(0)
    tmem_addr = tmem_slot.load()

    if warp_idx == 0:
        # ---------------- TMA producer ----------------
        if nb > 0:
            sq_ptr = sQ.data_ptr()
            sk_ptr = sK.data_ptr()
            if prims.elect_sync():
                qrow0 = (q0 + tok_lo) * H
                prims.mbarrier_arrive_expect_tx(q_full, 2 * tma_q.global_tx_bytes())
                prims.cp_async_bulk_tensor_shared_cta_global(sq_ptr, tma_q.get_ptr(), (0, qrow0), q_full)
                prims.cp_async_bulk_tensor_shared_cta_global(sq_ptr + BOX_ELEMS, tma_q.get_ptr(), (64, qrow0), q_full)
            nst = (nb + 1) // 2
            for st in cutlass.range(nst):
                s = st % KSTAGES
                par = ((st // KSTAGES) & 1) ^ 1
                while not prims.mbarrier_try_wait_parity(k_empty.subview(s), par):
                    pass
                if prims.elect_sync():
                    krow = kv0 + st * (2 * BLK)
                    dst = sk_ptr + s * (KST2_ELEMS // 2)
                    prims.mbarrier_arrive_expect_tx(k_full.subview(s), 2 * tma_k.global_tx_bytes())
                    prims.cp_async_bulk_tensor_shared_cta_global(dst, tma_k.get_ptr(), (0, krow), k_full.subview(s))
                    prims.cp_async_bulk_tensor_shared_cta_global(dst + KBOX2_ELEMS // 2, tma_k.get_ptr(), (64, krow), k_full.subview(s))
    elif warp_idx == 1:
        # ---------------- MMA issuer ----------------
        if nb > 0:
            desc_q = prims.Tcgen05SmemDesc.build(
                start_address=sQ,
                leading_byte_offset=16,
                stride_byte_offset=1024,
                layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            )
            desc_k_root = prims.Tcgen05SmemDesc.build(
                start_address=sK,
                leading_byte_offset=16,
                stride_byte_offset=1024,
                layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            )
            while not prims.mbarrier_try_wait_parity(q_full, 0):
                pass
            nst = (nb + 1) // 2
            for st in cutlass.range(nst):
                s = st % KSTAGES
                a = st % ASTAGES
                while not prims.mbarrier_try_wait_parity(k_full.subview(s), (st // KSTAGES) & 1):
                    pass
                while not prims.mbarrier_try_wait_parity(acc_empty.subview(a), ((st // ASTAGES) & 1) ^ 1):
                    pass
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                desc_k = desc_k_root.advance_start_address(Int64(s * KST2_ELEMS * 2))
                acc_ptr = prims.make_tmem_ptr(tmem_addr + a * (2 * BLK), Float32)
                if prims.elect_sync():
                    for kb in cutlass.range_constexpr(DIM // 16):
                        offq = (kb // 4) * (BOX_ELEMS * 2) + (kb % 4) * 32
                        offk = (kb // 4) * (KBOX2_ELEMS * 2) + (kb % 4) * 32
                        prims.tcgen05_mma(
                            prims.Tcgen05MMAKind.F16,
                            prims.CTAGroup.CTA_1,
                            acc_ptr,
                            desc_q.advance_start_address(offq),
                            desc_k.advance_start_address(offk),
                            _IDESC2,
                            kb > 0,
                        )
                    prims.tcgen05_commit(k_empty.subview(s), group=prims.CTAGroup.CTA_1)
                    prims.tcgen05_commit(acc_full.subview(a), group=prims.CTAGroup.CTA_1)
    elif warp_idx >= 4:
        # ---------------- epilogue: one row per thread ----------------
        sp = warp_idx % 4
        r = sp * 32 + lane
        tok_off = r // H
        head = r % H
        row_ok = (r < ROWS) & (tok_off < ntok)
        pos = pos_first + tok_off
        own = Int32(-1)
        if row_ok:
            if pos >= 0:
                own = pos // BLK
        base_col = tmem_addr & 0xFFFF

        tv = tuple(Float32(NEG_INF) for _ in range(NPICK))
        ti = tuple(Int32(-1) for _ in range(NPICK))

        nst = (nb + 1) // 2
        for st in cutlass.range(nst):
            a = st % ASTAGES
            while not prims.mbarrier_try_wait_parity(acc_full.subview(a), (st // ASTAGES) & 1):
                pass
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            halves = ()
            for hf in cutlass.range_constexpr(2):
                b = 2 * st + hf
                chunks = [
                    prims.tcgen05_ld(
                        "32x32b",
                        prims.make_tmem_ptr_from_warp_row_col(tmem_addr, sp, base_col + a * (2 * BLK) + hf * BLK + ch * 32, Float32),
                        num=32,
                    )
                    for ch in range(4)
                ]
                prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                # Every loaded register is read (into the block max) before the slot is released.
                m = _tree_max([chunks[ch][j] for ch in range(4) for j in range(32)])
                halves = halves + (m,)
                if hf == 1:
                    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                    prims.bar_warp_sync(cute.arch.FULL_MASK)
                    consume_then_arrive(acc_empty.subview(a), halves, rz, pred=prims.elect_sync())
                # b < own also excludes the padding block of an odd-length tile (own <= nb)
                if b < own:
                    ms = m * scale
                    if ms > tv[NPICK - 1]:
                        gt = [ms > tv[i] for i in range(NPICK)]
                        tv = tuple([_fsel(gt[0], ms, tv[0])] + [_fsel(gt[i - 1], tv[i - 1], _fsel(gt[i], ms, tv[i])) for i in range(1, NPICK)])
                        ti = tuple([_isel(gt[0], b, ti[0])] + [_isel(gt[i - 1], ti[i - 1], _isel(gt[i], b, ti[i])) for i in range(1, NPICK)])

        # ---------------- outputs ----------------
        # Slots hold the selected ids in ascending order, then -1: the public order, and the slot order the bucket
        # reservation, the scatter and the combine below all index by.
        sel = _sort_ids([own] + [ti[i] for i in range(NPICK)])
        if row_ok:
            tok = q0 + tok_lo + tok_off
            row = tok * H + head
            ids_base = (head * tq_total + tok) * NSLOT
            for i in cutlass.range_constexpr(NSLOT):
                out_ids[ids_base + i] = sel[i]
            rowpos[row] = pos
            rowroot[row] = root

        # ---- bucket reservation: CTA-local histogram of selected blocks, one global atomic
        # per (CTA, block); each pair gets its position inside its (root, block) bucket.
        row_g = (q0 + tok_lo + tok_off) * H + head
        bkt_g = _bucket_base(kv0, root)
        # The K ring is idle once the last accumulator was drained (all MMAs, hence all K loads,
        # completed): reuse it as the histogram.
        hist = sK
        binbase = sK.subview(HIST_CAP + 4)
        hist_ptr = hist.data_ptr()
        cnt_ptr = cnt.iterator
        nbins = nb + 1
        nwin = (nbins + HIST_CAP - 1) // HIST_CAP
        for w in cutlass.range(nwin):
            lo = w * HIST_CAP
            nwbins = cutlass.min(Int32(HIST_CAP), nbins - lo)
            for i in cutlass.range(r, nwbins, 128):
                hist[i] = Int32(0)
            prims.barrier_cta_sync(1, thread_count=128)
            inw = []
            slots = []
            ranks = []
            for k in cutlass.range_constexpr(NSLOT):
                idk = sel[k]
                ok = row_ok & (idk >= lo) & (idk < lo + HIST_CAP)
                slot = _isel(ok, idk - lo, Int32(HIST_CAP))
                rk = cute.arch.atomic_add(hist_ptr + slot, _isel(ok, Int32(1), Int32(0)))
                inw.append(ok)
                slots.append(slot)
                ranks.append(rk)
            prims.barrier_cta_sync(1, thread_count=128)
            # four independent bucket reservations in flight per thread
            for i0 in cutlass.range(r, nwbins, 4 * 128):
                bidx = [i0 + 128 * u for u in range(4)]
                bok = [i < nwbins for i in bidx]
                bcl = [_isel(bok[u], bidx[u], Int32(0)) for u in range(4)]
                bcs = [_isel(bok[u], hist[bcl[u]], Int32(0)) for u in range(4)]
                b0 = Int32(0)
                b1 = Int32(0)
                b2 = Int32(0)
                b3 = Int32(0)
                if bcs[0] > 0:
                    b0 = cute.arch.atomic_add(cnt_ptr + (bkt_g + lo + bcl[0]), bcs[0])
                if bcs[1] > 0:
                    b1 = cute.arch.atomic_add(cnt_ptr + (bkt_g + lo + bcl[1]), bcs[1])
                if bcs[2] > 0:
                    b2 = cute.arch.atomic_add(cnt_ptr + (bkt_g + lo + bcl[2]), bcs[2])
                if bcs[3] > 0:
                    b3 = cute.arch.atomic_add(cnt_ptr + (bkt_g + lo + bcl[3]), bcs[3])
                bold = [b0, b1, b2, b3]
                for u in cutlass.range_constexpr(4):
                    if bcs[u] > 0:
                        binbase[bcl[u]] = bold[u]
            prims.barrier_cta_sync(1, thread_count=128)
            for k in cutlass.range_constexpr(NSLOT):
                if inw[k]:
                    pairpos[row_g * NSLOT + k] = binbase[slots[k]] + ranks[k]
            prims.barrier_cta_sync(1, thread_count=128)

    cute.arch.griddepcontrol_launch_dependents()
    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
    prims.barrier_cta_sync(0)
    if warp_idx == 1:
        prims.tcgen05_dealloc(prims.make_tmem_ptr(tmem_addr, Float32), TMEM_COLS, group="cta_1")


_main_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


SCAN_V = 16  # buckets per thread per chunk


@cute.kernel
def _scan_kernel(cnt: cute.Tensor, poff: cute.Tensor, toff: cute.Tensor, nbkt: Int32):
    """Exclusive prefix sums over buckets of pair counts (poff) and 128-pair tile counts (toff)."""
    cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = tidx // 32
    wp = cutlass.Array(Int32, 32, space=cutlass.AddressSpace.smem, alignment=16)
    wt = cutlass.Array(Int32, 32, space=cutlass.AddressSpace.smem, alignment=16)
    carry_p = Int32(0)
    carry_t = Int32(0)
    chunk = SCAN_THREADS * SCAN_V
    nchunks = (nbkt + chunk - 1) // chunk
    for c in cutlass.range(nchunks):
        i0 = c * chunk + tidx * SCAN_V
        xv = [_isel(i0 + v < nbkt, cnt[cutlass.min(i0 + v, nbkt - 1)], Int32(0)) for v in range(SCAN_V)]
        yv = [(x + (TILE_M - 1)) // TILE_M for x in xv]
        xs = _tree_sum(xv)
        ys = _tree_sum(yv)
        xin = xs
        yin = ys
        for k in cutlass.range_constexpr(5):
            off = 1 << k
            tx = cute.arch.shuffle_sync_up(xs, off)
            ty = cute.arch.shuffle_sync_up(ys, off)
            xs = _isel(lane >= off, xs + tx, xs)
            ys = _isel(lane >= off, ys + ty, ys)
        if lane == 31:
            wp[warp] = xs
            wt[warp] = ys
        prims.barrier_cta_sync(0)
        if warp == 0:
            a = wp[lane]
            bt = wt[lane]
            for k in cutlass.range_constexpr(5):
                off = 1 << k
                ta = cute.arch.shuffle_sync_up(a, off)
                tb = cute.arch.shuffle_sync_up(bt, off)
                a = _isel(lane >= off, a + ta, a)
                bt = _isel(lane >= off, bt + tb, bt)
            wp[lane] = a
            wt[lane] = bt
        prims.barrier_cta_sync(0)
        pre_p = Int32(0)
        pre_t = Int32(0)
        if warp > 0:
            pre_p = wp[warp - 1]
            pre_t = wt[warp - 1]
        p_run = carry_p + pre_p + xs - xin
        t_run = carry_t + pre_t + ys - yin
        for v in cutlass.range_constexpr(SCAN_V):
            if i0 + v < nbkt:
                poff[i0 + v] = p_run
                toff[i0 + v] = t_run
            p_run = p_run + xv[v]
            t_run = t_run + yv[v]
        carry_p = carry_p + wp[31]
        carry_t = carry_t + wt[31]
        prims.barrier_cta_sync(0)
    if tidx == 0:
        poff[nbkt] = carry_p
        toff[nbkt] = carry_t
    cute.arch.griddepcontrol_launch_dependents()


_scan_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.kernel
def _scatter_kernel(
    out_ids: cute.Tensor,
    rowpos: cute.Tensor,
    rowroot: cute.Tensor,
    cnt: cute.Tensor,
    poff: cute.Tensor,
    toff: cute.Tensor,
    pairpos: cute.Tensor,
    pairs: cute.Tensor,
    tinfo: cute.Tensor,
    cu_k: cute.Tensor,
    nrows: Int32,
    tq_total: Int32,
    H: cutlass.Constexpr,
):
    """Place every (row, slot) pair at its reserved position of its (root, block) bucket as
    (pair code, last visible column of the block); the pair at each 128-aligned bucket position
    also writes that re-score tile's (pair start, pair count, key row, block) record."""
    cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    row = bx * ROW_THREADS + tidx
    ti_ptr = tinfo.iterator.raw_ptr()
    pr_ptr = pairs.iterator.raw_ptr()
    if row < nrows:
        pos = rowpos[row]
        if pos >= 0:
            tok = row // H
            head = row % H
            ids_base = (head * tq_total + tok) * NSLOT
            kv0 = cu_k[rowroot[row]]
            bkt = _bucket_base(kv0, rowroot[row])
            nsel = cutlass.min(pos // BLK + 1, Int32(NSLOT))
            for k in cutlass.range_constexpr(NSLOT):
                if k < nsel:
                    blk = out_ids[ids_base + k]
                    b = bkt + blk
                    pp = pairpos[row * NSLOT + k]
                    p = poff[b] + pp
                    (pr_ptr + 2 * p).store(
                        cutlass.Vector.from_elements([row * NSLOT + k, pos - blk * BLK], dtype=Int32),
                        alignment=8,
                    )
                    if pp % TILE_M == 0:
                        rec = cutlass.Vector.from_elements(
                            [p, cutlass.min(Int32(TILE_M), cnt[b] - pp), kv0 + blk * BLK, blk],
                            dtype=Int32,
                        )
                        (ti_ptr + (toff[b] + pp // TILE_M) * 4).store(rec, alignment=16)
    cute.arch.griddepcontrol_launch_dependents()


_scatter_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.kernel
def _rescore_kernel(
    tma_k: cutlass.GridConstant[cuda.TensorMap],
    q2d: cute.Tensor,
    pairs: cute.Tensor,
    toff: cute.Tensor,
    tinfo: cute.Tensor,
    stats: cute.Tensor,
    nbkt: Int32,
    scale: Float32,
    rz_arg: Int32,
):
    """Persistent re-score of 128-pair tiles that share one key block.

    warps 0-3: thread r gathers pair r's Q row with 16-byte cp.async (swizzled K-major) + TMA of the key block;
    warp 8: tcgen05 MMA S[128 pairs, 128 keys] into a 2-stage TMEM ring;
    warps 4-7: per pair (max, sum exp(score - max)) over the visible keys -> stats.
    """
    rz = release_zero(rz_arg)
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.warp_idx()
    lane = tidx % 32
    bx, _, _ = cute.arch.block_idx()
    gdx, _, _ = cute.arch.grid_dim()

    sQ = cutlass.Array(cutlass.BFloat16, RS_STAGES * TILE_ELEMS, space=cutlass.AddressSpace.smem, alignment=1024)
    sK = cutlass.Array(cutlass.BFloat16, RS_STAGES * TILE_ELEMS, space=cutlass.AddressSpace.smem, alignment=1024)
    meta = cutlass.Array(Int32, RS_STAGES * TILE_M * 2, space=cutlass.AddressSpace.smem, alignment=16)
    bars = cutlass.Array(Int64, 2 * RS_STAGES + 2 * RS_ACC, space=cutlass.AddressSpace.smem, alignment=8)
    tmem_slot = cutlass.Array(Int32, 1, space=cutlass.AddressSpace.smem, alignment=4)
    full = bars.subview(0)
    empty = bars.subview(RS_STAGES)
    acc_full = bars.subview(2 * RS_STAGES)
    acc_empty = bars.subview(2 * RS_STAGES + RS_ACC)
    if warp_idx == 0:
        if prims.elect_sync():
            for s in cutlass.range_constexpr(RS_STAGES):
                prims.mbarrier_init(full.subview(s), 2 * TILE_M + 1)
                prims.mbarrier_init(empty.subview(s), 1 + 4)
            for a in cutlass.range_constexpr(RS_ACC):
                prims.mbarrier_init(acc_full.subview(a), 1)
                prims.mbarrier_init(acc_empty.subview(a), 4)
            prims.prefetch_tensormap(tma_k.get_ptr())
    prims.fence_mbarrier_init()
    if warp_idx == 8:
        prims.tcgen05_alloc(tmem_slot, RS_ACC * BLK, group="cta_1")
        prims.tcgen05_relinquish_alloc_permit(group="cta_1")
    prims.barrier_cta_sync(0)
    tmem_addr = tmem_slot.load()
    cute.arch.griddepcontrol_wait()
    ntiles = toff[nbkt]

    if warp_idx < 4:
        # ---------------- loaders: thread r owns tile row r ----------------
        r = tidx
        q_ptr = q2d.iterator.raw_ptr()
        pr_ptr = pairs.iterator.raw_ptr()
        ti_ptr = tinfo.iterator.raw_ptr()
        sq_ptr = sQ.data_ptr()
        sk_ptr = sK.data_ptr()
        t = bx
        it = Int32(0)
        rec = cutlass.Vector.from_elements([Int32(0), Int32(0), Int32(0), Int32(0)], dtype=Int32)
        nxt = rec
        if t < ntiles:
            rec = (ti_ptr + t * 4).load(count=4, alignment=16)
        if t + gdx < ntiles:
            nxt = (ti_ptr + (t + gdx) * 4).load(count=4, alignment=16)
        code = Int32(-1)
        lim = Int32(0)
        if t < ntiles:
            pe = (pr_ptr + (rec[0] + _isel(r < rec[1], r, Int32(0))) * 2).load(count=2, alignment=8)
            code = _isel(r < rec[1], pe[0], Int32(-1))
            lim = pe[1]
        while t < ntiles:
            s = it % RS_STAGES
            while not prims.mbarrier_try_wait_parity(empty.subview(s), ((it // RS_STAGES) & 1) ^ 1):
                pass
            if r == 0:
                dstk = sk_ptr + s * TILE_ELEMS
                prims.mbarrier_arrive_expect_tx(full.subview(s), 2 * tma_k.global_tx_bytes())
                prims.cp_async_bulk_tensor_shared_cta_global(dstk, tma_k.get_ptr(), (0, rec[2]), full.subview(s))
                prims.cp_async_bulk_tensor_shared_cta_global(dstk + BOX_ELEMS, tma_k.get_ptr(), (64, rec[2]), full.subview(s))
            mi = (s * TILE_M + r) * 2
            meta[mi] = code
            meta[mi + 1] = lim
            prims.mbarrier_arrive(full.subview(s))
            # rows past the tile's pair count copy q row 0 (finite data, never read back).
            # 16 lanes cover one 256-byte row, so each instruction moves two whole rows.
            qrow = _isel(code >= 0, code // NSLOT, Int32(0))
            wbase = (r // 32) * 32
            hl = lane // 16
            cc = lane % 16
            dstq = sq_ptr + s * TILE_ELEMS + (cc // 8) * BOX_ELEMS
            for i in cutlass.range_constexpr(16):
                src_lane = 2 * i + hl
                qr = cute.arch.shuffle_sync(qrow, src_lane)
                rl = wbase + src_lane
                prims.cp_async_shared_global(dstq + (rl * 64 + (((cc % 8) ^ (rl % 8)) * 8)), q_ptr + Int64(qr) * DIM + cc * 8, 16, "cg")
            prims.cp_async_mbarrier_arrive(full.subview(s), noinc=True)
            # advance: the next tile's pair (record already prefetched) and the record after it
            t = t + gdx
            it = it + 1
            rec = nxt
            if t < ntiles:
                pe2 = (pr_ptr + (rec[0] + _isel(r < rec[1], r, Int32(0))) * 2).load(count=2, alignment=8)
                code = _isel(r < rec[1], pe2[0], Int32(-1))
                lim = pe2[1]
                if t + gdx < ntiles:
                    nxt = (ti_ptr + (t + gdx) * 4).load(count=4, alignment=16)
    elif warp_idx == 8:
        # ---------------- MMA issuer ----------------
        desc_q_root = prims.Tcgen05SmemDesc.build(
            start_address=sQ,
            leading_byte_offset=16,
            stride_byte_offset=1024,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
        )
        desc_k_root = prims.Tcgen05SmemDesc.build(
            start_address=sK,
            leading_byte_offset=16,
            stride_byte_offset=1024,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
        )
        t = bx
        it = Int32(0)
        while t < ntiles:
            s = it % RS_STAGES
            a = it % RS_ACC
            while not prims.mbarrier_try_wait_parity(full.subview(s), (it // RS_STAGES) & 1):
                pass
            while not prims.mbarrier_try_wait_parity(acc_empty.subview(a), ((it // RS_ACC) & 1) ^ 1):
                pass
            # The Q rows arrived through cp.async (generic proxy); the MMA reads them through the async proxy.
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            dq = desc_q_root.advance_start_address(Int64(s * TILE_BYTES))
            dk = desc_k_root.advance_start_address(Int64(s * TILE_BYTES))
            acc_ptr = prims.make_tmem_ptr(tmem_addr + a * BLK, Float32)
            if prims.elect_sync():
                for kb in cutlass.range_constexpr(DIM // 16):
                    off = (kb // 4) * (BOX_ELEMS * 2) + (kb % 4) * 32
                    prims.tcgen05_mma(
                        prims.Tcgen05MMAKind.F16,
                        prims.CTAGroup.CTA_1,
                        acc_ptr,
                        dq.advance_start_address(off),
                        dk.advance_start_address(off),
                        _IDESC,
                        kb > 0,
                    )
                prims.tcgen05_commit(empty.subview(s), group=prims.CTAGroup.CTA_1)
                prims.tcgen05_commit(acc_full.subview(a), group=prims.CTAGroup.CTA_1)
            t = t + gdx
            it = it + 1
    elif warp_idx >= 4:
        # ---------------- epilogue ----------------
        sp = warp_idx % 4
        r = sp * 32 + lane
        base_col = tmem_addr & 0xFFFF
        c2 = scale * LOG2E
        st_ptr = stats.iterator.raw_ptr()
        t = bx
        it = Int32(0)
        while t < ntiles:
            s = it % RS_STAGES
            a = it % RS_ACC
            while not prims.mbarrier_try_wait_parity(acc_full.subview(a), (it // RS_ACC) & 1):
                pass
            chunks = [
                prims.tcgen05_ld(
                    "32x32b",
                    prims.make_tmem_ptr_from_warp_row_col(tmem_addr, sp, base_col + a * BLK + ch * 32, Float32),
                    num=32,
                )
                for ch in range(4)
            ]
            prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
            prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
            # full[s] already completed for this tile; waiting on it orders the loader's meta stores.
            while not prims.mbarrier_try_wait_parity(full.subview(s), (it // RS_STAGES) & 1):
                pass
            mi = (s * TILE_M + r) * 2
            code = meta[mi]
            lim = meta[mi + 1]
            full_block = lim >= BLK - 1
            m = Float32(NEG_INF)
            if code >= 0:
                if full_block:
                    m = _block_max(chunks, Int32(BLK - 1), False)
                else:
                    m = _block_max(chunks, lim, True)
            # The accumulator slot is released behind the max, which reads every loaded register.
            prims.bar_warp_sync(cute.arch.FULL_MASK)
            consume_then_arrive(acc_empty.subview(a), (m,), rz, pred=prims.elect_sync())
            consume_then_arrive(empty.subview(s), (code, lim), rz, pred=prims.elect_sync())
            if code >= 0:
                z = Float32(0.0)
                if full_block:
                    z = _block_sum(chunks, m, Int32(BLK - 1), False, c2)
                else:
                    z = _block_sum(chunks, m, lim, True, c2)
                (st_ptr + code * 2).store(cutlass.Vector.from_elements([m * scale, z], dtype=Float32), alignment=8)
            t = t + gdx
            it = it + 1

    cute.arch.griddepcontrol_launch_dependents()
    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
    prims.barrier_cta_sync(0)
    if warp_idx == 8:
        prims.tcgen05_dealloc(prims.make_tmem_ptr(tmem_addr, Float32), RS_ACC * BLK, group="cta_1")


_rescore_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.kernel
def _combine_kernel(rowpos: cute.Tensor, stats: cute.Tensor, out_lse: cute.Tensor, nrows: Int32):
    """lse = log sum over selected blocks of exp(block max) * block sum-exp, in slot order."""
    cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    row = bx * ROW_THREADS + tidx
    st_ptr = stats.iterator.raw_ptr()
    if row < nrows:
        pos = rowpos[row]
        lse = Float32(NEG_INF)
        if pos >= 0:
            nsel = cutlass.min(pos // BLK + 1, Int32(NSLOT))
            base = st_ptr + row * (2 * NSLOT)
            vecs = [(base + 4 * q).load(count=4, alignment=16) for q in range(NSLOT // 2)]
            ms = [vecs[k // 2][2 * (k % 2)] for k in range(NSLOT)]
            zs = [vecs[k // 2][2 * (k % 2) + 1] for k in range(NSLOT)]
            mx = ms[0]
            for k in cutlass.range_constexpr(1, NSLOT):
                mx = _fsel(Int32(k) < nsel, _fmax2(mx, ms[k]), mx)
            acc = Float32(0.0)
            for k in cutlass.range_constexpr(NSLOT):
                w = zs[k] * cute.exp2((ms[k] - mx) * LOG2E, fastmath=True)
                acc = acc + _fsel(Int32(k) < nsel, w, Float32(0.0))
            lse = mx + cute.log2(acc, fastmath=True) * LN2
        out_lse[row] = lse


_combine_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _indexer_host(
    q2d: cute.Tensor,
    k2d: cute.Tensor,
    cu_q: cute.Tensor,
    cu_k: cute.Tensor,
    frag: cute.Tensor,
    order: cute.Tensor,
    out_ids: cute.Tensor,
    out_lse: cute.Tensor,
    rowpos: cute.Tensor,
    rowroot: cute.Tensor,
    cnt: cute.Tensor,
    pairpos: cute.Tensor,
    poff: cute.Tensor,
    toff: cute.Tensor,
    tinfo: cute.Tensor,
    pairs: cute.Tensor,
    stats: cute.Tensor,
    nseg: Int32,
    ntile: Int32,
    tq_total: Int32,
    nrows: Int32,
    maxb: Int32,
    nbkt: Int32,
    n_rescore: Int32,
    scale: Float32,
    stream: cuda_driver.CUstream,
    H: cutlass.Constexpr,
):
    tma_q = cuda.create_tensor_map_tiled_from_view(q2d, box_dims=(128, 64), swizzle=cuda.TensorMapSwizzle.s128b, stride_order=(1, 0))
    tma_k = cuda.create_tensor_map_tiled_from_view(k2d, box_dims=(128, 64), swizzle=cuda.TensorMapSwizzle.s128b, stride_order=(1, 0))
    tma_k2 = cuda.create_tensor_map_tiled_from_view(k2d, box_dims=(256, 64), swizzle=cuda.TensorMapSwizzle.s128b, stride_order=(1, 0))
    _prep_kernel(cu_q, cu_k, frag, order, cnt, nseg, nbkt, maxb, H).launch(grid=(1, 1, 1), block=(PREP_THREADS, 1, 1), stream=stream)
    _main_kernel(tma_q, tma_k2, cu_q, cu_k, frag, order, out_ids, rowpos, rowroot, cnt, pairpos, tq_total, scale, Int32(0), H).launch(
        grid=(ntile, 1, 1), block=(NTHREADS, 1, 1), stream=stream, use_pdl=True
    )
    _scan_kernel(cnt, poff, toff, nbkt).launch(grid=(1, 1, 1), block=(SCAN_THREADS, 1, 1), stream=stream, use_pdl=True)
    nrow_blocks = (nrows + ROW_THREADS - 1) // ROW_THREADS
    _scatter_kernel(out_ids, rowpos, rowroot, cnt, poff, toff, pairpos, pairs, tinfo, cu_k, nrows, tq_total, H).launch(
        grid=(nrow_blocks, 1, 1), block=(ROW_THREADS, 1, 1), stream=stream, use_pdl=True
    )
    _rescore_kernel(tma_k, q2d, pairs, toff, tinfo, stats, nbkt, scale, Int32(0)).launch(
        grid=(n_rescore, 1, 1), block=(RS_THREADS, 1, 1), stream=stream, use_pdl=True
    )
    _combine_kernel(rowpos, stats, out_lse, nrows).launch(grid=(nrow_blocks, 1, 1), block=(ROW_THREADS, 1, 1), stream=stream, use_pdl=True)


@lru_cache(maxsize=None)
def _compile_args():
    """Storage-free declarations of every runtime ``_indexer_host`` argument. Extents are symbolic, so one compile per
    head count serves every packed length, segment count and key length."""

    def i32(n, align=4):
        return make_fake_compact_tensor(Int32, (n,), assumed_align=align)

    rows, keys, nb1, nb = (cute.sym_int64() for _ in range(4))
    return (
        make_fake_compact_tensor(cutlass.BFloat16, (rows, DIM), stride_order=(1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (keys, DIM), stride_order=(1, 0), assumed_align=16),
        i32(nb1),
        i32(nb1),
        i32(nb),
        i32(cute.sym_int64()),  # order
        i32(cute.sym_int64()),  # out_ids (flat)
        make_fake_compact_tensor(Float32, (cute.sym_int64(),), assumed_align=4),  # out_lse
        i32(cute.sym_int64()),  # rowpos
        i32(cute.sym_int64()),  # rowroot
        i32(cute.sym_int64()),  # cnt
        i32(cute.sym_int64()),  # pairpos
        i32(cute.sym_int64()),  # poff
        i32(cute.sym_int64()),  # toff
        i32(cute.sym_int64(), 16),  # tinfo
        i32(cute.sym_int64(), 16),  # pairs (code, lim)
        make_fake_compact_tensor(Float32, (cute.sym_int64(),), assumed_align=16),  # stats
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Float32(1.0),
        make_fake_stream(use_tvm_ffi_env_stream=False),
    )


def _compile_key(num_heads, arch):
    return template_key(globals(), {**locals()}, "compile_indexer")


def compile_indexer(num_heads, arch):
    """The launcher for ``num_heads`` index heads on ``sm_{arch}a``; cached per device by ``compile_cached``."""
    return compile_cached(
        _indexer_host,
        *_compile_args(),
        num_heads,
        cache_key=_compile_key(num_heads, arch),
        symbol="msa_indexer_forward_host",
        options=f"--enable-tvm-ffi --gpu-arch=sm_{arch}a",
    )


def launch(qi, ki, cu_seqlens_q, cu_seqlens_k, fragment_indices, scale, block_ids, lse, *, arch, num_sms, stream):
    """Run the pipeline on ``stream`` into ``block_ids [H, Tq, 16]`` and ``lse [Tq, H]``.

    ``qi``/``ki`` are dense bf16; ``fragment_indices`` is int32 ``[B]`` (identity when the caller has none); the scratch
    is allocated on the current stream of the current device, which must be ``stream``'s.
    """
    import torch

    tokens, num_heads, _ = qi.shape
    total_k = ki.shape[0]
    num_segments = fragment_indices.shape[0]
    if tokens == 0:
        return
    if total_k == 0:
        # No key anywhere: every row selects nothing. The tensor maps need a non-empty key extent.
        block_ids.fill_(-1)
        lse.fill_(float("-inf"))
        return
    device = qi.device
    rows = tokens * num_heads
    max_blocks = (total_k + BLK - 1) // BLK
    buckets = total_k // BLK + num_segments
    work_items = (tokens + TILE_M // num_heads - 1) // (TILE_M // num_heads) + num_segments
    max_tiles = rows * NSLOT // TILE_M + buckets + 1

    # One scratch allocation, carved into 16-byte-aligned 32-bit pieces (the kernels use 16-byte vector accesses; torch
    # allocations are at least 256-byte aligned).
    sizes = (2 + 2 * work_items, rows, rows, buckets, rows * NSLOT, buckets + 1, buckets + 1, 4 * max_tiles, 2 * rows * NSLOT, 2 * rows * NSLOT)
    padded = [(n + 3) // 4 * 4 for n in sizes]
    scratch = torch.empty(sum(padded), dtype=torch.int32, device=device)
    order, rowpos, rowroot, cnt, pairpos, poff, toff, tinfo, pairs, stats = torch.split(scratch, padded)

    compiled = compile_indexer(num_heads, arch)
    compiled(
        qi.view(rows, DIM),
        ki.view(ki.shape[0], DIM),
        cu_seqlens_q,
        cu_seqlens_k,
        fragment_indices,
        order,
        block_ids.view(-1),
        lse.view(-1),
        rowpos,
        rowroot,
        cnt,
        pairpos,
        poff,
        toff,
        tinfo,
        pairs,
        stats.view(torch.float32),
        num_segments,
        work_items,
        tokens,
        rows,
        max_blocks,
        buckets,
        num_sms,
        float(scale),
        stream,
    )
