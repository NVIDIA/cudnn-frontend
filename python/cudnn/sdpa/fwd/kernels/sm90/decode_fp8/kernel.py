# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 per-tensor FP8 decode forward: E4M3 / E5M2 Q/K/V at D128, few query rows per KV head, swap-AB.

One CTA serves one (KV split, KV head, row chunk, batch). The query rows of the KV head (its ``G = H_q / H_kv`` heads times
the ``S_q`` tokens, row ``s * G + g``) form the MMA N axis, padded to ``N`` (a multiple of 8, at most 64). Past 64 rows they
split into equal chunks of ``N`` rows (chunk ``c`` holds rows ``[c N, c N + N)``), each chunk a CTA that reads the head's K/V:

- WG0 (producer): warp 0 loads K and raw V by TMA (one box per page, or one 128-key box dense); warp 1 loads Q;
  warps 2 and 3 transpose each raw V tile into V^T, keys in ``transpose_fp8_unit_at``'s order.
- WG1: S^T = K Q^T (``m64nNk32``, M = 128 keys as two blocks), the online softmax over keys (one 128-thread barrier
  per tile for the column max), P cast to E4M3 times 2^``P_CAST_LOG2`` into a two-stage ring, columns in V^T's key order.
- WG2: O^T += V^T P^T (M = head dim), rescaled per column; the epilogue.

Contract: dense K/V ``(B, H_kv, S_kv, D)`` or paged pools ``(pages, H_kv, page, D)`` with a ``(B, max_pages)`` table;
optional per-batch Q / KV lengths; causal, aligned bottom-right or top-left, optionally with a sliding window (a row sees keys
``[diagonal - window_left, diagonal]``; a chunk walks only the tiles its rows can see); ``SPLIT_KV`` splits write FP32 partials normalized by their
own sum, before the O gain and scale_o, plus the shared split combine's raw-max Stats slab (``RAW_STATS_PLANES``): the raw score
maximum, the base-2 log-sum (-inf and 0 when empty, padded query rows included), the base-2 score scale and the O gain
(descale_v * descale_s * scale_s). The combine applies the gain to the folded row, takes Amax_O, applies scale_o and casts to O. Unsplit, O = PV / l * descale_v * descale_s * scale_s, Amax_O over
live rows, then scale_o. Scores are centered on the running maximum before scaling, so the 2^8 P bias survives large logits.
Key rows past a batch's KV length are zeroed in V before the transpose and masked in S, so any bytes there are inert.
"""

from typing import Callable, Optional

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.hopper_helpers as hopper
from cutlass.base_dsl.typing import Pointer
from cutlass.experimental import primitives as prims

from cudnn._cutlass_compat import SmemAllocator
from cudnn.frost.compiled_cache import template_key as _template_key
from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_E4M3, DTYPE_E5M2, DTYPE_FP16
from cudnn.sdpa.fwd.kernels.sm90._common_hopper import LOG2_E, fp8_transpose_lane, transpose_fp8_unit_at
from cudnn.sdpa.fwd.kernels.sm90.decode_fp8 import contract as _template_contract
from cudnn.sdpa.fwd.kernels.sm90.decode_fp8.config import TemplateParams, from_shared
from cudnn.sdpa.fwd.kernels.sm100.split_combine import RAW_STATS_PLANES
from cudnn.sdpa.fwd.kernels.sm90 import prepared_host as _prepared_host
from cudnn.sdpa.fwd.kernels.sm90.prepared_host import compile_host

TEMPLATE_NAME = _template_contract.TEMPLATE_NAME
# prepared.py binds this template through the FP8 host entry.
_host_prepared = _prepared_host.host_fp8
PARAMS: TemplateParams = from_shared(globals().get("FROST_TEMPLATE_PARAMS", TemplateParams(dtype_qkv=DTYPE_E4M3)))
PREPARED_FIXED_BATCH = True
PREPARED_WORKSPACE_ALIGNMENT = 128
PREPARED_DENSE_FLEX = True
PREPARED_FIXED_SHAPE = True
PREPARED_KV_TAIL_NATIVE = True

_DTYPES = {DTYPE_FP16: cutlass.Float16, DTYPE_BF16: cutlass.BFloat16, DTYPE_E4M3: cutlass.Float8E4M3FN, DTYPE_E5M2: cutlass.Float8E5M2}
STORAGE_DTYPE = _DTYPES[PARAMS.dtype_qkv]
OUT_DTYPE = STORAGE_DTYPE if PARAMS.dtype_o == -1 else _DTYPES[PARAMS.dtype_o]
# Split partials are FP32 before scale_o for every O type (the adapter's _partial_torch_dtype): an FP8 O's pre-scale
# values can pass FP16's range, and a half O's scaled values can underflow while Amax_O needs the pre-scale maximum.
PARTIAL_DTYPE = cutlass.Float32

KT = 128  # keys per tile
D = 128
P_CAST_LOG2 = 8.0  # P enters E4M3 as p * 2^8; the row sum carries the same factor
LN_2 = 0.6931471805599453
FLT_MIN = 1.1754943508222875e-38


def kv_tile_range(kv_len, split, n_split, first=None, end=None):
    """Split ``split``'s 128-key tiles ``[t0, t1)`` of a ``kv_len``-key sequence, or of its tiles ``[first, end)``; empty when
    ``t0 >= t1``.

    The tile count rounds up in 64 bits: a paged capacity reaches ``2^31 - page``, past which Int32 ``kv_len + 127`` wraps."""
    n_tiles = cutlass.Int32((cutlass.Int64(kv_len) + (KT - 1)) // KT)
    if end is not None:
        n_tiles = cutlass.min(n_tiles, end)
    lo = 0 if first is None else cutlass.min(first, n_tiles)
    per = (n_tiles - lo + n_split - 1) // n_split
    t0 = cutlass.min(lo + split * per, n_tiles)
    t1 = cutlass.min(n_tiles, t0 + per)
    return t0, t1


def tile_needs_mask(base, lim_lo, start_hi, windowed):
    """Whether some column's bounds cut the 128-key tile at ``base``: the tile reaches past the smallest causal limit
    ``lim_lo``, or (windowed) starts before the largest window start ``start_hi``. Compares ``lim_lo - base``, not
    ``base + 128``, which wraps in Int32 on the last tile of a paged capacity (``2^31 - page``)."""
    edge = lim_lo - base < KT
    if cutlass.const_expr(windowed):
        edge = edge | (base < start_hi)
    return edge


def window_tiles(kv_len, q_len, first_tok, last_tok, window_left, top_left):
    """A windowed chunk's first visible key and its tiles ``[first, end)``: from token ``first_tok``'s window start to token
    ``last_tok``'s diagonal, clamped to ``kv_len``.

    The bounds are computed in 64 bits and narrowed after the clamp: near the paged capacity ``2^31 - page`` a diagonal plus
    127 wraps in Int32."""
    shift = cutlass.Int64(0)
    if cutlass.const_expr(not top_left):
        shift = cutlass.Int64(kv_len) - cutlass.Int64(q_len)
    kv = cutlass.Int64(kv_len)
    lo_key = cutlass.min(cutlass.max(cutlass.Int64(first_tok) + shift - window_left, 0), kv)
    hi_key = cutlass.min(cutlass.max(cutlass.Int64(last_tok) + shift + 1, 0), kv)
    return cutlass.Int32(lo_key), cutlass.Int32(lo_key // KT), cutlass.Int32((hi_key + (KT - 1)) // KT)


class SM90DecodeFp8:
    """The decode body for one declared problem; see the module docstring."""

    def __init__(
        self, problem, *, page_size, split_kv, causal, seq_q_lens_present, seq_kv_lens_present, has_lse, stats_log2, has_amax, top_left=False, window_left=None
    ):
        self.b, self.h_q, self.h_kv, self.s_q, self.s_kv = problem
        self.G = self.h_q // self.h_kv
        if self.G * self.s_q > _template_contract.MAX_QUERY_ROWS:
            raise ValueError(f"sdpa_fwd_sm90_decode_fp8: {self.G * self.s_q} query rows per KV head exceed {_template_contract.MAX_QUERY_ROWS}")
        grid = _template_contract.grid_mismatch(self.b, self.h_q, self.h_kv, self.s_q)
        if grid is not None:
            raise ValueError(grid)
        self.chunks, self.N = _template_contract.row_chunks(self.h_q, self.h_kv, self.s_q)
        # Two consumer warpgroups, each running QK, the softmax and PV for half the chunk's rows, when each half holds at least
        # 16 rows (8-row halves are slower than the one-consumer body); otherwise WG1 runs the softmax and WG2 PV over all N rows.
        self.H = 2 if self.N % 16 == 0 and self.N >= 32 else 1
        self.Nh = self.N // self.H
        self.page_size = page_size
        self.split_kv = split_kv
        self.causal = causal
        self.top_left = causal and top_left
        # A sliding window on the causal diagonal: a row sees keys [diagonal - window_left, diagonal].
        if window_left is not None and not causal:
            raise ValueError("sdpa_fwd_sm90_decode_fp8: a sliding window needs the causal right bound")
        self.window_left = window_left
        self.q_lens_present = seq_q_lens_present
        self.kv_lens_present = seq_kv_lens_present
        # The prepared host binds the Stats view when this is set: the caller's Stats, or a split's LSE partials.
        self.writes_lse = has_lse or split_kv > 1
        # A split's Stats slab is split_combine's raw-max slab: four split-major planes.
        self.stats_planes = RAW_STATS_PLANES if split_kv > 1 else 1
        self.user_lse = has_lse
        self.stats_log2 = stats_log2
        self.has_amax = has_amax
        # The prepared host's frame.
        self.thd_varlen = False
        self.thd_origins = None
        self.has_sink = False
        self.stages = 2
        self.pstages = 2
        self.box = KT if page_size == 0 or page_size >= KT else page_size

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        o: cute.Tensor,
        lse: Optional[cute.Tensor],
        sinks: Optional[cute.Tensor],
        seq_q_lens: cute.Tensor,
        seq_kv_lens: cute.Tensor,
        scale: cutlass.Float32,
        thd_max_sq: cutlass.Int32,
        thd_q_lens: Optional[cute.Tensor],
        thd_kv_lens: Optional[cute.Tensor],
        thd_lens_form: Optional[cutlass.Int32],
        thd_ro_q: Optional[cute.Tensor],
        thd_ro_k: Optional[cute.Tensor],
        thd_ro_v: Optional[cute.Tensor],
        thd_ro_o: Optional[cute.Tensor],
        thd_ro_lse: Optional[cute.Tensor],
        stream: cuda_driver.CUstream,
        block_table: Optional[cute.Tensor] = None,
        block_table_v: Optional[cute.Tensor] = None,
        fp8_scales: Optional[tuple] = None,
    ):
        """Build the TMA maps over the prepared host's BHSD views and launch one CTA per (split, KV head x row chunk, batch)."""
        N = self.N
        qdt, kdt, vdt = q.element_type, k.element_type, v.element_type
        pdt = cutlass.Float8E4M3FN
        # The kernel sees K / V as TMA coordinate tensors; their element types travel here.
        self.kv_types = (kdt, vdt)

        def atom(t):
            return cute.nvgpu.warpgroup.make_smem_layout_atom(cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW128, t)

        Nh, H = self.Nh, self.H
        # (rows, D[, half]): with D = 128 bytes per row, half h's row r sits at row h * Nh + r of the (N, D) tile.
        sq_l = cute.tile_to_shape(atom(qdt), (N, D), order=(0, 1)) if H == 1 else cute.tile_to_shape(atom(qdt), (Nh, D, H), order=(0, 1, 2))
        sk_l = cute.tile_to_shape(atom(kdt), (KT, D, self.stages), order=(0, 1, 2))
        sr_l = cute.tile_to_shape(atom(vdt), (KT, D, self.stages), order=(0, 1, 2))
        sv_l = cute.tile_to_shape(atom(vdt), (D, KT, self.stages), order=(0, 1, 2))
        sp_l = cute.tile_to_shape(atom(pdt), (N, KT, self.pstages), order=(0, 1, 2)) if H == 1 else cute.tile_to_shape(atom(pdt), (Nh, KT, H), order=(0, 1, 2))

        @cute.struct
        class Storage:
            k_bar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            vr_bar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            v_bar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            p_bar: cute.struct.MemRange[cutlass.Int64, self.pstages * 2]
            q_bar: cute.struct.MemRange[cutlass.Int64, 1]
            colmax: cute.struct.MemRange[cutlass.Float32, 2 * 4 * N]
            alpha: cute.struct.MemRange[cutlass.Float32, self.pstages * N]
            fin: cute.struct.MemRange[cutlass.Float32, 5 * N]
            q: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, cute.cosize(sq_l)], 1024]
            k: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, cute.cosize(sk_l)], 1024]
            vr: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, cute.cosize(sr_l)], 1024]
            v: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, cute.cosize(sv_l)], 1024]
            p: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, cute.cosize(sp_l)], 1024]

        qk = hopper.make_trivial_tiled_mma(
            kdt, qdt, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K, cutlass.Float32, (1, 1, 1), tiler_mn=(64, Nh)
        )
        pv = hopper.make_trivial_tiled_mma(
            vdt, pdt, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K, cutlass.Float32, (1, 1, 1), tiler_mn=(64, Nh)
        )
        # TMA over (rows, D, H_kv, batch-or-page) views of the BHSD ports.
        k_v = cute.make_tensor(k.iterator, cute.select(k.layout, mode=[2, 3, 1, 0]))
        v_v = cute.make_tensor(v.iterator, cute.select(v.layout, mode=[2, 3, 1, 0]))
        box_k = cute.tile_to_shape(atom(kdt), (self.box, D), order=(0, 1))
        box_v = cute.tile_to_shape(atom(vdt), (self.box, D), order=(0, 1))
        load = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
        ak, tk = cute.nvgpu.cpasync.make_tiled_tma_atom(load, k_v, box_k, (self.box, D))
        av, tv = cute.nvgpu.cpasync.make_tiled_tma_atom(load, v_v, box_v, (self.box, D))
        dq, dk, dv, ds, ss, scale_o, amax_o = fp8_scales
        self.kernel(
            q,
            tk,
            tv,
            o,
            lse,
            seq_q_lens,
            seq_kv_lens,
            block_table,
            block_table_v,
            scale,
            dq,
            dk,
            dv,
            ds,
            ss,
            scale_o,
            amax_o,
            ak,
            av,
            qk,
            pv,
            sq_l,
            sk_l,
            sr_l,
            sv_l,
            sp_l,
            Storage,
        ).launch(grid=(self.split_kv, self.h_kv * self.chunks, self.b), block=(384, 1, 1), smem=Storage.size_in_bytes(), stream=stream, min_blocks_per_mp=1)

    @cute.kernel
    def kernel(
        self,
        q,
        k,
        v,
        o,
        lse,
        seq_q_lens,
        seq_kv_lens,
        table,
        table_v,
        scale,
        dq,
        dk,
        dv,
        ds,
        ss,
        scale_o,
        amax_o,
        ak,
        av,
        qk,
        pv,
        sq_l,
        sk_l,
        sr_l,
        sv_l,
        sp_l,
        Storage: cutlass.Constexpr,
    ):
        N, G = self.N, self.G
        pdt = cutlass.Float8E4M3FN
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        split, head_chunk, b = cute.arch.block_idx()
        kh = head_chunk // self.chunks
        row0 = (head_chunk % self.chunks) * N
        smem = SmemAllocator().allocate(Storage)

        def mk(mem, layout, t):
            return cute.make_tensor(cute.recast_ptr(mem.data_ptr(), layout.inner, t), layout.outer)

        sq = mk(smem.q, sq_l, q.element_type)
        kdt, vdt = self.kv_types
        sk = mk(smem.k, sk_l, kdt)
        sr = mk(smem.vr, sr_l, vdt)
        sv = mk(smem.v, sv_l, vdt)
        sp = mk(smem.p, sp_l, pdt)
        colmax = smem.colmax.get_tensor(cute.make_layout((N, 4, 2)))
        alpha_s = smem.alpha.get_tensor(cute.make_layout((N, self.pstages)))
        fin = smem.fin.get_tensor(cute.make_layout((N, 5)))
        qbar = pipeline.MbarrierArray(
            smem.q_bar.data_ptr(), num_stages=1, agent=(pipeline.PipelineOp.AsyncThread, pipeline.CooperativeGroup(pipeline.Agent.Thread, 32))
        )
        kpipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=smem.k_bar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4 * self.H),
            tx_count=KT * D,
        )
        vrpipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=smem.vr_bar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),
            tx_count=KT * D,
        )
        vpipe = pipeline.PipelineAsync.create(
            barrier_storage=smem.v_bar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 64),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128 * self.H),
        )
        ppipe = pipeline.PipelineAsync.create(
            barrier_storage=smem.p_bar.data_ptr(),
            num_stages=self.pstages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
        )
        q_len = cutlass.Int32(self.s_q)
        if cutlass.const_expr(self.q_lens_present):
            q_len = cutlass.min(cutlass.Int32(seq_q_lens[b]), q_len)
        kv_len = cutlass.Int32(self.s_kv)
        if cutlass.const_expr(self.kv_lens_present):
            kv_len = cutlass.min(cutlass.Int32(seq_kv_lens[b]), kv_len)
        first, end = None, None
        lo_key = cutlass.Int32(0)
        if cutlass.const_expr(self.window_left is not None):
            # Only the tiles from the chunk's first token's window start to its last token's diagonal hold a visible key.
            last_tok = (cutlass.min(row0 + N, G * self.s_q) - 1) // G
            lo_key, first, end = window_tiles(kv_len, q_len, row0 // G, last_tok, self.window_left, self.top_left)
        t0, t1 = kv_tile_range(kv_len, split, self.split_kv, first, end)
        # A runtime descale product can underflow to zero, and (-inf) * 0 would turn the empty running maximum and masked
        # keys into NaN; the smallest normal scale gives the same weights and keeps them at zero. A NaN descale fails the
        # comparison and is not clamped.
        scale_log2 = scale * dq[0] * dk[0] * LOG2_E
        if scale_log2 < cutlass.Float32(FLT_MIN):
            scale_log2 = cutlass.Float32(FLT_MIN)
        if warp < 4:
            cute.arch.setmaxregister_decrease(40)
            if warp == 0:
                self.load_kv(k, v, table, table_v, ak, av, sk, sr, kpipe, vrpipe, kh, b, t0, t1, kv_len)
            elif warp == 1:
                self.load_q(q, smem.q.data_ptr(), kh, b, row0)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.mbarrier_arrive(qbar.get_barrier(0))
            else:
                self.transpose_v(smem, vrpipe, vpipe, warp - 2, t0, t1, kv_len, lo_key)
        else:
            cute.arch.setmaxregister_increase(232)
            if cutlass.const_expr(self.H == 2):
                qbar.wait(0, 0)
                # One trace for both consumer warpgroups: the tiled MMAs carry per-trace accumulate state.
                self.consume(
                    (warp - 4) // 4, sq, sk, sv, sp, colmax, alpha_s, fin, qk, pv, kpipe, vpipe, o, lse,
                    dv[0] * (ds[0] * ss[0]), scale_log2, scale_o, amax_o, split, kh, b, t0, t1, kv_len, q_len, row0,
                )  # fmt: skip
            else:
                if warp < 8:
                    qbar.wait(0, 0)
                    self.scores(sq, sk, sp, colmax, alpha_s, fin, qk, kpipe, ppipe, scale_log2, t0, t1, kv_len, q_len, row0)
                else:
                    self.values(
                        o,
                        lse,
                        sv,
                        sp,
                        alpha_s,
                        fin,
                        pv,
                        vpipe,
                        ppipe,
                        # descale_s * scale_s first: a reciprocal pair stays 1 where descale_v * descale_s would underflow.
                        dv[0] * (ds[0] * ss[0]),
                        scale_log2,
                        scale_o,
                        amax_o,
                        split,
                        kh,
                        b,
                        t0,
                        t1,
                        q_len,
                        row0,
                    )

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def load_q(self, q, sq_ptr, kh, b, row0):
        """Warp 1: the chunk's rows ``row0 + n = s * G + g`` as 16-byte chunks into the SW128 tile (row n at n * 128 bytes,
        chunk c at (c ^ n % 8) * 16); rows past the problem stay zero. All copies are issued before the first wait: the binder
        holds Q's base and token / head strides to 16-byte multiples, which the 16-byte cp.async needs."""
        lane = cute.arch.lane_idx()
        N, G = self.N, self.G
        qb = cute.recast_ptr(q.iterator, dtype=cutlass.Uint8)
        atom = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL), cutlass.Uint8, num_bits_per_copy=128)
        for i in cutlass.range_constexpr(N * (D // 16) // 32):
            c = lane + 32 * i
            n = c // (D // 16)
            chunk = c % (D // 16)
            s = (row0 + n) // G
            g = (row0 + n) % G
            dst_addr = (sq_ptr + n * 128 + ((chunk ^ (n % 8)) * 16)).toint()
            dst = cute.make_tensor(cute.make_ptr(cutlass.Uint8, dst_addr, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(16))
            if s < self.s_q:
                src_addr = (qb + cute.crd2idx((b, kh * G + g, s, chunk * 16), q.layout)).toint()
                src = cute.make_tensor(cute.make_ptr(cutlass.Uint8, src_addr, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(16))
                cute.copy(atom, src, dst)
            else:
                dst.fill(0)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)

    @cute.jit
    def load_kv(self, k, v, table, table_v, ak, av, sk, sr, kpipe, vrpipe, kh, b, t0, t1, kv_len):
        """Warp 0: K and raw V of tiles [t0, t1), one TMA box per page (part); pages past the KV length load as zeros."""
        box = self.box
        nsub = KT // box
        part = (0, cute.make_layout(1))
        gk = cute.zipped_divide(k[None, None, kh, None], (box, D))
        gv = cute.zipped_divide(v[None, None, kh, None], (box, D))
        tk_s, tk_g = cute.nvgpu.cpasync.tma_partition(ak, *part, cute.zipped_divide(sk, (box, D)), gk)
        tv_s, tv_g = cute.nvgpu.cpasync.tma_partition(av, *part, cute.zipped_divide(sr, (box, D)), gv)
        st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
        # Paged: lane i holds the K / V page of the tile's box i, read one tile ahead so the table loads overlap the
        # ring wait instead of serializing ahead of each box's TMA.
        lane = cute.arch.lane_idx()
        nxt_k = cutlass.Int32(-1)
        nxt_v = cutlass.Int32(-1)
        if t0 < t1:
            nxt_k, nxt_v = self.tile_pages(table, table_v, b, t0, lane, kv_len)
        for t in cutlass.range(t0, t1, unroll=1):
            cur_k, cur_v = nxt_k, nxt_v
            if t + 1 < t1:
                nxt_k, nxt_v = self.tile_pages(table, table_v, b, t + 1, lane, kv_len)
            kpipe.producer_acquire(st)
            vrpipe.producer_acquire(st)
            for i in cutlass.range_constexpr(nsub):
                row = t * KT + i * box
                coord = coord_v = (row // box, 0, b)
                if cutlass.const_expr(self.page_size > 0):
                    sub = (row % self.page_size) // box
                    coord = (sub, 0, cute.arch.shuffle_sync(cur_k, cutlass.Int32(i)))
                    coord_v = (sub, 0, cute.arch.shuffle_sync(cur_v, cutlass.Int32(i)))
                cute.copy(ak, tk_g[None, coord], tk_s[None, (i, 0, st.index)], tma_bar_ptr=kpipe.producer_get_barrier(st))
                cute.copy(av, tv_g[None, coord_v], tv_s[None, (i, 0, st.index)], tma_bar_ptr=vrpipe.producer_get_barrier(st))
            st.advance()
        kpipe.producer_tail(st.clone())
        vrpipe.producer_tail(st)

    @cute.jit
    def tile_pages(self, table, table_v, b, t, lane, kv_len):
        """This lane's K and V page for box ``lane`` of tile ``t``; -1 (a zero-filled TMA box) past the KV length."""
        page_k = cutlass.Int32(-1)
        page_v = cutlass.Int32(-1)
        if cutlass.const_expr(self.page_size > 0):
            row = t * KT + lane * self.box
            if lane < KT // self.box and row < kv_len:
                page_k = cutlass.Int32(table[b, row // self.page_size])
                page_v = cutlass.Int32(table_v[b, row // self.page_size])
        return page_k, page_v

    @cute.jit
    def transpose_v(self, smem, vrpipe, vpipe, part, t0, t1, kv_len, lo_key):
        """Warps 2 and 3: V^T of each raw tile, head columns [64 part, 64 part + 64); rows past the KV length, and under a
        window the rows before ``lo_key`` (the chunk's first visible key, left of every row's window), are zeroed first, so
        a NaN byte there (a recycled page) cannot reach P V as 0 x NaN."""
        lane = cute.arch.lane_idx()
        lane_parts = [fp8_transpose_lane(part * 64 + 32 * blk, lane, KT * 128) for blk in range(2)]
        rst = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
        hst = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
        for t in cutlass.range(t0, t1, unroll=1):
            vrpipe.consumer_wait(rst)
            vpipe.producer_acquire(hst)
            raw = smem.vr.data_ptr() + rst.index * (KT * D)
            live = kv_len - t * KT
            if live < KT:
                # This warp's 64 bytes of each dead row: four 16-byte chunks, SW128 chunk c at (c ^ row % 8) * 16.
                for idx in cutlass.range(lane, (KT - live) * 4, 32, unroll=1):
                    r = live + idx // 4
                    c = part * 4 + idx % 4
                    cute.make_tensor(raw + r * 128 + ((c ^ (r % 8)) * 16), cute.make_layout(16)).fill(0)
                cute.arch.sync_warp()
            if cutlass.const_expr(self.window_left is not None):
                dead = cutlass.min(lo_key - t * KT, KT)
                if dead > 0:
                    for idx in cutlass.range(lane, dead * 4, 32, unroll=1):
                        r = idx // 4
                        c = part * 4 + idx % 4
                        cute.make_tensor(raw + r * 128 + ((c ^ (r % 8)) * 16), cute.make_layout(16)).fill(0)
                    cute.arch.sync_warp()
            src = cutlass.Int32(raw.toint())
            dst = cutlass.Int32((smem.v.data_ptr() + hst.index * (KT * D)).toint())
            for blk in cutlass.range_constexpr(2):
                for kb in cutlass.range_constexpr(KT // 16):
                    transpose_fp8_unit_at(src, dst, kb * 16, lane_parts[blk], dst_slab_bytes=D * 128)
            cute.arch.fence_proxy("async.shared", space="cta")
            vpipe.producer_commit(hst)
            hst.advance()
            vrpipe.consumer_release(rst)
            rst.advance()
        vpipe.producer_tail(hst)

    @cute.jit
    def scores(self, sq, sk, sp, colmax, alpha_s, fin, qk, kpipe, ppipe, scale_log2, t0, t1, kv_len, q_len, row0):
        """WG1: S^T, masks, the column softmax, E4M3 P into the ring; at the end each column's max and row sum."""
        N, G = self.N, self.G
        pdt = cutlass.Float8E4M3FN
        mtid = cute.arch.thread_idx()[0] - 128
        w = mtid // 32
        lane = cute.arch.lane_idx()
        thr = qk.get_slice(mtid)
        ra = qk.make_fragment_A(thr.partition_A(sk))
        rb = qk.make_fragment_B(thr.partition_B(sq))
        s = cute.make_rmem_tensor(thr.partition_shape_C((KT, N)), cutlass.Float32)
        s_mn = cute.make_tensor(s.iterator, _layout_acc_mn(qk, s.layout))
        coords = thr.partition_C(cute.make_identity_tensor((KT, N)))
        c_mn = cute.make_tensor(coords.iterator, _layout_acc_mn(qk, coords.layout))
        ncols = cute.size(s_mn, mode=[1])
        nkeys = cute.size(s_mn, mode=[0])
        mx = cute.make_rmem_tensor(cute.make_layout(ncols), cutlass.Float32)
        den = cute.make_rmem_tensor(cute.make_layout(ncols), cutlass.Float32)
        # Each column's visible keys end at the KV length or, under causal, at its token's diagonal; a window starts them at
        # the diagonal minus window_left.
        windowed = cutlass.const_expr(self.window_left is not None)
        limit = cute.make_rmem_tensor(cute.make_layout(ncols), cutlass.Int32)
        start = cute.make_rmem_tensor(cute.make_layout(ncols), cutlass.Int32)
        for j in cutlass.range_constexpr(ncols):
            mx[j] = -cutlass.Float32.inf
            den[j] = 0.0
            limit[j] = kv_len
            start[j] = 0
            if cutlass.const_expr(self.causal):
                tok = (row0 + c_mn[0, j][1]) // G
                if tok < q_len:
                    diag = tok
                    if cutlass.const_expr(not self.top_left):
                        diag = kv_len - q_len + tok
                    limit[j] = cutlass.min(kv_len, diag + 1)
                    if cutlass.const_expr(windowed):
                        start[j] = diag - self.window_left
        # A tile inside every one of this thread's column ranges needs no per-key mask.
        lim_lo = kv_len
        start_hi = cutlass.Int32(0)
        for j in cutlass.range_constexpr(ncols):
            lim_lo = cutlass.min(lim_lo, limit[j])
            if cutlass.const_expr(windowed):
                start_hi = cutlass.max(start_hi, start[j])
        kst = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
        pst = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.pstages)
        for t in cutlass.range(t0, t1, unroll=1):
            kpipe.consumer_wait(kst)
            cute.nvgpu.warpgroup.fence()
            qk.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
            for kk in cutlass.range_constexpr(cute.size(ra.shape[2])):
                cute.gemm(qk, s, ra[None, None, kk, kst.index], rb[None, None, kk], s)
                qk.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            kpipe.consumer_release(kst)
            kst.advance()
            par = (t - t0) % 2
            base = t * KT
            if tile_needs_mask(base, lim_lo, start_hi, windowed):
                for j in cutlass.range_constexpr(ncols):
                    bound = limit[j] - base
                    low = start[j] - base
                    for i in cutlass.range_constexpr(nkeys):
                        if cutlass.const_expr(windowed):
                            if (c_mn[i, j][0] >= bound) | (c_mn[i, j][0] < low):
                                s_mn[i, j] = -cutlass.Float32.inf
                        elif c_mn[i, j][0] >= bound:
                            s_mn[i, j] = -cutlass.Float32.inf
            for j in cutlass.range_constexpr(ncols):
                m = -cutlass.Float32.inf
                for i in cutlass.range_constexpr(nkeys):
                    m = cute.arch.fmax(m, s_mn[i, j])
                for off in cutlass.range_constexpr(3):
                    m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=4 << off))
                if lane < 4:
                    colmax[c_mn[0, j][1], w, par] = m
            cute.arch.barrier(barrier_id=1, number_of_threads=128)
            ppipe.producer_acquire(pst)
            for j in cutlass.range_constexpr(ncols):
                n = c_mn[0, j][1]
                m_new = cute.arch.fmax(cute.arch.fmax(colmax[n, 0, par], colmax[n, 1, par]), cute.arch.fmax(colmax[n, 2, par], colmax[n, 3, par]))
                m_new = cute.arch.fmax(m_new, mx[j])
                # A column with no visible key so far keeps a finite reference, so exp2 sees -inf, never NaN.
                m_ref = m_new
                if m_new == -cutlass.Float32.inf:
                    m_ref = 0.0
                a = cute.math.exp2((mx[j] - m_ref) * scale_log2, fastmath=True)
                mx[j] = m_new
                acc = den[j] * a
                for i in cutlass.range_constexpr(nkeys):
                    # Centered before scaling: m_ref * scale_log2 alone can be off by more than the bias at large logits.
                    p = cute.math.exp2(cute.math.fma(s_mn[i, j] - m_ref, scale_log2, P_CAST_LOG2), fastmath=True)
                    s_mn[i, j] = p
                    acc += p
                den[j] = acc
                if w == 0 and lane < 4:
                    alpha_s[n, pst.index] = a
            p8 = cute.make_rmem_tensor_like(s, pdt)
            p8.store(s.load().to(pdt))
            p8_mn = cute.make_tensor(p8.iterator, s_mn.layout)
            for j in cutlass.range_constexpr(ncols):
                for i in cutlass.range_constexpr(nkeys):
                    key = c_mn[i, j][0]
                    # The V^T column of this key inside its 16-key block (inverse of fp8_key_of_column).
                    col = (key & ~15) | (4 * ((key & 7) >> 1)) | (key & 1) | (2 * ((key >> 3) & 1))
                    sp[c_mn[i, j][1], col, pst.index] = p8_mn[i, j]
            cute.arch.fence_proxy("async.shared", space="cta")
            ppipe.producer_commit(pst)
            pst.advance()
        for j in cutlass.range_constexpr(ncols):
            l_sum = den[j]
            for off in cutlass.range_constexpr(3):
                l_sum = l_sum + cute.arch.shuffle_sync_bfly(l_sum, offset=4 << off)
            if lane < 4:
                fin[c_mn[0, j][1], w] = l_sum
            if w == 0 and lane < 4:
                fin[c_mn[0, j][1], 4] = mx[j]
        cute.arch.barrier(barrier_id=2, number_of_threads=256)

    @cute.jit
    def values(self, o, lse, sv, sp, alpha_s, fin, pv, vpipe, ppipe, o_gain, scale_log2, scale_o, amax_o, split, kh, b, t0, t1, q_len, row0):
        """WG2: O^T += V^T P^T per tile, then the epilogue (split partials, or the final O with Amax_O and scale_o)."""
        N, G = self.N, self.G
        mtid = cute.arch.thread_idx()[0] - 256
        thr = pv.get_slice(mtid)
        ra = pv.make_fragment_A(thr.partition_A(sv))
        rb = pv.make_fragment_B(thr.partition_B(sp))
        acc = cute.make_rmem_tensor(thr.partition_shape_C((D, N)), cutlass.Float32)
        o_mn = cute.make_tensor(acc.iterator, _layout_acc_mn(pv, acc.layout))
        coords = thr.partition_C(cute.make_identity_tensor((D, N)))
        c_mn = cute.make_tensor(coords.iterator, _layout_acc_mn(pv, coords.layout))
        acc.fill(0.0)
        pv.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
        vst = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
        pst = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.pstages)
        for _ in cutlass.range(t0, t1, unroll=1):
            ppipe.consumer_wait(pst)
            for j in cutlass.range_constexpr(cute.size(o_mn, mode=[1])):
                a = alpha_s[c_mn[0, j][1], pst.index]
                for i in cutlass.range_constexpr(cute.size(o_mn, mode=[0])):
                    o_mn[i, j] = o_mn[i, j] * a
            vpipe.consumer_wait(vst)
            cute.nvgpu.warpgroup.fence()
            for kk in cutlass.range_constexpr(cute.size(ra.shape[2])):
                cute.gemm(pv, acc, ra[None, None, kk, vst.index], rb[None, None, kk, pst.index], acc)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            vpipe.consumer_release(vst)
            vst.advance()
            ppipe.consumer_release(pst)
            pst.advance()
        cute.arch.barrier(barrier_id=2, number_of_threads=256)
        self.epilogue(o, lse, o_mn, c_mn, fin, o_gain, scale_log2, scale_o, amax_o, split, kh, b, q_len, row0, 0, mtid)

    @cute.jit
    def epilogue(self, o, lse, o_mn, oc_mn, fin, o_gain, scale_log2, scale_o, amax_o, split, kh, b, q_len, rbase, nbase, mtid):
        """Normalize the rows ``rbase + n`` held in ``o_mn`` (column n, fin row ``nbase + n``) and write O, Stats and Amax_O."""
        N, G = self.N, self.G
        acc = o_mn
        amax = cutlass.Float32(0.0)
        plane = b + split * self.b
        unsplit = cutlass.const_expr(self.split_kv == 1)
        for j in cutlass.range_constexpr(cute.size(o_mn, mode=[1])):
            n = oc_mn[0, j][1]
            live = (rbase + n < G * self.s_q) & ((rbase + n) // G < q_len)
            l_sum = fin[nbase + n, 0] + fin[nbase + n, 1] + fin[nbase + n, 2] + fin[nbase + n, 3]
            inv = cutlass.Float32(0.0)
            if (l_sum != 0.0) & live:
                # A split leaves the gain to the combine, which applies it after the fold.
                if cutlass.const_expr(unsplit):
                    inv = o_gain / l_sum
                else:
                    inv = cutlass.Float32(1.0) / l_sum
            for i in cutlass.range_constexpr(cute.size(o_mn, mode=[0])):
                val = o_mn[i, j] * inv
                if cutlass.const_expr(unsplit and self.has_amax):
                    if live:
                        amax = cute.arch.fmax(amax, cute.math.abs(val))
                if cutlass.const_expr(unsplit):
                    val = val * scale_o[0]
                o_mn[i, j] = val
        out = cute.make_rmem_tensor_like(acc, o.element_type)
        out.store(acc.load().to(o.element_type))
        out_mn = cute.make_tensor(out.iterator, o_mn.layout)
        for j in cutlass.range_constexpr(cute.size(o_mn, mode=[1])):
            n = oc_mn[0, j][1]
            tok = (rbase + n) // G
            head = kh * G + (rbase + n) % G
            # A split writes its padded query rows too, as empty partials, so the combine's Amax_O never reads them.
            row_ok = rbase + n < G * self.s_q
            if cutlass.const_expr(unsplit):
                row_ok = row_ok & (tok < q_len)
            if row_ok:
                for i in cutlass.range_constexpr(cute.size(o_mn, mode=[0])):
                    o[plane, head, tok, oc_mn[i, j][0]] = out_mn[i, j]
                if cutlass.const_expr(self.writes_lse):
                    if mtid < 4:
                        l_sum = fin[nbase + n, 0] + fin[nbase + n, 1] + fin[nbase + n, 2] + fin[nbase + n, 3]
                        live = (l_sum != 0.0) & (tok < q_len)
                        if cutlass.const_expr(unsplit):
                            # Natural-log Stats, or base-2 when asked.
                            lse2 = -cutlass.Float32.inf
                            if live:
                                lse2 = fin[nbase + n, 4] * scale_log2 + cute.math.log2(l_sum, fastmath=True) - P_CAST_LOG2
                            if cutlass.const_expr(self.stats_log2):
                                lse[plane, head, tok] = lse2
                            else:
                                lse[plane, head, tok] = lse2 * LN_2
                        else:
                            # The combine's raw-max slab: the score scale only ever multiplies a difference of raw maxima
                            # there, so no rounding of a large scaled maximum can swallow log2(l_sum).
                            hi = -cutlass.Float32.inf
                            lo = cutlass.Float32(0.0)
                            if live:
                                hi = fin[nbase + n, 4]
                                lo = cute.math.log2(l_sum, fastmath=True) - P_CAST_LOG2
                            plane_rows = self.b * self.split_kv
                            lse[plane, head, tok] = hi
                            lse[plane + plane_rows, head, tok] = lo
                            lse[plane + 2 * plane_rows, head, tok] = scale_log2
                            lse[plane + 3 * plane_rows, head, tok] = o_gain
        if cutlass.const_expr(unsplit and self.has_amax):
            for off in cutlass.range_constexpr(5):
                amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << off))
            if cute.arch.lane_idx() == 0:
                prims.atomicrmw(prims.AtomicOp.MAX, Pointer(amax_o.iterator.raw_ptr(), dtype=cutlass.Int32), amax.bitcast(cutlass.Int32))

    @cute.jit
    def consume(
        self,
        h,
        sq,
        sk,
        sv,
        sp,
        colmax,
        alpha_s,
        fin,
        qk,
        pv,
        kpipe,
        vpipe,
        o,
        lse,
        o_gain,
        scale_log2,
        scale_o,
        amax_o,
        split,
        kh,
        b,
        t0,
        t1,
        kv_len,
        q_len,
        row0,
    ):
        """Consumer warpgroup ``h`` of two: S^T, masks, the column softmax, P into its own buffer and O^T += V^T P^T for the
        chunk's rows [h Nh, h Nh + Nh), then their epilogue. Shared smem arrays index rows by h Nh + n."""
        Nh, G = self.Nh, self.G
        pdt = cutlass.Float8E4M3FN
        mtid = cute.arch.thread_idx()[0] - 128 - 128 * h
        w = mtid // 32
        lane = cute.arch.lane_idx()
        rbase = row0 + h * Nh
        nbase = h * Nh
        bar_max, bar_p, bar_fin = 1 + h, 3 + h, 5 + h
        thr = qk.get_slice(mtid)
        ra = qk.make_fragment_A(thr.partition_A(sk))
        rb = qk.make_fragment_B(thr.partition_B(sq[None, None, h]))
        s = cute.make_rmem_tensor(thr.partition_shape_C((KT, Nh)), cutlass.Float32)
        s_mn = cute.make_tensor(s.iterator, _layout_acc_mn(qk, s.layout))
        c_mn = cute.make_tensor(
            thr.partition_C(cute.make_identity_tensor((KT, Nh))).iterator, _layout_acc_mn(qk, thr.partition_C(cute.make_identity_tensor((KT, Nh))).layout)
        )
        thv = pv.get_slice(mtid)
        va = pv.make_fragment_A(thv.partition_A(sv))
        vb = pv.make_fragment_B(thv.partition_B(sp[None, None, h]))
        acc = cute.make_rmem_tensor(thv.partition_shape_C((D, Nh)), cutlass.Float32)
        o_mn = cute.make_tensor(acc.iterator, _layout_acc_mn(pv, acc.layout))
        oc_mn = cute.make_tensor(
            thv.partition_C(cute.make_identity_tensor((D, Nh))).iterator, _layout_acc_mn(pv, thv.partition_C(cute.make_identity_tensor((D, Nh))).layout)
        )
        acc.fill(0.0)
        pv.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
        ncols = cute.size(s_mn, mode=[1])
        nkeys = cute.size(s_mn, mode=[0])
        mx = cute.make_rmem_tensor(cute.make_layout(ncols), cutlass.Float32)
        den = cute.make_rmem_tensor(cute.make_layout(ncols), cutlass.Float32)
        windowed = cutlass.const_expr(self.window_left is not None)
        limit = cute.make_rmem_tensor(cute.make_layout(ncols), cutlass.Int32)
        start = cute.make_rmem_tensor(cute.make_layout(ncols), cutlass.Int32)
        for j in cutlass.range_constexpr(ncols):
            mx[j] = -cutlass.Float32.inf
            den[j] = 0.0
            limit[j] = kv_len
            start[j] = 0
            if cutlass.const_expr(self.causal):
                tok = (rbase + c_mn[0, j][1]) // G
                if tok < q_len:
                    diag = tok
                    if cutlass.const_expr(not self.top_left):
                        diag = kv_len - q_len + tok
                    limit[j] = cutlass.min(kv_len, diag + 1)
                    if cutlass.const_expr(windowed):
                        start[j] = diag - self.window_left
        lim_lo = kv_len
        start_hi = cutlass.Int32(0)
        for j in cutlass.range_constexpr(ncols):
            lim_lo = cutlass.min(lim_lo, limit[j])
            if cutlass.const_expr(windowed):
                start_hi = cutlass.max(start_hi, start[j])
        kst = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
        vst = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
        for t in cutlass.range(t0, t1, unroll=1):
            kpipe.consumer_wait(kst)
            cute.nvgpu.warpgroup.fence()
            qk.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
            for kk in cutlass.range_constexpr(cute.size(ra.shape[2])):
                cute.gemm(qk, s, ra[None, None, kk, kst.index], rb[None, None, kk], s)
                qk.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            kpipe.consumer_release(kst)
            kst.advance()
            par = (t - t0) % 2
            base = t * KT
            if tile_needs_mask(base, lim_lo, start_hi, windowed):
                for j in cutlass.range_constexpr(ncols):
                    bound = limit[j] - base
                    low = start[j] - base
                    for i in cutlass.range_constexpr(nkeys):
                        if cutlass.const_expr(windowed):
                            if (c_mn[i, j][0] >= bound) | (c_mn[i, j][0] < low):
                                s_mn[i, j] = -cutlass.Float32.inf
                        elif c_mn[i, j][0] >= bound:
                            s_mn[i, j] = -cutlass.Float32.inf
            for j in cutlass.range_constexpr(ncols):
                m = -cutlass.Float32.inf
                for i in cutlass.range_constexpr(nkeys):
                    m = cute.arch.fmax(m, s_mn[i, j])
                for off in cutlass.range_constexpr(3):
                    m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=4 << off))
                if lane < 4:
                    colmax[nbase + c_mn[0, j][1], w, par] = m
            cute.arch.barrier(barrier_id=bar_max, number_of_threads=128)
            for j in cutlass.range_constexpr(ncols):
                n = nbase + c_mn[0, j][1]
                m_new = cute.arch.fmax(cute.arch.fmax(colmax[n, 0, par], colmax[n, 1, par]), cute.arch.fmax(colmax[n, 2, par], colmax[n, 3, par]))
                m_new = cute.arch.fmax(m_new, mx[j])
                m_ref = m_new
                if m_new == -cutlass.Float32.inf:
                    m_ref = 0.0
                a = cute.math.exp2((mx[j] - m_ref) * scale_log2, fastmath=True)
                mx[j] = m_new
                accum = den[j] * a
                for i in cutlass.range_constexpr(nkeys):
                    p = cute.math.exp2(cute.math.fma(s_mn[i, j] - m_ref, scale_log2, P_CAST_LOG2), fastmath=True)
                    s_mn[i, j] = p
                    accum += p
                den[j] = accum
                if w == 0 and lane < 4:
                    alpha_s[n, 0] = a
            p8 = cute.make_rmem_tensor_like(s, pdt)
            p8.store(s.load().to(pdt))
            p8_mn = cute.make_tensor(p8.iterator, s_mn.layout)
            for j in cutlass.range_constexpr(ncols):
                for i in cutlass.range_constexpr(nkeys):
                    key = c_mn[i, j][0]
                    col = (key & ~15) | (4 * ((key & 7) >> 1)) | (key & 1) | (2 * ((key >> 3) & 1))
                    sp[c_mn[i, j][1], col, h] = p8_mn[i, j]
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=bar_p, number_of_threads=128)
            for j in cutlass.range_constexpr(cute.size(o_mn, mode=[1])):
                a = alpha_s[nbase + oc_mn[0, j][1], 0]
                for i in cutlass.range_constexpr(cute.size(o_mn, mode=[0])):
                    o_mn[i, j] = o_mn[i, j] * a
            vpipe.consumer_wait(vst)
            cute.nvgpu.warpgroup.fence()
            for kk in cutlass.range_constexpr(cute.size(va.shape[2])):
                cute.gemm(pv, acc, va[None, None, kk, vst.index], vb[None, None, kk], acc)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            vpipe.consumer_release(vst)
            vst.advance()
        for j in cutlass.range_constexpr(ncols):
            l_sum = den[j]
            for off in cutlass.range_constexpr(3):
                l_sum = l_sum + cute.arch.shuffle_sync_bfly(l_sum, offset=4 << off)
            if lane < 4:
                fin[nbase + c_mn[0, j][1], w] = l_sum
            if w == 0 and lane < 4:
                fin[nbase + c_mn[0, j][1], 4] = mx[j]
        cute.arch.barrier(barrier_id=bar_fin, number_of_threads=128)
        self.epilogue(o, lse, o_mn, oc_mn, fin, o_gain, scale_log2, scale_o, amax_o, split, kh, b, q_len, rbase, nbase, mtid)


def _layout_acc_mn(tiled_mma, layout):
    from cudnn.block_sparse_attention.csrc.fwd.sm90_blk64.bsa_fwd_sm90 import layout_acc_mn

    return layout_acc_mn(tiled_mma, layout)


def compile(  # noqa: A001
    b: int,
    h_q: int,
    h_kv: int,
    s_q: int,
    s_kv: int,
    q_stride: tuple[int, int, int, int],
    k_stride: tuple[int, int, int, int],
    v_stride: tuple[int, int, int, int],
    o_stride: tuple[int, int, int, int],
    lse_stride: Optional[tuple[int, int, int]] = None,
    *,
    target: str = "sm_90a",
    d_qk: int = 128,
    d_v: int = 128,
) -> Callable:
    """Compile one declared decode problem; the result exposes ``prepared_host.host_fp8``'s pointer ABI."""
    if (int(d_qk), int(d_v)) != (D, D):
        raise ValueError(f"sdpa_fwd_sm90_decode_fp8: serves D_QK = D_V = {D}; got {d_qk}/{d_v}")
    return _compile(b, h_q, h_kv, s_q, s_kv, q_stride, k_stride, v_stride, o_stride, lse_stride, target=target, d_qk=int(d_qk), d_v=int(d_v))


# No argument-only lru_cache here: compiled_cache keys reuse by device and records the entry each graph build serializes.
def _compile(b, h_q, h_kv, s_q, s_kv, q_stride, k_stride, v_stride, o_stride, lse_stride, *, target, d_qk, d_v):
    _cache_key = _template_key(globals(), locals(), "compile")
    kernel = SM90DecodeFp8(
        (b, h_q, h_kv, s_q, s_kv),
        page_size=PARAMS.page_size,
        split_kv=PARAMS.split_kv,
        causal=PARAMS.causal,
        top_left=PARAMS.bottom_right is False,
        window_left=PARAMS.window_left,
        seq_q_lens_present=PARAMS.seq_q_lens_present,
        seq_kv_lens_present=PARAMS.seq_kv_lens_present,
        has_lse=PARAMS.has_lse,
        stats_log2=PARAMS.stats_log2,
        has_amax=PARAMS.has_amax,
    )
    return compile_host(
        kernel,
        STORAGE_DTYPE,
        d_qk,
        d_v,
        PARAMS.has_lse or PARAMS.split_kv > 1,
        False,
        _cache_key,
        target,
        kv_dtype=STORAGE_DTYPE,
        fp8_out=PARTIAL_DTYPE if PARAMS.split_kv > 1 else OUT_DTYPE,
        has_amax=PARAMS.has_amax,
    )


SM90DecodeFp8.kernel.set_name_prefix("cudnn_sdpa_fwd_sm90_decode_fp8")
