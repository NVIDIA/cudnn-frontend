# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SM100 split decode tiles (D256 swap-AB; D128 single-Q, D128 half swap-AB and the FP8 swap-AB tile at D128 and D256 through the
graph API) reducing their partials inside the launch (``CLUSTER_K_REDUCE``).

Forward only; a paged cache with per-batch lengths unless a cell says otherwise. Every cell runs the two-launch form and the
in-launch form of the same split on the same inputs and compares raw bytes, beside an independent float64 reference. The
module has no ``test_`` prefix: ``test_sdpa_fwd_decode_d256_sm100.py`` exposes it through a guarded class.
"""

import math

import pytest
import torch

from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot

D = 256
H, KH = 24, 4
# A partial the reduction reads but no chunk wrote would be a finite, dominant term: 3e30 as Stats, 3e30 as O.
WS_POISON = 3.0e30
O_ATOL = {torch.float16: 2e-2, torch.bfloat16: 5e-2}
LSE_ATOL = 5e-3


# The D128 half tiles' in-launch reduction also runs on cc 10.3 (GB300).
D128_CCS = ((10, 0), (10, 3))


def _device(ccs=((10, 0),)):
    """Skip unless the device is one of ``ccs``, the compute capabilities the tested tile's in-launch reduction is verified on."""
    from frost_test_utils import _dsl_installed

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ccs:
        pytest.skip(f"the in-launch reduction of this tile is verified on compute capability {ccs}")
    if not _dsl_installed():
        pytest.skip("requires a supported CuTe DSL")


class Runner:
    """One declaration (dtype, heads, head width, tokens, declared cache, page, split, packing, mask) over a library of
    sequences.

    A batch is an ordered list of sequence ids; a sequence keeps its Q rows, K/V rows and lengths in every batch, while its
    pages land on other pool pages. ``run(order, reduce)`` executes the standalone adapter and returns the whole O and Stats
    storage (the declared rows and a sentinel margin) plus the workspace. ``page=0`` is a dense cache; ``kv_lens=False`` /
    ``q_lens_present=False`` drop the length operands (every sequence then has the declared lengths); ``causal`` is False,
    True (bottom-right) or ``"top-left"``; ``window_left`` keeps the keys ``[q - W, q]`` of the diagonal.
    """

    def __init__(
        self,
        *,
        dtype=torch.bfloat16,
        s_q=1,
        declared=2048,
        page=64,
        split=8,
        pack=True,
        causal=False,
        stats=True,
        lens=(2048,),
        q_lens=None,
        seed=0,
        margin=1,
        o_offset=0,
        heads=(H, KH),
        d=D,
        window_left=None,
        kv_lens=True,
        q_lens_present=True,
    ):
        self.dtype, self.s_q, self.declared, self.page, self.split, self.pack, self.causal, self.stats = dtype, s_q, declared, page, split, pack, causal, stats
        (self.h, self.kh), self.d, self.window_left, self.kv_lens, self.q_lens_present = heads, d, window_left, kv_lens, q_lens_present
        self.g = self.h // self.kh
        # margin: token rows of NaN storage behind the declared ones; o_offset: elements the O storage starts past an aligned base.
        self.margin, self.o_offset = margin, o_offset
        self.lens = list(lens)
        self.q_lens = list(q_lens) if q_lens is not None else [s_q] * len(self.lens)
        assert kv_lens or all(length == declared for length in self.lens), "without KV lengths every cache is the declared one"
        assert q_lens_present or all(length == s_q for length in self.q_lens), "without Q lengths every row is live"
        self.pages = -(-declared // page) if page else 0
        rows = self.pages * page if page else declared
        rng = torch.Generator().manual_seed(seed)
        n = len(self.lens)
        self.q = torch.randn(n, s_q, self.h, d, generator=rng).to(dtype)
        self.k = torch.randn(n, rows, self.kh, d, generator=rng).to(dtype)
        self.v = torch.randn(n, rows, self.kh, d, generator=rng).to(dtype)
        self.seed = seed
        self._plans = {}
        # The reference's score and output factors (a quantized subclass's descales and output scale).
        self.score_scale, self.out_scale = 1.0, 1.0

    def batch(self, order):
        b, dev = len(order), "cuda"
        h, kh, d = self.h, self.kh, self.d
        dv = self.v.shape[-1]
        index = torch.tensor(order)
        rng = torch.Generator().manual_seed(self.seed * 7919 + b * 31 + sum((i + 1) * s for i, s in enumerate(order)) % 104729)
        table = None
        if self.page:
            pool = b * self.pages + 3
            table = torch.randperm(pool, generator=rng)[: b * self.pages].view(b, self.pages).int()
            k_store = torch.zeros(pool, kh, self.page, d, dtype=self.dtype)
            v_store = torch.zeros(pool, kh, self.page, dv, dtype=self.dtype)
            k_seq = self.k.index_select(0, index).view(b * self.pages, self.page, kh, d).permute(0, 2, 1, 3)
            v_seq = self.v.index_select(0, index).view(b * self.pages, self.page, kh, dv).permute(0, 2, 1, 3)
            k_store[table.view(-1).long()] = k_seq
            v_store[table.view(-1).long()] = v_seq
            k_dev, v_dev, table = k_store.to(dev), v_store.to(dev), table.to(dev)
        else:
            # a dense cache: BHSD strides over BSHD storage, like Q
            k_dev = self.k.index_select(0, index).to(dev).transpose(1, 2)
            v_dev = self.v.index_select(0, index).to(dev).transpose(1, 2)
        # O and Stats sit inside larger NaN-filled storage: the token rows past the declared ones must stay untouched.
        rows = self.s_q + self.margin
        o_flat = torch.full((b * rows * h * dv + 8,), float("nan"), dtype=self.dtype, device=dev)
        o_store = o_flat[self.o_offset : self.o_offset + b * rows * h * dv].view(b, rows, h, dv)
        lse_store = torch.full((b, h, rows), float("nan"), device=dev)
        return dict(
            order=list(order),
            q=self.q.index_select(0, index).to(dev).transpose(1, 2),  # BHSD strides over BSHD storage
            k=k_dev,
            v=v_dev,
            table=table,
            kl=torch.tensor([self.lens[s] for s in order], dtype=torch.int32, device=dev),
            ql=torch.tensor([self.q_lens[s] for s in order], dtype=torch.int32, device=dev),
            o_store=o_store,
            lse_store=lse_store,
            o=o_store[:, : self.s_q].transpose(1, 2),
            lse=lse_store[:, :, : self.s_q],
        )

    def plan(self, t, reduce):
        from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

        key = (len(t["order"]), bool(reduce))
        if key not in self._plans:
            api = SdpaFwdDslSm100(
                t["q"],
                t["k"],
                t["v"],
                t["o"],
                t["lse"] if self.stats else None,
                is_causal=bool(self.causal),
                causal_bottom_right=self.causal is True,
                window_size_left=self.window_left,
                seq_q_lens_present=self.q_lens_present,
                seq_kv_lens_present=self.kv_lens,
                **(dict(paged_page_size=self.page, paged_max_seq_len_kv=self.declared, paged_table_stride=t["table"].stride()) if self.page else {}),
                split_kv=self.split,
                pack_gqa=self.pack,
                **({"cluster_reduce": True} if reduce else {}),
            )
            api.check_support()
            api.compile()
            assert api._k_mod.__file__.endswith("sm100/d256_f16_swap_ab/kernel.py") and api._k_mod.N_Q == 16
            assert api._dense_spec.fused_split == bool(reduce)
            assert (api._dense_spec.combine.fn is None) == bool(reduce)
            self._plans[key] = api
        return self._plans[key]

    def workspace(self, api):
        words = -(-max(api.scratch_workspace_bytes(), 16) // 4)
        return torch.full((words,), WS_POISON, device="cuda")

    def launch(self, t, api, ws):
        api.execute(
            t["q"],
            t["k"],
            t["v"],
            t["o"],
            lse_tensor=t["lse"] if self.stats else None,
            **({"seq_kv_lens": t["kl"]} if self.kv_lens else {}),
            **({"seq_q_lens": t["ql"]} if self.q_lens_present else {}),
            **({"block_table": t["table"]} if self.page else {}),
            workspace=ws,
        )

    def run(self, order, reduce, ws=None, t=None):
        t = self.batch(order) if t is None else t
        api = self.plan(t, reduce)
        ws = self.workspace(api) if ws is None else ws
        t["o_store"].fill_(float("nan"))
        t["lse_store"].fill_(float("nan"))
        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")  # lengths and tables are read on the device
        try:
            self.launch(t, api, ws)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        torch.cuda.synchronize()
        return t, api, ws

    def reference(self, t):
        """float64 O [b, s_q, h, d] and natural-log Stats [b, h, s_q] under the declaration's own mask and lengths."""
        b = len(t["order"])
        o = torch.zeros(b, self.s_q, self.h, self.v.shape[-1], dtype=torch.float64)
        lse = torch.full((b, self.h, self.s_q), -math.inf, dtype=torch.float64)
        for row, s in enumerate(t["order"]):
            nk, nq = self.lens[s], min(self.q_lens[s], self.s_q)
            if nk == 0 or nq == 0:
                continue
            q = self.q[s].double()  # [s_q, H, D]
            k = self.k[s, :nk].double().repeat_interleave(self.g, dim=1)  # [nk, h, d]
            v = self.v[s, :nk].double().repeat_interleave(self.g, dim=1)
            scores = torch.einsum("qhd,khd->hqk", q, k) * self.score_scale / math.sqrt(self.d)
            key = torch.arange(nk).view(1, 1, nk)
            tok = torch.arange(self.s_q).view(1, self.s_q, 1)
            diagonal = tok + (nk - nq if self.causal is True else 0)  # bottom-right: the last live row sees every key
            if self.causal:
                scores = scores.masked_fill(key > diagonal, -math.inf)
            if self.window_left is not None:
                scores = scores.masked_fill(key < diagonal - self.window_left, -math.inf)
            row_lse = torch.logsumexp(scores, -1)  # [H, s_q]
            dead = torch.isinf(row_lse)
            p = torch.where(dead.unsqueeze(-1), torch.zeros_like(scores), torch.softmax(scores, -1))
            out = torch.einsum("hqk,khd->qhd", torch.nan_to_num(p), v) * self.out_scale
            out[nq:] = 0
            row_lse[:, nq:] = -math.inf
            o[row], lse[row] = out, row_lse
        return o, lse

    def check(self, t, label=""):
        """The declared rows against the reference; dead rows exactly 0 / -inf; the storage outside the graph untouched."""
        ref_o, ref_lse = self.reference(t)
        got = t["o_store"][:, : self.s_q].cpu().double()
        assert torch.isfinite(got).all(), f"{label}: non-finite O"
        torch.testing.assert_close(got, ref_o, atol=getattr(self, "o_atol", None) or O_ATOL[self.dtype], rtol=0, msg=lambda m: f"{label}: {m}")
        dead = torch.isinf(ref_lse)  # [b, H, s_q]
        if dead.any():
            assert got.transpose(1, 2)[dead].abs().max().item() == 0.0, f"{label}: a row without keys must store O = 0"
        assert torch.isnan(t["o_store"][:, self.s_q :]).all(), f"{label}: O storage past the declared tokens was written"
        if not self.stats:
            assert torch.isnan(t["lse_store"]).all(), f"{label}: Stats storage written without a Stats output"
            return dict(o=t["o_store"][:, : self.s_q])
        got_lse = t["lse_store"][:, :, : self.s_q].cpu().double()
        torch.testing.assert_close(got_lse[~dead], ref_lse[~dead], atol=LSE_ATOL, rtol=0, msg=lambda m: f"{label}: {m}")
        if dead.any():
            assert (got_lse[dead] == -math.inf).all(), f"{label}: a row without keys must store Stats = -inf"
        assert torch.isnan(t["lse_store"][:, :, self.s_q :]).all(), f"{label}: Stats storage past the declared tokens was written"
        return dict(o=t["o_store"][:, : self.s_q], lse=t["lse_store"][:, :, : self.s_q])

    def slabs(self, api, ws, b):
        """The partial O and Stats slabs of a workspace, as (splits, b, ...) views."""
        combine = api._dense_spec.combine
        n_o, n_lse = self.split * b * self.s_q * self.h * self.d, self.split * b * self.h * self.s_q
        assert combine.lse_offset % 4 == 0 and combine.lse_offset >= 4 * n_o
        o = ws[:n_o].view(self.split, b, self.s_q, self.h, self.d)
        lse = ws[combine.lse_offset // 4 : combine.lse_offset // 4 + n_lse].view(self.split, b, self.h, self.s_q)
        return o, lse

    def separate_combine(self, two_launch_api, o_partial, lse_partial, b):
        """The two-launch plan's own reduction entry over given partial slabs, into fresh final buffers."""
        o = torch.full((b, self.s_q, self.h, self.d), float("nan"), dtype=self.dtype, device="cuda")
        lse = torch.full((b, self.h, self.s_q), float("nan"), device="cuda")
        stream = torch.cuda.current_stream().cuda_stream
        final_lse, lse_strides = (lse.data_ptr(), lse.stride()) if self.stats else (None, (0, 0, 0))
        two_launch_api._dense_spec.combine.fn(
            o_partial.data_ptr(), lse_partial.data_ptr(), o.data_ptr(), final_lse, (b, self.h, self.s_q, self.d), self.split, o.stride(), lse_strides, stream
        )
        torch.cuda.synchronize()
        return o, lse


def _same_bytes(a, b):
    return bool(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


def _compare_forms(runner, order, *, reordered_control=False):
    """Both forms on one batch: each against the reference, then raw bytes of O, Stats and the partial slabs, and the
    separate reduction over the slab the in-launch form left. Returns the number of compared O elements."""
    b = len(order)
    t2, api2, ws2 = runner.run(order, reduce=False)
    two = snapshot(runner.check(t2, "two-launch"))
    slab_o2, slab_lse2 = (x.clone() for x in runner.slabs(api2, ws2, b))
    t1, api1, ws1 = runner.run(order, reduce=True)
    one = snapshot(runner.check(t1, "in-launch"))
    assert_bitwise(one, two, "in-launch reduction against the two-launch form")
    slab_o1, slab_lse1 = runner.slabs(api1, ws1, b)
    assert _same_bytes(slab_o1, slab_o2) and _same_bytes(slab_lse1, slab_lse2), "the partial slabs of the two forms differ"
    o_sep, lse_sep = runner.separate_combine(api2, slab_o1.contiguous(), slab_lse1.contiguous(), b)
    assert _same_bytes(o_sep, t1["o_store"][:, : runner.s_q]), "the separate reduction over the in-launch slab differs from the in-launch output"
    if runner.stats:
        assert _same_bytes(lse_sep, t1["lse_store"][:, :, : runner.s_q]), "the separate reduction's Stats differ from the in-launch Stats"
    if reordered_control:
        # The control: the same partials in another split order must NOT reproduce the bytes (three or more comparable
        # chunks), or the byte cells above could not see a reduction in another order.
        o_rev, _ = runner.separate_combine(api2, slab_o1.flip(0).contiguous(), slab_lse1.flip(0).contiguous(), b)
        assert not _same_bytes(o_rev, o_sep), "a reduction in the reverse split order reproduced every byte: the byte cells have no power"
    return b * runner.s_q * runner.h * runner.d


# name -> Runner keyword arguments. Lengths are per sequence; "declared" is the cache length the plan is compiled for.
CELLS = {
    # packed 1 and 2 tokens (the first plan of the class)
    "bf16-q1-p-s8-full": dict(s_q=1, split=8, lens=(2048, 1920)),
    "bf16-q1-p-s4-declared1536": dict(s_q=1, split=4, declared=1536, lens=(1536, 1000)),
    "bf16-q1-p-s2-ragged": dict(s_q=1, split=2, lens=(2048, 129, 0, 1)),
    "bf16-q2-p-s8-causal": dict(s_q=2, split=8, causal=True, lens=(2048, 1027), q_lens=(2, 1)),
    "f16-q2-p-s4-causal": dict(dtype=torch.float16, s_q=2, split=4, causal=True, lens=(2048, 513)),
    # fewer live tiles than chunks, one key, an empty sequence, tile and page edges under one long declaration
    "bf16-q1-p-s8-short-live": dict(s_q=1, split=8, lens=(0, 1, 64, 127, 128, 129, 1000, 2048)),
    "bf16-q1-p-s8-declared512": dict(s_q=1, split=8, declared=512, lens=(512, 300, 1)),  # more chunks than declared tiles
    # ring depth and beyond: 1 .. 5 tiles per chunk
    "bf16-q1-p-s4-ring": dict(s_q=1, split=4, declared=2560, lens=(512, 1024, 1536, 2048, 2560)),
    # pages 16 and 32, lengths that end inside a page and inside a tile
    "bf16-q1-p-s8-page16": dict(s_q=1, split=8, page=16, lens=(2048, 1010)),
    "f16-q1-p-s8-page32": dict(dtype=torch.float16, s_q=1, split=8, page=32, lens=(2048, 1000, 100)),
    # unpacked 3 .. 8 tokens (the decode tile's plan of a multi-token step), bottom-right causal
    "bf16-q3-u-s4-causal": dict(s_q=3, split=4, pack=False, causal=True, lens=(2048, 700)),
    "bf16-q6-u-s4-causal": dict(s_q=6, split=4, pack=False, causal=True, lens=(2048, 1536, 5), q_lens=(6, 6, 6)),
    "f16-q4-u-s2-causal": dict(dtype=torch.float16, s_q=4, split=2, pack=False, causal=True, lens=(2048, 3)),
    "bf16-q8-u-s8-trim": dict(s_q=8, split=8, pack=False, causal=True, lens=(2048, 2048), q_lens=(8, 5)),
    # O storage that is not 8-byte addressable takes the element store in both forms
    "bf16-q1-p-s8-odd-output": dict(s_q=1, split=8, lens=(2048, 77), o_offset=1),
    "f16-q6-u-s4-odd-output": dict(dtype=torch.float16, s_q=6, split=4, pack=False, causal=True, lens=(1536,), o_offset=3),
    # without a Stats output the reduction still runs on the partial Stats
    "bf16-q1-p-s8-nostats": dict(s_q=1, split=8, stats=False, lens=(2048, 600)),
    "bf16-q6-u-s4-nostats": dict(s_q=6, split=4, pack=False, causal=True, stats=False, lens=(1536,)),
    # one user: a full cache, short live caches under the long declaration (seven of eight chunks empty), six tokens with Stats
    "bf16-q1-p-s8-one-user": dict(s_q=1, split=8, lens=(2048,)),
    "bf16-q1-p-s8-one-user-live128": dict(s_q=1, split=8, lens=(128,)),
    "bf16-q1-p-s8-one-user-live1024": dict(s_q=1, split=8, lens=(1024,)),
    "bf16-q6-u-s4-one-user": dict(s_q=6, split=4, pack=False, causal=True, lens=(2048,)),
    # other head ratios: 8, 12 and 16 packed rows in one tile, with and without the length operands
    "bf16-h8x1-q1-p-s8": dict(heads=(8, 1), s_q=1, split=8, lens=(2048, 700)),
    "bf16-h16x4-q3-p-s8-causal": dict(heads=(16, 4), s_q=3, split=8, causal=True, lens=(2048, 5)),
    "bf16-h32x8-q4-p-s8-causal": dict(heads=(32, 8), s_q=4, split=8, causal=True, lens=(2048, 1027), q_lens=(4, 3)),
    "bf16-h32x2-q1-p-s4-no-q-lens": dict(heads=(32, 2), s_q=1, split=4, declared=1536, lens=(1536, 100), q_lens_present=False),
    # head widths below the 256 envelope (whole warps: multiples of 32)
    "bf16-d224-q1-p-s8": dict(d=224, s_q=1, split=8, lens=(2048, 333)),
    "f16-d192-q2-p-s4-causal": dict(dtype=torch.float16, d=192, s_q=2, split=4, causal=True, lens=(2048, 513)),
    # every other split count of the form
    "bf16-q1-p-s3": dict(s_q=1, split=3, declared=1536, lens=(1536, 400)),
    "bf16-q1-p-s5": dict(s_q=1, split=5, declared=2560, lens=(2560, 1300)),
    "bf16-q2-p-s6-causal": dict(s_q=2, split=6, causal=True, declared=1536, lens=(1536, 769)),
    "bf16-q1-p-s7": dict(s_q=1, split=7, lens=(2048, 2047)),
    # a dense cache (a split serves it without length operands); the top-left causal mask; a sliding window on the bottom-right diagonal
    "bf16-q1-p-s8-dense": dict(s_q=1, split=8, page=0, kv_lens=False, q_lens_present=False, lens=(2048, 2048)),
    "bf16-q2-u-s2-dense-causal": dict(s_q=2, split=2, page=0, pack=False, causal=True, kv_lens=False, q_lens_present=False, lens=(2048, 2048)),
    "bf16-q2-p-s4-causal-top-left": dict(s_q=2, split=4, causal="top-left", lens=(2048, 700)),
    "bf16-q1-p-s8-window": dict(s_q=1, split=8, causal=True, window_left=300, lens=(2048, 700, 100)),
    # past the lean small group: the 16-split group of a non-portable cluster
    "bf16-q1-p-s16": dict(s_q=1, split=16, declared=4096, lens=(4096, 2047)),
    "bf16-q2-p-s12-causal": dict(s_q=2, split=12, causal=True, declared=3072, lens=(3072, 1027), q_lens=(2, 1)),
    "bf16-q1-p-s16-short-live": dict(s_q=1, split=16, declared=4096, lens=(0, 1, 129, 1000, 4096)),
}


@pytest.mark.parametrize("name", sorted(CELLS))
def test_reduction_matches_reference_and_two_launch_bytes(name):
    _device()
    runner = Runner(seed=sorted(CELLS).index(name) + 1, **CELLS[name])
    _compare_forms(runner, list(range(len(runner.lens))))


@pytest.mark.parametrize(
    "dtype,users,splits,needed,unpacked_tokens",
    [(torch.bfloat16, 64, (4, 8, 8), 2_000_000, 0), (torch.float16, 24, (8,), 250_000, 0), (torch.bfloat16, 24, (4, 8), 1_500_000, 6)],
    ids=["bf16", "f16", "bf16-unpacked"],
)
def test_byte_identity_element_budget(dtype, users, splits, needed, unpacked_tokens):
    """A one-ulp fp32 difference reaches a stored half element with probability about 2^-16 (bf16) or 2^-13 (f16), so byte
    identity is asserted over enough elements to see one: full caches, random scores (every chunk carries comparable weight),
    4 and 8 chunks, with the reverse-order control. Packed two-token units, and unpacked six-token units of the same budget."""
    _device()
    compared = 0
    for i, split in enumerate(splits):
        shape = dict(s_q=unpacked_tokens, pack=False) if unpacked_tokens else dict(s_q=2)
        runner = Runner(dtype=dtype, split=split, causal=True, lens=[2048] * users, seed=100 + i, **shape)
        compared += _compare_forms(runner, list(range(users)), reordered_control=True)
    # every compared element was asserted byte-equal by _compare_forms above
    print(f"byte identity of the in-launch reduction: {compared} {str(dtype).split('.')[-1]} O elements compared and equal")
    assert compared >= needed


def test_two_chunks_follow_the_split_order():
    """Two chunks are reduced in split order like every other count, and their byte comparison takes that order too. The
    separate pass accumulates ``acc + w * v`` from zero as a fused multiply-add: the first chunk's product is rounded before
    the second is added, the second is not. Exchanging two chunks therefore keeps the Stats (their denominator is one FP32
    addition of the two weights) and moves a stored O element now and then: about two in a hundred thousand BF16 elements
    with random scores, mostly by one unit of the last place. Whether a small batch holds such an element follows the low
    bits of the host's normal draw, which differ between hosts, so "the reverse order reproduces O" is no assertion. The
    cell compares both forms and the separate pass in split order, over a full-cache batch large enough to hold moved
    elements on about every draw (an exchanged order in either form would then move a stored byte), asserts the Stats of
    the reverse order, and prints how many O elements that order moves. The element budget counts 4 and 8 chunks only."""
    _device()
    users = 32
    runner = Runner(s_q=2, split=2, causal=True, lens=[2048] * users, seed=7)
    order = list(range(users))
    compared = _compare_forms(runner, order)
    t, api, ws = runner.run(order, reduce=True)
    slab_o, slab_lse = runner.slabs(api, ws, users)
    o_rev, lse_rev = runner.separate_combine(runner.plan(t, False), slab_o.flip(0).contiguous(), slab_lse.flip(0).contiguous(), users)
    assert _same_bytes(lse_rev, t["lse_store"][:, :, : runner.s_q]), "two weights add to one denominator in either order: the Stats of the reverse order moved"
    moved = int((o_rev.view(torch.int16) != t["o_store"][:, : runner.s_q].contiguous().view(torch.int16)).sum())
    print(f"two chunks: {compared} bfloat16 O elements compared and equal in split order; the reverse order moves {moved} of them")


@pytest.mark.parametrize("reduce", [False, True], ids=["two-launch", "in-launch"])
def test_stale_partials_are_never_read(reduce):
    """A long launch followed by a short one on the SAME workspace, not re-poisoned: the short launch's chunks past the live
    tiles must rewrite their partials, or the reduction would read the previous launch's finite ones."""
    _device()
    long_lens, short_lens = (2048, 2048, 2048), (1, 100, 0)
    full = Runner(s_q=1, split=8, lens=long_lens, seed=31)
    short = Runner(s_q=1, split=8, lens=short_lens, seed=31)  # the same sequences, shorter live caches
    t, api, ws = full.run([0, 1, 2], reduce)
    full.check(t, "long")
    short._plans = full._plans  # one compiled plan, one workspace
    t, _, _ = short.run([0, 1, 2], reduce, ws=ws)
    reused = snapshot(short.check(t, "short on the used workspace"))
    t, _, _ = short.run([0, 1, 2], reduce)
    assert_bitwise(snapshot(short.check(t, "short on a fresh workspace")), reused, "a reused workspace changed the result")


@pytest.mark.parametrize("reduce", [False, True], ids=["two-launch", "in-launch"])
@pytest.mark.parametrize("pack,s_q,split", [(True, 2, 8), (False, 6, 4)], ids=["packed-q2-split8", "unpacked-q6-split4"])
def test_batch_invariance(reduce, pack, s_q, split):
    """A sequence alone, among 8 and among 64, reordered, duplicated and with other neighbours: its O and Stats bytes do not
    move at a fixed split."""
    _device()
    lens = [2048, 1000, 0, 129, 1536, 64, 2047, 1]
    runner = Runner(s_q=s_q, split=split, pack=pack, causal=True, lens=lens, seed=53)
    t, _, _ = runner.run([0], reduce)
    target = snapshot(runner.check(t, "alone"))
    orders = ([0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0], [3, 0, 0, 5], [1, 4] * 16 + [0] + [6, 2] * 15 + [0], [0] + [7] * 63)
    for order in orders:
        t, _, _ = runner.run(order, reduce)
        actual = snapshot(runner.check(t, f"batch of {len(order)}"))
        for row, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise({name: actual[name][row : row + 1] for name in target}, target, f"sequence 0 at row {row} of {len(order)}")


@pytest.mark.parametrize(
    "name,kwargs",
    [("bf16-packed-split8", dict(s_q=2, split=8, causal=True)), ("f16-unpacked-split4", dict(dtype=torch.float16, s_q=6, split=4, pack=False, causal=True))],
)
def test_replay_capture_and_golden(name, kwargs):
    """Fresh-buffer replay, a retained CUDA graph against eager execution, changed inputs under the retained graph, and one
    golden per path that BOTH forms must reproduce (compared last: a runtime without a recorded golden skips there)."""
    _device()
    runner = Runner(lens=(2048, 1027, 0), seed=11, **kwargs)
    order = [0, 1, 2]
    results = {}
    for reduce in (False, True):
        results[reduce] = assert_replays(lambda: runner.check(runner.run(order, reduce)[0]), repeats=8)
    assert_bitwise(results[True], results[False], "in-launch reduction against the two-launch form")
    inputs = dict(q=runner.q.clone(), k=runner.k, v=runner.v)
    # a retained graph of the in-launch form: replay equals eager, and follows changed lengths and data
    t = runner.batch(order)
    api = runner.plan(t, True)
    ws = runner.workspace(api)
    runner.launch(t, api, ws)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner.launch(t, api, ws)
    try:
        t["o_store"].fill_(float("nan"))
        t["lse_store"].fill_(float("nan"))
        ws.fill_(WS_POISON)
        graph.replay()
        torch.cuda.synchronize()
        assert_bitwise(snapshot(runner.check(t, "retained replay")), results[True], "retained replay against eager")
        runner.lens = [129, 2048, 700]
        t["kl"].copy_(torch.tensor(runner.lens, dtype=torch.int32))
        t["q"].mul_(0.5)
        runner.q = runner.q * 0.5
        graph.replay()
        torch.cuda.synchronize()
        runner.check(t, "retained replay with changed lengths and queries")
    finally:
        torch.cuda.synchronize()
        graph.reset()
    # One golden per path: the two forms are byte-equal above, so both reproduce it.
    assert_golden(f"sdpa-decode-d256-swap-ab-{name}", inputs, results[True])


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("gpu_exclusive")
def test_warm_refill_stress():
    """The tile's ring, P slots and max slots are refilled inside one launch (ten key tiles per chunk); the in-launch form is
    a new rendering of that mainloop, so it is stressed warm behind the control of its cluster size."""
    from warm_stress import StressCase, assert_warm_stress, stress_validation

    _device()
    split, users = 2, 9
    runner = Runner(s_q=2, split=split, causal=True, declared=2560, lens=[2560] * users, seed=17, margin=0)
    order = list(range(users))
    t, api, ws = runner.run(order, True)
    reference = snapshot(runner.check(t, "stress reference"))
    two, _, _ = runner.run(order, False)
    assert_bitwise(snapshot(runner.check(two, "stress shape, two-launch")), reference, "stress shape: in-launch against two-launch")

    def launch():
        runner.launch(t, api, ws)

    assert_warm_stress(
        StressCase(
            "D256 swap-AB decode, in-launch reduction",
            launch,
            {"o": t["o_store"], "lse": t["lse_store"]},
            thread_blocks=users * KH * split,
            refills_per_launch=9,
            reference=reference,
        ),
        validation=stress_validation(cluster=split),
        warm=256,
        poisoned=256,
    )


def test_every_launch_reduces_its_own_partials():
    """The reduction may read a partial only after the chunk that owns it stored it in THIS launch. Launches that reuse one
    workspace with the same inputs cannot show an early read (the slab already holds the same bytes), so here the workspace
    is refilled with the finite poison before every launch: an early read folds the poison and moves the stored bytes.
    Uneven live lengths make chunks of one cluster end at different times; 32 clusters of 8 exceed one wave of the part."""
    _device()
    lens = [2048, 1, 700, 2048, 129, 0, 1536, 64]
    runner = Runner(s_q=2, split=8, causal=True, lens=lens, seed=71, margin=0)
    order = list(range(len(lens)))
    t, api, ws = runner.run(order, True)
    reference = snapshot(runner.check(t, "the reference launch"))
    outputs = dict(o=t["o_store"][:, : runner.s_q], lse=t["lse_store"][:, :, : runner.s_q])
    launches = 384
    for launch in range(launches):
        ws.fill_(WS_POISON)
        t["o_store"].fill_(float("nan"))
        t["lse_store"].fill_(float("nan"))
        runner.launch(t, api, ws)
        torch.cuda.synchronize()
        assert_bitwise(snapshot(outputs), reference, f"launch {launch} of {launches} on a refilled workspace")


def _graph(runner, order, *, knobs=None, engine=None):
    """A paged cuDNN graph of the runner's declaration. ``knobs`` = a public record for ``engine`` (default the swap-AB
    engine); None = the default ranked list with the FROST engines enabled. Returns (graph, variant pack, batch tensors)."""
    import cudnn
    import cudnn.sdpa  # noqa: F401
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd.kernels.sm100.d256_f16_contract import SWAP_AB

    t = runner.batch(order)
    b = len(order)
    io = cudnn.data_type.HALF if runner.dtype == torch.float16 else cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    table = t["table"].view(b, 1, runner.pages, 1).contiguous()
    kl, ql = t["kl"].view(b, 1, 1, 1), t["ql"].view(b, 1, 1, 1)
    stats = t["lse"].unsqueeze(-1)
    q, k, v, tk, tv, sq, sk = (g.tensor_like(x) for x in (t["q"], t["k"], t["v"], table, table, ql, kl))
    kw = dict(
        name="sdpa",
        q=q,
        k=k,
        v=v,
        generate_stats=True,
        attn_scale=1.0 / math.sqrt(runner.d),
        use_padding_mask=True,
        seq_len_q=sq,
        seq_len_kv=sk,
        paged_attention_k_table=tk,
        paged_attention_v_table=tv,
        paged_attention_max_seq_len_kv=runner.declared,
    )
    if runner.causal:
        kw["use_causal_mask_bottom_right"] = True
    o, st = g.sdpa(**kw)
    o.set_output(True).set_dim(t["o"].shape).set_stride(t["o"].stride())
    st.set_output(True).set_dim(stats.shape).set_stride(stats.stride()).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    if knobs is None:
        g.create_execution_plans([cudnn.heur_mode.A])
    else:
        g.create_execution_plan(next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()[engine or SWAP_AB], knobs)
    pack = {q: t["q"], k: t["k"], v: t["v"], tk: table, tv: table, sq: ql, sk: kl, o: t["o"], st: stats}
    return g, pack, t


def _execute_graph(g, pack, t, index):
    g.select_plan(index)
    g.check_support()
    g.build_plans()
    ws = torch.full((-(-max(g.get_workspace_size(), 16) // 4),), WS_POISON, device="cuda")
    t["o_store"].fill_(float("nan"))
    t["lse_store"].fill_(float("nan"))
    g.execute(pack, ws.view(torch.uint8))
    torch.cuda.synchronize()


def _record(split, pack, reduce=None, tile_m=16):
    import cudnn

    kt = cudnn.knob_type
    record = {kt.TILE_M: tile_m, kt.TILE_N: 128, kt.TILE_CGA_M: 1, kt.SCHED_POLICY: 0, kt.PACK_GQA: int(pack), kt.SPLIT_KV: split}
    if reduce is not None:
        record[kt.CLUSTER_K_REDUCE] = int(reduce)
    return record


# (heads, users, declared keys) of the default-plan cell below; ``test_sdpa_fwd_decode_cluster_reduce.py`` pins, without a
# device, which form the rules give each step on a 148-SM and on a 152-SM part.
DEFAULT_PLAN_STEPS = [
    ((H, KH), 1, 2048),
    ((H, KH), 2, 2048),
    ((H, KH), 4, 2048),
    ((H, KH), 1, 1536),
    # around the rows of a 152-SM part (15 clusters of 8, 36 of 4, 76 of 2 are one wave): at a row, and one cluster past it
    ((H, KH), 9, 2048),
    ((H, KH), 10, 2048),
    ((8, 1), 15, 2048),
    ((8, 1), 16, 2048),
    ((8, 1), 37, 2560),
]


@pytest.mark.parametrize("heads,users,declared", DEFAULT_PLAN_STEPS, ids=lambda value: "x".join(map(str, value)) if isinstance(value, tuple) else str(value))
def test_default_plan_takes_the_form_inside_the_recorded_bound(heads, users, declared):
    """The heuristics' own lead plan for a two-token step, with no knob record from the caller. Its split is the one of the
    existing rules. Where the part has a recorded cluster bound that holds the plan's clusters, the plan carries the knob
    and runs ONE launch; past the bound, or on a part without a row, it carries no knob and runs two. Either way the
    compiled plan's own record says which form ran, and a public record of that split with and without the knob rebuilds
    both forms with the bytes of the default plan."""
    import cudnn
    from cudnn.sdpa.fwd import heuristics as heur
    from cudnn.sdpa.fwd.kernels.sm100.d256_f16_contract import SWAP_AB
    from frost_test_utils import _is_plan_for

    _device()
    knob = cudnn.knob_type.CLUSTER_K_REDUCE
    runner = Runner(s_q=2, causal=True, declared=declared, lens=[declared] * users, seed=61, heads=heads)
    order = list(range(users))
    g, pack, t = _graph(runner, order)
    names = [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
    lead = next(i for i, n in enumerate(names) if _is_plan_for(n, SWAP_AB))
    knobs = g.plans[lead].knobs
    split = knobs.split_kv
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    clusters = users * runner.kh  # the two tokens of a head group are one packed unit
    if not 2 <= split <= 8:
        assert not knobs.cluster_reduce
        pytest.skip(f"the rules split this step {split} ways on a {sms}-SM part: outside the form")
    inside = clusters <= heur.fused_cluster_bound(sms, split)
    assert knobs.pack_gqa and bool(knobs.cluster_reduce) is inside, f"{clusters} clusters of {split} on a {sms}-SM part"
    engine_id, public = g.get_engine_and_knobs_at_index(lead)
    assert public[cudnn.knob_type.SPLIT_KV] == split and (public.get(knob) == 1) is inside
    _execute_graph(g, pack, t, lead)
    compiled = g._compiled_plans[lead]._compiled
    assert compiled.kernel_template == "decode_d256_f16" and compiled.implementation_config["cluster_reduce"] is inside
    default = snapshot(runner.check(t, "default plan"))
    without = {key: value for key, value in public.items() if key != knob}
    for record, reduced in ((without, False), ({**without, knob: 1}, True)):
        g2, pack2, t2 = _graph(runner, order, knobs=record)
        _execute_graph(g2, pack2, t2, 0)
        assert g2._compiled_plans[0]._compiled.implementation_config["cluster_reduce"] is reduced
        assert_bitwise(snapshot(runner.check(t2, "rebuilt record")), default, "a public record against the default plan")


@pytest.mark.parametrize(
    "change,match",
    [
        (dict(split=32), "2 to 16 KV chunks"),
        (dict(split=1), "2 to 16 KV chunks"),
    ],
    ids=["split32", "unsplit"],
)
def test_explicit_record_outside_the_form_is_declined(change, match):
    """A public record asking for the knob where the form does not exist is refused when the plan is built; the same record
    without the knob builds."""
    import cudnn

    _device()
    runner = Runner(s_q=1, split=change["split"], lens=(2048,), seed=3)
    with pytest.raises((cudnn.cudnnGraphNotSupportedError, NotImplementedError, ValueError), match=match):
        g, _, _ = _graph(runner, [0], knobs=_record(change["split"], True, True))
        g.select_plan(0)
        g.check_support()
        g.build_plans()
    g, pack, t = _graph(runner, [0], knobs=_record(change["split"], True))
    _execute_graph(g, pack, t, 0)
    runner.check(t, "the record without the knob")


@pytest.mark.parametrize(
    "kwargs,match,width",
    [
        (dict(split_kv=32), "2 to 16 KV chunks", D),
        (dict(split_kv=1), "2 to 16 KV chunks", D),
        (dict(split_kv=4, use_pdl=True), "programmatic-dependent-launch", D),
        (dict(split_kv=4, has_sink=True), "does not carry a sink", D),
        (dict(split_kv=4, stats_log2=True), "does not carry a sink", D),
        (dict(split_kv=8), "multiples of 32", 200),
    ],
    ids=["split32", "unsplit", "pdl", "sink", "log2-stats", "width200"],
)
def test_standalone_request_outside_the_form_is_declined(kwargs, match, width):
    """The standalone adapter's twin of the row decline: typed, before any kernel is built."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    _device()
    runner = Runner(s_q=1, lens=(2048,), seed=5, d=width)
    t = runner.batch([0])
    api = SdpaFwdDslSm100(
        t["q"],
        t["k"],
        t["v"],
        t["o"],
        t["lse"],
        seq_q_lens_present=True,
        seq_kv_lens_present=True,
        paged_page_size=runner.page,
        paged_max_seq_len_kv=runner.declared,
        paged_table_stride=t["table"].stride(),
        pack_gqa=True,
        cluster_reduce=True,
        **kwargs,
    )
    with pytest.raises(NotImplementedError, match=match):
        api.check_support()


def test_python_frame_refuses_an_unaligned_workspace():
    """The reduction reads the partial rows as 16-byte groups: the Python frame, like the native binder, refuses a split
    workspace that is not 16-byte aligned, and serves the reduced launch on an aligned one."""
    _device()
    runner = Runner(s_q=1, split=4, lens=(2048,), seed=9)
    t = runner.batch([0])
    api = runner.plan(t, True)
    api._dense_spec.native = None
    store = torch.full((runner.workspace(api).numel() + 4,), WS_POISON, device="cuda")
    with pytest.raises(ValueError, match="16-byte aligned"):
        runner.launch(t, api, store[1:])
    runner.launch(t, api, store[4:])  # 16-byte aligned again
    torch.cuda.synchronize()
    runner.check(t, "python frame")


# --- the D128 single-Q tile (graph API) ----------------------------------------------------------------------------------

D128_SINGLE_Q = "sdpa_fwd_sm100_d128_single_q"


def _d128_record(split, reduce=None):
    import cudnn

    kt = cudnn.knob_type
    record = {kt.TILE_M: 128, kt.TILE_N: 128, kt.TILE_CGA_M: 1, kt.SCHED_POLICY: 0, kt.PACK_GQA: 1, kt.SPLIT_KV: split}
    if reduce is not None:
        record[kt.CLUSTER_K_REDUCE] = int(reduce)
    return record


def _d128_run(runner, order, split, reduce):
    """One pinned single-Q plan of ``split`` chunks over a fresh poisoned workspace; returns (checked outputs, plan name)."""
    g, pack, t = _graph(runner, order, knobs=_d128_record(split, reduce), engine=D128_SINGLE_Q)
    _execute_graph(g, pack, t, 0)
    name = g.get_plan_name_at_index(0)
    assert D128_SINGLE_Q in name and ("CLUSTER_K_REDUCE=1" in name) == bool(reduce), name
    return snapshot(runner.check(t, f"split {split}, in-launch={reduce}")), name


# name -> Runner keyword arguments; every cell is paged and packed (the graph path's whole-group packing).
D128_CELLS = {
    "bf16-h32x2-q2-s2-causal": dict(heads=(32, 2), s_q=2, split=2, causal=True, declared=4096, lens=(4096, 1027, 0, 1), q_lens=(2, 1, 2, 2)),
    "f16-h32x2-q2-s4-causal": dict(dtype=torch.float16, heads=(32, 2), s_q=2, split=4, causal=True, lens=(2048, 513, 129)),
    "bf16-h64x4-q2-s8-short-live": dict(heads=(64, 4), s_q=2, split=8, causal=True, lens=(0, 1, 127, 128, 129, 1000, 2048)),
    "bf16-h32x4-q4-s3-page32": dict(heads=(32, 4), s_q=4, split=3, page=32, causal=True, declared=1536, lens=(1536, 700)),
    "bf16-h32x2-q1-s2": dict(heads=(32, 2), s_q=1, split=2, lens=(2048, 2048, 77)),
    "f16-h128x8-q2-s2-causal": dict(dtype=torch.float16, heads=(128, 8), s_q=2, split=2, causal=True, lens=(2048, 700)),
}


@pytest.mark.parametrize("name", sorted(D128_CELLS))
def test_d128_reduction_matches_reference_and_two_launch_bytes(name):
    """Both forms of a pinned D128 single-Q split: each against the float64 reference, and the same O and Stats bytes."""
    _device(D128_CCS)
    kw = dict(D128_CELLS[name])
    split = kw.pop("split")
    runner = Runner(d=128, page=kw.pop("page", 16), seed=sorted(D128_CELLS).index(name) + 201, **kw)
    order = list(range(len(runner.lens)))
    two, _ = _d128_run(runner, order, split, None)
    one, _ = _d128_run(runner, order, split, True)
    assert_bitwise(one, two, f"D128 in-launch reduction against the two-launch form ({name})")


def test_d128_byte_identity_element_budget():
    """Byte identity over enough elements to see a one-ulp difference of the fold order (full caches, random scores, 2, 4
    and 8 chunks)."""
    _device(D128_CCS)
    compared = 0
    for i, split in enumerate((2, 4, 8)):
        runner = Runner(d=128, heads=(32, 2), page=16, s_q=2, causal=True, lens=[2048] * 48, seed=300 + i)
        order = list(range(48))
        two, _ = _d128_run(runner, order, split, None)
        one, _ = _d128_run(runner, order, split, True)
        assert_bitwise(one, two, f"D128 in-launch reduction, split {split}")
        compared += one["o"].numel()
    print(f"D128 byte identity of the in-launch reduction: {compared} bfloat16 O elements compared and equal")
    assert compared >= 1_000_000


@pytest.mark.parametrize("split", [2, 4])
def test_d128_batch_invariance_and_replay(split):
    """In the in-launch form, a sequence alone, among 8 and among 64, reordered and duplicated keeps its O and Stats bytes,
    and eight fresh-workspace launches of one batch store the same bytes."""
    _device(D128_CCS)
    lens = [2048, 1000, 0, 129, 1536, 64, 2047, 1]
    runner = Runner(d=128, heads=(32, 2), page=16, s_q=2, causal=True, lens=lens, seed=353)
    target, _ = _d128_run(runner, [0], split, True)
    orders = ([0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0], [3, 0, 0, 5], [1, 4] * 16 + [0] + [6, 2] * 15 + [0])
    for order in orders:
        actual, _ = _d128_run(runner, order, split, True)
        for row, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise({k: v[row : row + 1] for k, v in actual.items()}, target, f"sequence 0 at row {row} of {len(order)}")
    order = list(range(len(lens)))
    first, _ = _d128_run(runner, order, split, True)
    for i in range(7):
        again, _ = _d128_run(runner, order, split, True)
        assert_bitwise(again, first, f"launch {i + 1} of a fixed batch")


# --- the half D128 swap-AB tile (graph API) -------------------------------------------------------------------------


def _d128_swap_run(runner, order, split, reduce):
    """One pinned packed swap-AB plan of a D128 graph (eight or sixteen live columns) over a fresh poisoned workspace."""
    g, pack, t = _graph(runner, order, knobs=_record(split, True, reduce))
    _execute_graph(g, pack, t, 0)
    name = g.get_plan_name_at_index(0)
    assert "d256_swap_ab" in name and ("CLUSTER_K_REDUCE=1" in name) == bool(reduce), name
    return snapshot(runner.check(t, f"split {split}, in-launch={reduce}")), name


# name -> Runner keyword arguments; paged, packed, S_q x G within the tile's live columns.
D128_SWAP_CELLS = {
    "bf16-h16x2-q1-s2-ragged": dict(heads=(16, 2), s_q=1, split=2, lens=(2048, 129, 0, 1)),
    "bf16-h32x8-q1-s4": dict(heads=(32, 8), s_q=1, split=4, lens=(2048, 1000)),
    "f16-h16x2-q1-s8-short-live": dict(dtype=torch.float16, heads=(16, 2), s_q=1, split=8, lens=(0, 1, 127, 128, 129, 1000, 2048)),
    "bf16-h16x1-q1-s8-live16": dict(heads=(16, 1), s_q=1, split=8, lens=(2048, 777)),
    "bf16-h8x2-q2-s4-causal": dict(heads=(8, 2), s_q=2, split=4, causal=True, lens=(2048, 513), q_lens=(2, 1)),
    "bf16-h16x2-q1-s3-page32": dict(heads=(16, 2), s_q=1, split=3, page=32, declared=1536, lens=(1536, 700)),
    "bf16-h16x1-q1-s16-live16": dict(heads=(16, 1), s_q=1, split=16, declared=4096, lens=(4096, 1777)),
    "f16-h16x2-q1-s12-short-live": dict(dtype=torch.float16, heads=(16, 2), s_q=1, split=12, declared=3072, lens=(0, 1, 129, 1000, 3072)),
    "bf16-h32x8-q1-s9": dict(heads=(32, 8), s_q=1, split=9, declared=2304, lens=(2304, 1500)),
}


@pytest.mark.parametrize("name", sorted(D128_SWAP_CELLS))
def test_d128_swap_ab_reduction_matches_reference_and_two_launch_bytes(name):
    """Both forms of a pinned D128 swap-AB split: each against the float64 reference, and the same O and Stats bytes."""
    _device(D128_CCS)
    kw = dict(D128_SWAP_CELLS[name])
    split = kw.pop("split")
    runner = Runner(d=128, page=kw.pop("page", 16), seed=sorted(D128_SWAP_CELLS).index(name) + 401, **kw)
    order = list(range(len(runner.lens)))
    two, _ = _d128_swap_run(runner, order, split, None)
    one, _ = _d128_swap_run(runner, order, split, True)
    assert_bitwise(one, two, f"D128 swap-AB in-launch reduction against the two-launch form ({name})")


def test_d128_swap_ab_byte_identity_element_budget():
    """Byte identity over enough elements to see a one-ulp difference of the fold order (full caches, 2, 4 and 8 chunks)."""
    _device(D128_CCS)
    compared = 0
    for i, split in enumerate((2, 4, 8, 16)):
        keys = 2048 * max(1, split // 8)
        runner = Runner(d=128, heads=(16, 2), page=16, s_q=1, declared=keys, lens=[keys] * 128, seed=500 + i)
        order = list(range(128))
        two, _ = _d128_swap_run(runner, order, split, None)
        one, _ = _d128_swap_run(runner, order, split, True)
        assert_bitwise(one, two, f"D128 swap-AB in-launch reduction, split {split}")
        compared += one["o"].numel()
    print(f"D128 swap-AB byte identity of the in-launch reduction: {compared} bfloat16 O elements compared and equal")
    assert compared >= 750_000


@pytest.mark.parametrize("split", [2, 8, 16])
def test_d128_swap_ab_batch_invariance_and_replay(split):
    """In the in-launch form, a sequence alone, among 8 and among 64, reordered and duplicated keeps its O and Stats bytes,
    and eight fresh-workspace launches of one batch store the same bytes."""
    _device(D128_CCS)
    lens = [2048, 1000, 0, 129, 1536, 64, 2047, 1]
    runner = Runner(d=128, heads=(16, 2), page=16, s_q=1, lens=lens, seed=553)
    target, _ = _d128_swap_run(runner, [0], split, True)
    orders = ([0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0], [3, 0, 0, 5], [1, 4] * 16 + [0] + [6, 2] * 15 + [0])
    for order in orders:
        actual, _ = _d128_swap_run(runner, order, split, True)
        for row, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise({k: v[row : row + 1] for k, v in actual.items()}, target, f"sequence 0 at row {row} of {len(order)}")
    order = list(range(len(lens)))
    first, _ = _d128_swap_run(runner, order, split, True)
    for i in range(7):
        again, _ = _d128_swap_run(runner, order, split, True)
        assert_bitwise(again, first, f"launch {i + 1} of a fixed batch")


FP8_SWAP_AB = "sdpa_fwd_sm100_d128_fp8_swap_ab"
# The SM107 engine of the same tile.
FP8_SWAP_AB_SM107 = "sdpa_fwd_sm107_d128_fp8_swap_ab"


def _fp8_swap_ab_engine():
    """The FP8 swap-AB engine of the device's architecture."""
    return FP8_SWAP_AB_SM107 if torch.cuda.get_device_capability() == (10, 7) else FP8_SWAP_AB


class Fp8Runner(Runner):
    """A Runner whose Q/K/V are FP8 payloads (``fp8``: E4M3 or E5M2) and whose O is half: the reference reads the same FP8
    values. ``d_v`` narrows V and O; ``scales`` are the (descale_q, descale_k, descale_v, scale_o) scalars, 1 by default. The
    looser O bound is the E4M3 cast of P the kernel applies before P x V."""

    o_atol = 0.1

    def __init__(self, fp8=torch.float8_e4m3fn, d_v=None, scales=(1.0, 1.0, 1.0, 1.0), **kw):
        super().__init__(**kw)
        self.fp8, self.scales = fp8, tuple(scales)
        if d_v is not None:
            self.v = self.v[..., :d_v].contiguous()
        self.q, self.k, self.v = (x.to(fp8).to(self.dtype) for x in (self.q, self.k, self.v))
        dq, dk, dv, so = self.scales
        self.score_scale, self.out_scale = dq * dk, dv * so

    def batch(self, order):
        t = super().batch(order)
        for name in ("q", "k", "v"):
            t[name] = t[name].to(self.fp8)
        return t


def _fp8_graph(runner, order, knobs):
    """A pinned FP8 swap-AB plan of the runner's declaration (paged unless ``page=0``). Returns (graph, variant pack, batch)."""
    import cudnn
    import cudnn.sdpa  # noqa: F401
    from cudnn.engines.manifest import MANIFEST

    t = runner.batch(order)
    b = len(order)
    io_fp8 = cudnn.data_type.FP8_E5M2 if runner.fp8 == torch.float8_e5m2 else cudnn.data_type.FP8_E4M3
    g = cudnn.pygraph(io_data_type=io_fp8, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    kl, ql = t["kl"].view(b, 1, 1, 1), t["ql"].view(b, 1, 1, 1)
    stats = t["lse"].unsqueeze(-1)
    q, k, v, sq, sk = (g.tensor_like(x) for x in (t["q"], t["k"], t["v"], ql, kl))
    dq, dk, dv, so = runner.scales
    ones = {n: torch.full((1, 1, 1, 1), x, device="cuda") for n, x in zip(("dq", "dk", "dv", "ds", "ss", "so"), (dq, dk, dv, 1.0, 1.0, so))}
    sc = {n: g.tensor_like(x) for n, x in ones.items()}
    kw = dict(
        q=q,
        k=k,
        v=v,
        descale_q=sc["dq"],
        descale_k=sc["dk"],
        descale_v=sc["dv"],
        descale_s=sc["ds"],
        scale_s=sc["ss"],
        scale_o=sc["so"],
        attn_scale=1.0 / math.sqrt(runner.d),
        generate_stats=runner.stats,
    )
    if runner.causal:
        align = cudnn.diagonal_alignment.BOTTOM_RIGHT if runner.causal is True else cudnn.diagonal_alignment.TOP_LEFT
        kw.update(diagonal_alignment=align, diagonal_band_right_bound=0)
    if runner.window_left is not None:
        # The graph's left bound counts the diagonal's own key: keys [q - W, q] are W + 1 of them.
        kw["diagonal_band_left_bound"] = runner.window_left + 1
    pack = {q: t["q"], k: t["k"], v: t["v"]}
    if runner.kv_lens:
        kw.update(use_padding_mask=True, seq_len_q=sq, seq_len_kv=sk)
        pack.update({sq: ql, sk: kl})
    pack.update({sc[n]: x for n, x in ones.items()})
    if runner.page:
        table = t["table"].view(b, 1, runner.pages, 1).contiguous()
        tk, tv = g.tensor_like(table), g.tensor_like(table)
        kw.update(paged_attention_k_table=tk, paged_attention_v_table=tv, paged_attention_max_seq_len_kv=runner.declared)
        pack.update({tk: table, tv: table})
    o, st, _, _ = g.sdpa_fp8(**kw)
    io = cudnn.data_type.HALF if runner.dtype == torch.float16 else cudnn.data_type.BFLOAT16
    o.set_output(True).set_dim(t["o"].shape).set_stride(t["o"].stride()).set_data_type(io)
    pack[o] = t["o"]
    if runner.stats:
        st.set_output(True).set_dim(stats.shape).set_stride(stats.stride()).set_data_type(cudnn.data_type.FLOAT)
        pack[st] = stats
    g.validate()
    g.build_operation_graph()
    g.create_execution_plan(next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()[_fp8_swap_ab_engine()], knobs)
    return g, pack, t


def _fp8_run(runner, order, split, reduce, tile_m=16):
    """One pinned FP8 swap-AB plan of ``split`` chunks on a ``tile_m``-column tile over a fresh poisoned workspace; returns the
    checked outputs."""
    g, pack, t = _fp8_graph(runner, order, _record(split, runner.pack, reduce, tile_m))
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")  # lengths, tables and scales are read on the device
    try:
        _execute_graph(g, pack, t, 0)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    name = g.get_plan_name_at_index(0)
    assert _fp8_swap_ab_engine() in name and ("CLUSTER_K_REDUCE=1" in name) == bool(reduce), name
    return snapshot(runner.check(t, f"FP8 split {split}, in-launch={reduce}"))


# name -> Fp8Runner keyword arguments (bf16 O unless named; packed unless named).
FP8_CELLS = {
    "q1-h8x1-s4-page16": dict(heads=(8, 1), split=4, page=16, lens=(2048, 1010, 1, 0)),
    "q1-h8x1-s2-page64": dict(heads=(8, 1), split=2, page=64, lens=(2048, 129)),
    "q1-h8x1-s8-page16-short-live": dict(heads=(8, 1), split=8, page=16, lens=(0, 1, 64, 127, 128, 129, 1000, 2048)),
    "q1-h8x1-s8-declared512": dict(heads=(8, 1), split=8, page=16, declared=512, lens=(512, 300, 1)),
    "q1-h32x4-s4-page64": dict(heads=(32, 4), split=4, page=64, lens=(2048, 777, 2047)),
    "q1-h16x2-s8-dense": dict(heads=(16, 2), split=8, page=0, kv_lens=False, q_lens_present=False, lens=(2048, 2048)),
    "q1-h8x8-s4-unpacked": dict(heads=(8, 8), split=4, page=16, pack=False, lens=(2048, 513)),
    "f16-q1-h8x1-s4-page16-nostats": dict(dtype=torch.float16, heads=(8, 1), split=4, page=16, stats=False, lens=(2048, 700)),
    "e5m2-q1-h8x1-s4-page16": dict(fp8=torch.float8_e5m2, heads=(8, 1), split=4, page=16, lens=(2048, 1010, 1, 0)),
    "e5m2-q1-h32x4-s8-page64": dict(fp8=torch.float8_e5m2, heads=(32, 4), split=8, page=64, lens=(2048, 777, 2047)),
    # A partial last warp of V columns (D_v = 96) skips its TMEM load before the fold; two query rows of a G = 8 group.
    "dv96-q2-h8x1-s4-page16-scaled": dict(d_v=96, s_q=2, heads=(8, 1), split=4, page=16, lens=(2048, 1010, 1, 0), scales=(0.5, 1.75, 1.5, 0.8)),
    # Sixteen chunks: a non-portable cluster.
    "q1-h8x1-s16-page16": dict(heads=(8, 1), split=16, page=16, declared=4096, lens=(4096, 2048, 1, 0)),
    # 24 rows of a G = 8 group on the sixteen-column tile: two token units per head group, each folding its own cluster.
    "q3-h8x1-s4-page16-token-units": dict(s_q=3, heads=(8, 1), split=4, page=16, lens=(2048, 1010, 1, 0)),
    # A launch past the small-launch bound (contract.d128_tile): 24 rows on the 32-column unit, 80 rows on 32-column token units.
    "q3-h8x1-s8-page16-tile32": dict(s_q=3, heads=(8, 1), split=8, page=16, tile_m=32, declared=8192, lens=(8192, 4000, 1, 0, 2047)),
    "q10-h8x1-s2-page16-tile32-token-units": dict(s_q=10, heads=(8, 1), split=2, page=16, tile_m=32, declared=8192, lens=(8192, 4000, 1, 0, 2047)),
    # The 64-row body: 40 rows of a G = 8 group; 64 rows of a 96-wide V over sixteen chunks (owners past d_v receive nothing);
    # 48 rows of a G = 12 group over pages of 64.
    "q5-h8x1-s4-page16-tile64": dict(s_q=5, heads=(8, 1), split=4, page=16, tile_m=64, declared=8192, lens=(8192, 4000, 1, 0, 2047)),
    "dv96-q8-h8x1-s16-page16-tile64": dict(d_v=96, s_q=8, heads=(8, 1), split=16, page=16, tile_m=64, declared=8192, lens=(8192, 2047, 1, 0)),
    "q4-h48x4-s8-page64-tile64": dict(s_q=4, heads=(48, 4), split=8, page=64, tile_m=64, declared=8192, lens=(8192, 777, 2047)),
    # A bottom-right window on the 64-row body: the chunks split the window's keys, a short sequence sits inside it.
    "q4-h16x1-s2-page16-tile64-window": dict(
        s_q=4, heads=(16, 1), split=2, page=16, tile_m=64, causal=True, window_left=1023, declared=8192, lens=(8192, 4000, 700, 1, 0)
    ),
    "q5-h8x1-s16-page16-tile64-window": dict(
        s_q=5, heads=(8, 1), split=16, page=16, tile_m=64, causal=True, window_left=4095, declared=8192, lens=(8192, 5000, 2047, 1)
    ),
    # E5M2, an FP16 O without Stats, and a 12-wide slice that does not divide a softmax group's 64 d columns (one thread sends
    # whole blocks) on the 64-row body.
    "e5m2-f16-dv96-q5-h8x1-s8-page16-tile64-nostats": dict(
        fp8=torch.float8_e5m2,
        dtype=torch.float16,
        d_v=96,
        s_q=5,
        heads=(8, 1),
        split=8,
        page=16,
        tile_m=64,
        stats=False,
        declared=8192,
        lens=(8192, 2047, 1, 0),
    ),
    # The D256 flavor (contract.d256_tile): two 128-column O^T blocks sent per thread. Sixteen live columns of a G = 16 group;
    # 32 rows on the 32-column unit over sixteen chunks (the shared-memory edge, its slab on the K/V ring); a 224-wide V; E5M2
    # with an FP16 O over pages of 64.
    "d256-q1-h16x1-s4-page16": dict(d=256, heads=(16, 1), split=4, page=16, lens=(2048, 1010, 1, 0)),
    "d256-q4-h8x1-s16-page16-tile32": dict(d=256, s_q=4, heads=(8, 1), split=16, page=16, tile_m=32, declared=4096, lens=(4096, 2048, 1, 0)),
    "d256-dv224-q2-h8x1-s8-page16": dict(d=256, d_v=224, s_q=2, heads=(8, 1), split=8, page=16, lens=(2048, 777, 1, 0)),
    "d256-e5m2-f16-q1-h8x1-s2-page64": dict(d=256, fp8=torch.float8_e5m2, dtype=torch.float16, heads=(8, 1), split=2, page=64, lens=(2048, 129)),
    # The D64 flavor on the D128 physical tile (contract.d64_columns): eight live columns of a G = 8 group, paged and dense, and
    # at five chunks, whose fifth rank owns no V column of the 64 and only sends; 24 rows of a G = 8 group on the 32-column unit
    # over eight chunks (token units of eight live columns on cc 10.7); E5M2 at 16 rows over sixteen chunks.
    "d64-q1-h8x1-s4-page16": dict(d=64, heads=(8, 1), split=4, page=16, lens=(2048, 1010, 1, 0)),
    "d64-q1-h8x1-s5-page16": dict(d=64, heads=(8, 1), split=5, page=16, lens=(2048, 1010, 641, 1, 0)),
    "d64-q1-h16x2-s8-dense": dict(d=64, heads=(16, 2), split=8, page=0, kv_lens=False, q_lens_present=False, lens=(2048, 2048)),
    "d64-q3-h8x1-s8-page16-tile32": dict(d=64, s_q=3, heads=(8, 1), split=8, page=16, tile_m=32, declared=8192, lens=(8192, 4000, 1, 0, 2047)),
    "d64-e5m2-q2-h8x1-s16-page16": dict(d=64, fp8=torch.float8_e5m2, s_q=2, heads=(8, 1), split=16, page=16, declared=4096, lens=(4096, 2048, 1, 0)),
    # MHA with up to 32 query tokens (a short prefill chunk) runs one 32-token unit per head: bottom-right causal over a longer
    # cache, a square sequence, a shorter Q length and an empty sequence.
    "d256-mha-q32-h4x4-s2-page16-tile32-causal": dict(
        d=256, s_q=32, heads=(4, 4), pack=False, causal=True, split=2, page=16, tile_m=32, lens=(2048, 32, 40, 0), q_lens=(32, 32, 17, 0)
    ),
}
# The parts the FP8 swap-AB tile's in-launch reduction is verified on.
FP8_CCS = ((10, 0), (10, 3), (10, 7))
FP8_SMOKE = "q1-h8x1-s4-page16"


@pytest.mark.parametrize("name", sorted(FP8_CELLS))
def test_fp8_reduction_matches_reference_and_two_launch_bytes(name):
    """Both forms of a pinned FP8 swap-AB split: each against the float64 reference, and the same O and Stats bytes."""
    from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_swap_ab.contract import D64_WIDE_CCS

    _device(FP8_CCS)
    kw = dict(FP8_CELLS[name])
    split, tile_m = kw.pop("split"), kw.pop("tile_m", 16)
    if kw.get("d") == 64 and torch.cuda.get_device_capability() not in D64_WIDE_CCS:
        tile_m = 16  # this part serves D64 past eight packed rows in token units of eight live columns
    runner = Fp8Runner(d=kw.pop("d", 128), seed=sorted(FP8_CELLS).index(name) + 401, **kw)
    order = list(range(len(runner.lens)))
    two = _fp8_run(runner, order, split, None, tile_m)
    one = _fp8_run(runner, order, split, True, tile_m)
    assert_bitwise(one, two, f"FP8 in-launch reduction against the two-launch form ({name})")


def test_fp8_reduction_smoke():
    """One FP8 cell of each form: a ragged paged batch with a one-key and an empty sequence."""
    test_fp8_reduction_matches_reference_and_two_launch_bytes(FP8_SMOKE)


def test_fp8_byte_identity_element_budget():
    """Byte identity over enough elements to see a one-ulp difference of the fold order (full caches, 2, 4 and 8 chunks)."""
    _device(FP8_CCS)
    compared = 0
    for i, split in enumerate((2, 4, 8)):
        runner = Fp8Runner(d=128, heads=(32, 4), page=16, lens=[2048] * 96, seed=420 + i)
        order = list(range(96))
        two = _fp8_run(runner, order, split, None)
        one = _fp8_run(runner, order, split, True)
        assert_bitwise(one, two, f"FP8 in-launch reduction, split {split}")
        compared += one["o"].numel()
    print(f"FP8 byte identity of the in-launch reduction: {compared} bfloat16 O elements compared and equal")
    assert compared >= 1_000_000


@pytest.mark.parametrize(
    "split,s_q,tile_m,d_v,d",
    [(2, 1, 16, None, 128), (8, 1, 16, None, 128), (4, 5, 64, 96, 128), (16, 8, 64, None, 128), (8, 2, 16, None, 256), (4, 1, 16, None, 64)],
    ids=["s2", "s8", "body64-dv96-s4", "body64-s16", "d256-q2-s8", "d64-s4"],
)
def test_fp8_batch_invariance_and_replay(split, s_q, tile_m, d_v, d):
    """In the in-launch form, a sequence alone, among 8 and among 64, reordered and duplicated keeps its O and Stats bytes,
    eight fresh-workspace launches of one batch store the same bytes while side-stream kernels share the SMs, and the two-launch
    form stores them too: the default plan changes form at a fixed split once a batch passes one wave of clusters. The
    sixteen-column tile and the 64-row body: its 96-wide V at four chunks sends whole blocks from one thread, at sixteen chunks a
    batch of 64 needs more clusters than one wave holds, and its first sequence's chunks wrap the K/V ring the partials are
    staged in. The D256 flavor sends two O^T blocks per thread; the D64 flavor sends the first 64 columns of its one block."""
    _device(FP8_CCS)
    lens = [2048, 1000, 0, 129, 1536, 64, 2047, 1]
    declared = 2048
    if tile_m == 64:
        lens[0], declared = 12000, 16384
    runner = Fp8Runner(d=d, d_v=d_v, s_q=s_q, heads=(8, 1), page=16, declared=declared, lens=lens, seed=453)
    target = _fp8_run(runner, [0], split, True, tile_m)
    orders = ([0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0], [3, 0, 0, 5], [1, 4] * 16 + [0] + [6, 2] * 15 + [0])
    for order in orders:
        actual = _fp8_run(runner, order, split, True, tile_m)
        for row, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise({k: v[row : row + 1] for k, v in actual.items()}, target, f"sequence 0 at row {row} of {len(order)}")
    order = list(range(len(lens)))
    first = _fp8_run(runner, order, split, True, tile_m)
    # A CTA that left while a peer's copy still read its staged partial would show once other kernels take its SM.
    concurrent = torch.cuda.Stream()
    noise = torch.zeros(1 << 24, device="cuda")
    concurrent.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(concurrent):
        for _ in range(256):
            noise.add_(1)
    for i in range(7):
        again = _fp8_run(runner, order, split, True, tile_m)
        assert_bitwise(again, first, f"launch {i + 1} of a fixed batch")
    torch.cuda.current_stream().wait_stream(concurrent)
    assert_bitwise(_fp8_run(runner, order, split, None, tile_m), first, "the two-launch form of a fixed batch")


def test_fp8_body64_persistent_batch_invariance_and_replay():
    """The 64-row body's persistent CTAs (a grid past two waves of short units, contract.persist_fields): every row of a ragged
    batch of empty, one-tile and full units, in which CTAs run several units back to back, stores the bytes its sequence
    stores in a launch of one CTA per unit at the same split, and relaunches of that batch store the same bytes while
    side-stream kernels share the SMs. Cluster launch control hands out every grid coordinate: one KV head and one chunk; two
    KV heads at two chunks over two launches, where short sequences leave the second chunk empty; and, at one chunk, a
    negative K descale far past the exact-exponent bound (the other exponent form and score sign), whose O is compared only
    between launches (an FP32 LSE of that size has no resolution, and the reference's one-hot rows flip on rounding ties)."""
    import types

    from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_swap_ab import contract

    _device(FP8_CCS)
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    declared = 2048
    lens = [2048, 1000, 0, 129, 1536, 64, 2047, 1]
    concurrent = torch.cuda.Stream()
    noise = torch.zeros(1 << 24, device="cuda")
    cases = (
        ((8, 1), 1, (1.0, 1.0, 1.0, 1.0), True),
        ((8, 1), 1, (1.0, -(2.0**34), 1.0, 1.0), False),
        ((16, 2), 2, (1.0, 1.0, 1.0, 1.0), True),
    )
    for heads, split, scales, checked in cases:
        # One 64-row unit (40 packed rows) per sequence and KV head, so a batch of b launches b x KV heads x split CTAs.
        n = -(-(contract.PERSIST_WAVES * sms + sms // 2 + 7) // (heads[1] * split))
        knobs = types.SimpleNamespace(pack_gqa=True, split_kv=split, cluster_reduce=None)
        geometry = types.SimpleNamespace(decode_q_tile=64)
        facts = lambda b: types.SimpleNamespace(b=b, h_q=heads[0], h_kv=heads[1], s_q=5, s_kv=declared, device_sm_count=sms)  # noqa: E731
        assert contract.persist_fields(facts(n), knobs, geometry) == dict(persist=True)
        assert contract.persist_fields(facts(len(lens)), knobs, geometry) == dict(persist=False)
        rest = [1 + i % (len(lens) - 1) for i in range(n - 3)]
        order = [0] + rest[: n // 2] + [0] + rest[n // 2 :] + [0]
        runner = Fp8Runner(d=128, s_q=5, heads=heads, page=16, declared=declared, lens=lens, seed=467, scales=scales, stats=checked)
        record = _record(split, runner.pack, False if split > 1 else None, 64)
        where = f"heads {heads}, split {split}, scales {scales}"

        def outputs(t, label):
            return snapshot(runner.check(t, label) if checked else dict(o=t["o_store"][:, : runner.s_q]))

        alone, pack, t = _fp8_graph(runner, list(range(len(lens))), record)
        _execute_graph(alone, pack, t, 0)
        assert not alone._compiled_plans[0]._compiled.implementation_config["persistent"]
        target = outputs(t, f"one CTA per unit, {where}")
        g, pack, t = _fp8_graph(runner, order, record)
        _execute_graph(g, pack, t, 0)
        assert g._compiled_plans[0]._compiled.implementation_config["persistent"], f"{n} sequences on {sms} SMs, {where}"
        first = outputs(t, f"persistent batch, {where}")
        for row, sequence in enumerate(order):
            assert_bitwise(
                {k: v[row : row + 1] for k, v in first.items()},
                {k: v[sequence : sequence + 1] for k, v in target.items()},
                f"sequence {sequence} at row {row} of {n}, {where}",
            )
        for i in range(2):
            # The side stream's kernels are queued ahead of the relaunch, so its CTAs land on SMs the noise still holds.
            concurrent.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(concurrent):
                for _ in range(256):
                    noise.add_(1)
            _execute_graph(g, pack, t, 0)
            assert_bitwise(outputs(t, f"relaunch {i + 1}"), first, f"relaunch {i + 1} of a fixed persistent batch, {where}")


def test_fp8_body64_persistent_split_index_past_int16():
    """A persistent 64-row plan at 40000 chunks: cluster launch control packs the chunk index into the upper 16 bits of a
    signed word, so a chunk past 32767 must decode to its own (empty) KV range, not a negative one."""
    _device(FP8_CCS)
    runner = Fp8Runner(d=128, s_q=5, heads=(8, 1), page=16, declared=2048, lens=[2048], seed=3)
    g, pack, t = _fp8_graph(runner, [0], _record(40000, runner.pack, False, 64))
    _execute_graph(g, pack, t, 0)
    assert g._compiled_plans[0]._compiled.implementation_config["persistent"]
    runner.check(t, "40000 chunks")


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("gpu_exclusive")
def test_fp8_body64_persistent_warm_stress():
    """A persistent 64-row CTA rewrites its row exchange and its scheduler response slots every unit after its first two
    (the release sites of the kernel's shared-memory table), so a grid of four waves of short units is stressed warm against
    the bytes a launch of one CTA per sequence stores."""
    from warm_stress import StressCase, assert_warm_stress

    _device(FP8_CCS)
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    lens = [513, 129, 1, 257, 0, 384]
    runner = Fp8Runner(d=128, s_q=5, heads=(8, 1), page=16, declared=1024, lens=lens, seed=89, margin=0)
    alone, pack, t = _fp8_graph(runner, list(range(len(lens))), _record(1, runner.pack, None, 64))
    _execute_graph(alone, pack, t, 0)
    assert not alone._compiled_plans[0]._compiled.implementation_config["persistent"]
    single = snapshot({"o": t["o_store"], "lse": t["lse_store"]})
    order = [i % len(lens) for i in range(4 * sms)]
    reference = {k: v.index_select(0, torch.tensor(order, device=v.device)) for k, v in single.items()}
    g, pack, t = _fp8_graph(runner, order, _record(1, runner.pack, None, 64))
    _execute_graph(g, pack, t, 0)
    assert g._compiled_plans[0]._compiled.implementation_config["persistent"], f"{len(order)} short units on {sms} SMs"
    runner.check(t, "stress batch")
    ws = torch.full((-(-max(g.get_workspace_size(), 16) // 4),), WS_POISON, device="cuda")

    def launch():
        g.execute(pack, ws.view(torch.uint8))

    assert_warm_stress(
        StressCase(
            "FP8 D128 64-row decode, persistent CTAs",
            launch,
            {"o": t["o_store"], "lse": t["lse_store"]},
            thread_blocks=len(order),
            refills_per_launch=2,
            reference=reference,
        ),
        warm=256,
        poisoned=256,
    )


def test_fp8_body64_cluster_bound_fits_the_device():
    """The 64-row body's in-launch bound (one wave of one-SM clusters, scaled from the capability's measured parts) never
    exceeds the clusters the device runs at once."""
    import types

    from cudnn.frost.occupancy import max_active_clusters
    from cudnn.sdpa.fwd import heuristics as heur

    _device(FP8_CCS)
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    facts = types.SimpleNamespace(device_cc=(props.major, props.minor), device_sm_count=props.multi_processor_count)
    for split in (2, 4, 8, 16):
        bound = heur.resident_clusters(facts, split, 1)
        assert 0 < bound <= max_active_clusters(split), (split, bound, max_active_clusters(split))
