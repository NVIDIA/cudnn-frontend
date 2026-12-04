# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batches, runners and an independent fp32 reference for the batch-invariant attention tests.

A :class:`Problem` holds one batch twice: as a paged KV cache (each request's pages in a random order of a pool whose unused
pages and unused page tails hold NaN, so a read of a key outside the request shows in the output) and as the same keys packed
along the token axis (ragged). A token's key and value are the same values in both layouts, so the three operations must give
the same bits for the same token. :meth:`Problem.subset` rebuilds a batch from some of the requests -- same data, a new page
placement -- for the batch-invariance checks.

:func:`reference` is a plain fp32 torch attention over the dequantized keys and values, written from the class's stated
semantics (bottom-right causal rows, the window, the non-causal rows, the custom mask, sinks, the LSE); it shares no code with
the kernels or their specification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import torch

import cudnn

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
FP8_MAX = {E4M3: 448.0, E5M2: 57344.0}
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
LOG2E = 1.0 / math.log(2.0)


def bits(t: torch.Tensor) -> torch.Tensor:
    """The raw bytes of ``t`` (a byte comparison never equates -0 with +0 or two NaN payloads)."""
    return t.detach().contiguous().view(torch.uint8)


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(bits(a), bits(b))


def assert_same_bits(a: torch.Tensor, b: torch.Tensor, what: str) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype, f"{what}: {tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}"
    diff = torch.count_nonzero(bits(a) != bits(b)).item()
    assert diff == 0, f"{what}: {diff} of {bits(a).numel()} bytes differ"


def nvfp4_dequant(codes: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """fp32 values of packed e2m1 codes (two per byte, the low nibble is the even element) times their e4m3 block scale of
    16 elements."""
    lut = torch.tensor(E2M1_VALUES, device=codes.device)
    lo, hi = lut[(codes & 0xF).long()], lut[(codes >> 4).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(*codes.shape[:-1], codes.shape[-1] * 2)
    return vals * sf.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)


@dataclass
class Problem:
    """One batch as a paged cache and as packed K / V. ``q_lens`` / ``kv_lens``: per request; the query tokens are the last
    ``q_len`` of the ``kv_len`` positions. ``kv_dtype``: bf16, an fp8 dtype (quantized per tensor with ``k_scale`` /
    ``v_scale``), ``"nvfp4"`` (random packed codes and e4m3 block scales, per-tensor scales) or ``"e4m3th"`` /
    ``"e5m2th"`` (fp8 codes with one float32 scale per token and KV head)."""

    q_lens: List[int]
    kv_lens: List[int]
    Hq: int = 8
    Hkv: int = 2
    D: int = 128
    page: int = 16
    seed: int = 0
    kv_dtype: object = torch.bfloat16
    device: str = "cuda"
    # filled by __post_init__
    q: torch.Tensor = field(init=False)
    k_req: List[torch.Tensor] = field(init=False)  # per request: (kv_len, Hkv, W) cache elements
    v_req: List[torch.Tensor] = field(init=False)
    k_sf_req: List[Optional[torch.Tensor]] = field(init=False)  # NVFP4 block scales / token-head scales per request
    v_sf_req: List[Optional[torch.Tensor]] = field(init=False)
    k_scale: Optional[float] = field(init=False, default=None)
    v_scale: Optional[float] = field(init=False, default=None)

    def __post_init__(self):
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        D, Hq, Hkv = self.D, self.Hq, self.Hkv
        total_q = sum(self.q_lens)
        self.q = (torch.randn(total_q, Hq, D, generator=g) * 1.5).to(torch.bfloat16).to(self.device)
        k = [(torch.randn(n, Hkv, D, generator=g) * 1.5).to(torch.bfloat16) for n in self.kv_lens]
        v = [(torch.randn(n, Hkv, D, generator=g) * 1.5).to(torch.bfloat16) for n in self.kv_lens]
        self.k_sf_req = [None] * len(k)
        self.v_sf_req = [None] * len(k)
        fmt = self.kv_dtype
        if fmt in (E4M3, E5M2, "e4m3th", "e5m2th"):
            dt = {"e4m3th": E4M3, "e5m2th": E5M2}.get(fmt, fmt)
            lim = FP8_MAX[dt]
            if fmt in (E4M3, E5M2):
                # binary32 scales, as a serving engine's fp32 scale tensors hold them
                amax_k = max((t.float().abs().amax().item() for t in k if t.numel()), default=1.0)
                amax_v = max((t.float().abs().amax().item() for t in v if t.numel()), default=1.0)
                self.k_scale = float(torch.tensor(amax_k / lim, dtype=torch.float32))
                self.v_scale = float(torch.tensor(amax_v / lim, dtype=torch.float32))
                k = [(t.float() / self.k_scale).clamp(-lim, lim).to(dt) for t in k]
                v = [(t.float() / self.v_scale).clamp(-lim, lim).to(dt) for t in v]
            else:
                # one scale per (token, KV head): the token's amax over the head dim
                def th(t):
                    sf = (t.float().abs().amax(-1) / lim).clamp_min(2.0**-20)
                    return (t.float() / sf[..., None]).clamp(-lim, lim).to(dt), sf

                kq = [th(t) for t in k]
                vq = [th(t) for t in v]
                k, self.k_sf_req = [a for a, _ in kq], [b for _, b in kq]
                v, self.v_sf_req = [a for a, _ in vq], [b for _, b in vq]
        elif fmt == "nvfp4":
            self.k_scale, self.v_scale = 0.75, 1.5

            def fp4(n):
                codes = torch.randint(0, 256, (n, Hkv, D // 2), generator=g, dtype=torch.uint8)
                # finite positive e4m3 block scales (exponent bytes 0x20..0x47: 2^-3 .. 2^1.x)
                sf = torch.randint(0x20, 0x48, (n, Hkv, D // 16), generator=g, dtype=torch.uint8)
                return codes, sf

            kq = [fp4(n) for n in self.kv_lens]
            vq = [fp4(n) for n in self.kv_lens]
            k, self.k_sf_req = [a for a, _ in kq], [b for _, b in kq]
            v, self.v_sf_req = [a for a, _ in vq], [b for _, b in vq]
        self.k_req = [t.to(self.device) for t in k]
        self.v_req = [t.to(self.device) for t in v]
        self.k_sf_req = [None if t is None else t.to(self.device) for t in self.k_sf_req]
        self.v_sf_req = [None if t is None else t.to(self.device) for t in self.v_sf_req]
        self._build_layouts(g)

    # ------------------------------------------------------------------ the two layouts
    @property
    def cache_dtype(self) -> torch.dtype:
        return {"nvfp4": torch.uint8, "e4m3th": E4M3, "e5m2th": E5M2}.get(self.kv_dtype, self.kv_dtype)

    @property
    def plan_kv_dtype(self):
        return self.cache_dtype

    @property
    def token_head(self) -> bool:
        return self.kv_dtype in ("e4m3th", "e5m2th")

    def _poison(self, shape, dtype):
        """A pool of ``shape`` whose every element is NaN (fp8 / bf16) or the NaN-free byte 0xFF for NVFP4 (a code of -6)."""
        if dtype == torch.uint8:
            return torch.full(shape, 0xFF, dtype=torch.uint8, device=self.device)
        return torch.full(shape, float("nan"), dtype=torch.float32, device=self.device).to(dtype)

    def _build_layouts(self, g):
        page = self.page
        n_pages = [(L + page - 1) // page for L in self.kv_lens]
        pool_pages = sum(n_pages) + 5
        perm = torch.randperm(pool_pages, generator=g).tolist()
        self.kv_indices = torch.tensor(perm[: sum(n_pages)], dtype=torch.int32)
        self.kv_indptr = torch.tensor([0] + torch.tensor(n_pages, dtype=torch.int64).cumsum(0).tolist(), dtype=torch.int32)
        self.kv_last = torch.tensor([L - (n - 1) * page if n else 0 for L, n in zip(self.kv_lens, n_pages)], dtype=torch.int32)
        self.qo_indptr = torch.tensor([0] + torch.tensor(self.q_lens, dtype=torch.int64).cumsum(0).tolist(), dtype=torch.int32)
        self.kv_indptr_rag = torch.tensor([0] + torch.tensor(self.kv_lens, dtype=torch.int64).cumsum(0).tolist(), dtype=torch.int32)
        W = self.k_req[0].shape[-1] if self.k_req else (self.D // 2 if self.kv_dtype == "nvfp4" else self.D)
        dt = self.cache_dtype
        self.k_pool = self._poison((pool_pages, page, self.Hkv, W), dt)
        self.v_pool = self._poison((pool_pages, page, self.Hkv, W), dt)
        sf_w = {"nvfp4": self.D // 16}.get(self.kv_dtype)
        if sf_w is not None:
            # unused scale slots hold a large finite e4m3 scale (0x7E: 448): a read of one shows as a huge value
            self.k_sf_pool = torch.full((pool_pages, page, self.Hkv, sf_w), 0x7E, dtype=torch.uint8, device=self.device)
            self.v_sf_pool = torch.full((pool_pages, page, self.Hkv, sf_w), 0x7E, dtype=torch.uint8, device=self.device)
        elif self.token_head:
            self.k_sf_pool = torch.full((pool_pages, page, self.Hkv), float("nan"), device=self.device)
            self.v_sf_pool = torch.full((pool_pages, page, self.Hkv), float("nan"), device=self.device)
        else:
            self.k_sf_pool = self.v_sf_pool = None
        for r, L in enumerate(self.kv_lens):
            pages = self.kv_indices[int(self.kv_indptr[r]) : int(self.kv_indptr[r + 1])].long().to(self.device)
            for i in range(len(pages)):
                lo, hi = i * page, min(L, (i + 1) * page)
                self.k_pool[pages[i], : hi - lo] = self.k_req[r][lo:hi]
                self.v_pool[pages[i], : hi - lo] = self.v_req[r][lo:hi]
                if self.k_sf_pool is not None:
                    self.k_sf_pool[pages[i], : hi - lo] = self.k_sf_req[r][lo:hi]
                    self.v_sf_pool[pages[i], : hi - lo] = self.v_sf_req[r][lo:hi]
        empty = (0, self.Hkv, W)
        self.k_rag = torch.cat(self.k_req) if self.k_req else torch.empty(empty, dtype=dt, device=self.device)
        self.v_rag = torch.cat(self.v_req) if self.v_req else torch.empty(empty, dtype=dt, device=self.device)
        if self.k_sf_pool is not None:
            self.k_sf_rag = torch.cat(self.k_sf_req).contiguous()
            self.v_sf_rag = torch.cat(self.v_sf_req).contiguous()

    def cache(self, layout: str = "NHD"):
        if layout == "NHD":
            return self.k_pool, self.v_pool
        return self.k_pool.transpose(1, 2).contiguous(), self.v_pool.transpose(1, 2).contiguous()

    def cache_sf(self, layout: str = "NHD"):
        if self.k_sf_pool is None:
            return None
        if layout == "NHD" or self.token_head:
            if self.token_head and layout == "HND":
                return self.k_sf_pool.transpose(1, 2), self.v_sf_pool.transpose(1, 2)
            return self.k_sf_pool, self.v_sf_pool
        return self.k_sf_pool.transpose(1, 2).contiguous(), self.v_sf_pool.transpose(1, 2).contiguous()

    def ragged(self, layout: str = "NHD"):
        if layout == "NHD":
            return self.k_rag, self.v_rag
        return self.k_rag.transpose(0, 1).contiguous(), self.v_rag.transpose(0, 1).contiguous()

    def ragged_sf(self, layout: str = "NHD"):
        if self.k_sf_pool is None:
            return None
        if layout == "NHD":
            return self.k_sf_rag, self.v_sf_rag
        return self.k_sf_rag.transpose(0, 1), self.v_sf_rag.transpose(0, 1)

    def last_rows(self) -> torch.Tensor:
        """The packed row of every request's last query token."""
        return (self.qo_indptr[1:].long() - 1).to(self.device)

    def subset(self, order: Sequence[int], seed: int = 1) -> "Problem":
        """The requests ``order`` (repeats allowed) with the same queries, keys, values and scales, in a new page placement."""
        sub = Problem.__new__(Problem)
        sub.__dict__.update({k: v for k, v in self.__dict__.items() if k not in ("q",)})
        rows = [self.q[int(self.qo_indptr[r]) : int(self.qo_indptr[r + 1])] for r in order]
        sub.q_lens = [self.q_lens[r] for r in order]
        sub.kv_lens = [self.kv_lens[r] for r in order]
        sub.q = torch.cat(rows) if rows else self.q[:0]
        sub.k_req = [self.k_req[r] for r in order]
        sub.v_req = [self.v_req[r] for r in order]
        sub.k_sf_req = [self.k_sf_req[r] for r in order]
        sub.v_sf_req = [self.v_sf_req[r] for r in order]
        sub._build_layouts(torch.Generator(device="cpu").manual_seed(seed))
        return sub

    def joined(self, other: "Problem", seed: int = 2) -> "Problem":
        """This batch's requests followed by ``other``'s (same geometry and class), in a new page placement."""
        assert (self.Hq, self.Hkv, self.D, self.page, self.kv_dtype) == (other.Hq, other.Hkv, other.D, other.page, other.kv_dtype)
        assert self.k_scale == other.k_scale and self.v_scale == other.v_scale, "per-tensor scales must agree"
        sub = self.subset(range(len(self.q_lens)), seed=seed)
        sub.q_lens = sub.q_lens + other.q_lens
        sub.kv_lens = sub.kv_lens + other.kv_lens
        sub.q = torch.cat([sub.q, other.q])
        sub.k_req = sub.k_req + other.k_req
        sub.v_req = sub.v_req + other.v_req
        sub.k_sf_req = sub.k_sf_req + other.k_sf_req
        sub.v_sf_req = sub.v_sf_req + other.v_sf_req
        sub._build_layouts(torch.Generator(device="cpu").manual_seed(seed))
        return sub

    def rows_of(self, r: int) -> slice:
        return slice(int(self.qo_indptr[r]), int(self.qo_indptr[r + 1]))

    # ------------------------------------------------------------------ dequantized operands of the reference
    def dequant(self, r: int):
        """fp32 ``(kv_len, Hkv, D)`` keys and values of request ``r`` as the class reads them."""
        k, v = self.k_req[r], self.v_req[r]
        if self.kv_dtype == "nvfp4":
            return nvfp4_dequant(k, self.k_sf_req[r]) * self.k_scale, nvfp4_dequant(v, self.v_sf_req[r]) * self.v_scale
        if self.token_head:
            return k.float() * self.k_sf_req[r][..., None], v.float() * self.v_sf_req[r][..., None]
        if self.k_scale is not None:
            return k.float() * self.k_scale, v.float() * self.v_scale
        return k.float(), v.float()

    def scales(self):
        """The forward's scale arguments for the problem's class."""
        kw = {}
        if self.k_scale is not None:
            kw.update(k_scale=self.k_scale, v_scale=self.v_scale)
        return kw


# ---------------------------------------------------------------------------------------------------------------- reference
def visible_keys(q_len: int, kv_len: int, causal: bool, window_left: int, mask: Optional[torch.Tensor], device) -> torch.Tensor:
    """``(q_len, kv_len)`` bool: the keys each query row of a request sees."""
    pos_q = torch.arange(kv_len - q_len, kv_len, device=device)[:, None]
    pos_k = torch.arange(kv_len, device=device)[None, :]
    if mask is not None:
        vis = mask.reshape(q_len, kv_len).to(device=device, dtype=torch.bool)
    elif causal:
        vis = pos_k <= pos_q
    else:
        return torch.ones(q_len, kv_len, dtype=torch.bool, device=device)
    if window_left >= 0:
        vis = vis & (pos_k >= pos_q - window_left)
    return vis


def reference(
    pr: Problem,
    *,
    causal: bool = True,
    window_left: int = -1,
    sm_scale: Optional[float] = None,
    sinks: Optional[torch.Tensor] = None,
    masks: Optional[List[torch.Tensor]] = None,
):
    """fp32 ``(out, lse_ln)``: ``out`` ``(total_q, Hq, D)`` and the natural-log LSE ``(total_q, Hq)`` of every row (with the
    sink in it). A row without a visible key has ``out = 0`` and ``lse = -inf`` (with sinks: the sink's logit)."""
    D, Hq, Hkv = pr.D, pr.Hq, pr.Hkv
    scale = 1.0 / math.sqrt(D) if sm_scale is None else sm_scale
    outs, lses = [], []
    for r, (ql, kl) in enumerate(zip(pr.q_lens, pr.kv_lens)):
        q = pr.q[pr.rows_of(r)].float()
        if ql == 0:
            continue
        if kl == 0:
            outs.append(torch.zeros(ql, Hq, D, device=q.device))
            lse = torch.full((ql, Hq), float("-inf"), device=q.device)
            if sinks is not None:
                lse = sinks.float()[None].expand(ql, Hq).clone()
            lses.append(lse)
            continue
        k, v = pr.dequant(r)
        k = k.repeat_interleave(Hq // Hkv, 1)
        v = v.repeat_interleave(Hq // Hkv, 1)
        s = torch.einsum("qhd,khd->hqk", q.double(), k.double()) * scale
        vis = visible_keys(ql, kl, causal, window_left, None if masks is None else masks[r], q.device)
        s = s.masked_fill(~vis[None], float("-inf"))
        m = s.amax(-1, keepdim=True)
        if sinks is not None:
            m = torch.maximum(m, sinks.double()[:, None, None])
        m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        p = torch.exp(s - m_safe)
        denom = p.sum(-1, keepdim=True)
        if sinks is not None:
            denom = denom + torch.exp(sinks.double()[:, None, None] - m_safe)
        o = torch.einsum("hqk,khd->qhd", p / torch.where(denom > 0, denom, torch.ones_like(denom)), v.double())
        lse = (m_safe + torch.log(denom)).squeeze(-1).transpose(0, 1)
        lse = torch.where(denom.squeeze(-1).transpose(0, 1) > 0, lse, torch.full_like(lse, float("-inf")))
        outs.append(o.float())
        lses.append(lse.float())
    out = torch.cat(outs) if outs else pr.q.float()[:0]
    lse = torch.cat(lses) if lses else pr.q.float()[:0, :, 0]
    return out, lse


def assert_close_to_reference(out: torch.Tensor, ref: torch.Tensor, what: str, pr: Optional["Problem"] = None) -> None:
    """The bf16 output against the fp32 reference; no NaN anywhere. The class rounds the softmax weights to bf16 before the
    PV product, an error of up to ``2^-9`` of the largest ``|V|`` per row, and rounds the output to bf16: the absolute
    tolerance is ``max(2e-2, 2^-8 * max|V|)`` (``pr``'s dequantized values), the relative one ``2e-2``."""
    assert not torch.isnan(out.float()).any(), f"{what}: NaN in the output"
    atol = 2e-2
    if pr is not None:
        vmax = max((pr.dequant(r)[1].abs().max().item() for r, n in enumerate(pr.kv_lens) if n), default=0.0)
        atol = max(atol, vmax * 2.0**-8)
    torch.testing.assert_close(out.float(), ref, atol=atol, rtol=2e-2, msg=lambda m: f"{what}: {m}")


# ---------------------------------------------------------------------------------------------------------------- runners
def run_prefill_paged(pr: Problem, layout: str = "NHD", *, plan_kw=None, **forward_kw):
    plan = cudnn.ops.prefill_paged_plan(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        num_qo_heads=pr.Hq,
        num_kv_heads=pr.Hkv,
        head_dim=pr.D,
        page_size=pr.page,
        kv_data_type=pr.plan_kv_dtype,
        use_token_head_sf=pr.token_head,
        kv_layout=layout,
        **(plan_kw or {}),
    )
    k, v = pr.cache(layout)
    sf = pr.cache_sf(layout)
    return cudnn.ops.prefill_paged_forward(pr.q, k, v, plan, kv_cache_sf=sf, **pr.scales(), **forward_kw)


def run_prefill_ragged(pr: Problem, layout: str = "NHD", *, plan_kw=None, **forward_kw):
    plan = cudnn.ops.prefill_ragged_plan(
        pr.qo_indptr,
        pr.kv_indptr_rag,
        num_qo_heads=pr.Hq,
        num_kv_heads=pr.Hkv,
        head_dim=pr.D,
        kv_data_type=pr.plan_kv_dtype,
        use_token_head_sf=pr.token_head,
        kv_layout=layout,
        **(plan_kw or {}),
    )
    k, v = pr.ragged(layout)
    sf = pr.ragged_sf(layout)
    return cudnn.ops.prefill_ragged_forward(pr.q, k, v, plan, kv_cache_sf=sf, **pr.scales(), **forward_kw)


def run_decode_last(pr: Problem, layout: str = "NHD", *, plan_kw=None, **forward_kw):
    """Decode of every request's last query token over its whole cache."""
    plan = cudnn.ops.decode_paged_plan(
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        num_qo_heads=pr.Hq,
        num_kv_heads=pr.Hkv,
        head_dim=pr.D,
        page_size=pr.page,
        kv_data_type=pr.plan_kv_dtype,
        use_token_head_sf=pr.token_head,
        kv_layout=layout,
        **(plan_kw or {}),
    )
    k, v = pr.cache(layout)
    sf = pr.cache_sf(layout)
    q = pr.q[pr.last_rows()].contiguous()
    return cudnn.ops.decode_paged_forward(q, k, v, plan, kv_cache_sf=sf, **pr.scales(), **forward_kw)
