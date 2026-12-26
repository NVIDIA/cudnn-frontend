# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bytewise repeatability and batch invariance of the SM80 forward over FP8 K/V under FP16/BF16 Q (graph API).

The SM80 owner widens E4M3/E5M2 K/V to the Q dtype on load (``f16_k_prefetch``); per-tensor ``descale_k`` / ``descale_v``
are runtime values. Each record is quantized once; its bytes, lengths and descales stay fixed across batch changes."""

import math
import types

import pytest
import torch

import cudnn
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from frost_test_utils import _SM, requires_dsl, sm80_owner

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM not in (80, 86, 89), reason="requires a cc 8.0 / 8.6 / 8.9 device")]

_KV = {torch.float8_e4m3fn: cudnn.data_type.FP8_E4M3, torch.float8_e5m2: cudnn.data_type.FP8_E5M2}
_IO = {torch.bfloat16: cudnn.data_type.BFLOAT16, torch.float16: cudnn.data_type.HALF}
H, HK, S_KV, PAGE = 8, 2, 640, 16
LENGTHS = (640, 563, 301)
DK, DV = 0.75, 1.5


class _Plan:
    """One built SM80 plan over ``batch`` slots; ``plan`` pins the (engine, knobs) of another batch size's plan."""

    def __init__(self, q_dtype, kv_dtype, d, s_q, paged, batch, plan=None):
        self.batch, self.s_q, self.d, self.paged = batch, s_q, d, paged
        self.q = torch.empty(batch, s_q, H, d, dtype=q_dtype, device="cuda").permute(0, 2, 1, 3)
        pages = S_KV // PAGE
        kv_shape = (batch * pages, HK, PAGE, d) if paged else (batch, HK, S_KV, d)
        self.k = torch.empty(kv_shape, dtype=kv_dtype, device="cuda")
        self.v = torch.empty_like(self.k)
        self.lq = torch.full((batch, 1, 1, 1), s_q, dtype=torch.int32, device="cuda")
        self.lk = torch.empty((batch, 1, 1, 1), dtype=torch.int32, device="cuda")
        self.table = torch.empty((batch, 1, pages, 1), dtype=torch.int32, device="cuda") if paged else None
        self.o = torch.empty_like(self.q)
        self.stats = torch.empty(batch, H, s_q, 1, dtype=torch.float32, device="cuda")
        g = cudnn.pygraph(io_data_type=_IO[q_dtype], intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        tq, tk, tv, tlq, tlk = (g.tensor_like(x) for x in (self.q, self.k, self.v, self.lq, self.lk))
        tk.set_data_type(_KV[kv_dtype])
        tv.set_data_type(_KV[kv_dtype])
        self.map = {tq: self.q, tk: self.k, tv: self.v, tlq: self.lq, tlk: self.lk}
        kw = {}
        if paged:
            tt = g.tensor_like(self.table)
            kw = dict(paged_attention_k_table=tt, paged_attention_v_table=tt, paged_attention_max_seq_len_kv=S_KV)
            self.map[tt] = self.table
        for name, value in (("descale_k", DK), ("descale_v", DV)):
            node = g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
            kw[name], self.map[node] = node, torch.full((1, 1, 1, 1), value, dtype=torch.float32)
        to, ts = g.sdpa(
            q=tq,
            k=tk,
            v=tv,
            generate_stats=True,
            attn_scale=d**-0.5,
            use_causal_mask_bottom_right=True,
            use_padding_mask=True,
            seq_len_q=tlq,
            seq_len_kv=tlk,
            **kw,
        )
        to.set_output(True).set_dim(list(self.o.shape)).set_stride(list(self.o.stride()))
        ts.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        self.to, self.ts = to, ts
        g.validate()
        g.build_operation_graph()
        if plan is None:
            g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
            g.check_support()
            names = [g.get_plan_name_at_index(i) for i in range(g.get_execution_plan_count())]
            owner = sm80_owner(d, d, types.SimpleNamespace(b=batch, h_q=H, s_q=s_q, has_paged_kv=paged))
            self.index = next(i for i, n in enumerate(names) if n.startswith(owner))
        else:
            # Pinned by engine and knobs: the heuristics' candidate list depends on the batch size.
            g.create_execution_plan(*plan)
            g.check_support()
            self.index = 0
        self.name = g.get_plan_name_at_index(self.index)
        self.plan = g.get_engine_and_knobs_at_index(self.index)
        g.build_plan_at_index(self.index)
        self.ws = torch.empty(max(g.get_workspace_size_plan_at_index(self.index), 1), dtype=torch.uint8, device="cuda")
        self.graph = g

    def bind(self, records, order):
        """Slot ``i`` holds record ``order[i]``; paged slots take pages in reverse slot order so placement differs."""
        pages = S_KV // PAGE
        for slot, index in enumerate(order):
            q, k, v = records[index]
            self.q[slot].copy_(q)
            self.lk[slot] = LENGTHS[index]
            if self.paged:
                first = (self.batch - 1 - slot) * pages
                ids = torch.arange(first, first + pages, dtype=torch.int32, device="cuda").flip(0)
                self.table[slot, 0, :, 0] = ids
                for dst, src in ((self.k, k), (self.v, v)):
                    dst.view(torch.uint8)[ids.long()] = src.view(torch.uint8).view(HK, pages, PAGE, self.d).transpose(0, 1)
            else:
                self.k[slot].copy_(k)
                self.v[slot].copy_(v)

    def launch(self, o=None, stats=None, ws=None):
        bufs = dict(self.map)
        bufs[self.to] = self.o if o is None else o
        bufs[self.ts] = self.stats if stats is None else stats
        self.graph.execute_plan_at_index(bufs, self.ws if ws is None else ws, index=self.index)


def _records(q_dtype, kv_dtype, d, s_q):
    rng = torch.Generator().manual_seed(4127)
    out = []
    for _ in LENGTHS:
        q = torch.randn(H, s_q, d, generator=rng).to(q_dtype).cuda()
        k = (torch.randn(HK, S_KV, d, generator=rng) * 2).to(kv_dtype).cuda()
        v = torch.randn(HK, S_KV, d, generator=rng).to(kv_dtype).cuda()
        out.append((q, k, v))
    return out


def _reference(record, length, s_q):
    q, k, v = (x.double().cpu() for x in record)
    k, v = k[:, :length].repeat_interleave(H // HK, 0) * DK, v[:, :length].repeat_interleave(H // HK, 0) * DV
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    qp, kp = torch.arange(s_q)[:, None] + length - s_q, torch.arange(length)[None, :]
    scores.masked_fill_(kp > qp, -torch.inf)
    lse = scores.logsumexp(-1)
    return torch.exp(scores - lse[..., None]) @ v, lse


_CASES = [
    pytest.param(torch.bfloat16, torch.float8_e4m3fn, 128, 4, False, id="bf16-e4m3-d128-dense-q4"),
    pytest.param(torch.float16, torch.float8_e5m2, 64, 1, True, id="f16-e5m2-d64-paged-q1"),
    pytest.param(torch.bfloat16, torch.float8_e5m2, 128, 192, True, id="bf16-e5m2-d128-paged-q192"),
    pytest.param(torch.float16, torch.float8_e4m3fn, 64, 192, False, id="f16-e4m3-d64-dense-q192"),
]


@pytest.mark.parametrize("q_dtype,kv_dtype,d,s_q,paged", _CASES)
def test_fp8_kv_forward_determinism(q_dtype, kv_dtype, d, s_q, paged):
    records = _records(q_dtype, kv_dtype, d, s_q)
    big = _Plan(q_dtype, kv_dtype, d, s_q, paged, batch=5)
    alone = _Plan(q_dtype, kv_dtype, d, s_q, paged, batch=1, plan=big.plan)
    assert alone.name == big.name, (alone.name, big.name)
    alone.bind(records, (0,))
    inputs = [x.clone() for x in (alone.q, alone.k, alone.v)]

    def fresh():
        o, stats = torch.empty_like(alone.o), torch.empty_like(alone.stats)
        alone.launch(o, stats, torch.full_like(alone.ws, 255))
        return {"o": o[0], "stats": stats[0]}

    expected = assert_replays(fresh, repeats=8)
    ref_o, ref_lse = _reference(records[0], LENGTHS[0], s_q)
    torch.testing.assert_close(expected["o"].cpu().double(), ref_o, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(expected["stats"].cpu().double()[..., 0], ref_lse, atol=2e-3, rtol=1e-3)
    for got, want in zip((alone.q, alone.k, alone.v), inputs):
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8)), "input mutated"

    # Concurrent GPU work on another stream while the batch runs.
    side = torch.cuda.Stream()
    noise = torch.randn(2048, 2048, device="cuda")
    for order in ((0, 1, 2, 1, 2), (1, 2, 0, 0, 1), (2, 2, 1, 1, 0)):
        big.bind(records, order)
        with torch.cuda.stream(side):
            for _ in range(4):
                noise = noise @ noise.T * 1e-3
        big.ws.fill_(127)
        big.launch()
        torch.cuda.synchronize()
        for slot, index in enumerate(order):
            if index == 0:
                assert_bitwise(snapshot({"o": big.o[slot], "stats": big.stats[slot]}), expected, f"order {order} slot {slot}")

    # Changed neighbors leave slot 4 (record 0) unchanged.
    big.bind(records, (1, 2, 1, 2, 0))
    big.q[:4].mul_(-1)
    # Paged slot 4 owns pages [0, S_KV / PAGE) (bind assigns pages in reverse slot order).
    neighbors = big.k[S_KV // PAGE :] if paged else big.k[:4]
    neighbors.copy_(neighbors.float().mul(-0.5).to(kv_dtype))
    big.launch()
    torch.cuda.synchronize()
    assert_bitwise(snapshot({"o": big.o[4], "stats": big.stats[4]}), expected, "changed neighbors")
    tag = f"sdpa-sm80-fp8kv-{str(q_dtype)[6:]}-{str(kv_dtype)[6:]}-d{d}-q{s_q}-{'paged' if paged else 'dense'}"
    q, k, v = records[0]
    assert_golden(tag, {"q": q.cpu(), "k": k.cpu().view(torch.uint8), "v": v.cpu().view(torch.uint8)}, expected)


@pytest.mark.parametrize("paged", [False, True], ids=["dense", "paged"])
def test_fp8_kv_warm_stress(paged):
    """The raw FP8 ring takes one K+V tile per KV tile; 640 keys refill its slots ten times per CTA at tile N 64."""
    from warm_stress import StressCase, assert_warm_stress

    q_dtype, kv_dtype, d, s_q = torch.bfloat16, torch.float8_e4m3fn, 128, 64
    records = _records(q_dtype, kv_dtype, d, s_q)
    b = 2 * torch.cuda.get_device_properties(0).multi_processor_count // H
    plan = _Plan(q_dtype, kv_dtype, d, s_q, paged, batch=b)
    plan.bind(records, [0] * b)
    alone = _Plan(q_dtype, kv_dtype, d, s_q, paged, batch=1, plan=plan.plan)
    assert alone.name == plan.name, (alone.name, plan.name)
    alone.bind(records, (0,))
    alone.launch()
    torch.cuda.synchronize()
    o = torch.empty(b, s_q, H, d, dtype=q_dtype, device="cuda")
    stats = torch.empty(b, H, s_q, 1, dtype=torch.float32, device="cuda")
    o_view = o.permute(0, 2, 1, 3)

    def launch():
        plan.launch(o_view, stats)

    reference = {"o": alone.o.permute(0, 2, 1, 3).expand(b, -1, -1, -1).contiguous(), "stats": alone.stats.expand(b, -1, -1, -1).contiguous()}
    assert_warm_stress(
        StressCase(
            f"SM80 FP8 K/V D{d} Q{s_q} {'paged' if paged else 'dense'}",
            launch,
            {"o": o, "stats": stats},
            thread_blocks=b * H,
            refills_per_launch=S_KV // 64,
            reference=reference,
        ),
        warm=512,
        poisoned=512,
    )
