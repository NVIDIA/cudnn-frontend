# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Determinism of the absorbed-MLA decode bodies (sdpa_fwd_sm100_mla_decode / _fp8) through the public graph.

Forward only; the bodies have no backward. The plan is pinned by an explicit (engine_id, knobs) record, so the split count
stays fixed across batch changes; the default split follows the batch size and is a different plan. Each request's
Q, pages and length are drawn once and preserved when requests are reordered, duplicated or packed with neighbours.
Amax_O is a whole-batch reduction, not a per-row output: it is checked against the reference, not across batches.
"""

import math

import pytest
import torch

from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from frost_test_utils import requires_dsl, requires_pre_rubin_blackwell

LATENT, ROPE, PAGE = 512, 64, 64
LENGTHS = [1100, 257, 64, 1, 700]
CASES = [
    ("bf16", "bf16", 128, 1, 1),
    ("bf16", "bf16", 128, 2, 4),
    ("f16", "f16", 16, 1, 4),
    ("e4m3", "bf16", 128, 1, 4),
    ("e4m3", "e4m3", 16, 2, 1),
]
IDS = ["bf16-h128-q1-split1", "bf16-h128-q2-split4", "f16-h16-q1-split4", "e4m3-bf16-h128-q1-split4", "e4m3-e4m3-h16-q2-split1-amax"]
_DT = {"bf16": torch.bfloat16, "f16": torch.float16, "e4m3": torch.float8_e4m3fn}


def _runner(dtype, out, heads, s_q, split):
    import cudnn
    from cudnn.engines.manifest import family_for

    fp8 = dtype == "e4m3"
    tdt, odt = _DT[dtype], _DT[out]
    rng = torch.Generator().manual_seed(20261201)
    pages = [-(-n // PAGE) for n in LENGTHS]
    pool = sum(pages) + 9
    # Each source is drawn and quantized once on CPU; batches only reorder and duplicate it.
    kv = (torch.randn(pool, 1, PAGE, LATENT + ROPE, generator=rng) * 0.5).to(tdt).cuda()
    q = (torch.randn(len(LENGTHS), s_q, heads, LATENT + ROPE, generator=rng) * 0.5).to(tdt).cuda()
    perm = torch.randperm(pool, generator=rng).int()
    max_pages = max(pages) + 2
    tables, start = [], 0
    for n in pages:
        row = torch.full((max_pages,), -1, dtype=torch.int32)
        row[:n] = perm[start : start + n]
        tables.append(row)
        start += n
    table = torch.stack(tables).cuda()
    scales = {n: torch.full((1, 1, 1, 1), v, device="cuda") for n, v in (("dq", 0.75), ("dk", 1.25), ("dv", 0.5), ("ds", 1.0), ("ss", 1.0), ("so", 2.0))}
    inputs = {"kv": kv, "q": q, "table": table, **scales}
    before = snapshot(inputs)
    scale = 1 / math.sqrt(192)
    record = {
        cudnn.knob_type.SPLIT_KV: split,
        cudnn.knob_type.TILE_M: 128,
        cudnn.knob_type.TILE_N: 128,
        cudnn.knob_type.TILE_CGA_M: 2,
        cudnn.knob_type.PACK_GQA: 1,
        cudnn.knob_type.SCHED_POLICY: 0,
    }
    want_amax = fp8 and out == "e4m3"

    def run(order):
        idx = torch.tensor(order, device="cuda")
        b = len(order)
        qb = torch.empty(b, s_q, heads, LATENT + ROPE, device="cuda", dtype=tdt)
        qb.copy_(q.index_select(0, idx))
        qb = qb.transpose(1, 2)
        ob = torch.full((b, s_q, heads, LATENT), 100, device="cuda", dtype=odt).transpose(1, 2)
        tb = table.index_select(0, idx).view(b, 1, max_pages, 1)
        kl = torch.tensor([max(LENGTHS[i], s_q) for i in order], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
        ql = torch.full_like(kl, s_q)
        amax = torch.full((1, 1, 1, 1), 999.0, device="cuda")
        io = cudnn.data_type.FP8_E4M3 if fp8 else (cudnn.data_type.BFLOAT16 if tdt == torch.bfloat16 else cudnn.data_type.HALF)
        graph = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        v_pool = kv[..., :LATENT]
        t = {n: graph.tensor_like(x) for n, x in (("q", qb), ("k", kv), ("v", v_pool), ("ql", ql), ("kl", kl), ("kt", tb), ("vt", tb))}
        common = dict(
            use_padding_mask=True,
            seq_len_q=t["ql"],
            seq_len_kv=t["kl"],
            paged_attention_k_table=t["kt"],
            paged_attention_v_table=t["vt"],
            paged_attention_max_seq_len_kv=max_pages * PAGE,
            attn_scale=scale,
        )
        if fp8:
            ts = {n: graph.tensor_like(x) for n, x in scales.items()}
            mask = {"use_causal_mask_bottom_right": True} if s_q > 1 else {}
            ret = graph.sdpa_fp8(
                q=t["q"],
                k=t["k"],
                v=t["v"],
                descale_q=ts["dq"],
                descale_k=ts["dk"],
                descale_v=ts["dv"],
                descale_s=ts["ds"],
                scale_s=ts["ss"],
                scale_o=ts["so"],
                is_inference=True,
                name="sdpa_fp8",
                **mask,
                **common,
            )
            to, ta = ret[0], ret[3]
            if want_amax:
                ta.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
        else:
            mask = {"diagonal_band_right_bound": 0, "diagonal_alignment": cudnn.diagonal_alignment.BOTTOM_RIGHT} if s_q > 1 else {}
            to, _ = graph.sdpa(name="sdpa", q=t["q"], k=t["k"], v=t["v"], generate_stats=False, **mask, **common)
        to.set_output(True).set_dim(ob.size()).set_stride(ob.stride()).set_data_type(
            cudnn.data_type.FP8_E4M3 if odt == torch.float8_e4m3fn else (cudnn.data_type.BFLOAT16 if odt == torch.bfloat16 else cudnn.data_type.HALF)
        )
        graph.validate()
        graph.build_operation_graph()
        name = "sdpa_fwd_sm100_mla_decode_fp8" if fp8 else "sdpa_fwd_sm100_mla_decode"
        graph.create_execution_plan(family_for(graph).offered_ids()[name], record)
        graph.select_plan(0)
        graph.check_support()
        graph.build_plans()
        assert graph.get_plan_name_at_index(0).startswith(name) and f"SPLIT_KV={split}," in graph.get_plan_name_at_index(0)
        ws = torch.empty(max(1, graph.get_workspace_size()), dtype=torch.uint8, device="cuda")
        pack = {t["q"]: qb, t["k"]: kv, t["v"]: v_pool, t["ql"]: ql, t["kl"]: kl, t["kt"]: tb, t["vt"]: tb, to: ob}
        if fp8:
            pack.update({ts[n]: x for n, x in scales.items()})
            if want_amax:
                pack[ta] = amax
        graph.execute(pack, ws)
        torch.cuda.synchronize()
        result = {"o": ob}
        _check(order, ob, amax if want_amax else None)
        assert_bitwise(snapshot(inputs), before, "input mutation")
        return result

    def _check(order, ob, amax):
        dq, dk, dv, so = (0.75, 1.25, 0.5, 2.0) if fp8 else (1.0, 1.0, 1.0, 1.0)
        expected = torch.zeros(ob.shape, dtype=torch.float64)
        for row, i in enumerate(order):
            n = max(LENGTHS[i], s_q)
            rows = kv[table[i, : -(-n // PAGE)].long(), 0].reshape(-1, LATENT + ROPE)[:n].cpu().double()
            s = q[i].transpose(0, 1).cpu().double() @ rows.t() * (scale * dq * dk)
            keep = torch.arange(n)[None, :] <= (n - s_q + torch.arange(s_q))[:, None]
            s = s.masked_fill(~keep[None], -torch.inf)
            expected[row] = s.softmax(-1) @ rows[:, :LATENT] * dv
        got = ob.cpu().double() / so
        tol = 0.12 if fp8 else 0.02
        torch.testing.assert_close(got, expected, atol=tol, rtol=0.12 if fp8 else 0.02)
        if amax is not None:
            assert abs(amax.item() - expected.abs().max().item()) <= 0.03 * expected.abs().max().item()

    return run, inputs


@pytest.mark.L0
@requires_dsl
@requires_pre_rubin_blackwell
@pytest.mark.parametrize("dtype,out,heads,s_q,split", CASES, ids=IDS)
def test_mla_decode_replay_and_batch_invariance(dtype, out, heads, s_q, split):
    run, _ = _runner(dtype, out, heads, s_q, split)
    target = assert_replays(lambda: run([0]), repeats=4)
    for order in ([1, 0, 2], [2, 1, 0], [0, 1, 0, 2, 3], [4, 0, 3], [3] * 40 + [0] + [1] * 40):
        actual = snapshot(run(order))
        for row, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise({"o": actual["o"][row : row + 1]}, target, f"batch row {row} of {order[:8]}")


@pytest.mark.L0
@requires_dsl
@requires_pre_rubin_blackwell
@pytest.mark.parametrize("dtype,out,heads,s_q,split", CASES, ids=IDS)
def test_mla_decode_golden(dtype, out, heads, s_q, split):
    run, inputs = _runner(dtype, out, heads, s_q, split)
    actual = assert_replays(lambda: run([0, 1, 2]), repeats=3)
    assert_golden(f"sdpa-mla-decode-{dtype}-{out}-h{heads}-q{s_q}-split{split}", inputs, actual)
