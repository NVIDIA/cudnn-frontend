# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-payload determinism for native FP8 paged decode.

Forward only; this lowering adds no backward path. The standalone API has no
separate deterministic switch. Packing and split count remain fixed across
batch transformations. AMAX is a whole-batch reduction, not a per-row output.
"""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot

CASES = [
    (torch.float8_e4m3fn, torch.float8_e4m3fn, 1, 8, 128, 128, 1, True, True, False),
    (torch.float8_e5m2, torch.bfloat16, 2, 4, 128, 128, 4, True, True, True),
    (torch.float8_e4m3fn, torch.float16, 1, 8, 80, 112, 4, False, False, False),
    (torch.float8_e5m2, torch.float8_e4m3fn, 2, 4, 128, 128, 1, False, True, True),
    (torch.float8_e4m3fn, torch.float8_e4m3fn, 3, 8, 64, 64, 1, True, True, False),
    (torch.float8_e5m2, torch.bfloat16, 4, 4, 64, 64, 4, True, True, True),
]
IDS = [
    "e4-e4-q1-g8-split1",
    "e5-bf16-q2-g4-split4-log2",
    "e4-f16-d80-v112-split4-no-amax-stats",
    "e5-e4-q2-g4-no-amax-log2",
    "e4-e4-d64-q3-g8",
    "e5-bf16-d64-q4-g4-split4",
]


def _runner(dtype, out_dtype, sq, h, d, dv, split, amax, stats, log2, body="swap_ab", cga=1):
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    arch = "sm107" if torch.cuda.get_device_capability() == (10, 7) else "sm100"
    if arch == "sm107" and body == "swap_ab" and max(d, dv) <= 64:
        pytest.skip("cc 10.7 serves paged per-tensor FP8 D64 on its multi-Q body only")
    if arch == "sm107" and body not in ("swap_ab", "multi_q"):
        pytest.skip("cc 10.7 serves paged per-tensor FP8 on its swap-AB and multi-Q bodies")
    if arch == "sm107" and body == "multi_q" and d == 128 and cga != 2:
        pytest.skip("the cc 10.7 D128 multi-Q body runs two-CTA clusters")

    if arch == "sm100" and body == "swap_ab" and torch.cuda.get_device_capability() != (10, 0) and max(d, dv) > 64:
        pytest.skip("paged swap-AB above D64 is SM100-only")

    rng = torch.Generator().manual_seed(83519)
    page, blocks, pool = 16, 33, 47
    # Quantize each source once on CPU; preserve these exact bytes and scalar
    # descales when sequences are inserted, duplicated or moved.
    q = (torch.randn(5, h, sq, d, generator=rng) * 0.3).to(dtype).cuda()
    k = (torch.randn(pool, 1, page, d + 16, generator=rng) * 0.3).to(dtype).cuda()[..., :d]
    v = (torch.randn(pool, page, 1, dv + 16, generator=rng) * 0.3).to(dtype).cuda()[..., :dv].transpose(1, 2)
    kt = torch.stack([torch.randperm(pool, generator=rng)[:blocks] for _ in range(5)]).int().cuda()
    vt = torch.stack([torch.randperm(pool, generator=rng)[:blocks] for _ in range(5)]).int().cuda()
    ql = torch.tensor([sq, max(sq - 1, 0), 0, sq, 1], device="cuda", dtype=torch.int32)
    kl = torch.tensor([513, 129, 0, 1, 257], device="cuda", dtype=torch.int32)
    scales = {name: torch.tensor([value], device="cuda") for name, value in [("descale_q", 0.75), ("descale_k", 1.25), ("descale_v", 0.5), ("scale_o", 1.5)]}
    inputs = dict(q=q, k=k, v=v, kt=kt, vt=vt, ql=ql, kl=kl, **scales)
    before = snapshot(inputs)
    plans = {}

    def buffers(order):
        index = torch.tensor(order, device="cuda")
        b = len(order)
        qb = torch.empty(b, sq, h, d + 16, device="cuda", dtype=dtype)[..., :d].transpose(1, 2)
        qb.copy_(q.index_select(0, index))
        ob = torch.full((b, sq, h, dv + 16), -120, device="cuda", dtype=out_dtype)
        lseb = torch.full((b, sq, h + 4), -123.0, device="cuda")
        return dict(
            q=qb,
            o=ob[..., :dv].transpose(1, 2),
            o_storage=ob,
            lse=lseb[..., :h].transpose(1, 2),
            lse_storage=lseb,
            amax=torch.full((1,), 999.0, device="cuda"),
            kt=kt.index_select(0, index).t().contiguous().t(),
            vt=vt.index_select(0, index).t().contiguous().t(),
            ql=ql.index_select(0, index),
            kl=kl.index_select(0, index),
            **{name: value.clone() for name, value in scales.items()},
        )

    def outputs(t):
        return {name: t[name] for name in ("o",) + (("lse",) if stats else ()) + (("amax",) if amax else ())}

    def reference(t):
        assert torch.all(t["o_storage"][..., dv:] == -120), "output padding overwritten"
        assert torch.all(t["lse_storage"][..., h:] == -123), "Stats padding overwritten"
        if not amax:
            assert t["amax"].item() == 999, "undeclared AMAX written"
        if not stats:
            assert torch.all(t["lse"] == -123), "undeclared Stats written"
        expected = torch.zeros(t["o"].shape, dtype=torch.float64)
        lse = torch.full(t["lse"].shape, -torch.inf, dtype=torch.float64)
        dq, dk, ds_v, so = (t[name].item() for name in scales)
        for b, (nq, nk) in enumerate(zip(t["ql"].tolist(), t["kl"].tolist())):
            if nq == 0 or nk == 0:
                continue
            qq = t["q"][b, :, :nq].cpu().double()
            kk = k[t["kt"][b].long()].cpu().reshape(blocks * page, d)[:nk].double()
            vv = v[t["vt"][b].long()].cpu().reshape(blocks * page, dv)[:nk].double()
            scores = qq @ kk.t() * (d**-0.5 * dq * dk)
            diagonal = torch.arange(nq)[:, None] + nk - nq
            keys = torch.arange(nk)[None, :]
            scores.masked_fill_((keys > diagonal) | (keys < diagonal - 393), -torch.inf)
            weights = torch.nan_to_num(scores.softmax(-1), nan=0.0)
            expected[b, :, :nq] = weights @ vv * ds_v
            lse[b, :, :nq] = scores.logsumexp(-1)
        scaled = expected * so
        floor = (scaled - scaled.to(out_dtype).double()).abs().max().item()
        atol = max(0.04, 3 * floor) if out_dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else 0.04
        torch.testing.assert_close(t["o"].cpu().double(), scaled, atol=atol, rtol=0)
        if stats:
            torch.testing.assert_close(t["lse"].cpu().double(), lse * (1.4426950408889634 if log2 else 1), atol=0.01 if d == 256 else 0.0006, rtol=0)
        if amax:
            assert abs(t["amax"].item() - expected.abs().max().item()) <= 0.03
        return outputs(t)

    def prepare(t):
        b = len(t["q"])
        if b not in plans:
            api = SdpaFwdDslSm100(
                t["q"],
                k,
                v,
                t["o"],
                t["lse"] if stats else None,
                is_causal=True,
                causal_bottom_right=True,
                window_size_left=393,
                seq_q_lens_present=True,
                seq_kv_lens_present=True,
                pertensor_fp8=True,
                dtype_o=out_dtype,
                has_amax_o=amax,
                stats_log2=log2,
                paged_page_size=page,
                paged_max_seq_len_kv=page * blocks,
                paged_table_stride=t["kt"].stride(),
                paged_table_v_stride=t["vt"].stride(),
                cga=cga,
                split_kv=split,
                pack_gqa=True,
                swap_ab=1 if body == "swap_ab" and (max(d, dv) <= 64 or arch == "sm107") else None,
            )
            if body != "swap_ab":
                # The fixed implementation record the graph engine binds before support: it owns the packing contract.
                from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_dual_kv.contract import Geometry as DualKv
                from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_multi_q.contract import Geometry as MultiQ
                from cudnn.sdpa.fwd.kernels.sm100.d256_fp8_single_q.contract import Geometry as D256
                from cudnn.sdpa.fwd.kernels.sm107.d128_fp8_multi_q.contract import Geometry as RubinMultiQ

                if arch == "sm107":
                    api._selected_kernel = RubinMultiQ(d_flavor=d, cga=cga)
                else:
                    api._selected_kernel = {"dual_kv": DualKv(), "d256": D256()}.get(body) or MultiQ(d_flavor=d, cga=cga)
            api.check_support()
            api.compile()
            source = "sm100" if body == "swap_ab" else arch
            assert api._k_mod.__file__.endswith("sm100/d256_fp8_single_q/kernel.py" if body == "d256" else f"{source}/d128_fp8_{body}/kernel.py")
            if body == "swap_ab":
                # Nine or more packed rows fill sixteen live columns on cc 10.0 (D64: a group dividing 8, two groups past 16 rows).
                wide = arch == "sm100" and torch.cuda.get_device_capability() == (10, 0) and sq * h > 8 and (max(d, dv) == 128 or 16 % h == 0)
                n_q = 32 if wide and max(d, dv) <= 64 and sq * h > 16 else 16
                assert (api._k_mod.STAGES, api._k_mod.COLS, api._k_mod.N_Q) == (5, 16 if wide else 8, n_q)
            assert api._amax_folded_out == (not amax)
            plans[b] = api
        api = plans[b]
        ws = torch.empty(max(api.scratch_workspace_bytes(), 1), dtype=torch.uint8, device="cuda")

        def launch():
            api.execute(
                t["q"],
                k,
                v,
                t["o"],
                t["lse"] if stats else None,
                seq_q_lens=t["ql"],
                seq_kv_lens=t["kl"],
                block_table=t["kt"],
                block_table_v=t["vt"],
                workspace=ws,
                amax_o=t["amax"] if amax else None,
                **{name: t[name] for name in scales},
            )

        launch.kernel_module = api._k_mod
        return launch, ws

    def run(order, capture=False):
        t = buffers(order)
        launch, ws = prepare(t)
        mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            launch()
        finally:
            torch.cuda.set_sync_debug_mode(mode)
        result = reference(t)
        if capture:
            baseline = snapshot(result)
            saved_v = v.clone()
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    launch()
                v.copy_((-v.float()).to(dtype))
                t["o"].view(torch.uint8).fill_(127)
                ws.fill_(255)
                graph.replay()
                reference(t)
                v.copy_(saved_v)
                graph.replay()
                assert_bitwise(reference(t), baseline, "restored retained capture")
            finally:
                try:
                    torch.cuda.synchronize()
                finally:
                    graph.reset()
                    v.copy_(saved_v)
        assert_bitwise(inputs, before, "input mutation")
        return result

    return run, before, buffers, prepare, outputs


@pytest.mark.parametrize("dtype,out_dtype,sq,h,d,dv,split,amax,stats,log2", CASES, ids=IDS)
def test_replay_batch(dtype, out_dtype, sq, h, d, dv, split, amax, stats, log2):
    run, _, _, _, _ = _runner(dtype, out_dtype, sq, h, d, dv, split, amax, stats, log2)
    target = assert_replays(lambda: run([0]), repeats=4)
    names = [name for name in target if name != "amax"]
    for order in ([1, 0, 2], [2, 1, 0], [0, 1, 0, 2, 3], [4, 0, 3], [1] * 256 + [0] + [2] * 256):
        actual = snapshot(run(order))
        for row, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise({name: actual[name][row : row + 1] for name in names}, {name: target[name] for name in names}, f"batch row {row}")
    run([0, 1, 2, 3, 4], capture=True)


@pytest.mark.parametrize(
    "body,dtype,out_dtype,sq,h,d,split,cga",
    [
        ("dual_kv", torch.float8_e4m3fn, torch.bfloat16, 4, 6, 128, 4, 1),
        ("multi_q", torch.float8_e5m2, torch.float8_e4m3fn, 8, 10, 64, 1, 1),
        ("multi_q", torch.float8_e4m3fn, torch.bfloat16, 4, 6, 128, 4, 2),
        ("d256", torch.float8_e4m3fn, torch.bfloat16, 4, 6, 256, 2, 1),
    ],
    ids=["dual_kv-g6-q4-split4", "multi_q-d64-g10-q8", "multi_q-cga2-g6-q4-split4", "d256-g6-q4-split2"],
)
def test_whole_group_replay_batch(body, dtype, out_dtype, sq, h, d, split, cga):
    """Groups that do not divide the 128-row tile pack whole; the dead tail rows leave every live row's bytes unchanged."""
    run, _, _, _, _ = _runner(dtype, out_dtype, sq, h, d, d, split, True, True, False, body=body, cga=cga)
    target = assert_replays(lambda: run([0]), repeats=4)
    names = [name for name in target if name != "amax"]
    for order in ([1, 0, 2], [0, 1, 0, 2, 3], [1] * 256 + [0] + [2] * 256):
        actual = snapshot(run(order))
        for row, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise({name: actual[name][row : row + 1] for name in names}, {name: target[name] for name in names}, f"batch row {row}")
    run([0, 1, 2, 3, 4], capture=True)


@pytest.mark.parametrize("h", [5, 6, 7], ids=["g5", "g6", "g7"])
def test_whole_group_swap_ab_replay_batch(h):
    """A group that does not divide the eight-column unit packs whole on the swap-AB body through an explicit request."""
    run, _, _, _, _ = _runner(torch.float8_e4m3fn, torch.bfloat16, 1, h, 128, 128, 4, True, True, False)
    target = assert_replays(lambda: run([0]), repeats=2)
    names = [name for name in target if name != "amax"]
    actual = snapshot(run([1, 0, 2, 0]))
    for row in (1, 3):
        assert_bitwise({name: actual[name][row : row + 1] for name in names}, {name: target[name] for name in names}, f"batch row {row}")


@pytest.mark.parametrize(
    "dtype,out_dtype,sq,h,split",
    [
        (torch.float8_e4m3fn, torch.float8_e4m3fn, 2, 8, 1),
        (torch.float8_e5m2, torch.bfloat16, 4, 4, 4),
        (torch.float8_e4m3fn, torch.float16, 1, 16, 4),
    ],
    ids=["e4-e4-q2-g8", "e5-bf16-q4-g4-split4", "e4-f16-q1-g16-split4"],
)
def test_sixteen_live_swap_ab_replay_batch(dtype, out_dtype, sq, h, split):
    """Nine to sixteen packed rows fill all sixteen live columns of the cc 10.0 paged D128 swap-AB body."""
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("sixteen live D128 swap-AB columns are cc 10.0 only")
    run, _, _, _, _ = _runner(dtype, out_dtype, sq, h, 128, 128, split, True, True, False)
    target = assert_replays(lambda: run([0]), repeats=4)
    names = [name for name in target if name != "amax"]
    for order in ([1, 0, 2], [0, 1, 0, 2, 3], [1] * 256 + [0] + [2] * 256):
        actual = snapshot(run(order))
        for row, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise({name: actual[name][row : row + 1] for name in names}, {name: target[name] for name in names}, f"batch row {row}")
    run([0, 1, 2, 3, 4], capture=True)


@pytest.mark.parametrize(
    "dtype,out_dtype,sq,h,split",
    [
        (torch.float8_e4m3fn, torch.float8_e4m3fn, 4, 8, 1),
        (torch.float8_e5m2, torch.bfloat16, 2, 8, 4),
        (torch.float8_e4m3fn, torch.float16, 8, 4, 4),
    ],
    ids=["e4-e4-q4-g8", "e5-bf16-q2-g8-split4", "e4-f16-q8-g4-split4"],
)
def test_wide_d64_swap_ab_replay_batch(dtype, out_dtype, sq, h, split):
    """Nine to thirty-two packed D64 rows on the cc 10.0 paged swap-AB body: sixteen live columns per group, two groups past
    sixteen rows."""
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("wide D64 swap-AB columns are cc 10.0 only")
    run, _, _, _, _ = _runner(dtype, out_dtype, sq, h, 64, 64, split, True, True, False)
    target = assert_replays(lambda: run([0]), repeats=4)
    names = [name for name in target if name != "amax"]
    for order in ([1, 0, 2], [0, 1, 0, 2, 3], [1] * 256 + [0] + [2] * 256):
        actual = snapshot(run(order))
        for row, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise({name: actual[name][row : row + 1] for name in names}, {name: target[name] for name in names}, f"batch row {row}")
    run([0, 1, 2, 3, 4], capture=True)


@pytest.mark.parametrize("dtype,out_dtype,sq,h,d,dv,split,amax,stats,log2", CASES, ids=IDS)
def test_golden(dtype, out_dtype, sq, h, d, dv, split, amax, stats, log2):
    run, inputs, _, _, _ = _runner(dtype, out_dtype, sq, h, d, dv, split, amax, stats, log2)
    actual = assert_replays(lambda: run([0, 1, 2]), repeats=3)
    assert_golden(f"sdpa-fp8-live8-{dtype}-{out_dtype}-q{sq}-g{h}-d{d}-v{dv}-split{split}-amax{int(amax)}-stats{int(stats)}-log2{int(log2)}", inputs, actual)


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("gpu_exclusive")
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3", "e5m2"])
@pytest.mark.parametrize("d,sq", [(128, 1), (64, 3)], ids=["d128-q1", "d64-q3"])
def test_warm_refill(dtype, d, sq):
    from warm_stress import StressCase, assert_warm_stress

    run, _, buffers, prepare, outputs = _runner(dtype, torch.bfloat16, sq, 8, d, d, 1, True, True, False)
    reference = snapshot(run([0]))
    b = 4 * torch.cuda.get_device_properties(0).multi_processor_count
    t = buffers([0] * b)
    # The stress checker poisons every output byte and requires actual,
    # contiguous kernel storage. Strided outputs/canaries are checked above.
    t["o"] = torch.empty((b, 8, sq, d), device="cuda", dtype=torch.bfloat16)
    t["lse"] = torch.empty((b, 8, sq), device="cuda")
    launch, _ = prepare(t)
    launch()
    expected = {name: value if name == "amax" else value.expand((b,) + value.shape[1:]).contiguous() for name, value in reference.items()}
    assert_bitwise(outputs(t), expected, "stress batch invariance")
    # Five visited KV tiles issue five K loads and five V loads, refilling the
    # five-slot ring within one CTA. Four CTA waves exercise the reuse order (one CTA per token unit, head group and split).
    m = launch.kernel_module
    ctas = b * -(-sq // m.Q_BOX_TOKENS) * (8 // m.HEADS_PER_TILE) * m.SPLIT_KV
    assert_warm_stress(
        StressCase(f"FP8 D{d} Q{sq} five-slot decode", launch, outputs(t), thread_blocks=ctas, refills_per_launch=5, reference=expected),
        warm=256,
        poisoned=256,
    )
