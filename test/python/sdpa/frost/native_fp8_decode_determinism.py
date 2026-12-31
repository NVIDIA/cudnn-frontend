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
# The D256 flavor of the swap-AB tile (contract.d256_tile): 16 and 32 columns, a padded width. Replay and batch
# invariance only (no golden).
D256_CASES = [
    (torch.float8_e4m3fn, torch.bfloat16, 1, 8, 256, 256, 4, True, True, False),
    (torch.float8_e5m2, torch.float8_e4m3fn, 4, 8, 256, 256, 1, True, True, True),
    (torch.float8_e4m3fn, torch.float16, 2, 4, 192, 224, 2, False, False, False),
]
D256_IDS = ["e4-bf16-d256-q1-g8-split4", "e5-e4-d256-q4-g8-unit32-log2", "e4-f16-d192-v224-q2-g4-split2-no-amax-stats"]


def _runner(
    dtype,
    out_dtype,
    sq,
    h,
    d,
    dv,
    split,
    amax,
    stats,
    log2,
    body="swap_ab",
    cga=1,
    n_q=None,
    descale_k=1.25,
    poison_q_tail=False,
    swap_ab=None,
    sched_policy=None,
):
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    arch = "sm107" if torch.cuda.get_device_capability() == (10, 7) else "sm100"
    if arch == "sm107" and body == "swap_ab" and max(d, dv) <= 64:
        pytest.skip("cc 10.7 serves paged per-tensor FP8 D64 on its multi-Q body only")
    if arch == "sm107" and body not in ("swap_ab", "multi_q", "single_q"):
        pytest.skip("cc 10.7 serves paged per-tensor FP8 on its swap-AB, multi-Q and D256 single-Q bodies")
    if arch == "sm107" and body == "multi_q" and d == 128 and cga != 2:
        pytest.skip("the cc 10.7 D128 multi-Q body runs two-CTA clusters")

    if arch == "sm100" and body == "swap_ab" and torch.cuda.get_device_capability() not in ((10, 0), (10, 3)) and max(d, dv) > 64:
        pytest.skip("paged swap-AB above D64 serves cc 10.0 and 10.3")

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
    scales = {
        name: torch.tensor([value], device="cuda") for name, value in [("descale_q", 0.75), ("descale_k", descale_k), ("descale_v", 0.5), ("scale_o", 1.5)]
    }
    inputs = dict(q=q, k=k, v=v, kt=kt, vt=vt, ql=ql, kl=kl, **scales)
    before = snapshot(inputs)
    plans = {}

    def buffers(order):
        index = torch.tensor(order, device="cuda")
        b = len(order)
        qb = torch.empty(b, sq, h, d + 16, device="cuda", dtype=dtype)[..., :d].transpose(1, 2)
        qb.copy_(q.index_select(0, index))
        if poison_q_tail:
            # Query tokens past a sequence's length hold NaN: their rows must still store zero O and -inf Stats.
            for row, length in enumerate(ql.index_select(0, index).tolist()):
                qb[row, :, length:] = float("nan")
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
                # The D256 flavor is bound below as the selected implementation; the adapter's SWAP_AB request names D64 / D128.
                swap_ab=swap_ab if swap_ab is not None else (1 if body == "swap_ab" and max(d, dv) <= 128 and (max(d, dv) <= 64 or arch == "sm107") else None),
                sched_policy=sched_policy,
            )
            if body == "swap_ab" and max(d, dv) > 128:
                # The D256 flavor of the swap-AB tile (contract.d256_tile) at the residency the graph engine builds for this batch:
                # one CTA per SM, or two past one wave of 16-column units (contract.d256_resident_ctas).
                from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_swap_ab.contract import Geometry as SwapAB, d256_resident_ctas, d256_tile
                from cudnn.sdpa.fwd.kernels.sm107.d128_fp8_swap_ab.contract import Geometry as RubinSwapAB

                tile, live = d256_tile(sq * h, h, torch.cuda.get_device_capability(), n_q)
                sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
                resident = d256_resident_ctas(tile, b * -(-sq // max(1, tile // h)), split, sms)
                api._selected_kernel = (RubinSwapAB if arch == "sm107" else SwapAB)(
                    d_flavor=256, query_tile=tile, decode_q_tile=tile, live_columns=live, resident_ctas=resident
                )
            if body != "swap_ab":
                # The fixed implementation record the graph engine binds before support: it owns the packing contract.
                from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_dual_kv.contract import Geometry as DualKv
                from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_multi_q.contract import Geometry as MultiQ
                from cudnn.sdpa.fwd.kernels.sm100.d256_fp8_single_q.contract import Geometry as SingleQ
                from cudnn.sdpa.fwd.kernels.sm107.d128_fp8_multi_q.contract import Geometry as RubinMultiQ
                from cudnn.sdpa.fwd.kernels.sm107.d256_fp8_single_q.contract import Geometry as RubinSingleQ

                if arch == "sm107":
                    api._selected_kernel = RubinSingleQ() if body == "single_q" else RubinMultiQ(d_flavor=d, cga=cga)
                else:
                    api._selected_kernel = {"dual_kv": DualKv(), "single_q": SingleQ()}.get(body) or MultiQ(d_flavor=d, cga=cga)
            api.check_support()
            api.compile()
            source = "sm100" if body == "swap_ab" else arch
            assert api._k_mod.__file__.endswith(f"{arch}/d256_fp8_single_q/kernel.py" if body == "single_q" else f"{source}/d128_fp8_{body}/kernel.py")
            if body == "swap_ab" and max(d, dv) > 128:
                assert (api._k_mod.COLS, api._k_mod.N_Q, api._k_mod.TILE_K, api._k_mod.STAGES) == (live, tile, 256, 3 if resident == 2 else 6)
            elif body == "swap_ab":
                # Nine or more packed rows fill sixteen live columns on cc 10.0 / 10.3 (D64: a group dividing 8, two groups past 16
                # rows) and, at D128, on cc 10.7.
                cc = torch.cuda.get_device_capability()
                wide = sq * h > 8 and (max(d, dv) == 128 and cc in ((10, 0), (10, 3), (10, 7)) or (cc in ((10, 0), (10, 3)) and 16 % h == 0))
                # Past sixteen D128 rows the tile follows the launch, so those cases name it (n_q) and the stage count varies.
                tile = n_q or (32 if wide and max(d, dv) <= 64 and sq * h > 16 else 16)
                assert (api._k_mod.COLS, api._k_mod.N_Q) == (16 if wide else 8, tile)
                assert n_q is not None or api._k_mod.STAGES == 5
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


@pytest.mark.parametrize("dtype,out_dtype,sq,h,d,dv,split,amax,stats,log2", CASES + D256_CASES, ids=IDS + D256_IDS)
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
        ("single_q", torch.float8_e4m3fn, torch.bfloat16, 4, 6, 256, 2, 1),
        ("single_q", torch.float8_e4m3fn, torch.bfloat16, 1, 6, 256, 1, 1),
    ],
    ids=["dual_kv-g6-q4-split4", "multi_q-d64-g10-q8", "multi_q-cga2-g6-q4-split4", "d256-g6-q4-split2", "d256-g6-q1-single-tile"],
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
    """Nine to sixteen packed rows fill all sixteen live columns of the paged D128 swap-AB body (cc 10.0, 10.3, 10.7)."""
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("sixteen live D128 swap-AB columns serve cc 10.0, 10.3 and 10.7")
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
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("wide D64 swap-AB columns serve cc 10.0 and 10.3")
    run, _, _, _, _ = _runner(dtype, out_dtype, sq, h, 64, 64, split, True, True, False)
    target = assert_replays(lambda: run([0]), repeats=4)
    names = [name for name in target if name != "amax"]
    for order in ([1, 0, 2], [0, 1, 0, 2, 3], [1] * 256 + [0] + [2] * 256):
        actual = snapshot(run(order))
        for row, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise({name: actual[name][row : row + 1] for name in names}, {name: target[name] for name in names}, f"batch row {row}")
    run([0, 1, 2, 3, 4], capture=True)


_SMALL_ORDERS = ([0], [1, 0, 2], [0, 1, 0, 2, 3], [4, 0, 3])
# 1 to 513 sequences: a sequence alone and in small batches, then 21, 21, 17 and 513 (17 x 4 chunks fit a 68-SM part one CTA
# per SM, 513 do not fit).
_WIDE_ORDERS = _SMALL_ORDERS + ([1] * 10 + [0] + [2] * 10, [0] + [3] * 20, [4] * 7 + [0, 1, 1, 0] + [3] * 6, [1] * 256 + [0] + [2] * 256)


@pytest.mark.parametrize(
    "dtype,out_dtype,sq,h,dv,split,n_q",
    [
        (torch.float8_e5m2, torch.float8_e4m3fn, 3, 8, 128, 4, 32),
        (torch.float8_e4m3fn, torch.float16, 5, 8, 96, 4, 64),
        (torch.float8_e5m2, torch.bfloat16, 10, 8, 128, 1, 32),
        (torch.float8_e4m3fn, torch.float8_e4m3fn, 5, 8, 128, 1, 64),
    ],
    ids=["r24-unit32-split4", "r40-body64-v96-split4", "r80-token-units32", "r40-body64-fp8o-unsplit"],
)
def test_wide_d128_swap_ab_replay_batch(dtype, out_dtype, sq, h, dv, split, n_q):
    """Past sixteen packed rows the paged D128 swap-AB tile (cc 10.0, 10.3, 10.7) follows the row count alone (contract.d128_tile): 17-32
    rows the 32-column unit, 33-64 the 64-row body, past 64 rows 32-column token units. A sequence keeps its O and Stats bytes
    alone and in batches of 3 to 513, across the 32-column unit's one- and two-CTA-per-SM builds."""
    orders = _WIDE_ORDERS
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("paged D128 swap-AB past sixteen rows serves cc 10.0, 10.3 and 10.7")
    run, _, buffers, prepare, _ = _runner(dtype, out_dtype, sq, h, 128, dv, split, True, True, False, n_q=n_q, poison_q_tail=True)
    first = orders[0]
    target = assert_replays(lambda: run(first), repeats=4)
    names = [name for name in target if name != "amax"]
    at = first.index(0)
    expected = {name: target[name][at : at + 1] for name in names}
    for order in orders[1:]:
        actual = snapshot(run(order))
        for row, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise({name: actual[name][row : row + 1] for name in names}, expected, f"batch row {row} of {len(order)}")
    if n_q == 32:
        # One CTA per SM (eight K/V stages) while the launch's CTAs (sequences x token units x chunks) fit the SMs, else two
        # (five stages); the orders cross that bound on 68-, 148-, 152- and 212-SM parts.
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        token_units = -(-sq // (n_q // h))
        want = [8 if len(order) * token_units * split <= sms else 5 for order in orders]
        assert [prepare(buffers(order))[0].kernel_module.STAGES for order in orders] == want
        assert set(want) == {5, 8}
    run(first, capture=True)


@pytest.mark.parametrize("descale_k", [0.0, -1.25], ids=["zero", "negative"])
@pytest.mark.parametrize("sq,n_q,order", [(1, None, [0, 1, 2]), (3, 32, [0, 1, 2]), (5, 64, [0, 1, 2])], ids=["q1", "r24-unit32", "r40-body64"])
def test_nonpositive_descale_swap_ab(sq, n_q, order, descale_k):
    """A zero K descale makes every live score zero (O is the mean of the live V rows, Stats the log of their count) and a
    negative one flips the scores, on every mask path (lengths, causal diagonal, window) of each D128 swap-AB tile."""
    if n_q is not None and torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("paged D128 swap-AB past sixteen rows serves cc 10.0, 10.3 and 10.7")
    run, _, _, _, _ = _runner(torch.float8_e4m3fn, torch.bfloat16, sq, 8, 128, 128, 4, True, True, False, n_q=n_q, descale_k=descale_k)
    run(order)


@pytest.mark.parametrize("sched_policy", [None, 1], ids=["natural", "lpt"])
def test_explicit_swap_ab_request_past_sixteen_rows(sched_policy):
    """SWAP_AB=1 without a CGA runs the paged D128 swap-AB tile past sixteen packed rows (the 32-column unit), and a scheduler
    other than NATURAL is declined rather than dropped."""
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("paged D128 swap-AB past sixteen rows serves cc 10.0, 10.3 and 10.7")
    run, _, _, _, _ = _runner(
        torch.float8_e4m3fn, torch.bfloat16, 3, 8, 128, 128, 1, False, True, False, cga=None, n_q=32, swap_ab=1, sched_policy=sched_policy
    )
    if sched_policy is None:
        run([0, 1, 2])
    else:
        with pytest.raises(NotImplementedError, match="SCHED_NATURAL"):
            run([0, 1, 2])


@pytest.mark.parametrize("descale_k", [2.0**34, -(2.0**34)], ids=["positive", "negative"])
@pytest.mark.parametrize("sq,n_q,order", [(1, None, [0, 1, 2]), (3, 32, [0, 1, 2]), (5, 64, [0, 1, 2])], ids=["q1", "r24-unit32", "r40-body64"])
def test_large_logits_swap_ab(sq, n_q, order, descale_k):
    """Scaled logits near 2^30 (log2 units), far past the 24 bits a rounded max keeps: each row's top key still takes
    probability one, so O is its V row, on every mask path of each D128 swap-AB tile and through the split combine. Stats
    are not compared (an FP32 LSE of that size has no 6e-4 resolution)."""
    if n_q is not None and torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("paged D128 swap-AB past sixteen rows serves cc 10.0, 10.3 and 10.7")
    run, _, _, _, _ = _runner(torch.float8_e4m3fn, torch.bfloat16, sq, 8, 128, 128, 4, False, False, False, n_q=n_q, descale_k=descale_k)
    run(order)


@pytest.mark.parametrize("dtype,out_dtype,sq,h,d,dv,split,amax,stats,log2", CASES, ids=IDS)
def test_golden(dtype, out_dtype, sq, h, d, dv, split, amax, stats, log2):
    run, inputs, _, _, _ = _runner(dtype, out_dtype, sq, h, d, dv, split, amax, stats, log2)
    actual = assert_replays(lambda: run([0, 1, 2]), repeats=3)
    assert_golden(f"sdpa-fp8-live8-{dtype}-{out_dtype}-q{sq}-g{h}-d{d}-v{dv}-split{split}-amax{int(amax)}-stats{int(stats)}-log2{int(log2)}", inputs, actual)


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("gpu_exclusive")
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3", "e5m2"])
@pytest.mark.parametrize("d,sq", [(128, 1), (64, 3), (256, 1)], ids=["d128-q1", "d64-q3", "d256-q1"])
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
    # STAGES-slot ring within one CTA. Four CTA waves exercise the reuse order (one CTA per token unit, head group and split).
    m = launch.kernel_module
    ctas = b * -(-sq // m.Q_BOX_TOKENS) * (8 // m.HEADS_PER_TILE) * m.SPLIT_KV
    assert_warm_stress(
        StressCase(f"FP8 D{d} Q{sq} {m.STAGES}-slot decode", launch, outputs(t), thread_blocks=ctas, refills_per_launch=10 - m.STAGES, reference=expected),
        warm=256,
        poisoned=256,
    )
