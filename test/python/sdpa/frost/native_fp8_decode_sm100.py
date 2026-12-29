# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native FP8 paged decode graph coverage, exposed by the SM100/103 CI entry.

Forward-only: backward has separate kernels. Independent FP64 numerics and
raw-byte capture/restore are separate checks. No heuristic ranking is assumed.
"""

import hashlib
from dataclasses import replace

import pytest
import torch

from sdpa.frost import test_sdpa_fwd_paged_sm100 as paged


def digest(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def _observe_loader(monkeypatch):
    from cudnn.sdpa.fwd import api_dsl

    original = api_dsl.load_template
    loaded = []

    def observe(*args, **kwargs):
        module = original(*args, **kwargs)
        loaded.append(module)
        return module

    monkeypatch.setattr(api_dsl, "load_template", observe)
    return loaded


def _assert_decode(mod, *, envelope=False, cols=8, n_q=16):
    expected = "sm100/d128_fp8_swap_ab/kernel.py" if envelope else "sm100/d128_fp8_swap_ab/kernel.py"
    assert mod.__file__.endswith(expected)
    assert mod.FROST_SOURCE_DIGEST
    assert (mod.TILE_K, mod.TILE_O, mod.N_Q, mod.COLS, mod.STAGES) == (128, 128, n_q, cols, 5)


def _d64_auto_tile(sq, group):
    """(MMA columns, live columns per sixteen-column group) of the automatic paged D64 swap-AB route, or None for multi-Q:
    up to 32 packed rows of a group dividing sixteen on cc 10.0 / 10.3, up to 8 elsewhere."""
    rows = sq * group
    if torch.cuda.get_device_capability() in ((10, 0), (10, 3)) and 8 % group == 0 and rows <= 32:
        return (32, 16) if rows > 16 else (16, 16) if rows > 8 else (16, 8)
    return (16, 8) if rows <= 8 else None


def _live_columns(sq, group, d):
    """Sixteen live columns for nine to sixteen packed D128 rows of any group on cc 10.0 / 10.3, eight otherwise."""
    sixteen = d == 128 and 8 < sq * group <= 16 and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
    return 16 if sixteen else 8


@pytest.mark.parametrize(
    "in_key,out_dtype,sq,group,split,stats,hnd,d",
    [
        (key, dt, sq, group, split, stats, hnd, d)
        for key, fp8 in [("e4m3", torch.float8_e4m3fn), ("e5m2", torch.float8_e5m2)]
        for d in (64, 128)
        for dt, sq, group, split, stats, hnd in [
            (fp8, 1, 8, 1, True, True),
            (fp8, 1, 8, 4, True, True),
            (torch.bfloat16, 2, 4, 1, True, False),
            (torch.bfloat16, 2, 4, 4, True, False),
            (torch.float16, 2, 4, 4, False, False),
        ]
    ]
    + [
        ("e4m3", torch.float8_e4m3fn, 3, 8, 1, True, True, 64),
        ("e5m2", torch.bfloat16, 4, 8, 4, True, False, 64),
        ("e4m3", torch.float16, 9, 2, 1, False, True, 64),
        ("e4m3", torch.float8_e4m3fn, 2, 8, 1, True, True, 128),
        ("e5m2", torch.bfloat16, 2, 8, 4, True, False, 128),
        ("e4m3", torch.bfloat16, 4, 4, 4, True, True, 128),
        ("e4m3", torch.float16, 3, 4, 1, False, False, 128),
        ("e5m2", torch.float8_e5m2, 1, 16, 4, True, True, 128),
    ],
)
def test_native_fp8_decode_graph(in_key, out_dtype, sq, group, split, stats, hnd, d, monkeypatch):
    loaded = _observe_loader(monkeypatch)
    b, kh, page, pages = 3, 2, 16, 33
    lens = [513, 77, 0]
    torch.manual_seed(918)
    row = dict(input=in_key, output=str(out_dtype), sq=sq, gqa=group, split=split, stats=stats, hnd=hnd, checks=[])
    graph, vp, ws, buf, tensors = paged._run_graph_fp8(
        b,
        kh * group,
        kh,
        d,
        page,
        pages,
        lens,
        hnd,
        in_key=in_key,
        out_dt=out_dtype,
        s_q=sq,
        stats=stats,
        explicit_split=split,
        explicit_pack=True,
        explicit_cga=1,
        explicit_swap_ab=1 if d <= 64 else None,
        v_table_layout="strided",
        q_lens=[sq, max(0, sq - 1), sq],
        return_case=True,
        override=True,
    )
    prepared = graph._compiled_plans[graph._plan_index]._prepared
    assert prepared is not None
    mod = loaded[-1]
    _assert_decode(mod, cols=_live_columns(sq, group, d))
    row["geometry"] = dict(m=mod.TILE_N, n=mod.N_Q, threads=mod.CFG.THREADS_PER_CTA, tmem_cols=mod.TMEM_COLS)
    row["workspace_bytes"] = ws.numel()
    row["engine"], knobs = graph.get_engine_and_knobs_at_index(graph._plan_index)
    row["knobs"] = {str(k): int(v) for k, v in knobs.items()}
    owner = prepared.spec.owner

    def reference():
        q = buf["q"].cpu().double()
        k, v = (buf[n].cpu().double() for n in ("k", "v"))  # logical [page, head, row, D]
        kt, vt = (buf[n].cpu().reshape(b, -1).long() for n in ("k_table", "v_table"))
        ql, kl = (buf[n].cpu().reshape(b).tolist() for n in ("seq_q", "seq_kv"))
        dq, dk, dv, so = (buf[n].item() for n in ("descale_q", "descale_k", "descale_v", "scale_o"))
        output = torch.zeros_like(q)
        logs = torch.full((b, kh * group, sq), -torch.inf, dtype=torch.float64)
        for bi in range(b):
            if not ql[bi] or not kl[bi]:
                continue
            kk = k[kt[bi]].permute(1, 0, 2, 3).reshape(kh, -1, d)[:, : kl[bi]].repeat_interleave(group, dim=0)
            vv = v[vt[bi]].permute(1, 0, 2, 3).reshape(kh, -1, d)[:, : kl[bi]].repeat_interleave(group, dim=0)
            scores = q[bi, :, : ql[bi]] @ kk.transpose(-1, -2) * (d**-0.5 * dq * dk)
            output[bi, :, : ql[bi]] = scores.softmax(-1) @ vv * dv
            logs[bi, :, : ql[bi]] = scores.logsumexp(-1)
        return output * so, logs, output.abs().max().item()

    def check(label):
        torch.cuda.synchronize()
        ref, logs, amax = reference()
        got = buf["o"].cpu().double()
        floor = (ref - ref.to(out_dtype).double()).abs().max().item()
        tolerance = max(0.04, 3 * floor) if out_dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else 0.04
        record = dict(
            label=label,
            max_error=(got - ref).abs().max().item(),
            tolerance=tolerance,
            quantization_floor=floor,
            amax_error=abs(buf["amax_o"].item() - amax),
            output_hash=digest(buf["o"]),
            amax_hash=digest(buf["amax_o"]),
        )
        if stats:
            record["stats_hash"] = digest(buf["lse"])
        row["checks"].append(record)
        assert torch.isfinite(got).all(), record
        assert record["max_error"] <= tolerance, record
        assert record["amax_error"] <= 0.03, record
        if stats:
            torch.testing.assert_close(buf["lse"].cpu().double().reshape_as(logs), logs, atol=6e-4, rtol=0)
        return tuple(record[k] for k in ("output_hash", "amax_hash") + (("stats_hash",) if stats else ()))

    def execute():
        graph.execute(vp, ws)

    original = check("eager")
    capture = torch.cuda.CUDAGraph()
    try:
        # Warm the exact public binder, then use its current-stream resolution in capture.
        mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            execute()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
        finally:
            torch.cuda.set_sync_debug_mode(mode)
        # PyTorch capture setup may synchronize; audit the execute body itself.
        with torch.cuda.graph(capture):
            torch.cuda.set_sync_debug_mode("error")
            try:
                execute()
            finally:
                torch.cuda.set_sync_debug_mode(mode)

        def poison():
            buf["o"].view(torch.uint8).fill_(127)
            buf["amax_o"].fill_(999)
            if stats:
                buf["lse"].fill_(torch.nan)

        poison()
        capture.replay()
        assert check("retained") == original
        changed_names = ("descale_q", "descale_k", "descale_v", "scale_o", "v")
        saved = {n: buf[n].clone() for n in changed_names}
        buf["descale_q"].mul_(-0.7)
        buf["descale_k"].mul_(1.3)
        poison()
        capture.replay()
        changed = check("first_changed_qk_scales")
        assert changed[0] != original[0]
        buf["descale_v"].mul_(0.6)
        buf["scale_o"].fill_(1.9)
        poison()
        capture.replay()
        next_changed = check("first_changed_vo_scales")
        assert next_changed[0] != changed[0] and next_changed[1] != changed[1]
        v_before = digest(buf["v"])
        buf["v"].copy_((-buf["v"].float()).to(buf["v"].dtype))
        assert digest(buf["v"]) != v_before, "V negative control must change encoded inputs"
        poison()
        capture.replay()
        assert check("first_changed_v")[0] != next_changed[0]
        for n, v in saved.items():
            buf[n].copy_(v)
        poison()
        capture.replay()
        assert check("restored") == original
        assert prepared.spec.owner is owner
    finally:
        capture.reset()


@pytest.mark.parametrize(
    "feature",
    ["g3_unpacked", "mha", "q8_mha", "page8", "page256", "head_padding", "d80v112", "causal_window", "sink", "d32v48", "d64_mtp_window", "d64_mtp_sink"],
)
def test_native_fp8_decode_features(feature, monkeypatch):
    loaded = _observe_loader(monkeypatch)
    group = 3 if feature == "g3_unpacked" else (1 if feature in ("mha", "q8_mha") else 4)
    page = 8 if feature == "page8" else (256 if feature == "page256" else 16)
    kwargs = {"head_padding": True} if feature == "head_padding" else {}
    if feature in ("causal_window", "d64_mtp_window"):
        kwargs.update(causal="bottom_right", window_left=73)
    if feature in ("sink", "d64_mtp_sink"):
        kwargs.update(sinks=torch.linspace(-120, 120, 2 * group, device="cuda").view(1, -1, 1, 1))
    sq = 8 if feature == "q8_mha" else 2
    d, dv = (80, 112) if feature == "d80v112" else (128, 128)
    if feature == "d32v48":
        d, dv = 32, 48
    if feature.startswith("d64_mtp"):
        d, dv, sq = 64, 64, 4
    paged._run_graph_fp8(
        3,
        2 * group,
        2,
        d,
        page,
        (513 + page - 1) // page,
        [513, 77, 0],
        False,
        in_key="e4m3",
        out_dt=torch.bfloat16,
        s_q=sq,
        d_v=dv,
        q_lens=[sq, 1, 0],
        explicit_pack=feature != "g3_unpacked",
        explicit_split=1,
        explicit_cga=1,
        explicit_swap_ab=1 if d <= 64 else None,
        **kwargs,
    )
    n_q, cols = (_d64_auto_tile(sq, group) or (16, 8)) if feature.startswith("d64_mtp") else (16, 8)
    _assert_decode(loaded[-1], envelope=d != dv or d not in (64, 128), n_q=n_q, cols=cols)


@pytest.mark.parametrize("split", [1, 4])
@pytest.mark.parametrize("sq,group", [(1, 8), (2, 4), (2, 8), (3, 4), (4, 8)])
def test_d64_paged_decode_takes_swap_ab_with_sink_and_window(sq, group, split, monkeypatch):
    """Paged D64 decode with every live row in one swap-AB unit takes the swap-AB tile without a swap-AB request, with a sink
    and a window together (the split walks the window-clipped range): up to 8 packed rows on cc 10.0, 10.3 and 10.7, up to 32
    on cc 10.0 and 10.3 (sixteen live columns per group, two groups past 16 rows)."""
    tile = _d64_auto_tile(sq, group)
    if tile is None:
        pytest.skip("more than eight packed rows run multi-Q on this part")
    loaded = _observe_loader(monkeypatch)
    paged._run_graph_fp8(
        3,
        2 * group,
        2,
        64,
        16,
        33,
        [513, 77, 0],
        False,
        in_key="e4m3",
        out_dt=torch.bfloat16,
        s_q=sq,
        q_lens=[sq, 1, 0],
        causal="bottom_right",
        window_left=73,
        sinks=torch.linspace(-12, 12, 2 * group, device="cuda").view(1, -1, 1, 1),
        explicit_pack=True,
        explicit_split=split,
        explicit_cga=1,
    )
    _assert_decode(loaded[-1], n_q=tile[0], cols=tile[1])


@pytest.mark.parametrize("sq,group,cga,d", [(1, 32, 1, 128), (1, 8, 2, 128), (5, 8, 1, 64), (33, 1, 1, 64), (1, 16, 1, 64), (10, 8, 1, 128)])
def test_native_fp8_decode_route_boundaries(sq, group, cga, d, monkeypatch):
    loaded = _observe_loader(monkeypatch)
    paged._run_graph_fp8(2, 2 * group, 2, d, 16, 9, [129, 77], True, s_q=sq, explicit_pack=True, explicit_split=1, explicit_cga=cga)
    assert loaded[-1].__file__.endswith(("sm100/d128_fp8_multi_q/kernel.py", "sm100/d128_fp8_dual_kv/kernel.py"))


@pytest.mark.parametrize(
    "sq,group,b,kh,n_q",
    [(3, 8, 2, 2, 32), (3, 8, 8, 4, 32), (17, 1, 8, 4, 32), (6, 8, 8, 4, 64)],
    ids=["r24-b2", "r24", "r17-g1", "r48"],
)
def test_d128_wide_rows_take_swap_ab(sq, group, b, kh, n_q, monkeypatch):
    """Past sixteen packed rows the cc 10.0 paged D128 route takes the swap-AB tile the row count names (contract.d128_tile),
    at any batch: 17-32 rows the 32-column unit, 33-64 the 64-row body. Past 64 rows the automatic route keeps the 128-row
    bodies (test_native_fp8_decode_route_boundaries)."""
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("paged D128 swap-AB past sixteen rows serves cc 10.0 and 10.3")
    loaded = _observe_loader(monkeypatch)
    lens = [129, 77, 0, 33, 255, 1, 64, 200][:b]
    paged._run_graph_fp8(b, kh * group, kh, 128, 16, 17, lens, True, s_q=sq, explicit_pack=True, explicit_split=1, explicit_cga=1)
    mod = loaded[-1]
    assert mod.__file__.endswith("sm100/d128_fp8_swap_ab/kernel.py"), mod.__file__
    assert (mod.N_Q, mod.COLS) == (n_q, 16)


@pytest.mark.parametrize(
    "sq,group,window,split",
    [(4, 8, None, 1), (8, 8, None, 4), (4, 8, 511, 1), (8, 8, 2, 4), (4, 10, 1023, 4), (8, 10, 1023, 1), (2, 8, 73, 1)],
    ids=["r32", "r64-split4", "r32-w511", "r64-w2-split4", "r40-w1023-split4", "r80-w1023", "r16-w73"],
)
def test_d128_wide_rows_take_swap_ab_cc107(sq, group, window, split, monkeypatch):
    """Past eight packed rows the cc 10.7 paged D128 graph route takes the swap-AB tile, with or without a sliding window (the
    tile masks the window per row and skips the pages before it), against the FP64 reference."""
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the cc 10.7 paged D128 route")
    loaded = _observe_loader(monkeypatch)
    lens = [2049, 700, 0, 33]
    paged._run_graph_fp8(
        len(lens),
        2 * group,
        2,
        128,
        16,
        (2049 + 15) // 16,
        lens,
        False,
        in_key="e4m3",
        out_dt=torch.bfloat16,
        s_q=sq,
        q_lens=[sq, sq - 1, 0, sq],
        causal="bottom_right",
        window_left=window,
        explicit_pack=True,
        explicit_split=split,
        explicit_cga=1,
    )
    assert loaded[-1].__file__.endswith("sm100/d128_fp8_swap_ab/kernel.py"), loaded[-1].__file__


@pytest.mark.parametrize("split", [1, 4])
def test_d128_body64_folds_a_sink(split, monkeypatch):
    """The 64-row body (33-64 packed rows past the small-launch bound) folds an unsplit graph's sink in its epilogue and leaves
    a split graph's to the combine pass, against the reference."""
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("paged D128 swap-AB past sixteen rows serves cc 10.0 and 10.3")
    loaded = _observe_loader(monkeypatch)
    lens = [129, 77, 0, 33, 255, 1, 64, 200]
    sinks = torch.linspace(-12, 12, 32, device="cuda").view(1, -1, 1, 1)
    paged._run_graph_fp8(8, 32, 4, 128, 16, 17, lens, True, s_q=5, sinks=sinks, explicit_pack=True, explicit_split=split, explicit_cga=1)
    assert any(m.__file__.endswith("sm100/d128_fp8_swap_ab/kernel.py") and m.N_Q == 64 for m in loaded)


@pytest.mark.parametrize("page", [16, 32, 64, 128, 256])
@pytest.mark.parametrize("split", [1, 4])
def test_native_fp8_decode_page_chunks(page, split, monkeypatch):
    """The TMA warp reads paged block-table entries one warp-wide chunk ahead of the loads: caches spanning several
    chunks (and a partial last one), split ranges starting mid-chunk and a V table distinct from K's."""
    loaded = _observe_loader(monkeypatch)
    lens = [9000, 4100, 129, 1]
    torch.manual_seed(31)
    paged._run_graph_fp8(
        4,
        16,
        2,
        128,
        page,
        -(-max(lens) // page) + 1,
        lens,
        True,
        out_dt=torch.bfloat16,
        explicit_split=split,
        explicit_pack=True,
        explicit_cga=1,
        v_table_layout="strided",
    )
    _assert_decode(loaded[-1])


@pytest.mark.parametrize("swap_ab", [None, 0, 1])
def test_d64_swap_ab_public_choice(swap_ab, monkeypatch):
    import cudnn
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs

    loaded = _observe_loader(monkeypatch)
    graph, _, _, _, _ = paged._run_graph_fp8(
        2,
        16,
        2,
        64,
        16,
        9,
        [129, 77],
        True,
        s_q=4,
        explicit_pack=True,
        explicit_split=4,
        explicit_cga=1,
        explicit_swap_ab=swap_ab,
        return_case=True,
        override=True,
    )
    # Four tokens of G8: an explicit request pins TILE_M 16, so four one-token units of eight live columns; the automatic cc 10.0
    # route runs one 32-column unit (two sixteen-column groups).
    tile = 16 if swap_ab == 1 else (_d64_auto_tile(4, 8) or (128,))[0] if swap_ab is None else 128
    expected = "d128_fp8_multi_q/kernel.py" if tile == 128 else "d128_fp8_swap_ab/kernel.py"
    assert loaded[-1].__file__.endswith("sm100/" + expected)
    engine_id, public = graph.get_engine_and_knobs_at_index(graph._plan_index)
    assert engine_id == (20527 if tile == 128 else 20529)
    assert cudnn.knob_type.SWAP_AB not in public
    assert public[cudnn.knob_type.TILE_M] == tile
    assert SdpaFwdKnobs.from_public(public).to_public() == public


def test_d128_sixteen_live_swap_ab_choice(monkeypatch):
    import cudnn

    loaded = _observe_loader(monkeypatch)
    graph, _, _, _, _ = paged._run_graph_fp8(
        2, 16, 2, 128, 16, 9, [129, 77], True, s_q=2, explicit_pack=True, explicit_split=1, explicit_cga=1, explicit_swap_ab=1, return_case=True, override=True
    )
    assert loaded[-1].__file__.endswith("sm100/d128_fp8_swap_ab/kernel.py")
    assert loaded[-1].COLS == _live_columns(2, 8, 128) == 16
    engine_id, public = graph.get_engine_and_knobs_at_index(graph._plan_index)
    assert (engine_id, public[cudnn.knob_type.TILE_M]) == (20529, 16)


@pytest.mark.parametrize("sq,group,d", [(5, 8, 64), (33, 1, 64), (1, 16, 64), (1, 32, 128)])
def test_d64_swap_ab_declines_unsupported(sq, group, d):
    with pytest.raises(NotImplementedError, match="swap-AB"):
        paged._run_graph_fp8(
            2,
            2 * group,
            2,
            d,
            16,
            9,
            [129, 77],
            True,
            s_q=sq,
            explicit_pack=True,
            explicit_split=1,
            explicit_cga=1,
            explicit_swap_ab=1,
        )


def test_native_fp8_decode_config():
    from cudnn.sdpa.fwd.config_sm100 import TemplateParamsDecode, make_cfg_d128_fp8_decode
    from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_swap_ab.config import make_cfg_d128_fp8_decode as make_swap_ab_cfg

    params = TemplateParamsDecode(
        dtype_qkv=0, dtype_o=2, cta_mma=1, paged_kv=True, page_size=16, seq_kv_lens_present=True, decode_q_tile=16, decode_live_columns=8
    )
    cfg, tma = make_cfg_d128_fp8_decode(params)
    assert (cfg.BPE, cfg.BPE_O, cfg.TILE_K_HW, cfg.STAGES_KV, cfg.THD_VARLEN) == (1, 2, 32, 5, 0)
    assert tma.QK_GRANU_ELEMS == tma.VO_GRANU_ELEMS == 128
    dense, dense_tma = make_cfg_d128_fp8_decode(replace(params, paged_kv=False, page_size=0))
    assert (dense.BPE, dense.BPE_O, dense.TILE_K_HW, dense.STAGES_KV, dense.THD_VARLEN) == (1, 2, 32, 5, 0)
    assert dense_tma.QK_GRANU_ELEMS == dense_tma.VO_GRANU_ELEMS == 128
    # The swap-AB package's own factory takes the D256 envelope: two 128-element granules per head row, six 32 KiB K / V stages
    # at one CTA per SM, three at two; not the 64-column tile, two 32-column CTAs per SM or another envelope.
    d256, d256_tma = make_swap_ab_cfg(replace(params, decode_head_dim=256))
    assert (d256.TILE_K, d256.TILE_O, d256.STAGES_KV, d256_tma.QK_ITERS, d256_tma.VO_ITERS) == (256, 256, 6, 2, 2)
    assert make_swap_ab_cfg(replace(params, decode_head_dim=256, decode_resident_ctas=2))[0].STAGES_KV == 3
    for change in [
        dict(decode_head_dim=192),
        dict(decode_head_dim=256, decode_q_tile=64, decode_live_columns=16),
        dict(decode_head_dim=256, decode_q_tile=32, decode_live_columns=16, decode_resident_ctas=2),
    ]:
        with pytest.raises(ValueError):
            make_swap_ab_cfg(replace(params, **change))
    for change in [
        dict(dtype_qkv=3),
        dict(dtype_o=5),
        dict(cta_mma=2),
        dict(thd_varlen=True),
        dict(pv_bf16=True),
        dict(softmax_f16=True),
        dict(dual_kv_stream=True),
        dict(decode_q_tile=32),
        dict(decode_live_columns=16),
        dict(decode_head_dim=256),
        dict(pack_gqa=True, qh_per_kh=16),
        dict(page_size=24),
        dict(seq_kv_lens_present=False),
    ]:
        with pytest.raises(ValueError):
            make_cfg_d128_fp8_decode(replace(params, **change))


@pytest.mark.parametrize(
    "d,group,sq,cga,split,swap,out_dtype",
    [
        (128, 6, 4, 1, 4, None, torch.bfloat16),
        (128, 3, 4, 1, 1, None, torch.float8_e4m3fn),
        (128, 10, 8, 2, 1, None, torch.bfloat16),
        (128, 6, 4, 2, 4, None, torch.bfloat16),
        (128, 6, 44, 2, 2, None, torch.bfloat16),  # several Q tiles: a dead lane names the next tile's live row
        (64, 5, 8, 1, 4, None, torch.float8_e4m3fn),
        (128, 5, 1, 1, 4, 1, torch.bfloat16),
        (256, 6, 4, 1, 4, None, torch.bfloat16),
        (256, 6, 1, 1, 1, None, torch.float8_e4m3fn),
        (256, 10, 8, 1, 2, None, torch.bfloat16),
        (256, 6, 44, 1, 2, None, torch.bfloat16),  # three Q tiles: a dead lane names the next tile's live row
    ],
)
def test_native_fp8_whole_group_pack(d, group, sq, cga, split, swap, out_dtype, monkeypatch):
    """A group that does not divide its tile packs whole: dead tail rows write no output, Stats or amax."""
    if swap and torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("paged small-head swap-AB serves cc 10.0 and 10.3")
    rubin = torch.cuda.get_device_capability() == (10, 7)
    if rubin and d == 128 and cga != 2:
        pytest.skip("the cc 10.7 D128 multi-Q body runs two-CTA clusters")
    loaded = _observe_loader(monkeypatch)
    # D256 names its body by an explicit record, so the case does not follow the plan ranking: the swap-AB tile's 32-column unit
    # at 24 packed rows and its sixteen-column unit at 6, the single-Q body past 32 rows.
    d256_tile_m = {(6, 4): 32, (6, 1): 16}.get((group, sq)) if d == 256 else None
    record = None
    if d == 256:
        from cudnn.engines.manifest import MANIFEST
        from cudnn.sdpa.fwd.engines import SdpaFwdKnobs

        ids = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
        knobs = SdpaFwdKnobs(pack_gqa=True, cga=1, split_kv=split, sched_policy=0)
        if d256_tile_m:
            from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_swap_ab.contract import NAME as SWAP_AB
            from cudnn.sdpa.fwd.kernels.sm107.d128_fp8_swap_ab.contract import NAME as RUBIN_SWAP_AB

            record = (ids[RUBIN_SWAP_AB if rubin else SWAP_AB], replace(knobs, tile_m=d256_tile_m).to_public())
        else:
            from cudnn.sdpa.fwd.kernels.sm100.d256_fp8_single_q import contract as single_q
            from cudnn.sdpa.fwd.kernels.sm107.d256_fp8_single_q import contract as rubin_single_q

            owner = rubin_single_q if rubin else single_q
            record = (ids[owner.NAME], owner.Geometry().canonical_knobs(knobs).to_public())
    b, kh, page, pages = 3, 2, 16, 33
    torch.manual_seed(918)
    graph, vp, ws, buf, _ = paged._run_graph_fp8(
        b,
        kh * group,
        kh,
        d,
        page,
        pages,
        [513, 77, 0],
        False,
        in_key="e4m3",
        out_dt=out_dtype,
        s_q=sq,
        stats=True,
        explicit_split=split,
        explicit_pack=True,
        explicit_cga=cga,
        explicit_swap_ab=None if d == 256 else swap or (None if rubin else 0),
        v_table_layout="strided",
        q_lens=[sq, max(0, sq - 1), sq],
        return_case=True,
        override=True,
        record=record,
    )
    mod = loaded[-1]
    from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_swap_ab.contract import d128_tile

    # cc 10.7 runs a paged D128 group on the swap-AB tile wherever its packed rows fit a unit (contract.d128_tile).
    rubin_unit = d128_tile(sq * group, group, (10, 7)) if rubin and d == 128 else None
    if swap:
        _assert_decode(mod)
    elif rubin_unit is not None or d256_tile_m is not None:
        assert mod.__file__.endswith("sm100/d128_fp8_swap_ab/kernel.py"), mod.__file__
        assert mod.N_Q == (rubin_unit[0] if rubin_unit else d256_tile_m)
    else:
        body = f"sm100/d128_fp8_{'multi_q' if cga == 2 or d == 64 else 'dual_kv'}"
        if d == 256:
            body = f"{'sm107' if rubin else 'sm100'}/d256_fp8_single_q"
        elif rubin:
            body = "sm107/d128_fp8_multi_q"
        assert mod.__file__.endswith(f"{body}/kernel.py"), mod.__file__
        assert mod.LIVE_Q_ROWS == (128 // group) * group
    torch.cuda.synchronize()
    q = buf["q"].cpu().double()
    k, v = (buf[n].cpu().double() for n in ("k", "v"))
    kt, vt = (buf[n].cpu().reshape(b, -1).long() for n in ("k_table", "v_table"))
    ql, kl = (buf[n].cpu().reshape(b).tolist() for n in ("seq_q", "seq_kv"))
    dq, dk, dv, so = (buf[n].item() for n in ("descale_q", "descale_k", "descale_v", "scale_o"))
    ref = torch.zeros_like(q)
    logs = torch.full((b, kh * group, sq), -torch.inf, dtype=torch.float64)
    for bi in range(b):
        if not ql[bi] or not kl[bi]:
            continue
        kk = k[kt[bi]].permute(1, 0, 2, 3).reshape(kh, -1, d)[:, : kl[bi]].repeat_interleave(group, dim=0)
        vv = v[vt[bi]].permute(1, 0, 2, 3).reshape(kh, -1, d)[:, : kl[bi]].repeat_interleave(group, dim=0)
        scores = q[bi, :, : ql[bi]] @ kk.transpose(-1, -2) * (d**-0.5 * dq * dk)
        ref[bi, :, : ql[bi]] = scores.softmax(-1) @ vv * dv
        logs[bi, :, : ql[bi]] = scores.logsumexp(-1)
    amax = ref.abs().max().item()
    ref = ref * so
    got = buf["o"].cpu().double()
    floor = (ref - ref.to(out_dtype).double()).abs().max().item()
    tolerance = max(0.04, 3 * floor) if out_dtype == torch.float8_e4m3fn else 0.04
    assert torch.isfinite(got).all()
    assert (got - ref).abs().max().item() <= tolerance
    assert abs(buf["amax_o"].item() - amax) <= 0.03
    # The D256 body's polynomial exp2 (ex2_emulation_2) biases its row sums; its suites hold Stats to 0.01 (sdpa_fp8_d256_padding).
    torch.testing.assert_close(buf["lse"].cpu().double().reshape_as(logs), logs, atol=0.01 if d == 256 else 6e-4, rtol=0)
    expected = {name: buf[name].clone() for name in ("o", "lse", "amax_o")}
    capture = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(capture):
            graph.execute(vp, ws)
        for name in expected:
            buf[name].view(torch.uint8).fill_(127)
        capture.replay()
        for name, output in expected.items():
            assert torch.equal(buf[name].view(torch.uint8), output.view(torch.uint8)), name
    finally:
        capture.reset()


@pytest.mark.parametrize(
    "in_key,stats,amax,log2,split",
    [
        ("e4m3", False, False, False, 1),
        ("e5m2", True, False, True, 4),
        ("e4m3", True, True, True, 1),
        ("e5m2", False, False, False, 4),
    ],
)
def test_native_fp8_decode_optional_outputs(in_key, stats, amax, log2, split, monkeypatch):
    from determinism_utils import assert_bitwise, snapshot

    loaded = _observe_loader(monkeypatch)
    graph, vp, ws, buf, _ = paged._run_graph_fp8(
        3,
        8,
        1,
        128,
        16,
        33,
        [513, 77, 0],
        True,
        in_key=in_key,
        out_dt=torch.bfloat16,
        s_q=1,
        stats=stats,
        amax=amax,
        stats_log2=log2,
        explicit_pack=True,
        explicit_split=split,
        explicit_cga=1,
        return_case=True,
    )
    _assert_decode(loaded[-1])
    names = ("o",) + (("lse",) if stats else ()) + (("amax_o",) if amax else ())
    baseline = snapshot({name: buf[name] for name in names})
    capture = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(capture):
            graph.execute(vp, ws)
        buf["o"].fill_(torch.nan)
        if stats:
            buf["lse"].fill_(torch.nan)
        buf["amax_o"].fill_(999)
        capture.replay()
        assert_bitwise({name: buf[name] for name in names}, baseline, "optional-output retained replay")
        if not amax:
            assert buf["amax_o"].item() == 999
    finally:
        try:
            torch.cuda.synchronize()
        finally:
            capture.reset()


@pytest.mark.parametrize("in_key", ["e4m3", "e5m2"])
def test_native_fp8_decode_direct_partial_log_base(in_key, monkeypatch):
    from cudnn.sdpa.fwd import api_dsl

    original = api_dsl.load_template
    observed = []

    def direct_params(path, params, **kwargs):
        # The normal adapter clears this flag for partials. Exercise a direct
        # template declaration that still requests log2, as allowed by its ABI.
        assert params.split_kv == 4
        mod = original(path, replace(params, stats_log2=True), **kwargs)
        assert mod.CFG.STATS_LOG2 and mod.SPLIT_KV == 4
        observed.append(mod)
        return mod

    monkeypatch.setattr(api_dsl, "load_template", direct_params)
    paged._run_graph_fp8(
        3, 8, 1, 128, 16, 33, [513, 77, 0], True, in_key=in_key, out_dt=torch.bfloat16, stats_log2=True, explicit_pack=True, explicit_split=4, explicit_cga=1
    )
    assert observed


def check_architecture_route(monkeypatch):
    from cudnn.sdpa import graph_analyzer
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs
    from cudnn.sdpa.fwd.heuristics import select_sm100_small_fp8_geometry

    loaded = _observe_loader(monkeypatch)
    graph, _, _, _, _ = paged._run_graph_fp8(
        2,
        16,
        2,
        128,
        16,
        9,
        [129, 77],
        True,
        s_q=1,
        explicit_pack=True,
        explicit_split=2,
        explicit_cga=1,
        return_case=True,
    )
    facts = graph_analyzer.analyze(graph)
    knobs = SdpaFwdKnobs(tile_m=128, tile_n=128, cga=1, pack_gqa=True, split_kv=2)
    select = lambda **changes: select_sm100_small_fp8_geometry(replace(facts, **changes), knobs)
    for cc in ((10, 0), (10, 3)):
        assert select(device_cc=cc, b=65535).decode_q_tile == 16
        assert select(device_cc=cc, b=65536).decode_q_tile == 0
    assert loaded[-1].__file__.endswith("sm100/d128_fp8_swap_ab/kernel.py")


@pytest.mark.host_only(100)
@pytest.mark.parametrize("dtype_qkv,dtype_o,split", [(0, 0, 1), (1, 2, 4), (0, 3, 4), (1, 0, 1)])
def test_native_fp8_decode_score_release(tmp_path, dtype_qkv, dtype_o, split):
    """Each score-slot credit of a pair of tiles must depend on all eight TMEM words of its tile (two 16x256b loads)."""
    import os
    from pathlib import Path
    import subprocess
    import sys
    import textwrap

    import cudnn
    import warm_stress

    source = textwrap.dedent("""
        import faulthandler, sys
        from pathlib import Path
        faulthandler.dump_traceback_later(150, exit=True)
        sys.meta_path[:] = [f for f in sys.meta_path if "editable" not in str(f).lower()]
        sys.path[:0] = sys.argv[1:3]
        import cudnn
        assert Path(cudnn.__file__).resolve().parent.parent == Path(sys.argv[1]).resolve()
        from cudnn.sdpa.fwd.api_dsl import _load_sm100_kernel_module
        from cudnn.sdpa.fwd.config_sm100 import TemplateParamsDecode
        params = TemplateParamsDecode(
            dtype_qkv=int(sys.argv[3]), dtype_o=int(sys.argv[4]), split_kv=int(sys.argv[5]),
            cta_mma=1, paged_kv=True, page_size=16, seq_kv_lens_present=True,
            decode_q_tile=16, decode_live_columns=8,
        )
        mod = _load_sm100_kernel_module((128, 128), params, fp8=True, pertensor=True)
        assert mod.__file__.endswith("sm100/d128_fp8_swap_ab/kernel.py")
        mod.compile_prepared()
    """)
    test_root = Path(__file__).resolve().parents[2]
    # CI imports an installed wheel; its source checkout has no native module.
    # Compile the same package the parent loaded, including editable worktrees.
    source_root = Path(cudnn.__file__).resolve().parent.parent
    env = dict(
        os.environ,
        CUTE_DSL_DUMP_DIR=str(tmp_path),
        CUTE_DSL_KEEP="ptx,cubin",
        CUTE_DSL_ARCH="sm_100a",
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="1",
        CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO="0",
    )
    argv = [sys.executable, "-c", source, str(source_root), str(test_root), str(dtype_qkv), str(dtype_o), str(split)]
    try:
        result = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"score release compile timed out:\n{exc.stdout}\n{exc.stderr}")
    assert result.returncode == 0, result.stdout + result.stderr
    bodies = [p.read_text() for p in tmp_path.glob("*.ptx") if "tcgen05.mma" in p.read_text()]
    assert len(bodies) == 1, f"expected one attention PTX, found {len(bodies)}"
    sites = warm_stress.assert_release_dependence(bodies[0], sites=2, words=8)
    for site in [site for site in sites if site.dependent]:
        assert site.loads == 2 and site.loaded_registers == 8, site
