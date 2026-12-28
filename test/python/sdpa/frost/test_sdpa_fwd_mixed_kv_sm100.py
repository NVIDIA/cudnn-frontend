# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Half Q stays half when native D128 / D64 reads independently typed FP8 K/V."""

import itertools

import pytest
import torch

import mixed_kv_cases as _mixed_checks

from frost_test_utils import _SM, requires_dsl
from test_utils import torch_fork_set_rng


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("qdtype", ["BFLOAT16", "HALF"])
@pytest.mark.parametrize("kvdtype", ["FP8_E4M3", "FP8_E5M2"])
def test_mixed_graph_dtype_facts_and_admission(qdtype, kvdtype, monkeypatch):
    return _mixed_checks.check_graph_dtype_facts_and_admission(qdtype, kvdtype, monkeypatch)


_CASES = [
    (q, kv, cga, layout, 1, "graph")
    for q, kv, cga, layout in itertools.product((torch.bfloat16, torch.float16), (torch.float8_e4m3fn, torch.float8_e5m2), (1, 2), ("dense", "paged"))
]
_CASES += [(q, torch.float8_e4m3fn, cga, "paged", 3, "graph") for q, cga in itertools.product((torch.bfloat16, torch.float16), (1, 2))]
_CASES += [(q, kv, 1, "dense", 1, "standalone") for q, kv in itertools.product((torch.bfloat16, torch.float16), (torch.float8_e4m3fn, torch.float8_e5m2))]


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="native SM100/SM103 mixed KV")
@pytest.mark.parametrize("qdtype,kvdtype,cga,layout,splits,entry", _CASES)
@torch_fork_set_rng(seed=49382)
def test_mixed_dense_paged_rebind_capture(qdtype, kvdtype, cga, layout, splits, entry, monkeypatch, cudnn_handle):
    return _mixed_checks.check_dense_paged_rebind_capture(qdtype, kvdtype, cga, layout, splits, entry, monkeypatch, cudnn_handle)


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="native SM100/SM103 mixed KV")
@pytest.mark.parametrize(
    "qdtype,kvdtype,paged,splits",
    [(q, kv, paged, 1) for q, kv, paged in itertools.product(("bfloat16", "float16"), ("float8_e4m3fn", "float8_e5m2"), (False, True))]
    + [(q, kv, paged, split) for q, kv, paged, split in itertools.product(("bfloat16", "float16"), ("float8_e4m3fn", "float8_e5m2"), (False, True), (2, 5))],
)
def test_mixed_physical_thd_origins(qdtype, kvdtype, paged, splits, monkeypatch):
    from cudnn.sdpa.fwd import api_dsl
    from test_sdpa_fwd_paged_thd_origins import test_paged_thd_origins_rebind_and_capture as paged_case
    from test_sdpa_fwd_thd_origins import test_independent_thd_origins_rebind_and_capture as thd_case

    loaded = []
    original = api_dsl.load_template

    def load(*args, **kwargs):
        module = original(*args, **kwargs)
        if hasattr(module, "MIXED_FP8_KV"):
            loaded.append(module)
        return module

    monkeypatch.setattr(api_dsl, "load_template", load)
    stats = "head" if kvdtype == "float8_e5m2" else "token"
    if paged:
        paged_case(
            128,
            qdtype,
            "hnd" if stats == "head" else "nhd",
            stats,
            1 if splits > 1 else 2,
            splits,
            True,
            page_size=8 if stats == "token" else 128,
            # Preserve the half family's existing SM100 THD split domain.
            # The unsplit prefill body supports sinks; the packed split host
            # does not admit them for this architecture and head dimension.
            sink=0.25 if splits == 1 else None,
            kv_dtype_name=kvdtype,
        )
    else:
        thd_case(128, qdtype, stats, True, splits == 1, splits, kv_dtype_name=kvdtype)
    assert loaded and all(m.MIXED_FP8_KV for m in loaded)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("q,kv", itertools.product((2, 3), (0, 1)))
def test_mixed_decode_resource_domain(q, kv):
    from dataclasses import replace
    from cudnn.sdpa.fwd.config_sm100 import TemplateParams, make_cfg_d128_decode, _d128_smem_bytes
    from cudnn.sdpa.fwd.config_sm107 import make_cfg_d192 as rubin_cfg

    params = TemplateParams(dtype_qkv=q, cta_mma=1)
    uniform, _ = make_cfg_d128_decode(params)
    mixed, _ = make_cfg_d128_decode(replace(params, dtype_kv=kv))
    assert uniform.STAGES_KV == 3 and _d128_smem_bytes(uniform) == 224 * 1024
    assert mixed.STAGES_KV == 2 and _d128_smem_bytes(mixed) == 176 * 1024
    assert mixed.DTYPE_KV == kv and mixed.DTYPE_QKV == mixed.DTYPE_O == q
    with pytest.raises(ValueError, match="independent FP8 KV"):
        make_cfg_d128_decode(replace(params, dtype_kv=kv, single_q_head_dim=192, thd_varlen=True, seq_kv_lens_present=True))
    with pytest.raises(ValueError, match="independent FP8 KV"):
        rubin_cfg(replace(params, dtype_kv=kv))


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="native SM100/SM103 mixed KV")
@pytest.mark.parametrize(
    "qdtype,kvdtype",
    list(itertools.product((torch.bfloat16, torch.float16), (torch.float8_e4m3fn, torch.float8_e5m2)))
    + [(torch.bfloat16, torch.bfloat16), (torch.float16, torch.float16)],
)
@pytest.mark.parametrize("prefix_q", [False, True])
@pytest.mark.parametrize("entry", ["graph", "standalone"])
@torch_fork_set_rng(seed=49383)
def test_half_q_single_q_ragged_decode(qdtype, kvdtype, prefix_q, entry, cudnn_handle):
    return _mixed_checks.check_single_q_ragged_decode(qdtype, kvdtype, prefix_q, entry, cudnn_handle)


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="native SM100/SM103 mixed KV")
@pytest.mark.parametrize("qdtype,kvdtype", itertools.product((torch.bfloat16, torch.float16), (torch.float8_e4m3fn, torch.float8_e5m2)))
@torch_fork_set_rng(seed=49384)
def test_mixed_compact_thd_split_standalone(qdtype, kvdtype):
    return _mixed_checks.check_compact_thd_split_standalone(qdtype, kvdtype)


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (90, 100, 103), reason="native SM90/SM100/SM103 mixed KV")
@pytest.mark.parametrize("qdtype,kvdtype", itertools.product((torch.bfloat16, torch.float16), (torch.float8_e4m3fn, torch.float8_e5m2)))
@pytest.mark.parametrize("swizzle", [64, 128])
@pytest.mark.parametrize("form", ["packed", "via_f16", "alu"])
def test_mixed_conversion_all_encodings(qdtype, kvdtype, swizzle, form):
    """Every FP8 code widens exactly to its swizzled half-layout address. ``packed`` is the SM100 / SM103 form; the
    strided ``via_f16`` and ``alu`` forms are SM90's (PTX valid from sm_90). ``alu`` leaves NaN and Inf codes unspecified."""
    if form == "packed" and _SM == 90:
        pytest.skip("the packed form is SM100 / SM103's")
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
    from cudnn.frost.tile_dsl.handles import SmemTile
    from cudnn.sdpa.fwd.kernels._mixed_kv import convert_fp8_smem_tile

    @cute.kernel
    def convert_kernel(inp: cute.Tensor, out: cute.Tensor, swz: cutlass.Constexpr, form: cutlass.Constexpr):
        lane = cute.arch.thread_idx()[0]
        raw = cutlass.Array(inp.element_type, 16384, alignment=1024, space=cutlass.AddressSpace.smem)
        dest = cutlass.Array(out.element_type, 16384, alignment=1024, space=cutlass.AddressSpace.smem)
        for i in cutlass.range(lane, 16384, 32):
            raw[i] = inp[i]
        cute.arch.barrier()
        width = cutlass.const_expr(swz // 2)
        src = SmemTile(raw, 16384, 16, 1024, 0, tma_granu_elems=width, tma_subtile_stride_elems=width * 128)
        dst = SmemTile(dest, 16384, 16, 1024, 0, tma_granu_elems=width, tma_subtile_stride_elems=width * 128)
        if cutlass.const_expr(form == "packed"):
            convert_fp8_smem_tile(src, dst, swz, out.element_type)
        else:
            convert_fp8_smem_tile(src, dst, swz, out.element_type, chunks=2, via_f16=True, alu=form == "alu")
        cute.arch.barrier()
        for i in cutlass.range(lane, 16384, 32):
            out[i] = dest[i]

    @cute.jit
    def convert_host(inp: cute.Tensor, out: cute.Tensor, swz: cutlass.Constexpr, form: cutlass.Constexpr):
        convert_kernel(inp, out, swz, form).launch(grid=(1, 1, 1), block=(32, 1, 1))

    # Enumerate every input code with different row positions. The reference
    # addresses implement the byte-SMEM and half-SMEM layouts independently.
    width = swizzle // 2
    ix = torch.arange(16384)
    raw = ((ix * 37 + (ix // width) * 13) % 256).to(torch.uint8)
    values = raw.view(kvdtype)
    row, col, outer = (ix // width) % 128, ix % width, (ix // (width * 128)) * (width * 128)
    if swizzle == 128:
        src = outer + row * width + ((col // 16) ^ ((row >> 1) & 3)) * 16 + col % 16
        dst = outer + row * width + (col ^ ((row & 7) * 8))
    else:
        src = outer + row * width + ((col // 16) ^ ((row >> 2) & 1)) * 16 + col % 16
        dst = outer + row * width + ((col // 8) ^ ((row >> 1) & 3)) * 8 + col % 8
    x = values.to("cuda")
    y = torch.empty(16384, dtype=qdtype, device="cuda")
    tx, ty = from_dlpack(x), from_dlpack(y)
    fn = cute.compile(convert_host, tx, ty, swizzle, form)
    fn(tx, ty)
    actual = y.cpu()
    expected = torch.empty(16384, dtype=qdtype)
    expected[dst] = values.float()[src].to(qdtype)
    finite = torch.isfinite(expected.float())
    torch.testing.assert_close(actual.view(torch.int16)[finite], expected.view(torch.int16)[finite], rtol=0, atol=0)
    if form == "alu":
        return
    assert torch.equal(torch.isnan(actual.float()), torch.isnan(expected.float()))
    assert torch.equal(torch.isinf(actual.float()), torch.isinf(expected.float()))
    non_nan = ~torch.isnan(expected.float())
    assert torch.equal(torch.signbit(actual.float())[non_nan], torch.signbit(expected.float())[non_nan])


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="native SM100/SM103 low-bit KV")
@pytest.mark.parametrize("qdtype", [torch.bfloat16, torch.float16])
def test_nvfp4_conversion_all_encodings(qdtype):
    """Every e2m1 code times every finite E4M3 block scale lands exactly, at its swizzled half-layout address."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
    from cudnn.frost.tile_dsl.handles import SmemTile
    from cudnn.sdpa.fwd.kernels._mixed_kv import convert_nvfp4_smem_tile

    n, width, rows = 16384, 64, 128
    sf_row = 2 * width // 16

    @cute.kernel
    def convert_kernel(inp: cute.Tensor, sfs: cute.Tensor, out: cute.Tensor):
        lane = cute.arch.thread_idx()[0]
        raw = cutlass.Array(cutlass.Uint8, n // 2, alignment=1024, space=cutlass.AddressSpace.smem)
        sf = cutlass.Array(cutlass.Uint8, rows * sf_row, alignment=16, space=cutlass.AddressSpace.smem)
        dest = cutlass.Array(out.element_type, n, alignment=1024, space=cutlass.AddressSpace.smem)
        for i in cutlass.range(lane, n // 2, 32):
            raw[i] = inp[i]
        for i in cutlass.range(lane, rows * sf_row, 32):
            sf[i] = sfs[i]
        cute.arch.barrier()
        src = SmemTile(raw, n // 2, 16, 1024, 0, tma_granu_elems=width // 2, tma_subtile_stride_elems=width * rows // 2)
        dst = SmemTile(dest, n, 16, 1024, 0, tma_granu_elems=width, tma_subtile_stride_elems=width * rows)
        convert_nvfp4_smem_tile(src, dst, sf, sf_row, 2 * width, out.element_type)
        cute.arch.barrier()
        for i in cutlass.range(lane, n, 32):
            out[i] = dest[i]

    @cute.jit
    def convert_host(inp: cute.Tensor, sfs: cute.Tensor, out: cute.Tensor):
        convert_kernel(inp, sfs, out).launch(grid=(1, 1, 1), block=(32, 1, 1))

    # The reference addresses implement the packed-byte and half-SMEM layouts independently.
    g = torch.Generator().manual_seed(0)
    raw = torch.randint(0, 256, (n // 2,), dtype=torch.uint8, generator=g)
    finite_e4m3 = torch.tensor([c for c in range(256) if c & 0x7F != 0x7F], dtype=torch.uint8)
    sf = finite_e4m3[torch.arange(rows * sf_row) % finite_e4m3.numel()]
    ix = torch.arange(n)
    sub, row, col = ix // (width * rows), (ix // width) % rows, ix % width
    cb = col // 2
    byte = sub * (width * rows // 2) + row * (width // 2) + ((cb // 16) ^ ((row >> 2) & 1)) * 16 + cb % 16
    nib = (raw.long()[byte] >> (4 * (col % 2))) & 0xF
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    value = e2m1[nib & 7] * torch.where(nib >= 8, -1.0, 1.0)
    scale = sf.view(torch.float8_e4m3fn).float()[row * sf_row + (sub * width + col) // 16]
    dst = sub * (width * rows) + row * width + (col ^ ((row & 7) * 8))
    expected = torch.empty(n, dtype=qdtype)
    expected[dst] = (value * scale).to(qdtype)
    assert torch.equal((value * scale).to(qdtype).float(), value * scale), "the products must be exact in the half type"

    x, s, y = raw.cuda(), sf.cuda(), torch.empty(n, dtype=qdtype, device="cuda")
    tx, ts, ty = from_dlpack(x), from_dlpack(s), from_dlpack(y)
    fn = cute.compile(convert_host, tx, ts, ty)
    fn(tx, ts, ty)
    assert torch.equal(y.cpu().view(torch.int16), expected.view(torch.int16))


_MULTI_Q = "sdpa_fwd_sm100_d128_multi_q"
# The non-batch-invariant prefill body that widens FP8 K/V at each width.
_PREFILL_BODY = {64: _MULTI_Q, 128: _MULTI_Q, 256: "sdpa_fwd_sm100_d256_lookahead"}


def _multi_q_prefill(kv_dtype, b, s_q, s_kv, hq, hk, page, seed, d=128, cga=None):
    """Half-Q causal prefill over K/V stored as ``kv_dtype``, and the same graph over the K/V values widened to bf16.

    Returns ``(launch, outputs, widened_outputs, plan)``: ``launch`` runs the FP8 graph's plan on the width's prefill body; the
    widened graph runs the plan with the same name, so both share every knob and every operation after the widening."""
    import cudnn

    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(b, hq, s_q, d, device="cuda", dtype=torch.bfloat16, generator=g)
    if page:
        pages = b * (s_kv // page)
        shape = (pages, hk, page, d)
        table = torch.randperm(pages, device="cuda", dtype=torch.int32).view(b, 1, s_kv // page, 1).contiguous()
    else:
        shape, table = (b, hk, s_kv, d), None
    k = (torch.randn(shape, device="cuda", generator=g) * 2).to(kv_dtype)
    v = torch.randn(shape, device="cuda", generator=g).to(kv_dtype)
    lq = torch.full((b, 1, 1, 1), s_q, dtype=torch.int32, device="cuda")
    lk = torch.full((b, 1, 1, 1), s_kv, dtype=torch.int32, device="cuda")

    def graph(kk, vv, pick):
        io = cudnn.data_type.BFLOAT16
        gr = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        tq, tk, tv, tlq, tlk = (gr.tensor_like(x) for x in (q, kk, vv, lq, lk))
        if kk.dtype != torch.bfloat16:
            kv_type = {torch.float8_e4m3fn: cudnn.data_type.FP8_E4M3, torch.float8_e5m2: cudnn.data_type.FP8_E5M2}[kk.dtype]
            tk.set_data_type(kv_type)
            tv.set_data_type(kv_type)
        kw, vp = {}, {}
        if table is not None:
            tt = gr.tensor_like(table)
            kw = dict(paged_attention_k_table=tt, paged_attention_v_table=tt, paged_attention_max_seq_len_kv=s_kv)
            vp[tt] = table
        o, stats = gr.sdpa(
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
        out = {"o": torch.empty_like(q), "stats": torch.empty(b, hq, s_q, 1, device="cuda", dtype=torch.float32)}
        o.set_output(True).set_dim(list(out["o"].shape)).set_stride(list(out["o"].stride()))
        stats.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        gr.validate()
        gr.build_operation_graph()
        gr.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        gr.check_support()
        names = [gr.get_plan_name_at_index(i) for i in range(gr.get_execution_plan_count())]
        index = pick(names)
        gr.build_plan_at_index(index)
        ws = torch.empty(max(gr.get_workspace_size_plan_at_index(index), 1), dtype=torch.uint8, device="cuda")
        vp.update({tq: q, tk: kk, tv: vv, tlq: lq, tlk: lk, o: out["o"], stats: out["stats"]})
        return (lambda: gr.execute_plan_at_index(vp, ws, index=index)), out, names[index], (gr, ws, kk, vv)

    def first(names):
        return next(i for i, n in enumerate(names) if n.startswith(_PREFILL_BODY[d]) and (cga is None or f"TILE_CGA_M={cga}" in n))

    launch, out, plan, keep = graph(k, v, first)
    wide_launch, wide, wide_plan, wide_keep = graph(k.to(torch.bfloat16), v.to(torch.bfloat16), lambda names: names.index(plan))
    assert wide_plan == plan
    wide_launch()
    torch.cuda.synchronize()
    launch.keep = (keep, wide_keep, q, table, lq, lk)
    return launch, out, {n: t.clone() for n, t in wide.items()}, plan


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="native SM100/SM103 mixed KV")
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3", "e5m2"])
@pytest.mark.parametrize("page", [0, 64], ids=["dense", "paged64"])
@pytest.mark.parametrize("d,cga", [(64, 1), (128, 2), (256, 2)], ids=["d64", "d128", "d256"])
def test_multi_q_fp8_kv_stores_the_widened_half_bytes(kv_dtype, page, d, cga):
    """The prefill bodies widen each raw FP8 K/V slot exactly (the multi-Q converter warpgroup at D64 / D128, the lookahead
    pair's load and store warps at D256), so O and Stats bytes equal the same plan over the widened half K/V (independent of
    the widening). Five KV tiles per query tile refill the raw slots and the half stages; GQA 4, causal, ragged-free."""
    launch, out, wide, plan = _multi_q_prefill(kv_dtype, 2, 640, 640, 8, 2, page, seed=31, d=d, cga=cga)
    for _ in range(3):
        for t in out.values():
            t.fill_(torch.nan)
        launch()
        torch.cuda.synchronize()
        for name in out:
            assert torch.equal(out[name].view(torch.uint8), wide[name].view(torch.uint8)), f"{plan}: {name} differs from the widened half plan"


@pytest.mark.L0
@requires_dsl
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.skipif(_SM not in (100, 103), reason="native SM100/SM103 mixed KV")
@pytest.mark.parametrize("d,cga", [(128, 2), (64, 1)], ids=["d128-cga2", "d64-cga1"])
def test_multi_q_fp8_kv_raw_slots_under_warm_stress(d, cga):
    """The converter warpgroup releases each raw FP8 slot after reading it and the load warp refills it (AGENTS.md Rule 11).
    A causal prefill that refills the raw and half rings many times per CTA stores, across warm launches and launches behind
    a shared-memory poison, the bytes of the same plan over the widened half K/V; the control runs in the plan's cluster."""
    import warm_stress

    b, s, hq, hk = 4, 2048, 16, 4
    launch, out, wide, plan = _multi_q_prefill(torch.float8_e4m3fn, b, s, s, hq, hk, 64, seed=7, d=d, cga=cga)
    # One CTA per 256 query rows (two 128-row tiles); causal query tile t (of 16) reads K/V tiles [0, t] per head.
    case = warm_stress.StressCase(
        name=f"multi-Q FP8 K/V raw slots ({plan}, paged prefill, page 64)",
        launch=launch,
        outputs=out,
        thread_blocks=b * hq * (s // 256),
        refills_per_launch=b * hq * sum(t + 1 for t in range(s // 128)),
        reference=wide,
    )
    warm_stress.assert_warm_stress(case, validation=warm_stress.stress_validation(cluster=cga))


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="native SM100/SM103 mixed KV")
class TestMultiQPagedDeterminism:
    """The D64 / D128 multi-Q and D256 lookahead bodies over half and FP8 K/V: replay, reordered / duplicated batches, retained
    capture and goldens."""

    from native_d128_dense_paged_determinism import test_sm100_replay_batch_and_golden as _replay

    test_sm100_replay_batch_and_golden = staticmethod(_replay)
