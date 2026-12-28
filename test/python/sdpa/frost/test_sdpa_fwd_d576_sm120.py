# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Native SM120 D576/V512: direct Q, split-head swizzles and drained-KV epilogue."""

from dataclasses import replace

import pytest
import torch

from frost_test_utils import requires_blackwell_geforce, requires_dsl, sm120_half_owner
from sdpa.frost import test_sdpa_fwd_dsl_sm120 as dense
from sdpa.frost import test_sdpa_fwd_paged_sm120 as paged
from sdpa.frost import test_sdpa_prepared_sm120 as prepared

pytestmark = [pytest.mark.L0, requires_dsl, requires_blackwell_geforce]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "dims,mask,packed,splits,page,sq",
    [
        ((576, 512), "none", False, 1, 16, 1),
        ((576, 512), "none", True, 3, 128, 7),
        ((520, 504), "band", False, 1, 8, 67),
        ((568, 264), "br_swa", True, 3, 256, 37),
        ((576, 512), "none", False, 1, 128, 257),
        ((576, 512), "br_swa", False, 3, 16, 129),
    ],
    ids=["plain", "split_pack", "q_envelope", "v_envelope", "reuse", "empty_splits"],
)
def test_d576_paged(dtype, dims, mask, packed, splits, page, sq, monkeypatch):
    paged.test_sm120_frost_paged_d512(dtype, dims, mask, packed, splits, page, sq, True, monkeypatch)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("dims,packed,splits", [((576, 512), True, 3), ((520, 504), False, 1)], ids=["split_pack", "envelope"])
def test_d576_mixed_paged(dtype, kv_dtype, dims, packed, splits, monkeypatch):
    paged.test_sm120_frost_paged_mixed_fp8(dtype, kv_dtype, dims, 64, 32, packed, splits, "br_swa", 129, monkeypatch)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("splits", [1, 3])
@pytest.mark.parametrize("latent", [False, True], ids=["separate_v", "v_aliases_k"])
def test_d576_paged_determinism(dtype, packed, splits, latent):
    paged.test_sm120_frost_paged_width_determinism(dtype, (576, 512), packed, tile_m=64, tile_n=32, split_kv=splits, latent=latent)


@pytest.mark.parametrize("dtype,kv_dtype", [(torch.float16, torch.float8_e4m3fn), (torch.bfloat16, torch.float8_e5m2)])
@pytest.mark.parametrize("splits", [1, 3])
def test_d576_mixed_paged_determinism(dtype, kv_dtype, splits):
    paged.test_sm120_frost_paged_width_determinism(dtype, (576, 512), True, tile_m=64, tile_n=32, split_kv=splits, kv_dtype=kv_dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dims,mode", [((576, 512), "plain"), ((520, 504), "band"), ((568, 264), "packed")])
def test_d576_dense_features(dtype, dims, mode, monkeypatch):
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    monkeypatch.setattr(SdpaFwdDslSm120, "_persistent_ctas", lambda self, device: 2)
    opts = {}
    if mode == "band":
        opts.update(window_size_left=29, window_size_right=3, causal_bottom_right=True)
    elif mode == "packed":
        opts.update(is_causal=True, window_size_left=37, pack_gqa=True)
    dense._run_case(
        batch=2,
        h_q=12,
        h_kv=2,
        s_q=129,
        s_kv=193,
        head_dim=dims[0],
        head_dim_v=dims[1],
        dtype=dtype,
        q_tile=64,
        kv_tile=32,
        with_sink=True,
        check_stats=True,
        **opts,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dims", [(576, 512), (520, 264)])
def test_d576_dense_pitched_rebind(dtype, dims):
    prepared.test_sm120_prepared_rebind_strides_and_storage(*dims, dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
def test_d576_thd(dtype, stats_layout):
    dense._run_thd_case(
        seq_q_lens=[65, 0, 1, 129],
        seq_kv_lens=[97, 3, 0, 193],
        h_q=4,
        h_kv=2,
        head_dim=576,
        head_dim_v=512,
        dtype=dtype,
        is_causal=True,
        with_sink=True,
        check_stats=True,
        stats_layout=stats_layout,
        nan_capacity_tail=True,
    )


def test_d576_admission():
    from cudnn.sdpa.fwd.config_sm120 import D576_FLAVOR, pick_flavor, smem_bytes
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS, SdpaFwdKnobs, mismatch
    from cudnn.sdpa.graph_analyzer import analyze

    g, _, _, _, _, _ = paged._case(torch.float16, 2, 16, True, False, dims=(576, 512), tile_m=64, tile_n=32, sq=1, explicit_plan=True)
    facts, rows = analyze(g), {s.name: s.capabilities for s in ENGINE_SPECS}

    def caps(dims):
        return rows[sm120_half_owner(*dims)]

    for dims in ((576, 512), (520, 264), (568, 504)):
        assert pick_flavor(*dims, False) == D576_FLAVOR
        assert pick_flavor(*dims, True) is None
        assert smem_bytes(*dims, 64, 32) == 98328
        for splits in (1, 3):
            assert mismatch(caps(dims), replace(facts, d_qk=dims[0], d_v=dims[1]), SdpaFwdKnobs(tile_m=64, tile_n=32, split_kv=splits)) is None
    for dims in ((584, 512), (576, 520), (576, 256), (516, 512)):
        assert mismatch(caps(dims), replace(facts, d_qk=dims[0], d_v=dims[1]), SdpaFwdKnobs(tile_m=64, tile_n=32)) is not None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("thd,splits", [(False, 1), (False, 3), (True, 1)], ids=["dense", "dense_split", "thd"])
def test_d576_dense_thd_determinism(dtype, thd, splits, *, dims=(576, 512), num_q_heads=6, num_kv_heads=1, neighbor_repeats=64):
    import cudnn
    from cudnn.engines.manifest import engines_for
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs
    from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot

    h, hk, sq, sk = num_q_heads, num_kv_heads, 17, 67
    dq, dv = dims
    rng = torch.Generator().manual_seed(576512)
    records = [tuple((torch.randn(shape, generator=rng) * 0.25).to(dtype) for shape in ((h, sq, dq), (hk, sk, dq), (hk, sk, dv))) for _ in range(3)]
    sink_cpu = torch.linspace(-1, 1, h)
    sink = sink_cpu.cuda().view(1, h, 1, 1)
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16

    def prepare(order):
        b = len(order)
        g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        tensors, buffers, offsets, vp = {}, {}, {}, {}
        for name, heads, length, dim in (("q", h, sq, dq), ("k", hk, sk, dq), ("v", hk, sk, dv), ("o", h, sq, dv)):
            raw = torch.full((b, length, heads, dim), float("nan"), dtype=dtype, device="cuda")
            buffers[name] = raw.transpose(1, 2)
            if name != "o":
                slot = ("q", "k", "v").index(name)
                for row, record in enumerate(order):
                    buffers[name][row].copy_(records[record][slot])
                tensors[name] = g.tensor_like(buffers[name], name=name)
                vp[tensors[name]] = buffers[name]
            if thd:
                offsets[name] = (torch.arange(b + 1, device="cuda", dtype=torch.int64) * length * heads * dim).view(-1, 1, 1, 1)
                buffers["off_" + name] = offsets[name]
                off = g.tensor_like(offsets[name], name="off_" + name)
                vp[off] = offsets[name]
                if name != "o":
                    tensors[name].set_ragged_offset(off)
                else:
                    tensors["off_o"] = off
        opts = {}
        if thd:
            for name, length in (("ql", sq), ("kl", sk)):
                buffers[name] = torch.full((b, 1, 1, 1), length, dtype=torch.int32, device="cuda")
                tensors[name] = g.tensor_like(buffers[name], name=name)
                vp[tensors[name]] = buffers[name]
            opts.update(use_padding_mask=True, seq_len_q=tensors["ql"], seq_len_kv=tensors["kl"])
        st = g.tensor_like(sink, name="sink")
        vp[st] = sink
        o, lse = g.sdpa(
            q=tensors["q"],
            k=tensors["k"],
            v=tensors["v"],
            attn_scale=dq**-0.5,
            generate_stats=True,
            sink_token=st,
            use_causal_mask_bottom_right=True,
            sliding_window_length=24,
            **opts,
        )
        o.set_output(True).set_dim(buffers["o"].shape).set_stride(buffers["o"].stride())
        if thd:
            o.set_ragged_offset(tensors["off_o"])
            raw_lse = torch.full((b, sq, h), float("nan"), device="cuda")
            buffers["lse"] = raw_lse.transpose(1, 2)
            offsets["lse"] = (torch.arange(b + 1, device="cuda", dtype=torch.int64) * sq * h).view(-1, 1, 1, 1)
            buffers["off_lse"] = offsets["lse"]
            off = g.tensor_like(offsets["lse"], name="off_lse")
            vp[off] = offsets["lse"]
            lse.set_ragged_offset(off)
        else:
            buffers["lse"] = torch.full((b, h, sq), float("nan"), device="cuda")
        lse.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim([b, h, sq, 1]).set_stride([*buffers["lse"].stride(), 1])
        vp[o], vp[lse] = buffers["o"], buffers["lse"]
        g.validate()
        g.build_operation_graph()
        selected = next(engine for engine in engines_for(g) if engine.name == sm120_half_owner(dq, dv))
        g.create_execution_plan(selected.engine_id, SdpaFwdKnobs(tile_m=64, tile_n=32, sched_policy=0, split_kv=splits, pack_gqa=not thd))
        g.select_plan(0)
        g.check_support()
        g.build_plans()
        plan = g._compiled_plans[g._plan_index]
        assert plan._prepared is not None and plan._prepared.spec.native is not None
        ws = torch.full((max(1, g.get_workspace_size()),), 239, dtype=torch.uint8, device="cuda")

        def launch():
            g.execute(vp, ws)
            return {name: buffers[name] for name in ("o", "lse")}

        return buffers, launch

    buffers, launch = prepare([0])
    original = snapshot({name: buffers[name] for name in ("q", "k", "v")})
    expected = assert_replays(launch, repeats=4)
    assert_bitwise({name: buffers[name] for name in original}, original, "input mutation")
    qq, kk, vv = records[0]
    scores = qq.double() @ kk.double().repeat_interleave(h // hk, 0).transpose(-1, -2) * dq**-0.5
    diagonal = torch.arange(sq)[:, None] + sk - sq
    keys = torch.arange(sk)[None, :]
    scores.masked_fill_((keys > diagonal) | (keys < diagonal - 23), -torch.inf)
    ref_lse = torch.logaddexp(scores.logsumexp(-1), sink_cpu.double()[:, None])
    ref_o = (scores - ref_lse[..., None]).exp() @ vv.double().repeat_interleave(h // hk, 0)
    torch.testing.assert_close(expected["o"][0].cpu().double(), ref_o, atol=0.003, rtol=0.02)
    torch.testing.assert_close(expected["lse"][0].cpu().double(), ref_lse, atol=0.0006, rtol=0)
    for order in ([1, 0, 0, 2], [1, 2] * neighbor_repeats + [0]):
        buffers, launch = prepare(order)
        replay_inputs = {name: buffers[name].clone() for name in ("q", "k", "v")} if thd else None
        launch()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            torch.cuda.set_sync_debug_mode("error")
            try:
                launch()
            finally:
                torch.cuda.set_sync_debug_mode("default")
        try:
            for scale in (0.5, -0.75):
                empty_neighbor = thd and scale > 0
                if thd:
                    # SM120 THD uses compact prefixes. When a neighbor becomes
                    # empty, repack subsequent sequences; fixed physical gaps
                    # are a separate contract this row does not implement.
                    for name in ("q", "k", "v"):
                        if empty_neighbor:
                            buffers[name][:-1].copy_(replay_inputs[name][1:])
                        else:
                            buffers[name].copy_(replay_inputs[name])
                    buffers["ql"][0] = 0 if empty_neighbor else sq
                    buffers["kl"][0] = 0 if empty_neighbor else sk
                    prefix = (torch.arange(len(order) + 1, device="cuda", dtype=torch.int64) - int(empty_neighbor)).clamp_min_(0)
                    for name, span in (("q", sq * h * dq), ("k", sk * hk * dq), ("v", sk * hk * dv), ("o", sq * h * dv), ("lse", sq * h)):
                        buffers["off_" + name].copy_((prefix * span).view(-1, 1, 1, 1))
                if not empty_neighbor:
                    buffers["k"][0].mul_(scale)
                    buffers["v"][0].add_(scale)
                buffers["o"].fill_(float("nan"))
                buffers["lse"].fill_(float("nan"))
                captured.replay()
                for row, record in enumerate(order):
                    if record == 0:
                        physical_row = row - int(empty_neighbor)
                        assert_bitwise(snapshot({name: buffers[name][physical_row : physical_row + 1] for name in expected}), expected, f"batch row {row}")
        finally:
            torch.cuda.synchronize()
            captured.reset()
    suffix = f"-h{h}kv{hk}" if (h, hk) != (6, 1) else ""
    assert_golden(f"sdpa-sm120-d{dq}v{dv}-{'thd' if thd else 'dense'}-split{splits}-{dtype}{suffix}", {"q": qq, "k": kk, "v": vv, "sink": sink_cpu}, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dims", [(512, 512), (576, 512)])
@pytest.mark.parametrize("group", [96, 128])
@pytest.mark.parametrize("splits", [1, 3])
def test_sm120_wide_subgroup_dense_determinism(dtype, dims, group, splits):
    test_d576_dense_thd_determinism(dtype, False, splits, dims=dims, num_q_heads=2 * group, num_kv_heads=2, neighbor_repeats=16)


def _strided_copy(t, fill=None):
    out = torch.empty_strided(t.shape, t.stride(), device=t.device, dtype=t.dtype)
    return out.copy_(t if fill is None else fill(t))


def _mla_paged_decode(dtype, splits, batch, max_kv, latent, *, h=128, page=64, seed=5760, nhd=False):
    """A one-row paged D576/V512 decode plan over 64-token pages. ``latent``: V is K's first 512 columns under K's
    table (an MLA latent cache); otherwise V has its own pool and table. ``nhd``: K's pool is token-major (one KV head
    between the token and the feature axis)."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    d, dv = 576, 512
    gen = torch.Generator().manual_seed(seed + splits)
    pages = max_kv // page
    pool = batch * pages + 7
    t = dict(
        q=(torch.randn(batch, h, 1, d, generator=gen) * 0.3).to(dtype).cuda(),
        k=(
            (torch.randn(pool, page, 1, d, generator=gen) * 0.3).to(dtype).cuda().transpose(1, 2)
            if nhd
            else (torch.randn(pool, 1, page, d, generator=gen) * 0.3).to(dtype).cuda()
        ),
        kt=torch.randperm(pool, generator=gen)[: batch * pages].view(batch, pages).int().cuda(),
        kl=torch.randint(max_kv - 3 * page, max_kv + 1, (batch,), generator=gen).int().cuda(),
        o=torch.empty(batch, h, 1, dv, dtype=dtype, device="cuda"),
        lse=torch.empty(batch, h, 1, dtype=torch.float32, device="cuda"),
    )
    if latent:
        t["v"], t["vt"] = t["k"][..., :dv], t["kt"]
    else:
        t["v"] = (torch.randn(pool, page, 1, dv, generator=gen) * 0.3).to(dtype).cuda().transpose(1, 2)
        t["vt"] = torch.randperm(pool, generator=gen)[: batch * pages].view(batch, pages).int().cuda()
    api = SdpaFwdDslSm120(
        t["q"],
        t["k"],
        t["v"],
        t["o"],
        t["lse"],
        is_causal=True,
        causal_bottom_right=True,
        seq_kv_lens_present=True,
        paged_page_size=page,
        paged_max_seq_len_kv=max_kv,
        paged_table_stride=t["kt"].stride(),
        paged_table_v_stride=t["vt"].stride(),
        tile_m=64,
        tile_n=32,
        split_kv=splits,
        pack_gqa=True,
        sched_policy=0,
    )
    api.check_support()
    api.compile()
    assert api._k_mod.__file__.replace("\\", "/").endswith("/sm120/d512_f16_paired/kernel.py")
    assert api._k_mod.PARAMS.page_size == page and api._k_mod.PARAMS.split_kv == splits
    workspace = torch.empty(api.scratch_workspace_bytes() + 16, dtype=torch.uint8, device="cuda")

    def launch(b=t):
        api.execute(b["q"], b["k"], b["v"], b["o"], b["lse"], seq_kv_lens=b["kl"], block_table=b["kt"], block_table_v=b["vt"], workspace=workspace)

    def check(b=t, every=7):
        for i in range(0, batch, every):
            n = int(b["kl"][i])
            kk = b["k"][b["kt"][i].long()].transpose(0, 1).reshape(page * pages, d)[:n].double()
            vv = b["v"][b["vt"][i].long()].transpose(0, 1).reshape(page * pages, dv)[:n].double()
            scores = b["q"][i, :, 0].double() @ kk.t() * d**-0.5
            torch.testing.assert_close(b["o"][i, :, 0].double(), scores.softmax(-1) @ vv, atol=3e-3, rtol=2e-2)
            torch.testing.assert_close(b["lse"][i, :, 0].double(), scores.logsumexp(-1), atol=3e-4, rtol=3e-4)

    return t, launch, check, api


@pytest.mark.parametrize("dtype,splits", [(torch.float16, 1), (torch.bfloat16, 3)])
def test_d576_paged_latent_cache_v_aliasing_k_and_fallback(dtype, splits):
    """V as K's first 512 columns under K's page table, a copy of K's pool under K's table, a different pool under K's
    table, and a different table over K's pool. The copy runs the separate-V tile on the aliased binding's values: it,
    and a replay of the aliased binding, match bitwise. Each binding matches the reference, so a pool guard that let a
    different pool through K's slot would fail its check."""
    from determinism_utils import assert_bitwise

    t, launch, check, _ = _mla_paged_decode(dtype, splits, batch=9, max_kv=1024, latent=True)
    gen = torch.Generator().manual_seed(77)
    bindings = {
        "aliased": t,
        "aliased replay": t,
        "copied pool": {**t, "v": _strided_copy(t["k"])[..., :512]},
        "separate pool": {**t, "v": _strided_copy(t["k"], lambda k: (torch.randn(k.shape, generator=gen) * 0.3).to(k.dtype).cuda())[..., :512]},
        "separate table": {**t, "vt": _strided_copy(t["kt"], lambda kt: kt.flip(1))},
    }
    outputs = {}
    for name, binding in bindings.items():
        binding["o"].fill_(torch.nan)
        binding["lse"].fill_(torch.nan)
        launch(binding)
        check(binding, every=1)
        outputs[name] = {"o": binding["o"].clone(), "lse": binding["lse"].clone()}
    for name in ("aliased replay", "copied pool"):
        assert_bitwise(outputs[name], outputs["aliased"], f"V aliasing K vs {name}")
    assert not torch.equal(outputs["aliased"]["o"], outputs["separate pool"]["o"])
    assert not torch.equal(outputs["aliased"]["o"], outputs["separate table"]["o"])


@pytest.mark.parametrize("nhd", [False, True], ids=["hnd", "nhd"])
def test_d576_paged_latent_cache_dispatch(nhd):
    """Which tile each binding launches, read from the profiler's kernel names (the shared-K/V tile's symbol carries its
    class name): V aliasing K's pool and table, in either pool layout, runs the shared tile; a copied pool or another
    table runs the separate-V tile."""
    from launch_records import kernel_records

    t, launch, check, _ = _mla_paged_decode(torch.float16, 1, batch=9, max_kv=1024, latent=True, nhd=nhd)
    bindings = {
        "aliased": (t, True),
        "copied pool": ({**t, "v": _strided_copy(t["k"])[..., :512]}, False),
        "separate table": ({**t, "vt": _strided_copy(t["kt"], lambda kt: kt.flip(1))}, False),
    }
    for name, (binding, shared) in bindings.items():
        records = kernel_records(lambda: launch(binding))
        if not records:
            pytest.skip("the profiler recorded no kernel on this node")
        check(binding, every=1)
        names = [r.name for r in records if "sdpa_fwd_sm120_d512_paired" in r.name]
        assert len(names) == 1 and ("SM120SharedKVForward" in names[0]) == shared, (name, [r.name for r in records])


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("gpu_exclusive")
@pytest.mark.parametrize("latent", [False, True], ids=["separate_v", "v_aliases_k"])
@pytest.mark.parametrize("dtype,splits,batch,max_kv", [(torch.float16, 1, 192, 512), (torch.bfloat16, 4, 48, 2048)], ids=["fp16-split1", "bf16-split4"])
def test_d576_paged_decode_refill_stress(dtype, splits, batch, max_kv, latent):
    """Warm stress of the paged K/V stages that the load warps refill after the consumed barriers."""
    from warm_stress import StressCase, assert_warm_stress

    t, launch, check, api = _mla_paged_decode(dtype, splits, batch, max_kv, latent)
    launch()
    # Toleranced correctness is separate from the stress helper's cold byte reference.
    check()
    # The launch is persistent: min(units, one CTA per SM) blocks, each walking its units in turn and refilling the same
    # stages across them. The shared-K/V ring primes two slots, the separate tile one K and one V stage.
    units = batch * (128 // 64) * splits
    blocks = min(units, api._persistent_ctas(t["q"].device))
    assert units >= 2 * blocks
    unit_tiles = (max_kv - 3 * 64) // 32 // splits
    assert_warm_stress(
        StressCase(
            name=f"sm120-d576v512-paged-{dtype}-split{splits}-{'v_aliases_k' if latent else 'separate_v'}",
            launch=launch,
            outputs={"o": t["o"], "lse": t["lse"]},
            thread_blocks=blocks,
            refills_per_launch=units // blocks * unit_tiles - (2 if latent else 1),
        ),
    )
