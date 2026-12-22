# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Paged K/V tables and physical THD Q/O/Stats origins are independent."""

import math

import pytest

from frost_test_utils import requires_dsl

pytestmark = [requires_dsl]


@pytest.mark.parametrize(
    "dim,dtype_name,pool_layout,stats_layout,cga,splits,pack_gqa",
    [
        pytest.param(128, "bfloat16", "hnd", "token", 2, 1, True, marks=pytest.mark.L0),
        pytest.param((512, 512), "bfloat16", "hnd", "head", None, 1, False, marks=pytest.mark.L0, id="rubin_d512_2x2"),
        pytest.param((512, 512), "float16", "mixed", "token", None, 1, False, marks=pytest.mark.L1, id="rubin_d512_2x2_fp16_mixed"),
        pytest.param((192, 192), "bfloat16", "hnd", "head", None, 1, False, marks=pytest.mark.L0, id="d192x192_paged_lookahead"),
        pytest.param((192, 192), "float16", "nhd", "token", None, 1, False, marks=pytest.mark.L1, id="d192x192_paged_lookahead_fp16"),
        pytest.param((512, 512), "bfloat16", "nhd", "token", None, 1, True, marks=pytest.mark.L0, id="rubin_d512_2x2_packed"),
        pytest.param(256, "bfloat16", "nhd", "head", None, 1, False, marks=pytest.mark.L1, id="rubin_d256_lookahead"),
        pytest.param((576, 512), "bfloat16", "mixed", "token", 2, 1, True, marks=pytest.mark.L0, id="d576_partial_pack_mixed"),
        pytest.param((576, 512), "bfloat16", "hnd", "head", 2, 1, False, marks=pytest.mark.L0, id="d576_unpacked_hnd"),
        pytest.param((576, 512), "float16", "nhd", "head", 2, 1, True, marks=pytest.mark.L1, id="d576_fp16_partial_pack"),
        pytest.param((576, 512), "bfloat16", "mixed", "token", 2, 5, True, marks=pytest.mark.L0, id="d576_split5_partial_pack_mixed"),
        pytest.param((576, 512), "bfloat16", "hnd", "head", 2, 2, False, marks=pytest.mark.L0, id="d576_split2_unpacked_hnd"),
        pytest.param((576, 512), "float16", "nhd", "head", 2, 9, True, marks=pytest.mark.L1, id="d576_split9_fp16_partial_pack"),
        pytest.param(128, "bfloat16", "nhd", "head", 2, 1, False, marks=pytest.mark.L1, id="unpacked_origins"),
        pytest.param(128, "float16", "nhd", "head", 2, 1, True, marks=pytest.mark.L1),
        pytest.param(128, "bfloat16", "mixed", "token", 2, 1, True, marks=pytest.mark.L1),
        pytest.param(256, "bfloat16", "hnd", "head", 2, 1, True, marks=pytest.mark.L0),
        pytest.param(256, "float16", "nhd", "token", 2, 1, True, marks=pytest.mark.L1),
        pytest.param(256, "bfloat16", "mixed", "head", 2, 1, True, marks=pytest.mark.L1),
        pytest.param(128, "bfloat16", "hnd", "token", 1, 1, True, marks=pytest.mark.L0),
        pytest.param(128, "float16", "nhd", "head", 1, 1, True, marks=pytest.mark.L1),
        pytest.param(128, "bfloat16", "mixed", "token", 1, 1, True, marks=pytest.mark.L1),
        pytest.param(128, "bfloat16", "hnd", "token", None, 1, True, marks=pytest.mark.L0, id="engine_default"),
        pytest.param(128, "bfloat16", "hnd", "token", 1, 2, True, marks=pytest.mark.L0, id="split2_hnd"),
        pytest.param(128, "bfloat16", "hnd", "token", 1, 5, True, marks=pytest.mark.L0, id="integration_split5"),
        pytest.param(128, "float16", "nhd", "head", 1, 3, True, marks=pytest.mark.L1, id="split3_nhd"),
        pytest.param(128, "bfloat16", "mixed", "token", 1, 8, True, marks=pytest.mark.L1, id="split8_mixed"),
        pytest.param(128, "bfloat16", "hnd", "head", 1, 2, False, marks=pytest.mark.L1, id="split2_unpacked"),
        pytest.param((192, 128), "bfloat16", "hnd", "head", 2, 1, False, marks=pytest.mark.L0, id="d192x128_multi_q"),
        pytest.param((192, 128), "float16", "nhd", "token", 2, 1, False, marks=pytest.mark.L1, id="d192x128_multi_q_fp16"),
        pytest.param((192, 128), "bfloat16", "mixed", "token", 1, 1, False, marks=pytest.mark.L0, id="d192x128_multi_q_cga1"),
        pytest.param((512, 512), "bfloat16", "hnd", "head", 4, 1, False, marks=pytest.mark.L0, id="d512_role_split"),
        pytest.param((512, 512), "float16", "nhd", "token", 4, 1, False, marks=pytest.mark.L1, id="d512_role_split_fp16"),
    ],
)
def test_paged_thd_origins_rebind_and_capture(
    dim,
    dtype_name,
    pool_layout,
    stats_layout,
    cga,
    splits,
    pack_gqa,
    page_size=16,
    window_left=None,
    sink=None,
    kv_dtype_name=None,
    tile_n=None,
    sched_policy=None,
    cpu_reference=False,
    attention_scale=None,
    bottom_right=True,
    window_right=0,
    kv_bound=None,
    key_growth=1.0,
    independent_table_strides=False,
    single_q=False,
    heads_override=None,
    kv_heads_override=None,
    q_bound=None,
    batch_override=None,
    allow_sm90=False,
    overflow=None,
    stale_tail=False,
):
    import cudnn
    import torch
    from cudnn.engines.manifest import family_for
    from cudnn.frost.buffers import cutedsl_arch_requirement_error

    hopper = allow_sm90 and torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
    if not hopper and (not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))):
        pytest.skip("SM100/SM103/SM107 physical THD origin path")
    rubin = torch.cuda.get_device_capability() == (10, 7)
    if rubin and (reason := cutedsl_arch_requirement_error((10, 7))) is not None:
        pytest.skip(reason)
    native_rubin_shape = (dim in (64, 128) and cga in (1, 2)) or (dim == (192, 128) and cga == 2)
    native_rubin_split = dim == 64 and cga == 1 and splits > 1
    # Default plans over page pools: the Rubin D512 2x2 body, and the SM100 lookahead (shared on Rubin) at D256 and its envelopes.
    wide = dim in ((512, 512), (192, 192), 256) and cga is None
    if wide and not rubin and dim != (192, 192):
        pytest.skip("Rubin default-plan case")
    native_rubin_shape = native_rubin_shape or wide
    if rubin and not ((native_rubin_shape and splits == 1) or native_rubin_split):
        pytest.skip("native SM107 paged origins: D64/D128 CGA1/2 or D192/V128 CGA2 unsplit, or D64 CGA1 split")
    engine = "sdpa_fwd_sm107_d128_multi_q" if rubin else "sdpa_fwd_prefill_sm100"
    if wide:
        engine = "sdpa_fwd_sm107_d512_2x2" if dim == (512, 512) else "sdpa_fwd_sm107_shared_d256_lookahead" if rubin else "sdpa_fwd_sm100_d256_lookahead"
    if not hopper and dim != 64 and cga == 1 and splits == 1 and torch.cuda.get_device_capability() not in ((10, 0), (10, 7)):
        pytest.skip("CGA1 paged prefill is currently admitted on SM100/SM107")
    torch.manual_seed(261026737)
    d_qk, d_v = dim if isinstance(dim, tuple) else (dim, dim)
    if not rubin and (d_qk, d_v) == (256, 256):
        engine = "sdpa_fwd_sm100_d256_lookahead"
    elif not rubin and (d_qk, d_v) == (192, 128):
        engine = "sdpa_fwd_sm100_d192_multi_q"
    elif not rubin and (d_qk, d_v) == (576, 512):
        engine = "sdpa_fwd_sm100_d512_2x2"
    elif not rubin and (d_qk, d_v) == (512, 512):
        engine = "sdpa_fwd_sm100_d512_role_split"
    elif not rubin and d_qk == d_v and d_qk in (32, 64, 128):
        engine = (
            "sdpa_fwd_sm100_d128_single_q"
            if cga == 1 and (splits > 1 or single_q or (d_qk <= 64 and q_bound is not None and q_bound <= 128 and not pack_gqa))
            else "sdpa_fwd_sm100_d128_multi_q"
        )
    if hopper:
        engine = "sdpa_fwd_sm90_f16_three_wg"
    batch, heads, kv_heads, maximum, page, kv_max = (
        2,
        (24 if d_qk in (192, 576) else 16),
        (2 if d_qk in (192, 576) else 4),
        320,
        page_size,
        (1024 if d_qk == 576 else 8192),
    )
    if batch_override is not None:
        assert batch_override == 1
        batch = 1
    if q_bound is not None:
        maximum = q_bound
    if kv_bound is not None:
        kv_max = kv_bound
    if heads_override is not None:
        heads = heads_override
    if kv_heads_override is not None:
        kv_heads = kv_heads_override
    scale = d_qk**-0.5 if attention_scale is None else attention_scale
    pages_per_sequence, page_count = kv_max // page, batch * kv_max // page
    dtype = getattr(torch, dtype_name)
    kv_dtype = getattr(torch, kv_dtype_name) if kv_dtype_name is not None else dtype
    io_type = cudnn.data_type.HALF if dtype_name == "float16" else cudnn.data_type.BFLOAT16
    widths = {"q": torch.int64, "o": torch.int32, "stats": torch.int64}
    multipliers = {"q": heads * (16 if d_qk in (192, 512, 576) or tile_n == 64 else d_qk), "o": 16 if tile_n == 64 else d_v, "stats": 1}
    graph_ports = ("q", "k", "v", "o", "stats", "ql", "kl", "kt", "vt", "ro_q", "ro_o", "ro_stats")
    if sink is not None:
        graph_ports += ("sink",)

    def buffers(wide=False):
        q_capacity, o_capacity, stats_capacity = (640 if wide else 512), 640, 672
        pitch = d_qk + (16 if wide else 0)
        backing_stats = torch.empty((stats_capacity, heads) if stats_layout == "token" else (heads, stats_capacity), device="cuda", dtype=torch.float32)
        bound_stats = backing_stats
        if overflow == "stats":
            # ``overflow`` binds a 512-token view at the front of the allocation; the rest is a canary.
            bound_stats = backing_stats[:512] if stats_layout == "token" else backing_stats.view(-1)[: heads * 512].view(heads, 512)
        result = {
            "q": torch.empty(q_capacity, heads, pitch, device="cuda", dtype=dtype)[..., :d_qk],
            "backing_o": torch.empty(o_capacity, heads, pitch, device="cuda", dtype=dtype),
            "backing_stats": backing_stats,
            "stats": bound_stats,
            "ql": torch.empty(batch, 1, 1, 1, device="cuda", dtype=torch.int32),
            "kl": torch.empty(batch, 1, 1, 1, device="cuda", dtype=torch.int32),
        }
        result["o"] = result["backing_o"][: 512 if overflow == "o" else o_capacity, :, :d_v]
        if sink is not None:
            result["sink"] = torch.full((1, heads, 1, 1), sink, device="cuda", dtype=torch.float32)
        if pool_layout != "mixed":
            shape = (page_count + 1, kv_heads, page, 2 * d_qk) if pool_layout == "hnd" else (page_count + 1, page, kv_heads, 2 * d_qk)
            interleaved = torch.empty(shape, device="cuda", dtype=kv_dtype)
            if pool_layout == "nhd":
                interleaved = interleaved.transpose(1, 2)
            result["k"], value_record = interleaved.split(d_qk, dim=-1)
            result["v"] = value_record[..., :d_v]
        else:
            result["k"] = torch.empty(page_count + 1, kv_heads, page, d_qk, device="cuda", dtype=kv_dtype)
            result["v"] = torch.empty(page_count + 1, page, kv_heads, d_v, device="cuda", dtype=kv_dtype).transpose(1, 2)
        for name in ("kt", "vt"):
            result[name] = torch.empty(batch, 1, pages_per_sequence, 1, device="cuda", dtype=torch.int32)
        if d_qk == 576 or independent_table_strides:
            # Independent table pitches must survive both binding and replay.
            # A shared/contiguous stride reads the poisoned padding pages.
            step = 3 if wide else 2
            table_storage = torch.full((batch, 1, pages_per_sequence * step + 5, 1), page_count, device="cuda", dtype=torch.int32)
            result["vt"] = table_storage[:, :, 1 : 1 + pages_per_sequence * step : step, :]
        for name, width in widths.items():
            result["ro_" + name] = torch.empty(batch + 1, 1, 1, 1, device="cuda", dtype=width)
        return result

    def fill(values, shift, replay=False, keyless=False, empty=False):
        ql = ([257, 49] if replay else [300, 177]) if not empty else [0, 0]
        ql = [min(length, maximum) for length in ql[:batch]]
        kl = ([kv_max - 31, kv_max // 2 + 7] if replay else [kv_max, kv_max])[:batch]
        if keyless:
            kl[-1] = 0
        # shift=0 is the integration reproducer's shared [0,320,512] Q slots.
        # Subsequent bindings/replays also separate the three physical origins.
        starts = {
            "q": [shift, 320 + shift],
            "o": [shift + (16 if shift else 0), 320 + shift + (32 if shift else 0)],
            "stats": [shift + (32 if shift else 0), 320 + shift + (64 if shift else 0)],
        }
        starts = {name: rows[:batch] for name, rows in starts.items()}
        if overflow is not None and ql[-1]:
            # A stale origin: the last sequence starts inside the bound view and runs past its end.
            starts[overflow][-1] = 512 - ql[-1] // 2
        for name, lengths in (("ql", ql), ("kl", kl)):
            values[name].copy_(torch.tensor(lengths, device="cuda", dtype=torch.int32).view(batch, 1, 1, 1))
        for name in ("q", "o", "stats"):
            tensor = values[name]
            token_stride = tensor.stride(0) if name != "stats" or stats_layout == "token" else 1
            capacity = tensor.shape[0] if name != "stats" or stats_layout == "token" else tensor.shape[1]
            assert all(x * token_stride % multipliers[name] == 0 for x in starts[name] + [capacity])
            offsets = [(x * token_stride) // multipliers[name] for x in starts[name] + [capacity]]
            values["ro_" + name].copy_(torch.tensor(offsets, device="cuda", dtype=widths[name]).view(batch + 1, 1, 1, 1))
        values["q"].fill_(float("nan"))
        for start, length in zip(starts["q"], ql):
            values["q"][start : start + length].copy_(torch.randn(length, heads, d_qk, device="cuda", dtype=dtype))
        for name in ("k", "v"):
            if kv_dtype_name is None:
                values[name].normal_()
            else:
                values[name].copy_(torch.randn(values[name].shape, device="cuda", dtype=dtype))
            values[name][-1].fill_(float("nan"))
        for name in ("kt", "vt"):
            # Page order is host test data; avoid an unrelated GPU radix sort.
            values[name].copy_(torch.randperm(page_count, dtype=torch.int32).view(batch, 1, pages_per_sequence, 1))
        if key_growth != 1.0:
            # Positive scores with increasing logical-key magnitudes force online
            # max changes; physical page order remains independently randomized.
            values["q"].abs_()
            # Exactly representable, bounded V keeps this QK-rescale stress
            # focused on the pipeline; ordinary cases retain normal random V.
            # Leave the final poisoned page untouched.
            values["v"][:-1].sign_()
            for b in range(batch):
                pages = values["kt"][b].flatten().long()
                factors = key_growth ** (torch.arange(kv_max, device="cuda") // 64)
                keys = values["k"][pages].abs() * factors.view(pages_per_sequence, 1, page, 1)
                values["k"][pages] = keys.to(kv_dtype)
        if stale_tail:
            # Stale pool rows past kv_len in each sequence's last live page.
            for b, nk in enumerate(kl):
                if nk % page:
                    for name, table in (("k", "kt"), ("v", "vt")):
                        values[name][int(values[table][b].flatten()[nk // page]), :, nk % page :] = float("nan")
        return ql, kl, starts

    first = buffers()
    graph = cudnn.pygraph(
        io_data_type=io_type,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        is_override_shape_enabled=not hopper,
    )
    nodes = {name: graph.tensor_like(first[name]) for name in graph_ports if name not in ("q", "o", "stats")}
    nodes["q"] = graph.tensor(dim=(batch, heads, maximum, d_qk), stride=(maximum * heads * d_qk, d_qk, heads * d_qk, 1), data_type=io_type)
    nodes["q"].set_ragged_offset(nodes["ro_q"]).set_ragged_offset_multiplier(multipliers["q"])
    mask_options = (
        dict(use_causal_mask=not bottom_right, use_causal_mask_bottom_right=bottom_right)
        if window_right == 0
        else dict(
            diagonal_band_right_bound=window_right,
            diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT if bottom_right else cudnn.diagonal_alignment.TOP_LEFT,
        )
    )
    nodes["o"], nodes["stats"] = graph.sdpa(
        q=nodes["q"],
        k=nodes["k"],
        v=nodes["v"],
        generate_stats=True,
        attn_scale=scale,
        **mask_options,
        diagonal_band_left_bound=window_left,
        sink_token=nodes.get("sink"),
        use_padding_mask=True,
        seq_len_q=nodes["ql"],
        seq_len_kv=nodes["kl"],
        paged_attention_k_table=nodes["kt"],
        paged_attention_v_table=nodes["vt"],
        paged_attention_max_seq_len_kv=kv_max,
        max_total_seq_len_q=min(477, batch * maximum),
        stats_use_log2=stats_layout == "head",
    )
    nodes["o"].set_output(True).set_dim((batch, heads, maximum, d_v)).set_stride((maximum * heads * d_qk, d_qk, heads * d_qk, 1)).set_ragged_offset(
        nodes["ro_o"]
    ).set_ragged_offset_multiplier(multipliers["o"])
    stats_stride = (maximum * heads, 1, heads, 1) if stats_layout == "token" else (maximum, first["stats"].stride(0), 1, 1)
    nodes["stats"].set_output(True).set_dim((batch, heads, maximum, 1)).set_stride(stats_stride).set_data_type(cudnn.data_type.FLOAT).set_ragged_offset(
        nodes["ro_stats"]
    )
    graph.validate()
    graph.build_operation_graph()
    if cga is None:
        graph.create_execution_plans([cudnn.heur_mode.A])
        names = [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]
        graph.select_plan(next(i for i, n in enumerate(names) if n.startswith(engine) and (not (rubin and wide) or f"PACK_GQA={int(pack_gqa)}" in n)))
    else:
        knobs = {cudnn.knob_type.TILE_CGA_M: cga, cudnn.knob_type.SPLIT_KV: splits, cudnn.knob_type.PACK_GQA: int(pack_gqa)}
        if tile_n is not None:
            knobs[cudnn.knob_type.TILE_N] = tile_n
        if sched_policy is not None:
            knobs[cudnn.knob_type.SCHED_POLICY] = sched_policy
        if rubin and single_q:
            engine = "sdpa_fwd_sm107_d256_lookahead"
            knobs[cudnn.knob_type.WARP_SPEC_CFG] = 1
        elif rubin:
            from cudnn.sdpa.fwd.engines import SdpaFwdKnobs
            from cudnn.sdpa.fwd.heuristics import select_sm107_half_geometry
            from cudnn.sdpa.graph_analyzer import analyze

            requested = SdpaFwdKnobs.from_public(knobs)
            geometry = select_sm107_half_geometry(analyze(graph), requested)
            engine, knobs = geometry.implementation, geometry.canonical_knobs(requested).to_public()
        graph.create_execution_plan(family_for(graph).offered_ids()[engine], knobs)
        graph.select_plan(0)
    graph.check_support()
    graph.build_plans()
    assert graph.get_plan_name_at_index(graph._plan_index).startswith(engine)
    if not rubin and not hopper and (d_qk == 64 or (d_qk == 256 and splits > 1)):
        plan = graph._compiled_plans[graph._plan_index]
        decode_tile = splits > 1 or (cga != 2 and not pack_gqa and maximum <= 128)
        expected_template = ("decode_d128_f16" if decode_tile else "prefill_d128_f16") if d_qk == 64 else "prefill_d256_f16"
        assert plan._compiled.kernel_template == expected_template
        assert plan._prepared.spec.native is not None
        assert plan._prepared.spec.origin_specs is not None
    if wide:
        import inspect

        api = inspect.getclosurevars(graph._compiled_plans[graph._plan_index]._compiled.default_stream).nonlocals["api"]
        assert api._k_mod.__file__.endswith("sm107/d512_f16_2x2/kernel.py" if dim == (512, 512) else "sm100/d256_f16_lookahead/kernel.py")
        assert api._k_mod.CFG.PAGED_KV and api._k_mod.CFG.THD_VARLEN
        assert bool(api._k_mod.CFG.PACK_GQA) == pack_gqa
        assert getattr(api, "_thd_origin_specs", None) is not None, "physical THD origins are not wired"
    elif rubin:
        import inspect

        api = inspect.getclosurevars(graph._compiled_plans[graph._plan_index]._compiled.default_stream).nonlocals["api"]
        expected_template = (
            "sm100/d128_f16_single_q/kernel.py"
            if native_rubin_split
            else "sm107/d256_f16_lookahead/kernel.py" if single_q else "sm107/d192_f16_multi_q/kernel.py" if d_qk == 192 else "sm107/d128_f16_multi_q/kernel.py"
        )
        assert api._k_mod.__file__.endswith(expected_template)
        assert api._k_mod.CFG.STAGES_KV == (3 if native_rubin_split else 4 if d_qk == 64 else 2 if d_qk == 192 else 2 * cga)
        assert (api._k_mod.CFG.TILE_K, api._k_mod.CFG.TILE_O) == (d_qk, d_v)
        if tile_n is not None:
            assert api._k_mod.CFG.TILE_N == tile_n
            if native_rubin_split:
                assert api._k_mod.CFG.S_SLOTS == 1 and api._k_mod.CFG.TILES_Q == 1
                assert api._k_mod._FP32_PARTIALS and api._k_mod.SPLIT_KV == splits
            elif single_q:
                assert api._k_mod.PARAMS.s_slots == 2 and api._k_mod.CFG.TILES_Q == 1
            else:
                assert api._k_mod.CFG.S_SLOTS == (2 if tile_n == 64 else 1)
        assert api._thd_origin_specs is not None
    print("ORIGIN_PLAN", graph.get_plan_name_at_index(graph._plan_index), flush=True)
    workspace = torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8)

    def poison(values):
        values["backing_o"].fill_(-17)
        values["backing_stats"].fill_(-29)
        workspace.fill_(255)

    def check(values, state):
        # Keep sanitizer work focused on the attention execution, while still
        # checking every live row against the same FP64 reference and tolerances.
        if cpu_reference:
            values = {name: tensor.cpu() for name, tensor in values.items()}
        reference_device = values["q"].device
        ql, kl, starts = state
        rescale_seen = False
        stats = values["stats"] if stats_layout == "token" else values["stats"].T
        live_o = torch.zeros(values["o"].shape[0], device=reference_device, dtype=torch.bool)
        live_stats = torch.zeros(stats.shape[0], device=reference_device, dtype=torch.bool)
        for b, (nq, nk) in enumerate(zip(ql, kl)):
            if not nq:
                continue
            k = values["k"][values["kt"][b].flatten().long()].transpose(0, 1).reshape(kv_heads, kv_max, d_qk)[:, :nk].double()
            v = values["v"][values["vt"][b].flatten().long()].transpose(0, 1).reshape(kv_heads, kv_max, d_v)[:, :nk].double()
            k, v = k.repeat_interleave(heads // kv_heads, 0), v.repeat_interleave(heads // kv_heads, 0)
            for lo in range(0, nq, 32):
                hi = min(lo + 32, nq)
                q = values["q"][starts["q"][b] + lo : starts["q"][b] + hi].double().transpose(0, 1)
                scores = q @ k.transpose(-1, -2) * scale
                diagonal = nk - nq if bottom_right else 0
                query_positions = torch.arange(diagonal + lo, diagonal + hi, device=reference_device)
                scores.masked_fill_(torch.arange(nk, device=reference_device)[None, :] > query_positions[:, None] + window_right, -torch.inf)
                if window_left is not None:
                    scores.masked_fill_(
                        torch.arange(nk, device=reference_device)[None, :] <= query_positions[:, None] - window_left,
                        -torch.inf,
                    )
                if key_growth != 1.0 and nk:
                    maxima = torch.stack([scores[..., begin : begin + tile_n].amax(-1) for begin in range(0, nk, tile_n)], dim=-1)
                    previous = maxima.cummax(-1).values[..., :-1]
                    jumps_log2 = (maxima[..., 1:] - previous) * math.log2(math.e)
                    rescale_seen |= bool(torch.any(torch.isfinite(previous) & (jumps_log2 > 8.0)))
                if sink is not None:
                    scores = torch.cat((scores, values["sink"].reshape(heads, 1, 1).double().expand(heads, hi - lo, 1)), dim=-1)
                expected = (scores.softmax(-1)[..., :nk] @ v).transpose(0, 1)
                expected_stats = scores.logsumexp(-1).T * (math.log2(math.e) if stats_layout == "head" else 1)
                os, ss = starts["o"][b], starts["stats"][b]
                o_rows, stats_rows = values["o"][os + lo : os + hi], stats[ss + lo : ss + hi]
                torch.testing.assert_close(o_rows.double(), expected[: len(o_rows)], atol=0.004, rtol=0.004)
                torch.testing.assert_close(stats_rows.double(), expected_stats[: len(stats_rows)], atol=0.0006, rtol=0)
            live_o[starts["o"][b] : starts["o"][b] + nq] = True
            live_stats[starts["stats"][b] : starts["stats"][b] + nq] = True
        if key_growth != 1.0 and any(nq and nk for nq, nk in zip(ql, kl)):
            assert rescale_seen, "the stress data must cross the half-precision rescale threshold"
        assert torch.all(values["o"][~live_o] == -17)
        assert torch.all(stats[~live_stats] == -29)
        assert torch.all(values["backing_o"][..., d_v:] == -17)
        assert torch.all(values["backing_o"][len(values["o"]) :] == -17)
        assert torch.all(values["backing_stats"].view(-1)[values["stats"].numel() :] == -29)
        assert torch.isnan(values["k"][-1]).all() and torch.isnan(values["v"][-1]).all()

    captures = []
    try:
        # SM90 plans take no execute-time stride overrides, so they bind the declared buffers only.
        for values, shift in ((first, 0),) if hopper else ((first, 0), (buffers(wide=True), 32)):
            state = fill(values, shift)
            pack = {nodes[name]: values[name] for name in graph_ports}
            overrides = dict(
                override_uids=[nodes[name].get_uid() for name in ("q", "o")],
                override_shapes=[nodes[name].get_dim() for name in ("q", "o")],
                override_strides=[(maximum * values[name].stride(0), values[name].stride(1), values[name].stride(0), 1) for name in ("q", "o")],
            )
            if hopper:
                overrides = {}
            poison(values)
            torch.cuda.set_sync_debug_mode("error")
            try:
                graph.execute(pack, workspace, **overrides)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            torch.cuda.synchronize()
            check(values, state)
            captured = torch.cuda.CUDAGraph()
            captures.append((captured, values, shift))
            with torch.cuda.graph(captured):
                graph.execute(pack, workspace, **overrides)
        for captured, values, shift in reversed(captures):
            state = fill(values, shift + 16, replay=True, keyless=shift == 0)
            poison(values)
            captured.replay()
            torch.cuda.synchronize()
            check(values, state)
        for captured, values, shift in captures:
            state = fill(values, shift, empty=True)
            poison(values)
            captured.replay()
            torch.cuda.synchronize()
            check(values, state)
    finally:
        for captured, _, _ in captures:
            captured.reset()


@pytest.mark.L0
def test_rubin_d192x192_lookahead_packed_origins():
    """The shared lookahead packs a D192/V192 group that divides its 128-row tile: 48/6 (the parametrized 24/2 cannot pack;
    a head count that is a multiple of 3 keeps the wide rebinding's O offsets whole multiples of D_V)."""
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("Rubin packs THD over pages at D192/V192")
    test_paged_thd_origins_rebind_and_capture((192, 192), "bfloat16", "mixed", "head", None, 1, True, heads_override=48, kv_heads_override=6)


@pytest.mark.L1
@pytest.mark.parametrize("page_size", [8, 256])
def test_native_sm107_paged_origin_page_boundaries(page_size):
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("native SM107 paged D128")
    test_paged_thd_origins_rebind_and_capture(128, "bfloat16", "mixed", "head", 2, 1, True, page_size=page_size)


@pytest.mark.L1
@pytest.mark.parametrize("cga,sink", [(1, -120.0), (2, 3.0)])
def test_native_sm107_paged_origins_window_and_sink(cga, sink):
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("native SM107 paged D128")
    test_paged_thd_origins_rebind_and_capture(128, "bfloat16", "mixed", "head", cga, 1, True, window_left=32, sink=sink)


@pytest.mark.parametrize(
    "dim,cga,splits,heads,kv_heads,q_bound",
    [
        pytest.param(64, 1, 2, 20, 4, None, marks=pytest.mark.L0, id="d64_g5_split2"),
        pytest.param(64, 1, 5, 12, 4, 15, marks=pytest.mark.L1, id="d64_g3_split5_short"),
        pytest.param(128, 1, 2, 24, 4, None, marks=pytest.mark.L0, id="d128_g6_split2"),
        pytest.param(128, 1, 5, 28, 4, 15, marks=pytest.mark.L1, id="d128_g7_split5_short"),
        pytest.param(128, 2, 1, 20, 4, None, marks=pytest.mark.L0, id="d128_multi_q_g5"),
        pytest.param(128, 2, 1, 12, 4, 15, marks=pytest.mark.L1, id="d128_multi_q_g3_short"),
        pytest.param(128, 2, 1, 24, 4, None, marks=pytest.mark.L1, id="d128_multi_q_g6"),
        pytest.param(256, 2, 1, 12, 4, None, marks=pytest.mark.L0, id="d256_g3"),
        pytest.param(256, 2, 3, 20, 4, 15, marks=pytest.mark.L1, id="d256_g5_split3_short"),
    ],
)
def test_sm100_paged_whole_group_pack(monkeypatch, dim, cga, splits, heads, kv_heads, q_bound):
    """A GQA group the 128-row tile does not divide packs whole on the SM100 paged split, multi-Q and lookahead bodies:
    physical origins, rebinding, capture and a CPU reference over dead tail rows."""
    import torch
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("SM100/SM103 whole-group pack")
    compiled, original = [], SdpaFwdDslSm100.compile

    def compile_checked(api):
        original(api)
        compiled.append((api._k_mod.HEADS_PER_TILE, api._k_mod.LIVE_Q_ROWS))

    monkeypatch.setattr(SdpaFwdDslSm100, "compile", compile_checked)
    test_paged_thd_origins_rebind_and_capture(
        dim, "bfloat16", "hnd", "token", cga, splits, True, kv_bound=1024, cpu_reference=True, heads_override=heads, kv_heads_override=kv_heads, q_bound=q_bound
    )
    group = heads // kv_heads
    assert compiled and all(c == (group, 128 // group * group) for c in compiled), compiled
