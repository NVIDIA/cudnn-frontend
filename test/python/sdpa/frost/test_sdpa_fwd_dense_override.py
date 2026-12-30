# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense graphs with execute-time shape overrides, live extents below the declaration, on each arch's bounded owners: the
Hopper multi-Q owner (D128, D192, D256) and three-warpgroup owner (D128, D256, D512; PackGQA on and off; split-KV), and the
Ampere / Ada K-prefetch body (D64, D128)."""

import itertools

import pytest
import torch

from frost_test_utils import _SM, requires_dsl
from test_sdpa_fwd_d128_sm90_lengths import _reference
from test_utils import torch_fork_set_rng

_ARCH = 80 if _SM in (80, 86, 87, 89) else _SM
_MULTI_Q, _THREE_WG, _K_PREFETCH = "sdpa_fwd_sm90_d128_multi_q", "sdpa_fwd_sm90_f16_three_wg", "sdpa_fwd_sm80_f16_k_prefetch"
# Per arch: each bounded owner pinned as (engine name, (PackGQA, split-KV) knobs or None for its defaults, head dims); the
# storages and length modes; one L0 case per dtype x (engine, flavor, mask, storage, lengths) path. The full product is L1.
_OWNERS = {
    90: (
        {
            "multi_q": (_MULTI_Q, None, (128, 192, 256)),
            "three_wg": (_THREE_WG, (0, 1), (128, 256, 512)),
            "three_wg_pack": (_THREE_WG, (1, 1), (128, 256, 512)),
            "three_wg_split": (_THREE_WG, (1, 4), (128, 256, 512)),
        },
        ("declared", "run_sized"),
        (False, True),
        {
            ("multi_q", 128, "tl", "run_sized", False),
            ("multi_q", 128, "br", "declared", False),
            ("multi_q", 192, "none", "declared", False),
            ("multi_q", 256, "tl", "run_sized", True),
            ("three_wg_pack", 128, "br", "run_sized", False),
            ("three_wg", 256, "tl", "declared", True),
            ("three_wg_split", 128, "br", "run_sized", True),
        },
    ),
    80: (
        {"k_prefetch": (_K_PREFETCH, None, (64, 128))},
        ("declared", "run_sized", "head_major"),
        (False,),
        {("k_prefetch", 64, "tl", "run_sized", False), ("k_prefetch", 128, "br", "declared", False), ("k_prefetch", 128, "none", "head_major", False)},
    ),
}
pytestmark = [requires_dsl, pytest.mark.skipif(_ARCH not in _OWNERS, reason="requires Hopper, Ampere or Ada")]
_ENGINES, _STORAGES, _LENGTHS, _L0 = _OWNERS.get(_ARCH, _OWNERS[90])
_ENGINE = next(iter(_ENGINES))
_OWNER = _ENGINES[_ENGINE][0]

_SENTINEL = -7.0
_GUARD = 1 << 16
_CASES = [
    pytest.param(
        engine,
        d,
        mask,
        storage,
        padded,
        id=f"{engine}-d{d}-{mask}-{storage}-{'lengths' if padded else 'dense'}",
        marks=pytest.mark.L0 if (engine, d, mask, storage, padded) in _L0 else pytest.mark.L1,
    )
    for engine, (_, _, dims) in _ENGINES.items()
    for d, mask, storage, padded in itertools.product(dims, ("none", "tl", "br"), _STORAGES, _LENGTHS)
]


def _bshd(b, h, s, d):
    return [s * h * d, d, h * d, 1]


def _declare(B, hq, hk, S, d, io, mask, padded):
    import cudnn

    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT, is_override_shape_enabled=True)
    q = g.tensor(dim=(B, hq, S, d), stride=_bshd(B, hq, S, d), data_type=io).set_uid(1)
    k = g.tensor(dim=(B, hk, S, d), stride=_bshd(B, hk, S, d), data_type=io).set_uid(2)
    v = g.tensor(dim=(B, hk, S, d), stride=_bshd(B, hk, S, d), data_type=io).set_uid(3)
    lengths = {}
    if padded:
        lengths = dict(
            use_padding_mask=True,
            seq_len_q=g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32).set_uid(6),
            seq_len_kv=g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32).set_uid(7),
        )
    masks = dict(none={}, tl=dict(use_causal_mask=True), br=dict(use_causal_mask_bottom_right=True))
    o, stats = g.sdpa(name="sdpa", q=q, k=k, v=v, generate_stats=True, attn_scale=d**-0.5, **masks[mask], **lengths)
    o.set_uid(4).set_output(True).set_dim([B, hq, S, d]).set_stride(_bshd(B, hq, S, d)).set_data_type(io)
    stats.set_uid(5).set_output(True).set_dim([B, hq, S, 1]).set_stride([hq * S, S, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    return g


def _graph(B, hq, hk, S, d, io, mask, padded, engine=_ENGINE):
    import cudnn
    from cudnn.engines.manifest import family_for

    g = _declare(B, hq, hk, S, d, io, mask, padded)
    name, knobs, _ = _ENGINES[engine]
    owner = family_for(g).offered_ids()[name]
    g.create_execution_plan(owner, {} if knobs is None else {cudnn.knob_type.PACK_GQA: knobs[0], cudnn.knob_type.SPLIT_KV: knobs[1]})
    g.check_support()
    assert name in g.get_plan_name_at_index(0), g.get_plan_name_at_index(0)
    g.build_plan_at_index(0)
    if knobs is not None and knobs[1] > 1:
        from cudnn.sdpa.fwd.engines import LIVE_S_Q_SPLIT_OWNERS

        # The proposal keeps a split under overrides exactly when the built plan binds it at the live S_q.
        assert g._compiled_plans[0]._prepared.spec.split_live_s_q == (_THREE_WG in LIVE_S_Q_SPLIT_OWNERS)
    return g


def _storage(storage, B, b, S, s_live, h, w, fill, dtype):
    """(whole allocation, live (b, s, h, w) view, override stride, untouched region past the live extent)."""
    if storage == "declared":
        full = torch.full((B, S, h, w), fill, device="cuda", dtype=dtype)
        return full, full[:b, :s_live], _bshd(B, h, S, w), lambda: torch.cat([full[:b, s_live:].flatten(), full[b:].flatten()])
    n = b * s_live * h * w
    full = torch.full((n + _GUARD,), fill, device="cuda", dtype=dtype)
    if storage == "head_major":
        return full, full[:n].view(b, h, s_live, w).transpose(1, 2), [h * s_live * w, s_live * w, w, 1], lambda: full[n:]
    return full, full[:n].view(b, s_live, h, w), _bshd(b, h, s_live, w), lambda: full[n:]


def _stats_storage(storage, B, b, S, s_live, h):
    """Head-major Stats, as declared: (whole allocation, live (b, h, s, 1) view, override stride, region past the live extent)."""
    if storage == "declared":
        full = torch.full((B, h, S, 1), _SENTINEL, device="cuda", dtype=torch.float32)
        return full, full[:b, :, :s_live], [h * S, S, 1, 1], lambda: torch.cat([full[:b, :, s_live:].flatten(), full[b:].flatten()])
    n = b * h * s_live
    full = torch.full((n + _GUARD,), _SENTINEL, device="cuda", dtype=torch.float32)
    return full, full[:n].view(b, h, s_live, 1), [h * s_live, s_live, 1, 1], lambda: full[n:]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("engine, d, mask, storage, padded", _CASES)
@torch_fork_set_rng(seed=2309)
def test_dense_override_stays_inside_the_live_extent(dtype, engine, d, mask, storage, padded):
    """A dense graph with shape overrides runs a bounded owner on the live (b, s_q, s_kv). Every live O and Stats row
    matches an FP32 reference under the declared mask taken at the live lengths (a square declaration does not make
    top-left and bottom-right the same mask once s_q != s_kv; under bottom-right a live s_q > s_kv leaves the first rows
    keyless), and nothing past the live O or Stats extent is written.
    Unused input rows, and padding inside the live extent with per-batch lengths, hold NaN and must not be read."""
    import cudnn

    B, hq, hk, S = 4, 8, 2, 512
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    g = _graph(B, hq, hk, S, d, io, mask, padded, engine)
    ws = torch.empty(max(g.get_workspace_size_plan_at_index(0), 1), device="cuda", dtype=torch.uint8)

    for b, sq, skv in ((B, S, S), (2, 300, 300), (3, 200, 457), (1, 1, 257), (2, 129, 300), (2, 300, 129)):
        live = {n: torch.randn(b, s, h, d, device="cuda", dtype=dtype) * 0.5 for n, s, h in (("q", sq, hq), ("k", skv, hk), ("v", skv, hk))}
        q_lengths = [max(sq - 37 * i, 0) if padded else sq for i in range(b)]
        kv_lengths = [max(skv - 53 * i, 1) if padded else skv for i in range(b)]
        for i, (ql, kl) in enumerate(zip(q_lengths, kv_lengths)):
            live["q"][i, ql:] = float("nan")
            live["k"][i, kl:] = float("nan")
            live["v"][i, kl:] = float("nan")
        bufs = {}
        for name, s_live, h, fill in (("q", sq, hq, float("nan")), ("k", skv, hk, float("nan")), ("v", skv, hk, float("nan")), ("o", sq, hq, _SENTINEL)):
            bufs[name] = _storage(storage, B, b, S, s_live, h, d, fill, dtype)
            if name in live:
                bufs[name][1].copy_(live[name])
        st, st_view, st_stride, st_past = _stats_storage(storage, B, b, S, sq, hq)
        pack = {i + 1: bufs[n][1].permute(0, 2, 1, 3) for i, n in enumerate(("q", "k", "v", "o"))}
        pack[5] = st_view
        shapes = [[b, hq, sq, d], [b, hk, skv, d], [b, hk, skv, d], [b, hq, sq, d], [b, hq, sq, 1]]
        overrides = dict(override_uids=[1, 2, 3, 4, 5], override_shapes=shapes, override_strides=[bufs[n][2] for n in ("q", "k", "v", "o")] + [st_stride])
        if padded:
            for uid, values in ((6, q_lengths), (7, kv_lengths)):
                pack[uid] = torch.tensor(values, dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
                overrides["override_uids"].append(uid)
                overrides["override_shapes"].append([b, 1, 1, 1])
                overrides["override_strides"].append([1, 1, 1, 1])
        g.execute_plan_at_index(pack, ws, 0, **overrides)
        torch.cuda.synchronize()

        ref, ref_stats = _reference(*(live[n].transpose(1, 2) for n in ("q", "k", "v")), q_lengths, kv_lengths, mask)
        where = f"b={b} s_q={sq} s_kv={skv}"
        torch.testing.assert_close(bufs["o"][1].transpose(1, 2).float(), ref.float(), atol=2e-2, rtol=2e-2, msg=lambda m: f"{where}: {m}")
        torch.testing.assert_close(st_view[..., 0], ref_stats, atol=1e-3, rtol=1e-3, msg=lambda m: f"{where}: {m}")
        assert (bufs["o"][3]() == _SENTINEL).all(), f"{where}: O written past the live extent"
        assert (st_past() == _SENTINEL).all(), f"{where}: Stats written past the live extent"


@pytest.mark.L0
@pytest.mark.parametrize("B", [65535, 65536])
def test_dense_override_declared_batch_fits_the_grid_with_default_knobs(B):
    """The bounded plan launches the live batch on gridDim.z in NATURAL order, so a declaration past 65535 is refused, empty
    knob record included, and a pinned LPT policy is outside the domain."""
    import cudnn
    from cudnn.engines.manifest import family_for

    g = _declare(B, 1, 1, 2, 128, cudnn.data_type.BFLOAT16, "none", False)
    owner = family_for(g).offered_ids()[_OWNER]
    if B > 65535:
        with pytest.raises(Exception, match="65535"):
            g.create_execution_plan(owner, {})
            g.check_support()
        return
    g.create_execution_plan(owner, {})
    g.check_support()
    lpt = _declare(B, 1, 1, 2, 128, cudnn.data_type.BFLOAT16, "none", False)
    with pytest.raises(Exception, match="sched_policy=1"):
        lpt.create_execution_plan(owner, {cudnn.knob_type.SCHED_POLICY: 1})
        lpt.check_support()
        lpt.build_plan_at_index(0)


@pytest.mark.L0
@pytest.mark.parametrize("B", [65535, 65536])
def test_bounded_adapter_declared_batch_fits_the_grid(B):
    """The adapter's bounded option applies the same grid limit when constructed directly."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm80, SdpaFwdDslSm90

    q, k, v, o = (torch.empty(B, 1, 2, 128, device="cuda", dtype=torch.bfloat16) for _ in range(4))
    tiles = dict(tile_m=128, tile_n=128) if _ARCH == 90 else {}
    api = (SdpaFwdDslSm90 if _ARCH == 90 else SdpaFwdDslSm80)(q, k, v, o, scale_softmax=128**-0.5, pack_gqa=False, dense_bounded=True, **tiles)
    if B <= 65535:
        api.check_support()
    else:
        with pytest.raises(NotImplementedError, match="65535"):
            api.check_support()


@pytest.mark.L0
@pytest.mark.skipif(_ARCH != 90, reason="the Hopper owner's compile key leaves out the declared extents")
@pytest.mark.parametrize("engine", ["multi_q", "three_wg_pack", "three_wg_split"])
@pytest.mark.parametrize("padded", [False, True], ids=["dense", "lengths"])
@torch_fork_set_rng(seed=2311)
def test_dense_override_declarations_share_one_compile(monkeypatch, tmp_path, padded, engine):
    """Two bounded declarations with different B, S and strides: the second plan builds with compiles refused, from the
    device-keyed cache that records the entry it serializes, and both run a live problem inside either declaration (its
    batch is neither declaration's nor the key's). On the multi-Q owner both record one serialized entry, and a one-sequence
    declaration orders its TMA modes differently and builds its own kernel."""
    import contextlib

    import cudnn
    from cudnn.frost import compiled_cache

    # The memo hit and the recorded entry are the properties under test: a private persistent cache with the memo on.
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "1")
    monkeypatch.delenv("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", raising=False)
    monkeypatch.setattr(compiled_cache, "_dir_override", tmp_path)
    compiled_cache.clear_memo()
    hq, hk, d, io, dtype = 8, 2, 128, cudnn.data_type.BFLOAT16, torch.bfloat16
    b, sq, skv = 3, 200, 300
    q_lengths, kv_lengths = ([sq - 37 * i for i in range(b)], [skv - 53 * i for i in range(b)]) if padded else ([sq] * b, [skv] * b)
    entries = []
    for i, (B, S) in enumerate([(4, 512), (6, 320)]):
        hits = compiled_cache.stats()["memo_hits"]
        with compiled_cache.refuse_compiles() if i else contextlib.nullcontext():
            g = _graph(B, hq, hk, S, d, io, "br", padded, engine)
        if i and engine == "multi_q":
            # The three-warpgroup compile is memoised per argument set in-process, ahead of the cache: its counters and recorded
            # entries are those of whichever build compiled first.
            assert compiled_cache.stats()["memo_hits"] > hits
        entries.append(g._plan_kernel_entries[0])
        live = {n: torch.randn(b, s, h, d, device="cuda", dtype=dtype) * 0.5 for n, s, h in (("q", sq, hq), ("k", skv, hk), ("v", skv, hk))}
        for j, (ql, kl) in enumerate(zip(q_lengths, kv_lengths)):
            live["q"][j, ql:] = float("nan")
            live["k"][j, kl:] = float("nan")
            live["v"][j, kl:] = float("nan")
        o = torch.full((b, sq, hq, d), _SENTINEL, device="cuda", dtype=dtype)
        stats = torch.full((b, hq, sq, 1), _SENTINEL, device="cuda", dtype=torch.float32)
        pack = {1: live["q"].permute(0, 2, 1, 3), 2: live["k"].permute(0, 2, 1, 3), 3: live["v"].permute(0, 2, 1, 3), 4: o.permute(0, 2, 1, 3), 5: stats}
        shapes = [[b, hq, sq, d], [b, hk, skv, d], [b, hk, skv, d], [b, hq, sq, d], [b, hq, sq, 1]]
        strides = [_bshd(b, hq, sq, d), _bshd(b, hk, skv, d), _bshd(b, hk, skv, d), _bshd(b, hq, sq, d), [hq * sq, sq, 1, 1]]
        uids = [1, 2, 3, 4, 5]
        if padded:
            for uid, values in ((6, q_lengths), (7, kv_lengths)):
                pack[uid] = torch.tensor(values, dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
                uids.append(uid)
                shapes.append([b, 1, 1, 1])
                strides.append([1, 1, 1, 1])
        ws = torch.empty(max(g.get_workspace_size_plan_at_index(0), 1), device="cuda", dtype=torch.uint8)
        g.execute_plan_at_index(pack, ws, 0, override_uids=uids, override_shapes=shapes, override_strides=strides)
        torch.cuda.synchronize()
        ref, ref_stats = _reference(*(live[n].transpose(1, 2) for n in ("q", "k", "v")), q_lengths, kv_lengths, "br")
        torch.testing.assert_close(o.transpose(1, 2).float(), ref.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(stats[..., 0], ref_stats, atol=1e-3, rtol=1e-3)
    if engine != "multi_q":
        return
    assert entries[0] and entries[1] == entries[0]
    one = _graph(1, hq, hk, 320, d, io, "br", padded)
    assert one._plan_kernel_entries[0] and one._plan_kernel_entries[0] != entries[0]


@pytest.mark.L0
@pytest.mark.skipif(_ARCH != 80, reason="the K-prefetch body's bounded binder")
def test_dense_override_binder_refuses_operands_outside_the_contract():
    """The bounded binder reads every operand's live extent and strides; it refuses a live batch past the declaration, a
    row stride the 16-byte loads cannot step, and an O whose live length differs from Q's, before any launch."""
    import cudnn

    B, hq, hk, S, d = 2, 4, 2, 256, 64
    g = _graph(B, hq, hk, S, d, cudnn.data_type.BFLOAT16, "tl", False)
    ws = torch.empty(max(g.get_workspace_size_plan_at_index(0), 1), device="cuda", dtype=torch.uint8)

    def run(b, sq, skv, o_sq=None, pad=0):
        o_sq = sq if o_sq is None else o_sq
        q = torch.zeros(b, sq, hq * d + pad, device="cuda", dtype=torch.bfloat16)[..., : hq * d].view(b, sq, hq, d)
        k, v = (torch.zeros(b, skv, hk, d, device="cuda", dtype=torch.bfloat16) for _ in range(2))
        o = torch.zeros(b, o_sq, hq, d, device="cuda", dtype=torch.bfloat16)
        stats = torch.zeros(b, hq, sq, 1, device="cuda", dtype=torch.float32)
        pack = {1: q.permute(0, 2, 1, 3), 2: k.permute(0, 2, 1, 3), 3: v.permute(0, 2, 1, 3), 4: o.permute(0, 2, 1, 3), 5: stats}
        shapes = [[b, hq, sq, d], [b, hk, skv, d], [b, hk, skv, d], [b, hq, o_sq, d], [b, hq, sq, 1]]
        strides = [[sq * (hq * d + pad), d, hq * d + pad, 1], _bshd(b, hk, skv, d), _bshd(b, hk, skv, d), _bshd(b, hq, o_sq, d), [hq * sq, sq, 1, 1]]
        g.execute_plan_at_index(pack, ws, 0, override_uids=[1, 2, 3, 4, 5], override_shapes=shapes, override_strides=strides)

    run(2, 100, 120)
    torch.cuda.synchronize()
    with pytest.raises(Exception, match="declaration"):
        run(3, 100, 120)
    with pytest.raises(Exception, match="multiples"):
        run(2, 100, 120, pad=4)
    with pytest.raises(Exception, match="live query length"):
        run(2, 100, 120, o_sq=99)
