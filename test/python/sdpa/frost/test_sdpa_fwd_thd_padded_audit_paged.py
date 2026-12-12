# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property: every forward plan offered for a padded THD graph over a paged K/V cache serves it or declines.

Q, O and Stats are THD with ragged offsets; K and V are page pools addressed through block tables. TE's
``cu_seqlens_padded`` puts gaps between sequences (NaN in Q, a sentinel in O/Stats), so offsets differ from
prefix(lengths), and pool pages no table references hold NaN. A plan passes if its live O/Stats rows match the
reference, it writes no gap row, and the same plan on the packed (no-gap) layout yields the same live O bytes; or if
building it raises a typed decline. Anything else (wrong rows, a gap write, an execute-time error) fails.
"""

import math
import os

import pytest
import torch

import cudnn
from frost_test_utils import requires_dsl
from test_sdpa_fwd_dsl_sm100 import _mask_graph_kwargs, _mask_ref_kwargs, _ref_sdpa_full

pytestmark = [pytest.mark.L1, requires_dsl]

_SENTINEL = 2048.0
_PADS = {"q": [5, 0, 9], "o": [5, 0, 9], "stats": [2, 7, 0]}
_LEAD = {"q": 3, "o": 0, "stats": 4}
_LENS = {
    "prefill": ([130, 64, 7], [130, 200, 7]),
    "decode": ([1, 1, 1], [130, 200, 7]),
    "short_q": ([3, 2, 1], [130, 200, 7]),
}
_KV_MAX = 256
_DECLINES = (NotImplementedError, cudnn.cudnnGraphNotSupportedError)

_KNOB_GRID = [
    {},
    *(
        {cudnn.knob_type.TILE_CGA_M: cga, cudnn.knob_type.SPLIT_KV: split, cudnn.knob_type.PACK_GQA: pack}
        for cga in (1, 2)
        for split in (1, 3)
        for pack in (0, 1)
    ),
]


class _Exhausted(Exception):
    """Raised only past the last plan."""


class _GraphLevel(Exception):
    """The graph failed before any plan was selected; every index would fail the same way."""


def _starts(lens, pads, lead):
    starts, t = [], lead
    for n, p in zip(lens, pads, strict=True):
        starts.append(t)
        t += n + p
    return starts, t


def _data(lens_q, lens_kv, d_qk, d_v, h, hkv, dtype, page, seed=0):
    """Packed Q and per-sequence logical K/V, scattered into NaN-initialised page pools through shuffled tables."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    b, pps = len(lens_q), _KV_MAX // page
    q = torch.randn(sum(lens_q), h, d_qk, generator=gen, device="cuda", dtype=dtype)
    k_log = torch.randn(b, hkv, _KV_MAX, d_qk, generator=gen, device="cuda", dtype=dtype)
    v_log = torch.randn(b, hkv, _KV_MAX, d_v, generator=gen, device="cuda", dtype=dtype)
    # Pages past a sequence's last live page keep finite data; pages referenced by no table entry stay NaN.
    n_pages = b * pps + 3
    perm = torch.randperm(n_pages, generator=torch.Generator().manual_seed(seed))
    table = perm[: b * pps].view(b, pps).to(torch.int32)
    k_pool = torch.full((n_pages, hkv, page, d_qk), float("nan"), device="cuda", dtype=dtype)
    v_pool = torch.full((n_pages, hkv, page, d_v), float("nan"), device="cuda", dtype=dtype)
    for i in range(b):
        for p in range(pps):
            k_pool[table[i, p]] = k_log[i, :, p * page : (p + 1) * page]
            v_pool[table[i, p]] = v_log[i, :, p * page : (p + 1) * page]
    return dict(q=q, k_log=k_log, v_log=v_log, k_pool=k_pool, v_pool=v_pool, table=table.view(b, 1, pps, 1).cuda())


def _storage(data, lens_q, pads, lead, h, d_qk, d_v, stats):
    geom = {port: _starts(lens_q, pads[port], lead[port]) for port in ("q", "o", "stats")}
    rows = max(geom[p][1] for p in geom) + max(lens_q)
    q = torch.full((rows, h, d_qk), float("nan"), device="cuda", dtype=data["q"].dtype)
    cu = 0
    for s, n in zip(geom["q"][0], lens_q):
        q[s : s + n] = data["q"][cu : cu + n]
        cu += n
    stor = {"q": q, "o": torch.full((rows, h, d_v), _SENTINEL, device="cuda", dtype=data["q"].dtype)}
    if stats:
        stor["stats"] = torch.full((rows, h), _SENTINEL, device="cuda", dtype=torch.float32)
    tstride = {"q": h * d_qk, "o": h * d_v, "stats": h}
    ro = {p: torch.tensor(geom[p][0] + [geom[p][1]], device="cuda", dtype=torch.int64).mul(tstride[p]).view(-1, 1, 1, 1) for p in geom}
    return stor, geom, ro


def _build(index, lens_q, data, d_qk, d_v, h, hkv, mask, stats, page):
    """A paged THD graph pinned to plan ``index`` (heuristic list, then offered engine x knob grid)."""
    b, s_q, pps = len(lens_q), max(lens_q), _KV_MAX // page
    io = cudnn.data_type.HALF if data["q"].dtype == torch.float16 else cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    n = {}
    ro_dt = cudnn.data_type.INT64
    for p in ("q", "o", "stats"):
        n["ro_" + p] = g.tensor(name=f"{p}_ro", dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=ro_dt)
    n["q"] = g.tensor(name="q", dim=[b, h, s_q, d_qk], stride=[s_q * h * d_qk, d_qk, h * d_qk, 1], data_type=io)
    n["q"].set_ragged_offset(n["ro_q"])
    n["k"] = g.tensor_like(data["k_pool"])
    n["v"] = g.tensor_like(data["v_pool"])
    n["kt"] = g.tensor(name="kt", dim=[b, 1, pps, 1], stride=[pps, pps, 1, 1], data_type=cudnn.data_type.INT32)
    n["vt"] = g.tensor(name="vt", dim=[b, 1, pps, 1], stride=[pps, pps, 1, 1], data_type=cudnn.data_type.INT32)
    n["ql"] = g.tensor(name="ql", dim=[b, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32)
    n["kl"] = g.tensor(name="kl", dim=[b, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32)
    o, st = g.sdpa(
        name="sdpa",
        q=n["q"],
        k=n["k"],
        v=n["v"],
        generate_stats=bool(stats),
        attn_scale=1.0 / math.sqrt(d_qk),
        use_padding_mask=True,
        seq_len_q=n["ql"],
        seq_len_kv=n["kl"],
        paged_attention_k_table=n["kt"],
        paged_attention_v_table=n["vt"],
        paged_attention_max_seq_len_kv=_KV_MAX,
        **_mask_graph_kwargs(mask),
    )
    o.set_output(True).set_dim([b, h, s_q, d_v]).set_stride([s_q * h * d_v, d_v, h * d_v, 1]).set_ragged_offset(n["ro_o"])
    n["o"] = o
    if stats:
        st.set_output(True).set_dim([b, h, s_q, 1]).set_stride([s_q * h, 1, h, 1]).set_data_type(cudnn.data_type.FLOAT).set_ragged_offset(n["ro_stats"])
        n["stats"] = st
    try:
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
    except Exception as e:  # noqa: BLE001
        raise _GraphLevel(e) from e
    count = g.get_execution_plan_count()
    if index < count:
        g.select_plan(index)
    else:
        from cudnn.engines.manifest import family_for

        family = family_for(g)
        offered = list(family.offered_ids(g).items()) if family is not None else []
        extra = index - count
        if extra >= len(offered) * len(_KNOB_GRID):
            raise _Exhausted
        g.create_execution_plan(offered[extra // len(_KNOB_GRID)][1], _KNOB_GRID[extra % len(_KNOB_GRID)])
        g.select_plan(g.get_execution_plan_count() - 1)
    g.check_support()
    g.build_plans()
    return g, n


def _execute(g, n, data, stor, ro, lens_q, lens_kv, stats):
    b = len(lens_q)
    vp = {
        n["q"]: stor["q"],
        n["o"]: stor["o"],
        n["k"]: data["k_pool"],
        n["v"]: data["v_pool"],
        n["kt"]: data["table"],
        n["vt"]: data["table"],
        n["ql"]: torch.tensor(lens_q, dtype=torch.int32, device="cuda").view(b, 1, 1, 1),
        n["kl"]: torch.tensor(lens_kv, dtype=torch.int32, device="cuda").view(b, 1, 1, 1),
        n["ro_q"]: ro["q"],
        n["ro_o"]: ro["o"],
    }
    if stats:
        vp[n["stats"]] = stor["stats"]
        vp[n["ro_stats"]] = ro["stats"]
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    g.execute(vp, ws)
    torch.cuda.synchronize()


def _check(data, stor, geom, lens_q, lens_kv, d_qk, mask, stats):
    """Live O/Stats rows against an fp32 reference over the logical K/V; gap and tail rows untouched."""
    live = torch.zeros(stor["o"].shape[0], dtype=torch.bool, device="cuda")
    st_live = torch.zeros_like(live)
    cu = 0
    for i, (nq, nkv) in enumerate(zip(lens_q, lens_kv)):
        o0, s0 = geom["o"][0][i], geom["stats"][0][i]
        live[o0 : o0 + nq] = True
        st_live[s0 : s0 + nq] = True
        if nq:
            qb = data["q"][cu : cu + nq].permute(1, 0, 2).unsqueeze(0)
            kb = data["k_log"][i : i + 1, :, :nkv]
            vb = data["v_log"][i : i + 1, :, :nkv]
            ref, lse = _ref_sdpa_full(qb, kb, vb, scale=1.0 / math.sqrt(d_qk), return_stats=True, **_mask_ref_kwargs(mask))
            got = stor["o"][o0 : o0 + nq].permute(1, 0, 2).unsqueeze(0)
            torch.testing.assert_close(got.float(), ref.float(), atol=5e-2, rtol=3e-2, msg=lambda m: f"O of sequence {i}: {m[:200]}")
            if stats:
                torch.testing.assert_close(
                    stor["stats"][s0 : s0 + nq].transpose(0, 1), lse[0].float(), atol=2e-2, rtol=2e-2, msg=lambda m: f"Stats of sequence {i}: {m[:200]}"
                )
        cu += nq
    assert (stor["o"][~live] == _SENTINEL).all(), "a gap or tail row of O was written"
    if stats:
        assert (stor["stats"][~st_live] == _SENTINEL).all(), "a gap or tail row of Stats was written"


def _live_bytes(stor, geom, lens_q):
    return torch.cat([stor["o"][s : s + n].reshape(-1).view(torch.int16) for s, n in zip(geom["o"][0], lens_q) if n])


def _plan_name(g):
    try:
        return g.get_plan_name_at_index(g._plan_index)
    except Exception:  # noqa: BLE001
        return "?"


def _audit(monkeypatch, lens_kind, mask, dims, h, hkv, dtype, stats, page):
    d_qk, d_v = dims
    lens_q, lens_kv = _LENS[lens_kind]
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    data = _data(lens_q, lens_kv, d_qk, d_v, h, hkv, dtype, page)
    zero = {p: [0] * len(lens_q) for p in _PADS}
    served, declined, wrong = {}, [], []
    index = 0
    while True:
        assert index < 4000, "plan enumeration did not terminate after 4000 plans"
        try:
            g, n = _build(index, lens_q, data, d_qk, d_v, h, hkv, mask, stats, page)
        except _Exhausted:
            break
        except _GraphLevel as e:
            cause = e.__cause__
            if isinstance(cause, _DECLINES):
                declined.append((index, f"graph {type(cause).__name__}: {str(cause)[:100]}"))
            else:
                wrong.append((index, "?", f"graph untyped {type(cause).__name__}: {str(cause)[:160]}"))
            break
        except _DECLINES as e:
            declined.append((index, f"{type(e).__name__}: {str(e)[:100]}"))
            index += 1
            continue
        except Exception as e:  # noqa: BLE001  an untyped build failure is reported, not skipped
            wrong.append((index, "?", f"untyped build {type(e).__name__}: {str(e)[:160]}"))
            index += 1
            continue
        name = _plan_name(g)
        short = name.split("[")[0]
        try:
            stor, geom, ro = _storage(data, lens_q, _PADS, _LEAD, h, d_qk, d_v, stats)
            stor0, geom0, ro0 = _storage(data, lens_q, zero, {p: 0 for p in _LEAD}, h, d_qk, d_v, stats)
            _execute(g, n, data, stor0, ro0, lens_q, lens_kv, stats)
            packed_err = None
            try:
                _check(data, stor0, geom0, lens_q, lens_kv, d_qk, mask, stats)
            except AssertionError as e:
                packed_err = str(e)[:160]
            _execute(g, n, data, stor, ro, lens_q, lens_kv, stats)
            padded_err = None
            try:
                _check(data, stor, geom, lens_q, lens_kv, d_qk, mask, stats)
            except AssertionError as e:
                padded_err = str(e)[:160]
            same = torch.equal(_live_bytes(stor, geom, lens_q), _live_bytes(stor0, geom0, lens_q))
        except Exception as e:  # noqa: BLE001
            wrong.append((index, name, f"execute {type(e).__name__}: {str(e)[:160]}"))
        else:
            if padded_err or packed_err or not same:
                why = []
                if padded_err:
                    why.append(f"padded: {padded_err}")
                if packed_err:
                    why.append(f"packed: {packed_err}")
                if not same:
                    why.append("padded live O bytes != packed")
                wrong.append((index, name, " | ".join(why)))
            else:
                served.setdefault(short, set()).add(name)
        finally:
            del g
        index += 1
    return served, declined, wrong


_DIMS = {
    "d64": (64, 64),
    "d128": (128, 128),
    "d192x128": (192, 128),
    "d192": (192, 192),
    "d256": (256, 256),
    "d512": (512, 512),
    "d576x512": (576, 512),
}


@pytest.mark.parametrize("page", [64, 128])
@pytest.mark.parametrize("lens_kind", list(_LENS))
@pytest.mark.parametrize("mask", ["none", "causal_br"])
@pytest.mark.parametrize("stats", [False, True], ids=["nostats", "stats"])
@pytest.mark.parametrize("h,hkv", [(8, 2), (4, 4)], ids=["gqa", "mha"])
@pytest.mark.parametrize("dims", list(_DIMS))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_every_offered_plan_serves_padded_paged_thd_or_declines(monkeypatch, dtype, dims, h, hkv, stats, mask, lens_kind, page):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    served, declined, wrong = _audit(monkeypatch, lens_kind, mask, _DIMS[dims], h, hkv, dtype, stats, page)
    if os.environ.get("PADDED_AUDIT_PRINT"):
        sv = {k: sorted(v) for k, v in sorted(served.items())}
        print(
            f"\nAUDIT {dims} {str(dtype)[6:]} h{h}/{hkv} stats={stats} {mask} {lens_kind} page{page}: served={sorted(served)} "
            f"served_plans={sv} declined={len(declined)} wrong={wrong}",
            flush=True,
        )
    assert not wrong, f"plans that mis-serve a padded paged THD layout: {wrong}"
