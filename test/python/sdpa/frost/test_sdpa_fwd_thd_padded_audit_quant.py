# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property: every FP8 / MXFP8 forward plan offered for a padded THD graph serves it or declines.

The quantized sibling of ``test_sdpa_fwd_thd_padded_audit.py``. A THD graph binds ragged offsets, and whether they equal
prefix(lengths) is runtime data: TE's ``cu_seqlens_padded`` leaves gaps between sequences, here filled with NaN in Q/K/V
(the MXFP8 scale-factor tensors stay valid; their tiles follow the logical sequence order). The plans enumerated are the
heuristic list plus every engine the family offers (opt-in FROST engines included) under a knob grid. A served plan must
match a dequantized fp64 reference on its live O/Stats rows, leave the O/Stats gaps unwritten, and produce the same live
bytes as the same plan on the packed layout (no gaps, same data). A typed decline at build time also passes; anything
else (wrong rows, an untyped error) fails.
"""

import json
import os
import re

import pytest
import torch

import cudnn
from frost_test_utils import _SM, requires_dsl

pytestmark = [pytest.mark.L1, requires_dsl]

_PADS = {"q": [5, 0, 9], "o": [5, 0, 9], "stats": [4, 0, 6], "k": [3, 11, 0], "v": [3, 11, 0]}
_PACKED = {port: [0, 0, 0] for port in _PADS}
_LENS = {
    "prefill": ([130, 64, 7], [130, 200, 7]),
    "decode": ([1, 1, 1], [130, 200, 7]),
    "short_q": ([3, 2, 1], [130, 200, 7]),
}
_DIMS = {"d64": (64, 64), "d128": (128, 128), "d192": (192, 128), "d256": (256, 256), "d512": (512, 512), "d576": (576, 512)}
_QUANT = {
    "fp8_e4m3": (False, torch.float8_e4m3fn, cudnn.data_type.FP8_E4M3),
    "fp8_e5m2": (False, torch.float8_e5m2, cudnn.data_type.FP8_E5M2),
    "mxfp8_e4m3": (True, torch.float8_e4m3fn, cudnn.data_type.FP8_E4M3),
    "mxfp8_e5m2": (True, torch.float8_e5m2, cudnn.data_type.FP8_E5M2),
}
_FP8_SCALES = dict(descale_q=0.8, descale_k=0.9, descale_v=0.7, scale_s=1.0, descale_s=1.0, scale_o=1.3)
_MASKS = {
    "none": {},
    "causal": dict(use_causal_mask=True),
    "causal_br": dict(use_causal_mask_bottom_right=True),
    # Top-left causal SWA with left bound 128: the D512 MXFP8 retained-P domain.
    "swa128": dict(use_causal_mask=True, diagonal_band_left_bound=128),
}
_DECLINES = (NotImplementedError, cudnn.cudnnGraphNotSupportedError)
_SENT_O, _SENT_ST = -17.0, -29.0
_LAST = {}  # the plan the latest _run selected, to name an untyped failure

_KNOB_GRID = [
    {},
    *(
        {cudnn.knob_type.TILE_CGA_M: cga, cudnn.knob_type.SPLIT_KV: split, cudnn.knob_type.PACK_GQA: pack}
        for cga in (1, 2)
        for split in (1, 3)
        for pack in (0, 1)
    ),
]


def _has_quant_engines(mx):
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    if _SM is None:
        return False
    return any(
        (s.capabilities.is_mxfp8 if mx else s.capabilities.is_fp8) and s.capabilities.thd and s.capabilities.sm_lo <= _SM <= s.capabilities.sm_hi
        for s in ENGINE_SPECS
    )


def _starts(lens, pads):
    starts, t = [], 0
    for n, p in zip(lens, pads, strict=True):
        starts.append(t)
        t += n + p
    return starts, t


def _make_data(mx, qdt, d_qk, d_v, h, hkv, lens_q, lens_kv, seed=0):
    """Per-sequence quantized payloads: (fp8 [n, H, D], per-element dequant [n, H, D] or None, SF tiles or None)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    data = {}
    for port, heads, width, lens in (("q", h, d_qk, lens_q), ("k", hkv, d_qk, lens_kv), ("v", hkv, d_v, lens_kv)):
        seqs = []
        for n in lens:
            x = torch.randn(n, heads, width, generator=gen, device="cuda", dtype=torch.float32) * 0.4
            if mx:
                from mxfp8_test_reference import _quantize_seq

                raw, descale, sf = _quantize_seq(x.permute(1, 0, 2).unsqueeze(0), heads, n, width, qdt, columnwise=port == "v")
                seqs.append((raw.squeeze(0).permute(1, 0, 2).contiguous(), descale.reshape(heads, n, width).permute(1, 0, 2).contiguous(), sf))
            else:
                seqs.append((x.to(qdt), None, None))
        data[port] = seqs
    return data


def _plan(graph, index):
    """Plan ``index``: the heuristic list first, then every offered engine under each knob combination."""
    try:
        graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        count = graph.get_execution_plan_count()
    except Exception:  # noqa: BLE001  no heuristic list: the offered engines are still enumerated
        count = 0
    if index < count:
        graph.select_plan(index)
        return None
    from cudnn.engines.manifest import family_for

    offered = list(family_for(graph).offered_ids(graph).items())
    extra = index - count
    if extra >= len(offered) * len(_KNOB_GRID):
        raise _Exhausted
    name, engine_id = offered[extra // len(_KNOB_GRID)]
    knobs = _KNOB_GRID[extra % len(_KNOB_GRID)]
    graph.create_execution_plan(engine_id, knobs)
    graph.select_plan(graph.get_execution_plan_count() - 1)
    return {str(k).split(".")[-1]: v for k, v in knobs.items()}


class _Exhausted(Exception):
    """Raised only past the last plan: every other exception is a result of the plan under test."""


class _ExecuteFailed(RuntimeError):
    """The plan built, then executing it raised: a failure, never a decline."""


class _Skipped(Exception):
    """The plan matched PADDED_AUDIT_SKIP and was not executed."""


class _GraphLevel(Exception):
    """The graph itself failed before any plan was selected; every index would fail the same way."""


def _build(case, data, pads):
    mx, qdt, io, d_qk, d_v, h, hkv, lens_q, lens_kv, mask, stats = case
    b = len(lens_q)
    smax_q, smax_kv = max(lens_q), max(lens_kv)
    heads = {"q": h, "k": hkv, "v": hkv, "o": h}
    width = {"q": d_qk, "k": d_qk, "v": d_v, "o": d_v}
    geom = {port: _starts(lens_q if port in ("q", "o", "stats") else lens_kv, pads[port]) for port in ("q", "k", "v", "o", "stats")}
    stor = {}
    for port in ("q", "k", "v"):
        rows = geom[port][1] + max(smax_q, smax_kv)
        buf = torch.full((rows, heads[port], width[port]), float("nan"), device="cuda", dtype=torch.float32).to(qdt)
        for start, (raw, _, _) in zip(geom[port][0], data[port]):
            buf[start : start + raw.shape[0]] = raw
        stor[port] = buf
    stor["o"] = torch.full((geom["o"][1] + smax_q, h, d_v), _SENT_O, device="cuda", dtype=torch.bfloat16)
    if stats:
        stor["stats"] = torch.full((geom["stats"][1] + smax_q, h), _SENT_ST, device="cuda", dtype=torch.float32)

    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    vp = {}

    def ragged(port, node, token_stride):
        vals = torch.tensor([x * token_stride for x in geom[port][0] + [geom[port][1]]], dtype=torch.int32, device="cuda").view(b + 1, 1, 1, 1)
        ro = g.tensor(name=f"{port}_ro", dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32)
        node.set_ragged_offset(ro)
        vp[ro] = vals

    nodes = {}
    for port, s_max in (("q", smax_q), ("k", smax_kv), ("v", smax_kv)):
        ts = heads[port] * width[port]
        nodes[port] = g.tensor(name=port, dim=[b, heads[port], s_max, width[port]], stride=[s_max * ts, width[port], ts, 1], data_type=io)
        ragged(port, nodes[port], ts)
        vp[nodes[port]] = stor[port]
    slq = torch.tensor(lens_q, dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    slk = torch.tensor(lens_kv, dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    sq, skv = g.tensor_like(slq), g.tensor_like(slk)
    vp[sq], vp[skv] = slq, slk
    common = dict(
        q=nodes["q"],
        k=nodes["k"],
        v=nodes["v"],
        attn_scale=d_qk**-0.5,
        use_padding_mask=True,
        seq_len_q=sq,
        seq_len_kv=skv,
        generate_stats=stats is not None,
        **_MASKS[mask],
    )
    if mx:
        sf_nodes = {}
        for port, s_max in (("q", smax_q), ("k", smax_kv), ("v", smax_kv)):
            tiles, w = (s_max + 127) // 128, width[port]
            sf = torch.zeros(heads[port], b * tiles, ((w + 127) // 128) * 512, device="cuda", dtype=torch.uint8)
            at = 0
            for _, _, tile in data[port]:
                sf[:, at : at + tile.shape[1]].copy_(tile)
                at += tile.shape[1]
            rows, cols = (tiles * 4, ((w + 127) // 128) * 128) if port == "v" else (tiles * 128, ((w + 127) // 128) * 4)
            sf_nodes[port] = g.tensor(
                dim=(b, heads[port], rows, cols),
                stride=(heads[port] * rows * cols, rows * cols, cols, 1),
                data_type=cudnn.data_type.FP8_E8M0,
                reordering_type=cudnn.tensor_reordering.F8_128x4,
            )
            vp[sf_nodes[port]] = sf
        outs = g.sdpa_mxfp8(descale_q=sf_nodes["q"], descale_k=sf_nodes["k"], descale_v=sf_nodes["v"], **common)
    else:
        scale_nodes = {}
        for name, value in _FP8_SCALES.items():
            t = torch.full((1, 1, 1, 1), value, device="cuda", dtype=torch.float32)
            scale_nodes[name] = g.tensor_like(t)
            vp[scale_nodes[name]] = t
        outs = g.sdpa_fp8(**scale_nodes, **common)
    o, st = outs[0], outs[1]
    ts_o = h * d_v
    o.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_dim([b, h, smax_q, d_v]).set_stride([smax_q * ts_o, d_v, ts_o, 1])
    ragged("o", o, ts_o)
    vp[o] = stor["o"]
    if stats:
        st.set_output(True).set_dim([b, h, smax_q, 1]).set_stride([smax_q * h, 1, h, 1]).set_data_type(cudnn.data_type.FLOAT)
        ragged("stats", st, h)
        vp[st] = stor["stats"]

    g.validate()
    g.build_operation_graph()
    return g, vp, stor, geom


def _run(case, data, pads, index):
    try:
        g, vp, stor, geom = _build(case, data, pads)
    except Exception as e:  # noqa: BLE001
        raise _GraphLevel(e) from e
    _LAST.clear()
    knobs = _plan(g, index)
    try:
        _LAST.update(plan=g.get_plan_name_at_index(g._plan_index), knobs=knobs)
    except Exception:  # noqa: BLE001
        _LAST.update(knobs=knobs)
    if os.environ.get("PADDED_AUDIT_TRACE"):
        print(f"TRACE build index={index} {_LAST} padded={pads is _PADS}", flush=True)
    mx, _, _, d_qk, d_v = case[:5]
    skip = os.environ.get("PADDED_AUDIT_SKIP")

    def skipped(plan):
        # A plan that hangs the GPU or crashes the process cannot be audited in-process: it is reported as not
        # executed, never as served. The matched text: "<plan> d<qk>x<v> <fp8|mxfp8> sq<max q len> <padded|packed>".
        text = f"{plan} d{d_qk}x{d_v} {'mxfp8' if mx else 'fp8'} sq{max(case[7])} {'padded' if pads is _PADS else 'packed'}"
        return bool(skip) and re.search(skip, text) is not None

    if skipped(_LAST.get("plan", "")):
        raise _Skipped(_LAST.get("plan", ""))
    g.check_support()
    g.build_plans()
    name = g.get_plan_name_at_index(g._plan_index)
    workspace = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    if skipped(name):
        raise _Skipped(name)
    if os.environ.get("PADDED_AUDIT_TRACE"):
        print(f"TRACE execute {name} knobs={knobs} padded={pads is _PADS}", flush=True)
    try:
        g.execute(vp, workspace)
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        raise _ExecuteFailed(f"{type(e).__name__}: {e}") from e
    return stor, geom, name, knobs


def _reference(case, data, i):
    mx, qdt, io, d_qk, d_v, h, hkv, lens_q, lens_kv, mask, stats = case
    nq, nk = lens_q[i], lens_kv[i]

    def deq(port, scalar):
        raw, descale, _ = data[port][i]
        x = raw.double() * (descale.double() if mx else scalar)
        x = x.cpu().transpose(0, 1)  # [H, n, D]
        return x if port == "q" else x.repeat_interleave(h // hkv, dim=0)

    q, k, v = deq("q", _FP8_SCALES["descale_q"]), deq("k", _FP8_SCALES["descale_k"]), deq("v", _FP8_SCALES["descale_v"])
    scores = (q @ k.transpose(-1, -2)) * d_qk**-0.5
    shift = {"none": None, "causal": 0, "causal_br": nk - nq, "swa128": 0}[mask]
    j, r = torch.arange(nk)[None, :], torch.arange(nq)[:, None]
    if shift is not None:
        scores.masked_fill_(j > r + shift, float("-inf"))
    if mask == "swa128":
        scores.masked_fill_(j <= r - 128, float("-inf"))
    out = (scores.softmax(-1) @ v).transpose(0, 1)  # [n, H, Dv]
    if not mx:
        out = out * _FP8_SCALES["scale_o"]
    return out, scores.logsumexp(-1).T  # [n, H]


def _check(case, data, stor, geom):
    """Live rows against the reference and unwritten gaps; returns a failure string or None."""
    mx, qdt, *_rest = case
    lens_q, stats = case[7], case[10]
    e5m2 = qdt == torch.float8_e5m2
    atol, rtol = (0.1, 0.0) if e5m2 else (0.03, 0.03)
    o = stor["o"].float().cpu()
    st = stor["stats"].cpu() if stats else None
    live_o = torch.zeros(o.shape[0], dtype=torch.bool)
    live_st = torch.zeros(st.shape[0] if stats else 0, dtype=torch.bool)
    problems = []
    for i, nq in enumerate(lens_q):
        if not nq:
            continue
        ref_o, ref_st = _reference(case, data, i)
        s0 = geom["o"][0][i]
        got = o[s0 : s0 + nq].double()
        live_o[s0 : s0 + nq] = True
        bad = ~torch.isclose(got, ref_o, atol=atol, rtol=rtol) | torch.isnan(got)
        if bad.any():
            rows = sorted(set(torch.nonzero(bad)[:, 0].tolist()))
            err = (got - ref_o).abs().nan_to_num(float("inf")).max().item()
            problems.append(f"O seq{i} rows={rows[:6]}{'...' if len(rows) > 6 else ''}({len(rows)}/{nq}) max_err={err:.3g} nan={int(torch.isnan(got).sum())}")
        if stats:
            t0 = geom["stats"][0][i]
            gs = st[t0 : t0 + nq].double()
            live_st[t0 : t0 + nq] = True
            bad = ~torch.isclose(gs, ref_st, atol=0.01, rtol=0.01) | torch.isnan(gs)
            if bad.any():
                rows = sorted(set(torch.nonzero(bad)[:, 0].tolist()))
                err = (gs - ref_st).abs().nan_to_num(float("inf")).max().item()
                problems.append(f"Stats seq{i} rows={rows[:6]}({len(rows)}/{nq}) max_err={err:.3g}")
    if not (o[~live_o] == _SENT_O).all():
        problems.append(f"O gap/tail written ({int((o[~live_o] != _SENT_O).any(-1).any(-1).sum())} rows)")
    if stats and not (st[~live_st] == _SENT_ST).all():
        problems.append(f"Stats gap/tail written ({int((st[~live_st] != _SENT_ST).any(-1).sum())} rows)")
    return "; ".join(problems) or None


def _live(stor, geom, lens_q, port):
    starts = geom[port][0]
    t = stor[port]
    return torch.cat([t[s : s + n].reshape(-1).view(torch.int16 if port == "o" else torch.int32) for s, n in zip(starts, lens_q) if n])


def _enumerate(case, data):
    lens_q, stats = case[7], case[10]
    served, declined, wrong = [], [], []
    index = 0
    while True:
        assert index < 4000, "plan enumeration did not terminate after 4000 plans"
        try:
            stor, geom, name, knobs = _run(case, data, _PADS, index)
        except _Exhausted:
            break
        except _GraphLevel as e:
            cause = e.__cause__
            if isinstance(cause, _DECLINES):
                declined.append((index, f"graph {type(cause).__name__}: {str(cause)[:90]}"))
            else:
                wrong.append({"index": index, "plan": None, "knobs": None, "why": f"graph untyped {type(cause).__name__}: {str(cause)[:160]}"})
            break
        except _DECLINES as e:
            declined.append((index, f"{type(e).__name__}: {str(e)[:90]}"))
            index += 1
            continue
        except _Skipped as e:
            wrong.append({"index": index, "plan": str(e), "knobs": _LAST.get("knobs"), "why": "not executed: matches PADDED_AUDIT_SKIP (hangs or crashes)"})
            index += 1
            continue
        except Exception as e:  # noqa: BLE001  an untyped failure is reported, not silently skipped
            wrong.append({"index": index, "plan": _LAST.get("plan"), "knobs": _LAST.get("knobs"), "why": f"untyped {type(e).__name__}: {str(e)[:160]}"})
            index += 1
            continue
        label = {"index": index, "plan": name, "knobs": knobs}
        why = _check(case, data, stor, geom)
        if why is None:
            try:
                stor0, geom0, name0, _ = _run(case, data, _PACKED, index)
            except Exception as e:  # noqa: BLE001
                why = f"packed run of the same plan failed: {type(e).__name__}: {str(e)[:120]}"
            else:
                if name0 != name:
                    why = f"packed run selected {name0}"
                elif not torch.equal(_live(stor, geom, lens_q, "o"), _live(stor0, geom0, lens_q, "o")):
                    why = "padded live O bytes differ from the packed run (both within reference tolerance)"
                elif stats and not torch.equal(_live(stor, geom, lens_q, "stats"), _live(stor0, geom0, lens_q, "stats")):
                    why = "padded live Stats bytes differ from the packed run"
        elif not why.startswith("packed"):
            # Diagnosis only: a plan that also fails on the packed layout has a contract or numerics problem, not a
            # padded-offset one.
            try:
                stor0, geom0, _, _ = _run(case, data, _PACKED, index)
                why += f" || packed run: {_check(case, data, stor0, geom0) or 'matches reference'}"
            except Exception as e:  # noqa: BLE001
                why += f" || packed run raised {type(e).__name__}"
        if why is None:
            served.append(label)
        else:
            wrong.append({**label, "why": why})
        index += 1
    return served, declined, wrong


@pytest.mark.parametrize("lens_kind", list(_LENS))
@pytest.mark.parametrize("mask", list(_MASKS))
@pytest.mark.parametrize("stats", [None, "token_major"])
@pytest.mark.parametrize("h,hkv", [(8, 4), (4, 4)], ids=["gqa", "mha"])
@pytest.mark.parametrize("dims", list(_DIMS))
@pytest.mark.parametrize("quant", list(_QUANT))
def test_every_offered_quantized_plan_serves_padded_thd_or_declines(monkeypatch, quant, dims, h, hkv, stats, mask, lens_kind):
    mx, qdt, io = _QUANT[quant]
    if mx and dims == "d576":
        pytest.skip("no MXFP8 engine declares d576")
    if not _has_quant_engines(mx):
        pytest.skip(f"no {'MXFP8' if mx else 'FP8'} THD forward engine on sm_{_SM}")
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    d_qk, d_v = _DIMS[dims]
    lens_q, lens_kv = _LENS[lens_kind]
    case = (mx, qdt, io, d_qk, d_v, h, hkv, lens_q, lens_kv, mask, stats)
    data = _make_data(mx, qdt, d_qk, d_v, h, hkv, lens_q, lens_kv)
    served, declined, wrong = _enumerate(case, data)
    tag = f"{quant} {dims} h{h}/{hkv} {stats} {mask} {lens_kind}"
    if os.environ.get("PADDED_AUDIT_PRINT"):
        names = sorted({s["plan"].split("[")[0] for s in served})
        print(f"AUDIT {tag}: served={names} n_served={len(served)} declined={len(declined)} wrong={[(w['plan'], w['knobs'], w['why']) for w in wrong]}")
    path = os.environ.get("PADDED_AUDIT_JSON")
    if path:
        with open(path, "a") as f:
            f.write(
                json.dumps({"case": tag, "served": served, "declined": len(declined), "decline_reasons": sorted({r for _, r in declined})[:40], "wrong": wrong})
                + "\n"
            )
    assert not wrong, f"plans that mis-serve a padded THD layout: {wrong}"
