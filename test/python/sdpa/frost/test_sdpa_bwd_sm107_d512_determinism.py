# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded repeatability and batch isolation for the fixed D512 backward body: dense BSHD and THD at independent origins."""

from types import SimpleNamespace

import pytest

from frost_test_utils import requires_dsl, requires_rubin

pytestmark = [pytest.mark.L0, requires_dsl, requires_rubin]


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"], ids=["fp16", "bf16"])
@pytest.mark.parametrize("d,hkv", [(384, 2), (512, 4)], ids=["envelope-gqa", "native-mha"])
def test_fixed_record_replay_batch_and_golden(dtype_name, d, hkv):
    import torch

    import test_sdpa_bwd_dsl_sm100 as helper
    from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot

    dtype = getattr(torch, dtype_name)
    h, sq, skv = 4, 257, 257
    generator = torch.Generator(device="cpu").manual_seed(34608)
    inputs = {}
    for name, length, heads in (("q", sq, h), ("k", skv, hkv), ("v", skv, hkv), ("do", sq, h)):
        inputs[name] = (torch.randn(3, length, heads, d, generator=generator) * 0.5).to(device="cuda", dtype=dtype).permute(0, 2, 1, 3)
    keep = helper._causal_keep(sq, skv)
    o, stats, _, *expected = helper._reference(*(inputs[name] for name in ("q", "k", "v", "do")), keep, h // hkv)
    inputs["o"] = helper._bshd(3, sq, h, d, dt=dtype, fill=False)
    inputs["o"].copy_(o)
    inputs["stats"] = stats.unsqueeze(-1).contiguous()
    compiled = {}

    def run(indices, *, change_neighbors=False):
        b = len(indices)
        selected = {}
        for name, value in inputs.items():
            shape = (b, *value.shape[1:])
            dest = (
                torch.empty(shape, device="cuda", dtype=value.dtype)
                if name == "stats"
                else helper._bshd(b, value.shape[2], value.shape[1], d, dt=value.dtype, fill=False)
            )
            dest.copy_(value[list(indices)])
            selected[name] = dest
        if change_neighbors:
            # The target sequence is the first one; modify only its neighbor's upstream gradient.
            selected["do"][1:].mul_(1.5)
        before = snapshot(selected)
        for dst, src in (("dq", "q"), ("dk", "k"), ("dv", "v")):
            selected[dst] = torch.empty_like(selected[src]).fill_(float("nan"))
        if b not in compiled:
            graph, refs, outputs = helper._build_graph(b, h, hkv, sq, skv, d, d**-0.5, dt=dtype, record=(20608, {}), use_causal_mask=True)
            graph.select_plan(0)
            graph.check_support()
            graph.build_plans()
            refs.update(zip(("dq", "dk", "dv"), outputs))
            compiled[b] = graph, refs
        graph, refs = compiled[b]
        workspace = torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8).fill_(0xBD)
        graph.execute({refs[name]: value for name, value in selected.items()}, workspace)
        assert_bitwise({name: selected[name] for name in inputs}, before, "input mutation")
        actual = snapshot({name: selected[name] for name in ("dq", "dk", "dv")})
        reference = tuple(value[list(indices)].clone() for value in expected)
        if change_neighbors:
            for value in reference:
                value[1:].mul_(1.5)
        helper._check_prepared(SimpleNamespace(tensors=selected, expected=reference))
        return actual

    alone = assert_replays(lambda: run([0]))
    for indices in ([0, 1, 2], [2, 0, 1], [0, 0, 2]):
        actual = run(indices)
        for position, source in enumerate(indices):
            if source == 0:
                assert_bitwise({name: value[position : position + 1] for name, value in actual.items()}, alone, f"batch {indices} position {position}")
    changed = run([0, 1, 2], change_neighbors=True)
    assert_bitwise({name: value[:1] for name, value in changed.items()}, alone, "neighbor isolation")
    assert_golden(f"sdpa_bwd_sm107_d512_d{d}_{dtype_name}_hkv{hkv}", {name: value[:1] for name, value in inputs.items()}, alone)


_THD_LQ, _THD_LK = (257, 93, 128), (383, 129, 267)  # the pool's three sequences; the graph envelope is 3 x (257, 383)
_THD_GAP = 17  # rows of poison between consecutive physical origins
_THD_CAP = {"q": 1000, "kv": 1500}


_THD_CASES = pytest.mark.parametrize("dtype_name,token_major", [("bfloat16", True), ("float16", False)], ids=["bf16-token-stats", "fp16-head-stats"])


def _thd_origins(dtype_name, token_major, batches):
    """Sequence 0's dQ / dK / dV bytes alone (two empty slots), replayed; with ``batches``, also packed with its
    neighbours, reordered, duplicated, and beside changed neighbours, where they must not move.  Every slot sits at its
    own physical origin with poisoned gaps, every launch gets fresh poisoned outputs and workspace, and each run is held
    to the per-sequence fp64 reference and to untouched gaps.  Returns (sequence 0's inputs, its gradients alone)."""
    from types import SimpleNamespace as NS

    import torch

    import test_sdpa_bwd_thd_d256_sm100 as thd
    import test_sdpa_bwd_thd_sm107 as checks
    from cudnn.sdpa.bwd.prepared_sm107 import THD_ORIGIN_PORTS
    from determinism_utils import assert_bitwise, assert_replays

    dtype = getattr(torch, dtype_name)
    h, hkv, d = 4, 2, 512
    pool = checks._thd_case(_THD_LQ, _THD_LK, h, d, dtype, seed=34608, causal=True, bottom_right=True, hkv=hkv)
    seqs = []
    for i, (nq, nk) in enumerate(zip(_THD_LQ, _THD_LK)):
        sq, sk = slice(pool.cu_q[i], pool.cu_q[i] + nq), slice(pool.cu_k[i], pool.cu_k[i] + nk)
        seqs.append(dict(q=pool.q[0, sq], k=pool.k[0, sk], v=pool.v[0, sk], do=pool.do[0, sq], o=pool.o[0, sq], lse=pool.lse[0, :, sq]))

    def payload(slots, scale_neighbors=1.0):
        """THD payload for ``slots`` (a pool index or None per batch slot) at gapped origins, plus its compact reference case."""
        lq = [0 if i is None else _THD_LQ[i] for i in slots]
        lk = [0 if i is None else _THD_LK[i] for i in slots]
        pick = [dict(seqs[i]) if i is not None else None for i in slots]
        for position, seq in enumerate(pick):
            if seq is not None and position and scale_neighbors != 1.0:
                seq["do"] = seq["do"] * scale_neighbors
        compact = {}
        for port, lens in (("q", lq), ("k", lk), ("v", lk), ("do", lq), ("o", lq)):
            parts = [seq[port] for seq in pick if seq is not None]
            compact[port] = torch.cat(parts, dim=0).unsqueeze(0)
        cu_q, cu_k = [0], [0]
        for a, b in zip(lq, lk):
            cu_q.append(cu_q[-1] + a)
            cu_k.append(cu_k[-1] + b)
        case = NS(**{**vars(pool), "b": 3, "lens_q": lq, "lens_kv": lk, "cu_q": cu_q, "cu_k": cu_k, "t_q": cu_q[-1], "t_kv": cu_k[-1], **compact})
        data, starts, offsets, spec, live = {}, {}, {}, {}, {}
        for row, port in enumerate(THD_ORIGIN_PORTS):
            kv = port in ("k", "v", "dk", "dv")
            lens, cap, heads = (lk, _THD_CAP["kv"], hkv) if kv else (lq, _THD_CAP["q"], h)
            org, at = [], 11 + 3 * row
            for n in lens:
                org.append(at)
                at += n + _THD_GAP
            starts[port], mask = org, torch.zeros(cap, dtype=torch.bool, device="cuda")
            for start, n in zip(org, lens):
                mask[start : start + n] = True
            live[port] = mask
            if port == "stats":
                t = torch.full((cap, h) if token_major else (1, h, cap), float("nan"), device="cuda", dtype=torch.float32)
                for start, seq in zip(org, pick):
                    if seq is not None:
                        n = seq["lse"].shape[1]
                        if token_major:
                            t[start : start + n] = seq["lse"].T
                        else:
                            t[0, :, start : start + n] = seq["lse"]
                stride = h if token_major else 1
            else:
                t = torch.full((1, cap, heads, d), -31 if port in ("dq", "dk", "dv") else float("nan"), device="cuda", dtype=dtype)
                if port in ("dq", "dk", "dv"):
                    t[0, mask] = float("nan")
                else:
                    for start, seq in zip(org, pick):
                        if seq is not None:
                            t[0, start : start + seq[port].shape[0]] = seq[port]
                stride = heads * d
            data[port] = t
            mult = 2 if stride % 2 == 0 else 1
            ro_dtype = torch.int32 if row % 2 == 0 else torch.int64
            offsets[port] = torch.tensor([x * stride // mult for x in org] + [(org[-1] + lens[-1]) * stride // mult], dtype=ro_dtype, device="cuda")
            spec[port] = (ro_dtype, mult)
        ql, kl = (torch.tensor(x, dtype=torch.int32, device="cuda") for x in (lq, lk))
        return dict(c=case, data=data, starts=starts, offsets=offsets, spec=spec, live=live, ql=ql, kl=kl, prefix=False)

    graph, execute = thd.make_graph(payload([0, 1, 2]), token_major, engine="sdpa_bwd_sm107_d512")

    def run(slots, scale_neighbors=1.0):
        p = payload(slots, scale_neighbors)
        p["ws"] = torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device="cuda")
        p["snapshots"] = thd.snapshots(p)
        thd.poison(p)
        execute(p)
        torch.cuda.synchronize()
        thd.check(p)  # fp64 reference per sequence, gaps untouched, inputs unmutated
        out = {}
        for position, source in enumerate(slots):
            if source == 0:
                for port in ("dq", "dk", "dv"):
                    n = (_THD_LK if port != "dq" else _THD_LQ)[0]
                    start = p["starts"][port][position]
                    out[f"{port}@{position}"] = p["data"][port][0, start : start + n].clone()
        return out

    def target(actual):
        return {name.split("@")[0]: value for name, value in actual.items()}

    alone = target(assert_replays(lambda: run([0, None, None])))
    if batches:
        for slots in ([0, 1, 2], [2, 0, 1], [0, 0, 2]):
            actual = run(slots)
            for position in (i for i, s in enumerate(slots) if s == 0):
                assert_bitwise({k.split("@")[0]: v for k, v in actual.items() if k.endswith(f"@{position}")}, alone, f"slots {slots} position {position}")
        assert_bitwise(target(run([0, 1, 2], scale_neighbors=1.5)), alone, "neighbor isolation")
    return dict(seqs[0]), alone


@_THD_CASES
def test_thd_origins_replay_and_batch_invariance(dtype_name, token_major):
    _thd_origins(dtype_name, token_major, batches=True)


@_THD_CASES
def test_thd_origins_golden(dtype_name, token_major):
    """Separate from the invariance case: a runtime with no committed record skips only this comparison."""
    from determinism_utils import assert_golden

    inputs, alone = _thd_origins(dtype_name, token_major, batches=False)
    assert_golden(f"sdpa_bwd_sm107_d512_thd_origins_{dtype_name}_{'token' if token_major else 'head'}_stats", inputs, alone)
