# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's tests/gdn/test_batch_invariant_gdn.py, test_batch_invariant_gdn_stateless.py,
# and test_batch_invariant_gdn_step_module.py (2cc98cb7b792).

"""Contract, validation, edge-case, pool-lifetime, cross-stream init_order, cross-process compiled_cache,
and PTX rendering tests for batch-invariant GDN (``gdn.bf16.c64``)."""

from __future__ import annotations

import functools
import gc
import glob
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import warnings

import pytest
import torch

import cudnn
from cudnn._tupledict import TupleDict
from cudnn.linear_attention.batch_invariant.gdn import (
    pool as gdn_pool,
    spec,
)
from cudnn.linear_attention.batch_invariant.gdn.pool import BatchInvariantUnsupportedError, get_pool

from .conftest import make_gdn_inputs

D = spec.HEAD_DIM
CHUNK = spec.CHUNK


def _cut(x, a: int, b: int):
    return tuple(t[a:b].contiguous() for t in x)


def _i32(values, device):
    return torch.tensor(values, dtype=torch.int32, device=device)


def _strided(t):
    wide = torch.zeros((2 * t.shape[0], *t.shape[1:]), dtype=t.dtype, device=t.device)
    return wide[::2]


def _inside(t):
    n = t.shape[0]
    wide = torch.zeros((3 * n, *t.shape[1:]), dtype=t.dtype, device=t.device)
    wide[n : 2 * n] = t
    return wide, wide[n : 2 * n]


def _misaligned(t):
    flat = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
    flat[1:] = t.flatten()
    return flat[1:].view(t.shape)


@pytest.mark.L0
def test_tupledict_contract_and_plain_grad_free_outputs(gdn_device):
    (q, k, v, g, beta), s0 = make_gdn_inputs(65, 4, 8, 10, gdn_device)
    pool = s0[None].clone()

    r_no_state = cudnn.ops.gated_delta_net_forward(q, k, v, g, beta, batch_invariant=True, initial_state=pool)
    assert isinstance(r_no_state, TupleDict)
    assert tuple(r_no_state.keys()) == ("output",)
    (u_out,) = r_no_state
    assert u_out is r_no_state["output"]

    pool2 = s0[None].clone()
    r_with_state = cudnn.ops.gated_delta_net_forward(q, k, v, g, beta, batch_invariant=True, initial_state=pool2, output_final_state=True)
    assert isinstance(r_with_state, TupleDict)
    assert tuple(r_with_state.keys()) == ("output", "final_state")
    u_out2, u_state2 = r_with_state
    assert u_out2 is r_with_state["output"] and u_state2 is pool2

    # Inputs requiring grad return plain detached rows (forward-only operator).
    xg = [t.clone().requires_grad_(True) for t in (q, k, v, g, beta)]
    st_res = cudnn.ops.gated_delta_net_forward(*xg, batch_invariant=True, cu_seqlens=_i32([0, 65], gdn_device))
    assert st_res["output"].grad_fn is None and not st_res["output"].requires_grad
    assert torch.equal(st_res["output"], cudnn.ops.gated_delta_net_forward(q, k, v, g, beta, batch_invariant=True)["output"])


@pytest.mark.L0
def test_warm_calls_skip_dsl_arguments_and_respect_memo_controls(gdn_device, monkeypatch):
    from cudnn.frost import compiled_cache
    from cudnn.linear_attention.batch_invariant.gdn import prefill_bt64, qk_l2norm, step_kernel

    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "1")
    rows, s0 = make_gdn_inputs(65, 4, 8, 10, gdn_device)
    step = _cut(rows, 0, 1)

    def run():
        pool = s0[None].clone()
        with compiled_cache.record_entries() as entries:
            out = cudnn.ops.gated_delta_net_forward(*rows, batch_invariant=True, initial_state=pool)["output"]
            nxt = cudnn.ops.gated_delta_net_forward(*step, batch_invariant=True, initial_state=pool)["output"]
        return out, nxt, pool, entries

    reference = run()

    class UnexpectedArgumentConstruction(Exception):
        pass

    def unexpected(*args, **kwargs):
        raise UnexpectedArgumentConstruction

    monkeypatch.setattr(step_kernel, "_fake", unexpected)
    monkeypatch.setattr(qk_l2norm.cute.runtime, "make_fake_compact_tensor", unexpected)
    monkeypatch.setattr(prefill_bt64, "make_fake_compact_tensor", unexpected)
    warm = run()
    for actual, expected in zip(warm[:3], reference[:3], strict=True):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert warm[3] == reference[3]

    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "0")
    with pytest.raises(UnexpectedArgumentConstruction):
        run()
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "1")
    compiled_cache.clear_memo()
    with pytest.raises(UnexpectedArgumentConstruction):
        run()


@pytest.mark.L0
def test_dsl_and_arch_gates_decline_before_compilation(gdn_device):
    """Rule 7 detector: fresh subprocesses decline unsupported DSL, unknown/old SM107 compiler, missing DSL target,
    and unsupported GPU architecture before importing any GDN kernel module."""
    pkg_root = str(Path(cudnn.__file__).resolve().parents[1])
    src_cudnn = str(Path(__file__).resolve().parents[5] / "python" / "cudnn")
    probe = """
import importlib, os, pkgutil, sys
pkg_root, src_cudnn, case = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, pkg_root)
for m in pkgutil.iter_modules():
    if m.name.startswith("__editable___nvidia_cudnn_frontend_"):
        importlib.import_module(m.name).MAPPING["cudnn"] = os.path.join(pkg_root, "cudnn")

import pytest, torch, cudnn
if os.path.isdir(src_cudnn) and src_cudnn not in cudnn.__path__:
    cudnn.__path__.insert(0, src_cudnn)
import cudnn.frost.buffers as buffers
from cudnn.quantize.batch_invariant import api as quant_api

KERNEL_MODULES = (
    "cudnn.linear_attention.batch_invariant.gdn.prefill_bt64",
    "cudnn.linear_attention.batch_invariant.gdn.step_kernel",
    "cudnn.linear_attention.batch_invariant.gdn.qk_l2norm",
)
assert not any(m in sys.modules for m in KERNEL_MODULES)

q = torch.zeros(4, 4, 128, device="cuda", dtype=torch.bfloat16)
v = torch.zeros(4, 8, 128, device="cuda", dtype=torch.bfloat16)
g = torch.zeros(4, 8, device="cuda", dtype=torch.float32)

if case == "old_dsl":
    buffers.cutedsl_state = lambda: (True, ("nvidia-cutlass-dsl", "4.7.0"))
    quant_api.cutedsl_requirement_error = lambda what, floor=None: buffers.cutedsl_requirement_error(what, floor=floor)
    with pytest.raises(ImportError, match=r"4\\.8\\.0"):
        cudnn.ops.gated_delta_net_forward(q, q, v, g, g, batch_invariant=True)
elif case == "sm107_missing_target":
    torch.cuda.get_device_capability = lambda device=None: (10, 7)
    quant_api.cutedsl_arch_requirement_error = lambda cc: "installed CuTe DSL lacks sm_107a target"
    with pytest.raises(ImportError, match="sm_107a"):
        cudnn.ops.gated_delta_net_forward(q, q, v, g, g, batch_invariant=True)
elif case == "sm107_old_compiler":
    torch.cuda.get_device_capability = lambda device=None: (10, 7)
    quant_api.cutedsl_arch_requirement_error = lambda cc: None
    quant_api._dsl_compiler_version = lambda: (13, 3)
    with pytest.raises(ImportError, match=r"CUDA 13\\.4"):
        cudnn.ops.gated_delta_net_forward(q, q, v, g, g, batch_invariant=True)
elif case == "sm107_unknown_compiler":
    torch.cuda.get_device_capability = lambda device=None: (10, 7)
    quant_api.cutedsl_arch_requirement_error = lambda cc: None
    quant_api._dsl_compiler_version = lambda: None
    with pytest.raises(ImportError, match=r"CUDA 13\\.4"):
        cudnn.ops.gated_delta_net_forward(q, q, v, g, g, batch_invariant=True)
elif case == "sm90_arch":
    torch.cuda.get_device_capability = lambda device=None: (9, 0)
    with pytest.raises(NotImplementedError, match="SM100"):
        cudnn.ops.gated_delta_net_forward(q, q, v, g, g, batch_invariant=True)
else:
    raise AssertionError(case)

assert not any(m in sys.modules for m in KERNEL_MODULES), [m for m in KERNEL_MODULES if m in sys.modules]
"""
    for case in ("old_dsl", "sm107_missing_target", "sm107_old_compiler", "sm107_unknown_compiler", "sm90_arch"):
        run = subprocess.run([sys.executable, "-c", probe, pkg_root, src_cudnn, case], capture_output=True, text=True, timeout=120)
        assert run.returncode == 0, f"{case} failed:\nstdout={run.stdout}\nstderr={run.stderr}"


@pytest.mark.L0
def test_unsupported_arguments_and_overlaps_raise_without_writing(gdn_device, monkeypatch):
    HQ, HV = 4, 8
    (q, k, v, g, beta), s0 = make_gdn_inputs(130, HQ, HV, 12, gdn_device)
    pool = torch.zeros(3, HV, D, D, device=gdn_device)
    pool[0] = s0
    pool[1] = s0 * 0.5
    before = pool.clone()
    v_before = v.clone()

    fn = functools.partial(cudnn.ops.gated_delta_net_forward, batch_invariant=True)
    for bad_kw in (
        dict(batch_invariant=False),
        dict(gate_domain="linear"),
        dict(use_qk_l2norm_in_kernel=False),
        dict(initial_state=pool.to(torch.bfloat16)),
        dict(initial_state=pool[:, :4]),
        dict(initial_state=pool.clone().requires_grad_(True)),
        dict(initial_state=pool, output_state=torch.empty_like(pool)),
        dict(initial_state=pool, state_indices=torch.zeros(1, dtype=torch.int64, device=gdn_device)),
        dict(initial_state=pool, state_indices=_i32([0, 1], gdn_device)),
        # Duplicate slots with sufficient pool capacity (S=3 >= N=2) must fail uniqueness, not capacity
        dict(initial_state=pool, state_indices=_i32([0, 0], gdn_device), cu_seqlens=_i32([0, 65, 130], gdn_device)),
        dict(initial_state=pool, state_indices=_i32([0, 3], gdn_device), cu_seqlens=_i32([0, 65, 130], gdn_device)),
        dict(initial_state=pool[:1], state_indices=_i32([0, 0], gdn_device), cu_seqlens=_i32([0, 65, 130], gdn_device)),
        dict(initial_state=torch.zeros(0, HV, D, D, device=gdn_device)),
        dict(initial_state=pool, output=torch.empty(130, HV, D, device=gdn_device)),
        dict(initial_state=pool, prefix_lens=torch.zeros(1, device=gdn_device)),
        dict(initial_state=pool, train_states=torch.zeros(3, HV, D, D, device=gdn_device)),
        dict(state_indices=_i32([0], gdn_device)),
        dict(prefix_lens=_i32([0], gdn_device)),
        dict(output_final_state=True),
        dict(cu_seqlens=_i32([0, 65, 65, 130], gdn_device)),
        dict(cu_seqlens=_i32([0, 131], gdn_device)),
        dict(cu_seqlens=_i32([0, 65, 130], gdn_device), cu_seqlens_cpu=[0, 130]),
        # Pooled cu_seqlens vs cu_seqlens_cpu length and value conflicts across prefill, span, and decode
        dict(initial_state=pool, state_indices=_i32([0, 1], gdn_device), cu_seqlens=_i32([0, 65, 130], gdn_device), cu_seqlens_cpu=[0, 130]),
        dict(initial_state=pool, state_indices=_i32([0, 1], gdn_device), cu_seqlens=_i32([0, 64, 130], gdn_device), cu_seqlens_cpu=[0, 66, 130]),
        # Pooled output overlapping input v or reinterpreting initial_state
        dict(initial_state=pool, output=v),
        dict(initial_state=pool, output=pool.view(torch.bfloat16).reshape(-1, HV, D)[:130]),
        dict(scale=float("nan")),
    ):
        with pytest.raises(BatchInvariantUnsupportedError):
            fn(q, k, v, g, beta, **bad_kw)

    # Pooled short-span int64 cu_seqlens [0, 2, 4] vs cu_seqlens_cpu [0, 4]: must reject before launching any kernel
    launched = []
    mod = gdn_pool._module()
    monkeypatch.setattr(mod, "span", lambda *a, **kw: launched.append("span"))
    monkeypatch.setattr(mod, "step", lambda *a, **kw: launched.append("step"))
    with pytest.raises(BatchInvariantUnsupportedError, match="different lengths"):
        fn(
            q[:4],
            k[:4],
            v[:4],
            g[:4],
            beta[:4],
            initial_state=pool,
            state_indices=_i32([0, 1], gdn_device),
            cu_seqlens=torch.tensor([0, 2, 4], dtype=torch.int64, device=gdn_device),
            cu_seqlens_cpu=[0, 4],
            prefix_lens=_i32([0, 0], gdn_device),
        )
    with pytest.raises(BatchInvariantUnsupportedError, match="different lengths"):
        fn(
            q[:2],
            k[:2],
            v[:2],
            g[:2],
            beta[:2],
            initial_state=pool,
            state_indices=_i32([0, 1], gdn_device),
            cu_seqlens=_i32([0, 1, 2], gdn_device),
            cu_seqlens_cpu=[0, 2],
        )
    # Equal-length decode conflict: T=3, N=3, cu_seqlens=[0, 1, 2, 3] vs cu_seqlens_cpu=[0, 1, 1, 3] -> rejected by _checked_offsets
    # or cu_seqlens omitted? No: with T=3 and cu_seqlens=[0, 1, 2, 3], if cu_seqlens_cpu=[0, 2, 3] that's length mismatch;
    # for equal-length decode (N=3, T=3), the only strictly increasing [0, ..., 3] of length 4 IS [0, 1, 2, 3]!
    # Test equal-length conflicting span offsets: T=4, cu_seqlens=[0, 1, 4], cu_seqlens_cpu=[0, 3, 4]
    assert not launched
    monkeypatch.undo()

    for bad_args in (
        (q.float(), k, v, g, beta),
        (q[:, :3], k[:, :3], v, g, beta),
        (q, k, v, g.to(torch.bfloat16), beta),
        (q, k, v, g, None),
        (q, k, v[:, :, :64].contiguous(), g, beta),
        (q[:0], k[:0], v[:0], g[:0], beta[:0]),
        (q.cpu(), k.cpu(), v.cpu(), g.cpu(), beta.cpu()),
    ):
        with pytest.raises((BatchInvariantUnsupportedError, TypeError)):
            fn(*bad_args, initial_state=pool)

    for L_mis in (1, 5, 100):
        with pytest.raises(BatchInvariantUnsupportedError, match="16-byte aligned"):
            fn(q[:L_mis], k[:L_mis], _misaligned(v[:L_mis]), g[:L_mis], beta[:L_mis], initial_state=pool, prefix_lens=_i32([0], gdn_device))

    assert torch.equal(pool, before)
    assert torch.equal(v, v_before)

    # Duplicate slots on decode and span (S=3 >= N=2): colliding sequences output NaN and leave slot untouched; distinct sequence succeeds!
    dup_pool = pool.clone()
    ref_s1 = fn(q[1:2], k[1:2], v[1:2], g[1:2], beta[1:2], initial_state=dup_pool[1:2].clone())["output"]
    dec_dup = fn(
        q[:3],
        k[:3],
        v[:3],
        g[:3],
        beta[:3],
        initial_state=dup_pool,
        state_indices=_i32([0, 1, 0], gdn_device),
        cu_seqlens=_i32([0, 1, 2, 3], gdn_device),
    )["output"]
    assert torch.isnan(dec_dup[0].float()).all() and torch.isnan(dec_dup[2].float()).all()
    assert torch.equal(dec_dup[1:2], ref_s1)
    assert torch.equal(dup_pool[0], before[0])

    span_dup = fn(
        q[:6],
        k[:6],
        v[:6],
        g[:6],
        beta[:6],
        initial_state=dup_pool,
        state_indices=_i32([2, 2], gdn_device),
        cu_seqlens=_i32([0, 3, 6], gdn_device),
        prefix_lens=_i32([0, 0], gdn_device),
    )["output"]
    assert torch.isnan(span_dup.float()).all()
    assert torch.equal(dup_pool[2], before[2])

    # Stateless output & train_states memory sharing / alignment / inference_mode checks
    cu = _i32([0, 65, 130], gdn_device)
    holder = torch.zeros(160, HV, D, dtype=torch.bfloat16, device=gdn_device)
    holder[:130].copy_(v)
    with pytest.raises(BatchInvariantUnsupportedError, match="shares memory"):
        fn(q, k, holder[:130], g, beta, cu_seqlens=cu, output=holder[:130])

    # Pooled partial overlap between output and input / pool is refused and preserves subsequent decode
    pool_alias = torch.zeros(3, HV, D, D, device=gdn_device)
    pool_alias[0] = s0
    fn(q[:65], k[:65], v[:65], g[:65], beta[:65], initial_state=pool_alias, state_indices=_i32([0], gdn_device))
    v_overlap = torch.empty(140, HV, D, dtype=torch.bfloat16, device=gdn_device)
    v_overlap[:130].copy_(v)
    with pytest.raises(BatchInvariantUnsupportedError, match="shares memory"):
        fn(
            q[:65],
            k[:65],
            v_overlap[:65],
            g[:65],
            beta[:65],
            initial_state=pool_alias,
            state_indices=_i32([0], gdn_device),
            output=v_overlap[32:97],
        )
    ref_66 = fn(q[:66], k[:66], v[:66], g[:66], beta[:66], initial_state=s0[None].clone())["output"]
    dec_after_reject = fn(q[65:66], k[65:66], v[65:66], g[65:66], beta[65:66], initial_state=pool_alias, state_indices=_i32([0], gdn_device))["output"]
    assert torch.equal(dec_after_reject, ref_66[65:66])

    flat_ts = torch.zeros(4 * HV * D * D + 4, device=gdn_device)
    with pytest.raises(BatchInvariantUnsupportedError, match="16-byte aligned"):
        fn(q, k, v, g, beta, cu_seqlens=cu, train_states=flat_ts[1 : 1 + 4 * HV * D * D].view(4, HV, D, D))

    # Register full 3-slot pool, then verify train_states or pooled output overlapping any slot of that registered pool is refused
    fn(q[:10], k[:10], v[:10], g[:10], beta[:10], initial_state=pool, state_indices=_i32([0], gdn_device))
    kept = pool.clone()
    with pytest.raises(BatchInvariantUnsupportedError, match="state pool"):
        fn(q[:64], k[:64], v[:64], g[:64], beta[:64], train_states=pool)
    with pytest.raises(BatchInvariantUnsupportedError, match="state pool"):
        fn(q[:1], k[:1], v[:1], g[:1], beta[:1], initial_state=torch.zeros_like(pool[:1]), output=pool[1:2].view(torch.bfloat16).reshape(-1, HV, D)[:1])
    assert torch.equal(pool, kept)

    # Eager short-span path (each sequence < 64 tokens, total T >= 64) with supplied cu_seqlens_cpu must NOT synchronize / read device cu_seqlens!
    span_pool = torch.zeros(2, HV, D, D, device=gdn_device)
    span_slots = _i32([0, 1], gdn_device)
    cu_span = _i32([0, 32, 64], gdn_device)
    pre_span0 = _i32([0, 0], gdn_device)
    pre_span1 = _i32([32, 32], gdn_device)
    out_span = torch.empty(64, HV, D, dtype=torch.bfloat16, device=gdn_device)
    q_s1, k_s1, v_s1, g_s1, b_s1 = (t[64:128].contiguous() for t in (q, k, v, g, beta))
    # Warm once, then verify even a brand-new offset shape [0, 31, 64] on an eager call neither reads device cu_seqlens nor uploads H2D!
    fn(
        q[:64],
        k[:64],
        v[:64],
        g[:64],
        beta[:64],
        initial_state=span_pool,
        state_indices=span_slots,
        cu_seqlens=cu_span,
        cu_seqlens_cpu=[0, 32, 64],
        prefix_lens=pre_span0,
        output=out_span,
    )
    cu_span_alt = _i32([0, 31, 64], gdn_device)
    pre_span_alt = _i32([0, 0], gdn_device)
    torch.cuda.synchronize(gdn_device)
    prev_sync = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        fn(
            q_s1,
            k_s1,
            v_s1,
            g_s1,
            b_s1,
            initial_state=span_pool,
            state_indices=span_slots,
            cu_seqlens=cu_span,
            cu_seqlens_cpu=[0, 32, 64],
            prefix_lens=pre_span1,
            output=out_span,
        )
        fn(
            q_s1,
            k_s1,
            v_s1,
            g_s1,
            b_s1,
            initial_state=span_pool,
            state_indices=span_slots,
            cu_seqlens=cu_span_alt,
            cu_seqlens_cpu=[0, 31, 64],
            prefix_lens=pre_span_alt,
            output=out_span,
        )
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync)


@pytest.mark.L0
def test_pending_tail_wrong_prefix_and_capture_guards(gdn_device):
    HQ, HV = 4, 8
    x, s0 = make_gdn_inputs(120, HQ, HV, 31, gdn_device)
    pool_ref = s0[None].clone()
    ref = cudnn.ops.gated_delta_net_forward(*x, batch_invariant=True, initial_state=pool_ref)["output"]

    # 1. Step launched directly without rebuild returns NaN; public call rebuilds and matches ref
    pool = torch.zeros(2, HV, D, D, device=gdn_device)
    pool[0] = s0
    out0 = cudnn.ops.gated_delta_net_forward(*_cut(x, 0, 100), batch_invariant=True, initial_state=pool, state_indices=_i32([0], gdn_device))["output"]
    assert torch.equal(out0, ref[:100])
    gp = get_pool(pool, HQ)
    assert gp.pending == {0: 36}

    raw_out = torch.empty(1, HV, D, dtype=torch.bfloat16, device=gdn_device)
    gdn_pool._module().gdn_batch_invariant_decode_step(*_cut(x, 100, 101), _i32([0], gdn_device), raw_out, pool, *gp._side(), D**-0.5)
    assert torch.isnan(raw_out.float()).all()

    # Capturing while a pending tail waits raises cleanly
    slot0 = _i32([0], gdn_device)
    tok100 = _cut(x, 100, 101)
    cap_stream = torch.cuda.Stream(device=gdn_device)
    graph = torch.cuda.CUDAGraph()
    try:
        with pytest.raises(RuntimeError, match="open tail"), torch.cuda.graph(graph, stream=cap_stream):
            cudnn.ops.gated_delta_net_forward(*tok100, batch_invariant=True, initial_state=pool, state_indices=slot0, output=raw_out)
    finally:
        graph.reset()
    torch.cuda.synchronize(gdn_device)

    # Eager decode rebuilds the tail and matches ref
    out100 = cudnn.ops.gated_delta_net_forward(*_cut(x, 100, 101), batch_invariant=True, initial_state=pool, state_indices=_i32([0], gdn_device))["output"]
    assert torch.equal(out100, ref[100:101]) and not gp.pending

    # 2. Wrong prefix_lens in span returns NaN and leaves slot untouched
    before_pool = pool.clone()
    for wrong in (36, 38, 100):
        bad = cudnn.ops.gated_delta_net_forward(
            *_cut(x, 101, 105),
            batch_invariant=True,
            initial_state=pool,
            state_indices=_i32([0], gdn_device),
            prefix_lens=_i32([wrong], gdn_device),
        )["output"]
        assert torch.isnan(bad.float()).all()
    assert torch.equal(pool, before_pool)
    good = cudnn.ops.gated_delta_net_forward(
        *_cut(x, 101, 105),
        batch_invariant=True,
        initial_state=pool,
        state_indices=_i32([0], gdn_device),
        prefix_lens=_i32([101], gdn_device),
    )["output"]
    assert torch.equal(good, ref[101:105])

    # 3. Whole-chunk prefill inside a CUDA graph capture MUST NOT drop host pending tails!
    pool[1] = s0
    cudnn.ops.gated_delta_net_forward(*_cut(x, 0, 100), batch_invariant=True, initial_state=pool, state_indices=_i32([1], gdn_device))
    assert gp.pending == {1: 36}
    whole64 = tuple(t.clone() for t in _cut(x, 0, 64))
    whole_out = torch.empty(64, HV, D, dtype=torch.bfloat16, device=gdn_device)
    slot1, cu64 = _i32([1], gdn_device), _i32([0, 64], gdn_device)
    # Warm compile the whole-chunk specialization outside capture first
    warm_pool64 = torch.zeros_like(pool)
    cudnn.ops.gated_delta_net_forward(
        *whole64, batch_invariant=True, initial_state=warm_pool64, state_indices=slot1, cu_seqlens=cu64, cu_seqlens_cpu=[0, 64], output=whole_out
    )
    torch.cuda.synchronize(gdn_device)
    graph2 = torch.cuda.CUDAGraph()
    try:
        cap_stream.wait_stream(torch.cuda.current_stream(gdn_device))
        with torch.cuda.graph(graph2, stream=cap_stream):
            cudnn.ops.gated_delta_net_forward(
                *whole64, batch_invariant=True, initial_state=pool, state_indices=slot1, cu_seqlens=cu64, cu_seqlens_cpu=[0, 64], output=whole_out
            )
        torch.cuda.current_stream(gdn_device).wait_stream(cap_stream)
        # Because capture did not execute eagerly on the pool, pending[1] is preserved on the host!
        assert gp.pending == {1: 36}
    finally:
        graph2.reset()

    # 4. First call on a brand-new pool inside capture raises cleanly; CPU-only multi-sequence span inside capture also
    #    raises cleanly instead of capturing an evictable `_INDEX` device slice, while paired `cu_seqlens` + `cu_seqlens_cpu` captures cleanly!
    fresh_pool = torch.zeros(1, HV, D, D, device=gdn_device)
    tok0 = _cut(x, 0, 1)
    graph3 = torch.cuda.CUDAGraph()
    try:
        with pytest.raises(RuntimeError, match="first call on a pool"), torch.cuda.graph(graph3, stream=cap_stream):
            cudnn.ops.gated_delta_net_forward(*tok0, batch_invariant=True, initial_state=fresh_pool, state_indices=slot0, output=raw_out)
    finally:
        graph3.reset()

    span2_pool = torch.zeros(2, HV, D, D, device=gdn_device)
    span2_pool[0] = s0
    span2_pool[1] = s0
    span2_slots = _i32([0, 1], gdn_device)
    span2_pre = _i32([0, 0], gdn_device)
    span2_in = tuple(torch.cat([t[:32], t[:32]]).contiguous() for t in x)
    span2_out = torch.empty(64, HV, D, dtype=torch.bfloat16, device=gdn_device)
    # Warm the CPU-only [0, 32, 64] span on cap_stream so `_INDEX` holds an entry for it before capture
    cap_stream.wait_stream(torch.cuda.current_stream(gdn_device))
    with torch.cuda.stream(cap_stream):
        cudnn.ops.gated_delta_net_forward(
            *span2_in,
            batch_invariant=True,
            initial_state=span2_pool,
            state_indices=span2_slots,
            cu_seqlens_cpu=[0, 32, 64],
            prefix_lens=span2_pre,
            output=span2_out,
        )
    cap_stream.synchronize()
    graph_cpu_only = torch.cuda.CUDAGraph()
    try:
        with pytest.raises(BatchInvariantUnsupportedError, match="without a device cu_seqlens"), torch.cuda.graph(graph_cpu_only, stream=cap_stream):
            cudnn.ops.gated_delta_net_forward(
                *span2_in,
                batch_invariant=True,
                initial_state=span2_pool,
                state_indices=span2_slots,
                cu_seqlens_cpu=[0, 32, 64],
                prefix_lens=span2_pre,
                output=span2_out,
            )
    finally:
        graph_cpu_only.reset()

    # Device-only `cu_seqlens=[0, 32, 64]` (T == 64 >= CHUNK) without `cu_seqlens_cpu` is cleanly rejected before `.tolist()` during capture
    cu_paired = _i32([0, 32, 64], gdn_device)
    torch.cuda.synchronize(gdn_device)
    graph_no_mirror = torch.cuda.CUDAGraph()
    try:
        with pytest.raises(BatchInvariantUnsupportedError, match="without cu_seqlens_cpu"), torch.cuda.graph(graph_no_mirror, stream=cap_stream):
            cudnn.ops.gated_delta_net_forward(
                *span2_in,
                batch_invariant=True,
                initial_state=span2_pool,
                state_indices=span2_slots,
                cu_seqlens=cu_paired,
                prefix_lens=span2_pre,
                output=span2_out,
            )
    finally:
        graph_no_mirror.reset()

    # Paired `cu_seqlens` + `cu_seqlens_cpu` at T == 64 captures without host sync, and replay overwrites NaN-poisoned output!
    span2_pool[0] = s0
    span2_pool[1] = s0
    torch.cuda.synchronize(gdn_device)
    graph_paired = torch.cuda.CUDAGraph()
    try:
        cap_stream.wait_stream(torch.cuda.current_stream(gdn_device))
        with torch.cuda.graph(graph_paired, stream=cap_stream):
            prev_sync = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                cudnn.ops.gated_delta_net_forward(
                    *span2_in,
                    batch_invariant=True,
                    initial_state=span2_pool,
                    state_indices=span2_slots,
                    cu_seqlens=cu_paired,
                    cu_seqlens_cpu=[0, 32, 64],
                    prefix_lens=span2_pre,
                    output=span2_out,
                )
            finally:
                torch.cuda.set_sync_debug_mode(prev_sync)
        torch.cuda.current_stream(gdn_device).wait_stream(cap_stream)
        span2_out.fill_(float("nan"))
        graph_paired.replay()
        torch.cuda.synchronize(gdn_device)
        assert torch.equal(span2_out[:32], ref[:32]) and torch.equal(span2_out[32:], ref[:32])
    finally:
        graph_paired.reset()

    # 5. Shorter pool view rebuilds only addressable slots and preserves higher pending slots
    pool_wide = torch.zeros(2, HV, D, D, device=gdn_device)
    pool_wide[0] = s0
    pool_wide[1] = s0
    cudnn.ops.gated_delta_net_forward(
        *tuple(torch.cat([t[:70], t[:75]]) for t in x),
        batch_invariant=True,
        initial_state=pool_wide,
        state_indices=_i32([0, 1], gdn_device),
        cu_seqlens=_i32([0, 70, 145], gdn_device),
    )
    gp_wide = get_pool(pool_wide, HQ)
    assert gp_wide.pending == {0: 6, 1: 11}
    d0 = cudnn.ops.gated_delta_net_forward(*_cut(x, 70, 71), batch_invariant=True, initial_state=pool_wide[:1], state_indices=slot0)["output"]
    assert torch.equal(d0, ref[70:71])
    assert gp_wide.pending == {1: 11}
    d1 = cudnn.ops.gated_delta_net_forward(*_cut(x, 75, 76), batch_invariant=True, initial_state=pool_wide, state_indices=slot1)["output"]
    assert torch.equal(d1, ref[75:76]) and not gp_wide.pending

    # 6. Full-width int64 prefix_lens preserves sign and % 64 phase: 2**31 is a valid chunk boundary; -2**32 is negative
    pool_i64 = torch.zeros(2, HV, D, D, device=gdn_device)
    pool_i64[0] = s0
    pool_i64[1] = s0
    pool_i64_before = pool_i64.clone()
    p_i64 = torch.tensor([1 << 31, -(1 << 32)], dtype=torch.int64, device=gdn_device)
    span_i64 = cudnn.ops.gated_delta_net_forward(
        *tuple(torch.cat([t[:4], t[:4]]) for t in x),
        batch_invariant=True,
        initial_state=pool_i64,
        state_indices=_i32([0, 1], gdn_device),
        cu_seqlens=_i32([0, 4, 8], gdn_device),
        prefix_lens=p_i64,
    )["output"]
    assert torch.equal(span_i64[:4], ref[:4])
    assert torch.isnan(span_i64[4:].float()).all()
    assert torch.equal(pool_i64[1], pool_i64_before[1])

    with pytest.raises(BatchInvariantUnsupportedError, match="negative prefix_lens"):
        cudnn.ops.gated_delta_net_forward(
            *_cut(x, 0, 65),
            batch_invariant=True,
            initial_state=pool_i64[:1],
            prefix_lens=torch.tensor([-(1 << 32)], dtype=torch.int64, device=gdn_device),
        )
    long_i64 = cudnn.ops.gated_delta_net_forward(
        *_cut(x, 0, 65),
        batch_invariant=True,
        initial_state=s0[None].clone(),
        prefix_lens=torch.tensor([1 << 31], dtype=torch.int64, device=gdn_device),
    )["output"]
    assert torch.equal(long_i64, ref[:65])


@pytest.mark.L0
def test_pool_views_dlpack_and_step_module_bounds(gdn_device):
    HQ, HV = 4, 8
    x, s0 = make_gdn_inputs(12, HQ, HV, 41, gdn_device)
    ref = cudnn.ops.gated_delta_net_forward(*x, batch_invariant=True, initial_state=s0[None].clone())["output"]

    # DLPack views share pool side state sized to the visible slot range; growing the range is refused, while disjoint
    # slices of a shared backing arena register independently without false overlap errors!
    whole = torch.zeros(6, HV, D, D, device=gdn_device)
    whole[0] = s0
    whole[2] = s0
    short = torch.from_dlpack(whole[:2])
    r0 = cudnn.ops.gated_delta_net_forward(*_cut(x, 0, 1), batch_invariant=True, initial_state=short, state_indices=_i32([0], gdn_device))["output"]
    assert torch.equal(r0, ref[0:1])
    assert get_pool(short, HQ).slots == 2
    assert get_pool(whole[:1], HQ) is get_pool(short, HQ)
    with pytest.raises(BatchInvariantUnsupportedError, match="holds the state of 2 slots"):
        cudnn.ops.gated_delta_net_forward(*_cut(x, 1, 2), batch_invariant=True, initial_state=whole, state_indices=_i32([0], gdn_device))
    r1 = cudnn.ops.gated_delta_net_forward(*_cut(x, 1, 2), batch_invariant=True, initial_state=torch.from_dlpack(short), state_indices=_i32([0], gdn_device))[
        "output"
    ]
    assert torch.equal(r1, ref[1:2])

    # Disjoint adjacent views from one arena (`arena[:1]` and `arena[1:]`) get independent 1-slot side pools, while overlapping
    # non-prefix views (`whole[1:3]` overlapping `whole[:2]`) are rejected!
    with pytest.raises(BatchInvariantUnsupportedError, match="overlaps another state pool"):
        cudnn.ops.gated_delta_net_forward(*_cut(x, 0, 1), batch_invariant=True, initial_state=whole[1:3], state_indices=_i32([0], gdn_device))
    arena = torch.zeros(2, HV, D, D, device=gdn_device)
    arena[0] = s0
    arena[1] = s0
    sub0, sub1 = arena[:1], arena[1:]
    a0 = cudnn.ops.gated_delta_net_forward(*_cut(x, 0, 5), batch_invariant=True, initial_state=sub0, prefix_lens=_i32([0], gdn_device))["output"]
    b0 = cudnn.ops.gated_delta_net_forward(*_cut(x, 0, 3), batch_invariant=True, initial_state=sub1, prefix_lens=_i32([0], gdn_device))["output"]
    gp_sub0, gp_sub1 = get_pool(sub0, HQ), get_pool(sub1, HQ)
    assert gp_sub0 is not gp_sub1 and gp_sub0.slots == 1 and gp_sub1.slots == 1
    a1 = cudnn.ops.gated_delta_net_forward(*_cut(x, 5, 6), batch_invariant=True, initial_state=sub0)["output"]
    b1 = cudnn.ops.gated_delta_net_forward(*_cut(x, 3, 4), batch_invariant=True, initial_state=sub1)["output"]
    assert torch.equal(torch.cat([a0, a1]), ref[:6])
    assert torch.equal(torch.cat([b0, b1]), ref[:4])
    with pytest.raises(BatchInvariantUnsupportedError, match="overlaps another state pool"):
        cudnn.ops.gated_delta_net_forward(*_cut(x, 0, 1), batch_invariant=True, initial_state=arena, state_indices=_i32([0], gdn_device))
    # Same-origin range growth without another offset pool hits the explicit slot-growth guard
    grow_arena = torch.zeros(2, HV, D, D, device=gdn_device)
    cudnn.ops.gated_delta_net_forward(*_cut(x, 0, 1), batch_invariant=True, initial_state=grow_arena[:1])
    with pytest.raises(BatchInvariantUnsupportedError, match="holds the state of 1 slots"):
        cudnn.ops.gated_delta_net_forward(*_cut(x, 0, 1), batch_invariant=True, initial_state=grow_arena, state_indices=_i32([0], gdn_device))

    # Out-of-range slots and out-of-bounds [start, end) ranges in StepModule write nothing to pool/side buffers
    gp = get_pool(short, HQ)
    mod = gdn_pool._module()
    rows = gp.slots * CHUNK
    wides, views = zip(
        *(
            _inside(t)
            for t in (
                short,
                *gp._side(),
                torch.full((rows, HQ, D), 3.0, dtype=torch.bfloat16, device=gdn_device),
                torch.full((rows, HV, D), 3.0, dtype=torch.bfloat16, device=gdn_device),
                torch.full((rows, HV), 3.0, device=gdn_device),
                torch.full((rows, HV), 3.0, device=gdn_device),
            )
        ),
        strict=True,
    )
    state_v, side_v, hist_v = views[0], views[1:10], views[10:]
    before = [t.clone() for t in wides]
    q1, k1, v1, g1, b1 = _cut(x, 2, 3)
    out = torch.zeros_like(v1)
    for bad_slot in (-1, 2, 1 << 30):
        slot_t = _i32([bad_slot], gdn_device)
        zero_t, one_t = _i32([0], gdn_device), _i32([1], gdn_device)
        mod.step(q1, k1, v1, g1, b1, slot_t, out, state_v, *side_v, D**-0.5)
        assert torch.isnan(out.float()).all()
        mod.span(q1, k1, v1, g1, b1, slot_t, zero_t, one_t, zero_t, out, state_v, *side_v, D**-0.5)
        mod.stash(k1, v1, g1, b1, slot_t, zero_t, one_t, state_v, side_v[1], *hist_v)
    for start, end in ((0, 2), (-1, 1), (1, 0), (1, -(1 << 31)), ((1 << 31) - 1, -2)):
        out.fill_(7.0)
        mod.span(
            q1, k1, v1, g1, b1, _i32([0], gdn_device), _i32([start], gdn_device), _i32([end], gdn_device), _i32([2], gdn_device), out, state_v, *side_v, D**-0.5
        )
        mod.stash(k1, v1, g1, b1, _i32([0], gdn_device), _i32([start], gdn_device), _i32([end], gdn_device), state_v, side_v[1], *hist_v)
        assert torch.equal(out, torch.full_like(v1, 7.0))
    torch.cuda.synchronize(gdn_device)
    for w, b in zip(wides, before, strict=True):
        assert torch.equal(w, b)

    # Malformed shapes/strides in StepModule raise before launch
    bad_side = list(gp._side())
    bad_side[1] = _strided(bad_side[1])
    with pytest.raises(RuntimeError):
        mod.gdn_batch_invariant_decode_step(q1, k1, v1, g1, b1, _i32([0], gdn_device), out, short, *bad_side, D**-0.5)

    # 2. Releasing and collecting the first DLPack wrapper MUST NOT evict the surviving owner's open-chunk history
    base_pool = torch.zeros(2, HV, D, D, device=gdn_device)
    base_pool[0] = s0
    dl_first = torch.from_dlpack(base_pool)
    out_dl0 = cudnn.ops.gated_delta_net_forward(*_cut(x, 0, 5), batch_invariant=True, initial_state=dl_first, state_indices=_i32([0], gdn_device))["output"]
    assert torch.equal(out_dl0, ref[:5])
    # Register surviving owner, then drop the first DLPack wrapper and force GC
    out_dl1 = cudnn.ops.gated_delta_net_forward(*_cut(x, 5, 6), batch_invariant=True, initial_state=base_pool, state_indices=_i32([0], gdn_device))["output"]
    assert torch.equal(out_dl1, ref[5:6])
    del dl_first
    gc.collect()
    out_dl2 = cudnn.ops.gated_delta_net_forward(*_cut(x, 6, 7), batch_invariant=True, initial_state=base_pool, state_indices=_i32([0], gdn_device))["output"]
    assert torch.equal(out_dl2, ref[6:7])

    # 3. Captured whole-chunk prefill replayed with out-of-view slot index (>= pool_view.shape[0] or < 0)
    #    leaves adjacent slots and counts untouched!
    x64, _ = make_gdn_inputs(64, HQ, HV, 42, gdn_device)
    zero_ref64 = cudnn.ops.gated_delta_net_forward(*x64, batch_invariant=True)["output"]
    full_pool = torch.zeros(3, HV, D, D, device=gdn_device)
    full_pool[0] = s0
    full_pool[1].fill_(9.25)
    full_pool[2].fill_(-4.5)
    gp_full = get_pool(full_pool, HQ)
    gp_full.cnt[1].fill_(17)
    gp_full.cnt[2].fill_(29)
    view1 = full_pool[:1]
    slot_mut = _i32([0], gdn_device)
    cu64 = _i32([0, 64], gdn_device)
    out64 = torch.empty(64, HV, D, dtype=torch.bfloat16, device=gdn_device)
    # Warm compile outside capture
    cudnn.ops.gated_delta_net_forward(
        *x64, batch_invariant=True, initial_state=view1, state_indices=slot_mut, cu_seqlens=cu64, cu_seqlens_cpu=[0, 64], output=out64
    )
    full_pool[0] = s0
    torch.cuda.synchronize(gdn_device)

    cap_stream = torch.cuda.Stream(device=gdn_device)
    graph = torch.cuda.CUDAGraph()
    try:
        cap_stream.wait_stream(torch.cuda.current_stream(gdn_device))
        with torch.cuda.graph(graph, stream=cap_stream):
            cudnn.ops.gated_delta_net_forward(
                *x64, batch_invariant=True, initial_state=view1, state_indices=slot_mut, cu_seqlens=cu64, cu_seqlens_cpu=[0, 64], output=out64
            )
        torch.cuda.current_stream(gdn_device).wait_stream(cap_stream)
        snap_pool = full_pool.clone()
        snap_cnt = gp_full.cnt.clone()
        for oob_slot in (1, 2, -1):
            slot_mut.fill_(oob_slot)
            graph.replay()
            torch.cuda.synchronize(gdn_device)
            # Out-of-view slot starts from zero state and writes nothing to full_pool or gp_full.cnt!
            assert torch.equal(out64, zero_ref64)
            assert torch.equal(full_pool, snap_pool)
            assert torch.equal(gp_full.cnt, snap_cnt)
    finally:
        graph.reset()

    # 4. Concurrent first-use get_pool across two host threads is atomic and preserves both slots' history
    shared_pool = torch.zeros(2, HV, D, D, device=gdn_device)
    shared_pool[0] = s0
    shared_pool[1] = s0
    barrier = threading.Barrier(2)
    got_pools = [None, None]
    errors = []

    def worker(tid: int):
        try:
            barrier.wait(timeout=10.0)
            got_pools[tid] = get_pool(shared_pool, HQ)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t0 = threading.Thread(target=worker, args=(0,))
    t1 = threading.Thread(target=worker, args=(1,))
    t0.start()
    t1.start()
    t0.join()
    t1.join()
    assert not errors, errors
    assert got_pools[0] is got_pools[1]

    # 5. Pool first allocated under torch.inference_mode() transitions cleanly to normal mode (including whole-chunk prefill)
    inf_caller_pool = torch.zeros(2, HV, D, D, device=gdn_device)
    inf_caller_pool[0] = s0
    with torch.inference_mode():
        cudnn.ops.gated_delta_net_forward(*_cut(x, 0, 1), batch_invariant=True, initial_state=inf_caller_pool, state_indices=_i32([0], gdn_device))
    # Outside inference_mode: whole-chunk prefill (both prefix view and full 2-slot pool) and subsequent decode succeed
    cudnn.ops.gated_delta_net_forward(*x64, batch_invariant=True, initial_state=inf_caller_pool[:1], cu_seqlens=cu64)
    cudnn.ops.gated_delta_net_forward(*x64, batch_invariant=True, initial_state=inf_caller_pool, state_indices=_i32([1], gdn_device), cu_seqlens=cu64)
    cudnn.ops.gated_delta_net_forward(*_cut(x, 0, 1), batch_invariant=True, initial_state=inf_caller_pool, state_indices=_i32([1], gdn_device))

    # 6. Saved-tensor version tracking: mutating initial_state, output, or single-chunk train_states invalidates saved autograd tensors
    w = torch.ones(1, HV, D, D, device=gdn_device, requires_grad=True)
    saved_pool = torch.zeros(1, HV, D, D, device=gdn_device)
    loss_pool = (w * saved_pool).sum()
    v_pool = saved_pool._version
    cudnn.ops.gated_delta_net_forward(*x64, batch_invariant=True, initial_state=saved_pool, cu_seqlens=cu64)
    assert saved_pool._version > v_pool
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss_pool.backward()

    saved_ts = torch.ones(1, HV, D, D, device=gdn_device)
    loss_ts = (w * saved_ts).sum()
    v_ts = saved_ts._version
    cudnn.ops.gated_delta_net_forward(*x64, batch_invariant=True, cu_seqlens=cu64, train_states=saved_ts)
    assert saved_ts._version > v_ts
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss_ts.backward()


@pytest.mark.L0
@pytest.mark.gpu_exclusive(own_device=True)
def test_side_stream_pool_allocation_is_ordered_by_init_order(gdn_device, settled_records):
    import init_order_schedules as sched

    HQ, HV = 4, 8
    x, s0 = make_gdn_inputs(10, HQ, HV, 55, gdn_device)
    # Warm all kernels and torch's own fill/arange kernels first (`init_order_schedules.warm_fills`)
    warm_pool = torch.zeros(2, HV, D, D, device=gdn_device)
    warm_pool[0] = s0
    cudnn.ops.gated_delta_net_forward(
        *_cut(x, 0, 5), batch_invariant=True, initial_state=warm_pool, state_indices=_i32([0], gdn_device), prefix_lens=_i32([0], gdn_device)
    )
    cudnn.ops.gated_delta_net_forward(*_cut(x, 5, 6), batch_invariant=True, initial_state=warm_pool, state_indices=_i32([0], gdn_device))
    ref = cudnn.ops.gated_delta_net_forward(*_cut(x, 0, 6), batch_invariant=True, initial_state=s0[None].clone())["output"]
    sched.warm_fills(gdn_device, torch.float32, torch.bfloat16, torch.int32)
    torch.arange(2, dtype=torch.int32, device=gdn_device)
    torch.cuda.synchronize(gdn_device)

    # Pre-populate side stream allocator pool with exact shapes allocated inside `allocate_on_parked`
    def make_blocks():
        return [
            torch.zeros(2, HV, D, D, device=gdn_device),
            torch.zeros(2, CHUNK, HV, D, dtype=torch.bfloat16, device=gdn_device),
            torch.zeros(2, HV, D, D, dtype=torch.bfloat16, device=gdn_device),
            torch.full((2, HV), 256, dtype=torch.int32, device=gdn_device),
            torch.zeros(2, HV, CHUNK, dtype=torch.float32, device=gdn_device),
            torch.zeros(2, HV, CHUNK, dtype=torch.float32, device=gdn_device),
            torch.zeros(2, HV, CHUNK, CHUNK, dtype=torch.bfloat16, device=gdn_device),
            torch.zeros(2, HV, CHUNK, CHUNK, dtype=torch.bfloat16, device=gdn_device),
            torch.zeros(2, HV, CHUNK, D, dtype=torch.bfloat16, device=gdn_device),
            torch.zeros(2, HV, CHUNK, D, dtype=torch.bfloat16, device=gdn_device),
            torch.zeros(2, dtype=torch.int32, device=gdn_device),
            torch.arange(2, dtype=torch.int32, device=gdn_device),
            torch.empty((0,), dtype=torch.int32, device=gdn_device),
            torch.empty((0, HV, D), dtype=torch.bfloat16, device=gdn_device),
        ]

    alloc_stream = sched.pooled(gdn_device, make_blocks)
    launch_stream = sched.side_stream(gdn_device, alloc_stream)
    slot0 = _i32([0], gdn_device)
    pre0 = _i32([0], gdn_device)
    tok0_5 = _cut(x, 0, 5)
    tok5_6 = _cut(x, 5, 6)
    pool_holder = []

    def allocate_on_parked():
        p = torch.zeros(2, HV, D, D, device=gdn_device)
        p[0].copy_(s0)
        gdn_pool.get_pool(p, HQ)
        pool_holder.append(p)

    torch.cuda.synchronize(gdn_device)
    marker = sched.park(alloc_stream, allocate_on_parked)
    with torch.cuda.stream(launch_stream):
        r0 = cudnn.ops.gated_delta_net_forward(*tok0_5, batch_invariant=True, initial_state=pool_holder[0], state_indices=slot0, prefix_lens=pre0)["output"]
        r1 = cudnn.ops.gated_delta_net_forward(*tok5_6, batch_invariant=True, initial_state=pool_holder[0], state_indices=slot0)["output"]
    # Host enqueue did not block waiting for the parked stream
    assert not marker.query(), "host waited on parked stream instead of ordering via CUDA event"
    launch_stream.synchronize()
    alloc_stream.synchronize()
    assert torch.equal(torch.cat([r0, r1]), ref)

    # 2. Cross-stream release lifetime: freeing the public pool while consuming stream B is still parked behind a delay
    #    must keep private side buffers alive until B completes (record_stream), preventing allocator recycle/poisoning.
    stream_a = sched.side_stream(gdn_device)
    stream_b = sched.side_stream(gdn_device, stream_a)
    tok_pre = _cut(x, 0, 5)
    tok_dec = _cut(x, 5, 6)
    pre_zero = _i32([0], gdn_device)
    out_b = torch.empty(1, HV, D, dtype=torch.bfloat16, device=gdn_device)
    torch.cuda.synchronize(gdn_device)

    # The host work below must finish while stream_b still sleeps; that window depends on the SM clock and on how long
    # gc.collect() takes, so a delay that ran out first is retried with a longer one.
    for delay in (sched.DELAY, 4 * sched.DELAY, 16 * sched.DELAY):
        with torch.cuda.stream(stream_a):
            out_b.fill_(float("nan"))  # a retry must not pass on the previous attempt's store
            transient_pool = torch.zeros(2, HV, D, D, device=gdn_device)
            transient_pool[0].copy_(s0)
            r_pre = cudnn.ops.gated_delta_net_forward(*tok_pre, batch_invariant=True, initial_state=transient_pool, state_indices=slot0, prefix_lens=pre_zero)[
                "output"
            ]
        stream_a.synchronize()
        assert torch.equal(r_pre, ref[:5])

        done_b = torch.cuda.Event()
        with torch.cuda.stream(stream_b):
            torch.cuda._sleep(delay)
            cudnn.ops.gated_delta_net_forward(*tok_dec, batch_invariant=True, initial_state=transient_pool, state_indices=slot0, output=out_b)
            done_b.record(stream_b)
        transient_pool.record_stream(stream_b)
        del transient_pool
        gc.collect()
        if not done_b.query():
            break
        stream_b.synchronize()
    else:
        pytest.fail("every delay on stream_b ran out before the host finished; cannot test pending cross-stream lifetime")

    # Allocate and fill matching-size buffers on stream_a while stream_b is still pending: without record_stream on
    # GdnPool's private tensors, the caching allocator would recycle their blocks on stream_a and corrupt stream_b!
    with torch.cuda.stream(stream_a):
        poison = [
            torch.full((2, CHUNK, HV, D), -7.0, dtype=torch.bfloat16, device=gdn_device),
            torch.full((2, HV, D, D), -7.0, dtype=torch.bfloat16, device=gdn_device),
            torch.full((2, HV), -999, dtype=torch.int32, device=gdn_device),
            torch.full((2, HV, CHUNK), 1e6, dtype=torch.float32, device=gdn_device),
        ]
    stream_a.synchronize()
    stream_b.synchronize()
    del poison
    assert torch.equal(out_b, ref[5:6])


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.host_only(100)
def test_no_deprecation_warnings_and_ptx_pins():
    """Pin zero DeprecationWarnings, unaligned subset barrier 1, and Rule 11 consume_then_arrive dependence in PTX."""
    from cudnn.frost.buffers import cutedsl_requirement_error

    err = cutedsl_requirement_error("batch-invariant GDN", floor=(4, 8, 0))
    if err is not None:
        pytest.skip(err)

    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor
    import warm_stress
    from cudnn.linear_attention.batch_invariant.gdn.prefill_bt64 import GatedDeltaNetChunkedKernel

    with warnings.catch_warnings(record=True) as caught, tempfile.TemporaryDirectory() as dump:
        warnings.simplefilter("always", DeprecationWarning)
        gdn = GatedDeltaNetChunkedKernel(
            io_dtype=cutlass.BFloat16,
            inverse_dtype=cutlass.BFloat16,
            acc_dtype=cutlass.Float32,
            state_dtype=cutlass.Float32,
            mma_tiler_qk=(64, 64, 128),
            mma_tiler_qs=(128, 64, 128),
            mma_tiler_qkv=(128, 64, 64),
            mma_tiler_kv=(128, 128, 64),
            max_active_clusters=148,
            num_sm=148,
            is_GQA=False,
            use_initial_state=True,
            store_final_state=True,
            enable_checkpoints=False,
            is_persistent=True,
            state_stride_divisibility=128,
            use_output_state_indices=True,
            use_checkpoint_state_indices=False,
            use_prefix_lens=False,
        )
        t_sym = cute.sym_int()
        HQ, HV = 4, 8
        q_fk = make_fake_compact_tensor(cutlass.BFloat16, (t_sym, HQ, D), stride_order=(2, 1, 0), assumed_align=16)
        k_fk = make_fake_compact_tensor(cutlass.BFloat16, (t_sym, HQ, D), stride_order=(2, 1, 0), assumed_align=16)
        v_fk = make_fake_compact_tensor(cutlass.BFloat16, (t_sym, HV, D), stride_order=(2, 1, 0), assumed_align=16)
        g_fk = make_fake_compact_tensor(cutlass.Float32, (t_sym, HV), stride_order=(1, 0), assumed_align=4)
        b_fk = make_fake_compact_tensor(cutlass.Float32, (t_sym, HV), stride_order=(1, 0), assumed_align=4)
        o_fk = make_fake_compact_tensor(cutlass.BFloat16, (t_sym, HV, D), stride_order=(2, 1, 0), assumed_align=16)
        cu_fk = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(),), assumed_align=4)
        s_fk = lambda: make_fake_tensor(
            cutlass.Float32,
            (cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()),
            (cute.sym_int64(), cute.sym_int64(), cute.sym_int64(), 1),
            assumed_align=32,
        )
        idx_fk = lambda: make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(),), assumed_align=4)
        ws_fk = make_fake_compact_tensor(cutlass.Int8, (148 * 512,), assumed_align=16)
        stream_fk = make_fake_stream(use_tvm_ffi_env_stream=True)
        cute.compile(
            gdn,
            q_fk,
            k_fk,
            v_fk,
            g_fk,
            b_fk,
            o_fk,
            cu_fk,
            s_fk(),
            s_fk(),
            idx_fk(),
            None,
            None,
            idx_fk(),
            None,
            None,
            cutlass.Int32(0),
            cutlass.Float32(D**-0.5),
            ws_fk,
            stream_fk,
            options=f"--enable-tvm-ffi --gpu-arch=sm_100a --opt-level 3 --keep-ptx --dump-dir={dump}",
        )
        ptx_text = Path(glob.glob(f"{dump}/*.ptx")[0]).read_text(encoding="utf-8")

    pkg_warns = [
        f"{w.filename}:{w.lineno}: {w.message}"
        for w in caught
        if issubclass(w.category, DeprecationWarning) and "linear_attention/batch_invariant" in (w.filename or "")
    ]
    assert not pkg_warns, pkg_warns

    # Subset barrier 1 must be unaligned `barrier.sync 1, 320` on all 4 warp-role retrieval sites, never `bar.sync 1, 320`
    unaligned_bar1 = [ln for ln in ptx_text.splitlines() if "barrier.sync" in ln and "320" in ln and "aligned" not in ln]
    assert len(unaligned_bar1) >= 4, unaligned_bar1
    assert not any("bar.sync" in ln and "1, 320" in ln for ln in ptx_text.splitlines())
    # CG0 32x32->64x64 inverse stage release uses register-dependent barrier.sync.aligned
    assert any("barrier.sync.aligned %" in ln for ln in ptx_text.splitlines())

    # Rule 11: verify every SMEM + TMEM consumer empty-barrier offset in SharedStorage has register-dependent arrive(s):
    #   +120: load_v empty (ldmatrix -> predicated arrive)
    #   +184: load_gate empty (CG0 gate0, CG0 gate1, CG1 gate)
    #   +264: load_beta empty (CG0 beta0, CG0 beta1)
    #   +312: q_state_acc empty (qs_handle, o_qs_handle)
    #   +328: kv_acc empty (kv_prev_handle, final kv_acc_handle)
    #   +352, +360: cg0_shared_acc empty stages 0 & 1 (kk0/qk0, kk1/qk1)
    #   +376: cg1_shared_acc empty (ks_handle, nv_handle)
    dep_sites = [s for s in warm_stress.release_dependence(ptx_text) if s.dependent]
    for offset, min_sites, min_regs in (
        ("+184]", 3, 26),
        ("+264]", 2, 17),
        ("+312]", 2, 64),
        ("+328]", 2, 128),
        ("+352]", 2, 32),
        ("+360]", 2, 32),
        ("+376]", 2, 64),
    ):
        matched = [s for s in dep_sites if offset in s.text]
        assert len(matched) >= min_sites, f"missing dependent release at {offset}: {matched}"
        assert all(s.loaded_registers >= min_regs for s in matched), matched
    # Also verify load_v empty (+120) predicated inline-PTX arrive is preceded by the release-zero mask
    assert any("mbarrier.arrive.shared::cta.b64" in ln for ln in ptx_text.splitlines())
    assert any("+ 120;" in ln or ", 120;" in ln for ln in ptx_text.splitlines())

    # Also compile the step & span kernels and pin their Rule 11 register-dependent barriers / address anchors
    from cutlass import BFloat16, Float32, Int32
    from cudnn.linear_attention.batch_invariant.gdn.step_kernel import _fake, _launch_step

    i32 = lambda: _fake(Int32, 1, 4)  # noqa: E731
    row = lambda: _fake(BFloat16, 3, 16)  # noqa: E731
    gate = lambda: _fake(Float32, 2, 4)  # noqa: E731
    for is_span, min_dep_barriers in ((False, 2), (True, 3)):
        with tempfile.TemporaryDirectory() as step_dump:
            cute.compile(
                _launch_step,
                row(),
                row(),
                row(),
                gate(),
                gate(),
                i32(),
                i32(),
                i32(),
                i32(),
                row(),
                _fake(Float32, 4, 16),
                _fake(BFloat16, 4, 16),
                _fake(Int32, 2, 4),
                _fake(Float32, 3, 4),
                _fake(Float32, 3, 4),
                _fake(BFloat16, 4, 16),
                _fake(BFloat16, 4, 16),
                _fake(BFloat16, 4, 16),
                _fake(BFloat16, 4, 16),
                _fake(BFloat16, 4, 16),
                Float32(1.0),
                is_span,
                False,
                False,
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options=f"--enable-tvm-ffi --gpu-arch=sm_100a --keep-ptx --dump-dir={step_dump}",
            )
            step_ptx = Path(glob.glob(f"{step_dump}/*.ptx")[0]).read_text(encoding="utf-8")
            dep_bars = [ln for ln in step_ptx.splitlines() if "barrier.sync.aligned %" in ln]
            assert len(dep_bars) >= min_dep_barriers, (is_span, dep_bars)


@pytest.mark.L0
def test_compiled_cache_reloads_artifacts_in_fresh_process(gdn_device, tmp_path):
    """Rule 4 detector: populate compiled_cache in child 1, reload with refuse_compiles() and memo=0 in child 2."""
    pkg_root = str(Path(cudnn.__file__).resolve().parents[1])
    src_cudnn = str(Path(__file__).resolve().parents[5] / "python" / "cudnn")
    child_code = """
import importlib, os, pkgutil, sys
pkg_root, src_cudnn, cache_dir, phase = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.path.insert(0, pkg_root)
for m in pkgutil.iter_modules():
    if m.name.startswith("__editable___nvidia_cudnn_frontend_"):
        importlib.import_module(m.name).MAPPING["cudnn"] = os.path.join(pkg_root, "cudnn")

os.environ["CUDNN_FRONTEND_COMPILED_CACHE"] = cache_dir
os.environ["CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO"] = "0"
os.environ.pop("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", None)

import torch, cudnn
if os.path.isdir(src_cudnn) and src_cudnn not in cudnn.__path__:
    cudnn.__path__.insert(0, src_cudnn)
from cudnn.frost import compiled_cache

torch.manual_seed(0)
q = torch.randn(100, 4, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(100, 4, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn(100, 8, 128, device="cuda", dtype=torch.bfloat16)
g = -torch.rand(100, 8, device="cuda", dtype=torch.float32) * 0.1
beta = torch.rand(100, 8, device="cuda", dtype=torch.float32)
pool = torch.zeros(2, 8, 128, 128, device="cuda", dtype=torch.float32)
slot = torch.tensor([0], dtype=torch.int32, device="cuda")

def exercise():
    r0 = cudnn.ops.gated_delta_net_forward(q[:70], k[:70], v[:70], g[:70], beta[:70], batch_invariant=True, initial_state=pool, state_indices=slot)["output"]
    r1 = cudnn.ops.gated_delta_net_forward(q[70:71], k[70:71], v[70:71], g[70:71], beta[70:71], batch_invariant=True, initial_state=pool, state_indices=slot)["output"]
    torch.cuda.synchronize()
    return torch.cat([r0, r1])

compiled_cache.reset_stats()
if phase == "populate":
    out = exercise()
    st = compiled_cache.stats()
    assert st["misses"] >= 4 and st["export_failed"] == 0, st
    torch.save(out.cpu(), os.path.join(cache_dir, "expected.pt"))
else:
    with compiled_cache.refuse_compiles():
        out = exercise()
    st = compiled_cache.stats()
    assert st["misses"] == 0 and st["hits"] >= 4, st
    want = torch.load(os.path.join(cache_dir, "expected.pt"), weights_only=True)
    assert torch.equal(out.cpu().view(torch.uint8), want.view(torch.uint8))
"""
    for phase in ("populate", "reload"):
        run = subprocess.run(
            [sys.executable, "-c", child_code, pkg_root, src_cudnn, str(tmp_path), phase],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert run.returncode == 0, f"{phase} failed:\nstdout={run.stdout}\nstderr={run.stderr}"


@pytest.mark.L1
@pytest.mark.parametrize("heads", [(16, 32), (16, 48)])
def test_long_decode_sweep_1023_steps(gdn_device, heads):
    HQ, HV = heads
    L = 1023
    x, s0 = make_gdn_inputs(L, HQ, HV, L, gdn_device)
    ref = cudnn.ops.gated_delta_net_forward(*x, batch_invariant=True, initial_state=s0[None].clone())["output"]
    pool = torch.zeros(2, HV, D, D, device=gdn_device)
    pool[1] = s0
    slot = _i32([1], gdn_device)
    rows = [
        cudnn.ops.gated_delta_net_forward(*_cut(x, 0, 1), batch_invariant=True, initial_state=pool, state_indices=slot, prefix_lens=_i32([0], gdn_device))[
            "output"
        ]
    ]
    for p in range(1, L):
        rows.append(cudnn.ops.gated_delta_net_forward(*_cut(x, p, p + 1), batch_invariant=True, initial_state=pool, state_indices=slot)["output"])
    assert torch.equal(torch.cat(rows), ref)
