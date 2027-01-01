# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persistent cache coverage for the CuTe DSA sparse attention plans."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.L0


@pytest.mark.cpu_only_test
def test_dsa_qcluster_cache_separates_stages_and_devices(monkeypatch):
    """Several stages use the same kernel class with different launch policies."""
    import torch
    from cudnn.deepseek_sparse_attention.sparse_attention_backward import _qcluster_sm100 as cluster
    from cudnn.frost import compiled_cache

    calls = []

    def capture(kernel, *args, symbol, cache_key, options):
        calls.append((symbol, cache_key))
        return object()

    monkeypatch.setattr(compiled_cache, "compile_cached", capture)
    monkeypatch.setattr(cluster, "compile_options", lambda: "--enable-tvm-ffi --gpu-arch sm_100a")
    compile_stages = cluster._compile_artifacts
    compile_stages.cache_clear()
    try:
        args = ((10, 0), 16, 576, 512, True)
        first = compile_stages(0, *args)
        assert compile_stages(0, *args) is first
        second = compile_stages(1, *args)
        assert all(a is not b for a, b in zip(first, second))
        assert len(calls) == 10 and len(set(calls[:5])) == 5
        assert calls[:5] == calls[5:]
        compile_stages(0, *args, torch.float32)
        assert calls[10] == calls[0]  # transform has no dKV argument
        assert all(a != b for a, b in zip(calls[1:5], calls[11:]))
    finally:
        compile_stages.cache_clear()


@pytest.mark.cpu_only_test
def test_dsa_sm90_backward_disk_keys_follow_the_stage_contract(monkeypatch):
    """Device-local caches may share disk entries across ordinals and sequence extents."""
    import torch
    from cudnn.deepseek_sparse_attention.sparse_attention_backward import _interface_sm90 as interface
    from cudnn.frost import compiled_cache

    calls = {}

    def capture(kernel, *args, symbol, cache_key, options):
        assert "--gpu-arch sm_90a" in options
        calls[symbol] = cache_key
        return object()

    monkeypatch.setattr(compiled_cache, "compile_cached", capture)
    for suffix in ("", "_pre", "_dsink", "_relay_masks", "_post"):
        monkeypatch.setattr(interface.flash_attn_bwd_sm90, "compile_cache" + suffix, {})

    def build(device, sq, skv, lengths=True):
        q = SimpleNamespace(device=torch.device("cuda", device), dtype=torch.bfloat16, shape=(sq, 64, 512))
        kv = SimpleNamespace(shape=(skv, 512))
        indices = SimpleNamespace(shape=(sq, 64))
        return interface.compile_sparse_attention_backward_sm90(q, kv, indices, q.dtype, lengths, False, True, 16, "records", 1)

    first = build(0, 8, 256)
    original = calls.copy()
    assert len(original) == 5
    calls.clear()
    rebound = build(0, 160, 320)
    assert not calls and rebound.main is first.main
    assert rebound.num_relay_waves != first.num_relay_waves
    second = build(1, 160, 320)
    assert calls == original and second.main is not first.main
    calls.clear()
    build(1, 160, 320, lengths=False)
    assert set(calls) == {"dsa_bwd_sm90_main", "dsa_bwd_sm90_relay_masks"}
    assert all(key != original[name] for name, key in calls.items())


def _step(*, warm):
    import torch
    import cutlass.cute as cute
    import cudnn
    from cudnn.frost import compiled_cache as cc

    torch.manual_seed(421)
    sq, skv, heads, dim, topk = 8, 256, 64, 512, 64
    q = torch.randn(sq, heads, dim, device="cuda", dtype=torch.bfloat16) / 10
    kv = torch.randn(skv, dim, device="cuda", dtype=q.dtype) / 10
    sink = torch.randn(heads, device="cuda", dtype=torch.float32)
    indices = torch.arange(sq * topk, device="cuda", dtype=torch.int32).view(sq, topk) % skv
    lengths = torch.arange(topk - sq, topk, device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)
    dout = torch.randn_like(out)
    lse = torch.empty(sq, heads, device="cuda", dtype=torch.float32)
    max_logits = torch.empty_like(lse)
    dq, dkv, ds = torch.empty_like(q), torch.empty_like(kv), torch.empty_like(sink)
    fwd = cudnn.DSA.SparseAttentionForward(q, kv, indices, sink, lengths)
    inputs = (q, kv, out, dout, lse, sink, indices)
    bwd = cudnn.DSA.SparseAttentionBackward(*inputs, sample_topk_length=lengths, deterministic=True)
    for plan in (fwd, bwd):
        assert plan.check_support()
        plan.compile()
    workspace = torch.empty(bwd.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda")
    with cc.refuse_compiles(), patch.object(cute, "compile", side_effect=AssertionError("JIT during first execute")):
        fwd.execute(q, kv, indices, attn_sink=sink, topk_length=lengths, out=out, max_logits=max_logits, lse=lse)
        bwd.execute(*inputs, dq, dkv, topk_length=lengths, d_sink=ds, workspace=workspace)
    if warm:
        # Removing the optional lengths changes the host signature. A fresh
        # process must refuse a miss instead of accepting the wrong object.
        other = cudnn.DSA.SparseAttentionForward(q, kv, indices, sink)
        assert other.check_support()
        with pytest.raises(cc.CompileRefused, match="dsa_fwd_"):
            other.compile()
    results = (out, lse, max_logits, dq, dkv, ds)
    assert all(torch.isfinite(t).all() for t in results)
    return [hashlib.sha256(t.cpu().view(torch.uint8).numpy().tobytes()).hexdigest() for t in results]


def _child(phase, result, module):
    import torch
    import cudnn
    import cutlass.cute as cute
    from cudnn.frost import compiled_cache as cc

    assert Path(cudnn.__file__).resolve() == Path(module)
    torch.cuda.set_device(int(os.environ["DSA_TEST_DEVICE"]))
    if phase == "bundle":
        cc.add_lookup_root(cc.get_cache_dir())
        cc.set_cache_dir(Path(result).parent / "empty-cache")
    cc.reset_stats()
    if phase == "cold":
        digests = _step(warm=False)
        assert cc.stats()["misses"] >= 2, cc.stats()
    else:
        with cc.refuse_compiles(), patch.object(cute, "compile", side_effect=AssertionError("JIT in fresh process")):
            digests = _step(warm=True)
        stats = cc.stats()
        assert stats["misses"] == stats["bypassed"] == stats["memo_hits"] == 0, stats
        if phase == "bundle":
            assert stats["lookup_hits"] >= 2 and stats["hits"] == 0, stats
            assert not any(cc.get_cache_dir().rglob("entry.json"))
        else:
            assert stats["hits"] >= 2 and stats["lookup_hits"] == 0, stats
    Path(result).write_text(json.dumps(digests))


def test_dsa_forward_backward_reload_in_fresh_process(tmp_path):
    """Fresh interpreters must reproduce a deterministic step from disk and from a read-only bundle."""
    import torch
    import cudnn

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (10, 3), (10, 7)):
        pytest.skip("requires an SM90 or SM100-family DSA device")
    if torch.cuda.get_device_capability() == (9, 0):
        from cudnn.deepseek_sparse_attention.sparse_attention_forward._support_sm90 import sm90_dsa_cutedsl_requirement_error
        from cudnn.deepseek_sparse_attention.sparse_attention_backward._sm90_relay import sm90_deterministic_relay_requirement_error

        reason = sm90_dsa_cutedsl_requirement_error() or sm90_deterministic_relay_requirement_error()
        if reason:
            pytest.skip(reason)

    module = Path(cudnn.__file__).resolve()
    cache = tmp_path / "compiled"
    env = dict(
        os.environ,
        CUDNN_FRONTEND_COMPILED_CACHE=str(cache),
        CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO="0",
        DSA_TEST_DEVICE=str(torch.cuda.current_device()),
        PYTHONPATH=os.pathsep.join([str(module.parent.parent), os.environ.get("PYTHONPATH", "")]),
    )
    env.pop("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", None)
    for phase in ("cold", "warm", "bundle"):
        result = tmp_path / phase
        subprocess.run([sys.executable, str(Path(__file__).resolve()), phase, str(result), str(module)], env=env, cwd=tmp_path, check=True)
        if phase != "cold":
            assert result.read_bytes() == (tmp_path / "cold").read_bytes()
    symbols = {json.loads(path.read_text())["symbol"] for path in cache.rglob("entry.json")}
    if torch.cuda.get_device_capability() == (9, 0):
        assert {"dsa_fwd_sm90", "dsa_bwd_sm90_pre", "dsa_bwd_sm90_dsink", "dsa_bwd_sm90_relay_masks", "dsa_bwd_sm90_main", "dsa_bwd_sm90_post"} <= symbols
    else:
        assert {"dsa_fwd_sm100", "dsa_bwd_sm100_prepared"} <= symbols


if __name__ == "__main__":
    _child(*sys.argv[1:])
