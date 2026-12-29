# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A frost SDPA forward plan compiled in one process is reloaded, not recompiled,
in the next -- and writes the same O. The template's key is its file + params
digest joined with the compile() call's arguments (compiled_cache.template_key)."""

import json
import os
import subprocess
import sys

import pytest

from cudnn.frost import compiled_cache as cc

from frost_test_utils import requires_blackwell, requires_dsl

pytestmark = [requires_blackwell, requires_dsl]

_CHILD = r"""
import hashlib, json, math, sys, torch, cudnn, cudnn.sdpa
from cudnn.frost import compiled_cache as cc
sys.path.insert(0, %(tests)r)
from frost_test_utils import select_engine, _SM
from frost_test_utils import half_engine_names
_ARCH = "sm107" if _SM == 107 else "sm100"
b, h, s, d, d_v = 2, 8, 256, %(d)d, %(d_v)d
torch.manual_seed(0)
mk = lambda e: torch.randn(b, s, h, e, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
q_gpu, k_gpu, v_gpu = mk(d), mk(d), mk(d_v)
o_gpu = torch.empty(b, s, h, d_v, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
q, k, v = g.tensor_like(q_gpu), g.tensor_like(k_gpu), g.tensor_like(v_gpu)
o, _ = g.sdpa(name="sdpa", q=q, k=k, v=v, generate_stats=False, attn_scale=1.0 / math.sqrt(d), use_causal_mask=True)
o.set_output(True).set_dim(o_gpu.shape).set_stride(o_gpu.stride())
g.validate(); g.build_operation_graph(); g.create_execution_plans([cudnn.heur_mode.A])
select_engine(g, half_engine_names(arch=_ARCH)); g.check_support(); g.build_plans()
ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
g.execute({q: q_gpu, k: k_gpu, v: v_gpu, o: o_gpu}, ws); torch.cuda.synchronize()
print(json.dumps({"stats": cc.stats(), "digest": hashlib.sha256(o_gpu.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()}))
"""


def _run(cache_dir, d=128, d_v=128):
    env = dict(os.environ, CUDNN_FRONTEND_COMPILED_CACHE=str(cache_dir))
    env.pop("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", None)
    child = _CHILD % {"tests": os.path.dirname(os.path.abspath(__file__)), "d": d, "d_v": d_v}
    out = subprocess.run([sys.executable, "-c", child], env=env, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.L0
def test_second_process_reloads_the_sdpa_forward_kernel(tmp_path):
    first = _run(tmp_path)
    assert first["stats"]["misses"] >= 1 and first["stats"]["hits"] == 0, first
    entries = list((tmp_path / cc._SCHEMA).glob("*/*/entry.json"))
    assert entries, "no entry committed"
    record = json.loads(entries[0].read_text())
    # the first plan rides the prefill body or the dense decode tile (issue #1518); either is a frost forward template
    assert record["symbol"] in ("frost_sdpa_fwd", "frost_sdpa_fwd_decode") and "|compile|" in record["key"], record
    # the compile() arguments are part of the key: the layout kind and the head-dim envelope
    # (shapes and strides are runtime arguments of the explicit pointer entry, not keys)
    assert "('d_qk', 128)" in record["key"] and "('lse_kind', 'dense')" in record["key"], record["key"]

    second = _run(tmp_path)
    assert second["stats"]["misses"] == 0 and second["stats"]["hits"] >= 1, second
    assert second["digest"] == first["digest"], "the reloaded kernel must write exactly what the compiled one did"


def _tiers(cache_dir):
    return {json.loads(m.read_text()).get("tier") for m in cache_dir.rglob("manifest.json")}


@pytest.mark.L1
@pytest.mark.parametrize("d, d_v", [(64, 64), (128, 128), (192, 128), (256, 256), (512, 512)])
def test_forward_kernels_compile_portable_entries(tmp_path, d, d_v):
    # A compiled-kernel bundle ships only portable entries; a device-pinned one recompiles on every other part.
    _run(tmp_path, d, d_v)
    assert _tiers(tmp_path) == {"portable"}


@pytest.mark.L0
def test_metadata_helpers_compile_portable_entries(monkeypatch, tmp_path):
    import torch
    from cudnn.sdpa.fwd.kernels import forward_metadata, packed_lse, varlen_metadata

    from cudnn.frost import pdl

    monkeypatch.setattr(cc, "_dir_override", tmp_path)
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "0")
    monkeypatch.delenv("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", raising=False)
    # An earlier test in this worker that read both PDL policies turns persistence off (pdl.cache_tag).
    monkeypatch.setattr(pdl, "_SEEN", set())
    device = torch.cuda.current_device()
    arch = "sm_%d%d" % torch.cuda.get_device_capability(device)
    forward_metadata.compile_metadata.__wrapped__(("torch.int32", "torch.int32", None), device, arch)
    varlen_metadata.compile_metadata.__wrapped__("torch.int32", "torch.int32", 1, 1, device, arch)
    packed_lse.compile_packed_lse.__wrapped__("torch.int32", device, arch)
    assert len(list(tmp_path.rglob("entry.json"))) == 3
    assert _tiers(tmp_path) == {"portable"}
