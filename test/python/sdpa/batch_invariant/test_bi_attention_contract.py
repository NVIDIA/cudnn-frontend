# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the six batch-invariant attention functions promise besides the numbers: their exports, the light import, the DSL and
device gates before any kernel module loads, and the inputs the class refuses (raised at the plan or before the launch, with
nothing compiled or launched)."""

import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import cudnn
from cudnn.sdpa.batch_invariant import BatchInvariantUnsupportedError, api

from attention_problem import Problem

pytestmark = pytest.mark.L0

_OPS = ("decode_paged", "prefill_paged", "prefill_ragged")
_TEST_ROOT = Path(__file__).resolve().parents[2]


def _child(code: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(_TEST_ROOT), os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(_TEST_ROOT))


def test_ops_exports_are_the_api_functions():
    for op in _OPS:
        for suffix in ("plan", "forward"):
            name = f"{op}_{suffix}"
            entry = getattr(cudnn.ops, name)
            assert inspect.isfunction(entry) and entry is getattr(api, name), name
            assert entry.__doc__ and entry.__doc__.strip(), f"{name} has no docstring"


def test_package_import_loads_no_kernel_module():
    run = _child(
        "import sys\n"
        "import cudnn.sdpa.batch_invariant as bi\n"
        "assert callable(bi.decode_paged_plan)\n"
        "loaded = [m for m in sys.modules if m.startswith('cutlass') or m.startswith('cudnn.sdpa.batch_invariant.engine')]\n"
        "assert not loaded, loaded\n"
    )
    assert run.returncode == 0, run.stderr


def test_old_dsl_is_declined_before_any_kernel_module(bi_device):
    run = _child(
        "import sys\n"
        "import torch\n"
        "from cudnn.frost import buffers\n"
        "buffers._DSL_STATE = (True, ('nvidia-cutlass-dsl', '4.6.2'))\n"
        "import cudnn\n"
        "ptr = torch.tensor([0, 1], dtype=torch.int32)\n"
        "try:\n"
        "    cudnn.ops.decode_paged_plan(ptr, torch.zeros(1, dtype=torch.int32), torch.ones(1, dtype=torch.int32),\n"
        "                                num_qo_heads=8, num_kv_heads=2, head_dim=128, page_size=16)\n"
        "except ImportError as e:\n"
        "    assert '4.8.0' in str(e) and '4.6.2' in str(e), str(e)\n"
        "else:\n"
        "    raise AssertionError('a DSL below the floor was accepted')\n"
        "assert 'cudnn.sdpa.batch_invariant.engine' not in sys.modules\n"
        "assert not any(m.startswith('cudnn.sdpa.batch_invariant.blocks') for m in sys.modules)\n"
    )
    assert run.returncode == 0, run.stderr


def test_unsupported_architecture_is_declined(monkeypatch):
    from cudnn.sdpa.batch_invariant import support

    support._check_device_cached.cache_clear()
    monkeypatch.setattr(support, "compute_capability", lambda device: (9, 0))
    try:
        with pytest.raises(NotImplementedError, match="SM90"):
            support.check_device(torch.device("cuda", 0), "attention.bf16")
    finally:
        support._check_device_cached.cache_clear()
    with pytest.raises(ValueError, match="CUDA device"):
        support.check_device(torch.device("cpu"), "attention.bf16")


def _paged(pr: Problem, **kw):
    return cudnn.ops.prefill_paged_plan(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        num_qo_heads=kw.pop("num_qo_heads", pr.Hq),
        num_kv_heads=kw.pop("num_kv_heads", pr.Hkv),
        head_dim=kw.pop("head_dim", pr.D),
        page_size=kw.pop("page_size", pr.page),
        **kw,
    )


@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(head_dim=96), "head_dim 96"),
        (dict(num_qo_heads=6, num_kv_heads=4), "query heads"),
        (dict(page_size=24), "page_size 24"),
        (dict(causal=False, window_left=16), "window_left 16 with causal=False"),
        (dict(kv_data_type=torch.float16), "kv_data_type"),
        (dict(use_token_head_sf=True), "use_token_head_sf"),
        (dict(v_sf_swizzled=True), "v_sf_swizzled"),
        (dict(sm_scale=-1.0), "sm_scale"),
        (dict(window_left=-2), "window_left -2"),
    ],
    ids=["head_dim", "gqa", "page_size", "noncausal_window", "kv_dtype", "token_head_bf16", "v_sf_bf16", "sm_scale", "window"],
)
def test_plan_refuses_what_the_class_does_not_cover(bi_device, kw, match):
    pr = Problem([3, 5], [20, 9], D=128)
    with pytest.raises(BatchInvariantUnsupportedError, match=match):
        _paged(pr, **kw)


def test_plan_refuses_requests_outside_their_class(bi_device):
    pr = Problem([3, 12], [20, 9])  # request 1 has more query tokens than keys
    with pytest.raises(BatchInvariantUnsupportedError, match="request 1 with 12 query tokens over 9 keys"):
        _paged(pr)
    mask = torch.ones(sum(q * k for q, k in zip([3, 5], [20, 9])), dtype=torch.bool)
    pr = Problem([3, 5], [20, 9], kv_dtype=torch.float8_e4m3fn)
    with pytest.raises(BatchInvariantUnsupportedError, match="custom mask"):
        _paged(pr, kv_data_type=torch.float8_e4m3fn, custom_mask=mask)
    pr = Problem([3, 5], [20, 9])
    with pytest.raises(BatchInvariantUnsupportedError, match="has_sinks=True with a custom mask"):
        _paged(pr, custom_mask=mask, has_sinks=True)
    with pytest.raises(BatchInvariantUnsupportedError, match="custom_mask"):
        _paged(pr, custom_mask=mask[:-1])


def test_graph_buffers_and_replan_are_checked(bi_device):
    pr = Problem([1, 1], [20, 9])
    buf = torch.zeros(8, dtype=torch.int32, device=bi_device)
    with pytest.raises(ValueError, match="need cuda_graph=True"):
        cudnn.ops.decode_paged_plan(pr.kv_indptr, pr.kv_indices, pr.kv_last, num_qo_heads=8, num_kv_heads=2, head_dim=128, page_size=16, kv_indptr_buffer=buf)
    with pytest.raises(ValueError, match="needs kv_indptr_buffer"):
        cudnn.ops.decode_paged_plan(pr.kv_indptr, pr.kv_indices, pr.kv_last, num_qo_heads=8, num_kv_heads=2, head_dim=128, page_size=16, cuda_graph=True)
    with pytest.raises(ValueError, match="needs qo_indptr_buffer"):
        _paged(pr, cuda_graph=True, kv_indptr_buffer=buf, kv_indices_buffer=buf, kv_last_page_len_buffer=buf[:2])
    plan = _paged(pr)
    with pytest.raises(RuntimeError, match="cuda_graph=True"):
        plan.replan(qo_indptr=pr.qo_indptr, kv_indptr=pr.kv_indptr, kv_indices=pr.kv_indices, kv_last_page_len=pr.kv_last)
    with pytest.raises(TypeError, match="head_dim must be an int"):
        _paged(pr, head_dim=128.0)


def test_forward_refuses_before_any_launch(bi_device, monkeypatch):
    from cudnn.sdpa.batch_invariant import engine

    def no_launch(*args, **kwargs):
        raise AssertionError("a refused forward reached the launch")

    monkeypatch.setattr(engine, "_run_attention_validated", no_launch)
    pr = Problem([3, 5], [20, 9])
    plan = _paged(pr, has_sinks=False)
    k, v = pr.cache()
    sinks = torch.zeros(pr.Hq, device=bi_device)
    with pytest.raises(ValueError, match="built by prefill_paged_plan"):
        cudnn.ops.decode_paged_forward(pr.q, k, v, plan)
    with pytest.raises(TypeError, match="plan must come from"):
        cudnn.ops.prefill_paged_forward(pr.q, k, v, object())
    with pytest.raises(BatchInvariantUnsupportedError, match="dtypes"):
        cudnn.ops.prefill_paged_forward(pr.q.half(), k, v, plan)
    with pytest.raises(BatchInvariantUnsupportedError, match="k_scale=2.0"):
        cudnn.ops.prefill_paged_forward(pr.q, k, v, plan, k_scale=2.0)
    with pytest.raises(BatchInvariantUnsupportedError, match="sinks"):
        cudnn.ops.prefill_paged_forward(pr.q, k, v, plan, sinks=sinks)
    with pytest.raises(BatchInvariantUnsupportedError, match="lse_base"):
        cudnn.ops.prefill_paged_forward(pr.q, k, v, plan, return_lse=True, lse_base="log10")
    with pytest.raises(BatchInvariantUnsupportedError, match="query rows"):
        cudnn.ops.prefill_paged_forward(pr.q[:-1], k, v, plan)
    with pytest.raises(BatchInvariantUnsupportedError, match="kv_cache_sf"):
        cudnn.ops.prefill_paged_forward(pr.q, k, v, plan, kv_cache_sf=(k, v))
    with pytest.raises(BatchInvariantUnsupportedError, match="pages"):
        cudnn.ops.prefill_paged_forward(pr.q, k[:2], v[:2], plan)
    out = torch.empty_like(pr.q)
    with pytest.raises(BatchInvariantUnsupportedError, match="aliases the KV cache"):
        cudnn.ops.prefill_paged_forward(pr.q, k, v, plan, out=k.view(-1)[: out.numel()].view_as(out))


def test_eager_workspace_is_sized_for_the_batch(bi_device):
    from cudnn.sdpa.batch_invariant import engine

    # few long requests: the planner splits their KV range over CTAs, whose partials need workspace
    pr = Problem([1] * 4, [4000, 30, 2200, 7])
    kw = dict(num_qo_heads=8, num_kv_heads=2, head_dim=128, page_size=16)
    need = engine.workspace_bytes(torch.arange(5, dtype=torch.int32), pr.kv_indptr, pr.kv_last, 8, 2, 128, 16, device=bi_device, null_requests=True)
    assert need > 0
    plan = cudnn.ops.decode_paged_plan(pr.kv_indptr, pr.kv_indices, pr.kv_last, **kw)
    assert plan.workspace.device == bi_device and plan.workspace.numel() == need
    given = torch.empty(64 << 20, dtype=torch.uint8, device=bi_device)
    plan = cudnn.ops.decode_paged_plan(pr.kv_indptr, pr.kv_indices, pr.kv_last, workspace=given, **kw)
    assert plan.workspace is given and not plan.cuda_graph and plan.device == bi_device
    # a caller's workspace too small for the split partials plans unsplit units in it
    tiny = torch.empty(16, dtype=torch.uint8, device=bi_device)
    plan = cudnn.ops.decode_paged_plan(pr.kv_indptr, pr.kv_indices, pr.kv_last, workspace=tiny, **kw)
    assert plan.workspace is tiny and plan._delegate._config.split_policy == "fused"
