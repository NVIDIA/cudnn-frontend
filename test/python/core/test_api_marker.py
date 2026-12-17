# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The public-API marker: recorded stability, NVTX ranges, and the first marked ops."""

import inspect
import os
import subprocess
import sys

import pytest

from cudnn import _api
from cudnn._api import ApiInfo, api_info, cudnn_api, kernel_range, kernel_range_name

pytestmark = pytest.mark.L0


def sample(q, k, bias=None, *, scale=None):
    """Sample docstring."""
    return q, k, bias, scale


@pytest.fixture
def ranges(monkeypatch):
    events = []
    monkeypatch.setattr(_api, "enabled", True)
    monkeypatch.setattr(_api, "push", lambda name: events.append(("push", name)))
    monkeypatch.setattr(_api, "pop", lambda: events.append(("pop",)))
    return events


@pytest.mark.parametrize("enabled", [False, True])
def test_marker_keeps_the_function_and_records_stability(monkeypatch, enabled):
    monkeypatch.setattr(_api, "enabled", enabled)

    def fn(q, k, bias=None, *, scale=None):
        """Sample docstring."""
        return q, k, bias, scale

    marked = cudnn_api(stability="stable")(fn)
    assert (marked is fn) == (not enabled)
    assert api_info(marked) == ApiInfo("cudnn.ops.fn", "stable")
    assert (marked.__name__, marked.__qualname__, marked.__doc__, marked.__module__) == (fn.__name__, fn.__qualname__, fn.__doc__, fn.__module__)
    assert inspect.signature(marked) == inspect.signature(fn)
    assert marked(1, 2, scale=3) == (1, 2, None, 3)
    assert api_info(cudnn_api(stability="experimental", name="cudnn.ops.dsa.indexer_forward")(fn)).name == "cudnn.ops.dsa.indexer_forward"
    assert api_info(sample) is None


def test_unknown_stability_is_rejected():
    with pytest.raises(ValueError, match="stability"):
        cudnn_api(stability="beta")


def test_ranges_nest_and_close_on_error(ranges):
    @cudnn_api(stability="experimental")
    def op(fail=False):
        with kernel_range("op_fwd"):
            if fail:
                raise RuntimeError("launch failed")
        return 7

    assert op() == 7
    expected = [("push", "cudnn.ops.op"), ("push", "cudnn.kernel.op_fwd"), ("pop",), ("pop",)]
    assert ranges == expected
    with pytest.raises(RuntimeError, match="launch failed"):
        op(fail=True)
    assert ranges == expected * 2
    assert kernel_range_name("op_fwd") == "cudnn.kernel.op_fwd"


def test_ranges_off_cost_no_nvtx_call(monkeypatch):
    monkeypatch.setattr(_api, "enabled", False)
    monkeypatch.setattr(_api, "push", None)
    monkeypatch.setattr(_api, "bind", lambda: pytest.fail("looked for an NVTX binding while ranges are off"))
    assert cudnn_api(stability="experimental")(sample) is sample
    assert kernel_range_name("op_fwd") is None


@pytest.mark.parametrize("requested, attached, expected", [(None, False, False), (None, True, True), ("0", True, False), ("1", False, True)])
def test_ranges_follow_the_attached_tool_unless_overridden(requested, attached, expected):
    env = {key: value for key, value in os.environ.items() if key not in ("CUDNN_FRONTEND_NVTX", "NVTX_INJECTION64_PATH")}
    if requested is not None:
        env["CUDNN_FRONTEND_NVTX"] = requested
    if attached:
        env["NVTX_INJECTION64_PATH"] = "/nonexistent/tool.so"
    code = "import sys; from cudnn import _api; print(_api.enabled, 'torch' in sys.modules, 'jax' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert result.stdout.split() == [str(expected), "False", "False"]


def test_missing_nvtx_binding_never_fails_a_call(monkeypatch):
    monkeypatch.setattr(_api, "enabled", True)
    monkeypatch.setattr(_api, "push", None)
    monkeypatch.setattr(_api, "probed_torch", None)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setitem(sys.modules, "nvtx", None)
    marked = cudnn_api(stability="experimental")(sample)
    assert marked is not sample
    for _ in range(2):
        assert marked(1, 2) == (1, 2, None, None)
        with kernel_range("op_fwd"):
            pass
    assert _api.push is None


def test_binding_comes_from_torch_once_loaded(monkeypatch):
    torch = pytest.importorskip("torch")
    if not hasattr(torch._C, "_nvtx"):
        pytest.skip("this PyTorch build has no NVTX")
    monkeypatch.setattr(_api, "enabled", True)
    monkeypatch.setattr(_api, "push", None)
    monkeypatch.setattr(_api, "pop", None)
    monkeypatch.setattr(_api, "probed_torch", False)
    assert cudnn_api(stability="experimental")(sample)(1, 2) == (1, 2, None, None)
    assert _api.push is torch._C._nvtx.rangePushA


def test_jax_tracing_emits_no_api_range(ranges):
    jax = pytest.importorskip("jax")

    @cudnn_api(stability="experimental")
    def double_jax(x):
        return x * 2

    x = jax.numpy.ones(3)
    double_jax(x)
    assert ranges == [("push", "cudnn.ops.double_jax"), ("pop",)]
    ranges.clear()
    jitted = jax.jit(double_jax)
    jitted(x)
    jax.jit(lambda: double_jax(x))()
    jax.vmap(double_jax)(x)
    assert ranges == []


@pytest.mark.parametrize(
    "name, framework",
    [("sdpa_forward_jax", "jax"), ("sdpa_backward_jax", "jax"), ("gqa_attention_forward", "torch"), ("gqa_attention_backward", "torch")],
)
def test_first_marked_ops(name, framework):
    pytest.importorskip(framework)
    import cudnn

    assert api_info(getattr(cudnn.ops, name)) == ApiInfo("cudnn.ops." + name, "experimental")


def test_gqa_attention_marks_each_kernel_launch(ranges):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from cudnn._cake import loader
    from cudnn.sdpa.cake import api

    try:
        loader.check_toolkit(loader.device_arch(torch.cuda.current_device()), "GQA tests")
    except (RuntimeError, NotImplementedError) as error:
        pytest.skip(str(error))
    device = torch.device("cuda", torch.cuda.current_device())
    q = torch.randn((21, 4, 256), dtype=torch.bfloat16, device=device)
    k = torch.randn((17, 1, 256), dtype=torch.bfloat16, device=device)
    cu_q = torch.tensor([0, 7, 21], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, 11, 17], dtype=torch.int32, device=device)
    forward, backward = (cudnn_api(stability="experimental")(inspect.unwrap(fn)) for fn in (api.gqa_attention_forward, api.gqa_attention_backward))
    out, lse = forward(q, k, k, cu_q, cu_k)
    backward(q, k, k, out, lse, torch.ones_like(out), cu_q, cu_k)
    pushed = [event[1] for event in ranges if event[0] == "push"]
    assert pushed == [
        "cudnn.ops.gqa_attention_forward",
        "cudnn.kernel.gqa_attention_fwd",
        "cudnn.ops.gqa_attention_backward",
        "cudnn.kernel.gqa_attention_bwd_pre",
        "cudnn.kernel.gqa_attention_bwd_bf16",
        "cudnn.kernel.gqa_attention_bwd_post",
    ]
    assert len(ranges) == 2 * len(pushed)
