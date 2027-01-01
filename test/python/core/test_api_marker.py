# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The public-API marker: recorded stability, NVTX ranges, and the first marked ops."""

import inspect
import os
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from cudnn import _api, ops
from cudnn._api import ApiInfo, api_info, cudnn_api, kernel_range

pytestmark = pytest.mark.L0


def unmarked():
    def sample(q, k, bias=None, *, scale=None):
        """Sample docstring."""
        return q, k, bias, scale

    return sample


@pytest.fixture
def ranges(monkeypatch):
    events = []
    monkeypatch.setattr(_api, "enabled", True)
    monkeypatch.setattr(_api, "push", lambda name: events.append(("push", name)))
    monkeypatch.setattr(_api, "pop", lambda: events.append(("pop",)))
    return events


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("enabled", [False, True])
def test_marker_keeps_the_function_and_records_stability(monkeypatch, enabled):
    monkeypatch.setattr(_api, "enabled", enabled)
    fn = unmarked()
    marked = cudnn_api(stability="stable")(fn)
    assert (marked is fn) == (not enabled)
    assert api_info(marked) == ApiInfo("cudnn.ops.sample", "stable")
    assert (marked.__name__, marked.__qualname__, marked.__doc__, marked.__module__) == (fn.__name__, fn.__qualname__, fn.__doc__, fn.__module__)
    assert inspect.signature(marked) == inspect.signature(fn)
    assert marked(1, 2, scale=3) == (1, 2, None, 3)
    assert api_info(cudnn_api(stability="experimental", name="cudnn.ops.dsa.indexer_forward")(fn)).name == "cudnn.ops.dsa.indexer_forward"
    assert api_info(unmarked()) is None


@pytest.mark.cpu_only_test
def test_unknown_stability_is_rejected():
    with pytest.raises(ValueError, match="stability"):
        cudnn_api(stability="beta")


@pytest.mark.cpu_only_test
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


@pytest.mark.cpu_only_test
def test_ranges_off_cost_no_nvtx_call(monkeypatch):
    monkeypatch.setattr(_api, "enabled", False)
    monkeypatch.setattr(_api, "push", None)
    monkeypatch.setattr(_api, "bind", lambda: pytest.fail("looked for an NVTX binding while ranges are off"))
    sample = unmarked()
    assert cudnn_api(stability="experimental")(sample) is sample


@pytest.mark.cpu_only_test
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


def torch_stub(has_nvtx):
    torch, binding = ModuleType("torch"), ModuleType("torch._C")
    if has_nvtx:
        binding._nvtx = SimpleNamespace(rangePushA=lambda name: None, rangePop=lambda: None)
    torch._C = binding
    return {"torch": torch, "torch._C": binding}


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "nvtx, torch, source",
    [(True, None, "nvtx"), (True, True, "nvtx"), (True, False, "nvtx"), (False, True, "torch"), (False, False, None), (False, None, None)],
)
def test_binding_is_nvtx_then_torch_and_its_absence_never_fails_a_call(monkeypatch, nvtx, torch, source):
    package = SimpleNamespace(push_range=lambda name: None, pop_range=lambda: None)
    monkeypatch.setitem(sys.modules, "nvtx", package if nvtx else None)
    for name in ("torch", "torch._C", "torch._C._nvtx"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    for name, module in ({} if torch is None else torch_stub(torch)).items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(_api, "enabled", True)
    for name in ("push", "pop", "probed_torch"):
        monkeypatch.setattr(_api, name, None)
    marked = cudnn_api(stability="experimental")(unmarked())
    for _ in range(2):
        assert marked(1, 2) == (1, 2, None, None)
        with kernel_range("op_fwd"):
            pass
    expected = {"nvtx": package.push_range, "torch": sys.modules["torch._C"]._nvtx.rangePushA if source == "torch" else None, None: None}[source]
    assert _api.push is expected


@pytest.mark.cpu_only_test
def test_jax_tracing_emits_no_api_range(ranges):
    jax = pytest.importorskip("jax")
    np = pytest.importorskip("numpy")

    @cudnn_api(stability="experimental")
    def double_jax(x):
        return x * 2

    x = np.ones(3, np.float32)
    double_jax(x)
    assert ranges == [("push", "cudnn.ops.double_jax"), ("pop",)]
    ranges.clear()
    for traced in (double_jax, jax.jit(double_jax), jax.vmap(double_jax), jax.grad(lambda value: double_jax(value).sum())):
        jax.make_jaxpr(traced)(x)
    assert ranges == []


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "name, framework",
    [
        ("sdpa_forward_jax", "jax"),
        ("sdpa_backward_jax", "jax"),
        ("gqa_attention_forward", "torch"),
        ("gqa_attention_backward", "torch"),
        ("sparse_mla_forward", "torch"),
        ("rmsnorm_rht_nvfp4_quantize_forward", "torch"),
        ("swiglu_nvfp4_quantize_forward", "torch"),
        ("swiglu_nvfp4_quantize_backward", "torch"),
        ("nvfp4_adamw_step_forward", "torch"),
        ("grouped_gemm_forward", "torch"),
        ("grouped_gemm_glu_forward", "torch"),
    ],
)
def test_first_marked_ops(name, framework):
    pytest.importorskip(framework)
    assert api_info(getattr(ops, name)) == ApiInfo("cudnn.ops." + name, "experimental")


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
