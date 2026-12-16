# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A backend plan refuses a runtime attn_scale it cannot serve with the ValueError a FROST plan raises for it."""

import ctypes

import pytest
import torch

import cudnn
import cudnn.sdpa.graph_analyzer as ga
from cudnn.engines.engine_ids import is_python_engine
from sdpa.fp16 import SCALE_FOLDING_NAN_ENGINES, SCALE_FOLDING_NAN_FIXED_IN

B, H, S, D = 1, 2, 128, 64
# The text plans.h gives a backend execute refusing the scale.
EXECUTE_REFUSES_SCALE = (
    "execute(handle, plan->get_raw_desc(), variant_pack_descriptor.get_ptr()) failed with message: SDPA requires a finite, positive attention scale "
    "at: !is_supported_sdpa_logit_multiplier(*static_cast<const float*>(ptr)), and code: CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND"
)


def _graph():
    """A causal BF16 forward with a pass-by-value attn_scale, every plan built; the variant pack less the scale."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    o = torch.empty_like(q)
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tq, tk, tv = (g.tensor_like(t, name=n) for t, n in zip((q, k, v), "qkv"))
    scale = g.tensor(name="attn_scale", dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
    out, _ = g.sdpa(q=tq, k=tk, v=tv, attn_scale=scale, generate_stats=False, use_causal_mask=True)
    out.set_output(True).set_dim(list(o.shape)).set_stride(list(o.stride()))
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    g.check_support()
    g.build_plans(cudnn.build_plan_policy.ALL)
    backend = [i for i in range(g.get_execution_plan_count()) if not is_python_engine(g.get_engine_and_knobs_at_index(i)[0])]
    if not backend:
        pytest.skip("no backend plan serves the graph")
    return g, {tq: q, tk: k, tv: v, out: o}, scale, backend


def _run(g, pack, scale, value, index):
    ws = torch.empty(g.get_workspace_size_plan_at_index(index), device="cuda", dtype=torch.uint8)
    g.execute_plan_at_index({**pack, scale: value}, ws, index=index)


class _ExecuteFails:
    """The lowered graph with every backend execute entry point raising ``message``."""

    def __init__(self, lowered, message):
        self._lowered, self._message = lowered, message

    def __getattr__(self, name):
        if name.startswith("_execute"):

            def fail(*args, **kwargs):
                raise RuntimeError(self._message)

            return fail
        return getattr(self._lowered, name)


def _host(value):
    return torch.full((1, 1, 1, 1), value, dtype=torch.float32)


@pytest.mark.L0
def test_backend_execute_rejecting_the_runtime_scale_is_the_frost_refusal(monkeypatch):
    g, pack, scale, backend = _graph()
    index = backend[0]
    monkeypatch.setattr(g, "_lowered_graph", _ExecuteFails(g._lowered_graph, EXECUTE_REFUSES_SCALE))

    # Translation is off until the backend version that rejects the scale is known.
    monkeypatch.setattr(ga, "BACKEND_REJECTS_NONPOSITIVE_SCALE", None)
    with pytest.raises(RuntimeError, match="BAD_PARAM"):
        _run(g, pack, scale, _host(-0.125), index)

    monkeypatch.setattr(ga, "BACKEND_REJECTS_NONPOSITIVE_SCALE", cudnn.backend_version())
    for value in (-0.125, 0.0):
        with pytest.raises(ValueError, match="needs a positive attn_scale") as caught:
            _run(g, pack, scale, _host(value), index)
        assert isinstance(caught.value.__cause__, RuntimeError)
    with pytest.raises(ValueError, match="finite"):
        _run(g, pack, scale, _host(float("inf")), index)

    # A served scale, or a binding not known to be host FP32 storage, keeps the backend's own error: the frontend
    # never dereferences an address that may name device memory.
    host = _host(-0.125)
    for value in (_host(0.125), _host(-0.125).cuda(), host.data_ptr()):
        with pytest.raises(RuntimeError, match="BAD_PARAM"):
            _run(g, pack, scale, value, index)
    assert ctypes.c_float.from_address(host.data_ptr()).value == -0.125

    class TorchLike:
        # A host buffer that looks like a CPU float32 tensor but is not one.
        shape, dtype, device = host.shape, host.dtype, host.device

        def data_ptr(self):
            return host.data_ptr()

    assert ga._host_fp32_value(TorchLike()) is None


@pytest.mark.L0
@pytest.mark.parametrize(
    "message",
    [
        "create_variant_pack failed, and code: CUDNN_STATUS_BAD_PARAM",
        "detail::finalize(variant_pack_descriptor.get_ptr()) failed with message: , and code: CUDNN_STATUS_BAD_PARAM",
        "execute(handle, plan->get_raw_desc(), variant_pack_descriptor.get_ptr()) failed with message: , and code: CUDNN_STATUS_BAD_PARAM",
    ],
    ids=["variant_pack", "finalize", "other_execute"],
)
def test_other_backend_failures_keep_their_error(monkeypatch, message):
    g, pack, scale, backend = _graph()
    monkeypatch.setattr(ga, "BACKEND_REJECTS_NONPOSITIVE_SCALE", cudnn.backend_version())
    monkeypatch.setattr(g, "_lowered_graph", _ExecuteFails(g._lowered_graph, message))
    with pytest.raises(RuntimeError) as caught:
        _run(g, pack, scale, _host(-0.125), backend[0])
    assert str(caught.value) == message


@pytest.mark.L0
@pytest.mark.skipif(
    ga.BACKEND_REJECTS_NONPOSITIVE_SCALE is None or cudnn.backend_version() < ga.BACKEND_REJECTS_NONPOSITIVE_SCALE,
    reason="below this backend version the scale-folding engines do not reject attn_scale <= 0",
)
@pytest.mark.parametrize("value", [-0.125, 0.0])
def test_every_backend_plan_serves_or_refuses_a_nonpositive_runtime_scale(value):
    g, pack, scale, backend = _graph()
    q, k, v, o = pack.values()
    logits = (q.float() @ k.float().transpose(-1, -2)) * value
    logits = logits.masked_fill(torch.ones(S, S, dtype=torch.bool, device="cuda").triu(1), float("-inf"))
    ref = logits.softmax(-1) @ v.float()
    refused, wrong = [], []
    for index in backend:
        o.fill_(float("nan"))
        try:
            _run(g, pack, scale, _host(value), index)
        except ValueError as e:
            assert "needs a positive attn_scale" in str(e), f"plan {index}: {e}"
            assert str(e.__cause__).startswith(ga.BACKEND_SCALE_REFUSAL_PREFIX), f"plan {index}: {e.__cause__}"
            refused.append(index)
            continue
        torch.cuda.synchronize()
        err = (o.float() - ref).abs().max().item()
        if not (torch.isfinite(o).all() and err <= 0.02 * ref.abs().max().item() + 2e-3):
            wrong.append((index, g.get_engine_and_knobs_at_index(index)[0], torch.isnan(o).any().item(), err))
    # TEMPORARY: every 9.30.0 build reports one version, and the earlier ones still compute NaN for this scale on the
    # scale-folding engines. Anything else that mis-serves fails.
    old_nan = [w for w in wrong if w[1] in SCALE_FOLDING_NAN_ENGINES and w[2]]
    if wrong and not refused and old_nan == wrong and cudnn.backend_version() < SCALE_FOLDING_NAN_FIXED_IN:
        pytest.xfail(f"this backend predates the refusal: plans {wrong} return NaN for attn_scale = {value}")
    assert not wrong, f"plans mis-serve attn_scale = {value} (index, engine, NaN, max error): {wrong}"
