# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A backend plan refuses a runtime attn_scale it cannot serve with the ValueError a FROST plan raises for it."""

import pytest
import torch

import cudnn
from cudnn.engines.engine_ids import is_python_engine
from sdpa.fp16 import BACKEND_REJECTS_NONPOSITIVE_SCALE

B, H, S, D = 1, 2, 128, 64
BAD_PARAM = "cudnnBackendExecute failed with message: , and code: CUDNN_STATUS_BAD_PARAM"


def _graph():
    """A causal BF16 forward with a pass-by-value attn_scale, its plans built; the variant pack less the scale."""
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


@pytest.mark.L0
def test_backend_bad_param_on_a_nonpositive_runtime_scale_is_the_frost_refusal(monkeypatch):
    g, pack, scale, backend = _graph()

    def bad_param(*args, **kwargs):
        raise RuntimeError(BAD_PARAM)

    monkeypatch.setattr(g, "_execute_backend", bad_param)
    for value in (-0.125, 0.0):
        with pytest.raises(ValueError, match="needs a positive attn_scale") as caught:
            _run(g, pack, scale, torch.full((1, 1, 1, 1), value), backend[0])
        assert isinstance(caught.value.__cause__, RuntimeError)
    with pytest.raises(ValueError, match="finite"):
        _run(g, pack, scale, torch.full((1, 1, 1, 1), float("inf")), backend[0])
    # A served scale, or a scale the refusal cannot read, keeps the backend's own error.
    for value in (torch.full((1, 1, 1, 1), 0.125), torch.full((1, 1, 1, 1), -0.125, device="cuda")):
        with pytest.raises(RuntimeError, match="BAD_PARAM"):
            _run(g, pack, scale, value, backend[0])


@pytest.mark.L0
@pytest.mark.skipif(
    BACKEND_REJECTS_NONPOSITIVE_SCALE is None or cudnn.backend_version() < BACKEND_REJECTS_NONPOSITIVE_SCALE,
    reason="the backend's scale-folding engines accept attn_scale <= 0 below this version (NVBug 7197634)",
)
@pytest.mark.parametrize("value", [-0.125, 0.0])
def test_every_backend_plan_serves_or_refuses_a_nonpositive_runtime_scale(value):
    g, pack, scale, backend = _graph()
    for index in backend:
        try:
            _run(g, pack, scale, torch.full((1, 1, 1, 1), value), index)
        except ValueError as e:
            assert "needs a positive attn_scale" in str(e), f"plan {index}: {e}"
        torch.cuda.synchronize()
