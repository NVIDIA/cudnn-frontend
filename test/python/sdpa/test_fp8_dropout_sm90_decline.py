# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 per-tensor FP8 SDPA with dropout, forward and backward, is declined before any backend plan runs.

Every backend plan for it faults (an illegal address that kills the process) or returns wrong results, so the graph
must come back as a typed decline from plan creation and from an explicit engine pin. A dropout node with probability 0
still lowers the RNG and is declined too; a graph without a dropout node still builds and runs. With a device-properties
descriptor (deviceless AoT) the decline follows the descriptor's target SM, not the current device.
"""

import re

import pytest
import torch

import cudnn

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(cudnn.backend_version() < 92100, reason="dropout in the unified SDPA node needs cuDNN 9.21"),
]
sm90 = pytest.mark.skipif(torch.cuda.get_device_capability() != (9, 0), reason="the decline is SM90 only")

B, H, S, D = 2, 4, 128, 64
DT = cudnn.data_type


def _graph(bindings, dropout, **graph_kwargs):
    g = cudnn.pygraph(io_data_type=DT.FP8_E4M3, intermediate_data_type=DT.FLOAT, compute_data_type=DT.FLOAT, **graph_kwargs)
    dim, stride = (B, H, S, D), (S * H * D, D, H * D, 1)

    def tensor(name, data, data_type, dim=(1, 1, 1, 1), stride=(1, 1, 1, 1)):
        t = g.tensor(name=name, dim=dim, stride=stride, data_type=data_type)
        bindings[t] = data
        return t

    def scalar(name, value, torch_dtype=torch.float32, data_type=DT.FLOAT):
        return tensor(name, torch.tensor([value], device="cuda", dtype=torch_dtype), data_type)

    ones = torch.ones((B, S, H, D), device="cuda").to(torch.float8_e4m3fn)
    q, k, v = (tensor(n, ones.clone(), DT.FP8_E4M3, dim, stride) for n in "qkv")
    o, stats, amax_s, amax_o = g.sdpa_fp8(
        q,
        k,
        v,
        scalar("descale_q", 1.0),
        scalar("descale_k", 1.0),
        scalar("descale_v", 1.0),
        scalar("descale_s", 1.0 / 128.0),
        scalar("scale_s", 128.0),
        scalar("scale_o", 1.0),
        attn_scale=D**-0.5,
        generate_stats=True,
        dropout=None if dropout is None else (dropout, scalar("seed", 1234, torch.int64, DT.INT64), scalar("offset", 0, torch.int64, DT.INT64)),
    )
    out = torch.full((B, S, H, D), float("nan"), device="cuda").to(torch.float8_e4m3fn)
    o.set_output(True).set_dim(dim).set_stride(stride).set_data_type(DT.FP8_E4M3)
    bindings[o] = out
    stats.set_output(True).set_dim((B, H, S, 1)).set_stride((H * S, S, 1, 1)).set_data_type(DT.FLOAT)
    bindings[stats] = torch.empty((B, H, S, 1), device="cuda")
    for t in (amax_s, amax_o):
        t.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(DT.FLOAT)
        bindings[t] = torch.empty(1, device="cuda")
    g.validate()
    g.build_operation_graph()
    return g, out


@sm90
@pytest.mark.parametrize("dropout", [0.125, 0.0])
def test_heuristics_decline_fp8_dropout(dropout):
    g, _ = _graph({}, dropout)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="dropout"):
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        g.build_plans()


@sm90
def test_engine_pin_declines_fp8_dropout():
    g, _ = _graph({}, 0.125)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="dropout"):
        g.create_execution_plan(9, {})
        g.build_plans()


@sm90
@pytest.mark.parametrize("dropout", [0.125, 0.0])
def test_backward_declines_fp8_dropout(dropout):
    g = cudnn.pygraph(io_data_type=DT.FP8_E4M3, intermediate_data_type=DT.FLOAT, compute_data_type=DT.FLOAT)
    d = 128  # the SM90 FP8 backward needs head dim 128
    dim, stride = (B, H, S, d), (S * H * d, d, H * d, 1)
    q, k, v, o, dO = (g.tensor(name=n, dim=dim, stride=stride, data_type=DT.FP8_E4M3) for n in ("q", "k", "v", "o", "dO"))
    stats = g.tensor(name="stats", dim=(B, H, S, 1), stride=(H * S, S, 1, 1), data_type=DT.FLOAT)
    scalars = [g.tensor(name=f"s{i}", dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=DT.FLOAT) for i in range(12)]
    seed, offset = (g.tensor(name=n, dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=DT.INT64) for n in ("seed", "offset"))
    dq, dk, dv, *amaxes = g.sdpa_fp8_backward(q, k, v, o, dO, stats, *scalars, attn_scale=d**-0.5, dropout=(dropout, seed, offset))
    for t in (dq, dk, dv):
        t.set_output(True).set_dim(dim).set_stride(stride).set_data_type(DT.FP8_E4M3)
    for t in amaxes:
        t.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(DT.FLOAT)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="dropout"):
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        g.build_plans()


@sm90
def test_no_dropout_node_still_runs():
    bindings = {}
    g, out = _graph(bindings, None)
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    g.build_plans()
    workspace = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    g.execute(bindings, workspace)
    torch.cuda.synchronize()
    assert torch.equal(out.float(), torch.ones_like(out.float()))


@pytest.mark.skipif(torch.cuda.get_device_capability()[0] not in (9, 10), reason="needs an FP8 SDPA forward device (SM90 or SM10x)")
@pytest.mark.parametrize("target_sm", [90, 100])
def test_decline_follows_device_properties_target(target_sm):
    json_str = cudnn.create_device_properties(torch.cuda.current_device()).serialize()
    json_str, n = re.subn(r'"deviceVer":\s*\d+', f'"deviceVer":{target_sm * 10}', json_str)
    assert n == 1
    g, _ = _graph({}, 0.125, device_property=cudnn.create_device_properties(json_str))
    if target_sm == 90:
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="dropout"):
            g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    else:
        try:
            g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        except cudnn.cudnnGraphNotSupportedError as e:
            assert "with dropout (forward and backward) is not supported on SM90" not in str(e)
