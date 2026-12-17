# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor FP8 SDPA backward with dropout either declines or returns the masked gradients.

The reference is fp32 autograd of O = (softmax(Q K^T * scale) * M / (1 - p)) @ V with the keep mask M replayed: the
custom mask itself, or the rng_dump of an FP16 forward with the same seed and offset. The backward is fed that O and
the logsumexp Stats, so only the backward is under test. A graph that skips M on the dQ/dK path is off by tens of
percent at this p, far above FP8 rounding.
"""

import pytest
import torch

import cudnn

DT = cudnn.data_type
B, H, S, D, P = 1, 2, 256, 128, 0.25
SEED, OFFSET = 1234, 0
TOL = 0.1  # rms(got - ref) / rms(ref); FP8 rounding of the inputs and gradients stays below half of it

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0), reason="FP8 SDPA backward needs SM90+")


def _graph(io_type):
    handle = cudnn.create_handle()
    cudnn.set_stream(handle=handle, stream=torch.cuda.current_stream().cuda_stream)
    g = cudnn.pygraph(handle=handle, io_data_type=io_type, intermediate_data_type=DT.FLOAT, compute_data_type=DT.FLOAT)
    bindings = {}

    def tensor(name, data, data_type, dim=(1, 1, 1, 1), stride=(1, 1, 1, 1)):
        t = g.tensor(name=name, dim=dim, stride=stride, data_type=data_type)
        bindings[t] = data
        return t

    return g, handle, bindings, tensor


def _run(g, handle, bindings):
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    g.check_support()
    g.build_plans()
    workspace = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    g.execute(bindings, workspace, handle=handle)
    torch.cuda.synchronize()


DIM, STRIDE = (B, H, S, D), (S * H * D, D, H * D, 1)


def _dumped_mask(q, k, v):
    g, handle, bindings, tensor = _graph(DT.HALF)
    qt, kt, vt = (tensor(n, x.half(), DT.HALF, DIM, STRIDE) for n, x in (("q", q), ("k", k), ("v", v)))
    mask = torch.full((B, H, S, S), -1.0, device="cuda")
    dump = tensor("rng_dump", mask, DT.FLOAT, (B, H, S, S), (H * S * S, S * S, S, 1))
    seed = tensor("seed", torch.tensor([SEED], device="cuda", dtype=torch.int64), DT.INT64)
    offset = tensor("offset", torch.tensor([OFFSET], device="cuda", dtype=torch.int64), DT.INT64)
    o, _ = g.sdpa(qt, kt, vt, attn_scale=D**-0.5, generate_stats=False, dropout=(P, seed, offset), rng_dump=dump)
    o.set_output(True).set_dim(DIM).set_stride(STRIDE).set_data_type(DT.HALF)
    bindings[o] = torch.empty((B, S, H, D), device="cuda").half()
    _run(g, handle, bindings)
    return mask


@pytest.mark.L0
@pytest.mark.parametrize("mask_source", ["custom", "generated"])
def test_fp8_bwd_dropout_declines_or_masks_dq_dk(mask_source):
    torch.manual_seed(0)
    q, k, v, do = (torch.randn((B, S, H, D), device="cuda").clamp(-4, 4).to(torch.float8_e4m3fn) for _ in range(4))
    scale = D**-0.5

    g, handle, bindings, tensor = _graph(DT.FP8_E4M3)

    def scalar(name, value, torch_dtype=torch.float32, data_type=DT.FLOAT):
        return tensor(name, torch.tensor([value], device="cuda", dtype=torch_dtype).reshape(1, 1, 1, 1), data_type)

    custom_mask = torch.bernoulli(torch.full((B, H, S, S), 1 - P, device="cuda"))
    if mask_source == "custom":
        mask_t = tensor("dropout_mask", custom_mask, DT.FLOAT, (B, H, S, S), (H * S * S, S * S, S, 1))
        dropout = (mask_t, scalar("dropout_scale", 1 / (1 - P)), scalar("dropout_scale_inv", 1 - P))
    else:
        dropout = (P, scalar("seed", SEED, torch.int64, DT.INT64), scalar("offset", OFFSET, torch.int64, DT.INT64))

    # Q/K/V/O/dO/Stats are bound once the graph has built and the reference O and Stats exist.
    qt, kt, vt, ot, dot = (g.tensor(name=n, dim=DIM, stride=STRIDE, data_type=DT.FP8_E4M3) for n in ("q", "k", "v", "o", "dO"))
    st = g.tensor(name="stats", dim=(B, H, S, 1), stride=(H * S, S, 1, 1), data_type=DT.FLOAT)
    s_scale = 448.0 * (1 - P)
    dq, dk, dv, *amaxes = g.sdpa_fp8_backward(
        qt, kt, vt, ot, dot, st,
        scalar("dsq", 1.0), scalar("dsk", 1.0), scalar("dsv", 1.0), scalar("dso", 1.0), scalar("dsdo", 1.0),
        scalar("dss", 1 / s_scale), scalar("dsdp", 1 / 64.0),
        scalar("ss", s_scale), scalar("sdq", 64.0), scalar("sdk", 64.0), scalar("sdv", 64.0), scalar("sdp", 64.0),
        attn_scale=scale, dropout=dropout,
    )  # fmt: skip
    grads = {}
    for name, t in (("dq", dq), ("dk", dk), ("dv", dv)):
        t.set_output(True).set_dim(DIM).set_stride(STRIDE).set_data_type(DT.FP8_E4M3)
        grads[name] = bindings[t] = torch.empty((B, S, H, D), device="cuda").to(torch.float8_e4m3fn)
    for t in amaxes:
        t.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(DT.FLOAT)
        bindings[t] = torch.empty((1, 1, 1, 1), device="cuda")
    try:
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        g.check_support()
        g.build_plans()
    except cudnn.cudnnGraphNotSupportedError as e:
        assert "dropout" in str(e)
        return

    mask = custom_mask if mask_source == "custom" else _dumped_mask(q, k, v)
    q32, k32, v32, do32 = (x.float().permute(0, 2, 1, 3).contiguous().requires_grad_(True) for x in (q, k, v, do))
    scores = (q32 @ k32.transpose(-1, -2)) * scale
    o_ref = (torch.softmax(scores, -1) * mask / (1 - P)) @ v32
    o_ref.backward(do32)
    stats = torch.logsumexp(scores.detach(), -1, keepdim=True)

    for t, x in ((qt, q), (kt, k), (vt, v), (dot, do)):
        bindings[t] = x
    bindings[ot] = o_ref.detach().permute(0, 2, 1, 3).contiguous().to(torch.float8_e4m3fn)
    bindings[st] = stats.contiguous()
    workspace = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    g.execute(bindings, workspace, handle=handle)
    torch.cuda.synchronize()

    for name, ref in (("dq", q32.grad), ("dk", k32.grad), ("dv", v32.grad)):
        got = grads[name].float().permute(0, 2, 1, 3) / 64.0
        rel = ((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        assert rel < TOL, f"{name}: rms relative error {rel:.3f} against the masked reference"
