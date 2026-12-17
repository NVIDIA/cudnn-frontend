# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor FP8 SDPA backward with dropout either declines or returns the masked gradients.

The reference is fp32 autograd of O = (softmax(Q K^T * scale) * M / (1 - p)) @ V with the keep mask M replayed: the
custom mask itself, or the rng_dump of an FP16 forward with the same seed and offset. The backward is fed that O and
the logsumexp Stats, so only the backward is under test. Skipping M on the dQ/dK path, or scaling the row sum D by
1 - p, puts dQ and dK well above the FP8 rounding error that TOL allows.

A custom mask must be served on SM100, SM103 and SM107 (cuDNN 9.19+, which the FP8 backward there requires). There
the custom-mask backward is also checked for byte replay and batch invariance under use_deterministic_algorithm.
MXFP8 shares the graph but has no masked reference here, so its custom-mask backward must decline, as must a custom
mask with bottom-right causal masking. A decline elsewhere must come from the dropout check itself.
"""

import pytest
import torch

import cudnn
from determinism_utils import assert_bitwise, assert_replays, snapshot
from sdpa.mxfp8 import generate_graph_bwd

DT = cudnn.data_type
H, S, D = 2, 256, 128
SEED, OFFSET = 1234, 0
GRAD_SCALE = 64.0
TOL = 0.06  # rms(got - ref) / rms(ref); FP8 rounding of the inputs and gradients alone is about 0.04

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0), reason="FP8 SDPA backward needs SM90+")


def _layout(b):
    return (b, H, S, D), (S * H * D, D, H * D, 1)


def _must_serve(mask_source):
    return mask_source == "custom" and torch.cuda.get_device_capability() in ((10, 0), (10, 3), (10, 7)) and cudnn.backend_version() >= 91900


def _dropout_decline(mask_source):
    """The message of the check that declines this test's D128 graph. cuDNN below 9.1 and 9.10.0 decline FP8 backward
    before any dropout check. On compute capability 10.x the graph is routed to the deterministic algorithm first,
    which needs cuDNN 9.19 and refuses a dropout probability."""
    version = cudnn.backend_version()
    if version < 90100 or version == 91000:
        return None
    major = torch.cuda.get_device_capability()[0]
    if major == 10 and version < 91900:
        return "cuDNN version below 9.19.0"
    if mask_source == "generated":
        return "not supported on Blackwell when dropout is enabled" if major == 10 else "dropout probability is not supported"
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        return "custom dropout mask is supported only"
    return None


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


def _build(g):
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    g.check_support()
    g.build_plans()


def _execute(g, handle, bindings):
    workspace = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    g.execute(bindings, workspace, handle=handle)
    torch.cuda.synchronize()


def _dumped_mask(q, k, v, P):
    dim, stride = _layout(q.shape[0])
    g, handle, bindings, tensor = _graph(DT.HALF)
    qt, kt, vt = (tensor(n, x.half(), DT.HALF, dim, stride) for n, x in (("q", q), ("k", k), ("v", v)))
    mask = torch.full((q.shape[0], H, S, S), -1.0, device="cuda")
    dump = tensor("rng_dump", mask, DT.FLOAT, mask.shape, mask.stride())
    seed = tensor("seed", torch.tensor([SEED], device="cuda", dtype=torch.int64), DT.INT64)
    offset = tensor("offset", torch.tensor([OFFSET], device="cuda", dtype=torch.int64), DT.INT64)
    o, _ = g.sdpa(qt, kt, vt, attn_scale=D**-0.5, generate_stats=False, dropout=(P, seed, offset), rng_dump=dump)
    o.set_output(True).set_dim(dim).set_stride(stride).set_data_type(DT.HALF)
    bindings[o] = torch.empty(q.shape, device="cuda").half()
    _build(g)
    _execute(g, handle, bindings)
    return mask


def _inputs(b, P, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v, do = (torch.randn((b, S, H, D), device="cuda", generator=gen).clamp(-4, 4).to(torch.float8_e4m3fn) for _ in range(4))
    mask = torch.bernoulli(torch.full((b, H, S, S), 1 - P, device="cuda"), generator=gen)
    return {"q": q, "k": k, "v": v, "dO": do, "mask": mask}


def _reference(data, P):
    """fp32 autograd per batch element, so a sequence's O and Stats bytes do not depend on its neighbours."""
    o, stats, grads = [], [], {"dq": [], "dk": [], "dv": []}
    for i in range(data["q"].shape[0]):
        q32, k32, v32, do32 = (data[n][i : i + 1].float().permute(0, 2, 1, 3).contiguous().requires_grad_(True) for n in ("q", "k", "v", "dO"))
        scores = (q32 @ k32.transpose(-1, -2)) * D**-0.5
        o_ref = (torch.softmax(scores, -1) * data["mask"][i : i + 1] / (1 - P)) @ v32
        o_ref.backward(do32)
        o.append(o_ref.detach().permute(0, 2, 1, 3).contiguous().to(torch.float8_e4m3fn))
        stats.append(torch.logsumexp(scores.detach(), -1, keepdim=True).contiguous())
        for name, x in (("dq", q32), ("dk", k32), ("dv", v32)):
            grads[name].append(x.grad)
    return torch.cat(o), torch.cat(stats), {name: torch.cat(x) for name, x in grads.items()}


def _bwd_graph(b, P, mask_source, deterministic=False, bottom_right=False):
    """Builds the FP8 backward graph for batch b; returns a function that runs it on given data into fresh outputs."""
    dim, stride = _layout(b)
    g, handle, bindings, tensor = _graph(DT.FP8_E4M3)

    def scalar(name, value, torch_dtype=torch.float32, data_type=DT.FLOAT):
        return tensor(name, torch.tensor([value], device="cuda", dtype=torch_dtype).reshape(1, 1, 1, 1), data_type)

    ports = {n: g.tensor(name=n, dim=dim, stride=stride, data_type=DT.FP8_E4M3) for n in ("q", "k", "v", "o", "dO")}
    ports["stats"] = g.tensor(name="stats", dim=(b, H, S, 1), stride=(H * S, S, 1, 1), data_type=DT.FLOAT)
    if mask_source == "custom":
        ports["mask"] = g.tensor(name="dropout_mask", dim=(b, H, S, S), stride=(H * S * S, S * S, S, 1), data_type=DT.FLOAT)
        dropout = (ports["mask"], scalar("dropout_scale", 1 / (1 - P)), scalar("dropout_scale_inv", 1 - P))
    else:
        dropout = (P, scalar("seed", SEED, torch.int64, DT.INT64), scalar("offset", OFFSET, torch.int64, DT.INT64))
    s_scale = 448.0 * (1 - P)
    dq, dk, dv, *amaxes = g.sdpa_fp8_backward(
        ports["q"], ports["k"], ports["v"], ports["o"], ports["dO"], ports["stats"],
        scalar("dsq", 1.0), scalar("dsk", 1.0), scalar("dsv", 1.0), scalar("dso", 1.0), scalar("dsdo", 1.0),
        scalar("dss", 1 / s_scale), scalar("dsdp", 1 / GRAD_SCALE),
        scalar("ss", s_scale), scalar("sdq", GRAD_SCALE), scalar("sdk", GRAD_SCALE), scalar("sdv", GRAD_SCALE), scalar("sdp", GRAD_SCALE),
        attn_scale=D**-0.5, dropout=dropout, use_deterministic_algorithm=deterministic, use_causal_mask_bottom_right=bottom_right,
    )  # fmt: skip
    outs = {"dq": dq, "dk": dk, "dv": dv}
    for t in outs.values():
        t.set_output(True).set_dim(dim).set_stride(stride).set_data_type(DT.FP8_E4M3)
    for name, t in zip(("amax_dq", "amax_dk", "amax_dv", "amax_dp"), amaxes):
        t.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(DT.FLOAT)
        outs[name] = t
    _build(g)

    def run(data, o, stats):
        values = {**data, "o": o, "stats": stats}
        for n, port in ports.items():
            bindings[port] = values[n]
        result = {}
        for name, t in outs.items():
            if name in ("dq", "dk", "dv"):
                result[name] = torch.empty((b, S, H, D), device="cuda", dtype=torch.float8_e4m3fn)
            else:
                result[name] = torch.empty((1, 1, 1, 1), device="cuda")
            bindings[t] = result[name]
        _execute(g, handle, bindings)
        return result

    return run


def _rel(got, ref):
    got = got.float().permute(0, 2, 1, 3) / GRAD_SCALE
    return ((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()


def _check(mask_source, P):
    data = _inputs(1, P)
    try:
        run = _bwd_graph(1, P, mask_source)
    except cudnn.cudnnGraphNotSupportedError as e:
        assert not _must_serve(mask_source), f"FP8 backward with a {mask_source} dropout mask declined: {e}"
        expected = _dropout_decline(mask_source)
        assert expected is None or expected in str(e), f"declined by another check than the dropout one: {e}"
        return
    if mask_source == "generated":
        data["mask"] = _dumped_mask(data["q"], data["k"], data["v"], P)
    o, stats, grads = _reference(data, P)
    result = run(data, o, stats)
    for name in ("dq", "dk", "dv"):
        rel = _rel(result[name], grads[name])
        assert rel < TOL, f"{name}: rms relative error {rel:.3f} against the masked reference"


@pytest.mark.L0
@pytest.mark.parametrize("mask_source", ["custom", "generated"])
def test_fp8_bwd_dropout_declines_or_masks_dq_dk(mask_source):
    _check(mask_source, 0.5)


@pytest.mark.L1
@pytest.mark.parametrize("mask_source", ["custom", "generated"])
def test_fp8_bwd_dropout_declines_or_masks_dq_dk_low_p(mask_source):
    _check(mask_source, 0.1)


@pytest.mark.L0
def test_fp8_bwd_custom_dropout_replay_and_batch_invariance():
    if not _must_serve("custom"):
        pytest.skip("custom-mask FP8 backward is served on SM100/SM103/SM107 with cuDNN 9.19+")
    P = 0.5
    seqs = [_inputs(1, P, seed=s) for s in (1, 2, 3)]
    refs = [_reference(x, P) for x in seqs]
    run1, run3 = _bwd_graph(1, P, "custom", deterministic=True), _bwd_graph(3, P, "custom", deterministic=True)

    def packed(order):
        data = {n: torch.cat([seqs[i][n] for i in order]) for n in seqs[0]}
        return data, torch.cat([refs[i][0] for i in order]), torch.cat([refs[i][1] for i in order])

    data, o, stats = packed((0, 1, 2))
    together = assert_replays(lambda: run3(data, o, stats))
    for name in ("dq", "dk", "dv"):
        rel = _rel(together[name], torch.cat([r[2][name] for r in refs]))
        assert rel < TOL, f"{name}: rms relative error {rel:.3f} against the masked reference"

    grads = ("dq", "dk", "dv")  # amax is a whole-batch maximum, so it is compared across replays only
    for i in range(3):
        alone = snapshot(run1(seqs[i], refs[i][0], refs[i][1]))
        assert_bitwise({n: alone[n] for n in grads}, {n: together[n][i : i + 1] for n in grads}, f"sequence {i} alone vs packed")
    data, o, stats = packed((2, 0, 1))
    reordered = snapshot(run3(data, o, stats))
    for pos, i in enumerate((2, 0, 1)):
        assert_bitwise({n: reordered[n][pos : pos + 1] for n in grads}, {n: together[n][i : i + 1] for n in grads}, f"sequence {i} reordered")


@pytest.mark.L0
def test_mxfp8_bwd_custom_dropout_declines():
    if not _must_serve("custom"):
        pytest.skip("reaches the custom-mask check on SM100/SM103/SM107 with cuDNN 9.19+")
    g = generate_graph_bwd(1, H, H, H, S, S, D, D, D**-0.5, False, with_dropout_mask=True)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="per-tensor FP8"):
        _build(g)


@pytest.mark.L0
def test_fp8_bwd_custom_dropout_with_bottom_right_causal_declines():
    if not _must_serve("custom"):
        pytest.skip("reaches the bottom-right check with a custom mask on SM100/SM103/SM107 with cuDNN 9.19+")
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="Bottom right causal mask is only supported with is_bias=False"):
        _bwd_graph(1, 0.5, "custom", bottom_right=True)
