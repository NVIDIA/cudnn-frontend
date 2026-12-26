# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Determinism contract of the backend FP8 / MXFP8 SDPA backward on Blackwell (cc 10.x, cuDNN 9.19+).

use_deterministic_algorithm=True admits only the deterministic bprop config (STAGES 2): every backend plan in the list
carries it, the gradients replay byte for byte, and each sequence's gradients are the same alone, packed with
neighbours and reordered. Left unset, the request constrains nothing: the deterministic config stays a candidate beside
the heuristics' own configs, so the unset plan list holds every config the deterministic one does.

The backend plan is pinned by index so no frontend-only engine stands in for it. MXFP8 operands use unit E8M0 scales,
so the transposed payloads equal the row-wise ones. An fp32 autograd reference checks the gradients separately from the
byte comparisons.
"""

import pytest
import torch

import cudnn
from determinism_utils import assert_bitwise, assert_replays, snapshot

DT = cudnn.data_type
H_Q, H_K, S, D = 4, 2, 512, 128  # GQA; two 256-row tiles per sequence
TOL = 0.08  # rms(got - ref) / rms(ref); FP8 rounding of the operands, P and dP alone is about 0.04
S_SCALE, GRAD_SCALE = 448.0, 64.0
FIRST_FRONTEND_ENGINE = 10_000

blackwell_only = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10 or cudnn.backend_version() < 91900,
    reason="the Blackwell deterministic FP8 backward needs compute capability 10.x and cuDNN 9.19+",
)


def _strides(dim):
    stride = [1] * len(dim)
    for i in range(len(dim) - 2, -1, -1):
        stride[i] = stride[i + 1] * dim[i + 1]
    return tuple(stride)


def _graph(mode, b, deterministic, plan=True, implementation=cudnn.attention_implementation.AUTO):
    """The backward graph at batch b, with its heuristics plan list when plan is set. Returns (graph, handle, ports,
    dims): name -> graph tensor and its dims."""
    handle = cudnn.create_handle()
    cudnn.set_stream(handle=handle, stream=torch.cuda.current_stream().cuda_stream)
    g = cudnn.pygraph(handle=handle, io_data_type=DT.FP8_E4M3, intermediate_data_type=DT.FLOAT, compute_data_type=DT.FLOAT)
    ports, dims = {}, {}

    def tensor(name, dim, dtype, **kw):
        dims[name] = dim
        ports[name] = g.tensor(name=name, dim=dim, stride=_strides(dim), data_type=dtype, **kw)
        return ports[name]

    q_dim, k_dim = (b, H_Q, S, D), (b, H_K, S, D)
    scalar = lambda name: tensor(name, (1, 1, 1, 1), DT.FLOAT)
    q, k, v, dO = tensor("q", q_dim, DT.FP8_E4M3), tensor("k", k_dim, DT.FP8_E4M3), tensor("v", k_dim, DT.FP8_E4M3), tensor("dO", q_dim, DT.FP8_E4M3)
    stats = tensor("stats", (b, H_Q, S, 1), DT.FLOAT)
    common = dict(
        attn_scale=D**-0.5,
        use_deterministic_algorithm=deterministic,
        implementation=implementation,
        diagonal_alignment=cudnn.diagonal_alignment.TOP_LEFT,
        right_bound=0,
    )
    if mode == "fp8":
        o = tensor("o", q_dim, DT.FP8_E4M3)
        names = ("dsq", "dsk", "dsv", "dso", "dsdo", "dss", "dsdp", "ss", "sdq", "sdk", "sdv", "sdp")
        sc = [scalar(n) for n in names]
        outs = g.sdpa_fp8_backward(q, k, v, o, dO, stats, *sc, **common)
        grad_type = DT.FP8_E4M3
    else:
        e8 = lambda name, dim: tensor(name, dim, DT.FP8_E8M0, reordering_type=cudnn.tensor_reordering.F8_128x4)
        row = lambda h: (b, h, S, D // 32)  # S and D // 32 are already multiples of 128 and 4
        col = lambda h: (b, h, S // 32, D)
        outs = g.sdpa_mxfp8_backward(
            q=q, q_T=tensor("qT", q_dim, DT.FP8_E4M3), k=k, k_T=tensor("kT", k_dim, DT.FP8_E4M3), v=v,
            o_f16=tensor("o", q_dim, DT.BFLOAT16), dO_f16=tensor("dO16", q_dim, DT.BFLOAT16), dO=dO, dO_T=tensor("dOT", q_dim, DT.FP8_E4M3),
            stats=stats, descale_q=e8("sfq", row(H_Q)), descale_q_T=e8("sfqT", col(H_Q)), descale_k=e8("sfk", row(H_K)),
            descale_k_T=e8("sfkT", col(H_K)), descale_v=e8("sfv", row(H_K)), descale_dO=e8("sfdO", row(H_Q)), descale_dO_T=e8("sfdOT", col(H_Q)),
            **common,
        )  # fmt: skip
        grad_type = DT.BFLOAT16
    for name, t, dim in (("dq", outs[0], q_dim), ("dk", outs[1], k_dim), ("dv", outs[2], k_dim)):
        t.set_output(True).set_dim(dim).set_stride(_strides(dim)).set_data_type(grad_type)
        ports[name], dims[name] = t, dim
    for i, t in enumerate(outs[3:]):
        t.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(DT.FLOAT)
        ports[f"amax{i}"] = t
    g.validate()
    g.build_operation_graph()
    if plan:
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    return g, handle, ports, dims


def _backend_configs(g):
    """(index, engine_id, knobs) of every backend plan in the graph's list."""
    found = []
    for i in range(g.get_execution_plan_count()):
        engine_id, knobs = g.get_engine_and_knobs_at_index(i)
        if int(engine_id) < FIRST_FRONTEND_ENGINE:
            found.append((i, int(engine_id), dict(knobs)))
    return found


def _backend_plans(g):
    """(index, knobs) of every backend plan in the graph's list."""
    return [(i, knobs) for i, _, knobs in _backend_configs(g)]


def _is_deterministic_config(knobs):
    return knobs.get(cudnn.knob_type.STAGES) == 2


@pytest.mark.L0
@blackwell_only
@pytest.mark.parametrize("mode", ["fp8", "mxfp8"])
def test_deterministic_request_admits_only_the_deterministic_config(mode):
    g = _graph(mode, 1, deterministic=True)[0]
    plans = _backend_plans(g)
    assert plans, "no backend plan for the deterministic request"
    assert all(_is_deterministic_config(knobs) for _, knobs in plans), f"a deterministic request listed {plans}"


@pytest.mark.L0
@blackwell_only
@pytest.mark.parametrize("mode", ["fp8", "mxfp8"])
def test_unset_request_keeps_every_deterministic_candidate(mode):
    unset = [knobs for _, knobs in _backend_plans(_graph(mode, 1, deterministic=False)[0])]
    requested = [knobs for _, knobs in _backend_plans(_graph(mode, 1, deterministic=True)[0])]
    assert any(_is_deterministic_config(knobs) for knobs in unset), f"the deterministic config was dropped: {unset}"
    assert all(knobs in unset for knobs in requested), f"{requested} missing from the unset list {unset}"


@pytest.mark.L0
@blackwell_only
@pytest.mark.parametrize("mode", ["fp8", "mxfp8"])
def test_replayed_config_meets_the_deterministic_request(mode):
    """A saved (engine_id, knobs) tuple replayed with create_execution_plan meets the admission of the heuristics query:
    a deterministic request takes the deterministic config and refuses any other, including a record that leaves
    STAGES for the backend to choose."""
    configs = [(engine_id, knobs) for _, engine_id, knobs in _backend_configs(_graph(mode, 1, deterministic=False)[0])]
    deterministic = next(c for c in configs if _is_deterministic_config(c[1]))
    partial = (deterministic[0], {k: v for k, v in deterministic[1].items() if k != cudnn.knob_type.STAGES})
    refused = [partial] + [c for c in configs if not _is_deterministic_config(c[1])]
    if mode == "fp8":
        assert len(refused) > 1, f"no config beside the deterministic one for the unset request: {configs}"

    g = _graph(mode, 1, deterministic=True, plan=False)[0]
    g.create_execution_plan(*deterministic)
    assert [knobs for _, knobs in _backend_plans(g)] == [deterministic[1]]
    for engine_id, knobs in refused:
        g = _graph(mode, 1, deterministic=True, plan=False)[0]
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="not admissible"):
            g.create_execution_plan(engine_id, knobs)
    for engine_id, knobs in refused[1:]:
        _graph(mode, 1, deterministic=False, plan=False)[0].create_execution_plan(engine_id, knobs)


def _inputs(b, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    fp8 = lambda h: (torch.randn((b, h, S, D), device="cuda", generator=gen) * 0.5).to(torch.float8_e4m3fn)
    return {"q": fp8(H_Q), "k": fp8(H_K), "v": fp8(H_K), "dO": fp8(H_Q)}


def _reference(data):
    """o, stats and fp32 gradients of causal attention over the dequantized operands, one sequence at a time."""
    o, stats, grads = [], [], {"dq": [], "dk": [], "dv": []}
    rep = H_Q // H_K
    for i in range(data["q"].shape[0]):
        q, k, v, do = (data[n][i : i + 1].float().requires_grad_(True) for n in ("q", "k", "v", "dO"))
        kr, vr = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        scores = (q @ kr.transpose(-1, -2)) * D**-0.5
        scores = scores.masked_fill(torch.ones(S, S, device="cuda", dtype=torch.bool).triu(1), float("-inf"))
        out = torch.softmax(scores, -1) @ vr
        out.backward(do)
        o.append(out.detach())
        stats.append(torch.logsumexp(scores.detach(), -1, keepdim=True))
        for name, x in (("dq", q), ("dk", k), ("dv", v)):
            grads[name].append(x.grad)
    return torch.cat(o), torch.cat(stats), {n: torch.cat(x) for n, x in grads.items()}


def _runner(mode, b):
    """Builds the deterministic graph at batch b on its backend plan; returns run(data, o, stats) -> outputs."""
    g, handle, ports, dims = _graph(mode, b, deterministic=True)
    index = _backend_plans(g)[0][0]
    g.build_plan_at_index(index)
    workspace = torch.empty(max(g.get_workspace_size_plan_at_index(index), 1), dtype=torch.uint8, device="cuda")
    unit = lambda x=1.0: torch.full((1, 1, 1, 1), x, device="cuda")
    e8m0_one = lambda name: torch.full(dims[name], 127, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
    fixed = {}
    if mode == "fp8":
        fixed.update({n: unit() for n in ("dsq", "dsk", "dsv", "dso", "dsdo")})
        fixed.update(
            dss=unit(1 / S_SCALE),
            dsdp=unit(1 / GRAD_SCALE),
            ss=unit(S_SCALE),
            sdq=unit(GRAD_SCALE),
            sdk=unit(GRAD_SCALE),
            sdv=unit(GRAD_SCALE),
            sdp=unit(GRAD_SCALE),
        )
    else:
        fixed.update({n: e8m0_one(n) for n in ("sfq", "sfqT", "sfk", "sfkT", "sfv", "sfdO", "sfdOT")})

    def run(data, o, stats):
        values = dict(fixed, **data, stats=stats.contiguous())
        if mode == "fp8":
            values["o"] = o.to(torch.float8_e4m3fn)
        else:
            values.update(o=o.to(torch.bfloat16), dO16=data["dO"].to(torch.bfloat16), qT=data["q"], kT=data["k"], dOT=data["dO"])
        grad_dtype = torch.float8_e4m3fn if mode == "fp8" else torch.bfloat16
        result = {n: torch.empty(dims[n], device="cuda", dtype=grad_dtype) for n in ("dq", "dk", "dv")}
        result.update({n: torch.empty((1, 1, 1, 1), device="cuda") for n in ports if n.startswith("amax")})
        g.execute_plan_at_index({ports[n]: t for n, t in {**values, **result}.items()}, workspace, index=index, handle=handle)
        torch.cuda.synchronize()
        return result

    return run


def _rel(mode, got, ref):
    got = got.float() / (GRAD_SCALE if mode == "fp8" else 1.0)
    return ((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()


@pytest.mark.L0
@blackwell_only
@pytest.mark.parametrize("mode", ["fp8", "mxfp8"])
def test_deterministic_backward_replays_and_is_batch_invariant(mode):
    seqs = [_inputs(1, seed) for seed in (1, 2, 3)]
    refs = [_reference(x) for x in seqs]
    run1, run3 = _runner(mode, 1), _runner(mode, 3)

    def packed(order):
        data = {n: torch.cat([seqs[i][n] for i in order]) for n in seqs[0]}
        return data, torch.cat([refs[i][0] for i in order]), torch.cat([refs[i][1] for i in order])

    data, o, stats = packed((0, 1, 2))
    together = assert_replays(lambda: run3(data, o, stats))
    for name in ("dq", "dk", "dv"):
        rel = _rel(mode, together[name], torch.cat([r[2][name] for r in refs]))
        assert rel < TOL, f"{mode} {name}: rms relative error {rel:.3f} against the fp32 reference"

    grads = ("dq", "dk", "dv")  # amax reduces over the whole batch, so it is compared across replays only
    for i in range(3):
        alone = snapshot(run1(seqs[i], refs[i][0], refs[i][1]))
        assert_bitwise({n: alone[n] for n in grads}, {n: together[n][i : i + 1] for n in grads}, f"sequence {i} alone vs packed")
    data, o, stats = packed((2, 0, 1))
    reordered = snapshot(run3(data, o, stats))
    for pos, i in enumerate((2, 0, 1)):
        assert_bitwise({n: reordered[n][pos : pos + 1] for n in grads}, {n: together[n][i : i + 1] for n in grads}, f"sequence {i} reordered")


@pytest.mark.L0
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9 or cudnn.backend_version() < 90100,
    reason="checked on Hopper, whose FP8 backward is the backend one alone",
)
@pytest.mark.parametrize("implementation", ["COMPOSITE", "UNIFIED"])
def test_deterministic_request_declines_on_hopper(implementation):
    """Hopper's backend FP8 backward accumulates dQ atomically, so a deterministic request has no plan."""
    if implementation == "UNIFIED" and cudnn.backend_version() < 93000:
        pytest.skip("the unified FP8 backward needs cuDNN 9.30+")
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="no deterministic algorithm"):
        g = _graph("fp8", 1, deterministic=True, implementation=getattr(cudnn.attention_implementation, implementation))[0]
        g.check_support()
        g.build_plans()
