# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KDA execution and output-layout regressions through the public ops and graph API."""

import math

import pytest
import torch

import cudnn
from cudnn.linear_attention.ops import kimi_delta_attention, kimi_delta_attention_summary, kimi_delta_attention_summary_bwd

from linear_attention.test_la import (
    Backend,
    CUDNN_DTYPE,
    LEAF_NAMES,
    assert_bwd_parity,
    assert_fwd_parity,
    frost_la_unavailable,
    make_case,
    over_sm_shape,
    thd_tensors,
)

requirement_error = frost_la_unavailable()
if requirement_error:
    pytest.skip(requirement_error, allow_module_level=True)

pytestmark = [pytest.mark.L0, pytest.mark.gpu_exclusive(own_device=True), pytest.mark.xdist_group(name="gpu_exclusive")]


@pytest.fixture(autouse=True)
def blackwell():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family Frost KDA")


def test_kda_retains_history_under_tiny_channel_gates():
    """KDA keeps state that a per-channel gate product would call decayed.

    With two equal live key channels, choosing alpha so that
    ``alpha * (1 - ||k||^2) == -1`` preserves the state component parallel to
    k even though every individual channel has ``alpha**16 < exp(-10)``: the
    rank-one update routes the state around the decay.  An impulse 17 tokens
    before the checked window must remain visible there.
    """
    total, heads, dim = 3840, 96, 64
    window, impulse = 1280, 1263
    live = 1.2265625  # exactly representable in bfloat16
    alpha = 1.0 / (2.0 * live * live - 1.0)
    log_alpha = float(torch.tensor(math.log(alpha), dtype=torch.float32))

    q = torch.zeros(total, heads, dim, dtype=torch.bfloat16, device="cuda")
    k = torch.zeros_like(q)
    q[..., :2] = live
    k[..., :2] = live
    v = torch.zeros_like(q)
    v[impulse, :, 0] = 1.0
    g = torch.full((total, heads, dim), log_alpha, dtype=torch.float32, device="cuda")
    beta = torch.ones(total, heads, dtype=torch.float32, device="cuda")
    cu = torch.tensor([0, total], dtype=torch.int32, device="cuda")

    actual, _ = kimi_delta_attention(q, k, v, g, beta, cu, plan_name="kda_frost")

    # Independent recurrence over the only two live key channels.  Use the
    # rounded float32 gate value consumed by the kernel, not ideal alpha.
    rounded_alpha = math.exp(log_alpha)
    state = [0.0, 0.0]
    expected = []
    scale = 1.0 / math.sqrt(dim)
    for token in range(total):
        state[0] *= rounded_alpha
        state[1] *= rounded_alpha
        residual = (1.0 if token == impulse else 0.0) - live * (state[0] + state[1])
        state[0] += live * residual
        state[1] += live * residual
        if window <= token < window + 16:
            expected.append(scale * live * (state[0] + state[1]))

    expected = torch.tensor(expected, dtype=torch.float64, device="cuda")[:, None]
    observed = actual[window : window + 16, :, 0].double()
    relative_l2 = ((observed - expected).square().mean() / expected.square().mean()).sqrt().item()
    assert relative_l2 < 0.03, f"history under tiny channel gates was lost: relative L2 {relative_l2:.5f}"
    assert alpha**16 < math.exp(-10), "every fixed channel's gate product over a chunk must be negligible"


@pytest.mark.parametrize("heads", [(1, 1, 2), (2, 2, 1)], ids=["fold_qk", "fold_v"])
@pytest.mark.parametrize("total", [64, 2048], ids=["t64", "t2048"])
def test_kda_backward_respects_output_strides(total, heads):
    """The graph-API backward writes into caller-provided gradient buffers of twice the row pitch and leaves the padding
    alone, at 64 and at 2048 tokens on one or two heads."""
    hq, hk, hv = heads
    case = make_case("kda", torch.bfloat16, T=total, H=hq, HK=hk, HV=hv, K=64, V=64)
    values = dict(zip(LEAF_NAMES["kda"], thd_tensors(case)))
    values["cu_seqlens"] = case.cu
    values["dO"] = torch.randn(total, max(hq, hv), 64, dtype=torch.bfloat16, device="cuda")
    graph = cudnn.pygraph()
    tensors = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in values.items()}
    sources = ("q", "k", "v", "g", "beta")
    grads_t = [
        out.set_output(True).set_data_type(CUDNN_DTYPE[values[src].dtype]) for out, src in zip(graph.kda_bwd(**tensors, batch_invariant=total == 64), sources)
    ]
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A])
    graph.select_plan([graph.get_plan_name_at_index(i) for i in range(len(graph.plans))].index("kda_frost"))
    graph.check_support()
    graph.build_plans()
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")

    def run(outputs):
        pack = {tensors[name]: t for name, t in values.items()}
        pack.update(zip(grads_t, outputs))
        graph.execute(pack, workspace)
        torch.cuda.synchronize()
        assert all(torch.isfinite(t).all() for t in outputs)

    dense = [torch.empty(values[src].shape, dtype=values[src].dtype, device="cuda") for src in sources]
    run(dense)
    padded = [torch.full((*t.shape[:-1], 2 * t.shape[-1]), float("nan"), dtype=t.dtype, device="cuda") for t in dense]
    run([p[..., : t.shape[-1]] for p, t in zip(padded, dense)])
    for name, p, want in zip(sources, padded, dense):
        torch.testing.assert_close(p[..., : want.shape[-1]], want, rtol=0, atol=0)
        assert torch.isnan(p[..., want.shape[-1] :]).all(), f"d{name} wrote into output padding"


@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("inputs", ["ordinary", "small_norm", "cancellation"])
def test_kda_bwd_l2norm_reference(dim, dtype, inputs):
    """Compare output and every input gradient to the suite's FP64 recurrence."""
    case = make_case("kda", dtype, T=65, H=2, K=dim, V=dim, seed=418)
    if inputs == "small_norm":
        case.q[:, ::3] *= 1e-6
        case.k[:, 1::3] *= 1e-6
    elif inputs == "cancellation":
        # Correlated keys and opposite values stress the L2 projection's subtraction.
        case.k.copy_(case.k[:, :1].clone().expand_as(case.k))
        case.v[:, 1::2].copy_(-case.v[:, :-1:2])
    assert_bwd_parity(Backend("frost"), case, l2norm=True)


@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("checkpoint", [0, 16])
def test_uncut_bwd_raw_ring_wraps_and_changed_input_replay(dim, dtype, checkpoint):
    """Five chunks cover raw-ring phase wraps, a tail and fresh replay operands."""
    generator = torch.Generator().manual_seed(418)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        shape = (65, 1, dim)
        q, k, v = [torch.randn(shape, dtype=dtype, generator=generator).cuda().requires_grad_(True) for _ in range(3)]
        g = (torch.randn(shape, generator=generator) - 4).cuda().requires_grad_(True)
        beta = torch.randn(shape[:2], generator=generator).cuda().requires_grad_(True)
        cu = torch.tensor([0, shape[0]], device="cuda", dtype=torch.int32)
        do = torch.randn(shape, dtype=dtype, generator=generator).cuda()
        leaves = [q, k, v, g, beta]
        options = dict(use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, safe_gate=True, batch_invariant=True, plan_name="kda_frost")
        if checkpoint == 0:
            state = torch.randn((1, 1, dim, dim), generator=generator).cuda().requires_grad_(True)
            a_log = torch.zeros(1, device="cuda", requires_grad=True)
            dt_bias = torch.zeros((1, dim), device="cuda", requires_grad=True)
            options.update(initial_state=state, a_log=a_log, dt_bias=dt_bias)
            leaves.extend((state, a_log, dt_bias))

        def call():
            """Use the public autograd path, with and without a checkpoint series."""
            output = kimi_delta_attention(q, k, v, g, beta, cu, checkpoint_every_n_tokens=checkpoint, **options)[0]
            return torch.autograd.grad(output, leaves, do)

        call()
        baseline = call()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=stream):
                actual = call()
            for _ in range(2):
                graph.replay()
                for got, want in zip(actual, baseline, strict=True):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)
            with torch.no_grad():
                v.add_(0.25)
            baseline = call()
            graph.replay()
            for got, want in zip(actual, baseline, strict=True):
                assert torch.isfinite(got).all()
                torch.testing.assert_close(got, want, rtol=0, atol=0)
        finally:
            stream.synchronize()
            graph.reset()


@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("optional", [False, True])
@pytest.mark.parametrize("length", [65, 513])
def test_kda_backward_only_changed_input_replay(dim, dtype, optional, length):
    """The raw backward on caller checkpoints, 65 and 513 tokens of two heads (the long one under the default call, the
    short one under ``batch_invariant``): a captured graph replays bitwise, with changed inputs too."""
    generator = torch.Generator().manual_seed(419)
    shape = (length, 2, dim)
    q, k, v, do = [(torch.randn(shape, generator=generator) * 0.1).to(dtype).cuda() for _ in range(4)]
    g = torch.full(shape, -4.0, device="cuda")
    beta = torch.zeros(shape[:2], device="cuda")
    cu = torch.tensor([0, shape[0]], device="cuda", dtype=torch.int32)
    checkpoints = (torch.randn(shape[0] // 16 + 1, 2, dim, dim, generator=generator) * 0.01).to(dtype).cuda()
    options = dict(
        state_checkpoints=checkpoints,
        checkpoint_every_n_tokens=16,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        batch_invariant=length == 65,
        plan_name="kda_frost",
    )
    if optional:
        state = torch.zeros((1, 2, dim, dim), device="cuda")
        options.update(
            initial_state=state, d_final_state=torch.full_like(state, 0.125), a_log=torch.zeros(2, device="cuda"), dt_bias=torch.zeros(2, dim, device="cuda")
        )

    def call():
        """Execute backward with caller checkpoints and the current live input contents."""
        return torch.ops.cudnn.kimi_delta_attention_bwd(do, q, k, v, g, beta, cu, dim**-0.5, **options)

    call()
    expected = tuple(t.clone() for t in call())
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            actual = call()
        graph.replay()
        for got, want in zip(actual, expected, strict=True):
            assert torch.isfinite(got).all()
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        do.add_(0.125)
        v.add_(0.25)
        expected = tuple(t.clone() for t in call())
        graph.replay()
        for got, want in zip(actual, expected, strict=True):
            assert torch.isfinite(got).all()
            torch.testing.assert_close(got, want, rtol=0, atol=0)
    finally:
        torch.cuda.synchronize()
        graph.reset()


@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("regime", ["normal", "big_key", "steep_gate"])
def test_kda_steep_decay_fast_scan_parity(dim, dtype, regime):
    """Unnormalized KDA forward/backward matches FP64 across normal, large-key, and steep-gate chunks."""
    case = make_case("kda", dtype, T=65, H=2, K=dim, V=dim, seed=421)
    if regime == "big_key":
        # Push a single key channel past the warp-wide exponent threshold to trigger the exact fallback.
        case.k[0, 3, 0, dim - 1] = 2048.0 if dtype == torch.float16 else 1e4
    elif regime == "steep_gate":
        case.gates["g"][0, :, 1, 0] = -12.0 if dtype == torch.bfloat16 else -2.5
    assert_bwd_parity(Backend("frost"), case, l2norm=False)


@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_kda_steep_decay_fast_scan_key_dependent_fallback(dim, dtype):
    """Discriminator for the key-dependent threshold: log2 prefix sits above the dtype floor
    (-120 bf16 / -14 fp16) but below ``log2(|k|) - limit`` (-113 bf16 / -4 fp16), so dropping
    the key scan misses the exact fallback and overflows K_inv."""
    case = make_case("kda", dtype, T=32, H=2, K=dim, V=dim, seed=422)
    case.q.zero_()
    case.k.zero_()
    case.v.fill_(1.0)
    case.gates["g"].zero_()
    case.q[..., -1] = 1.0
    if dtype == torch.bfloat16:
        case.k[:, 15::16, :, -1] = 16384.0
        case.gates["beta"].fill_(2.0**-14)
        case.gates["g"][..., -1] = -115.0 * math.log(2.0) / 16.0
    else:
        case.k[:, 15::16, :, -1] = 2048.0
        case.gates["beta"].fill_(2.0**-11)
        case.gates["g"][..., -1] = -7.0 * math.log(2.0) / 16.0
    assert_fwd_parity(Backend("frost"), case, l2norm=False)


@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_kda_safe_gate_bwd_avoids_lowp_dg_roundtrip(dim, gate_dtype):
    """Fused safe_gate backward evaluates the chain rule directly from FP32 dGate
    registers in CG2: low-precision ``g`` must produce bitwise identical ``d_a_log``
    and ``d_dt_bias`` to ``g.float()`` (and ``dG == dG_fp32.to(gate_dtype)``),
    including under strong cross-token cancellation and large FP16 intermediate
    ``dGate`` that previously overflowed before ``channel_gate_bwd``."""
    generator = torch.Generator().manual_seed(423)
    lengths = [129, 0, 65]
    total = sum(lengths)
    heads = 2
    io_dtype = torch.bfloat16 if gate_dtype == torch.bfloat16 else torch.float16
    q = torch.randn((total, heads, dim), generator=generator, dtype=io_dtype).cuda()
    k = torch.randn((total, heads, dim), generator=generator, dtype=io_dtype).cuda()
    v = torch.randn((total, heads, dim), generator=generator, dtype=io_dtype).cuda()
    g_lowp = (torch.randn((total, heads, dim), generator=generator) * 2.0 - 1.0).to(gate_dtype).cuda()
    beta = (torch.randn((total, heads), generator=generator) * 0.5).cuda()
    a_log = (torch.randn((heads,), generator=generator) * 0.3 - 0.5).cuda()
    dt_bias = (torch.randn((heads, dim), generator=generator) * 0.5).cuda()
    cu = torch.tensor([0, 129, 129, total], dtype=torch.int32, device="cuda")

    # Alternating sign on dO induces strong cross-token cancellation in d_a_log / d_dt_bias;
    # for FP16, scaling dO pushes intermediate dGate past 65504 while final dg_raw stays finite.
    do = torch.randn((total, heads, dim), generator=generator, dtype=io_dtype).cuda()
    sign = torch.where((torch.arange(total, device="cuda") % 2) == 0, 1.0, -1.0).view(total, 1, 1)
    do = (do * sign * (2048.0 if gate_dtype == torch.float16 else 16.0)).to(io_dtype)

    def run_bwd(g_tensor):
        q_in = q.clone().requires_grad_(True)
        k_in = k.clone().requires_grad_(True)
        v_in = v.clone().requires_grad_(True)
        g_in = g_tensor.clone().requires_grad_(True)
        beta_in = beta.clone().requires_grad_(True)
        a_in = a_log.clone().requires_grad_(True)
        dt_in = dt_bias.clone().requires_grad_(True)
        out, _ = kimi_delta_attention(
            q_in,
            k_in,
            v_in,
            g_in,
            beta_in,
            cu,
            a_log=a_in,
            dt_bias=dt_in,
            safe_gate=True,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            plan_name="kda_frost",
        )
        return torch.autograd.grad(out, (g_in, a_in, dt_in), do)

    dg_lowp, da_lowp, ddt_lowp = run_bwd(g_lowp)
    dg_fp32, da_fp32, ddt_fp32 = run_bwd(g_lowp.float())

    assert torch.isfinite(dg_lowp).all() and torch.isfinite(da_lowp).all() and torch.isfinite(ddt_lowp).all()
    torch.testing.assert_close(da_lowp, da_fp32, rtol=0, atol=0)
    torch.testing.assert_close(ddt_lowp, ddt_fp32, rtol=0, atol=0)
    torch.testing.assert_close(dg_lowp, dg_fp32.to(gate_dtype), rtol=0, atol=0)


@pytest.mark.parametrize("schedule", ["uncut", "chain", "tail_split", "tail_fallback", "ragged_chain", "steep_exact"])
def test_kda_safe_gate_bwd_fused_schedules(schedule, monkeypatch):
    """Fused safe_gate backward matches ``g.float()`` bitwise across uncut, chain,
    wave-split tail, tail ragged fallback, device-chosen ragged chain, and STEEP_EXACT."""
    from cudnn.linear_attention.frost.common.steep_decay import STEEP_FLAG_SLOT
    from cudnn.linear_attention.frost.kda_engine import CompiledKdaBwd

    generator = torch.Generator().manual_seed(424)
    dim = 64
    l2norm = True
    batch_invariant = False
    if schedule == "uncut":
        heads, lengths = 2, [65, 0, 33]
    elif schedule == "chain":
        heads, lengths, batch_invariant = 2, [0, 17, 8193, 513], True
    elif schedule == "tail_split":
        heads, B, _, _ = over_sm_shape()
        lengths = [2048] * B
    elif schedule == "tail_fallback":
        heads, B, _, _ = over_sm_shape()
        lengths = [4096] + [1920] * (B - 1)
    elif schedule == "ragged_chain":
        heads, B, _, _ = over_sm_shape()
        lengths = [32768] + [64] * (B - 1)
    else:  # steep_exact
        heads, lengths, l2norm = 2, [65, 33], False

    total = sum(lengths)
    q = (torch.randn((total, heads, dim), generator=generator) * 0.25).to(torch.bfloat16).cuda()
    k = (torch.randn((total, heads, dim), generator=generator) * 0.25).to(torch.bfloat16).cuda()
    v = (torch.randn((total, heads, dim), generator=generator) * 0.25).to(torch.bfloat16).cuda()
    do = (torch.randn((total, heads, dim), generator=generator) * 0.25).to(torch.bfloat16).cuda()
    g_bf16 = (torch.randn((total, heads, dim), generator=generator) - 1.0).to(torch.bfloat16).cuda()
    beta = torch.randn((total, heads), generator=generator).cuda()
    a_log = (torch.randn((heads,), generator=generator) * 0.2 - 0.5).cuda()
    dt_bias = (torch.randn((heads, dim), generator=generator) * 0.25).cuda()
    cu = torch.tensor([0, *lengths], dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)

    if schedule == "steep_exact":
        # Saturate safe_gate near lower_bound=-5 across the first chunk (~-115.4 log2 prefix)
        # with a large unnormalized key so prefix < log2(|k|) - 127 trips STEEP_EXACT.
        g_bf16[:16, 0, dim - 1] = 20.0
        k[15, 0, dim - 1] = 16384.0

    witnesses = []
    orig_run = CompiledKdaBwd.run

    def traced_run(plan, views, workspace, stream, context=None):
        orig_run(plan, views, workspace, stream, context)
        torch.cuda.synchronize()
        region = dict(zip(plan.carve_names, workspace.carve(plan.carve)))
        gate = torch.from_dlpack(region["gate"]).cpu().tolist() if "gate" in region else None
        sched_bwd = torch.from_dlpack(region["scheduler_bwd"]).cpu().tolist() if "scheduler_bwd" in region else None
        witnesses.append((plan.chain, plan.tail, plan.ragged_pieces, gate, sched_bwd))

    monkeypatch.setattr(CompiledKdaBwd, "run", traced_run)

    def run_bwd(g_tensor, *, force_batch_invariant=None):
        q_in = q.clone().requires_grad_(True)
        k_in = k.clone().requires_grad_(True)
        v_in = v.clone().requires_grad_(True)
        g_in = g_tensor.clone().requires_grad_(True)
        beta_in = beta.clone().requires_grad_(True)
        a_in = a_log.clone().requires_grad_(True)
        dt_in = dt_bias.clone().requires_grad_(True)
        out, _ = kimi_delta_attention(
            q_in,
            k_in,
            v_in,
            g_in,
            beta_in,
            cu,
            a_log=a_in,
            dt_bias=dt_in,
            safe_gate=True,
            use_qk_l2norm_in_kernel=l2norm,
            use_beta_sigmoid_in_kernel=True,
            batch_invariant=batch_invariant if force_batch_invariant is None else force_batch_invariant,
            plan_name="kda_frost",
        )
        return torch.autograd.grad(out, (g_in, a_in, dt_in), do)

    dg_bf16, da_bf16, ddt_bf16 = run_bwd(g_bf16)
    dg_fp32, da_fp32, ddt_fp32 = run_bwd(g_bf16.float())

    assert len(witnesses) == 2
    for chain, tail, ragged_pieces, gate, sched_bwd in witnesses:
        if schedule == "uncut":
            assert not chain and tail is None and ragged_pieces == 0 and gate is None
        elif schedule == "chain":
            assert chain
        elif schedule == "tail_split":
            assert not chain and tail is not None and gate is not None
            assert gate[0] == 1 and gate[1] == tail.prefix_tiles
            if ragged_pieces > 0:
                assert gate[2] == 0
        elif schedule == "tail_fallback":
            assert not chain and tail is not None and gate is not None
            assert gate[0] == 0 and gate[1] == len(lengths) * heads
            if ragged_pieces > 0:
                assert gate[2] == 0
        elif schedule == "ragged_chain":
            assert not chain and ragged_pieces > 0 and gate is not None
            assert gate[0] == 0 and gate[1] == 0 and gate[2] == 1
        else:  # steep_exact
            assert not chain and sched_bwd is not None and sched_bwd[STEEP_FLAG_SLOT] != 0

    assert torch.isfinite(dg_bf16).all() and torch.isfinite(da_bf16).all() and torch.isfinite(ddt_bf16).all()
    torch.testing.assert_close(da_bf16, da_fp32, rtol=0, atol=0)
    torch.testing.assert_close(ddt_bf16, ddt_fp32, rtol=0, atol=0)
    torch.testing.assert_close(dg_bf16, dg_fp32.to(torch.bfloat16), rtol=0, atol=0)

    if schedule in ("tail_split", "tail_fallback", "ragged_chain"):
        dg_inv, da_inv, ddt_inv = run_bwd(g_bf16.float(), force_batch_invariant=True)
        torch.testing.assert_close(da_bf16, da_inv, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(ddt_bf16, ddt_inv, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(dg_bf16.float(), dg_inv, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "a_mode,dt_mode",
    [
        ("none", "none"),
        ("grad", "none"),
        ("none", "grad"),
        ("frozen", "grad"),
        ("grad", "frozen"),
        ("frozen", "frozen"),
    ],
)
def test_kda_safe_gate_bwd_optional_param_grads(a_mode, dt_mode):
    """Fused safe_gate backward handles absent or frozen ``a_log`` / ``dt_bias`` cleanly."""
    generator = torch.Generator().manual_seed(425)
    total, heads, dim = 65, 2, 128
    q = torch.randn((total, heads, dim), generator=generator, dtype=torch.bfloat16).cuda()
    k = torch.randn((total, heads, dim), generator=generator, dtype=torch.bfloat16).cuda()
    v = torch.randn((total, heads, dim), generator=generator, dtype=torch.bfloat16).cuda()
    do = torch.randn((total, heads, dim), generator=generator, dtype=torch.bfloat16).cuda()
    g_bf16 = (torch.randn((total, heads, dim), generator=generator) - 1.0).to(torch.bfloat16).cuda()
    beta = torch.randn((total, heads), generator=generator).cuda()
    cu = torch.tensor([0, total], dtype=torch.int32, device="cuda")
    a_base = (torch.randn((heads,), generator=generator) * 0.2 - 0.5).cuda()
    dt_base = (torch.randn((heads, dim), generator=generator) * 0.25).cuda()

    def run_bwd(g_tensor):
        g_in = g_tensor.clone().requires_grad_(True)
        leaves = [g_in]
        kw = dict(
            safe_gate=True,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            plan_name="kda_frost",
        )
        if a_mode != "none":
            a_in = a_base.clone().requires_grad_(a_mode == "grad")
            kw["a_log"] = a_in
            if a_mode == "grad":
                leaves.append(a_in)
        if dt_mode != "none":
            dt_in = dt_base.clone().requires_grad_(dt_mode == "grad")
            kw["dt_bias"] = dt_in
            if dt_mode == "grad":
                leaves.append(dt_in)
        out, _ = kimi_delta_attention(q, k, v, g_in, beta, cu, **kw)
        return torch.autograd.grad(out, leaves, do)

    got = run_bwd(g_bf16)
    want = run_bwd(g_bf16.float())
    torch.testing.assert_close(got[0], want[0].to(torch.bfloat16), rtol=0, atol=0)
    for g_param, w_param in zip(got[1:], want[1:], strict=True):
        torch.testing.assert_close(g_param, w_param, rtol=0, atol=0)


@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("beta_dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("allow_neg_eigval", [False, True], ids=["pos", "neg_eig"])
def test_kda_beta_sigmoid_avoids_lowp_roundtrip(dim, beta_dtype, allow_neg_eigval):
    """Low-precision beta logits with ``use_beta_sigmoid_in_kernel=True`` stay in FP32
    after sigmoid rather than round-tripping through ``mBeta.element_type``.

    Verifies bitwise parity against ``beta.float()`` on forward/backward outputs and
    checks that high positive logits (where BF16/FP16 sigmoid would round to 1.0/2.0
    and zero ``beta * (1 - beta)``) preserve non-zero ``dBeta`` gradients.
    """
    gen = torch.Generator().manual_seed(701)
    T, H = 128, 2
    q, k, v, do = [(torch.randn((T, H, dim), generator=gen) * 0.25).to(beta_dtype).cuda() for _ in range(4)]
    g = (torch.randn((T, H, dim), generator=gen) * 0.5 - 1.0).to(beta_dtype).cuda()
    beta_raw = torch.randn((T, H), generator=gen).to(beta_dtype).cuda()
    high_logit = 7.0 if beta_dtype == torch.bfloat16 else 8.5
    beta_raw[T // 2 :] = high_logit
    cu = torch.tensor([0, T], device="cuda", dtype=torch.int32)

    def run(beta_in):
        ql = q.detach().clone().requires_grad_(True)
        kl = k.detach().clone().requires_grad_(True)
        vl = v.detach().clone().requires_grad_(True)
        gl = g.detach().clone().requires_grad_(True)
        bl = beta_in.detach().clone().requires_grad_(True)
        o, fs = kimi_delta_attention(
            ql,
            kl,
            vl,
            gl,
            bl,
            cu,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=allow_neg_eigval,
            safe_gate=True,
            plan_name="kda_frost",
        )
        grads = torch.autograd.grad(o, (ql, kl, vl, gl, bl), do)
        return o, fs, grads

    o_low, fs_low, grads_low = run(beta_raw)
    o_f32, fs_f32, grads_f32 = run(beta_raw.float())

    assert torch.equal(o_low, o_f32)
    assert torch.equal(fs_low, fs_f32)
    for got, want in zip(grads_low[:4], grads_f32[:4], strict=True):
        assert torch.equal(got, want)
    assert torch.equal(grads_low[4], grads_f32[4].to(beta_dtype))
    assert (grads_low[4][T // 2 :] != 0).float().mean().item() > 0.9


def test_kda_beta_sigmoid_all_kernels_fp32_parity():
    """Verify FP32 post-sigmoid beta parity across prep, recompute, summary, and summary_bwd."""
    gen = torch.Generator().manual_seed(709)
    T, H, dim = 2048, 2, 128
    q, k, v, do = [(torch.randn((T, H, dim), generator=gen) * 0.25).bfloat16().cuda() for _ in range(4)]
    g = (torch.randn((T, H, dim), generator=gen) * 0.5 - 1.0).bfloat16().cuda()
    beta_bf16 = torch.randn((T, H), generator=gen).bfloat16().cuda()
    beta_bf16[T // 2 :] = 7.0
    beta_f32 = beta_bf16.float()
    cu = torch.tensor([0, T], device="cuda", dtype=torch.int32)

    # Prep forward + chain/recompute backward (H=2, T=2048, D=128 with checkpoints).
    def run_full(beta_in):
        ql = q.detach().clone().requires_grad_(True)
        kl = k.detach().clone().requires_grad_(True)
        vl = v.detach().clone().requires_grad_(True)
        gl = g.detach().clone().requires_grad_(True)
        bl = beta_in.detach().clone().requires_grad_(True)
        o, fs, _ = kimi_delta_attention(
            ql,
            kl,
            vl,
            gl,
            bl,
            cu,
            output_final_state=True,
            checkpoint_every_n_tokens=64,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            plan_name="kda_frost",
        )
        grads = torch.autograd.grad(o, (ql, kl, vl, gl, bl), do)
        return o, fs, grads

    o_low, fs_low, grads_low = run_full(beta_bf16)
    o_f32, fs_f32, grads_f32 = run_full(beta_f32)
    assert torch.equal(o_low, o_f32)
    assert torch.equal(fs_low, fs_f32)
    for got, want in zip(grads_low[:4], grads_f32[:4], strict=True):
        assert torch.equal(got, want)
    assert torch.equal(grads_low[4], grads_f32[4].bfloat16())

    # Forward summary (direct kda_summary_f16 via batch_invariant=True, and prep summary via False).
    for bi in (True, False):
        h_low, m_low = kimi_delta_attention_summary(
            k,
            v,
            g,
            beta_bf16,
            cu,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            batch_invariant=bi,
            plan_name="kda_summary_frost",
        )
        h_f32, m_f32 = kimi_delta_attention_summary(
            k,
            v,
            g,
            beta_f32,
            cu,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            batch_invariant=bi,
            plan_name="kda_summary_frost",
        )
        assert torch.equal(h_low, h_f32)
        assert torch.equal(m_low, m_f32)

    # Backward summary (kda_bprop_summary_f16).
    g_low, bm_low = kimi_delta_attention_summary_bwd(
        q,
        k,
        g,
        beta_bf16,
        do,
        cu,
        output_transition=True,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        plan_name="kda_summary_frost",
    )
    g_f32, bm_f32 = kimi_delta_attention_summary_bwd(
        q,
        k,
        g,
        beta_f32,
        do,
        cu,
        output_transition=True,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        plan_name="kda_summary_frost",
    )
    assert torch.equal(g_low, g_f32)
    assert torch.equal(bm_low, bm_f32)
