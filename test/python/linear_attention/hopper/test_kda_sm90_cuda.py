# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Routing and CUDA-graph behaviour of the ``kda_hopper_cuda`` sm90 engine.

The numerics of this engine are covered by the shared ``backend`` fixture in
``test_la.py`` (``hopper_cuda``). What is covered here is everything that fixture
cannot reach:

* that the KDA heuristics hook actually makes it the default on Hopper, since
  that is a default-behaviour change for every sm90 KDA user;
* that ranking it first does NOT change who is ELIGIBLE. ``_build_plan_at()``
  builds a ranked entry without re-affirming ``check_support``, so a graph this
  128-only engine rejects must never reach it. When the hook first landed it
  did, and a head-dim-64 graph launched the kernel on 64-dim tensors and died
  with an illegal memory access. That is what ``test_declined_graph_falls_through``
  pins;
* that the path captures into a CUDA graph. Per-call host dispatch is ~130 us
  against a ~60 us kernel, so capture is how the overhead is actually removed
  (measured 143 us -> 2.8 us of host time), and capture breaks silently the
  moment anything on the path allocates or synchronises per call.
"""

import importlib.util

import pytest
import torch

import cudnn  # noqa: F401 -- import-order requirement, see test/python/conftest.py
from cudnn.linear_attention import kimi_delta_attention
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from linear_attention.reference_kda import kda_reference, rms_ratio

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]

ENGINE = "kda_hopper_cuda"
HOPPER = (9, 0)


def _hopper() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == HOPPER


requires_hopper = pytest.mark.skipif(not _hopper(), reason="the sm90 CUDA KDA engine needs Hopper")


def _has_cutile() -> bool:
    """Whether the optional cuda.tile runtime (the ``[cutile]`` extra) is installed."""
    try:
        return importlib.util.find_spec("cuda.tile") is not None
    except ModuleNotFoundError:  # no ``cuda`` package at all
        return False


def make_case(T=2048, H=12, N=1, dim=128, lower_bound=-5.0, seed=7):
    """A production-gate KDA case: L2-normalised q/k, gate on (-5, 0), non-zero
    initial state. The gate range matters -- a kernel tuned at -1 can be 100%
    NaN at -5."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(T, H, dim, generator=g, device="cuda", dtype=torch.float32)
    k = torch.randn(T, H, dim, generator=g, device="cuda", dtype=torch.float32)
    q = (q / q.norm(dim=-1, keepdim=True)).to(torch.bfloat16)
    k = (k / k.norm(dim=-1, keepdim=True)).to(torch.bfloat16)
    v = torch.randn(T, H, dim, generator=g, device="cuda", dtype=torch.bfloat16) * 0.5
    raw = torch.randn(T, H, dim, generator=g, device="cuda", dtype=torch.float32)
    gate = (lower_bound * torch.sigmoid(raw)).contiguous()
    beta = torch.sigmoid(torch.randn(T, H, generator=g, device="cuda", dtype=torch.float32)).contiguous()
    state = (torch.randn(N, H, dim, dim, generator=g, device="cuda", dtype=torch.float32) * 0.05).contiguous()
    span = T // N
    bounds = [0]
    for i in range(N):
        bounds.append(bounds[-1] + (T - span * (N - 1) if i == N - 1 else span))
    cu = torch.tensor(bounds, device="cuda", dtype=torch.int32)
    return q, k, v, gate, beta, cu, state


def launched_kernels(fn):
    """Device kernels one call launches, busiest first."""
    from torch.profiler import ProfilerActivity, profile

    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    events = [e for e in prof.key_averages() if e.self_device_time_total > 0]
    return [e.key for e in sorted(events, key=lambda e: -e.self_device_time_total)]


@requires_hopper
@pytest.mark.parametrize("opt_in", [False, True])
def test_decay_split_preserves_moving_history(opt_in):
    # Each chunk hands the impulse to the new slowly decaying channel halfway
    # through. Even a -300 log2 budget fails with the fixed-channel reduction.
    import math

    t, d = 129, 128
    k = torch.zeros(t, d)
    v = torch.zeros_like(k)
    q = torch.zeros_like(k)
    raw = torch.full_like(k, 8)
    k[:, 4] = 1
    k[15, 4], k[15, 0], v[15, 0] = 0, 1, 1
    for token in range(16, t):
        chunk, offset = divmod(token - 16, 16)
        source = chunk % 2
        survivor = source if offset < 8 else 1 - source
        raw[token, survivor] = -8
        if offset == 7:
            k[token, :4], k[token, 4] = 0.5, 0
        q[token, survivor] = 1

    # Reference for the first value dimension, entirely on CPU. The five
    # nonzero key channels suffice and the constructed keys are unit vectors.
    beta_logit = math.log(7)
    beta = 0.875
    state = torch.zeros(5, dtype=torch.float64)
    expected = torch.empty(t, dtype=torch.float64)
    decay = (-5 * raw[:, :5].double().sigmoid()).exp()
    for token, key in enumerate(k[:, :5].double()):
        state *= decay[token]
        state += beta * key * (v[token, 0] - key.dot(state))
        expected[token] = q[token, :5].double().dot(state) / math.sqrt(d)
    q, k, v = (x[:, None].to(device="cuda", dtype=torch.bfloat16) for x in (q, k, v))
    kwargs = {"enable_gate_decay_split": True} if opt_in else {}
    out, final = kimi_delta_attention(
        q,
        k,
        v,
        raw[:, None].cuda(),
        torch.full((t, 1), beta_logit, device="cuda"),
        torch.tensor([0, t], dtype=torch.int32, device="cuda"),
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        a_log=torch.zeros(1, device="cuda"),
        dt_bias=torch.zeros(1, d, device="cuda"),
        output_final_state=True,
        plan_name=ENGINE,
        **kwargs,
    )
    torch.testing.assert_close(out[32:, 0, 0].cpu().double(), expected[32:], rtol=0.03, atol=0)
    torch.testing.assert_close(final[0, 0, 0, 1].item(), state[1].item(), rtol=0.03, atol=0)


@requires_hopper
def test_decay_split_truncated_history_replay():
    from determinism_utils import assert_replays
    from linear_attention.determinism import check_reference, pack, run, sequences

    inputs = pack(sequences("kda", (129,), heads=1, key_dim=128, value_dim=128))
    inputs["g"].zero_()
    inputs["beta"].zero_()
    options = dict(
        plan_name=ENGINE,
        batch_invariant=False,
        enable_gate_decay_split=True,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        a_log=torch.zeros(1, device="cuda"),
        dt_bias=torch.zeros(1, 128, device="cuda"),
    )
    result = assert_replays(lambda: run("kda", inputs, backward=False, **options))
    # Zero logits give log decay -2.5. Six 16-token chunks cross -300 in log2
    # space, so the last two pieces start without the incoming state.
    inputs["g"].fill_(-2.5)
    inputs["beta"].fill_(0.5)
    check_reference("kda", inputs, result, backward=False, l2norm_eps=1e-6)


@requires_hopper
def test_decay_split_requires_opt_in_and_bounded_inputs(monkeypatch):
    from cudnn.linear_attention.hopper import cuda_host

    launch = cuda_host.launch
    pieces = []

    def record(**kwargs):
        pieces.append(kwargs["pieces"])
        return launch(**kwargs)

    monkeypatch.setattr(cuda_host, "launch", record)
    q, k, v, g, beta, cu, _ = make_case(T=129, H=1)
    fused = dict(
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        a_log=torch.zeros(1, device="cuda"),
        dt_bias=torch.zeros(1, 128, device="cuda"),
    )
    for flags, expected in [
        ({}, 1),
        ({"enable_gate_decay_split": False}, 1),
        ({"enable_gate_decay_split": True}, 0),
        ({"enable_gate_decay_split": True, "batch_invariant": True}, 1),
        ({"enable_gate_decay_split": True, "use_qk_l2norm_in_kernel": False}, 1),
        ({"enable_gate_decay_split": True, "use_beta_sigmoid_in_kernel": False}, 1),
        ({"enable_gate_decay_split": True, "safe_gate": False, "a_log": None, "dt_bias": None}, 1),
    ]:
        kimi_delta_attention(q, k, v, g, beta, cu, plan_name=ENGINE, **(fused | flags))
        assert pieces[-1] == expected


@requires_hopper
def test_is_the_default_on_hopper():
    """An unpinned call picks the fused CUDA engine, not cuTile."""
    q, k, v, g, beta, cu, s0 = make_case()
    kernels = launched_kernels(lambda: kimi_delta_attention(q, k, v, g, beta, cu, initial_state=s0, output_final_state=True))
    assert any("kda_fused" in name for name in kernels), f"expected kda_fused, got {kernels[:3]}"


@requires_hopper
@pytest.mark.skipif(not _has_cutile(), reason="pins kda_cutile, which needs the optional cuda.tile runtime ([cutile] extra)")
def test_plan_name_still_overrides():
    """Ranking is a default, not a lock: naming another engine still runs it.

    Asserted positively -- that cuTile's own kernels ran -- because merely not
    seeing ``kda_fused`` would also pass if the call had fallen through to some
    unrelated engine.
    """
    q, k, v, g, beta, cu, s0 = make_case()
    kernels = launched_kernels(lambda: kimi_delta_attention(q, k, v, g, beta, cu, initial_state=s0, output_final_state=True, plan_name="kda_cutile"))
    assert any("chunk_" in name for name in kernels), f"expected cuTile chunk_* kernels, got {kernels[:3]}"
    assert not any("kda_fused" in name for name in kernels), f"plan_name ignored, got {kernels[:3]}"


@requires_hopper
def test_strided_inputs_are_not_misread():
    """A padded q slice and a padded initial_state must not change the answer.

    The kernels take addresses and never see a stride, so before the layout
    guard an ordinary fused-projection slice was read as if it were packed:
    reviewer-measured relative errors of 7.0 on o and 15.5/10.4 on o/state.
    """
    # Two sequences, so the padded state axis has extent > 1 -- a padded axis of
    # size 1 is still "contiguous" to torch and would not exercise anything.
    q, k, v, g, beta, cu, s0 = make_case(T=512, H=4, N=2)

    # q as a slice of a wider fused-projection buffer: innermost contiguous,
    # outer stride padded.
    wide_q = torch.empty(q.shape[0], q.shape[1] * 2, q.shape[2], dtype=q.dtype, device=q.device)
    wide_q[:, : q.shape[1]] = q
    strided_q = wide_q[:, : q.shape[1]]
    assert not strided_q.is_contiguous()

    wide_s = torch.empty(s0.shape[0], s0.shape[1] * 2, s0.shape[2], s0.shape[3], dtype=s0.dtype, device=s0.device)
    wide_s[:, : s0.shape[1]] = s0
    strided_s = wide_s[:, : s0.shape[1]]
    assert not strided_s.is_contiguous()

    ref_o, ref_fs = kimi_delta_attention(q, k, v, g, beta, cu, initial_state=s0, output_final_state=True, plan_name=ENGINE)[:2]
    got_o, got_fs = kimi_delta_attention(strided_q, k, v, g, beta, cu, initial_state=strided_s, output_final_state=True, plan_name=ENGINE)[:2]
    torch.cuda.synchronize()
    torch.testing.assert_close(got_o.float(), ref_o.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(got_fs, ref_fs, atol=2e-2, rtol=2e-2)


@requires_hopper
def test_absent_initial_state_is_zeroed_on_the_execution_stream():
    """Omitting initial_state must equal passing an explicit zero state.

    Run on a side stream after dirtying the allocator to catch accidental
    dependence on the contents or initialization order of temporary storage.
    """
    q, k, v, g, beta, cu, s0 = make_case(T=512, H=4)
    zeros = torch.zeros_like(s0)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        # Dirty the allocator so a recycled block is full of non-zeros.
        junk = torch.full_like(s0, 3.5)
        del junk
        seeded_o, seeded_fs = kimi_delta_attention(q, k, v, g, beta, cu, initial_state=zeros, output_final_state=True, plan_name=ENGINE)[:2]
        bare_o, bare_fs = kimi_delta_attention(q, k, v, g, beta, cu, output_final_state=True, plan_name=ENGINE)[:2]
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    torch.testing.assert_close(bare_o.float(), seeded_o.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(bare_fs, seeded_fs, atol=2e-2, rtol=2e-2)


@requires_hopper
def test_cached_plans_do_not_retain_optional_state(monkeypatch):
    from cudnn.linear_attention.ops import kda

    # Make both sequence counts new to the plan caches, regardless of test order.
    monkeypatch.setattr(kda, "fprop_cache", {})
    monkeypatch.setattr(kda, "bprop_cache", {})
    q, k, v, g, beta, one_seq, _ = make_case(T=256, H=4)
    q.requires_grad_()
    dy = torch.ones_like(q)
    four_seqs = torch.arange(0, 257, 64, device=q.device, dtype=torch.int32)

    def step(cu):
        out = kimi_delta_attention(q, k, v, g, beta, cu, plan_name=ENGINE)[0]
        torch.autograd.grad(out, q, dy)

    step(one_seq)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    for cu in (four_seqs, one_seq):
        step(cu)
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() <= baseline


@requires_hopper
@pytest.mark.parametrize("with_initial", [False, True], ids=["zero_seed", "with_seed"])
@pytest.mark.parametrize("with_final", [False, True], ids=["no_final", "with_final"])
def test_optional_states_match_explicit_states(with_initial, with_final):
    from determinism_utils import assert_bitwise, assert_replays

    q, k, v, g, beta, _, state = make_case(T=128, H=4, N=3)
    cu = torch.tensor([0, 0, 65, 128], device=q.device, dtype=torch.int32)
    inputs = tuple(x.requires_grad_() for x in (q, k, v, g, beta))
    state = (state if with_initial else torch.zeros_like(state)).requires_grad_()
    dy = torch.ones_like(q)
    ds = torch.ones_like(state) if with_final else torch.zeros_like(state)

    def run(initial, final):
        y, s = kimi_delta_attention(*inputs, cu, initial_state=initial, output_final_state=final, plan_name=ENGINE)[:2]
        leaves = (*inputs, state) if with_initial else inputs
        grads = torch.autograd.grad((y, s), leaves, (dy, ds)) if final else torch.autograd.grad(y, leaves, dy)
        result = dict(zip(("dq", "dk", "dv", "dg", "dbeta", "d_initial_state"), grads))
        result["out"] = y
        if with_final:
            result["final_state"] = s
        return result

    reference = run(state, True)
    replay = assert_replays(lambda: run(state if with_initial else None, with_final), repeats=2)
    assert_bitwise(replay, reference)


@requires_hopper
def test_cuda_graph_replays_without_optional_states():
    from determinism_utils import assert_bitwise

    q, k, v, g, beta, cu, _ = make_case(T=256, H=4, N=2)
    q.requires_grad_()
    dy = torch.ones_like(q)

    def step():
        y = kimi_delta_attention(q, k, v, g, beta, cu, plan_name=ENGINE)[0]
        return {"out": y, "dq": torch.autograd.grad(y, q, dy)[0]}

    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        step()
    torch.cuda.current_stream().wait_stream(warmup)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step()
    for _ in range(2):
        with torch.no_grad():
            q.neg_()
        expected = step()
        graph.replay()
        assert_bitwise(captured, expected)


@requires_hopper
def test_declined_graph_falls_through():
    """A head dim the sm90 kernels do not serve must not reach them.

    RED-then-green history: with ranking but no eligibility filter this launched
    the 128-only kernel on 64-dim tensors and raised an illegal memory access.

    Without the optional cuTile engine nothing on Hopper serves this graph, so
    the call must decline it, with the 128-only engine's own reason.
    """
    q, k, v, g, beta, cu, s0 = make_case(T=512, H=4, dim=64)
    if not _has_cutile():
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="kda_hopper_cuda: .*head dims must be 128"):
            kimi_delta_attention(q, k, v, g, beta, cu, initial_state=s0, output_final_state=True)
        return
    out, final_state = kimi_delta_attention(q, k, v, g, beta, cu, initial_state=s0, output_final_state=True)[:2]
    torch.cuda.synchronize()
    assert torch.isfinite(out).all() and torch.isfinite(final_state).all()
    kernels = launched_kernels(lambda: kimi_delta_attention(q, k, v, g, beta, cu, initial_state=s0, output_final_state=True))
    assert not any("kda_fused" in name for name in kernels), "the 128-only kernel served a 64-dim graph"


@requires_hopper
@pytest.mark.parametrize("shape", [(2048, 12, 1), (4096, 12, 1)], ids=["2048x12", "4096x12"])
def test_cuda_graph_capture_replays(shape):
    """The engine captures, and replay reproduces eager numerics.

    Capture is the answer to this path's host-dispatch cost, and it only works
    while steady state allocates and synchronises nothing -- so this fails the
    moment a per-call allocation creeps back in.
    """
    T, H, N = shape
    q, k, v, g, beta, cu, s0 = make_case(T=T, H=H, N=N)
    call = lambda: kimi_delta_attention(q, k, v, g, beta, cu, initial_state=s0, output_final_state=True, plan_name=ENGINE)  # noqa: E731

    # Warm everything that is lazy: NVRTC compile, graph build, plan buffers.
    for _ in range(5):
        eager_o, eager_fs = call()[:2]
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    with torch.cuda.graph(graph):
        captured_o, captured_fs = call()[:2]

    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(captured_o.float(), eager_o.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(captured_fs, eager_fs, atol=2e-2, rtol=2e-2)


@requires_hopper
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16], ids=["fp32_state", "bf16_state"])
@pytest.mark.parametrize("cu_dtype", [torch.int32, torch.int64], ids=["int32_cu", "int64_cu"])
@pytest.mark.parametrize("gate_dtype", [torch.float32, torch.bfloat16], ids=["fp32_gate", "bf16_gate"])
def test_serving_dtypes_reach_the_fused_kernel(state_dtype, cu_dtype, gate_dtype):
    """bf16 state, int64 cu_seqlens and a bf16 gate must all reach this engine.

    That combination is what FlashInfer and vLLM's Kimi path hand cuDNN. The
    kernel itself takes an int32 chunk table and fp32 gate/beta/state, so these
    are converted at execute; declining them instead sent the whole call to an
    engine roughly 3.5x slower. Both halves are asserted: that the fused kernel
    actually ran, and that converting did not change the answer.
    """
    q, k, v, g, beta, cu, s0 = make_case(T=512, H=4, N=2)

    ref_o, ref_fs = kimi_delta_attention(q, k, v, g, beta, cu, initial_state=s0, output_final_state=True, plan_name=ENGINE)[:2]

    call = lambda: kimi_delta_attention(  # noqa: E731
        q,
        k,
        v,
        g.to(gate_dtype),
        beta,
        cu.to(cu_dtype),
        initial_state=s0.to(state_dtype),
        output_final_state=True,
        plan_name=ENGINE,
    )
    got_o, got_fs = call()[:2]
    torch.cuda.synchronize()

    assert any("kda_fused" in name for name in launched_kernels(call)), "converted call left the fused engine"
    torch.testing.assert_close(got_o.float(), ref_o.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(got_fs.float(), ref_fs.float(), atol=3e-2, rtol=3e-2)


@requires_hopper
@pytest.mark.parametrize("seq_lens", [[65, 33], [0, 65, 0, 33], [17]], ids=["ragged", "with_empty", "single_short"])
def test_in_kernel_gate_masks_the_partial_tail(seq_lens):
    """The in-kernel safe gate and beta sigmoid must not touch padding rows.

    RED-then-green: the load predicate zero-fills rows past the end of a
    sequence, and the rest of the kernel relies on a padded gate being 0. Both
    fusions map 0 to something non-zero -- the gate to lb*sigmoid(ea*dt_bias),
    the sigmoid to 0.5 -- so an unmasked transform corrupts the chunk-cumulative
    decay of any PARTIAL tail chunk. Equal-length varlen shapes (2048 tokens over
    4 sequences) have no partial tail and never saw it; FlashInfer's [0, 65, 0,
    33] case did, as a 0.41 relative error on final_state.
    """
    total = sum(seq_lens)
    gen = torch.Generator(device="cuda").manual_seed(61)
    n = len(seq_lens)
    H = 4
    q = torch.randn(total, H, 128, generator=gen, device="cuda", dtype=torch.float32)
    q = (q / q.norm(dim=-1, keepdim=True)).to(torch.bfloat16)
    k = torch.randn(total, H, 128, generator=gen, device="cuda", dtype=torch.float32)
    k = (k / k.norm(dim=-1, keepdim=True)).to(torch.bfloat16)
    v = torch.randn(total, H, 128, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    raw = torch.randn(total, H, 128, generator=gen, device="cuda", dtype=torch.float32)
    beta_raw = torch.randn(total, H, generator=gen, device="cuda", dtype=torch.float32)
    a_log = 0.1 * torch.randn(H, generator=gen, device="cuda", dtype=torch.float32)
    dt_bias = 0.1 * torch.randn(H, 128, generator=gen, device="cuda", dtype=torch.float32)
    s0 = (torch.randn(n, H, 128, 128, generator=gen, device="cuda", dtype=torch.float32) * 0.05).contiguous()
    bounds, acc = [0], 0
    for length in seq_lens:
        acc += length
        bounds.append(acc)
    cu = torch.tensor(bounds, device="cuda", dtype=torch.int32)

    # The fused call: the kernel applies the safe gate and the beta sigmoid.
    fused_o, fused_fs = kimi_delta_attention(
        q,
        k,
        v,
        raw.contiguous(),
        beta_raw.contiguous(),
        cu,
        initial_state=s0,
        output_final_state=True,
        safe_gate=True,
        a_log=a_log,
        dt_bias=dt_bias,
        gate_lower_bound=-5.0,
        use_beta_sigmoid_in_kernel=True,
        plan_name=ENGINE,
    )[:2]

    # The same maths applied outside, then the plain contract. Any disagreement
    # is the fusion, since everything else is identical.
    g_pre = (-5.0 * torch.sigmoid(a_log.exp()[:, None] * (raw + dt_bias))).contiguous()
    beta_pre = torch.sigmoid(beta_raw).contiguous()
    ref_o, ref_fs = kimi_delta_attention(q, k, v, g_pre, beta_pre, cu, initial_state=s0, output_final_state=True, plan_name=ENGINE)[:2]
    torch.cuda.synchronize()

    torch.testing.assert_close(fused_o.float(), ref_o.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(fused_fs, ref_fs, atol=2e-2, rtol=2e-2)


@requires_hopper
@pytest.mark.parametrize(
    "magnitude,length",
    [(16, 1), (16, 4), (16, 8), (16, 16), (16, 64), (91, 1), (91, 4)],
    ids=["m16_t1", "m16_t4", "m16_t8", "m16_t16", "m16_t64", "m91_t1", "m91_t4"],
)
def test_steep_log_gate_matches_fp64(magnitude, length):
    """Unfloored log gates must not overflow the factored inverse-decay operand."""
    gen = torch.Generator(device="cuda").manual_seed(20261205 + length)
    heads = 2
    q = torch.randn(length, heads, 128, generator=gen, device="cuda", dtype=torch.float32)
    k = torch.randn(length, heads, 128, generator=gen, device="cuda", dtype=torch.float32)
    q = torch.nn.functional.normalize(q, dim=-1).bfloat16()
    k = torch.nn.functional.normalize(k, dim=-1).bfloat16()
    v = torch.randn(length, heads, 128, generator=gen, device="cuda", dtype=torch.bfloat16)
    gate = torch.full((length, heads, 128), -float(magnitude), device="cuda", dtype=torch.float32)
    beta = torch.full((length, heads), 0.5, device="cuda", dtype=torch.float32)
    cu = torch.tensor([0, length], device="cuda", dtype=torch.int32)

    out, final_state = kimi_delta_attention(q, k, v, gate, beta, cu, output_final_state=True, plan_name=ENGINE)[:2]
    ref_out, ref_final_state = kda_reference(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), gate.unsqueeze(0), beta.unsqueeze(0), cu_seqlens=cu)
    assert torch.isfinite(out).all()
    assert torch.isfinite(final_state).all()
    torch.testing.assert_close(out.float(), ref_out[0].float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(final_state, ref_final_state.float(), atol=3e-2, rtol=3e-2)


@requires_hopper
@pytest.mark.parametrize("magnitude", [16, 91], ids=["m16", "m91"])
def test_steep_log_gate_backward_matches_fp64(magnitude):
    """The public autograd path returns every finite, accurate steep-gate gradient."""
    length, heads = 64, 2
    gen = torch.Generator(device="cuda").manual_seed(20261208 + magnitude)
    q = torch.randn(length, heads, 128, generator=gen, device="cuda", dtype=torch.float32)
    k = torch.randn(length, heads, 128, generator=gen, device="cuda", dtype=torch.float32)
    q = torch.nn.functional.normalize(q, dim=-1).bfloat16()
    k = torch.nn.functional.normalize(k, dim=-1).bfloat16()
    v = torch.randn(length, heads, 128, generator=gen, device="cuda", dtype=torch.bfloat16)
    gate = torch.full((length, heads, 128), -float(magnitude), device="cuda", dtype=torch.float32)
    beta = torch.full((length, heads), 0.5, device="cuda", dtype=torch.float32)
    initial_state = torch.randn(1, heads, 128, 128, generator=gen, device="cuda", dtype=torch.float32) * 0.05
    cu = torch.tensor([0, length], device="cuda", dtype=torch.int32)
    tensors = (q, k, v, gate, beta)
    leaves = [tensor.detach().clone().requires_grad_(True) for tensor in tensors]
    state = initial_state.detach().clone().requires_grad_(True)

    out, final_state = kimi_delta_attention(*leaves, cu, initial_state=state, output_final_state=True, plan_name=ENGINE)[:2]
    d_out = torch.randn(out.shape, generator=gen, device=out.device, dtype=out.dtype)
    d_final_state = torch.randn(final_state.shape, generator=gen, device=final_state.device, dtype=final_state.dtype) * 0.1
    grads = torch.autograd.grad((out, final_state), (*leaves, state), (d_out, d_final_state))

    ref_leaves = [tensor.detach().double().requires_grad_(True) for tensor in tensors]
    ref_state = initial_state.double().requires_grad_(True)
    ref_out, ref_final_state = kda_reference(
        ref_leaves[0].unsqueeze(0),
        ref_leaves[1].unsqueeze(0),
        ref_leaves[2].unsqueeze(0),
        ref_leaves[3].unsqueeze(0),
        ref_leaves[4].unsqueeze(0),
        initial_state=ref_state,
        cu_seqlens=cu,
    )
    ref_grads = torch.autograd.grad(
        (ref_out, ref_final_state),
        (*ref_leaves, ref_state),
        (d_out.double().unsqueeze(0), d_final_state.double()),
    )
    for name, actual, expected in zip(("q", "k", "v", "gate", "beta", "initial_state"), grads, ref_grads):
        assert torch.isfinite(actual).all(), f"d{name} contains non-finite values"
        error = rms_ratio(actual, expected)
        assert error < 0.08, f"d{name} exceeds the BF16 gradient budget: {error:.6g}"
        for head in range(heads):
            head_error = rms_ratio(actual[:, head], expected[:, head])
            assert head_error < 0.08, f"d{name} head {head} exceeds the BF16 gradient budget: {head_error:.6g}"


@requires_hopper
def test_steep_log_gate_varlen_replay_batch_and_golden():
    """The direct steep path preserves state, packing, replay and the reference."""
    lengths = (16, 4, 8)
    total = sum(lengths)
    heads = 2
    gen = torch.Generator(device="cuda").manual_seed(20261207)
    q = torch.randn(total, heads, 128, generator=gen, device="cuda", dtype=torch.float32)
    k = torch.randn(total, heads, 128, generator=gen, device="cuda", dtype=torch.float32)
    q = torch.nn.functional.normalize(q, dim=-1).bfloat16()
    k = torch.nn.functional.normalize(k, dim=-1).bfloat16()
    v = torch.randn(total, heads, 128, generator=gen, device="cuda", dtype=torch.bfloat16)
    gate = torch.full((total, heads, 128), -16.0, device="cuda", dtype=torch.float32)
    beta = torch.full((total, heads), 0.5, device="cuda", dtype=torch.float32)
    initial_state = torch.randn(len(lengths), heads, 128, 128, generator=gen, device="cuda", dtype=torch.float32)
    cu = torch.tensor([0, 16, 20, 28], device="cuda", dtype=torch.int32)
    inputs = {"q": q, "k": k, "v": v, "gate": gate, "beta": beta, "initial_state": initial_state, "cu": cu}

    def run(current):
        out, final_state = kimi_delta_attention(
            current["q"],
            current["k"],
            current["v"],
            current["gate"],
            current["beta"],
            current["cu"],
            initial_state=current["initial_state"],
            output_final_state=True,
            batch_invariant=True,
            plan_name=ENGINE,
        )[:2]
        return {"out": out, "final_state": final_state}

    before = snapshot(inputs)
    actual = assert_replays(lambda: run(inputs), repeats=3)
    out, final_state = actual["out"], actual["final_state"]
    assert_bitwise(inputs, before, "inputs changed")
    assert torch.isfinite(out).all()
    assert torch.isfinite(final_state).all()

    alone = dict(inputs)
    alone.update(q=q[:16], k=k[:16], v=v[:16], gate=gate[:16], beta=beta[:16], initial_state=initial_state[:1], cu=cu[[0, 1]])
    alone_result = run(alone)
    alone_out, alone_state = alone_result["out"], alone_result["final_state"]
    assert_bitwise(
        {"out": alone_out, "final_state": alone_state},
        {"out": out[:16], "final_state": final_state[:1]},
        "first sequence alone vs packed",
    )

    ref_out, ref_state = kda_reference(
        q.unsqueeze(0),
        k.unsqueeze(0),
        v.unsqueeze(0),
        gate.unsqueeze(0),
        beta.unsqueeze(0),
        initial_state=initial_state,
        cu_seqlens=cu,
    )
    torch.testing.assert_close(out.float(), ref_out[0].float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(final_state, ref_state.float(), atol=3e-2, rtol=3e-2)
    assert_golden("kda-sm90-steep-fwd-bf16", inputs, actual)
