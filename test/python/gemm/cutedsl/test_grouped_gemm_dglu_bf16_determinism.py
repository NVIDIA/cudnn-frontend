# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic dprob for the BF16 grouped dGLU kernel (SM100 family).

By default each N-tile adds its ``dprob[token]`` partial with an fp32 atomic, so dprob depends on
tile arrival order once N spans more than one 256-wide tile. ``deterministic=True`` gives each
(token, N-tile) partial its own fp32 slot and sums the slots in a fixed order on the launch stream.

The suite covers all three activations, dense and discrete weights, the static and dynamic schedulers,
ragged and empty experts, capacity past the last expert, natural-rank tensors and both GLU branch
orders. dprob and D are compared as raw bytes across replays under concurrent work and across expert
reordering, duplication and neighbor changes; the reference and the atomic path are separate
numerical checks. Only dprob is a reduction output: D is written by one tile and was deterministic
already, and dbias (an atomic BF16 reduction) is rejected under the flag.
"""

import pytest
import torch

from cuda.bindings import driver as cuda

import cudnn
from cudnn.frost.buffers import cutedsl_state, cutedsl_too_old
from determinism_utils import assert_bitwise, assert_replays
from test_utils import torch_fork_set_rng
from gemm.cutedsl.test_grouped_gemm_dglu_bf16_utils import assert_grouped_gemm_dglu_close, grouped_gemm_dglu_bf16_reference

pytestmark = pytest.mark.L0

# Unequal experts with an empty one, then capacity past the last offset the kernel never addresses.
GROUP_M = (512, 0, 256, 768)
TAIL_M = 256
N, K = 1024, 256  # four 256-wide N tiles per token
ACTIVATIONS = [("dswiglu", 0.0), ("dgeglu", 1.0), ("dsituglu", 0.0)]


@pytest.fixture(autouse=True)
def require_sm100_family():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10 or cutedsl_too_old(cutedsl_state()[1]):
        pytest.skip("requires an SM100-family GPU and CuTe DSL>=4.7.0")


def make_problem(group_m=GROUP_M, tail_m=TAIL_M, n=N, k=K, seed=0):
    """BF16 dGLU inputs in the kernel-facing ranks; b_reference is (experts, n, k)."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    experts = len(group_m)
    m = sum(group_m) + tail_m

    def randn(*shape, scale):
        return torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16) * scale

    b_reference = randn(experts, n, k, scale=0.125)
    offsets = torch.tensor(group_m, dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)
    return {
        "a": randn(1, m, k, scale=0.125).permute(1, 2, 0),
        "b": b_reference.permute(1, 2, 0),
        "b_reference": b_reference,
        "b_ptrs": torch.tensor([b_reference[e].data_ptr() for e in range(experts)], dtype=torch.int64, device="cuda"),
        "c": randn(1, m, 2 * n, scale=0.5).permute(1, 2, 0),
        "offsets": offsets,
        "alpha": torch.linspace(0.75, -1.25, experts, device="cuda"),
        "beta": torch.linspace(1.5, -0.5, experts, device="cuda"),
        "prob": torch.linspace(-0.75, 0.875, m, device="cuda").view(m, 1, 1),
        "n": n,
        "experts": experts,
        "valid_m": int(offsets[-1].item()),
    }


def run(p, act_func, *, deterministic, discrete=False, use_dynamic_sched=False, dprob=None, **kwargs):
    """One wrapper call on fresh outputs; dprob is caller-owned and accumulated into."""
    weights = dict(b_ptrs=p["b_ptrs"], n=p["n"], b_dtype=torch.bfloat16) if discrete else dict(b_tensor=p["b"])
    return cudnn.grouped_gemm_dglu_wrapper_sm100(
        a_tensor=p["a"],
        c_tensor=p["c"],
        sfa_tensor=None,
        padded_offsets=p["offsets"],
        alpha_tensor=p["alpha"],
        beta_tensor=p["beta"],
        prob_tensor=p["prob"],
        dprob_tensor=torch.zeros_like(p["prob"]) if dprob is None else dprob,
        d_dtype=torch.bfloat16,
        act_func=act_func,
        use_dynamic_sched=use_dynamic_sched,
        deterministic=deterministic,
        **weights,
        **kwargs,
    )


def outputs(result, valid_m):
    """dprob in full; D up to the last expert offset (capacity past it is unspecified)."""
    return {"dprob": result["dprob_tensor"], "d_row": result["d_row_tensor"][:valid_m]}


@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize("use_dynamic_sched", [False, True], ids=["static_sched", "dynamic_sched"])
@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@pytest.mark.parametrize("act_func,linear_offset", ACTIVATIONS, ids=[a for a, _ in ACTIVATIONS])
def test_bf16_deterministic_dprob(act_func, linear_offset, discrete, use_dynamic_sched):
    """Bit-exact dprob over replays, same D as the atomic path, and the reference's values."""
    from cudnn.gemm.cutedsl.grouped.dglu import api as dglu_api

    if act_func == "dsituglu" and torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("BF16 dsituglu requires SM100/SM103")
    p = make_problem()
    valid_m = p["valid_m"]
    launch = dict(discrete=discrete, use_dynamic_sched=use_dynamic_sched)
    atomic = {name: t.clone() for name, t in outputs(run(p, act_func, deterministic=False, **launch), valid_m).items()}
    # Eight runs on fresh outputs with concurrent work on another stream; raw bytes.
    det = assert_replays(lambda: outputs(run(p, act_func, deterministic=True, **launch), valid_m))

    plans = [o._implementation for o in dglu_api._cache_of_GroupedGemmDgluSm100Objects.values() if getattr(o._implementation, "_deterministic", False)]
    assert any(getattr(plan, "_dprob_slots", None) == N // 256 for plan in plans), "the deterministic slot path did not compile"
    assert torch.count_nonzero(det["dprob"][:valid_m]).item() > 0
    # D has one writer per element; the flag must leave it byte-identical.
    assert_bitwise({"d_row": det["d_row"]}, {"d_row": atomic["d_row"]}, "deterministic vs atomic")
    # dprob equals the atomic sum up to fp32 reordering of four partials.
    torch.testing.assert_close(det["dprob"], atomic["dprob"], rtol=1e-4, atol=1e-4)
    # Nothing is added past the last expert offset.
    assert_bitwise({"tail": det["dprob"][valid_m:]}, {"tail": torch.zeros_like(det["dprob"][valid_m:])})

    ref_d, ref_dprob, _ = grouped_gemm_dglu_bf16_reference(p, act_func=act_func, linear_offset=linear_offset, generate_dbias=False)
    assert_grouped_gemm_dglu_close(det["dprob"][:valid_m], ref_dprob[:valid_m])
    assert_grouped_gemm_dglu_close(det["d_row"], ref_d[:valid_m])


@torch_fork_set_rng(seed=1)
@pytest.mark.parametrize(
    "act_func,glu_layout,situ_options",
    [pytest.param(act_func, layout, {}, id=f"{act_func}-{layout}") for act_func, _ in ACTIVATIONS for layout in ("interleaved_32", "gate_then_up")]
    + [pytest.param("dsituglu", "gate_then_up", dict(situ_beta1=2.5, situ_beta2=10.0), id="dsituglu-gate_then_up-custom-beta")],
)
def test_bf16_deterministic_dprob_expert_batch_invariance(act_func, glu_layout, situ_options):
    """An expert's dprob and D bytes do not depend on which experts share the launch."""
    cc = torch.cuda.get_device_capability()
    if act_func == "dsituglu" and cc not in ((10, 0), (10, 3)):
        pytest.skip("BF16 dsituglu requires SM100/SM103")
    if glu_layout == "gate_then_up" and (cc not in ((10, 0), (10, 3), (10, 7)) or (cc == (10, 7) and act_func != "dswiglu")):
        pytest.skip("BF16 gate_then_up dGLU requires SM100/SM103 (or SM107 for dswiglu)")
    group_m = (512, 256, 768)
    p = make_problem(group_m=group_m, tail_m=0, seed=1)
    # Natural ranks: A (m, k), C (m, 2n), prob/dprob (m,), B (experts, n, k).
    a, c, prob = p["a"].squeeze(-1), p["c"].squeeze(-1), p["prob"].view(-1)
    if glu_layout == "gate_then_up":
        c = c.view(c.shape[0], -1, 2, 32).transpose(1, 2).reshape(c.shape).contiguous()
    saved = {"a": a.clone(), "c": c.clone(), "b": p["b_reference"].clone(), "prob": prob.clone()}
    begins = [0, *torch.tensor(group_m).cumsum(0).tolist()]

    def invoke(order, a=a, c=c):
        rows = torch.cat([torch.arange(begins[e], begins[e + 1], device="cuda") for e in order])
        sizes = torch.tensor([group_m[e] for e in order], dtype=torch.int32, device="cuda")
        result = cudnn.grouped_gemm_dglu_wrapper_sm100(
            a_tensor=a[rows].contiguous(),
            b_tensor=p["b_reference"][list(order)].contiguous(),
            c_tensor=c[rows].contiguous(),
            sfa_tensor=None,
            padded_offsets=sizes.cumsum(0, dtype=torch.int32),
            alpha_tensor=p["alpha"][list(order)].contiguous(),
            beta_tensor=p["beta"][list(order)].contiguous(),
            prob_tensor=prob[rows].contiguous(),
            dprob_tensor=torch.zeros_like(prob[rows]),
            d_dtype=torch.bfloat16,
            act_func=act_func,
            glu_layout=glu_layout,
            use_dynamic_sched=True,
            deterministic=True,
            **situ_options,
        )
        return {name: t.clone() for name, t in outputs(result, len(rows)).items()}, rows

    if situ_options:
        packed = assert_replays(lambda: invoke((0, 1, 2))[0], repeats=4)
    else:
        packed, _ = invoke((0, 1, 2))
    for order in ((2,), (2, 0, 1), (1, 1)):  # alone, reordered, duplicated
        result, rows = invoke(order)
        assert_bitwise(result, {name: t[rows] for name, t in packed.items()}, f"order {order}")
    # Neighbor isolation: change expert 1's tokens; experts 0 and 2 keep their bytes.
    neighbor_a, neighbor_c = a.clone(), c.clone()
    neighbor_a[begins[1] : begins[2]].zero_()
    neighbor_c[begins[1] : begins[2]].fill_(0.25)
    changed, _ = invoke((0, 1, 2), a=neighbor_a, c=neighbor_c)
    for e in (0, 2):
        rows = slice(begins[e], begins[e + 1])
        assert_bitwise({k: t[rows] for k, t in changed.items()}, {k: t[rows] for k, t in packed.items()}, f"expert {e}")
    for name, tensor in (("a", a), ("c", c), ("b", p["b_reference"]), ("prob", prob)):
        assert_bitwise({name: tensor}, {name: saved[name]}, "inputs mutated")


@torch_fork_set_rng(seed=2)
@pytest.mark.parametrize("busy", ["current_stream", "launch_stream"])
def test_bf16_deterministic_dprob_on_launch_stream(busy):
    """The slots are zeroed and reduced on the launch stream. A busy current stream would let the
    zero-fill land after the kernel; a busy launch stream would let the reduction run before it."""
    p = make_problem(seed=2)
    expected = run(p, "dswiglu", deterministic=True)["dprob_tensor"].clone()  # also compiles
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        dprob = torch.zeros_like(p["prob"])  # the caller orders its own dprob before the launch
        if busy == "launch_stream":
            torch.cuda._sleep(200_000_000)
    if busy == "current_stream":
        torch.cuda._sleep(200_000_000)
    actual = run(p, "dswiglu", deterministic=True, dprob=dprob, current_stream=cuda.CUstream(side.cuda_stream))["dprob_tensor"]
    torch.cuda.synchronize()
    assert_bitwise({"dprob": actual}, {"dprob": expected})


def test_bf16_deterministic_rejects_dbias():
    p = make_problem(group_m=(256,), tail_m=0, n=512)
    with pytest.raises(NotImplementedError, match="deterministic dprob is implemented only for torch tensors without dbias"):
        run(p, "dswiglu", deterministic=True, generate_dbias=True)


def test_bf16_deterministic_rejects_jax():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    p = make_problem(group_m=(256,), tail_m=0, n=512)

    def to_jax(tensor):
        host = tensor.cpu()
        return jnp.asarray(host.float().numpy()).astype(jnp.bfloat16) if host.dtype == torch.bfloat16 else jnp.asarray(host.numpy())

    arrays = {name: to_jax(p[name]) for name in ("a", "c", "offsets", "alpha", "beta", "prob")}
    weight = to_jax(p["b_reference"][0])
    # Packed uint8 pointers: JAX without x64 mode would narrow an int64 array.
    ptrs = jax.block_until_ready(jnp.asarray(torch.tensor([weight.unsafe_buffer_pointer()], dtype=torch.int64).numpy().view("uint8")))
    with pytest.raises(NotImplementedError, match="deterministic=True is implemented only with torch tensors"):
        cudnn.grouped_gemm_dglu_wrapper_sm100(
            a_tensor=arrays["a"],
            c_tensor=arrays["c"],
            sfa_tensor=None,
            padded_offsets=arrays["offsets"],
            alpha_tensor=arrays["alpha"],
            beta_tensor=arrays["beta"],
            prob_tensor=arrays["prob"],
            dprob_tensor=jnp.zeros(arrays["prob"].shape, dtype=jnp.float32),
            b_ptrs=ptrs,
            n=p["n"],
            b_dtype="bfloat16",
            d_dtype="bfloat16",
            deterministic=True,
        )


@pytest.mark.L1
@torch_fork_set_rng(seed=3)
@pytest.mark.parametrize("use_dynamic_sched", [False, True], ids=["static_sched", "dynamic_sched"])
def test_bf16_deterministic_dprob_at_scale(use_dynamic_sched):
    """DeepSeek-V3-like FC2 dgrad (N=2048, 8 experts x 1024 tokens), where the atomic dprob varies."""
    p = make_problem(group_m=(1024,) * 8, tail_m=0, n=2048, k=1024, seed=3)
    launch = dict(discrete=True, use_dynamic_sched=use_dynamic_sched)
    atomic = outputs(run(p, "dswiglu", deterministic=False, **launch), p["valid_m"])
    det = assert_replays(lambda: outputs(run(p, "dswiglu", deterministic=True, **launch), p["valid_m"]))
    assert_bitwise({"d_row": det["d_row"]}, {"d_row": atomic["d_row"]})
    torch.testing.assert_close(det["dprob"], atomic["dprob"], rtol=1e-3, atol=1e-3)


def test_bf16_dglu_elected_exit_join_contract():
    import cutlass
    from cudnn.gemm.cutedsl.grouped.dglu.moe_grouped_gemm_dglu_dbias import MoEGroupedGemmDgluDbiasBf16Kernel
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode

    options = dict(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vectorized_f32=False,
        expert_cnt=1,
        weight_mode=MoEWeightMode.DENSE,
        deterministic=True,
        use_pdl=True,
    )
    assert not MoEGroupedGemmDgluDbiasBf16Kernel(**options).pdl_elected_exit_join
    for override in (
        {"use_pdl": False},
        {"deterministic": False},
        {"use_dynamic_sched": True},
        {"weight_mode": MoEWeightMode.DISCRETE},
        {"use_dynamic_sched": True, "streaming_signal_capacity": 4},
    ):
        with pytest.raises(ValueError, match="pdl_elected_exit_join"):
            MoEGroupedGemmDgluDbiasBf16Kernel(**(options | override), pdl_elected_exit_join=True)


def _check_bf16_dglu_elected_exit_join_replays(clusters, generate_dprob=True, swiglu_limit=None):
    """D and every FP32 dprob slot retain their bytes, and the whole grid joins an independent predecessor."""
    import cutlass
    from cutlass import cute
    from cutlass.cute.nvgpu import OperandMajorMode
    from cutlass.cute.runtime import from_dlpack, make_fake_stream
    from cudnn.gemm.cutedsl.grouped.dglu.moe_grouped_gemm_dglu_dbias import MoEGroupedGemmDgluDbiasBf16Kernel
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode
    from determinism_utils import snapshot
    from pdl_dependent_copy import DependentCopy, EarlyReleaseWriter

    p = make_problem(group_m=(512, 0, 256) if generate_dprob else (768,), tail_m=0, n=512, k=512, seed=17)
    m, n = p["valid_m"], p["n"]
    if swiglu_limit is not None:
        # An exact FP32 GEMM midpoint and BF16 inputs isolate the raw clamp edges.
        p["a"].zero_()
        p["a"][:, :2, :].fill_(1)
        p["b_reference"].zero_()
        p["b_reference"][:, :, 0].fill_(1)
        p["b_reference"][:, :, 1].fill_(2**-8)
        p["alpha"].fill_(1)
        p["beta"].fill_(1)
        p["prob"].fill_(1)
        gate = torch.tensor([-12, -10, -1, 0, 1, 9.9375, 10, 10.0625], device="cuda", dtype=torch.bfloat16).repeat(m, n // 8)
        up = torch.tensor([-10.0625, -10, -9.9375, -1, 0, 1, 10, 10.0625], device="cuda", dtype=torch.bfloat16).repeat(m, n // 8)
        p["c"].squeeze(-1).copy_(torch.stack((gate.reshape(m, -1, 32), up.reshape(m, -1, 32)), dim=2).reshape(m, 2 * n))
    workspace = torch.zeros(128, dtype=torch.uint8, device="cuda")
    d = torch.empty_like(p["c"])
    slots = torch.zeros(m, n // 256, 1, dtype=torch.float32, device="cuda")
    tensors = [p[name] for name in ("a", "b", "c")] + [d] + [p[name] for name in ("offsets", "alpha", "beta", "prob")] + [slots, workspace]
    inputs = {name: p[name] for name in ("a", "b", "c", "offsets", "alpha", "beta", "prob")}
    saved_inputs = snapshot(inputs)

    def compile_kernel(elected):
        kernel = MoEGroupedGemmDgluDbiasBf16Kernel(
            acc_dtype=cutlass.Float32,
            use_2cta_instrs=True,
            mma_tiler_mn=(256, 256),
            cluster_shape_mn=(2, 1),
            vectorized_f32=False,
            expert_cnt=p["experts"],
            weight_mode=MoEWeightMode.DENSE,
            deterministic=True,
            use_pdl=elected,
            launch_pdl_dependents_at_entry=elected,
            pdl_elected_exit_join=elected,
            generate_dprob=generate_dprob if elected else True,
            act_func="dgeglu" if swiglu_limit is not None else "dswiglu",
            glu_clamp_max=swiglu_limit or 7.0,
            glu_clamp_min=-(swiglu_limit or 7.0),
            geglu_alpha=1.0,
        )

        @cute.jit
        def launch(a, b, c, d, ends, alpha, beta, prob, dprob, ws, stream):
            kernel(
                a,
                b,
                cutlass.Int32(0),
                cutlass.Int32(0),
                cutlass.Int64(0),
                OperandMajorMode.K,
                ws.iterator,
                c,
                d,
                ends,
                alpha,
                beta,
                prob,
                dprob,
                cutlass.Float32(0),
                None,
                clusters,
                stream,
            )

        views = [from_dlpack(t, assumed_align=128 if t is workspace else 4 if t is p["offsets"] else 16, enable_tvm_ffi=True) for t in tensors]
        return cute.compile(launch, *views, make_fake_stream(use_tvm_ffi_env_stream=False), options="--enable-tvm-ffi")

    serial, elected = compile_kernel(False), compile_kernel(True)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    serial(*tensors, stream)
    expected = snapshot({"d": d, "slots": slots})
    if swiglu_limit is None:
        ref_d, ref_dp, _ = grouped_gemm_dglu_bf16_reference(p, act_func="dswiglu", linear_offset=0.0, generate_dbias=False)
    else:
        da = (p["a"].squeeze(-1).double() @ p["b_reference"][0].double().T).float()
        raw = p["c"].squeeze(-1).float().reshape(m, -1, 2, 32)
        raw_gate, raw_up = raw[:, :, 0].reshape(m, n), raw[:, :, 1].reshape(m, n)
        gate, up = raw_gate.clamp(max=swiglu_limit), raw_up.clamp(-swiglu_limit, swiglu_limit)
        sigmoid = gate.sigmoid()
        dg = da * up * sigmoid * (1 + gate * (1 - sigmoid)) * (raw_gate <= swiglu_limit)
        du = da * gate * sigmoid * ((raw_up >= -swiglu_limit) & (raw_up <= swiglu_limit))
        ref_d = torch.stack((dg.reshape(m, -1, 32), du.reshape(m, -1, 32)), dim=2).reshape(m, 2 * n, 1)
        ref_dp = (da * gate * sigmoid * up).sum(-1).reshape(m, 1, 1)
    assert_grouped_gemm_dglu_close(expected["d"], ref_d)
    assert_grouped_gemm_dglu_close(expected["slots"].sum(dim=1, keepdim=True), ref_dp)
    src = torch.full((1 << 20,), 0x5A, device="cuda", dtype=torch.uint8)
    produced, joined = torch.empty_like(src), torch.empty_like(src)
    copied_d = torch.empty_like(d)
    # D is a dense (M, 2N, 1) permutation of (1, M, 2N). Remove the
    # singleton's non-unit final stride before reinterpreting its bytes.
    # These aliases share physical storage; no copy may serialize the PDL chain.
    d_storage, copied_storage = d.squeeze(-1), copied_d.squeeze(-1)
    for original, storage in ((d, d_storage), (copied_d, copied_storage)):
        assert storage.is_contiguous() and storage.numel() == original.numel()
        assert storage.data_ptr() == original.data_ptr()
    writer, copy, output_copy = EarlyReleaseWriter(src.device), DependentCopy(src.device), DependentCopy(src.device)
    writer(src, produced)
    copy(produced, joined)
    output_copy(d_storage, copied_storage)
    torch.cuda.synchronize()
    for replay in range(3):
        d.fill_(float("nan"))
        # A subnormal canary detects writes even if a computed zero is atomically added.
        slots.view(torch.int32).fill_(0 if generate_dprob else 1)
        produced.zero_()
        joined.zero_()
        copied_d.fill_(float("nan"))
        torch.cuda._sleep(1_000_000)
        writer(src, produced)
        elected(*tensors, stream)
        output_copy(d_storage, copied_storage)
        copy(produced, joined)
        assert_bitwise(snapshot({"d": d}), {"d": expected["d"]}, f"elected dGLU replay {replay}")
        if generate_dprob:
            assert_bitwise({"slots": slots}, {"slots": expected["slots"]}, f"elected dprob replay {replay}")
        else:
            assert torch.all(slots.view(torch.int32) == 1), "disabled dprob wrote its unused slots"
        assert_bitwise({"d": copied_d, "joined": joined}, {"d": expected["d"], "joined": src}, "dGLU output and predecessor join")
    assert_bitwise(inputs, saved_inputs, "elected dGLU inputs unchanged")


@pytest.mark.parametrize("clusters", [1, 4], ids=["one-cluster", "many-clusters"])
def test_bf16_dglu_elected_exit_join_replays(clusters):
    _check_bf16_dglu_elected_exit_join_replays(clusters)


def test_bf16_dglu_shared_nodprob_contract():
    import cutlass
    from cudnn.gemm.cutedsl.grouped.dglu.moe_grouped_gemm_dglu_dbias import MoEGroupedGemmDgluDbiasBf16Kernel
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode

    options = dict(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vectorized_f32=False,
        expert_cnt=1,
        weight_mode=MoEWeightMode.DENSE,
        deterministic=True,
    )
    assert MoEGroupedGemmDgluDbiasBf16Kernel(**options).generate_dprob
    assert not MoEGroupedGemmDgluDbiasBf16Kernel(**options, generate_dprob=False).generate_dprob
    assert not MoEGroupedGemmDgluDbiasBf16Kernel(**options, act_func="dgeglu", generate_dprob=False).generate_dprob
    for override in (
        {"act_func": "dsituglu"},
        {"expert_cnt": 2},
        {"weight_mode": MoEWeightMode.DISCRETE},
        {"use_dynamic_sched": True},
        {"streaming_signal_capacity": 4},
        {"deterministic": False},
    ):
        with pytest.raises(ValueError, match="generate_dprob=False"):
            MoEGroupedGemmDgluDbiasBf16Kernel(**(options | override), generate_dprob=False)


@pytest.mark.parametrize("swiglu_limit", [None, 10.0], ids=["unclamped", "clamp10"])
@pytest.mark.parametrize("clusters", [1, 4], ids=["one-cluster", "many-clusters"])
def test_bf16_dglu_shared_nodprob_reference_and_replay(clusters, swiglu_limit):
    """Shared D stays byte-identical to stock and its dprob allocation is entirely untouched."""
    _check_bf16_dglu_elected_exit_join_replays(clusters, generate_dprob=False, swiglu_limit=swiglu_limit)
