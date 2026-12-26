# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contiguous MXFP8 JAX parity with the established torch kernel entry points."""

from functools import partial

import numpy as np
import pytest

jax = pytest.importorskip("jax")
ml_dtypes = pytest.importorskip("ml_dtypes")
torch = pytest.importorskip("torch")
import jax.numpy as jnp
from cudnn.frost.buffers import cutedsl_arch_requirement_error

from cudnn.gemm.cutedsl.grouped.dswiglu.jax_api import grouped_gemm_dswiglu
from cudnn.gemm.cutedsl.grouped.swiglu.jax_api import grouped_gemm_swiglu

from gemm.jax.test_gemm_amax_jax import skip_unless_sm100

pytestmark = pytest.mark.L0

JAX_ENTRY = {"swiglu": grouped_gemm_swiglu, "dswiglu": grouped_gemm_dswiglu}


def skip_unless_situ_supported():
    skip_unless_sm100()
    from cudnn.tensor_adapter import get_compute_capability

    if get_compute_capability() not in ((10, 0), (10, 3)):
        pytest.skip("JAX SiTU-GLU requires SM100/SM103")


def problem(backward, experts, flat_sf, bf16_prob, n=256):
    rng = np.random.default_rng(796)
    m, k = experts * 256, 256
    arrays = dict(
        a_tensor=rng.integers(-2, 3, (m, k)).astype(ml_dtypes.float8_e4m3fn),
        b_tensor=rng.integers(-2, 3, (experts, n, k)).astype(ml_dtypes.float8_e4m3fn),
        sfa_tensor=rng.integers(125, 129, (1, m // 128, k // 128, 32, 4, 4), dtype=np.uint8),
        sfb_tensor=rng.integers(125, 129, (experts, n // 128, k // 128, 32, 4, 4), dtype=np.uint8),
        padded_offsets=np.arange(256, m + 1, 256, dtype=np.int32),
        alpha_tensor=rng.uniform(0.5, 1.5, experts).astype(np.float32),
        prob_tensor=rng.integers(1, 3, m).astype(ml_dtypes.bfloat16 if bf16_prob else np.float32),
        norm_const_tensor=np.array([0.01], np.float32),
    )
    if backward:
        arrays.update(c_tensor=rng.uniform(-2, 2, (m, 2 * n)).astype(ml_dtypes.bfloat16), beta_tensor=np.ones(experts, np.float32))
    if flat_sf:
        for name in ("sfa_tensor", "sfb_tensor"):
            arrays[name] = arrays[name].reshape(-1)
    return arrays


def block_scaled_problem(data_format, experts, n=512, backward=False):
    """Operands for "mxfp8", "nvfp4" (E4M3 scales per 16) or "mxfp4" (E8M0 scales per 32); FP4 is packed uint8."""
    arrays = problem(backward, experts, True, False, n=n)
    del arrays["norm_const_tensor"]
    if data_format == "mxfp8":
        return arrays, 32
    rng = np.random.default_rng(797)
    m, k = arrays["a_tensor"].shape
    sf_vec_size, sf_low, sf_dtype = (16, 0x30, ml_dtypes.float8_e4m3fn) if data_format == "nvfp4" else (32, 125, ml_dtypes.float8_e8m0fnu)
    rest_k = k // (4 * sf_vec_size)
    arrays.update(
        a_tensor=rng.integers(0, 256, (m, k // 2), dtype=np.uint8),
        b_tensor=rng.integers(0, 256, (experts, n, k // 2), dtype=np.uint8),
        sfa_tensor=rng.integers(sf_low, sf_low + 4, (1, m // 128, rest_k, 32, 4, 4), dtype=np.uint8).view(sf_dtype),
        sfb_tensor=rng.integers(sf_low, sf_low + 4, (experts, n // 128, rest_k, 32, 4, 4), dtype=np.uint8).view(sf_dtype),
    )
    return arrays, sf_vec_size


def poison_allocator():
    """Fill freed JAX device memory so an output the kernel never writes cannot read back as zeros."""
    for _ in range(8):
        jax.block_until_ready(jnp.full((1 << 22,), 0x55, jnp.uint8))


def torch_inputs(arrays):
    result = {}
    for name, array in arrays.items():
        if name.startswith("sf"):
            sf_dtype = torch.float8_e4m3fn if array.dtype == ml_dtypes.float8_e4m3fn else torch.float8_e8m0fnu
            tensor = torch.from_numpy(array.view(np.uint8)).cuda().view(sf_dtype)
        elif array.dtype == np.uint8:
            tensor = torch.from_numpy(array).cuda().view(torch.float4_e2m1fn_x2)
        elif array.dtype == ml_dtypes.float8_e4m3fn:
            tensor = torch.from_numpy(array.view(np.uint8)).cuda().view(torch.float8_e4m3fn)
        elif array.dtype == ml_dtypes.bfloat16:
            tensor = torch.from_numpy(array.view(np.uint16)).cuda().view(torch.bfloat16)
        else:
            tensor = torch.from_numpy(array).cuda()
        result[name] = tensor
    return result


def assert_outputs(result, reference):
    from cudnn.api_base import TupleDict

    assert isinstance(result, TupleDict)
    assert tuple(result.keys()) == tuple(reference.keys())
    assert all(value is result[i] for i, value in enumerate(result))
    jax.block_until_ready(result)
    for name, expected in reference.items():
        if expected is None:
            assert result[name] is None
        elif name == "dprob_tensor":
            np.testing.assert_allclose(np.asarray(result[name]), expected.cpu().numpy(), rtol=1e-4, atol=1e-4)
        else:
            actual = np.asarray(result[name])
            assert actual.shape == tuple(expected.shape)
            np.testing.assert_array_equal(actual.view(np.uint8), expected.contiguous().view(torch.uint8).cpu().numpy())


@pytest.mark.parametrize("backward", [False, True], ids=["swiglu", "dswiglu"])
@pytest.mark.parametrize("experts", [1, 4])
@pytest.mark.parametrize("flat_sf,bf16_prob,discrete_col_sfd", [(False, False, False), (True, True, True)])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["namespace", "wrapper"])
def test_canonical_jax_parity(backward, experts, flat_sf, bf16_prob, discrete_col_sfd, shared_wrapper, monkeypatch):
    skip_unless_sm100()
    import cudnn

    if backward:
        import cudnn.gemm.cutedsl.grouped.dswiglu.api as eager_api

        monkeypatch.setattr(eager_api, "_cache_of_GroupedGemmDswigluSm100Objects", {})
    # Expert-packed column scales differ from the regular layout only across several 128-row atom blocks.
    arrays = problem(backward, experts, flat_sf, bf16_prob, n=512 if discrete_col_sfd else 256)
    name = "dswiglu" if backward else "swiglu"
    eager = getattr(cudnn, f"grouped_gemm_{name}_wrapper_sm100")
    bridge = partial(eager, d_dtype=ml_dtypes.float8_e4m3fn, sf_vec_size=32) if shared_wrapper else JAX_ENTRY[name]
    bridge = partial(bridge, discrete_col_sfd=discrete_col_sfd)
    eager = partial(eager, d_dtype=torch.float8_e4m3fn, sf_vec_size=32, discrete_col_sfd=discrete_col_sfd)
    reference = eager(**torch_inputs(arrays))
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    assert_outputs(bridge(**inputs), reference)
    with jax.no_tracing(True):
        assert_outputs(bridge(**inputs), reference)
    compiled = jax.jit(bridge, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    assert_outputs(compiled(**inputs), reference)
    arrays["alpha_tensor"] *= 0.5
    inputs["alpha_tensor"] = jnp.asarray(arrays["alpha_tensor"])
    reference = eager(**torch_inputs(arrays))
    assert_outputs(compiled(**inputs), reference)


@pytest.mark.parametrize(
    "act_func,situ_betas",
    [("swiglu", None), ("geglu", None), ("situglu", (4.0, 25.0)), ("situglu", (2.0, 8.0))],
    ids=["swiglu", "geglu", "situ-k3", "situ-custom"],
)
@pytest.mark.parametrize("experts", [1, 4])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
def test_canonical_jax_glu_parity(act_func, situ_betas, experts, shared_wrapper):
    skip_unless_sm100()
    if situ_betas is not None:
        skip_unless_situ_supported()
    import cudnn

    arrays = problem(False, experts, True, True, n=512)
    eager = cudnn.grouped_gemm_glu_wrapper_sm100
    options = dict(act_func=act_func, discrete_col_sfd=True, generate_c=True, d_dtype=ml_dtypes.float8_e4m3fn)
    if situ_betas is not None:
        options.update(situ_beta1=situ_betas[0], situ_beta2=situ_betas[1])
    reference = eager(**torch_inputs(arrays), sf_vec_size=32, **{**options, "d_dtype": torch.float8_e4m3fn})
    bridge = partial(eager, sf_vec_size=32) if shared_wrapper else cudnn.grouped_gemm_glu_jax_sm100
    bridge = partial(bridge, **options)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    assert_outputs(bridge(**inputs), reference)
    assert_outputs(jax.jit(bridge)(**inputs), reference)
    assert bridge(**inputs, generate_c=False)["c_tensor"] is None


def kernel_facing_torch(arrays):
    """Kernel-facing views of the canonical buffers, for the torch SReLU, dSReLU and GLU + Hadamard + quant wrappers,
    which take only those layouts."""
    tensors = torch_inputs(arrays)
    for name in {"a_tensor", "c_tensor"} & tensors.keys():
        tensor = tensors[name]
        tensors[name] = tensor.as_strided((*tensor.shape, 1), (*tensor.stride(), tensor.numel()))
    m = tensors["prob_tensor"].numel()
    tensors["prob_tensor"] = tensors["prob_tensor"].as_strided((m, 1, 1), (1, m, m))
    tensors["b_tensor"] = tensors["b_tensor"].permute(1, 2, 0)
    for name in {"sfa_tensor", "sfb_tensor"} & tensors.keys():
        tensors[name] = tensors[name].permute(3, 4, 1, 5, 2, 0)
    return tensors


def canonical_reference(result):
    """A kernel-facing torch result in the canonical JAX layouts: unit L mode dropped, physical 6-D scale buffers."""
    for name, tensor in result.items():
        if tensor is not None and tensor.ndim == 6:
            result[name] = tensor.permute(5, 2, 4, 0, 1, 3)
        elif tensor is not None and name != "amax_tensor" and tensor.ndim == 3:
            result[name] = tensor.reshape(tensor.shape[:-1])
    return result


def dglu_reference(arrays, **options):
    import cudnn

    dprob = torch.zeros((arrays["a_tensor"].shape[0],), device="cuda")
    return cudnn.grouped_gemm_dglu_wrapper_sm100(**torch_inputs(arrays), dprob_tensor=dprob, d_dtype=torch.float8_e4m3fn, sf_vec_size=32, **options)


@pytest.mark.parametrize(
    "act_func,situ_betas",
    [("dswiglu", None), ("dgeglu", None), ("dsituglu", (4.0, 25.0)), ("dsituglu", (2.0, 8.0))],
    ids=["dswiglu", "dgeglu", "dsitu-k3", "dsitu-custom"],
)
@pytest.mark.parametrize("experts", [1, 4])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
def test_canonical_jax_dglu_parity(act_func, situ_betas, experts, shared_wrapper):
    skip_unless_sm100()
    if situ_betas is not None:
        skip_unless_situ_supported()
    import cudnn

    arrays = problem(True, experts, False, False, n=512)
    arrays["beta_tensor"] = np.linspace(0.5, 1.5, experts, dtype=np.float32)
    options = dict(act_func=act_func, discrete_col_sfd=True)
    if situ_betas is not None:
        options.update(situ_beta1=situ_betas[0], situ_beta2=situ_betas[1])
    bridge = partial(cudnn.grouped_gemm_dglu_wrapper_sm100, sf_vec_size=32, dprob_tensor=None) if shared_wrapper else cudnn.grouped_gemm_dglu_jax_sm100
    bridge = partial(bridge, d_dtype=ml_dtypes.float8_e4m3fn, **options)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    reference = dglu_reference(arrays, **options)
    assert_outputs(bridge(**inputs), reference)
    compiled = jax.jit(bridge, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    assert_outputs(compiled(**inputs), reference)
    arrays["alpha_tensor"] *= 0.5
    inputs["alpha_tensor"] = jnp.asarray(arrays["alpha_tensor"])
    assert_outputs(compiled(**inputs), dglu_reference(arrays, **options))


@pytest.mark.parametrize("option,value", [("sf_vec_size", 16), ("dprob_tensor", 1), ("generate_dbias", True), ("deterministic", True), ("n", 512)])
def test_jax_dglu_rejects_unsupported_options(option, value):
    skip_unless_sm100()
    import cudnn

    inputs = {name: jnp.asarray(array) for name, array in problem(True, 1, True, False).items()}
    options = dict(sf_vec_size=32, d_dtype=ml_dtypes.float8_e4m3fn, dprob_tensor=None)
    options[option] = value
    with pytest.raises(ValueError, match=option):
        cudnn.grouped_gemm_dglu_wrapper_sm100(**inputs, **options)


@pytest.mark.parametrize("backward", [False, True], ids=["glu", "dglu"])
# 32 experts x n=2048 is 256 output tiles, more than the persistent clusters on any SM100/SM103/SM107 part, so tiles are
# claimed dynamically across clusters rather than one tile per cluster.
@pytest.mark.parametrize("experts,n", [(1, 512), (4, 512), (32, 2048)], ids=["e1", "e4", "e32_256tiles"])
@pytest.mark.parametrize("dtype", ["mxfp8", "bf16"])
def test_canonical_jax_glu_dynamic_sched_matches_static(backward, experts, n, dtype):
    """Dynamic tile scheduling (the JAX default) only reorders tiles: outputs match the static schedule bit for bit,
    including under jit with command buffers and on repeated launches of one compiled call (the claim counter is reset
    before every launch)."""
    skip_unless_sm100()
    import cudnn

    if dtype == "bf16":
        arrays = bf16_problem(experts, backward=backward, n=n)
        options = {}
    else:
        arrays = problem(backward, experts, True, False, n=n)
        options = dict(discrete_col_sfd=True, d_dtype=ml_dtypes.float8_e4m3fn)
    if backward:
        arrays["beta_tensor"] = np.linspace(0.5, 1.5, experts, dtype=np.float32)
        bridge = partial(cudnn.grouped_gemm_dglu_jax_sm100, act_func="dswiglu", **options)
    else:
        bridge = partial(cudnn.grouped_gemm_glu_jax_sm100, act_func="swiglu", generate_c=True, **options)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    poison_allocator()
    static = jax.block_until_ready(bridge(**inputs, use_dynamic_sched=False))
    compiled = jax.jit(partial(bridge, use_dynamic_sched=True), compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    launches = (lambda: bridge(**inputs), lambda: bridge(**inputs, use_dynamic_sched=True), lambda: compiled(**inputs), lambda: compiled(**inputs))
    for launch in launches:
        poison_allocator()  # each launch writes fresh XLA buffers over stale non-zero bytes
        result = jax.block_until_ready(launch())
        assert tuple(result.keys()) == tuple(static.keys())
        for name, expected in static.items():
            if expected is None:
                assert result[name] is None
            elif name == "dprob_tensor":
                # Accumulated with float atomics, so its summation order varies between any two launches (also between
                # two static launches). Rows reach ~1e3 while cancellation leaves some near 1e-2, so the absolute bound
                # scales with the largest value: a few FP32 ulps of it.
                expected = np.asarray(expected)
                atol = 1e-6 * float(np.abs(expected).max())
                np.testing.assert_allclose(np.asarray(result[name]), expected, rtol=1e-4, atol=atol)
            else:
                np.testing.assert_array_equal(np.asarray(result[name]).view(np.uint8), np.asarray(expected).view(np.uint8))


class _ScheduleReached(Exception):
    pass


@pytest.mark.parametrize("backward", [False, True], ids=["glu", "dglu"])
@pytest.mark.parametrize("dtype", ["mxfp8", "bf16"])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
@pytest.mark.parametrize("requested", [None, True, False], ids=["omitted", "true", "false"])
def test_jax_schedule_reaching_the_kernel_path(backward, dtype, shared_wrapper, requested, monkeypatch):
    """The JAX entry points default to the dynamic schedule; the shared wrappers keep their static default and forward
    an explicit request. Records the flag at the kernel-building function, so no kernel is compiled or launched."""
    skip_unless_sm100()
    import cudnn
    import cudnn.gemm.cutedsl.grouped.dglu.jax_api as dglu_jax_api
    import cudnn.gemm.cutedsl.grouped.glu.jax_api as glu_jax_api

    module = dglu_jax_api if backward else glu_jax_api
    target = f"{'bf16_dense' if dtype == 'bf16' else 'blockscaled'}_{'dglu' if backward else 'glu'}_jax"
    reached = []

    def record(**kwargs):
        reached.append(kwargs["use_dynamic_sched"])
        raise _ScheduleReached

    monkeypatch.setattr(module, target, record)
    name = "dglu" if backward else "glu"
    if dtype == "bf16":
        arrays, options = bf16_problem(1, backward=backward), {}
    else:
        arrays, options = problem(backward, 1, True, False), dict(d_dtype=ml_dtypes.float8_e4m3fn)
        if backward:
            arrays["beta_tensor"] = np.ones(1, np.float32)
    if shared_wrapper:
        fn = getattr(cudnn, f"grouped_gemm_{name}_wrapper_sm100")
        options.update(sfa_tensor=None) if dtype == "bf16" else options.update(sf_vec_size=32)
        if backward:
            options.update(dprob_tensor=None)
    else:
        fn = getattr(cudnn, f"grouped_gemm_{name}_jax_sm100")
    if requested is not None:
        options["use_dynamic_sched"] = requested
    inputs = {key: jnp.asarray(array) for key, array in arrays.items()}
    with pytest.raises(_ScheduleReached):
        fn(**inputs, **options)
    expected = requested if requested is not None else not shared_wrapper
    assert reached == [expected]


def test_jax_dynamic_sched_is_the_default():
    import inspect

    import cudnn

    # The JAX entry points default to dynamic scheduling; the shared (Torch) wrappers keep their static default.
    for name in ("grouped_gemm_glu_jax_sm100", "grouped_gemm_dglu_jax_sm100"):
        assert inspect.signature(getattr(cudnn, name)).parameters["use_dynamic_sched"].default is True
    for name in ("grouped_gemm_glu_wrapper_sm100", "grouped_gemm_dglu_wrapper_sm100"):
        assert inspect.signature(getattr(cudnn, name)).parameters["use_dynamic_sched"].default is False


def wgrad_problem(splits):
    rng = np.random.default_rng(796)
    m, n, tokens = 384, 640, sum(splits)
    return dict(
        a_tensor=rng.integers(-2, 3, (m, tokens)).astype(ml_dtypes.float8_e4m3fn),
        b_tensor=rng.integers(-2, 3, (tokens, n)).astype(ml_dtypes.float8_e4m3fn),
        sfa_tensor=rng.integers(125, 129, (m, tokens // 32), dtype=np.uint8),
        sfb_tensor=rng.integers(125, 129, (n, tokens // 32), dtype=np.uint8),
        offsets_tensor=np.cumsum(splits).astype(np.int32),
    )


# One-expert splits span exactly one K tile (128 tokens on SM100, 256 on Rubin), the case a static
# scale-factor column count broke.
@pytest.mark.parametrize("splits", [(128,), (256,), (256, 384, 0, 128)], ids=["128tokens", "256tokens", "4experts"])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
def test_canonical_jax_wgrad_parity(splits, shared_wrapper):
    skip_unless_sm100()
    import cudnn

    arrays = wgrad_problem(splits)
    eager = partial(cudnn.grouped_gemm_wgrad_wrapper_sm100, sf_vec_size=32)
    bridge = eager if shared_wrapper else cudnn.grouped_gemm_wgrad_jax_sm100
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    inputs["sfa_tensor"] = inputs["sfa_tensor"].reshape(-1)
    # An empty expert's output must be written, not left over from the allocator.
    poison_allocator()
    assert_outputs(bridge(**inputs), eager(**torch_inputs(arrays)))
    compiled = jax.jit(bridge, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    assert_outputs(compiled(**inputs), eager(**torch_inputs(arrays)))
    arrays["offsets_tensor"] = np.cumsum((0,) * (len(splits) - 1) + (sum(splits),)).astype(np.int32)
    inputs["offsets_tensor"] = jnp.asarray(arrays["offsets_tensor"])
    assert_outputs(compiled(**inputs), eager(**torch_inputs(arrays)))


@pytest.mark.parametrize("data_format", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
def test_canonical_jax_wgrad_fp4(data_format, shared_wrapper):
    skip_unless_sm100()
    import cudnn
    from cudnn.gemm.cutedsl.grouped.wgrad.moe_blockscaled_grouped_gemm_wgrad import _NEEDS_FP4_LAYOUT_WORKAROUND

    if _NEEDS_FP4_LAYOUT_WORKAROUND:
        pytest.skip("FP4 wgrad from JAX requires nvidia-cutlass-dsl >= 4.8")
    rng = np.random.default_rng(798)
    m, n, splits = 384, 640, (256, 512, 0, 256)
    tokens = sum(splits)
    sf_vec_size, sf_low, sf_dtype = (16, 0x30, ml_dtypes.float8_e4m3fn) if data_format == "nvfp4" else (32, 125, ml_dtypes.float8_e8m0fnu)
    arrays = dict(
        a_tensor=rng.integers(0, 256, (m, tokens // 2), dtype=np.uint8),
        # Packed FP4 B is token-innermost: (n, tokens / 2).
        b_tensor=rng.integers(0, 256, (n, tokens // 2), dtype=np.uint8),
        sfa_tensor=rng.integers(sf_low, sf_low + 4, (m, tokens // sf_vec_size), dtype=np.uint8).view(sf_dtype),
        sfb_tensor=rng.integers(sf_low, sf_low + 4, (n, tokens // sf_vec_size), dtype=np.uint8).view(sf_dtype),
        offsets_tensor=np.cumsum(splits).astype(np.int32),
    )
    if data_format == "nvfp4":
        arrays.update(global_scale_a=rng.uniform(0.5, 2, len(splits)).astype(np.float32), global_scale_b=rng.uniform(0.5, 2, len(splits)).astype(np.float32))
    eager = partial(cudnn.grouped_gemm_wgrad_wrapper_sm100, sf_vec_size=sf_vec_size)
    reference_inputs = torch_inputs(arrays)
    reference_inputs["b_tensor"] = reference_inputs["b_tensor"].T
    reference = eager(**reference_inputs)
    bridge = eager if shared_wrapper else partial(cudnn.grouped_gemm_wgrad_jax_sm100, sf_vec_size=sf_vec_size)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    poison_allocator()
    assert_outputs(bridge(**inputs), reference)
    compiled = jax.jit(bridge, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    assert_outputs(compiled(**inputs), reference)


@pytest.mark.parametrize(
    "shared_wrapper,option,value",
    [
        (True, "sf_vec_size", 16),
        (True, "output_mode", "discrete"),
        (True, "global_scale_a", 1),
        (True, "sf_fp8_dtype_override", "e5m3"),
        (True, "accumulate_on_output", True),
        (False, "input_order", "tensor_ragged"),
        (False, "acc_dtype", jnp.float16),
        (False, "wgrad_ptrs", 1),
    ],
)
def test_jax_wgrad_rejects_unsupported_options(shared_wrapper, option, value):
    skip_unless_sm100()
    import cudnn

    inputs = {name: jnp.asarray(array) for name, array in wgrad_problem((256,)).items()}
    fn = partial(cudnn.grouped_gemm_wgrad_wrapper_sm100, sf_vec_size=32) if shared_wrapper else cudnn.grouped_gemm_wgrad_jax_sm100
    with pytest.raises(ValueError, match=option):
        fn(**inputs, **{option: value})


def test_jax_wgrad_rejects_invalid_sf():
    skip_unless_sm100()
    import cudnn

    inputs = {name: jnp.asarray(array) for name, array in wgrad_problem((256,)).items()}
    inputs["sfb_tensor"] = inputs["sfb_tensor"][:-1]
    with pytest.raises(ValueError, match="SFB"):
        jax.jit(cudnn.grouped_gemm_wgrad_jax_sm100)(**inputs)


def test_jax_wgrad_backward_checks_the_operand_gpu(monkeypatch):
    """An eager array is checked on its own GPU; a traced one, which has no placement, on the current GPU."""
    skip_unless_sm100()
    from cudnn import grouped_gemm_wgrad_wrapper_sm100
    from cudnn.gemm.cutedsl.grouped.wgrad import api as wgrad_api
    from cudnn.ops import grouped_gemm_wgrad_backward

    arrays = wgrad_problem((256,))
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    operand_gpu = next(iter(inputs["a_tensor"].devices())).local_hardware_id
    # The operand's GPU reports SM100 and the current GPU SM90.
    monkeypatch.setattr(wgrad_api, "get_compute_capability", lambda device_index=None: (10, 0) if device_index == operand_gpu else (9, 0))
    backward = partial(grouped_gemm_wgrad_backward, sf_vec_size=32)
    assert_outputs(backward(**inputs), grouped_gemm_wgrad_wrapper_sm100(**torch_inputs(arrays), sf_vec_size=32))
    with pytest.raises(RuntimeError, match="grouped_gemm_wgrad_backward requires SM100"):
        jax.jit(backward)(**inputs)


@pytest.mark.parametrize("b_major,fp8_output,with_prob", [("k", False, True), ("n", False, True), ("k", True, False), ("n", True, True)])
@pytest.mark.parametrize("experts", [1, 4])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
def test_canonical_jax_quant_parity(b_major, fp8_output, with_prob, experts, shared_wrapper):
    skip_unless_sm100()
    import cudnn

    arrays = problem(False, experts, True, False, n=512)
    if b_major == "n":
        arrays["b_tensor"] = np.ascontiguousarray(arrays["b_tensor"].transpose(0, 2, 1))
    if not with_prob:
        del arrays["prob_tensor"]
    if not fp8_output:
        del arrays["norm_const_tensor"]
    options = dict(b_major=b_major, discrete_col_sfd=fp8_output)
    # BF16 output also returns the per-expert amax, the eager wrapper's default.
    eager = partial(cudnn.grouped_gemm_quant_wrapper_sm100, sf_vec_size=32, **options)
    reference = partial(eager, d_dtype=torch.float8_e4m3fn if fp8_output else torch.bfloat16)
    bridge = eager if shared_wrapper else partial(cudnn.grouped_gemm_quant_jax_forward, generate_amax=True, **options)
    bridge = partial(bridge, d_dtype=ml_dtypes.float8_e4m3fn if fp8_output else ml_dtypes.bfloat16)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    assert_outputs(bridge(**inputs), reference(**torch_inputs(arrays)))
    compiled = jax.jit(bridge, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    assert_outputs(compiled(**inputs), reference(**torch_inputs(arrays)))
    arrays["alpha_tensor"] *= 0.5
    inputs["alpha_tensor"] = jnp.asarray(arrays["alpha_tensor"])
    assert_outputs(compiled(**inputs), reference(**torch_inputs(arrays)))


@pytest.mark.parametrize("data_format", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
def test_canonical_jax_quant_fp4(data_format, shared_wrapper):
    skip_unless_sm100()
    import cudnn

    arrays, sf_vec_size = block_scaled_problem(data_format, 4)
    eager = partial(cudnn.grouped_gemm_quant_wrapper_sm100, sf_vec_size=sf_vec_size)
    reference = eager(**torch_inputs(arrays), d_dtype=torch.bfloat16)
    assert reference["amax_tensor"] is not None
    bridge = eager if shared_wrapper else partial(cudnn.grouped_gemm_quant_jax_forward, sf_vec_size=sf_vec_size, generate_amax=True)
    bridge = partial(bridge, d_dtype=ml_dtypes.bfloat16)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    poison_allocator()
    assert_outputs(bridge(**inputs), reference)
    compiled = jax.jit(bridge, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    assert_outputs(compiled(**inputs), reference)
    assert_outputs(compiled(**inputs), reference)


def bf16_problem(experts, backward=False, n=512):
    rng = np.random.default_rng(800)
    m, k = experts * 256, 256
    scaled = lambda *shape: (rng.standard_normal(shape, dtype=np.float32) * 0.25).astype(ml_dtypes.bfloat16)
    arrays = dict(
        a_tensor=scaled(m, k),
        b_tensor=scaled(experts, n, k),
        padded_offsets=np.arange(256, m + 1, 256, dtype=np.int32),
        alpha_tensor=rng.uniform(0.5, 1.5, experts).astype(np.float32),
        prob_tensor=rng.uniform(0.5, 1.5, m).astype(np.float32),
    )
    if backward:
        arrays.update(c_tensor=scaled(m, 2 * n), beta_tensor=rng.uniform(0.5, 1.5, experts).astype(np.float32))
    return arrays


@pytest.mark.parametrize("act_func", ["swiglu", "geglu"])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
def test_canonical_jax_glu_bf16(act_func, shared_wrapper):
    skip_unless_sm100()
    import cudnn

    arrays = bf16_problem(4)
    eager = partial(cudnn.grouped_gemm_glu_wrapper_sm100, sfa_tensor=None, act_func=act_func, generate_c=True)
    reference = eager(**torch_inputs(arrays))
    bridge = eager if shared_wrapper else partial(cudnn.grouped_gemm_glu_jax_sm100, act_func=act_func, generate_c=True)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    poison_allocator()
    assert_outputs(bridge(**inputs), reference)
    compiled = jax.jit(bridge, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    assert_outputs(compiled(**inputs), reference)


@pytest.mark.parametrize("act_func", ["dswiglu", "dgeglu"])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
def test_canonical_jax_dglu_bf16(act_func, shared_wrapper):
    skip_unless_sm100()
    import cudnn

    arrays = bf16_problem(4, backward=True)
    m = arrays["a_tensor"].shape[0]
    eager = partial(cudnn.grouped_gemm_dglu_wrapper_sm100, sfa_tensor=None, act_func=act_func)
    reference = eager(**torch_inputs(arrays), dprob_tensor=torch.zeros((m,), device="cuda"))
    bridge = partial(eager, dprob_tensor=None) if shared_wrapper else partial(cudnn.grouped_gemm_dglu_jax_sm100, act_func=act_func)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    poison_allocator()
    assert_outputs(bridge(**inputs), reference)
    compiled = jax.jit(bridge, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    assert_outputs(compiled(**inputs), reference)
    # The dprob accumulator must restart from zero on every call.
    assert_outputs(compiled(**inputs), reference)


def test_canonical_jax_wgrad_bf16_dense():
    skip_unless_sm100()
    import cudnn

    rng = np.random.default_rng(801)
    m, n, splits = 384, 640, (256, 512, 0, 256)
    tokens = sum(splits)
    scaled = lambda *shape: (rng.standard_normal(shape, dtype=np.float32) * 0.25).astype(ml_dtypes.bfloat16)
    arrays = dict(a_tensor=scaled(m, tokens), b_tensor=scaled(tokens, n), offsets_tensor=np.cumsum(splits).astype(np.int32))
    reference = cudnn.grouped_gemm_wgrad_wrapper_sm100(**torch_inputs(arrays), sfa_tensor=None, sfb_tensor=None)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    poison_allocator()
    assert_outputs(cudnn.grouped_gemm_wgrad_jax_sm100(**inputs), reference)
    compiled = jax.jit(cudnn.grouped_gemm_wgrad_jax_sm100, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    assert_outputs(compiled(**inputs), reference)


@pytest.mark.parametrize("data_format,act_func", [("nvfp4", "swiglu"), ("nvfp4", "geglu"), ("nvfp4", "srelu"), ("mxfp4", "swiglu")])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
def test_canonical_jax_glu_hadamard_parity(data_format, act_func, shared_wrapper):
    skip_unless_sm100()
    import cudnn

    arrays, sf_vec_size = block_scaled_problem(data_format, 4)
    eager = partial(cudnn.grouped_gemm_glu_hadamard_wrapper_sm100, sf_vec_size=sf_vec_size, act_func=act_func)
    reference = eager(**torch_inputs(arrays))
    bridge = eager if shared_wrapper else partial(cudnn.grouped_gemm_glu_hadamard_jax_forward, sf_vec_size=sf_vec_size, act_func=act_func)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    poison_allocator()
    assert_outputs(bridge(**inputs), reference)
    compiled = jax.jit(bridge, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    assert_outputs(compiled(**inputs), reference)
    # The amax accumulators must restart on every call.
    assert_outputs(compiled(**inputs), reference)


@pytest.mark.parametrize(
    "d_quant,rht",
    [(False, None), (True, None), (False, "rowwise_bf16"), (False, "rowwise"), (True, "rowwise"), (False, "colwise"), (True, "colwise")],
)
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
def test_canonical_jax_glu_hadamard_quant_parity(d_quant, rht, shared_wrapper):
    skip_unless_sm100()
    import cudnn
    import cutlass

    if not hasattr(cutlass, "FloatNV8E5M3FNU"):
        pytest.skip("GLU + Hadamard + quant requires nvidia-cutlass-dsl >= 4.8")
    arrays, sf_vec_size = block_scaled_problem("nvfp4", 4)
    m, (experts, n) = arrays["a_tensor"].shape[0], arrays["b_tensor"].shape[:2]
    arrays["sfa_tensor"] = arrays["sfa_tensor"].reshape(1, m // 128, -1, 32, 4, 4)
    arrays["sfb_tensor"] = arrays["sfb_tensor"].reshape(experts, n // 128, -1, 32, 4, 4)
    # Packed NVFP4 outputs are requested with the cutlass dtype from JAX and the packed torch dtype from torch.
    # This fixture's RHT magnitude exceeds 10752, the FP4/E4M3 range at
    # rht_norm_const=0.25. Keep the same inputs and select a nonsaturating
    # global RHT scale before applying the numerical error bound.
    jax_options = dict(sf_vec_size=sf_vec_size, norm_const=0.5, rht_norm_const=1.0 / 64.0 if rht == "colwise" else 0.25)
    torch_options = dict(jax_options)
    if d_quant:
        jax_options["d_dtype"], torch_options["d_dtype"] = cutlass.Float4E2M1FN, torch.float4_e2m1fn_x2
    if rht == "rowwise_bf16":
        jax_options["rht_rowwise_dtype"], torch_options["rht_rowwise_dtype"] = ml_dtypes.bfloat16, torch.bfloat16
    elif rht is not None:
        jax_options[f"rht_{rht}_dtype"], torch_options[f"rht_{rht}_dtype"] = cutlass.Float4E2M1FN, torch.float4_e2m1fn_x2
    reference = canonical_reference(cudnn.grouped_gemm_glu_hadamard_quant_wrapper_sm100(**kernel_facing_torch(arrays), **torch_options))
    bridge = cudnn.grouped_gemm_glu_hadamard_quant_wrapper_sm100 if shared_wrapper else cudnn.grouped_gemm_glu_hadamard_quant_jax_forward
    bridge = partial(bridge, **jax_options)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    if rht == "colwise":
        from gemm.graph.test_low_precision_matmul import float4_e2m1fn_x2_to_float32
        from gemm.cutedsl.test_grouped_gemm_glu_hadamard_quant import _check_colwise_rht, _rht_ref

        # Reconstruct FP32 pre-activation independently from the input bytes;
        # saved BF16 C has already discarded precision used by SwiGLU.
        k = 2 * arrays["a_tensor"].shape[1]
        sa = torch.from_numpy(arrays["sfa_tensor"].view(np.uint8)).view(torch.float8_e4m3fn)
        sb = torch.from_numpy(arrays["sfb_tensor"].view(np.uint8)).view(torch.float8_e4m3fn)
        # Input scale backing is (expert, row/128, K/64, row%32, row/32%4, K/16%4).
        sa = sa.permute(0, 1, 4, 3, 2, 5).reshape(1, m, k // 16).float()
        sb = sb.permute(0, 1, 4, 3, 2, 5).reshape(experts, n, k // 16).float()
        a = float4_e2m1fn_x2_to_float32(torch.from_numpy(arrays["a_tensor"])) * sa[0].repeat_interleave(16, dim=-1)
        b = float4_e2m1fn_x2_to_float32(torch.from_numpy(arrays["b_tensor"])) * sb.repeat_interleave(16, dim=-1)
        counts = np.diff(np.concatenate(([0], arrays["padded_offsets"]))).tolist()
        c = torch.empty((m, n), dtype=torch.float32)
        start = 0
        for expert, count in enumerate(counts):
            c[start : start + count] = ((a[start : start + count].double() @ b[expert].double().t()) * float(arrays["alpha_tensor"][expert])).float()
            start += count
        c = c.reshape(m, n // 64, 2, 32)
        d = (torch.nn.functional.silu(c[:, :, 0]) * c[:, :, 1]).reshape(m, n // 2)
        d *= torch.from_numpy(arrays["prob_tensor"]).reshape(m, 1)
        rht_reference = _rht_ref(d.unsqueeze(-1), rowwise=False)
        requested_scales = rht_reference.float().abs().reshape(m // 16, 16, n // 2).amax(dim=1) * (jax_options["rht_norm_const"] / 6.0)
        assert torch.isfinite(requested_scales).all()
        assert requested_scales.max().item() <= torch.finfo(torch.float8_e4m3fn).max

    def check(result):
        assert_outputs(result, reference)
        if rht == "colwise":
            # Torch/JAX parity alone could preserve the same wrong scale-byte
            # order in both frontends. Independently consume the JAX output as
            # GEMM-blocked scales and reconstruct its quantized RHT values.
            outputs = {
                "rht_rowwise_tensor": None,
                "sfrht_rowwise_tensor": None,
                "rht_colwise_tensor": torch.from_numpy(np.array(result["rht_colwise_tensor"], copy=True)),
                "sfrht_colwise_tensor": torch.from_numpy(np.array(result["sfrht_colwise_tensor"], copy=True).view(np.uint8)).view(torch.float8_e4m3fn),
            }
            _check_colwise_rht({"aligned_group_m_list": counts}, outputs, rht_reference, jax_options["rht_norm_const"], None)

    poison_allocator()
    check(bridge(**inputs))
    compiled = jax.jit(bridge, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    check(compiled(**inputs))
    if rht == "colwise":
        check(compiled(**inputs))


def test_canonical_jax_glu_hadamard_quant_delayed_act(monkeypatch):
    skip_unless_sm100()
    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import nvvm
    from cutlass.cutlass_dsl import dsl_user_op
    from cudnn.tensor_adapter import get_compute_capability
    from cudnn.gemm.cutedsl.grouped.glu_hadamard_quant import api, jax_api
    from cudnn.gemm.cutedsl.grouped.glu_hadamard_quant import moe_blockscaled_grouped_gemm_glu_hadamard_quant as kernel_module

    if get_compute_capability() not in ((10, 0), (10, 3)):
        pytest.skip("Exercises the SM100-family epilogue barriers")
    original_sync = kernel_module._partial_cta_sync

    @dsl_user_op
    def pause(*, loc=None, ip=None):
        nvvm.nanosleep(cutlass.Int32(100_000).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)

    @cute.jit
    def delayed_sync(barrier: cutlass.Constexpr):
        if cutlass.const_expr(barrier.barrier_id == 2):
            if cute.arch.warp_idx() < 4:
                for _ in cutlass.range(16):
                    pause()
        original_sync(barrier)

    # Let RHT reach tile completion before ACT finishes its subtile barrier.
    monkeypatch.setattr(kernel_module, "_partial_cta_sync", delayed_sync)
    monkeypatch.setattr(api, "_cache_of_GroupedGemmGluHadamardQuantSm100Objects", {})
    monkeypatch.setattr(jax_api, "kernel_cache", {})
    test_canonical_jax_glu_hadamard_quant_parity(False, "colwise", False)


@pytest.mark.parametrize("data_format,fp8_output", [("mxfp8", True), ("mxfp8", False), ("nvfp4", False), ("mxfp4", False)])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
def test_canonical_jax_srelu_parity(data_format, fp8_output, shared_wrapper):
    skip_unless_sm100()
    import cudnn

    arrays, sf_vec_size = block_scaled_problem(data_format, 4)
    for name in ("sfa_tensor", "sfb_tensor"):
        rows, experts = (arrays["a_tensor"].shape[0], 1) if name == "sfa_tensor" else (arrays["b_tensor"].shape[1], arrays["b_tensor"].shape[0])
        arrays[name] = arrays[name].reshape(experts, rows // 128, -1, 32, 4, 4)
    if fp8_output:
        arrays["norm_const_tensor"] = np.array([0.01], np.float32)
    options = dict(sf_vec_size=sf_vec_size, discrete_col_sfd=fp8_output)
    eager = partial(cudnn.grouped_gemm_srelu_wrapper_sm100, **options)
    reference = canonical_reference(eager(**kernel_facing_torch(arrays), d_dtype=torch.float8_e4m3fn if fp8_output else torch.bfloat16))
    bridge = eager if shared_wrapper else partial(cudnn.grouped_gemm_srelu_jax_forward, **options)
    bridge = partial(bridge, d_dtype=ml_dtypes.float8_e4m3fn if fp8_output else ml_dtypes.bfloat16)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    inputs["sfa_tensor"] = inputs["sfa_tensor"].reshape(-1)
    poison_allocator()
    assert_outputs(bridge(**inputs), reference)
    compiled = jax.jit(bridge, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    assert_outputs(compiled(**inputs), reference)
    assert_outputs(compiled(**inputs), reference)


@pytest.mark.parametrize("data_format", ["mxfp8", "nvfp4", "mxfp4"])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
def test_canonical_jax_dsrelu_parity(data_format, shared_wrapper):
    skip_unless_sm100()
    import cudnn

    arrays, sf_vec_size = block_scaled_problem(data_format, 4)
    rng = np.random.default_rng(799)
    m, (experts, n) = arrays["a_tensor"].shape[0], arrays["b_tensor"].shape[:2]
    arrays["c_tensor"] = rng.uniform(-2, 2, (m, n)).astype(ml_dtypes.bfloat16)
    arrays["sfa_tensor"] = arrays["sfa_tensor"].reshape(1, m // 128, -1, 32, 4, 4)
    arrays["sfb_tensor"] = arrays["sfb_tensor"].reshape(experts, n // 128, -1, 32, 4, 4)
    fp8_output = data_format == "mxfp8"
    if fp8_output:
        arrays["norm_const_tensor"] = np.array([0.01], np.float32)
    options = dict(sf_vec_size=sf_vec_size, discrete_col_sfd=fp8_output)
    eager = partial(cudnn.grouped_gemm_dsrelu_wrapper_sm100, **options)

    def reference():
        result = eager(
            **kernel_facing_torch(arrays), dprob_tensor=torch.zeros((m, 1, 1), device="cuda"), d_dtype=torch.float8_e4m3fn if fp8_output else torch.bfloat16
        )
        result = canonical_reference(result)
        result["dprob_tensor"] = result["dprob_tensor"].reshape(m)
        if not fp8_output:
            # Torch allocates D_col but the kernel does not write it without quantization.
            result["d_col_tensor"] = None
        return result

    bridge = eager if shared_wrapper else partial(cudnn.grouped_gemm_dsrelu_jax_sm100, **options)
    bridge = partial(bridge, d_dtype=ml_dtypes.float8_e4m3fn if fp8_output else ml_dtypes.bfloat16)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    inputs["sfa_tensor"] = inputs["sfa_tensor"].reshape(-1)
    poison_allocator()
    assert_outputs(bridge(**inputs), reference())
    compiled = jax.jit(bridge, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    assert_outputs(compiled(**inputs), reference())
    assert_outputs(compiled(**inputs), reference())


@pytest.mark.parametrize(
    "shared_wrapper,option,value",
    [
        (True, "sf_vec_size", 16),
        (True, "use_dynamic_sched", True),
        (True, "row_scale_tensor", 1),
        (True, "d_tensor", 1),
        (True, "bias_tensor", 1),
        (False, "b_major", "m"),
        (False, "norm_const_tensor", None),
    ],
)
def test_jax_quant_rejects_unsupported_options(shared_wrapper, option, value):
    skip_unless_sm100()
    import cudnn

    arrays = problem(False, 1, True, False)
    del arrays["norm_const_tensor"]
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    options = dict(sf_vec_size=32, generate_amax=False) if shared_wrapper else {}
    # FP8 output requires norm_const.
    options.update({"d_dtype": ml_dtypes.float8_e4m3fn} if option == "norm_const_tensor" else {}, **{option: value})
    fn = cudnn.grouped_gemm_quant_wrapper_sm100 if shared_wrapper else cudnn.grouped_gemm_quant_jax_forward
    with pytest.raises(ValueError, match=option):
        fn(**inputs, **options)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "operation,rubin,blackwell",
    [
        ("glu", "moe_blockscaled_grouped_gemm_glu_rubin", "moe_blockscaled_grouped_gemm_glu_bias"),
        ("dglu", "moe_blockscaled_grouped_gemm_dglu_rubin", "moe_blockscaled_grouped_gemm_dglu_dbias"),
        ("wgrad", "moe_blockscaled_grouped_gemm_wgrad_rubin", "moe_blockscaled_grouped_gemm_wgrad"),
        ("quant", "moe_blockscaled_grouped_gemm_quant_rubin", "grouped_gemm_quant"),
        ("glu_hadamard_quant", "moe_blockscaled_grouped_gemm_glu_hadamard_quant_rubin", "moe_blockscaled_grouped_gemm_glu_hadamard_quant"),
    ],
)
def test_jax_kernel_dispatch(operation, rubin, blackwell, monkeypatch):
    import importlib

    api = importlib.import_module(f"cudnn.gemm.cutedsl.grouped.{operation}.jax_api")
    # CuTeDSL 4.7 runs the SM100 paths but cannot import the Rubin kernels.
    families = [("blackwell", blackwell)] + ([] if cutedsl_arch_requirement_error((10, 7)) else [("rubin", rubin)])
    for family, name in families:
        monkeypatch.setattr(api, "get_device_type", lambda: family)
        assert getattr(api, f"{operation}_kernel_type")().__module__.rsplit(".", 1)[1] == name


def test_jax_wgrad_plan_caches_kernel_per_architecture(monkeypatch):
    skip_unless_sm100()
    requirement = cutedsl_arch_requirement_error((10, 7))
    if requirement:
        pytest.skip(requirement)
    from cudnn.gemm.cutedsl.grouped.wgrad import jax_api

    arrays = wgrad_problem((256,))
    inputs = {name.removesuffix("_tensor"): jnp.asarray(array) for name, array in arrays.items()}
    inputs.update(sfa=inputs["sfa"].view(ml_dtypes.float8_e8m0fnu), sfb=inputs["sfb"].view(ml_dtypes.float8_e8m0fnu))
    wgrad = jax.ShapeDtypeStruct((1, 384, 640), jnp.bfloat16)
    monkeypatch.setattr(jax_api, "kernel_cache", {})
    kernels = []
    for family in ("blackwell", "rubin", "blackwell"):
        monkeypatch.setattr(jax_api, "get_device_type", lambda: family)
        kernels.append(jax_api.wgrad_plan(inputs, wgrad, (256, 256), None, 32)[0])
    assert [type(kernel).__name__ for kernel in kernels] == [
        "BlockScaledMoEGroupedGemmWgradKernel",
        "BlockScaledMoEGroupedGemmWgradRubinKernel",
        "BlockScaledMoEGroupedGemmWgradKernel",
    ]
    assert kernels[0] is kernels[2]


def test_canonical_jax_wrappers_without_torch():
    skip_unless_sm100()
    import os
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent("""
        import sys
        sys.modules['torch'] = None
        import jax
        import jax.numpy as jnp
        import ml_dtypes
        import numpy as np
        from functools import partial
        from cudnn import grouped_gemm_dglu_wrapper_sm100, grouped_gemm_quant_wrapper_sm100, grouped_gemm_wgrad_wrapper_sm100
        fp8 = ml_dtypes.float8_e4m3fn
        a = jnp.ones((256, 256), fp8)
        b = jnp.ones((1, 256, 256), fp8)
        c = jnp.ones((256, 512), jnp.bfloat16)
        sf = jnp.full((1, 2, 2, 32, 4, 4), 127, jnp.uint8)
        offsets = jnp.array([256], jnp.int32)
        ones = jnp.ones((1,), jnp.float32)
        prob = jnp.ones((256,), jnp.float32)
        dglu = partial(grouped_gemm_dglu_wrapper_sm100, sfb_tensor=sf, norm_const_tensor=ones, dprob_tensor=None, d_dtype=fp8, sf_vec_size=32)
        out = jax.jit(dglu)(a, c, sf, offsets, ones, ones, prob, b_tensor=b)
        assert np.isfinite(np.asarray(out['dprob_tensor'])).all()
        import cudnn.ops
        dglu = partial(cudnn.ops.grouped_gemm_dglu_backward, sfb_tensor=sf, norm_const_tensor=ones, dprob_tensor=None, d_dtype=fp8, sf_vec_size=32)
        out = jax.jit(dglu)(a, c, sf, offsets, ones, ones, prob, b_tensor=b)
        assert np.isfinite(np.asarray(out['dprob_tensor'])).all()
        wgrad = partial(grouped_gemm_wgrad_wrapper_sm100, sf_vec_size=32)
        sf_t = jnp.full((256, 8), 127, jnp.uint8)
        out = jax.jit(wgrad)(a, a, sf_t, sf_t, offsets)
        np.testing.assert_array_equal(np.asarray(out['wgrad_tensor']).astype(np.float32), 256)
        out = jax.jit(partial(cudnn.ops.grouped_gemm_wgrad_backward, sf_vec_size=32))(a, a, sf_t, sf_t, offsets)
        np.testing.assert_array_equal(np.asarray(out['wgrad_tensor']).astype(np.float32), 256)
        quant = partial(grouped_gemm_quant_wrapper_sm100, sf_vec_size=32, generate_amax=False)
        out = jax.jit(quant)(a, sf, offsets, ones, b_tensor=b, sfb_tensor=sf)
        np.testing.assert_array_equal(np.asarray(out['d_tensor']).astype(np.float32), 256)
        import cudnn
        srelu = partial(cudnn.grouped_gemm_srelu_wrapper_sm100, sf_vec_size=32)
        out = jax.jit(srelu)(a, b, sf, sf, offsets, ones, prob_tensor=prob)
        np.testing.assert_array_equal(np.asarray(out['c_tensor']).astype(np.float32), 256)
        dsrelu = partial(cudnn.grouped_gemm_dsrelu_wrapper_sm100, sf_vec_size=32, d_dtype=fp8, norm_const_tensor=ones)
        out = jax.jit(dsrelu)(a, b, jnp.ones((256, 256), jnp.bfloat16), sf, sf, offsets, ones, prob)
        assert np.isfinite(np.asarray(out['dprob_tensor'])).all()
        # Packed FP4 ones (0x22), E4M3 unit scales (0x38), scales per 16.
        a4 = jnp.full((256, 128), 0x22, jnp.uint8)
        b4 = jnp.full((1, 256, 128), 0x22, jnp.uint8)
        sf4 = jnp.full((1, 2, 4, 32, 4, 4), 0x38, jnp.uint8).view(ml_dtypes.float8_e4m3fn)
        import cutlass
        hadamards = [cudnn.grouped_gemm_glu_hadamard_wrapper_sm100]
        if hasattr(cutlass, 'FloatNV8E5M3FNU'):
            hadamards.append(cudnn.grouped_gemm_glu_hadamard_quant_wrapper_sm100)
        for hadamard in hadamards:
            out = jax.jit(hadamard)(a4, sf4, offsets, ones, prob, b_tensor=b4, sfb_tensor=sf4)
            np.testing.assert_array_equal(np.asarray(out['c_tensor']).astype(np.float32), 256)
        glu = partial(cudnn.grouped_gemm_glu_wrapper_sm100, generate_c=True)
        bf = jnp.ones((256, 256), jnp.bfloat16)
        out = jax.jit(glu)(bf, None, offsets, ones, b_tensor=jnp.ones((1, 256, 256), jnp.bfloat16), prob_tensor=prob)
        np.testing.assert_array_equal(np.asarray(out['c_tensor']).astype(np.float32), 256)
        assert sys.modules['torch'] is None
    """)
    result = subprocess.run(
        [sys.executable, "-c", script], env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}, capture_output=True, text=True, timeout=180
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("data_format", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("act_func", ["swiglu", "geglu"])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
def test_canonical_jax_glu_fp4(data_format, act_func, shared_wrapper):
    skip_unless_sm100()
    import cudnn

    arrays, sf_vec_size = block_scaled_problem(data_format, 4)
    eager = partial(cudnn.grouped_gemm_glu_wrapper_sm100, sf_vec_size=sf_vec_size, act_func=act_func, generate_c=True)
    reference = eager(**torch_inputs(arrays), d_dtype=torch.bfloat16)
    assert reference["amax_tensor"] is not None and reference["sfd_row_tensor"] is None
    # Torch allocates D_col but the kernel does not write it without quantization.
    reference["d_col_tensor"] = None
    bridge = eager if shared_wrapper else partial(cudnn.grouped_gemm_glu_jax_sm100, sf_vec_size=sf_vec_size, act_func=act_func, generate_c=True)
    bridge = partial(bridge, d_dtype=ml_dtypes.bfloat16)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    poison_allocator()
    assert_outputs(bridge(**inputs), reference)
    compiled = jax.jit(bridge, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    assert_outputs(compiled(**inputs), reference)
    # The amax accumulator must restart from -inf on every call.
    assert_outputs(compiled(**inputs), reference)


@pytest.mark.parametrize("data_format", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("act_func", ["dswiglu", "dgeglu"])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
def test_canonical_jax_dglu_fp4(data_format, act_func, shared_wrapper):
    skip_unless_sm100()
    import cudnn

    arrays, sf_vec_size = block_scaled_problem(data_format, 4, backward=True)
    m = arrays["a_tensor"].shape[0]
    eager = partial(cudnn.grouped_gemm_dglu_wrapper_sm100, sf_vec_size=sf_vec_size, act_func=act_func)
    reference = eager(**torch_inputs(arrays), dprob_tensor=torch.zeros((m,), device="cuda"), d_dtype=torch.bfloat16)
    assert reference["amax_tensor"] is not None and reference["sfd_row_tensor"] is None
    # Torch allocates D_col but the kernel does not write it without quantization.
    reference["d_col_tensor"] = None
    bridge = partial(eager, dprob_tensor=None) if shared_wrapper else partial(cudnn.grouped_gemm_dglu_jax_sm100, sf_vec_size=sf_vec_size, act_func=act_func)
    bridge = partial(bridge, d_dtype=ml_dtypes.bfloat16)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    poison_allocator()
    assert_outputs(bridge(**inputs), reference)
    compiled = jax.jit(bridge, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    assert_outputs(compiled(**inputs), reference)
    # The dprob and amax accumulators must restart on every call.
    assert_outputs(compiled(**inputs), reference)


@pytest.mark.parametrize(
    "shared_wrapper,option,value",
    [
        (True, "sf_vec_size", 16),
        (True, "b_major", "n"),
        (True, "sf_fp8_dtype_override", "e5m3"),
        (True, "act_func", "invalid"),
        (False, "n", 512),
        (False, "vector_f32", True),
        (False, "act_func", "invalid"),
    ],
)
def test_jax_glu_rejects_unsupported_options(shared_wrapper, option, value):
    skip_unless_sm100()
    import cudnn

    inputs = {name: jnp.asarray(array) for name, array in problem(False, 1, True, False).items()}
    fn = partial(cudnn.grouped_gemm_glu_wrapper_sm100, sf_vec_size=32) if shared_wrapper else cudnn.grouped_gemm_glu_jax_sm100
    options = {"d_dtype": ml_dtypes.float8_e4m3fn, option: value}
    with pytest.raises(ValueError, match=option):
        fn(**inputs, **options)


@pytest.mark.parametrize(
    "backward,name,shape",
    [(False, "alpha", (1,)), (False, "norm_const", (0,)), (True, "alpha", (1,)), (True, "beta", (1,)), (True, "norm_const", (0,))],
)
def test_canonical_jax_rejects_malformed_scalar_buffers(backward, name, shape):
    skip_unless_sm100()
    import cudnn

    inputs = {key: jnp.asarray(array) for key, array in problem(backward, 4, True, False).items()}
    inputs[f"{name}_tensor"] = jnp.ones(shape, jnp.float32)
    bridge = grouped_gemm_dswiglu if backward else partial(cudnn.grouped_gemm_glu_jax_sm100, d_dtype=ml_dtypes.float8_e4m3fn)
    # Lowering first keeps a missing check from launching the kernel on malformed buffers.
    with pytest.raises(ValueError, match=name):
        jax.jit(bridge).lower(**inputs)
    with pytest.raises(ValueError, match=name):
        bridge(**inputs)


@pytest.mark.parametrize("backward", [False, True])
def test_canonical_jax_rejects_invalid_sf(backward):
    skip_unless_sm100()
    import cudnn

    inputs = {name: jnp.asarray(array) for name, array in problem(backward, 1, True, False).items()}
    inputs["sfa_tensor"] = inputs["sfa_tensor"][:-1]
    bridge = JAX_ENTRY["dswiglu" if backward else "swiglu"]
    with pytest.raises(ValueError, match="SFA"):
        jax.jit(bridge)(**inputs)


def test_canonical_jax_forward_backward_chain(monkeypatch):
    skip_unless_sm100()
    import cudnn
    import cudnn.gemm.cutedsl.grouped.dswiglu.api as eager_api

    monkeypatch.setattr(eager_api, "_cache_of_GroupedGemmDswigluSm100Objects", {})
    forward = problem(False, 4, False, False)
    forward["b_tensor"] = np.tile(forward["b_tensor"], (1, 2, 1))
    forward["sfb_tensor"] = np.tile(forward["sfb_tensor"], (1, 2, 1, 1, 1, 1))
    backward = problem(True, 4, False, False)
    forward_ref = cudnn.grouped_gemm_swiglu_wrapper_sm100(**torch_inputs(forward), d_dtype=torch.float8_e4m3fn, sf_vec_size=32)
    backward_torch = torch_inputs(backward)
    backward_torch["c_tensor"] = forward_ref["c_tensor"]
    backward_ref = cudnn.grouped_gemm_dswiglu_wrapper_sm100(**backward_torch, d_dtype=torch.float8_e4m3fn, sf_vec_size=32)
    backward.pop("c_tensor")

    def step(fwd, bwd):
        fwd_result = grouped_gemm_swiglu(**fwd)
        bwd_result = grouped_gemm_dswiglu(**bwd, c_tensor=fwd_result["c_tensor"])
        return fwd_result, bwd_result

    inputs = tuple({name: jnp.asarray(array) for name, array in values.items()} for values in (forward, backward))
    compiled = jax.jit(step, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    for _ in range(2):
        fwd_result, bwd_result = compiled(*inputs)
        assert_outputs(fwd_result, forward_ref)
        assert_outputs(bwd_result, backward_ref)


@pytest.mark.parametrize("shared_wrapper", [False, True])
def test_canonical_jax_without_torch(shared_wrapper):
    skip_unless_sm100()
    import os
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent("""
        import sys
        sys.modules['torch'] = None
        import jax
        import jax.numpy as jnp
        import ml_dtypes
        import numpy as np
        from functools import partial
        import cudnn._jax
        assert "cudnn.gemm.cutedsl.grouped.swiglu.jax_api" not in sys.modules
        assert "cudnn.gemm.cutedsl.grouped.glu.jax_api" not in sys.modules
        from cudnn.gemm.cutedsl.grouped.swiglu.jax_api import grouped_gemm_swiglu
        from cudnn.gemm.cutedsl.grouped.dswiglu.jax_api import grouped_gemm_dswiglu
        fp8 = ml_dtypes.float8_e5m2
        a = jnp.ones((256, 256), fp8)
        b = jnp.ones((1, 256, 256), fp8)
        sf = jnp.full((1, 2, 2, 32, 4, 4), 127, jnp.uint8)
        offsets = jnp.array([256], jnp.int32)
        alpha = jnp.ones((1,), jnp.float32)
        prob = jnp.ones((256,), jnp.float32)
        norm = jnp.array([0.01], jnp.float32)
        fwd = partial(grouped_gemm_swiglu, d_dtype=fp8)
        out = jax.jit(fwd)(a, b, sf, sf, offsets, alpha, prob_tensor=prob, norm_const_tensor=norm)
        np.testing.assert_array_equal(np.asarray(out['c_tensor']).astype(np.float32), 256)
        c = jnp.ones((256, 512), jnp.bfloat16)
        bwd = grouped_gemm_dswiglu
        out = jax.jit(bwd)(a, b, c, sf, sf, offsets, alpha, alpha, prob, norm)
        assert np.isfinite(np.asarray(out['dprob_tensor'])).all()
        assert sys.modules['torch'] is None
    """)
    if shared_wrapper:
        script = script.replace(
            "from cudnn.gemm.cutedsl.grouped.swiglu.jax_api import grouped_gemm_swiglu\n"
            "from cudnn.gemm.cutedsl.grouped.dswiglu.jax_api import grouped_gemm_dswiglu",
            "from cudnn import grouped_gemm_swiglu_wrapper_sm100, grouped_gemm_dswiglu_wrapper_sm100\n"
            "grouped_gemm_swiglu = partial(grouped_gemm_swiglu_wrapper_sm100, sf_vec_size=32)\n"
            "grouped_gemm_dswiglu = partial(grouped_gemm_dswiglu_wrapper_sm100, sf_vec_size=32, d_dtype=ml_dtypes.float8_e4m3fn)",
        )
    result = subprocess.run(
        [sys.executable, "-c", script], env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}, capture_output=True, text=True, timeout=180
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("backward", [False, True])
def test_canonical_jax_runtime_offsets_and_padding(backward, monkeypatch):
    skip_unless_sm100()
    import cudnn
    import cudnn.gemm.cutedsl.grouped.dswiglu.api as eager_api

    monkeypatch.setattr(eager_api, "_cache_of_GroupedGemmDswigluSm100Objects", {})
    arrays = problem(backward, 4, False, False)
    name = "dswiglu" if backward else "swiglu"
    bridge = JAX_ENTRY[name]
    compiled = jax.jit(bridge, compiler_options={"xla_gpu_enable_command_buffer": "FUSION,CUSTOM_CALL"})
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    jax.block_until_ready(compiled(**inputs))
    arrays["padded_offsets"] = np.array([0, 256, 256, 768], np.int32)
    inputs["padded_offsets"] = jnp.asarray(arrays["padded_offsets"])
    poison_allocator()
    result = jax.block_until_ready(compiled(**inputs))
    reference = getattr(cudnn, f"grouped_gemm_{name}_wrapper_sm100")(**torch_inputs(arrays), d_dtype=torch.float8_e4m3fn, sf_vec_size=32)
    keys = ("d_row_tensor", "d_col_tensor", "dprob_tensor") if backward else ("c_tensor", "d_tensor", "d_col_tensor")
    for key in keys:
        actual = np.asarray(result[key]).astype(np.float32)
        expected = reference[key].float().cpu().numpy()
        np.testing.assert_allclose(actual[:768], expected[:768], rtol=1e-4 if key == "dprob_tensor" else 0, atol=1e-4 if key == "dprob_tensor" else 0)
        if key == "dprob_tensor":
            np.testing.assert_array_equal(actual[768:], 0)
    # Rows below 768 are the first six 128-row scale atoms.
    for key, active in (("sfd_row_tensor", np.s_[:, :6]), ("sfd_col_tensor", np.s_[:, :, :6])):
        expected = reference[key].contiguous().view(torch.uint8).cpu().numpy()
        np.testing.assert_array_equal(np.asarray(result[key]).view(np.uint8)[active], expected[active])


@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize(
    "option,value",
    [
        ("current_stream", 0),
        ("sf_vec_size", 16),
        ("acc_dtype", jnp.float16),
        ("cd_major", "m"),
        ("vector_f32", True),
        ("m_aligned", 128),
    ],
)
@pytest.mark.parametrize("shared_wrapper", [False, True])
def test_jax_rejects_unsupported_options(backward, option, value, shared_wrapper):
    skip_unless_sm100()
    import cudnn

    inputs = {name: jnp.asarray(array) for name, array in problem(backward, 1, True, False).items()}
    wrapper = JAX_ENTRY["dswiglu" if backward else "swiglu"]
    options = {}
    if shared_wrapper:
        wrapper = getattr(cudnn, f"grouped_gemm_{'dswiglu' if backward else 'swiglu'}_wrapper_sm100")
        options.update(d_dtype=ml_dtypes.float8_e4m3fn, sf_vec_size=32)
    options[option] = value
    with pytest.raises(ValueError if shared_wrapper else TypeError, match=option):
        jax.jit(partial(wrapper, **options))(**inputs)


@pytest.mark.parametrize("option", ["dprob_tensor_buf", "amax_tensor_buf", "epilogue_op"])
@pytest.mark.parametrize("shared_wrapper", [False, True])
def test_jax_backward_rejects_output_buffers_and_epilogues(option, shared_wrapper):
    skip_unless_sm100()

    inputs = {name: jnp.asarray(array) for name, array in problem(True, 1, True, False).items()}
    options = {option: "relu" if option == "epilogue_op" else jnp.empty((256,))}
    entry = grouped_gemm_dswiglu
    if shared_wrapper:
        from cudnn import grouped_gemm_dswiglu_wrapper_sm100

        entry = partial(grouped_gemm_dswiglu_wrapper_sm100, d_dtype=ml_dtypes.float8_e4m3fn, sf_vec_size=32)
    with pytest.raises(ValueError if shared_wrapper else TypeError, match=option):
        entry(**inputs, **options)


@pytest.mark.parametrize("backward", [False, True])
def test_jax_namespace_rejects_mixed_frameworks_and_missing_alpha(backward):
    skip_unless_sm100()
    import cudnn

    arrays = problem(backward, 1, True, False)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    wrapper = JAX_ENTRY["dswiglu" if backward else "swiglu"]
    alpha = inputs["alpha_tensor"]
    inputs["alpha_tensor"] = None
    with pytest.raises(ValueError, match="alpha_tensor is required"):
        wrapper(**inputs)
    inputs["alpha_tensor"] = alpha
    inputs["b_tensor"] = None
    with pytest.raises(ValueError, match="b_tensor is required"):
        wrapper(**inputs)
    inputs["b_tensor"] = torch_inputs(arrays)["b_tensor"]
    with pytest.raises(ValueError, match="b_tensor must be a JAX"):
        wrapper(**inputs)


@pytest.mark.cpu_only_test
def test_no_separate_public_jax_entry_points():
    import cudnn

    assert not hasattr(cudnn, "grouped_gemm_swiglu_jax_sm100")
    assert not hasattr(cudnn, "grouped_gemm_dswiglu_jax_sm100")


def test_jax_backward_rejects_e5m2_output():
    skip_unless_sm100()

    inputs = {name: jnp.asarray(array) for name, array in problem(True, 1, True, False).items()}
    with pytest.raises(ValueError, match="d_dtype must be e4m3"):
        grouped_gemm_dswiglu(**inputs, d_dtype=ml_dtypes.float8_e5m2)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("operation", ["swiglu", "dswiglu"])
def test_torch_wrapper_without_jax(operation):
    import subprocess
    import sys

    script = f"""
import sys
sys.modules['jax'] = None
import cudnn
assert callable(cudnn.grouped_gemm_{operation}_wrapper_sm100)
assert sys.modules['jax'] is None
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("backward", [False, True])
def test_shared_wrapper_keeps_existing_defaults(backward):
    skip_unless_sm100()
    import cudnn

    wrapper = getattr(cudnn, f"grouped_gemm_{'dswiglu' if backward else 'swiglu'}_wrapper_sm100")
    inputs = {name: jnp.asarray(array) for name, array in problem(backward, 1, True, False).items()}
    with pytest.raises(ValueError, match="sf_vec_size"):
        wrapper(**inputs)
    with pytest.raises(ValueError, match="FP8 output dtype"):
        wrapper(**inputs, sf_vec_size=32)


@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
def test_canonical_jax_situ_empty_expert_and_capacity_tail(backward, shared_wrapper):
    skip_unless_situ_supported()
    import cudnn

    arrays = problem(backward, 4, False, False, n=512)
    arrays["padded_offsets"] = np.array([256, 256, 512, 768], np.int32)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    options = dict(
        act_func="dsituglu" if backward else "situglu",
        discrete_col_sfd=True,
        situ_beta1=2.0,
        situ_beta2=8.0,
    )
    if backward:
        reference = dglu_reference(arrays, **options)
        bridge = partial(cudnn.grouped_gemm_dglu_wrapper_sm100, dprob_tensor=None) if shared_wrapper else cudnn.grouped_gemm_dglu_jax_sm100
    else:
        options["generate_c"] = True
        reference = cudnn.grouped_gemm_glu_wrapper_sm100(**torch_inputs(arrays), sf_vec_size=32, d_dtype=torch.float8_e4m3fn, **options)
        bridge = cudnn.grouped_gemm_glu_wrapper_sm100 if shared_wrapper else cudnn.grouped_gemm_glu_jax_sm100
    compiled = jax.jit(partial(bridge, sf_vec_size=32, d_dtype=ml_dtypes.float8_e4m3fn, **options))
    result = jax.block_until_ready(compiled(**inputs))
    for name, expected in reference.items():
        if expected is None:
            assert result[name] is None
            continue
        actual = np.asarray(result[name])
        expected = expected.contiguous().view(torch.uint8).cpu().numpy().view(actual.dtype).reshape(actual.shape)
        if name == "sfd_row_tensor":
            actual, expected = actual[:, :6], expected[:, :6]
        elif name == "sfd_col_tensor":
            # Discrete column scales are packed per expert, not a global scale matrix.
            width = result["d_row_tensor" if backward else "d_tensor"].shape[1]
            count = 768 * width // 32
            actual, expected = actual.reshape(-1)[:count], expected.reshape(-1)[:count]
        else:
            actual, expected = actual[:768], expected[:768]
        if name == "dprob_tensor":
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
        else:
            np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8), err_msg=name)


@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
@pytest.mark.parametrize("field", ["situ_beta1", "situ_beta2"])
@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_canonical_jax_situ_rejects_invalid_caps(backward, field, value):
    skip_unless_situ_supported()
    import cudnn

    arrays = problem(backward, 1, True, False, n=512)
    inputs = {name: jnp.asarray(array) for name, array in arrays.items()}
    entry = cudnn.grouped_gemm_dglu_jax_sm100 if backward else cudnn.grouped_gemm_glu_jax_sm100
    with pytest.raises(ValueError, match=field):
        entry(**inputs, act_func="dsituglu" if backward else "situglu", d_dtype=ml_dtypes.float8_e4m3fn, **{field: value})


@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
@pytest.mark.parametrize("capability", [(9, 0), (10, 7), (12, 0)], ids=["sm90", "sm107", "sm120"])
def test_canonical_jax_situ_rejects_unsupported_gpu(backward, capability, monkeypatch):
    skip_unless_situ_supported()
    import cudnn
    from importlib import import_module

    module = import_module("cudnn.gemm.cutedsl.grouped.dglu.jax_api" if backward else "cudnn.gemm.cutedsl.grouped.glu.jax_api")
    monkeypatch.setattr(module, "get_compute_capability", lambda: capability)
    inputs = {name: jnp.asarray(array) for name, array in problem(backward, 1, True, False, n=512).items()}
    entry = cudnn.grouped_gemm_dglu_jax_sm100 if backward else cudnn.grouped_gemm_glu_jax_sm100
    with pytest.raises(ValueError, match="SM100/SM103"):
        entry(**inputs, act_func="dsituglu" if backward else "situglu", d_dtype=ml_dtypes.float8_e4m3fn)


def assert_situ_math_reference(arrays, result, backward, situ_betas):
    from gemm.cutedsl.test_discrete_grouped_gemm_swiglu_utils import run_discrete_grouped_gemm_ref
    from gemm.cutedsl.test_discrete_grouped_gemm_dswiglu_utils import run_discrete_dswiglu_ref
    from gemm.cutedsl.test_grouped_gemm_dswiglu_utils import compute_reference_row_quant

    assert np.all(arrays["sfa_tensor"] == 127) and np.all(arrays["sfb_tensor"] == 127)
    rows = int(arrays["padded_offsets"][-1])
    tensors = torch_inputs(arrays)
    a = tensors["a_tensor"][:rows].float().unsqueeze(-1)
    weights = [b.float().unsqueeze(-1) for b in tensors["b_tensor"]]
    act_func = "dsituglu" if backward else "situglu"
    caps = dict(situ_beta1=situ_betas[0], situ_beta2=situ_betas[1])
    ref_options = dict(
        a_ref=a,
        b_ref_list=weights,
        sfa_ref=torch.ones_like(a),
        sfb_ref_list=[torch.ones_like(b) for b in weights],
        alpha_tensor=tensors["alpha_tensor"],
        prob_tensor=tensors["prob_tensor"][:rows].view(-1, 1, 1),
        aligned_group_m_list=np.diff(np.r_[0, arrays["padded_offsets"]]).tolist(),
        valid_m=rows,
        act_func=act_func,
        **caps,
    )
    precision = torch.get_float32_matmul_precision()
    try:
        # Reference GEMMs must not inherit TF32 from the test image.
        torch.set_float32_matmul_precision("highest")
        if backward:
            reference = run_discrete_dswiglu_ref(**ref_options, c_ref=tensors["c_tensor"][:rows].float().unsqueeze(-1), beta_tensor=tensors["beta_tensor"])
        else:
            reference = run_discrete_grouped_gemm_ref(**ref_options)
    finally:
        torch.set_float32_matmul_precision(precision)
    _, quantized = compute_reference_row_quant(reference["d_ref"], torch.float8_e4m3fn, torch.float8_e8m0fnu, 32, float(arrays["norm_const_tensor"][0]))
    name = "d_row_tensor" if backward else "d_tensor"
    actual = torch.from_numpy(np.asarray(result[name])[:rows].astype(np.float32))
    torch.testing.assert_close(actual, quantized.squeeze(-1).cpu(), atol=0.125, rtol=0.125)
    name = "dprob_tensor" if backward else "c_tensor"
    expected = reference["dprob_ref" if backward else "c_ref"].cpu()
    expected = expected.reshape(-1) if backward else expected.squeeze(-1)
    torch.testing.assert_close(torch.from_numpy(np.asarray(result[name])[:rows].astype(np.float32)), expected, atol=0.1, rtol=0.01)


@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
@pytest.mark.parametrize("situ_betas", [(4.0, 25.0), (2.0, 8.0)], ids=["default-caps", "custom-caps"])
def test_canonical_jax_situ_matches_math_reference(backward, situ_betas):
    skip_unless_situ_supported()
    import cudnn

    arrays = problem(backward, 2, False, False, n=512)
    arrays["sfa_tensor"].fill(127)
    arrays["sfb_tensor"].fill(127)
    arrays["alpha_tensor"] = np.array([0.5, 1.0], np.float32)
    if backward:
        arrays["beta_tensor"] = np.array([0.5, 1.5], np.float32)
    act_func = "dsituglu" if backward else "situglu"
    caps = dict(situ_beta1=situ_betas[0], situ_beta2=situ_betas[1])
    options = dict(act_func=act_func, discrete_col_sfd=False, d_dtype=ml_dtypes.float8_e4m3fn, **caps)
    if not backward:
        options["generate_c"] = True
    entry = cudnn.grouped_gemm_dglu_jax_sm100 if backward else cudnn.grouped_gemm_glu_jax_sm100
    result = jax.block_until_ready(jax.jit(partial(entry, **options))(**{name: jnp.asarray(array) for name, array in arrays.items()}))
    assert_situ_math_reference(arrays, result, backward, situ_betas)


@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
@pytest.mark.parametrize("shared_wrapper", [False, True], ids=["jax_entry", "wrapper"])
@pytest.mark.parametrize("discrete_col_sfd", [False, True], ids=["global-scales", "expert-scales"])
def test_canonical_jax_situ_changed_data_and_routing(backward, shared_wrapper, discrete_col_sfd):
    skip_unless_situ_supported()
    import cudnn

    arrays = problem(backward, 2, False, False, n=512)
    eager = cudnn.grouped_gemm_dglu_wrapper_sm100 if backward else cudnn.grouped_gemm_glu_wrapper_sm100
    entry = cudnn.grouped_gemm_dglu_jax_sm100 if backward else cudnn.grouped_gemm_glu_jax_sm100
    bridge = partial(eager, sf_vec_size=32, **({"dprob_tensor": None} if backward else {})) if shared_wrapper else entry
    options = dict(act_func="dsituglu" if backward else "situglu", discrete_col_sfd=discrete_col_sfd, situ_beta1=2.0, situ_beta2=8.0)
    if not backward:
        options["generate_c"] = True
    compiled = jax.jit(partial(bridge, d_dtype=ml_dtypes.float8_e4m3fn, **options))
    for offsets in ([256, 512], [0, 512], [512, 512], [256, 512]):
        arrays["padded_offsets"] = np.array(offsets, np.int32)
        arrays["a_tensor"] = (-arrays["a_tensor"].astype(np.float32)).astype(ml_dtypes.float8_e4m3fn)
        arrays["alpha_tensor"] *= 0.5
        if backward:
            arrays["beta_tensor"] *= 0.5
        reference = dglu_reference(arrays, **options) if backward else eager(**torch_inputs(arrays), sf_vec_size=32, d_dtype=torch.float8_e4m3fn, **options)
        assert_outputs(compiled(**{name: jnp.asarray(array) for name, array in arrays.items()}), reference)
