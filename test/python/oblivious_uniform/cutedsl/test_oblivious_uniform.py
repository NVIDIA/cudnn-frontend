# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``cudnn.utils.oblivious_uniform`` (hardware-oblivious uniform weight init)."""

from __future__ import annotations

import enum
import math

import pytest
import torch

from cudnn.frost import buffers as frost_buffers
from determinism_utils import assert_bitwise, assert_replays, tensor_record
from cudnn.oblivious_uniform.reference import (
    fma_rn_f32,
    oblivious_uniform_element,
    oblivious_uniform_reference,
    param_id_to_uint64,
    philox4x32_10,
    resolve_bounds,
)

pytestmark = pytest.mark.L0

_ALL_DTYPES = (torch.float32, torch.bfloat16, torch.float16, torch.float64)


def _require_gpu_and_dsl() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    cc = torch.cuda.get_device_capability()
    if cc[0] < 8:
        pytest.skip(f"oblivious_uniform requires SM80+, found SM{cc[0]}{cc[1]}")
    err = frost_buffers.cutedsl_requirement_error("oblivious_uniform", require_installed=True)
    if err is None:
        err = frost_buffers.cutedsl_arch_requirement_error(cc)
    if err is None:
        err = frost_buffers.cutedsl_compiler_requirement_error(cc)
    if err is not None:
        pytest.skip(err)


# ---------------------------------------------------------------------------
# Pure host reference & math tests (no GPU or CuTe DSL needed)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only_test
def test_philox4x32_10_known_answer_vectors():
    """Verify Philox4x32-10 against Salmon et al. / Random123 official KAT vectors."""
    assert philox4x32_10(0, 0, 0, 0, 0, 0) == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)
    assert philox4x32_10(0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF) == (
        0x408F276D,
        0x41C83B0E,
        0xA20BC7C6,
        0x6D5451FD,
    )
    assert philox4x32_10(0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344, 0xA4093822, 0x299F31D0) == (
        0xD16CFE09,
        0x94FDCCEB,
        0x5001E420,
        0x24126EA1,
    )


@pytest.mark.cpu_only_test
def test_param_id_hashing_is_deterministic():
    """String param_ids map via SHA-256 (independent of PYTHONHASHSEED)."""
    h1 = param_id_to_uint64("model.layers.0.self_attn.q_proj.weight")
    h2 = param_id_to_uint64("model.layers.0.self_attn.q_proj.weight")
    h3 = param_id_to_uint64("model.layers.0.self_attn.k_proj.weight")
    assert h1 == h2
    assert h1 != h3
    assert 0 <= h1 < (1 << 64)
    assert param_id_to_uint64(-1) == (1 << 64) - 1
    assert param_id_to_uint64((1 << 64) - 1) == (1 << 64) - 1


@pytest.mark.cpu_only_test
def test_fma_rn_f32_exact_midpoints():
    """Verify Boldo-Melquiond round-to-odd FMA matches exact Fraction arithmetic on ties."""
    from fractions import Fraction
    import struct

    def f32_exact_fma(a: float, b: float, c: float) -> float:
        val = Fraction(a) * Fraction(b) + Fraction(c)
        return struct.unpack("<f", struct.pack("<f", float(val)))[0]

    # This subtraction nudges a midpoint down by less than a float64 ULP.
    # Converting the exact sum to float64 first would round up on the FP32 tie.
    assert fma_rn_f32(0.75, 1 + 2**-23, -(2**-60)) == 0.75 + 2**-24

    # The sums below are exactly representable in float64.
    cases = [
        (1.0 + 2.0**-23, 1.0 + 2.0**-23, 2.0**-47),
        (1.0 + 2.0**-23, 1.0 - 2.0**-23, -(2.0**-24)),
        (float.fromhex("0x1.000002p0"), float.fromhex("0x1.000002p0"), float.fromhex("0x1.0p-47")),
        (0.5, 0.25, -0.125),
        (float(16777215) * (2.0**-24), 2.0, -1.0),
    ]
    for a, b, c in cases:
        a32 = struct.unpack("<f", struct.pack("<f", a))[0]
        b32 = struct.unpack("<f", struct.pack("<f", b))[0]
        c32 = struct.unpack("<f", struct.pack("<f", c))[0]
        got = fma_rn_f32(a32, b32, c32)
        expected = f32_exact_fma(a32, b32, c32)
        assert struct.pack("<f", got) == struct.pack("<f", expected)


@pytest.mark.parametrize("dtype", _ALL_DTYPES)
@pytest.mark.cpu_only_test
def test_reference_scalar_matches_vectorized(dtype):
    """Pure-Python scalar reference and vectorized PyTorch reference agree bit-for-bit."""
    tag = {torch.float32: "float32", torch.bfloat16: "bfloat16", torch.float16: "float16", torch.float64: "float64"}[dtype]
    offset = 5
    numel = 37
    vec = oblivious_uniform_reference((numel,), -0.02, 0.02, dtype=dtype, seed=12345, param_id="embed.weight", offset=offset)
    scalar_vals = [oblivious_uniform_element(offset + i, -0.02, 0.02, tag, seed=12345, param_id="embed.weight") for i in range(numel)]
    expected = torch.tensor(scalar_vals, dtype=dtype)
    assert torch.equal(vec, expected)


# ---------------------------------------------------------------------------
# Rule 7 DSL version gate & validation tests
# ---------------------------------------------------------------------------


def test_subfloor_cutedsl_declines_before_importing_kernel(monkeypatch):
    """Rule 7: a sub-floor CuTe DSL declines with a version error before kernel import."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    cc = torch.cuda.get_device_capability()
    if cc[0] < 8:
        pytest.skip(f"requires SM80+, found SM{cc[0]}{cc[1]}")

    import cudnn.oblivious_uniform.api as api_mod

    monkeypatch.setattr(frost_buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.6.2")))
    x = torch.empty(16, dtype=torch.float32, device="cuda")
    with pytest.raises(ImportError, match="4.8.0"):
        api_mod.oblivious_uniform(x)


@pytest.mark.cpu_only_test
def test_sm107_declines_old_compiler_before_kernel_import(monkeypatch):
    """An available DSL target still needs a compiler that supports it."""
    import cudnn.oblivious_uniform.api as api

    monkeypatch.setattr(api, "_device_meta", lambda _: ((10, 7), 1))
    monkeypatch.setattr(frost_buffers, "cutedsl_requirement_error", lambda *args, **kwargs: None)
    monkeypatch.setattr(frost_buffers, "cutedsl_arch_requirement_error", lambda cc: None)
    monkeypatch.setattr(frost_buffers, "cutedsl_compiler_version", lambda: (13, 3))
    monkeypatch.setattr(api, "_runtime_modules", lambda: pytest.fail("imported kernels before checking the compiler"))
    with pytest.raises(ImportError, match=r"CUDA 13\.4.*CUDA 13\.3"):
        api._resolve_hot_entry(0, torch.float32)


@pytest.mark.cpu_only_test
def test_reversed_integer_bounds_before_float_conversion():
    """Converting to float first would make the two endpoints compare equal."""
    with pytest.raises(ValueError, match="low <= high"):
        resolve_bounds(2**53 + 1, 2**53, "float64")


def test_input_validation_errors():
    """Invalid arguments fail loudly before launch (Rules 1 & 2)."""
    import cudnn

    with pytest.raises(TypeError, match="torch.Tensor"):
        cudnn.utils.oblivious_uniform([1.0, 2.0])  # type: ignore[arg-type]

    cpu_t = torch.empty(16, dtype=torch.float32, device="cpu")
    with pytest.raises(ValueError, match="CUDA tensor"):
        cudnn.utils.oblivious_uniform(cpu_t)

    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    int_t = torch.empty(16, dtype=torch.int32, device="cuda")
    with pytest.raises(TypeError, match="float32"):
        cudnn.utils.oblivious_uniform(int_t)

    non_contig = torch.empty(8, 8, dtype=torch.float32, device="cuda").t()
    with pytest.raises(ValueError, match="contiguous"):
        cudnn.utils.oblivious_uniform(non_contig)

    f32 = torch.empty(16, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="low <= high"):
        cudnn.utils.oblivious_uniform(f32, low=2.0, high=1.0)
    with pytest.raises(ValueError, match="finite"):
        cudnn.utils.oblivious_uniform(f32, low=0.0, high=float("inf"))
    with pytest.raises(ValueError, match="finite"):
        cudnn.utils.oblivious_uniform(f32, low=float("nan"), high=1.0)
    with pytest.raises(ValueError, match="offset"):
        cudnn.utils.oblivious_uniform(f32, offset=-1)
    with pytest.raises(TypeError, match="seed"):
        cudnn.utils.oblivious_uniform(f32, seed=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="low"):
        cudnn.utils.oblivious_uniform(f32, low=False, high=1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="high"):
        cudnn.utils.oblivious_uniform(f32, low=0.0, high=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="param_id"):
        cudnn.utils.oblivious_uniform(f32, param_id=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="64 bits"):
        cudnn.utils.oblivious_uniform(f32, seed=1 << 64)

    grad_t = torch.empty(16, dtype=torch.float32, device="cuda", requires_grad=True)
    with pytest.raises(RuntimeError, match="requires grad"):
        cudnn.utils.oblivious_uniform(grad_t)

    fp16_t = torch.empty(16, dtype=torch.float16, device="cuda")
    with pytest.raises(ValueError, match="finite range"):
        cudnn.utils.oblivious_uniform(fp16_t, low=-100000.0, high=100000.0)


# ---------------------------------------------------------------------------
# GPU bitwise correctness, topology invariance, and hard-rule tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", _ALL_DTYPES)
@pytest.mark.parametrize(
    "shape",
    [
        (),
        (0,),
        (1,),
        (2,),
        (3,),
        (4,),
        (5,),
        (7,),
        (8,),
        (9,),
        (15,),
        (16,),
        (17,),
        (63,),
        (255,),
        (256,),
        (257,),
        (1024,),
        (33, 47),
        (128, 128),
        (100003,),
    ],
)
def test_gpu_matches_cpu_reference_bitexact(dtype, shape):
    """GPU output is bit-for-bit identical to the CPU reference across shapes and dtypes."""
    _require_gpu_and_dsl()
    import cudnn

    out = torch.full(shape, float("nan"), dtype=dtype, device="cuda")
    ret = cudnn.utils.oblivious_uniform(out, -0.02, 0.02, seed=20261211, param_id="layers.0.mlp.w1")
    assert ret is out
    ref = oblivious_uniform_reference(shape, -0.02, 0.02, dtype=dtype, seed=20261211, param_id="layers.0.mlp.w1", device="cpu")
    assert torch.equal(out.cpu(), ref)


@pytest.mark.parametrize("dtype", _ALL_DTYPES)
@pytest.mark.parametrize(
    "low,high",
    [
        (0.0, 1.0),
        (-1.0, 1.0),
        (-0.02, 0.02),
        (10.0, 10.5),
        (-100.0, -50.0),
        (3.5, 3.5),
        (1.0, 1.0 + 1e-7),
        (1.0, 1.0 + 3 * 2**-11 - 2**-30),  # FP32 rounds the upper bound to an FP16 midpoint.
    ],
)
def test_bounds_and_degenerate_ranges(dtype, low, high):
    """Every element satisfies [dtype(low), dtype(high)) and matches reference bit-for-bit."""
    _require_gpu_and_dsl()
    import cudnn

    shape = (4099,)
    out = torch.full(shape, float("nan"), dtype=dtype, device="cuda")
    cudnn.utils.oblivious_uniform(out, low, high, seed=7, param_id=99)
    ref = oblivious_uniform_reference(shape, low, high, dtype=dtype, seed=7, param_id=99, device="cpu")
    out_cpu = out.cpu()
    assert torch.equal(out_cpu, ref)
    assert torch.isfinite(out_cpu).all()

    compute = torch.float64 if dtype == torch.float64 else torch.float32
    low_t = torch.tensor(low, dtype=compute).to(dtype)
    high_t = torch.tensor(high, dtype=compute).to(dtype)
    if low_t < high_t:
        assert (out_cpu >= low_t).all()
        assert (out_cpu < high_t).all()
    else:
        assert (out_cpu == low_t).all()


@pytest.mark.parametrize("dtype", _ALL_DTYPES)
def test_topology_invariance_across_simulated_sm_counts(dtype):
    """Output bytes are bitwise identical regardless of grid size / SM count (108, 132, 148, 152, ...)."""
    _require_gpu_and_dsl()
    import cudnn

    shape = (1024, 515)
    grid_sizes = (1, 2, 7, 108, 132, 148, 152, 256, 1024)
    baseline = torch.empty(shape, dtype=dtype, device="cuda")
    cudnn.utils.oblivious_uniform(baseline, -1.0, 1.0, seed=42, param_id="embed.weight", _grid_size=grid_sizes[0])

    for grid in grid_sizes[1:]:
        candidate = torch.full(shape, float("nan"), dtype=dtype, device="cuda")
        cudnn.utils.oblivious_uniform(candidate, -1.0, 1.0, seed=42, param_id="embed.weight", _grid_size=grid)
        assert_bitwise({"out": candidate}, {"out": baseline}, f"{dtype} grid_size={grid}")


@pytest.mark.parametrize("dtype", _ALL_DTYPES)
def test_shape_invariance(dtype):
    """Equal-numel tensors of different shapes receive identical flat bytes."""
    _require_gpu_and_dsl()
    import cudnn

    numel = 65536
    shapes = [(numel,), (256, 256), (16, 64, 64), (2, 8, 32, 128)]
    ref = torch.empty(shapes[0], dtype=dtype, device="cuda")
    cudnn.utils.oblivious_uniform(ref, -0.5, 0.5, seed=999, param_id="fc.weight")
    for shp in shapes[1:]:
        t = torch.empty(shp, dtype=dtype, device="cuda")
        cudnn.utils.oblivious_uniform(t, -0.5, 0.5, seed=999, param_id="fc.weight")
        assert_bitwise({"out": t.reshape(-1)}, {"out": ref}, str(shp))


@pytest.mark.parametrize(
    "dtype,expected_sha256",
    [
        (torch.float32, "4abf854aacb82241327cc0332a187b3f3461d9256f9192378b08667735f96d27"),
        (torch.bfloat16, "c117c079f820c0bf64ab4fde92cfae1b4f5b0d7376c5a856d1f9126f9ab8077f"),
        (torch.float16, "1c6bd5ed575c35666c21ff052755e970e4e3b6b906ef43a9ddf9242cd035d613"),
        (torch.float64, "8f38b8e04c2f7fb4f300bd332b7367a41a0a693e9772667993a92b47c195e549"),
    ],
)
def test_oblivious_uniform_golden(dtype, expected_sha256):
    """All runtimes share a golden so a change in the common parameter hash cannot silently change weights."""
    _require_gpu_and_dsl()
    import cudnn

    options = dict(low=-1.0, high=1.0, seed=123, param_id="sharded.weight", offset=5)

    def fill():
        out = torch.empty(37, dtype=dtype, device="cuda")
        return {"out": cudnn.utils.oblivious_uniform(out, **options)}

    actual = assert_replays(fill)["out"].cpu()
    reference = oblivious_uniform_reference((37,), dtype=dtype, **options)
    assert_bitwise({"out": actual}, {"out": reference}, "CPU reference")
    assert tensor_record(actual)["sha256"] == expected_sha256


@pytest.mark.parametrize("dtype", _ALL_DTYPES)
def test_sharded_offset_and_unaligned_views(dtype):
    """Sharded offsets (aligned and unaligned) and unaligned pointer slices match full tensor bit-for-bit."""
    _require_gpu_and_dsl()
    import cudnn

    total = 4111

    def fill():
        out = torch.empty(total, dtype=dtype, device="cuda")
        return {"out": cudnn.utils.oblivious_uniform(out, -1.0, 1.0, seed=123, param_id="sharded.weight")}

    full = assert_replays(fill)

    # 1. Fresh aligned buffers with arbitrary odd/non-multiple-of-8 offsets.
    cuts = [0, 1, 3, 6, 13, 257, 1000, 2049, 4108, total]
    shards = []
    for start, end in zip(cuts[:-1], cuts[1:]):
        shard = torch.full((end - start,), float("nan"), dtype=dtype, device="cuda")
        cudnn.utils.oblivious_uniform(shard, -1.0, 1.0, seed=123, param_id="sharded.weight", offset=start)
        shards.append(shard)
    assert_bitwise({"out": torch.cat(shards)}, full, "shards")

    # 2. Misaligned slices inside a single allocation (unaligned data_ptr).
    buf = torch.full((total + 17,), float("nan"), dtype=dtype, device="cuda")
    for shift in (1, 2, 3, 5, 7):
        view = buf[shift : shift + total]
        cudnn.utils.oblivious_uniform(view, -1.0, 1.0, seed=123, param_id="sharded.weight", offset=0)
        assert_bitwise({"out": view}, full, f"shift={shift}")


@pytest.mark.parametrize("dtype", _ALL_DTYPES)
def test_large_64bit_offset(dtype):
    """Offsets > 2^32 preserve all 64 counter bits without truncation."""
    _require_gpu_and_dsl()
    import cudnn

    # Cross the carry into the high counter word even with four elements per group.
    large_offset = (1 << 34) - 3
    out = torch.empty(67, dtype=dtype, device="cuda")
    cudnn.utils.oblivious_uniform(out, -1.0, 1.0, seed=(1 << 63) + 17, param_id=(1 << 63) + 29, offset=large_offset)
    ref = oblivious_uniform_reference(
        (67,),
        -1.0,
        1.0,
        dtype=dtype,
        seed=(1 << 63) + 17,
        param_id=(1 << 63) + 29,
        offset=large_offset,
        device="cpu",
    )
    assert torch.equal(out.cpu(), ref)


@pytest.mark.parametrize("dtype", _ALL_DTYPES)
def test_distribution_statistics_and_independence(dtype):
    """Samples match Uniform(low, high) moments/range and are independent across param_ids/seeds."""
    _require_gpu_and_dsl()
    import cudnn

    n = 1 << 20
    a = torch.empty(n, dtype=dtype, device="cuda")
    b = torch.empty(n, dtype=dtype, device="cuda")
    cudnn.utils.oblivious_uniform(a, 0.0, 1.0, seed=1, param_id="param_a")
    cudnn.utils.oblivious_uniform(b, 0.0, 1.0, seed=1, param_id="param_b")

    assert (a >= 0.0).all()
    assert (a < 1.0).all()

    af = a.float()
    bf = b.float()
    mean = af.mean().item()
    var = af.var(unbiased=False).item()
    # Theoretical Uniform(0, 1): mean = 0.5, var = 1/12 = 0.08333...
    assert abs(mean - 0.5) < 3e-3, f"mean={mean}"
    assert abs(var - 1.0 / 12.0) < 3e-3, f"var={var}"

    # Cross-param Pearson correlation near zero.
    corr = ((af - af.mean()) * (bf - bf.mean())).mean().item() / (af.std().item() * bf.std().item())
    assert abs(corr) < 0.01, f"corr={corr}"


def test_compile_key_is_shape_and_value_generic(monkeypatch):
    """Rule 4: one compiled kernel per (device, dtype) serves all shapes, seeds, param_ids, and offsets."""
    _require_gpu_and_dsl()
    import cudnn
    import cudnn.oblivious_uniform.kernel as kernel_mod

    # Warm up float32 once.
    warm = torch.empty(64, dtype=torch.float32, device="cuda")
    cudnn.utils.oblivious_uniform(warm, 0.0, 1.0, seed=0, param_id=0)

    def _forbid_compile(*args, **kwargs):
        raise AssertionError("unexpected recompile on warm (device, dtype)")

    monkeypatch.setattr(kernel_mod, "compile_oblivious_uniform", _forbid_compile)

    for shape, low, high, seed, pid, off in [
        ((1,), -1.0, 1.0, 1, "a", 0),
        ((17,), -0.5, 0.5, 2, "b", 3),
        ((512, 512), 2.0, 4.0, 3, 99, 7),
        ((100003,), -10.0, 10.0, 4, "c", 100),
    ]:
        t = torch.empty(shape, dtype=torch.float32, device="cuda")
        cudnn.utils.oblivious_uniform(t, low, high, seed=seed, param_id=pid, offset=off)


def test_execute_allocates_nothing_and_never_synchronizes():
    """Rules 1, 3, 8: warm execute performs zero CUDA allocations and zero host syncs."""
    _require_gpu_and_dsl()
    import cudnn

    x = torch.empty(65536, dtype=torch.bfloat16, device="cuda")
    # Warm up specialization.
    cudnn.utils.oblivious_uniform(x, -1.0, 1.0, seed=1, param_id="warm")
    torch.cuda.synchronize()

    alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for i in range(3):
            cudnn.utils.oblivious_uniform(x, -1.0, 1.0, seed=i, param_id=f"layer.{i}")
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    alloc_after = torch.cuda.memory_stats()["allocation.all.allocated"]
    assert alloc_after == alloc_before


def test_cuda_graph_capture_and_replay():
    """Rule 8: warm oblivious_uniform captures and replays cleanly in torch.cuda.graph."""
    _require_gpu_and_dsl()
    import cudnn

    x = torch.empty(32768, dtype=torch.bfloat16, device="cuda")
    # Warm up before capture.
    cudnn.utils.oblivious_uniform(x, -0.02, 0.02, seed=77, param_id="graph.weight")
    expected = x.clone()

    x.fill_(float("nan"))
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g):
            cudnn.utils.oblivious_uniform(x, -0.02, 0.02, seed=77, param_id="graph.weight")

        x.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
    finally:
        g.reset()
    assert torch.equal(x, expected)


def test_explicit_side_stream_and_per_thread_sentinel_rejection():
    """Rule 5: explicit non-default stream works and CUstream(2) sentinel is rejected."""
    _require_gpu_and_dsl()
    import cudnn

    s = torch.cuda.Stream()
    x = torch.empty(16384, dtype=torch.float32, device="cuda")
    s.wait_stream(torch.cuda.current_stream())
    cudnn.utils.oblivious_uniform(x, -1.0, 1.0, seed=5, param_id="side", stream=s)
    s.synchronize()
    ref = oblivious_uniform_reference((16384,), -1.0, 1.0, dtype=torch.float32, seed=5, param_id="side", device="cpu")
    assert torch.equal(x.cpu(), ref)

    with pytest.raises(ValueError, match="2"):
        cudnn.utils.oblivious_uniform(x, stream=2)


def test_string_enum_uses_utf8_value():
    """A str subclass can display a name different from the parameter's bytes."""
    _require_gpu_and_dsl()
    import cudnn

    class Parameter(str, enum.Enum):
        WEIGHT = "layer.weight"

    out = torch.empty(17, device="cuda", dtype=torch.float32)
    cudnn.utils.oblivious_uniform(out, param_id=Parameter.WEIGHT)
    assert torch.equal(out.cpu(), oblivious_uniform_reference(out.shape, param_id=Parameter.WEIGHT.value))


def test_fp64_subnormal_zero_sign():
    """A negative FP64 result can round to -0.0 at the +0.0 upper clamp."""
    _require_gpu_and_dsl()
    import cudnn

    tiny = math.ulp(0.0)
    out = torch.empty(17, device="cuda", dtype=torch.float64)
    cudnn.utils.oblivious_uniform(out, -tiny, tiny)
    ref = oblivious_uniform_reference(out.shape, -tiny, tiny, dtype=torch.float64)
    scalar = torch.tensor([oblivious_uniform_element(i, -tiny, tiny, "float64") for i in range(out.numel())], dtype=torch.float64)
    assert torch.equal(out.cpu().view(torch.int64), ref.view(torch.int64))
    assert torch.equal(scalar.view(torch.int64), ref.view(torch.int64))


def test_inference_tensor_requires_inference_mode():
    _require_gpu_and_dsl()
    import cudnn

    with torch.inference_mode():
        out = torch.full((17,), 7.0, device="cuda")
    with pytest.raises(RuntimeError, match="inference"):
        cudnn.utils.oblivious_uniform(out)
    assert (out == 7.0).all()
    with torch.inference_mode():
        cudnn.utils.oblivious_uniform(out)
    assert torch.equal(out.cpu(), oblivious_uniform_reference(out.shape, dtype=out.dtype))


@pytest.mark.parametrize("numel", [0, 17])
def test_launch_validation_precedes_compilation(monkeypatch, numel):
    """Invalid stream or grid arguments never reach the compiler or mutate the output."""
    _require_gpu_and_dsl()
    import cudnn.oblivious_uniform.api as api
    from cuda.bindings import driver

    out = torch.full((numel,), 7.0, device="cuda")
    version = out._version
    monkeypatch.setattr(api, "_HOT_CACHE", {})
    monkeypatch.setattr(api, "_resolve_hot_entry", lambda *a: pytest.fail("compiled before validation"))
    for bad in (-1, 2, 2**64, driver.CUstream(2)):
        with pytest.raises(ValueError, match="stream"):
            api.oblivious_uniform(out, stream=bad)
    for bad in (0, 2**31):
        with pytest.raises(ValueError, match="_grid_size"):
            api.oblivious_uniform(out, _grid_size=bad)
    monkeypatch.setattr(api, "_get_raw_stream", lambda device: 2)
    with pytest.raises(ValueError, match="stream"):
        api.oblivious_uniform(out)
    assert out._version == version
    assert (out == 7.0).all()


def test_nn_parameter_under_no_grad_and_version_bump():
    """In-place fill on nn.Parameter inside torch.no_grad() updates values and bumps version."""
    _require_gpu_and_dsl()
    import cudnn

    p = torch.nn.Parameter(torch.empty(256, 256, dtype=torch.bfloat16, device="cuda"))
    v_before = p._version
    with torch.no_grad():
        cudnn.utils.oblivious_uniform(p, -0.02, 0.02, seed=11, param_id="linear.weight")
    assert p._version == v_before + 1
    ref = oblivious_uniform_reference((256, 256), -0.02, 0.02, dtype=torch.bfloat16, seed=11, param_id="linear.weight")
    assert torch.equal(p.detach().cpu(), ref)


def test_compiled_cache_disk_reload(tmp_path):
    """Rule 4: compiled TVM-FFI artifact reloads from disk cache without re-running cute.compile."""
    _require_gpu_and_dsl()
    import os
    import subprocess
    import sys

    env = os.environ.copy()
    env["CUDNN_FRONTEND_COMPILED_CACHE"] = str(tmp_path)
    env["CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO"] = "0"

    code_populate = (
        "import torch, cudnn\n"
        "x = torch.empty(4096, dtype=torch.bfloat16, device='cuda')\n"
        "cudnn.utils.oblivious_uniform(x, -1.0, 1.0, seed=17, param_id='reload')\n"
        "torch.cuda.synchronize()\n"
    )
    r1 = subprocess.run([sys.executable, "-c", code_populate], env=env, capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr

    code_reload = (
        "import cutlass.cute as cute, torch, cudnn\n"
        "from cudnn.frost import compiled_cache\n"
        "from cudnn.oblivious_uniform.reference import oblivious_uniform_reference\n"
        "def _forbid(*a, **kw): raise AssertionError('cute.compile called on disk cache hit')\n"
        "cute.compile = _forbid\n"
        "x = torch.empty(4096, dtype=torch.bfloat16, device='cuda')\n"
        "cudnn.utils.oblivious_uniform(x, -1.0, 1.0, seed=17, param_id='reload')\n"
        "ref = oblivious_uniform_reference((4096,), -1.0, 1.0, dtype=torch.bfloat16, seed=17, param_id='reload')\n"
        "assert torch.equal(x.cpu(), ref)\n"
        "assert compiled_cache.stats()['hits'] >= 1, compiled_cache.stats()\n"
    )
    r2 = subprocess.run([sys.executable, "-c", code_reload], env=env, capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr


def test_multi_gpu_device_preservation():
    """Rule 5: launching on a non-current GPU writes to that GPU and restores the caller's device."""
    _require_gpu_and_dsl()
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA GPUs")
    import cudnn

    with torch.cuda.device(0):
        t1 = torch.full((8192,), float("nan"), dtype=torch.float32, device="cuda:1")
        with pytest.raises(ValueError, match="stream must be on cuda:1"):
            cudnn.utils.oblivious_uniform(t1, stream=torch.cuda.default_stream(0))
        assert t1.isnan().all()
        cudnn.utils.oblivious_uniform(t1, -1.0, 1.0, seed=31, param_id="gpu1")
        assert torch.cuda.current_device() == 0
    ref = oblivious_uniform_reference((8192,), -1.0, 1.0, dtype=torch.float32, seed=31, param_id="gpu1")
    assert torch.equal(t1.cpu(), ref)


@pytest.mark.parametrize(
    "dtype,int_dtype",
    [
        (torch.float32, torch.int32),
        (torch.bfloat16, torch.int16),
        (torch.float16, torch.int16),
        (torch.float64, torch.int64),
    ],
)
def test_signed_zero_bounds_independent_of_cache_order(dtype, int_dtype):
    """Signed-zero bounds (-0.0 vs +0.0) produce identical output bytes regardless of cache history."""
    _require_gpu_and_dsl()
    import cudnn
    import cudnn.oblivious_uniform.api as api_mod

    for neg_pair, pos_pair in (
        ((-0.0, -0.0), (0.0, 0.0)),
        ((-0.0, 0.0), (0.0, 0.0)),
        ((-0.0, 1.0), (0.0, 1.0)),
        ((-1.0, -0.0), (-1.0, 0.0)),
    ):
        # Cold negative-zero first.
        api_mod._BOUNDS_CACHE.clear()
        resolve_bounds.cache_clear()
        cold_neg = torch.empty(64, dtype=dtype, device="cuda")
        cudnn.utils.oblivious_uniform(cold_neg, *neg_pair, seed=19, param_id="zero_order")

        # Warm positive-zero first, then call negative-zero.
        api_mod._BOUNDS_CACHE.clear()
        resolve_bounds.cache_clear()
        warm_pos = torch.empty(64, dtype=dtype, device="cuda")
        cudnn.utils.oblivious_uniform(warm_pos, *pos_pair, seed=19, param_id="zero_order")
        after_pos = torch.empty(64, dtype=dtype, device="cuda")
        cudnn.utils.oblivious_uniform(after_pos, *neg_pair, seed=19, param_id="zero_order")

        ref = oblivious_uniform_reference((64,), *neg_pair, dtype=dtype, seed=19, param_id="zero_order")
        # Compare integer bit views because torch.equal treats +0.0 == -0.0.
        assert torch.equal(cold_neg.view(int_dtype), after_pos.view(int_dtype))
        assert torch.equal(cold_neg.view(int_dtype), warm_pos.view(int_dtype))
        assert torch.equal(cold_neg.cpu().view(int_dtype), ref.view(int_dtype))
