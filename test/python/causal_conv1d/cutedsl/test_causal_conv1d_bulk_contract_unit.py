# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-visible contract checks that do not compile a CuTe kernel."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _load_private_backend():
    try:
        import cudnn.causal_conv1d_bulk_sm100 as bulk
    except (ImportError, OSError) as error:
        pytest.skip(f"CuTe DSL dependencies unavailable: {error}")
    return bulk, bulk.CausalConv1dBulkFwdSm100, bulk.causal_conv1d_bulk_fwd_wrapper_sm100


def _load_benchmark_module():
    path = Path(__file__).with_name("benchmark_causal_conv1d_bulk_sm100.py")
    spec = importlib.util.spec_from_file_location("_causal_conv1d_bulk_benchmark_contract", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_operation_package_does_not_publish_backend_lifecycle():
    bulk, api_class, wrapper = _load_private_backend()
    assert bulk.__all__ == []
    # Backend contract tests can reach private implementation seams by an
    # explicit module path; wildcard users and generated API docs cannot.
    assert bulk.CausalConv1dBulkFwdSm100 is api_class
    assert bulk.causal_conv1d_bulk_fwd_wrapper_sm100 is wrapper


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "capability",
    [
        (8, 0),
        (8, 6),
        (8, 7),
        (8, 9),
        (9, 0),
        (10, 0),
        (10, 3),
        (10, 7),
        (11, 0),
        (12, 0),
        (12, 1),
    ],
)
def test_benchmark_accepts_functional_gpu_without_slurm(monkeypatch, capability):
    benchmark = _load_benchmark_module()
    properties = SimpleNamespace(
        major=capability[0],
        minor=capability[1],
        name="Customer GPU",
    )
    requested_devices = []

    def get_device_properties(device):
        requested_devices.append(device)
        return properties

    monkeypatch.setattr(benchmark.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(benchmark.torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(benchmark.torch.cuda, "get_device_properties", get_device_properties)

    assert benchmark._validate_environment() == (properties, capability)
    assert requested_devices == [3]
    assert benchmark._slurm_metadata({}) == {}


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_benchmark_rejects_unsupported_gpu(monkeypatch):
    benchmark = _load_benchmark_module()
    properties = SimpleNamespace(major=10, minor=1, name="Unsupported GPU")
    monkeypatch.setattr(benchmark.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(benchmark.torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(benchmark.torch.cuda, "get_device_properties", lambda device=None: properties)

    with pytest.raises(RuntimeError, match=r"does not support compute capability 10\.1"):
        benchmark._validate_environment()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_benchmark_requires_cuda(monkeypatch):
    benchmark = _load_benchmark_module()
    monkeypatch.setattr(benchmark.torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        benchmark._validate_environment()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_benchmark_slurm_metadata_is_optional():
    benchmark = _load_benchmark_module()

    assert benchmark._slurm_metadata({}) == {}
    assert benchmark._slurm_metadata({"SLURM_JOB_ID": "123", "SLURMD_NODENAME": "gpu-node"}) == {
        "job_id": "123",
        "node_name": "gpu-node",
    }


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_support_rejects_the_package_wide_4_5_dsl_floor(monkeypatch):
    _, api_class, _ = _load_private_backend()
    import cudnn.causal_conv1d_bulk_sm100.api as api_module

    x = torch.zeros(1, 2, 8, dtype=torch.bfloat16)
    weight = torch.zeros(8, 4, dtype=torch.bfloat16)
    output = torch.empty_like(x)
    api = api_class(x, weight, output)
    monkeypatch.setattr(api_module, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.5.0")))

    with pytest.raises(RuntimeError, match=r"nvidia-cutlass-dsl>=4\.8\.0; found 4\.5\.0"):
        api.check_support()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_support_accepts_a_source_dsl_without_distribution_metadata(monkeypatch):
    _, api_class, _ = _load_private_backend()
    import cudnn.causal_conv1d_bulk_sm100.api as api_module

    x = torch.zeros(1, 2, 8, dtype=torch.bfloat16)
    weight = torch.zeros(8, 4, dtype=torch.bfloat16)
    bias = torch.zeros(8, dtype=torch.bfloat16)
    output = torch.empty_like(x)
    api = api_class(x, weight, output, sample_bias=bias)
    monkeypatch.setattr(api_module, "cutedsl_state", lambda: (True, None))
    monkeypatch.setattr(api, "_require_cuda", lambda desc, name: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))

    assert api.check_support()
    assert api.bias_desc.shape == (8,)


@pytest.mark.L0
def test_support_accepts_fp32_weight_only_without_bias(monkeypatch):
    _, api_class, _ = _load_private_backend()
    import cudnn.causal_conv1d_bulk_sm100.api as api_module

    x = torch.zeros(1, 2, 8, dtype=torch.bfloat16)
    weight = torch.zeros(8, 4, dtype=torch.float32)
    output = torch.empty_like(x)
    api = api_class(x, weight, output)
    monkeypatch.setattr(api_module, "cutedsl_state", lambda: (True, None))
    monkeypatch.setattr(api, "_require_cuda", lambda desc, name: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))

    assert api.check_support()
    assert api.weight_desc.dtype == torch.float32

    with_bias = api_class(
        x,
        weight,
        output,
        sample_bias=torch.zeros(8, dtype=torch.float32),
    )
    monkeypatch.setattr(api_module, "cutedsl_state", lambda: (True, None))
    with pytest.raises(ValueError, match="only when Bias is omitted"):
        with_bias.check_support()


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("case", ["rank", "shape", "dtype", "stride", "alignment"])
def test_support_rejects_invalid_bias_contract(monkeypatch, case):
    _, api_class, _ = _load_private_backend()
    import cudnn.causal_conv1d_bulk_sm100.api as api_module

    x = torch.zeros(1, 2, 8, dtype=torch.bfloat16)
    weight = torch.zeros(8, 4, dtype=torch.bfloat16)
    output = torch.empty_like(x)
    if case == "rank":
        bias = torch.zeros(1, 8, dtype=torch.bfloat16)
    elif case == "shape":
        bias = torch.zeros(7, dtype=torch.bfloat16)
    elif case == "dtype":
        bias = torch.zeros(8, dtype=torch.float32)
    elif case == "stride":
        bias = torch.zeros(8, 2, dtype=torch.bfloat16)[:, 0]
    elif case == "alignment":
        bias = torch.zeros(9, dtype=torch.bfloat16)[1:]
    else:
        raise AssertionError(f"unhandled case {case}")

    api = api_class(x, weight, output, sample_bias=bias)
    monkeypatch.setattr(api_module, "cutedsl_state", lambda: (True, None))

    with pytest.raises(ValueError, match="Bias"):
        api.check_support()


@pytest.mark.L0
def test_bias_presence_must_match_the_compiled_signature(monkeypatch):
    _, api_class, _ = _load_private_backend()
    import cudnn.causal_conv1d_bulk_sm100.api as api_module

    x = torch.zeros(1, 2, 8, dtype=torch.bfloat16)
    weight = torch.zeros(8, 4, dtype=torch.bfloat16)
    bias = torch.zeros(8, dtype=torch.bfloat16)
    output = torch.empty_like(x)
    monkeypatch.setattr(api_module, "cutedsl_state", lambda: (True, None))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))

    with_bias = api_class(x, weight, output, sample_bias=bias)
    monkeypatch.setattr(with_bias, "_require_cuda", lambda desc, name: None)
    assert with_bias.check_support()
    with_bias._compiled_kernel = object()
    with pytest.raises(ValueError, match="Bias presence must match"):
        with_bias.execute(x, weight, output)

    without_bias = api_class(x, weight, output)
    monkeypatch.setattr(without_bias, "_require_cuda", lambda desc, name: None)
    assert without_bias.check_support()
    without_bias._compiled_kernel = object()
    with pytest.raises(ValueError, match="Bias presence must match"):
        without_bias.execute(x, weight, output, bias_tensor=bias)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_constructor_and_wrapper_reject_non_tensor_bias():
    _, api_class, wrapper = _load_private_backend()
    x = torch.zeros(1, 2, 8, dtype=torch.bfloat16)
    weight = torch.zeros(8, 4, dtype=torch.bfloat16)
    output = torch.empty_like(x)

    with pytest.raises(TypeError, match=r"sample_bias must be a torch\.Tensor"):
        api_class(x, weight, output, sample_bias=object())
    with pytest.raises(TypeError, match=r"Bias must be a torch\.Tensor or None"):
        wrapper(x, weight, bias_tensor=object())


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "capability,n_channels,expected_vec8",
    [
        ((8, 0), 8, False),
        ((8, 6), 8, False),
        ((8, 7), 8, False),
        ((8, 9), 8, False),
        ((9, 0), 8, False),
        ((10, 0), 8, True),
        ((10, 0), 7, False),
        ((10, 3), 8, True),
        ((10, 7), 8, True),
        ((10, 7), 7, False),
        ((11, 0), 8, True),
        ((12, 0), 8, True),
        ((12, 1), 8, True),
    ],
)
def test_support_selects_schedule_from_exact_arch(monkeypatch, capability, n_channels, expected_vec8):
    _, api_class, _ = _load_private_backend()
    import cudnn.causal_conv1d_bulk_sm100.api as api_module

    x = torch.zeros(1, 2, n_channels, dtype=torch.bfloat16)
    weight = torch.zeros(n_channels, 4, dtype=torch.bfloat16)
    output = torch.empty_like(x)
    api = api_class(x, weight, output)
    monkeypatch.setattr(api_module, "cutedsl_state", lambda: (True, None))
    monkeypatch.setattr(api, "_require_cuda", lambda desc, name: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    # The schedule choice is read here; what the installed DSL compiles for is the next test's subject.
    monkeypatch.setattr(api_module, "cutedsl_target_requirement_error", lambda compute_capability: None)

    assert api.check_support()
    assert api.compute_capability == capability
    assert api.use_vec8_schedule is expected_vec8


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "missing",
    [
        "SM107 requires a CuTe DSL build supporting sm_107a; found nvidia-cutlass-dsl 4.8.0 without that target",
        "SM107 requires a CuTe DSL compiler with CUDA 13.4 or newer; found CUDA 12.9.",
    ],
)
def test_support_declines_sm107_when_the_dsl_cannot_compile_its_target(monkeypatch, missing):
    _, api_class, _ = _load_private_backend()
    import cudnn.causal_conv1d_bulk_sm100.api as api_module

    x = torch.zeros(1, 2, 8, dtype=torch.bfloat16)
    weight = torch.zeros(8, 4, dtype=torch.bfloat16)
    output = torch.empty_like(x)
    api = api_class(x, weight, output)
    asked = []

    def target_error(compute_capability):
        asked.append(compute_capability)
        return missing

    monkeypatch.setattr(api_module, "cutedsl_state", lambda: (True, None))
    monkeypatch.setattr(api, "_require_cuda", lambda desc, name: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 7))
    monkeypatch.setattr(api_module, "cutedsl_target_requirement_error", target_error)

    with pytest.raises(RuntimeError) as error:
        api.check_support()
    assert missing in str(error.value)
    assert asked == [(10, 7)]


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_target_requirement_reads_the_dsl_only_for_sm107(monkeypatch):
    import cudnn._causal_conv1d_arch as arch
    import cudnn.frost.buffers as buffers

    asked = []

    def gate(name, answer):
        def check(compute_capability):
            asked.append((name, compute_capability))
            return answer

        return check

    monkeypatch.setattr(buffers, "cutedsl_arch_requirement_error", gate("target", None))
    monkeypatch.setattr(buffers, "cutedsl_compiler_requirement_error", gate("compiler", None))
    for capability in sorted(arch.FUNCTIONAL_COMPUTE_CAPABILITIES - {(10, 7)}):
        assert arch.cutedsl_target_requirement_error(capability) is None
    assert asked == []

    assert arch.is_functional_arch((10, 7))
    assert arch.uses_vec8_schedule((10, 7), 8)
    assert arch.cutedsl_target_requirement_error((10, 7)) is None
    assert asked == [("target", (10, 7)), ("compiler", (10, 7))]

    monkeypatch.setattr(buffers, "cutedsl_compiler_requirement_error", gate("compiler", "an older compiler"))
    assert arch.cutedsl_target_requirement_error((10, 7)) == "an older compiler"
    monkeypatch.setattr(buffers, "cutedsl_arch_requirement_error", gate("target", "no such target"))
    assert arch.cutedsl_target_requirement_error((10, 7)) == "no such target"


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("failing", ["cutedsl_arch_requirement_error", "cutedsl_compiler_requirement_error"])
def test_target_requirement_answers_when_the_dsl_cannot_be_imported(monkeypatch, failing):
    import cudnn._causal_conv1d_arch as arch
    import cudnn.frost.buffers as buffers

    def dsl_import(compute_capability):
        raise ModuleNotFoundError("No module named 'cutlass'")

    monkeypatch.setattr(buffers, "cutedsl_arch_requirement_error", lambda compute_capability: None)
    monkeypatch.setattr(buffers, "cutedsl_compiler_requirement_error", lambda compute_capability: None)
    monkeypatch.setattr(buffers, failing, dsl_import)

    reason = arch.cutedsl_target_requirement_error((10, 7))
    assert reason is not None
    assert "SM107 requires an importable CuTe DSL" in reason
    assert "No module named 'cutlass'" in reason
    # Every other target still asks nothing of the DSL.
    assert arch.cutedsl_target_requirement_error((10, 3)) is None


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("capability", [(7, 5), (10, 1), (11, 1)])
def test_support_rejects_unlisted_arch(monkeypatch, capability):
    _, api_class, _ = _load_private_backend()
    import cudnn.causal_conv1d_bulk_sm100.api as api_module

    x = torch.zeros(1, 2, 8, dtype=torch.bfloat16)
    weight = torch.zeros(8, 4, dtype=torch.bfloat16)
    output = torch.empty_like(x)
    api = api_class(x, weight, output)
    monkeypatch.setattr(api_module, "cutedsl_state", lambda: (True, None))
    monkeypatch.setattr(api, "_require_cuda", lambda desc, name: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)

    with pytest.raises(RuntimeError, match="does not support compute capability"):
        api.check_support()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_support_accepts_metadata_only_tensor_descriptors(monkeypatch):
    _, api_class, _ = _load_private_backend()
    import cudnn.causal_conv1d_bulk_sm100.api as api_module
    from cudnn.api_base import TensorDesc

    sample_x = TensorDesc(
        dtype=torch.bfloat16,
        shape=(1, 2, 8),
        stride=(16, 8, 1),
        stride_order=(2, 1, 0),
        device=torch.device("cuda"),
    )
    sample_weight = TensorDesc(
        dtype=torch.bfloat16,
        shape=(8, 4),
        stride=(4, 1),
        stride_order=(1, 0),
        device=torch.device("cuda"),
    )
    sample_output = TensorDesc(
        dtype=torch.bfloat16,
        shape=(1, 2, 8),
        stride=(16, 8, 1),
        stride_order=(2, 1, 0),
        device=torch.device("cuda"),
    )
    api = api_class(sample_x, sample_weight, sample_output)
    monkeypatch.setattr(api_module, "cutedsl_state", lambda: (True, None))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))

    assert api.check_support()
    assert api._sample_alignment_remainders == {}


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("missing_name", ["sample_x", "sample_weight", "sample_output"])
def test_constructor_rejects_none_for_required_samples(missing_name):
    _, api_class, _ = _load_private_backend()
    samples = {
        "sample_x": torch.zeros(1, 2, 8, dtype=torch.bfloat16),
        "sample_weight": torch.zeros(8, 4, dtype=torch.bfloat16),
        "sample_output": torch.zeros(1, 2, 8, dtype=torch.bfloat16),
    }
    samples[missing_name] = None

    with pytest.raises(TypeError, match=rf"{missing_name} must be a torch.Tensor or TensorDesc, got NoneType"):
        api_class(**samples)


@pytest.mark.cpu_only_test
@pytest.mark.L1
def test_top_level_exports_only_the_semantic_api_from_a_clean_source_package(tmp_path):
    # The suite normally overlays this operation onto a prebuilt frontend. Use
    # a fresh interpreter and this checkout's __init__.py to exercise the
    # top-level lazy-export route that a built wheel installs.
    _load_private_backend()
    import cudnn

    source = Path(__file__).resolve().parents[4] / "python" / "cudnn"
    probe = tmp_path / "cudnn"
    shutil.copytree(source, probe)
    compiled_modules = list(Path(cudnn.__file__).resolve().parent.glob("_compiled_module*.so"))
    if len(compiled_modules) != 1:
        pytest.skip(f"expected one compiled module next to {cudnn.__file__}, found {len(compiled_modules)}")
    try:
        (probe / compiled_modules[0].name).symlink_to(compiled_modules[0])
    except OSError as error:
        pytest.skip(f"cannot link the compiled module into the probe package: {error}")

    script = """
import cudnn
from cudnn.ops import causal_conv1d

assert callable(causal_conv1d)
for name in (
    "CausalConv1dBulkAutogradPrototype",
    "CausalConv1dBulkBwdPrototype",
    "CausalConv1dBulkFwdSm100",
    "causal_conv1d_bulk_fwd_wrapper_sm100",
    "compile_causal_conv1d_bulk_bwd_prototype",
):
    assert name not in dir(cudnn)
    try:
        getattr(cudnn, name)
    except AttributeError:
        pass
    else:
        raise AssertionError(f"{name} leaked through the public cudnn namespace")
"""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join((str(tmp_path), environment.get("PYTHONPATH", ""))).rstrip(os.pathsep)
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_support_accepts_padded_channel_last_row_strides(monkeypatch):
    api_class = _load_private_backend()[1]
    import cudnn.causal_conv1d_bulk_sm100.api as api_module

    monkeypatch.setattr(api_module, "cutedsl_state", lambda: (True, None))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 3))

    parent = torch.zeros(2, 16, 64, dtype=torch.bfloat16)
    x_padded = parent[:, :, 16:48]
    weight = torch.zeros(32, 4, dtype=torch.bfloat16)
    output = torch.empty(2, 16, 32, dtype=torch.bfloat16)
    api = api_class(x_padded, weight, output)
    monkeypatch.setattr(api, "_require_cuda", lambda desc, name: None)
    assert api.check_support()
    assert api.x_row_stride == 64
    assert api.output_row_stride == 32

    bad_stride_parent = torch.zeros(1, 16, 34, dtype=torch.bfloat16)
    x_unaligned_stride = bad_stride_parent[:, :, :32]
    api_bad = api_class(x_unaligned_stride, weight, torch.empty(1, 16, 32, dtype=torch.bfloat16))
    monkeypatch.setattr(api_bad, "_require_cuda", lambda desc, name: None)
    with pytest.raises(ValueError, match="16-byte-aligned"):
        api_bad.check_support()

    bad_batch = torch.zeros(2, 17, 64, dtype=torch.bfloat16)[:, :16, 16:48]
    api_bad_batch = api_class(bad_batch, weight, output)
    monkeypatch.setattr(api_bad_batch, "_require_cuda", lambda desc, name: None)
    with pytest.raises(ValueError, match="channel-last"):
        api_bad_batch.check_support()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_compile_cached_key_distinguishes_padded_row_strides(monkeypatch):
    api_class = _load_private_backend()[1]
    import contextlib
    import cudnn.causal_conv1d_bulk_sm100.api as api_module

    captured_keys = []

    def fake_compile_cached(*args, **kwargs):
        captured_keys.append(kwargs["cache_key"])
        return object()

    monkeypatch.setattr(api_module, "cutedsl_state", lambda: (True, None))
    monkeypatch.setattr(api_module, "compile_cached", fake_compile_cached)
    monkeypatch.setattr(api_module, "make_fake_stream", lambda **kwargs: object())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 3))
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())

    weight = torch.zeros(32, 4, dtype=torch.bfloat16)
    x_contig = torch.zeros(1, 16, 32, dtype=torch.bfloat16)
    y_contig = torch.empty(1, 16, 32, dtype=torch.bfloat16)
    x_padded = torch.zeros(1, 16, 64, dtype=torch.bfloat16)[:, :, :32]
    y_padded = torch.empty(1, 16, 64, dtype=torch.bfloat16)[:, :, :32]

    for sample_x, sample_y in ((x_contig, y_contig), (x_padded, y_contig), (x_contig, y_padded)):
        api = api_class(sample_x, weight, sample_y)
        monkeypatch.setattr(api, "_require_cuda", lambda desc, name: None)
        monkeypatch.setattr(api, "_make_fake_cute_tensor", lambda **kwargs: kwargs)
        monkeypatch.setattr(api, "_make_fake_cute_tensor_from_desc", lambda desc, **kwargs: desc)
        assert api.check_support()
        api.compile()

    assert len(set(captured_keys)) == 3


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_pipelined_final_tile_int32_bounds_do_not_overflow():
    import numpy as np

    tile = np.int32(64)
    for tokens in (64, 65, 2**31 - 64, 2**31 - 63, 2**31 - 16, 2**31 - 1):
        t = np.int32(tokens)
        tiles_per_seq = np.int32((t - np.int32(1)) // tile + np.int32(1))
        last_tile = np.int32(tiles_per_seq - np.int32(1))
        local_first = np.int32(last_tile * tile)
        remaining = np.int32(t - local_first)
        tile_len = tile if remaining >= tile else remaining
        expected_len = tokens - ((tokens - 1) // 64) * 64
        assert int(tiles_per_seq) == (tokens + 63) // 64
        assert int(local_first) == ((tokens - 1) // 64) * 64
        assert int(tile_len) == expected_len
        assert 1 <= int(tile_len) <= 64
