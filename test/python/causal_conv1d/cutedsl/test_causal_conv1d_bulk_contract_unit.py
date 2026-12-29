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


def _device_desc(shape, stride):
    """Metadata of a BF16 device tensor: enough for the entry's support check and compilation, no storage."""

    from cudnn.api_base import TensorDesc

    order = tuple(sorted(range(len(stride)), key=lambda axis: stride[axis]))
    return TensorDesc(dtype=torch.bfloat16, shape=tuple(shape), stride=tuple(stride), stride_order=order, device=torch.device("cuda"))


def _pitched_rows(batch, tokens, channels, pitch, column=0):
    """``[batch, tokens, channels]`` rows that stand at ``pitch`` elements inside a wider buffer, from ``column`` on."""

    slab = torch.arange(batch * tokens * pitch, dtype=torch.float32).reshape(batch, tokens, pitch).to(torch.bfloat16)
    return slab[:, :, column : column + channels]


def _supported_entry(monkeypatch, x, capability=(10, 0), **samples):
    """The entry for ``x`` and matching operands on a device of ``capability``, with only the device queries scripted."""

    # One assignment a name: the helper returns (package, entry class, wrapper) or raises.
    backend = _load_private_backend()
    api_class = backend[1]
    import cudnn.causal_conv1d_bulk_sm100.api as api_module

    batch, tokens, channels = x.shape
    if isinstance(x, torch.Tensor):
        weight = torch.zeros(channels, 4, dtype=torch.bfloat16)
        output = torch.empty(batch, tokens, channels, dtype=torch.bfloat16)
    else:
        weight = _device_desc((channels, 4), (4, 1))
        output = _device_desc((batch, tokens, channels), (tokens * channels, channels, 1))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    api = api_class(x, weight, output, **samples)
    monkeypatch.setattr(api_module, "cutedsl_state", lambda: (True, None))
    monkeypatch.setattr(api_module, "cutedsl_target_requirement_error", lambda compute_capability: None)
    monkeypatch.setattr(api, "_require_cuda", lambda desc, name: None)
    return api, weight, output


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (10, 7), (11, 0), (12, 0), (12, 1)])
@pytest.mark.parametrize(
    "shape,pitch",
    [
        ((1, 8192, 10240), 16384),  # the leading columns of a 16,384-wide buffer; the batch stride is 2**27 elements
        ((2, 24, 64), 72),
    ],
)
def test_support_accepts_x_rows_at_a_pitch(monkeypatch, capability, shape, pitch):
    batch, tokens, channels = shape
    x = _device_desc(shape, (tokens * pitch, pitch, 1))
    api, _, _ = _supported_entry(monkeypatch, x, capability)

    assert api.check_support()
    assert api.use_vec8_schedule is True
    assert api.x_row_pitch == pitch
    assert api.output_desc.stride == (tokens * channels, channels, 1)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "case,match",
    [
        ("pitch-not-a-multiple-of-eight", r"P % 8 == 0"),
        ("pitch-under-the-channel-count", r"X row pitch P must be at least D=64"),
        ("batch-axis-off-the-pitch", r"strides \(T \* P, P, 1\)"),
        ("channel-stride", r"strides \(T \* P, P, 1\)"),
        ("unaligned-base", r"X data pointer must be 16-byte aligned"),
    ],
)
def test_support_rejects_every_other_x_layout(monkeypatch, case, match):
    batch, tokens, channels, pitch = 2, 24, 64, 72
    capability = (10, 0)
    if case == "pitch-not-a-multiple-of-eight":
        x = _device_desc((batch, tokens, channels), (tokens * 68, 68, 1))
    elif case == "pitch-under-the-channel-count":
        x = _device_desc((batch, tokens, channels), (tokens * 56, 56, 1))
    elif case == "batch-axis-off-the-pitch":
        x = _device_desc((batch, tokens, channels), ((tokens + 1) * pitch, pitch, 1))
    elif case == "channel-stride":
        x = _device_desc((batch, tokens, channels), (tokens * 2 * pitch, 2 * pitch, 2))
    elif case == "unaligned-base":
        x = _pitched_rows(batch, tokens, channels, pitch, column=1)
        assert x.data_ptr() % 16 == 2 and tuple(x.stride()) == (tokens * pitch, pitch, 1)
    else:
        raise AssertionError(f"unhandled case {case}")
    api, _, _ = _supported_entry(monkeypatch, x, capability)

    with pytest.raises(ValueError, match=match):
        api.check_support()


class _NoDeviceScope:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_row_pitch_is_a_compile_fact_of_the_entry(monkeypatch):
    """The kernel steps the compiled row stride, so each pitch is its own compilation and contiguous rows keep theirs."""

    _, _, _ = _load_private_backend()
    import cudnn.causal_conv1d_bulk_sm100.api as api_module

    batch, tokens, channels = 2, 24, 64
    requests = []

    def record(kernel, fake_x, *operands, cache_key, **kwargs):
        fake_output = operands[4]
        requests.append((cache_key, tuple(fake_x.stride), tuple(fake_output.stride)))
        return object()

    monkeypatch.setattr(api_module, "compile_cached", record)
    monkeypatch.setattr(torch.cuda, "device", _NoDeviceScope)

    def compile_key(batch, tokens, pitch):
        x = _device_desc((batch, tokens, channels), (tokens * pitch, pitch, 1))
        api, _, _ = _supported_entry(monkeypatch, x)
        assert api.check_support()
        api.compile()
        key, x_stride, output_stride = requests[-1]
        assert (x_stride, output_stride) == ((pitch, 1), (channels, 1))
        return key

    keys = {pitch: compile_key(batch, tokens, pitch) for pitch in (channels, 72, 16384)}
    assert len(requests) == 3 and len(set(keys.values())) == 3
    # The token count and the batch are extents of a call, not of the compilation: one pitch asks for one key, whatever they are.
    assert compile_key(batch, tokens - 15, 72) == keys[72]
    assert compile_key(batch + 1, tokens, 72) == keys[72]
    assert len(requests) == 5

    # The object cache of the entry separates the same pitches, and one pitch is one object at every token count.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    weight = torch.zeros(channels, 4, dtype=torch.bfloat16)

    def object_key(tokens, pitch):
        return api_module._cache_key(_pitched_rows(batch, tokens, channels, pitch), weight, None, None, None, False)

    object_keys = {pitch: object_key(tokens, pitch) for pitch in (channels, 72, 80)}
    assert len(set(object_keys.values())) == 3
    assert object_key(tokens - 15, 72) == object_keys[72]


def _launch_recorder(monkeypatch, api):
    import cudnn.causal_conv1d_bulk_sm100.api as api_module

    launches = []
    api._compiled_kernel = lambda *operands: launches.append(operands)
    monkeypatch.setattr(api_module, "_as_torch_stream", lambda stream, device: None)
    return launches


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_execute_hands_the_kernel_the_rows_where_they_stand(monkeypatch):
    batch, tokens, channels, pitch = 2, 24, 64, 72
    x = _pitched_rows(batch, tokens, channels, pitch)
    api, weight, output = _supported_entry(monkeypatch, x)
    assert api.check_support()
    launches = _launch_recorder(monkeypatch, api)

    result = api.execute(x, weight, output, current_stream=object())

    ((flat_x, launched_weight, _, _, _, flat_output, *_),) = launches
    assert flat_x.data_ptr() == x.data_ptr()
    assert tuple(flat_x.shape) == (batch * tokens, channels) and tuple(flat_x.stride()) == (pitch, 1)
    assert flat_output.data_ptr() == output.data_ptr()
    assert tuple(flat_output.stride()) == (channels, 1)
    assert launched_weight is weight
    assert result["output_tensor"] is output

    # The compiled pitch is the only pitch the object serves.
    with pytest.raises(ValueError, match=r"compiled row pitch P=72"):
        api.execute(_pitched_rows(batch, tokens, channels, 80), weight, output, current_stream=object())
    with pytest.raises(ValueError, match=r"compiled row pitch P=72"):
        api.execute(x.contiguous(), weight, output, current_stream=object())
    with pytest.raises(ValueError, match=r"Output must be \[B, T, D\] contiguous"):
        api.execute(x, weight, _pitched_rows(batch, tokens, channels, pitch), current_stream=object())
    assert len(launches) == 1

    contiguous = x.contiguous()
    contiguous_api, _, _ = _supported_entry(monkeypatch, contiguous)
    assert contiguous_api.check_support()
    contiguous_launches = _launch_recorder(monkeypatch, contiguous_api)
    with pytest.raises(ValueError, match=r"X must be \[B, T, D\] contiguous"):
        contiguous_api.execute(x, weight, output, current_stream=object())
    assert contiguous_launches == []


class _OnDevice(torch.Tensor):
    """A host tensor that reports a device placement, so the wrapper reaches its launch without a GPU."""

    is_cuda = True


def _scripted_wrapper(monkeypatch):
    """The wrapper on a host with an empty object cache: the compilations it asks for and the launches it makes are recorded."""

    # One assignment a name: the helper returns (package, entry class, wrapper) or raises.
    backend = _load_private_backend()
    api_class = backend[1]
    wrapper = backend[2]
    import cudnn.causal_conv1d_bulk_sm100.api as api_module

    compiled, launches = [], []

    def compile_recorder(kernel, fake_x, *operands, **kwargs):
        compiled.append(tuple(fake_x.stride))
        return lambda *launched: launches.append(launched)

    monkeypatch.setattr(api_module, "compile_cached", compile_recorder)
    monkeypatch.setattr(api_module, "_API_CACHE", type(api_module._API_CACHE)())
    monkeypatch.setattr(api_module, "cutedsl_state", lambda: (True, None))
    monkeypatch.setattr(api_module, "cutedsl_target_requirement_error", lambda compute_capability: None)
    monkeypatch.setattr(api_module, "_torch_stream_context", _NoDeviceScope)
    monkeypatch.setattr(api_module, "_as_torch_stream", lambda stream, device: None)
    monkeypatch.setattr(api_class, "_require_cuda", lambda self, desc, name: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    monkeypatch.setattr(torch.cuda, "device", _NoDeviceScope)
    return wrapper, api_module, compiled, launches


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_wrapper_launches_on_pitched_rows_where_they_stand(monkeypatch):
    """The wrapper hands pitched rows on as they are: their object carries the pitch and the kernel is given their storage."""

    wrapper, api_module, compiled, launches = _scripted_wrapper(monkeypatch)
    batch, tokens, channels, pitch = 2, 24, 64, 72
    x = _pitched_rows(batch, tokens, channels, pitch).as_subclass(_OnDevice)
    weight = torch.zeros(channels, 4, dtype=torch.bfloat16)

    result = wrapper(x, weight, current_stream=object())

    assert compiled == [(pitch, 1)]
    ((flat_x, _, _, _, _, flat_output, *_),) = launches
    assert flat_x.data_ptr() == x.data_ptr()
    assert tuple(flat_x.shape) == (batch * tokens, channels) and tuple(flat_x.stride()) == (pitch, 1)
    assert flat_output.data_ptr() == result["output_tensor"].data_ptr()
    assert tuple(result["output_tensor"].stride()) == (tokens * channels, channels, 1)
    (pitched_api,) = api_module._API_CACHE.values()
    assert pitched_api.x_row_pitch == pitch

    # A contiguous copy of the rows is another object; the pitched rows come back to theirs with no further compilation.
    contiguous = x.contiguous()
    wrapper(contiguous, weight, current_stream=object())
    wrapper(x, weight, current_stream=object())
    assert compiled == [(pitch, 1), (channels, 1)]
    assert [launched[0].data_ptr() for launched in launches] == [x.data_ptr(), contiguous.data_ptr(), x.data_ptr()]
    assert [api.x_row_pitch for api in api_module._API_CACHE.values()] == [channels, pitch]


def _negative_view(tensor):
    """The lazy negative view of ``tensor`` (``Tensor.is_neg()``): its storage, layout and address; its values are their negation."""

    view = torch._neg_view(tensor)
    assert view.is_neg() and view.data_ptr() == tensor.data_ptr() and view.stride() == tensor.stride()
    return view


def _zero_tensors_like(tensor):
    """Zero tensors (``Tensor._is_zerotensor()``) with the shape, the strides and the dtype of ``tensor``. Neither has storage:
    the data pointer of the first is null, that of the second 16 bytes from null, an address every alignment check passes."""

    span = 1 + sum((extent - 1) * stride for extent, stride in zip(tensor.shape, tensor.stride()))
    zeros = []
    for elements_in in (0, 16 // tensor.element_size()):
        zero = torch._efficientzerotensor((elements_in + span,), dtype=tensor.dtype).as_strided(tuple(tensor.shape), tensor.stride(), elements_in)
        assert zero._is_zerotensor() and zero.stride() == tensor.stride() and zero.data_ptr() == elements_in * tensor.element_size()
        zeros.append(zero)
    return zeros


def _lazy_forms(cell, tensor):
    """The lazily flagged forms of ``tensor`` that ``cell`` names, and the words the entry turns them away with."""

    if cell.endswith("-zero-tensor"):
        return _zero_tensors_like(tensor), "is a zero tensor"
    return [_negative_view(tensor)], "is a lazy negative view"


_EXECUTE_KEYWORD = {
    "x-pitched": "x_tensor",
    "x-contiguous": "x_tensor",
    "weight": "weight_tensor",
    "bias": "bias_tensor",
    "cu_seqlens": "cu_seqlens_tensor",
    "initial-state": "initial_state_tensor",
    "output": "output_tensor",
    "final-state": "final_state_tensor",
}


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("operand", [*sorted(_EXECUTE_KEYWORD), "x-pitched-zero-tensor"])
def test_one_plan_serves_stored_operands_and_turns_their_lazy_negative_views_away(monkeypatch, operand):
    """The kernel reads and writes storage, and a lazy negative view stores the negation of its values. Such a view has the
    layout, the pitch and the alignment of the tensor it views, so the plan's layout checks pass it: ``execute`` asks each call.
    A zero tensor has such a layout and no storage at all: the same question turns it away."""

    cell, operand = operand, operand.removesuffix("-zero-tensor")
    batch, tokens, channels = 1, 24, 64
    x = _pitched_rows(batch, tokens, channels, channels if operand == "x-contiguous" else 72)
    sequences = 2 if operand == "cu_seqlens" else batch
    optional = {
        "bias_tensor": torch.zeros(channels, dtype=torch.bfloat16),
        "initial_state_tensor": torch.zeros(sequences, channels, 4, dtype=torch.bfloat16),
        "final_state_tensor": torch.zeros(sequences, channels, 4, dtype=torch.bfloat16),
    }
    if operand == "cu_seqlens":
        optional["cu_seqlens_tensor"] = torch.tensor([0, 10, tokens], dtype=torch.int32)
    samples = {"sample_" + keyword[: -len("_tensor")]: tensor for keyword, tensor in optional.items()}
    api, weight, output = _supported_entry(monkeypatch, x, **samples)
    assert api.check_support()
    launches = _launch_recorder(monkeypatch, api)
    stored = {"x_tensor": x, "weight_tensor": weight, "output_tensor": output, **optional}

    api.execute(current_stream=object(), **stored)
    assert len(launches) == 1

    keyword = _EXECUTE_KEYWORD[operand]
    lazy_forms, turned_away = _lazy_forms(cell, stored[keyword])
    for lazy in lazy_forms:
        with pytest.raises(ValueError, match=turned_away):
            api.execute(current_stream=object(), **{**stored, keyword: lazy})
        assert len(launches) == 1

    # The same plan goes on serving the stored operands.
    api.execute(current_stream=object(), **stored)
    assert len(launches) == 2


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("sample", ["sample_x", "sample_bias", "sample_initial_state", "sample_x-zero-tensor"])
def test_support_declines_a_sample_that_is_a_lazy_negative_view(monkeypatch, sample):
    """A sample is described by its layout alone, which a lazy negative view shares with its storage and a zero tensor has
    with no storage: the bit and the flag are asked before compilation."""

    cell, sample = sample, sample.removesuffix("-zero-tensor")
    batch, tokens, channels = 1, 24, 64
    stored = {
        "sample_x": _pitched_rows(batch, tokens, channels, 72),
        "sample_bias": torch.zeros(channels, dtype=torch.bfloat16),
        "sample_initial_state": torch.zeros(batch, channels, 4, dtype=torch.bfloat16),
    }
    lazy_forms, turned_away = _lazy_forms(cell, stored[sample])
    for lazy in lazy_forms:
        samples = {**stored, sample: lazy}
        api, _, _ = _supported_entry(monkeypatch, samples.pop("sample_x"), **samples)

        with pytest.raises(ValueError, match=turned_away):
            api.check_support()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_wrapper_turns_a_lazy_negative_view_away_on_a_cached_plan_and_before_a_compilation(monkeypatch):
    """A lazy negative view of pitched rows asks for the cached object of the rows it views: that object declines it, with no
    launch. Where no object exists yet, the view is declined before one is compiled, and none is kept."""

    wrapper, api_module, compiled, launches = _scripted_wrapper(monkeypatch)
    batch, tokens, channels, pitch = 2, 24, 64, 72
    x = _pitched_rows(batch, tokens, channels, pitch).as_subclass(_OnDevice)
    negative = _negative_view(x)
    weight = torch.zeros(channels, 4, dtype=torch.bfloat16)
    assert api_module._cache_key(negative, weight, None, None, None, False) == api_module._cache_key(x, weight, None, None, None, False)

    with pytest.raises(ValueError, match="X is a lazy negative view"):
        wrapper(negative, weight, current_stream=object())
    assert compiled == [] and launches == [] and len(api_module._API_CACHE) == 0

    wrapper(x, weight, current_stream=object())
    assert compiled == [(pitch, 1)] and len(launches) == 1

    with pytest.raises(ValueError, match="X is a lazy negative view"):
        wrapper(negative, weight, current_stream=object())
    with pytest.raises(ValueError, match="Weight is a lazy negative view"):
        wrapper(x, _negative_view(weight), current_stream=object())
    assert compiled == [(pitch, 1)] and len(launches) == 1 and len(api_module._API_CACHE) == 1

    wrapper(x, weight, current_stream=object())
    assert compiled == [(pitch, 1)]
    assert [launched[0].data_ptr() for launched in launches] == [x.data_ptr(), x.data_ptr()]


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("operand", ["output", "final-state"])
def test_overlap_check_covers_the_bytes_between_pitched_rows(monkeypatch, operand):
    """A buffer that starts behind the last element count of pitched rows can still lie inside the bytes they span."""

    batch, tokens, channels, pitch = 1, 4, 64, 128
    storage = torch.zeros(tokens * pitch + channels * 4, dtype=torch.bfloat16)
    x = storage[: tokens * pitch].view(batch, tokens, pitch)[:, :, :channels]
    weight = torch.zeros(channels, 4, dtype=torch.bfloat16)
    inside = storage[tokens * channels : tokens * channels + channels * 4]
    assert x.data_ptr() + x.numel() * 2 <= inside.data_ptr() < x.data_ptr() + ((tokens - 1) * pitch + channels) * 2
    if operand == "output":
        samples = {}
        output = storage[tokens * channels : 2 * tokens * channels].view(batch, tokens, channels)
        final_state = None
    else:
        final_state = inside.view(batch, channels, 4)
        samples = {"sample_final_state": final_state}
        output = torch.empty(batch, tokens, channels, dtype=torch.bfloat16)

    _, api_class, _ = _load_private_backend()
    import cudnn.causal_conv1d_bulk_sm100.api as api_module

    api = api_class(x, weight, output, **samples)
    monkeypatch.setattr(api_module, "cutedsl_state", lambda: (True, None))
    monkeypatch.setattr(api, "_require_cuda", lambda desc, name: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    assert api.check_support()
    launches = _launch_recorder(monkeypatch, api)

    with pytest.raises(ValueError, match="must not overlap"):
        api.execute(x, weight, output, final_state_tensor=final_state, current_stream=object())
    assert launches == []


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
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 3))

    parent = torch.zeros(2, 16, 64, dtype=torch.bfloat16)
    x_padded = parent[:, :, 16:48]
    weight = torch.zeros(32, 4, dtype=torch.bfloat16)
    output = torch.empty(2, 16, 32, dtype=torch.bfloat16)
    api = api_class(x_padded, weight, output)
    monkeypatch.setattr(api, "_require_cuda", lambda desc, name: None)
    assert api.check_support()
    assert api.x_row_pitch == 64
    assert api.output_row_pitch == 32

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
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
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
