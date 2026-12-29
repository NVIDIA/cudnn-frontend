# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""C96 architecture admission and device-local compilation, without kernel launches."""

from contextlib import contextmanager

import cudnn
import pytest

from cudnn.conv.frost.fprop_engine import FrostConvFpropEngine
from cudnn.frost import buffers, device
from utils import requires_dense_cutedsl

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


def _causal_graph(channels, k, dtype, mode="CROSS_CORRELATION"):
    graph = cudnn.pygraph(io_data_type=dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    x = graph.tensor(dim=(1, channels, 1, 7, 9), stride=(channels * 63, 1, channels * 63, channels * 9, channels), data_type=dtype)
    w = graph.tensor(dim=(k, channels, 3, 3, 3), stride=(channels * 27, 1, channels * 9, channels * 3, channels), data_type=dtype)
    y = graph.conv_fprop(
        x,
        w,
        convolution_mode=getattr(cudnn._pybind_module.convolution_mode, mode),
        pre_padding=(2, 1, 1),
        post_padding=(0, 1, 1),
        stride=(1, 1, 1),
        dilation=(1, 1, 1),
    )
    y.set_output(True).set_data_type(dtype).set_dim((1, k, 1, 7, 9)).set_stride((k * 63, 1, k * 63, k * 9, k))
    return graph


@pytest.mark.parametrize(
    "channels,mode,compiler,error",
    [
        (96, "CROSS_CORRELATION", (13, 4), "qualified only on SM100"),
        (128, "CONVOLUTION", (13, 4), "expect convolution mode"),
        (128, "CROSS_CORRELATION", (12, 8), "CUDA 12.9"),
    ],
)
def test_dense_explicit_plan_checks_support(monkeypatch, channels, mode, compiler, error):
    """An explicit plan can be built without a separate graph.check_support()."""
    from cudnn.engines.engine_ids import FROST_CONV_FPROP_ID_BASE

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.9.0")))
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: compiler)
    monkeypatch.setattr(buffers, "_cutedsl_has_target", lambda target: target == "sm_100f")
    monkeypatch.setattr(device, "ambient_device", lambda: 0)
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: (10, 7))
    monkeypatch.setattr("cudnn._pygraph._current_stream", lambda ordinal: 0)
    monkeypatch.setattr("cudnn._device.execution_partition", lambda stream, ordinal: None)
    graph = _causal_graph(channels, channels, cudnn.data_type.BFLOAT16, mode)
    monkeypatch.setattr(graph, "_ensure_lowered", lambda: None)
    graph.create_execution_plan(FROST_CONV_FPROP_ID_BASE, {})
    graph.select_plan(0)
    with pytest.raises(NotImplementedError, match=error):
        graph.build_plans()


@pytest.mark.parametrize("sm", (100, 103, 107))
@pytest.mark.parametrize(
    "channels,k,dtype",
    [(96, 96, cudnn.data_type.BFLOAT16), (96, 192, cudnn.data_type.BFLOAT16), (128, 96, cudnn.data_type.BFLOAT16), (96, 96, cudnn.data_type.FLOAT)],
)
def test_frost_c96_architecture_admission(monkeypatch, sm, channels, k, dtype):
    """Restrict BF16 C96 to SM100 while preserving other dense shapes on SM103 and SM107."""
    # Pin the version so the architecture contract is tested with older wheels too.
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.9.0")))
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: (12, 9))
    monkeypatch.setattr(buffers, "_cutedsl_has_target", lambda target: target == "sm_100f")
    # Simulate a different active GPU while the graph is scoped to its handle.
    ambient = 107 if sm == 100 else 100
    monkeypatch.setattr(buffers, "current_sm", lambda: ambient)
    monkeypatch.setattr(device, "ambient_device", lambda: 0)
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: divmod(sm if ordinal == 1 else ambient, 10))
    graph = _causal_graph(channels, k, dtype)
    with device.build_device(1):
        if sm != 100 and channels == 96 and dtype == cudnn.data_type.BFLOAT16:
            with pytest.raises(NotImplementedError, match="BF16 C96 causal convolution is qualified only on SM100"):
                FrostConvFpropEngine().check_support(graph)
        else:
            FrostConvFpropEngine().check_support(graph)


@requires_dense_cutedsl
@pytest.mark.parametrize("depth,k", [(1, 96), (5, 96), (1, 192), (5, 192)])
def test_frost_c96_compiler_uses_build_device_and_target(monkeypatch, depth, k):
    """Separate same-architecture devices in the cache and compile each path in its own context."""
    from cudnn.conv.frost.templates import sm100_conv_fprop

    target, active = [0, "sm_100a"], [99]
    compiled, queried = [], []
    monkeypatch.setattr(sm100_conv_fprop, "build_target", lambda targets: tuple(target))

    @contextmanager
    def device_context(device):
        previous = active[0]
        active[0] = device
        try:
            yield
        finally:
            active[0] = previous

    def max_active_clusters(cluster_size, device):
        assert device == active[0] == target[0]
        queried.append(device)
        return 10 + device

    def compile_kernel(*args, options):
        """Record compilation while checking the active device, target, occupancy, and scan argument."""
        assert active[0] == target[0]
        assert args[4] == 10 + active[0]
        assert options == f"--enable-tvm-ffi --gpu-arch {target[1]}"
        assert len(args) == (12 if depth == 1 and k == 96 else 11)
        assert all(len(values) == 3 for values in args[6:10])
        result = object()
        compiled.append(result)
        return result

    monkeypatch.setattr(sm100_conv_fprop, "device_context", device_context)
    monkeypatch.setattr(sm100_conv_fprop.occupancy, "max_active_clusters", max_active_clusters)
    monkeypatch.setattr(sm100_conv_fprop.cute, "compile", compile_kernel)
    sm100_conv_fprop._compile_cached.cache_clear()
    try:
        results = []
        for device in (0, 1, 0, 1):
            target[0] = device
            result = sm100_conv_fprop.compile(ncdhw=(1, 96, depth, 7, 9), ktrs=(k, 3, 3, 3), lower_padding_dhw=(2, 1, 1), upper_padding_dhw=(0, 1, 1))
            if depth == 1 and k == 96:
                assert isinstance(result, sm100_conv_fprop._PaddedFrameConv)
                assert result.workspace_bytes == 384
                result = result.launch
            results.append(result)
            assert active[0] == 99
        assert results[0] is results[2] is compiled[0]
        assert results[1] is results[3] is compiled[1]
        assert results[0] is not results[1]
        assert queried == [0, 1]
    finally:
        sm100_conv_fprop._compile_cached.cache_clear()
