# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A driver without green-context entry points plans on the whole device.

``cudnn._device.execution_partition`` asks the driver which SM partition a launch stream runs in. A driver older than
12.4, bindings without ``cuCtxGetDevResource``, or a driver that lacks the entry point must answer with the whole device,
and ordinary graph planning must not fail.
"""

import pytest
import torch

import cudnn
from cudnn import _device

pytestmark = [pytest.mark.L0, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")]

_ABSENT = object()


class _Driver:
    """The real driver bindings with some entry points replaced or removed."""

    def __init__(self, real, **overrides):
        self._real = real
        self._overrides = overrides

    def __getattr__(self, name):
        value = self._overrides.get(name)
        if value is _ABSENT:
            raise AttributeError(name)
        return getattr(self._real, name) if value is None else value


def _not_found(*_):
    raise RuntimeError('Function "cuCtxGetDevResource" not found')


def _never_called(*_):
    pytest.fail("cuCtxGetDevResource called on a driver older than 12.4")


_DRIVERS = {
    "bindings_without_the_entry_point": dict(cuCtxGetDevResource=_ABSENT),
    "driver_older_than_12_4": dict(cuDriverGetVersion=lambda: (0, 12030), cuCtxGetDevResource=_never_called),
    "driver_lacking_the_entry_point": dict(cuCtxGetDevResource=_not_found),
}


@pytest.fixture(params=sorted(_DRIVERS))
def old_driver(request, monkeypatch):
    real = _device._driver()
    monkeypatch.setattr(_device, "_driver", lambda: _Driver(real, **_DRIVERS[request.param]))
    capability = getattr(_device, "_has_green_contexts", None)  # the driver's answer is cached per process
    clear = getattr(capability, "cache_clear", lambda: None)
    clear()
    yield
    clear()


def _matmul_graph():
    g = cudnn.pygraph(io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    a = g.tensor(dim=[1, 64, 64], stride=[64 * 64, 64, 1], data_type=cudnn.data_type.HALF)
    b = g.tensor(dim=[1, 64, 64], stride=[64 * 64, 64, 1], data_type=cudnn.data_type.HALF)
    g.matmul(a, b).set_output(True).set_data_type(cudnn.data_type.HALF)
    return g


def test_an_old_driver_reports_the_whole_device(old_driver):
    device = torch.cuda.current_device()
    torch.cuda.init()
    for stream in (0, torch.cuda.Stream().cuda_stream):
        partition = _device.execution_partition(stream, device)
        assert partition.is_whole_device and partition.sm_count == _device.device_info(device).sm_count


def test_an_old_driver_plans_an_ordinary_graph(old_driver):
    g = _matmul_graph()
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    assert len(g.plans) > 0
