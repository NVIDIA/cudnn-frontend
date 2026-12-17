# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.abc
import sys
import pytest
from low_channel_test_utils import FAMILY, graph_for
from conv_family_test_utils import assert_decline_before_import, assert_explicit_opt_in, assert_compiler_floor

pytestmark = pytest.mark.L0


@pytest.mark.parametrize(
    "scenario,reason",
    [
        ("old", "4.6.2"),
        ("below_floor", "4.7.0"),
        ("missing", "not installed"),
        ("h100", "SM90"),
        ("unsupported", "SM110"),
        ("target", "sm_107a"),
        ("cu12", "CUDA 13"),
    ],
)
@pytest.mark.parametrize("entry", ["check_support", "build_plan"])
def test_decline_before_import(monkeypatch, scenario, reason, entry):
    assert_decline_before_import(FAMILY, monkeypatch, scenario, reason, entry)


@pytest.mark.cpu_only_test
def test_low_channel_is_explicit_opt_in(monkeypatch):
    assert_explicit_opt_in(FAMILY, monkeypatch)


@pytest.mark.parametrize("entry", ["check_support", "build_plan"])
def test_live_cu12_declines_before_import_or_jit(monkeypatch, entry):
    import json
    from importlib import metadata
    from pathlib import Path

    import cutlass.cute as cute
    from cutlass.base_dsl.version_info import CUDA_VERSION
    from cutlass._mlir._mlir_libs import _cutlass_ir
    from cudnn.conv.frost.low_channel_engine import ConvLowChannelEngine
    from cudnn.engines.base import PlanConfig
    from cudnn.engines.engine_ids import FROST_CONV_FPROP_ID_BASE
    from cudnn.frost.device import compute_capability, current_device
    from frost_routing import measured

    compiler = (int(CUDA_VERSION.major), int(CUDA_VERSION.minor))
    if compiler[0] != 12:
        pytest.skip(f"requires an actual CUDA 12 DSL compiler; loaded {compiler}")
    cc = compute_capability(current_device())
    if cc not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip(f"requires supported low-channel hardware; got {cc}")
    fingerprint = {
        "compiler": compiler,
        "compiler_path": str(Path(_cutlass_ir.__file__).resolve()),
        "device_cc": cc,
        "distributions": {d.metadata["Name"]: d.version for d in metadata.distributions() if "cutlass" in d.metadata.get("Name", "").lower()},
    }
    measured("low_channel_live_cu12", json.dumps(fingerprint, sort_keys=True))

    class NoKernel(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.startswith("cudnn.conv.frost.low_channel."):
                raise AssertionError("kernel imported before compiler refusal: " + fullname)

    for name in list(sys.modules):
        if name.startswith("cudnn.conv.frost.low_channel."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [NoKernel(), *sys.meta_path])

    def no_compile(*args, **kwargs):
        raise AssertionError("JIT attempted before compiler refusal")

    monkeypatch.setattr(cute, "compile", no_compile)
    engine = ConvLowChannelEngine()
    engine.engine_id = FROST_CONV_FPROP_ID_BASE + 3
    graph = graph_for()
    with pytest.raises(NotImplementedError, match="CUDA 13"):
        if entry == "check_support":
            engine.check_support(graph)
        else:
            engine.build_plan(graph, PlanConfig(engine.engine_id))


@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("compiler", [(12, 9), (13, 0), (13, 3), (13, 4)])
@pytest.mark.parametrize("entry", ["check_support", "build_plan"])
def test_known_target_requires_architecture_compiler_floor(monkeypatch, cc, compiler, entry):
    assert_compiler_floor(FAMILY, monkeypatch, cc, compiler, entry)
