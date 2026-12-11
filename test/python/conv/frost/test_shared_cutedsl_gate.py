# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gate before importing a family kernel, including with real installed wheels."""

from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.L0


def _gate_child(scenario, entry, package_file, package_paths, bypass=False):
    """Executed only in a fresh interpreter; no fixture kernel may be imported."""
    import importlib.abc
    import importlib.metadata
    import importlib.util
    import re

    # Preserve the parent's installed package and any source overlays.
    spec = importlib.util.spec_from_file_location("cudnn", package_file, submodule_search_locations=package_paths)
    cudnn = importlib.util.module_from_spec(spec)
    sys.modules["cudnn"] = cudnn
    spec.loader.exec_module(cudnn)
    from cudnn.conv.frost import engine_base
    from cudnn.engines.base import PlanConfig
    from cudnn.frost import buffers, device
    from shared_engine_utils import fixture_engine, make_graph

    assert Path(cudnn.__file__).resolve() == Path(package_file).resolve()
    assert "shared_test_kernel" not in sys.modules

    class NoKernel(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "shared_test_kernel" or fullname.startswith("cudnn.conv.cutedsl"):
                raise AssertionError("gate allowed kernel import: " + fullname)

    sys.meta_path.insert(0, NoKernel())
    engine = fixture_engine()
    graph = make_graph(image=(1, 1, 7, 9), weight=(1, 1, 1, 1), padding=(0, 0))
    reason = None
    cc = (10, 0)
    if scenario == "old":
        buffers._DSL_STATE = (True, ("nvidia-cutlass-dsl", "4.6.2"))
        reason = r"4\.8\.0.*4\.6\.2"
    elif scenario == "missing":
        buffers._DSL_STATE = (False, None)
        reason = "not installed"
    elif scenario == "missing_target":
        buffers._DSL_STATE = (True, ("nvidia-cutlass-dsl", "4.8.0"))
        buffers._cutedsl_has_sm107 = lambda: False
        cc = (10, 7)
        reason = r"SM107.*sm_107a.*4\.8\.0"
    else:
        assert scenario == "real_sm107"
        # Independent oracle: never ask the helper under test for its verdict.
        version = importlib.metadata.version("nvidia-cutlass-dsl")
        release = tuple(int(v) for v in re.match(r"(\d+)\.(\d+)\.(\d+)", version).groups())
        cc = (10, 7)
        if release < (4, 8, 0):
            reason = r"4\.8\.0"
    engine_base.current_device = lambda: 0
    engine_base.compute_capability = device.compute_capability = lambda ordinal: cc
    if bypass:
        engine_base._require_runtime = lambda *args: None
    if entry == "build_plan" and reason is None:
        # Gate admission only; a mocked SM107 cannot launch on every test GPU.
        engine.compile = lambda *args: lambda *args: None

    def invoke():
        if entry == "check_support":
            engine.check_support(graph)
        else:
            engine.build_plan(graph, PlanConfig(engine.engine_id))

    if reason is None:
        invoke()
    else:
        with pytest.raises(NotImplementedError, match=reason):
            invoke()
    assert "shared_test_kernel" not in sys.modules
    print("GATE_PROBE_OK", scenario, entry)


def _run_probe(scenario, entry, *, bypass=False):
    import cudnn

    script = (
        "import runpy, sys; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r}); "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
        f"probe = runpy.run_path({str(Path(__file__).resolve())!r}); "
        f"probe['_gate_child']({scenario!r}, {entry!r}, {cudnn.__file__!r}, {list(cudnn.__path__)!r}, {bypass!r})"
    )
    return subprocess.run([sys.executable, "-c", script], text=True, capture_output=True, timeout=90)


@pytest.mark.parametrize("entry", ["check_support", "build_plan"])
@pytest.mark.parametrize("scenario", ["old", "missing", "missing_target", "real_sm107"])
def test_fresh_process_declines_before_kernel_import_and_checks_real_wheel_boundary(scenario, entry):
    result = _run_probe(scenario, entry)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "GATE_PROBE_OK" in result.stdout


@pytest.mark.parametrize("scenario", ["old", "missing_target"])
@pytest.mark.parametrize("entry", ["check_support", "build_plan"])
def test_fresh_process_gate_detector_rejects_bypassed_runtime_gate(scenario, entry):
    result = _run_probe(scenario, entry, bypass=True)
    assert result.returncode != 0, "gate detector accepted a bypassed runtime gate"
    diagnostic = result.stdout + result.stderr
    expected = "DID NOT RAISE" if entry == "check_support" else "gate allowed kernel import: shared_test_kernel"
    assert expected in diagnostic, diagnostic
