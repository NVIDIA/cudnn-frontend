# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fresh-interpreter import boundaries and exact test-kernel attribution."""

import ast
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


def test_shared_imports_do_not_load_frameworks_or_kernel_compilers():
    probe = """
import importlib.abc
import sys
class Forbid(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'cutlass', 'jax', 'shared_test_kernel'}:
            raise AssertionError('eager optional import: ' + fullname)
sys.meta_path.insert(0, Forbid())
import cudnn
from cudnn.conv.frost import family_analyzer, configs, selector, engine_base, depthwise_engine, depthwise_configs, low_channel_engine, low_channel_configs
assert not any(name.split('.')[0] in {'torch', 'cutlass', 'jax'} for name in sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", probe], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_factory_and_family_registration_do_not_import_kernels():
    probe = """
import importlib.abc
import sys
class Forbid(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('cudnn.conv.cutedsl.', 'cudnn.conv.frost.depthwise.', 'cudnn.conv.frost.low_channel.')):
            raise AssertionError('eager kernel import: ' + fullname)
sys.meta_path.insert(0, Forbid())
from cudnn.conv.frost.fprop_engine import FrostConvFpropEngines
from cudnn.engines.engine_ids import FROST_CONV_FPROP_ID_BASE
slots = {'conv_depthwise': 1, 'conv_low_channel': 3}
engines = FrostConvFpropEngines({name: FROST_CONV_FPROP_ID_BASE + slot for name, slot in slots.items()})
assert {engine.name: engine.engine_id for engine in engines} == {name: FROST_CONV_FPROP_ID_BASE + slot for name, slot in slots.items()}
"""
    result = subprocess.run([sys.executable, "-c", probe], text=True, capture_output=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def check_prefix(source):
    script = Path(__file__).resolve().parents[4] / "scripts" / "check_python_invariants.py"
    spec = importlib.util.spec_from_file_location("check_python_invariants", script)
    lint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lint)

    tree = ast.parse(source)
    assert not lint.missing_name_prefixes(tree), "kernel is missing the immediate cudnn prefix"
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "set_name_prefix"]
    assert calls, "test fixture must include a named kernel"
    for call in calls:
        assert len(call.args) == 1 and isinstance(call.args[0], ast.Constant) and call.args[0].value == "cudnn"
        assert {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords} == {}


def test_test_kernel_has_exact_cudnn_prefix():
    check_prefix(Path(__file__).with_name("shared_test_kernel.py").read_text())


@pytest.mark.parametrize("naming", ["", 'k.set_name_prefix("other")', 'k.set_name_prefix("cudnn", remove_cutlass_symbol=True)'])
def test_prefix_detector_rejects_negative_controls(naming):
    with pytest.raises(AssertionError):
        check_prefix("@cute.kernel\ndef k():\n    pass\n" + naming + "\n")
