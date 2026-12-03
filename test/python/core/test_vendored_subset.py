# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""scripts/export_vendored_subset.py: a copy of the package under another root shares no names with ``cudnn``."""

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

import cudnn

pytestmark = pytest.mark.L0

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "export_vendored_subset.py"
_spec = importlib.util.spec_from_file_location("export_vendored_subset", _SCRIPT)
exporter = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = exporter  # dataclasses resolve annotations through sys.modules
_spec.loader.exec_module(exporter)

_ROOT = "vendored_probe.cudnn_frontend"
_NAMESPACE = "vendored_probe_cudnn"
_CACHE = "vendored_probe_cudnn_frontend"


def _extension() -> Path:
    """The native extension this interpreter loaded (a source tree can hold builds for several Pythons)."""
    return Path(sys.modules["cudnn._compiled_module"].__file__)


def _export(out: Path, *extra: str) -> None:
    args = ["--out", str(out), "--root", _ROOT, "--op-namespace", _NAMESPACE, "--cache-name", _CACHE, "--entry", "cudnn.torch", *extra]
    assert exporter.main(args) == 0


@pytest.fixture(scope="module")
def copy_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("vendored")
    _export(out, "--extension", str(_extension()))
    return out


def _sources(out: Path):
    for path in out.joinpath(*_ROOT.split(".")).rglob("*.py"):
        yield path, ast.parse(path.read_text(), str(path))


def test_copy_imports_only_itself(copy_dir):
    for path, tree in _sources(copy_dir):
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] != "cudnn" for a in node.names), f"{path}:{node.lineno}"
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                assert (node.module or "").split(".")[0] != "cudnn", f"{path}:{node.lineno}"


def test_copy_renames_the_op_namespace_and_the_cache_but_not_kernel_symbols(copy_dir):
    strings = set()
    attributes = set()
    for _, tree in _sources(copy_dir):
        strings.update(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str))
        attributes.update(ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute))
    assert not any(s.startswith("cudnn::") for s in strings)
    assert any(s.startswith(f"{_NAMESPACE}::") for s in strings)
    assert not any(a.startswith("torch.ops.cudnn.") for a in attributes)
    assert "cudnn_frontend" not in strings and _CACHE in strings
    # Module paths held in strings (the engine manifest) point into the copy; messages may still say "cudnn.sdpa: ...".
    assert not any(exporter._MODULE_PATH.match(s) and exporter.module_file(exporter.SOURCE_DIR, s.split(":")[0]) for s in strings)
    assert any(s.startswith(f"{_ROOT}.") for s in strings)
    # Kernel symbols keep the cuDNN prefix (python/cudnn/AGENTS.md Rule 6).
    assert "cudnn" in strings


def test_copy_imports_without_the_original_package(copy_dir):
    pytest.importorskip("torch")
    code = exporter._CHECK % {"source": "cudnn", "entries": [f"{_ROOT}.torch"], "root": _ROOT}
    env = dict(os.environ, PYTHONPATH=str(copy_dir))
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=copy_dir)
    assert run.returncode == 0, run.stderr[-2000:]


def test_rejects_names_that_would_collide(tmp_path):
    for flag, value in (("--root", "cudnn"), ("--op-namespace", "cudnn"), ("--cache-name", "cudnn_frontend")):
        args = {"--root": _ROOT, "--op-namespace": _NAMESPACE, "--cache-name": _CACHE, flag: value}
        argv = ["--out", str(tmp_path), "--entry", "cudnn.torch"] + [x for kv in args.items() for x in kv]
        with pytest.raises(SystemExit):
            exporter.main(argv)


_SERVE = """
import json, sys, importlib
import torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
roots = sys.argv[1:]
providers = [importlib.import_module(root + ".torch") for root in roots]
handle = providers[0].install_sdpa_overrides()
torch.manual_seed(0)
q, k, v = (torch.randn(2, 4, 256, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
out.sum().backward()
ref = F.scaled_dot_product_attention(*(t.detach().float() for t in (q, k, v)), is_causal=True)
handle.remove()
print("@@" + json.dumps({"calls": providers[0].calls, "err": (out.float() - ref).abs().max().item()}))
"""


def _serve(paths, roots, refuse_original: bool) -> dict:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("needs an SM90+ GPU")
    guard = exporter._CHECK.split("for entry in")[0] % {"source": "cudnn"} if refuse_original else ""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(p) for p in paths))
    run = subprocess.run([sys.executable, "-c", guard + _SERVE, *roots], capture_output=True, text=True, env=env, cwd=paths[0])
    assert run.returncode == 0, run.stderr[-2000:]
    result = __import__("json").loads(next(ln for ln in run.stdout.splitlines() if ln.startswith("@@"))[2:])
    assert result["calls"]["fwd"] == 1 and result["calls"]["bwd"] == 1, result
    assert result["err"] < 2e-2, result
    return result


def test_copy_serves_sdpa_without_the_original_package(copy_dir):
    """The extension imports its own package: building and running a graph must not reach ``cudnn``."""
    _serve([copy_dir], [_ROOT], refuse_original=True)


def test_launcher_registers_under_the_copy_package(copy_dir):
    pytest.importorskip("tvm_ffi")
    code = (
        exporter._CHECK.split("for entry in")[0] % {"source": "cudnn"}
        + f"import tvm_ffi\nfrom {_ROOT} import cpp_launcher\ncpp_launcher._hold()\n"
        + f"assert tvm_ffi.get_global_func({_ROOT + '.cpp_launcher.hold'!r}, allow_missing=True) is not None\n"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=str(copy_dir)), cwd=copy_dir)
    assert run.returncode == 0, run.stderr[-2000:]


def test_copy_shares_a_process_with_the_original(tmp_path):
    """Needs an extension built with ``CUDNN_FRONTEND_PYTHON_NB_DOMAIN`` set (path in
    ``CUDNN_FRONTEND_TEST_VENDORED_EXTENSION``): with nanobind's default domain, the second copy's
    classes collide with the first's."""
    extension = os.environ.get("CUDNN_FRONTEND_TEST_VENDORED_EXTENSION")
    if not extension:
        pytest.skip("set CUDNN_FRONTEND_TEST_VENDORED_EXTENSION to an extension built with CUDNN_FRONTEND_PYTHON_NB_DOMAIN")
    _export(tmp_path, "--extension", extension)
    _serve([tmp_path, Path(cudnn.__file__).parents[1]], [_ROOT, "cudnn"], refuse_original=False)
