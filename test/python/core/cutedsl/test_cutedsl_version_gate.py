# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A too-old CuTe DSL is reported as a version problem, not a missing dependency.

An environment can bypass pyproject's floor on nvidia-cutlass-dsl, and a kernel
can need more than it (CUTEDSL_MIN_VERSION or its own floor). python/cudnn/AGENTS.md
Rule 7 requires every route to decline below the kernel floor with an error that
names the installed version; these host-only checks pin that contract at the two
shared seams (the lazy-import wrapper and the decode-update route).
"""

import pytest
import torch

import cudnn
from cudnn.frost import buffers

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

_FLOOR = ".".join(str(x) for x in buffers.CUTEDSL_MIN_VERSION)


@pytest.fixture
def dsl_state(monkeypatch):
    def set_state(installed, version):
        monkeypatch.setattr(buffers, "_DSL_STATE", (installed, version))

    return set_state


def test_too_old_dsl_names_the_versions(dsl_state):
    dsl_state(True, ("nvidia-cutlass-dsl", "4.6.2"))
    message = buffers.cutedsl_requirement_error("GemmSreluSm100")
    assert f"requires nvidia-cutlass-dsl >= {_FLOOR}" in message
    assert "found 4.6.2" in message
    assert "nvidia-cudnn-frontend[cutedsl]" not in message


@pytest.mark.parametrize(
    "state",
    [
        (True, ("nvidia-cutlass-dsl", "4.8.0")),
        (True, ("nvidia-cutlass-dsl", "4.8.1a0+20260904")),
        (True, ("nvidia-cutlass-dsl-internal", "0.3.0+2026")),
        (False, None),
    ],
    ids=["at-floor", "prerelease-above", "internal-rc", "not-installed"],
)
def test_healthy_or_absent_dsl_yields_no_version_error(dsl_state, state):
    dsl_state(*state)
    assert buffers.cutedsl_requirement_error("x") is None


def test_lazy_import_wrapper_distinguishes_too_old_from_missing(dsl_state):
    inner = TypeError("set_name_prefix() got an unexpected keyword argument 'remove_cutlass_symbol'")

    dsl_state(True, ("nvidia-cutlass-dsl", "4.6.2"))
    too_old = cudnn._optional_dependency_message("GemmSreluSm100", inner)
    assert "found 4.6.2" in too_old and "remove_cutlass_symbol" in too_old
    assert "nvidia-cudnn-frontend[cutedsl]" not in too_old

    dsl_state(False, None)
    missing = cudnn._optional_dependency_message("GemmSreluSm100", ImportError("No module named 'cutlass'"))
    assert "pip install nvidia-cudnn-frontend[cutedsl]" in missing


def test_decode_update_route_declines_by_version_before_importing_the_kernel(dsl_state, monkeypatch):
    from cudnn.ops import _causal_conv1d_update as update

    dsl_state(True, ("nvidia-cutlass-dsl", "4.6.2"))
    monkeypatch.setattr(update, "_validate_semantic_contract", lambda *args: None)
    monkeypatch.setattr(update, "_require_native_subset", lambda *args: None)
    x = torch.zeros(2, 8, dtype=torch.bfloat16)
    conv_state = torch.zeros(2, 8, 3, dtype=torch.bfloat16)
    weight = torch.zeros(8, 4, dtype=torch.bfloat16)

    with pytest.raises(NotImplementedError, match=r"found 4\.6\.2"):
        update._validated_native_update(x, conv_state, weight, None, "silu", None, None)


@pytest.mark.parametrize(
    "version,too_old",
    [
        ("4.7.1a0", True),
        ("4.7.1rc1", True),
        ("4.7.9b1", True),
        ("4.8.0a0", False),
        ("4.8.0rc1", False),
        ("4.8.0a0+20260727", False),
        ("4.5.1", True),
        ("4.8.0", False),
        ("4.7", True),
        ("4", True),
        ("4.8", False),
        ("5", False),
        ("4.7.post1", True),
        ("4.7.1.post1", True),
        ("4.7.1.dev0", True),
        ("4.8.0.post1", False),
    ],
)
def test_prerelease_versions_compare_by_release_number(version, too_old):
    """A public prerelease of X compares as X against the floor (Rule 7): 4.7.1rc1 is
    too old, 4.8.0a0 is not. Before, any letter in a component made the check
    return False and an unsupported DSL walked through every gate."""
    assert buffers.cutedsl_too_old(("nvidia-cutlass-dsl", version)) is too_old


def test_missing_third_party_module_is_not_blamed_on_the_dsl(dsl_state):
    """With an old DSL installed, a lazy import that fails because torch is missing
    must report the optional-dependency hint, not a DSL upgrade."""
    dsl_state(True, ("nvidia-cutlass-dsl", "4.6.2"))
    missing_torch = ModuleNotFoundError("No module named 'torch'", name="torch")
    message = cudnn._optional_dependency_message("sdpa_torch", missing_torch)
    assert "requires nvidia-cutlass-dsl" not in message
    assert "pip install nvidia-cudnn-frontend[cutedsl]" in message
    assert "'torch' module" in message  # the hint alone would not fetch torch, so name it
    # cuda-python is a separate dependency (the [cutedsl] extra), not the DSL stack:
    missing_cuda = ModuleNotFoundError("No module named 'cuda.bindings'", name="cuda.bindings")
    cuda_message = cudnn._optional_dependency_message("sdpa_torch", missing_cuda)
    assert "requires nvidia-cutlass-dsl" not in cuda_message and "cuda.bindings" in cuda_message
    # ...while a DSL-stack failure on the same old DSL still names the version
    dsl_failure = TypeError("set_name_prefix() got an unexpected keyword argument 'remove_cutlass_symbol'")
    assert "found 4.6.2" in cudnn._optional_dependency_message("GemmSreluSm100", dsl_failure)
    missing_cutlass = ModuleNotFoundError("No module named 'cutlass.experimental'", name="cutlass.experimental")
    assert "found 4.6.2" in cudnn._optional_dependency_message("GemmSreluSm100", missing_cutlass)


class _FakeHash:
    def __init__(self, value):
        self.mode, self.value = "sha256", value


class _FakeEntry:
    def __init__(self, relative, root, digest):
        self._relative, self._root, self.hash = relative, root, _FakeHash(digest)

    def __str__(self):
        return self._relative

    def locate(self):
        return self._root / self._relative


_PKG = "nvidia_cutlass_dsl/dsl_packages/cutlass/"
_VERSIONS = {"nvidia-cutlass-dsl": "4.6.0", "nvidia-cutlass-dsl-libs-base": "4.6.0", "nvidia-cutlass-dsl-internal": "0.3.0+test"}
_SHARED_INIT = b"from ._version import __version__\n"


def _digest(data):
    import base64
    import hashlib

    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def _fake_dsl(monkeypatch, tmp_path, on_disk, recorded, origin=""):
    """Write ``on_disk`` ({file in the cutlass package: bytes}) under ``tmp_path``, give both DSL distributions the
    RECORDs ``recorded`` ({distribution: {file: bytes}}) and the versions ``_VERSIONS``, point ``find_spec("cutlass")``
    at the initializer (or at ``origin`` when given), and return ``cutedsl_state()``."""
    import importlib.metadata
    import importlib.util
    import types

    for name, data in on_disk.items():
        path = tmp_path / _PKG / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    records = {
        dist: None if files is None else [_FakeEntry(_PKG + name, tmp_path, _digest(data)) for name, data in files.items()] for dist, files in recorded.items()
    }

    def distribution(name):
        if name not in records:
            raise importlib.metadata.PackageNotFoundError(name)
        return types.SimpleNamespace(files=records[name])

    def version(name):
        if name not in recorded:
            raise importlib.metadata.PackageNotFoundError(name)
        return _VERSIONS[name]

    monkeypatch.setattr(importlib.metadata, "distribution", distribution)
    monkeypatch.setattr(importlib.metadata, "version", version)
    spec_origin = str(tmp_path / _PKG / "__init__.py") if origin == "" else origin
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: types.SimpleNamespace(origin=spec_origin))
    monkeypatch.setattr(buffers, "_DSL_STATE", None)
    return buffers.cutedsl_state()


def _assert_reports(state, dist):
    """``state`` names ``dist`` with its version, and a 4.8-floor kernel is refused exactly when that is the public 4.6.0."""
    installed, found = state
    assert installed and found == (dist, _VERSIONS[dist])
    error = buffers.cutedsl_requirement_error("x", floor=(4, 8, 0))
    if dist == "nvidia-cutlass-dsl":
        assert "found 4.6.0" in error
    else:
        assert error is None


@pytest.mark.parametrize("owner", ["nvidia-cutlass-dsl-internal", "nvidia-cutlass-dsl"], ids=["internal-over-public", "public-over-internal"])
def test_both_dsl_distributions_report_the_one_on_disk(monkeypatch, tmp_path, owner):
    """The gate attributes overlapping installations by their distinct recorded initializer bytes."""
    inits = {"nvidia-cutlass-dsl-internal": b"__version__ = 'internal'\n", "nvidia-cutlass-dsl": b"__version__ = 'public'\n"}
    recorded = {dist: {"__init__.py": data} for dist, data in inits.items()}
    _assert_reports(_fake_dsl(monkeypatch, tmp_path, {"__init__.py": inits[owner]}, recorded), owner)


@pytest.mark.parametrize("owner", ["nvidia-cutlass-dsl-internal", "nvidia-cutlass-dsl"], ids=["internal-files", "public-files"])
def test_shared_initializer_is_attributed_by_another_recorded_file(monkeypatch, tmp_path, owner):
    """Both wheels ship the same initializer bytes, so its hash names neither owner; a file the two records disagree
    on (here _version.py) decides, and public files installed over internal ones are held to the public floor."""
    versions = {"nvidia-cutlass-dsl-internal": b"__version__ = '0.3.0'\n", "nvidia-cutlass-dsl": b"__version__ = '4.6.0'\n"}
    recorded = {dist: {"__init__.py": _SHARED_INIT, "_version.py": data} for dist, data in versions.items()}
    on_disk = {"__init__.py": _SHARED_INIT, "_version.py": versions[owner]}
    _assert_reports(_fake_dsl(monkeypatch, tmp_path, on_disk, recorded), owner)


@pytest.mark.parametrize("layout", ["identical-records", "unrecorded-bytes", "namespace-package"])
def test_unattributable_dsl_install_keeps_the_public_floor(monkeypatch, tmp_path, layout):
    """When the records cannot attribute the loaded package (no file they disagree on, files matching neither record,
    or a namespace package without an initializer) the public distribution is reported, without raising."""
    shared = {"__init__.py": _SHARED_INIT, "_version.py": b"__version__ = '?'\n"}
    recorded = {"nvidia-cutlass-dsl-internal": dict(shared), "nvidia-cutlass-dsl": dict(shared)}
    on_disk, origin = dict(shared), ""
    if layout == "unrecorded-bytes":
        recorded["nvidia-cutlass-dsl-internal"]["_version.py"] = b"__version__ = '0.3.0'\n"
        recorded["nvidia-cutlass-dsl"]["_version.py"] = b"__version__ = '4.6.0'\n"
    elif layout == "namespace-package":
        origin = None
    _assert_reports(_fake_dsl(monkeypatch, tmp_path, on_disk, recorded, origin), "nvidia-cutlass-dsl")


@pytest.mark.parametrize("public_record", [{}, None], ids=["metadata-only", "missing-record"])
@pytest.mark.parametrize("payload", ["public", "internal"])
def test_single_payload_record_keeps_the_public_floor(monkeypatch, tmp_path, public_record, payload):
    """A matching initializer in one RECORD cannot identify overlapping package ownership."""
    internal = {"__init__.py": _SHARED_INIT, "_version.py": b"__version__ = '0.3.0'\n"}
    on_disk = dict(internal)
    if payload == "public":
        on_disk["_version.py"] = b"__version__ = '4.6.0'\n"
    recorded = {"nvidia-cutlass-dsl": public_record, "nvidia-cutlass-dsl-internal": internal}
    _assert_reports(_fake_dsl(monkeypatch, tmp_path, on_disk, recorded), "nvidia-cutlass-dsl")


@pytest.mark.parametrize(
    "owner,split",
    [("nvidia-cutlass-dsl", False), ("nvidia-cutlass-dsl-internal", False), ("nvidia-cutlass-dsl", True)],
    ids=["public", "internal", "public-split"],
)
def test_single_distribution_reports_version_without_reading_records(monkeypatch, tmp_path, owner, split):
    def unexpected_record(*args):
        pytest.fail("A single DSL distribution should not require a RECORD scan")

    monkeypatch.setattr(buffers, "_dsl_record", unexpected_record)
    payload = {"__init__.py": _SHARED_INIT}
    recorded = {owner: {}, "nvidia-cutlass-dsl-libs-base": payload} if split else {owner: payload}
    _assert_reports(_fake_dsl(monkeypatch, tmp_path, payload, recorded), owner)


@pytest.mark.parametrize("owner", ["nvidia-cutlass-dsl", "nvidia-cutlass-dsl-internal"])
def test_payload_record_without_initializer_can_identify_owner(monkeypatch, tmp_path, owner):
    versions = {"nvidia-cutlass-dsl": b"__version__ = '4.6.0'\n", "nvidia-cutlass-dsl-internal": b"__version__ = '0.3.0'\n"}
    recorded = {dist: {"_version.py": version} for dist, version in versions.items()}
    recorded["nvidia-cutlass-dsl-internal"]["__init__.py"] = _SHARED_INIT
    on_disk = {"__init__.py": _SHARED_INIT, "_version.py": versions[owner]}
    _assert_reports(_fake_dsl(monkeypatch, tmp_path, on_disk, recorded), owner)


@pytest.mark.parametrize("owner", ["nvidia-cutlass-dsl", "nvidia-cutlass-dsl-internal"])
def test_split_wheel_payload_record_identifies_loaded_distribution(monkeypatch, tmp_path, owner):
    versions = {"nvidia-cutlass-dsl": b"__version__ = '4.6.0'\n", "nvidia-cutlass-dsl-internal": b"__version__ = '0.3.0'\n"}
    recorded = {
        "nvidia-cutlass-dsl": {},
        "nvidia-cutlass-dsl-libs-base": {"__init__.py": _SHARED_INIT, "_version.py": versions["nvidia-cutlass-dsl"]},
        "nvidia-cutlass-dsl-internal": {"__init__.py": _SHARED_INIT, "_version.py": versions["nvidia-cutlass-dsl-internal"]},
    }
    on_disk = {"__init__.py": _SHARED_INIT, "_version.py": versions[owner]}
    _assert_reports(_fake_dsl(monkeypatch, tmp_path, on_disk, recorded), owner)


def test_mismatched_split_wheel_version_keeps_public_floor(monkeypatch, tmp_path):
    monkeypatch.setitem(_VERSIONS, "nvidia-cutlass-dsl-libs-base", "4.8.0")
    public = {"__init__.py": _SHARED_INIT, "_version.py": b"__version__ = '4.8.0'\n"}
    internal = {"__init__.py": _SHARED_INIT, "_version.py": b"__version__ = '0.3.0'\n"}
    recorded = {"nvidia-cutlass-dsl": {}, "nvidia-cutlass-dsl-libs-base": public, "nvidia-cutlass-dsl-internal": internal}
    _assert_reports(_fake_dsl(monkeypatch, tmp_path, internal, recorded), "nvidia-cutlass-dsl")


def test_conflicting_public_payload_records_keep_public_floor(monkeypatch, tmp_path):
    public = {"__init__.py": _SHARED_INIT, "_version.py": b"__version__ = '4.6.0'\n"}
    internal = {"__init__.py": _SHARED_INIT, "_version.py": b"__version__ = '0.3.0'\n"}
    payload = {"__init__.py": _SHARED_INIT, "_version.py": b"__version__ = 'different'\n"}
    recorded = {"nvidia-cutlass-dsl": public, "nvidia-cutlass-dsl-libs-base": payload, "nvidia-cutlass-dsl-internal": internal}
    _assert_reports(_fake_dsl(monkeypatch, tmp_path, internal, recorded), "nvidia-cutlass-dsl")
