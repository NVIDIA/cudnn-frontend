# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The compiled-plan cache's rules, without a GPU or the DSL: identity is the
whole manifest, an entry is only ever reused under its own embedded key,
anything doubtful is a miss, and the in-process memo in front of the files
hands one object per kernel per process."""

import json
import pathlib
import subprocess
import sys

import pytest

import cudnn
from cudnn.frost import compiled_cache as cc

pytestmark = pytest.mark.L0


@pytest.fixture(autouse=True)
def _fresh_memo():
    """Every test starts from an empty in-process memo: the fakes below compile under short
    literal keys, and an object memoised by one test must not be served to the next."""
    cc.clear_memo()
    yield
    cc.clear_memo()


@pytest.mark.cpu_only_test
def test_manifest_names_every_dependency_and_is_deterministic():
    m = cc.environment_manifest()
    for field in (
        "schema",
        "cudnn_frontend",
        "cudnn_source",
        "cutlass_dsl",
        "tvm_ffi",
        "cuda_driver",
        "device_name",
        "compute_capability",
        "sm_count",
        "l2_bytes",
        "pdl",
    ):
        assert field in m and isinstance(m[field], str) and m[field], field
    assert m["schema"] == cc._SCHEMA and m["cudnn_frontend"] == cudnn.__version__
    assert cc.environment_manifest() == m  # same process, same answer


@pytest.mark.cpu_only_test
def test_manifest_separates_the_pdl_opt_out(monkeypatch):
    """Kernel modules read the PDL opt-out when they load, so a kernel compiled under it must not serve a process without it."""
    from cudnn.frost.pdl import ENV_DISABLE

    from cudnn.frost import pdl

    monkeypatch.setattr(pdl, "_SEEN", set())
    monkeypatch.delenv(ENV_DISABLE, raising=False)
    on = cc.environment_manifest(portable=True)
    monkeypatch.setenv(ENV_DISABLE, "1")
    off = cc.environment_manifest(portable=True)
    assert (on["pdl"], off["pdl"]) == ("on", "off")
    assert {k: v for k, v in on.items() if k != "pdl"} == {k: v for k, v in off.items() if k != "pdl"}


@pytest.mark.cpu_only_test
def test_manifest_refuses_a_process_whose_pdl_reads_disagree(monkeypatch):
    """A kernel constant read the opt-out before it changed: this process holds objects of both policies, so its manifest is
    unknown and the persistent cache neither serves nor stores them."""
    from cudnn.frost import pdl

    monkeypatch.setattr(pdl, "_SEEN", set())
    monkeypatch.delenv(pdl.ENV_DISABLE, raising=False)
    assert pdl.graph_pdl_default()  # an import-time read
    monkeypatch.setenv(pdl.ENV_DISABLE, "1")
    assert cc.environment_manifest(portable=True)["pdl"] == "unknown"


def test_portable_manifest_keeps_only_what_every_object_depends_on(monkeypatch):
    """A portable entry survives another driver, part name, SM count or L2 of the same compute capability."""
    full, portable = cc.environment_manifest(), cc.environment_manifest(portable=True)
    assert portable["tier"] == "portable" and portable["host_arch"] not in ("", "unknown")
    for k in ("cuda_driver", "device_name", "sm_count", "l2_bytes"):
        assert k not in portable
    for k in ("schema", "cudnn_frontend", "cudnn_source", "cutlass_dsl", "tvm_ffi", "compute_capability"):
        assert portable[k] == full[k]
    from cudnn.frost import device as dev

    monkeypatch.setattr(dev, "multiprocessor_count", lambda d: 68)
    monkeypatch.setattr(dev, "device_name", lambda d: "another part")
    assert cc.environment_manifest(portable=True) == portable
    assert cc.environment_manifest() != full
    other_cc = (10, 0) if full["compute_capability"] == "9.0" else (9, 0)
    monkeypatch.setattr(dev, "compute_capability", lambda d: other_cc)
    assert cc.environment_manifest(portable=True) != portable


@pytest.mark.cpu_only_test
def test_entry_location_is_the_content_hash_of_manifest_and_key(tmp_path):
    m = {"schema": cc._SCHEMA, "cudnn_frontend": "1.30.0", "cutlass_dsl": "4.7.1"}
    a = cc._entry_dir(tmp_path, m, "k1")
    b = cc._entry_dir(tmp_path, m, "k2")
    c = cc._entry_dir(tmp_path, dict(m, cutlass_dsl="4.8.0"), "k1")
    assert a.parent == b.parent and a != b  # same environment, different kernels
    assert c.parent != a.parent  # a dependency moved: a different directory outright
    assert a.parts[-3] == cc._SCHEMA


@pytest.mark.cpu_only_test
def test_cache_dir_override_and_env(tmp_path, monkeypatch):
    monkeypatch.setenv(cc._ENV_DIR, str(tmp_path / "from_env"))
    assert cc.get_cache_dir() == tmp_path / "from_env"
    cc.set_cache_dir(tmp_path / "explicit")
    try:
        assert cc.get_cache_dir() == tmp_path / "explicit"
    finally:
        cc.set_cache_dir(None)
    assert cc.get_cache_dir() == tmp_path / "from_env"


@pytest.mark.cpu_only_test
def test_disabled_or_uncacheable_compiles_as_before(monkeypatch):
    import cutlass.cute as cute

    calls = []
    monkeypatch.setattr(cute, "compile", lambda fn, *a, **k: calls.append((fn, a, k)) or "compiled")
    cc.reset_stats()
    monkeypatch.setenv(cc._ENV_DISABLE, "1")
    assert cc.compile_cached(lambda: None, 1, cache_key="k", options="--enable-tvm-ffi") == "compiled"
    monkeypatch.delenv(cc._ENV_DISABLE)
    assert cc.compile_cached(lambda: None, 1, cache_key=None, options="--enable-tvm-ffi") == "compiled"  # no key: not cacheable
    assert cc.compile_cached(lambda: None, 1, cache_key="k", options="") == "compiled"  # no tvm-ffi: not exportable
    assert len(calls) == 3 and cc.stats()["bypassed"] == 3


@pytest.mark.cpu_only_test
def test_an_environment_that_cannot_identify_itself_persists_nothing(monkeypatch, tmp_path):
    import cutlass.cute as cute

    monkeypatch.setattr(cute, "compile", lambda fn, *a, **k: "compiled")
    monkeypatch.setattr(cc, "environment_manifest", lambda device=None: {"schema": cc._SCHEMA, "cudnn_frontend": "1.30.0", "cuda_driver": "unknown"})
    cc.set_cache_dir(tmp_path)
    try:
        cc.reset_stats()
        assert cc.compile_cached(lambda x: x, 1, cache_key="k", options="--enable-tvm-ffi") == "compiled"
    finally:
        cc.set_cache_dir(None)
    assert cc.stats()["bypassed"] == 1 and not list(tmp_path.rglob("*"))


@pytest.mark.cpu_only_test
def test_a_foreign_or_corrupt_entry_is_a_miss(tmp_path):
    cc.reset_stats()
    entry = tmp_path / "e"
    entry.mkdir()
    (entry / cc._OBJECT).write_bytes(b"not an object")
    (entry / cc._ENTRY).write_text(json.dumps({"schema": cc._SCHEMA, "key": "other", "symbol": "frost_gemm"}))
    assert cc._try_load(entry, "mine", "frost_gemm") is None  # embedded key differs
    (entry / cc._ENTRY).write_text("{not json")
    assert cc._try_load(entry, "mine", "frost_gemm") is None  # unreadable record
    (entry / cc._ENTRY).unlink()
    assert cc._try_load(entry, "mine", "frost_gemm") is None  # no record at all
    assert cc.stats()["invalid"] == 1  # only the key mismatch is worth a warning; the others are plain misses


@pytest.mark.cpu_only_test
def test_the_record_carries_the_in_process_calling_convention():
    """A kernel's runtime signature is its Python signature MINUS constexpr and
    env-stream parameters; the record must say what the DSL's wrapper said."""
    import inspect
    from collections import namedtuple

    Spec = namedtuple("Spec", "arg_names arg_defaults kwonly_names kwonly_defaults")

    class ExecutionArgs:  # what jit_executor exposes
        def get_kwargs_wrapper_spec(self, exclude=()):
            names = [n for n in ("q", "flag", "count", "tail") if n not in exclude]
            defaults = {"count": 0, "tail": None}
            return Spec(names, tuple(defaults[n] for n in names if n in defaults), [n for n in ("stream",) if n not in exclude], {})

    def in_process_wrapper(q, count=0, tail=None, *, stream):  # 'flag' was a Constexpr: gone at run time
        return None

    class Compiled:
        execution_args = ExecutionArgs()
        _kwargs_wrapper = staticmethod(in_process_wrapper)

    spec = cc._wrapper_spec_of(Compiled(), (1, True, 0, None), {})
    assert spec == {"arg_names": ["q", "count", "tail"], "arg_defaults": [0, None], "kwonly_names": ["stream"], "kwonly_defaults": {}}
    calls = []
    rebuilt = cc._rebuild_wrapper(lambda *a: calls.append(a), spec)
    rebuilt("Q", stream="S")
    rebuilt("Q", 7, tail="T", stream="S")
    assert calls == [("Q", 0, None, "S"), ("Q", 7, "T", "S")]  # defaults filled, kwargs placed, positional-only underneath
    assert list(inspect.signature(rebuilt).parameters) == ["q", "count", "tail", "stream"]

    # not reproducible exactly -> no record
    class NoWrapper:
        execution_args = ExecutionArgs()

    assert cc._wrapper_spec_of(NoWrapper(), (), {}) is None
    from dataclasses import dataclass

    @dataclass
    class Op:
        k: int = 1

    assert cc._wrapper_spec_of(Compiled(), (Op(),), {}) is None  # a dataclass argument goes through a hook the record cannot describe
    assert cc._rebuild_wrapper(lambda *a: None, None) is None  # an entry from before the record carried a spec is a miss


@pytest.mark.cpu_only_test
def test_constexpr_dataclasses_do_not_change_the_reloaded_runtime_abi():
    import inspect
    from dataclasses import dataclass
    from types import SimpleNamespace

    import cutlass
    from cutlass.base_dsl.jit_executor import ExecutionArgs

    @dataclass
    class Config:
        tile: int = 64

    def host(config: cutlass.Constexpr, x: int, *, stream: int):
        pass

    def runtime_wrapper(x, *, stream):
        pass

    execution_args = ExecutionArgs(inspect.signature(host), "host")
    if not hasattr(execution_args, "get_rectified_args_from_original_args"):
        pytest.skip("this DSL executor cannot identify constexpr dataclass arguments")
    compiled = SimpleNamespace(execution_args=execution_args, _kwargs_wrapper=runtime_wrapper)
    spec = cc._wrapper_spec_of(compiled, (Config(), 7), {"stream": 11, "options": "--enable-tvm-ffi"})
    assert spec == {"arg_names": ["x"], "arg_defaults": [], "kwonly_names": ["stream"], "kwonly_defaults": {}}
    calls = []
    reloaded = cc._rebuild_wrapper(lambda *args: calls.append(args), spec)
    reloaded(7, stream=11)
    assert calls == [(7, 11)]

    def runtime_host(config, x: int, *, stream: int):
        pass

    compiled.execution_args = ExecutionArgs(inspect.signature(runtime_host), "runtime_host")
    compiled._kwargs_wrapper = runtime_host
    assert cc._wrapper_spec_of(compiled, (Config(), 7), {"stream": 11}) is None


@pytest.mark.cpu_only_test
def test_template_key_joins_the_digest_with_plain_arguments_only():
    g = {"FROST_SOURCE_DIGEST": "abc123"}
    key = cc.template_key(g, {"b": 2, "qh": 8, "lse_stride": (1, 2, 3), "flag": True, "opt": None}, "compile")
    assert key.startswith("abc123|compile|") and "('b', 2)" in key and "('lse_stride', (1, 2, 3))" in key
    assert cc.template_key(g, {"qh": 8, "b": 2}, "compile") == cc.template_key(g, {"b": 2, "qh": 8}, "compile")  # order-free
    assert cc.template_key(g, {"b": 2}, "compile") != cc.template_key(g, {"b": 2}, "other")  # the function is named
    assert cc.template_key({}, {"b": 2}) is None  # no digest: the loader did not produce this module
    assert cc.template_key(g, {"b": 2, "device": object()}) is None  # a repr that need not survive a process

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class P:
        d: int = 128
        thd: bool = False

    assert "P(d=128, thd=False)" in cc.template_key(g, {"p": P()}, "compile")  # a params record of plain fields is plain
    assert cc.template_key(g, {"p": P(d=object())}, "compile") is None  # unless one of its fields is not
    import cutlass

    assert "cutlass" in cc.template_key(g, {"io_dtype": cutlass.BFloat16}, "compile")  # a dtype CLASS names itself


@pytest.mark.cpu_only_test
def test_the_loader_digests_the_file_and_the_params(tmp_path):
    from dataclasses import dataclass

    from cudnn.frost import template_loader

    @dataclass(frozen=True)
    class Params:
        causal: bool = False

    src = tmp_path / "tiny_template.py"
    src.write_text("CFG = FROST_TEMPLATE_PARAMS\n")
    a = template_loader.load_template(str(src), Params(False), tag="tiny")
    b = template_loader.load_template(str(src), Params(True), tag="tiny")
    assert a.FROST_SOURCE_DIGEST and len(a.FROST_SOURCE_DIGEST) == 16
    assert a.FROST_SOURCE_DIGEST != b.FROST_SOURCE_DIGEST  # the params are part of it
    assert template_loader.load_template(str(src), Params(False), tag="tiny") is a  # the module cache still keys on (path, params)
    src.write_text("CFG = FROST_TEMPLATE_PARAMS  # edited\n")
    c = template_loader.load_template(str(src), Params(None), tag="tiny")  # a new params value forces a re-read
    assert c.FROST_SOURCE_DIGEST not in (a.FROST_SOURCE_DIGEST, b.FROST_SOURCE_DIGEST)


@pytest.mark.cpu_only_test
def test_the_manifest_carries_the_source_tree_not_a_commit(tmp_path):
    """An edit anywhere in the package -- committed or not -- lands in another
    environment directory; a wheel hashes the same every process."""
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.py").write_text("y = 2\n")
    (tmp_path / "sub" / "__pycache__").mkdir()
    (tmp_path / "sub" / "__pycache__" / "b.cpython-312.pyc").write_bytes(b"ignored")
    before = cc.source_tree_digest(tmp_path)
    assert before == cc.source_tree_digest(tmp_path) and len(before) == 16
    (tmp_path / "sub" / "__pycache__" / "b.cpython-312.pyc").write_bytes(b"still ignored")
    assert cc.source_tree_digest(tmp_path) == before
    (tmp_path / "sub" / "b.py").write_text("y = 3\n")  # a shared helper edited, no version bump
    assert cc.source_tree_digest(tmp_path) != before
    import cudnn

    assert cc.environment_manifest()["cudnn_source"] == cc.source_tree_digest(pathlib.Path(cudnn.__file__).resolve().parent)


@pytest.mark.cpu_only_test
def test_the_source_digest_follows_a_linked_package_directory(tmp_path):
    """A subpackage linked in from a checkout -- a working tree inside an installed
    wheel -- is source: an edit there lands in another environment directory, and
    the linked tree hashes the same as a real copy."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "kernel.py").write_text("TILE = 64\n")
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "a.py").write_text("x = 1\n")
    (pkg / "linked").symlink_to(checkout, target_is_directory=True)
    (pkg / "linked_again").symlink_to(checkout, target_is_directory=True)  # not a cycle: hashed twice, like two copies
    (checkout / "loop").symlink_to(pkg, target_is_directory=True)  # a cycle: the walk must still end
    before = cc.source_tree_digest(pkg)
    (checkout / "kernel.py").write_text("TILE = 128\n")  # a kernel edited in the checkout, no version bump
    after = cc.source_tree_digest(pkg)
    assert after != before
    copy = tmp_path / "copy"
    (copy / "linked").mkdir(parents=True)
    (copy / "a.py").write_text("x = 1\n")
    (copy / "linked" / "kernel.py").write_text("TILE = 128\n")
    (copy / "linked_again").mkdir()
    (copy / "linked_again" / "kernel.py").write_text("TILE = 128\n")
    assert after == cc.source_tree_digest(copy)


@pytest.mark.cpu_only_test
def test_the_source_digest_matches_py_by_the_platforms_case_rule(tmp_path):
    """Where ``*.py`` matches without case (Windows), ``kernel.PY`` imports as
    source: the digest takes the same files ``rglob("*.py")`` takes."""
    (tmp_path / "kernel.PY").write_text("TILE = 64\n")
    before = cc.source_tree_digest(tmp_path)
    (tmp_path / "kernel.PY").write_text("TILE = 128\n")
    assert (cc.source_tree_digest(tmp_path) != before) == any(tmp_path.rglob("*.py"))


@pytest.mark.cpu_only_test
def test_prune_retires_dead_environments_oldest_first_and_keeps_the_current_one(tmp_path, monkeypatch):
    """Every edited checkout (and every CI commit) mints an environment that is
    never hit again; a persistent home would grow by hundreds of MB per commit.
    Whole environment directories go, dead schemas first, then oldest first,
    until the root fits; the current environment is never a candidate."""
    import os
    import time

    def env(schema, name, size, age_s, manifest=None):
        d = tmp_path / schema / (cc._digest(name) if len(name) != 24 else name)
        d.mkdir(parents=True)
        if manifest is None:
            manifest = json.dumps({"schema": schema, "cudnn_frontend": "1.30.0", "cutlass_dsl": "4.7.1"})
        if manifest:
            (d / cc._MANIFEST).write_text(manifest)
        e = d / "entry_x"
        e.mkdir()
        (e / cc._OBJECT).write_bytes(b"x" * size)
        (e / cc._ENTRY).write_text("{}")
        for f in d.rglob("*"):
            os.utime(f, (time.time() - age_s, time.time() - age_s))
        return d

    old = env(cc._SCHEMA, "old", 1000, 3000)
    mid = env(cc._SCHEMA, "mid", 1000, 2000)
    cur = env(cc._SCHEMA, "cur", 1000, 4000)  # the oldest by mtime, but this process's own
    dead = env("v0", "ancient", 100, 10)  # a dead schema goes first whatever its age
    # not ours, whatever the size or age: a caller's artifacts under a shared root, a directory without
    # our manifest, a schema-like directory with a foreign name -- never deleted, never counted
    foreign = tmp_path / "flashinfer" / "existing_artifact"
    foreign.mkdir(parents=True)
    (foreign / "caller_owned.bin").write_bytes(b"z" * 100_000)
    no_manifest = env(cc._SCHEMA, "half_written", 100_000, 9000, manifest="")
    odd_name = env(cc._SCHEMA, "x" * 24, 100_000, 9000)  # 24 chars but not a hex digest
    other_tool = env(cc._SCHEMA, "b" * 24, 100_000, 9000, manifest='{"producer": "another-tool"}')  # right shape, not our manifest
    empty_manifest = env(cc._SCHEMA, "c" * 24, 100_000, 9000, manifest="{}")
    wrong_schema = env(cc._SCHEMA, "d" * 24, 100_000, 9000, manifest=json.dumps({"schema": "v9", "cudnn_frontend": "1.30.0"}))
    corrupt = env(cc._SCHEMA, "e" * 24, 100_000, 9000, manifest="{not json")
    empty_version = env(cc._SCHEMA, "f" * 24, 100_000, 9000, manifest=json.dumps({"schema": cc._SCHEMA, "cudnn_frontend": ""}))
    cc.reset_stats()
    assert cc.prune(tmp_path, limit=0) == 0  # 0 = never prune
    assert cc.prune(tmp_path, limit=2500, keep=cur) == 2
    assert not dead.exists() and not old.exists() and mid.exists() and cur.exists()
    assert (foreign / "caller_owned.bin").exists() and no_manifest.exists() and odd_name.exists()
    assert other_tool.exists() and empty_manifest.exists() and wrong_schema.exists() and corrupt.exists() and empty_version.exists()
    assert cc.stats()["pruned"] == 2
    assert cc.prune(tmp_path, limit=2500, keep=cur) == 0  # under the cap: nothing to do
    # a symlink planted in the root is neither followed nor a deletion target
    outside = tmp_path.parent / f"{tmp_path.name}_outside"
    outside.mkdir()
    (outside / "victim").write_bytes(b"y" * 10_000)
    (tmp_path / cc._SCHEMA / "link").symlink_to(outside, target_is_directory=True)
    assert cc.prune(tmp_path, limit=1, keep=cur) == 1 and not mid.exists() and cur.exists()
    assert (outside / "victim").exists() and (tmp_path / cc._SCHEMA / "link").is_symlink()
    # a symlinked FILE inside an environment counts nothing: the target's size must not push a live environment out
    before = cc._dir_bytes_and_mtime(cur)[0]
    (cur / "entry_x" / "planted").symlink_to(outside / "victim")
    assert cc._dir_bytes_and_mtime(cur)[0] == before
    monkeypatch.setenv(cc._ENV_MAX_BYTES, "0")
    assert cc.max_bytes() == 0
    monkeypatch.setenv(cc._ENV_MAX_BYTES, "not-a-number")
    assert cc.max_bytes() == cc._DEFAULT_MAX_BYTES


# ---------------------------------------------------------------------------
# The in-process memo
# ---------------------------------------------------------------------------


def _fake_compile(monkeypatch, calls):
    """``cute.compile`` replaced by a counter that mints a fresh object per call."""
    import cutlass.cute as cute

    monkeypatch.setattr(cute, "compile", lambda fn, *a, **k: calls.append((fn, a, k)) or object())


@pytest.mark.cpu_only_test
def test_the_memo_hands_out_the_same_object_without_a_second_compile(monkeypatch):
    """A second compile of the same (cache_key, symbol, options) in one process returns the
    very object the first produced -- no trace, no compile -- with the on-disk cache OFF."""
    calls = []
    _fake_compile(monkeypatch, calls)
    monkeypatch.setenv(cc._ENV_DISABLE, "1")
    cc.reset_stats()
    first = cc.compile_cached(lambda: None, 1, cache_key="k", options="--enable-tvm-ffi")
    second = cc.compile_cached(lambda: None, 2, cache_key="k", options="--enable-tvm-ffi")
    assert second is first and len(calls) == 1
    assert cc.stats()["memo_hits"] == 1 and cc.stats()["bypassed"] == 1
    assert cc.memo_enabled()


@pytest.mark.cpu_only_test
def test_refuse_compiles_raises_on_every_compile_path_but_serves_the_memo(monkeypatch, tmp_path):
    calls = []
    _fake_compile(monkeypatch, calls)
    monkeypatch.setenv(cc._ENV_DISABLE, "1")
    memo = cc.compile_cached(lambda: None, cache_key="memo", options="--enable-tvm-ffi")
    with cc.refuse_compiles():
        assert cc.compile_cached(lambda: None, cache_key="memo", options="--enable-tvm-ffi") is memo
        for key, options in (("disabled", "--enable-tvm-ffi"), (None, "--enable-tvm-ffi"), ("k", "")):
            with pytest.raises(cc.CompileRefused):
                cc.compile_cached(lambda: None, cache_key=key, options=options)
        monkeypatch.delenv(cc._ENV_DISABLE)
        monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE", str(tmp_path))
        monkeypatch.setattr(cc, "environment_manifest", lambda device=None: {"schema": cc._SCHEMA, "cudnn_frontend": "1.30.0"})
        with pytest.raises(cc.CompileRefused):  # a miss on an enabled on-disk cache
            cc.compile_cached(lambda: None, cache_key="miss", options="--enable-tvm-ffi")
    assert len(calls) == 1
    assert cc.compile_cached(lambda: None, cache_key="after", options="") is not None and len(calls) == 2


@pytest.mark.cpu_only_test
def test_the_memo_sits_in_front_of_an_enabled_on_disk_cache(monkeypatch, tmp_path):
    """With the files ON, the second call never reaches them."""
    calls, loads = [], []
    _fake_compile(monkeypatch, calls)  # the fake object has no export_to_c: a miss stores nothing and returns it
    monkeypatch.setattr(cc, "environment_manifest", lambda device=None: {"schema": cc._SCHEMA, "cudnn_frontend": "1.30.0", "cutlass_dsl": "4.8.0"})
    monkeypatch.setattr(cc, "_try_load", lambda entry, key, symbol: loads.append(entry) or None)
    monkeypatch.delenv(cc._ENV_DISABLE, raising=False)
    cc.set_cache_dir(tmp_path)
    try:
        cc.reset_stats()
        first = cc.compile_cached(lambda: None, 1, cache_key="k", options="--enable-tvm-ffi")
        loads_after_first = len(loads)
        assert loads_after_first > 0
        second = cc.compile_cached(lambda: None, 1, cache_key="k", options="--enable-tvm-ffi")
    finally:
        cc.set_cache_dir(None)
    assert second is first and len(calls) == 1 and len(loads) == loads_after_first
    assert cc.stats()["misses"] == 1 and cc.stats()["hits"] == 0 and cc.stats()["memo_hits"] == 1


@pytest.mark.cpu_only_test
def test_the_memo_keys_on_cache_key_symbol_and_options(monkeypatch):
    calls = []
    _fake_compile(monkeypatch, calls)
    monkeypatch.setenv(cc._ENV_DISABLE, "1")
    cc.reset_stats()
    f = lambda: None  # noqa: E731
    cc.compile_cached(f, cache_key="k", options="--enable-tvm-ffi")
    cc.compile_cached(f, cache_key="k2", options="--enable-tvm-ffi")  # another kernel
    cc.compile_cached(f, cache_key="k", symbol="other", options="--enable-tvm-ffi")  # another exported symbol
    cc.compile_cached(f, cache_key="k", options="--enable-tvm-ffi --opt-level 1")  # other compile options
    cc.compile_cached(f, cache_key="k", options="")  # the options are part of the key even without tvm-ffi
    assert len(calls) == 5 and cc.stats()["memo_hits"] == 0 and len(cc._MEMO) == 5
    cc.compile_cached(f, cache_key="k", options="")  # memoised too: the memo needs no exportable object
    assert len(calls) == 5 and cc.stats()["memo_hits"] == 1


@pytest.mark.cpu_only_test
def test_the_memo_keys_on_the_device_a_build_targets(monkeypatch):
    """A compiled object bakes device-derived constants (SM count, L2, SMEM budget): a build
    scoped to another device is another kernel, exactly as the manifest names the device."""
    from cudnn.frost import device as frost_device

    calls = []
    _fake_compile(monkeypatch, calls)
    monkeypatch.setenv(cc._ENV_DISABLE, "1")
    monkeypatch.setattr(frost_device, "ambient_device", lambda: 0)  # the live device stays 0 throughout
    with frost_device.build_device(0):
        a = cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")
    with frost_device.build_device(1):
        b = cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")
    assert b is not a and len(calls) == 2
    with frost_device.build_device(0):
        assert cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi") is a
    assert len(calls) == 2 and {k[:2] for k in cc._MEMO} == {(0, 0), (1, 0)}


@pytest.mark.cpu_only_test
def test_the_memo_keys_on_the_live_device_as_well_as_the_one_a_build_targets(monkeypatch):
    """A ``build_device(1)`` scope entered while device 0 is the live CUDA device bakes device-1
    constants into an object created under context 0 (where an engine that does not switch
    device at execute launches it); the same build issued under device 1 is another object, as
    a per-build compile always made it. One object per (target, live) pair, never per target."""
    from cudnn.frost import device as frost_device

    calls = []
    _fake_compile(monkeypatch, calls)
    monkeypatch.setenv(cc._ENV_DISABLE, "1")
    cc.reset_stats()
    live = {"device": 0}
    monkeypatch.setattr(frost_device, "ambient_device", lambda: live["device"])
    with frost_device.build_device(1):
        a = cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")  # for device 1, issued under 0
    live["device"] = 1
    with frost_device.build_device(1):
        b = cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")  # for device 1, issued under 1
    assert b is not a and len(calls) == 2
    assert {k[:2] for k in cc._MEMO} == {(1, 0), (1, 1)}
    # an unscoped build targets the live device: issued under 1 it is the (1, 1) object ...
    assert cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi") is b and len(calls) == 2
    live["device"] = 0
    with frost_device.build_device(1):
        assert cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi") is a
    # ... and issued under 0 it is a third object, (0, 0): nothing bakes device-0 constants yet
    c = cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")
    assert c is not a and c is not b and len(calls) == 3
    assert {k[:2] for k in cc._MEMO} == {(1, 0), (1, 1), (0, 0)} and cc.stats()["memo_hits"] == 2


@pytest.mark.cpu_only_test
def test_a_kernel_without_a_key_is_never_memoised(monkeypatch):
    calls = []
    _fake_compile(monkeypatch, calls)
    cc.reset_stats()
    a = cc.compile_cached(lambda: None, cache_key=None, options="--enable-tvm-ffi")
    b = cc.compile_cached(lambda: None, cache_key=None, options="--enable-tvm-ffi")
    assert b is not a and len(calls) == 2 and not cc._MEMO
    assert cc.stats()["bypassed"] == 2 and cc.stats()["memo_hits"] == 0


@pytest.mark.cpu_only_test
def test_the_memo_switch_turns_it_off(monkeypatch):
    calls = []
    _fake_compile(monkeypatch, calls)
    monkeypatch.setenv(cc._ENV_DISABLE, "1")
    monkeypatch.setenv(cc._ENV_MEMO, "0")
    assert not cc.memo_enabled()
    cc.reset_stats()
    a = cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")
    b = cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")
    assert b is not a and len(calls) == 2 and not cc._MEMO and cc.stats()["memo_hits"] == 0
    for value in ("false", "no", " OFF "):
        monkeypatch.setenv(cc._ENV_MEMO, value)
        assert not cc.memo_enabled(), value
    for value in ("1", "true", "yes", "on", ""):
        monkeypatch.setenv(cc._ENV_MEMO, value)
        assert cc.memo_enabled(), value
    monkeypatch.delenv(cc._ENV_MEMO)
    assert cc.memo_enabled()  # the default is on
    c = cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")
    assert c is cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi") and len(calls) == 3


@pytest.mark.cpu_only_test
def test_a_failed_compile_is_not_memoised(monkeypatch):
    import cutlass.cute as cute

    attempts = []

    def flaky(fn, *a, **k):
        attempts.append(fn)
        if len(attempts) == 1:
            raise RuntimeError("ptxas died")
        return object()

    monkeypatch.setattr(cute, "compile", flaky)
    monkeypatch.setenv(cc._ENV_DISABLE, "1")
    with pytest.raises(RuntimeError, match="ptxas died"):
        cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")
    assert not cc._MEMO
    obj = cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")
    assert len(attempts) == 2 and cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi") is obj and len(attempts) == 2


@pytest.mark.cpu_only_test
def test_clear_memo_forgets_without_invalidating_what_callers_hold(monkeypatch):
    calls = []
    _fake_compile(monkeypatch, calls)
    monkeypatch.setenv(cc._ENV_DISABLE, "1")
    a = cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")
    cc.clear_memo()
    assert not cc._MEMO
    b = cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")
    assert b is not a and len(calls) == 2  # a is still the object its caller holds; b is the memo's from now on
    assert cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi") is b


@pytest.mark.cpu_only_test
def test_the_memo_is_safe_under_concurrent_compiles(monkeypatch):
    """Threads racing on an empty slot may each compile once, but every one of them leaves
    with the one object the memo kept, and the memo holds exactly one object per key."""
    import threading
    import time

    import cutlass.cute as cute

    compiles = []

    def slow_compile(fn, *a, **k):
        time.sleep(0.01)  # long enough for the racers to overlap
        compiles.append(fn)
        return object()

    monkeypatch.setattr(cute, "compile", slow_compile)
    monkeypatch.setenv(cc._ENV_DISABLE, "1")
    keys = ["ka", "kb", "kc"]
    results = {key: [] for key in keys}
    errors = []
    n_threads = 12
    barrier = threading.Barrier(n_threads)

    def worker(key):
        try:
            barrier.wait(timeout=30)
            for _ in range(5):
                results[key].append(cc.compile_cached(lambda: None, cache_key=key, options="--enable-tvm-ffi"))
        except Exception as exc:  # noqa: BLE001 -- reported below, never swallowed
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(keys[i % len(keys)],)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors and not any(t.is_alive() for t in threads)
    for key in keys:
        assert len(results[key]) == 5 * (n_threads // len(keys)) and len({id(obj) for obj in results[key]}) == 1, key
    assert len(cc._MEMO) == len(keys) and len(compiles) >= len(keys)
    assert cc.stats()["memo_hits"] >= 5 * n_threads - len(compiles)


def _fake_entry(root, manifest, key="k|kernel|--enable-tvm-ffi"):
    entry = cc._entry_dir(root, manifest, key)
    entry.mkdir(parents=True)
    (entry.parent / cc._MANIFEST).write_text(json.dumps(manifest))
    cc._write_atomic(cc._object_path(entry, []), b"\x7fELF object")
    (entry / cc._ENTRY).write_text(json.dumps({"schema": cc._SCHEMA, "key": "k", "symbol": "kernel", "wrapper": {}, "host_cpu": []}))
    return entry


def _loaded_from(entry):
    """A stand-in for a kernel reloaded from ``entry``."""
    return type("Loaded", (), {"_compiled_cache_entry": str(entry)})()


@pytest.mark.cpu_only_test
def test_a_reloaded_kernel_names_the_kernels_it_launches(tmp_path, monkeypatch):
    """The launch-facts symbols of a compiled host function survive the disk round trip, in launch order."""
    import cutlass

    from cudnn.frost.launch_facts import kernel_symbols

    class Compiled:
        kernel_info = {"second_kernel": object(), "first_kernel": object()}

        def export_to_c(self, path, function_name):
            pathlib.Path(path).write_bytes(b"\x7fELF object")

    manifest = {"schema": cc._SCHEMA, "cudnn_frontend": "1.0"}
    entry = cc._entry_dir(tmp_path, manifest, "k|kernel|--enable-tvm-ffi")
    spec = {"arg_names": ["a"], "arg_defaults": [], "kwonly_names": [], "kwonly_defaults": {}}
    cc._export(entry, Compiled(), "k", "kernel", manifest, spec)
    monkeypatch.setattr(cutlass.runtime, "load_module", lambda path, enable_tvm_ffi: type("Module", (), {"kernel": staticmethod(lambda a: a)}))
    reloaded = cc._try_load(entry, "k", "kernel")
    assert kernel_symbols([reloaded], "test") == ("second_kernel", "first_kernel")


@pytest.mark.cpu_only_test
def test_cpu_features_are_the_instruction_set_extensions():
    x86 = "processor\t: 0\nmodel name\t: X\nflags\t\t: fpu sse4_2 avx512f avx2 constant_tsc ibrs\n\nprocessor\t: 1\nflags\t\t: amx_tile\n"
    assert cc._parse_cpu_features(x86) == ("avx2", "avx512f", "sse4_2")
    assert cc._parse_cpu_features("processor\t: 0\nFeatures\t: fp asimd sve\n") == ("asimd", "fp", "sve")
    assert cc._parse_cpu_features("") == ()


@pytest.mark.cpu_only_test
def test_an_entry_built_for_a_newer_cpu_is_a_miss_and_is_replaced(tmp_path, monkeypatch):
    """Hosts sharing a cache directory (a cluster's home directories) converge on an object all of them can execute."""
    import cutlass

    class Compiled:
        def __init__(self, code):
            self.code = code

        def export_to_c(self, path, function_name):
            pathlib.Path(path).write_bytes(self.code)

    manifest = {"schema": cc._SCHEMA, "cudnn_frontend": "1.0", "tier": "portable"}
    entry = cc._entry_dir(tmp_path, manifest, "k|kernel|--enable-tvm-ffi")
    spec = {"arg_names": ["a"], "arg_defaults": [], "kwonly_names": [], "kwonly_defaults": {}}
    monkeypatch.setattr(cutlass.runtime, "load_module", lambda path, enable_tvm_ffi: type("Module", (), {"kernel": staticmethod(lambda a: a)}))
    on_host = lambda *features: monkeypatch.setattr(cc, "_HOST_CPU_FEATURES", features)

    on_host("avx2", "avx512f")
    cc._export(entry, Compiled(b"avx512"), "k", "kernel", manifest, spec)
    assert cc._try_load(entry, "k", "kernel") is not None
    bundle = cc.read_entry(entry)

    on_host("avx2")
    cc.reset_stats()
    assert cc._try_load(entry, "k", "kernel") is None and cc.stats()["foreign_host"] == 1
    monkeypatch.setattr(cc, "environment_manifest", lambda device=None, portable=False: dict(manifest))
    cc.set_cache_dir(tmp_path / "seeded")
    try:
        assert not cc.seed_entry(*bundle) and cc.stats()["seed_rejected"] == 1
    finally:
        cc.set_cache_dir(None)
    cc._export(entry, Compiled(b"avx2"), "k", "kernel", manifest, spec)
    assert cc._try_load(entry, "k", "kernel") is not None

    on_host("avx2", "avx512f")
    loaded = cc._try_load(entry, "k", "kernel")
    assert pathlib.Path(loaded._compiled_cache_object).read_bytes() == b"avx2"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("reader", ["load", "read_entry"])
def test_an_entry_replaced_after_its_record_was_read_still_pairs_the_object(tmp_path, monkeypatch, reader):
    """Another host replaces the entry between the reader's two file reads: the reader must get the object its record describes."""
    import cutlass

    class Compiled:
        def __init__(self, code):
            self.code = code

        def export_to_c(self, path, function_name):
            pathlib.Path(path).write_bytes(self.code)

    def export(code, *features):
        with monkeypatch.context() as other_host:
            other_host.setattr(cc, "_HOST_CPU_FEATURES", features)
            cc._export(entry, Compiled(code), "k", "kernel", manifest, spec)

    manifest = {"schema": cc._SCHEMA, "cudnn_frontend": "1.0", "tier": "portable"}
    entry = cc._entry_dir(tmp_path, manifest, "k|kernel|--enable-tvm-ffi")
    spec = {"arg_names": ["a"], "arg_defaults": [], "kwonly_names": [], "kwonly_defaults": {}}
    opened = []

    def load_module(path, enable_tvm_ffi):
        opened.append(pathlib.Path(path).read_bytes())
        return type("Module", (), {"kernel": staticmethod(lambda a: a)})

    monkeypatch.setattr(cutlass.runtime, "load_module", load_module)
    monkeypatch.setattr(cc, "_HOST_CPU_FEATURES", ("avx2",))
    export(b"avx2", "avx2")
    read_json = cc._read_json

    def read_then_replace(path):
        record = read_json(path)
        if path.name == cc._ENTRY:
            export(b"sve", "sve")
        return record

    monkeypatch.setattr(cc, "_read_json", read_then_replace)
    if reader == "load":
        assert cc._try_load(entry, "k", "kernel") is not None and opened == [b"avx2"]
    else:
        description, data = cc.read_entry(entry)
        assert description["record"]["host_cpu"] == ["avx2"] and data == b"avx2"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("host_cpu", [None, "avx2", [["avx2"]], [{}], [1]], ids=["missing", "string", "nested", "dict", "number"])
def test_a_malformed_cpu_record_is_a_miss(tmp_path, monkeypatch, host_cpu):
    manifest = {"schema": cc._SCHEMA, "cudnn_frontend": "1.0"}
    monkeypatch.setattr(cc, "environment_manifest", lambda device=None: dict(manifest))
    entry = _fake_entry(tmp_path / "producer", manifest)
    description, data = cc.read_entry(entry)
    record = dict(description["record"], host_cpu=host_cpu)
    (entry / cc._ENTRY).write_text(json.dumps(record))
    assert cc._try_load(entry, "k", "kernel") is None and cc.read_entry(entry) is None
    cc.set_cache_dir(tmp_path / "consumer")
    try:
        assert not cc.seed_entry(dict(description, record=record), data)
    finally:
        cc.set_cache_dir(None)


@pytest.mark.cpu_only_test
def test_a_key_requested_under_both_tiers_is_persisted_and_recorded_under_each(tmp_path, monkeypatch):
    """The memo is per tier: a kernel first compiled environment-keyed and then requested portable reaches the portable
    directory too, so a plan recorded under each tier carries an entry."""
    manifests = {
        False: {"schema": cc._SCHEMA, "cudnn_frontend": "1.0", "sm_count": "148"},
        True: {"schema": cc._SCHEMA, "cudnn_frontend": "1.0", "tier": "portable"},
    }
    monkeypatch.setattr(cc, "environment_manifest", lambda device=None, portable=False: dict(manifests[portable]))
    tiers = []

    def persistent(fn, args, kwargs, *, cache_key, symbol, options, portable=False):
        tiers.append(portable)
        return _loaded_from(_fake_entry(tmp_path, manifests[portable]))

    monkeypatch.setattr(cc, "_compile_persistent", persistent)
    monkeypatch.setattr(cc, "memo_enabled", lambda: True)
    cc.set_cache_dir(tmp_path)
    try:
        with cc.record_entries() as environment_keyed:
            first = cc.compile_cached(lambda: None, cache_key="k", symbol="kernel", options="--enable-tvm-ffi")
        with cc.record_entries() as portable:
            second = cc.compile_cached(lambda: None, cache_key="k", symbol="kernel", options="--enable-tvm-ffi", portable=True)
        assert tiers == [False, True] and first is not second
        assert len(environment_keyed) == 1 and len(portable) == 1 and environment_keyed != portable
        assert cc.compile_cached(lambda: None, cache_key="k", symbol="kernel", options="--enable-tvm-ffi", portable=True) is second
    finally:
        cc.set_cache_dir(None)


@pytest.mark.cpu_only_test
def test_seed_installs_an_entry_only_under_an_identical_environment(tmp_path, monkeypatch):
    manifest = {"schema": cc._SCHEMA, "cudnn_frontend": "1.0", "cuda_driver": "13020"}
    monkeypatch.setattr(cc, "environment_manifest", lambda device=None: dict(manifest))
    description, data = cc.read_entry(_fake_entry(tmp_path / "producer", manifest))
    assert description["environment"] == manifest and data == b"\x7fELF object"
    cc.reset_stats()

    cc.set_cache_dir(tmp_path / "foreign")
    try:
        assert not cc.seed_entry(dict(description, environment=dict(manifest, cuda_driver="12090")), data)
        assert not cc.seed_entry(dict(description, entry="../escape"), data)
        assert cc.stats()["seed_rejected"] == 2 and not list((tmp_path / "foreign").rglob("*"))

        cc.set_cache_dir(tmp_path / "consumer")
        assert cc.seed_entry(description, data) and cc.stats()["seeded"] == 1
        seeded = cc._entry_dir(tmp_path / "consumer", manifest, "k|kernel|--enable-tvm-ffi")
        assert cc._object_path(seeded, []).read_bytes() == data
        assert json.loads((seeded / cc._ENTRY).read_text()) == description["record"]
        assert cc.seed_entry(description, data) and cc.stats()["seeded"] == 1  # already present: not rewritten
    finally:
        cc.set_cache_dir(None)


@pytest.mark.cpu_only_test
def test_record_entries_collects_only_persisted_entries(tmp_path):
    entry = _fake_entry(tmp_path, {"schema": cc._SCHEMA, "cudnn_frontend": "1.0"})
    with cc.record_entries() as outer:
        cc._record(_loaded_from(entry))
        cc._record(_loaded_from(tmp_path / "absent"))
        cc._record(object())  # compiled in process: never persisted
        with cc.record_entries() as inner:
            cc._record(_loaded_from(entry))
        cc._record(_loaded_from(entry))
    assert outer == [entry] and inner == [entry]
    cc._record(_loaded_from(entry))  # outside any block: a no-op


@pytest.mark.cpu_only_test
def test_manifest_separates_bound_compiler_and_arch_override(monkeypatch, tmp_path):
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: (13, 4))
    monkeypatch.delenv("CUTE_DSL_ARCH", raising=False)
    native = cc.environment_manifest()
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: (12, 9))
    cu12 = cc.environment_manifest()
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: (13, 4))
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_100f")
    forced = cc.environment_manifest()
    entries = [cc._entry_dir(tmp_path, m, "same-kernel") for m in (native, cu12, forced)]
    assert len(set(entries)) == 3


@pytest.mark.cpu_only_test
def test_early_memo_lookup_preserves_scoped_and_live_device(monkeypatch):
    from cudnn.frost import device

    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "1")
    monkeypatch.setattr(cc, "_compile_persistent", lambda *a, **k: object())
    monkeypatch.setattr(device, "ambient_device", lambda: 1)
    args = ("scoped-kernel", "kernel", "--enable-tvm-ffi")
    with device.build_device(0):
        compiled = cc.compile_cached(lambda: None, cache_key=args[0], options=args[2])
        assert cc._lookup_memo(*args, device_index=1)[1] is compiled
        assert cc._lookup_memo(*args, device_index=0)[1] is None
        assert cc._lookup_memo(*args, portable=True, device_index=1)[1] is None
        with monkeypatch.context() as env:
            env.setenv("CUTE_DSL_ARCH", "another-target")
            assert cc._lookup_memo(*args, device_index=1)[1] is None
    assert cc._lookup_memo(*args, device_index=1)[1] is None


@pytest.mark.cpu_only_test
def test_in_process_memo_separates_forced_architecture(monkeypatch):
    monkeypatch.setattr(cc, "_compile_persistent", lambda *a, **k: object())
    monkeypatch.setattr(cc, "_record", lambda *a, **k: None)
    monkeypatch.setattr(cc, "_memo_device", lambda: (0, 0))
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_100a")
    native = cc.compile_cached(lambda: None, cache_key="arch-test")
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_100f")
    family = cc.compile_cached(lambda: None, cache_key="arch-test")
    assert family is not native
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_100a")
    assert cc.compile_cached(lambda: None, cache_key="arch-test") is native


@pytest.mark.cpu_only_test
def test_a_rejected_bundle_entry_is_reported_once_naming_the_difference(tmp_path, monkeypatch, caplog):
    """A bundle built under another frontend misses every kernel; the process says so once, naming the field."""
    manifest = {"schema": cc._SCHEMA, "cudnn_frontend": "1.0", "cuda_driver": "13020"}
    monkeypatch.setattr(cc, "environment_manifest", lambda device=None, portable=False: dict(manifest))
    monkeypatch.setattr(cc, "_warned_foreign_environment", False)
    description, data = cc.read_entry(_fake_entry(tmp_path / "producer", dict(manifest, cudnn_frontend="0.9")))
    other_part = cc.read_entry(_fake_entry(tmp_path / "other_part", dict(manifest, compute_capability="9.0")))
    cc.set_cache_dir(tmp_path / "consumer")
    try:
        with caplog.at_level("WARNING", logger=cc._LOG.name):
            assert not cc.seed_entry(*other_part)  # a bundle for another part is no reason to warn
            assert not cc.seed_entry(description, data)
            assert not cc.seed_entry(description, data)
    finally:
        cc.set_cache_dir(None)
    warnings = [r.getMessage() for r in caplog.records]
    assert len(warnings) == 1 and "cudnn_frontend '0.9' here '1.0'" in warnings[0]


@pytest.mark.cpu_only_test
def test_a_miss_beside_another_environment_of_this_part_is_reported_once(tmp_path, monkeypatch, caplog):
    """Entries of this part under an older stack cannot load: the first miss names why, later misses stay quiet, and
    entries of another part are no reason to warn."""
    manifest = {"schema": cc._SCHEMA, "cudnn_frontend": "1.0", "compute_capability": "10.0", "device_name": "B200"}
    monkeypatch.setattr(cc, "environment_manifest", lambda device=None, portable=False: dict(manifest))
    monkeypatch.setattr(cc, "_warned_foreign_environment", False)
    _fake_compile(monkeypatch, [])
    _fake_entry(tmp_path, dict(manifest, compute_capability="9.0", device_name="H100"))
    cc.set_cache_dir(tmp_path)
    try:
        with caplog.at_level("WARNING", logger=cc._LOG.name):
            cc.compile_cached(lambda: None, cache_key="a", options="--enable-tvm-ffi")
            assert not caplog.records
            _fake_entry(tmp_path, dict(manifest, cudnn_frontend="0.9"))
            cc.compile_cached(lambda: None, cache_key="b", options="--enable-tvm-ffi")
            cc.compile_cached(lambda: None, cache_key="c", options="--enable-tvm-ffi")
    finally:
        cc.set_cache_dir(None)
    warnings = [r.getMessage() for r in caplog.records]
    assert len(warnings) == 1 and "cudnn_frontend '0.9' here '1.0'" in warnings[0]


@pytest.mark.cpu_only_test
def test_an_environment_pruned_during_the_scan_does_not_fail_the_compile(tmp_path, monkeypatch):
    """Another process may prune a foreign environment directory between the listing and its stat: the compile still runs."""
    import shutil

    manifest = {"schema": cc._SCHEMA, "cudnn_frontend": "1.0", "compute_capability": "10.0", "device_name": "B200"}
    monkeypatch.setattr(cc, "environment_manifest", lambda device=None, portable=False: dict(manifest))
    monkeypatch.setattr(cc, "_warned_foreign_environment", False)
    calls = []
    _fake_compile(monkeypatch, calls)
    _fake_entry(tmp_path, dict(manifest, cudnn_frontend="0.9"))
    read_json = cc._read_json

    def read_then_prune(path):
        value = read_json(path)
        if path.name == cc._MANIFEST and value != manifest:
            shutil.rmtree(path.parent)
        return value

    monkeypatch.setattr(cc, "_read_json", read_then_prune)
    cc.set_cache_dir(tmp_path)
    try:
        cc.compile_cached(lambda: None, cache_key="a", options="--enable-tvm-ffi")
    finally:
        cc.set_cache_dir(None)
    assert len(calls) == 1


@pytest.mark.cpu_only_test
def test_a_lookup_root_serves_a_miss_without_copying_or_compiling(tmp_path, monkeypatch):
    """A read-only bundle directory answers a cache miss in place: nothing compiles and nothing lands in the cache."""
    manifest = {"schema": cc._SCHEMA, "cudnn_frontend": "1.0"}
    monkeypatch.setattr(cc, "environment_manifest", lambda device=None, portable=False: dict(manifest))
    monkeypatch.setattr(cc, "_LOOKUP_ROOTS", ())
    calls = []
    _fake_compile(monkeypatch, calls)
    bundle, cache = tmp_path / "bundle", tmp_path / "cache"
    monkeypatch.setattr(cc, "_try_load", lambda entry, key, symbol: "bundled" if bundle in entry.parents and key == "k" else None)
    cc.set_cache_dir(cache)
    try:
        cc.reset_stats()
        cc.add_lookup_root(bundle)
        cc.add_lookup_root(bundle)
        assert cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi") == "bundled"
        assert calls == [] and cc.stats()["lookup_hits"] == 1 and len(cc._LOOKUP_ROOTS) == 1
        assert not cache.exists() or not any(p.is_file() for p in cache.rglob("*"))
        assert cc.compile_cached(lambda: None, cache_key="other", options="--enable-tvm-ffi", symbol="s") is not None
        assert len(calls) == 1  # a key the bundle lacks still compiles
    finally:
        cc.set_cache_dir(None)


@pytest.mark.cpu_only_test
def test_record_entries_names_the_lookup_root_entry_it_loaded(tmp_path, monkeypatch):
    """A kernel served from a lookup root is recorded at the bundle's entry, so a serialized plan carries it, even when
    the cache root holds a file for the same key that failed to load."""
    manifest = {"schema": cc._SCHEMA, "cudnn_frontend": "1.0"}
    monkeypatch.setattr(cc, "environment_manifest", lambda device=None, portable=False: dict(manifest))
    monkeypatch.setattr(cc, "_LOOKUP_ROOTS", ())
    monkeypatch.setattr(cc, "memo_enabled", lambda: False)
    bundle, cache = tmp_path / "bundle", tmp_path / "cache"
    _fake_entry(cache, manifest)  # present on disk, rejected by the load below
    served = _fake_entry(bundle, manifest)
    monkeypatch.setattr(cc, "_try_load", lambda e, key, symbol: _loaded_from(e) if e == served else None)
    cc.set_cache_dir(cache)
    try:
        cc.add_lookup_root(bundle)
        with cc.record_entries() as used:
            assert cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")._compiled_cache_entry == str(served)
        assert used == [served]
    finally:
        cc.set_cache_dir(None)


@pytest.mark.cpu_only_test
def test_compiles_declare_the_divmod_semantics_the_kernels_are_written_for(monkeypatch):
    """Where the DSL offers the choice, every compile states C-truncating ``%`` / ``//`` (the DSL's legacy behaviour) unless
    the caller chose; a DSL without the option gets the caller's options unchanged."""
    calls = []
    _fake_compile(monkeypatch, calls)
    monkeypatch.setenv(cc._ENV_DISABLE, "1")
    monkeypatch.setattr(cc, "_dsl_has_divmod_semantics", lambda: True)
    cc.compile_cached(lambda: None, cache_key="a", options="--enable-tvm-ffi")
    cc.compile_cached(lambda: None, cache_key=None)
    cc.compile_cached(lambda: None, cache_key="b", options="--enable-tvm-ffi --divmod-semantics=python")
    monkeypatch.setattr(cc, "_dsl_has_divmod_semantics", lambda: False)
    cc.compile_cached(lambda: None, cache_key="c", options="--enable-tvm-ffi")
    assert [k.get("options") for _, _, k in calls] == [
        "--enable-tvm-ffi --divmod-semantics=legacy",
        "--divmod-semantics=legacy",
        "--enable-tvm-ffi --divmod-semantics=python",
        "--enable-tvm-ffi",
    ]


def test_a_frost_compile_prints_no_divmod_migration_notice(capfd):
    """Signed ``%`` in a kernel compiled through the cache prints nothing (the DSL writes the notice to stderr directly)."""
    import cutlass
    import cutlass.cute as cute

    if not cc._dsl_has_divmod_semantics():
        pytest.skip("not a public CuTe DSL wheel with the divmod-semantics option")

    @cute.jit
    def signed_mod(a: cutlass.Int32, b: cutlass.Int32):
        cute.printf("%d", a % b)

    cc.compile_cached(signed_mod, cutlass.Int32(7), cutlass.Int32(3), cache_key=None)
    assert "DivmodMigration" not in capfd.readouterr().err


@pytest.mark.cpu_only_test
def test_graph_cache_releases_its_graphs_when_the_interpreter_exits(tmp_path):
    """Cached graphs hold binding objects; one still alive at teardown is reported by the bindings as a leak on every
    normal exit, so the cache lets go of them first -- even when the caching function itself outlives teardown."""
    script = tmp_path / "child.py"
    script.write_text(
        "import atexit, builtins, weakref\n"
        "refs = []\n"
        "atexit.register(lambda: print('released' if refs[0]() is None else 'held'))\n"  # registered first: runs last
        "import cudnn\n"
        "class Built: pass\n"
        "@cudnn.graph_cache(key_fn=lambda: 0)\n"
        "def build(): return Built()\n"
        "refs.append(weakref.ref(build()))\n"
        "builtins._kept_until_teardown = build\n"
    )
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True).stdout
    assert out.strip().splitlines()[-1] == "released"
