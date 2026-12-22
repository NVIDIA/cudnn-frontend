# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM120 NVFP4 batch-invariant GEMM compile, PTX and SASS invariants (CPU-only).

Compiles ``_Gemm120`` in a fresh subprocess pinned to ``sm_120a`` and pins
presence, absence and ordering only: the Rule 11 release dependence in PTX,
the consumer mainloop load-to-arrive order in SASS, PDL wait/trigger placement,
and compile-cache key separation and reuse.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

_ARCH = "sm_120a"
_TIMEOUT_S = 900

_CONSTANT_PARITY_RE = re.compile(r"mbarrier\.try_wait\.parity\.shared(?:::[a-z]+)?\.b64\s+\S+,\s*\[[^\]]+\],\s*[01]\s*,")
_SASS_RE = re.compile(r"\b(IADD3|IADD|IMAD|LOP3\.LUT|LDSM\.16\.M88\.4|LDS\.128|SYNCS\.ARRIVE\.TRANS64|FENCE\.VIEW\.ASYNC\.S)\b")
_ARITHMETIC = frozenset(("IADD3", "IADD", "IMAD"))
_ASYNC_PROXY_FENCE_PTX = "fence.proxy.async.shared"
_ASYNC_PROXY_FENCE_SASS = "FENCE.VIEW.ASYNC.S"

_PROBE_SRC = """
import json
import sys
import warnings
from pathlib import Path

repo = Path(sys.argv[6]).resolve()
module_path = Path(sys.argv[7]).resolve()
python_root = Path(sys.argv[8]).resolve()
test_root = Path(sys.argv[9]).resolve()
launch_path = Path(sys.argv[10]).resolve()
native_path = Path(sys.argv[11]).resolve()
sys.meta_path[:] = [finder for finder in sys.meta_path if "editable" not in str(finder).lower()]
sys.path[:0] = [str(python_root), str(test_root)]

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    import cudnn
    import cudnn._compiled_module as native
    from cudnn.gemm.batch_invariant._sm120 import launch as sm120_launch

    assert repo == test_root.parent.parent
    assert python_root == repo / "python"
    expected_launch_path = python_root / "cudnn" / "gemm" / "batch_invariant" / "_sm120" / "launch.py"
    expected_native_path = python_root / "cudnn" / native_path.name
    assert module_path == python_root / "cudnn" / "__init__.py"
    assert launch_path == expected_launch_path
    assert native_path == expected_native_path
    assert Path(cudnn.__file__).resolve() == module_path
    assert Path(sm120_launch.__file__).resolve() == expected_launch_path
    assert Path(native.__file__).resolve() == expected_native_path
    chunks = int(sys.argv[1])
    out_fmt = sys.argv[2]
    has_alpha = sys.argv[3] == "1"
    pdl = sys.argv[4] == "1"
    dump = sys.argv[5]
    gemm = sm120_launch._Gemm120(chunks, out_fmt, has_alpha, 10, 188, pdl)
    cute.compile(
        gemm,
        *([Int64(0)] * 7),
        Int32(0),
        Int32(0),
        Int32(0),
        Int64(0),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        options=f"--enable-tvm-ffi --divmod-semantics=python --keep-ptx --dump-dir={dump}",
    )

deprecation = sum(1 for w in caught if w.category.__name__ == "DSLDeprecationWarning")
optimization = sum(1 for w in caught if w.category.__name__ == "DSLOptimizationWarning")
candidates = sorted(Path(dump).rglob("*.ptx"))
selected = None
for path in candidates:
    text = path.read_text()
    if "mma.sync.aligned.kind::mxf4nvf4" in text and ".entry cudnn_kernel_cutlass_" in text:
        selected = path
        break
if selected is None:
    print("FAIL no dumped PTX carries the cudnn mxf4nvf4 kernel:", [str(p) for p in candidates])
    sys.exit(3)
print(json.dumps({"ptx_path": str(selected), "ptx_paths": [str(path) for path in candidates], "deprecation": deprecation, "optimization": optimization}))
"""

_CACHE_PROBE_SRC = """
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

module_path = Path(sys.argv[1]).resolve()
repo = Path(sys.argv[2]).resolve()
python_root = Path(sys.argv[7]).resolve()
test_root = Path(sys.argv[8]).resolve()
launch_path = Path(sys.argv[9]).resolve()
native_path = Path(sys.argv[10]).resolve()
sys.meta_path[:] = [finder for finder in sys.meta_path if "editable" not in str(finder).lower()]
sys.path[:0] = [str(python_root), str(test_root)]

import cudnn
import cudnn._compiled_module as native
from cudnn.frost import compiled_cache as cc
from cudnn.frost import pdl
from cudnn.gemm.batch_invariant._sm120 import launch as sm120_launch

assert repo == test_root.parent.parent
assert python_root == repo / "python"
expected_launch_path = python_root / "cudnn" / "gemm" / "batch_invariant" / "_sm120" / "launch.py"
expected_native_path = python_root / "cudnn" / native_path.name
assert module_path == python_root / "cudnn" / "__init__.py"
assert launch_path == expected_launch_path
assert native_path == expected_native_path
assert Path(cudnn.__file__).resolve() == module_path
assert Path(sm120_launch.__file__).resolve() == expected_launch_path
assert Path(native.__file__).resolve() == expected_native_path
assert cc.enabled()
assert not cc.memo_enabled()
cc.set_cache_dir(None)
assert cc.get_cache_dir() == Path(os.environ["CUDNN_FRONTEND_COMPILED_CACHE"])
pdl._SEEN.clear()
manifest = {
    "schema": cc._SCHEMA,
    "cudnn_frontend": "sm120-cache-test",
    "cudnn_source": "sm120-cache-test",
    "cutlass_dsl": "test",
    "cutedsl_cuda_compiler": "test",
    "cute_dsl_arch": "sm_120a",
    "tvm_ffi": "test",
    "pdl": pdl.cache_tag(),
    "cuda_driver": "test",
    "device_name": "test",
    "compute_capability": "12.0",
    "sm_count": "188",
    "l2_bytes": "test",
}
cc.environment_manifest = lambda device=None, portable=False: dict(manifest)
sm120_launch.device_context = lambda _device: nullcontext()
m, n, k, lda = map(int, sys.argv[3:7])
chunks = int(sys.argv[11])
out_fmt = sys.argv[12]
has_alpha = sys.argv[13] == "1"
sm120_launch.build(m, n, k, lda, chunks, 10, 188, 0, out_fmt, has_alpha)
print(json.dumps({"stats": cc.stats()}))
"""


def _compiler_roots():
    import cudnn
    import cudnn._compiled_module as native
    from cudnn.gemm.batch_invariant._sm120 import launch as sm120_launch

    test_root = Path(__file__).resolve().parents[2]
    repo = test_root.parent.parent
    python_root = (repo / "python").resolve()
    module_path = Path(cudnn.__file__).resolve()
    launch_path = Path(sm120_launch.__file__).resolve()
    native_path = Path(native.__file__).resolve()
    expected_module_path = python_root / "cudnn" / "__init__.py"
    expected_launch_path = python_root / "cudnn" / "gemm" / "batch_invariant" / "_sm120" / "launch.py"
    expected_native_path = python_root / "cudnn" / native_path.name
    assert module_path == expected_module_path, (module_path, expected_module_path)
    assert launch_path == expected_launch_path, (launch_path, expected_launch_path)
    assert native_path == expected_native_path, (native_path, expected_native_path)
    return repo, python_root, test_root, module_path, launch_path, native_path


def _compiler_env(python_root, test_root):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(python_root), str(test_root)))
    return env


def _sm120_dir():
    import importlib.util

    spec = importlib.util.find_spec("cudnn.gemm.batch_invariant._sm120")
    if spec is None or spec.submodule_search_locations is None:
        return None
    return Path(next(iter(spec.submodule_search_locations)))


def _compile_sm120(tmp_path, chunks, out_fmt, has_alpha, pdl):
    label = f"c{chunks}_{out_fmt}_{int(has_alpha)}_{int(pdl)}"
    dump = tmp_path / f"dump_{label}"
    dump.mkdir(parents=True, exist_ok=True)
    from pdl_hazards import _LAUNCH_HOOK

    probe = tmp_path / f"probe_{label}.py"
    record = tmp_path / f"launches_{label}.json"
    marker = "with warnings.catch_warnings(record=True) as caught:"
    probe.write_text(_PROBE_SRC.replace(marker, _LAUNCH_HOOK + "\n" + marker))
    repo, python_root, test_root, module_path, launch_path, native_path = _compiler_roots()
    env = _compiler_env(python_root, test_root)
    env.update(
        CUTE_DSL_ARCH=_ARCH,
        CUTE_DSL_DISABLE_FILE_CACHING="1",
        CUTE_DSL_KEEP="ptx",
        CUTE_DSL_DUMP_DIR=str(dump),
        PDL_LAUNCH_RECORD=str(record),
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="1",
    )
    env.pop("CUDNN_FRONTEND_DISABLE_PDL", None)
    proc = subprocess.run(
        [
            sys.executable,
            str(probe),
            str(chunks),
            out_fmt,
            "1" if has_alpha else "0",
            "1" if pdl else "0",
            str(dump),
            str(repo),
            str(module_path),
            str(python_root),
            str(test_root),
            str(launch_path),
            str(native_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
        env=env,
        cwd=tmp_path,
    )
    assert proc.returncode == 0, f"SM120 compile of {label} failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    report = None
    for line in proc.stdout.splitlines():
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if isinstance(parsed, dict) and "ptx_path" in parsed:
            report = parsed
    assert report is not None, f"SM120 compile of {label} printed no PTX report:\n{proc.stdout[-2000:]}"
    ptx_path = Path(report["ptx_path"])
    assert ptx_path.is_file(), f"dumped PTX missing: {ptx_path}"
    ptx_paths = report.get("ptx_paths")
    assert ptx_paths, f"SM120 compile of {label} printed no PTX path list"
    for path in ptx_paths:
        assert Path(path).is_file(), f"dumped PTX missing: {path}"
    assert record.is_file(), f"SM120 compile of {label} wrote no launch record"
    _assert_sm120_launch_pdl(json.loads(record.read_text()), chunks, pdl)
    return ptx_path.read_text(), ptx_path, report


def _assert_sm120_pdl_order(ptx, pdl):
    from pdl_hazards import _GLOBAL, _bodies

    kernels = [(name, lines) for name, lines in _bodies(ptx) if name.startswith("cudnn_kernel_cutlass_") and any("mxf4nvf4" in line for line in lines)]
    assert len(kernels) == 1, f"expected one SM120 MXF4 kernel entry, found {[name for name, _ in kernels]}"
    name, lines = kernels[0]
    waits = [index for index, line in enumerate(lines) if "griddepcontrol.wait" in line]
    triggers = [index for index, line in enumerate(lines) if "griddepcontrol.launch_dependents" in line]
    if not pdl:
        assert not waits and not triggers, f"{name}: PDL operations present without PDL"
        return
    assert waits and triggers, f"{name}: missing PDL wait or launch_dependents"
    accesses = [index for index, line in enumerate(lines) if _GLOBAL.search(line)]
    assert accesses, f"{name}: no global access found for PDL ordering check"
    assert all(wait < accesses[0] for wait in waits), f"{name}: global access precedes an entry wait"
    assert all(accesses[-1] < trigger for trigger in triggers), f"{name}: launch_dependents does not follow the final global access"


def _assert_sm120_fold_pdl_order(ptx_paths, chunks, pdl):
    from pdl_hazards import _GLOBAL, _bodies

    folds = [
        (name, lines) for path in ptx_paths for name, lines in _bodies(Path(path).read_text()) if name.startswith("cudnn_kernel_cutlass_") and "_fold" in name
    ]
    if not folds:
        assert chunks == 1, "no split-K _fold kernel entry found"
        return
    for name, lines in folds:
        waits = [index for index, line in enumerate(lines) if "griddepcontrol.wait" in line]
        triggers = [index for index, line in enumerate(lines) if "griddepcontrol.launch_dependents" in line]
        accesses = [index for index, line in enumerate(lines) if _GLOBAL.search(line)]
        if not pdl:
            assert not waits and not triggers, f"{name}: PDL operations present without PDL"
            continue
        assert waits and triggers, f"{name}: missing PDL wait or launch_dependents"
        assert accesses, f"{name}: no global access found for PDL ordering check"
        assert all(
            wait < trigger < accesses[0] for wait in waits for trigger in triggers
        ), f"{name}: expected every wait < every launch_dependents < first global access"


def _assert_sm120_launch_pdl(launches, chunks, pdl):
    main = {name: flag for name, flag in launches.items() if "_nvfp4_sm120_kernel" in name}
    folds = {name: flag for name, flag in launches.items() if "_fold_" in name}
    assert len(main) == 1, f"expected one SM120 main launch, found {sorted(main)}"
    expected_folds = 1 if chunks > 1 else 0
    assert len(folds) == expected_folds, f"expected {expected_folds} split-K fold launches, found {sorted(folds)}"
    expected = {**main, **folds}
    assert set(launches) == set(expected), f"unexpected SM120 launch records: {sorted(set(launches) - set(expected))}"
    for name, flag in expected.items():
        assert flag == pdl, f"{name}: use_pdl={flag}, expected {pdl}"


def _assert_sm120_async_proxy_fence(ptx):
    from pdl_hazards import _bodies

    kernels = [(name, lines) for name, lines in _bodies(ptx) if name.startswith("cudnn_kernel_cutlass_") and any("mxf4nvf4" in line for line in lines)]
    assert len(kernels) == 1, f"expected one SM120 MXF4 kernel entry, found {[name for name, _ in kernels]}"
    name, lines = kernels[0]
    arrivals = [index for index, line in enumerate(lines) if "mbarrier.arrive.shared" in line]
    assert arrivals, f"{name}: no consumer arrival found"
    previous = -1
    checked = 0
    for arrive in arrivals:
        indices = range(previous + 1, arrive)
        previous = arrive
        loads = [index for index in indices if "ldmatrix" in lines[index] or "ld.shared" in lines[index]]
        if not loads:
            continue
        checked += 1
        final_load = max(loads)
        fences = [index for index in indices if _ASYNC_PROXY_FENCE_PTX in lines[index]]
        assert any(
            final_load < fence < arrive for fence in fences
        ), f"{name}: async-proxy fence does not follow the final consumer load before arrival {arrive}"
    assert checked, f"{name}: no consumer load/arrival segment found"


def _isolate_pdl_state(monkeypatch):
    from cudnn.frost import pdl

    monkeypatch.setattr(pdl, "_SEEN", set())
    return pdl


def _find_tool(name):
    candidates = [shutil.which(name)]
    if os.environ.get("CUDA_PATH"):
        candidates.append(os.path.join(os.environ["CUDA_PATH"], "bin", name))
    candidates.append(os.path.join("/usr/local/cuda/bin", name))
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _expand_regs(text):
    regs = set()
    for start, end in re.findall(r"R(\d+)\.\.R(\d+)", text):
        regs.update(range(int(start), int(end) + 1))
    remainder = re.sub(r"R\d+\.\.R\d+", "", text)
    regs.update(int(number) for number in re.findall(r"\bR(\d+)\b", remainder))
    return regs


def _sass_mnemonic(line):
    match = _SASS_RE.search(line)
    return match.group(1) if match else None


def _load_destinations(line):
    rest = line[_SASS_RE.search(line).end() :]
    head = rest.split(";", 1)[0].split("[", 1)[0]
    return _expand_regs(head)


def _arithmetic_sources(line):
    rest = line[_SASS_RE.search(line).end() :]
    operands = rest.split(";", 1)[0].strip().split(",")
    if len(operands) < 2:
        return set()
    return _expand_regs(",".join(operands[1:]))


def _has_uniform_source(line):
    rest = line[_SASS_RE.search(line).end() :]
    return bool(re.search(r"\bUR\d+\b", rest.split(";", 1)[0]))


@pytest.mark.cpu_only_test
def test_sm120_no_atomics_and_no_deprecated_imports():
    sm120 = _sm120_dir()
    if sm120 is None or not sm120.is_dir():
        pytest.skip(f"_sm120 package not present: {sm120}")
    files = sorted(sm120.rglob("*.py"))
    assert files, f"no Python sources under {sm120}"
    atomic = "atom" + "ic"
    for path in files:
        text = path.read_text()
        assert not re.search(atomic, text, re.IGNORECASE), f"{path}: forbidden atomic spelling present"
        for deprecated in ("PersistentTileSchedulerParams", "StaticPersistentTileScheduler", "cutlass.cute.AddressSpace"):
            assert deprecated not in text, f"{path}: deprecated {deprecated} present"


@pytest.mark.parametrize(
    "chunks,out_fmt,has_alpha,pdl",
    [
        (1, "bf16", True, False),
        (1, "f16", True, False),
        (1, "bf16", False, False),
        (2, "bf16", True, True),
        (2, "f16", False, False),
        (4, "bf16", True, True),
    ],
)
@pytest.mark.host_only(120)
def test_sm120_tvm_ffi_compile_ptx_and_rule11_invariants(tmp_path, chunks, out_fmt, has_alpha, pdl):
    try:
        import warm_stress
    except ImportError:
        candidate = Path(__file__).resolve().parents[2] / "warm_stress.py"
        if not candidate.is_file():
            pytest.fail(f"warm_stress.py is required but not reachable from {candidate}")
        import importlib.util

        spec = importlib.util.spec_from_file_location("warm_stress", candidate)
        warm_stress = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(warm_stress)
    ptx, _, report = _compile_sm120(tmp_path, chunks, out_fmt, has_alpha, pdl)
    assert not report["deprecation"], f"DSLDeprecationWarning emitted: {report}"
    assert not report["optimization"], f"DSLOptimizationWarning emitted: {report}"
    warm_stress.assert_release_dependence(ptx, sites=1, words=12)
    assert not _CONSTANT_PARITY_RE.findall(ptx), "constant-parity mbarrier.try_wait.parity wait present"
    assert "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64" in ptx
    assert "fma.rn.f32" not in ptx
    assert re.search(r"\b(?:atom|red)\.[a-z]", ptx) is None
    assert ".entry cudnn_kernel_cutlass_" in ptx
    _assert_sm120_pdl_order(ptx, pdl)
    _assert_sm120_fold_pdl_order(report.get("ptx_paths", ()), chunks, pdl)
    _assert_sm120_async_proxy_fence(ptx)


@pytest.mark.host_only(120)
@pytest.mark.parametrize(
    "chunks,out_fmt,has_alpha,pdl",
    [(1, "bf16", True, False), (2, "bf16", True, True), (1, "f16", False, False)],
    ids=["unsplit-bf16", "split-pdl", "unsplit-f16-no-alpha"],
)
def test_sm120_sass_consumes_all_ldsm_and_lds_before_arrive(tmp_path, chunks, out_fmt, has_alpha, pdl):
    ptxas = _find_tool("ptxas")
    nvdisasm = _find_tool("nvdisasm")
    if ptxas is None or nvdisasm is None:
        pytest.fail(f"required SASS tools are missing: ptxas={ptxas!r}, nvdisasm={nvdisasm!r}")
    ptx, ptx_path, _report = _compile_sm120(tmp_path, chunks, out_fmt, has_alpha, pdl)
    assert "mxf4nvf4" in ptx
    cubin = tmp_path / "kernel.cubin"
    proc = subprocess.run([ptxas, "-arch=sm_120a", str(ptx_path), "-o", str(cubin)], check=False, capture_output=True, text=True, timeout=_TIMEOUT_S)
    assert proc.returncode == 0, f"ptxas failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    proc = subprocess.run([nvdisasm, "-c", str(cubin)], check=False, capture_output=True, text=True, timeout=_TIMEOUT_S)
    if proc.returncode != 0:
        proc = subprocess.run([nvdisasm, str(cubin)], check=False, capture_output=True, text=True, timeout=_TIMEOUT_S)
    assert proc.returncode == 0, f"nvdisasm failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    lines = proc.stdout.splitlines()
    assert any(_sass_mnemonic(line) == "LDSM.16.M88.4" for line in lines), "no LDSM.16.M88.4 in SASS"
    assert any(_sass_mnemonic(line) == "LDS.128" for line in lines), "no LDS.128 in SASS"
    arrive_indices = [index for index, line in enumerate(lines) if _sass_mnemonic(line) == "SYNCS.ARRIVE.TRANS64"]
    assert arrive_indices, "no SYNCS.ARRIVE.TRANS64 in SASS"
    previous = -1
    diagnostics = []
    checked = 0
    for arrive in arrive_indices:
        segment = list(range(previous + 1, arrive))
        previous = arrive
        ldsm = [(index, _load_destinations(lines[index])) for index in segment if _sass_mnemonic(lines[index]) == "LDSM.16.M88.4"]
        lds = [(index, _load_destinations(lines[index])) for index in segment if _sass_mnemonic(lines[index]) == "LDS.128"]
        if not ldsm and not lds:
            continue
        checked += 1
        final_load = max(index for index, _ in ldsm + lds)
        if not any(final_load < index < arrive for index in segment if _sass_mnemonic(lines[index]) == _ASYNC_PROXY_FENCE_SASS):
            diagnostics.append(f"arrive {arrive}: missing async-proxy fence after final consumer load")
        if not ldsm or not lds:
            diagnostics.append(f"arrive {arrive}: missing LDSM or LDS load class")
            continue
        missing = []
        for load_index, destinations in ldsm + lds:
            for register in sorted(destinations):
                consumed = any(
                    _sass_mnemonic(lines[index]) in _ARITHMETIC and register in _arithmetic_sources(lines[index]) for index in range(load_index + 1, arrive)
                )
                if not consumed:
                    missing.append((load_index, register))
        mask_index = next(
            (index for index in segment if _sass_mnemonic(lines[index]) == "LOP3.LUT" and _has_uniform_source(lines[index])),
            None,
        )
        masked_then_imad = mask_index is not None and any(_sass_mnemonic(lines[index]) == "IMAD" for index in range(mask_index + 1, arrive))
        if missing or not masked_then_imad:
            diagnostics.append(f"arrive {arrive}: unconsumed {missing}, uniform-mask-then-IMAD {masked_then_imad}")
    assert checked, "no consumer SYNCS.ARRIVE.TRANS64 segment with LDSM and LDS loads"
    assert not diagnostics, "unsafe consumer arrival: " + "; ".join(diagnostics)


def test_sm120_pdl_env_opt_out(monkeypatch):
    pdl = _isolate_pdl_state(monkeypatch)

    monkeypatch.delenv(pdl.ENV_DISABLE, raising=False)
    assert pdl.graph_pdl_default() is True
    monkeypatch.setenv(pdl.ENV_DISABLE, "1")
    assert pdl.graph_pdl_default() is False
    monkeypatch.setenv(pdl.ENV_DISABLE, "0")
    assert pdl.graph_pdl_default() is True


@pytest.mark.host_only(120)
def test_sm120_compile_cache_key_separation_and_reuse(monkeypatch):
    from contextlib import nullcontext

    pdl = _isolate_pdl_state(monkeypatch)
    from cudnn.frost import compiled_cache as cc
    from cudnn.frost import device as frost_device
    from cudnn.gemm.batch_invariant._sm120 import launch as sm120_launch

    monkeypatch.setenv("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", "1")
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "1")
    monkeypatch.setenv("CUTE_DSL_ARCH", _ARCH)
    monkeypatch.setattr(frost_device, "current_device", lambda: 0)
    monkeypatch.setattr(frost_device, "ambient_device", lambda: 0)
    monkeypatch.setattr(sm120_launch, "device_context", lambda _device: nullcontext())
    monkeypatch.setattr(sm120_launch.cute.runtime, "make_fake_stream", lambda **_kwargs: None)

    compiles = []

    def fake_compile(fn, *args, **kwargs):
        compiles.append((fn, args, kwargs))
        return object()

    monkeypatch.setattr(sm120_launch.cute, "compile", fake_compile)

    keys = []
    real_compile_cached = sm120_launch.compile_cached

    def record_compile_cached(fn, *args, **kwargs):
        keys.append(kwargs["cache_key"])
        return real_compile_cached(fn, *args, **kwargs)

    monkeypatch.setattr(sm120_launch, "compile_cached", record_compile_cached)

    def build(**changes):
        params = {
            "m": 128,
            "n": 128,
            "k": 256,
            "lda": 256,
            "chunks": 2,
            "ab_stage": 10,
            "max_active_ctas": 188,
            "device": 0,
            "out_fmt": "bf16",
            "has_alpha": True,
        }
        params.update(changes)
        before = len(keys)
        result = sm120_launch.build(**params)
        assert len(keys) == before + 1
        return result, keys[-1]

    cc.clear_memo()
    try:
        monkeypatch.setenv(pdl.ENV_DISABLE, "0")
        first, on_key = build()
        second, second_key = build()
        assert second.launch is first.launch
        assert second_key == on_key
        assert len(compiles) == 1

        reshaped, reshaped_key = build(m=256, n=256, k=512, lda=512)
        assert reshaped.launch is first.launch
        assert reshaped_key == on_key
        assert len(compiles) == 1

        variant_keys = []
        for changes in (
            {"out_fmt": "f16"},
            {"has_alpha": False},
            {"ab_stage": 9},
            {"max_active_ctas": 187},
            {"chunks": 1},
            {"chunks": 4},
        ):
            result, key = build(**changes)
            assert result.launch is not first.launch
            variant_keys.append(key)
        assert len(compiles) == len(variant_keys) + 1

        monkeypatch.setenv(pdl.ENV_DISABLE, "1")
        disabled, off_key = build()
        disabled_again, disabled_again_key = build()
        assert disabled.launch is not first.launch
        assert disabled_again.launch is disabled.launch
        assert disabled_again_key == off_key
        assert len(compiles) == len(variant_keys) + 2

        assert on_key == "batch_invariant_sm120_nvfp4_v1_2_bf16_1_10_188_1"
        assert off_key == "batch_invariant_sm120_nvfp4_v1_2_bf16_1_10_188_0"
        assert len({on_key, off_key, *variant_keys}) == len(variant_keys) + 2
    finally:
        cc.clear_memo()


@pytest.mark.host_only(120)
def test_sm120_persistent_compile_cache_reload(tmp_path, monkeypatch):
    """Real compile/disk reload with a synthetic device manifest, shape reuse, and distinct kernel keys."""
    pdl = _isolate_pdl_state(monkeypatch)
    from cudnn.frost import compiled_cache as cc

    repo, python_root, test_root, module_path, launch_path, native_path = _compiler_roots()
    cache = tmp_path / "cache"
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE", str(cache))
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "0")
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_MAX_BYTES", "0")
    monkeypatch.delenv("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", raising=False)
    monkeypatch.setenv("CUTE_DSL_ARCH", _ARCH)
    monkeypatch.setenv(pdl.ENV_DISABLE, "0")
    monkeypatch.setattr(cc, "_dir_override", None)
    monkeypatch.setattr(cc, "_MEMO", {})
    env = _compiler_env(python_root, test_root)
    probe = tmp_path / "cache_probe.py"
    probe.write_text(_CACHE_PROBE_SRC)

    def run_child(shape, pdl_off=False, chunks=2, out_fmt="bf16", has_alpha=True):
        child_env = dict(env)
        child_env[pdl.ENV_DISABLE] = "1" if pdl_off else "0"
        proc = subprocess.run(
            [
                sys.executable,
                str(probe),
                str(module_path),
                str(repo),
                *map(str, shape),
                str(python_root),
                str(test_root),
                str(launch_path),
                str(native_path),
                str(chunks),
                out_fmt,
                "1" if has_alpha else "0",
            ],
            cwd=tmp_path,
            env=child_env,
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_S,
            check=False,
        )
        assert proc.returncode == 0, f"cache child failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
        report = None
        for line in proc.stdout.splitlines():
            try:
                parsed = json.loads(line)
            except ValueError:
                continue
            if isinstance(parsed, dict) and "stats" in parsed:
                report = parsed
        assert report is not None, f"cache child printed no stats report:\n{proc.stdout[-2000:]}"
        return report

    def listing():
        return sorted((str(path.relative_to(cache)), path.stat().st_size, path.stat().st_mtime_ns) for path in cache.rglob("*") if path.is_file())

    on_key = "batch_invariant_sm120_nvfp4_v1_2_bf16_1_10_188_1"
    off_key = "batch_invariant_sm120_nvfp4_v1_2_bf16_1_10_188_0"
    unsplit_key = "batch_invariant_sm120_nvfp4_v1_1_bf16_1_10_188_0"
    four_chunk_key = "batch_invariant_sm120_nvfp4_v1_4_bf16_1_10_188_1"
    shape = (128, 128, 256, 256)
    reshaped = (256, 256, 512, 512)

    cold = run_child(shape)
    cold_listing = listing()
    objects = list(cache.rglob("kernel.o"))
    entries = list(cache.rglob("entry.json"))
    assert objects and entries, "cold child did not persist a compiled object and its commit marker"
    assert cold["stats"]["misses"] > 0
    assert cold["stats"]["export_failed"] == 0
    records = [json.loads(path.read_text()) for path in entries]
    assert any(record.get("key") == on_key for record in records), records

    warm = run_child(reshaped)
    assert warm["stats"]["hits"] > 0
    assert warm["stats"]["misses"] == 0
    assert listing() == cold_listing, "warm shape child rewrote or added cache artifacts"

    cold_off = run_child(shape, pdl_off=True)
    off_listing = listing()
    assert cold_off["stats"]["misses"] > 0
    assert cold_off["stats"]["export_failed"] == 0
    entries = list(cache.rglob("entry.json"))
    records = [json.loads(path.read_text()) for path in entries]
    keys = {record.get("key") for record in records}
    assert {on_key, off_key} <= keys, keys

    warm_off = run_child(reshaped, pdl_off=True)
    assert warm_off["stats"]["hits"] > 0
    assert warm_off["stats"]["misses"] == 0
    assert listing() == off_listing, "warm PDL-off shape child rewrote or added cache artifacts"

    for changes, key in (
        ({"chunks": 1}, unsplit_key),
        ({"chunks": 4}, four_chunk_key),
    ):
        cold_variant = run_child(shape, **changes)
        variant_listing = listing()
        assert cold_variant["stats"]["misses"] > 0
        assert cold_variant["stats"]["export_failed"] == 0
        entries = list(cache.rglob("entry.json"))
        records = [json.loads(path.read_text()) for path in entries]
        keys = {record.get("key") for record in records}
        assert key in keys, keys

        warm_variant = run_child(reshaped, **changes)
        assert warm_variant["stats"]["hits"] > 0
        assert warm_variant["stats"]["misses"] == 0
        assert listing() == variant_listing, f"warm shape child rewrote or added cache artifacts for {key}"
