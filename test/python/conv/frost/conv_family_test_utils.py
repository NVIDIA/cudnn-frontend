# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Engine- and knob-schema-parametrized convolution family contracts."""

from dataclasses import dataclass
import gc
import importlib
import importlib.abc
import json
from math import prod
import os
import subprocess
import sys
import warnings

import cudnn
import pytest
import torch

from determinism_utils import assert_bitwise
from test_shared_engine import resource_detector


@dataclass(frozen=True)
class ConvFamilyHarness:
    name: str
    engine_id: int
    graph_for: object
    bindings: object
    check: object
    engine_module: str
    engine_class: str
    schema: object

    def build(self, monkeypatch, *, knobs=None, handle=None, **geometry):
        from cudnn.engines import manifest

        monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
        graph = self.graph_for(**geometry)
        if handle is not None:
            graph._handle = handle
        assert manifest.engine_for_id(self.engine_id).name == self.name
        graph.create_execution_plan(self.engine_id, knobs)
        graph.select_plan(0)
        graph.check_support()
        graph.build_plans()
        assert graph.selected_engine.name == self.name
        assert graph.get_workspace_size() >= 0
        if knobs is not None:
            assert graph.get_engine_and_knobs_at_index(0)[1] == knobs
        return graph

    @staticmethod
    def workspace(graph, poison=255):
        size = graph.get_workspace_size()
        return torch.full((size,), poison, dtype=torch.uint8, device="cuda") if size else None

    def engine(self):
        engine = getattr(importlib.import_module(self.engine_module), self.engine_class)()
        engine.engine_id = self.engine_id
        return engine


def assert_config_roundtrip(schema, knobs):
    config = schema.from_knobs(knobs)
    assert schema.to_knobs(config) == knobs
    assert schema.from_knobs({int(k): v for k, v in knobs.items()}) == config
    return config


def assert_numerical_patterns(family, monkeypatch, handle, *, build_kwargs, patterns):
    graph = family.build(monkeypatch, handle=handle, **build_kwargs)
    scratch = family.workspace(graph)
    previous = cudnn.get_stream(handle)
    try:
        cudnn.set_stream(handle, torch.cuda.current_stream().cuda_stream)
        for seed, magnitude, pattern in patterns:
            pack, expected = family.bindings(graph, seed=seed, magnitude=magnitude, pattern=pattern)
            graph.execute(pack, scratch, handle=handle)
            family.check(list(pack.values())[-1], expected)
    finally:
        cudnn.set_stream(handle, previous)


def assert_resource_contract(family, monkeypatch, handle, *, build_kwargs=None, poisons=(255,), seed=191003):
    # Initialize the compiler imports before detecting device-resource ownership.
    importlib.import_module(family.engine_module.replace("_engine", "_compiler"))
    import cutlass.cute

    with resource_detector(monkeypatch, phase="build"):
        graph = family.build(monkeypatch, handle=handle, **(build_kwargs or {}))
    previous = cudnn.get_stream(handle)
    try:
        cudnn.set_stream(handle, torch.cuda.current_stream().cuda_stream)
        for poison in poisons:
            pack, expected = family.bindings(graph, seed=seed + poison - poisons[0])
            scratch = family.workspace(graph, poison)
            graph.execute(pack, scratch, handle=handle)
            with resource_detector(monkeypatch):
                graph.execute(pack, scratch, handle=handle)
            family.check(list(pack.values())[-1], expected)
    finally:
        cudnn.set_stream(handle, previous)
    return graph


def assert_aligned_binding(family, monkeypatch, handle, slot, *, build_kwargs=None):
    graph = family.build(monkeypatch, **(build_kwargs or {}))
    pack, _ = family.bindings(graph)
    tensor = list(pack)[slot]
    storage = torch.empty(prod(tensor.dim) + 8, device="cuda", dtype=pack[tensor].dtype)
    pack[tensor] = storage.as_strided(tensor.dim, tensor.stride, storage_offset=1)
    before = {tensor: value.clone() for tensor, value in pack.items()}
    scratch = family.workspace(graph)
    before_scratch = scratch.clone() if scratch is not None else None
    with pytest.raises(ValueError, match="16-byte"):
        graph.execute(pack, scratch, handle=handle)
    if scratch is not None:
        assert torch.equal(scratch, before_scratch)
    assert_bitwise(pack, before, "rejected misaligned binding")


def assert_persistent_reload(family, monkeypatch, handle, tmp_path, *, build_kwargs):
    from cudnn.frost import compiled_cache
    import cutlass.cute as cute

    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "0")
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE", str(tmp_path))
    compiled_cache.reset_stats()
    family.build(monkeypatch, handle=handle, **build_kwargs)
    assert compiled_cache.stats()["misses"] > 0
    assert compiled_cache.stats()["export_failed"] == 0
    assert list(tmp_path.rglob("kernel.o"))
    monkeypatch.setattr(cute, "compile", lambda *a, **k: pytest.fail("replan compiled instead of loading its artifact"))
    graph = family.build(monkeypatch, handle=handle, **build_kwargs)
    assert compiled_cache.stats()["hits"] > 0
    pack, expected = family.bindings(graph)
    previous = cudnn.get_stream(handle)
    try:
        cudnn.set_stream(handle, torch.cuda.current_stream().cuda_stream)
        graph.execute(pack, family.workspace(graph), handle=handle)
        family.check(list(pack.values())[-1], expected)
    finally:
        cudnn.set_stream(handle, previous)


def assert_capture_replay(family, monkeypatch, handle, raw_default, *, build_kwargs=None, seeds=(191009, 191021, 191033), gc_during_capture=False):
    graph = family.build(monkeypatch, **(build_kwargs or {}))
    pack, expected = family.bindings(graph)
    scratch = family.workspace(graph)
    stream = torch.cuda.Stream()
    current = torch.cuda.current_stream()
    previous = cudnn.get_stream(handle)
    captured = torch.cuda.CUDAGraph()
    try:
        stream.wait_stream(current)
        cudnn.set_stream(handle, 0 if raw_default else stream.cuda_stream)
        if raw_default:
            torch.cuda.default_stream().wait_stream(current)
        graph.execute(pack, scratch, handle=handle)
        current.wait_stream(torch.cuda.default_stream() if raw_default else stream)
        family.check(list(pack.values())[-1], expected)
        cudnn.set_stream(handle, stream.cuda_stream)
        stream.wait_stream(current)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*CUDA Graph is empty.*")
            with torch.cuda.graph(captured, stream=stream):
                with resource_detector(monkeypatch):
                    graph.execute(pack, scratch, handle=handle)
                if gc_during_capture:
                    gc.collect()
        for seed in seeds[:2]:
            fresh, expected = family.bindings(graph, seed=seed)
            for old, new in zip(pack.values(), fresh.values()):
                old.copy_(new)
            if scratch is not None:
                scratch.fill_(0 if seed % 2 else 255)
            captured.replay()
            family.check(list(pack.values())[-1], expected)
        fresh, expected = family.bindings(graph, seed=seeds[2])
        fresh_scratch = family.workspace(graph, 0)
        stream.wait_stream(current)
        graph.execute(fresh, fresh_scratch, handle=handle)
        current.wait_stream(stream)
        family.check(list(fresh.values())[-1], expected)
    finally:
        try:
            captured.reset()
        finally:
            cudnn.set_stream(handle, previous)


def assert_resolved_stream(family, stream):
    from types import SimpleNamespace
    from cudnn.conv.frost.engine_base import ConvFamilyPlan
    from cudnn.engines.base import ExecutionContext
    from cudnn.frost.device import current_device

    launched = []
    plan = ConvFamilyPlan(family.name, lambda *args: launched.append(args[-1]), SimpleNamespace(bindings=()), None, current_device(), 0, 1)
    pack = SimpleNamespace(overridden=False, operands=lambda indices: [])
    if stream is None:
        with pytest.raises(ValueError, match="stream"):
            plan.execute(None, pack, ExecutionContext(stream=stream))
        assert launched == []
    else:
        plan.execute(None, pack, ExecutionContext(stream=stream))
        assert launched == [stream]


def assert_context_rejected(family, monkeypatch, *, build_kwargs=None):
    graph = family.build(monkeypatch, **(build_kwargs or {}))
    pack, _ = family.bindings(graph)
    plan = graph._compiled_plans[graph._plan_index]
    monkeypatch.setattr(plan, "_launch", lambda *args: pytest.fail("unused context reached family launch"))
    with pytest.raises(ValueError, match="context"):
        graph.execute(pack, family.workspace(graph), context=1)


def assert_handleless_replay(family, monkeypatch, *, build_kwargs=None, seeds=(191009, 191021)):
    graph = family.build(monkeypatch, **(build_kwargs or {}))
    assert graph._handle is None
    pack, expected = family.bindings(graph)
    scratch = family.workspace(graph)
    plan = graph._compiled_plans[graph._plan_index]
    launch = plan._launch
    stream = torch.cuda.Stream()
    current = torch.cuda.current_stream()

    def record_stream(operands, workspace, raw_stream):
        assert int(raw_stream) == stream.cuda_stream
        return launch(operands, workspace, raw_stream)

    monkeypatch.setattr(plan, "_launch", record_stream)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        graph.execute(pack, scratch)
    current.wait_stream(stream)
    family.check(list(pack.values())[-1], expected)
    captured = torch.cuda.CUDAGraph()
    try:
        stream.wait_stream(current)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*CUDA Graph is empty.*")
            with torch.cuda.graph(captured, stream=stream):
                graph.execute(pack, scratch)
        for seed in seeds:
            fresh, expected = family.bindings(graph, seed=seed)
            for old, new in zip(pack.values(), fresh.values()):
                old.copy_(new)
            captured.replay()
            family.check(list(pack.values())[-1], expected)
    finally:
        captured.reset()


def assert_explicit_opt_in(family, monkeypatch):
    from cudnn.engines import manifest

    entry = next(f for f in manifest.MANIFEST if f.name == "frost_conv_fprop")
    assert entry.slots[family.name].opt_in is True
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    assert family.name not in entry.offered_ids()
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    assert family.name in entry.offered_ids()


def assert_decline_before_import(family, monkeypatch, scenario, reason, entry):
    from cudnn.conv.frost import engine_base
    from cudnn.frost import buffers, device
    from cudnn.engines.base import PlanConfig

    engine_module = importlib.import_module(family.engine_module)
    engine_type = getattr(engine_module, family.engine_class)
    kernel_prefix = family.engine_module.removesuffix("_engine")

    class NoKernel(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.startswith(kernel_prefix):
                raise AssertionError("kernel imported before refusal: " + fullname)

    # Remove only module-cache entries, then restore them at fixture teardown.
    for name in list(sys.modules):
        if name.startswith(kernel_prefix):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [NoKernel(), *sys.meta_path])
    cc = (10, 0)
    if scenario in ("old", "below_floor"):
        monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.6.2" if scenario == "old" else "4.7.0")))
    elif scenario == "missing":
        monkeypatch.setattr(buffers, "_DSL_STATE", (False, None))
    elif scenario == "h100":
        cc = (9, 0)
    elif scenario == "unsupported":
        cc = (11, 0)
    elif scenario == "target":
        cc = (10, 7)
        monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: False)
    else:
        monkeypatch.setattr(engine_module, "dsl_compiler_version", lambda: (12, 9))
    monkeypatch.setattr(engine_base, "compute_capability", lambda ordinal: cc)
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: cc)
    engine = engine_type()
    engine.engine_id = family.engine_id
    with pytest.raises(NotImplementedError, match=reason):
        if entry == "check_support":
            engine.check_support(family.graph_for())
        else:
            engine.build_plan(family.graph_for(), PlanConfig(engine.engine_id))


def assert_compiler_floor(family, monkeypatch, cc, compiler, entry):
    from types import SimpleNamespace
    from cutlass.base_dsl import version_info
    from cudnn.conv.frost import engine_base
    from cudnn.engines.base import PlanConfig
    from cudnn.frost import buffers, device

    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(version_info, "CUDA_VERSION", SimpleNamespace(major=compiler[0], minor=compiler[1]))
    monkeypatch.setattr(engine_base, "compute_capability", lambda ordinal: cc)
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: cc)
    engine = family.engine()
    monkeypatch.setattr(engine, "compile", lambda *args: lambda *args: None)

    def invoke():
        graph = family.graph_for()
        return engine.check_support(graph) if entry == "check_support" else engine.build_plan(graph, PlanConfig(engine.engine_id))

    floor = (13, 4) if cc == (10, 7) else (13, 0)
    if compiler < floor:
        with pytest.raises(NotImplementedError, match="CUDA"):
            invoke()
    else:
        invoke()


_CHILD = r"""
import ctypes
import faulthandler
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys

faulthandler.dump_traceback_later(240, exit=True)

class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ImportError("blocked torch for import-boundary test")
        return None

sys.meta_path.insert(0, BlockTorch())
root = Path(sys.argv[1])
meta = json.loads((root / "metadata.json").read_text())
spec = importlib.util.spec_from_file_location("cudnn", meta["package_file"], submodule_search_locations=meta["package_paths"])
cudnn = importlib.util.module_from_spec(spec)
sys.modules["cudnn"] = cudnn
spec.loader.exec_module(cudnn)
assert Path(cudnn.__file__).resolve() == Path(meta["package_file"]).resolve()

from cuda.bindings import driver
from cudnn.frost.buffers import DeviceBuffer

def cuda(result):
    assert int(result[0]) == 0, result
    return result[1] if len(result) == 2 else result[1:]

handle = cudnn.create_handle()
cudnn.set_stream(handle, 0)
graph = cudnn.pygraph(handle=handle)
print("REBUILD_WITHOUT_TORCH", flush=True)
graph.deserialize(handle, (root / "plan.bin").read_bytes())
assert graph.selected_engine.name == meta["engine_name"]
engine, knobs = graph.get_engine_and_knobs_at_index(0)
assert [engine, {k.name: v for k, v in knobs.items()}] == meta["record"]
assert graph.get_workspace_size() == meta["workspace_size"]
scratch = DeviceBuffer(graph.get_workspace_size(), handle.device.ordinal) if graph.get_workspace_size() else None

for case in range(2):
    owners, pack = [], {}
    for uid, size in meta["buffers"]:
        data = (root / f"{case}_{uid}.bin").read_bytes()
        owner = DeviceBuffer(size, handle.device.ordinal)
        owners.append(owner)
        host = ctypes.create_string_buffer(data)
        cuda(driver.cuMemcpyHtoD(owner.data_ptr(), ctypes.addressof(host), size))
        pack[uid] = owner.data_ptr()
    graph.execute(pack, scratch, handle=handle)
    cuda(driver.cuStreamSynchronize(driver.CUstream(0)))
    uid, size = meta["buffers"][-1]
    output = ctypes.create_string_buffer(size)
    cuda(driver.cuMemcpyDtoH(ctypes.addressof(output), pack[uid], size))
    assert output.raw == (root / f"expected_{case}.bin").read_bytes(), "saved-plan replay changed output bytes"
assert not any(n == "torch" or n.startswith("torch.") for n in sys.modules)
print("CONV_FAMILY_NO_TORCH_REPLAY_OK", flush=True)
"""


def assert_framework_neutral_replay(family, monkeypatch, handle, tmp_path, *, build_kwargs):
    graph = family.build(monkeypatch, handle=handle, **build_kwargs)
    scratch = family.workspace(graph)
    (tmp_path / "plan.bin").write_bytes(graph.serialize(as_bytes=True, include_kernels=False))
    engine, selected_knobs = graph.get_engine_and_knobs_at_index(0)

    def raw(tensor):
        return tensor.permute(0, 2, 3, 1).contiguous().view(torch.uint8).cpu().numpy().tobytes()

    previous = cudnn.get_stream(handle)
    try:
        cudnn.set_stream(handle, torch.cuda.current_stream().cuda_stream)
        for case in range(2):
            pack, reference = family.bindings(graph, seed=191003 + case)
            metadata = []
            for declaration, value in pack.items():
                data = raw(value)
                (tmp_path / f"{case}_{declaration.uid}.bin").write_bytes(data)
                metadata.append([declaration.uid, len(data)])
            graph.execute(pack, scratch, handle=handle)
            output = list(pack.values())[-1]
            family.check(output, reference)
            (tmp_path / f"expected_{case}.bin").write_bytes(raw(output))
    finally:
        cudnn.set_stream(handle, previous)
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            dict(
                engine_name=family.name,
                workspace_size=graph.get_workspace_size(),
                package_file=cudnn.__file__,
                package_paths=list(cudnn.__path__),
                record=[engine, {k.name: v for k, v in selected_knobs.items()}],
                buffers=metadata,
            )
        )
    )
    probe = tmp_path / "replay.py"
    probe.write_text(_CHILD)
    env = dict(os.environ, CUDNN_FRONTEND_COMPILED_CACHE=str(tmp_path / "cache"), CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO="0")
    try:
        result = subprocess.run([sys.executable, str(probe), str(tmp_path)], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=270)
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"no-torch child timed out: {exc.stdout}\n{exc.stderr}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CONV_FAMILY_NO_TORCH_REPLAY_OK" in result.stdout


def assert_channels_last_required(family, tensor):
    from cudnn.conv.frost.fprop_heuristics import analyze_facts as analyze

    graph = family.graph_for()
    desc = graph.nodes[0].outputs["Y"] if tensor == "output" else graph.nodes[0].inputs[tensor]
    n, c, h, w = desc.dim
    desc.set_stride((c * h * w + 1, h * w, w, 1))
    with pytest.raises(NotImplementedError, match="channels-last"):
        analyze(graph).require_2d()
