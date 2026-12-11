# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Saved small_dense plans rebuild and replay with no tensor framework installed."""

import json
import os
from pathlib import Path
import subprocess
import sys

import cudnn
import pytest
import torch

from small_dense_test_utils import bindings, build_small_dense, check, require_variant, small_dense_runtime, workspace

pytestmark = pytest.mark.L0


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
assert graph.selected_engine.name == "conv_small_dense"
engine, knobs = graph.get_engine_and_knobs_at_index(0)
assert [engine, {k.name: v for k, v in knobs.items()}] == meta["record"]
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
print("SMALL_DENSE_NO_TORCH_REPLAY_OK", flush=True)
"""


@pytest.mark.parametrize("variant", [0, 7], ids=["direct", "split"])
def test_saved_small_dense_plan_replays_without_torch(monkeypatch, cudnn_handle, small_dense_runtime, tmp_path, variant):
    require_variant(variant)
    graph = build_small_dense(monkeypatch, handle=cudnn_handle, variant=variant, dtype=cudnn.data_type.HALF, suffix=("bias", "residual", "relu"))
    scratch = workspace(graph)
    (tmp_path / "plan.bin").write_bytes(graph.serialize(as_bytes=True, include_kernels=False))
    engine, selected_knobs = graph.get_engine_and_knobs_at_index(0)

    def raw(tensor):
        return tensor.permute(0, 2, 3, 1).contiguous().view(torch.uint8).cpu().numpy().tobytes()

    previous = cudnn.get_stream(cudnn_handle)
    try:
        cudnn.set_stream(cudnn_handle, torch.cuda.current_stream().cuda_stream)
        for case in range(2):
            pack, reference = bindings(graph, seed=191003 + case)
            metadata = []
            for declaration, value in pack.items():
                data = raw(value)
                (tmp_path / f"{case}_{declaration.uid}.bin").write_bytes(data)
                metadata.append([declaration.uid, len(data)])
            graph.execute(pack, scratch, handle=cudnn_handle)
            output = list(pack.values())[-1]
            check(output, reference)
            (tmp_path / f"expected_{case}.bin").write_bytes(raw(output))
    finally:
        cudnn.set_stream(cudnn_handle, previous)
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            dict(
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
    assert "SMALL_DENSE_NO_TORCH_REPLAY_OK" in result.stdout
