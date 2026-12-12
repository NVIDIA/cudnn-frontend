# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""graph.serialize() bytes must not depend on the process or the GPU ordinal.

Consumers embed the blob in compiled artifacts (for example XLA HLO) and key caches on its hash.
"""

import os
import re
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.L0

_CHILD = r"""
import sys
import cudnn
import torch

ordinal = int(sys.argv[1])
torch.cuda.set_device(ordinal)
graph = cudnn.pygraph(
    io_data_type=cudnn.data_type.HALF,
    intermediate_data_type=cudnn.data_type.FLOAT,
    compute_data_type=cudnn.data_type.FLOAT,
)
if sys.argv[2] == "conv":
    x = graph.tensor(dim=[2, 8, 16, 16], stride=[2048, 1, 128, 8], data_type=cudnn.data_type.HALF)
    w = graph.tensor(dim=[16, 8, 3, 3], stride=[72, 1, 24, 8], data_type=cudnn.data_type.HALF)
    graph.conv_fprop(image=x, weight=w, padding=[1, 1], stride=[1, 1], dilation=[1, 1]).set_output(True)
else:
    b, h, s, d = 2, 8, 512, 128
    stride = [h * s * d, s * d, d, 1]
    q = graph.tensor(dim=[b, h, s, d], stride=stride, data_type=cudnn.data_type.HALF)
    k = graph.tensor_like(q)
    v = graph.tensor_like(q)
    o, _ = graph.sdpa(q=q, k=k, v=v, generate_stats=True, attn_scale=0.088, use_causal_mask=True)
    o.set_output(True).set_dim([b, h, s, d]).set_stride(stride)
graph.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
sys.stdout.buffer.write(bytes(graph.serialize()))
"""

_RAW_DATA = re.compile(rb'"rawData":"[^"]*"')
# Direct member of the backend's GPUProfile object, which holds only scalars and arrays.
_PROFILE_DEVICE_ID = re.compile(rb'"GPUProfile":\{[^{}]*?"cudaDeviceId":(\d+)')
_PYTHON_PLAN_MAGIC = b"CUDNN_FE_PYPLAN"


def _visible_devices():
    """Device tokens the parent may use, in its own ordinal order (honors CUDA_VISIBLE_DEVICES)."""
    configured = os.environ.get("CUDA_VISIBLE_DEVICES")
    if configured is not None:
        # CUDA stops at the first invalid entry, so only the first device_count() tokens are visible.
        return [token.strip() for token in configured.split(",")][: torch.cuda.device_count()]
    return [str(i) for i in range(torch.cuda.device_count())]


def _serialize(visible, ordinal, graph):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(visible))
    out = subprocess.run([sys.executable, "-c", _CHILD, str(ordinal), graph], env=env, capture_output=True, check=True)
    return out.stdout


def _without_kernel_params(blob):
    # The backend leaves uninitialized host memory in kernelParams.rawData.
    return _RAW_DATA.sub(b'"rawData":""', blob)


def _same_model_devices():
    names = {}
    for i in range(torch.cuda.device_count()):
        names.setdefault(torch.cuda.get_device_name(i), []).append(i)
    return next((ids for ids in names.values() if len(ids) >= 2), None)


@pytest.fixture(scope="module")
def tokens():
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    return _visible_devices()


@pytest.mark.parametrize("graph", ["conv", "sdpa"])
def test_serialize_is_process_independent(tokens, graph):
    first = _serialize(tokens[:1], 0, graph)
    second = _serialize(tokens[:1], 0, graph)
    assert _without_kernel_params(first) == _without_kernel_params(second)
    if first != second:
        pytest.xfail("backend kernelParams.rawData holds uninitialized host memory")


@pytest.mark.parametrize("graph", ["conv", "sdpa"])
def test_serialize_is_ordinal_independent(tokens, graph):
    if len(tokens) < 2:
        pytest.skip("requires two visible GPUs")
    low = _serialize(tokens[:1], 0, graph)
    high = _serialize([tokens[1], tokens[0]], 1, graph)
    assert _without_kernel_params(low) == _without_kernel_params(high)
    if high.startswith(_PYTHON_PLAN_MAGIC):
        # Python-engine plans have no backend GPUProfile; the byte comparison above is the whole check.
        if graph == "conv":
            pytest.skip("conv selected a python engine; no backend plan to check")
        return
    assert _PROFILE_DEVICE_ID.findall(high) == [b"0"]


@pytest.mark.parametrize("graph", ["conv", "sdpa"])
def test_serialize_is_gpu_independent_within_a_model(tokens, graph):
    ids = _same_model_devices()
    if ids is None:
        pytest.skip("requires two GPUs of the same model")
    first = _serialize([tokens[ids[0]]], 0, graph)
    second = _serialize([tokens[ids[1]]], 0, graph)
    assert _without_kernel_params(first) == _without_kernel_params(second)
