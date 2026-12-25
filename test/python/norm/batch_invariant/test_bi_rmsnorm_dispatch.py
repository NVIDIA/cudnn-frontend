# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Engine selection under the BATCH_INVARIANT numerical note."""

import contextlib
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

import cudnn
from bi_rmsnorm_utils import (
    EPS,
    adversarial,
    build,
    build_block_quant,
    build_quant,
    centered_weight,
    exact,
    exact_block_quant,
    exact_quant,
    residual_sum,
    scale_operand,
    weight,
    zero_centered_weight,
)

pytestmark = pytest.mark.L0


def test_note_selects_the_engine(bi_device):
    x = adversarial(8, 1024, torch.bfloat16, 1, bi_device)
    w = weight(1024, torch.bfloat16, 2, bi_device)
    assert build(x, w)[0].selected_engine.name == "batch_invariant_rmsnorm"
    plain = build(x, w, note=False)[0]
    assert plain.selected_engine is None or plain.selected_engine.name != "batch_invariant_rmsnorm"


def _graph(x, w, *, bias=None, constant_eps=False, compute=cudnn.data_type.FLOAT):
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=compute)
    xt = graph.tensor_like(x)
    wt = graph.tensor_like(w.view(1, -1))
    bt = graph.tensor_like(bias.view(1, -1)) if bias is not None else None
    if constant_eps:
        et = graph.tensor_scalar(1e-6, cudnn.scalar_type.COMPILE_TIME_CONST).set_data_type(cudnn.data_type.FLOAT)
    else:
        et = graph.tensor_like(torch.full((1, 1), 1e-6, dtype=torch.float32), name="epsilon")
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=xt, scale=wt, bias=bt, epsilon=et)
    y.set_output(True).set_data_type(x.dtype)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    return graph


def test_pdl_requires_the_note(bi_device):
    """``enable_pdl`` asks for the batch-invariant engine's launch; without the note no engine takes it."""
    x = adversarial(8, 1024, torch.bfloat16, 5, bi_device)
    w = weight(1024, torch.bfloat16, 6, bi_device)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="enable_pdl"):
        build(x, w, note=False, pdl=True)


#: The probe of :func:`test_pdl_follows_the_process_opt_out`: the PDL launch of every kernel of a built plan whose
#: rmsnorm sets ``enable_pdl``.
_PDL_PROBE = """
import sys

import torch

sys.path.insert(0, sys.argv[2])
from bi_rmsnorm_utils import adversarial, build, weight

device = torch.device("cuda", int(sys.argv[1]))
torch.cuda.set_device(device)
graph, run = build(adversarial(8, 1024, torch.bfloat16, 5, device), weight(1024, torch.bfloat16, 6, device), pdl=True)
run()
torch.cuda.synchronize()
print(sorted({kernel.config.pdl for kernel in graph._compiled_plans[0].kernels.values()}))
"""


@pytest.mark.parametrize("disabled", [False, True], ids=["default", "disabled"])
def test_pdl_follows_the_process_opt_out(bi_device, tmp_path, disabled):
    """``enable_pdl`` launches with PDL unless ``CUDNN_FRONTEND_DISABLE_PDL=1``, which every graph-API plan honours. The
    probe runs in a fresh process: the variable is read when the plan is built, and the compiled cache keys on it."""
    probe = tmp_path / "pdl_probe.py"
    probe.write_text(_PDL_PROBE)
    env = {**os.environ, "CUDNN_FRONTEND_DISABLE_PDL": "1" if disabled else "0"}
    run = subprocess.run([sys.executable, str(probe), str(bi_device.index), str(Path(__file__).parent)], capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().splitlines()[-1] == str([not disabled])


@pytest.mark.cpu_only_test
def test_pdl_is_a_bool():
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    x = graph.tensor(dim=[8, 64], stride=[64, 1], data_type=cudnn.data_type.BFLOAT16)
    w = graph.tensor(dim=[1, 64], stride=[64, 1], data_type=cudnn.data_type.BFLOAT16)
    eps = graph.tensor(dim=[1, 1], stride=[1, 1], data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
    with pytest.raises(TypeError, match="enable_pdl"):
        graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=x, scale=w, bias=None, epsilon=eps, enable_pdl=1)


@pytest.mark.parametrize("case", ["bias", "hidden-beyond-the-largest-class", "constant-epsilon", "fp64-compute"])
def test_unsupported_graph_raises_instead_of_falling_back(bi_device, case):
    from cudnn.norm.batch_invariant._spec import MAX_ELEMENTS_PER_THREAD, MAX_LANES

    hidden = MAX_LANES * MAX_ELEMENTS_PER_THREAD + 8 if case == "hidden-beyond-the-largest-class" else 1024
    x = adversarial(8, hidden, torch.bfloat16, 3, bi_device)
    w = weight(hidden, torch.bfloat16, 4, bi_device)
    compute = cudnn.data_type.DOUBLE if case == "fp64-compute" else cudnn.data_type.FLOAT
    graph = _graph(x, w, bias=w.clone() if case == "bias" else None, constant_eps=case == "constant-epsilon", compute=compute)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        graph.build([cudnn.heur_mode.A])


@pytest.mark.cpu_only_test
def test_an_fp32_sum_of_fp32_rows_is_the_rounded_class():
    """Rounding an FP32 sum to FP32 changes nothing, so the FP32-sum form of FP32 rows is the rounded class itself."""
    from cudnn.norm.batch_invariant._spec import class_for

    assert class_for(2048, "fp32", residual=True, fp32_sum=True) == class_for(2048, "fp32", residual=True)
    assert class_for(2048, "bf16", residual=True, fp32_sum=True).name.endswith(",residual-fp32]")


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("zero_centered", ["fp32", "bf16", "fp16"])
def test_a_zero_centered_scale_names_its_rounding(zero_centered):
    """A zero-centered scale ``1 + w`` names the dtype it is rounded to in the class, and keeps the lanes and granules of
    the class without it."""
    from cudnn.norm.batch_invariant._spec import class_for

    plain = class_for(4096, "bf16", residual=True, fp32_sum=True)
    cls = class_for(4096, "bf16", residual=True, fp32_sum=True, zero_centered=zero_centered)
    assert cls.name == plain.name.replace(",residual-fp32", f",zero-centered-{zero_centered},residual-fp32")
    assert (cls.vector, cls.lanes) == (plain.vector, plain.lanes)
    with pytest.raises(NotImplementedError, match="zero-centered"):
        class_for(4096, "bf16", zero_centered="fp64")


def _zero_centered_graph(x, w, *, residual=None, add_dtype=cudnn.data_type.FLOAT, one="constant", swap=False, twice=False, note=True):
    """An RMSNorm graph of ``x`` (with ``residual``, of the FP32 sum ``x + residual``) scaled by ``w + 1`` declared
    ``add_dtype``, and ``(X, Y, epsilon, the offset an execute may bind or None, pack)``. ``one`` is ``"constant"`` (a
    ``RUNTIME_PARAM``), ``"compile-time"`` (a ``COMPILE_TIME_CONST``), ``"host"`` (an FP32 tensor bound at execute),
    ``"fp16-host"`` or a ``RUNTIME_PARAM`` value; ``swap`` adds ``1 + w``, ``twice`` adds 1 again to the sum."""
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor(name="X", dim=x.size(), stride=x.stride(), data_type=x.dtype)
    norm_in, pack = xt, {xt: x}
    if residual is not None:
        rt, norm_in, st = residual_sum(graph, xt, x, residual, fp32_sum=True)
        pack.update({rt: residual, st: torch.empty_like(x)})
    if one in ("constant", "host"):
        scale, w_pack = scale_operand(graph, x, w, "fp32", host_one=one == "host", swap=swap)
        pack.update(w_pack)
    else:
        wt = graph.tensor(name="scale", dim=[1, w.numel()], stride=[w.numel(), 1], data_type=w.dtype)
        pack[wt] = w.view(1, -1)
        if one == "fp16-host":
            offset = torch.ones((1, 1), dtype=torch.float16)
            ot = graph.tensor_like(offset, name="one")
            pack[ot] = offset
        elif one == "compile-time":
            ot = graph.tensor_scalar(1.0, cudnn.scalar_type.COMPILE_TIME_CONST).set_dim([1, 1]).set_stride([1, 1]).set_data_type(cudnn.data_type.FLOAT)
        else:
            ot = graph.tensor_scalar(float(one), cudnn.scalar_type.RUNTIME_PARAM).set_dim([1, 1]).set_stride([1, 1]).set_data_type(cudnn.data_type.FLOAT)
        scale = graph.add(a=wt, b=ot, name="zero_centered")
    if twice:
        again = graph.tensor_scalar(1.0, cudnn.scalar_type.RUNTIME_PARAM).set_dim([1, 1]).set_stride([1, 1]).set_data_type(cudnn.data_type.FLOAT)
        scale.set_data_type(cudnn.data_type.FLOAT)
        scale = graph.add(a=scale, b=again, name="zero_centered_again")
    scale.set_data_type(add_dtype).set_dim([1, w.numel()]).set_stride([w.numel(), 1])
    et = graph.tensor_like(torch.full((1, 1), EPS, dtype=torch.float32), name="epsilon")
    pack[et] = torch.full((1, 1), EPS, dtype=torch.float32)
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=norm_in, scale=scale, bias=None, epsilon=et)
    y.set_output(True).set_data_type(x.dtype)
    pack[y] = torch.empty_like(x)
    if note:
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    return graph, (xt, y, et, graph.tensors.get("one"), pack)


@pytest.mark.parametrize("one", ["constant", "compile-time", "host"])
@pytest.mark.parametrize("swap", [False, True], ids=["w-plus-1", "1-plus-w"])
def test_a_zero_centered_offset_must_be_1(bi_device, one, swap):
    """A 1 declared as a ``COMPILE_TIME_CONST`` or a ``RUNTIME_PARAM``, or bound at execute, in either operand order,
    computes the class over ``1 + w``. An offset an execute may set is read at every execute, bound by tensor, by UID
    or in order: another value, another dtype, or an empty buffer (null or not, its emptiness known by its own geometry
    or by its DLPack capsule alone), raises."""
    from determinism_utils import assert_bitwise

    x = adversarial(8, 1024, torch.bfloat16, 7, bi_device)
    w = centered_weight(1024, torch.bfloat16, 8, bi_device)
    graph, (_, y, _, offset, pack) = _zero_centered_graph(x, w, one=one, swap=swap)
    graph.build([cudnn.heur_mode.A])
    assert graph.selected_engine.name == "batch_invariant_rmsnorm"
    expected = {"y": exact(x, zero_centered_weight(w, "fp32"))[0]}
    graph.execute(pack)
    assert_bitwise({"y": pack[y]}, expected, "offset of 1")
    if offset is None:
        return
    rejected = (
        (torch.full((1, 1), 2.0), "offset of 1"),
        (torch.ones((1, 1), dtype=torch.float64), "host FP32 scalar"),
        (torch.empty((1, 0)), "host FP32 scalar"),
        (torch.ones(1, 4)[:, 1:1], "host FP32 scalar"),
        (_HostCapsuleOnly(np.ones((1, 4), np.float32)[:, 1:1]), "host FP32 scalar"),
    )
    for value, error in rejected:
        with pytest.raises(ValueError, match=error):
            graph.execute({**pack, offset: value})
        with pytest.raises(ValueError, match=error):
            graph.execute({t.get_uid(): buffer for t, buffer in {**pack, offset: value}.items()})
        bound = {**pack, offset: value}
        with pytest.raises(ValueError, match=error):
            graph.execute(tuple(bound.values()), tensor_uids=[t.get_uid() for t in bound])
    pack[y].zero_()
    graph.execute({**pack, offset: torch.ones((1, 1))})
    assert_bitwise({"y": pack[y]}, expected, "an offset of 1 bound at execute")


class _ArrayInterfaceOnly:
    """A buffer described by its ``__cuda_array_interface__`` alone: no ``device`` attribute and no DLPack."""

    def __init__(self, tensor):
        self.__cuda_array_interface__ = tensor.__cuda_array_interface__
        self.storage = tensor


def _export(tensor, stream):
    """``tensor``'s DLPack capsule, exported on its own device: torch exports a CUDA tensor only from its device."""
    with torch.cuda.device(tensor.device) if tensor.is_cuda else contextlib.nullcontext():
        return tensor.__dlpack__(stream=stream)


class _CapsuleOnly:
    """A buffer described by its ``__dlpack__`` capsule alone: no ``device``, ``__dlpack_device__`` or array interface."""

    def __init__(self, tensor):
        self.storage = tensor

    def __dlpack__(self, stream=None):
        return _export(self.storage, stream)


class _HostCapsuleOnly:
    """A host buffer described by its ``__dlpack__`` capsule alone, over a NumPy array, whose empty views keep a
    non-null pointer."""

    def __init__(self, array):
        self.storage = array

    def __dlpack__(self, stream=None):
        return self.storage.__dlpack__()  # a host capsule takes no stream


class _OpaqueTensorLike:
    """A buffer with torch-style metadata (``shape``, ``dtype``, ``data_ptr()``, ``stride()``) and no device or protocol."""

    def __init__(self, tensor):
        self.storage = tensor
        self.shape = tensor.shape
        self.dtype = tensor.dtype

    def data_ptr(self):
        return self.storage.data_ptr()

    def stride(self):
        return self.storage.stride()


class _TensorLike(_OpaqueTensorLike):
    """:class:`_OpaqueTensorLike` with a ``__dlpack__`` capsule, the only place it names its device."""

    def __dlpack__(self, stream=None):
        return _export(self.storage, stream)


class _NumericDevice:
    """A DLPack producer whose ``device`` spells its kind as the DLPack code (kDLCUDA 2, kDLCPU 1), consistent with its
    ``__dlpack_device__()`` and capsule."""

    def __init__(self, tensor):
        self.storage = tensor
        self.device = types.SimpleNamespace(type=2 if tensor.is_cuda else 1, index=tensor.device.index or 0)

    def __dlpack_device__(self):
        return self.device.type, self.device.index

    def __dlpack__(self, stream=None):
        return _export(self.storage, stream)


class _CudaKindWithoutOrdinal(_OpaqueTensorLike):
    """:class:`_OpaqueTensorLike` whose ``device`` names CUDA (``kind``) without an ordinal (``index`` absent or None),
    with ``__dlpack_device__()`` naming ``claimed`` when it is not None."""

    def __init__(self, tensor, kind, index, claimed):
        super().__init__(tensor)
        self.device = types.SimpleNamespace(type=kind) if index == "absent" else types.SimpleNamespace(type=kind, index=None)
        if claimed is not None:
            self.__dlpack_device__ = lambda: (2, claimed)


def _bare_address(tensor):
    return tensor.data_ptr()


PRODUCERS = [_ArrayInterfaceOnly, _CapsuleOnly, _TensorLike, _NumericDevice, _OpaqueTensorLike, _bare_address]
PRODUCER_IDS = ["array-interface", "dlpack-capsule", "tensor-like", "numeric-device", "opaque-tensor-like", "bare-address"]


@pytest.mark.parametrize("producer", PRODUCERS, ids=PRODUCER_IDS)
@pytest.mark.parametrize("what", ["offset", "epsilon"])
def test_a_buffer_without_device_metadata_is_read_on_the_host_only_from_host_memory(bi_device, monkeypatch, producer, what):
    """A buffer that names its device by one protocol alone, as a DLPack code, by none, or a bare address: as X on the
    device it computes the class; as a host scalar (the offset, epsilon) over CUDA storage it is rejected without being
    read on the host, and over host memory it is read."""
    import ctypes

    from cudnn.norm.batch_invariant import engine

    from determinism_utils import assert_bitwise

    x = adversarial(8, 1024, torch.float16, 7, bi_device)
    w = centered_weight(1024, torch.float16, 8, bi_device)
    graph, (xt, y, et, offset, pack) = _zero_centered_graph(x, w, one="host")
    graph.build([cudnn.heur_mode.A])
    assert graph.selected_engine.name == "batch_invariant_rmsnorm"
    graph.execute({**pack, xt: producer(x)})
    assert_bitwise({"y": pack[y]}, {"y": exact(x, zero_centered_weight(w, "fp32"))[0]}, "an X known by one protocol")

    device_scalar = torch.ones((1, 1), device=bi_device)

    def host_read(ptr):
        assert ptr != device_scalar.data_ptr(), "the plan read CUDA storage on the host"
        return ctypes.c_float.from_address(ptr)

    monkeypatch.setattr(engine, "ctypes", types.SimpleNamespace(c_float=types.SimpleNamespace(from_address=host_read)))
    scalar = {"offset": offset, "epsilon": et}[what]
    with pytest.raises(ValueError, match="host FP32 scalar"):
        graph.execute({**pack, scalar: producer(device_scalar)})
    if producer is _ArrayInterfaceOnly:
        return  # host memory has no array interface
    host_scalar = pack[scalar].clone()
    pack[y].zero_()
    graph.execute({**pack, scalar: producer(host_scalar)})
    assert_bitwise({"y": pack[y]}, {"y": exact(x, zero_centered_weight(w, "fp32"))[0]}, "a host scalar without device metadata")


@pytest.mark.parametrize("index", ["absent", "none"])
@pytest.mark.parametrize("kind", ["cuda", 2], ids=["cuda", "kDLCUDA"])
def test_a_cuda_device_without_an_ordinal_defers_to_the_protocol_or_the_runtime(bi_device, kind, index):
    """A buffer whose ``device`` names CUDA without an ordinal is on the device its ``__dlpack_device__()`` names (one
    the plan is not for is rejected before launch), else the device the runtime records for its pointer (it computes
    the class); never on GPU 0 by default."""
    from determinism_utils import assert_bitwise

    x = adversarial(8, 1024, torch.float16, 7, bi_device)
    w = centered_weight(1024, torch.float16, 8, bi_device)
    graph, (xt, y, _, _, pack) = _zero_centered_graph(x, w, one="host")
    graph.build([cudnn.heur_mode.A])
    claimed = bi_device.index + 1
    with pytest.raises(ValueError, match=f"must be on CUDA device {bi_device.index}"):
        graph.execute({**pack, xt: _CudaKindWithoutOrdinal(x, kind, index, claimed)})
    graph.execute({**pack, xt: _CudaKindWithoutOrdinal(x, kind, index, None)})
    assert_bitwise({"y": pack[y]}, {"y": exact(x, zero_centered_weight(w, "fp32"))[0]}, "the device the runtime records")


@pytest.mark.parametrize("producer", PRODUCERS[:4], ids=PRODUCER_IDS[:4])
def test_a_buffer_on_another_gpu_named_by_one_protocol_alone_is_rejected(bi_device, producer):
    """X on another GPU than the plan's, its device named by its array interface, its DLPack capsule alone or as a
    DLPack code, is rejected for the device it is on."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    other = torch.device("cuda", (bi_device.index + 1) % torch.cuda.device_count())
    x = adversarial(8, 1024, torch.float16, 7, bi_device)
    w = centered_weight(1024, torch.float16, 8, bi_device)
    graph, (xt, _, _, _, pack) = _zero_centered_graph(x, w, one="host")
    graph.build([cudnn.heur_mode.A])
    with pytest.raises(ValueError, match=f"must be on CUDA device {bi_device.index}"):
        graph.execute({**pack, xt: producer(x.to(other))})


@pytest.mark.parametrize("case", ["fp64-sum", "fp16-offset", "offset-of-2", "offset-added-twice"])
def test_unsupported_zero_centered_scales_raise(bi_device, case):
    """A zero-centered scale rounded to a dtype the class does not define, an offset bound at execute in another dtype
    than FP32, an offset other than 1, and an offset added twice are declined."""
    x = adversarial(8, 1024, torch.bfloat16, 9, bi_device)
    w = centered_weight(1024, torch.bfloat16, 10, bi_device)
    # The graph and the engine's reason; the analyzer describes no offset other than one 1.
    kwargs, reason = {
        "fp64-sum": (dict(add_dtype=cudnn.data_type.DOUBLE), "rounds a zero-centered scale"),
        "fp16-offset": (dict(one="fp16-host"), "read at execute to be an FP32 scalar"),
        "offset-of-2": (dict(one=2.0), "requires a single RMSNorm forward node"),
        "offset-added-twice": (dict(twice=True), "requires a single RMSNorm forward node"),
    }[case]
    graph, _ = _zero_centered_graph(x, w, **kwargs)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=reason):
        graph.build([cudnn.heur_mode.A])


@pytest.mark.parametrize("note", [True, False], ids=["note", "no-note"])
def test_a_residual_add_with_a_zero_centered_scale(bi_device, note):
    """A graph of a residual add into X and a zero-centered scale: under the note its backend verdict waits for plan
    selection, where the batch-invariant engine serves it; without the note the extended affine rule, which fuses no add
    into X, leaves it to the classic validation."""
    from cudnn._norm_validate import validate_graph
    from cudnn.norm.graph_analyzer import analyze

    x = adversarial(8, 1024, torch.bfloat16, 11, bi_device)
    r = adversarial(8, 1024, torch.bfloat16, 12, bi_device)
    w = centered_weight(1024, torch.bfloat16, 13, bi_device)
    graph, _ = _zero_centered_graph(x, w, residual=r, note=note)
    graph.validate()
    facts = analyze(graph)
    assert facts.zero_centered_gamma and facts.x_addends
    assert validate_graph(graph) is note
    if note:
        graph.build([cudnn.heur_mode.A])
        assert graph.selected_engine.name == "batch_invariant_rmsnorm"


def _declared_launch(graph):
    """``(plan, knobs, launch)`` of a graph's plan at its declared rows, once the graph has executed (which compiles
    the plan)."""
    (plan,) = graph._compiled_plans.values()
    knobs = next(k for k, compiled in plan.kernels.items() if compiled is plan.declared.compiled)
    return plan, knobs, plan.declared


#: Persistent launches of many row groups: (rows, hidden, recipe or None, residual add of the FP32 sum).
PERSISTENT_LAUNCHES = [
    pytest.param(16384, 512, "nvfp4", True, id="nvfp4-add-fp32-h512"),
    pytest.param(16384, 8192, "fp8", False, id="fp8-h8192"),
]


def _persistent_graph(device, rows, hidden, recipe, residual):
    x = adversarial(rows, hidden, torch.bfloat16, 31, device)
    w = weight(hidden, torch.bfloat16, 32, device)
    r = adversarial(rows, hidden, torch.bfloat16, 33, device) if residual else None
    if recipe == "fp8":
        quant = dict(fmt="e4m3", op="div", leaf=torch.float32)
        graph, run = build_quant(x, w, training=True, **quant)
        return graph, run, lambda: exact_quant(x, w, **quant)
    graph, run = build_block_quant(x, w, recipe=recipe, residual=r, fp32_sum=residual, training=True)
    return graph, run, lambda: exact_block_quant(x, w, recipe=recipe, residual=r, fp32_sum=residual)


@pytest.mark.parametrize("rows, hidden, recipe, residual", PERSISTENT_LAUNCHES)
def test_a_persistent_grid_fits_its_compiled_kernel(bi_device, monkeypatch, tmp_path, rows, hidden, recipe, residual):
    """A persistent launch holds no more CTAs than the device holds of its compiled kernel, by the driver's occupancy
    query on the kernel's device image, nor more than the estimate; and where the kernel holds fewer, the grid that fits
    computes the class."""
    from cudnn.frost.compiled_cache import device_binary
    from cudnn.norm.batch_invariant._schedule import grid_for

    from determinism_utils import assert_bitwise

    # The device image comes from a persisted entry: compile into an empty cache, past the in-process memo, which would
    # hand out a kernel compiled earlier with the cache disabled and no image.
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE", str(tmp_path))
    monkeypatch.delenv("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", raising=False)
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "0")
    graph, run, expected = _persistent_graph(bi_device, rows, hidden, recipe, residual)
    assert_bitwise(run(), expected(), "the grid of the compiled kernel")
    plan, knobs, launch = _declared_launch(graph)
    assert knobs.persistent and not knobs.one_wave
    assert device_binary(launch.compiled.launch)[:4] == b"\x7fELF"
    ctas = plan._ctas[knobs]
    estimate = grid_for(knobs, plan.cls, rows, plan.part, plan.sm_count)
    assert launch.grid == min(estimate, ctas * plan.sm_count // knobs.cluster)


def test_a_persistent_grid_follows_the_occupancy_query(bi_device, monkeypatch):
    """The grid takes the CTAs per SM the occupancy query reports for the compiled kernel, and computes the class at
    one CTA per SM; without the kernel's device image the estimate's grid stays."""
    import cudnn._device
    from cudnn.frost import compiled_cache
    from cudnn.norm.batch_invariant._schedule import grid_for

    from determinism_utils import assert_bitwise

    rows, hidden, recipe, residual = PERSISTENT_LAUNCHES[0].values
    # Any image reaches the mocked query, whether or not the cache keeps the kernel's.
    monkeypatch.setattr(compiled_cache, "device_binary", lambda compiled: b"\x7fELF")
    monkeypatch.setattr(cudnn._device, "kernel_occupancy", lambda binary, device, threads, shared: 1)
    graph, run, expected = _persistent_graph(bi_device, rows, hidden, recipe, residual)
    assert_bitwise(run(), expected(), "one CTA per SM")
    plan, knobs, launch = _declared_launch(graph)
    assert launch.grid == plan.sm_count // knobs.cluster
    monkeypatch.setattr(compiled_cache, "device_binary", lambda compiled: None)
    graph, run, _ = _persistent_graph(bi_device, rows, hidden, recipe, residual)
    run()
    plan, knobs, launch = _declared_launch(graph)
    assert plan._ctas[knobs] is None
    assert launch.grid == grid_for(knobs, plan.cls, rows, plan.part, plan.sm_count)


@pytest.mark.cpu_only_test
def test_classes_of_one_cta_keep_their_lanes():
    """Every class of at most 65536 elements keeps the granule and lane count it had before rows could span a cluster,
    so its bits are unchanged."""
    from cudnn.norm.batch_invariant import class_for

    for in_dtype, element_bytes in (("bf16", 2), ("fp16", 2), ("fp32", 4)):
        per_lane = 4 * 16 // element_bytes
        for hidden in range(1, 65537):
            vector = min(hidden & -hidden, 16 // element_bytes)
            granules = hidden // vector
            lanes = min(1 << (granules.bit_length() - 1), max(32, min(1024, 1 << (max(1, hidden // per_lane).bit_length() - 1))))
            if -(-granules // lanes) * vector > 64:
                continue  # not a class before: a single CTA could not hold the row
            cls = class_for(hidden, in_dtype)
            assert (cls.vector, cls.lanes) == (vector, lanes), f"{in_dtype} H={hidden}"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("pdl", [False, True], ids=["no-pdl", "pdl"])
@pytest.mark.parametrize("residual", [False, True], ids=["rmsnorm", "add-rmsnorm"])
@pytest.mark.parametrize("recipe", [None, "tensor", "nvfp4", "nvfp4_b32", "mx", "fp8_1x128"], ids=["y", "tensor", "nvfp4", "nvfp4_b32", "mx", "fp8_1x128"])
def test_classes_reach_every_scheduled_placement(residual, recipe, pdl):
    """A plan built for row-count overrides compiles the placements ``reachable`` lists, so the list holds every one
    ``choose`` returns, with and without PDL (which packs short rows differently): every row count up to 2048, then
    every 13th up to beyond the most waves a rule tests."""
    from cudnn.norm.batch_invariant import class_for
    from cudnn.norm.batch_invariant._heuristic import PART_TABLE, choose, reachable
    from cudnn.norm.batch_invariant._spec import QuantEpilogue

    quant = {
        None: None,
        "tensor": QuantEpilogue("tensor", "e4m3", "mul_rcp", "fp32"),
        "nvfp4": QuantEpilogue("nvfp4", "e2m1", "gs", "fp32"),
        "nvfp4_b32": QuantEpilogue("nvfp4_b32", "e2m1", "gs", "fp32"),
        "mx": QuantEpilogue("mx", "e4m3", "", "fp32"),
        "fp8_1x128": QuantEpilogue("fp8_1x128", "e4m3", "", "bf16"),
    }[recipe]
    part = PART_TABLE["sm_100"]
    rows = [*range(1, 2048), *range(2048, 2**17, 13)]
    for hidden in (64, 256, 512, 1024, 4096, 7168, 32768):
        if quant is not None and quant.block and hidden % quant.block:
            continue
        cls = class_for(hidden, "bf16", residual, quant)
        placements = reachable(cls, part, part.sm_count, pdl)
        assert {choose(cls, r, part, part.sm_count, pdl) for r in rows} <= placements, cls.name


@pytest.mark.cpu_only_test
def test_blocks_of_128_stay_in_one_warp():
    """Every placement of the 1x128 FP8 classes holds each block's granules at one slot of consecutive lanes, aligned to
    the block, of one warp of one CTA: the kernel takes a block's maximum as a butterfly over ``128 / V`` lanes, which
    reads another block's lanes otherwise. Rows of fewer than 32 lanes share warps (host only)."""
    from cudnn.norm.batch_invariant import class_for
    from cudnn.norm.batch_invariant._knobs import knob_space
    from cudnn.norm.batch_invariant._spec import QuantEpilogue

    quant = QuantEpilogue("fp8_1x128", "e4m3", "", "fp32")
    for in_dtype in ("bf16", "fp32"):
        for hidden in (128, 384, 1024, 4096, 7168, 65536, 131072):
            cls = class_for(hidden, in_dtype, quant=quant)
            per_block = 128 // cls.vector
            g = np.arange(cls.granules)
            lane, j = g % cls.lanes, g // cls.lanes
            for knobs in knob_space(cls):
                cta_lanes = cls.lanes // knobs.cluster
                t, i = (lane % cta_lanes) % knobs.threads_per_row, (lane % cta_lanes) // knobs.threads_per_row
                for row in range(min(2, knobs.rows_per_cta)):
                    thread = row * knobs.threads_per_row + t
                    where = np.stack([lane // cta_lanes, thread // 32, i, j], axis=1).reshape(-1, per_block, 4)
                    warp_lane = (thread % 32).reshape(-1, per_block)
                    assert (where == where[:, :1]).all(), f"{cls.name} {knobs}: a block spans CTAs, warps or slots"
                    assert (warp_lane == warp_lane[:, :1] + np.arange(per_block)).all() and (warp_lane[:, 0] % per_block == 0).all(), f"{cls.name} {knobs}"


def _driver_error(status: str) -> RuntimeError:
    """The error the DSL's occupancy query raises when the driver returns ``status``."""
    from cuda.bindings import driver
    from cutlass.utils import HardwareInfo

    try:
        object.__new__(HardwareInfo)._checkCudaErrors((getattr(driver.CUresult, status),))
    except RuntimeError as exc:
        return exc
    raise AssertionError(f"{status} raised nothing")


@pytest.fixture
def cluster_driver(monkeypatch):
    """``install(answer)`` makes the driver's cluster-occupancy query return ``answer(size)``, or raise what it raises."""
    import cutlass.utils

    from cudnn.norm.batch_invariant import _schedule

    def install(answer):
        class Driver:
            def __init__(self, device_id):
                pass

            def get_max_active_clusters(self, size):
                return answer(size)

        monkeypatch.setattr(cutlass.utils, "HardwareInfo", Driver)
        _schedule._active_clusters.cache_clear()

    yield install
    _schedule._active_clusters.cache_clear()


@pytest.mark.parametrize("refusal", ["no-clusters", "invalid-size"])
def test_rows_fit_the_device_cluster_limit(bi_device, cluster_driver, refusal):
    """On a device that co-schedules clusters of at most 8 CTAs, whether the driver reports no larger clusters or rejects
    their size, every row that 8 CTAs hold gets a placement of at most 8, at every row count an override can reach, and
    a row that needs more declines."""
    from cudnn.norm.batch_invariant import _schedule
    from cudnn.norm.batch_invariant._heuristic import reachable
    from cudnn.norm.batch_invariant._spec import CTA_LANES, class_for

    rejected = _driver_error("CUDA_ERROR_INVALID_CLUSTER_SIZE")

    def answer(size):
        if size <= 8:
            return 1
        if refusal == "invalid-size":
            raise rejected
        return 0

    cluster_driver(answer)
    for in_dtype in ("bf16", "fp16", "fp32"):
        for hidden in (16384, 65536, 65537, 131072, 524288, 524289):
            cls = class_for(hidden, in_dtype)
            for rows in (1, 64, 32768):
                if cls.lanes > 8 * CTA_LANES:
                    with pytest.raises(NotImplementedError, match="at most 8"):
                        _schedule.select_schedule(rows, hidden, in_dtype, bi_device.index)
                else:
                    assert _schedule.select_schedule(rows, hidden, in_dtype, bi_device.index).knobs.cluster <= 8
            if cls.lanes <= 8 * CTA_LANES:
                assert max(k.cluster for k in reachable(cls, *_schedule.part_for(bi_device.index, cls))) <= 8


def test_cluster_limit_query(bi_device, cluster_driver, caplog):
    """A device with its part's SM count runs the part's largest cluster; if the driver cannot answer, the part's limit
    holds, with a warning."""
    from cudnn.norm.batch_invariant import _schedule
    from cudnn.norm.batch_invariant._spec import class_for

    cls = class_for(131072, "bf16")
    part, sm_count = _schedule.part_for(bi_device.index, cls)
    nominal = _schedule.PART_TABLE[part.family]
    if sm_count >= nominal.sm_count:
        assert part.max_cluster == nominal.max_cluster

    failed = _driver_error("CUDA_ERROR_NOT_PERMITTED")

    def fail(size):
        raise failed

    cluster_driver(fail)
    assert _schedule.part_for(bi_device.index, cls)[0] == nominal
    assert "could not query occupancy" in caplog.text


def test_a_plan_keeps_the_cluster_limit_it_was_built_with(bi_device, cluster_driver):
    """A plan launches every row count with the cluster limit its placements were compiled for, even when the device's
    answer changes after the build: here the query fails during the build and reports 8 CTAs later."""
    from determinism_utils import assert_bitwise

    failed = _driver_error("CUDA_ERROR_UNKNOWN")

    def fail(size):
        raise failed

    hidden, most = 131072, 8
    x = adversarial(most, hidden, torch.bfloat16, 81, bi_device)
    w = weight(hidden, torch.bfloat16, 82, bi_device)
    cluster_driver(fail)
    _, run = build(x, w, override=True)
    cluster_driver(lambda size: 0 if size > 8 else 1)
    for rows in (1, 2, most):
        y_ref, _ = exact(x[:rows], w)
        assert_bitwise(run(rows), {"y": y_ref}, f"{rows} rows through overrides")


def test_rows_of_one_cta_never_query_the_cluster_limit(bi_device, cluster_driver):
    """Building a graph whose rows no placement spreads over a cluster loads no occupancy module, so it waits for no
    work queued on the device."""

    def query(size):
        raise AssertionError("the cluster limit was queried")

    cluster_driver(query)
    x = adversarial(8, 8192, torch.bfloat16, 5, bi_device)
    w = weight(8192, torch.bfloat16, 6, bi_device)
    assert build(x, w)[0].selected_engine.name == "batch_invariant_rmsnorm"
