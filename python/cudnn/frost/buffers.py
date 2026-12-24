# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device-buffer introspection and zero-copy views over the DLPack protocol.

The engines exchange buffers with the kernels exclusively through DLPack:
caller buffers pass through untouched, and workspace carves are exposed as
:class:`DeviceView` objects built directly over (pointer, shape, dtype) —
no tensor-library dependency on the execute path.

* :func:`probe` — (ptr, shape, strides, dtype-name, device-id) of any buffer
  exposing ``__cuda_array_interface__`` or ``__dlpack__``.
* :class:`DeviceView` — a DLPack-capable view over a raw device pointer;
  what workspace carving hands to the kernel entries.
* :func:`current_sm` — the active device's SM number via ``cuda.bindings``.
"""

from __future__ import annotations

import ctypes
from contextlib import nullcontext
from functools import lru_cache
import logging
from math import prod
import re as _re
import struct
import sys
from typing import NamedTuple, Optional, Sequence, Tuple

from cudnn import _pybind_module

_LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DLPack ABI (dlpack.h v0.8 layout; the unversioned "dltensor" capsule)
# ---------------------------------------------------------------------------

_KDL_CUDA = 2


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DELETER_T = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DELETER_T),
]


_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.restype = ctypes.c_void_p
_PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_SetName = ctypes.pythonapi.PyCapsule_SetName
_PyCapsule_SetName.restype = ctypes.c_int
_PyCapsule_SetName.argtypes = [ctypes.py_object, ctypes.c_char_p]

# name -> (DLPack type code, bits); typestr -> name for the CAI path
# name -> (DLPack type code, bits). Names match how torch spells them, so one
# table serves both a dtype read off a buffer and one named in a graph.
# Sub-byte types are deliberately absent: DTYPE_ITEMSIZE below is bits // 8, so
# fp4 would land on 0 and take every byte/element conversion with it.
DTYPES = {
    "float32": (2, 32),
    "float16": (2, 16),
    "bfloat16": (4, 16),
    "float64": (2, 64),
    "int64": (0, 64),
    "int32": (0, 32),
    "int8": (0, 8),
    "uint8": (1, 8),
    "bool": (6, 8),
    "float8_e4m3fn": (10, 8),
    "float8_e5m2": (12, 8),
    "float8_e8m0fnu": (14, 8),
}
_TYPESTR = {"<f4": "float32", "<f2": "float16", "<f8": "float64", "<i8": "int64", "<i4": "int32", "|i1": "int8", "|u1": "uint8", "|b1": "bool"}
_CODE_BITS = {v: k for k, v in DTYPES.items()}

DTYPE_ITEMSIZE = {name: bits // 8 for name, (code, bits) in DTYPES.items()}
FP4_RUNTIME_DTYPES = frozenset(("code17_4", "float4_e2m1fn_x2"))


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def reordering_name(tensor) -> Optional[str]:
    """SF reorder layout name (e.g. ``F8_128x4``) of a tensor, or ``None`` (default)."""
    reordering = getattr(tensor, "reordering_type", None)
    name = getattr(reordering, "name", None)
    if name in (None, "NONE"):
        return None
    return name


def dense_span(shape, stride) -> int:
    return 1 + sum((int(extent) - 1) * int(step) for extent, step in zip(shape, stride))


def logical_storage_bytes(shape: Sequence[int], bits: int) -> int:
    """Storage bytes for a compact logical tensor, including sub-byte types."""
    total_bits = prod(int(extent) for extent in shape) * int(bits)
    if total_bits % 8:
        raise ValueError(f"logical shape {tuple(shape)} at {bits} bits per element is not byte-packable")
    return total_bits // 8


def runtime_dtype_names(dtype_name: str, bits: int) -> frozenset[str]:
    return FP4_RUNTIME_DTYPES if bits == 4 else frozenset((dtype_name,))


def operand_storage_bytes(operand) -> int:
    """Runtime span in bytes without consulting the byte-only shared dtype map."""
    if operand.dtype in FP4_RUNTIME_DTYPES:
        # Native DLPack FP4 reports a four-bit element whose C++ element_size()
        # is zero. Runtime shapes are already packed two logical values/byte.
        return int(operand.numel())
    return int(operand.numel()) * int(operand.element_size())


def dtype_name(buf) -> str:
    """Buffer dtype as a bare name ("torch.bfloat16" and "bfloat16" both map
    to "bfloat16")."""
    return str(buf.dtype).split(".")[-1]


def data_ptr(buf) -> int:
    """Device address of a tensor-like (``data_ptr()`` or the CUDA array interface)."""
    fn = getattr(buf, "data_ptr", None)
    if fn is not None:
        return fn()
    return buf.__cuda_array_interface__["data"][0]


class DeviceView:
    """Zero-copy DLPack view over a raw CUDA pointer.

    The view owns no memory — the underlying allocation (workspace or caller
    buffer) must outlive it. Row-major contiguous.

    Not a concept an engine has to learn: it is what a variant-pack slot or a
    workspace region turns into on the way to a kernel, because CuTe needs an
    object exposing ``__dlpack__`` and neither a pointer nor a Tensor record
    is one."""

    def __init__(self, ptr: int, shape, dtype: str, device_id: int):
        self._ptr = int(ptr)
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        self._device_id = int(device_id)

    def data_ptr(self) -> int:
        return self._ptr

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0

    def reshape(self, *shape):
        """Contiguous reshape (supports one ``-1`` wildcard)."""
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        numel = 1
        for s in self.shape:
            numel *= s
        wild = [i for i, s in enumerate(shape) if s == -1]
        fixed = 1
        for s in shape:
            if s != -1:
                fixed *= int(s)
        if wild:
            if len(wild) > 1 or fixed == 0 or numel % fixed:
                raise ValueError(f"cannot reshape {self.shape} to {shape}")
            shape = tuple(numel // fixed if s == -1 else int(s) for s in shape)
        else:
            if fixed != numel:
                raise ValueError(f"cannot reshape {self.shape} to {shape}")
        return DeviceView(self._ptr, shape, self.dtype, self._device_id)

    view = reshape

    def view_as(self, other):
        return self.reshape(tuple(other.shape))

    def stride(self):
        st = []
        acc = 1
        for s in reversed(self.shape):
            st.append(acc)
            acc *= s
        return tuple(reversed(st))

    def contiguous(self):
        return self  # row-major contiguous by construction

    def element_size(self) -> int:
        return DTYPE_ITEMSIZE[self.dtype]

    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    @property
    def nbytes(self) -> int:
        n = DTYPE_ITEMSIZE[self.dtype]
        for s in self.shape:
            n *= s
        return n

    def __dlpack_device__(self):
        return (_KDL_CUDA, self._device_id)

    def __dlpack__(self, *, stream=None, **_kwargs):
        """Delegate to a slot, which owns the struct it hands out.

        A view has nowhere to put a struct that must outlive the capsule: it
        cannot know when the consumer is done with it, and cute's from_dlpack
        keeps the pointer rather than copying the DLTensor. Holding the struct
        on the view and shipping a no-op deleter -- which is what this did --
        is a use-after-free the moment a consumer outlives the view.
        """
        code, bits = DTYPES[self.dtype]
        return _pybind_module.make_operand_buffer(self._ptr, list(self.shape), code, bits, self._device_id).__dlpack__()


class DeviceBuffer(DeviceView):
    """A uint8 device allocation this process owns. Allocated on the CURRENT
    context, so the caller owns the context this memory belongs to.

    No production path may own one (Rule 8: plans and engines carve scratch from
    the caller's workspace). Kept for tests that need a driver-owned allocation
    whose GC-timed release must not invalidate a stream capture."""

    def __init__(self, nbytes: int, device_id: int):
        from cuda.bindings import driver as _drv

        err, ptr = _drv.cuMemAlloc(int(nbytes))
        if int(err) != 0:
            raise RuntimeError(f"cudnn.frost: cuMemAlloc({int(nbytes)}) failed: {err}")
        super().__init__(int(ptr), (int(nbytes),), "uint8", device_id)

    def __del__(self):
        # Cyclic GC can run during someone else's CUDA graph capture. This
        # allocation is no longer live; releasing it must not invalidate that
        # capture. Relax only this thread's safety check, and always restore it.
        try:
            from cuda.bindings import driver as _drv

            ptr = getattr(self, "_ptr", 0)
            if not ptr:
                return
            err, previous = _drv.cuThreadExchangeStreamCaptureMode(_drv.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED)
            if int(err) != 0:
                _LOG.warning("cudnn.frost: cannot release DeviceBuffer: capture-mode exchange failed: %s", err)
                return
            try:
                (err,) = _drv.cuMemFree(ptr)
                if int(err) == 0:
                    self._ptr = 0
                elif err not in (_drv.CUresult.CUDA_ERROR_DEINITIALIZED, _drv.CUresult.CUDA_ERROR_NOT_INITIALIZED):
                    _LOG.warning("cudnn.frost: cuMemFree failed: %s", err)
            finally:
                err, _ = _drv.cuThreadExchangeStreamCaptureMode(previous)
                if int(err) != 0:
                    _LOG.warning("cudnn.frost: restoring capture mode failed: %s", err)
        except Exception:  # noqa: BLE001
            pass  # Interpreter teardown may already have unloaded CUDA / logging.


class BufferGeometry(NamedTuple):
    """What :func:`_dlpack_geometry` reads off a buffer. ``strides`` are in elements (None: dense row-major),
    ``dtype`` is None for a dtype ``DTYPES`` does not name, and ``device_type`` / ``device_id`` are the DLPack device
    (``kDLCUDA`` for a ``__cuda_array_interface__``).  ``itembits`` is the protocol's own bits per element, named dtype or
    not (0: not stated)."""

    ptr: int
    shape: Tuple[int, ...]
    strides: Optional[Tuple[int, ...]]
    dtype: Optional[str]
    device_id: int
    device_type: int
    itembits: int = 0


def probe(buf):
    """(ptr, shape, strides_in_elements_or_None, dtype_name, device_id) of a
    device buffer, via ``__cuda_array_interface__`` when available (torch,
    CuPy, numba) else the ``__dlpack__`` protocol.

    Raises for a buffer it cannot read. Callers that would rather have the
    geometry of a buffer whose DTYPE has no name here — fp8, fp4, anything
    sub-byte — want :func:`_dlpack_geometry`, which separates the two
    failures."""
    geometry = _dlpack_geometry(buf)
    if geometry is None:
        raise TypeError(f"buffer of type {type(buf).__name__} exposes neither __cuda_array_interface__ nor __dlpack__")
    if geometry.dtype is None:
        raise TypeError(f"unsupported buffer dtype for {type(buf).__name__}")
    return tuple(geometry[:5])


def _dlpack_geometry(buf) -> Optional[BufferGeometry]:
    """``probe``'s reading, with its two declines made distinguishable.

    Returns None when the buffer exposes neither protocol — nothing but a
    pointer will ever come out of it. Returns the geometry with ``dtype``
    set to None when the buffer IS readable but its dtype has no name in
    ``DTYPES``; dim and stride are real in that case and worth keeping.
    """
    # The common scratch buffer is a plain CUDA uint8 Tensor. Its public
    # metadata already contains the CAI facts, without constructing/parsing an
    # interface dictionary. Do not import torch or bypass a subclass's protocol.
    torch = sys.modules.get("torch")
    if (
        torch is not None
        and type(buf) is torch.Tensor
        and not torch.overrides.has_torch_function_unary(buf)
        and buf.dtype is torch.uint8
        and buf.is_cuda
        and buf.layout is torch.strided
    ):
        ptr = buf.data_ptr() if buf.numel() else 0  # CAI's empty-buffer convention
        strides = None if buf.is_contiguous() else tuple(buf.stride())
        return BufferGeometry(ptr, tuple(buf.shape), strides, "uint8", buf.device.index, _KDL_CUDA, 8)
    try:
        # torch's property RAISES for dtypes CAI can't express (bf16) instead
        # of being absent — treat any failure as "no CAI" and use DLPack
        cai = getattr(buf, "__cuda_array_interface__", None)
    except Exception:  # noqa: BLE001
        cai = None
    if cai is not None:
        dtype = _TYPESTR.get(cai["typestr"])
        # an unmapped typestr (e.g. torch presents bf16 as raw '<V2') falls
        # through to the DLPack path, which carries the true dtype
        if dtype is not None:
            ptr, _ro = cai["data"]
            strides_b = cai.get("strides")
            itemsize = DTYPE_ITEMSIZE[dtype]
            strides = tuple(s // itemsize for s in strides_b) if strides_b is not None else None
            dev = getattr(buf, "device", None)
            device_id = getattr(dev, "index", None) or 0
            return BufferGeometry(int(ptr), tuple(cai["shape"]), strides, dtype, int(device_id), _KDL_CUDA, 8 * itemsize)

    dl = getattr(buf, "__dlpack__", None)
    if dl is None:
        return None
    # stream=-1 is DLPack's "the caller handles synchronisation; do no
    # bookkeeping". This only reads metadata, so it never needed any -- and the
    # default makes torch call record_stream, which is illegal inside a CUDA
    # graph capture.
    # CUDA producers may require their device to be current even when stream=-1
    # suppresses synchronization. The producer's metadata, not the caller's
    # ambient device, determines the export context; restore it on every exit.
    context = nullcontext()
    dlpack_device = getattr(buf, "__dlpack_device__", None)
    if dlpack_device is not None:
        device_type, device_id = dlpack_device()
        if int(device_type) == _KDL_CUDA:
            from .device import device_context

            context = device_context(int(device_id))
    with context:
        try:
            capsule = dl(stream=-1)
        except TypeError:  # a producer whose __dlpack__ predates the stream kwarg
            capsule = dl()
    raw = _PyCapsule_GetPointer(capsule, b"dltensor")
    mt = ctypes.cast(raw, ctypes.POINTER(_DLManagedTensor)).contents
    release = ctypes.cast(mt.deleter, ctypes.c_void_p).value
    try:
        t = mt.dl_tensor
        shape = tuple(int(t.shape[i]) for i in range(t.ndim))
        strides = tuple(int(t.strides[i]) for i in range(t.ndim)) if t.strides else None
        dtype = _CODE_BITS.get((t.dtype.code, t.dtype.bits)) if t.dtype.lanes == 1 else None
        itembits = int(t.dtype.bits) * int(t.dtype.lanes)
        ptr = int(t.data or 0) + int(t.byte_offset)
        device_id, device_type = int(t.device.device_id), int(t.device.device_type)
    finally:
        # the deleter may free the record: nothing is read from it past this point
        _PyCapsule_SetName(capsule, b"used_dltensor")
        if release:
            _DELETER_T(release)(ctypes.cast(raw, ctypes.POINTER(_DLManagedTensor)))
    return BufferGeometry(ptr, shape, strides, dtype, device_id, device_type, itembits)


def is_contiguous(shape, strides) -> bool:
    if strides is None:
        return True
    expect = 1
    for dim, stride in zip(reversed(shape), reversed(strides)):
        if dim != 1 and stride != expect:
            return False
        expect *= dim
    return True


def memset_zero_async(ptr: int, nbytes: int, stream) -> None:
    """Stream-ordered zero-fill of a device range via ``cuda.bindings``."""
    from cuda.bindings import runtime as _rt

    res = _rt.cudaMemsetAsync(int(ptr), 0, int(nbytes), int(stream) if stream is not None else 0)
    err = res[0] if isinstance(res, tuple) else res
    if int(err) != 0:
        raise RuntimeError(f"cudaMemsetAsync failed: {err}")


_WORD_FORMAT = {"fp32": "<f", "int32": "<i"}


def init_word(dtype: str, value) -> int:
    """The 32-bit pattern that writes ``value`` to a buffer of ``dtype``.

    A memset moves bits, not numbers, so the value has to be packed as the dtype
    the kernel will read it back as. int32's reduction identities are the ends
    of its range and are exactly where that bites: -2**31 packed as float is
    0xcf000000 where the kernel wants 0x80000000.
    """
    fmt = _WORD_FORMAT.get(dtype)
    if fmt is None:
        raise NotImplementedError(f"no 32-bit fill pattern for dtype {dtype!r}")
    return int.from_bytes(struct.pack(fmt, value), "little")


def fill_word_async(ptr: int, count: int, word: int, stream) -> None:
    """Stream-ordered fill of ``count`` CONTIGUOUS 32-bit words with ``word``.

    An engine that seeds a caller's buffer owns that operation itself: reaching
    for ``tensor.fill_()`` works only while the buffer happens to be a torch
    tensor, and queues on torch's current stream rather than the one the kernel
    will run on. Every seed a reduction uses is a 32-bit pattern, so the
    driver's D32 memset covers them without a kernel -- see ``init_word`` for
    turning a value into one.

    :func:`fill_word_strided_async` is the same fill for a buffer that is not
    one dense run.
    """
    from cuda.bindings import driver as _drv

    res = _drv.cuMemsetD32Async(int(ptr), int(word), int(count), int(stream) if stream is not None else 0)
    err = res[0] if isinstance(res, tuple) else res
    if int(err) != 0:
        raise RuntimeError(f"cuMemsetD32Async failed: {err}")


def _fill_word_2d_async(ptr: int, pitch_words: int, width: int, height: int, word: int, stream) -> None:
    from cuda.bindings import driver as _drv

    res = _drv.cuMemsetD2D32Async(int(ptr), int(pitch_words) * 4, int(word), int(width), int(height), int(stream) if stream is not None else 0)
    err = res[0] if isinstance(res, tuple) else res
    if int(err) != 0:
        raise RuntimeError(f"cuMemsetD2D32Async failed: {err}")


def collapse_layout(shape, strides) -> list:
    """``(extent, stride)`` outermost first, with unit axes dropped and adjacent
    axes merged where one exactly fills the other's gap.

    A padded output is usually dense underneath its declared rank -- a rank-3
    ``(1, M, 1)`` tap is one strided run, and a contiguous one is a single dense
    run whatever rank it was declared at. Merging first is what keeps the fill
    below down to one memset in both cases.
    """
    axes = sorted(((int(d), int(s)) for d, s in zip(shape, strides) if int(d) != 1), key=lambda ds: -ds[1])
    out: list = []
    for extent, stride in axes:
        if out and out[-1][1] == extent * stride:
            out[-1] = (out[-1][0] * extent, stride)
        else:
            out.append((extent, stride))
    return out


def strided_fill_plan(shape, strides) -> "list | None":
    """The 2D memsets that cover a strided region exactly once, or None.

    None means the region writes some element twice -- a stride of 0 over a real
    extent, or an outer stride that does not clear the axis below it. That is a
    write race whichever buffer it is, so it is refused rather than issued; the
    caller decides how to say so.

    Returned before anything is written, which is the point: the seed's
    preconditions have to be settled while the caller's buffer is still
    untouched, and a plan is what lets several outputs all be checked before the
    first of them is filled.

    Each entry is ``(offset, pitch, width, height)`` in ELEMENTS. The driver's
    2D memset takes a pitch, so a per-row scalar tap is one entry rather than one
    per row (the reading that made this look expensive: 572 us at one memset per
    row); what remains is one entry per point of whatever axis is left outside
    the 2D region, which for a rank-3 output is the batch and is usually 1.
    """
    if any(int(s) == 0 and int(d) != 1 for d, s in zip(shape, strides)):
        return None
    axes = collapse_layout(shape, strides)
    # Non-overlapping iff each axis clears the whole span of the one below it.
    # `pitch >= width` is this rule at the innermost pair and misses the rest:
    # shape (2, 2) stride (2, 2) has width 1 and passes it, and lands both axes
    # on the same element.
    for (_outer_extent, outer_stride), (inner_extent, inner_stride) in zip(axes, axes[1:]):
        if outer_stride < inner_extent * inner_stride:
            return None
    if not axes:
        return [(0, 1, 1, 1)]
    # The innermost run is the memset's width when it is dense; otherwise every
    # element stands alone and the width is one.
    width, rest = (axes[-1][0], axes[:-1]) if axes[-1][1] == 1 else (1, axes)
    if not rest:
        return [(0, width, width, 1)]
    height, pitch = rest[-1]
    offsets = [0]
    for extent, stride in reversed(rest[:-1]):
        offsets = [base + i * stride for base in offsets for i in range(extent)]
    return [(base, pitch, width, height) for base in offsets]


def apply_fill_plan(ptr: int, plan, word: int, stream) -> None:
    """Issue a plan from :func:`strided_fill_plan`, stream-ordered."""
    for offset, pitch, width, height in plan:
        if height == 1:
            fill_word_async(ptr + offset * 4, width, word, stream)
        else:
            _fill_word_2d_async(ptr + offset * 4, pitch, width, height, word, stream)


def apply_zero_fill_plan(ptr: int, plan, elem_bytes: int, stream) -> None:
    """Zero a validated element-based fill plan without touching its padding.

    Byte memsets support both 16-bit and 32-bit outputs, including views whose
    pointer or pitch has only natural element alignment.
    """
    from cuda.bindings import runtime as _rt

    for offset, pitch, width, height in plan:
        base = int(ptr) + offset * elem_bytes
        if height == 1:
            memset_zero_async(base, width * elem_bytes, stream)
        else:
            res = _rt.cudaMemset2DAsync(base, pitch * elem_bytes, 0, width * elem_bytes, height, int(stream) if stream is not None else 0)
            err = res[0] if isinstance(res, tuple) else res
            if int(err) != 0:
                raise RuntimeError(f"cudaMemset2DAsync failed: {err}")


def fill_word_strided_async(ptr: int, shape, strides, elem_bytes: int, word: int, stream) -> None:
    """Plan and issue in one call, for a caller with a single region to seed.

    The engine owns seeding a reduction output, and a padded one is the case
    that used to send it back to the caller's ``fill_()`` -- the last place
    anything here wrote through a buffer it does not own, and the reason a
    perfectly legal call had to fall off the fast path. A caller with SEVERAL
    regions wants :func:`strided_fill_plan` for all of them first: this one
    cannot know whether the next region is refusable, so it would leave the
    earlier ones filled.
    """
    if elem_bytes != 4:
        raise NotImplementedError(f"frost: a reduction seed is a 32-bit pattern; this output stores {elem_bytes}-byte elements")
    plan = strided_fill_plan(shape, strides)
    if plan is None:
        raise ValueError(f"frost: a reduction output cannot write an element twice (shape {tuple(shape)} stride {tuple(strides)})")
    apply_fill_plan(ptr, plan, word, stream)


# Matches the pyproject floor. Older DSLs fail during codegen with errors that
# name a missing attribute rather than the version, so the check belongs where
# an engine can still decline.
CUTEDSL_MIN_VERSION = (4, 8, 0)

_RELEASE_INT = _re.compile(r"^(\d+)")  # leading integer of one version component ("2rc1" -> 2)

_DSL_STATE = None
_DSL_PRIMITIVES = None
# The public wheel first: when the loaded files cannot be attributed, its version is the floor that is checked.
_DSL_DISTS = ("nvidia-cutlass-dsl", "nvidia-cutlass-dsl-internal")
_OWNER_PROBES = 16  # recorded files hashed at most to attribute the loaded cutlass package to one distribution
_OWNER_PROBE_BYTES = 1 << 20  # only small files are hashed for that


def cutedsl_state():
    """``(installed, version)`` for the CuTe DSL, without importing it.

    Support checks must be able to say "my optional dependency is absent" at
    CHECK time, not discover it when lowering imports the adapter -- a decline
    there is honest but late, and the plan was already in the ranked list.
    ``find_spec`` resolves without executing (7 ms vs ~1 s for the real import)
    and the version comes from package metadata (5 ms).

    ``version`` is ``(distribution, version)`` or None: the public wheel is
    nvidia-cutlass-dsl, internal RCs ship as nvidia-cutlass-dsl-internal, and
    the two number themselves differently. When both are installed, the one
    whose recorded files are the ``cutlass`` package on disk is reported
    (:func:`_loaded_dsl_owner`); when the records cannot tell them apart the
    public one is reported first, so an ambiguous install is held to the public
    floor. Presence is what gates; the pair only refines the message and feeds
    :func:`cutedsl_too_old`.
    """
    global _DSL_STATE
    if _DSL_STATE is None:
        import importlib.metadata
        import importlib.util

        try:
            spec = importlib.util.find_spec("cutlass")
        except (ImportError, ValueError):
            spec = None
        installed = spec is not None
        versions = {}
        for dist in _DSL_DISTS:
            try:
                versions[dist] = importlib.metadata.version(dist)
            except importlib.metadata.PackageNotFoundError:
                continue

        # Only overlapping installs need a RECORD scan. Keep the public floor if ownership is ambiguous.
        selected = next(iter(versions), None)
        if installed and len(versions) > 1:
            selected = _loaded_dsl_owner(spec.origin, versions[_DSL_DISTS[0]]) or selected
        version = (selected, versions[selected]) if selected else None
        _DSL_STATE = (installed, version)
    return _DSL_STATE


def _sha256_record_digest(path) -> str:
    """The RECORD form of a file's sha256: unpadded urlsafe base64."""
    import base64
    import hashlib

    with open(path, "rb") as f:
        return base64.urlsafe_b64encode(hashlib.sha256(f.read()).digest()).rstrip(b"=").decode()


def _dsl_record(dist, package):
    """``{real path: (sha256, size)}`` of ``dist``'s RECORD entries inside the directory ``package``; {} if unreadable."""
    import importlib.metadata
    import os

    out, real_dirs = {}, {}
    try:
        files = importlib.metadata.distribution(dist).files or ()
        for entry in files:
            if entry.hash is None or entry.hash.mode != "sha256":
                continue
            located = str(entry.locate())
            parent = os.path.dirname(located)
            if parent not in real_dirs:  # one realpath per directory, not per file: the DSL records thousands
                real_dirs[parent] = os.path.realpath(parent)
            path = os.path.join(real_dirs[parent], os.path.basename(located))
            if path.startswith(package + os.sep):
                out[path] = (entry.hash.value, getattr(entry, "size", None) or 0)
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError):
        return {}
    return out


def _loaded_dsl_owner(origin, public_version):
    """The distribution in ``_DSL_DISTS`` whose recorded files are the ``cutlass`` package at ``origin``, or None.

    Overlapping installs can leave metadata from both distributions. Only files recorded by both with different
    hashes can identify the payload; an entry missing from one RECORD is not evidence for the other. The public
    metapackage's matching-version libs-base wheel supplies its payload records. Probe the initializer first, then up to ``_OWNER_PROBES`` small shared files. Conflicting or unavailable evidence returns
    None so the caller applies the public version floor.
    """
    import importlib.metadata
    import os

    if not isinstance(origin, str) or not os.path.isfile(origin):
        return None
    try:
        init = os.path.realpath(origin)
        package = os.path.dirname(init)
        records = {dist: _dsl_record(dist, package) for dist in _DSL_DISTS}
        public_dist = _DSL_DISTS[0]
        payload_dist = public_dist + "-libs-base"
        try:
            if importlib.metadata.version(payload_dist) == public_version:
                payload = _dsl_record(payload_dist, package)
                if any(path in records[public_dist] and records[public_dist][path][0] != entry[0] for path, entry in payload.items()):
                    return None
                records[public_dist].update(payload)
        except importlib.metadata.PackageNotFoundError:
            # The split payload wheel is optional; keep the distributions' own records when it is absent.
            pass
        # A metapackage may record no payload files. Absence from its RECORD
        # cannot establish ownership by the other distribution.
        public, internal = (records[dist] for dist in _DSL_DISTS)
        telling = [p for p in public.keys() & internal.keys() if public[p][0] != internal[p][0] and max(public[p][1], internal[p][1]) <= _OWNER_PROBE_BYTES]
        telling.sort(key=lambda p: (p != init, public[p][1], p))
        owners = set()
        for path in telling[:_OWNER_PROBES]:
            digest = _sha256_record_digest(path)
            matched = [dist for dist in _DSL_DISTS if digest == records[dist][path][0]]
            if not matched:
                return None
            owners.update(matched)
        return owners.pop() if len(owners) == 1 else None
    except (OSError, ValueError):
        return None


def cutedsl_too_old(version, floor=CUTEDSL_MIN_VERSION):
    """``(distribution, version)`` is the public wheel, below ``floor``.

    ``floor`` is the library floor ``CUTEDSL_MIN_VERSION`` unless a kernel passes
    its own, higher one (Rule 7: every floor through this one parser, never a
    second copy of it).  Absent, unparsable, or an internal RC counts as NOT too
    old: internal builds
    carry their own numbering ("0.3.0+2026...") that the public floor cannot
    judge, and refusing on a string we failed to read would decline on a machine
    that works.
    """
    if not version:
        return False
    dist, ver = version
    if dist != "nvidia-cutlass-dsl":
        return False
    # PEP 440 public versions: keep the leading integer of each release component
    # so a prerelease of X ("4.6.2a0", "4.6.2rc1") compares as X -- below the
    # floor it is too old, at/above it is not. Local labels ("+...") are dropped,
    # and a dotted post/dev segment ("4.6.post1", "4.6.2.dev0") ends the release
    # segment: what precedes it is the version being compared.
    parts = []
    for component in ver.split("+", 1)[0].split(".")[:3]:
        m = _RELEASE_INT.match(component)
        if m is None:
            break
        parts.append(int(m.group(1)))
    if not parts:
        return False
    # A short public version ("4.6") means the omitted components are zero
    # ("4.6.0"), so it compares against the floor instead of slipping past it.
    parts += [0] * (3 - len(parts))
    floor_parts = tuple(floor) + (0,) * (3 - len(floor))
    return tuple(parts) < floor_parts


# The parts whose kernels compile for a family-specific target a DSL build may lack.
_ARCH_TARGETS = {(10, 7): "sm_107a", (11, 0): "sm_110a"}


@lru_cache(maxsize=None)
def _cutedsl_has_target(name):
    # Only these support checks import the DSL. A public version alone
    # cannot identify target support in the differently numbered internal builds.
    from cutlass.base_dsl import Arch

    return hasattr(Arch, name)


def _cutedsl_has_sm107():
    return _cutedsl_has_target("sm_107a")


def _cutedsl_has_sm110():
    return _cutedsl_has_target("sm_110a")


def cutedsl_arch_requirement_error(device_cc):
    """Reject a DSL without the target architecture before kernel compilation.

    The TARGET half of the public probe :func:`cudnn.frost.cutedsl_runtime_available`: cc 10.7 needs a DSL whose
    ``Arch`` knows ``sm_107a``; a build at the version floor can still lack it (an internal RC, a future part). A part below cc 8.0 has no target in any CuTe DSL (its ``Arch`` starts at ``sm_80``; compiling for a
    Turing part raises ``KeyError: 'sm_75'`` inside the DSL), so it is refused without importing the DSL. None when
    the target is present; otherwise the message names the part or the installed DSL."""
    if device_cc is not None and tuple(device_cc) < (8, 0):
        major, minor = device_cc
        return f"the CuTe DSL has no target below SM80 (its Arch starts at sm_80); found cc {major}.{minor}"
    target = None if device_cc is None else _ARCH_TARGETS.get(tuple(device_cc))
    if target is None or (_cutedsl_has_sm107() if target == "sm_107a" else _cutedsl_has_sm110()):
        return None
    _, version = cutedsl_state()
    found = "unknown version" if version is None else " ".join(version)
    major, minor = device_cc
    return f"SM{major}{minor} requires a CuTe DSL build supporting {target}; found {found} without that target"


def cutedsl_compiler_version():
    """CUDA compiler bound to this process's DSL, if the build reports it."""
    try:
        from cutlass.base_dsl.version_info import CUDA_VERSION

        return int(CUDA_VERSION.major), int(CUDA_VERSION.minor)
    except (ImportError, AttributeError):  # internal builds may not report a compiler version
        return None


def cutedsl_compiler_requirement_error(device_cc):
    """Decline SM107 before JIT when the bound compiler lacks its native target.

    An Arch enum entry alone is insufficient: DSL 4.8's cu12 flavor reports
    CUDA 12.9 and refuses sm_107a inside compilation. Other devices retain
    their existing compiler requirements and do not import the DSL here.
    """
    if device_cc != (10, 7):
        return None
    compiler = cutedsl_compiler_version()
    if compiler is None or compiler >= (13, 4):
        return None
    return (
        f"SM107 requires a CuTe DSL compiler with CUDA 13.4 or newer; found CUDA {compiler[0]}.{compiler[1]}. "
        "Install 'nvidia-cutlass-dsl[cu13]' and run under a CUDA 13 driver."
    )


def cutedsl_primitives_error(what):
    """Message when the DSL is new enough but exports no ``cutlass.experimental.primitives``.

    The kernels that call this import the primitive layer under the name public
    wheels ship, ``cutlass.experimental.primitives`` (builds that also export
    ``cutlass.primitives`` alias it to the same module). Clearing the version
    floor does not imply that module is reachable, and it can be an alias with
    no directory of its own -- so neither the version nor the filesystem answers
    this. Only an import does.

    That import executes the cutlass package (~1 s), which is why this is NOT
    folded into :func:`cutedsl_requirement_error`: callers run it last, once an
    engine would otherwise accept, where lowering is about to import the DSL
    anyway. Declining here still beats the alternative, which is an ImportError
    raised from inside the lowering with the plan already in the ranked list.
    """
    global _DSL_PRIMITIVES
    if _DSL_PRIMITIVES is None:
        import importlib

        try:
            importlib.import_module("cutlass.experimental.primitives")
            _DSL_PRIMITIVES = False
        except Exception:  # noqa: BLE001 - any failure to reach it is the same answer
            _DSL_PRIMITIVES = True
    if not _DSL_PRIMITIVES:
        return None
    _, version = cutedsl_state()
    found = version[1] if version else "unknown"
    floor = ".".join(str(x) for x in CUTEDSL_MIN_VERSION)
    return (
        f"{what} lowers through the CuTe DSL primitive layer (cutlass.experimental.primitives), "
        f"which the installed nvidia-cutlass-dsl ({found}) does not export. "
        f"Install a build that provides it (>= {floor})."
    )


def cutedsl_requirement_error(what, floor=CUTEDSL_MIN_VERSION, *, require_installed: bool = False):
    """Message naming the installed DSL version when it is below ``floor``, else None.

    ``floor`` is the library floor unless a kernel passes its own, higher one.
    Route checks and the lazy-import wrappers use it so a too-old DSL reads as a
    version problem, not as a missing dependency, even when an environment
    bypasses the package dependency floor (see AGENTS.md Rule 7). When
    ``require_installed=True``, also return an actionable message when the DSL
    package is absent.
    """
    installed, version = cutedsl_state()
    if not installed:
        if require_installed:
            return f"{what} requires the cutedsl extra (nvidia-cutlass-dsl), which is not installed"
        return None
    floor_text = ".".join(str(x) for x in floor)
    if cutedsl_too_old(version, floor):
        return f"{what} requires nvidia-cutlass-dsl >= {floor_text}; found {version[1]}. " f"Upgrade with: pip install -U 'nvidia-cutlass-dsl>={floor_text}'"
    return None


def current_device_id():
    """Active CUDA device id, or None when there is no device.

    Same two-probe shape as current_sm() below: a missing ``cuda-python`` must
    not look like a missing GPU.
    """
    try:
        from cuda.bindings import runtime as _rt

        err, dev = _rt.cudaGetDevice()
        if int(err) == 0:
            return int(dev)
    except Exception:  # noqa: BLE001 — fall through to the driver
        pass
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        if lib.cuInit(0) != 0:
            return None
        dev = ctypes.c_int()
        if lib.cuCtxGetDevice(ctypes.byref(dev)) == 0 or lib.cuDeviceGet(ctypes.byref(dev), 0) == 0:
            return int(dev.value)
    except Exception:  # noqa: BLE001
        pass
    return None


def _sm_via_cuda_bindings():
    from cuda.bindings import runtime as _rt

    err, dev = _rt.cudaGetDevice()
    if int(err) != 0:
        return None
    err, major = _rt.cudaDeviceGetAttribute(_rt.cudaDeviceAttr.cudaDevAttrComputeCapabilityMajor, dev)
    if int(err) != 0:
        return None
    err, minor = _rt.cudaDeviceGetAttribute(_rt.cudaDeviceAttr.cudaDevAttrComputeCapabilityMinor, dev)
    if int(err) != 0:
        return None
    return major * 10 + minor


def _sm_via_driver():
    """The same query through libcuda directly — no python package needed."""
    lib = ctypes.CDLL("libcuda.so.1")
    if lib.cuInit(0) != 0:
        return None
    dev = ctypes.c_int()
    if lib.cuCtxGetDevice(ctypes.byref(dev)) != 0 and lib.cuDeviceGet(ctypes.byref(dev), 0) != 0:
        return None
    major, minor = ctypes.c_int(), ctypes.c_int()
    # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, MINOR = 76
    if lib.cuDeviceGetAttribute(ctypes.byref(major), 75, dev) != 0:
        return None
    if lib.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev) != 0:
        return None
    return major.value * 10 + minor.value


def current_sm():
    """Active device's SM number (major*10 + minor), or None when there is no
    CUDA device.

    Two probes: a missing ``cuda-python`` in the image must not look like a
    missing GPU — that read cost every arch-gated engine its place in the plan
    list once already."""
    for probe in (_sm_via_cuda_bindings, _sm_via_driver):
        try:
            sm = probe()
        except Exception:  # noqa: BLE001 — try the next probe
            continue
        if sm is not None:
            return sm
    return None
