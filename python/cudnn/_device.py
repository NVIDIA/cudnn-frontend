# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Common device-fact layer.

The FE's single owner of "what are this GPU's properties": :class:`DeviceInfo`
queries the driver once per fact and caches on the instance, and there is one
instance per CUDA ordinal (see :func:`device_info`), so a GPU's facts are asked
for once and shared. ``Handle.device`` is a ``DeviceInfo``; every other consumer
(the frost engines via ``frost/device.py`` shims) reads the same object rather
than re-querying the driver itself.

The driver queries live here (not in frost) so the front end has one device
concept, not a per-engine introspection stack.
"""

from __future__ import annotations

import functools
from contextlib import contextmanager
from typing import NamedTuple

from . import _pybind_module

_native_context = getattr(_pybind_module, "_try_ensure_current_context", None)
_native_context_matches = getattr(_pybind_module, "_try_execution_context_matches", None)


@functools.lru_cache(maxsize=1)
def _driver():
    """The cuInit'd driver module, or ``None`` when no CUDA device is visible."""
    import cuda.bindings.driver as drv

    if int(drv.cuInit(0)[0]) != 0:
        return None
    return drv


def _ck(err, *rest):
    if int(err) != 0:
        drv = _driver()
        detail = drv.cuGetErrorString(err)[1].decode() if drv is not None else ""
        raise RuntimeError(f"cudnn: CUDA driver error {err}{f': {detail}' if detail else ''}")
    return rest[0] if len(rest) == 1 else None


def is_available() -> bool:
    """True when at least one CUDA device is visible to this process."""
    drv = _driver()
    return drv is not None and int(_ck(*drv.cuDeviceGetCount())) > 0


def device_count() -> int:
    drv = _driver()
    return 0 if drv is None else int(_ck(*drv.cuDeviceGetCount()))


def _device_handle(device: int):
    """``CUdevice`` for an ordinal. Needs only cuInit — creates no context."""
    drv = _driver()
    if drv is None:
        raise NotImplementedError("cudnn: no CUDA device visible")
    count = int(_ck(*drv.cuDeviceGetCount()))
    if not 0 <= device < count:
        raise ValueError(f"cudnn: cuda:{device} does not exist ({count} device(s) visible)")
    return _ck(*drv.cuDeviceGet(device))


@functools.lru_cache(maxsize=1)
def _default_streams() -> frozenset:
    """Handles that name no context: ``cuStreamGetCtx`` answers for the calling
    thread's current context on all of them."""
    drv = _driver()
    if drv is None:
        return frozenset({0})
    return frozenset({0, int(drv.CU_STREAM_LEGACY), int(drv.CU_STREAM_PER_THREAD)})


@functools.lru_cache(maxsize=None)
def _primary_context(device: int):
    """The retained primary context for ``device``, or ``None``. Once per
    ordinal: a retain per execute would grow the usage count without bound."""
    drv = _driver()
    if drv is None:
        return None
    err, handle = drv.cuDeviceGet(device)
    if int(err) != 0:
        return None
    err, primary = drv.cuDevicePrimaryCtxRetain(handle)
    return primary if int(err) == 0 else None


def _runtime_device():
    """Ordinal the CUDA *runtime* holds current on this thread, or ``None``.
    The driver cannot see that slot."""
    try:
        import cuda.bindings.runtime as rt
    except ImportError:
        return None

    err, device = rt.cudaGetDevice()
    return int(device) if int(err) == 0 else None


def ensure_current_context(stream=None, device=None) -> None:
    """Bind the calling thread to the work's context in one native crossing."""
    if _native_context is not None and _native_context(None if stream is None else int(stream), None if device is None else int(device)):
        return
    _ensure_current_context_python(stream, device)


def execution_context_matches(stream, device) -> bool:
    """Whether a known handle can execute without changing the calling context."""
    if _native_context_matches is not None:
        matches = _native_context_matches(None if stream is None else int(stream), int(device))
        if matches is not None:
            return matches
    drv = _driver()
    if drv is None:
        return True  # Keep the underlying operation's no-device diagnostic.
    current = _ck(*drv.cuCtxGetCurrent())
    if not int(current):
        return False
    stream = 0 if stream is None else int(stream)
    if stream not in _default_streams():
        return int(_ck(*drv.cuStreamGetCtx(stream))) == int(current)
    return int(_ck(*drv.cuCtxGetDevice())) == int(device)


@contextmanager
def execution_context(stream, device):
    """Temporarily enter the handle's context, including on cold worker threads."""
    drv = _driver()
    if drv is None:
        yield
        return
    previous = _ck(*drv.cuCtxGetCurrent())
    try:
        ensure_current_context(stream, device)
        yield
    finally:
        _ck(*drv.cuCtxSetCurrent(previous))


def _ensure_current_context_python(stream=None, device=None) -> None:
    """Bind the context this work runs in to the calling thread.

    A driver-API launch reads the calling thread's context stack; an autograd
    backward runs on a worker whose stack is empty. A real stream names the
    right context; the default-stream handles name none, so ``device`` decides
    there. With no ``device``, a bound context is authoritative and only a cold
    thread is given one (``frost.device.ambient_device``'s rung order).
    Best-effort: what this cannot establish fails at the launch."""
    drv = _driver()
    if drv is None:
        return
    err, cur = drv.cuCtxGetCurrent()
    cur = int(cur) if int(err) == 0 else 0
    stream = 0 if stream is None else int(stream)
    if stream not in _default_streams():
        err, stream_ctx = drv.cuStreamGetCtx(stream)
        if int(err) == 0 and int(stream_ctx) != 0:
            if int(stream_ctx) != cur:
                drv.cuCtxSetCurrent(stream_ctx)
            return
    if device is None:
        if cur:
            return
        device = _runtime_device()
        if device is None:
            return
    elif cur:
        err, cur_device = drv.cuCtxGetDevice()
        if int(err) == 0 and int(cur_device) == int(device):
            return
    primary = _primary_context(int(device))
    if primary is not None:
        drv.cuCtxSetCurrent(primary)


class DeviceInfo:
    """Device facts for one CUDA ordinal, each queried from the driver on first
    access and cached on the instance. One instance per ordinal (via
    :func:`device_info`), so this is the single owner + cache of a GPU's facts.

    Exposes both forms of compute capability that callers consume — the
    ``(major, minor)`` tuple and the packed ``sm_version`` int — plus the SM
    count, the per-SM and opt-in / oversized per-CTA SMEM ceilings, the L2 size, the memory size and the name.
    """

    def __init__(self, ordinal: int):
        self.ordinal = int(ordinal)

    @functools.cached_property
    def compute_capability(self) -> tuple[int, int]:
        drv = _driver()
        handle = _device_handle(self.ordinal)
        attr = drv.CUdevice_attribute
        major = int(_ck(*drv.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, handle)))
        minor = int(_ck(*drv.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, handle)))
        return major, minor

    @property
    def sm_version(self) -> int:
        """Packed ``major * 10 + minor`` (derived, so it cannot drift from the tuple)."""
        major, minor = self.compute_capability
        return major * 10 + minor

    @functools.cached_property
    def sm_count(self) -> int:
        drv = _driver()
        return int(_ck(*drv.cuDeviceGetAttribute(drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, _device_handle(self.ordinal))))

    @functools.cached_property
    def shared_memory_per_block_optin(self) -> int:
        drv = _driver()
        return int(_ck(*drv.cuDeviceGetAttribute(drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, _device_handle(self.ordinal))))

    @functools.cached_property
    def shared_memory_per_multiprocessor(self) -> int:
        drv = _driver()
        return int(
            _ck(*drv.cuDeviceGetAttribute(drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, _device_handle(self.ordinal)))
        )

    @functools.cached_property
    def oversized_shared_memory_per_block(self) -> int:
        """Per-CTA SMEM ceiling in the *oversized* carveout (327 KiB vs the 227 KiB
        opt-in limit on SM 10.7), which the part gives by shrinking L1 to 8 kB —
        free for a TMA-fed GEMM. 0 when the driver has no such mode."""
        from . import _env

        drv = _driver()
        # CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK (ordinal 150)
        # arrived in CUDA 13.4. The DRIVER decides whether the mode exists at all,
        # so an older one is 0 by design (not an error). The BINDING only decides
        # how to ask: a cuda-python older than the driver cannot name the enum
        # member but still forwards the bare ordinal, and only bindings old enough
        # to reject an int (they read attrib.value) genuinely cannot make the query
        # -> 0. A real driver failure still raises rather than being masked.
        if _env.driver_version() < 13040:
            return 0
        attr = getattr(drv.CUdevice_attribute, "CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK", 150)
        try:
            return int(_ck(*drv.cuDeviceGetAttribute(attr, _device_handle(self.ordinal))))
        except AttributeError:
            return 0

    @functools.cached_property
    def l2_cache_bytes(self) -> int:
        drv = _driver()
        return int(_ck(*drv.cuDeviceGetAttribute(drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, _device_handle(self.ordinal))))

    @functools.cached_property
    def total_memory(self) -> int:
        """Device memory in bytes, the ceiling of any one allocation on this GPU."""
        drv = _driver()
        return int(_ck(*drv.cuDeviceTotalMem(_device_handle(self.ordinal))))

    @functools.cached_property
    def device_name(self) -> str:
        drv = _driver()
        return _ck(*drv.cuDeviceGetName(256, _device_handle(self.ordinal))).split(b"\x00")[0].decode()

    def __repr__(self) -> str:
        return f"DeviceInfo(cuda:{self.ordinal})"


# Green contexts and cuCtxGetDevResource first ship in the CUDA 12.4 driver.
_GREEN_CONTEXT_DRIVER_VERSION = 12040


@functools.lru_cache(maxsize=None)
def _has_green_contexts() -> bool:
    """The bindings expose cuCtxGetDevResource and the loaded driver is new enough to serve it."""
    drv = _driver()
    if drv is None or not hasattr(drv, "cuCtxGetDevResource"):
        return False
    err, version = drv.cuDriverGetVersion()
    return int(err) == 0 and int(version) >= _GREEN_CONTEXT_DRIVER_VERSION


class ExecutionPartition(NamedTuple):
    """The SMs work launched in ``context`` may use on ``device``: a green context's partition, or the
    whole device. ``context`` is the ``CUcontext`` (None for the whole device)."""

    device: int
    context: object
    sm_count: int

    @property
    def is_whole_device(self) -> bool:
        return self.sm_count >= device_info(self.device).sm_count


def execution_partition(stream, device: int) -> ExecutionPartition:
    """The partition work launched on ``stream`` runs in: a real stream's own context, else the calling
    thread's current context when it is on ``device``. Not cached: a destroyed green context's handle
    can be reused by one with other SMs, and this is a plan-time query."""
    device = int(device)
    whole = ExecutionPartition(device, None, device_info(device).sm_count)
    drv = _driver()
    if drv is None or not _has_green_contexts():
        return whole
    stream = 0 if stream is None else int(stream)
    if stream not in _default_streams():
        err, ctx = drv.cuStreamGetCtx(stream)
    else:
        err, ctx = drv.cuCtxGetCurrent()
        if int(err) == 0 and int(ctx) and int(_ck(*drv.cuCtxGetDevice())) != device:
            return whole
    if int(err) != 0 or not int(ctx):
        return whole
    try:
        err, resource = drv.cuCtxGetDevResource(ctx, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
    except RuntimeError:  # the bindings know the entry point but the loaded driver lacks it
        return whole
    if int(err) != 0:
        return whole
    count = int(resource.sm.smCount)
    return whole if count >= whole.sm_count else ExecutionPartition(device, ctx, count)


def kernel_occupancy(binary: bytes, device: int, block_threads: int, dynamic_shared_bytes: int) -> int:
    """CTAs of ``block_threads`` threads and ``dynamic_shared_bytes`` of dynamic shared memory that one SM of ``device``
    holds at once, by the driver's occupancy query, of the kernels in a device image (cubin): the fewest of any of them.
    The image is loaded as a library in the device's primary context and unloaded after.

    Raises ``RuntimeError`` when the driver cannot load the image or answer."""
    drv = _driver()
    if drv is None:
        raise RuntimeError("cudnn: no CUDA device is visible")
    with execution_context(None, int(device)):
        library = _ck(*drv.cuLibraryLoadData(binary, None, None, 0, None, None, 0))
        try:
            kernels = _ck(*drv.cuLibraryEnumerateKernels(_ck(*drv.cuLibraryGetKernelCount(library)), library))
            ctas = []
            for kernel in kernels:
                function = _ck(*drv.cuKernelGetFunction(kernel))
                _ck(*drv.cuFuncSetAttribute(function, drv.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dynamic_shared_bytes))
                ctas.append(int(_ck(*drv.cuOccupancyMaxActiveBlocksPerMultiprocessor(function, block_threads, dynamic_shared_bytes))))
            return min(ctas)
        finally:
            _ck(*drv.cuLibraryUnload(library))


def pointer_device(ptr: int) -> int:
    """The ordinal of the GPU whose device or managed memory ``ptr`` addresses; -1 for host memory, pinned or pageable,
    and for a null pointer. Asks the CUDA runtime's pointer attributes: older driver bindings report ordinal 0 for every
    pointer. Raises ``RuntimeError`` when the runtime cannot classify ``ptr``."""
    if not ptr:
        return -1
    from cuda.bindings import runtime as cudart

    err, attrs = cudart.cudaPointerGetAttributes(ptr)
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudnn: the CUDA runtime cannot classify pointer {ptr:#x}: {err}")
    if attrs.type in (cudart.cudaMemoryType.cudaMemoryTypeDevice, cudart.cudaMemoryType.cudaMemoryTypeManaged):
        return int(attrs.device)
    return -1


@functools.lru_cache(maxsize=None)
def device_info(ordinal: int) -> DeviceInfo:
    """The :class:`DeviceInfo` for a CUDA ordinal — one per ordinal, so a GPU's
    facts are queried once and shared. Keyed by ordinal, never by Handle: the
    driver caches key on the ordinal, and two handles on the same GPU share facts."""
    return DeviceInfo(int(ordinal))
