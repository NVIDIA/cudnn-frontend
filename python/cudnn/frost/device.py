# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Which GPU a FROST plan is built for — shared by every FROST engine.

The device is recorded on the compiled plan and compared against
:func:`current_device` at execute time, so a plan whose baked constants
describe one GPU fails loudly instead of launching on another.

That comparison is about the LAUNCH, not the buffers. cuDNN's own variant pack
carries pointers, uids and a workspace and no device at all, so an operand's
device is not something the front end has an opinion about.

Device FACTS (compute capability, SM count, the SMEM/L2 ceilings, ...) are NOT
queried here — they live in the common :class:`cudnn._device.DeviceInfo`
(``Handle.device``), queried once and cached; the fact functions below are thin
shims onto it. This module owns only the frost-runtime concerns: which device a
build targets (``current_device`` / ``build_device``) and the primary-context
helper.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import re

from cudnn._device import _ck, _device_handle, _driver, device_info
from cudnn._device import device_count, is_available  # noqa: F401 — re-exported for frost callers

#: Parts served by the FROST kernels that emit only arch-portable instructions --
#: elementwise math, warp shuffles and plain loads/stores, nothing from tcgen05, TMA
#: multicast or the FP4 converts: tail and vision RoPE, the fp8 RoPE QDQ and the
#: Engram gate. A part joins once those kernels have been run on it.
PORTABLE_ELEMENTWISE_CCS = ((9, 0), (10, 0), (10, 3), (12, 0), (12, 1))
#: Parts with the FP4 (e2m1x2) converts the fp4 RoPE QDQ emits, run on each: B200, B300, RTX PRO 6000 and
#: GB10 (DGX Spark, SM121).
FP4_CONVERT_CCS = ((10, 0), (10, 3), (12, 0), (12, 1))
#: Default SM100-family CuTe target names keyed by compute capability.
SM100_FAMILY_TARGETS = {(10, 0): "sm_100a", (10, 3): "sm_103a"}

# The device a frost BUILD targets, scoped in by build_device() from the
# cudnn.Handle the graph was built with. Every device-derived kernel constant
# (arch, ab_stages, grid_num_clusters, sm_count, the L2/SMEM budgets) resolves
# through current_device(), so setting this once bakes the plan for the handle's
# GPU instead of whatever CUDA device happens to be current at build time.
_build_device: contextvars.ContextVar = contextvars.ContextVar("cudnn_frost_build_device", default=None)


@contextlib.contextmanager
def build_device(device):
    """Scope a frost build to ``device`` (a CUDA ordinal, e.g.
    ``handle.device.ordinal``). ``None`` = no override (fall back to the live
    current device), so a build with no handle keeps the classic behaviour."""
    if device is None:
        yield
        return
    token = _build_device.set(int(device))
    try:
        yield
    finally:
        _build_device.reset(token)


def build_scope_device() -> int | None:
    """The ordinal a surrounding ``build_device()`` pinned, or ``None`` when the
    build is unscoped (no handle asked for a specific GPU)."""
    return _build_device.get()


# The green-context partition a frost plan will run in (cudnn._device.ExecutionPartition),
# scoped in by build_partition() from the launch stream. multiprocessor_count and
# occupancy.max_active_clusters answer for it, so heuristics, placement and
# occupancy-sized grids size themselves to the partition, not the whole device.
_build_partition: contextvars.ContextVar = contextvars.ContextVar("cudnn_frost_build_partition", default=None)


@contextlib.contextmanager
def build_partition(partition):
    """Scope a frost build to ``partition``; ``None`` or a whole-device partition is no scope."""
    if partition is None or partition.is_whole_device:
        yield
        return
    token = _build_partition.set(partition)
    try:
        yield
    finally:
        _build_partition.reset(token)


def build_scope_partition(device: int):
    """The partition a surrounding ``build_partition()`` scoped for ``device``, else ``None``."""
    partition = _build_partition.get()
    return partition if partition is not None and partition.device == int(device) else None


# The graph-level sm_count carve-out (cudnn._pygraph.pygraph(sm_count=T)), scoped
# in by build_sm_budget(). multiprocessor_count clamps to min(base, budget).
_build_sm_budget: contextvars.ContextVar = contextvars.ContextVar("cudnn_frost_build_sm_budget", default=None)


@contextlib.contextmanager
def build_sm_budget(sm_count):
    """Scope a frost build to at most ``sm_count`` SMs; ``None`` or non-positive clears any outer budget."""
    budget = int(sm_count) if sm_count is not None and int(sm_count) > 0 else None
    token = _build_sm_budget.set(budget)
    try:
        yield
    finally:
        _build_sm_budget.reset(token)


def build_scope_sm_budget() -> int | None:
    """The positive SM budget a surrounding ``build_sm_budget()`` scoped, else ``None``."""
    return _build_sm_budget.get()


def ambient_device() -> int:
    """The live CUDA device, IGNORING any ``build_device()`` scope — the device
    cuDNN's backend and cutedsl's compile-target auto-detect actually see.

    A bound driver context wins — it is process-wide and authoritative. Before
    anything has allocated there may be none, and ``cudaSetDevice`` (what
    ``torch.cuda.set_device`` drives) has only moved the runtime's thread-local
    slot, so that is the second rung."""
    drv = _driver()
    if drv is None:
        raise NotImplementedError("cudnn.frost: no CUDA device visible")
    if int(_ck(*drv.cuCtxGetCurrent())) != 0:
        return int(_ck(*drv.cuCtxGetDevice()))
    import cuda.bindings.runtime as rt

    err, index = rt.cudaGetDevice()
    if int(err) != 0:
        raise RuntimeError(f"cudnn.frost: cudaGetDevice failed: {err}")
    return int(index)


def current_device() -> int:
    """CUDA device index a plan built right now would target.

    Inside a ``build_device()`` scope this is the handle's device (so the build
    follows the handle, not the ambient CUDA device); otherwise the live
    :func:`ambient_device`."""
    override = _build_device.get()
    if override is not None:
        return override
    return ambient_device()


def build_target(targets: dict[tuple[int, int], str] = SM100_FAMILY_TARGETS, default: str = "sm_100a") -> tuple[int, str]:
    """The device a FROST plan built now targets (the handle's, inside ``build_device``) and its CuTe target.

    A compiled kernel belongs to that device: its arch-specific cubin, the max active clusters it bakes in and the
    context it loads into. Both values therefore join every compile-cache key, and the compile runs under that device's
    context with an explicit ``--gpu-arch``. A part outside ``targets`` (which the engine declines) reads as ``default``."""
    device = current_device()
    return device, targets.get(tuple(compute_capability(device)), default)


_DSL_TARGET = re.compile(r"sm_(\d+)([af]?)")


def _dsl_target_serves(target: str, cc: tuple[int, int]) -> bool:
    """Whether the CuTe DSL target ``target`` builds a kernel for a device of compute capability ``cc``.

    An ``a`` target is one part; an ``f`` target and a plain one serve their own part and the later parts of the same
    major. A name this does not parse is left to the DSL."""
    match = _DSL_TARGET.fullmatch(target.strip().lower())
    if match is None:
        return True
    part, kind = int(match.group(1)), match.group(2)
    device = cc[0] * 10 + cc[1]
    if kind == "a":
        return part == device
    return part // 10 == device // 10 and part <= device


def dsl_target_error() -> str | None:
    """Why a kernel cannot be built for the current device, or None.

    The DSL compiles for CUDA device 0 unless ``CUTE_DSL_ARCH`` names the target. On a host whose device 0 has another
    compute capability, a kernel for the current device would be built for the wrong part; so would one under a named
    target that does not serve the current device. Device 0 is not checked: a target named there is the caller's
    cross-compilation."""
    named = os.environ.get("CUTE_DSL_ARCH")
    try:
        device = current_device()
        if device == 0:
            return None
        want = compute_capability(device)
        if not named:
            if want == compute_capability(0):
                return None
            return (
                f"CuTe DSL compiles for CUDA device 0 ({compute_capability(0)}), not for the current device {device} ({want}); "
                "set CUTE_DSL_ARCH to this device's target or expose it as device 0"
            )
    except Exception:  # noqa: BLE001 -- no device answers: nothing to compare
        return None
    if _dsl_target_serves(named, want):
        return None
    return f"CUTE_DSL_ARCH={named} does not target the current device {device} ({want}); name this device's target or expose it as device 0"


def resolve_device(device=None) -> int:
    """Normalize ``None`` / int / ``"cuda:N"`` / ``torch.device`` to an index.

    ``None`` (and a device without an explicit index) means the current device."""
    if device is None:
        return current_device()
    if isinstance(device, int):
        return device
    kind = getattr(device, "type", None)
    index = getattr(device, "index", None)
    if kind is None:
        kind, _, tail = str(device).partition(":")
        index = int(tail) if tail else None
    if kind != "cuda":
        raise ValueError(f"cudnn.frost: expected a CUDA device, got {device}")
    return current_device() if index is None else int(index)


# --- device facts: thin shims onto the common cudnn._device.DeviceInfo --------
# The queries + per-ordinal cache live there (Handle.device is the same object);
# frost reads through these so its callers need not thread a handle everywhere.
def compute_capability(device: int) -> tuple[int, int]:
    return device_info(device).compute_capability


def multiprocessor_count(device: int) -> int:
    """SMs a frost plan on ``device`` may use: the scoped green-context partition's, else the device's,
    clamped by any scoped graph ``sm_count`` budget."""
    partition = build_scope_partition(device)
    base = partition.sm_count if partition is not None else device_info(device).sm_count
    budget = _build_sm_budget.get()
    return min(base, budget) if budget is not None else base


def shared_memory_per_block_optin(device: int) -> int:
    return device_info(device).shared_memory_per_block_optin


def oversized_shared_memory_per_block(device: int) -> int:
    return device_info(device).oversized_shared_memory_per_block


def l2_cache_bytes(device: int) -> int:
    return device_info(device).l2_cache_bytes


def device_name(device: int) -> str:
    return device_info(device).device_name


class device_context:
    """Bind ``device``'s primary context for the enclosing block, then restore
    whatever was bound before. The retain/release pair is refcounted, so this
    composes with a process that already owns the same primary context."""

    def __init__(self, device: int):
        self._device = device
        self._drv = None
        self._handle = None
        self._previous = None

    def __enter__(self):
        self._drv = _driver()
        if self._drv is None:
            raise NotImplementedError("cudnn.frost: no CUDA device visible")
        self._handle = _device_handle(self._device)
        self._previous = _ck(*self._drv.cuCtxGetCurrent())
        _ck(*self._drv.cuCtxSetCurrent(_ck(*self._drv.cuDevicePrimaryCtxRetain(self._handle))))
        return self

    def __exit__(self, *exc):
        _ck(*self._drv.cuCtxSetCurrent(self._previous))
        _ck(*self._drv.cuDevicePrimaryCtxRelease(self._handle))
        return False
