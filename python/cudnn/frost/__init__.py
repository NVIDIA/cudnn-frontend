# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""cudnn.frost: the FROST tile DSL shared by the FROST engines.

Engines themselves live next to their operation (``cudnn.gemm.frost``,
``cudnn.sdpa.fwd``) and reach the graph API through ``cudnn.engines`` — the
same BaseEngine contract every other engine uses. Importing this package has no
effect on ``cudnn.pygraph``.

The one public name at this level is :func:`cutedsl_runtime_available`: the
host-side answer to "can the FROST engines run on this install, for this
part?", which an integration (FlashInfer's cuDNN backend) reads before it
routes work here by default. Its version half reads package metadata only, so
asking costs no DSL import.
"""

import operator

__all__ = ["cutedsl_runtime_available", "cutedsl_tested_range", "require_tested_cutedsl"]


def cutedsl_tested_range():
    """``(floor, newest)`` CuTe DSL versions this release is tested with, as strings: ``("4.8.0", "4.9")``.

    The floor is the dependency floor; the newest is the (major, minor) in the CI image. A package that vendors this
    one reads the range from its own copy, so the two cannot drift."""
    from .buffers import CUTEDSL_MIN_VERSION, CUTEDSL_TESTED_VERSION

    return ".".join(map(str, CUTEDSL_MIN_VERSION)), ".".join(map(str, CUTEDSL_TESTED_VERSION))


def require_tested_cutedsl(enabled: bool = True) -> None:
    """Treat a CuTe DSL outside :func:`cutedsl_tested_range` as absent, so the FROST engines decline and the cuDNN
    backend engines serve. For packages that vendor this one; a pip install leaves it off."""
    from .buffers import require_tested_cutedsl as _require

    _require(enabled)


def cutedsl_runtime_available(device_cc=None) -> bool:
    """Whether the installed CuTe DSL can run the FROST engines -- on the part
    ``device_cc`` names, when one is given.

    Two halves, each the engines' own gate (``python/cudnn/AGENTS.md`` Rule 7),
    establishing common runtime eligibility. Individual engines can require a
    newer DSL, compiler, or additional primitives; norm requires DSL 4.8.0 and
    CUDA compiler 13.4 on SM107. True does not imply graph support:

    * **version** -- ``nvidia-cutlass-dsl`` is installed and not below
      :data:`cudnn.frost.buffers.CUTEDSL_MIN_VERSION`, the same floor as this
      package's dependency; an environment that bypassed dependency resolution
      can still be below it. Read from package
      metadata (:func:`cudnn.frost.buffers.cutedsl_state` /
      :func:`~cudnn.frost.buffers.cutedsl_too_old`) without importing the DSL;
      internal DSL builds count as new enough here, as they do in the engines.
    * **target** -- with ``device_cc``, a ``(major, minor)`` compute capability
      such as ``torch.cuda.get_device_capability()``, the DSL must also know the
      part: cc 10.7 needs a DSL whose ``Arch`` has ``sm_107a``
      (:func:`cudnn.frost.buffers.cutedsl_arch_requirement_error`), and the
      compiler the DSL is bound to must have that target
      (:func:`cudnn.frost.buffers.cutedsl_compiler_requirement_error`).
      A part below cc 8.0 has no target in any DSL and reads False.
      This half imports the DSL once, on a cc 10.7 part only.

    A device-blind call (``device_cc=None``) answers the version half alone:
    True there says nothing about a part the DSL has no target for, so a caller
    that routes by GPU passes the GPU it routes to -- on a cc 10.7 part with a
    DSL lacking ``sm_107a`` the blind form reads True while every FROST row declines.

    False when the DSL is absent or below the floor (no exception); a
    ``device_cc`` that is not a pair of integers raises ``TypeError``.
    """
    from .buffers import cutedsl_arch_requirement_error, cutedsl_compiler_requirement_error, cutedsl_state, cutedsl_too_old

    installed, version = cutedsl_state()
    if not installed or cutedsl_too_old(version):
        return False
    if device_cc is None:
        return True
    try:
        cc = tuple(operator.index(x) for x in device_cc)  # integers only: a 10.5 must not read as cc 10
    except TypeError as e:
        raise TypeError(f"device_cc must be a (major, minor) compute capability, got {device_cc!r}") from e
    if len(cc) != 2:
        raise TypeError(f"device_cc must be a (major, minor) compute capability, got {device_cc!r}")
    return cutedsl_arch_requirement_error(cc) is None and cutedsl_compiler_requirement_error(cc) is None
