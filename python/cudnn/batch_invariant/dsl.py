# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The CuTe DSL gate of the batch-invariant kernels (python/cudnn/AGENTS.md Rule 7).

:func:`cutedsl_error` names what is missing -- a DSL below :data:`CUTEDSL_FLOOR`, a DSL without the part's target, or a
DSL bound to a compiler without it -- and :func:`require_cutedsl` raises it as an ``ImportError``. Both run at an
entry point before any kernel module is imported, so an unqualified DSL fails with a message that names the version
rather than with an error from inside the DSL.
"""

from __future__ import annotations

from typing import Optional, Tuple

from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_requirement_error

#: The CuTe DSL the batch-invariant kernels are qualified on (passed explicitly, above the library floor).
CUTEDSL_FLOOR = (4, 8, 0)
#: Parts whose target only a DSL bound to a newer compiler has: DSL 4.8 traces sm_107a only with CUDA >= 13.4.
DSL_COMPILER_FLOORS = {(10, 7): (13, 4)}


def _dsl_compiler_version() -> Optional[Tuple[int, int]]:
    try:
        from cutlass.base_dsl.version_info import CUDA_VERSION

        return (int(CUDA_VERSION.major), int(CUDA_VERSION.minor))
    except Exception:  # noqa: BLE001 - a DSL that does not report its compiler is not declined on a value we failed to read
        return None


def cutedsl_error(what: str, cc: Tuple[int, int]) -> Optional[str]:
    """Why the installed CuTe DSL cannot run ``what`` on a part of compute capability ``cc``, or ``None``."""
    error = cutedsl_requirement_error(what, floor=CUTEDSL_FLOOR)
    if error is None:
        error = cutedsl_arch_requirement_error(cc)
    floor = DSL_COMPILER_FLOORS.get(tuple(cc))
    compiler = _dsl_compiler_version() if error is None and floor is not None else None
    if compiler is not None and compiler < floor:
        error = (
            f"{what} on SM{cc[0]}{cc[1]} needs a CuTe DSL that compiles with CUDA {floor[0]}.{floor[1]} or newer; the installed "
            f"DSL compiles with CUDA {compiler[0]}.{compiler[1]} (install 'nvidia-cutlass-dsl[cu13]' and run under a CUDA 13 driver)"
        )
    return error


def require_cutedsl(what: str, cc: Tuple[int, int]) -> None:
    """Raise :class:`ImportError` with :func:`cutedsl_error`'s message when the DSL cannot run ``what`` on ``cc``."""
    error = cutedsl_error(what, cc)
    if error is not None:
        raise ImportError(error)
