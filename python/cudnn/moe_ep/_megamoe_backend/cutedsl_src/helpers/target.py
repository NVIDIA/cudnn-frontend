# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Per-construction target for host-side decisions made before CuTe tracing."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from cutlass.base_dsl import Arch

# Direct upstream/AOT callers use their CuTeDSL compilation target by default.
_target = ContextVar("megamoe_target", default=None)


@contextmanager
def kernel_target(capability: tuple[int, int], sm_count: int) -> Iterator[None]:
    major, minor = capability
    token = _target.set((Arch.from_string(f"sm_{major}{minor}a"), sm_count))
    try:
        yield
    finally:
        _target.reset(token)


def target_arch():
    target = _target.get()
    if target is not None:
        return target[0]
    from cutlass.cutlass_dsl import CuTeDSL

    return CuTeDSL._get_dsl().get_arch_enum()


def target_sm_count() -> int | None:
    target = _target.get()
    return target[1] if target is not None else None


def smem_capacity() -> int:
    from cutlass.utils import get_smem_capacity_in_bytes

    arch = target_arch()
    return int(get_smem_capacity_in_bytes(f"sm_{arch.major}{arch.minor}"))
