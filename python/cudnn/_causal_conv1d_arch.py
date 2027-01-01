# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Internal functional and schedule policy for the causal-convolution family."""

from typing import Optional

FUNCTIONAL_COMPUTE_CAPABILITIES = frozenset(
    {
        (8, 0),
        (8, 6),
        (8, 7),
        (8, 9),
        (9, 0),
        (10, 0),
        (10, 3),
        (10, 7),
        (11, 0),
        (12, 0),
        (12, 1),
    }
)
F32X2_COMPUTE_CAPABILITIES = frozenset(
    {
        (10, 0),
        (10, 3),
        (10, 7),
        (11, 0),
        (12, 0),
        (12, 1),
    }
)

# The update route currently admits the same functional targets as the bulk
# route. Keep this semantic alias so diagnostics remain operation-specific even
# if the two implementations diverge later.
SUPPORTED_CAUSAL_CONV1D_UPDATE_COMPUTE_CAPABILITIES = FUNCTIONAL_COMPUTE_CAPABILITIES

INT32_MAX = (1 << 31) - 1
# Kernels form ``tile_end = first_token + 16`` in Int32. Reserve the largest
# possible tile overrun so that every accepted launch stays defined.
MAX_BULK_TOTAL_TOKENS = INT32_MAX - 15
# Packed kernels use ``(lower + upper) // 2`` during their device-side search.
MAX_BULK_PACKED_SEQUENCES = INT32_MAX // 2
MAX_BULK_SCALAR_GRID_CHANNELS = 256 * 65535


def is_functional_arch(compute_capability: tuple[int, int]) -> bool:
    return compute_capability in FUNCTIONAL_COMPUTE_CAPABILITIES


def cutedsl_target_requirement_error(compute_capability: tuple[int, int]) -> Optional[str]:
    """Return why the installed CuTe DSL cannot compile these kernels for the target, or None.

    Compute capability 10.7 compiles for its own target: the DSL build must
    name that target and its bound compiler must assemble it. A DSL at the
    version floor can lack either, and the failure would otherwise surface
    inside kernel compilation. Every other admitted target keeps its existing
    requirements, and nothing is imported for it.

    Reading the target imports the DSL. A DSL that cannot be imported compiles
    no target, so that is a reason as well: callers decline or fall back on it
    exactly as for a DSL without the target, instead of receiving the
    ``ImportError``.
    """

    if tuple(compute_capability) != (10, 7):
        return None
    from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_compiler_requirement_error

    try:
        return cutedsl_arch_requirement_error(tuple(compute_capability)) or cutedsl_compiler_requirement_error(tuple(compute_capability))
    except ImportError as error:
        return f"SM107 requires an importable CuTe DSL to compile for its target; the import failed: {error}"


def uses_vec8_schedule(compute_capability: tuple[int, int], n_channels: int) -> bool:
    return compute_capability in F32X2_COMPUTE_CAPABILITIES and n_channels % 8 == 0


def is_supported_causal_conv1d_update_compute_capability(
    compute_capability: tuple[int, int],
) -> bool:
    """Return whether the operation admits this functional target."""

    return is_functional_arch(compute_capability)


def supported_causal_conv1d_update_compute_capabilities_text() -> str:
    """Return the functional allowlist in a stable diagnostic format."""

    return ", ".join(f"{major}.{minor}" for major, minor in sorted(SUPPORTED_CAUSAL_CONV1D_UPDATE_COMPUTE_CAPABILITIES))
