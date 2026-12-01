# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared MegaMoE environment setup for direction-specific MXFP8 compilers."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import torch

from ._cutedsl import require_rubin_cutedsl


def _prepare_rubin_environment(
    device: torch.device,
    *,
    cluster_size: int,
    context: str,
) -> tuple[tuple[int, int], int]:
    require_rubin_cutedsl()
    torch.cuda.set_device(device)
    architecture = torch.cuda.get_device_capability(device)
    if architecture not in ((10, 0), (10, 3), (10, 7)):
        raise RuntimeError(f"MegaMoE MXFP8 {context} requires SM100, SM103 or SM107, got {architecture}")

    target = f"sm_{architecture[0]}{architecture[1]}"
    configured_architecture = os.environ.get("CUTE_DSL_ARCH")
    if configured_architecture is not None and configured_architecture not in (target, target + "a"):
        raise RuntimeError(f"CUTE_DSL_ARCH must target {target} for MegaMoE MXFP8 {context}, got {configured_architecture!r}")

    from cutlass.cutlass_dsl import CuTeDSL

    if CuTeDSL().envar.arch not in (target, target + "a"):
        # HardwareInfo JITs its probe for the cached DSL default. The driver
        # probe selects the active CUDA context even in a heterogeneous process.
        from ....frost.occupancy import max_active_clusters

        launch_cluster_count = max_active_clusters(cluster_size, device)
    else:
        import cutlass.utils as utils

        launch_cluster_count = int(utils.HardwareInfo(device_id=torch.cuda.current_device()).get_max_active_clusters(cluster_size))
    if launch_cluster_count <= 0:
        raise RuntimeError("hardware occupancy query returned no launchable clusters")
    return architecture, launch_cluster_count


def compile_for_device(device: torch.device | int, kernel: Any, *args: Any, **kwargs: Any) -> Any:
    """Build an executable for this CUDA device without changing process-wide DSL settings."""
    require_rubin_cutedsl()
    import cutlass.cute as cute

    major, minor = torch.cuda.get_device_capability(device)
    compiled = cute.compile(kernel, *args, options=f"--gpu-arch sm_{major}{minor}a", **kwargs)
    if compiled.engine is not None:
        return compiled

    # DSL 4.8 emits target code when cross-compiling, but omits its JIT
    # execution engine when the process default targets another architecture.
    # A native object retains the original runtime signature and CUDA module.
    import ctypes

    from cutlass.cute.runtime import find_runtime_libraries, load_module

    with tempfile.TemporaryDirectory() as directory:
        # The native object emitter resolves cluster-launch symbols from the
        # process, including _cudaLaunchKernelEx from the active DSL runtime.
        for library in find_runtime_libraries(enable_tvm_ffi=False):
            ctypes.CDLL(library, mode=ctypes.RTLD_GLOBAL)
        symbol = "megamoe"
        path = Path(directory) / "megamoe.o"
        path.write_bytes(compiled.dump_to_object(symbol))
        return load_module(str(path))[symbol]


def _compile_kernel(kernel: Any, compile_kwargs: dict[str, Any]) -> Any:
    return compile_for_device(torch.cuda.current_device(), kernel, **compile_kwargs)


__all__ = ["_compile_kernel", "_prepare_rubin_environment", "compile_for_device"]
