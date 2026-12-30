# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Target admission and resources of the stream used by SE launches."""

from functools import cache
from hashlib import sha256
from pathlib import Path

# GPUs on which the direct SE kernels were compared with the cuDNN library.
QUALIFIED_CAPABILITIES = frozenset({(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0)})


def require_arch(capability):
    from cudnn.frost.buffers import cutedsl_arch_requirement_error

    error = cutedsl_arch_requirement_error(capability)
    if error:
        raise NotImplementedError(error)
    if capability == (10, 7):
        from cutlass.base_dsl.version_info import CUDA_VERSION

        if (CUDA_VERSION.major, CUDA_VERSION.minor) < (13, 4):
            raise NotImplementedError(
                "SE causal_conv1d on SM107 requires a CuTe DSL CUDA compiler >= 13.4; "
                f"found {CUDA_VERSION.major}.{CUDA_VERSION.minor}. Install nvidia-cutlass-dsl[cu13]."
            )


def stream_multiprocessors(device):
    """Read current-stream resources without synchronizing or retaining stream handles."""
    import torch
    from cuda.bindings import driver as cuda
    from cudnn._device import execution_context

    def checked(result):
        if result[0] != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"SE stream resource query failed: {result[0]}")
        return result[1]

    with torch.cuda.device(device):
        version = checked(cuda.cuDriverGetVersion())
        if version < 12040:
            # Green contexts were introduced in CUDA 12.4.
            return torch.cuda.get_device_properties(device).multi_processor_count
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        with execution_context(int(stream), torch.cuda.current_device()):
            kind = cuda.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
            direct = version >= 13010 and hasattr(cuda, "cuStreamGetDevResource")
            if direct and checked(cuda.cuStreamIsCapturing(stream)) != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE:
                # Driver 13.3 rejects the stream query on a capturing stream
                # (CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED), which also invalidates the
                # capture. The context query below is legal during capture.
                direct = False
            if direct:
                resource = checked(cuda.cuStreamGetDevResource(stream, kind))
            else:
                # CUDA 12 bindings expose the stream's converted green context.
                context = checked(cuda.cuStreamGetCtx(stream))
                resource = checked(cuda.cuCtxGetDevResource(context, kind))
            count = int(resource.sm.smCount)
            if count <= 0:
                raise RuntimeError("SE launch stream exposes no SM resources")
            return count


def require_dsl(what):
    from cudnn.frost.buffers import cutedsl_requirement_error, cutedsl_state, cutedsl_too_old

    installed, version = cutedsl_state()
    if not installed or cutedsl_too_old(version):
        raise ImportError(cutedsl_requirement_error(what, require_installed=True))


def admit(what, device):
    """Require the DSL and a GPU the direct kernels are qualified on; return its capability."""
    import torch

    require_dsl(what)
    capability = torch.cuda.get_device_capability(device)
    require_arch(capability)
    if capability not in QUALIFIED_CAPABILITIES:
        names = ", ".join(f"SM{major}{minor}" for major, minor in sorted(QUALIFIED_CAPABILITIES))
        raise NotImplementedError(f"{what} is qualified on {names}; this device is SM{capability[0]}{capability[1]}")
    return capability


def require_aligned(what, *tensors):
    """The kernels read and write aligned 128-bit vectors."""
    if any(t.data_ptr() % 16 for t in tensors):
        raise ValueError(f"{what} tensors require 16-byte aligned storage")


def reject_atomic_reductions(what):
    """Parameter gradients are reduced with atomics, so their bits can change between launches."""
    import warnings

    import torch

    if torch.are_deterministic_algorithms_enabled():
        message = f"{what} backward uses atomic parameter reductions and is not deterministic"
        if not torch.is_deterministic_algorithms_warn_only_enabled():
            raise RuntimeError(message)
        warnings.warn(message, UserWarning, stacklevel=3)


@cache
def source_digest(*names):
    """Digest of the adapter and kernel sources a compiled object depends on."""
    here = Path(__file__).resolve().parent
    return sha256(b"".join((here / name).read_bytes() for name in ("runtime.py", *names))).hexdigest()


def launch(entry, symbol, digest, tensors, constants):
    """Compile ``entry`` for these tensors (cached) and launch it on the current Torch stream."""
    import cutlass
    import torch
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_fake_tensor

    from cudnn._device import execution_context
    from cudnn.frost.compiled_cache import compile_cached

    dtypes = {torch.float16: cutlass.Float16, torch.bfloat16: cutlass.BFloat16, torch.float32: cutlass.Float32, torch.float64: cutlass.Float64}
    signature = tuple((str(t.dtype), tuple(t.shape), tuple(t.stride())) for t in tensors)
    device = tensors[0].device
    with torch.cuda.device(device):
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        with execution_context(int(stream), torch.cuda.current_device()):
            compiled = compile_cached(
                entry,
                *(make_fake_tensor(dtypes[t.dtype], tuple(t.shape), tuple(t.stride()), assumed_align=16) for t in tensors),
                cuda.CUstream(0),
                *constants,
                cache_key=repr((digest, symbol, signature, tuple(constants))),
                symbol=symbol,
                options="--enable-tvm-ffi",
            )
            compiled(*tensors, stream)
