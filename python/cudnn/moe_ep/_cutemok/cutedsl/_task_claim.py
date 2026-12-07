# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Atomic task claim of the persistent megakernels: the clusters number their compute tasks from one int32
claim counter in global memory instead of Cluster Launch Control.  A communication cluster claims too, once its
communication stream is done (the backward's Wgrad outlasts the communication).

CLC hands a running cluster the ID of a cluster that has not launched yet; neither which pending cluster it
cancels nor the order in which the hardware launches clusters is specified, so a cluster can take a task whose
inputs come from a lower-numbered task that no resident cluster holds -- every resident cluster then waits on
a readiness counter that never moves.  A claim counter hands out 0, 1, 2, ... in the order of the claims: every
task below a claimed one is already held by a running cluster.

Protocol (one thread of CTA rank 0 per claim, ``claim_and_broadcast``): ``atom.add`` on the counter returns
the claim; ``st.async ... mbarrier::complete_tx::bytes`` writes it as a 16-byte response into every CTA of the
cluster and completes CLAIM_RESPONSE_BYTES of transaction on each CTA's full barrier -- the transport the hardware
uses for a Cluster Launch Control response, so ``ClaimPipeline`` (CUTLASS's PipelineClcFetchAsync: its full / empty
barriers, ``producer_acquire`` arming the expected bytes,
``consumer_wait`` / ``consumer_release``) stays as it is.  A claim below the launch's task count names a task;
the first claim at or past it stops the cluster.

Reset: every cluster of the grid makes exactly one failing claim (its last), so a launch makes exactly
``tasks + clusters`` claims and the claim that returns ``tasks + clusters - 1`` is the last access to the counter
in the launch: every other cluster has made its failing claim before it, and a cluster that took a smaller task
and is still running its tile never touches the counter again.  That claim stores 0, so the counter is 0 at every
launch boundary without a memset (CUDA graphs replay the launch as it is).  Every cluster of the grid -- a
communication cluster after its stream -- has to claim at least once for the count to hold: the grids are sized to
the resident cluster capacity (``resident_clusters``), never past it, so within an uncontended SM partition no
cluster waits for another to exit.

Residency assumption: ``resident_clusters`` queries the hardware occupancy capacity of the stream's device or
Green Context SM partition, not a dynamic SM reservation.  Because communication roles are assigned by physical
``cluster_idx < comm_clusters`` and producer/consumer progress requires all launched clusters to be co-resident,
each megakernel expects exclusive use of its stream's device or Green Context SM partition while executing (do
not overlap independent long-running kernels on the same SM partition; isolate concurrent work in a separate
Green Context).

Host side (no CUTLASS import); the device operations are in ``_task_claim_device``.
"""

#: Bytes of one claim response, which ClaimPipeline's full barriers expect.
CLAIM_RESPONSE_BYTES = 16

#: The workspace claim buffer: one counter per kernel that claims (TASK_CLAIM_SLOTS), each at the start of its own
#: 16 bytes -- the kernels take the counter as a tensor whose data they assume 16-byte aligned.
TASK_CLAIM_STRIDE = 4
TASK_CLAIM_SLOTS = {
    "bf16_fwd": 0,
    "bf16_fwd_shared_fc1": 1,
    "bf16_bwd": 2,
    "mxfp8_fwd": 3,
    "mxfp8_fwd_shared_fc1": 4,
    "mxfp8_bwd": 5,
}
TASK_CLAIM_WORDS = TASK_CLAIM_STRIDE * 8
assert len(TASK_CLAIM_SLOTS) <= TASK_CLAIM_WORDS // TASK_CLAIM_STRIDE


_RESIDENT_CLUSTERS = {}


def _checked_cuda(result, op: str):
    from cuda.bindings import driver as cuda

    status, *values = result
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA {op} failed: {status}")
    return values


def _handle_int(handle) -> int:
    try:
        return int(handle)
    except TypeError:
        value = getattr(handle, "value", None)
        if value is None:
            raise RuntimeError(f"CUDA handle {type(handle).__name__} is not representable as an integer")
        return int(value)


def _resolve_stream_and_context(device_index: int, stream):
    """Return ``(cu_stream, partition_key)`` for ``stream`` (or PyTorch's current stream on ``device_index``).

    Runs inside ``torch.cuda.device(device_index)`` so default stream ``0`` resolves against ``device_index``'s
    context, validates that ``stream`` belongs to ``device_index`` when ``cuStreamGetDevice`` is available, and
    distinguishes standard CUDA contexts vs Green Context SM partitions via lifetime-unique IDs (never reusing
    destroyed-and-recreated pointer handles or silently falling back to a per-device cached primary context).
    """
    import torch
    from cuda.bindings import driver as cuda

    if stream is None:
        from ._host_common import current_stream_handle

        cu_stream = current_stream_handle(device_index)
    elif isinstance(stream, cuda.CUstream):
        cu_stream = stream
    elif hasattr(stream, "cuda_stream"):
        cu_stream = cuda.CUstream(int(stream.cuda_stream))
    elif type(stream) is int:
        cu_stream = cuda.CUstream(stream)
    else:
        raise TypeError(f"unsupported stream type for resident_clusters: {type(stream).__name__}")

    with torch.cuda.device(device_index):
        capturing = False
        is_capturing = getattr(cuda, "cuStreamIsCapturing", None)
        if is_capturing is not None:
            (capture_status,) = _checked_cuda(is_capturing(cu_stream), "cuStreamIsCapturing")
            none_status = getattr(getattr(cuda, "CUstreamCaptureStatus", None), "CU_STREAM_CAPTURE_STATUS_NONE", 0)
            capturing = capture_status != none_status

        # Never invoke cuStreamGetDevice on a capturing stream: CUDA returns
        # CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED and invalidates the ongoing graph capture.
        if not capturing:
            get_device = getattr(cuda, "cuStreamGetDevice", None)
            if get_device is not None:
                (stream_device,) = _checked_cuda(get_device(cu_stream), "cuStreamGetDevice")
                if _handle_int(stream_device) != device_index:
                    raise ValueError(f"launch stream belongs to CUDA device {_handle_int(stream_device)}, expected {device_index}")

        get_ctx_v2 = getattr(cuda, "cuStreamGetCtx_v2", None)
        if get_ctx_v2 is not None:
            ctx, green = _checked_cuda(get_ctx_v2(cu_stream), "cuStreamGetCtx_v2")
            green_id = _handle_int(green) if green is not None else 0
            if not green_id:
                get_ctx_id = getattr(cuda, "cuCtxGetId", None)
                if get_ctx_id is not None:
                    (uid,) = _checked_cuda(get_ctx_id(ctx), "cuCtxGetId")
                    return cu_stream, ("context", _handle_int(uid))
                return cu_stream, ("context-handle", _handle_int(ctx))
            get_green_id = getattr(cuda, "cuGreenCtxGetId", None)
            if get_green_id is not None:
                (uid,) = _checked_cuda(get_green_id(green), "cuGreenCtxGetId")
                return cu_stream, ("green", _handle_int(uid))
            if _handle_int(cu_stream) in (0, 1, 2):
                raise RuntimeError("this CUDA binding requires an explicit Green Context stream")
            (uid,) = _checked_cuda(cuda.cuStreamGetId(cu_stream), "cuStreamGetId")
            return cu_stream, ("green-stream", _handle_int(uid))

        get_ctx = getattr(cuda, "cuStreamGetCtx", None)
        if get_ctx is None:
            raise RuntimeError("CUDA driver bindings provide neither cuStreamGetCtx_v2 nor cuStreamGetCtx")
        (ctx,) = _checked_cuda(get_ctx(cu_stream), "cuStreamGetCtx")
        get_ctx_id = getattr(cuda, "cuCtxGetId", None)
        if get_ctx_id is not None:
            (uid,) = _checked_cuda(get_ctx_id(ctx), "cuCtxGetId")
            return cu_stream, ("context", _handle_int(uid))
        return cu_stream, ("context-handle", _handle_int(ctx))


def resident_clusters(device, cluster_size: int, stream=None) -> int:
    """Clusters of ``cluster_size`` CTAs (one CTA per SM, the megakernels' shared memory) the device/context
    holds at once: ``cuOccupancyMaxActiveClusters`` through CUTLASS's ``HardwareInfo`` on the launch ``stream``
    (respecting green-context SM partitions), cached per ``(device, cluster_size, partition_key)``.  This reports
    partition capacity rather than reserving SMs at runtime, so callers must give the megakernel exclusive use of
    that device or Green Context SM partition while it runs.  Never silently falls back to
    ``SM_count // cluster_size`` or omits ``stream=``, and refuses cold occupancy queries during CUDA Graph
    capture."""
    import inspect
    import torch
    from cuda.bindings import driver as cuda

    if type(cluster_size) is not int or cluster_size <= 0:
        raise ValueError(f"cluster_size must be a positive int, got {cluster_size!r}")
    dev = torch.device(device)
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    cu_stream, partition_key = _resolve_stream_and_context(index, stream)
    key = (index, cluster_size, partition_key)
    value = _RESIDENT_CLUSTERS.get(key)
    if value is None:
        with torch.cuda.device(index):
            is_capturing = getattr(cuda, "cuStreamIsCapturing", None)
            if is_capturing is not None:
                (capture_status,) = _checked_cuda(is_capturing(cu_stream), "cuStreamIsCapturing")
                none_status = getattr(getattr(cuda, "CUstreamCaptureStatus", None), "CU_STREAM_CAPTURE_STATUS_NONE", 0)
                if capture_status != none_status:
                    raise RuntimeError(
                        "resident_clusters cold occupancy query is not allowed during CUDA Graph capture; " "warm up on this stream/context before capturing"
                    )
            try:
                from cutlass.utils import HardwareInfo

                info = HardwareInfo(index)
                params = inspect.signature(info.get_max_active_clusters).parameters
                if "stream" not in params:
                    raise RuntimeError("cutlass.utils.HardwareInfo.get_max_active_clusters does not accept a stream argument")
                value = int(info.get_max_active_clusters(cluster_size, stream=cu_stream))
            except Exception as exc:  # noqa: BLE001 -- fail closed instead of overestimating residency
                raise RuntimeError(f"cuOccupancyMaxActiveClusters query failed for device={index}, cluster_size={cluster_size}: {exc}") from exc
        if value <= 0:
            raise RuntimeError(f"cuOccupancyMaxActiveClusters returned non-positive residency {value} " f"(device={index}, cluster_size={cluster_size})")
        _RESIDENT_CLUSTERS[key] = value
    return value


def task_claims(workspace, device):
    """The workspace's claim counters (TASK_CLAIM_WORDS int32, zero once at allocation; every launch leaves its
    counter 0).  ``create_workspace`` allocates them; a workspace built otherwise gets them on first use."""
    import torch

    claims = getattr(workspace, "task_claims", None)
    if claims is None:
        claims = torch.zeros(TASK_CLAIM_WORDS, dtype=torch.int32, device=device)
        try:
            workspace.task_claims = claims
        except AttributeError:
            pass
        return claims
    target_device = torch.device(device)
    if target_device.type == "cuda" and target_device.index is None:
        target_device = torch.device("cuda", torch.cuda.current_device())
    if (
        type(claims) is not torch.Tensor
        or not claims.is_cuda
        or claims.device != target_device
        or claims.dtype != torch.int32
        or claims.ndim != 1
        or not claims.is_contiguous()
        or claims.numel() < TASK_CLAIM_WORDS
        or claims.data_ptr() % 16
    ):
        raise ValueError(f"workspace.task_claims must be a contiguous 16-byte aligned CUDA int32[>= {TASK_CLAIM_WORDS}] tensor on {target_device}")
    return claims


def task_claim_counter(workspace, device, kernel: str):
    """The one-element claim counter of ``kernel`` (a TASK_CLAIM_SLOTS key) in the workspace's claim buffer, 16-byte
    aligned (the buffer is a fresh allocation)."""
    word = TASK_CLAIM_SLOTS[kernel] * TASK_CLAIM_STRIDE
    return task_claims(workspace, device)[word : word + 1]


__all__ = [
    "CLAIM_RESPONSE_BYTES",
    "TASK_CLAIM_SLOTS",
    "TASK_CLAIM_STRIDE",
    "TASK_CLAIM_WORDS",
    "resident_clusters",
    "task_claim_counter",
    "task_claims",
]
