# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordered role and task claim of the persistent megakernels (claim-first; replaces Cluster Launch Control).

Every megakernel reserves two adjacent per-launch zeroed int32 counters at indices ``-3`` (``role_counter``) and
``-2`` (``task_counter``) of an existing per-launch zeroed counter array, immediately before the communication
stream's head word at index ``-1`` (no separate memset, no shared workspace counter, and concurrent streams calling
``recompute_forward_context`` never race):

* **Role claim (``role_counter`` at index ``-3``, ``_task_claim_device.claim_role``)**: every cluster claims its
  unique launch-arrival index ``role`` once at kernel entry.  Indices ``[0, comm_clusters)`` are the communication
  roles (so the first ``comm_clusters`` clusters that physically start on SMs always run communication, regardless
  of hardware cluster launch order); indices ``[comm_clusters, true_clusters)`` are active compute clusters; indices
  ``>= true_clusters`` skip TMEM/pipeline setup and exit immediately.
* **Task claim (``task_counter`` at index ``-2``, ``_task_claim_device.claim_and_broadcast``)**: compute clusters
  (and communication clusters with ``COMM_CLUSTERS_CLAIM = True`` once their communication stream finishes) claim
  compute tasks ``0, 1, ..., true_tasks - 1`` monotonically from ``task_counter`` (``logical_cluster =
  comm_clusters + claim``).  Keeping ``role_counter`` and ``task_counter`` disjoint ensures that a communication
  cluster whose stream finishes early (for example ``num_tokens == 0`` or single-macrobatch ``epilogue_combine``)
  can immediately join compute without ever taking an unclaimed communication role or decoding a negative task
  index.

Progress guarantee: role claims happen only in running clusters and are strictly increasing, so the first
``comm_clusters`` resident clusters always take all communication roles before any compute cluster starts.  Compute
tasks are claimed monotonically from ``task_counter`` starting at 0, so every producer task below a claimed compute
task is already held by a running cluster or completed.  Thus a single megakernel launch makes forward progress
whenever at least ``comm_clusters + 1`` schedulable cluster slots (``num_comm_sms + 2`` SMs) are available in the
launch stream's partition and any independent concurrent work sharing that partition can complete without waiting
on this kernel (multiple concurrent persistent megakernels on the same SM partition require their combined
``comm_clusters + 1`` to fit).

Grids are sized to ``min(capacity_clusters, resident_clusters)`` (stream- and Green-Context-aware via
``cuOccupancyMaxActiveClusters``): under uncontended execution all clusters are co-resident and communication
clusters switch in-place to compute; under partial SM contention, the first ``comm_clusters + 1``+ clusters make
progress immediately and queued clusters join compute (or exit immediately if work is done) as SMs free.

Host side (no CUTLASS import); the device operations are in ``_task_claim_device``.
"""

#: Bytes of one claim response, which ClaimPipeline's full barriers expect.
CLAIM_RESPONSE_BYTES = 16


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
    (respecting green-context SM partitions), cached per ``(device, cluster_size, partition_key)``.  Never
    silently falls back to ``SM_count // cluster_size`` or omits ``stream=``, and refuses cold occupancy queries
    during CUDA Graph capture."""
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


__all__ = [
    "CLAIM_RESPONSE_BYTES",
    "resident_clusters",
]
