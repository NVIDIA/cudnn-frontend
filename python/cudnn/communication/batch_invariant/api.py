# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch entry points of the batch-invariant collectives (``cudnn.ops.<collective>_forward(..., batch_invariant=True)``).

Each function takes a contiguous CUDA tensor and a ``torch.distributed`` process group (None: the default group), runs
on torch's current stream, and returns a ``TupleDict`` whose one entry, ``output``, is a new tensor of the input's
dtype. Every rank of the group calls the function with the same shape, dtype and ``root``. The functions are not
differentiable. Only ``batch_invariant=True`` is served; ``torch.distributed`` serves the other collectives.

The reducing collectives (``all_reduce``, ``reduce_scatter``, ``reduce``) add bf16, f16 or f32 elements with the fixed
fold of :mod:`cudnn.communication.batch_invariant`: per element, the contributions in group-rank order, starting from
rank 0's value, each addition in FP32 rounded to nearest even, one rounding to the dtype. They need the CuTe DSL (>=
4.8.0) and a GPU of compute capability 8.0 or newer. The copying collectives move bytes of any dtype.
"""

import torch

from cudnn._api import cudnn_api
from cudnn._torch_stream import caller_stream, device_context
from cudnn._tupledict import TupleDict

from ._plan import make_plan
from ._spec import REDUCING, output_dims

_REDUCE_DTYPES = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}


def _collective(kind, input, group, root, placement=None):
    if not isinstance(input, torch.Tensor):
        raise TypeError(f"{kind}: input must be a torch.Tensor, got {type(input).__name__}")
    if input.device.type != "cuda":
        raise ValueError(f"{kind}: input must be a CUDA tensor; got device {input.device}")
    if input.dim() == 0:
        raise ValueError(f"{kind}: input needs at least one dimension")
    if not input.is_contiguous():
        raise ValueError(f"{kind}: input must be contiguous; got strides {tuple(input.stride())}")
    if kind in REDUCING and input.dtype not in _REDUCE_DTYPES:
        raise ValueError(f"{kind}: input dtype must be bfloat16, float16 or float32; got {input.dtype}")
    device = input.device.index
    plan = make_plan(kind, group, root, _REDUCE_DTYPES.get(input.dtype), input.element_size(), tuple(input.shape), device, placement)
    with device_context(device):
        output = torch.empty(output_dims(kind, input.shape, plan.world), dtype=input.dtype, device=input.device) if plan.writes_output else None
        workspace = torch.empty(plan.workspace_bytes, dtype=torch.uint8, device=input.device) if plan.workspace_bytes else None
        plan.run(
            input.data_ptr(),
            0 if output is None else output.data_ptr(),
            0 if workspace is None else workspace.data_ptr(),
            caller_stream(device),
        )
    return TupleDict(output=output)


def _require_batch_invariant(kind, batch_invariant):
    if batch_invariant is not True:
        raise ValueError(f"{kind}: unsupported batch_invariant={batch_invariant!r}; expected batch_invariant=True (torch.distributed serves the other paths)")


@cudnn_api(stability="experimental")
def all_reduce_forward(input, group=None, *, batch_invariant=False):
    """Sum ``input`` over the ranks of ``group``; every rank receives the sum.

    Returns ``output`` of the input's shape. Per element, the sum is the rank-order FP32 fold rounded once to the
    input's dtype (bf16, f16 or f32): its bits depend only on the N contributions to that element, so they do not
    change with the batch around it, with the tensor's size, or across ranks. Only ``batch_invariant=True`` is served.
    """
    _require_batch_invariant("all_reduce", batch_invariant)
    return _collective("all_reduce", input, group, None)


@cudnn_api(stability="experimental")
def reduce_scatter_forward(input, group=None, *, batch_invariant=False):
    """Sum ``input`` [N * d0, ...] over the N ranks of ``group``; rank ``r`` receives rows ``[r * d0, (r + 1) * d0)``.

    Returns ``output`` [d0, ...]. The sum is the fold of :func:`all_reduce_forward`, so a row has the same bits as the
    matching row of the all-reduce. Only ``batch_invariant=True`` is served.
    """
    _require_batch_invariant("reduce_scatter", batch_invariant)
    return _collective("reduce_scatter", input, group, None)


@cudnn_api(stability="experimental")
def reduce_forward(input, group=None, root=0, *, batch_invariant=False):
    """Sum ``input`` over the ranks of ``group`` onto group rank ``root``.

    Returns ``output`` of the input's shape on ``root`` (the fold of :func:`all_reduce_forward`) and ``None`` on every
    other rank. Only ``batch_invariant=True`` is served.
    """
    _require_batch_invariant("reduce", batch_invariant)
    return _collective("reduce", input, group, root)


@cudnn_api(stability="experimental")
def all_gather_forward(input, group=None, *, batch_invariant=False):
    """Concatenate every rank's ``input`` [d0, ...] along the leading dimension, in group-rank order.

    Returns ``output`` [N * d0, ...]: rows ``[r * d0, (r + 1) * d0)`` are rank ``r``'s input, byte for byte. Only
    ``batch_invariant=True`` is served.
    """
    _require_batch_invariant("all_gather", batch_invariant)
    return _collective("all_gather", input, group, None)


@cudnn_api(stability="experimental")
def all_to_all_forward(input, group=None, *, batch_invariant=False):
    """Exchange equal blocks: block ``s`` of this rank's ``input`` [N * d0, ...] goes to rank ``s``.

    Returns ``output`` [N * d0, ...] whose block ``r`` is block ``rank`` of rank ``r``'s input, byte for byte. Only
    ``batch_invariant=True`` is served.
    """
    _require_batch_invariant("all_to_all", batch_invariant)
    return _collective("all_to_all", input, group, None)


@cudnn_api(stability="experimental")
def broadcast_forward(input, group=None, root=0, *, batch_invariant=False):
    """Copy group rank ``root``'s ``input`` to every rank.

    Returns ``output`` of the input's shape, equal byte for byte to the root's input. On other ranks only the input's
    shape and dtype are read. Only ``batch_invariant=True`` is served.
    """
    _require_batch_invariant("broadcast", batch_invariant)
    return _collective("broadcast", input, group, root)


@cudnn_api(stability="experimental")
def gather_forward(input, group=None, root=0, *, batch_invariant=False):
    """Concatenate every rank's ``input`` [d0, ...] onto group rank ``root``, in group-rank order.

    Returns ``output`` [N * d0, ...] on ``root`` (rows ``[r * d0, (r + 1) * d0)`` are rank ``r``'s input, byte for
    byte) and ``None`` on every other rank. Only ``batch_invariant=True`` is served.
    """
    _require_batch_invariant("gather", batch_invariant)
    return _collective("gather", input, group, root)


@cudnn_api(stability="experimental")
def scatter_forward(input, group=None, root=0, *, batch_invariant=False):
    """Split group rank ``root``'s ``input`` [N * d0, ...] into N equal blocks; rank ``r`` receives block ``r``.

    Returns ``output`` [d0, ...], byte for byte. On other ranks only the input's shape and dtype are read. Only
    ``batch_invariant=True`` is served.
    """
    _require_batch_invariant("scatter", batch_invariant)
    return _collective("scatter", input, group, root)
