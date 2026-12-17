# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Byte copies between the ranks of a ``torch.distributed`` process group.

Every call here copies bytes and adds nothing, so the process group's backend may move them however it likes (ring,
tree, NVLink, network) without changing a bit. Operands are device addresses viewed as ``uint8`` tensors that alias the
caller's memory: no call allocates device memory. Calls are synchronous with respect to torch's current stream (the
caller enters the launch stream first) and do not block the host on NCCL.
"""

_NOT_INITIALIZED = "batch-invariant collectives need an initialized torch.distributed process group"


class _Bytes:
    """``__cuda_array_interface__`` over ``nbytes`` bytes at ``ptr``, with no stream to synchronize."""

    __slots__ = ("__cuda_array_interface__",)

    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr, False), "version": 3, "strides": None}


def view(ptr, nbytes, device):
    """A ``uint8`` tensor aliasing ``nbytes`` bytes at device address ``ptr`` on CUDA ordinal ``device``."""
    import torch

    return torch.as_tensor(_Bytes(ptr, nbytes), device=torch.device("cuda", device))


def membership(group):
    """``(rank, world)`` of this process in ``group`` (None: the default process group)."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(_NOT_INITIALIZED)
    not_member = ValueError("this process is not a member of the process group")
    if group is not None and not isinstance(group, dist.ProcessGroup):
        if group is dist.GroupMember.NON_GROUP_MEMBER:  # what new_group returns to a non-member
            raise not_member
        raise TypeError(f"group must be a torch.distributed.ProcessGroup or None, got {type(group).__name__}")
    rank = dist.get_rank(group)
    if rank < 0:
        raise not_member
    return rank, dist.get_world_size(group)


def global_rank(group, rank):
    """The global rank of group rank ``rank``: what the ``src`` / ``dst`` arguments of ``torch.distributed`` take."""
    import torch.distributed as dist

    return rank if group is None else dist.get_global_rank(group, rank)


def all_gather(out, inp, group):
    """``out`` = every rank's ``inp``, in rank order."""
    import torch.distributed as dist

    # torch 2.13 renamed all_gather_into_tensor (which now warns) to all_gather_single.
    gather_all = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
    gather_all(out, inp, group=group)


def all_to_all(out, inp, group):
    """Block ``r`` of ``out`` = block ``rank`` of rank ``r``'s ``inp``; equal blocks."""
    import torch.distributed as dist

    dist.all_to_all_single(out, inp, group=group)


def broadcast(buf, src, group):
    """``buf`` = global rank ``src``'s ``buf``."""
    import torch.distributed as dist

    dist.broadcast(buf, src=src, group=group)


def gather(inp, outs, dst, group):
    """On global rank ``dst``, ``outs[r]`` = rank ``r``'s ``inp``; ``outs`` is None elsewhere."""
    import torch.distributed as dist

    dist.gather(inp, gather_list=outs, dst=dst, group=group)


def scatter(out, ins, src, group):
    """``out`` = ``ins[rank]`` of global rank ``src``; ``ins`` is None elsewhere."""
    import torch.distributed as dist

    dist.scatter(out, scatter_list=ins, src=src, group=group)
