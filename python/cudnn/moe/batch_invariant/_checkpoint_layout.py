# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Shared FP8 and FP4 checkpoint layout conversions for packing and restoring expert weights.

Adapted from FlashInfer's flashinfer/fused_moe/batch_invariant/weight_layout.py (#10266, #10958).
"""

import torch

from cudnn._buffer_utils import check_buffers_disjoint
from cudnn._tupledict import TupleDict
from cudnn.quantize.batch_invariant import layout

from ._bf16 import interleave_fc1
from .blocks.epilogue import GROUP


def _reorder(t, gate_first, *, restore=False, inplace=False):
    # Byte views preserve all E4M3 encodings, including signed zeros, on CPU and CUDA.
    def reorder(x):
        if not restore:
            return interleave_fc1(x, gate_first=gate_first)
        e, rows, width = x.shape
        pairs = x.reshape(e, rows // (2 * GROUP), 2, GROUP, width)
        up, gate = pairs.unbind(2)
        return torch.cat((gate, up) if gate_first else (up, gate), dim=1).reshape_as(x)

    raw = t.view(torch.uint8)
    if inplace:
        # The scratch space for a large checkpoint is bounded by one expert.
        for expert in raw.split(1):
            expert.copy_(reorder(expert))
        return t
    return reorder(raw).view(t.dtype)


@torch.no_grad()
def restore(fc1, fc2, gated, gate_first, inplace, pair=None, block_scales=None):
    if not isinstance(gate_first, bool) or not isinstance(inplace, bool) or (gate_first and not gated):
        raise ValueError("inplace and gate_first must be bool, and gate_first requires gated weights")
    if inplace:
        readers = [("fc2", fc2)]
        if block_scales is not None:
            readers.extend([("w1_sf", block_scales[0]), ("w2_sf", block_scales[1])])
        check_buffers_disjoint([("fc1", fc1)], readers, what="in-place restores")
    extras = {}
    if pair is not None:
        e, rows, width = fc1.shape
        h = 2 * width
        i = rows // 2 if gated else rows

        def linear(sf, n, k):
            idx = layout._offsets(n, k, pair.block, "128x4", sf.device)
            return sf.index_select(1, idx.flatten()).reshape(e, n, k // pair.block)

        s1 = linear(block_scales[0], rows, h)
        s2 = linear(block_scales[1], h, i)
        extras["block_scales"] = (_reorder(s1, gate_first, restore=True) if gated else s1, s2)
    if gated:
        fc1 = _reorder(fc1, gate_first, restore=True, inplace=inplace)
    elif not inplace:
        fc1 = fc1.clone()
    return TupleDict(fc1=fc1, fc2=fc2, **extras)
