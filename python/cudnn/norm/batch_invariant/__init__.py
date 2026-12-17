# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RMSNorm forward with fixed per-row arithmetic for rollout and training.

The package separates the arithmetic from its placement on the GPU. Of a
launch's row count, hidden size ``H``, input dtype and device, the class takes
``H`` and the dtype only and fixes every bit of a row's output: the granule
``V``, the lanes ``L`` and the order of the sum of squares. The placement takes
all four and only decides which thread of which CTA holds which lane, factoring
``L = C * T * K`` over ``C`` CTAs per row, ``T`` threads per row per CTA and
``K`` lanes per thread.

- ``_spec``: the class, and how ``V`` and ``L`` follow from ``H`` and the dtype.
- ``_knobs``: the legal placements and the lane map they share.
- ``_heuristic``: a device-aware cost model over the placements.
- ``_schedule``: picks the class from the graph and the placement from the
  device and the row count.
- ``kernel``: the CuTe DSL kernel and its compiled launcher.
- ``engine``: the graph engine behind the ``BATCH_INVARIANT`` numerical note.

The package exports what names a class without building a graph: ``class_for``, the ``RmsNormClass`` it returns (its
``name``), and ``QuantEpilogue``, the quantization of a class with a quantized output.

Example: a row of ``H = 32768`` BF16 elements has ``V = 8`` and ``L = 1024``.
Lane ``l`` folds granules ``l, l + 1024, l + 2048, l + 3072`` (32 elements),
group ``j`` is lanes ``32j .. 32j + 31``, and the 32 group sums form one block.
Three of its placements hold the lanes as follows (``s`` the slot of a thread,
``w`` a warp of a CTA):

    lanes              0 .. 31   32 .. 63   ..  512 .. 543   ..  992 .. 1023
    C=1 T=1024 K=1     warp 0    warp 1     ..  warp 16      ..  warp 31
    C=1 T=512  K=2     warp 0 s0 warp 1 s0  ..  warp 0 s1    ..  warp 15 s1
    C=8 T=128  K=1     CTA 0 w0  CTA 0 w1   ..  CTA 4 w0     ..  CTA 7 w3

In each, a group is one warp's butterfly on one slot, and the 32 group sums are
folded in group order; in the cluster, every CTA first pushes its 4 group sums
into all 8 CTAs, which then fold the same 32. All three produce the same bits,
and the schedule picks one from the row count and the device. A row of
``H = 131072`` BF16 elements has ``L = 2048`` lanes of 64 elements each: every
placement is a cluster (``C * T = 2048``), and the 64 group sums fold as two
blocks.
"""

from ._spec import QuantEpilogue as QuantEpilogue
from ._spec import RmsNormClass as RmsNormClass
from ._spec import class_for as class_for
