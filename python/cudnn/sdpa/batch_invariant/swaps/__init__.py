# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/attention/batch_invariant/swaps/__init__.py (2464c35d8).

"""The swap-AB attention body for units of at most ``launch.SWAPS_MAX_ROWS`` live rows (decode and multi-token decode): the
keys on the MMA M axis and the unit's rows on N. Host operand setup (``operands``), the TMA producer (``producer``) and the
gather warps of the small-page placement (``gather``), the two MMA folds (``mma``), the two ping-pong softmax warpgroups
(``softmax``), the correction warpgroup (``correction``) and the composition (``kernel``); ``launch`` compiles it behind raw
device addresses. It walks the row body's unit descriptors and stores the row body's bits."""
