# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collectives whose bits do not depend on the batch, for rollout and training.

A reducing collective (all-reduce, reduce-scatter, reduce) computes every output element as

    round(((x_0 + x_1) + x_2) + ... + x_{N-1})

over the N contributions in group-rank order: rank 0's value widened to FP32, each addition an FP32 add rounded to
nearest even with subnormals kept, then one rounding to the tensor's dtype (none for FP32). An element's bits depend
only on its N contributions: not on the tensor's size, the batch around it, the placement, or the rank that computes
it. Every rank gets the same bits, and a token gets the same bits in a rollout batch and a training batch. A NaN
result carries no specified payload.

The data-moving collectives (all-gather, all-to-all, broadcast, gather, scatter) copy bytes and are exact.

Bytes move through the caller's ``torch.distributed`` process group, used only for copies; the additions run in this
package's kernel. Every rank passes the same shape and dtype. Importing this package imports neither torch nor the
CuTe DSL.
"""
