# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sampling operators outside the graph API. The batch-invariant row class ``lse.row`` (softmax, log-softmax and
token log-probabilities over a logits row) lives in :mod:`cudnn.sampling.batch_invariant`; its public functions are
``cudnn.ops.softmax_forward``, ``cudnn.ops.log_softmax_forward`` and ``cudnn.ops.log_probs_forward``. Importing this
package pulls neither a tensor framework nor the CuTe DSL."""
