# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sampling operators outside the graph API. The batch-invariant row class ``lse.row`` (softmax, log-softmax and
token log-probabilities over a logits row) lives in :mod:`cudnn.sampling.batch_invariant`; its public functions are
``cudnn.ops.sampling.softmax_forward``, ``log_softmax_forward`` and ``log_probs_forward``. The token draws
(``sample.icdf.v1``, and over the kept sets of ``support.row.v1`` the top-k, top-p and min-p draws) live there too:
``cudnn.ops.sampling.from_probs_forward``, ``from_logits_forward`` and the five truncated ``*_from_*_forward``
functions. Importing this package pulls neither a tensor framework nor the CuTe DSL."""
