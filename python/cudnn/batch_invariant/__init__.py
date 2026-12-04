# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pieces shared by the batch-invariant kernels (quantizers, attention).

* :mod:`.canon`: the canonical reduction engine -- a reduction's digits, their placement on lanes / warps / CTAs, and
  the one evaluation order every placement of a class must reproduce;
* :mod:`.fp_interface`: the floating-point interface the specifications and kernels are written against (exact CPU
  arithmetic, symbolic terms, CuTe DSL primitives with explicit rounding);
* :mod:`.dsl`: the CuTe DSL gate the batch-invariant entry points run before importing a kernel module.

Light imports only: no submodule is imported here, so ``import cudnn`` does not load the DSL or torch.
"""
