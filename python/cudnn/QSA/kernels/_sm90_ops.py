# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared primitive helpers for the SM90 QSA kernels."""

import hashlib
from pathlib import Path

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import arith
from cutlass.cute.arch.nvvm_wrappers import inline_ptx

I32, F32 = cutlass.Int32, cutlass.Float32
FROST_SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


@cute.jit
def _select_i32(p, a, b):
    return I32(arith.select(p.ir_value(), I32(a).ir_value(), I32(b).ir_value()))


@cute.jit
def _select_f32(p, a, b):
    return F32(arith.select(p.ir_value(), F32(a).ir_value(), F32(b).ir_value()))


@cute.jit
def _cp_async_16_l2_256b(smem_dst, gmem_src, copy_bytes):
    inline_ptx(
        "cp.async.cg.shared.global.L2::256B [$0], [$1], 16, $2;",
        write_only_types=[],
        read_only_args=[smem_dst.data_ptr().toint(), gmem_src.toint(), copy_bytes],
    )
