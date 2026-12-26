# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Shared FC1 arithmetic for the Blackwell and Rubin FP4 inference epilogues."""

from .activation import PackedF32, ScalarF32, activation_accumulator
from .mxfp4_device import ScalarF32 as MxScalarF32
from .mxfp4_spec import half_amax, quantize_half_precast
from .nvfp4_spec import fc1_activation, quantize_block_precast


def activation_pair(gate, up, alpha, clamp, variant):
    if variant is None:
        return fc1_activation(PackedF32, gate, up, alpha=alpha, clamp=clamp)
    return activation_accumulator(PackedF32, gate, up, variant=variant, alpha=alpha)


def _values(block):
    # A thread has all sixteen NVFP4 values, or half of one MX block.
    return tuple(block[i] for i in range(16))


def nvfp4_block(block, norm):
    return quantize_block_precast(ScalarF32, _values(block), norm=norm)


def mx_half_amax(block):
    return half_amax(MxScalarF32, _values(block))


def mx_quantize_half(block, low_amax, high_amax, kind):
    return quantize_half_precast(MxScalarF32, _values(block), low_amax, high_amax, quant_kind=kind)
