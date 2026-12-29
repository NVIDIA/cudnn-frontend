# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public MoE formats to MegaMoE operand types and combine-wire encodings."""

from __future__ import annotations

from ..._types import MoeFormat, parse_format

_COMBINE_WIRE_FORMATS = {
    MoeFormat.BF16: "bf16",
    MoeFormat.MXFP8: "32e4m3xe8m0",
}


def operand_quant_kind(value: MoeFormat) -> str:
    return {MoeFormat.MXFP8: "mxfp8_e4m3", MoeFormat.MXFP8_E5M2: "mxfp8_e5m2"}[value]


def operand_dtype(value: MoeFormat):
    """Resolve the kernel payload type only after the DSL compatibility check."""

    from ..cutedsl_src.quant_def import QuantKind

    return QuantKind(operand_quant_kind(value)).activation_dtype


def combine_wire_format(value: MoeFormat | str) -> str:
    """Return the kernel encoding for one public combine format."""

    return _COMBINE_WIRE_FORMATS[parse_format(value)]


__all__ = ["combine_wire_format", "operand_dtype", "operand_quant_kind"]
