# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cudnn.norm.frost: the FROST (CuTe DSL) normalization steps -- ``AddNormQuantDecode`` (the residual add, the RMSNorm and the
quantization of the following projection's input in one launch: bf16 in; bf16, FP8 E4M3 or NVFP4 out; decode-time row counts; SM100-class
parts), ``NormPairQuantDecode`` (two RMSNorms and the FP8 E4M3 quantization of their outputs side by side under one scale per row, in
one launch; the same row counts and parts) and ``GatedNormQuantPrefill`` (the gated RMSNorm of a linear-attention layer per head of 128
with the static FP8 E4M3 quantization of its output in one launch, at prompt row counts; the bytes of the fused decode step; the same
parts).  Lazy exports with no DSL gate at attribute access: an entry is constructible, and declines by type, on a host without the DSL."""

from typing import Any

_LAZY_EXPORTS = {
    "AddNormQuantDecode": ("cudnn.norm.frost.add_norm_quant_decode", "AddNormQuantDecode"),
    "NormPairQuantDecode": ("cudnn.norm.frost.norm_pair_quant_decode", "NormPairQuantDecode"),
    "GatedNormQuantPrefill": ("cudnn.norm.frost.gated_norm_quant_prefill", "GatedNormQuantPrefill"),
    "Cfg": ("cudnn.norm.frost.kernel.add_norm_quant_decode_config", "Cfg"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attr_name = _LAZY_EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    import importlib

    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


__all__ = list(_LAZY_EXPORTS)
