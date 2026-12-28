# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Graph domain of the small-head half implementation migration."""

from cudnn import data_type
from .half_flavor_contract import padded_shape


def in_domain(facts):
    fp8_kv = facts.kv_dtype in (data_type.FP8_E4M3, data_type.FP8_E5M2)
    mixed_kv = (
        ((facts.d_qk, facts.d_v) == (128, 128) and (fp8_kv or facts.kv_dtype == data_type.FP4_E2M1)) or ((facts.d_qk, facts.d_v) == (64, 64) and fp8_kv)
    ) and facts.dtype_o == facts.dtype
    return (
        facts.device_cc in ((10, 0), (10, 3))
        and padded_shape(facts) in ((32, 32), (64, 64), (128, 128))
        and not (facts.invalid or facts.is_backward or facts.is_fp8 or facts.is_mxfp8)
        and facts.dtype in (data_type.HALF, data_type.BFLOAT16)
        and (facts.uniform_dtype or mixed_kv)
    )
