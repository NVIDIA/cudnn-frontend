# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SM80 two-subgroup backward body compiled for cc 10.0, 10.3 and 10.7 (engine ``sdpa_bwd_sm100_f16_two_subgroup``).

Up to D_QK 256 the body runs its flavor tiles (``SdpaBwdDslSm100TwoSubgroup``); above, the wide geometry at 16x16 tiles
with one Q / dO stage and two gradient-column CTAs (``SdpaBwdDslSm100Wide576``).
"""

from .api_dsl import SdpaBwdDslSm80
from .api_dsl_sm80_wide import SdpaBwdDslSm80Wide
from .sm120_wide_contract import SM100_WIDE_PARTS


class SdpaBwdDslSm100TwoSubgroup(SdpaBwdDslSm80):
    _d64_body = False

    def _check_native_device(self, capability, device):
        self._not_implemented_error_if(
            tuple(capability) not in SM100_WIDE_PARTS, f"SM100 two-subgroup backward requires cc 10.0, 10.3 or 10.7; got {capability} on {device}"
        )


class SdpaBwdDslSm100Wide576(SdpaBwdDslSm80Wide):
    def _check_native_device(self, capability, device):
        self._not_implemented_error_if(
            tuple(capability) not in SM100_WIDE_PARTS, f"the D576 backward body requires cc 10.0, 10.3 or 10.7; got {capability} on {device}"
        )
