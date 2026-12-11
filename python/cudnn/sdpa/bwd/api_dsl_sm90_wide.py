# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SM80 two-subgroup backward body compiled for cc 9.0 (engine ``sdpa_bwd_sm90_f16_two_subgroup``).

Up to D_QK 256 the body runs its flavor tiles (``SdpaBwdDslSm90TwoSubgroup``); above, the wide geometry at 16x16 tiles
with one Q / dO stage and two gradient-column CTAs (``SdpaBwdDslSm90Wide``). Dense and packed THD graphs within
``native_sm80.graph_mismatch``.
"""

from .api_dsl import SdpaBwdDslSm80
from .api_dsl_sm80_wide import SdpaBwdDslSm80Wide
from .sm120_wide_contract import SM90_WIDE_PARTS


class SdpaBwdDslSm90TwoSubgroup(SdpaBwdDslSm80):
    _d64_body = False

    def _check_native_device(self, capability, device):
        self._not_implemented_error_if(tuple(capability) not in SM90_WIDE_PARTS, f"SM90 two-subgroup backward requires cc 9.0; got {capability} on {device}")


class SdpaBwdDslSm90Wide(SdpaBwdDslSm80Wide):
    def _check_native_device(self, capability, device):
        self._not_implemented_error_if(tuple(capability) not in SM90_WIDE_PARTS, f"SM90 wide backward requires cc 9.0; got {capability} on {device}")
