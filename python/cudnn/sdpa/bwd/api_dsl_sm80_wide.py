# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM80-family native wide backward: the SM120 wide body on cc 8.0, 8.6 and 8.9.

The wide body is the SM80 ``mma.sync`` template at 16x16 tiles with one Q / dO stage and two gradient-column CTAs, the
geometry that fits a 99 KiB per-CTA shared-memory budget. It is admitted on the parts it has run on.
"""

from .api_dsl_sm120_wide import SdpaBwdDslSm120Wide
from .sm120_wide_contract import SM80_WIDE_PARTS


class SdpaBwdDslSm80Wide(SdpaBwdDslSm120Wide):
    def _check_native_device(self, capability, device):
        self._not_implemented_error_if(
            tuple(capability) not in SM80_WIDE_PARTS, f"SM80 wide backward requires cc 8.0, 8.6 or 8.9; got {capability} on {device}"
        )
