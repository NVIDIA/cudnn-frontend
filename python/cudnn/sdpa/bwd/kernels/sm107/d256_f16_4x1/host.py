# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The native D256 body over the shared parser, workspace and prepared chain."""

import torch

from cudnn.sdpa.bwd import api_dsl_sm107 as _sm107
from cudnn.sdpa.bwd import prepared_sm107 as _prepared
from cudnn.sdpa.bwd.api_dsl_sm107 import SdpaBwdDslSm107

from .config import PROFILE
from .contract import KERNEL_FILE, LEGACY_ROW, NAME, TEMPLATE_TAG


class SdpaBwdDslSm107D256FourByOne(SdpaBwdDslSm107):
    _NAME = NAME
    _BINDING_NAME = LEGACY_ROW

    def _allow_head_subgroups(self) -> bool:
        """The dense BF16 chain folds global dK/dV partials after all head chunks.

        Smaller chunks share their group's single K head in the grouped dQ
        rendering. Keep FP16, packed, per-member dQ and other arch lines on
        their original whole-group choices. A group of one head has nothing to split, so it never asks the device.
        """
        if self.thd or self.dtype != torch.bfloat16 or not _sm107.DQ_SINGLE_LAUNCH or self._gqa_group <= 1:
            return False
        return 107 <= _prepared._sm(self) <= 109

    def _check_head_dims(self):
        self._value_error_if(
            (self.head_dim_qk, self.head_dim_v) != (256, 256),
            f"{self._NAME}: the fixed native body requires D_QK = D_V = 256",
        )

    def _datapath_2x2_profile(self):
        return PROFILE

    def _kernel_file(self):
        return KERNEL_FILE

    def _template_tag(self):
        return TEMPLATE_TAG
