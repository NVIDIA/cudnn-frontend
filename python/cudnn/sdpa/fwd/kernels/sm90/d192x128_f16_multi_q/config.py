# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dedicated D192/V128 parameters over the shared immutable Hopper ABI."""

from dataclasses import asdict, dataclass
from cudnn.sdpa.fwd.config_sm90 import D192_128_FLAVOR, TemplateParams as SharedTemplateParams, validate_params as validate_shared_params


@dataclass(frozen=True)
class TemplateParams(SharedTemplateParams):
    """The dedicated 128 x 96 row-split pipeline's specialization: one work tile per CTA, overlapped loop."""

    intra_wg_overlap: bool = True


def validate_params(params, flavor=D192_128_FLAVOR):
    if flavor != D192_128_FLAVOR:
        raise ValueError("the dedicated D192/V128 implementation requires its D192/V128 flavor")
    if params.has_score_max or params.has_score_sum_exp:
        raise ValueError("the dedicated D192/V128 implementation does not support score_max or score_sum_exp")
    validate_shared_params(params, flavor=D192_128_FLAVOR)


def from_shared(params):
    result = params if type(params) is TemplateParams else TemplateParams(**asdict(params))
    validate_params(result)
    return result
