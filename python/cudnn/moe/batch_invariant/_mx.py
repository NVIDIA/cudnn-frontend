# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

from cudnn.quantize.batch_invariant.api import mxfp8_quantize_forward


def mxfp8_quantize_batch_invariant(x, layout, alignment, enable_pdl, *, valid):
    return mxfp8_quantize_forward(x, layout, enable_pdl, alignment, valid=valid)
