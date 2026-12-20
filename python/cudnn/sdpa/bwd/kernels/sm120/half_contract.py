# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which SM120 half backward body a declaration runs; no runtime imports."""

LEGACY_ROW = "sdpa_bwd_sm120"
FUSED = "sdpa_bwd_sm120_f16_fused"
# The SM80 two-subgroup body compiled for SM120: THD graphs, and every dense graph with D_QK or D_V above 256.
TWO_SUBGROUP = "sdpa_bwd_sm120_f16_two_subgroup"


def select_implementation(facts):
    """The body the SM120 half row runs for a declaration; lower_dsl_bwd dispatches on it."""
    from cudnn.sdpa.bwd.sm120_wide_contract import is_wide

    return TWO_SUBGROUP if facts.thd or is_wide(facts.d_qk, facts.d_v) else FUSED
