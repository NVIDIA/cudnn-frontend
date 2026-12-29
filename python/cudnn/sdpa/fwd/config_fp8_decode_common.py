# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Immutable geometry parameters shared by the SM100/SM107 FP8 swap-AB body."""

from dataclasses import dataclass

from .config_common import TemplateParams


@dataclass(frozen=True)
class TemplateParamsDecode(TemplateParams):
    """Extra geometry for the new swap-AB route, without changing legacy records' cache keys."""

    decode_head_dim: int = 128
    decode_live_columns: int = 0
    # Under PDL the tile releases its dependent after the prologue when its RUNTIME grid has at most this many CTAs (one wave:
    # the device's SM count), else at grid exit; 0 = always at exit.
    decode_pdl_release_ctas: int = 0
    # The batch-invariant tile's PDL release: 1 = after the prologue, 0 = at grid exit (batch_invariant.lower decides).
    decode_pdl_early_release: int = 0
    # 1 = the batch-invariant split's persistent walk (KV_CHUNK_SPLIT=2), 0 = one CTA per absolute chunk. The CTA count is a
    # launch argument, so the record stays the same across SM counts.
    decode_bi_persist_ctas: int = 0
    # CTAs per SM the swap-AB unit is built for (d128_wide_resident_ctas, d256_resident_ctas): 1 = the whole SM and a deeper K / V ring,
    # 2 = two CTAs share the SM; 0 = the tile's default.
    decode_resident_ctas: int = 0
    # 1 = the 64-row swap-AB body's CTAs are persistent and take further units from cluster launch control; 0 = one CTA per unit.
    decode_persist: int = 0
