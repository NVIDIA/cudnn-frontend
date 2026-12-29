# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Fixed swap-AB entry using shared graph lowering services."""

from dataclasses import replace

from .contract import geometry as select_geometry
from ...sm100.d128_fp8_swap_ab.contract import pdl_fields, persist_fields


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    knobs = knobs or knob_type()
    geometry = select_geometry(facts, knobs)  # reads the requested TILE_M, so it runs before canonicalization
    knobs = geometry.canonical_knobs(knobs)
    rows = geometry.query_tile * geometry.live_columns // 16  # live Q rows of the whole tile (two groups at TILE_M=32)
    geometry = replace(geometry, **pdl_fields(facts, knobs, rows), **persist_fields(facts, knobs, geometry))
    return lower_impl(spec, facts, knobs, selected_kernel=geometry)
