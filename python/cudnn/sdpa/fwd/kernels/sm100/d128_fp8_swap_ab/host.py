# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Fixed swap-AB entry using shared graph lowering services."""

from .contract import geometry as select_geometry


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    geometry = select_geometry(facts, knobs)
    return lower_impl(spec, facts, geometry.canonical_knobs(knobs or knob_type()), selected_kernel=geometry)
