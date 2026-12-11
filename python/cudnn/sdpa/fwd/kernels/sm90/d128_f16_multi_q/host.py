# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The multi-Q pipeline over the common graph binder and launch services."""

from .contract import geometry as _geometry


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    # Preserve an omitted scheduler for the shared adapter's persistent/walk
    # defaults. Only geometry is fixed here; no implementation selection runs.
    geometry = _geometry(facts)
    return lower_impl(spec, facts, geometry.canonical_knobs(knobs or knob_type()), selected_kernel=geometry)
