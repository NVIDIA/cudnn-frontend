# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed SM90 body over the existing graph binding and launch services."""

from dataclasses import replace
from .contract import Geometry


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    # An omitted scheduler keeps the existing adapter default. This resolves a
    # tuning default only; the implementation is already fixed by this host.
    knobs = knobs or knob_type()
    if knobs.sched_policy is None:
        from cudnn.sdpa.fwd.api_dsl import _causal_sched_policy

        scheduler = _causal_sched_policy(facts.s_kv, facts.d_qk, facts.d_v, 2) if not facts.thd and (facts.causal or facts.right_band_widening) else 0
        knobs = replace(knobs, sched_policy=scheduler)
    geometry = Geometry(packed_score_max=facts.thd and facts.has_score_max)
    if geometry.packed_score_max:
        # The unsplit THD host has one packed FP32 row port. Bind the maximum's UID, independent
        # offset tensor, packing and capacity through that port. The compiled epilogue chooses its value.
        facts = replace(facts, stats_t=facts.score_max_t, wants_stats=True, has_score_max=False, score_max_t=None)
    return lower_impl(spec, facts, geometry.canonical_knobs(knobs), selected_kernel=geometry)
