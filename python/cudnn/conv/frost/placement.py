# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convolution placement interface; measured family rules arrive with kernels.

Unmeasured new candidates follow cuDNN. The existing dense engine retains
its historical position independently, in the family ranking hook.
"""

LEAD = "lead"
TRAIL = "trail"

# Each later rule accepts (engine_name, Conv2dFacts, Config) and returns a
# placement or None outside its measured domain. First applicable rule wins.
RULES = ()


def position(engine_name, facts, config):
    for rule in RULES:
        verdict = rule(engine_name, facts, config)
        if verdict is not None:
            if verdict not in (LEAD, TRAIL):
                raise ValueError(f"invalid convolution placement {verdict!r}")
            return verdict
    return TRAIL
