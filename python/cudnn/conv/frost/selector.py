# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Size-based family selection, independent of kernel imports and timings.

Later family modules supply a short rule and a legality predicate. Rules read
only Conv2dFacts; no runtime buffers or exact-shape lookup tables enter here.
"""

from dataclasses import dataclass
from typing import Callable

from .configs import Config, ConfigSchema
from .family_analyzer import Conv2dFacts


@dataclass(frozen=True)
class FamilySelector:
    schema: ConfigSchema
    choose: Callable[[Conv2dFacts], list[Config]]
    legal: Callable[[Conv2dFacts, Config], bool]

    def validate(self, facts, config):
        config = self.schema.validate(config)
        if not self.legal(facts, config):
            raise ValueError(f"configuration {config} is illegal for this declaration")
        return config

    def candidates(self, facts):
        candidates = list(self.choose(facts))
        if not 2 <= len(candidates) <= 4:
            raise ValueError("selector must return 2 to 4 configurations")
        ranked = []
        for candidate in candidates:
            candidate = self.validate(facts, candidate)
            if candidate not in ranked:
                ranked.append(candidate)
        if len(ranked) < 2:
            raise ValueError("selector must return 2 to 4 distinct legal configurations")
        return ranked

    def default(self, facts):
        # Support and explicit replay need one legal choice. Automatic ranking
        # keeps its separate two-to-four candidate contract.
        for candidate in self.choose(facts):
            try:
                return self.validate(facts, candidate)
            except ValueError:
                continue
        raise ValueError("selector has no legal default configuration")
