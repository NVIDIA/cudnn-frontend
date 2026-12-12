# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Performance-only knobs for FROST convolution engines in the shared ``cudnn.knob_type`` vocabulary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Collection, Mapping, Optional

import cudnn

from .tile_config import DEFAULT_CONFIG, ConvTileConfig

__all__ = ["ConvKnobs"]


def _resolve_knob_type(key: Any) -> "cudnn.knob_type":
    kt = cudnn.knob_type
    if isinstance(key, kt):
        return key
    if type(key) is int:
        return kt(key)
    raise ValueError(f"unsupported knob key {key!r}")


@dataclass(frozen=True)
class ConvKnobs:
    """Typed performance-only knob record for FROST convolution engines.

    Every field is a performance tuning axis (never a functional or numerical
    attribute). Converts to and from the shared ``{cudnn.knob_type: int}``
    public representation used by ``get_engine_and_knobs_at_index`` and
    ``create_execution_plan``.
    """

    tile: ConvTileConfig = DEFAULT_CONFIG
    stages: Optional[int] = None
    split_k_slices: int = 1
    swizzle_size: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.tile, ConvTileConfig):
            raise TypeError(f"ConvKnobs.tile must be a ConvTileConfig, got {type(self.tile).__name__}")
        if self.stages is not None and (type(self.stages) is not int or self.stages <= 0):
            raise ValueError(f"ConvKnobs.stages must be a positive int or None, got {self.stages!r}")
        if type(self.split_k_slices) is not int or self.split_k_slices < 1:
            raise ValueError(f"ConvKnobs.split_k_slices must be an int >= 1, got {self.split_k_slices!r}")
        if type(self.swizzle_size) is not int or self.swizzle_size < 1:
            raise ValueError(f"ConvKnobs.swizzle_size must be an int >= 1, got {self.swizzle_size!r}")

    def to_public_knobs(self, *, keys: Optional[Collection["cudnn.knob_type"]] = None) -> dict:
        """Convert to ``{cudnn.knob_type: int}``.

        When ``keys`` is omitted, emits the core tile/cluster axes plus any
        explicit schedule overrides (``STAGES`` when set, ``SPLIT_K_SLC`` and
        ``SWIZZLE`` when non-default). When ``keys`` is provided, emits exactly
        the requested knob keys in order.
        """
        kt = cudnn.knob_type
        cga_m, cga_n = self.tile.cluster_shape_mn
        all_values = {
            kt.TILE_M: self.tile.cta_tile_m,
            kt.TILE_N: self.tile.cta_tile_n,
            kt.TILEK: self.tile.cta_tile_k_bytes,
            kt.CTA_GROUP: self.tile.cta_group,
            kt.TILE_CGA_M: cga_m,
            kt.TILE_CGA_N: cga_n,
            kt.SPLIT_K_SLC: self.split_k_slices,
            kt.SWIZZLE: self.swizzle_size,
        }
        if self.stages is not None:
            all_values[kt.STAGES] = self.stages

        if keys is not None:
            out = {}
            for raw_key in keys:
                knob = _resolve_knob_type(raw_key)
                if knob not in all_values:
                    raise ValueError(f"ConvKnobs cannot emit knob {knob.name} (unset or unsupported)")
                out[knob] = all_values[knob]
            return out

        out = {
            kt.TILE_M: self.tile.cta_tile_m,
            kt.TILE_N: self.tile.cta_tile_n,
            kt.TILEK: self.tile.cta_tile_k_bytes,
            kt.CTA_GROUP: self.tile.cta_group,
            kt.TILE_CGA_M: cga_m,
            kt.TILE_CGA_N: cga_n,
        }
        if self.stages is not None:
            out[kt.STAGES] = self.stages
        if self.split_k_slices != 1:
            out[kt.SPLIT_K_SLC] = self.split_k_slices
        if self.swizzle_size != 1:
            out[kt.SWIZZLE] = self.swizzle_size
        return out

    @classmethod
    def from_public_knobs(
        cls,
        public: Mapping[Any, int],
        *,
        domains: Optional[Mapping["cudnn.knob_type", Collection[int]]] = None,
        defaults: Optional["ConvKnobs"] = None,
    ) -> "ConvKnobs":
        """Parse and validate a ``{cudnn.knob_type: int}`` mapping into a :class:`ConvKnobs`.

        ``domains`` optionally restricts the accepted knob keys and legal integer
        values for a specific engine direction (e.g. fprop vs wgrad). Omitted
        keys fall back to ``defaults`` (or ``ConvKnobs(DEFAULT_CONFIG)``).
        """
        kt = cudnn.knob_type
        known = {
            kt.TILE_M,
            kt.TILE_N,
            kt.TILEK,
            kt.CTA_GROUP,
            kt.TILE_CGA_M,
            kt.TILE_CGA_N,
            kt.STAGES,
            kt.SPLIT_K_SLC,
            kt.SWIZZLE,
        }
        base = defaults if defaults is not None else cls(DEFAULT_CONFIG)

        parsed: dict[cudnn.knob_type, int] = {}
        for raw_key, value in public.items():
            knob = _resolve_knob_type(raw_key)
            if knob not in known:
                raise ValueError(f"knob {knob.name} is not a FROST convolution knob")
            if type(value) is not int:
                raise ValueError(f"knob {knob.name} value must be an int, got {value!r}")
            if domains is not None:
                if knob not in domains:
                    raise ValueError(f"knob {knob.name} is not supported by this FROST convolution engine")
                if value not in domains[knob]:
                    raise ValueError(f"knob {knob.name}={value} is outside the supported domain")
            parsed[knob] = value

        cta_m = parsed.get(kt.TILE_M, base.tile.cta_tile_m)
        cta_n = parsed.get(kt.TILE_N, base.tile.cta_tile_n)
        cta_k_bytes = parsed.get(kt.TILEK, base.tile.cta_tile_k_bytes)
        cta_group = parsed.get(kt.CTA_GROUP, base.tile.cta_group)
        tile = ConvTileConfig(cta_m, cta_n, cta_k_bytes, cta_group)

        if kt.TILE_CGA_M in parsed and parsed[kt.TILE_CGA_M] != tile.cluster_shape_mn[0]:
            raise ValueError(f"knob TILE_CGA_M={parsed[kt.TILE_CGA_M]} is inconsistent with CTA_GROUP={tile.cta_group}")
        if kt.TILE_CGA_N in parsed and parsed[kt.TILE_CGA_N] != tile.cluster_shape_mn[1]:
            raise ValueError(f"knob TILE_CGA_N={parsed[kt.TILE_CGA_N]} must be {tile.cluster_shape_mn[1]}")

        stages = parsed.get(kt.STAGES, base.stages)
        split_k_slices = parsed.get(kt.SPLIT_K_SLC, base.split_k_slices)
        swizzle_size = parsed.get(kt.SWIZZLE, base.swizzle_size)
        return cls(
            tile=tile,
            stages=stages,
            split_k_slices=split_k_slices,
            swizzle_size=swizzle_size,
        )
