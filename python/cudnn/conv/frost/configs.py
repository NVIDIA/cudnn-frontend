# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable configurations and the existing, persisted public knob vocabulary.

Variant numbers and axis meanings are append-only within each engine. A
variant describes ranges of settings, never a table indexed by problem shape.
"""

from __future__ import annotations

from dataclasses import dataclass

import cudnn


@dataclass(frozen=True)
class KnobAxis:
    name: str
    knob: cudnn.knob_type
    values: tuple[int, ...]
    default: int

    def __post_init__(self):
        object.__setattr__(self, "values", tuple(self.values))


@dataclass(frozen=True)
class Variant:
    id: int
    axes: tuple[KnobAxis, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "axes", tuple(self.axes))


@dataclass(frozen=True)
class Config:
    variant: int
    values: tuple[tuple[str, int], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "values", tuple(sorted((name, value) for name, value in self.values)))

    def get(self, name):
        return dict(self.values)[name]


@dataclass(frozen=True)
class ConfigSchema:
    variants: tuple[Variant, ...]

    def __post_init__(self):
        object.__setattr__(self, "variants", tuple(self.variants))
        if not self.variants or len({v.id for v in self.variants}) != len(self.variants):
            raise ValueError("configuration schema requires distinct variant ids")
        for variant in self.variants:
            if type(variant.id) is not int or variant.id < 0:
                raise ValueError("variant ids must be nonnegative integers")
            if len({a.name for a in variant.axes}) != len(variant.axes) or len({a.knob for a in variant.axes}) != len(variant.axes):
                raise ValueError("variant axis names and knob meanings must be distinct")
            for axis in variant.axes:
                if not axis.name or not isinstance(axis.knob, cudnn.knob_type) or axis.knob in (cudnn.knob_type.KERNEL_CFG, cudnn.knob_type.NOT_SET):
                    raise ValueError("axis must name an existing performance knob; KERNEL_CFG is reserved for the variant")
                if not axis.values or any(type(v) is not int for v in axis.values) or len(set(axis.values)) != len(axis.values):
                    raise ValueError("axis values must be distinct integers")
                if type(axis.default) is not int or axis.default not in axis.values:
                    raise ValueError("axis default must be in its legal values")

    def variant(self, number):
        if type(number) is int:
            for variant in self.variants:
                if variant.id == number:
                    return variant
        raise ValueError(f"unknown kernel variant {number!r}")

    @property
    def default(self):
        variant = self.variants[0]
        return Config(variant.id, tuple((a.name, a.default) for a in variant.axes))

    def validate(self, config):
        if not isinstance(config, Config):
            raise ValueError("expected a complete Config")
        variant = self.variant(config.variant)
        values = dict(config.values)
        if len(values) != len(config.values) or set(values) != {a.name for a in variant.axes}:
            raise ValueError("configuration must specify every variant axis exactly once")
        for axis in variant.axes:
            value = values[axis.name]
            if type(value) is not int or value not in axis.values:
                raise ValueError(f"{axis.name}={value!r} is outside the variant's legal values")
        return config

    def to_knobs(self, config):
        config = self.validate(config)
        values = dict(config.values)
        return {cudnn.knob_type.KERNEL_CFG: config.variant, **{a.knob: values[a.name] for a in self.variant(config.variant).axes}}

    def from_knobs(self, public):
        if not public:
            return self.default
        knobs = {}
        try:
            for key, value in public.items():
                if not isinstance(key, cudnn.knob_type) and type(key) is not int:
                    raise ValueError("knob keys must be public knob types or persisted integer ids")
                key = cudnn.knob_type(key)
                if type(value) is not int:
                    raise ValueError("knob values must be integers")
                knobs[key] = value
        except (TypeError, AttributeError) as exc:
            raise ValueError("expected a public knob assignment") from exc
        if cudnn.knob_type.KERNEL_CFG not in knobs:
            raise ValueError("explicit knobs require KERNEL_CFG")
        variant = self.variant(knobs[cudnn.knob_type.KERNEL_CFG])
        if set(knobs) != {cudnn.knob_type.KERNEL_CFG, *(a.knob for a in variant.axes)}:
            raise ValueError("explicit knobs must specify every variant axis and no unknown keys")
        return self.validate(Config(variant.id, tuple((a.name, knobs[a.knob]) for a in variant.axes)))
