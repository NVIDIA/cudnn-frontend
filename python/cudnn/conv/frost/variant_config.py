# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kernel variant metadata for FROST convolution specializations.

Composes :class:`ConvTileConfig` and :class:`ConvKnobs` with functional
specialization (operation direction, datatypes, epilogue, GPU architecture).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from cudnn.datatypes import _cudnn_to_frost_dtype_name

from .graph_analyzer import SUPPORTED_UNARY_EPILOGUES
from .knobs import ConvKnobs
from .tile_config import DEFAULT_CONFIG, ConvTileConfig, _SM100_SMEM_CAPACITY_BYTES, _fprop_stage_counts_and_smem

__all__ = ["ConvVariantConfig"]

_SUPPORTED_OPS = frozenset(("conv_fprop", "conv_wgrad", "conv_dgrad"))

# Canonical FROST dtype name -> (bit_width, short_alias, mlir_spelling)
_DTYPE_INFO: dict[str, tuple[int, str, str]] = {
    "bfloat16": (16, "bf16", "bf16"),
    "float16": (16, "fp16", "f16"),
    "float32": (32, "fp32", "f32"),
    "float8_e4m3fn": (8, "fp8_e4m3", "f8E4M3FN"),
    "float8_e5m2": (8, "fp8_e5m2", "f8E5M2"),
    "float4_e2m1fn_x2": (4, "fp4", "f4E2M1FN"),
    # Signed INT8 operands and output; INT32 is the INT8 accumulator.
    "int8": (8, "s8", "i8"),
    "int32": (32, "s32", "i32"),
}

_DTYPE_ALIASES: dict[str, str] = {
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp16": "float16",
    "f16": "float16",
    "half": "float16",
    "float16": "float16",
    "fp32": "float32",
    "f32": "float32",
    "float": "float32",
    "float32": "float32",
    "fp8_e4m3": "float8_e4m3fn",
    "e4m3": "float8_e4m3fn",
    "float8_e4m3fn": "float8_e4m3fn",
    "fp8_e5m2": "float8_e5m2",
    "e5m2": "float8_e5m2",
    "float8_e5m2": "float8_e5m2",
    "fp4": "float4_e2m1fn_x2",
    "e2m1": "float4_e2m1fn_x2",
    "float4_e2m1fn_x2": "float4_e2m1fn_x2",
    "s8": "int8",
    "i8": "int8",
    "int8": "int8",
    "s32": "int32",
    "i32": "int32",
    "int32": "int32",
}

_SMEM_CAPACITY_BY_ARCH: dict[str, int] = {
    "sm_100": _SM100_SMEM_CAPACITY_BYTES,
    "sm_100a": _SM100_SMEM_CAPACITY_BYTES,
    "sm_100f": _SM100_SMEM_CAPACITY_BYTES,
    "sm_103": _SM100_SMEM_CAPACITY_BYTES,
    "sm_103a": _SM100_SMEM_CAPACITY_BYTES,
    "sm_103f": _SM100_SMEM_CAPACITY_BYTES,
}


def _normalize_dtype(value: Any) -> str:
    if isinstance(value, str):
        canonical = _DTYPE_ALIASES.get(value.lower())
        if canonical is not None:
            return canonical
        raise ValueError(f"Unsupported dtype {value!r}; expected one of {sorted(_DTYPE_INFO)}")
    name = _cudnn_to_frost_dtype_name(value)
    if name in _DTYPE_INFO:
        return name
    raise ValueError(f"Unsupported dtype {value!r}; expected a supported dtype name or cudnn.data_type")


def _normalize_epilogue_attrs(attrs: Any) -> tuple[tuple[str, float], ...]:
    if not attrs:
        return ()
    items = attrs.items() if isinstance(attrs, Mapping) else attrs
    return tuple(sorted((str(k), float(v)) for k, v in items))


@dataclass(frozen=True)
class ConvVariantConfig:
    """Complete specialization metadata for one FROST convolution kernel variant.

    Composes :class:`ConvTileConfig` and :class:`ConvKnobs` with the functional
    specialization axes (direction, datatypes, epilogue, GPU target). Future
    configurable axes should be added as keyword-only fields with backward-
    compatible defaults so existing constructors continue to work unchanged.
    """

    op: str = "conv_fprop"
    tile: ConvTileConfig = DEFAULT_CONFIG
    ab_dtype: str = "bfloat16"
    c_dtype: Optional[str] = None
    acc_dtype: str = "float32"
    epilogue: str = "identity"
    epilogue_attrs: tuple[tuple[str, float], ...] = ()
    gpu_arch: str = "sm_100a"
    knobs: Optional[ConvKnobs] = field(default=None, kw_only=True)
    # Accept input channels that end in a partial mainloop tile. The variant
    # then promises only 16-byte channel rows, so it is a separate artifact.
    channel_tail: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if self.op not in _SUPPORTED_OPS:
            raise ValueError(f"Unsupported op {self.op!r}; expected one of {sorted(_SUPPORTED_OPS)}")
        if not isinstance(self.tile, ConvTileConfig):
            raise TypeError(f"ConvVariantConfig.tile must be a ConvTileConfig, got {type(self.tile).__name__}")

        ab_canonical = _normalize_dtype(self.ab_dtype)
        c_canonical = ab_canonical if self.c_dtype is None else _normalize_dtype(self.c_dtype)
        acc_canonical = _normalize_dtype(self.acc_dtype)
        object.__setattr__(self, "ab_dtype", ab_canonical)
        object.__setattr__(self, "c_dtype", c_canonical)
        object.__setattr__(self, "acc_dtype", acc_canonical)

        if self.channel_tail and (self.op != "conv_fprop" or ab_canonical == "float4_e2m1fn_x2"):
            raise ValueError(f"channel_tail applies to dense conv_fprop only; got op={self.op!r}, ab_dtype={ab_canonical!r}")

        if self.epilogue not in SUPPORTED_UNARY_EPILOGUES:
            raise ValueError(f"Unsupported epilogue {self.epilogue!r}; expected one of {sorted(SUPPORTED_UNARY_EPILOGUES)}")
        object.__setattr__(self, "epilogue_attrs", _normalize_epilogue_attrs(self.epilogue_attrs))

        if not isinstance(self.gpu_arch, str) or not self.gpu_arch.startswith("sm_"):
            raise ValueError(f"Invalid gpu_arch {self.gpu_arch!r}; expected an 'sm_*' target")

        if self.knobs is None:
            object.__setattr__(self, "knobs", ConvKnobs(tile=self.tile))
        else:
            if not isinstance(self.knobs, ConvKnobs):
                raise TypeError(f"ConvVariantConfig.knobs must be a ConvKnobs, got {type(self.knobs).__name__}")
            if self.knobs.tile != self.tile:
                raise ValueError(f"ConvVariantConfig.knobs.tile ({self.knobs.tile.name}) does not match tile ({self.tile.name})")

    @classmethod
    def from_knobs(cls, knobs: ConvKnobs, **kwargs: Any) -> "ConvVariantConfig":
        """Construct a variant from a :class:`ConvKnobs` plus functional specialization kwargs."""
        if "tile" in kwargs and kwargs["tile"] != knobs.tile:
            raise ValueError("tile kwarg conflicts with knobs.tile")
        kwargs["tile"] = knobs.tile
        return cls(**kwargs, knobs=knobs)

    @property
    def ab_dtype_bits(self) -> int:
        return _DTYPE_INFO[self.ab_dtype][0]

    @property
    def c_dtype_bits(self) -> int:
        return _DTYPE_INFO[self.c_dtype][0]

    @property
    def short_ab_dtype(self) -> str:
        return _DTYPE_INFO[self.ab_dtype][1]

    @property
    def short_c_dtype(self) -> str:
        return _DTYPE_INFO[self.c_dtype][1]

    @property
    def short_acc_dtype(self) -> str:
        return _DTYPE_INFO[self.acc_dtype][1]

    @property
    def mlir_ab_dtype(self) -> str:
        return _DTYPE_INFO[self.ab_dtype][2]

    @property
    def mlir_c_dtype(self) -> str:
        return _DTYPE_INFO[self.c_dtype][2]

    @property
    def mlir_acc_dtype(self) -> str:
        return _DTYPE_INFO[self.acc_dtype][2]

    @property
    def k(self) -> int:
        """Mainloop CTA-K tile size in input elements."""
        return self.tile.cta_tile_k(self.ab_dtype_bits)

    @property
    def channel_divisibility(self) -> int:
        """Input-channel divisibility the variant assumes: the whole mainloop tile, or one 16-byte row for a channel tail."""
        return 128 // self.ab_dtype_bits if self.channel_tail else self.k

    @property
    def cga_shape(self) -> tuple[int, int, int]:
        return self.tile.cga_shape

    @property
    def mma_inst_shape_mnk(self) -> tuple[int, int, int]:
        mma_m, mma_n = self.tile.mma_tiler_mn
        return (mma_m, mma_n, 256 // self.ab_dtype_bits)

    def pipeline_and_smem(self) -> tuple[int, int, int, int]:
        """Return ``(num_acc_stage, num_ab_stage, num_c_stage, shared_memory_bytes)``."""
        if self.op != "conv_fprop":
            raise NotImplementedError(f"pipeline_and_smem() is not yet implemented for op={self.op!r}")
        smem_cap = _SMEM_CAPACITY_BY_ARCH.get(self.gpu_arch, _SM100_SMEM_CAPACITY_BYTES)
        num_acc, num_ab, num_c, smem_bytes = _fprop_stage_counts_and_smem(
            self.tile,
            self.ab_dtype_bits,
            self.c_dtype_bits,
            smem_capacity=smem_cap,
        )
        if self.knobs is not None and self.knobs.stages is not None:
            num_ab = self.knobs.stages
        return num_acc, num_ab, num_c, smem_bytes

    @property
    def acc_stages(self) -> int:
        return self.pipeline_and_smem()[0]

    @property
    def stages(self) -> int:
        return self.pipeline_and_smem()[1]

    @property
    def c_stages(self) -> int:
        return self.pipeline_and_smem()[2]

    @property
    def shared_memory_bytes(self) -> int:
        return self.pipeline_and_smem()[3]

    @property
    def symbol(self) -> str:
        """Canonical C-identifier symbol name for this variant."""
        t = self.tile
        dtype_part = self.short_ab_dtype if self.ab_dtype == self.c_dtype else f"{self.short_ab_dtype}_{self.short_c_dtype}"
        base = f"{dtype_part}_{t.cta_tile_m}x{t.cta_tile_n}x{t.cta_tile_k_bytes}_{t.cta_group}cta_{self.epilogue}"
        if (
            self.op == "conv_fprop"
            and self.ab_dtype == self.c_dtype
            and self.acc_dtype == "float32"
            and self.knobs.split_k_slices == 1
            and self.knobs.stages is None
            and self.knobs.swizzle_size == 1
            and not self.channel_tail
        ):
            return f"frost_{base}"
        suffix = ""
        if self.knobs.split_k_slices > 1:
            suffix += f"_splitk{self.knobs.split_k_slices}"
        if self.knobs.stages is not None:
            suffix += f"_s{self.knobs.stages}"
        if self.knobs.swizzle_size > 1:
            suffix += f"_swz{self.knobs.swizzle_size}"
        if self.acc_dtype != "float32":
            # Otherwise an FP16-accumulate variant would share its FP32 twin's name.
            suffix += f"_acc{self.short_acc_dtype}"
        if self.channel_tail:
            suffix += "_ctail"
        return f"frost_{self.op}_{base}{suffix}"
