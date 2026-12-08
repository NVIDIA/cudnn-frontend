# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from radixark/miles (miles/kernels/quant/nvfp4_qdq.py):
#   https://github.com/radixark/miles/pull/2864
#   https://github.com/radixark/miles/pull/5206

"""Compile-time numerical configuration for fused NVFP4 QDQ (no framework imports)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class NVFP4QDQErrorMode(IntEnum):
    """Four Over Six candidate error metric."""

    MAE = 0
    MSE = 1


@dataclass(frozen=True)
class NVFP4QDQConfig:
    """Compile-time numerical configuration for fused NVFP4 QDQ.

    ``error_use_fast_math`` retains Transformer Engine's knob name and selects
    FP16-rounded Four Over Six candidate-error evaluation.
    """

    use_4over6: bool = False
    e4m3_max: int = 448
    error_mode: NVFP4QDQErrorMode = NVFP4QDQErrorMode.MAE
    error_use_fast_math: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.use_4over6, bool):
            raise TypeError(f"use_4over6 must be a bool, got {type(self.use_4over6).__name__}.")
        if isinstance(self.e4m3_max, bool) or not isinstance(self.e4m3_max, int):
            raise TypeError(f"NVFP4 E4M3 max must be an int (256 or 448), got {type(self.e4m3_max).__name__}.")
        if self.e4m3_max not in (256, 448):
            raise ValueError(f"NVFP4 E4M3 max must be 256 or 448, got {self.e4m3_max!r}.")
        if not isinstance(self.error_mode, NVFP4QDQErrorMode):
            raise TypeError(f"error_mode must be an NVFP4QDQErrorMode, got {type(self.error_mode).__name__}.")
        if not isinstance(self.error_use_fast_math, bool):
            raise TypeError(f"error_use_fast_math must be a bool, got {type(self.error_use_fast_math).__name__}.")
        if not self.use_4over6 and self.e4m3_max != 448:
            raise ValueError("E4M3 max 256 is only supported when use_4over6=True.")
        if not self.use_4over6 and self.error_use_fast_math:
            raise ValueError("error_use_fast_math=True is only supported when use_4over6=True.")

    def canonical_compile_key(self) -> NVFP4QDQConfig:
        """Canonicalize parameters that are unused when ``use_4over6=False``."""
        if not self.use_4over6:
            return NVFP4QDQConfig(
                use_4over6=False,
                e4m3_max=448,
                error_mode=NVFP4QDQErrorMode.MAE,
                error_use_fast_math=False,
            )
        return self

    def tag(self) -> str:
        """Short deterministic identifier for kernel cache keys."""
        key = self.canonical_compile_key()
        if not key.use_4over6:
            return "std_e448"
        err = "mse" if key.error_mode == NVFP4QDQErrorMode.MSE else "mae"
        fm = "fp16err" if key.error_use_fast_math else "exact"
        return f"4o6_e{key.e4m3_max}_{err}_{fm}"


def parse_nvfp4_qdq_config(
    *,
    use_4over6: bool = False,
    e4m3_max: int = 448,
    error_mode: str | NVFP4QDQErrorMode = "MAE",
    error_use_fast_math: bool = False,
) -> NVFP4QDQConfig:
    """Validate public keyword options into a canonical :class:`NVFP4QDQConfig`."""
    if isinstance(error_mode, NVFP4QDQErrorMode):
        parsed_mode = error_mode
    elif isinstance(error_mode, str):
        normalized = error_mode.strip().upper()
        if normalized == "MAE":
            parsed_mode = NVFP4QDQErrorMode.MAE
        elif normalized == "MSE":
            parsed_mode = NVFP4QDQErrorMode.MSE
        else:
            raise ValueError(f"error_mode must be 'MAE' or 'MSE', got {error_mode!r}.")
    else:
        raise TypeError(f"error_mode must be 'MAE' or 'MSE', got {type(error_mode).__name__}.")
    return NVFP4QDQConfig(
        use_4over6=use_4over6,
        e4m3_max=e4m3_max,
        error_mode=parsed_mode,
        error_use_fast_math=error_use_fast_math,
    )


__all__ = [
    "NVFP4QDQConfig",
    "NVFP4QDQErrorMode",
    "parse_nvfp4_qdq_config",
]
