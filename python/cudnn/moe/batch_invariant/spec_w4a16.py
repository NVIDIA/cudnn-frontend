# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""MXFP4 expert weights with BF16 activations.

Each E2M1 code is widened to BF16 and multiplied by its block's UE8M0 scale
with one BF16 round-to-nearest operation. The product is exact for scale
bytes 0 through 252. The largest codes can overflow at 253 and 254, and
255 denotes NaN. The decoded weights use the BF16 folds and epilogues of
:mod:`.spec` for both grouped GEMMs.
"""

from cudnn.quantize.batch_invariant import mx_spec

from ._gemm.generator import RASTERS, Knobs

MX_BLOCK = mx_spec.BLOCK
# Each decode stage reads a 32-bit word containing four consecutive scale bytes.
K_ALIGN = 4 * MX_BLOCK
W4A16_WEIGHT_TILE = 128
W4A16_TOKEN_TILES = (8, 16, 32, 64, 128)


def w4a16_knobs(token_tile: int, raster: str = "m") -> Knobs:
    """The W4A16 swapped record: 128 weight rows (one per transform thread) x ``token_tile`` tokens, 1-CTA, no cluster."""
    if token_tile not in W4A16_TOKEN_TILES:
        raise ValueError(f"the W4A16 swapped body takes the token tiles {W4A16_TOKEN_TILES}, not {token_tile}")
    if raster not in RASTERS:
        raise ValueError(f"the W4A16 swapped body takes the rasters {RASTERS}, not {raster!r}")
    return Knobs((W4A16_WEIGHT_TILE, token_tile), (1, 1), False, True, raster, 1, swap_ab=True)
