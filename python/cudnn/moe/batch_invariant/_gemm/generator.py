# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""The dense GEMM classes as a kernel generator on the engine.

A GEMM kernel is generated from four typed parts, and nothing else:

* the **reduction** (``spec.py``): a ``fold`` digit over the K steps of one opaque MMA instruction, and for the
  split class a second ``fold`` over chunks -- a ``canon.Plan`` whose register-level folds are the only source of
  per-element order;
* the **mainloop block** (:class:`MainloopBlock`): the tcgen05 K pipeline (``blocks/mainloop.py``), opaque to the
  engine below one instruction; its step width is the format's, its instruction variant is a function of the knobs
  and is the single hardware assumption (A2) the GPU configuration-agreement tests discharge;
* the **knobs** (:class:`Knobs`): tile M/N, 1-/2-CTA MMA, cluster shape, raster order, swizzle, grid size and the
  in-CTA chunk fold. They choose which CTA owns which output tile, the pipeline depth and the launch geometry;
  they cannot reach the reduction or the epilogue arithmetic. The enumerated knob product filtered by the kernel's
  own acceptance is the configuration space the guarantee is claimed over;
* the **epilogue chain** (``spec.EpilogueChain``): the elementwise ops the specification applies after the fold
  (the fp8 classes' per-tensor scale, the conversion).

``lean_cases.py`` emits the knob records of the whole space and of the dispatcher's choices from these objects,
so ``GEMMConfig.lean`` validates the actual spaces (``gemm_space_ok``, ``gemm_fp8_space_ok``), the actual dispatch
(``gemm_dispatch_in_space``) and instantiates ``config_invariance`` on them.
"""

from __future__ import annotations

import re

from dataclasses import dataclass

from typing import Dict, List, Optional, Tuple

from cudnn.quantize.batch_invariant import canon
from cudnn.moe.batch_invariant._gemm.spec import BLOCK_SCALED, ELEM_BITS_OF, FP8_BLOCKSCALE_FMTS, MMA_K_OF, MMA_OP_OF, MX_MIXED_FMTS, SF_FMT, SF_VEC, k_steps

MMA_K_BLOCKS = 4  # instruction K-steps per smem stage: the static inner radix of the mainloop's blocked fold

K_TILE_BYTES = 128  # bytes of K per operand row in one smem stage (the 128-byte-swizzled TMA box)

K_BLOCK_VALUES = {"mxfp4w8a": (128, 256), "mxfp4w8a_k64": (128, 256)}

DEFAULT_K_BLOCK: Dict[str, int] = {}  # a format's default k-block when it is not the 128-byte rule

SWAP_K_BLOCK = {"mxfp4w8a_k64": 256}


def default_k_block(in_fmt: str) -> int:
    """K elements per smem stage under the format's default: 128 bytes of the A operand's row, or the class's declared choice."""
    return DEFAULT_K_BLOCK.get(in_fmt) or K_TILE_BYTES * 8 // ELEM_BITS_OF[in_fmt]


def inner_radix(in_fmt: str = "bf16", k_block: int = 0) -> int:
    """Instruction K-steps per smem stage: what one stage holds at the format's step (the 128-byte default: 4 for the
    32-byte steps of both bf16 and fp8), or at an explicit ``k_block`` (`Knobs.k_block`, the formats of ``K_BLOCK_VALUES``).
    The inner radix of ``MainloopBlock.lowering()``; Lean's ``kblockLoopG_eq_kfoldG`` holds for every value of it."""
    kb = k_block or default_k_block(in_fmt)
    assert kb % MMA_K_OF[in_fmt] == 0, (in_fmt, kb)
    return kb // MMA_K_OF[in_fmt]


TILES_N = (32, 64, 128, 192, 256)

TILES_N_DENSE_NARROW = (8, 16)

PRUNED_DENSE = frozenset({((128, 8), False), ((256, 16), True)})

TILES_M = {
    False: (64, 128),
    True: (128, 256),
}  # 1-CTA / 2-CTA MMA (mma tiler M; the CTA holds half for 2-CTA)

CLUSTERS = ((1, 1), (2, 1), (1, 2), (2, 2), (4, 1), (1, 4))

RASTERS = ("m", "n")

SWIZZLES = (1, 2, 4, 8)

CTA_CHUNKS_MAX_TN = {
    "bf16": 256,
    "e4m3": 256,
    "e5m2": 256,
    "mxfp8": 192,
    "mxfp8_k64": 256,
    "nvfp4": 192,
    "nvfp4_k128": 256,
    "mxfp4": 192,
    "mxfp4_k128": 256,
    "mxfp4w8a": 192,
    "mxfp4w8a_k64": 256,
    "e4m3_bs": 128,
}

TILES_N_BLOCKSCALED = (64, 128, 192, 256)

TILES_M_BLOCKSCALED = {False: (128,), True: (256,)}

TILES_N_FP8BS = (16, 32, 64, 128, 256)

TILES_M_FP8BS = TILES_M_BLOCKSCALED

MAX_CLUSTER_DIM_BLOCKSCALED = 4

CLUSTER_K = (1, 2, 4)

MAX_TILE_N_CLUSTER_K = {2: 128, 4: 64}

TILES_N_NARROW = (8, 16, 32)

SWAP_WIDE_TILE_N = 64

SWAP_WIDE_FMTS = (
    "mxfp8",
    "mxfp8_k64",
    "mxfp4",
    "mxfp4_k128",
    "mxfp4w8a",
    "mxfp4w8a_k64",
)

TILE_M_BREUSE = 512

BREUSE_FMTS = ("nvfp4_k128", "mxfp8_k64", "mxfp4_k128", "mxfp4w8a_k64")

_PLACEMENT_TOKENS = re.compile(r"_r[mn]_sw\d+|_g\d+")


@dataclass(frozen=True)
class Knobs:
    """One point of the generator's configuration space. Field layout, equality and ``describe()`` are stable:
    they key the compiled-kernel cache."""

    mma_tiler_mn: Tuple[int, int] = (256, 256)
    cluster_shape_mn: Tuple[int, int] = (2, 1)
    use_2cta_instrs: bool = True
    use_tma_store: bool = True  # the only store path that compiles with dynamic shapes
    raster_along: str = "m"
    swizzle_size: int = 1
    grid_clusters: int = 0  # persistent grid size in clusters; 0 = the launch device's co-resident cluster count
    cta_chunks: bool = False  # the in-CTA chunk fold (split class): one CTA folds every chunk of its tile
    cluster_k: int = 1  # in-cluster split-K factor (block-scaled body): the record computes the class kchunk[cluster_k]
    swap_ab: bool = False  # the decode specialisation (block-scaled body): operands swapped, one token tile for all tokens
    k_block: int = 0  # K elements per smem stage: 0 = the format's default, else a value of K_BLOCK_VALUES[in_fmt] (a lowering choice)
    gather_a: bool = False  # the gather form (block-scaled swapped body): the token rows read by the kernel through the plan's map

    # named views
    @property
    def tile_m(self) -> int:
        return self.mma_tiler_mn[0]

    @property
    def tile_n(self) -> int:
        return self.mma_tiler_mn[1]

    @property
    def cluster_m(self) -> int:
        return self.cluster_shape_mn[0]

    @property
    def cluster_n(self) -> int:
        return self.cluster_shape_mn[1]

    @property
    def cta_tile_mn(self) -> Tuple[int, int]:
        return (self.tile_m // (2 if self.use_2cta_instrs else 1), self.tile_n)

    @property
    def b_reuse(self) -> bool:
        """The B-reuse record: tile M = 2 x the instruction's M (512 on the 2-CTA instruction; the sm_107 block-scaled
        classes only)."""
        return self.tile_m == TILE_M_BREUSE

    @property
    def inst_m(self) -> int:
        """The MMA instruction's M: the tile M, or half of it for the B-reuse record (two instructions per K step)."""
        return self.tile_m // 2 if self.b_reuse else self.tile_m

    def well_formed(self, in_fmt: str = "bf16") -> bool:
        """The body's static knob constraints (mirror of ``BIK.GEMM.ConfigOK`` / ``ConfigOKFp8`` / ``ConfigOKBlockScaled*``):
        for the dense classes the 8-wide decode tile exists on the 1-CTA ``kind::f16`` instruction only (``kind::f8f6f4``
        admits N >= 16) and the block-scaled knobs are off; for the block-scaled classes the instruction's own
        restrictions (MMA M 128 / 256, tile N 64 .. 256 or a swapped token tile, cluster dims at most 4, the in-cluster
        split and B-reuse records' shapes)."""
        two = self.use_2cta_instrs
        cm, cn = self.cluster_shape_mn
        cl_ok = cm in (1, 2, 4, 8, 16) and cn in (1, 2, 4, 8, 16) and cm * cn <= 16 and (not two or cm % 2 == 0)
        ok = (
            cl_ok
            and self.raster_along in RASTERS
            and self.swizzle_size in SWIZZLES
            and self.use_tma_store
            and (self.k_block == 0 or self.k_block in K_BLOCK_VALUES.get(in_fmt, ()))
        )
        if in_fmt in FP8_BLOCKSCALE_FMTS:
            return (
                ok
                and self.tile_m in TILES_M_FP8BS[two]
                and self.tile_n in TILES_N_FP8BS
                and (self.tile_n >= 32 or not two)
                and self.cluster_k == 1
                and not self.swap_ab
                and not self.cta_chunks
            )
        if in_fmt in BLOCK_SCALED:
            tm_ok = self.tile_m in TILES_M_BLOCKSCALED[two] or (self.b_reuse and in_fmt in BREUSE_FMTS and two and not self.swap_ab and self.cluster_k == 1)
            ok = ok and tm_ok and cm <= MAX_CLUSTER_DIM_BLOCKSCALED and cn <= MAX_CLUSTER_DIM_BLOCKSCALED and self.cluster_k in CLUSTER_K
            if self.swap_ab:
                ok = (
                    ok
                    and cn == 1
                    and self.cluster_k == 1
                    and ((self.tile_n in TILES_N_NARROW and not two) or (self.tile_n == SWAP_WIDE_TILE_N and in_fmt in SWAP_WIDE_FMTS))
                )
            else:
                ok = ok and self.tile_n in TILES_N_BLOCKSCALED
            if self.cluster_k > 1:
                ok = ok and cm == 1 and cn == 1 and not two and self.tile_n <= MAX_TILE_N_CLUSTER_K[self.cluster_k]
            if self.cta_chunks:
                ok = ok and self.cluster_k == 1 and not self.swap_ab and not self.b_reuse and self.tile_n <= CTA_CHUNKS_MAX_TN[in_fmt]
            return ok
        tm_ok = self.tile_m in TILES_M[two]
        # the decode tiles: N 16 on both CTA groups; N 8 on the 1-CTA kind::f16 instruction only
        tn_ok = (32 <= self.tile_n <= 256 and self.tile_n % 32 == 0) or (
            self.tile_n in TILES_N_DENSE_NARROW and (self.tile_n >= 16 or (not two and in_fmt == "bf16"))
        )
        ok = ok and tm_ok and tn_ok and self.cluster_k == 1 and not self.swap_ab
        if self.cta_chunks:
            ok = ok and self.tile_n <= CTA_CHUNKS_MAX_TN[in_fmt]  # the running sum fits next to the accumulator stages
        return ok

    def describe(self) -> str:
        return (
            f"mma{self.tile_m}x{self.tile_n}_cl{self.cluster_m}x{self.cluster_n}"
            f"_{'2cta' if self.use_2cta_instrs else '1cta'}_{'tma' if self.use_tma_store else 'st'}_r{self.raster_along}_sw{self.swizzle_size}"
            + (f"_g{self.grid_clusters}" if self.grid_clusters else "")
            + (f"_ck{self.cluster_k}" if self.cluster_k > 1 else "")
            + ("_swap" if self.swap_ab else "")
            + ("_cc" if self.cta_chunks else "")
            + (f"_kb{self.k_block}" if self.k_block else "")
            + ("_ga" if self.gather_a else "")
        )

    def describe_object(self) -> str:
        """The compile-time identity of the knobs: ``describe()`` without its placement tokens (the raster order, the
        swizzle size and the grid are launch arguments of the compiled object, ``blocks/scheduler.py``). Derived from
        ``describe()`` so that a knob added there is part of the object's identity too."""
        return _PLACEMENT_TOKENS.sub("", self.describe())

    def instruction(self, in_fmt: str = "bf16") -> str:
        """The MMA instruction variant these knobs select for the format: the A2 assumption surface."""
        if in_fmt in BLOCK_SCALED:
            kind = {
                "mxfp8": "kind::mxf8f6f4.block_scale",
                "mxfp8_k64": "kind::mxf8f6f4.block_scale",
                "nvfp4": "kind::mxf4nvf4.block_scale",
                "nvfp4_k128": "kind::mxf4nvf4.block_scale",
                "mxfp4": "kind::mxf4.block_scale",
                "mxfp4_k128": "kind::mxf4nvf4.block_scale",
                "mxfp4w8a": "kind::mxf8f6f4.block_scale",
                "mxfp4w8a_k64": "kind::mxf8f6f4.block_scale",
            }[in_fmt]
            sf = f" sf={SF_FMT[in_fmt]}/{SF_VEC[in_fmt]}"
            if in_fmt in MX_MIXED_FMTS:
                # the mixed classes name their operand formats; the swapped decode record exchanges them (the e2m1 weight
                # as the instruction's A, the e4m3 tokens as its B)
                sf += " b=e2m1 a=e4m3" if self.swap_ab else " a=e4m3 b=e2m1"
            arch = " (sm_107a)" if in_fmt.endswith(("_k64", "_k128")) else ""
            breuse = " x2 b-reuse (FILL/LASTUSE)" if self.b_reuse and in_fmt in BREUSE_FMTS else ""
        else:
            kind = "kind::f16" if in_fmt == "bf16" else "kind::f8f6f4"
            sf = arch = breuse = ""
        return f"tcgen05.mma.cta_group::{2 if self.use_2cta_instrs else 1}.{kind} " f"{self.inst_m}x{self.tile_n}x{MMA_K_OF[in_fmt]}{sf}{arch}{breuse}"

    def lean(self) -> str:
        """The record ``BIK.GEMM.Config`` (tm, tn, clusterM, clusterN, twoCta, rasterM, swizzle, ctaChunks, clusterK,
        swapAb)."""
        return (
            f"⟨{self.tile_m}, {self.tile_n}, {self.cluster_m}, {self.cluster_n}, "
            f"{'true' if self.use_2cta_instrs else 'false'}, {'true' if self.raster_along == 'm' else 'false'}, {self.swizzle_size}, "
            f"{'true' if self.cta_chunks else 'false'}, {self.cluster_k}, {'true' if self.swap_ab else 'false'}⟩"
        )


def knob_product(
    swizzles=SWIZZLES,
    clusters=CLUSTERS,
    cta_chunks: bool = False,
    in_fmt: str = "bf16",
) -> List[Knobs]:
    """Every well-formed knob combination, before the kernel's shape-dependent acceptance: 888 records for bf16 (720 at the
    tiles N 32..256 plus 168 decode-tile records), 840 for the fp8 formats (no 8-wide tile on ``kind::f8f6f4``).
    ``cta_chunks=True`` adds the in-CTA chunk-fold twin of every record under the TMEM budget, which only the split
    classes accept."""
    out = []
    bs = in_fmt in BLOCK_SCALED
    for two in (False, True):
        tms = TILES_M_BLOCKSCALED[two] + ((TILE_M_BREUSE,) if two and in_fmt in BREUSE_FMTS else ()) if bs else TILES_M[two]
        tns = TILES_N_BLOCKSCALED + TILES_N_NARROW if bs else TILES_N + TILES_N_DENSE_NARROW
        for tm in tms:
            for tn in tns:
                for cl in clusters:
                    if two and cl[0] % 2:
                        continue
                    for raster in RASTERS:
                        for sw in swizzles:
                            for ck in CLUSTER_K if bs else (1,):
                                for swap in (False, True) if bs else (False,):
                                    for cc in (False, True) if cta_chunks else (False,):
                                        k = Knobs(
                                            (tm, tn),
                                            cl,
                                            two,
                                            True,
                                            raster,
                                            sw,
                                            0,
                                            cc,
                                            ck,
                                            swap,
                                            SWAP_K_BLOCK.get(in_fmt, 0) if swap else 0,
                                        )
                                        if k.well_formed(in_fmt) and (bs or (k.mma_tiler_mn, two) not in PRUNED_DENSE):
                                            out.append(k)
    return out


@dataclass(frozen=True)
class MainloopBlock:
    """The K pipeline: TMA -> smem ring -> tcgen05.mma -> TMEM accumulator (``blocks/producer.py``,
    ``blocks/mainloop.py``). The engine sees it as the ``kstep`` fold digit; the block's step width and K-block are
    fixed by the format; its instruction variant by the knobs."""

    in_fmt: str = "bf16"
    k_block_override: int = 0  # `Knobs.k_block` in K elements: 0 = the format's default stage
    #: an override of the K-steps per smem stage (``StaticPlan(k_blocks=)``); None: ``inner_radix`` at the K-block above
    inner_steps: Optional[int] = None

    @property
    def step(self) -> int:
        return MMA_K_OF[self.in_fmt]

    @property
    def inner(self) -> int:
        """Instruction K-steps per smem stage (the lowering's inner radix)."""
        return self.inner_steps or inner_radix(self.in_fmt, self.k_block_override)

    @property
    def k_block(self) -> int:
        return self.inner * self.step  # K elements per smem stage (128 bytes of K)

    @property
    def op(self) -> str:
        return MMA_OP_OF[self.in_fmt]

    def steps(self, K: int) -> int:
        return k_steps(K, self.in_fmt)

    def lowering(self) -> canon.BlockedFold:
        """How the kernel issues the ``kstep`` fold: blocks of ``inner`` instructions (one smem stage), blocks
        ascending, instructions ascending, the first one with the accumulator reset. ``blocks/mainloop.py`` executes
        exactly this object."""
        return canon.BlockedFold("kstep", self.inner)

    def assumption(self, knobs: Knobs) -> str:
        return (
            f"A2: {knobs.instruction(self.in_fmt)} advances each accumulator element by the same per-element function as "
            "every other variant in the space (tested, not proved)"
        )
