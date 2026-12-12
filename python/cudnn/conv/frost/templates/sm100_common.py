# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared SM100 convolution MMA, swizzle, operand layout, and epilogue datapath helpers."""

from dataclasses import dataclass, replace
from typing import Literal, Type

import cutlass
import cutlass.experimental.cuda as cuda
from cutlass import Numeric
from cutlass.experimental import primitives as prims

from ..tile_config import ConvTileConfig

DEFAULT_CONFIG = ConvTileConfig(128, 128, 128, 1)

# Hardware, layout, and swizzle constants
_BITS_PER_BYTE = 8
_TF32_BITS = 32
_MIN_SWIZZLE_BYTES = 32
_MAX_SWIZZLE_BYTES = 128
_MMA_INST_K_BYTES = 32
_SMEM_ALIGNMENT = 1024
_SMEM_DESC_UNIT_BYTES = 16
_TENSOR_ALIGN_BYTES = 16
_TENSOR_ALIGN_BITS = _TENSOR_ALIGN_BYTES * _BITS_PER_BYTE
_TMEM_COLS = 512
_MIN_AB_STAGES = 2
_MAX_AB_STAGES = 6
_NUM_C_STAGES = 2

# Pipeline stage counts, warp roles, and synchronization constants
_NUM_ACC_STAGES = 2
_WARP_SIZE = 32
_ALLOCATOR_WARP_ID = 0
_NUM_EPI_WARPS = 4
_MMA_WARP_ID = 4
_TMA_WARP_ID = 5
_NUM_WARPS = 6
_EPI_THREADS = _NUM_EPI_WARPS * _WARP_SIZE
_TMEM_ALLOC_SYNC_THREADS = (_NUM_EPI_WARPS + 1) * _WARP_SIZE
_TMEM_ALLOC_BAR_ID = 1
_EPI_SYNC_BAR_ID = 2
_MBAR_WAIT_TIMEOUT = 10_000_000
_NON_EPI_REG_COUNT = 64
_EPI_REG_COUNT = 232

# Epilogue staging constants
_STMATRIX_ROW_LANES = 16
_STMATRIX_CHANNEL_HALVES = 2
_STMATRIX_WORDS = 4
_STMATRIX_ALIGN_BYTES = 32
_SWIZZLE_32B_MASK = 128
_SWIZZLE_32B_SHIFT = 3
_LDTM_CONTIGUOUS_CHANNELS = 32
_STORE_SWIZZLED_ALIGN_BYTES = 64
_WIDE_SUBTILE_N = 64


def _mma_kind_for_dtype(ab_dtype: Type[Numeric]) -> "prims.Tcgen05MMAKind":
    """Select the tcgen05 MMA kind from the A/B operand dtype.

    BF16 shares the ``f16`` kind (the instruction descriptor's a_dtype/b_dtype
    disambiguates it); the per-instruction K-shape is derived from the dtype
    width upstream, so only the MMA kind is chosen here. Accepted dtypes match
    check_supported_dtypes; any other dtype raises.
    """
    if ab_dtype in {cutlass.Float16, cutlass.BFloat16}:
        return prims.Tcgen05MMAKind.F16
    if ab_dtype is cutlass.Float32:
        return prims.Tcgen05MMAKind.TF32
    if ab_dtype in {cutlass.Float8E4M3FN, cutlass.Float8E5M2}:
        return prims.Tcgen05MMAKind.F8F6F4
    raise TypeError(f"Unsupported tcgen05 MMA dtype: {ab_dtype!r}")


def _c_smem_swizzle(c_dtype: Type[Numeric], subtile_n: int) -> "cutlass.Swizzle":
    """Select the epilogue C-SMEM swizzle from the output dtype and subtile width.

    The store packs ``subtile_n`` output channels per row, so the swizzled
    region spans ``subtile_n * c_dtype.width // 8`` bytes. The tcgen05 SMEM
    swizzle family is named by that byte width: 32B/64B/128B. Keying off bytes
    (not a fixed 2-byte assumption) keeps fp32 (4B) and fp8 (1B) outputs
    correct, not just fp16/bf16. The host C TMA descriptor and the device
    ``store_swizzled`` both derive from this one value, so they stay in
    lockstep (a mismatch silently transposes the store).
    """
    row_bytes = subtile_n * c_dtype.width // 8
    if row_bytes == 32:
        return cutlass.Swizzle(1, 4, 3)  # s32b
    if row_bytes == 64:
        return cutlass.Swizzle(2, 4, 3)  # s64b
    if row_bytes == 128:
        return cutlass.Swizzle(3, 4, 3)  # s128b
    raise TypeError(f"No SMEM swizzle for {row_bytes}B C row " f"(subtile_n={subtile_n}, dtype={c_dtype!r}); " "expected 32/64/128B.")


def _to_tensor_map_swizzle(swizzle: "cutlass.Swizzle") -> "cuda.TensorMapSwizzle":
    """Convert the semantic SMEM swizzle to the local tensor-map enum.

    ``cutlass.Swizzle.to`` only recognizes the enum class exported by the
    installed ``cutlass.experimental.cuda`` package.  The convolution uses the
    pasted tensor-map module as a unit, so convert explicitly instead of mixing
    enum classes from the two implementations.
    """
    mapping = {
        cutlass.Swizzle(0, 0, 0): cuda.TensorMapSwizzle.none,
        cutlass.Swizzle(1, 4, 3): cuda.TensorMapSwizzle.s32b,
        cutlass.Swizzle(2, 4, 3): cuda.TensorMapSwizzle.s64b,
        cutlass.Swizzle(3, 4, 3): cuda.TensorMapSwizzle.s128b,
    }
    try:
        return mapping[swizzle]
    except KeyError as exc:
        raise ValueError(f"No local tensor-map swizzle preset for {swizzle!r}.") from exc


@dataclass(frozen=True)
class _EpiDatapath:
    """Single source of truth for the epilogue (TMEM->RMEM->SMEM) datapath.

    One place resolves the ``(m_per_cta, use_2cta, c_dtype.width)`` config into
    the concrete LDTM shape, store kind, subtile width, and epilogue-warp split.
    The four decision sites (device SMEM sizing, device epilogue, host attribute
    setup, host C-descriptor) all read this descriptor instead of recomputing the
    same predicate chain, so a stale copy can no longer silently transpose or
    drop the C store.

    store_kind selects the SMEM store path:
      - "stmatrix"  : M==64, 1cta, width>=16  -> stmatrix (16x256b/16x128b LDTM)
      - "fp8_simt"  : M==64, 1cta, width==8   -> SIMT store_swizzled (16x32bx2)
      - "swizzled"  : everything else (cfgA M==128, cfgC M==64+2cta) -> 32x32b
    """

    store_kind: Literal["stmatrix", "fp8_simt", "swizzled"]
    subtile_n: int
    c_tile_rows: int
    ldtm_shape: str
    ldtm_repx: int
    ldtm_offset: int
    warp_m_count: int
    warp_n_count: int

    @property
    def use_stmatrix(self) -> bool:
        return self.store_kind == "stmatrix"

    @property
    def use_fp8_simt(self) -> bool:
        return self.store_kind == "fp8_simt"


def _select_epi_datapath(
    m_per_cta: int,
    use_2cta_instrs: bool,
    c_dtype: Type[Numeric],
    *,
    num_epi_warps: int = 4,
) -> _EpiDatapath:
    """Resolve the epilogue datapath descriptor from the tile/dtype config.

    Every field is a Python constant resolved here, so each caller just reads the
    field it needs. ``num_epi_warps`` is the structural epilogue-warp count (the
    kernel uses warps 0-3).
    """
    is_cfgB = m_per_cta == 64 and not use_2cta_instrs
    if is_cfgB and c_dtype.width >= 16:
        return _EpiDatapath(
            store_kind="stmatrix",
            subtile_n=(128 // c_dtype.width) * 2,
            c_tile_rows=m_per_cta,
            ldtm_shape="16x256b" if c_dtype.width == 16 else "16x128b",
            ldtm_repx=2,
            ldtm_offset=0,
            warp_m_count=num_epi_warps,
            warp_n_count=1,
        )
    if is_cfgB and c_dtype.width == 8:
        return _EpiDatapath(
            store_kind="fp8_simt",
            subtile_n=64,
            c_tile_rows=m_per_cta,
            ldtm_shape="16x32bx2",
            ldtm_repx=32,
            ldtm_offset=32,
            warp_m_count=num_epi_warps,
            warp_n_count=1,
        )
    is_cfgC = m_per_cta == 64 and use_2cta_instrs
    return _EpiDatapath(
        store_kind="swizzled",
        subtile_n=32,
        c_tile_rows=32 * num_epi_warps,
        ldtm_shape="32x32b",
        ldtm_repx=32,
        ldtm_offset=0,
        warp_m_count=2 if is_cfgC else num_epi_warps,
        warp_n_count=2 if is_cfgC else 1,
    )


@dataclass(frozen=True)
class OperandLayout:
    """A TMA box is (contiguous MN channels, reduction pixels), swizzled in bytes.

    Both tcgen05 operands are MN-major (``a_major``/``b_major`` = 1), so a
    pipeline stage is a stack of whole swizzle TMA boxes: each TMA box is
    ``tma_box_channels`` channels by ``reduction`` pixels, laid out so that the
    channel axis of every pixel row is one contiguous, swizzled run.
    Channel counts that do not fill the last TMA box are padded up to it, which is
    why ``stage_bytes`` can exceed ``channels * reduction * bits / 8``.

    Every consumer of the TMA-box geometry -- the host TMA box, the SMEM stage
    capacity, the tcgen05 SMEM descriptors and the per-MMA-issue descriptor
    offsets -- reads this one object, so a change here cannot drift between
    them.
    """

    channels: int  # MN extent of this operand's tile: K-out channels for dY, C-in for X/W
    reduction: int  # reduction elements per stage, i.e. the CTA K tile in elements
    bits: int  # element width of the operand
    minimum_tma_box_bytes: int = _MIN_SWIZZLE_BYTES  # floor for the swizzle width (X keeps 128 for alignment)

    @property
    def tma_box_bytes(self) -> int:
        """Swizzle width of one TMA box: 128 B, unless a channel row is narrower."""
        # TF32 must use the 32-byte-atomic 128 B swizzle; the 16-byte-atomic
        # modes take the largest power of two that still spans a whole channel
        # row, clamped to [minimum_tma_box_bytes, 128].
        if self.bits == _TF32_BITS:
            return _MAX_SWIZZLE_BYTES
        channel_row_bytes = self.channels * self.bits // _BITS_PER_BYTE
        floor_pow2_bytes = 1 << (channel_row_bytes.bit_length() - 1)
        return min(_MAX_SWIZZLE_BYTES, max(self.minimum_tma_box_bytes, floor_pow2_bytes))

    @property
    def tma_box_channels(self) -> int:
        """Channels in one TMA box: the width of one swizzled TMA-box row."""
        return self.tma_box_bytes * _BITS_PER_BYTE // self.bits

    @property
    def tma_boxes(self) -> int:
        """TMA boxes per stage; the last one is partially filled when channels do not divide."""
        return (self.channels + self.tma_box_channels - 1) // self.tma_box_channels

    @property
    def tma_box_size(self) -> int:
        """Bytes of one TMA box: ``tma_box_bytes`` per row, ``reduction`` rows."""
        return self.tma_box_bytes * self.reduction

    @property
    def stage_bytes(self) -> int:
        """Bytes of one pipeline stage (a smem slot holding every TMA box)."""
        return self.tma_boxes * self.tma_box_size

    @property
    def swizzle(self) -> cuda.TensorMapSwizzle:
        """Tensor-map swizzle of the load box; matches ``descriptor_layout``."""
        if self.bits == _TF32_BITS:
            return cuda.TensorMapSwizzle.s128b_atom_32b
        return {
            32: cuda.TensorMapSwizzle.s32b,
            64: cuda.TensorMapSwizzle.s64b,
            128: cuda.TensorMapSwizzle.s128b,
        }[self.tma_box_bytes]

    @property
    def descriptor_layout(self) -> prims.Tcgen05SmemSwizzle:
        """The same swizzle as a tcgen05 SMEM-descriptor field."""
        # TensorMapSwizzle is also an IntEnum, with different numeric values.
        # Convert explicitly before build() can take its plain-integer branch.
        return self.swizzle.to(prims.Tcgen05SmemSwizzle)

    @property
    def stride_bytes(self) -> int:
        """Descriptor stride between neighbouring MN atom groups along the reduction axis."""
        # TF32's 32B-atomic MN atom spans four rows; the others span eight.
        atom_pixels = 4 if self.bits == _TF32_BITS else 8
        return atom_pixels * self.tma_box_bytes

    @property
    def instruction_bytes(self) -> int:
        """Bytes one tcgen05 MMA issue consumes: a 32-byte K step over all TMA-box channels."""
        return (_MMA_INST_K_BYTES * _BITS_PER_BYTE // self.bits) * self.tma_box_bytes


def _select_wide_epi_datapath(config: ConvTileConfig, output_dtype: Type[Numeric]) -> _EpiDatapath:
    """Upgrade the swizzled epilogue to 64-column subtiles when dtype and TILE_N allow."""
    epi_datapath = _select_epi_datapath(config.cta_tile_m, config.use_2cta_instrs, output_dtype)
    if epi_datapath.store_kind == "swizzled" and output_dtype.width <= 16 and config.cta_tile_n % (epi_datapath.warp_n_count * _WIDE_SUBTILE_N) == 0:
        return replace(epi_datapath, subtile_n=_WIDE_SUBTILE_N, ldtm_repx=_WIDE_SUBTILE_N)
    return epi_datapath


def _check_tile_config(
    config: ConvTileConfig,
    output_dtype: Type[Numeric],
    *,
    valid_k_bytes: tuple[int, ...],
    op_name: str,
) -> None:
    """Validate stage byte width and epilogue N-band divisibility."""
    if config.cta_tile_k_bytes not in valid_k_bytes:
        if len(valid_k_bytes) == 2:
            allowed = f"{valid_k_bytes[0]}- or {valid_k_bytes[1]}-byte"
        else:
            allowed = ", ".join(f"{v}-" for v in valid_k_bytes[:-1]) + f", or {valid_k_bytes[-1]}-byte"
        raise ValueError(f"{op_name} requires {allowed} reduction stages")
    epi_datapath = _select_wide_epi_datapath(config, output_dtype)
    n_band_width = epi_datapath.warp_n_count * epi_datapath.subtile_n
    if config.cta_tile_n % n_band_width:
        raise ValueError(f"{op_name}: TILE_N must be divisible by {n_band_width} for this epilogue datapath")


def _align_up(value: int, alignment: int = _SMEM_ALIGNMENT) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _smem_bytes(
    a_layout: OperandLayout | int,
    b_layout: OperandLayout | int,
    epi_datapath: _EpiDatapath,
    c_dtype: Type[Numeric],
    num_ab_stages: int,
) -> int:
    a_stage_bytes = a_layout if isinstance(a_layout, int) else a_layout.stage_bytes
    b_stage_bytes = b_layout if isinstance(b_layout, int) else b_layout.stage_bytes
    c_bytes = _NUM_C_STAGES * epi_datapath.c_tile_rows * epi_datapath.subtile_n * c_dtype.width // _BITS_PER_BYTE
    return _SMEM_ALIGNMENT + _align_up(num_ab_stages * a_stage_bytes) + _align_up(num_ab_stages * b_stage_bytes) + _align_up(c_bytes)


def _select_ab_stages(
    a_layout: OperandLayout | int,
    b_layout: OperandLayout | int,
    epi_datapath: _EpiDatapath,
    c_dtype: Type[Numeric],
    smem_capacity_bytes: int,
    stages: int | None = None,
    *,
    op_name: str = "frost_conv_wgrad",
) -> int:
    if stages is not None and (type(stages) is not int or stages not in range(_MIN_AB_STAGES, _MAX_AB_STAGES + 1)):
        raise ValueError(f"{op_name}: stages must be in [{_MIN_AB_STAGES}, {_MAX_AB_STAGES}], got {stages}")
    cap = _MAX_AB_STAGES if stages is None else stages
    for candidate in range(cap, _MIN_AB_STAGES - 1, -1):
        if _smem_bytes(a_layout, b_layout, epi_datapath, c_dtype, candidate) <= smem_capacity_bytes:
            return candidate
    raise ValueError(f"{op_name}: operand stages do not fit in shared memory")
