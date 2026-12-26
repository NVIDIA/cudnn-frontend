# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Modifications are licensed under Apache-2.0. Pre-existing code retains
# its BSD-3-Clause terms; see LICENSING.md and THIRD_PARTY_LICENSES.txt.
"""Shared SM90 backward consumer configuration for attention and mask planning."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils_basic
import torch
from cutlass import Float32, const_expr
from cutlass.cute.nvgpu import warpgroup
from cudnn._cutlass_compat import OperandMajorMode

from cudnn.flex_attention.kernels.sm90.fwd.forward_config import sm90_native_fwd_can_implement
from cudnn.flex_attention.plan.mask_plan import resolve_arbitrary_bwd_pack_gqa

_SM90_BWD_NUM_MMA_WG = 2
_SM90_BWD_NUM_MMA_THREADS = _SM90_BWD_NUM_MMA_WG * 128
_SM90_BWD_NUM_THREADS = _SM90_BWD_NUM_MMA_THREADS + 128


@dataclass(frozen=True)
class BwdConfig:
    m_block_size: int
    n_block_size: int
    num_stages_Q: int
    num_stages_dO: int
    num_stages_PdS: int
    SdP_swapAB: bool
    dKV_swapAB: bool
    AtomLayoutNdKV: int
    AtomLayoutMdQ: int
    dQ_single_wg: bool = False


@dataclass(frozen=True)
class _ResolvedSm90BwdConsumerConfig:
    arch: int
    dtype: torch.dtype
    head_dim: int
    head_dim_v: int
    num_q_heads: int
    num_kv_heads: int
    qhead_per_kvhead: int
    is_varlen: bool
    tile_m: int
    tile_n: int
    sparse_tile_m: int
    subtile_factor: int
    num_stages_q: int
    num_stages_do: int
    num_stages_pds: int
    sdp_swap_ab: bool
    dkv_swap_ab: bool
    atom_layout_n_dkv: int
    atom_layout_m_dq: int
    dq_single_wg: bool
    spt: bool
    physical_subtiles: int
    payload_values_per_thread: int
    payload_valid_words: int
    payload_padded_words: int
    pack_gqa: bool = False

    @property
    def block_size(self) -> tuple[int, int]:
        return (self.sparse_tile_m, self.tile_n)

    @property
    def num_mma_threads(self) -> int:
        return _SM90_BWD_NUM_MMA_THREADS

    @property
    def planner_compile_key(self) -> tuple:
        return (
            self.arch,
            self.dtype,
            self.head_dim,
            self.head_dim_v,
            self.qhead_per_kvhead,
            self.is_varlen,
            self.tile_m,
            self.tile_n,
            self.subtile_factor,
            self.sdp_swap_ab,
            self.spt,
            self.payload_valid_words,
            self.payload_padded_words,
            self.pack_gqa,
        )


def _tile_size_bwd_sm90(
    head_dim: int,
    head_dim_v: int,
    deterministic: bool = False,
    qhead_per_kvhead: int = 1,
) -> BwdConfig:
    """Return the native SM90 backward tile configuration."""

    if head_dim <= 64:
        return BwdConfig(
            m_block_size=128,
            n_block_size=128,
            num_stages_Q=2,
            num_stages_dO=2,
            num_stages_PdS=2,
            SdP_swapAB=True,
            dKV_swapAB=False,
            AtomLayoutNdKV=2,
            AtomLayoutMdQ=2,
        )
    if head_dim <= 96:
        return BwdConfig(
            m_block_size=64,
            n_block_size=128,
            num_stages_Q=2,
            num_stages_dO=2,
            num_stages_PdS=2,
            SdP_swapAB=True,
            dKV_swapAB=False,
            AtomLayoutNdKV=2,
            AtomLayoutMdQ=1,
            dQ_single_wg=True,
        )
    if head_dim <= 128:
        return BwdConfig(
            m_block_size=64,
            n_block_size=128,
            num_stages_Q=2,
            num_stages_dO=2,
            num_stages_PdS=2,
            SdP_swapAB=True,
            dKV_swapAB=False,
            AtomLayoutNdKV=2,
            AtomLayoutMdQ=1,
        )
    if head_dim <= 192:
        hdimv128 = head_dim_v <= 128
        return BwdConfig(
            m_block_size=64,
            n_block_size=96,
            num_stages_Q=2,
            num_stages_dO=2 if hdimv128 else 1,
            num_stages_PdS=1,
            SdP_swapAB=False,
            dKV_swapAB=True,
            AtomLayoutNdKV=2,
            AtomLayoutMdQ=1,
        )
    use_d256_fast_path = head_dim == head_dim_v == 256 and not deterministic and qhead_per_kvhead == 1
    return BwdConfig(
        m_block_size=64,
        n_block_size=80 if use_d256_fast_path else 64,
        num_stages_Q=2 if use_d256_fast_path else 1,
        num_stages_dO=1,
        num_stages_PdS=1,
        SdP_swapAB=False,
        dKV_swapAB=use_d256_fast_path,
        AtomLayoutNdKV=1,
        AtomLayoutMdQ=1,
    )


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _native_sm90_bwd_smem_bytes(
    head_dim: int,
    head_dim_v: int,
    config: BwdConfig,
    deterministic: bool = False,
) -> int:
    """Return the exact native SM90 backward dynamic shared-memory size."""

    tile_hdim = math.ceil(head_dim / 16) * 16
    tile_hdim_v = math.ceil(head_dim_v / 16) * 16
    tile_m = config.m_block_size
    tile_n = config.n_block_size
    direct_dq = head_dim == head_dim_v == 256 and not deterministic and config.n_block_size == 80
    q_stages = 1 if head_dim == head_dim_v == 256 and deterministic else config.num_stages_Q
    mma_dkv_is_rs = config.AtomLayoutNdKV == _SM90_BWD_NUM_MMA_WG and config.SdP_swapAB and not config.dKV_swapAB
    offset = (q_stages * 2 + config.num_stages_dO * 2) * 8
    fields = (
        (_align_up(tile_m, 64) * q_stages * 4, 128),
        (_align_up(tile_m, 64) * config.num_stages_dO * 4, 128),
        (tile_m * tile_hdim * q_stages * 2, 1024),
        (tile_n * tile_hdim_v * 2, 1024),
        (tile_n * tile_hdim * 2, 1024),
        (tile_m * tile_hdim_v * config.num_stages_dO * 2, 1024),
        (
            0 if mma_dkv_is_rs else tile_m * tile_n * config.num_stages_PdS * 2,
            1024,
        ),
        (tile_m * tile_n * config.num_stages_PdS * 2, 1024),
        (0 if direct_dq else tile_m * tile_hdim * 4, 1024),
    )
    for size, alignment in fields:
        offset = _align_up(offset, alignment) + size
    return _align_up(offset, 1024)


def sm90_native_bwd_can_implement(
    head_dim: int,
    head_dim_v: int,
    num_q_heads: int,
    num_kv_heads: int,
) -> bool:
    """Match native SM90 arbitrary-forward/backward coverage."""

    if not sm90_native_fwd_can_implement(head_dim, head_dim_v):
        return False
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        return False
    if num_q_heads != num_kv_heads and head_dim != head_dim_v:
        return False

    tile_hdim = math.ceil(head_dim / 16) * 16
    tile_hdim_v = math.ceil(head_dim_v / 16) * 16
    if 128 < head_dim <= 192 and (tile_hdim % 64 != 0 or tile_hdim_v % 64 != 0):
        return False
    if head_dim > 192 and (tile_hdim != 256 or tile_hdim_v not in (64, 128, 256)):
        return False

    config = _tile_size_bwd_sm90(head_dim, head_dim_v, qhead_per_kvhead=num_q_heads // num_kv_heads)
    return _native_sm90_bwd_smem_bytes(head_dim, head_dim_v, config) <= 232448


def resolve_sm90_bwd_consumer_config(
    *,
    arch: int,
    dtype: torch.dtype,
    head_dim: int,
    head_dim_v: int,
    num_q_heads: int,
    num_kv_heads: int,
    is_varlen: bool,
    deterministic: bool = False,
    hmask: int = 1,
    pack_gqa: bool | None = False,
) -> _ResolvedSm90BwdConsumerConfig:
    """Resolve the arbitrary SM90 backward consumer before inspecting a plan."""

    if arch != 90:
        raise NotImplementedError("Arbitrary backward currently supports SM90 only")
    if dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError("SM90 arbitrary backward supports FP16 and BF16 only")
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    if not (8 <= head_dim <= 256 and 8 <= head_dim_v <= 256):
        raise ValueError("SM90 head_dim and head_dim_v must be in [8, 256]")
    alignment = 16 // torch.empty((), dtype=dtype).element_size()
    if head_dim % alignment != 0 or head_dim_v % alignment != 0:
        raise ValueError(f"head_dim and head_dim_v must be divisible by {alignment} for {dtype}")
    if not sm90_native_bwd_can_implement(
        head_dim,
        head_dim_v,
        num_q_heads,
        num_kv_heads,
    ):
        raise NotImplementedError(
            "SM90 arbitrary backward only supports signatures implemented by "
            "native SM90 CuTe DSL public forward/backward; "
            f"got D={head_dim}, Dv={head_dim_v}, "
            f"Hq={num_q_heads}, Hkv={num_kv_heads}"
        )

    # Arbitrary masking changes K2Q traversal and payload application without
    # changing the dimension-specific tile or pipeline configuration.
    cfg = _tile_size_bwd_sm90(head_dim, head_dim_v, deterministic, num_q_heads // num_kv_heads)
    if head_dim == 256 and head_dim_v == 256:
        resolved_pack_gqa = False
        qhead_per_kvhead = num_q_heads // num_kv_heads
    else:
        resolved_pack_gqa, qhead_per_kvhead = resolve_arbitrary_bwd_pack_gqa(
            requested_pack_gqa=pack_gqa,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            hmask=hmask,
            tile_m=cfg.m_block_size,
        )
    payload_values_per_thread, remainder = divmod(cfg.m_block_size * cfg.n_block_size, _SM90_BWD_NUM_MMA_THREADS)
    if remainder:
        raise AssertionError("SdP accumulator values must partition evenly across MMA threads")
    payload_valid_words = math.ceil(payload_values_per_thread / 32)
    # Keep the consumer-native bit payload compact. Per-thread rows remain
    # naturally aligned to their power-of-two word width, so 1/2/4-word rows
    # compile to 32/64/128-bit coalesced accesses without padding every row to
    # 128 bits.
    payload_padded_words = payload_valid_words

    return _ResolvedSm90BwdConsumerConfig(
        arch=arch,
        dtype=dtype,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        qhead_per_kvhead=qhead_per_kvhead,
        is_varlen=is_varlen,
        tile_m=cfg.m_block_size,
        tile_n=cfg.n_block_size,
        sparse_tile_m=cfg.m_block_size,
        subtile_factor=1,
        num_stages_q=cfg.num_stages_Q,
        num_stages_do=cfg.num_stages_dO,
        num_stages_pds=cfg.num_stages_PdS,
        sdp_swap_ab=cfg.SdP_swapAB,
        dkv_swap_ab=cfg.dKV_swapAB,
        atom_layout_n_dkv=cfg.AtomLayoutNdKV,
        atom_layout_m_dq=cfg.AtomLayoutMdQ,
        dq_single_wg=cfg.dQ_single_wg,
        # A fixed descending K traversal provides deterministic dQ reduction order
        # and avoids the long-tail schedule of ascending K-major sparse rows.
        spt=True,
        physical_subtiles=1,
        payload_values_per_thread=payload_values_per_thread,
        payload_valid_words=payload_valid_words,
        payload_padded_words=payload_padded_words,
        pack_gqa=resolved_pack_gqa,
    )


@cute.jit
def make_sm90_bwd_tiled_mma_sdp(
    dtype: type[cutlass.Numeric],
    tile_m: cutlass.Constexpr[int],
    tile_n: cutlass.Constexpr[int],
    sdp_swap_ab: cutlass.Constexpr[bool],
):
    """Build the shared SdP MMA layout used by planner and backward consumer."""

    atom_layout = (1, _SM90_BWD_NUM_MMA_WG, 1)
    tiler_mn = (tile_m // atom_layout[0], tile_n // atom_layout[1])
    if const_expr(sdp_swap_ab):
        atom_layout = (atom_layout[1], atom_layout[0], atom_layout[2])
    return sm90_utils_basic.make_trivial_tiled_mma(
        dtype,
        dtype,
        OperandMajorMode.K,
        OperandMajorMode.K,
        Float32,
        atom_layout_mnk=atom_layout,
        tiler_mn=(64, tiler_mn[1] if not sdp_swap_ab else tiler_mn[0]),
    )


__all__ = [
    "BwdConfig",
    "_ResolvedSm90BwdConsumerConfig",
    "_tile_size_bwd_sm90",
    "make_sm90_bwd_tiled_mma_sdp",
    "resolve_sm90_bwd_consumer_config",
    "sm90_native_bwd_can_implement",
]
