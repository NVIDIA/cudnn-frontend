# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Portions adapted from prefill_d512_f16.py (the SM90 D512 template) retain its MIT terms; the rest of this
# file is licensed under Apache-2.0. See LICENSING.md and THIRD_PARTY_LICENSES.txt.

"""
A fused multi-head attention (FMHA) FP16/BF16 prefill kernel for D=128 heads on NVIDIA
Hopper SM90 (sm_90a), on WGMMA tensor cores.

The CTA tile is (128, 128): 128 query rows by 128 keys over the 128-column head. Two
compute warpgroups each own 64 of the rows and every head column, so each runs its own QK
(m64n128k16 SS, one commit group of 8), online softmax and PV (m64n128k16 RS, one group of
8), with no handoff between them. A 64-row FP32 O accumulator over 128 columns costs 64
registers per thread.

The kernel implements:
- Three warpgroups per CTA. WG0 issues the TMA loads. WG1 and WG2 run QK, the online
  softmax and PV on query rows 0-63 and 64-127 of the tile.
- Pipelined K and V rings, so the producer loads KV tile j+1 while tile j is in use.
- One work tile per CTA over (Q tile, head, batch), in NATURAL, LPT or LPT_L2 order;
  or, under ``TemplateParams.persistent``, a grid of at most one CTA per SM
  whose CTAs walk the work items in that order, or a causal record's in pairs of
  equal KV work (``TemplateParams.causal_walk``): the producer loads the next item's
  first K tile, Q and first V tile while the current item finishes. A causal record may
  instead hand each item after a CTA's first out from an Int32 counter in the caller's
  workspace (``TemplateParams.causal_claim``), so the CTAs that are free take a head's Q
  tiles together at any plan size.
- Online softmax around an exact sign-aware row anchor, with lane-partial row sums
  quad-reduced only at finalization: the D512 template's arithmetic at 32 keys per lane
  and row.
- Separate positive, zero and negative scale paths, plus an FP64 difference path for
  extreme scales.
- A reverse KV walk: boundary tiles mask elements, interior tiles do not.
- Causal masks (top-left or bottom-right), MHA, GQA and MQA (unpacked), and per-row LSE
  (Stats) in natural log or, under ``stats_log2``, base 2.
- An optional additive bias ``[1|B, 1|H_q, S_q, S_kv]`` in the Q/K/V dtype (``has_bias``):
  WG0 loads each compute warpgroup's 64 x 128 bias tile per KV tile by TMA into that
  warpgroup's own swizzled shared-memory half, the softmax forms the natural-unit logit
  ``scale * Q.K + bias`` before masking, anchors the row at its maximum logit and subtracts
  that anchor before the base-2 conversion (SDPA Rule S17).
- A compile-time speed switch, ``TemplateParams.intra_wg_overlap`` (the adapter sets the
  shipped value). Overlap issues QK(t) and PV(t-1) as two WGMMA groups in flight together
  and runs tile t's softmax while PV(t-1) is still on the tensor cores. Either value
  computes the same O and Stats bit for bit, up to the sign of a zero O element.

Storage: Q and each K and V ring stage are 128 x 128 tiles of two 128-row SW128 slabs; a
compute warpgroup's QK reads rows 64*w .. 64*w+63 of the Q slabs. O stages through its own
region as two 64-row halves of two slabs, one per compute warpgroup, so each stores its rows
alone. 196,704 B in all, and 64 B more for a claim-counter record's two id slots and their
four mbarriers. A bias record adds one 64 x 128 tile per compute warpgroup (two SW128 slabs
each, 32,768 B) and its four mbarriers; an FP32 tile would not fit, so the bias is in the
Q/K/V dtype. When separate O does not fit, persistent half-precision THD stages O in V
so the next Q can load before the O store completes. Other capacity-limited paths and
D128 THD with at most ``persistent_ctas`` declared ``(batch, head)`` pairs can reuse Q.
Each compute warpgroup then stages its O half in its own 64 rows of the Q slabs (``o_in_q``), and
a persistent record releases Q after the O store has read it instead of in the walk.

Constraints:
- FP16/BF16 in, O in the input dtype, FP32 accumulation.
- Exact head pairs from config_sm90.multi_q_geometry. A partial last Q or KV tile
  zero-fills on load and clips on store.
- Q/K/V/O keep their declared strides: D contiguous, the rest 16-byte multiples.
- Dense, with optional per-batch lengths, or nonpaged THD on a NATURAL work queue over the live Q tiles
  (one tile per CTA for batch invariance and FP8). Persistent THD supports sinks, sliding windows,
  widened right bands and score outputs. Split-KV, PackGQA and FP32 bias use the D512 template.
- ``SdpaFwdDslSm90.check_support`` owns the served set.

WGMMA instructions and descriptors live in FROST ``tile_dsl/wgmma.py``, the shared tile
operations and softmax arithmetic in ``sm90/_common_hopper.py``.
"""

from types import SimpleNamespace
from typing import Callable, NamedTuple, Optional, Type

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.base_dsl.typing import Pointer
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

from cudnn.frost.compiled_cache import template_key as _template_key
from cudnn.frost.pdl import graph_pdl_default
from cudnn.frost.tile_dsl.barrier import MBarrier, PipelineState, Producer, advance, wait_on_dependent_grids
from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero
from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_E4M3, DTYPE_E5M2, DTYPE_FP16, MASK_CAUSAL, MASK_NONE, MASK_PADDED, MASK_SWA
from cudnn.frost.tile_dsl.handles import GmemTileTmaSlice, SmemTile
from cudnn.frost.tile_dsl.mask import compute_kv_loop_bounds
from cudnn.frost.tile_dsl.pointwise import f16x2_to_f32, fp32_to_fp16, opaque_f32_zero
from cudnn.frost.tile_dsl.regtile import RegTile, vec_concat
from cudnn.frost.tile_dsl.scheduler import SCHED_LPT_L2, SCHED_NATURAL, lpt_l2_tile_coords, lpt_tile_coords
from cudnn.frost.tile_dsl.thd import (
    TENSOR_MAP_QWORDS,
    THD_CTR_OFF,
    THD_LIVE_OFF,
    THD_MAPS_OFF,
    THD_REMAP_OFF,
    THD_WORK_PREFIX_OFF,
    exit_if_dead_thd_cluster,
    thd_decode_unit_prefix,
    thd_port_origin,
)
from cudnn.frost.tile_dsl.tma import st_shared_v4, tma_load_tile, tma_store_commit, tma_store_tile, tma_store_wait
from cudnn.sdpa.graph_analyzer import thd_stats_packing
from cudnn.sdpa.fwd.config_sm90 import (  # noqa: F401 (the planner's names stay this module's attributes)
    CAUSAL_WALK_CUT_MAX_QH,
    CAUSAL_WALK_L2_CAP,
    CAUSAL_WALK_LIGHT_ROWS,
    CAUSAL_WALK_MIN_TILES,
    CAUSAL_WALK_PHI,
    CAUSAL_WALK_SNAKE,
    D128_FLAVOR,
    D192_128_FLAVOR,
    FLAVOR_TILES,
    multi_q_geometry,
    FP8_GEOMETRY,
    FP8_KV_TILES,
    SCALE_POSITIVE,
    SCALE_ZERO,
    STRIDE_DEAL,
    CausalWalk,
    _lpt_l2_bytes,
    _rounds_makespan,
    _stride_deal,
    _stride_item_costs,
    _walk_unit_costs,
    causal_kv_tiles,
    causal_stride_snake,
    causal_walk_layout,
    causal_walk_plan,
    thd_meta_words,
    thd_origin_maps,
    thd_origins_off,
)
from cudnn.sdpa.fwd.kernels.sm90.prepared_host import (
    compile_host,
    host as _host,
    host_bias as _host_bias,
    host_fp8 as _host_prepared,
    host_scores as _host_scores,
)
from cudnn.sdpa.fwd.kernels.sm90.thd_origins import ROW_Q, ROW_STATS, build_thd_origin_setup_kernel, origin_row
from cudnn.sdpa.fwd.kernels.thd_helpers import THD_SETUP_THREADS, build_thd_meta_o_descs_kernel
from cudnn.sdpa.fwd.kernels.sm90._common_hopper import (
    FLT_MAX_F64,
    LOG2_E,
    SCHED_L2_BUDGET_BYTES,
    mma_pv,
    mma_qk,
    normalize_row,
    normalize_sink_row,
    score_row,
    owned_row,
    quad_reduce,
    rescale_output,
    score_prefix_mask,
    store_fragment,
    fp8_transpose_lane,
    transpose_fp8_unit_at,
    fp8_p_word_slots,
    wgmma_descriptor,
)
from cudnn.frost.tile_dsl.pointwise import fp32_to_fp8_pack, fp32_to_fp8x2

from cudnn.frost.tile_dsl import fp_rn
from cudnn.sdpa.fwd.kernels.sm90 import bi_class
from cudnn.sdpa.fwd.kernels._mixed_kv import convert_fp8_smem_tile
from cudnn.sdpa.fwd.kernels.sm90.d128_f16_multi_q import contract as _template_contract

# Public metadata consumed by the shared loader after dynamic module loading.
TEMPLATE_NAME = _template_contract.TEMPLATE_NAME
from cudnn.sdpa.fwd.kernels.sm90.d128_f16_multi_q.config import TemplateParams, from_shared, validate_params

# The FROST loader injects one immutable specialization before executing this module. A
# direct import uses the dense FP16 defaults.
PARAMS: TemplateParams = from_shared(globals().get("FROST_TEMPLATE_PARAMS", TemplateParams()))
validate_params(PARAMS, flavor=D128_FLAVOR)

THD_PERSISTENT = PARAMS.thd_varlen and PARAMS.persistent
THD_SETUP_PDL = THD_PERSISTENT and graph_pdl_default()
PREPARED_FIXED_BATCH = not (THD_PERSISTENT or PARAMS.dense_bounded)
PREPARED_WORKSPACE_ALIGNMENT = 128
PREPARED_DENSE_FLEX = True
PREPARED_FIXED_SHAPE = not PARAMS.dense_bounded
PREPARED_KV_TAIL_NATIVE = True

_DTYPES = {DTYPE_FP16: cutlass.Float16, DTYPE_BF16: cutlass.BFloat16, DTYPE_E4M3: cutlass.Float8E4M3FN, DTYPE_E5M2: cutlass.Float8E5M2}
STORAGE_DTYPE = _DTYPES[PARAMS.dtype_qkv]
# The O element type: the Q/K/V dtype, or an FP8 graph's declared O (dtype_o).
OUT_DTYPE = STORAGE_DTYPE if PARAMS.dtype_o == -1 else _DTYPES[PARAMS.dtype_o]
# FP8 K/V (dtype_kv): the element type of the K/V operands and of the raw slots the producer warpgroup widens.
KV_DTYPE = {DTYPE_E4M3: cutlass.Float8E4M3FN, DTYPE_E5M2: cutlass.Float8E5M2}.get(PARAMS.dtype_kv)

# Intra-warpgroup overlap switch, from the record: each value is its own module, digest and compile key
# (python/cudnn/sdpa/AGENTS.md, the hand-set digest lesson). Tests and benchmarks read it to assert that the arm they
# asked for is the one that compiled. False is the v1 loop.
INTRA_WG_OVERLAP: bool = PARAMS.intra_wg_overlap
# Persistent-loop switch, read the same way: each value is its own module, digest and compile key. False is one work
# tile per CTA; validate_params above has refused True without intra_wg_overlap.
PERSISTENT: bool = PARAMS.persistent
# Causal walk switch, read the same way: 0 is the stride by the grid, 1 the paired walk; validate_params above has
# refused 1 outside a persistent causal record.
CAUSAL_WALK: int = PARAMS.causal_walk
# Causal claim counter switch, read the same way: 0 the static schedules, 1 the counter with a group's Q tiles in NATURAL
# order, 2 with a group's heaviest Q tile first (config_sm90.d128_claim_coords); validate_params above has refused a
# counter outside a persistent causal NATURAL record without the walk.
CAUSAL_CLAIM: int = PARAMS.causal_claim

# The plan-time rule of a persistent causal record (causal_walk_plan, and causal_stride_snake for the stride), its
# seven constants (CAUSAL_WALK_LIGHT_ROWS, CAUSAL_WALK_L2_CAP, CAUSAL_WALK_PHI, CAUSAL_WALK_SNAKE, CAUSAL_WALK_MIN_TILES,
# CAUSAL_WALK_CUT_MAX_QH, STRIDE_DEAL), CausalWalk and the cost helpers are host arithmetic and live in config_sm90,
# torch- and DSL-free, so that the adapter and the tests read the rule without this template. They are imported above
# and stay this module's attributes, under the same names, for the record's planner call below, the tests and the kits'
# site hooks.


# The paired walk in the kernel. Both roles carry one warp-uniform walk position per CTA, pos = 2 * round + slot (slot
# 0 or 1, the item inside the unit), and decode it with the four functions below, so the producer and the compute
# warpgroups visit the same items in the same order with nothing shared between them. Plain functions with no loop or
# branch on a traced value, so the kernel's methods trace them in place (as compute_kv_loop_bounds), and a host test
# runs them on plain ints.


def _pick(condition, if_true, if_false):
    """``if_true`` where ``condition`` holds, else ``if_false``: a select on a traced condition, a plain choice on a
    Python bool."""
    if isinstance(condition, bool):
        return if_true if condition else if_false
    return cutlass.Int32(cutlass.select_(condition, if_true, if_false))


def walk_unit(pos, cta, walk: CausalWalk):
    """The unit at walk position ``pos`` of CTA ``cta``: round pos >> 1 deals units to CTAs 0 to ctas - 1, odd rounds in
    reverse under snake (CausalWalk)."""
    k = pos >> 1
    column = _pick((k & 1) != 0, walk.ctas - 1 - cta, cta) if walk.snake else cta
    return k * walk.ctas + column


def walk_live(pos, cta, walk: CausalWalk):
    """Whether walk position ``pos`` of CTA ``cta`` names an item, that is whether its unit exists: the item loop's
    condition."""
    return walk_unit(pos, cta, walk) < walk.units


def stride_next(item, ctas: int, snake: bool):
    """The item after ``item`` on the stride by the grid, for the CTA that holds it: one grid stride on, or under
    ``snake`` the mirrored column of the next round (column c of round k is item k * ctas + c, odd rounds dealt in
    reverse). ``ctas`` is a compile-time constant, so the modulo strength-reduces; a host test runs it on plain ints."""
    if not snake:
        return item + ctas
    column = item % ctas
    return item - column + ctas + (ctas - 1 - column)


def walk_next(pos, unit, walk: CausalWalk):
    """The walk position after ``pos`` in ``unit``: the unit's second item while pos is its first and the unit holds two
    (a pair, or two groups' middle tiles), else the next round's first. Both are pos + 1 at an odd pos."""
    if walk.heavy_units - walk.lone_middle > 0:
        return _pick(unit < walk.heavy_units - walk.lone_middle, pos + 1, (pos | 1) + 1)
    return (pos | 1) + 1


def walk_item(pos, unit, walk: CausalWalk):
    """``(Q tile, group)`` of the item at walk position ``pos`` in ``unit`` (walk_unit), group = head + h_q * batch.

    Every divisor is a compile-time constant, so the divisions strength-reduce. The constants alone pick the branches,
    which is what keeps a pair count of 0 (T - light_rows of 0 or 1) from ever reaching a divisor: under a traced
    condition a select would compute both arms.
    """
    q_tiles, groups, light, pairs, heavy = walk.q_tiles, walk.groups, walk.light_rows, walk.pairs, walk.heavy_units
    second = (pos & 1) != 0
    tile = group = None
    if heavy > 0:
        if not walk.middles:
            # T - light_rows even, so pairs >= 1: each group's pairs in turn.
            group = unit // pairs
            j = unit - group * pairs
            tile = _pick(second, light + j, q_tiles - 1 - j)
        elif pairs == 0:
            # T - light_rows == 1: one middle tile per group; groups 2k and 2k + 1 share unit k (an odd count's last
            # alone). The tile is T - 1 in every such unit, written as a division by the unit count so that it stays a
            # run-time value: as a trace-time constant at T = 1 it turns the item's loop bounds into constants, and
            # ptxas then keeps values hoisted out of the item loop live across it, past the register budget (96 B of
            # spills in an offline sm_90a compile, ptxas 13.4; none in this form).
            group = 2 * unit + (pos & 1)
            tile = q_tiles - 1 - unit // heavy
        else:
            # Blocks of 2 * pairs + 1 units: group 2k's pairs, group 2k + 1's, then their shared middle unit. An odd
            # count's last block holds its group's pairs, then that group's middle alone.
            span = 2 * pairs + 1
            block = unit // span
            w = unit - block * span
            in_pairs = w < _pick(unit >= groups // 2 * span, pairs, 2 * pairs)
            half = w // pairs
            j = w - half * pairs
            group = _pick(in_pairs, 2 * block + half, 2 * block + (pos & 1))
            tile = _pick(in_pairs, _pick(second, light + j, q_tiles - 1 - j), light + pairs)
    if light > 0:
        # The light rows, one item per unit: tile light - 1 of every group, then light - 2, ..., tile 0.
        i = unit - heavy
        rows = i // groups
        light_tile, light_group = light - 1 - rows, i - rows * groups
        if tile is None:
            tile, group = light_tile, light_group
        else:
            in_heavy = unit < heavy
            tile, group = _pick(in_heavy, tile, light_tile), _pick(in_heavy, group, light_group)
    return tile, group


@dsl_user_op
def warpgroup_barrier_sync(barrier_id: int, thread_count: int, *, loc=None, ip=None):
    """A named barrier among the warps of one warp-role branch (a compute warpgroup's O staging), lowered without the
    aligned-CTA promise (barrier.sync, not bar.sync / barrier.sync.aligned). ``barrier_id`` and ``thread_count`` are
    compile-time."""
    nvvm.barrier_cta_sync(
        cutlass.Int32(barrier_id).ir_value(loc=loc, ip=ip),
        thread_count=cutlass.Int32(thread_count).ir_value(loc=loc, ip=ip),
        aligned=False,
        loc=loc,
        ip=ip,
    )


@cute.jit
def opaque_f64(value):
    """``value`` behind a ``mov.b64`` the optimizer cannot see through, so it cannot recompute the value where it is
    used and must keep it live (tile_dsl.pointwise.opaque_f32_zero is the FP32 twin). Raw ``llvm.inline_asm``, as
    tile_dsl/wgmma.py issues the RS WGMMA."""
    moved = llvm.inline_asm(
        cutlass.Float64.mlir_type,
        [value.ir_value()],
        "mov.b64 $0, $1;",
        "=d,d",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return cutlass.Float64(moved)


@cute.jit
def score_prefix_mask_128(bound, column_base, inclusive: cutlass.Constexpr = False):
    """Bitmap for this lane's 32 scores of a 128-key tile below a column bound (optionally inclusive).

    Bit ``2*k_frag + j`` is the score in C slot ``4*k_frag + 2*row_half + j``, key
    ``column_base + 8*k_frag + j``. ``score_prefix_mask`` covers one 64-key window in 16 bits;
    the second window starts 64 keys on and fills bits 16-31.
    """
    low = score_prefix_mask(bound, column_base, inclusive=inclusive)
    high = score_prefix_mask(bound, column_base + 64, inclusive=inclusive)
    return low | (high << cutlass.Uint32(16))


class Bars(NamedTuple):
    """Hold one barrier family per field, in allocation order.

    ``kernel`` allocates and initializes the record. Producer -> consumers, with each
    arrival count:

    - ``mb_tma_q_full``: WG0's elected expect-tx arrival plus the TMA bytes of the Q tile
      -> WG1, WG2.
    - ``mb_tma_q_empty``: the eight compute warps release each loaded Q after its last
      QK or, when O shares Q, after the O store has read it.
    - ``mb_tma_{k,v}_full``: KV_STAGES slots; WG0's elected expect-tx arrival plus the TMA
      bytes -> WG1, WG2.
    - ``mb_tma_{k,v}_empty``: KV_STAGES slots; the 8 warps of WG1 and WG2, each after its
      QK (K) or PV (V) on that slot.

    For TMA, consumers wait FULL from phase 0 and producers wait EMPTY from phase 1.
    With O in V, all eight compute warps release ``mb_o_empty`` after the O store read,
    including items without keys. The producer waits for the previous item before loading
    V and again at exit for the last item. Two slots prevent a keyless item from advancing
    the phase before the producer observes it. Each slot starts at wait phase 0.

    A claim-counter record (causal_claim) adds the id ring, kernel's ``claim`` bundle beside
    this record: ``full`` (CLAIM_SLOTS slots, init 1: the producer warp's lane 0 after it
    stores the id) and ``empty`` (CLAIM_SLOTS slots, init 8: lane 0 of each compute warp,
    the slot's only reader in that warp). Q, K and V are read by WGMMA only, so their EMPTY
    arrives follow the wait that retires it. The id is read by an ordinary load, so its
    EMPTY arrive goes through ``tile_dsl.consume`` (``consume_then_arrive``): the address
    of lane 0's arrive is computed from the id lane 0 loaded, through the kernel's
    release-zero argument (python/cudnn/AGENTS.md Rule 11, python/cudnn/sdpa/AGENTS.md
    S15), and the id reaches the other lanes by a register shuffle after the release.

    A bias record (has_bias) adds one bias slot per compute warpgroup, None otherwise:

    - ``mb_bias_full``: 2 slots, one per compute warpgroup; WG0's elected expect-tx arrival
      plus the TMA bytes of that warpgroup's 64 x 128 bias tile -> its 128 threads.
    - ``mb_bias_empty``: 2 slots; every thread of the slot's warpgroup arrives once per KV
      tile (init 128) after loading its 32 bias words, through ``tile_dsl.consume``
      (``consume_then_arrive``): the arrive's address is computed from every word the thread
      loaded, through the kernel's release-zero argument, so each load is read in front of the
      release that lets WG0 refill the slot (python/cudnn/AGENTS.md Rule 11).

    Each slot completes one phase per KV tile and every KV tile also takes one K ring stage, so a
    slot's phase parity is the K ring state's stage index (``bias_phase``).

    FP8 K/V adds ``mb_raw_{full,empty}``: ``2 * RAW_STAGES`` raw slots, K's then V's. WG0 warp 0's elected
    expect-tx arrival plus the TMA bytes -> the side's converter warp; its 32 lanes release. The K and V FULL
    barriers then count the converter warp's 32 lanes instead of the TMA bytes.
    """

    mb_tma_q_full: object
    mb_tma_q_empty: object
    mb_tma_k_full: object
    mb_tma_k_empty: object
    mb_tma_v_full: object
    mb_tma_v_empty: object
    mb_o_empty: object = None
    mb_bias_full: object = None
    mb_bias_empty: object = None
    mb_raw_full: object = None
    mb_raw_empty: object = None


class SM90FusedMultiHeadAttentionForward:
    """Configure and launch the SM90 FP16/BF16 D128 FMHA prefill kernel.

    Each CTA runs one work tile, or under ``persistent`` every work item of its stride
    (of its units, under the paired walk), through three warpgroups: WG0 loads, WG1 and
    WG2 each compute 64 query rows. The constructor takes only what
    ``config_sm90.validate_params`` lets a D128 specialization declare; the prepared host
    also reads ``has_sink``, ``page_size`` and ``split_kv``, which stay off, and ``thd_varlen``,
    ``thd_lse_head_stride`` and ``thd_origins``.
    """

    # The CTA tile is Q_TILE rows by KV_TILE keys; Q and K span HEAD_QK columns, V and O HEAD_V. The constructor sets
    # KV_TILE, KV_STAGES, HEAD_QK and HEAD_V from config_sm90.multi_q_geometry.
    Q_TILE = FLAVOR_TILES[D128_FLAVOR][0]
    # Query rows per compute warpgroup: one m64 WGMMA row block.
    WG_ROWS = 64
    # setmaxnreg budgets per warpgroup: 128 * (24 + 240 + 240) fits the SM's 65,536.
    REG_BUDGETS = (24, 240, 240)
    # TMA work and FP8 transposes need more producer registers. Keep 504 registers across the three warpgroups.
    LOAD_REG_BUDGETS = (40, 232, 232)
    # FP8 Q/K/V: P is cast with a 2^8 bias so small probabilities stay above E4M3's subnormal floor; O and the row sum
    # take it back exactly (a power of two).
    P_CAST_LOG2 = 8.0
    # FP8 K/V: raw slots per side, and the 8-element groups a converter lane widens per asm block.
    RAW_STAGES = 2
    CVT_CHUNKS = 2
    # FP8 Q/K/V: WG0 warps 1 .. TRANSPOSE_WARPS transpose each raw V tile into the V ring (V^T, keys contiguous), each
    # warp owning a fixed band of head columns so its swizzle offsets are computed once.
    TRANSPOSE_WARPS = 2
    # Dynamic shared memory one SM90 CTA may claim (227 KiB): O stages in Q's rows when a separate region overflows it.
    SMEM_BYTES = 232448
    # A claim-counter record's id ring (causal_claim): two 16-byte slots, each with a FULL mbarrier (the producer warp's
    # one arrival) and an EMPTY one (one arrival per compute warp), so the producer can publish the next item while the
    # compute warpgroups still read the previous one.
    CLAIM_SLOTS = 2
    CLAIM_SLOT_WORDS = 4

    def __init__(
        self,
        shape: tuple[int, int, int, int, int],
        in_dtype: Type[cutlass.Numeric] = cutlass.Float16,
        out_dtype: Type[cutlass.Numeric] = cutlass.Float16,
        is_causal: bool = False,
        sched_policy: int = SCHED_NATURAL,
        bottom_right: bool = False,
        qh_per_kh: int = 1,
        scale_mode: int = SCALE_POSITIVE,
        stats_log2: bool = False,
        intra_wg_overlap: bool = False,
        persistent: bool = False,
        persistent_ctas: int = 0,
        causal_walk: int = 0,
        causal_claim: int = 0,
        seq_q_lens_present: bool = False,
        seq_kv_lens_present: bool = False,
        has_bias: bool = False,
        bias_fp32: bool = False,
        batch_invariant: bool = False,
        head_dims: tuple[int, int] = D128_FLAVOR,
        kv_dtype: Optional[Type[cutlass.Numeric]] = None,
        o_scale: bool = False,
        thd_varlen: bool = False,
        thd_origins: tuple | None = None,
        kv_tile: int = 0,
        page_size: int = 0,
        window_left: int | None = None,
        window_right: int | None = None,
        has_sink: bool = False,
        runtime_scale: bool = False,
        dense_bounded: bool = False,
    ):
        """Initialize the SM90 D128 FMHA prefill kernel configuration.

        :param shape: The declared problem ``(b, h_q, h_kv, s_q, s_kv)``, fixed at plan
            time. ``b``, ``h_q`` and ``s_q`` size the grid.
        :param in_dtype: Q/K/V element type (Float16 or BFloat16).
        :param out_dtype: O element type; must match ``in_dtype`` unless Q/K/V are FP8.
        :param is_causal: Apply the causal upper bound to QK (``MASK_CAUSAL``).
        :param sched_policy: CTA order over the (Q tile, head, batch) tiles.
            ``SCHED_NATURAL`` launches the 3-D grid; ``SCHED_LPT`` and ``SCHED_LPT_L2``
            launch one axis that ``kernel`` unflattens.
        :param bottom_right: Anchor the diagonal at ``delta = s_kv - s_q`` instead of 0.
        :param qh_per_kh: The GQA ratio, refused unless ``h_q == h_kv * qh_per_kh``. Q head
            ``h`` reads KV head ``h // qh_per_kh``.
        :param scale_mode: The sign of the softmax scale: ``SCALE_POSITIVE``, ``SCALE_ZERO``
            or ``SCALE_NEGATIVE``. Each sign compiles its own probability path, and a
            negative scale anchors each row at its minimum raw score. The runtime ``scale``
            must carry this sign.
        :param stats_log2: Store Stats in base 2: the store multiplies each natural-log row
            LSE by ``log2(e)``; ``-inf`` stays ``-inf``, and ``lse`` None removes it.
        :param intra_wg_overlap: Issue QK(t) and PV(t-1) as two WGMMA groups in flight together and run
            tile t's softmax under PV(t-1) (FA3's ``IntraWGOverlap``).
        :param persistent: Launch ``min(items, persistent_ctas)`` CTAs, or under the paired walk
            ``min(units, persistent_ctas)`` (``walk.ctas``), that each loop over work items.
        :param persistent_ctas: The persistent grid's CTA cap (the SM count); 0 when not persistent.
        :param causal_walk: A persistent causal record's walk: 0 the stride by the grid, 1 the paired walk
            (causal_walk_plan, which may keep the stride).
        :param seq_q_lens_present: Read device Q lengths and zero every trimmed output row.
        :param seq_kv_lens_present: Read device KV lengths, including empty sequences.
            Dense per-batch lengths use one work tile per CTA.
        :param causal_claim: A persistent causal record's claim counter (config_sm90.D128_CLAIM_*): 0 off, 1 every
            item after a CTA's first from the workspace counter with a group's Q tiles in NATURAL order. Requires
            causal_walk 0 and sched_policy NATURAL.
        :param has_bias: Add a ``[1|B, 1|H_q, S_q, S_kv]`` bias in the Q/K/V dtype to every score: the logit is
            ``scale * Q.K + bias`` in natural units, formed before masking, and the softmax then anchors each row at
            its maximum logit with unit scale, whatever the sign of ``scale_mode`` (a zero scale keeps the bias alone).
            ``False`` binds no ``bias`` operand.
        :param bias_fp32: Refused: an FP32 bias tile does not fit beside this body's storage (the D512 body serves it).
        :param head_dims: The ``(D_QK, D_V)`` storage widths, a ``config_sm90.multi_q_geometry`` key, which also fixes
            the KV tile and the K/V stage count. Bias and the batch-invariant class are (128, 128) only.
        :param kv_dtype: FP8 K/V (``Float8E4M3FN`` / ``Float8E5M2``) of the batch-invariant class: WG0 warp 0 loads each
            K and V tile into a raw slot, and warps 1 (K) and 2 (V) widen it exactly into the half ring; O stages in Q's
            rows to make room. ``None`` keeps K/V in ``in_dtype``.
        :param o_scale: Multiply O by the runtime ``o_scale`` (the V descale) before its one rounding. FP8 K/V only.
        :param thd_varlen: Packed THD Q/K/V/O over dense K/V, as the D512 template serves it: ``seq_kv_lens`` is the
            setup launch's metadata and maps, and ``s_q`` the S_q envelope. Causal THD visits Q tiles in reverse order within each head.
        :param thd_origins: THD only: ``config_sm90.TemplateParams.thd_origins``, the ports whose bound ragged offsets
            place each sequence in the caller's buffers, or None for the packed layout.
        :param kv_tile: FP8 Q/K/V only: keys per KV tile, one of ``config_sm90.FP8_KV_TILES[head_dims]`` (0 keeps
            ``FP8_GEOMETRY``'s). V^T spans one
            128-key slab per 128 keys.
        """

        fp8 = in_dtype in (cutlass.Float8E4M3FN, cutlass.Float8E5M2)
        geometry = FP8_GEOMETRY if fp8 else multi_q_geometry(thd_varlen, PARAMS.has_score_max)
        if head_dims not in geometry:
            raise ValueError(f"prefill_d128_f16_sm90: no geometry for head dims {head_dims}; served: {sorted(geometry)}")
        self.HEAD_QK, self.HEAD_V = head_dims
        self.KV_TILE, self.KV_STAGES, _ = geometry[head_dims]
        if kv_tile:
            # FP8 Q/K/V only (validated below).
            self.KV_TILE = kv_tile
        if head_dims != D128_FLAVOR and (has_bias or batch_invariant):
            raise ValueError(f"prefill_d128_f16_sm90: bias and the batch-invariant class are (128, 128) only; got head dims {head_dims}")
        _, h_q, h_kv, _, _ = shape
        # An FP8 graph (Q/K/V E4M3 or E5M2): K-major FP8 WGMMA, V transposed in shared memory by WG0, E4M3 P, and an
        # FP8, BF16 or FP16 O scaled by the graph's descales.
        self.fp8 = in_dtype in (cutlass.Float8E4M3FN, cutlass.Float8E5M2)
        if self.fp8:
            if out_dtype not in (cutlass.Float8E4M3FN, cutlass.Float8E5M2, cutlass.BFloat16, cutlass.Float16):
                raise ValueError(f"prefill_d128_f16_sm90: an FP8 graph's O is E4M3, E5M2, BF16 or FP16; got {out_dtype}")
            if has_bias or batch_invariant or kv_dtype is not None or persistent:
                raise ValueError("prefill_d128_f16_sm90: FP8 Q/K/V runs one tile per CTA, without bias or the batch-invariant class")
            if kv_tile not in (0, *FP8_KV_TILES[head_dims]):
                raise ValueError(f"prefill_d128_f16_sm90: an FP8 kv_tile at head dims {head_dims} is one of {FP8_KV_TILES[head_dims]}; got {kv_tile}")
        elif kv_tile:
            raise ValueError("prefill_d128_f16_sm90: kv_tile is an FP8 Q/K/V setting")
        elif out_dtype != in_dtype:
            raise ValueError("prefill_d128_f16_sm90: out_dtype must match in_dtype")
        if h_q != h_kv * qh_per_kh:
            raise ValueError(f"prefill_d128_f16_sm90: KV-head addressing needs H_q == H_kv * qh_per_kh; got {h_q}, {h_kv}, {qh_per_kh}")
        self.b, self.h_q, self.h_kv, self.s_q, self.s_kv = shape
        self.storage_dtype = in_dtype
        self.out_dtype = out_dtype
        self.sched_policy = sched_policy
        self.bottom_right = bottom_right
        self.window_left = window_left or 0
        self.window_right = window_right or 0
        self.mask_flags = (MASK_CAUSAL if is_causal or window_right is not None else MASK_NONE) | (MASK_SWA if window_left is not None else MASK_NONE)
        self.kv_loop_bottom_right = self.bottom_right if self.mask_flags else True
        self.qh_per_kh = qh_per_kh
        self.scale_mode = scale_mode
        if bias_fp32:
            raise ValueError("prefill_d128_f16_sm90: an FP32 bias tile does not fit beside the D128 storage; the D512 body serves an FP32 bias")
        self.has_bias = has_bias
        self.bias_dtype = in_dtype if has_bias else None
        # The softmax's numerical path. Without a bias it is the scale's sign. With one, the
        # scores reach the softmax as natural-unit logits, so the row runs the positive path at
        # unit scale (scale_mode then only says how a logit is formed).
        self.runtime_scale = runtime_scale
        self.softmax_mode = SCALE_POSITIVE if has_bias or runtime_scale else scale_mode
        # The anchor is the raw-score extremum that maximizes the scaled score: the maximum
        # for a non-negative scale, the minimum for a negative one, with the sentinel as its
        # identity.
        self.anchor_sentinel = -cutlass.Float32.inf if self.softmax_mode >= SCALE_ZERO else cutlass.Float32.inf
        self.stats_log2 = stats_log2
        # The batch-invariant class (three-WG body's bi_class arithmetic): each 128-key load runs as two 64-key class tile
        # steps, upper half first, and chunks of BI_CHUNK_KEYS merge in order. The v1 loop only.
        if batch_invariant and (scale_mode != SCALE_POSITIVE or has_bias or intra_wg_overlap or persistent):
            raise ValueError("prefill_d128_f16_sm90: the batch-invariant class needs a positive scale, no bias and the one-tile v1 loop")
        self.bi = batch_invariant
        self.bi_chunk_tiles = 512 // 128
        self.kv_dtype = kv_dtype
        self.low_bit_kv = kv_dtype is not None
        self.o_scale = o_scale
        if o_scale and not self.low_bit_kv:
            raise ValueError("prefill_d128_f16_sm90: o_scale is the V descale of FP8 K/V")
        thd = persistent and thd_varlen
        thd64 = thd and self.HEAD_QK == 64
        thd128 = thd and head_dims == D128_FLAVOR
        thd192 = thd and head_dims == D192_128_FLAVOR
        # Keep the next D128 Q load independent of the O store when declared (batch, head) pairs exceed persistent_ctas.
        self.reuse_q = thd128 and self.b * self.h_q <= persistent_ctas
        self.alternate_mma = thd128 or thd192
        self.thd_setup_pdl = THD_SETUP_PDL and self.HEAD_V <= 128
        self.reg_budgets = self.LOAD_REG_BUDGETS if self.fp8 or thd64 or self.reuse_q or thd192 else self.REG_BUDGETS
        self.softmax_rendezvous = self.fp8 or (thd64 and bool(self.mask_flags & MASK_CAUSAL))
        if self.low_bit_kv:
            if kv_dtype not in (cutlass.Float8E4M3FN, cutlass.Float8E5M2):
                raise ValueError(f"prefill_d128_f16_sm90: low-bit K/V must be E4M3 or E5M2; got {kv_dtype}")
            # Only the batch-invariant epilogue applies o_scale.
            if not batch_invariant or head_dims != D128_FLAVOR:
                raise ValueError("prefill_d128_f16_sm90: FP8 K/V runs the batch-invariant class at (128, 128)")
        self.intra_wg_overlap = intra_wg_overlap
        self.dense_q_lengths = seq_q_lens_present
        # Dense shape overrides: ``shape`` is the declared envelope; the grid and every work tile's lengths follow the live
        # (B, S_q, S_kv) of the bound operands.
        self.dense_bounded = dense_bounded
        # Under THD seq_kv_lens is the metadata, never (B,) lengths; neighbour or TMA-OOB-zero K/V rows need no V-tail clear.
        self.dense_kv_lengths = seq_kv_lens_present and not thd_varlen
        if persistent and not thd_varlen and (seq_q_lens_present or seq_kv_lens_present):
            raise ValueError("prefill_d128_f16_sm90: per-batch lengths require one work tile per CTA")
        if thd_varlen and ((head_dims != D128_FLAVOR and not persistent) or sched_policy != SCHED_NATURAL or seq_q_lens_present or not seq_kv_lens_present):
            raise ValueError("prefill_d128_f16_sm90: THD requires NATURAL with the metadata as seq_kv_lens and persistence outside D128")
        self.thd_varlen = thd_varlen
        self.thd_origins = thd_origins if thd_varlen else None
        self.persistent = persistent
        self.persistent_ctas = persistent_ctas
        if persistent:
            if persistent_ctas < 1:
                raise ValueError(f"prefill_d128_f16_sm90: a persistent record needs persistent_ctas >= 1; got {persistent_ctas}")
            # Dense persistence assumes positive KV work. THD also accepts keyless tiles.
            _, _, _, s_q, s_kv = shape
            if not thd_varlen and (s_kv < 1 or (is_causal and bottom_right and s_q > s_kv)):
                raise ValueError(f"prefill_d128_f16_sm90: a persistent record needs KV work in every item; got S_q={s_q}, S_kv={s_kv}")
        self.causal_walk = causal_walk
        if causal_walk and not (persistent and is_causal):
            raise ValueError(f"prefill_d128_f16_sm90: causal_walk={causal_walk} orders a persistent causal record's walk; got persistent={persistent}")
        self.causal_claim = causal_claim or (persistent and thd_varlen)
        if causal_claim and not (persistent and is_causal and not causal_walk and sched_policy == SCHED_NATURAL):
            raise ValueError(
                f"prefill_d128_f16_sm90: causal_claim={causal_claim} hands out a persistent causal NATURAL record's items without "
                f"the walk; got persistent={persistent}, causal={is_causal}, causal_walk={causal_walk}, sched_policy={sched_policy}"
            )
        self.has_sink = has_sink
        self.thd_lse_head_stride = 0
        # Dense-Q paged K/V (FP8 only): each KV tile is KV_TILE // kv_tma_rows boxes, one per page or page part.
        if page_size and (not self.fp8 or thd_varlen or page_size % 8 or (self.KV_TILE % page_size and page_size % self.KV_TILE)):
            raise ValueError(
                f"prefill_d128_f16_sm90: paged K/V is FP8 dense-Q with pages of a multiple of 8 tokens that divide the {self.KV_TILE}-key "
                f"tile or are a multiple of it; got page_size={page_size}"
            )
        self.page_size = page_size
        self.kv_tma_rows = min(page_size, self.KV_TILE) if page_size else self.KV_TILE
        self.split_kv = 1

        # Named-barrier ids. The init publish takes barrier_cta_sync's default id 0, so the
        # named ones start at 1: id 1 + w orders compute warpgroup w's four O-staging warps
        # before its TMA store.
        self.bar_o_stage_base = 1
        # The two compute warpgroups share V; both join this subset barrier
        # after clearing disjoint parts of its runtime tail and before PV.
        self.bar_v_tail = 3
        # softmax_rendezvous: both compute warpgroups, once a KV tile.
        self.bar_softmax_order = 4
        self.bar_mma_base = 5

        self.threads_per_cta = len(self.REG_BUDGETS) * cute.arch.THREADS_PER_WARPGROUP

        self._setup_attributes()

    def _setup_attributes(self):
        """Compute derived tile, MMA, SMEM, and TMA constants."""

        self.q_tiles = (self.s_q + self.Q_TILE - 1) // self.Q_TILE
        self.heads = self.h_q
        # Every launched Q row is real only when the declared Q length is whole tiles;
        # online_softmax's row-validity test and the partial-tile walk fold away.
        self.q_rows_full = self.s_q % self.Q_TILE == 0 and not (self.dense_q_lengths or self.thd_varlen or self.dense_bounded)
        # Stored columns: every region is whole SW128 slabs of 128-byte rows, so a head narrower than one row (FP8 D64)
        # stores a full row whose tail TMA zero-fills on load and clips on store; the MMAs read only the head's columns.
        row_elems = 128 // self.storage_dtype.bytes
        self.qk_store = max(self.HEAD_QK, row_elems)
        self.v_store = max(self.HEAD_V, row_elems)
        self.o_store = max(self.HEAD_V, 128 // self.out_dtype.bytes)
        # SMEM elements per tile; a compute warpgroup's O half is WG_ROWS x o_store.
        self.q_tile_elems = self.Q_TILE * self.qk_store
        self.k_tile_elems = self.KV_TILE * self.qk_store
        self.v_tile_elems = self.KV_TILE * self.v_store
        # The V ring's stage: V^T for FP8 (whole 128-key SW128 slabs, HEAD_V rows each), else V itself.
        self.vt_slabs = -(-self.KV_TILE // 128)
        self.v_ring_elems = self.vt_slabs * 128 * self.HEAD_V if self.storage_dtype.width == 8 else self.v_tile_elems
        self.o_tile_elems = self.Q_TILE * self.o_store
        self.wg_tile_elems = self.WG_ROWS * self.o_store
        # O in Q: compute warpgroup w stages its O rows in rows 64*w .. 64*w+63 of the Q slabs, which only its own QK
        # reads. Each O slab fits its half of the corresponding Q slab, including when Q has an extra slab.
        separate_o = (self.q_tile_elems + self.KV_STAGES * (self.k_tile_elems + self.v_ring_elems)) * self.storage_dtype.bytes
        separate_o += self.o_tile_elems * self.out_dtype.bytes
        # FP8 K/V's raw slots: RAW_STAGES per side, one byte per element. FP8 Q/K/V: RAW_STAGES raw V slots, which WG0
        # transposes into the V ring.
        self.raw_bytes = 2 * self.RAW_STAGES * self.k_tile_elems if self.low_bit_kv else 0
        if self.fp8:
            # O may stage in Q's rows only when it is no wider than Q (an FP8 O); a wider O drops to one raw V slot.
            o_fits_q = self.o_tile_elems * self.out_dtype.bytes <= self.q_tile_elems * self.storage_dtype.bytes
            if not o_fits_q and separate_o + self.RAW_STAGES * self.v_tile_elems > self.SMEM_BYTES:
                self.RAW_STAGES = 1
            self.raw_bytes = self.RAW_STAGES * self.v_tile_elems
        capacity_alias = separate_o + self.raw_bytes > self.SMEM_BYTES
        self.o_in_v = capacity_alias and self.persistent and self.thd_varlen and not self.fp8 and not self.low_bit_kv
        self.o_in_q = (capacity_alias or self.reuse_q) and not self.o_in_v
        if self.o_in_v:
            assert self.causal_claim and self.CLAIM_SLOTS == 2
            assert self.o_tile_elems * self.out_dtype.bytes <= self.KV_STAGES * self.v_ring_elems * self.storage_dtype.bytes
        if self.o_in_q:
            assert self.HEAD_QK >= self.HEAD_V
            assert self.o_tile_elems * self.out_dtype.bytes <= self.q_tile_elems * self.storage_dtype.bytes, "O staged in Q must fit Q's rows"

        # MMA, per 128-thread warpgroup: a thread's QK C slots per row, and its O C slots.
        self.qk_row_slots = self.WG_ROWS * self.KV_TILE // cute.arch.THREADS_PER_WARPGROUP // 2
        self.o_fragment_slots = self.WG_ROWS * self.HEAD_V // cute.arch.THREADS_PER_WARPGROUP
        # WGMMA k steps (k16, or k32 for FP8: 32 bytes either way) and the RS P words a thread holds per tile.
        self.mma_k = 32 if self.fp8 else 16
        self.qk_k_steps = self.HEAD_QK // self.mma_k
        self.pv_k_steps = self.KV_TILE // self.mma_k
        self.p_words = self.qk_row_slots // 2 if self.fp8 else self.qk_row_slots
        # One K or V stage in the descriptors' 16-byte start-field units.
        self.k_stage_units = self.k_tile_elems * self.storage_dtype.bytes // 16
        self.v_stage_units = self.v_ring_elems * self.storage_dtype.bytes // 16
        # K plus V bytes of one token, the LPT_L2 group size.
        self.kv_row_bytes = (self.HEAD_QK + self.HEAD_V) * self.storage_dtype.bytes
        # The work items and a persistent grid: at most one CTA per SM (min_blocks_per_mp=1 and 196,704 B of
        # SMEM leave no room for a second) and never more CTAs than items, so every CTA has an item and, on the
        # stride, its first is its block index.
        self.items = self.q_tiles * self.heads * self.b
        self.n_ctas = min(self.items, self.persistent_ctas) if self.persistent else 0
        # The paired walk's constants, or None for the stride by the grid: the plan-time rule over the declared shape
        # and the CTA count (causal_walk_plan).
        self.walk = None
        # Under the stride a causal record's deal (causal_stride_snake); every other stride deals each round from CTA 0.
        self.stride_snake = False
        if self.causal_walk:
            shape = (self.b, self.h_q, self.h_kv, self.s_q, self.s_kv)
            plan = (shape, self.kv_loop_bottom_right, self.sched_policy, self.qh_per_kh, self.persistent_ctas, self.storage_dtype.bytes)
            self.walk = causal_walk_plan(*plan)
            self.stride_snake = self.walk is None and causal_stride_snake(*plan)
        # The paired walk launches one CTA per unit up to the cap (walk.ctas), so every CTA has a unit.
        self.paired_walk = self.walk is not None
        if self.paired_walk:
            self.n_ctas = self.walk.ctas

        # TMA: every region moves in SW128 slabs of 128-byte rows, one per 64 head columns.
        # The WGMMA descriptors (wgmma_descriptor) assume exactly this atom. A Q box is Q_TILE
        # rows (it starts at q_base, inside Q, so it is never wholly out of bounds), K and V
        # boxes KV_TILE rows, O boxes WG_ROWS rows, one per compute warpgroup. __call__ builds
        # the maps themselves, over the caller's strides.
        self.tma_swizzle = cuda.TensorMapSwizzle.s128b
        self.swizzle_chunk_elems = 128 // self.storage_dtype.bytes
        self.qk_swizzle_chunks = self.qk_store // self.swizzle_chunk_elems
        self.vo_swizzle_chunks = self.v_store // self.swizzle_chunk_elems
        self.q_slab_elems = self.Q_TILE * self.swizzle_chunk_elems
        self.kv_slab_elems = self.KV_TILE * self.swizzle_chunk_elems
        # O's slabs follow the O dtype (an FP8 graph may write BF16 O): 128-byte rows of o_chunk_elems columns.
        self.o_chunk_elems = 128 // self.out_dtype.bytes
        self.o_swizzle_chunks = self.o_store // self.o_chunk_elems
        self.o_slab_elems = self.WG_ROWS * self.o_chunk_elems
        # Where compute warpgroup w's O half starts: past w O halves, or w 64-row halves into the first Q slab.
        self.o_half_offset = self.o_slab_elems if self.o_in_q else self.wg_tile_elems
        # The bias tile (has_bias): each compute warpgroup's WG_ROWS x KV_TILE half in SW128 slabs of 128-byte rows, the
        # Q/K/V atom, written by WG0's TMA boxes (one per slab) and read by the warpgroup's own lanes. A row's 16-byte
        # chunk c sits at c ^ (row % 8) inside its slab, so a quad's four 4-byte reads of eight rows hit eight bank groups.
        # The phase arithmetic (bias_phase) assumes an even K ring.
        if self.has_bias:
            assert self.KV_STAGES % 2 == 0
            self.bias_wg_elems = self.WG_ROWS * self.KV_TILE
            self.bias_slab_elems = self.WG_ROWS * self.swizzle_chunk_elems

    def tma_slice(self, tma_desc, head_idx, seq_coord, batch_idx, tma_order, desc_ptr=None):
        """Return one TMA box at view coordinates ``(batch, head, token, d=0)``.

        The coordinates are listed in the map's own axis order: ``tma_order`` is the port's
        ``self.tma_orders`` entry, the view modes ``__call__`` listed innermost first. THD maps
        drop the batch axis, ``(head, token, d)``; ``desc_ptr`` names a setup-launch map in
        global memory in place of ``tma_desc`` (THD K, V and O).
        """
        view = (head_idx, seq_coord, cutlass.Int32(0)) if self.thd_varlen else (batch_idx, head_idx, seq_coord, cutlass.Int32(0))
        return GmemTileTmaSlice(tma_desc, tuple(view[mode] for mode in tma_order), desc_ptr=desc_ptr)

    @cute.jit
    def load_q_tile_tma(self, sQ: SmemTile, tma_q_desc: cutlass.GridConstant[cuda.TensorMap], mbar: MBarrier, work) -> None:
        """Launch the TMA loads for the resident Q tile into its two 128-row SW128 slabs.

        The producer warp calls this after the caller's EMPTY wait; the consumers' FULL wait
        completes the transfer. The box starts at ``q_base``, inside Q, so a partial last Q
        tile zero-fills its tail rows and is never wholly out of bounds.
        """
        # Keep this construction above the arrive, as the D512 template does for its Q box. A THD tile
        # overhanging its sequence lands rows the O store's clipped map discards.
        q_coord = work.q_base + work.q_offset if cutlass.const_expr(self.thd_varlen) else work.q_base
        source = self.tma_slice(tma_q_desc, work.head, q_coord, work.batch, self.tma_orders[0])
        # One elected arrival expects every copy's box bytes; zero-filled out-of-bounds
        # elements still count.
        mbar.arrive(n_bytes=tma_q_desc.global_tx_bytes() * sQ.tma_loads_per_tile, pred=prims.elect_sync())
        tma_load_tile(sQ, source, mbar.smem_ptr)

    @cute.jit
    def load_one_kv_tile(
        self,
        s_dst: SmemTile,
        tma_desc: cutlass.GridConstant[cuda.TensorMap],
        mbar: MBarrier,
        work,
        kv_seq_idx: cutlass.Int32,
        is_v: cutlass.Constexpr[bool],
    ) -> None:
        """Launch the TMA loads for one whole K or V tile into one ring stage's two slabs.

        :param s_dst: The ring stage, ``sK[stage]`` or ``sV[stage]``.
        :param tma_desc: The port's grid-constant map.
        :param mbar: The stage's FULL barrier.
        :param work: The decoded work tile, read for its KV head and batch.
        :param kv_seq_idx: The first token of the box, from the caller's reverse KV walk.
        :param is_v: Select the V port's map axis order over the K one.
        """
        order = self.tma_orders[2 if is_v else 1]
        if cutlass.const_expr(self.page_size > 0):
            # One box per page part; dead parts load page -1, which TMA zero-fills, so the byte count never varies.
            table = work.block_table_v if is_v else work.block_table
            parts = self.KV_TILE // self.kv_tma_rows
            mbar.arrive(n_bytes=tma_desc.global_tx_bytes() * s_dst.tma_loads_per_tile * parts, pred=prims.elect_sync())
            for part in cutlass.range_constexpr(parts):
                token = kv_seq_idx + part * self.kv_tma_rows
                page = cutlass.Int32(-1)
                if token < work.kv_len:
                    page = table[work.batch, token // self.page_size]
                source = self.tma_slice(tma_desc, work.kv_head, token % self.page_size, page, order)
                chunk = SimpleNamespace(
                    base=s_dst.base.subview(part * self.kv_tma_rows * s_dst.tma_granu_elems),
                    tma_loads_per_tile=s_dst.tma_loads_per_tile,
                    tma_granu_elems=s_dst.tma_granu_elems,
                    tma_subtile_stride_elems=s_dst.tma_subtile_stride_elems,
                )
                tma_load_tile(chunk, source, mbar.smem_ptr)
        elif cutlass.const_expr(self.thd_varlen):
            # The setup launch's K/V map; caller-origin maps were acquired once in tmaldg_warp_group.
            desc_ptr = work.v_desc_ptr if is_v else work.k_desc_ptr
            source = self.tma_slice(tma_desc, work.kv_head, kv_seq_idx + work.kv_offset, work.batch, order, desc_ptr=desc_ptr)
            mbar.arrive(n_bytes=tma_desc.global_tx_bytes() * s_dst.tma_loads_per_tile, pred=prims.elect_sync())
            tma_load_tile(s_dst, source, mbar.smem_ptr, acquire=self.thd_origins is None)
        else:
            source = self.tma_slice(tma_desc, work.kv_head, kv_seq_idx, work.batch, order)
            mbar.arrive(n_bytes=tma_desc.global_tx_bytes() * s_dst.tma_loads_per_tile, pred=prims.elect_sync())
            tma_load_tile(s_dst, source, mbar.smem_ptr)

    def bias_phase(self, state, start: int):
        """The parity a bias slot's wait reads at the KV tile whose K ring state is ``state``: ``start`` (0 for the
        compute warpgroups' FULL waits, 1 for WG0's EMPTY waits, as every ring here starts) flipped once per KV tile.
        Every KV tile takes one K stage and one bias phase, and both carry across a persistent CTA's items, so on the
        even K ring the tile count's parity is the stage index's."""
        return cutlass.Int32(start) ^ (state.idx % cutlass.Int32(2))

    @cute.jit
    def load_bias_tile(self, bias, bars, work, kv_seq_idx: cutlass.Int32, kv_empty_state) -> None:
        """Load both compute warpgroups' bias tiles for the KV tile at ``kv_seq_idx`` (has_bias).

        Warp 0 of WG0, after the tile's K load and before its V load: a slot is free once its warpgroup has read the
        previous tile's bias (``mb_bias_empty``), which it does at the start of that tile's softmax, earlier than it
        releases the V stage this step refills, so the copy overlaps the rest of that softmax and the next QK. Each
        box starts at the warpgroup's first row and the tile's first key, in the bias plane of the work item's batch
        and Q head (index 0 on a broadcast axis); rows past S_q and keys past S_kv zero-fill and still count toward
        the expect-tx bytes, as for Q.
        """
        phase = self.bias_phase(kv_empty_state, 1)
        head = cute.math.min(work.head, bias.heads - cutlass.Int32(1))
        batch = cute.math.min(work.batch, bias.batches - cutlass.Int32(1))
        for w in cutlass.range_constexpr(2):
            bars.mb_bias_empty[w].wait(phase)
            source = GmemTileTmaSlice(bias.tma_desc, (kv_seq_idx, work.q_base + w * self.WG_ROWS, head, batch))
            bars.mb_bias_full[w].arrive(n_bytes=bias.tma_desc.global_tx_bytes() * bias.tile.tma_loads_per_tile, pred=prims.elect_sync())
            tma_load_tile(bias.tile[w], source, bars.mb_bias_full[w].smem_ptr)

    @cute.jit
    def load_bias_words(self, bias, local_tid, phase):
        """Wait for this warpgroup's bias tile, load this thread's 32 bias words and release the slot (has_bias).

        Word ``2 * k_frag + row_half`` packs the bias of keys ``8 * k_frag + 2 * (lane % 4) + {0, 1}`` in row
        ``owned_row(local_tid, row_half)``, the keys of C slots ``4 * k_frag + 2 * row_half + {0, 1}``: slab
        ``k_frag // 8``, 16-byte chunk ``k_frag % 8`` at ``(k_frag % 8) ^ (row % 8)``, and a row's ``row % 8`` is
        ``lane // 4`` in both halves. The release (``consume_then_arrive``, one arrive per thread) takes every word, so
        each load is read before WG0 may refill the slot; the softmax reads the words after it.

        :return: The 32 words, as Int32 in that order.
        """
        bias.full.wait(phase)
        lane = local_tid % cute.arch.WARP_SIZE
        row_bytes = self.swizzle_chunk_elems * self.storage_dtype.bytes
        base = bias.smem_base + owned_row(local_tid, 0) * row_bytes + (lane % 4) * 4
        swizzle = lane // 4
        words = []
        for k_frag in cutlass.range_constexpr(self.qk_row_slots // 2):
            chunk = base + (cutlass.Int32(k_frag % 8) ^ swizzle) * 16 + (k_frag // 8) * self.bias_slab_elems * self.storage_dtype.bytes
            for row_half in cutlass.range_constexpr(2):
                address = chunk + row_half * 8 * row_bytes
                words.append(cute.make_ptr(cutlass.Int32, address, cutlass.AddressSpace.smem, assumed_align=4).load())
        consume_then_arrive(bias.empty, words, bias.rz)
        return tuple(words)

    @cute.jit
    def tmaldg_warp_group(self, sQ, sK, sV, bars, tma_q_desc, tma_k_desc, tma_v_desc, work, bias=None, sRaw=None):
        """Load resident Q once, then the reverse K/V tiles into the two-stage rings.

        Warp 0 of producer warpgroup WG0 owns the waits, the reverse walk and the drain.
        Each KV step refills one stage of each ring, each after its own EMPTY wait. The
        closing waits walk Q's one generation and then the WHOLE K/V ring from the current
        state (never ``min(iterations, KV_STAGES)`` steps): unused stages pass at their
        pre-armed phase and used ones wait their last release, so no TMA payload is in
        flight at exit. A bias record (``bias``, the kernel's bias bundle) also fills both
        bias slots in each step, between K and V (load_bias_tile), and its closing waits take
        each slot's last release. FP8 K/V: warp 0 fills the raw slots instead (``load_raw_kv_tiles``) and warps
        1 and 2 widen them into the rings.
        """
        tid = cute.arch.thread_idx()[0]
        if cutlass.const_expr(self.fp8):
            if (work.q_base < work.q_len) & (work.iterations > 0):
                warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
                if warp == 0:
                    self.load_fp8_tiles(sQ, sK, sRaw, bars, tma_q_desc, tma_k_desc, tma_v_desc, work)
                else:
                    self.transpose_v_tiles(sRaw, sV, bars, work, warp - 1)
        elif cutlass.const_expr(self.low_bit_kv):
            if (work.q_base < work.q_len) & (work.iterations > 0):
                warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
                if warp == 0:
                    self.load_raw_kv_tiles(sQ, sRaw, bars, tma_q_desc, tma_k_desc, tma_v_desc, work)
                elif warp == 1:
                    self.widen_kv_tiles(sRaw, sK, bars.mb_tma_k_full, bars.mb_tma_k_empty, bars, work, side=0)
                elif warp == 2:
                    self.widen_kv_tiles(sRaw, sV, bars.mb_tma_v_full, bars.mb_tma_v_empty, bars, work, side=1)
        elif (work.q_base < work.q_len) & (work.iterations > 0):
            if tid < cute.arch.WARP_SIZE:
                # EMPTY waits start at phase 1, which passes at once, so the first trips
                # need no branch. One state serves K and V, which refill together.
                q_empty_state = PipelineState.start(phase=1)
                kv_empty_state = PipelineState.start(phase=1)
                if cutlass.const_expr(self.thd_origins is not None):
                    # This sequence's own K/V maps: acquire each once and start their fetch before the Q load.
                    for desc_ptr in (work.k_desc_ptr, work.v_desc_ptr):
                        prims.fence_proxy_acquire(prims.MemScope.GPU, desc_ptr, 128, from_proxy=prims.Proxy.GENERIC, to_proxy=prims.Proxy.TENSORMAP)
                        prims.prefetch_tensormap(desc_ptr)
                bars.mb_tma_q_empty.wait(q_empty_state.phase)
                q_empty_state = advance(q_empty_state, 1)
                self.load_q_tile_tma(sQ, tma_q_desc, bars.mb_tma_q_full, work)
                for kv_step in cutlass.range(work.iterations, unroll=1):
                    kv_seq_idx = (work.kv_right - 1 - kv_step) * self.KV_TILE
                    stage = kv_empty_state.idx
                    bars.mb_tma_k_empty[stage].wait(kv_empty_state.phase)
                    self.load_one_kv_tile(sK[stage], tma_k_desc, bars.mb_tma_k_full[stage], work, kv_seq_idx, is_v=False)
                    if cutlass.const_expr(self.has_bias):
                        self.load_bias_tile(bias, bars, work, kv_seq_idx, kv_empty_state)
                    bars.mb_tma_v_empty[stage].wait(kv_empty_state.phase)
                    self.load_one_kv_tile(sV[stage], tma_v_desc, bars.mb_tma_v_full[stage], work, kv_seq_idx, is_v=True)
                    kv_empty_state = advance(kv_empty_state, self.KV_STAGES)
                bars.mb_tma_q_empty.wait(q_empty_state.phase)
                if cutlass.const_expr(self.has_bias):
                    for w in cutlass.range_constexpr(2):
                        bars.mb_bias_empty[w].wait(self.bias_phase(kv_empty_state, 1))
                for _ in cutlass.range_constexpr(self.KV_STAGES):
                    bars.mb_tma_k_empty[kv_empty_state.idx].wait(kv_empty_state.phase)
                    bars.mb_tma_v_empty[kv_empty_state.idx].wait(kv_empty_state.phase)
                    kv_empty_state = advance(kv_empty_state, self.KV_STAGES)

    @cute.jit
    def load_raw_kv_tiles(self, sQ, sRaw, bars, tma_q_desc, tma_k_desc, tma_v_desc, work):
        """FP8 K/V, WG0 warp 0: Q once, then each reverse-walk tile's K and V into raw slot ``t % RAW_STAGES`` of
        their side, each after that slot's EMPTY wait. The closing waits on every raw slot's last generation leave no
        TMA payload in flight at exit; the half rings' own drain is the converters' (their EMPTY waits)."""
        q_empty_state = PipelineState.start(phase=1)
        raw_state = PipelineState.start(phase=1)
        bars.mb_tma_q_empty.wait(q_empty_state.phase)
        q_empty_state = advance(q_empty_state, 1)
        self.load_q_tile_tma(sQ, tma_q_desc, bars.mb_tma_q_full, work)
        for kv_step in cutlass.range(work.iterations, unroll=1):
            kv_seq_idx = (work.kv_right - 1 - kv_step) * self.KV_TILE
            k_slot = raw_state.idx
            v_slot = raw_state.idx + cutlass.Int32(self.RAW_STAGES)
            bars.mb_raw_empty[k_slot].wait(raw_state.phase)
            self.load_one_kv_tile(sRaw.shifted(k_slot * self.k_tile_elems), tma_k_desc, bars.mb_raw_full[k_slot], work, kv_seq_idx, is_v=False)
            bars.mb_raw_empty[v_slot].wait(raw_state.phase)
            self.load_one_kv_tile(sRaw.shifted(v_slot * self.k_tile_elems), tma_v_desc, bars.mb_raw_full[v_slot], work, kv_seq_idx, is_v=True)
            raw_state = advance(raw_state, self.RAW_STAGES)
        bars.mb_tma_q_empty.wait(q_empty_state.phase)
        for _ in cutlass.range_constexpr(self.RAW_STAGES):
            bars.mb_raw_empty[raw_state.idx].wait(raw_state.phase)
            bars.mb_raw_empty[raw_state.idx + cutlass.Int32(self.RAW_STAGES)].wait(raw_state.phase)
            raw_state = advance(raw_state, self.RAW_STAGES)

    @cute.jit
    def load_fp8_tiles(self, sQ, sK, sRaw, bars, tma_q_desc, tma_k_desc, tma_v_desc, work):
        """FP8 Q/K/V, WG0 warp 0: Q once, then each reverse-walk tile's K into the K ring and its V into raw slot
        ``t % RAW_STAGES``, each after its EMPTY wait. The closing waits take Q's, every K stage's and every raw slot's
        last release, so no TMA payload is in flight at exit; the V ring's drain is the transposer warps'."""
        q_empty_state = PipelineState.start(phase=1)
        k_state = PipelineState.start(phase=1)
        raw_state = PipelineState.start(phase=1)
        bars.mb_tma_q_empty.wait(q_empty_state.phase)
        q_empty_state = advance(q_empty_state, 1)
        self.load_q_tile_tma(sQ, tma_q_desc, bars.mb_tma_q_full, work)
        for kv_step in cutlass.range(work.iterations, unroll=1):
            kv_seq_idx = (work.kv_right - 1 - kv_step) * self.KV_TILE
            bars.mb_tma_k_empty[k_state.idx].wait(k_state.phase)
            self.load_one_kv_tile(sK[k_state.idx], tma_k_desc, bars.mb_tma_k_full[k_state.idx], work, kv_seq_idx, is_v=False)
            bars.mb_raw_empty[raw_state.idx].wait(raw_state.phase)
            self.load_one_kv_tile(sRaw[raw_state.idx], tma_v_desc, bars.mb_raw_full[raw_state.idx], work, kv_seq_idx, is_v=True)
            k_state = advance(k_state, self.KV_STAGES)
            raw_state = advance(raw_state, self.RAW_STAGES)
        bars.mb_tma_q_empty.wait(q_empty_state.phase)
        for _ in cutlass.range_constexpr(self.KV_STAGES):
            bars.mb_tma_k_empty[k_state.idx].wait(k_state.phase)
            k_state = advance(k_state, self.KV_STAGES)
        for _ in cutlass.range_constexpr(self.RAW_STAGES):
            bars.mb_raw_empty[raw_state.idx].wait(raw_state.phase)
            raw_state = advance(raw_state, self.RAW_STAGES)

    @cute.jit
    def transpose_v_tiles(self, sRaw, sV, bars, work, part):
        """FP8 Q/K/V, WG0 warp ``1 + part``: transpose each tile's raw V slot into the next V ring stage (V^T: one
        head column per 128-byte row, keys in the P V order of ``transpose_fp8_unit_at``). Warp ``part`` owns head
        columns ``[part * band, (part + 1) * band)`` of every tile; warps past TRANSPOSE_WARPS have no work. Each lane
        fences its generic-proxy stores to the async proxy (the WGMMA reads) before its FULL arrive; the closing waits
        take every V stage's last release."""
        if part < self.TRANSPOSE_WARPS:
            lane = cute.arch.lane_idx()
            band = self.HEAD_V // self.TRANSPOSE_WARPS
            lane_parts = [fp8_transpose_lane(part * band + 32 * block, lane, self.KV_TILE * 128) for block in range(band // 32)]
            raw_state = PipelineState.start(phase=0)
            ring_state = PipelineState.start(phase=1)
            for step in cutlass.range(work.iterations, unroll=1):
                bars.mb_raw_full[raw_state.idx].wait(raw_state.phase)
                bars.mb_tma_v_empty[ring_state.idx].wait(ring_state.phase)
                src = cutlass.Int32(sRaw[raw_state.idx].base.data_ptr().toint(cutlass.Uint32))
                dst = cutlass.Int32(sV[ring_state.idx].base.data_ptr().toint(cutlass.Uint32))
                if cutlass.const_expr(self.dense_kv_lengths):
                    if step == 0:
                        self.clear_raw_v_tail(src, work, part * band, lane, band)
                for block in cutlass.range_constexpr(band // 32):
                    for key_block in cutlass.range_constexpr(self.KV_TILE // 16):
                        transpose_fp8_unit_at(src, dst, key_block * 16, lane_parts[block], dst_slab_bytes=self.HEAD_V * 128)
                prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                bars.mb_raw_empty[raw_state.idx].arrive()
                bars.mb_tma_v_full[ring_state.idx].arrive()
                raw_state = advance(raw_state, self.RAW_STAGES)
                ring_state = advance(ring_state, self.KV_STAGES)
            for _ in cutlass.range_constexpr(self.KV_STAGES):
                bars.mb_tma_v_empty[ring_state.idx].wait(ring_state.phase)
                ring_state = advance(ring_state, self.KV_STAGES)

    @cute.jit
    def clear_raw_v_tail(self, src, work, col0, lane, band: cutlass.Constexpr[int]):
        """FP8 Q/K/V with runtime KV lengths: zero the raw V rows past the sequence in head columns ``[col0, col0 + band)``
        before this warp transposes them (P=0 cannot suppress NaN padding). Only the first reverse-walk tile can hold
        the tail; the band lies in one SW128 slab, and the warp reads back only its own band."""
        row_lo = work.kv_len - (work.kv_right - 1) * self.KV_TILE
        if row_lo < self.KV_TILE:
            chunks = band // 16
            base = src + (col0 // 128) * (self.KV_TILE * 128)
            chunk0 = (col0 % 128) // 16
            zero = cutlass.Uint32(0)
            for step in cutlass.range_constexpr(self.KV_TILE * chunks // 32):
                row = (step * 32 + lane) // chunks
                if row >= row_lo:
                    chunk = chunk0 + (step * 32 + lane) % chunks
                    st_shared_v4(base + row * 128 + ((chunk ^ (row % 8)) * 16), (zero, zero, zero, zero), cutlass.Uint32)
            prims.bar_warp_sync(cute.arch.FULL_MASK)

    @cute.jit
    def widen_kv_tiles(self, sRaw, s_ring, ring_full, ring_empty, bars, work, side: cutlass.Constexpr[int]):
        """FP8 K/V, WG0 warp ``1 + side``: widen each tile's raw K (side 0) or V (side 1) slot into the next ring stage,
        in the walk's order. Every FP8 value is exact in FP16 and BF16, so the consumers see widen(K), widen(V). Each
        lane fences its generic-proxy stores to the async proxy (the WGMMA reads) before its FULL arrive."""
        raw_state = PipelineState.start(phase=0)
        ring_state = PipelineState.start(phase=1)
        for _ in cutlass.range(work.iterations, unroll=1):
            raw_slot = raw_state.idx + cutlass.Int32(side * self.RAW_STAGES)
            bars.mb_raw_full[raw_slot].wait(raw_state.phase)
            ring_empty[ring_state.idx].wait(ring_state.phase)
            convert_fp8_smem_tile(
                sRaw.shifted(raw_slot * self.k_tile_elems), s_ring[ring_state.idx], 128, self.storage_dtype, chunks=self.CVT_CHUNKS, via_f16=True
            )
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
            bars.mb_raw_empty[raw_slot].arrive()
            ring_full[ring_state.idx].arrive()
            raw_state = advance(raw_state, self.RAW_STAGES)
            ring_state = advance(ring_state, self.KV_STAGES)

    @cute.jit
    def online_softmax(
        self,
        basic_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        s_regs: cutlass.Array,
        kv_seq_idx: cutlass.Int32,
        active_masks: cutlass.Constexpr,
        is_first_kv_tile: cutlass.Constexpr,
        pack_p: cutlass.Constexpr = True,
        bias_phase=None,
    ):
        """Update this lane's two rows and leave P in the consumed score slots.

        ``pack_p=True`` (v1) packs each P pair into one RS word in the slot of its first score.
        ``pack_p=False`` (INTRA_WG_OVERLAP) leaves FP32 P, masked slots zeroed, in all 64 score slots;
        ``pack_probability_words`` packs them after the PV group that still reads the previous P has
        completed, because writing that group's operand words now would serialize every WGMMA.

        The D512 template's ``online_softmax`` at 32 keys per lane and row: ``basic_params``
        supplies the fixed work/lane references and the warpgroup's first query row;
        ``softmax_params`` the mutable row state, this tile's alpha pair and the
        launch-uniform scales and guards. ``s_regs`` arrives with completed QK scores.

        Per row half r, ``anchor[r]`` is the exact sign-aware raw-score extremum, the
        sentinel while the row has no valid score, and ``partial_sum[r]`` this lane's
        FP32 share relative to ``exp(scale * anchor[r])``. After the first tile each
        step also yields ``alpha[r]``, which corrects O.

        C slot 4*k_frag+2*row_half+{0,1} owns row 16*warp+lane//4+8*row_half and key
        kv_seq_idx+8*k_frag+2*(lane%4)+{0,1}. Four adjacent lanes share a row, so their
        anchors and alpha agree and their complementary sums merge only at finalization.
        ``MASK_NONE`` requires every score in the tile to be valid.

        With a bias, ``bias_phase`` is this tile's ``mb_bias_full`` parity: the softmax first loads and releases the
        tile's bias words (``load_bias_words``), each score becomes the logit ``scale * score + bias``, and the anchor
        and exponents use ``softmax_params.scale_log2 = log2(e)``.

        :return: ``s_regs``, with this tile's P in the consumed score slots (packed or FP32, per ``pack_p``).
        """
        work, local_tid = basic_params.work, basic_params.local_tid
        row_anchor, row_sum, alpha = softmax_params.anchor, softmax_params.partial_sum, softmax_params.alpha
        scale_log2, scale_log2_wide = softmax_params.scale_log2, softmax_params.scale_log2_wide
        extremum, quad_op = (cute.arch.fmax, "max") if cutlass.const_expr(self.softmax_mode >= SCALE_ZERO) else (cute.arch.fmin, "min")
        sentinel, zero = cutlass.Float32(self.anchor_sentinel), cutlass.Float32(0.0)
        bias_words = None
        if cutlass.const_expr(self.has_bias):
            bias_words = self.load_bias_words(softmax_params.bias, local_tid, bias_phase)
        # A masked-out P stays a runtime value. On a dense unmasked graph the first
        # tile's padding mask folds, and a literal 0.0 would reach fp32_to_fp16's inline
        # PTX as an immediate, which ICEs libNVVM (pointwise.opaque_f32_zero).
        p_zero = opaque_f32_zero() if cutlass.const_expr(active_masks != MASK_NONE) else zero

        for row_half in cutlass.range_constexpr(2):
            s_reg_idx_lo = row_half * 2
            s_reg_idx_hi = row_half * 2 + 1

            # Resolve this row's validity once; each bit names one explicit score slot. One 32-bit bitmap per 128-key
            # window of the tile (a tile past 128 keys, FP8 Q/K/V, has two).
            windows = -(-self.KV_TILE // 128)
            row_live = cutlass.Boolean(True)
            column_masks = [cutlass.Uint32(0xFFFFFFFF) for _ in range(windows)]
            if cutlass.const_expr(active_masks != MASK_NONE):
                q_token = basic_params.row_base + owned_row(local_tid, row_half)
                if cutlass.const_expr(not self.q_rows_full):
                    row_live = q_token < work.q_len
                diagonal = q_token + work.kv_len - work.q_len if cutlass.const_expr(self.bottom_right) else q_token
                for window in cutlass.range_constexpr(windows):
                    column_base = kv_seq_idx + 2 * (local_tid % 4) + 128 * window
                    # A bottom-right causal diagonal already ends within KV for every live row.
                    if cutlass.const_expr(
                        active_masks & MASK_PADDED
                        and not (self.persistent and self.thd_varlen and active_masks & MASK_CAUSAL and self.bottom_right and self.window_right == 0)
                    ):
                        column_masks[window] = score_prefix_mask_128(work.kv_len, column_base)
                    if cutlass.const_expr(active_masks & MASK_CAUSAL):
                        column_masks[window] = column_masks[window] & score_prefix_mask_128(diagonal + self.window_right, column_base, inclusive=True)
                    if cutlass.const_expr(active_masks & MASK_SWA):
                        column_masks[window] = column_masks[window] & ~score_prefix_mask_128(diagonal - self.window_left, column_base)

            # Fold query validity into the lane's bitmap once for all score/P uses.
            column_masks = [mask if row_live else cutlass.Uint32(0) for mask in column_masks]

            # Gather masked pairs in column order, keeping each pair's validity for the
            # sum pass. Column c = 2*k_frag + j extends extremum chain c % 4; the four
            # chains are independent.
            score_pairs, validity, chains = [], [], []
            for k_frag in cutlass.range_constexpr(self.qk_row_slots // 2):
                s_off = k_frag * 4
                # A zero scale scores every valid key 0, so a live row's anchor is 0 and
                # alpha and P are exp2(+-0) = 1 from runtime EX2s. P must stay a runtime
                # value: a constant would reach fp32_to_fp16's inline PTX as an
                # immediate, which ICEs libNVVM (pointwise.opaque_f32_zero).
                s0 = zero if cutlass.const_expr(self.softmax_mode == SCALE_ZERO) else s_regs[s_off + s_reg_idx_lo]
                s1 = zero if cutlass.const_expr(self.softmax_mode == SCALE_ZERO) else s_regs[s_off + s_reg_idx_hi]
                if cutlass.const_expr(self.runtime_scale):
                    # Absorb only the sign before masking. The existing wide exponent guard still sees
                    # the unscaled scores, and a zero scale discards even nonfinite raw scores.
                    signed = softmax_params.qk_scale
                    s0 = zero if signed == 0.0 else (-s0 if signed < 0.0 else s0)
                    s1 = zero if signed == 0.0 else (-s1 if signed < 0.0 else s1)
                if cutlass.const_expr(self.has_bias):
                    # The natural-unit logit (SDPA Rule S17): the bias joins the scaled score before masking and the
                    # extremum. A zero scale keeps the bias alone, so a nonfinite raw score cannot reach the row.
                    b0, b1 = f16x2_to_f32(bias_words[2 * k_frag + row_half], dtype=self.storage_dtype)
                    if cutlass.const_expr(self.scale_mode == SCALE_ZERO):
                        s0, s1 = b0, b1
                    else:
                        s0 = s0 * softmax_params.qk_scale + b0
                        s1 = s1 * softmax_params.qk_scale + b1
                column_mask = column_masks[k_frag // 16]
                valid0 = cutlass.Boolean(column_mask & cutlass.Uint32(1 << (2 * (k_frag % 16))))
                valid1 = cutlass.Boolean(column_mask & cutlass.Uint32(1 << (2 * (k_frag % 16) + 1)))
                validity.append((valid0, valid1))
                if not valid0:
                    s0 = sentinel
                if not valid1:
                    s1 = sentinel
                score_pairs.append(cutlass.Vector.from_elements((s0, s1), cutlass.Float32))
                if cutlass.const_expr(k_frag < 2):
                    chains += [s0, s1]
                else:
                    chain = 2 * (k_frag % 2)
                    chains[chain], chains[chain + 1] = extremum(chains[chain], s0), extremum(chains[chain + 1], s1)

            scores = RegTile(vec_concat(score_pairs), size=self.qk_row_slots)

            # Update the exact sign-aware anchor, then derive the old-output factor.
            # History joins the anchor before the quad tree.
            old = row_anchor[row_half]
            current = extremum(extremum(chains[0], chains[1]), extremum(chains[2], chains[3]))
            if cutlass.const_expr(not is_first_kv_tile):
                current = extremum(current, old)
            current = quad_reduce(current, quad_op)
            row_anchor[row_half] = current
            alive, old_alive = current != sentinel, old != sentinel
            safe_current, safe_old = current if alive else zero, old if old_alive else zero
            # A negative scale always takes FP64 exponents and a zero scale never does.
            # A positive scale takes them when the launch-uniform term is set, or when an
            # anchor is large enough that rounding anchor * k once per row (the FFMA
            # exponent's subtrahend) could move the top exponent by more than 1. The
            # anchors bound every score that can carry probability: a score far below its
            # anchor has P = 0 on either path.
            if cutlass.const_expr(self.has_bias):
                # SDPA Rule S17: subtract the anchor in natural units, then convert to base 2. The anchor's own
                # exponent is then exactly 0 and every other one <= 0 at any logit magnitude; two rounded products
                # would differ at the anchor by their rounding error, which past ~1e10 exceeds EX2's range.
                old_exponent = (old - safe_current) * scale_log2
                exponents = ((scores - safe_current) * scale_log2).vec
            else:
                wide = cutlass.Boolean(self.scale_mode < SCALE_ZERO)
                if cutlass.const_expr(self.scale_mode == SCALE_POSITIVE):
                    bound = cute.arch.fmax(cute.math.abs(safe_current), cute.math.abs(safe_old))
                    wide = softmax_params.wide_uniform | (bound > softmax_params.wide_limit)
                # Resolve the row's numerical path once, for its scores and the old anchor.
                # Keeping the branch outside the pairs avoids reconvergence around each
                # exp2, and computing the old anchor's exponent inside it keeps its FP64
                # difference off the narrow path.
                exponents, old_exponent = scores.vec, zero
                # FP8 Q/K/V: P carries the 2^P_CAST_LOG2 cast bias, added to every exponent; finalization removes it.
                p_bias = cutlass.Float32(self.P_CAST_LOG2 if self.fp8 else 0.0)
                if wide:
                    old_exponent = cutlass.Float32((cutlass.Float64(old) - cutlass.Float64(current)) * scale_log2_wide)
                    # FP64 differences; the zero-select below discards every invalid slot's
                    # exponent.
                    exponent_pairs = []
                    for k_frag in cutlass.range_constexpr(self.qk_row_slots // 2):
                        pair = scores[2 * k_frag : 2 * k_frag + 2]
                        s0, s1 = pair[0], pair[1]
                        x0 = cutlass.Float32((cutlass.Float64(s0) - cutlass.Float64(current)) * scale_log2_wide)
                        x1 = cutlass.Float32((cutlass.Float64(s1) - cutlass.Float64(current)) * scale_log2_wide)
                        if cutlass.const_expr(self.fp8):
                            x0, x1 = x0 + p_bias, x1 + p_bias
                        exponent_pairs.append(cutlass.Vector.from_elements((x0, x1), cutlass.Float32))
                    exponents = vec_concat(exponent_pairs)
                else:
                    old_exponent = (old - safe_current) * scale_log2
                    # Preserve both products and the existing exponent rounding policy.
                    if cutlass.const_expr(self.fp8):
                        exponents = (scores * scale_log2 - (safe_current * scale_log2 - p_bias)).vec
                    else:
                        exponents = (scores * scale_log2 - safe_current * scale_log2).vec
            old_scale = zero
            if cutlass.const_expr(is_first_kv_tile):
                old_scale = cutlass.Float32(1.0)
            elif old_alive & alive:
                old_scale = cute.math.exp2(old_exponent, fastmath=True)
            alpha[row_half] = old_scale

            # History is the first addend, then each pair's p0 and p1; the sum stays
            # lane-partial until finalization. Moving the history product can change
            # ptxas's multiply/add contraction and the recurrent FP32 sum.
            total = zero if cutlass.const_expr(is_first_kv_tile) else row_sum[row_half] * old_scale
            probabilities = RegTile(cute.math.exp2(exponents, fastmath=True), size=self.qk_row_slots)
            for k_frag in cutlass.range_constexpr(self.qk_row_slots // 2):
                p0, p1 = probabilities[2 * k_frag], probabilities[2 * k_frag + 1]
                valid0, valid1 = validity[k_frag]
                if not valid0:
                    p0 = p_zero
                if not valid1:
                    p1 = p_zero
                total = total + p0 + p1
                p_pack_off = k_frag * 4 + row_half * 2
                if cutlass.const_expr(pack_p):
                    # One packed RS word, in the consumed score slot of p0.
                    s_regs[p_pack_off] = fp32_to_fp16(p0, p1, dtype=self.storage_dtype).bitcast(cutlass.Float32)
                else:
                    # FP32 P back into its own two score slots; pack_probability_words packs them after wait_group(0).
                    s_regs[p_pack_off] = p0
                    s_regs[p_pack_off + 1] = p1
            row_sum[row_half] = total

        return s_regs

    @cute.jit
    def compute_one_kv_tile(
        self,
        basic_params: SimpleNamespace,
        mma_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        s_regs: cutlass.Array,
        kv_step: cutlass.Int32,
        kv_full_state,
        active_masks: cutlass.Constexpr,
        is_first_kv_tile: cutlass.Constexpr,
    ):
        """Run one compute warpgroup's KV step: QK, online softmax, the O correction, RS PV.

        ``basic_params`` binds work/lane and the barriers; ``mma_params`` the operand
        descriptors (16-byte units, stage 0 for K and V) and the O Array; ``softmax_params``
        the row state and scale guards. The step writes ``s_regs`` (scores, then P), O and
        row state, and releases its K and V stage after the WGMMA that read it has
        completed (every MMA helper here waits for its group).

        :return: ``kv_full_state`` advanced past this stage.
        """
        output = mma_params.o_regs
        bars, work = basic_params.bars, basic_params.work
        stage = kv_full_state.idx
        kv_seq_idx = (work.kv_right - 1 - kv_step) * self.KV_TILE
        # This step's ring stage: the K and V descriptors move by whole stages.
        tile = SimpleNamespace(
            q_desc=mma_params.q_desc,
            k_desc=mma_params.k_desc + stage * self.k_stage_units,
            v_desc=mma_params.v_desc + stage * self.v_stage_units,
            o_regs=output,
        )
        bars.mb_tma_k_full[stage].wait(kv_full_state.phase)
        mma_qk(
            tile,
            s_regs,
            ab_dtype=self.storage_dtype,
            c_slots=self.qk_row_slots * 2,
            k_steps=self.qk_k_steps,
            q_slab_rows=self.Q_TILE,
            k_slab_rows=self.KV_TILE,
        )
        prims.bar_warp_sync(cute.arch.FULL_MASK)
        if prims.elect_sync():
            bars.mb_tma_k_empty[stage].arrive()
        bias_phase = self.bias_phase(kv_full_state, 0) if cutlass.const_expr(self.has_bias) else None
        self.softmax_order(basic_params, False)
        self.online_softmax(
            basic_params,
            softmax_params,
            s_regs,
            kv_seq_idx,
            active_masks=active_masks,
            is_first_kv_tile=is_first_kv_tile,
            pack_p=not self.fp8,
            bias_phase=bias_phase,
        )
        self.softmax_order(basic_params, True)
        if cutlass.const_expr(self.fp8):
            probability_words = self.fp8_probability_words(s_regs)
        else:
            # RS operand order: word 2*k_frag+row_half is score slot 4*k_frag+2*row_half.
            probability_words = cutlass.Vector.from_elements([s_regs[2 * word] for word in range(self.qk_row_slots)], cutlass.Float32).bitcast(cutlass.Uint32)
        # Loaded here, not inside the correction branch below: sinking it past
        # mbarrier_try_wait_parity would move the load.
        alpha = softmax_params.alpha.load(0, 2)
        # Probe this V generation once, correct O while V may still land, and wait only on a
        # miss. The probe cannot outlive the generation: this warpgroup has not released the
        # stage, and kv_full_state advances only after the fallback.
        v_ready = prims.mbarrier_try_wait_parity(bars.mb_tma_v_full[stage].smem_ptr, kv_full_state.phase, time_limit=1)
        if cutlass.const_expr(not is_first_kv_tile):
            rescale_output(output, alpha)
        if not v_ready:
            bars.mb_tma_v_full[stage].wait(kv_full_state.phase)
        if cutlass.const_expr(self.dense_kv_lengths and is_first_kv_tile):
            self.sanitize_v_tail(basic_params, stage)
        mma_pv(tile, probability_words, is_first_kv_tile, ab_dtype=self.storage_dtype, k_steps=self.pv_k_steps, v_slab_units=self.HEAD_V * 8)
        prims.bar_warp_sync(cute.arch.FULL_MASK)
        if prims.elect_sync():
            bars.mb_tma_v_empty[stage].arrive()
        return advance(kv_full_state, self.KV_STAGES)

    @cute.jit
    def online_softmax_bi(
        self,
        basic_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        s_regs: cutlass.Array,
        kv_seq_idx: cutlass.Int32,
        active_masks: cutlass.Constexpr,
        is_first_kv_tile: cutlass.Constexpr,
    ):
        """The batch-invariant softmax of one 128-key load: two class tile steps (``bi_class.tile_step``), the upper
        64 keys (fragments 8..15) first, as the three-WG body's reverse walk visits them. Each lane holds keys
        ``8j + 2q + e`` of a 64-key half at fragment ``j`` of that half, the three-WG tile's slot order. The upper step's
        factor goes to ``alpha_hi``, the lower one's to ``alpha``; P is packed into the consumed score slots.
        """
        work, local_tid = basic_params.work, basic_params.local_tid
        row_anchor, row_sum = softmax_params.anchor, softmax_params.partial_sum
        c, neg_c = softmax_params.scale_log2, softmax_params.neg_scale_log2
        sentinel, zero = cutlass.Float32(self.anchor_sentinel), cutlass.Float32(0.0)
        p_zero = opaque_f32_zero() if cutlass.const_expr(active_masks != MASK_NONE) else zero
        for row_half in cutlass.range_constexpr(2):
            row_live = cutlass.Boolean(True)
            column_mask = cutlass.Uint32(0xFFFFFFFF)
            if cutlass.const_expr(active_masks != MASK_NONE):
                q_token = basic_params.row_base + owned_row(local_tid, row_half)
                if cutlass.const_expr(not self.q_rows_full):
                    row_live = q_token < work.q_len
                diagonal = q_token + work.kv_len - work.q_len if cutlass.const_expr(self.bottom_right) else q_token
                column_base = kv_seq_idx + 2 * (local_tid % 4)
                if cutlass.const_expr(active_masks & MASK_PADDED):
                    column_mask = score_prefix_mask_128(work.kv_len, column_base)
                if cutlass.const_expr(active_masks & MASK_CAUSAL):
                    column_mask = column_mask & score_prefix_mask_128(diagonal, column_base, inclusive=True)
            column_mask = column_mask if row_live else cutlass.Uint32(0)
            for half in cutlass.range_constexpr(2):
                frag0 = 8 * (1 - half)
                scores, validity = [], []
                for k in cutlass.range_constexpr(8):
                    k_frag = frag0 + k
                    s0, s1 = s_regs[k_frag * 4 + row_half * 2], s_regs[k_frag * 4 + row_half * 2 + 1]
                    valid0 = cutlass.Boolean(column_mask & cutlass.Uint32(1 << (2 * k_frag)))
                    valid1 = cutlass.Boolean(column_mask & cutlass.Uint32(1 << (2 * k_frag + 1)))
                    validity.append((valid0, valid1))
                    if not valid0:
                        s0 = sentinel
                    if not valid1:
                        s1 = sentinel
                    scores += [s0, s1]
                current, factor, new_l, probabilities = bi_class.tile_step(
                    scores, validity, row_anchor[row_half], row_sum[row_half], c, neg_c, p_zero, is_first=is_first_kv_tile and half == 0
                )
                row_anchor[row_half] = current
                row_sum[row_half] = new_l
                if cutlass.const_expr(half == 0):
                    softmax_params.alpha_hi[row_half] = factor
                else:
                    softmax_params.alpha[row_half] = factor
                for k in cutlass.range_constexpr(8):
                    p_pack = fp32_to_fp16(probabilities[2 * k], probabilities[2 * k + 1], dtype=self.storage_dtype).bitcast(cutlass.Float32)
                    s_regs[(frag0 + k) * 4 + row_half * 2] = p_pack
        return s_regs

    @cute.jit
    def compute_one_kv_tile_bi(
        self,
        basic_params: SimpleNamespace,
        mma_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        s_regs: cutlass.Array,
        kv_step: cutlass.Int32,
        kv_full_state,
        bi_state,
        active_masks: cutlass.Constexpr,
        is_first_kv_tile: cutlass.Constexpr,
    ):
        """The batch-invariant KV step: QK over the 128-key load, the two class tile steps, then per half (upper first)
        ``O *= alpha`` and its four PV steps, keys ascending; at an absolute chunk end the chunk merges into ``bi_state``."""
        output = mma_params.o_regs
        bars, work = basic_params.bars, basic_params.work
        stage = kv_full_state.idx
        tile_index = work.kv_right - 1 - kv_step
        kv_seq_idx = tile_index * self.KV_TILE
        tile = SimpleNamespace(
            q_desc=mma_params.q_desc,
            k_desc=mma_params.k_desc + stage * self.k_stage_units,
            v_desc=mma_params.v_desc + stage * self.v_stage_units,
            o_regs=output,
        )
        bars.mb_tma_k_full[stage].wait(kv_full_state.phase)
        mma_qk(
            tile,
            s_regs,
            ab_dtype=self.storage_dtype,
            c_slots=self.qk_row_slots * 2,
            k_steps=self.qk_k_steps,
            q_slab_rows=self.Q_TILE,
            k_slab_rows=self.KV_TILE,
        )
        prims.bar_warp_sync(cute.arch.FULL_MASK)
        if prims.elect_sync():
            bars.mb_tma_k_empty[stage].arrive()
        self.online_softmax_bi(basic_params, softmax_params, s_regs, kv_seq_idx, active_masks=active_masks, is_first_kv_tile=is_first_kv_tile)
        words = cutlass.Vector.from_elements([s_regs[2 * word] for word in range(self.qk_row_slots)], cutlass.Float32).bitcast(cutlass.Uint32)
        bars.mb_tma_v_full[stage].wait(kv_full_state.phase)
        upper = SimpleNamespace(q_desc=tile.q_desc, k_desc=tile.k_desc, v_desc=tile.v_desc + 128 * 4, o_regs=output)
        if cutlass.const_expr(not is_first_kv_tile):
            rescale_output(output, softmax_params.alpha_hi.load(0, 2))
        mma_pv(upper, words[16:32], is_first_kv_tile, ab_dtype=self.storage_dtype, k_steps=4)
        rescale_output(output, softmax_params.alpha.load(0, 2))
        mma_pv(tile, words[0:16], False, ab_dtype=self.storage_dtype, k_steps=4)
        prims.bar_warp_sync(cute.arch.FULL_MASK)
        if prims.elect_sync():
            bars.mb_tma_v_empty[stage].arrive()
        if (tile_index % self.bi_chunk_tiles == 0) | (kv_step == work.iterations - 1):
            self.bi_merge_chunk(softmax_params, bi_state.m, bi_state.l, bi_state.o, bi_state.factors, output)
        return advance(kv_full_state, self.KV_STAGES)

    @cute.jit
    def bi_merge_chunk(self, softmax_params, merged_m, merged_l, merged_o, factors, output):
        """Fold the finished chunk (``anchor``, ``partial_sum``, ``output``) into the merged state with the class's
        ``merge``, then restart the chunk at ``(-inf, 0, +0)``. C slots repeat [row0, row0, row1, row1]."""
        c, neg_c = softmax_params.scale_log2, softmax_params.neg_scale_log2
        for row_half in cutlass.range_constexpr(2):
            top, new_l, a1, a2 = bi_class.merge(
                merged_m[row_half], merged_l[row_half], softmax_params.anchor[row_half], softmax_params.partial_sum[row_half], c, neg_c
            )
            merged_m[row_half] = top
            merged_l[row_half] = new_l
            factors[row_half] = a1
            factors[2 + row_half] = a2
            softmax_params.anchor[row_half] = cutlass.Float32(self.anchor_sentinel)
            softmax_params.partial_sum[row_half] = cutlass.Float32(0.0)
        for i in cutlass.range_constexpr(self.o_fragment_slots):
            row_half = (i // 2) % 2
            merged_o[i] = fp_rn.fma(output[i], factors[2 + row_half], fp_rn.mul(merged_o[i], factors[row_half]))
            output[i] = cutlass.Float32(0.0)

    @cute.jit
    def sanitize_v_tail(self, basic_params, stage):
        """Clear unread V rows after TMA completes, before either compute group uses PV.

        P=0 cannot suppress NaN padding. Both compute warpgroups clear disjoint
        16-byte chunks of the shared V tile, then fence and rendezvous.
        Only the first reverse-walk tile can overlap the runtime KV tail.
        """
        work = basic_params.work
        row_lo = work.kv_len - (work.kv_right - 1) * self.KV_TILE
        # FP8: the ring holds V^T; the transposer cleared the raw tail (clear_raw_v_tail).
        if cutlass.const_expr(self.fp8):
            row_lo = cutlass.Int32(self.KV_TILE)
        if row_lo < self.KV_TILE:
            region = basic_params.sV[stage].base
            tid = cute.arch.thread_idx()[0] - cute.arch.THREADS_PER_WARPGROUP
            participants = 2 * cute.arch.THREADS_PER_WARPGROUP
            zero = cutlass.Vector.from_elements(tuple(self.storage_dtype(0.0) for _ in range(8)), self.storage_dtype)
            for step in cutlass.range_constexpr(self.v_tile_elems // (8 * participants)):
                index = step * participants + tid
                row = (index // 8) % self.KV_TILE
                if row >= row_lo:
                    # SW128 permutes chunks within a row; clearing whole rows
                    # needs no XOR. Each 64-column slab has KV_TILE * 64 elements.
                    offset = (index // (self.KV_TILE * 8)) * self.KV_TILE * 64 + row * 64 + (index % 8) * 8
                    (region.data_ptr() + offset).store(zero, alignment=16)
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
            warpgroup_barrier_sync(self.bar_v_tail, participants)

    @cute.jit
    def pack_probability_words(self, s_regs: cutlass.Array, p_words: cutlass.Array):
        """Pack the FP32 P that ``online_softmax(pack_p=False)`` left in ``s_regs`` into the 32 RS words.

        Word ``2*k_frag + row_half`` packs score slots ``4*k_frag + 2*row_half + {0, 1}``: the order
        ``compute_one_kv_tile`` gathers from the in-place pack, so the words are v1's bit for bit. The caller
        runs this only after ``wait_group(0)``: until then ``p_words`` is the A operand of the PV group in flight.
        """
        if cutlass.const_expr(self.fp8):
            p_words.store(self.fp8_probability_words(s_regs).bitcast(cutlass.Float32))
        else:
            for k_frag in cutlass.range_constexpr(self.qk_row_slots // 2):
                for row_half in cutlass.range_constexpr(2):
                    slot = k_frag * 4 + row_half * 2
                    p_words[2 * k_frag + row_half] = fp32_to_fp16(s_regs[slot], s_regs[slot + 1], dtype=self.storage_dtype).bitcast(cutlass.Float32)

    @cute.jit
    def fp8_probability_words(self, s_regs: cutlass.Array):
        """FP8 Q/K/V: the 16 E4M3 RS words of the FP32 P (already carrying the 2^8 cast bias) in ``s_regs``: word
        ``4 * c + 2 * h + r`` of k32 step ``c`` packs slots ``fp8_p_word_slots``, so its A columns hold the keys V^T
        stores there (``transpose_fp8_unit``)."""
        slots = fp8_p_word_slots(self.pv_k_steps)
        words = []
        for group in cutlass.range_constexpr(self.p_words // 4):
            values = [s_regs[slot] for word in slots[4 * group : 4 * group + 4] for slot in word]
            words += list(fp32_to_fp8_pack(values, dtype=cutlass.Float8E4M3FN).to_elements())
        return cutlass.Vector.from_elements(words, cutlass.Int32).bitcast(cutlass.Uint32)

    @cute.jit
    def softmax_order(self, basic_params, after: cutlass.Constexpr):
        """softmax_rendezvous: one barrier a KV tile that WG0 takes before its softmax and WG1 after its own, so WG0's
        softmax starts as WG1's ends and the two never contend for MUFU at once. Both warpgroups walk the same tiles,
        so each phase of the barrier has one arrival set from each."""
        if cutlass.const_expr(self.softmax_rendezvous):
            if basic_params.w == (1 if after else 0):
                warpgroup_barrier_sync(self.bar_softmax_order, 2 * cute.arch.THREADS_PER_WARPGROUP)

    @cute.jit
    def overlap_first_tile(self, basic_params, mma_params, softmax_params, s_regs, p_words, k_state, release_q: cutlass.Constexpr = False):
        """INTRA_WG_OVERLAP prologue, KV tile 0: QK(0) waited, its softmax, P(0) packed; no PV yet.

        Tile 0 is masked (MASK_PADDED plus the graph's mask) and has no history, as in v1; its softmax sets
        alpha to 1, which the first step (or the drain) applies to the zero O. PV(0) then accumulates onto
        that +0 where v1 overwrites O on its first k-step: the same O, except that a -0 sum becomes +0
        (``torch.equal`` counts the two as equal). ``release_q`` (persistent): when the item has one KV tile,
        QK(0) was its last QK, so Q is released with K(0).

        :return: ``k_state`` advanced to tile 1; tile 0's state stays the caller's ``v_state``.
        """
        bars, work = basic_params.bars, basic_params.work
        stage = k_state.idx
        kv_seq_idx = (work.kv_right - 1) * self.KV_TILE
        qk_tile = SimpleNamespace(q_desc=mma_params.q_desc, k_desc=mma_params.k_desc + stage * self.k_stage_units)
        bars.mb_tma_k_full[stage].wait(k_state.phase)
        if cutlass.const_expr(self.alternate_mma):
            prims.barrier_cta_sync(self.bar_mma_base + basic_params.w, thread_count=2 * cute.arch.THREADS_PER_WARPGROUP)
        mma_qk(
            qk_tile,
            s_regs,
            ab_dtype=self.storage_dtype,
            c_slots=self.qk_row_slots * 2,
            k_steps=self.qk_k_steps,
            q_slab_rows=self.Q_TILE,
            k_slab_rows=self.KV_TILE,
            wg_wait=-1 if cutlass.const_expr(self.alternate_mma) else 0,
        )
        if cutlass.const_expr(self.alternate_mma):
            prims.barrier_cta_arrive(self.bar_mma_base + 1 - basic_params.w, 2 * cute.arch.THREADS_PER_WARPGROUP)
            prims.wgmma_wait_group_sync_aligned(0)
        prims.bar_warp_sync(cute.arch.FULL_MASK)
        if prims.elect_sync():
            bars.mb_tma_k_empty[stage].arrive()
            if cutlass.const_expr(release_q):
                if work.iterations == 1:
                    bars.mb_tma_q_empty.arrive()
        bias_phase = self.bias_phase(k_state, 0) if cutlass.const_expr(self.has_bias) else None
        self.softmax_order(basic_params, False)
        self.online_softmax(
            basic_params,
            softmax_params,
            s_regs,
            kv_seq_idx,
            active_masks=self.mask_flags | MASK_PADDED,
            is_first_kv_tile=True,
            pack_p=False,
            bias_phase=bias_phase,
        )
        self.softmax_order(basic_params, True)
        self.pack_probability_words(s_regs, p_words)
        return advance(k_state, self.KV_STAGES)

    @cute.jit
    def overlap_kv_step(
        self,
        basic_params: SimpleNamespace,
        mma_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        s_regs: cutlass.Array,
        p_words: cutlass.Array,
        kv_step: cutlass.Int32,
        k_state,
        v_state,
        active_masks: cutlass.Constexpr,
        release_q: cutlass.Constexpr = False,
    ):
        """INTRA_WG_OVERLAP step t = ``kv_step`` >= 1: QK(t) and PV(t-1) in flight together.

        Issue QK(t) into ``s_regs``, correct O by alpha(t-1) while it runs, and issue PV(t-1) from
        ``p_words`` (P(t-1)); ``wait_group(1)`` retires QK(t), so K(t) is released while PV(t-1) still
        runs; tile t's softmax writes only ``s_regs`` and the row state; ``wait_group(0)`` retires PV(t-1),
        V(t-1) is released and P(t) is packed over P(t-1)'s words for the next step (or the drain).
        ``active_masks`` is tile t's: a step runs in the phase of the tile whose softmax it runs.

        In flight, nothing may touch: ``s_regs`` from the QK issue to ``wait_group(1)``; ``output`` and
        ``p_words`` from the PV issue to ``wait_group(0)`` (a write there serializes every WGMMA, ptxas C7513).
        ``release_q`` (persistent): at t = iterations - 1, QK(t) was the item's last QK, so Q is released with
        K(t).

        :return: ``(k_state, v_state)`` for step t + 1: tile t + 1's state, then tile t's.
        """
        output = mma_params.o_regs
        bars, work = basic_params.bars, basic_params.work
        k_stage, v_stage = k_state.idx, v_state.idx
        kv_seq_idx = (work.kv_right - 1 - kv_step) * self.KV_TILE
        qk_tile = SimpleNamespace(q_desc=mma_params.q_desc, k_desc=mma_params.k_desc + k_stage * self.k_stage_units)
        pv_tile = SimpleNamespace(v_desc=mma_params.v_desc + v_stage * self.v_stage_units, o_regs=output)
        # P(t-1) in RS word order (word 2*k_frag+row_half), read before anything is issued.
        probability_words = p_words.load(0, self.p_words).bitcast(cutlass.Uint32)
        bars.mb_tma_k_full[k_stage].wait(k_state.phase)
        if cutlass.const_expr(self.alternate_mma):
            prims.barrier_cta_sync(self.bar_mma_base + basic_params.w, thread_count=2 * cute.arch.THREADS_PER_WARPGROUP)
        mma_qk(
            qk_tile,
            s_regs,
            ab_dtype=self.storage_dtype,
            c_slots=self.qk_row_slots * 2,
            k_steps=self.qk_k_steps,
            q_slab_rows=self.Q_TILE,
            k_slab_rows=self.KV_TILE,
            wg_wait=-1,
        )
        # O *= alpha(t-1) while QK(t) runs. O is not in flight here (PV(t-2) retired at the previous
        # step's wait_group(0)), and mma_pv's fence orders these writes before PV(t-1) reads them.
        rescale_output(output, softmax_params.alpha.load(0, 2))
        bars.mb_tma_v_full[v_stage].wait(v_state.phase)
        if cutlass.const_expr(self.dense_kv_lengths):
            if kv_step == 1:
                self.sanitize_v_tail(basic_params, v_stage)
        # Every PV accumulates: O starts at zero (compute_warp_group), so PV(0) needs no first form.
        mma_pv(pv_tile, probability_words, False, ab_dtype=self.storage_dtype, k_steps=self.pv_k_steps, v_slab_units=self.HEAD_V * 8, wg_wait=-1)
        # QK(t) has retired (groups complete in commit order); PV(t-1) may still run.
        if cutlass.const_expr(self.alternate_mma):
            prims.barrier_cta_arrive(self.bar_mma_base + 1 - basic_params.w, 2 * cute.arch.THREADS_PER_WARPGROUP)
        prims.wgmma_wait_group_sync_aligned(1)
        prims.bar_warp_sync(cute.arch.FULL_MASK)
        if prims.elect_sync():
            bars.mb_tma_k_empty[k_stage].arrive()
            if cutlass.const_expr(release_q):
                if kv_step == work.iterations - 1:
                    bars.mb_tma_q_empty.arrive()
        bias_phase = self.bias_phase(k_state, 0) if cutlass.const_expr(self.has_bias) else None
        self.softmax_order(basic_params, False)
        self.online_softmax(
            basic_params, softmax_params, s_regs, kv_seq_idx, active_masks=active_masks, is_first_kv_tile=False, pack_p=False, bias_phase=bias_phase
        )
        self.softmax_order(basic_params, True)
        # PV(t-1) has retired: O, P(t-1) and V(t-1) are free.
        prims.wgmma_wait_group_sync_aligned(0)
        prims.bar_warp_sync(cute.arch.FULL_MASK)
        if prims.elect_sync():
            bars.mb_tma_v_empty[v_stage].arrive()
        self.pack_probability_words(s_regs, p_words)
        return advance(k_state, self.KV_STAGES), k_state

    @cute.jit
    def overlap_drain(self, basic_params, mma_params, softmax_params, p_words, v_state):
        """INTRA_WG_OVERLAP drain: O *= alpha(last), then PV(last) from P(last), waited, and V(last) released."""
        bars = basic_params.bars
        stage = v_state.idx
        pv_tile = SimpleNamespace(v_desc=mma_params.v_desc + stage * self.v_stage_units, o_regs=mma_params.o_regs)
        probability_words = p_words.load(0, self.p_words).bitcast(cutlass.Uint32)
        rescale_output(pv_tile.o_regs, softmax_params.alpha.load(0, 2))
        bars.mb_tma_v_full[stage].wait(v_state.phase)
        if cutlass.const_expr(self.dense_kv_lengths):
            if basic_params.work.iterations == 1:
                self.sanitize_v_tail(basic_params, stage)
        mma_pv(pv_tile, probability_words, False, ab_dtype=self.storage_dtype, k_steps=self.pv_k_steps, v_slab_units=self.HEAD_V * 8)
        prims.bar_warp_sync(cute.arch.FULL_MASK)
        if prims.elect_sync():
            bars.mb_tma_v_empty[stage].arrive()

    @cute.jit
    def epilogue(
        self, bars, work, tma_o_desc, sO, output, row_sum_inv, local_tid, w, row_base, persistent: cutlass.Constexpr = False, o_slot=None, o_batch_smem=None
    ):
        """Normalize, stage and store compute warpgroup ``w``'s 64 O rows.

        All 128 threads of the warpgroup call this after its last PV, if any, has
        completed. ``stmatrix`` stages
        the rows into the warpgroup's own O half, and named barrier ``bar_o_stage_base + w``
        orders that staging before warp 0's elected lane issues the TMA store. A
        warpgroup whose rows all lie past ``q_output_limit`` stores nothing.

        With separate O storage a persistent CTA defers the store wait to the next staging or CTA exit.
        When O shares Q or V, the storing warp must wait before releasing the shared storage.
        """
        if cutlass.const_expr(self.bi):
            # The class's epilogue: O * inv (* o_scale, the V descale) + 0, each rounded.
            for i in cutlass.range_constexpr(self.o_fragment_slots):
                o_val = fp_rn.mul(output[i], row_sum_inv[(i // 2) % 2])
                if cutlass.const_expr(self.o_scale):
                    o_val = fp_rn.mul(o_val, work.o_scale)
                output[i] = fp_rn.add(o_val, cutlass.Float32(0.0))
        elif cutlass.const_expr(self.fp8):
            # O = PV * inv * (descale_v * scale_s * descale_s / 2^P_CAST_LOG2), then amax over live rows, then scale_o.
            gain = work.fp8.o_gain
            factors = cutlass.Vector.from_elements((row_sum_inv[0] * gain, row_sum_inv[1] * gain), cutlass.Float32)
            rescale_output(output, factors)
            if cutlass.const_expr(work.fp8.amax_o is not None):
                self.reduce_amax_o(output, work, local_tid, row_base)
            if cutlass.const_expr(work.fp8.scale_o is not None):
                rescale_output(output, cutlass.Vector.from_elements((work.fp8.scale_o, work.fp8.scale_o), cutlass.Float32))
        else:
            rescale_output(output, row_sum_inv)
        if cutlass.const_expr(not persistent or (self.thd_varlen and not self.o_in_q and not self.o_in_v)):
            # With separate O, only nonempty persistent items release Q in the KV loop.
            release = work.iterations == 0 if cutlass.const_expr(persistent) else work.iterations > 0
            if release:
                prims.bar_warp_sync(cute.arch.FULL_MASK)
                if prims.elect_sync():
                    bars.mb_tma_q_empty.arrive()
        # The O box lands rows in the Q box's order, so each fragment row is its O row.
        words = None
        if cutlass.const_expr(self.out_dtype.width != 8):
            words = output.load(0, self.o_fragment_slots).to(self.out_dtype).bitcast(cutlass.Uint32)
        if cutlass.const_expr(persistent and self.o_in_v):
            warpgroup_barrier_sync(self.bar_v_tail, 2 * cute.arch.THREADS_PER_WARPGROUP)
        if cutlass.const_expr(persistent):
            if cutlass.const_expr(not self.o_in_q and not self.o_in_v):
                # The previous item's O store from this half must finish READING sO before stmatrix overwrites it. Every lane
                # of warp 0 waits: a bulk group belongs to the lane that committed it (elect_sync's lane is implementation-
                # defined) and a lane without one returns at once. Not under the row guard below: this item may store nothing
                # while the previous one did, and stmatrix always writes. The barrier holds warps 1 to 3 until the wait returns.
                if local_tid < cute.arch.WARP_SIZE:
                    tma_store_wait(0)
                if w == 0:
                    warpgroup_barrier_sync(self.bar_o_stage_base, cute.arch.THREADS_PER_WARPGROUP)
                else:
                    warpgroup_barrier_sync(self.bar_o_stage_base + 1, cute.arch.THREADS_PER_WARPGROUP)
        if cutlass.const_expr(self.out_dtype.width == 8):
            self.store_fp8_fragment(output, sO.base.subview(w * self.o_half_offset), local_tid, sO.tma_subtile_stride_elems * self.out_dtype.bytes)
        else:
            store_fragment(words, sO.base.subview(w * self.o_half_offset), local_tid, slab_elems=sO.tma_subtile_stride_elems)
        prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
        # All four staging warps finish before warp 0 issues the TMA store. The branch is
        # warpgroup-uniform, and each arm names its barrier id at compile time.
        if w == 0:
            warpgroup_barrier_sync(self.bar_o_stage_base, cute.arch.THREADS_PER_WARPGROUP)
        else:
            warpgroup_barrier_sync(self.bar_o_stage_base + 1, cute.arch.THREADS_PER_WARPGROUP)
        dedup_o = self.thd_origins is not None and persistent and self.HEAD_V <= 128
        if local_tid < cute.arch.WARP_SIZE:
            if row_base < work.q_output_limit:
                if local_tid == 0 if cutlass.const_expr(dedup_o) else prims.elect_sync():
                    if cutlass.const_expr(dedup_o):
                        if cutlass.Int32(o_batch_smem[w]) != work.batch:
                            prims.fence_proxy_acquire(prims.MemScope.GPU, work.o_desc_ptr, 128, from_proxy=prims.Proxy.GENERIC, to_proxy=prims.Proxy.TENSORMAP)
                            o_batch_smem[w] = work.batch
                    o_box = self.tma_slice(tma_o_desc, work.head, row_base, work.batch, self.tma_orders[3], desc_ptr=work.o_desc_ptr)
                    tma_store_tile(sO.shifted(w * self.o_half_offset), o_box, acquire=not dedup_o)
                    tma_store_commit()
                    if cutlass.const_expr(not persistent):
                        tma_store_wait(0)
        if cutlass.const_expr(persistent and self.o_in_v or persistent and self.o_in_q):
            # Shared O storage: the next item's TMA load overwrites sQ or sV, so wait for the store read before releasing.
            if local_tid < cute.arch.WARP_SIZE:
                tma_store_wait(0)
            prims.bar_warp_sync(cute.arch.FULL_MASK)
            if prims.elect_sync():
                if cutlass.const_expr(self.o_in_q):
                    bars.mb_tma_q_empty.arrive()
                else:
                    bars.mb_o_empty[o_slot].arrive()

    @cute.jit
    def store_fp8_fragment(self, output, region, local_tid, slab_bytes: cutlass.Constexpr[int]):
        """Stage one compute warpgroup's FP8 O fragment into its 64-row SW128 slabs, one per 128 columns,
        ``slab_bytes`` apart: each C pair (two adjacent columns) is one 2-byte store at
        ``slab * slab_bytes + row * 128 + ((c // 16) ^ (row % 8)) * 16 + c % 16`` with ``c = col % 128``."""
        base = cutlass.Int32(region.data_ptr().toint(cutlass.Uint32))
        for i in cutlass.range_constexpr(self.o_fragment_slots // 2):
            row = owned_row(local_tid, i % 2)
            col = 2 * (local_tid % 4) + 8 * (i // 2)
            pair = fp32_to_fp8x2(output[2 * i], output[2 * i + 1], dtype=self.out_dtype)
            c = col % 128
            address = base + (col // 128) * slab_bytes + row * 128 + (((c // 16) ^ (row % 8)) * 16) + c % 16
            cute.make_ptr(cutlass.Uint16, address, cutlass.AddressSpace.smem, assumed_align=2).store(pair)

    @cute.jit
    def reduce_amax_o(self, output, work, local_tid, row_base):
        """FP8 Q/K/V: fold this thread's |O| over its live rows (before scale_o) into the graph's amax_O: a warp
        reduction, then one atomic max per warp on the FP32 bits (non-negative floats order as integers)."""
        amax = cutlass.Float32(0.0)
        for row_half in cutlass.range_constexpr(2):
            live = row_base + owned_row(local_tid, row_half) < work.q_output_limit
            half = cutlass.Float32(0.0)
            for i in cutlass.range_constexpr(self.o_fragment_slots):
                if cutlass.const_expr((i // 2) % 2 == row_half):
                    half = cute.arch.fmax(half, cute.math.abs(output[i]))
            if live:
                amax = cute.arch.fmax(amax, half)
        for offset in cutlass.range_constexpr(5):
            amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << offset))
        if cute.arch.lane_idx() == 0:
            target = Pointer(work.fp8.amax_o.iterator.raw_ptr(), dtype=cutlass.Int32)
            prims.atomicrmw(prims.AtomicOp.MAX, target, amax.bitcast(cutlass.Int32))

    @cute.jit
    def compute_warp_group(self, tma_o_desc, lse, scale, sQ, sK, sV, sO, bars, work, w, bias=None, score_max=None):
        """Run compute warpgroup ``w`` (0 for WG1, 1 for WG2) on query rows ``64*w ..+63``.

        Both compute warpgroups walk the same KV tiles the same number of times, because
        every K and V EMPTY barrier counts both of them: the bounds are the CTA's 128 rows,
        and rows past ``q_len`` stay in the walk with an empty bitmap. ``bias`` is the kernel's
        bias bundle (has_bias), None otherwise.
        """
        # The compute warpgroups start at threads 128 and 256, so every helper's
        # warpgroup-local index is the global one modulo the warpgroup.
        local_tid = cute.arch.thread_idx()[0] % cute.arch.THREADS_PER_WARPGROUP
        row_base = work.q_base + w * self.WG_ROWS
        if work.q_base < work.q_output_limit:
            # One m64n128 score fragment per thread: 64 * 128 / 128 = 64 FP32 C slots, of
            # which 32 consumed slots take the packed RS words.
            qk = cutlass.Array(cutlass.Float32, 2 * self.qk_row_slots, alignment=16)
            output = cutlass.Array(cutlass.Float32, self.o_fragment_slots, alignment=16)
            output.store((0.0,) * self.o_fragment_slots)
            # INTRA_WG_OVERLAP: P(t-1)'s 32 RS words, live while QK(t) overwrites the score slots. An unused
            # Array traces no code, so the v1 loop renders as before.
            p_words = cutlass.Array(cutlass.Float32, self.p_words, alignment=16)
            # This warpgroup's 64 rows start 64*w rows into each 128-row Q slab, a whole number
            # of 8-row SW128 atoms.
            q_desc = wgmma_descriptor(sQ.base.subview(w * self.WG_ROWS * self.swizzle_chunk_elems))
            k_desc = wgmma_descriptor(sK.base)
            if cutlass.const_expr(self.fp8):
                # V^T: K-major, keys contiguous (transpose_v_tiles).
                v_desc = wgmma_descriptor(sV.base)
            else:
                v_desc = wgmma_descriptor(sV.base, mn_major=True, slab_rows=self.KV_TILE)
            # Two-row register pairs: 16-byte alignment for the persistent row state, 8 for
            # every other pair.
            row_sum_inv = cutlass.Array(cutlass.Float32, 2, alignment=8)
            row_sum_inv.store((0.0, 0.0))
            anchor = cutlass.Array(cutlass.Float32, 2, alignment=16)
            sentinel = cutlass.Float32(self.anchor_sentinel)
            anchor.store((sentinel, sentinel))
            partial_sum = cutlass.Array(cutlass.Float32, 2, alignment=16)
            partial_sum.store((0.0, 0.0))
            # The latest softmax's two O-correction factors: v1 reads them in the same tile
            # (compute_one_kv_tile), overlap one tile later (overlap_kv_step, overlap_drain). The
            # first tile writes both halves, so alpha needs no initial store.
            alpha = cutlass.Array(cutlass.Float32, 2, alignment=8)
            # The softmax's natural-unit scale: the host scale, or 1 when a bias makes the scores
            # logits before the softmax sees them.
            softmax_scale = scale
            if cutlass.const_expr(self.has_bias):
                softmax_scale = cutlass.Float32(1.0)
            if cutlass.const_expr(self.fp8):
                # The graph's Q and K descales scale every score, read on device (no host readback).
                softmax_scale = scale * work.fp8.descale_q * work.fp8.descale_k
            scale_log2 = softmax_scale * cutlass.Float32(LOG2_E)
            if cutlass.const_expr(self.bi):
                scale_log2 = fp_rn.mul(softmax_scale, cutlass.Float32(LOG2_E))
            scale_log2_wide = cutlass.Float64(softmax_scale) * cutlass.Float64(LOG2_E)
            wide_uniform, wide_limit = cutlass.Boolean(False), cutlass.Float32(0.0)
            if cutlass.const_expr(self.softmax_mode == SCALE_POSITIVE and not self.has_bias):
                # Launch-uniform: decide the scale-only guard once, in setup. The row limit is
                # the smaller of the FP32 overflow bound and 2**24 / |k|: past |anchor * k| =
                # 2**24 one rounding of anchor * k moves the top exponent by more than 1.
                magnitude = cutlass.Float64(cute.math.abs(scale_log2))
                wide_uniform = magnitude > cutlass.Float64(FLT_MAX_F64)
                limit = cutlass.Float32(cutlass.Float64(FLT_MAX_F64) / magnitude)
                if cutlass.Float64(limit) * magnitude > cutlass.Float64(FLT_MAX_F64):
                    limit = (limit.bitcast(cutlass.Uint32) - cutlass.Uint32(1)).bitcast(cutlass.Float32)
                limit = cute.arch.fmin(limit, cutlass.Float32(cutlass.Float64(2.0**24) / magnitude))
                # Anchors up to 2**126 apart cannot overflow their FP32 difference. A row limit past
                # 2**126 needs |k| below 2**-102, so such a launch takes FP64 exponents on every row,
                # and the per-row test below stays one FP32 compare: no FP64 instruction issues on the
                # narrow path, where it would wait behind the other warpgroup's WGMMA.
                wide_uniform = wide_uniform | (limit > cutlass.Float32(2.0**126))
                wide_limit = limit
            # Natural-log scale for finalization, FP32/FP64 log2 scales for EX2, and the
            # launch-uniform guard terms for the per-row magnitude test. A bias record also
            # carries its warpgroup's bias slot and the QK scale (bias_view).
            softmax_params = SimpleNamespace(
                anchor=anchor,
                partial_sum=partial_sum,
                alpha=alpha,
                scale=softmax_scale,
                scale_log2=scale_log2,
                scale_log2_wide=scale_log2_wide,
                wide_uniform=wide_uniform,
                wide_limit=wide_limit,
                **(dict(bias=self.bias_view(bias, bars, w), qk_scale=scale) if cutlass.const_expr(self.has_bias) else {}),
                # The batch-invariant class's -c and the upper half's correction factor.
                **(dict(neg_scale_log2=-scale_log2, alpha_hi=cutlass.Array(cutlass.Float32, 2, alignment=8)) if cutlass.const_expr(self.bi) else {}),
            )
            bi_state = None
            if cutlass.const_expr(self.bi):
                # The merged row state with its O.
                bi_state = SimpleNamespace(
                    m=cutlass.Array(cutlass.Float32, 2, alignment=8),
                    l=cutlass.Array(cutlass.Float32, 2, alignment=8),
                    o=cutlass.Array(cutlass.Float32, self.o_fragment_slots, alignment=16),
                    factors=cutlass.Array(cutlass.Float32, 4, alignment=16),
                )
                bi_state.m.store((sentinel, sentinel))
                bi_state.l.store((0.0, 0.0))
                bi_state.o.store((0.0,) * self.o_fragment_slots)
            row_lse = cutlass.Array(cutlass.Float32, 2, alignment=8)
            row_lse.store((-cutlass.Float32.inf, -cutlass.Float32.inf))
            row_sum_inv_values, row_lse_values = row_sum_inv.load(0, 2), row_lse.load(0, 2)
            if work.iterations > 0:
                # Stable references for this unit; mutable contents keep their owners. Keep
                # the context inside this arm, away from control-flow joins.
                basic_params = SimpleNamespace(bars=bars, local_tid=local_tid, work=work, row_base=row_base, sV=sV, w=w)
                mma_params = SimpleNamespace(o_regs=output, q_desc=q_desc, k_desc=k_desc, v_desc=v_desc)
                # Reverse KV traversal: first tile, right boundary, interior, left boundary.
                # FULL waits start at phase 0.
                kv_full_state = PipelineState.start(phase=0)
                # Q FULL completes once per CTA (one work tile), so its one wait reads phase 0.
                bars.mb_tma_q_full.wait(cutlass.Int32(0))
                # Overlap: V trails K by one tile (PV(t-1) runs with QK(t)); v_state is tile 0's here.
                v_state = kv_full_state
                if cutlass.const_expr(self.intra_wg_overlap):
                    kv_full_state = self.overlap_first_tile(basic_params, mma_params, softmax_params, qk, p_words, kv_full_state)
                elif cutlass.const_expr(self.bi):
                    kv_full_state = self.compute_one_kv_tile_bi(
                        basic_params,
                        mma_params,
                        softmax_params,
                        qk,
                        cutlass.Int32(0),
                        kv_full_state,
                        bi_state,
                        active_masks=self.mask_flags | MASK_PADDED,
                        is_first_kv_tile=True,
                    )
                else:
                    # Phase 1: the first tile and the right boundary, both possibly masked.
                    kv_full_state = self.compute_one_kv_tile(
                        basic_params,
                        mma_params,
                        softmax_params,
                        qk,
                        cutlass.Int32(0),
                        kv_full_state,
                        active_masks=self.mask_flags | MASK_PADDED,
                        is_first_kv_tile=True,
                    )
                # Reverse-step endpoints: boundary, fully valid interior, boundary. An
                # interior tile needs every score in it valid for all 128 rows of the CTA, so
                # an incomplete Q tile keeps every element predicate.
                right = cute.math.max(cutlass.Int32(0), work.kv_right)
                left = right - work.iterations
                diagonal = work.kv_len - work.q_len if cutlass.const_expr(self.bottom_right) else cutlass.Int32(0)
                hi = cute.math.min(right, work.kv_len // self.KV_TILE)
                if cutlass.const_expr(self.mask_flags & MASK_CAUSAL):
                    # The last key must be <= the earliest row's inclusive upper bound.
                    full_columns = cute.math.max(cutlass.Int32(0), work.q_base + diagonal + 1)
                    hi = cute.math.min(hi, full_columns // self.KV_TILE)
                hi = cute.math.max(left, hi)
                lo = cute.math.min(left, hi)
                if cutlass.const_expr(not self.q_rows_full):
                    if work.q_base + self.Q_TILE > work.q_len:
                        lo = hi
                masked_end = cute.math.min(work.iterations, cute.math.max(cutlass.Int32(1), right - hi))
                unmasked_end = cute.math.min(work.iterations, cute.math.max(masked_end, right - lo))
                if cutlass.const_expr(self.intra_wg_overlap):
                    # Step t issues QK(t) with PV(t-1) and runs tile t's softmax, so the three phases keep
                    # v1's bounds over t; the drain issues the last PV.
                    for kv_step in cutlass.range(1, masked_end, unroll=1):
                        kv_full_state, v_state = self.overlap_kv_step(
                            basic_params, mma_params, softmax_params, qk, p_words, kv_step, kv_full_state, v_state, active_masks=self.mask_flags | MASK_PADDED
                        )
                    # Phase 2: remaining fully unmasked iterations.
                    for kv_step in cutlass.range(masked_end, unmasked_end, unroll=1):
                        kv_full_state, v_state = self.overlap_kv_step(
                            basic_params, mma_params, softmax_params, qk, p_words, kv_step, kv_full_state, v_state, active_masks=MASK_NONE
                        )
                    # Phase 3: the left boundary, or every remaining tile when the Q tile is incomplete.
                    for kv_step in cutlass.range(unmasked_end, work.iterations, unroll=1):
                        kv_full_state, v_state = self.overlap_kv_step(
                            basic_params, mma_params, softmax_params, qk, p_words, kv_step, kv_full_state, v_state, active_masks=self.mask_flags | MASK_PADDED
                        )
                    self.overlap_drain(basic_params, mma_params, softmax_params, p_words, v_state)
                elif cutlass.const_expr(self.bi):
                    for kv_step in cutlass.range(1, masked_end, unroll=1):
                        kv_full_state = self.compute_one_kv_tile_bi(
                            basic_params,
                            mma_params,
                            softmax_params,
                            qk,
                            kv_step,
                            kv_full_state,
                            bi_state,
                            active_masks=self.mask_flags | MASK_PADDED,
                            is_first_kv_tile=False,
                        )
                    for kv_step in cutlass.range(masked_end, unmasked_end, unroll=1):
                        kv_full_state = self.compute_one_kv_tile_bi(
                            basic_params, mma_params, softmax_params, qk, kv_step, kv_full_state, bi_state, active_masks=MASK_NONE, is_first_kv_tile=False
                        )
                    for kv_step in cutlass.range(unmasked_end, work.iterations, unroll=1):
                        kv_full_state = self.compute_one_kv_tile_bi(
                            basic_params,
                            mma_params,
                            softmax_params,
                            qk,
                            kv_step,
                            kv_full_state,
                            bi_state,
                            active_masks=self.mask_flags | MASK_PADDED,
                            is_first_kv_tile=False,
                        )
                else:
                    for kv_step in cutlass.range(1, masked_end, unroll=1):
                        kv_full_state = self.compute_one_kv_tile(
                            basic_params,
                            mma_params,
                            softmax_params,
                            qk,
                            kv_step,
                            kv_full_state,
                            active_masks=self.mask_flags | MASK_PADDED,
                            is_first_kv_tile=False,
                        )
                    # Phase 2: remaining fully unmasked iterations.
                    for kv_step in cutlass.range(masked_end, unmasked_end, unroll=1):
                        kv_full_state = self.compute_one_kv_tile(
                            basic_params, mma_params, softmax_params, qk, kv_step, kv_full_state, active_masks=MASK_NONE, is_first_kv_tile=False
                        )
                    # Phase 3: the left boundary, or every remaining tile when the Q tile is
                    # incomplete.
                    for kv_step in cutlass.range(unmasked_end, work.iterations, unroll=1):
                        kv_full_state = self.compute_one_kv_tile(
                            basic_params,
                            mma_params,
                            softmax_params,
                            qk,
                            kv_step,
                            kv_full_state,
                            active_masks=self.mask_flags | MASK_PADDED,
                            is_first_kv_tile=False,
                        )
                # Finalization with KV work: normalize both rows. Keep it in the live-KV arm,
                # as the D512 template does.
                for row_half in cutlass.range_constexpr(2):
                    if cutlass.const_expr(self.bi):
                        inv, value = bi_class.normalize(bi_state.m[row_half], bi_state.l[row_half], softmax_params.scale_log2, None, stats_log2=self.stats_log2)
                    else:
                        total = quad_reduce(softmax_params.partial_sum[row_half], "sum")
                        if cutlass.const_expr(self.fp8):
                            # The sum is of biased P; removing the power-of-two bias is exact.
                            total = total * cutlass.Float32(2.0**-self.P_CAST_LOG2)
                        if cutlass.const_expr(score_max is not None):
                            partial_sum[row_half] = total
                        inv, value = normalize_row(softmax_params.anchor[row_half], softmax_params.scale, softmax_params.scale_log2, total, self.softmax_mode)
                    row_sum_inv[row_half], row_lse[row_half] = inv, value
                row_sum_inv_values, row_lse_values = row_sum_inv.load(0, 2), row_lse.load(0, 2)
            if cutlass.const_expr(score_max is not None):
                # One writer per dense row, independent of the optional Stats layout.
                if local_tid % 4 == 0:
                    for row_half in cutlass.range_constexpr(2):
                        token = row_base + owned_row(local_tid, row_half)
                        if token < work.q_output_limit:
                            maximum, _ = score_row(anchor[row_half], softmax_scale, partial_sum[row_half], self.softmax_mode)
                            score_max[cutlass.Int64(work.batch), cutlass.Int64(work.head), cutlass.Int64(token)] = maximum
            # Stores: Stats rows, then this warpgroup's O rows through the epilogue.
            if cutlass.const_expr(lse is not None):
                # Explicit Int64 strides, every index promoted before its multiply (SDPA Rule
                # S7): one batch origin, then the head and token terms.
                if local_tid % 4 == 0:
                    for row_half in cutlass.range_constexpr(2):
                        token = row_base + owned_row(local_tid, row_half)
                        live = token < work.q_output_limit
                        if cutlass.const_expr(self.thd_origins is not None):
                            # Caller-origin Stats rows also stop at the buffer's end: the origin is clamped into it.
                            live = live & (cutlass.Int64(work.lse_offset) + cutlass.Int64(token) < cutlass.Int64(lse.shape[2]))
                        if live:
                            # THD: the sequence's Stats origin; the packed view's batch stride is 0.
                            origin = cutlass.Int64(work.batch) * cutlass.Int64(lse.stride[0])
                            if cutlass.const_expr(self.thd_varlen):
                                origin = cutlass.Int64(work.lse_offset) * cutlass.Int64(lse.stride[2])
                            lse_out = row_lse_values[row_half]
                            # A batch-invariant row's Stats are already in the plan's base (bi_class.normalize).
                            if cutlass.const_expr(self.stats_log2 and not self.bi):
                                lse_out = lse_out * cutlass.Float32(LOG2_E)
                            lse.iterator[
                                origin + cutlass.Int64(work.head) * cutlass.Int64(lse.stride[1]) + cutlass.Int64(token) * cutlass.Int64(lse.stride[2])
                            ] = lse_out
            self.epilogue(bars, work, tma_o_desc, sO, bi_state.o if cutlass.const_expr(self.bi) else output, row_sum_inv_values, local_tid, w, row_base)

    @cute.jit
    def work_record(self, tile, head, batch):
        """One (Q tile, head, batch) item's record, as _run_unit builds it, for the persistent walk.

        A separate copy so the one-tile-per-CTA rendering stays byte-identical; test_d128_persistent_is_bitwise_ov holds
        the two to the same answers.
        """
        q_base = tile * self.Q_TILE
        q_len, kv_len = cutlass.Int32(self.s_q), cutlass.Int32(self.s_kv)
        bounds = compute_kv_loop_bounds(q_base, q_len, kv_len, 0, self.mask_flags, self.KV_TILE, self.Q_TILE, bottom_right=self.kv_loop_bottom_right)
        iterations = cute.math.max(cutlass.Int32(0), bounds.right)
        return SimpleNamespace(
            batch=batch,
            head=head,
            kv_head=head // self.qh_per_kh,
            q_base=q_base,
            q_len=q_len,
            kv_len=kv_len,
            q_output_limit=q_len,
            iterations=iterations,
            kv_right=iterations,
            o_desc_ptr=None,
        )

    @cute.jit
    def causal_thd_coords(self, item, meta, n_batch, live):
        """Decode one live item shared by every lane of the warp."""
        batch, start, end = cutlass.Int32(0), cutlass.Int32(0), live
        if n_batch > 1:
            # The item is live, so the last candidate ends after it even when the prefix contains empty sequences.
            prefix = THD_WORK_PREFIX_OFF(n_batch)
            lo, hi = cutlass.Int32(0), n_batch
            while hi - lo > cute.arch.WARP_SIZE:
                mid = (lo + hi) >> 1
                if meta[prefix + mid] <= item:
                    lo = mid
                else:
                    hi = mid
            rank = cute.math.min(lo + cute.arch.lane_idx(), hi - 1)
            left, right = meta[prefix + rank], meta[prefix + rank + 1]
            seq = meta[THD_REMAP_OFF(n_batch) + rank]
            lane = cutlass.Int32(cute.arch.popc(cute.arch.vote_ballot_sync(right <= item)))
            batch = cute.arch.shuffle_sync(seq, lane)
            start = cute.arch.shuffle_sync(left, lane)
            end = cute.arch.shuffle_sync(right, lane)
        tiles = (end - start) // self.heads
        grid, _, _ = cute.arch.grid_dim()
        rev = end - 1 - item
        width = cutlass.Int32(0)
        # Only the queue tail can run out of work to hide a long causal tile.
        if (end == live) & (live > grid) & (rev < grid) & (tiles > 1):
            width = cute.math.min(cutlass.Int32(self.heads), grid // tiles)
        tail = (width > 1) & (rev < width * tiles)
        divisor = _pick(tail, width, tiles)
        outer = rev // divisor
        inner = rev - outer * divisor
        head = self.heads - 1 - _pick(tail, inner, outer)
        tile = _pick(tail, outer, inner)
        return tile, batch, head

    @cute.jit
    def work_of(self, item, schedule=None):
        """Decode work item ``item`` (0 <= item < self.items) into its record, for the persistent walk.

        For dense inputs, NATURAL numbers the items as the hardware rasterizes the one-tile grid ``(q_tiles, h_q, b)``, Q tile fastest,
        then head, then batch, so a persistent grid's first round is that grid's first wave; LPT and LPT_L2 decode the
        linear id kernel decodes for them. Every divisor is a compile-time constant (PREPARED_FIXED_SHAPE), so the
        divisions strength-reduce. Under the paired walk ``item`` is a walk position, decoded through its unit
        (walk_unit, walk_item). A claim-counter record (causal_claim, sched_policy NATURAL) decodes NATURAL's
        group-major numbering (config_sm90's d128_claim_coords is the host form).
        """
        if cutlass.const_expr(self.paired_walk):
            cta, _, _ = cute.arch.block_idx()
            tile, group = walk_item(item, walk_unit(item, cta, self.walk), self.walk)
            return self.work_record(tile, group % self.heads, group // self.heads)
        if cutlass.const_expr(self.thd_varlen):
            meta, n_batch, live = schedule
            if cutlass.const_expr(self.mask_flags & MASK_CAUSAL):
                tile, batch, head = self.causal_thd_coords(item, meta, n_batch, live)
            else:
                tile, batch, head = thd_decode_unit_prefix(
                    cutlass.make_array_view(meta), n_batch, item, cutlass.Int32(self.heads), cutlass.Int32(self.Q_TILE), False
                )
            return self.unit_work(tile, head, batch, n_batch, None, meta)
        tile = item % self.q_tiles
        if cutlass.const_expr(self.sched_policy == SCHED_NATURAL and self.q_tiles == 1 and self.mask_flags & MASK_CAUSAL):
            # One Q tile, causal: the tile is 0 for every item, written as a division by the item count (item < items)
            # so that it stays a run-time value, as in walk_item's middle-tiles-only branch: as the trace-time constant
            # 0 it turns the item's loop bounds into constants, and ptxas then keeps values hoisted out of the item loop
            # live across it, past the register budget (80 B of spills at 3 CTAs in an offline sm_90a compile, ptxas
            # 13.4; none in this form). The dense body keeps item % q_tiles.
            tile = item // self.items
        head = (item // self.q_tiles) % self.heads
        batch = item // (self.q_tiles * self.heads)
        if cutlass.const_expr(self.sched_policy == SCHED_LPT_L2):
            # As kernel's LPT_L2 decode.
            row_bytes = self.kv_row_bytes
            groups = SCHED_L2_BUDGET_BYTES // max(1, self.s_kv * row_bytes)
            l2_bytes = (1 << groups.bit_length() - 1) * self.s_kv * row_bytes if groups > 1 else 0
            tile, head, batch = lpt_l2_tile_coords(
                item,
                cutlass.Int32(self.heads),
                cutlass.Int32(self.b),
                cutlass.Int32(self.q_tiles),
                self.qh_per_kh,
                cutlass.Int32(self.s_kv),
                row_bytes,
                l2_bytes,
            )
        elif cutlass.const_expr(self.sched_policy != SCHED_NATURAL):
            tile, head, batch = lpt_tile_coords(item, cutlass.Int32(self.heads), cutlass.Int32(self.b), cutlass.Int32(self.q_tiles))
        return self.work_record(tile, head, batch)

    @cute.jit
    def first_item(self):
        """A persistent CTA's first item: its block index (__call__ launches at most one CTA per item), or under the
        paired walk walk position 0, the first item of the CTA's first unit (walk_unit).

        Every item index, and every pipeline state and Q phase the walk carries (uniform_state, next_q_phase), is marked
        warp-uniform, so ptxas can keep them in uniform registers: compiled offline for sm_90a (CuTe DSL 4.8.0, ptxas
        13.4), the walk's LPT and LPT_L2 causal bodies peak at R232 with the marks and R234 without.
        """
        if cutlass.const_expr(self.paired_walk):
            return cute.arch.make_warp_uniform(cutlass.Int32(0))
        item, _, _ = cute.arch.block_idx()
        return cute.arch.make_warp_uniform(item)

    @cute.jit
    def live(self, item, schedule=None):
        """Whether ``item`` (first_item, next_item) names an item of this CTA: the item loop's condition in both roles.
        Under the paired walk, whether its unit exists (walk_live)."""
        if cutlass.const_expr(self.paired_walk):
            cta, _, _ = cute.arch.block_idx()
            return walk_live(item, cta, self.walk)
        if cutlass.const_expr(self.thd_varlen):
            return item < schedule[2]
        return item < cutlass.Int32(self.items)

    @cute.jit
    def next_item(self, item):
        """This CTA's next item: one grid stride on, or under the paired walk the next walk position (walk_next);
        warp-uniform (first_item)."""
        if cutlass.const_expr(self.paired_walk):
            cta, _, _ = cute.arch.block_idx()
            return cute.arch.make_warp_uniform(walk_next(item, walk_unit(item, cta, self.walk), self.walk))
        if cutlass.const_expr(self.stride_snake):
            return cute.arch.make_warp_uniform(stride_next(item, self.n_ctas, True))
        return cute.arch.make_warp_uniform(item + cutlass.Int32(self.n_ctas))

    @cute.jit
    def claim_issue(self, claim):
        """Take a ticket for this CTA's next item (causal_claim): lane 0 of the producer warp increments the workspace
        counter once per item and keeps the old value. The other lanes keep 0. Lane 0 must claim the ticket because
        publish_claim shuffles from that lane and elect_sync can choose another.

        The increment is atom.inc, not atom.add: ptxas turns a one-lane atom.add into a warp-aggregated atomic whose
        broadcast reads the result inside this branch, so the whole warp would wait out the atomic here. atom.inc stores
        ``old >= limit ? 0 : old + 1`` (unsigned) and ptxas does not aggregate it; with the limit at 2**31 - 1 it is
        old + 1 for every count a zeroed counter reaches (at most the item count)."""
        ticket = cutlass.Int32(0)
        if cute.arch.lane_idx() == 0:
            ticket = cutlass.Int32(prims.atomicrmw(prims.AtomicOp.INC, claim.ctr, cutlass.Int32(0x7FFFFFFF)))
        return ticket

    @cute.jit
    def claim_cell(self, claim, idx):
        """Slot ``idx`` of the id ring as a one-element shared-memory tensor, built as the single-CTA publish of
        frost/tile_dsl/scheduler.py builds its slot (each slot 16-byte aligned, CLAIM_SLOT_WORDS apart)."""
        base = claim.slot.subview(idx * cutlass.Int32(self.CLAIM_SLOT_WORDS)).data_ptr().toint(cutlass.Int32)
        return cute.make_tensor(cute.make_ptr(cutlass.Int32, base, cutlass.AddressSpace.smem, assumed_align=16), cute.make_layout(1))

    @cute.jit
    def publish_claim(self, claim, ticket, n):
        """The producer warp's side of the id ring (causal_claim). The CTA's next item is the CTA count plus lane 0's
        ticket (claim_issue; a CTA's first item is its block index and the launcher zeroes the counter before every
        launch), warp-uniform. Every lane waits the slot's EMPTY phase (both compute warpgroups read its previous id; a
        fresh slot passes at once, the ring starting at phase 1 as every EMPTY state does); lane 0 writes the id and
        arrives the slot's FULL barrier: mbarrier.arrive releases, so the store is visible to every compute thread
        whose FULL wait, an acquire, passes. An id at or past the item count ends every role's walk on the same item.
        ``n`` counts the ids this warp has published: slot n % 2, EMPTY phase the ring's from 1 (claim_ring_slot).
        Returns the item and n + 1."""
        idx, phase = self.claim_ring_slot(n, cutlass.Int32(1))
        # THD setup already seeds the counter with the actual grid size.
        offset = 0 if cutlass.const_expr(self.thd_varlen) else self.n_ctas
        item = cute.arch.make_warp_uniform(cute.arch.shuffle_sync(ticket, 0) + cutlass.Int32(offset))
        claim.empty[idx].wait(phase)
        # A local name for the slot: a staged branch rebinds the name it writes through (a write through an attribute of
        # the shared bundle is an IR dominance error at trace).
        cell = self.claim_cell(claim, idx)
        if cute.arch.lane_idx() == 0:
            cell[0] = item
            claim.full[idx].arrive()
        return item, cute.arch.make_warp_uniform(n + cutlass.Int32(1))

    @cute.jit
    def read_claim(self, claim, n):
        """A compute warp's side of the id ring (causal_claim): every lane waits the slot's FULL phase; lane 0 alone
        loads the id and arrives the slot's EMPTY barrier through tile_dsl.consume (one arrival per compute warp, eight
        in all), then shuffles the id to the warp. The arrive's address is computed from the id lane 0 loaded, through
        the kernel's release-zero argument (``claim.rz``), so that load is read in front of the release in the
        generated code (python/cudnn/AGENTS.md Rule 11, python/cudnn/sdpa/AGENTS.md S15). Only lane 0 reads the slot:
        with every lane loading and one elected lane releasing, the other lanes' loads are not ordered before the
        release, and compute-sanitizer racecheck reports the producer's next store as a WAR hazard against them (H100,
        CUDA 13.0 compute-sanitizer). The shuffle is register-to-register and follows the release.
        ``n`` counts the ids this warp has read: slot n % 2, FULL phase the ring's from 0 (claim_ring_slot). Returns
        the item, warp-uniform, and n + 1."""
        idx, phase = self.claim_ring_slot(n, cutlass.Int32(0))
        claim.full[idx].wait(phase)
        cell = self.claim_cell(claim, idx)
        lane0 = cute.arch.lane_idx() == cutlass.Int32(0)
        item = cutlass.Int32(0)
        if lane0:
            item = cutlass.Int32(cell[0])
        consume_then_arrive(claim.empty[idx], item, claim.rz, pred=lane0)
        item = cute.arch.shuffle_sync(item, 0)
        return cute.arch.make_warp_uniform(item), cute.arch.make_warp_uniform(n + cutlass.Int32(1))

    @cute.jit
    def claim_ring_slot(self, n, start_phase):
        """The id ring's slot and phase for a warp's ``n``-th use (from 0): slot n % CLAIM_SLOTS, and the phase from
        ``start_phase`` (0 for the compute warps' FULL waits, 1 for the producer's EMPTY waits), flipped once per lap.
        One Int32 per role carried across the item loop instead of a PipelineState's two: profiling found the counter
        build running 9% more instructions per KV tile than the static schedules on chunked prefill, the KV loops'
        warp-uniform address arithmetic moved to per-thread registers with an R2UR back on every iteration (uniform
        registers running out). Every value the counter keeps live across the KV loops costs there."""
        slots = cutlass.Int32(self.CLAIM_SLOTS)
        return n % slots, start_phase ^ ((n // slots) % cutlass.Int32(2))

    @cute.jit
    def uniform_state(self, state):
        """``state`` with its slot and phase marked warp-uniform (first_item)."""
        return PipelineState(idx=cute.arch.make_warp_uniform(state.idx), phase=cute.arch.make_warp_uniform(state.phase))

    @cute.jit
    def next_q_phase(self, phase):
        """The next item's Q phase, warp-uniform (first_item): Q's one slot completes one phase per item."""
        return cute.arch.make_warp_uniform(phase ^ cutlass.Int32(1))

    @cute.jit
    def phase_ends(self, work):
        """``(masked_end, unmasked_end)`` of one item's reverse walk: compute_warp_group's phase bounds."""
        right = cute.math.max(cutlass.Int32(0), work.kv_right)
        left = right - work.iterations
        diagonal = work.kv_len - work.q_len if cutlass.const_expr(self.bottom_right) else cutlass.Int32(0)
        hi = cute.math.min(right, work.kv_len // self.KV_TILE)
        if cutlass.const_expr(self.mask_flags & MASK_CAUSAL):
            # The last key must be <= the earliest row's inclusive upper bound.
            full_columns = cute.math.max(cutlass.Int32(0), work.q_base + diagonal + self.window_right + 1)
            hi = cute.math.min(hi, full_columns // self.KV_TILE)
        hi = cute.math.max(left, hi)
        lo = left
        if cutlass.const_expr(self.mask_flags & MASK_SWA):
            # The first key must be visible even to the last row of the CTA.
            lower = cute.math.max(cutlass.Int32(0), work.q_base + self.Q_TILE - 1 + diagonal - self.window_left)
            lo = cute.math.min(hi, cute.math.max(left, (lower + self.KV_TILE - 1) // self.KV_TILE))
        # THD stores clip rows beyond the sequence. Those rows need no mask on interior KV tiles.
        if cutlass.const_expr(not self.q_rows_full and not self.thd_varlen):
            if work.q_base + self.Q_TILE > work.q_len:
                lo = hi
        masked_end = cute.math.min(work.iterations, cute.math.max(cutlass.Int32(1), right - hi))
        unmasked_end = cute.math.min(work.iterations, cute.math.max(masked_end, right - lo))
        return masked_end, unmasked_end

    def bias_view(self, bias, bars, w):
        """Compute warpgroup ``w``'s side of the bias bundle (has_bias): its slot's FULL and EMPTY barriers, the shared
        address of its staged tile and the release-zero of its EMPTY arrive (load_bias_words)."""
        smem_base = bias.tile.base.subview(w * self.bias_wg_elems).data_ptr().toint(cutlass.Int32)
        return SimpleNamespace(full=bars.mb_bias_full[w], empty=bars.mb_bias_empty[w], smem_base=smem_base, rz=bias.rz)

    @cute.jit
    def softmax_setup(self, scale, anchor, partial_sum, alpha, bias_view=None):
        """compute_warp_group's softmax parameters, once per CTA: the scales and the launch-uniform FP64 guard depend on
        the launch only. ``bias_view`` (has_bias) is the warpgroup's bias slot (bias_view)."""
        softmax_scale = scale
        if cutlass.const_expr(self.has_bias):
            softmax_scale = cutlass.Float32(1.0)
        if cutlass.const_expr(self.runtime_scale):
            softmax_scale = cutlass.Float32(1.0) if scale == 0.0 else cute.math.abs(scale)
        scale_log2 = softmax_scale * cutlass.Float32(LOG2_E)
        scale_log2_wide = cutlass.Float64(softmax_scale) * cutlass.Float64(LOG2_E)
        if cutlass.const_expr(self.mask_flags & MASK_CAUSAL):
            # A causal persistent record with two Q tiles had NVVM recompute this product inside the KV loop (the scale
            # reloaded, F2F and DMUL ahead of the wide test, every step), and that FP64 multiply waits behind the other
            # warpgroup's WGMMA. Behind an asm move it stays a per-CTA value the compiler cannot rematerialize.
            scale_log2_wide = opaque_f64(scale_log2_wide)
        wide_uniform, wide_limit = cutlass.Boolean(False), cutlass.Float32(0.0)
        if cutlass.const_expr(self.softmax_mode == SCALE_POSITIVE and not self.has_bias):
            # Launch-uniform: decide the scale-only guard once, in setup. The row limit is
            # the smaller of the FP32 overflow bound and 2**24 / |k|: past |anchor * k| =
            # 2**24 one rounding of anchor * k moves the top exponent by more than 1.
            magnitude = cutlass.Float64(cute.math.abs(scale_log2))
            wide_uniform = magnitude > cutlass.Float64(FLT_MAX_F64)
            limit = cutlass.Float32(cutlass.Float64(FLT_MAX_F64) / magnitude)
            if cutlass.Float64(limit) * magnitude > cutlass.Float64(FLT_MAX_F64):
                limit = (limit.bitcast(cutlass.Uint32) - cutlass.Uint32(1)).bitcast(cutlass.Float32)
            limit = cute.arch.fmin(limit, cutlass.Float32(cutlass.Float64(2.0**24) / magnitude))
            # Anchors up to 2**126 apart cannot overflow their FP32 difference. A row limit past
            # 2**126 needs |k| below 2**-102, so such a launch takes FP64 exponents on every row,
            # and the per-row test (online_softmax) stays one FP32 compare: no FP64 instruction issues
            # on the narrow path, where it would wait behind the other warpgroup's WGMMA.
            wide_uniform = wide_uniform | (limit > cutlass.Float32(2.0**126))
            wide_limit = limit
        # Natural-log scale for finalization, FP32/FP64 log2 scales for EX2, and the
        # launch-uniform guard terms for the per-row magnitude test.
        return SimpleNamespace(
            anchor=anchor,
            partial_sum=partial_sum,
            alpha=alpha,
            scale=softmax_scale,
            scale_log2=scale_log2,
            scale_log2_wide=scale_log2_wide,
            wide_uniform=wide_uniform,
            wide_limit=wide_limit,
            **(dict(bias=bias_view, qk_scale=scale) if cutlass.const_expr(self.has_bias or self.runtime_scale) else {}),
        )

    @cute.jit
    def reset_item_state(self, cta):
        """Start an item: O back to zero (every PV accumulates) and the anchor back to the sentinel (a first-tile softmax
        still reads the old anchor in its FP64 guard). The first tile overwrites the lane-partial sum and alpha, and
        finalize overwrites 1/sum and the LSE, so they need no reset."""
        cta.output.store((0.0,) * self.o_fragment_slots)
        sentinel = cutlass.Float32(self.anchor_sentinel)
        cta.softmax_params.anchor.store((sentinel, sentinel))
        if cutlass.const_expr(self.thd_varlen):
            # An item without keys has no first tile to overwrite this sum.
            cta.softmax_params.partial_sum.store((0.0, 0.0))

    @cute.jit
    def item_params(self, cta, work):
        """One item's basic_params and mma_params, as compute_warp_group builds them."""
        row_base = work.q_base + cta.w * self.WG_ROWS
        basic_params = SimpleNamespace(bars=cta.bars, local_tid=cta.local_tid, work=work, row_base=row_base, w=cta.w)
        mma_params = SimpleNamespace(o_regs=cta.output, q_desc=cta.q_desc, k_desc=cta.k_desc, v_desc=cta.v_desc)
        return basic_params, mma_params

    @cute.jit
    def item_steps(self, basic_params, mma_params, softmax_params, qk, p_words, k_state, v_state):
        """One item's steps t = 1 .. iterations - 1. Only a separate O releases Q in the last step."""
        work = basic_params.work
        masked_end, unmasked_end = self.phase_ends(work)
        release_q = not self.o_in_q and not self.o_in_v
        for kv_step in cutlass.range(1, masked_end, unroll=1):
            k_state, v_state = self.overlap_kv_step(
                basic_params,
                mma_params,
                softmax_params,
                qk,
                p_words,
                kv_step,
                k_state,
                v_state,
                active_masks=self.mask_flags | MASK_PADDED,
                release_q=release_q,
            )
        for kv_step in cutlass.range(masked_end, unmasked_end, unroll=1):
            k_state, v_state = self.overlap_kv_step(
                basic_params, mma_params, softmax_params, qk, p_words, kv_step, k_state, v_state, active_masks=MASK_NONE, release_q=release_q
            )
        for kv_step in cutlass.range(unmasked_end, work.iterations, unroll=1):
            k_state, v_state = self.overlap_kv_step(
                basic_params,
                mma_params,
                softmax_params,
                qk,
                p_words,
                kv_step,
                k_state,
                v_state,
                active_masks=self.mask_flags | MASK_PADDED,
                release_q=release_q,
            )
        return k_state, v_state

    @cute.jit
    def finalize_rows(self, cta, work):
        """Finalize one item's two rows per lane into row_sum_inv and row_lse, as compute_warp_group does.

        :return: ``(row_sum_inv, row_lse)``, each the two rows' values.
        """
        sp = cta.softmax_params
        for row_half in cutlass.range_constexpr(2):
            total = quad_reduce(sp.partial_sum[row_half], "sum")
            if cutlass.const_expr(self.has_sink):
                inv, value = normalize_sink_row(sp.anchor[row_half], sp.scale, total, cta.sinks[work.head], self.softmax_mode)
            else:
                inv, value = normalize_row(sp.anchor[row_half], sp.scale, sp.scale_log2, total, self.softmax_mode)
            if cutlass.const_expr(cta.score_max is not None or cta.score_sum_exp is not None):
                sp.partial_sum[row_half] = total
            cta.row_sum_inv[row_half], cta.row_lse[row_half] = inv, value
        return cta.row_sum_inv.load(0, 2), cta.row_lse.load(0, 2)

    @cute.jit
    def store_stats(self, cta, work, row_base, row_lse_values):
        """One item's Stats rows as compute_warp_group stores them: Int64 strides with every index promoted before its
        multiply (SDPA Rule S7), one writer lane per row, rows past q_output_limit skipped."""
        score_max, score_sum_exp = cta.score_max, cta.score_sum_exp
        lse = cta.lse
        if cutlass.const_expr(lse is None):
            lse = score_max if cutlass.const_expr(score_max is not None) else score_sum_exp
        if cutlass.const_expr(lse is not None):
            if cta.local_tid % 4 == 0:
                for row_half in cutlass.range_constexpr(2):
                    token = row_base + owned_row(cta.local_tid, row_half)
                    live = token < work.q_output_limit
                    origin = cutlass.Int64(work.batch) * cutlass.Int64(lse.stride[0])
                    if cutlass.const_expr(self.thd_varlen):
                        origin = cutlass.Int64(work.lse_offset) * cutlass.Int64(lse.stride[2])
                        live = live & (cutlass.Int64(work.lse_offset) + cutlass.Int64(token) < cutlass.Int64(lse.shape[2]))
                    if live:
                        lse_out = row_lse_values[row_half]
                        if cutlass.const_expr(self.stats_log2):
                            lse_out = lse_out * cutlass.Float32(LOG2_E)
                        offset = origin + cutlass.Int64(work.head) * cutlass.Int64(lse.stride[1]) + cutlass.Int64(token) * cutlass.Int64(lse.stride[2])
                        if cutlass.const_expr(cta.lse is not None):
                            lse.iterator[offset] = lse_out
                        if cutlass.const_expr(score_max is not None or score_sum_exp is not None):
                            sp = cta.softmax_params
                            peak, mass = score_row(sp.anchor[row_half], sp.scale, sp.partial_sum[row_half], self.softmax_mode)
                            if cutlass.const_expr(score_max is not None):
                                score_max.iterator[offset] = peak
                            if cutlass.const_expr(score_sum_exp is not None):
                                score_sum_exp.iterator[offset] = mass

    @cute.jit
    def tmaldg_persistent(self, sQ, sK, sV, bars, tma_q_desc, tma_k_desc, tma_v_desc, claim, bias=None):
        """Persistent producer. K starts before the Q wait. Warp 0 loads both K and V. For THD, K leads V by one tile.

        The EMPTY phases start at 1 (passes at once on a fresh barrier) and are carried across items,
        so item i+1's loads continue the rings where item i's ended: the producer runs ahead into item i+1 as far as the
        K/V rings allow. Q is released after the last QK, or after the O store when they share storage.
        A keyless THD item skips Q when O shares V. Otherwise it advances Q alone.
        The closing waits take Q's last release and drain every K/V slot from its carried phase.

        Dense CTAs claim early to overlap the atomic. THD CTAs claim after the last loads so a long
        request cannot reserve another long tile while shorter requests finish.

        A bias record fills both bias slots for every KV tile, after Q(i) for an item's first tile and between K and V
        for the rest (load_bias_tile); the slots' phases carry across items with the K ring's, and the closing waits take
        each slot's last release.
        """
        tid = cute.arch.thread_idx()[0]
        if tid < cute.arch.WARP_SIZE:
            q_empty_phase = cutlass.Int32(1)
            kv_empty_state = PipelineState.start(phase=1)
            item = self.first_item()
            if cutlass.const_expr(self.causal_claim):
                claim_n = cutlass.Int32(0)
            schedule = claim.schedule if cutlass.const_expr(self.thd_varlen) else None
            if cutlass.const_expr(self.thd_origins is not None):
                acquired_batch = cute.arch.make_warp_uniform(cutlass.Int32(-1))
                if cutlass.const_expr(self.b > 8):
                    meta_t, n_b, _ = schedule
                    mbase = cute.recast_ptr(meta_t.iterator + THD_MAPS_OFF(n_b), dtype=cutlass.Int64).raw_ptr().tospace(cutlass.AddressSpace.generic)
                    single_k = mbase + (n_b + cutlass.Int32(1)) * TENSOR_MAP_QWORDS
                    single_v = mbase + (cutlass.Int32(2) * n_b + cutlass.Int32(1)) * TENSOR_MAP_QWORDS
                    compact_kv = cute.arch.make_warp_uniform((mbase + n_b * TENSOR_MAP_QWORDS).load() != cutlass.Int64(0))
                    if compact_kv:
                        for desc_ptr in (single_k, single_v):
                            prims.fence_proxy_acquire(prims.MemScope.GPU, desc_ptr, 128, from_proxy=prims.Proxy.GENERIC, to_proxy=prims.Proxy.TENSORMAP)
                            prims.prefetch_tensormap(desc_ptr)
            while self.live(item, schedule):
                if cutlass.const_expr(self.causal_claim and not self.thd_varlen):
                    ticket = self.claim_issue(claim)
                work = self.work_of(item, schedule)
                if cutlass.const_expr(self.thd_origins is not None):
                    if cutlass.const_expr(self.b > 8):
                        if compact_kv:
                            work.k_desc_ptr = single_k
                            work.v_desc_ptr = single_v
                            work.kv_offset = work.kv_compact_off
                        elif work.batch != acquired_batch:
                            for desc_ptr in (work.k_desc_ptr, work.v_desc_ptr):
                                prims.fence_proxy_acquire(prims.MemScope.GPU, desc_ptr, 128, from_proxy=prims.Proxy.GENERIC, to_proxy=prims.Proxy.TENSORMAP)
                                prims.prefetch_tensormap(desc_ptr)
                            acquired_batch = cute.arch.make_warp_uniform(work.batch)
                    elif work.batch != acquired_batch:
                        for desc_ptr in (work.k_desc_ptr, work.v_desc_ptr):
                            prims.fence_proxy_acquire(prims.MemScope.GPU, desc_ptr, 128, from_proxy=prims.Proxy.GENERIC, to_proxy=prims.Proxy.TENSORMAP)
                            prims.prefetch_tensormap(desc_ptr)
                        acquired_batch = cute.arch.make_warp_uniform(work.batch)
                first_seq_idx = (work.kv_right - 1) * self.KV_TILE
                first_stage = kv_empty_state.idx
                if cutlass.const_expr(not self.thd_varlen) or work.iterations > 0:
                    bars.mb_tma_k_empty[first_stage].wait(kv_empty_state.phase)
                    self.load_one_kv_tile(sK[first_stage], tma_k_desc, bars.mb_tma_k_full[first_stage], work, first_seq_idx, is_v=False)
                if cutlass.const_expr(not self.o_in_v) or work.iterations > 0:
                    bars.mb_tma_q_empty.wait(q_empty_phase)
                    self.load_q_tile_tma(sQ, tma_q_desc, bars.mb_tma_q_full, work)
                if cutlass.const_expr(not self.thd_varlen):
                    if cutlass.const_expr(self.has_bias):
                        self.load_bias_tile(bias, bars, work, first_seq_idx, kv_empty_state)
                    bars.mb_tma_v_empty[first_stage].wait(kv_empty_state.phase)
                    self.load_one_kv_tile(sV[first_stage], tma_v_desc, bars.mb_tma_v_full[first_stage], work, first_seq_idx, is_v=True)
                    kv_empty_state = advance(kv_empty_state, self.KV_STAGES)
                if cutlass.const_expr(not self.o_in_v) or work.iterations > 0:
                    q_empty_phase = self.next_q_phase(q_empty_phase)
                if cutlass.const_expr(self.o_in_v):
                    if claim_n > 0:
                        o_slot, o_phase = self.claim_ring_slot(claim_n - cutlass.Int32(1), cutlass.Int32(0))
                        bars.mb_o_empty[o_slot].wait(o_phase)
                for kv_step in cutlass.range(1, work.iterations, unroll=1):
                    kv_seq_idx = (work.kv_right - 1 - kv_step) * self.KV_TILE
                    # For THD, the cursor tracks the pending V. K is one slot ahead.
                    k_state = advance(kv_empty_state, self.KV_STAGES) if cutlass.const_expr(self.thd_varlen) else kv_empty_state
                    bars.mb_tma_k_empty[k_state.idx].wait(k_state.phase)
                    self.load_one_kv_tile(sK[k_state.idx], tma_k_desc, bars.mb_tma_k_full[k_state.idx], work, kv_seq_idx, is_v=False)
                    if cutlass.const_expr(self.has_bias):
                        self.load_bias_tile(bias, bars, work, kv_seq_idx, kv_empty_state)
                    stage = kv_empty_state.idx
                    v_seq_idx = kv_seq_idx + self.KV_TILE if cutlass.const_expr(self.thd_varlen) else kv_seq_idx
                    bars.mb_tma_v_empty[stage].wait(kv_empty_state.phase)
                    self.load_one_kv_tile(sV[stage], tma_v_desc, bars.mb_tma_v_full[stage], work, v_seq_idx, is_v=True)
                    kv_empty_state = advance(kv_empty_state, self.KV_STAGES)
                if cutlass.const_expr(self.thd_varlen) and work.iterations > 0:
                    stage = kv_empty_state.idx
                    last_seq_idx = (work.kv_right - work.iterations) * self.KV_TILE
                    bars.mb_tma_v_empty[stage].wait(kv_empty_state.phase)
                    self.load_one_kv_tile(sV[stage], tma_v_desc, bars.mb_tma_v_full[stage], work, last_seq_idx, is_v=True)
                    kv_empty_state = advance(kv_empty_state, self.KV_STAGES)
                kv_empty_state = self.uniform_state(kv_empty_state)
                if cutlass.const_expr(self.causal_claim):
                    if cutlass.const_expr(self.thd_varlen):
                        ticket = self.claim_issue(claim)
                    item, claim_n = self.publish_claim(claim, ticket, claim_n)
                else:
                    item = self.next_item(item)
            bars.mb_tma_q_empty.wait(q_empty_phase)
            if cutlass.const_expr(self.o_in_v):
                if claim_n > 0:
                    o_slot, o_phase = self.claim_ring_slot(claim_n - cutlass.Int32(1), cutlass.Int32(0))
                    bars.mb_o_empty[o_slot].wait(o_phase)
            if cutlass.const_expr(self.has_bias):
                for w in cutlass.range_constexpr(2):
                    bars.mb_bias_empty[w].wait(self.bias_phase(kv_empty_state, 1))
            for _ in cutlass.range_constexpr(self.KV_STAGES):
                bars.mb_tma_k_empty[kv_empty_state.idx].wait(kv_empty_state.phase)
                bars.mb_tma_v_empty[kv_empty_state.idx].wait(kv_empty_state.phase)
                kv_empty_state = advance(kv_empty_state, self.KV_STAGES)

    @cute.jit
    def walk_items(self, cta):
        """This CTA's items in turn, each run as compute_warp_group runs its one tile.

        The loop body calls no method of ``cta`` itself: the DSL carries every object whose method a dynamic loop calls,
        and ``cta`` holds the O tensor map, which cannot be carried. ``bars`` (frozen barrier records) can, and so can
        ``claim`` (the id ring, causal_claim), which the walk reads at the bottom of every item (read_claim).
        """
        bars = cta.bars
        kv_full_state = PipelineState.start(phase=0)
        q_full_phase = cutlass.Int32(0)
        item = self.first_item()
        if cutlass.const_expr(self.causal_claim):
            # The id ring (causal_claim): FULL waits start at phase 0, as every consumer's do (claim_ring_slot).
            claim = cta.claim
            claim_n = cutlass.Int32(0)
        schedule = cta.claim.schedule if cutlass.const_expr(self.thd_varlen) else None
        while self.live(item, schedule):
            work = self.work_of(item, schedule)
            basic_params, mma_params = self.item_params(cta, work)
            self.reset_item_state(cta)
            # Only items that load Q advance its phase. A fixed parity could pass before the next Q lands.
            if cutlass.const_expr(not self.o_in_v):
                bars.mb_tma_q_full.wait(q_full_phase)
            # V trails K by one tile inside an item and restarts from K at each item (the drain does not advance it).
            if cutlass.const_expr(not self.thd_varlen) or work.iterations > 0:
                if cutlass.const_expr(self.o_in_v):
                    bars.mb_tma_q_full.wait(q_full_phase)
                v_state = kv_full_state
                kv_full_state = self.overlap_first_tile(
                    basic_params, mma_params, cta.softmax_params, cta.qk, cta.p_words, kv_full_state, release_q=not self.o_in_q and not self.o_in_v
                )
                kv_full_state, v_state = self.item_steps(basic_params, mma_params, cta.softmax_params, cta.qk, cta.p_words, kv_full_state, v_state)
                if cutlass.const_expr(self.o_in_v):
                    prims.bar_warp_sync(cute.arch.FULL_MASK)
                    if prims.elect_sync():
                        bars.mb_tma_q_empty.arrive()
                self.overlap_drain(basic_params, mma_params, cta.softmax_params, cta.p_words, v_state)
            if cutlass.const_expr(not self.o_in_v) or work.iterations > 0:
                q_full_phase = self.next_q_phase(q_full_phase)
            kv_full_state = self.uniform_state(kv_full_state)
            row_sum_inv_values, row_lse_values = self.finalize_rows(cta, work)
            self.store_stats(cta, work, basic_params.row_base, row_lse_values)
            o_slot = claim_n % cutlass.Int32(self.CLAIM_SLOTS) if cutlass.const_expr(self.o_in_v) else None
            self.epilogue(
                bars,
                work,
                cta.tma_o_desc,
                cta.sO,
                cta.output,
                row_sum_inv_values,
                cta.local_tid,
                cta.w,
                basic_params.row_base,
                persistent=True,
                o_slot=o_slot,
                o_batch_smem=cta.o_batch_smem,
            )
            if cutlass.const_expr(self.causal_claim):
                item, claim_n = self.read_claim(claim, claim_n)
            else:
                item = self.next_item(item)

    @cute.jit
    def compute_persistent(self, tma_o_desc, lse, scale, sQ, sK, sV, sO, bars, w, claim, side_ports, bias=None, o_batch_smem=None):
        """Run compute warpgroup ``w`` (0 for WG1, 1 for WG2) over every item of this CTA (the persistent walk).

        Built once per CTA, as compute_warp_group builds them per tile: the register Arrays, the operand descriptors, the
        row state and the launch-uniform scale guard. Then the walk (walk_items). After it, every lane of warp 0 waits for
        this half's last O store to finish reading sO before the CTA exits and frees it (the deferred wait, epilogue).
        ``bias`` is the kernel's bias bundle (has_bias), None otherwise.
        """
        local_tid = cute.arch.thread_idx()[0] % cute.arch.THREADS_PER_WARPGROUP
        anchor = cutlass.Array(cutlass.Float32, 2, alignment=16)
        partial_sum = cutlass.Array(cutlass.Float32, 2, alignment=16)
        partial_sum.store((0.0, 0.0))
        alpha = cutlass.Array(cutlass.Float32, 2, alignment=8)
        # The compute warpgroups read ids only: the id ring without the counter's global pointer (causal_claim), so the
        # pointer is not live across their KV loops (claim_ring_slot's note: what the counter keeps live there costs).
        ring = None
        if cutlass.const_expr(self.causal_claim):
            ring = SimpleNamespace(slot=claim.slot, full=claim.full, empty=claim.empty, rz=claim.rz, schedule=claim.schedule)
        cta = SimpleNamespace(
            bars=bars,
            claim=ring,
            local_tid=local_tid,
            w=w,
            lse=lse,
            sinks=side_ports[0],
            score_max=side_ports[1],
            score_sum_exp=side_ports[2],
            sO=sO,
            o_batch_smem=o_batch_smem,
            tma_o_desc=tma_o_desc,
            qk=cutlass.Array(cutlass.Float32, 2 * self.qk_row_slots, alignment=16),
            output=cutlass.Array(cutlass.Float32, self.o_fragment_slots, alignment=16),
            p_words=cutlass.Array(cutlass.Float32, self.p_words, alignment=16),
            row_sum_inv=cutlass.Array(cutlass.Float32, 2, alignment=8),
            row_lse=cutlass.Array(cutlass.Float32, 2, alignment=8),
            q_desc=wgmma_descriptor(sQ.base.subview(w * self.WG_ROWS * self.swizzle_chunk_elems)),
            k_desc=wgmma_descriptor(sK.base),
            v_desc=wgmma_descriptor(sV.base, mn_major=True, slab_rows=self.KV_TILE),
            softmax_params=self.softmax_setup(scale, anchor, partial_sum, alpha, self.bias_view(bias, bars, w) if cutlass.const_expr(self.has_bias) else None),
        )
        if cutlass.const_expr(self.alternate_mma):
            if w == 1:
                # Group 0 issues first. Each group then hands off after issue, before waiting on the result.
                prims.barrier_cta_arrive(self.bar_mma_base, 2 * cute.arch.THREADS_PER_WARPGROUP)
        self.walk_items(cta)
        if local_tid < cute.arch.WARP_SIZE:
            tma_store_wait(0)

    @cute.jit
    def _run_persistent(
        self, tma_q_desc, tma_k_desc, tma_v_desc, tma_o_desc, lse, scale, sQ, sK, sV, sO, bars, claim, wg, side_ports, bias=None, o_batch_smem=None
    ):
        """Persistent walk: _run_unit's register split, once per CTA, then the role over every item.

        All four WG0 warps must run setmaxnreg before warp 0 starts loading. ``claim`` is
        the claim counter's bundle (kernel), None without causal_claim; ``bias`` the bias bundle, None without has_bias.
        """
        if wg == 0:
            prims.setmaxregister(self.reg_budgets[0], prims.SetMaxRegisterAction.DECREASE)
            self.tmaldg_persistent(sQ, sK, sV, bars, tma_q_desc, tma_k_desc, tma_v_desc, claim, bias)
        else:
            prims.setmaxregister(self.reg_budgets[1], prims.SetMaxRegisterAction.INCREASE)
            self.compute_persistent(tma_o_desc, lse, scale, sQ, sK, sV, sO, bars, wg - 1, claim, side_ports, bias, o_batch_smem)

    @cute.jit
    def unit_work(self, tile, head, batch, n_batch, seq_q_lens, seq_kv_lens, o_scale=None, fp8_scales=None, block_tables=None, live_extents=None):
        q_base = tile * self.Q_TILE
        q_len, kv_len = cutlass.Int32(self.s_q), cutlass.Int32(self.s_kv)
        if cutlass.const_expr(self.dense_bounded):
            q_len, kv_len = live_extents
        q_rows = q_len
        # THD, as the D512 template decodes it: seq_kv_lens is the setup launch's Int32 metadata [seq_kv(B), cu_q(B+1),
        # cu_k(B+1), remap(B), live, ctr], then the maps at THD_MAPS_OFF: per-sequence clipped O in slots 0..B-1, and
        # the clamped K/V pair at B+1, B+2 (caller origins: per-sequence K at B+1..2B, V at 2B+1..3B, based at the
        # sequence, so kv_offset is 0 and a tile tail is TMA-OOB zeros). Packed K/V overhang reads the next sequence's
        # finite tokens, which the S mask zeroes (masked p is +0).
        k_desc_ptr, v_desc_ptr, o_desc_ptr = None, None, None
        q_offset, kv_offset, lse_offset = cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0)
        if cutlass.const_expr(self.thd_varlen):
            meta = seq_kv_lens
            q_end, q_offset = cutlass.Int32(meta[n_batch + batch + 1]), cutlass.Int32(meta[n_batch + batch])
            q_len = q_end - q_offset
            kv_len = cutlass.Int32(meta[batch])
            kv_offset = cutlass.Int32(meta[2 * n_batch + 1 + batch])
            base = cute.recast_ptr(seq_kv_lens.iterator + THD_MAPS_OFF(n_batch), dtype=cutlass.Int64).raw_ptr().tospace(cutlass.AddressSpace.generic)
            o_desc_ptr = base + batch * TENSOR_MAP_QWORDS
            k_desc_ptr = base + (n_batch + 1) * TENSOR_MAP_QWORDS
            v_desc_ptr = base + (n_batch + 2) * TENSOR_MAP_QWORDS
            lse_offset = q_offset
            kv_compact_off = kv_offset
            if cutlass.const_expr(self.thd_origins is not None):
                k_desc_ptr = base + (n_batch + 1 + batch) * TENSOR_MAP_QWORDS
                v_desc_ptr = base + (2 * n_batch + 1 + batch) * TENSOR_MAP_QWORDS
                kv_offset = cutlass.Int32(0)
                org = cute.make_tensor(
                    cute.recast_ptr(seq_kv_lens.iterator + thd_origins_off(n_batch), dtype=cutlass.Int64), cute.make_layout((5, n_batch), stride=(n_batch, 1))
                )
                q_offset = cutlass.Int32(thd_port_origin(org, origin_row(self.thd_origins, ROW_Q), batch, q_offset))
                lse_offset = cutlass.Int32(thd_port_origin(org, origin_row(self.thd_origins, ROW_STATS), batch, lse_offset))
        # Read lengths on device for this batch, including after graph replay.
        # Keep the same envelope clamps as the general Hopper implementation.
        if cutlass.const_expr(self.dense_q_lengths):
            q_len = cute.math.min(cute.math.max(cutlass.Int32(cutlass.make_array_view(seq_q_lens)[batch]), cutlass.Int32(0)), q_len)
        if cutlass.const_expr(self.dense_kv_lengths):
            kv_len = cute.math.min(cute.math.max(cutlass.Int32(cutlass.make_array_view(seq_kv_lens)[batch]), cutlass.Int32(0)), kv_len)
        bounds = compute_kv_loop_bounds(
            q_base,
            q_len,
            kv_len,
            self.window_left,
            self.mask_flags,
            self.KV_TILE,
            self.Q_TILE,
            bottom_right=self.kv_loop_bottom_right,
            window_right=self.window_right,
        )
        iterations = cute.math.max(cutlass.Int32(0), bounds.right - bounds.left)
        if cutlass.const_expr(self.dense_q_lengths or self.thd_varlen or self.dense_bounded):
            # All roles skip the same empty work. Compute still owns the declared
            # output rows and writes O=0 / Stats=-inf without waiting on Q or KV
            # (a THD tile past its sequence owns none).
            if q_base >= q_len:
                iterations = cutlass.Int32(0)
        fp8 = None
        if cutlass.const_expr(self.fp8):
            # The graph's per-tensor scales, each a one-element FP32 device tensor (scale_o and amax_o optional).
            descale_q, descale_k, descale_v, descale_s, scale_s, scale_o_t, amax_o = fp8_scales
            read = lambda t: cutlass.Float32(cutlass.make_array_view(t)[0])
            fp8 = SimpleNamespace(
                descale_q=read(descale_q),
                descale_k=read(descale_k),
                o_gain=read(descale_v) * read(descale_s) * read(scale_s) * cutlass.Float32(2.0**-self.P_CAST_LOG2),
                scale_o=read(scale_o_t) if cutlass.const_expr(scale_o_t is not None) else None,
                amax_o=amax_o,
            )
        return SimpleNamespace(
            fp8=fp8,
            batch=batch,
            head=head,
            kv_head=head // self.qh_per_kh,
            q_base=q_base,
            q_len=q_len,
            kv_len=kv_len,
            # Dense O rows end at S_q, the live one under overrides: rows past it may lie outside a run-sized buffer.
            q_output_limit=q_len if cutlass.const_expr(self.thd_varlen) else q_rows,
            iterations=iterations,
            kv_right=bounds.right,
            o_scale=o_scale,
            q_offset=q_offset,
            kv_offset=kv_offset,
            kv_compact_off=kv_compact_off if cutlass.const_expr(self.thd_varlen) else cutlass.Int32(0),
            lse_offset=lse_offset,
            k_desc_ptr=k_desc_ptr,
            v_desc_ptr=v_desc_ptr,
            o_desc_ptr=o_desc_ptr,
            block_table=block_tables[0] if cutlass.const_expr(block_tables is not None) else None,
            block_table_v=block_tables[1] if cutlass.const_expr(block_tables is not None) else None,
        )

    @cute.jit
    def _run_unit(
        self,
        tma_q_desc,
        tma_k_desc,
        tma_v_desc,
        tma_o_desc,
        lse,
        scale,
        seq_q_lens,
        seq_kv_lens,
        sQ,
        sK,
        sV,
        sO,
        bars,
        wg,
        tile,
        head,
        batch,
        bias=None,
        sRaw=None,
        o_scale=None,
        fp8_scales=None,
        block_tables=None,
        live_extents=None,
        score_max=None,
    ):
        """Resolve one (Q tile, head, batch) work tile and run this thread's role on it.

        ``wg`` selects the role -- WG0 load, WG1 and WG2 compute -- and each role sets its
        own register budget first. Nothing persists across units: every pipeline state
        starts from its own phase. ``bias`` is the bias bundle, None without has_bias.
        """
        work = self.unit_work(tile, head, batch, self.b, seq_q_lens, seq_kv_lens, o_scale, fp8_scales, block_tables, live_extents)
        if wg == 0:
            prims.setmaxregister(self.reg_budgets[0], prims.SetMaxRegisterAction.DECREASE)
            self.tmaldg_warp_group(sQ, sK, sV, bars, tma_q_desc, tma_k_desc, tma_v_desc, work, bias, sRaw)
        else:
            prims.setmaxregister(self.reg_budgets[1], prims.SetMaxRegisterAction.INCREASE)
            self.compute_warp_group(tma_o_desc, lse, scale, sQ, sK, sV, sO, bars, work, wg - 1, bias, score_max)

    @cute.kernel
    def kernel(
        self,
        tma_q_desc: cutlass.GridConstant[cuda.TensorMap],
        tma_k_desc: cutlass.GridConstant[cuda.TensorMap],
        tma_v_desc: cutlass.GridConstant[cuda.TensorMap],
        tma_o_desc: cutlass.GridConstant[cuda.TensorMap],
        lse,
        scale: cutlass.Float32,
        seq_q_lens,
        seq_kv_lens,
        claim_ctr,
        thd_batch,
        side_ports,
        tma_bias_desc: Optional[cutlass.GridConstant[cuda.TensorMap]],
        bias_batches,
        bias_heads,
        o_scale: Optional[cutlass.Float32],
        descale_q: Optional[cute.Tensor],
        descale_k: Optional[cute.Tensor],
        descale_v: Optional[cute.Tensor],
        descale_s: Optional[cute.Tensor],
        scale_s: Optional[cute.Tensor],
        scale_o: Optional[cute.Tensor],
        amax_o: Optional[cute.Tensor],
        block_table: Optional[cute.Tensor],
        block_table_v: Optional[cute.Tensor],
        live_extents,
        release_zero_arg: cutlass.Int32,
    ):
        """Run one work tile per CTA, or under ``persistent`` every item of the CTA's stride (of its units, under the
        paired walk; every item it claims, under causal_claim): allocate, decode, then run the three roles.

        Warp 0's elected lane initializes every barrier, and the default CTA barrier (id 0)
        publishes them before any role runs. ``claim_ctr`` is the meta pointer's Int32 view
        (prepared_host's ``seq_kv_lens``), whose word 0 is a claim-counter record's work-item
        counter in the caller's workspace; None on every other record. ``tma_bias_desc`` is a
        bias record's map over the ``(B_b, H_b, S_q, S_kv)`` bias, and ``bias_batches`` /
        ``bias_heads`` its batch and head extents (1 on a broadcast axis); each is None on every
        other record. ``o_scale`` is an ``o_scale`` record's V descale, None otherwise. ``release_zero_arg`` is
        tile_dsl.consume's release-zero, the last argument:
        the host passes the literal 0 and its one use is ``release_zero`` below
        (python/cudnn/AGENTS.md Rule 11: a compare or a branch on it lets the compiler fold the
        mask, and the claim ring's and the bias slots' loads are unordered again without any
        error).
        """
        if cutlass.const_expr(THD_PERSISTENT and not self.thd_setup_pdl):
            exit_if_dead_thd_cluster(seq_kv_lens, thd_batch, 1)
        rz = release_zero(release_zero_arg)
        fp8_scales = (descale_q, descale_k, descale_v, descale_s, scale_s, scale_o, amax_o) if cutlass.const_expr(self.fp8) else None
        # One typed Array per region. The tiles align to 1024 B, one SW128 swizzle atom (8
        # rows x 128 B) and what every WGMMA descriptor assumes; each mbarrier array to 16 B,
        # with a ring's stages 8 B apart.
        sQ_raw = cutlass.Array(self.storage_dtype, self.q_tile_elems, alignment=1024, space=cutlass.AddressSpace.smem)
        sK_raw = cutlass.Array(self.storage_dtype, self.KV_STAGES * self.k_tile_elems, alignment=1024, space=cutlass.AddressSpace.smem)
        sV_raw = cutlass.Array(self.storage_dtype, self.KV_STAGES * self.v_ring_elems, alignment=1024, space=cutlass.AddressSpace.smem)
        sO_raw = sQ_raw
        if cutlass.const_expr(self.o_in_v):
            sO_raw = sV_raw
        elif cutlass.const_expr(not self.o_in_q):
            sO_raw = cutlass.Array(self.out_dtype, self.o_tile_elems, alignment=1024, space=cutlass.AddressSpace.smem)
        # The bias slots (has_bias): one WG_ROWS x KV_TILE tile per compute warpgroup, written by WG0's TMA and read by
        # that warpgroup's lanes (load_bias_words). Allocated beside the other tiles, ahead of the barriers.
        sBias_raw = None
        if cutlass.const_expr(self.has_bias):
            sBias_raw = cutlass.Array(self.bias_dtype, 2 * self.bias_wg_elems, alignment=1024, space=cutlass.AddressSpace.smem)
        # FP8 K/V: RAW_STAGES raw K slots, then RAW_STAGES raw V slots, each one tile in 64-column SW64 slabs.
        sRaw_raw = None
        raw_bars = {}
        if cutlass.const_expr(self.low_bit_kv):
            sRaw_raw = cutlass.Array(self.kv_dtype, 2 * self.RAW_STAGES * self.k_tile_elems, alignment=1024, space=cutlass.AddressSpace.smem)
            raw_bars = dict(
                mb_raw_full=MBarrier(
                    cutlass.Array(cutlass.Int64, 2 * self.RAW_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                    stages=2 * self.RAW_STAGES,
                    init_count=1,
                    producer=Producer.TMA_LOAD,
                ),
                mb_raw_empty=MBarrier(
                    cutlass.Array(cutlass.Int64, 2 * self.RAW_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                    stages=2 * self.RAW_STAGES,
                    init_count=cute.arch.WARP_SIZE,
                    producer=Producer.THREAD,
                ),
            )
        # FP8 Q/K/V: RAW_STAGES raw V slots (TMA), each one V tile, that WG0's transposer warps turn into the V ring.
        if cutlass.const_expr(self.fp8):
            sRaw_raw = cutlass.Array(self.storage_dtype, self.RAW_STAGES * self.v_tile_elems, alignment=1024, space=cutlass.AddressSpace.smem)
            raw_bars = dict(
                mb_raw_full=MBarrier(
                    cutlass.Array(cutlass.Int64, self.RAW_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                    stages=self.RAW_STAGES,
                    init_count=1,
                    producer=Producer.TMA_LOAD,
                ),
                mb_raw_empty=MBarrier(
                    cutlass.Array(cutlass.Int64, self.RAW_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                    stages=self.RAW_STAGES,
                    init_count=self.TRANSPOSE_WARPS * cute.arch.WARP_SIZE,
                    producer=Producer.THREAD,
                ),
            )
        # FULL arrivals on the K/V rings: one elected expect-tx (TMA), or a converter warp's 32 lanes. FP8 Q/K/V: K is
        # TMA, V the transposer warps' lanes.
        kv_full_count = cute.arch.WARP_SIZE if self.low_bit_kv else 1
        kv_full_producer = Producer.THREAD if self.low_bit_kv else Producer.TMA_LOAD
        v_full_count, v_full_producer = kv_full_count, kv_full_producer
        if cutlass.const_expr(self.fp8):
            v_full_count, v_full_producer = self.TRANSPOSE_WARPS * cute.arch.WARP_SIZE, Producer.THREAD
        o_bars = {}
        if cutlass.const_expr(self.o_in_v):
            o_bars = dict(
                mb_o_empty=MBarrier(
                    cutlass.Array(cutlass.Int64, self.CLAIM_SLOTS, alignment=16, space=cutlass.AddressSpace.smem),
                    stages=self.CLAIM_SLOTS,
                    init_count=2 * cute.arch.WARPS_PER_WARPGROUP,
                    producer=Producer.THREAD,
                ),
            )
        bias_bars = {}
        if cutlass.const_expr(self.has_bias):
            bias_bars = dict(
                mb_bias_full=MBarrier(
                    cutlass.Array(cutlass.Int64, 2, alignment=16, space=cutlass.AddressSpace.smem),
                    stages=2,
                    init_count=1,
                    producer=Producer.TMA_LOAD,
                ),
                mb_bias_empty=MBarrier(
                    cutlass.Array(cutlass.Int64, 2, alignment=16, space=cutlass.AddressSpace.smem),
                    stages=2,
                    init_count=cute.arch.THREADS_PER_WARPGROUP,
                    producer=Producer.THREAD,
                ),
            )
        bars = Bars(
            mb_tma_q_full=MBarrier(
                cutlass.Array(cutlass.Int64, 1, alignment=16, space=cutlass.AddressSpace.smem),
                stages=1,
                init_count=1,
                producer=Producer.TMA_LOAD,
            ),
            mb_tma_q_empty=MBarrier(
                cutlass.Array(cutlass.Int64, 1, alignment=16, space=cutlass.AddressSpace.smem),
                stages=1,
                init_count=2 * cute.arch.WARPS_PER_WARPGROUP,
                producer=Producer.THREAD,
            ),
            mb_tma_k_full=MBarrier(
                cutlass.Array(cutlass.Int64, self.KV_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=self.KV_STAGES,
                init_count=kv_full_count,
                producer=kv_full_producer,
            ),
            mb_tma_k_empty=MBarrier(
                cutlass.Array(cutlass.Int64, self.KV_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=self.KV_STAGES,
                init_count=2 * cute.arch.WARPS_PER_WARPGROUP,
                producer=Producer.THREAD,
            ),
            mb_tma_v_full=MBarrier(
                cutlass.Array(cutlass.Int64, self.KV_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=self.KV_STAGES,
                init_count=v_full_count,
                producer=v_full_producer,
            ),
            mb_tma_v_empty=MBarrier(
                cutlass.Array(cutlass.Int64, self.KV_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=self.KV_STAGES,
                init_count=2 * cute.arch.WARPS_PER_WARPGROUP,
                producer=Producer.THREAD,
            ),
            **o_bars,
            **bias_bars,
            **raw_bars,
        )
        # The claim counter's bundle (causal_claim): the workspace counter, the two-slot id ring and its FULL (the
        # producer warp's lane 0) and EMPTY (lane 0 of each compute warp, through tile_dsl.consume)
        # mbarriers, and the release-zero of that arrive. None otherwise.
        o_batch_smem = None
        if cutlass.const_expr(self.thd_origins is not None and self.persistent and self.HEAD_V <= 128):
            o_batch_smem = cutlass.Array(cutlass.Int32, 2, alignment=8, space=cutlass.AddressSpace.smem)
        claim = None
        if cutlass.const_expr(self.causal_claim):
            ctr = Pointer(claim_ctr.iterator.raw_ptr(), dtype=cutlass.Int32)
            schedule = None
            if cutlass.const_expr(THD_PERSISTENT and not self.thd_setup_pdl):
                ctr = ctr + THD_CTR_OFF(thd_batch)
                schedule = (seq_kv_lens, thd_batch, seq_kv_lens[THD_LIVE_OFF(thd_batch)])
            elif cutlass.const_expr(THD_PERSISTENT):
                ctr = ctr + THD_CTR_OFF(thd_batch)
            claim = SimpleNamespace(
                rz=rz,
                schedule=schedule,
                ctr=ctr,
                slot=cutlass.Array(cutlass.Int32, self.CLAIM_SLOTS * self.CLAIM_SLOT_WORDS, alignment=16, space=cutlass.AddressSpace.smem),
                full=MBarrier(
                    cutlass.Array(cutlass.Int64, self.CLAIM_SLOTS, alignment=16, space=cutlass.AddressSpace.smem),
                    stages=self.CLAIM_SLOTS,
                    init_count=1,
                    producer=Producer.THREAD,
                ),
                empty=MBarrier(
                    cutlass.Array(cutlass.Int64, self.CLAIM_SLOTS, alignment=16, space=cutlass.AddressSpace.smem),
                    stages=self.CLAIM_SLOTS,
                    init_count=2 * cute.arch.WARPS_PER_WARPGROUP,
                    producer=Producer.THREAD,
                ),
            )
        # The TMA views, built once. Only their TMA fields are consumed: SmemTile.desc()
        # builds a tcgen05 descriptor, so the Hopper descriptors come from the raw Arrays
        # (compute_warp_group). O is indexed by warpgroup half, K and V by ring stage.
        sQ = SmemTile(
            base=sQ_raw,
            elems_per_stage=self.q_tile_elems,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            tma_loads_per_tile=self.qk_swizzle_chunks,
            tma_granu_elems=self.swizzle_chunk_elems,
            tma_subtile_stride_elems=self.q_slab_elems,
        )
        sK = SmemTile(
            base=sK_raw,
            elems_per_stage=self.k_tile_elems,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            tma_loads_per_tile=self.qk_swizzle_chunks,
            tma_granu_elems=self.swizzle_chunk_elems,
            tma_subtile_stride_elems=self.kv_slab_elems,
            stages=self.KV_STAGES,
        )
        sV = SmemTile(
            base=sV_raw,
            elems_per_stage=self.v_ring_elems,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            tma_loads_per_tile=self.vo_swizzle_chunks,
            tma_granu_elems=self.swizzle_chunk_elems,
            tma_subtile_stride_elems=self.kv_slab_elems,
            stages=self.KV_STAGES,
        )
        sO = SmemTile(
            base=sO_raw,
            elems_per_stage=self.wg_tile_elems,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            tma_loads_per_tile=self.o_swizzle_chunks,
            tma_granu_elems=self.o_chunk_elems,
            tma_subtile_stride_elems=self.q_slab_elems if self.o_in_q else self.o_slab_elems,
        )
        # The raw slots share the rings' logical subtiles (convert_fp8_smem_tile); only their element width differs.
        sRaw = None
        if cutlass.const_expr(self.fp8):
            sRaw = SmemTile(
                base=sRaw_raw,
                elems_per_stage=self.v_tile_elems,
                leading_byte_offset=0,
                stride_byte_offset=0,
                layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
                tma_loads_per_tile=self.vo_swizzle_chunks,
                tma_granu_elems=self.swizzle_chunk_elems,
                tma_subtile_stride_elems=self.kv_slab_elems,
                stages=self.RAW_STAGES,
            )
        if cutlass.const_expr(self.low_bit_kv):
            sRaw = SmemTile(
                base=sRaw_raw,
                elems_per_stage=self.k_tile_elems,
                leading_byte_offset=0,
                stride_byte_offset=0,
                layout=prims.Tcgen05SmemSwizzle.SWIZZLE_64B,
                tma_loads_per_tile=self.qk_swizzle_chunks,
                tma_granu_elems=self.swizzle_chunk_elems,
                tma_subtile_stride_elems=self.kv_slab_elems,
            )
        if cute.arch.make_warp_uniform(cute.arch.warp_idx()) == 0:
            if prims.elect_sync():
                bars.mb_tma_q_full.init()
                if cutlass.const_expr(self.thd_origins is not None and self.persistent and self.HEAD_V <= 128):
                    o_batch_smem[0] = cutlass.Int32(-1)
                    o_batch_smem[1] = cutlass.Int32(-1)
                bars.mb_tma_q_empty.init()
                if cutlass.const_expr(self.o_in_v):
                    for slot in cutlass.range_constexpr(self.CLAIM_SLOTS):
                        bars.mb_o_empty[slot].init()
                for stage in cutlass.range_constexpr(self.KV_STAGES):
                    bars.mb_tma_k_full[stage].init()
                    bars.mb_tma_k_empty[stage].init()
                    bars.mb_tma_v_full[stage].init()
                    bars.mb_tma_v_empty[stage].init()
                if cutlass.const_expr(self.causal_claim):
                    for slot in cutlass.range_constexpr(self.CLAIM_SLOTS):
                        claim.full[slot].init()
                        claim.empty[slot].init()
                if cutlass.const_expr(self.has_bias):
                    for slot in cutlass.range_constexpr(2):
                        bars.mb_bias_full[slot].init()
                        bars.mb_bias_empty[slot].init()
                if cutlass.const_expr(self.low_bit_kv):
                    for slot in cutlass.range_constexpr(2 * self.RAW_STAGES):
                        bars.mb_raw_full[slot].init()
                        bars.mb_raw_empty[slot].init()
                if cutlass.const_expr(self.fp8):
                    for slot in cutlass.range_constexpr(self.RAW_STAGES):
                        bars.mb_raw_full[slot].init()
                        bars.mb_raw_empty[slot].init()
        prims.fence_mbarrier_init()
        prims.barrier_cta_sync()
        if cutlass.const_expr(self.thd_setup_pdl):
            wait_on_dependent_grids()
            exit_if_dead_thd_cluster(seq_kv_lens, thd_batch, 1)
            claim.schedule = (seq_kv_lens, thd_batch, seq_kv_lens[THD_LIVE_OFF(thd_batch)])
        # The bias bundle (has_bias): the slots as a two-stage SW128 tile (one stage per compute warpgroup, two 64-key
        # slabs each, as an O half), the map, the plane extents and the release-zero of the slots' EMPTY arrives.
        bias = None
        if cutlass.const_expr(self.has_bias):
            bias = SimpleNamespace(
                tile=SmemTile(
                    base=sBias_raw,
                    elems_per_stage=self.bias_wg_elems,
                    leading_byte_offset=0,
                    stride_byte_offset=0,
                    layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
                    tma_loads_per_tile=self.KV_TILE // self.swizzle_chunk_elems,
                    tma_granu_elems=self.swizzle_chunk_elems,
                    tma_subtile_stride_elems=self.bias_slab_elems,
                    stages=2,
                ),
                tma_desc=tma_bias_desc,
                batches=bias_batches,
                heads=bias_heads,
                rz=rz,
            )
        if cutlass.const_expr(self.persistent):
            # Persistent: every role walks this CTA's items (at most one CTA per SM, __call__).
            wg = cute.arch.make_warp_uniform(cute.arch.warp_idx()) // cute.arch.WARPS_PER_WARPGROUP
            self._run_persistent(tma_q_desc, tma_k_desc, tma_v_desc, tma_o_desc, lse, scale, sQ, sK, sV, sO, bars, claim, wg, side_ports, bias, o_batch_smem)
        else:
            # One (Q tile, head, batch) work tile per CTA; the LPT policies unflatten the single
            # grid axis they launch.
            tile, head, batch = cute.arch.block_idx()
            if cutlass.const_expr(self.sched_policy == SCHED_LPT_L2):
                # As the D512 template: a block holds a power of two of whole KV groups -- one KV
                # head and the query heads reading it -- within the budget; 0 bytes means one
                # group. lpt_l2_tile_coords floors its per-group bytes and group count at 1, so
                # its wrapping Int32 product cannot matter.
                row_bytes = self.kv_row_bytes
                groups = SCHED_L2_BUDGET_BYTES // max(1, self.s_kv * row_bytes)
                l2_bytes = (1 << groups.bit_length() - 1) * self.s_kv * row_bytes if groups > 1 else 0
                tile, head, batch = lpt_l2_tile_coords(
                    tile,
                    cutlass.Int32(self.heads),
                    cutlass.Int32(self.b),
                    cutlass.Int32(self.q_tiles),
                    self.qh_per_kh,
                    cutlass.Int32(self.s_kv),
                    row_bytes,
                    l2_bytes,
                )
            elif cutlass.const_expr(self.sched_policy != SCHED_NATURAL):
                tile, head, batch = lpt_tile_coords(tile, cutlass.Int32(self.heads), cutlass.Int32(self.b), cutlass.Int32(self.q_tiles))
            wg = cute.arch.make_warp_uniform(cute.arch.warp_idx()) // cute.arch.WARPS_PER_WARPGROUP
            self._run_unit(
                tma_q_desc,
                tma_k_desc,
                tma_v_desc,
                tma_o_desc,
                lse,
                scale,
                seq_q_lens,
                seq_kv_lens,
                sQ,
                sK,
                sV,
                sO,
                bars,
                wg,
                tile,
                head,
                batch,
                bias,
                sRaw,
                o_scale,
                fp8_scales,
                (block_table, block_table_v) if cutlass.const_expr(self.page_size > 0) else None,
                live_extents,
                side_ports[1],
            )

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        o: cute.Tensor,
        lse: Optional[cute.Tensor],
        sinks: Optional[cute.Tensor],
        seq_q_lens: cute.Tensor,
        seq_kv_lens: cute.Tensor,
        scale: cutlass.Float32,
        thd_max_sq: cutlass.Int32,
        thd_q_lens: Optional[cute.Tensor],
        thd_kv_lens: Optional[cute.Tensor],
        thd_lens_form: Optional[cutlass.Int32],
        thd_ro_q: Optional[cute.Tensor],
        thd_ro_k: Optional[cute.Tensor],
        thd_ro_v: Optional[cute.Tensor],
        thd_ro_o: Optional[cute.Tensor],
        thd_ro_lse: Optional[cute.Tensor],
        stream: cuda_driver.CUstream,
        block_table: Optional[cute.Tensor] = None,
        block_table_v: Optional[cute.Tensor] = None,
        o_scale: Optional[cutlass.Float32] = None,
        sf_k: Optional[cute.Tensor] = None,
        sf_v: Optional[cute.Tensor] = None,
        bias: Optional[cute.Tensor] = None,
        fp8_scales: Optional[tuple] = None,
        thd_schedule=None,
        score_max=None,
        score_sum_exp=None,
    ) -> None:
        """Build the port maps and launch the kernel.

        The prepared host validates runtime buffers and supplies views over caller storage.
        Packed plans read device lengths, per-port ragged offsets and the THD schedule.
        A dense claim-counter record without lengths uses the first workspace word as its
        work-item counter, reset on the launch stream before each execution.

        :param q: Query view ``(B, H_q, S_q, D_qk)`` over the caller's strides.
        :param k: Key view ``(B, H_kv, S_kv, D_qk)`` for nonpaged attention.
        :param v: Value view ``(B, H_kv, S_kv, D_v)`` for nonpaged attention.
        :param o: Output view ``(B, H_q, S_q, D_v)``, written in place.
        :param lse: Optional FP32 Stats, in natural log units or base 2 under ``stats_log2``.
        :param score_max: Optional FP32 per-row maximum in natural units. Dense D192/V128
            uses independent strides. Packed outputs share one Stats layout and offset tensor.
        :param score_sum_exp: Optional packed FP32 sum of shifted exponentials.
        :param scale: The host softmax scale in natural units; the kernel folds ``log2(e)``
            itself. Its sign must match ``scale_mode``.
        :param stream: CUDA stream of the launch.
        :param o_scale: The V descale of an ``o_scale`` record, ``None`` otherwise. ``sf_k`` and ``sf_v`` (the D512
            template's NVFP4 block scales) are always ``None`` here.
        :param bias: ``has_bias`` only: the ``(B_b, H_b, S_q, S_kv)`` additive bias in the Q/K/V
            dtype, B_b and H_b each 1 or the full extent, its key dim contiguous, its base and
            live outer pitches 16-byte aligned (prepared_host.host_bias; the binder checks them).
            ``None`` otherwise.
        """

        def port_tma_desc(tensor, rows, stride_order, swizzle=self.tma_swizzle, box_cols=self.swizzle_chunk_elems):
            box = (1, 1, rows, box_cols)
            if cutlass.const_expr(self.thd_varlen):
                # THD maps are (H, tokens, D) over the packed total; a zero-extent map is invalid, so keep one unread token.
                tokens = cute.math.max(cutlass.Int32(tensor.shape[2]), cutlass.Int32(1))
                tensor = cute.make_tensor(tensor.iterator, cute.make_layout((tensor.shape[1], tokens, tensor.shape[3]), stride=tensor.stride[1:]))
                box = box[1:]
            return cuda.create_tensor_map_tiled_from_view(tensor, box_dims=box, stride_order=stride_order, swizzle=swizzle)

        if cutlass.const_expr(self.o_scale != (o_scale is not None)):
            raise ValueError("prefill_d128_f16_sm90: o_scale must be provided exactly when the kernel is configured with it")
        # FP8 K/V boxes keep the rings' 64-column slabs at half the bytes: 64-byte rows, the 64-byte swizzle.
        kv_swizzle = cuda.TensorMapSwizzle.s64b if cutlass.const_expr(self.low_bit_kv) else self.tma_swizzle
        tma_q_desc, tma_k_desc, tma_v_desc, tma_o_desc = (
            port_tma_desc(q, self.Q_TILE, self.tma_orders[0]),
            port_tma_desc(k, self.kv_tma_rows, self.tma_orders[1], kv_swizzle),
            port_tma_desc(v, self.kv_tma_rows, self.tma_orders[2], kv_swizzle),
            port_tma_desc(o, self.WG_ROWS, self.tma_orders[3], box_cols=self.o_chunk_elems),
        )
        if cutlass.const_expr(self.fp8 != (fp8_scales is not None)):
            raise ValueError(
                "prefill_d128_f16_sm90: fp8_scales (descale_q, descale_k, descale_v, descale_s, scale_s, scale_o, amax_o) bind exactly an FP8 graph"
            )
        # The LPT policies launch the same tiles on one axis, which kernel unflattens; a persistent record launches at most
        # one CTA per SM and never more than the items, and each CTA walks its items.
        n_batch = cutlass.Int32(self.b)
        schedule = None
        grid = (self.q_tiles, self.heads, self.b)
        if cutlass.const_expr(self.sched_policy != SCHED_NATURAL):
            grid = (self.q_tiles * self.heads * self.b, 1, 1)
        if cutlass.const_expr(self.persistent):
            grid = (self.n_ctas, 1, 1)
        live_extents = None
        if cutlass.const_expr(self.dense_bounded):
            # The bound views carry the live (B, S_q, S_kv); the binder keeps each within its declaration.
            live_extents = (cutlass.Int32(q.shape[2]), cutlass.Int32(k.shape[2]))
            grid = ((live_extents[0] + self.Q_TILE - 1) // self.Q_TILE, self.heads, cutlass.Int32(q.shape[0]))
        if cutlass.const_expr(self.thd_varlen):
            meta_words = thd_meta_words(self.b, self.thd_origins is not None)
            if cutlass.const_expr(tuple(seq_kv_lens.shape) != (meta_words,)):
                raise ValueError(f"prefill_d128_f16_sm90: THD seq_kv_lens must be the ({meta_words},) metadata tensor")
            q_tiles = (thd_max_sq + self.Q_TILE - 1) // self.Q_TILE
            if cutlass.const_expr(self.persistent):
                n_batch, units = thd_schedule
                grid = (units, 1, 1)
                schedule = (cutlass.Int32(self.heads), cutlass.Int32(self.Q_TILE), units)
            else:
                grid = (q_tiles, cutlass.Int32(self.heads), n_batch)
        # The THD setup launch, as the D512 template issues it (one elected thread, one GENERIC->TENSORMAP release;
        # stream order publishes it before the attention launch, whose TMA issuers acquire).
        if cutlass.const_expr(self.thd_origins is not None):
            stats = lse
            if cutlass.const_expr(stats is None):
                stats = score_max if cutlass.const_expr(score_max is not None) else score_sum_exp
            capacities = (q.shape[2], k.shape[2], v.shape[2], o.shape[2], stats.shape[2] if cutlass.const_expr(stats is not None) else cutlass.Int32(0))
            token_strides = tuple(cutlass.Int64(t.stride[2]) for t in (q, k, v, o)) + (
                cutlass.Int64(stats.stride[2]) if cutlass.const_expr(stats is not None) else cutlass.Int64(1),
            )
            build_thd_origin_setup_kernel(
                k,
                v,
                o,
                tma_o_desc,
                tma_k_desc,
                tma_v_desc,
                cute.make_tensor(
                    cute.recast_ptr(seq_kv_lens.iterator + THD_MAPS_OFF(n_batch), dtype=cutlass.Int64),
                    cute.make_layout((thd_origin_maps(n_batch) * TENSOR_MAP_QWORDS,), stride=(1,)),
                ),
                cute.make_tensor(
                    cute.recast_ptr(seq_kv_lens.iterator + thd_origins_off(n_batch), dtype=cutlass.Int64), cute.make_layout((5, n_batch), stride=(n_batch, 1))
                ),
                seq_kv_lens,
                thd_q_lens,
                thd_kv_lens,
                thd_lens_form,
                n_batch,
                thd_ro_q,
                thd_ro_k,
                thd_ro_v,
                thd_ro_o,
                thd_ro_lse,
                token_strides,
                capacities,
                self.thd_origins,
                False,
                False,
                schedule,
                self.thd_setup_pdl,
                self.KV_TILE if self.persistent and self.b > 8 else 0,
            ).launch(grid=(1, 1, 1), block=(THD_SETUP_THREADS, 1, 1), stream=stream)
        elif cutlass.const_expr(self.thd_varlen):
            build_thd_meta_o_descs_kernel(
                o,
                tma_o_desc,
                tma_k_desc,
                tma_v_desc,
                cute.make_tensor(
                    cute.recast_ptr(seq_kv_lens.iterator + THD_MAPS_OFF(n_batch), dtype=cutlass.Int64),
                    cute.make_layout(((n_batch + 3) * TENSOR_MAP_QWORDS,), stride=(1,)),
                ),
                seq_kv_lens,
                thd_q_lens,
                thd_kv_lens,
                thd_lens_form,
                cutlass.Int32(self.heads),
                n_batch,
                cutlass.Int64(o.stride[2]),
                cutlass.Int32(self.Q_TILE),
                grid[0] if cutlass.const_expr(self.persistent) else q_tiles * cutlass.Int32(self.heads) * n_batch,
                clamp_kv=True,
                rank_by_kv=self.persistent,
                release_dependents=self.thd_setup_pdl,
            ).launch(grid=(1, 1, 1), block=(THD_SETUP_THREADS, 1, 1), stream=stream)
        if cutlass.const_expr(self.has_sink != (sinks is not None)):
            raise ValueError("prefill_d128_f16_sm90: sink binding disagrees with has_sink")
        if cutlass.const_expr(self.has_bias != (bias is not None)):
            raise ValueError("prefill_d128_f16_sm90: bias must be provided exactly when the kernel is configured with has_bias")
        # Static bias extents must match the declared plane; the pointer host's are runtime values the binder checked.
        if cutlass.const_expr(
            bias is not None and any(isinstance(extent, int) and extent != size for extent, size in zip(bias.shape[2:], (self.s_q, self.s_kv)))
        ):
            raise ValueError(
                f"prefill_d128_f16_sm90: bias must be (1|B, 1|H_q, S_q, S_kv) with (S_q, S_kv) = ({self.s_q}, {self.s_kv}); got {tuple(bias.shape)}"
            )
        # A bias record's map: keys innermost, then rows, heads and batches; one box is a compute warpgroup's 64 rows of
        # one 64-key SW128 slab. A broadcast axis has extent 1 (its coordinate is always 0, load_bias_tile).
        tma_bias_desc, bias_batches, bias_heads = None, None, None
        if cutlass.const_expr(bias is not None):
            tma_bias_desc = cuda.create_tensor_map_tiled_from_view(
                bias, box_dims=(1, 1, self.WG_ROWS, self.swizzle_chunk_elems), stride_order=(3, 2, 1, 0), swizzle=self.tma_swizzle
            )
            bias_batches, bias_heads = cutlass.Int32(bias.shape[0]), cutlass.Int32(bias.shape[1])
        # The declared problem sizes the grid, the KV-head addressing and the Stats store, so
        # each operand must carry it.
        ports = (("Q", q, self.h_q, self.s_q), ("K", k, self.h_kv, self.s_kv), ("V", v, self.h_kv, self.s_kv), ("O", o, self.h_q, self.s_q))
        if cutlass.const_expr(lse is not None):
            ports = (*ports, ("LSE", lse, self.h_q, self.s_q))
        for name, tensor, heads, tokens in ports:
            # THD ports are (1, H, T): the packed total, not the declared envelope.
            declared = (1, heads) if cutlass.const_expr(self.thd_varlen) else (self.b, heads, tokens)
            if cutlass.const_expr(self.page_size > 0 and name in ("K", "V")):
                declared = (tensor.shape[0], heads, self.page_size)  # the page pool: (pages, H_kv, page)
            if cutlass.const_expr(any(isinstance(extent, int) and extent != size for extent, size in zip(tensor.shape, declared))):
                raise ValueError(f"prefill_d128_f16_sm90: {name} shape {tuple(tensor.shape)} disagrees with the declared (B, H, S) = {declared}")
        # min_blocks_per_mp=1 emits .minnctapersm 1, which keeps the setmaxnreg split live
        # (python/cudnn/AGENTS.md: without it ptxas may drop every setmaxnreg silently).
        claim_ctr = seq_kv_lens if cutlass.const_expr(self.causal_claim) else None
        # The release-zero (tile_dsl.consume, kernel's last argument): the literal 0, the only value ever passed.
        q_lengths = seq_q_lens if cutlass.const_expr(self.dense_q_lengths) else None
        kv_lengths = seq_kv_lens if cutlass.const_expr(self.dense_kv_lengths or self.thd_varlen) else None
        self.kernel(
            tma_q_desc,
            tma_k_desc,
            tma_v_desc,
            tma_o_desc,
            lse,
            scale,
            q_lengths,
            kv_lengths,
            claim_ctr,
            n_batch if cutlass.const_expr(THD_PERSISTENT) else None,
            (sinks, score_max, score_sum_exp),
            tma_bias_desc,
            bias_batches,
            bias_heads,
            o_scale,
            *(fp8_scales if cutlass.const_expr(fp8_scales is not None) else (None,) * 7),
            block_table if cutlass.const_expr(self.page_size > 0) else None,
            block_table_v if cutlass.const_expr(self.page_size > 0) else None,
            live_extents,
            cutlass.Int32(0),
        ).launch(grid=grid, block=(self.threads_per_cta, 1, 1), stream=stream, min_blocks_per_mp=1, use_pdl=self.thd_setup_pdl)


def compile(  # noqa: A001
    b: int,
    h_q: int,
    h_kv: int,
    s_q: int,
    s_kv: int,
    q_stride: tuple[int, int, int, int],
    k_stride: tuple[int, int, int, int],
    v_stride: tuple[int, int, int, int],
    o_stride: tuple[int, int, int, int],
    lse_stride: Optional[tuple[int, int, int]] = None,
    *,
    target: str = "sm_90a",
    d_qk: int = 128,
    d_v: int = 128,
    persistent_ctas: int = 0,
) -> Callable:
    """Compile one declared problem at plan build time.

    The D512 template's signature: ``(b, h_q, h_kv, s_q, s_kv)`` is the declared problem
    that sizes the grid, ``q_stride`` .. ``o_stride`` each port's element strides in
    ``(B, H, S, D)`` mode order and ``lse_stride`` the ``(B, H_q, S_q)`` Stats strides of a
    ``has_lse`` template. The result exposes the positional pointer ABI in
    ``prepared_host.host``. ``(d_qk, d_v)`` must be a ``config_sm90.multi_q_geometry`` key (``FP8_GEOMETRY`` for an FP8 graph); this
    front coerces them to plain ints, because ``template_key`` refuses a non-plain argument.
    ``persistent_ctas`` caps a persistent record's grid (SdpaFwdDslSm90 sizes it to the
    SM count, as SM120 D512 does): positive exactly when ``PARAMS.persistent``, else 0, so
    a one-tile-per-CTA key never names a device.
    """
    served = FP8_GEOMETRY if PARAMS.dtype_qkv in (DTYPE_E4M3, DTYPE_E5M2) else multi_q_geometry(PARAMS.thd_varlen, PARAMS.has_score_max)
    if (d_qk, d_v) not in served:
        raise ValueError(f"prefill_d128_f16_sm90: serves (D_QK, D_V) in {sorted(served)}; got D_QK={d_qk}/D_V={d_v}")
    if isinstance(persistent_ctas, bool) or int(persistent_ctas) < 0 or PARAMS.persistent != (int(persistent_ctas) > 0):
        raise ValueError(
            "prefill_d128_f16_sm90: persistent_ctas must be positive exactly when the record is persistent; "
            f"got {persistent_ctas!r} with persistent={PARAMS.persistent}"
        )
    if PARAMS.thd_varlen and not PARAMS.causal_walk and not PARAMS.has_bias:
        # THD reads every length from the setup metadata and sizes its grid at launch, so the declared S never reaches
        # the build: a shape override's declarations share one compile.
        s_q = s_kv = 0
        if PARAMS.persistent:
            # A persistent launch takes its live batch at the call. The declared B still picks reuse_q
            # (B x H_q within the CTA cap) and the compact-K/V arm (B > 8), so B keys as the smallest batch with both.
            canonical = 9 if b > 8 else 1
            if b * h_q > persistent_ctas:
                canonical = max(canonical, persistent_ctas // h_q + 1)
            b = canonical
    elif PARAMS.dense_bounded and PARAMS.sched_policy == SCHED_NATURAL and not PARAMS.persistent and not PARAMS.has_bias and b > 1:
        # A bounded NATURAL launch takes its grid and lengths from the bound views and every stride at runtime: the
        # declaration reaches the build only through the TMA mode order, so declarations that share that order share one
        # compile. A one-sequence batch orders its modes differently and keeps its declared key.
        def ranked(stride, shape):
            out = [0, 0, 0, 1]
            for rank, mode in enumerate(sorted(range(3), key=lambda mode: (stride[mode], shape[mode], mode))):
                out[mode] = rank + 2
            return tuple(out)

        q_stride, o_stride = ranked(q_stride, (b, h_q, s_q)), ranked(o_stride, (b, h_q, s_q))
        k_stride, v_stride = ranked(k_stride, (b, h_kv, s_kv)), ranked(v_stride, (b, h_kv, s_kv))
        b, s_q, s_kv, lse_stride = 2, 0, 0, None
    return _compile(
        b,
        h_q,
        h_kv,
        s_q,
        s_kv,
        q_stride,
        k_stride,
        v_stride,
        o_stride,
        lse_stride,
        target=target,
        d_qk=int(d_qk),
        d_v=int(d_v),
        persistent_ctas=int(persistent_ctas),
    )


# No argument-only lru_cache here: compiled_cache keys reuse by device and records the entry each graph build serializes.
def _compile(b, h_q, h_kv, s_q, s_kv, q_stride, k_stride, v_stride, o_stride, lse_stride, *, target, d_qk, d_v, persistent_ctas):
    """Build the compiled launcher for :func:`compile`.

    ``compiled_cache`` persists it across processes.
    """
    # First statement: the key is exactly these parameters plus the template's source
    # digest.
    _cache_key = _template_key(globals(), locals(), "compile")
    kernel = SM90FusedMultiHeadAttentionForward(
        (b, h_q, h_kv, s_q, s_kv),
        in_dtype=STORAGE_DTYPE,
        out_dtype=OUT_DTYPE,
        is_causal=PARAMS.causal,
        sched_policy=PARAMS.sched_policy,
        # config_sm90 spells the alignment a causal graph implies as None (validate_params).
        bottom_right=PARAMS.causal if PARAMS.bottom_right is None else PARAMS.bottom_right,
        qh_per_kh=PARAMS.qh_per_kh,
        scale_mode=PARAMS.scale_mode,
        stats_log2=PARAMS.stats_log2,
        intra_wg_overlap=PARAMS.intra_wg_overlap,
        persistent=PARAMS.persistent,
        persistent_ctas=persistent_ctas,
        causal_walk=PARAMS.causal_walk,
        causal_claim=PARAMS.causal_claim,
        seq_q_lens_present=PARAMS.seq_q_lens_present,
        seq_kv_lens_present=PARAMS.seq_kv_lens_present,
        has_bias=PARAMS.has_bias,
        bias_fp32=PARAMS.bias_fp32,
        batch_invariant=PARAMS.batch_invariant,
        head_dims=(d_qk, d_v),
        kv_dtype=KV_DTYPE,
        o_scale=PARAMS.o_scale,
        thd_varlen=PARAMS.thd_varlen,
        thd_origins=PARAMS.thd_origins,
        kv_tile=PARAMS.kv_tile,
        page_size=PARAMS.page_size,
        window_left=PARAMS.window_left,
        window_right=PARAMS.window_right,
        has_sink=PARAMS.has_sink,
        runtime_scale=PARAMS.runtime_scale,
        dense_bounded=PARAMS.dense_bounded,
    )

    # Axis order is plan metadata, shared by descriptor construction and kernel
    # coordinates: D first, then the other modes by stride. Physical strides are Int64
    # runtime leaves in the pointer host.
    def order(stride, shape):
        if PARAMS.thd_varlen:
            # THD views are (H, tokens, D), heads inside tokens (the D512 template's order).
            return (2, 0, 1)
        return (3, *sorted(range(3), key=lambda mode: (stride[mode], shape[mode], mode)))

    kernel.tma_orders = tuple(
        order(stride, shape)
        for stride, shape in ((q_stride, (b, h_q, s_q)), (k_stride, (b, h_kv, s_kv)), (v_stride, (b, h_kv, s_kv)), (o_stride, (b, h_q, s_q)))
    )
    kernel.thd_lse_head_stride = int(lse_stride[1]) if PARAMS.thd_varlen and lse_stride else 0
    lse_head_major = bool(PARAMS.thd_varlen and lse_stride and thd_stats_packing(lse_stride[1], lse_stride[2], h_q) == "head_major")
    fp8 = PARAMS.dtype_qkv in (DTYPE_E4M3, DTYPE_E5M2)
    kernel.writes_lse = PARAMS.has_lse
    scores = (PARAMS.has_score_max, PARAMS.has_score_sum_exp) if PARAMS.has_score_max or PARAMS.has_score_sum_exp else None
    return compile_host(
        kernel,
        STORAGE_DTYPE,
        d_qk,
        d_v,
        PARAMS.has_lse or (PARAMS.thd_varlen and scores is not None),
        lse_head_major,
        _cache_key,
        target,
        bias_dtype=kernel.bias_dtype,
        kv_dtype=KV_DTYPE,
        fp8_out=OUT_DTYPE if fp8 else None,
        has_amax=PARAMS.has_amax,
        scores=scores,
    )


SM90FusedMultiHeadAttentionForward.kernel.set_name_prefix("cudnn_sdpa_fwd_sm90_d128_multi_q")
