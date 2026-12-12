# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The attention gate + row quantization DECODE kernel (bf16 in; E4M3 codes and one fp32 scale per row out; one launch): per row
the gated value ``y = bf16(attn x sigmoid(gate))`` quantized to E4M3 under the row's own scale, the row maximum of ``|y|`` over
448 with a floor.  Config in ``gate_row_quant_decode_config.py``, the host entry in
``attention_gate/frost/gate_row_quant_decode.py``.  Arch-portable PTX (global loads / stores, ``mul.f32``, ``add.f32``,
``ex2.approx.f32``, ``div.full.f32``, ``max.f32``, ``div.rn.f32``, ``min.xorsign.abs.f32``, ``cvt``, ``bar.sync``,
``griddepcontrol``) except the warp maximum, which ``tile_dsl.rowwise.block_reduce`` spells per target; the arch axis is an
admission fact of the host entry, not a directory.

THREAD BLOCK: one per row; ``cfg.THREADS = cfg.WIDTH / 8`` threads in ``cfg.WARPS`` FULL warps.  Thread ``t`` owns the eight
contiguous elements ``8 t .. 8 t + 7`` of its row and their eight code bytes.  Every thread has the same role; thread 0
additionally stores the row's scale.

PIPELINE, in order, for every thread:

1. ``griddepcontrol.launch_dependents`` under ``cfg.PDL_RELEASE`` -- the kernel's first statement.
2. ``griddepcontrol.wait`` under ``cfg.PDL``.
3. Two 128-bit global loads: eight bf16 values of ``attn`` and eight of ``gate``; bf16 -> fp32 is exact.
4. Per element: ``t = g x c`` with ``c`` the bits ``0xBFB8AA3B`` (``fp32(-log2 e)``); ``e = ex2.approx.f32(t)``; ``d = e + 1``;
   ``s = div.full.f32(1, d)``; ``p = a x s``.  Then ``y = bf16(p)``, nearest-even, widened back exactly -- four pair converts
   (``tile_dsl.pointwise.round_values_io``): THE rounding of record of the gated value.
5. ``m = max |y_j|`` over the thread's eight values: a ternary tree of ``max.f32`` on magnitudes.
6. The row maximum: ``tile_dsl.rowwise.block_reduce(m, lane, warp, slots, WARPS, kind="max", order=None)`` -- the warp maximum,
   lane 0 stores it to the warp's slot, the thread-block barrier, the lanes below the warp count load slot ``lane``, the warp
   maximum again.
7. ``scale = max( div.rn(amax, 448), fp32(1 / (448 x 512)) )`` and ``inv = div.rn(1, scale)``
   (``tile_dsl.rowwise.fp8_dynamic_row_scale``).
8. Eight fp32 multiplies of ``y`` by ``inv``, the clamp to +-448 (``min.xorsign.abs.f32``), four saturating nearest-even pair
   converts, ONE 64-bit global store of the eight code bytes (``tile_dsl.rowwise.row_store8_e4m3``).
9. Thread 0: one 32-bit global store of ``scale``.

THE ROUNDING CHAIN IS THE CONTRACT.  The gated value is the PRODUCT ``a x sigmoid(g)`` formed in fp32 and rounded to bf16 once,
with the sigmoid spelled ``1 / (1 + 2^(g x fp32(-log2 e)))`` through the two approximate instructions named above, each as one
opaque statement of ``tile_dsl.pointwise``.  The assembler of the build expands them into short hardware sequences, so the
sigmoid's last bits belong to the build; the instruction's documented bound (2 units in the last place each) is what the
contract of ``y`` rests on (the host entry's docstring states it).  Never substitute the precise exponential, the correctly
rounded division, a ``tanh`` form or the quotient ``a / (1 + exp(-g))``: each is another function with other bytes on some
elements -- the quotient is the convention of the sibling kernel ``gate_quant_decode_f16.py``, which shares no byte with this
one.  Behind ``y`` everything is exactly specified: the two divisions of the scale are the correctly rounded ones, the floor is
the bit pattern ``0x36924925``, the product ``y x inv`` is rounded to fp32 before it is rounded to E4M3, and the maximum is exact
in any order for a row without a NaN.  ``max.f32`` returns the OTHER operand when one operand is a NaN and the warp maximum of a
NaN is not specified, so on a row that holds a NaN in ``attn`` or ``gate`` or an infinity in ``attn`` this kernel's bytes are
unspecified; every other row is unaffected.

BATCH INVARIANCE AND REPLAY.  A thread block reads its own row of each input and nothing of another row; the reduction never
leaves the block; there is no atomic and no cross-row scratch.  A row's bytes are a function of its ``(attn, gate)`` values
alone.  The row index enters ADDRESSES only.

BARRIER TABLE.  No mbarrier, no cluster operation, no ``cp.async`` group, no loop with a run-time trip count.  ONE
synchronization object, the same in every form (the launch arm adds control instructions in front of everything else):

    barrier                         kind                 participants      issuing lanes            guard
    the thread-block barrier (6)    named barrier 0      cfg.THREADS       WARPS x 32, once each    none

``SUM(issuing lanes) = 32 x WARPS == THREADS``: the width is a multiple of 256, so the block is full warps, and every thread the
barrier counts reaches it exactly once on every path.  Run-time branches and warp-collective statements around it, in program
order: the base of the slot array, which the DSL reads at the kernel's entry through a full-mask warp shuffle of a register
(all 32 lanes of every warp, in front of everything else, the release included; no memory access); the warp maximum (all 32
lanes of every warp, in front); lane 0's slot store (in front, rejoins before the barrier); THE BARRIER; the slot load of the
lanes below the warp count (behind, rejoins before the second warp maximum); the warp maximum again (behind); the two
``div.rn.f32`` of step 7 (behind; no branch in this source, but an assembler may render a correctly rounded division as a fast
path with a branch around a call of its own slow-path routine -- that routine holds no barrier, no release and no memory
access, and both paths rejoin in front of the stores); thread 0's store of the scale (behind, holds no barrier).  Steps 3 to 5
have no branch in this source.  The barrier and the slot accesses of the table below are emitted by ``block_reduce``; the
kernel reaches that call with every thread, outside any run-time branch.

SHARED-MEMORY TABLE.  ONE buffer; no tensor memory, no descriptor:

    buffer        dtype x elems    writer                          reader                               refilled in a launch
    warp maxima   fp32 x WARPS     lane 0 of warp w, slot w,       lanes 0 .. WARPS - 1 of every        no: written once, read
                                   before the barrier              warp, slot lane, behind it           once -> nothing releases it

Lanes address the slots directly at a 4-byte stride (one word per lane in an access phase); no swizzle because no descriptor
reads it.  The kernel makes ONE ``block_reduce`` call, outside any loop: a second reduction takes a slot array of its own.

PDL SITES.  Under ``cfg.PDL`` the launch carries the programmatic-stream-serialization attribute and every thread issues
``griddepcontrol.wait`` BEFORE every global read and every global store: the kernel reads nothing in front of it.  Under
``cfg.PDL_RELEASE`` (which needs ``cfg.PDL``) the release is the kernel's first statement, in front of its own wait: it hands out
nothing this kernel waits on.  (In the rendering only the register-only read of the slot array's base, named above, may stand
in front of the release; what is pinned is the order release, wait, first global access.)  CALLER OBLIGATION: every grid that can start before this one completes issues its own wait before
it reads this launch's outputs and before it writes any operand of this launch.  The kernel holds no tensor memory and
4 x WARPS bytes of shared memory, so a co-resident dependent starves no allocation of it.

OPERANDS are device ADDRESSES (``Int64``) and the row stride of each input in bytes: the kernel addresses flat and reads no
extent, so no shape, stride or alignment of an operand enters the compiled kernel (the host entry checks them before every
launch).
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.memory

from cudnn.frost.tile_dsl.barrier import launch_dependent_grids, wait_on_dependent_grids
from cudnn.frost.tile_dsl.pointwise import abs_max_tree, div_full_f32, ex2_approx_f32, opaque_f32_bits, round_values_io
from cudnn.frost.tile_dsl.rowwise import block_reduce, fp8_dynamic_row_scale, row_load8, row_store8_e4m3, slot_words
from cudnn.frost.tile_dsl.tma import st_global

from .gate_row_quant_decode_config import ELEMENT_BYTES, NEG_LOG2E_BITS, ONE_BITS, SCALE_BYTES, VEC, WARP

FP32, INT64, BF16 = cutlass.Float32, cutlass.Int64, cutlass.BFloat16


@cute.kernel
def frost_attention_gate_row_quant(
    cfg: cutlass.Constexpr,
    attn: cutlass.Int64,  # device addresses: bf16 [rows, WIDTH] with the row stride below
    attn_row: cutlass.Int64,  # byte stride between two rows of attn
    gate: cutlass.Int64,  # bf16 [rows, WIDTH] with the row stride below
    gate_row: cutlass.Int64,  # byte stride between two rows of gate
    codes: cutlass.Int64,  # E4M3 [rows, WIDTH], contiguous
    scales: cutlass.Int64,  # fp32 [rows], contiguous
):
    if cutlass.const_expr(cfg.PDL_RELEASE):
        launch_dependent_grids()  # the first statement: in front of this launch's own wait (the config pins PDL_RELEASE -> PDL)
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    lane = tid % WARP
    warp = tid // WARP
    if cutlass.const_expr(cfg.PDL):
        wait_on_dependent_grids()  # nothing is read in front of it
    slots = cutlass.memory.SmemAllocator().allocate_tensor(FP32, cute.make_layout(slot_words("max", cfg.WARPS)), byte_alignment=16)

    row64 = row.to(INT64)
    tid64 = tid.to(INT64)
    in_row = tid64 * INT64(VEC * ELEMENT_BYTES)  # the thread's vector inside a row of either input
    a = row_load8(attn + row64 * attn_row + in_row, dtype=BF16)
    g = row_load8(gate + row64 * gate_row + in_row, dtype=BF16)

    # byte contract: the gated value as the PRODUCT a x sigmoid(g), the sigmoid as 1 / (1 + 2^(g x fp32(-log2 e))) -- one fp32
    # multiply, ex2.approx.f32, one fp32 add, div.full.f32 -- then one fp32 multiply and ONE rounding to bf16 (nearest-even),
    # widened back exactly.  Both constants are registers: each feeds an operand of an opaque instruction.
    neg_log2e = opaque_f32_bits(NEG_LOG2E_BITS)
    one = opaque_f32_bits(ONE_BITS)
    products = []
    for j in cutlass.range_constexpr(VEC):
        e = ex2_approx_f32(g[j] * neg_log2e)
        products.append(a[j] * div_full_f32(one, e + one))
    y = round_values_io(products, BF16)

    # byte contract: the row maximum of magnitudes (exact in any order without a NaN).  The call holds the ONE thread-block
    # barrier: all cfg.THREADS threads reach it here, outside any run-time branch.
    amax = block_reduce(abs_max_tree(y), lane, warp, slots, cfg.WARPS, kind="max", order=None)
    # byte contract: scale = max(div.rn(amax, 448), fp32(1 / (448 x 512))), inv = div.rn(1, scale); per element one fp32
    # multiply, the clamp to +-448, the saturating nearest-even convert; element j of the vector in byte j
    scale, inv = fp8_dynamic_row_scale(amax)
    row_store8_e4m3(codes + row64 * INT64(cfg.WIDTH) + tid64 * INT64(VEC), y, inv, clamp=True)
    if tid == 0:
        st_global(scales + row64 * INT64(SCALE_BYTES), scale, FP32)


frost_attention_gate_row_quant.set_name_prefix("cudnn", remove_cutlass_symbol=True)

#: the kernel's operand addresses, in launch order (the host entry builds a launch's arguments by these names)
OPERANDS = ("attn", "attn_row", "gate", "gate_row", "codes", "scales")


@cute.jit
def launch(
    cfg: cutlass.Constexpr,
    attn: cutlass.Int64,
    attn_row: cutlass.Int64,
    gate: cutlass.Int64,
    gate_row: cutlass.Int64,
    codes: cutlass.Int64,
    scales: cutlass.Int64,
    rows: cutlass.Int32,
    stream: cuda.CUstream,
):
    """One launch: grid ``(rows, 1, 1)``, ``cfg.THREADS`` threads, the programmatic-stream-serialization attribute under
    ``cfg.PDL``.  ``rows`` and every address are runtime arguments; the config is the compile key."""
    frost_attention_gate_row_quant(cfg, attn, attn_row, gate, gate_row, codes, scales).launch(
        grid=(rows, 1, 1), block=(cfg.THREADS, 1, 1), stream=stream, use_pdl=cfg.PDL
    )
