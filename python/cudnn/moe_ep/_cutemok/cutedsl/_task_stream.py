# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task-stream decode shared by the megakernels (device helpers, scheduler warp only).

A compute cluster's claims only grow (``_task_claim``), so inside one task section (one task kind of one
minibatch) the target row block of its tasks only grows too.  The scheduler warp therefore keeps an
**expert cursor** in registers instead of searching a table per task (the MegaMoE ``fc12_mapping`` scheme):

- the cursor holds the current expert, its rows before it (``begin``: the exclusive prefix, pre_cusum, in
  row blocks), its own row blocks (``rows``) and its valid token count (``valid``);
- a target inside ``[begin, begin + rows)`` is decoded with no memory access;
- a target past it scans forward from the next expert, 32 experts per step: every lane reads one expert's
  padded and valid token counts (one coalesced load each), a warp prefix sum gives each lane's end, and the
  first lane whose end passes the target is the owner (ballot); the skipped experts' rows are added to
  ``begin``;
- a target before the cursor (the stream moved back in the row space: a minibatch order that visits a later
  minibatch first) scans backward from the expert before the cursor the same way, 32 experts per step,
  subtracting their rows from ``begin``.  No scan ever restarts from expert 0.

A target inside the cursor's expert reads nothing; only a move reads the experts it passes.  Every lane of the
warp must call these helpers together (they use warp collectives); the results are warp-uniform.

The cursor reads its experts from one of two places, a compile-time choice of the kernel (the same search code):

- an **expert table** in shared memory (``expert_table_build``, when the local experts fit its capacity): one word
  per expert, its inclusive row-block end (low 24 bits) and its padding rows (padded - valid tokens, < 256: high 8
  bits).  A forward step compares 32 consecutive ends with one shared-memory load per lane and a ballot (no prefix
  sum); the cursor of a given expert (``expert_cursor_find``) is two loads, no scan;
- ``tokens_per_expert`` / ``valid_tokens_per_expert`` in global memory otherwise (``expert_table`` None): a step
  loads 32 counts and adds them with a warp prefix sum.

On top of the cursor, shared by every megakernel:

- ``routed_tile``: a routed GEMM task (a minibatch's row blocks, expert by expert, each a swizzled
  ``swizzled_tile`` grid) -> its expert, row block and column block, moving the cursor of its section;
- ``expert_cursor_find``: the cursor moved to a given expert (a Wgrad segment's), its rows and valid count;
- a **cursor bank** in the decoding warp's shared memory: one cursor per task section that looks experts up
  (``Section.cursor`` in ``task_stream_spec``; ``stream_cursor_slot`` maps a task kind to its slot), so a
  section's targets only grow: the Gate/Up and Down sections of a generation, Dgrad and Wgrad, never share a
  cursor.  ``cursor_pick`` / ``cursor_store`` read and write the slot of a runtime kind.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32

from .persistent_bf16_fwd_contract import MLP_SUPERGROUP_SIZE

WARP_LANES = 32

#: Mark the cursors' and the decode's results warp-uniform (``cute.arch.make_warp_uniform``): they come from a
#: ballot / shuffle of one lane or from uniform arithmetic, so the compiler may keep them in uniform registers.
UNIFORM_HINTS = False


@cute.jit
def _uniform(value: Int32) -> Int32:
    if cutlass.const_expr(UNIFORM_HINTS):
        value = cute.arch.make_warp_uniform(value)
    return value


#: An empty expert cursor (no expert decoded yet): (expert, begin, rows, valid).
EMPTY_CURSOR = (-1, 0, 0, 0)


@cute.jit
def warp_inclusive_sum(value: Int32, lane: Int32) -> Int32:
    """Inclusive prefix sum of ``value`` over the warp's lanes."""
    total = value
    for step_log in cutlass.range_constexpr(5):
        step = Int32(1 << step_log)
        below = Int32(cute.arch.shuffle_sync(total, lane - step))
        if lane >= step:
            total = total + below
    return total


@cute.jit
def first_matching_lane(predicate) -> Int32:
    """Lowest lane whose ``predicate`` holds, -1 when none does."""
    mask = Int32(cute.arch.vote_ballot_sync(predicate))
    first = Int32(-1)
    if mask != Int32(0):
        lowbit = mask & (Int32(0) - mask)
        first = Int32(cute.arch.popc(lowbit - Int32(1)))
    return first


#: Bits of an expert-table word holding the inclusive row-block end; the padding rows take the 8 above.  One word per
#: expert keeps the table at the size of the former row-block table (256 experts: 1 KB, the forwards' and the MXFP8
#: backward's shared-memory header has 2 KB in all) and gives a moved cursor its expert's valid rows without a global
#: load.  The fields cannot overflow: every expert pads fewer than 256 rows (8 bits), and row counts are int32, so an
#: end is at most 2^31 / 256 = 2^23 row blocks (24 bits).
TABLE_END_BITS = 24
_TABLE_END_MASK = (1 << TABLE_END_BITS) - 1


@cute.jit
def expert_table_build(
    table: cute.Tensor, tokens_per_expert: cute.Tensor, valid_tokens_per_expert, rows_per_block: cutlass.Constexpr, capacity: cutlass.Constexpr
) -> None:
    """Fill ``table`` (shared memory, ``capacity`` words, a multiple of 32 >= the expert count) with every local
    expert's word (module docstring).  Whole warp, once per CTA before the barrier that publishes it: lane l loads
    the counts of experts l, l + 32, ... at once, then each 32-expert chunk is one warp prefix sum.
    ``valid_tokens_per_expert`` None: no padding recorded (a kernel that reads no valid count)."""
    num_experts = Int32(tokens_per_expert.shape[0])
    lane = cute.arch.lane_idx()
    counts = []
    pads = []
    for chunk in cutlass.range_constexpr(capacity // WARP_LANES):
        expert = Int32(chunk * WARP_LANES) + lane
        count = Int32(0)
        pad = Int32(0)
        if expert < num_experts:
            tokens = Int32(tokens_per_expert[expert])
            count = Int32(Uint32(tokens) // Uint32(rows_per_block))
            if cutlass.const_expr(valid_tokens_per_expert is not None):
                pad = tokens - Int32(valid_tokens_per_expert[expert])
        counts.append(count)
        pads.append(pad)
    carry = Int32(0)
    for chunk in cutlass.range_constexpr(capacity // WARP_LANES):
        if Int32(chunk * WARP_LANES) < num_experts:
            ends = carry + warp_inclusive_sum(counts[chunk], lane)
            expert = Int32(chunk * WARP_LANES) + lane
            if expert < num_experts:
                table[expert] = Int32(Uint32(ends) | (Uint32(pads[chunk]) << Uint32(TABLE_END_BITS)))
            carry = Int32(cute.arch.shuffle_sync(ends, WARP_LANES - 1))


@cute.jit
def _table_end(table: cute.Tensor, expert: Int32) -> Int32:
    """Inclusive row-block end of ``expert`` (0 for expert -1)."""
    end = Int32(0)
    if expert >= Int32(0):
        end = Int32(Uint32(table[expert]) & Uint32(_TABLE_END_MASK))
    return end


@cute.jit
def _table_valid(table: cute.Tensor, expert: Int32, rows: Int32, rows_per_block: cutlass.Constexpr) -> Int32:
    """Valid tokens of ``expert`` with ``rows`` row blocks: its padded rows minus the table's padding count."""
    return rows * Int32(rows_per_block) - Int32(Uint32(table[expert]) >> Uint32(TABLE_END_BITS))


@cute.jit
def expert_cursor_seek(
    expert: Int32,
    begin: Int32,
    rows: Int32,
    valid: Int32,
    row_block: Int32,
    tokens_per_expert: cute.Tensor,
    valid_tokens_per_expert,  # cute.Tensor or None (no annotation: None passes through)
    rows_per_block: cutlass.Constexpr,
    expert_table,  # cute.Tensor (expert_table_build) or None: the global counts
) -> tuple[Int32, Int32, Int32, Int32]:
    """Move the cursor ``(expert, begin, rows, valid)`` to the expert owning global row block ``row_block``.

    ``tokens_per_expert`` holds each local expert's padded token count (a multiple of ``rows_per_block``),
    ``valid_tokens_per_expert`` its valid (unpadded) count (None: a kernel that does not read it; the cursor's
    valid count is then 0).  Returns the moved cursor.  When ``row_block`` lies
    past every expert's rows (an empty tile) the cursor stops past the last expert: expert = the expert count,
    begin = every expert's rows, rows = 0, so it stays consistent (begin is still the rows before ``expert``)
    and a later target past the end decodes without a scan.  The caller tests ``expert < expert count``."""
    num_experts = Int32(tokens_per_expert.shape[0])
    lane = cute.arch.lane_idx()
    if cutlass.const_expr(expert_table is not None):
        if row_block < begin:
            # Backward (a forward kernel's next generation lies below this one): lane l looks at expert
            # expert - 1 - l, which owns the target when its begin (the end of the expert below it) is at or before
            # it -- the first such lane going down is non-empty, as the one above it begins past the target.
            top = expert
            found = Int32(0)
            while found == Int32(0):
                candidate = top - Int32(1) - lane
                lane_begin = Int32(0)
                if candidate >= Int32(0):
                    lane_begin = _table_end(expert_table, candidate - Int32(1))
                owner = first_matching_lane((candidate >= Int32(0)) & (row_block >= lane_begin))
                if owner >= Int32(0):
                    expert = top - Int32(1) - owner
                    begin = Int32(cute.arch.shuffle_sync(lane_begin, owner))
                    rows = _table_end(expert_table, expert) - begin
                    valid = _table_valid(expert_table, expert, rows, rows_per_block)
                    found = Int32(1)
                else:
                    top = top - Int32(WARP_LANES)
        if row_block >= begin + rows and expert < num_experts:
            # Forward, in aligned 32-expert steps from the expert after the cursor: the first lane whose end passes
            # the target owns it (ends only grow; an empty expert's end is its predecessor's, so it never matches).
            base = begin + rows
            search = expert + Int32(1)
            batch = search - (search & Int32(WARP_LANES - 1))
            found = Int32(0)
            while found == Int32(0) and batch < num_experts:
                candidate = batch + lane
                lane_end = Int32(0)
                live = (candidate >= search) & (candidate < num_experts)
                if live:
                    lane_end = _table_end(expert_table, candidate)
                owner = first_matching_lane(live & (row_block < lane_end))
                if owner >= Int32(0):
                    expert = batch + owner
                    end = Int32(cute.arch.shuffle_sync(lane_end, owner))
                    begin = base
                    if expert > search:
                        begin = Int32(cute.arch.shuffle_sync(lane_end, owner - Int32(1)))
                    rows = end - begin
                    valid = _table_valid(expert_table, expert, rows, rows_per_block)
                    found = Int32(1)
                else:
                    if batch + Int32(WARP_LANES) <= num_experts:
                        base = Int32(cute.arch.shuffle_sync(lane_end, WARP_LANES - 1))
                    else:
                        base = _table_end(expert_table, num_experts - Int32(1))
                    batch = batch + Int32(WARP_LANES)
                    search = batch
            if found == Int32(0):
                expert = num_experts
                begin = base
                rows = Int32(0)
                valid = Int32(0)
    else:
        if row_block < begin:
            # Backward scan: lane l looks at expert (expert - 1 - l); its begin is the cursor's begin minus the rows of
            # the experts from it up to the cursor (a warp prefix sum in lane order); the first lane whose begin is at
            # or before the target owns it.  Experts below 0 count no rows, and expert 0 begins at row 0 <= target.
            top = expert
            found = Int32(0)
            while found == Int32(0):
                candidate = top - Int32(1) - lane
                lane_rows = Int32(0)
                lane_valid = Int32(0)
                if candidate >= Int32(0):
                    lane_rows = Int32(Uint32(tokens_per_expert[candidate]) // Uint32(rows_per_block))
                    if cutlass.const_expr(valid_tokens_per_expert is not None):
                        lane_valid = Int32(valid_tokens_per_expert[candidate])
                begins = begin - warp_inclusive_sum(lane_rows, lane)
                owner = first_matching_lane((row_block >= begins) & (lane_rows > Int32(0)))
                if owner >= Int32(0):
                    expert = top - Int32(1) - owner
                    rows = Int32(cute.arch.shuffle_sync(lane_rows, owner))
                    valid = Int32(cute.arch.shuffle_sync(lane_valid, owner))
                    begin = Int32(cute.arch.shuffle_sync(begins, owner))
                    found = Int32(1)
                else:
                    begin = Int32(cute.arch.shuffle_sync(begins, WARP_LANES - 1))
                    top = top - Int32(WARP_LANES)
        if row_block >= begin + rows and expert < num_experts:
            # Forward scan from the expert after the cursor (expert -1: from expert 0), in aligned 32-expert
            # steps; lanes before the first candidate count no rows.
            base = begin + rows
            search = expert + Int32(1)
            batch = search - (search & Int32(WARP_LANES - 1))
            found = Int32(0)
            while found == Int32(0) and batch < num_experts:
                candidate = batch + lane
                lane_rows = Int32(0)
                lane_valid = Int32(0)
                if candidate >= search and candidate < num_experts:
                    lane_rows = Int32(Uint32(tokens_per_expert[candidate]) // Uint32(rows_per_block))
                    if cutlass.const_expr(valid_tokens_per_expert is not None):
                        lane_valid = Int32(valid_tokens_per_expert[candidate])
                ends = base + warp_inclusive_sum(lane_rows, lane)
                owner = first_matching_lane((row_block < ends) & (lane_rows > Int32(0)))
                if owner >= Int32(0):
                    expert = batch + owner
                    rows = Int32(cute.arch.shuffle_sync(lane_rows, owner))
                    valid = Int32(cute.arch.shuffle_sync(lane_valid, owner))
                    begin = Int32(cute.arch.shuffle_sync(ends, owner)) - rows
                    found = Int32(1)
                else:
                    base = Int32(cute.arch.shuffle_sync(ends, WARP_LANES - 1))
                    batch = batch + Int32(WARP_LANES)
                    search = batch
            if found == Int32(0):
                expert = num_experts
                begin = base
                rows = Int32(0)
                valid = Int32(0)
    return _uniform(expert), _uniform(begin), _uniform(rows), _uniform(valid)


@cute.jit
def expert_cursor_find(
    expert: Int32,
    begin: Int32,
    rows: Int32,
    valid: Int32,
    target: Int32,
    tokens_per_expert: cute.Tensor,
    valid_tokens_per_expert,  # cute.Tensor or None (no annotation: None passes through)
    rows_per_block: cutlass.Constexpr,
    expert_table,  # cute.Tensor (expert_table_build) or None: the global counts
) -> tuple[Int32, Int32, Int32, Int32]:
    """Move the cursor ``(expert, begin, rows, valid)`` to expert ``target`` (< the expert count): no access while
    it is the cursor's expert; otherwise, with the expert table, the target's word and its predecessor's (no scan),
    or without it a forward scan from the expert after the cursor, 32 experts per step, adding
    the skipped experts' rows to ``begin``.  A Wgrad section's segment experts only grow (a segment completes no
    earlier than the one of the expert before it, and a macrobatch starts at the expert where the one before
    ended), except an empty expert's, which the caller decodes without the cursor; a target before the cursor
    (never in a stream) restarts the scan at expert 0."""
    if cutlass.const_expr(expert_table is not None):
        if target != expert:
            begin = _table_end(expert_table, target - Int32(1))
            rows = _table_end(expert_table, target) - begin
            valid = _table_valid(expert_table, target, rows, rows_per_block)
            expert = target
    elif target != expert:
        if target < expert:
            expert = Int32(-1)
            begin = Int32(0)
            rows = Int32(0)
            valid = Int32(0)
        lane = cute.arch.lane_idx()
        base = begin + rows
        search = expert + Int32(1)
        found = Int32(0)
        while found == Int32(0):
            candidate = search + lane
            lane_rows = Int32(0)
            lane_valid = Int32(0)
            if candidate <= target:
                lane_rows = Int32(Uint32(tokens_per_expert[candidate]) // Uint32(rows_per_block))
                if cutlass.const_expr(valid_tokens_per_expert is not None):
                    if candidate == target:
                        lane_valid = Int32(valid_tokens_per_expert[candidate])
            ends = base + warp_inclusive_sum(lane_rows, lane)
            owner = target - search
            if owner < Int32(WARP_LANES):
                rows = Int32(cute.arch.shuffle_sync(lane_rows, owner))
                valid = Int32(cute.arch.shuffle_sync(lane_valid, owner))
                begin = Int32(cute.arch.shuffle_sync(ends, owner)) - rows
                expert = target
                found = Int32(1)
            else:
                base = Int32(cute.arch.shuffle_sync(ends, WARP_LANES - 1))
                search = search + Int32(WARP_LANES)
    return _uniform(expert), _uniform(begin), _uniform(rows), _uniform(valid)


@cute.jit
def swizzled_tile(row_blocks: Int32, column_blocks: Int32, task: Int32, group_width: cutlass.Constexpr = MLP_SUPERGROUP_SIZE) -> tuple[Int32, Int32]:
    """Task index -> (row block, column block) of a ``row_blocks`` x ``column_blocks`` tile grid: row-major inside
    supergroups of group_width columns, the row order reversed in every other supergroup (ThunderKittens'
    swizzle); columns past the last full supergroup form one row-major section.  Every megakernel's tile order."""
    supergroup = Int32(group_width)
    supergroup_numel = row_blocks * supergroup
    group = task // supergroup_numel
    full_columns = (column_blocks // supergroup) * supergroup
    full_numel = row_blocks * full_columns
    # With a column count that is a multiple of the supergroup the tail branch is unreachable for valid tasks,
    # but both dynamic regions are lowered: keep the dead region's divisor nonzero.
    tail_columns = cutlass.max(Int32(1), column_blocks - full_columns)
    # CuTeDSL needs outer-scope bindings for values returned from dynamic branches.
    row = Int32(0)
    column = Int32(0)
    if task < full_numel:
        row = (task % supergroup_numel) // supergroup
        column = group * supergroup + task % supergroup
    else:
        tail = task - full_numel
        row = tail // tail_columns
        column = full_columns + tail % tail_columns
    if group % Int32(2) != Int32(0):
        row = row_blocks - row - Int32(1)
    return row, column


@cute.jit
def routed_tile(
    expert: Int32,
    begin: Int32,
    rows: Int32,
    valid: Int32,
    first_row_block: Int32,
    minibatch_row_blocks: Int32,
    column_blocks: Int32,
    local: Int32,
    tokens_per_expert: cute.Tensor,
    valid_tokens_per_expert,  # cute.Tensor or None (no annotation: None passes through)
    rows_per_block: cutlass.Constexpr,
    expert_table,  # cute.Tensor (expert_table_build) or None: the global counts
    group_width: cutlass.Constexpr = MLP_SUPERGROUP_SIZE,
    use_group_width: Int32 = Int32(0),
) -> tuple:
    """A routed GEMM task of one minibatch: the minibatch's row blocks [first_row_block, + minibatch_row_blocks)
    expert by expert, each expert's blocks x ``column_blocks`` one swizzled grid, ``local`` the task's index in
    that order.  Returns (tile valid, expert, global row block, column block, the expert's tokens before the row
    block, the expert's valid token count) and the moved cursor ``(expert, begin, rows, valid)`` of the task's
    section (``expert_cursor_seek``).  A task past the minibatch's rows is not valid (the cursor stays)."""
    mini_end = first_row_block + minibatch_row_blocks
    tile_valid = Int32(0)
    owner = Int32(-1)
    row = Int32(0)
    column = Int32(0)
    row_offset = Int32(0)
    row_block = first_row_block + Int32(Uint32(local) // Uint32(column_blocks))
    if row_block < mini_end:
        expert, begin, rows, valid = expert_cursor_seek(
            expert, begin, rows, valid, row_block, tokens_per_expert, valid_tokens_per_expert, rows_per_block, expert_table
        )
        if expert < Int32(tokens_per_expert.shape[0]):
            first = cutlass.max(first_row_block, begin)
            count = cutlass.min(mini_end, begin + rows) - first
            task = local - (first - first_row_block) * column_blocks
            # Keep both divisors static and omit the FC1/Down selection for the default width.
            if cutlass.const_expr(group_width != MLP_SUPERGROUP_SIZE):
                if use_group_width != Int32(0):
                    row, column = swizzled_tile(count, column_blocks, task, group_width)
                else:
                    row, column = swizzled_tile(count, column_blocks, task)
            else:
                row, column = swizzled_tile(count, column_blocks, task)
            row = first + row
            tile_valid = Int32(1)
            owner = expert
            row_offset = (row - begin) * Int32(rows_per_block)
    return (_uniform(tile_valid), _uniform(owner), _uniform(row), _uniform(column), _uniform(row_offset), valid, expert, begin, rows, valid)


#: Words of one cursor in a bank: (expert, begin, rows, valid).
CURSOR_WORDS = 4


@cute.jit
def cursor_bank_init(bank: cute.Tensor, slots: cutlass.Constexpr) -> None:
    """Empty every cursor of ``bank`` (shared memory, the decoding warp's own ``slots`` x CURSOR_WORDS words).
    The bank lives in shared memory, not in loop-carried registers: the backward kernels decode inside the loop
    every warp runs, where loop-carried values hold registers in every role.  Every lane writes the same values,
    so each lane reads its own writes back without a warp barrier."""
    for index in cutlass.range_constexpr(slots * CURSOR_WORDS):
        bank[index] = Int32(EMPTY_CURSOR[index % CURSOR_WORDS])


@cute.jit
def cursor_pick(bank: cute.Tensor, slot: Int32) -> tuple[Int32, Int32, Int32, Int32]:
    """The cursor of slot ``slot`` (>= 0)."""
    base = slot * Int32(CURSOR_WORDS)
    return bank[base], bank[base + Int32(1)], bank[base + Int32(2)], bank[base + Int32(3)]


@cute.jit
def cursor_store(bank: cute.Tensor, slot: Int32, expert: Int32, begin: Int32, rows: Int32, valid: Int32) -> None:
    """Replace slot ``slot``'s cursor (every lane writes the same values)."""
    base = slot * Int32(CURSOR_WORDS)
    bank[base] = expert
    bank[base + Int32(1)] = begin
    bank[base + Int32(2)] = rows
    bank[base + Int32(3)] = valid


@cute.jit
def decoder_prepare(
    bank: cute.Tensor,
    slots: cutlass.Constexpr,
    expert_table,
    tokens_per_expert: cute.Tensor,
    valid_tokens_per_expert,
    rows_per_block: cutlass.Constexpr,
    table_capacity: cutlass.Constexpr,
) -> None:
    """The decoding warp's state before its first decode (whole warp): the expert table its cursors search
    (``expert_table`` None: none, the cursors read the global counts) and its empty cursor bank.  Called while the
    cluster's first claim is in flight, so the table build hides behind the claim's latency; a communication
    cluster calls it once its stream is done (the stream's buffers may cover the table)."""
    if cutlass.const_expr(expert_table is not None):
        expert_table_build(expert_table, tokens_per_expert, valid_tokens_per_expert, rows_per_block, table_capacity)
    cursor_bank_init(bank, slots)
    cute.arch.sync_warp()


@cute.jit
def stream_cursor_slot(spec: cutlass.Constexpr, kind: Int32) -> Int32:
    """The expert-cursor slot of task ``kind`` (``Section.cursor``; -1: the kind looks no expert up)."""
    slot = Int32(-1)
    for index in cutlass.range_constexpr(len(spec.prefix) + len(spec.generation) + len(spec.suffix)):
        if cutlass.const_expr(_section_at(spec, index).cursor >= 0):
            if kind == Int32(_section_at(spec, index).kind):
                slot = Int32(_section_at(spec, index).cursor)
            if cutlass.const_expr(_section_at(spec, index).paired):
                if kind == Int32(_section_at(spec, index).kind + 1):
                    slot = Int32(_section_at(spec, index).cursor)
    return slot


def _section_at(spec, index: int):
    """Section ``index`` of the prefix, generation and suffix sections (compile time)."""
    sections = spec.prefix + spec.generation + spec.suffix
    return sections[index]


# ---------------------------------------------------------------------------------------------------------------------
# The task stream (``task_stream_spec``): prefix sections, then the generations in the stream's order, each with its
# sections.  ``spec`` is the compile-time StreamSpec; ``counts`` the runtime section counts in ``spec.count_names``
# order; ``shape`` = (minibatches, minibatches per macrobatch, saved, experts, macrobatches, last macrobatch's
# minibatches, last macrobatch's first minibatch, Down-ahead active) from ``stream_shape``.  The functions are integer
# arithmetic on runtime values with compile-time loops over the spec's sections (``cutlass.range_constexpr``), so the
# CPU tests run them as plain Python against ``task_stream_spec.reference_tasks``.
# ---------------------------------------------------------------------------------------------------------------------

#: The decode cursor before generation 0: (position, generation, macrobatch, minibatch, begin, end, first segment,
#: next segment); ``stream_cursor`` sets the next segment (the segments scheduled before generation 0).
STREAM_CURSOR_FIELDS = 8


@cute.jit
def _count_of(spec: cutlass.Constexpr, counts, section: cutlass.Constexpr) -> Int32:
    return counts[spec.count_names.index(section.count)]


@cute.jit
def stream_shape(spec: cutlass.Constexpr, counts, num_tokens: Int32, macrobatch_size: Int32, minibatch_size: Int32, saved: Int32, experts: Int32):
    """The per-launch generation constants: ``saved`` minibatches are not replayed (the kernel's value, before the
    clamp to the minibatch count); ``experts`` the local experts (one macrobatch: one Wgrad segment each)."""
    minibatches = num_tokens // minibatch_size + Int32(num_tokens % minibatch_size != Int32(0))
    minibatches_per_macrobatch = macrobatch_size // minibatch_size
    macros = num_tokens // macrobatch_size + Int32(num_tokens % macrobatch_size != Int32(0))
    last_first = cutlass.max(minibatches - Int32(1), Int32(0)) // minibatches_per_macrobatch * minibatches_per_macrobatch
    last_minis = minibatches - last_first
    saved = cutlass.min(saved, minibatches)
    ahead = Int32(0)
    if cutlass.const_expr(len(spec.down_ahead) > 0):
        # The routed sections other than Down and Gate/Up: Down-ahead needs all of them empty.
        others = Int32(0)
        for index in cutlass.range_constexpr(len(spec.generation)):
            if cutlass.const_expr(
                spec.generation[index].kind not in spec.down_ahead and not spec.generation[index].per_segment and not spec.generation[index].replayed_only
            ):
                others = others + _count_of(spec, counts, spec.generation[index])
        if last_first == Int32(0):
            if saved == minibatches:
                if others == Int32(0):
                    ahead = Int32(1)
    return (minibatches, minibatches_per_macrobatch, saved, experts, macros, last_minis, last_first, ahead)


@cute.jit
def stream_segment_prefix(completed_segments, generation: Int32, minibatches: Int32, last_first: Int32, experts: Int32, saved: Int32) -> Int32:
    """Wgrad segments scheduled before ``generation`` (``task_stream_spec.segment_prefix``): every segment in the
    generation where it completes; one macrobatch without replay reads no metadata (every expert one segment, after
    the last minibatch; with no routed row in generation 0)."""
    count = Int32(0)
    if stream_reads_metadata((minibatches, Int32(0), saved, experts, Int32(0), Int32(0), last_first, Int32(0))) != Int32(0):
        count = Int32(completed_segments[cutlass.min(generation, minibatches)])
    else:
        if generation >= cutlass.max(minibatches, Int32(1)):
            count = experts
    return count


@cute.jit
def stream_reads_metadata(shape) -> Int32:
    """Whether the stream's Wgrad segments come from the decoder metadata (more than one macrobatch, or replayed
    minibatches): then a segment's expert is the metadata's, otherwise the segment lane is the expert."""
    minibatches, _, saved, _, _, _, last_first, _ = shape
    reads = Int32(1)
    if last_first == Int32(0):
        if saved >= minibatches:
            reads = Int32(0)
    return reads


@cute.jit
def stream_generation_at(spec: cutlass.Constexpr, position: Int32, minibatches_per_macrobatch: Int32, macros: Int32, last_minis: Int32):
    """(macrobatch, minibatch) of the ``position``-th generation in ``spec.order`` (``generation_at``)."""
    # CuTeDSL needs outer-scope bindings for values returned from dynamic branches.
    macro = Int32(0)
    mini = Int32(0)
    if cutlass.const_expr(spec.order == "ascending"):
        macro = position // minibatches_per_macrobatch
        mini = position - macro * minibatches_per_macrobatch
    else:
        if position < last_minis:
            macro = macros - Int32(1)
            mini = position
            if cutlass.const_expr(spec.order == "last_macro_first_mini_desc"):
                if macros > Int32(1):
                    mini = last_minis - Int32(1) - position
        else:
            index = position - last_minis
            step = index // minibatches_per_macrobatch
            macro = macros - Int32(2) - step
            mini = index - step * minibatches_per_macrobatch
            if cutlass.const_expr(spec.order == "last_macro_first_mini_desc"):
                mini = minibatches_per_macrobatch - Int32(1) - mini
    return macro, mini


@cute.jit
def stream_prefix_total(spec: cutlass.Constexpr, counts) -> Int32:
    total = Int32(0)
    for index in cutlass.range_constexpr(len(spec.prefix)):
        total = total + _count_of(spec, counts, spec.prefix[index])
    return total


@cute.jit
def stream_suffix_total(spec: cutlass.Constexpr, counts) -> Int32:
    total = Int32(0)
    for index in cutlass.range_constexpr(len(spec.suffix)):
        total = total + _count_of(spec, counts, spec.suffix[index])
    return total


@cute.jit
def _generation_count(
    spec: cutlass.Constexpr, counts, section: cutlass.Constexpr, generation: Int32, minibatches: Int32, saved: Int32, segments: Int32
) -> Int32:
    """Tasks of ``section`` in ``generation``: replayed-only sections from ``saved`` on, per-segment ones x the
    generation's segments, the others none in the Wgrad-only generation of a stream without routed rows."""
    count = _count_of(spec, counts, section)
    if cutlass.const_expr(section.per_segment):
        count = count * segments
    else:
        if generation >= minibatches:
            count = Int32(0)
    if cutlass.const_expr(section.replayed_only):
        if generation < saved:
            count = Int32(0)
    return count


@cute.jit
def stream_generation_size(spec: cutlass.Constexpr, counts, generation: Int32, minibatches: Int32, saved: Int32, segments: Int32) -> Int32:
    size = Int32(0)
    for index in cutlass.range_constexpr(len(spec.generation)):
        size = size + _generation_count(spec, counts, spec.generation[index], generation, minibatches, saved, segments)
    return size


@cute.jit
def stream_routed_total(spec: cutlass.Constexpr, counts, shape, completed_segments) -> Int32:
    """Every routed task across all generations (excluding prefix and suffix)."""
    minibatches, _, saved, experts, _, _, last_first, _ = shape
    total = Int32(0)
    for index in cutlass.range_constexpr(len(spec.generation)):
        count = _count_of(spec, counts, spec.generation[index])
        if cutlass.const_expr(spec.generation[index].per_segment):
            count = count * stream_segment_prefix(completed_segments, cutlass.max(minibatches, Int32(1)), minibatches, last_first, experts, saved)
        elif cutlass.const_expr(spec.generation[index].replayed_only):
            count = count * (minibatches - saved)
        else:
            count = count * minibatches
        total = total + count
    return total


@cute.jit
def stream_total_tasks(spec: cutlass.Constexpr, counts, shape, completed_segments) -> Int32:
    """Every task of the stream: the prefix, per-generation routed sections, then the suffix."""
    return stream_prefix_total(spec, counts) + stream_routed_total(spec, counts, shape, completed_segments) + stream_suffix_total(spec, counts)


@cute.jit
def stream_cursor(spec: cutlass.Constexpr, counts, shape, completed_segments):
    """The decode cursor before generation 0 (STREAM_CURSOR_FIELDS values)."""
    minibatches, _, saved, experts, _, _, last_first, _ = shape
    seg_next = Int32(0)
    if cutlass.const_expr(any(s.per_segment for s in spec.generation)):
        seg_next = stream_segment_prefix(completed_segments, Int32(0), minibatches, last_first, experts, saved)
    return (Int32(-1), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), seg_next)


@cute.jit
def stream_decode(
    spec: cutlass.Constexpr,
    counts,
    shape,
    completed_segments,
    task: Int32,
    position: Int32,
    generation: Int32,
    macro: Int32,
    mini: Int32,
    begin: Int32,
    end: Int32,
    seg_first: Int32,
    seg_next: Int32,
):
    """Task ``task`` of the stream -> (kind, generation, macrobatch, minibatch, local, segment base), then the moved
    cursor.  A warp's tasks only grow, so the cursor only moves forward: entering a generation reads the segment
    metadata once (per-segment streams with more than one macrobatch); inside a generation the section is found by
    compares (no division)."""
    minibatches, mpm, saved, experts, macros, last_minis, last_first, ahead = shape
    kind = Int32(-1)
    local = task
    out_generation = Int32(0)
    out_macro = Int32(0)
    out_mini = Int32(0)
    segment_base = Int32(0)
    prefix_total = stream_prefix_total(spec, counts)
    if task < prefix_total:
        for index in cutlass.range_constexpr(len(spec.prefix)):
            count = _count_of(spec, counts, spec.prefix[index])
            if kind == Int32(-1):
                if local < count:
                    kind = Int32(spec.prefix[index].kind)
                    if cutlass.const_expr(spec.prefix[index].paired):
                        kind = kind + (local & Int32(1))
                        local = local >> Int32(1)
                else:
                    local = local - count
    else:
        routed = task - prefix_total
        in_suffix = Int32(0)
        if cutlass.const_expr(len(spec.suffix) > 0):
            routed_total = stream_routed_total(spec, counts, shape, completed_segments)
            if routed >= routed_total:
                in_suffix = Int32(1)
                local = routed - routed_total
                for index in cutlass.range_constexpr(len(spec.suffix)):
                    count = _count_of(spec, counts, spec.suffix[index])
                    if kind == Int32(-1):
                        if local < count:
                            kind = Int32(spec.suffix[index].kind)
                            if cutlass.const_expr(spec.suffix[index].paired):
                                kind = kind + (local & Int32(1))
                                local = local >> Int32(1)
                        else:
                            local = local - count
        if in_suffix == Int32(0):
            while routed >= end:
                position = position + Int32(1)
                begin = end
                seg_first = seg_next
                macro, mini = stream_generation_at(spec, position, mpm, macros, last_minis)
                generation = macro * mpm + mini
                if cutlass.const_expr(any(s.per_segment for s in spec.generation)):
                    seg_next = stream_segment_prefix(completed_segments, generation + Int32(1), minibatches, last_first, experts, saved)
                end = begin + stream_generation_size(spec, counts, generation, minibatches, saved, seg_next - seg_first)
            out_generation = generation
            out_macro = macro
            out_mini = mini
            local = routed - begin
            for index in cutlass.range_constexpr(len(spec.generation)):
                count = _generation_count(spec, counts, spec.generation[index], generation, minibatches, saved, seg_next - seg_first)
                if kind == Int32(-1):
                    if local < count:
                        kind = Int32(spec.generation[index].kind)
                        if cutlass.const_expr(spec.generation[index].paired):
                            kind = kind + (local & Int32(1))
                            local = local >> Int32(1)
                        if cutlass.const_expr(spec.generation[index].per_segment):
                            segment_base = seg_first
                    else:
                        local = local - count
            if cutlass.const_expr(len(spec.down_ahead) > 0):
                # One macrobatch, no replay, no other routed task: Down(0), then per g [Down(g + 1), Gate/Up(g)], the
                # last block Gate/Up only (task_stream_spec._apply_down_ahead) -- the same tasks per routed block.
                down = _count_of(spec, counts, spec.generation[[s.kind for s in spec.generation].index(spec.down_ahead[0])])
                gate_up = _count_of(spec, counts, spec.generation[[s.kind for s in spec.generation].index(spec.down_ahead[1])])
                if ahead != Int32(0):
                    if kind == Int32(spec.down_ahead[0]) or kind == Int32(spec.down_ahead[1]):
                        offset = local
                        if kind == Int32(spec.down_ahead[1]):
                            offset = down + local
                        target = generation
                        if target == Int32(0) and offset < down:
                            kind = Int32(spec.down_ahead[0])
                            local = offset
                        else:
                            if offset >= down:
                                offset = offset - down
                            else:
                                target = target - Int32(1)
                                offset = offset + gate_up
                            kind = Int32(spec.down_ahead[1])
                            local = offset
                            if target + Int32(1) < minibatches:
                                if offset < down:
                                    kind = Int32(spec.down_ahead[0])
                                    target = target + Int32(1)
                                else:
                                    local = offset - down
                        out_generation = target
                        out_mini = target
    return (
        _uniform(kind),
        _uniform(out_generation),
        _uniform(out_macro),
        _uniform(out_mini),
        _uniform(local),
        _uniform(segment_base),
        _uniform(position),
        _uniform(generation),
        _uniform(macro),
        _uniform(mini),
        _uniform(begin),
        _uniform(end),
        _uniform(seg_first),
        _uniform(seg_next),
    )
