# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Determinism of the FP4 row quantization decode step (``cudnn.RowQuantizeFp4Decode``), raw bytes throughout: bitwise replay into
fresh buffers under side-stream contention at 1, 17, 160 and 1024 rows; a fresh entry on fresh identical operands; a launch on a side
stream; batch invariance of every row -- alone (a one-row call) against the same row inside the first 2 .. 1024 rows of ONE operand
set, inside the reversed batch, after an insertion, a removal and a permutation of its neighbours (each moves rows across the
32-row lines and the 128-row band edge of the scale layout), duplicated inside one call, and with every other row redrawn; the
inputs unmodified by a launch; a change of ONE element moving the bytes of its block and nothing else; the row ceiling call; the
row ceiling and the empty call as typed declines; and the goldens (four small cases at width 5120, recorded with
``CUDNN_DETERMINISM_RECORD=<new dir>`` only after the replay and the reference pass; width 17408 has no golden case).

THE GATE / UP SOURCE (``source="swiglu"``, width 17408: ``x`` holds a row's gate and up halves, ``[rows, 34816]``, and the kernel
quantizes ``bf16(silu(gate) x up)``) is a second numerical path of the entry and has the last cells of this module: the replay
at 1, 17, 160 and 1024 rows; every row alone against the row inside 1024 rows, inside the shorter calls and inside the reversed
batch; insertion, removal, a permutation, a duplicated row and redrawn neighbours; the inputs unmodified; and locality -- a
change of ONE gate value or of ONE up value moves the bytes of the block of its channel and nothing else, which is also where a
gate / up pair that read the wrong column would show.  A block's bytes are a function of its sixteen gate values, its sixteen
up values and the global scale.  The source has no golden case, as its width has none.

WIDTHS.  The replay, batch-invariance, locality and ceiling cells run at both served widths.  At width 5120 a row is one thread
block; at width 17408 it is two, so "alone" against "inside" also moves a row's SECOND thread block across the grid, and the
locality cell changes an element on each side of the seam between a row's two thread blocks (blocks 543 and 544).

DIRECTIONS.  The step is an INFERENCE step: forward only.  It has no backward entry, no gradient and no state, so this module has no
backward cell -- that direction does not exist by contract; it is not a coverage gap of an existing path.  The results are the two
buffers a launch writes: ``codes`` and ``scales``.  The entry owns no scratch.  An empty call (zero rows) is not served: it is a
typed decline, pinned below, so there is no empty-sequence cell.

WHAT IS HELD FIXED.  A block's bytes are a function of its sixteen values and of the global scale: there is no reduction across
threads, no split, no pick and no knob that selects another association, so there is nothing to pin across batch layouts besides
the operands.  The cells build the operands ONCE and slice / permute them (the row under test is never redrawn) and keep the one
scale tensor.  Every output is a fresh caller-owned buffer -- the codes filled with a sentinel, the scale buffer zero-filled as its
owner's contract asks (the kernel writes the live rows' bytes only) -- never the entry-owned one, so a reused buffer cannot make a
comparison pass.  A block scale's POSITION in the 128 x 4 scale layout moves with its row index while its value does not: batch
layouts are compared on the scale bytes in logical (row, block) order, read through the layout written out in the test helpers,
never by offset; the replay and golden cells compare the whole scale buffer.  The independent references
(``row_quantize_fp4_decode_utils.assert_reference``: the block scales bitwise, the two-code bracket) are a separate check and gate
the goldens."""

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from row_quantize_fp4_decode_utils import (  # noqa: E402
    BF16,
    BLOCK,
    BLOCKS,
    CONSTRUCTED_SCALE_BITS,
    E4M3,
    LAUNCH_ARM_IDS,
    LAUNCH_ARMS,
    LAUNCH_OF_WIDTH,
    ODD_SCALE_BITS,
    U8,
    WIDTH,
    WIDTHS,
    _device_or_skip,
    assert_reference,
    code_domain_operand,
    make_entry,
    make_operands,
    SWIGLU,
    SWIGLU_HALF,
    SWIGLU_WIDTH,
    assert_swiglu_reference,
    interleave_gate_up,
    make_swiglu_x,
    scale_byte_index,
    scale_id,
    scale_rows,
    scale_tensor,
)

from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot  # noqa: E402

from cudnn.row_quantize.frost.kernel import row_quantize_fp4_decode_config as kcfg  # noqa: E402

pytestmark = [pytest.mark.L0]

MAX_ROWS = kcfg.MAX_ROWS
#: the row count of the replay and batch-invariance cells whose every row also runs alone
WAVE_ROWS = 1024
#: the row counts a batch-invariance cell runs as ONE call besides its 1024 rows: 31 .. 33, 63 .. 65 and 95 .. 97 are the lines of
#: one scale atom's quarters, 127 .. 129 the edge of a scale band
INSIDE = (2, 3, 8, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 160)
QUARTER_SCALE_BITS = 0x3E800000  # 0.25: the power-of-two scale of the golden cases

_INDEX = {}


def run(k, x, scale):
    """One launch into FRESH caller-owned buffers: the codes filled with the sentinel ``0xA5``, the scale buffer zero-filled (its
    owner's contract: the kernel writes the live rows' bytes only).  Returns ``{"codes", "scales"}``."""
    rows, width, dev = x.shape[0], k.cfg.WIDTH, x.device  # the width of the quantized row: the entry's, whatever the columns of x
    outs = dict(
        codes=torch.full((rows, width // 2), 0xA5, dtype=U8, device=dev),
        scales=torch.zeros(scale_rows(rows), width // BLOCK, dtype=E4M3, device=dev),
    )
    k(x, scale, **outs)
    return outs


def logical(got):
    """A launch's results with the scale buffer replaced by the live rows' bytes in LOGICAL (row, block) order (device uint8
    ``[rows, width / 16]``): two batch layouts are compared on the bytes a row owns, wherever the layout puts them."""
    rows, dev, blocks = got["codes"].shape[0], got["codes"].device, got["scales"].shape[1]
    if (dev, blocks) not in _INDEX:
        _INDEX[dev, blocks] = scale_byte_index(MAX_ROWS, blocks * BLOCK).to(dev)
    return dict(got, scales=got["scales"].view(U8).reshape(-1)[_INDEX[dev, blocks][:rows]])


def rows_of(k, x, scale):
    """The bytes of one launch, snapshotted before the next one, with the scale bytes per row (:func:`logical`)."""
    return logical(snapshot(run(k, x, scale)))


def take(x, order):
    """The rows ``order`` of ONE operand set as a new contiguous call (the values are moved, never redrawn)."""
    return x[torch.tensor(order, dtype=torch.long, device=x.device)].contiguous()


def pick(results, order):
    """The rows ``order`` of per-row results."""
    index = torch.tensor(order, dtype=torch.long, device=next(iter(results.values())).device)
    return {name: t[index] for name, t in results.items()}


def wid(width):
    return f"w{width}"


def check_reference(got, x, scale, label):
    """The independent references on one launch's bytes."""
    assert_reference(got["codes"], got["scales"], x, scale, label=label)


@pytest.mark.parametrize("width", WIDTHS, ids=wid)
@pytest.mark.parametrize("rows", (1, 17, 160, WAVE_ROWS), ids=lambda rows: f"rows{rows}")
def test_replay(rows, width):
    """Eight executions into fresh buffers under side-stream contention: every byte of the codes and of the WHOLE scale buffer
    matches the first execution; then the independent references."""
    dev = _device_or_skip(width)
    k = make_entry(dev, width=width)
    x = make_operands(rows, dev, seed=200 + rows, width=width)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    expected = assert_replays(lambda: run(k, x, scale), repeats=8)
    check_reference(expected, x, scale, f"replay rows {rows} width {width}")


@pytest.mark.parametrize("width", WIDTHS, ids=wid)
def test_replay_on_a_fresh_entry_and_fresh_operands(width):
    """Two entries, two identical operand sets drawn afresh: byte-identical (the entry, the operand storage and every output all
    fresh)."""
    dev = _device_or_skip(width)

    def once():
        x = make_operands(24, dev, seed=9, kind="structured", width=width)
        return snapshot(run(make_entry(dev, width=width), x, scale_tensor(CONSTRUCTED_SCALE_BITS[0], dev)))

    assert_bitwise(once(), once(), "fresh entry")


@pytest.mark.parametrize("width", WIDTHS, ids=wid)
@pytest.mark.parametrize("arm, arm_id", list(zip(LAUNCH_ARMS, LAUNCH_ARM_IDS)), ids=LAUNCH_ARM_IDS)
def test_launch_on_a_side_stream_writes_the_same_bytes(arm, arm_id, width):
    """The entry launches on torch's CURRENT stream of its device: the same call under a side stream (ordered after the operands'
    producer stream) writes the bytes of the default-stream call, under every launch arm."""
    dev = _device_or_skip(width)
    k = make_entry(dev, arm, width)
    x = make_operands(17, dev, seed=61, kind="structured", width=width)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    want = snapshot(run(k, x, scale))
    side = torch.cuda.Stream(dev)
    side.wait_stream(torch.cuda.current_stream(dev))  # the operands were produced on the current stream
    with torch.cuda.stream(side):
        got = snapshot(run(k, x, scale))
    side.synchronize()
    assert_bitwise(got, want, f"side stream vs the current stream, {arm_id}")


@pytest.mark.parametrize("width", WIDTHS, ids=wid)
@pytest.mark.parametrize("bits", (ODD_SCALE_BITS, CONSTRUCTED_SCALE_BITS[1]), ids=scale_id)
def test_batch_invariance(bits, width):
    """ONE operand set of 1024 rows.  Every row alone (a one-row call) writes the bytes it writes inside the 1024-row call, inside
    every shorter call that holds it (the first 2 .. 160 rows, on both sides of the 32-row lines of a scale atom and of the 128-row
    band edge) and inside the reversed batch: its codes and its block scales (320 at width 5120, 1088 at width 17408).  What
    changes between "alone" and "inside" is the grid, the row's thread blocks, the scheduling wave they run in and the position
    of its scale bytes."""
    dev = _device_or_skip(width)
    k = make_entry(dev, width=width)
    x = make_operands(WAVE_ROWS, dev, seed=300, kind="structured", width=width)
    scale = scale_tensor(bits, dev)
    replayed = assert_replays(lambda: run(k, x, scale), repeats=3)
    check_reference(replayed, x, scale, f"batch invariance: the {WAVE_ROWS}-row call")
    full = logical(replayed)
    singles = [rows_of(k, x[r : r + 1], scale) for r in range(WAVE_ROWS)]
    alone = {name: torch.cat([one[name] for one in singles]) for name in full}
    assert_bitwise(alone, full, f"every row alone vs inside {WAVE_ROWS} rows")
    for inside in INSIDE:
        batch = rows_of(k, x[:inside], scale)
        assert_bitwise(batch, {name: t[:inside] for name, t in alone.items()}, f"the first {inside} rows as one call vs each row alone")
    reverse = list(range(WAVE_ROWS - 1, -1, -1))
    flipped = rows_of(k, take(x, reverse), scale)
    assert_bitwise({name: t.flip(0) for name, t in flipped.items()}, alone, "the reversed batch")


@pytest.mark.parametrize("width", WIDTHS, ids=wid)
def test_insertion_removal_and_reordering(width):
    """A 130-row call of ONE operand set (two scale bands), then the same rows with a row inserted near the head (rows 5 .. 129 move
    down by one: row 127 enters the second band; rows 31, 63 and 95 each move to the next quarter of their atoms), with three rows
    removed (rows 128 and 129 move up into the first band) and permuted: every row keeps the bytes it has in the first call, and the
    inserted row writes the bytes it writes alone."""
    dev = _device_or_skip(width)
    n = 130
    k = make_entry(dev, width=width)
    x = make_operands(n + 1, dev, seed=700, kind="structured", width=width)  # row n is the row to insert
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    base = rows_of(k, x[:n], scale)
    new_row = rows_of(k, x[n:], scale)
    every = {name: torch.cat([base[name], new_row[name]]) for name in base}  # the bytes of operand row r at index r
    orders = {
        "a row inserted at position 5": list(range(5)) + [n] + list(range(5, n)),
        "rows 3, 11 and the last removed": [r for r in range(n) if r not in (3, 11, n - 1)],
        "a permutation": torch.randperm(n, generator=torch.Generator(device="cpu").manual_seed(7)).tolist(),
    }
    for what, order in orders.items():
        got = rows_of(k, take(x, order), scale)
        assert_bitwise(got, pick(every, order), what)


@pytest.mark.parametrize("width", WIDTHS, ids=wid)
def test_duplicated_row_and_neighbour_isolation(width):
    """A row twice in one call: both copies equal its alone bytes.  The same row among REDRAWN neighbours -- other values around it,
    another position, a taller call: at position 5 of 64 rows and at position 128 of 160 rows (the first row of the second scale
    band) -- keeps its bytes."""
    dev = _device_or_skip(width)
    k = make_entry(dev, width=width)
    x = make_operands(8, dev, seed=400, kind="structured", width=width)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    alone = rows_of(k, x[2:3], scale)
    got = rows_of(k, take(x, [0, 1, 2, 2, 3, 4, 5, 6, 7]), scale)
    assert_bitwise(pick(got, [2]), alone, "a duplicated row, first copy")
    assert_bitwise(pick(got, [3]), alone, "a duplicated row, second copy")
    for position, others in ((5, 63), (128, 159)):
        other = make_operands(others, dev, seed=401 + others, width=width)
        mixed = torch.cat([other[:position], x[2:3], other[position:]]).contiguous()
        got = rows_of(k, mixed, scale)
        assert_bitwise(pick(got, [position]), alone, f"the row at position {position} among {others} redrawn neighbours")


@pytest.mark.parametrize("width", WIDTHS, ids=wid)
def test_inputs_are_unmodified(width):
    """``x`` and ``scale`` hold the bytes they held before the launches -- every launch arm, caller-owned and entry-owned outputs,
    at 1, 17 and 1024 rows.  ``scale`` is read in front of the dependent-launch wait and ``x`` behind it: both are inputs only."""
    dev = _device_or_skip(width)
    x = make_operands(WAVE_ROWS, dev, seed=88, kind="structured", width=width)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    before = snapshot(dict(x=x, scale=scale))
    launches = 0
    for arm in LAUNCH_ARMS:
        k = make_entry(dev, arm, width)
        for rows in (1, 17, WAVE_ROWS):
            run(k, x[:rows], scale)
            k(x[:rows], scale)
            launches += 2
    torch.cuda.synchronize()
    assert_bitwise(snapshot(dict(x=x, scale=scale)), before, f"the inputs after {launches} launches")


@pytest.mark.parametrize("width", WIDTHS, ids=wid)
def test_one_element_moves_one_block(width):
    """Locality: a change of ONE element moves the eight code bytes and the one scale byte of ITS block and no other byte of the
    call -- for the first and the last element of a block, in the first and the last block of a row and a block between them (at
    width 17408: the last block of the row's first thread block and the first block of its second, 543 and 544), in the first
    row, a row in the middle and the last row.  A code is a function of its block alone.  The operand's values are small (no
    block scale saturates) and the changed element becomes its block's new maximum, so the block's scale byte and its codes do
    move."""
    dev = _device_or_skip(width)
    rows = 9
    blocks = width // BLOCK
    row_ctas, threads = LAUNCH_OF_WIDTH[width]
    inner = (137,) if row_ctas == 1 else (threads - 1, threads)
    k = make_entry(dev, width=width)
    gen = torch.Generator(device="cpu").manual_seed(555)
    x = (torch.randn(rows, width, generator=gen) * 0.05).to(BF16).to(dev)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    base = rows_of(k, x, scale)
    assert int(base["scales"].max()) < 0x7E
    for row in (0, 4, rows - 1):
        for block in (0, *inner, blocks - 1):
            for element in (0, BLOCK - 1):
                changed = x.clone()
                column = block * BLOCK + element
                changed[row, column] = 20.0  # the block's new maximum, far above the others: its scale and its codes move
                got = rows_of(k, changed, scale)
                codes_differ = (got["codes"] != base["codes"]).cpu()
                scales_differ = (got["scales"] != base["scales"]).cpu()
                outside_codes = codes_differ.clone()
                outside_codes[row, block * (BLOCK // 2) : (block + 1) * (BLOCK // 2)] = False
                outside_scales = scales_differ.clone()
                outside_scales[row, block] = False
                where = f"element ({row}, {column})"
                assert not bool(outside_codes.any()) and not bool(outside_scales.any()), f"{where}: a byte outside the element's block moved"
                own_codes = codes_differ[row, block * (BLOCK // 2) : (block + 1) * (BLOCK // 2)]
                assert bool(scales_differ[row, block]) and bool(own_codes.any()), f"{where}: the block's own bytes did not move"


@pytest.mark.parametrize("width", WIDTHS, ids=wid)
@pytest.mark.parametrize("ceiling", (WAVE_ROWS, MAX_ROWS - 1, MAX_ROWS), ids=lambda rows: f"rows{rows}")
def test_the_row_ceiling_call(ceiling, width):
    """The 1024-row call, the call at the row ceiling (8192 rows) and the call one row below it, eight executions each under
    side-stream contention, and rows alone against the same rows inside the call: the rows on both sides of every scheduling-wave
    edge inside the call (one wave holds ``CTAS_PER_SM`` thread blocks per SM: at width 5120 that is 888 rows on a 148-SM part,
    912 on 152 SMs, 1,272 on 212 SMs -- there the 1024-row call crosses none, the ceiling crosses six; at width 17408 a wave holds
    three thread blocks per SM and a row is two of them, so the cell takes the rows around every wave edge under BOTH orders a
    grid of two thread blocks a row can be issued in), and rows 0, 511, 512 and the last row on every part.
    At the ceiling and below it each run of 1024 rows as a call of its own writes the bytes of the same rows inside the one call
    too: with the batch-invariance cell (every row alone against every row inside 1024 rows) that is every row of the one call
    against the row alone.  Whether the call crossed a wave on this part is one line of the run's "measured" section, never an
    assertion: the kernel holds no state between thread blocks, so nothing depends on it."""
    dev = _device_or_skip(width)
    import frost_routing

    k = make_entry(dev, width=width)
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    wave = k.cfg.CTAS_PER_SM * sms
    row_ctas = k.cfg.ROW_CTAS
    x = make_operands(ceiling, dev, seed=900 + ceiling - WAVE_ROWS, width=width)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    full = logical(assert_replays(lambda: run(k, x, scale), repeats=8))
    # the row of the thread block at a wave edge: the row index runs fastest (edge % ceiling) or the thread block of a row does
    at_edge = {row for edge in range(wave, ceiling * row_ctas, wave) for row in (edge % ceiling, edge // row_ctas)}
    edges = {r for row in at_edge for r in (row - 1, row, row + 1) if 0 <= r < ceiling}
    rows = sorted(edges | {0, 511, 512, ceiling - 1})
    singles = [rows_of(k, x[r : r + 1], scale) for r in rows]
    alone = {name: torch.cat([one[name] for one in singles]) for name in full}
    assert_bitwise(alone, pick(full, rows), f"rows {rows} alone vs inside {ceiling} rows ({wave} thread blocks per wave)")
    if ceiling > WAVE_ROWS:
        runs = [rows_of(k, x[b : b + WAVE_ROWS], scale) for b in range(0, ceiling, WAVE_ROWS)]
        chunked = {name: torch.cat([one[name] for one in runs]) for name in full}
        assert_bitwise(chunked, full, f"calls of at most {WAVE_ROWS} rows vs ONE call of {ceiling} rows")
    crossed = "yes" if ceiling * row_ctas > wave else "no"
    frost_routing.measured(
        f"FP4 row quantization, the call of {ceiling} rows at width {width}",
        f"crossed a scheduling wave: {crossed} (wave = {wave} thread blocks on {sms} SMs; rows compared alone: {len(rows)})",
    )


def test_row_ceiling_is_the_typed_decline():
    """The row ceiling and the empty call decline by type -- never a launch, never another provider."""
    dev = _device_or_skip()
    k = make_entry(dev)
    x = make_operands(MAX_ROWS + 1, dev, seed=25)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    snapshot(run(k, x[:MAX_ROWS], scale))
    sentinel = dict(
        codes=torch.full((MAX_ROWS + 1, WIDTH // 2), 0x77, dtype=U8, device=dev),
        scales=torch.full((scale_rows(MAX_ROWS + 1), BLOCKS), 0x77, dtype=U8, device=dev).view(E4M3),
    )
    with pytest.raises(NotImplementedError, match=f"at most {MAX_ROWS} rows per call; got {MAX_ROWS + 1}"):
        k(x, scale, **sentinel)
    with pytest.raises(ValueError, match="at least one row"):
        k(x[:0], scale, **sentinel)
    torch.cuda.synchronize()
    assert bool((sentinel["codes"] == 0x77).all()) and bool((sentinel["scales"].view(U8) == 0x77).all()), "a declined call launches nothing"


def _golden_operands(case, rows, dev, width):
    if case == "code-domain":
        x = code_domain_operand(ODD_SCALE_BITS, width).to(dev)
        assert x.shape[0] == rows
        return x
    return make_operands(rows, dev, seed=500 + rows, kind=case, width=width)


@pytest.mark.parametrize(
    "case, rows, bits, width",
    [
        pytest.param("random", 1, ODD_SCALE_BITS, WIDTH, id="random-rows1"),
        pytest.param("random", 8, QUARTER_SCALE_BITS, WIDTH, id="random-rows8"),
        pytest.param("structured", 130, CONSTRUCTED_SCALE_BITS[0], WIDTH, id="structured-rows130"),
        pytest.param("code-domain", 854, ODD_SCALE_BITS, WIDTH, id="code-domain-rows854"),
    ],
)
def test_golden(case, rows, bits, width):
    """Four small cases -- one row and eight rows of random operands under a non-power-of-two and a power-of-two global scale, 130
    structured rows (two scale bands) under a scale that separates the associations of the block scale, and the ENUMERATED code
    domain of the non-power-of-two scale (every bf16 element under every scale byte, both signs: the inputs that see the last bit
    of the approximate reciprocals, which random operands meet only by luck): three executions, the independent references, the
    launch arms on the same operands (each writes the default's bytes, so the one golden holds for every arm), then the saved
    hashes of the codes and of the whole scale buffer.  Recorded into a NEW directory with ``CUDNN_DETERMINISM_RECORD`` only after
    the replay and reference cells pass; a change of these hashes on one runtime is a change of the rounding chain and needs a
    stated numerical reason.  The codes follow the part's approximate reciprocal: a golden holds on its own runtime and is not a
    claim across GPU architectures.  Every case is at width 5120: a case of another width joins this list together with its
    recorded set, never ahead of it (a case without a set skips on every runtime and fails the strict check)."""
    dev = _device_or_skip(width)
    k = make_entry(dev, width=width)
    x = _golden_operands(case, rows, dev, width)
    scale = scale_tensor(bits, dev)
    label = f"golden {case} rows {rows} width {width}"
    actual = assert_replays(lambda: run(k, x, scale), repeats=3)
    check_reference(actual, x, scale, label)
    for arm, arm_id in zip(LAUNCH_ARMS[1:], LAUNCH_ARM_IDS[1:]):
        other = snapshot(run(make_entry(dev, arm, width), x, scale))
        assert_bitwise(other, actual, f"{label}: the {arm_id} arm")
    assert_golden(f"row-quantize-fp4-decode-w{width}-{case}-rows{rows}", dict(x=x, scale=scale), actual)


# ---------------------------------------------------------------------------------------------------------------------------
# the gate / up source (the module docstring)
# ---------------------------------------------------------------------------------------------------------------------------
def swiglu_entry(dev, arm=(None, None)):
    return make_entry(dev, arm, SWIGLU_WIDTH, SWIGLU)


def swiglu_reference(got, gate, up, scale, label):
    """The independent reference of the gate / up source on one launch's bytes."""
    assert_swiglu_reference(got["codes"], got["scales"], gate, up, scale, label=label)


@pytest.mark.parametrize("rows", (1, 17, 160, WAVE_ROWS), ids=lambda rows: f"rows{rows}")
def test_swiglu_source_replay(rows):
    """Eight executions of the gate / up source into fresh buffers under side-stream contention: every byte of the codes and of
    the WHOLE scale buffer matches the first execution; then the independent reference of the values."""
    dev = _device_or_skip(SWIGLU_WIDTH, SWIGLU)
    k = swiglu_entry(dev)
    x, gate, up = make_swiglu_x(rows, dev, seed=210 + rows)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    expected = assert_replays(lambda: run(k, x, scale), repeats=8)
    swiglu_reference(expected, gate, up, scale, f"the gate / up source, replay rows {rows}")


def test_swiglu_source_replay_on_a_fresh_entry_and_fresh_operands():
    """Two entries of the gate / up source, two identical operand sets drawn afresh: byte-identical."""
    dev = _device_or_skip(SWIGLU_WIDTH, SWIGLU)

    def once():
        x = make_swiglu_x(24, dev, seed=19)[0]
        return snapshot(run(swiglu_entry(dev), x, scale_tensor(CONSTRUCTED_SCALE_BITS[0], dev)))

    assert_bitwise(once(), once(), "the gate / up source, fresh entry")


@pytest.mark.parametrize("bits", (ODD_SCALE_BITS, CONSTRUCTED_SCALE_BITS[1]), ids=scale_id)
def test_swiglu_source_batch_invariance(bits):
    """ONE operand set of 1024 rows of the gate / up source.  Every row alone (a one-row call) writes the bytes it writes inside
    the 1024-row call, inside every shorter call that holds it (the first 2 .. 160 rows) and inside the reversed batch: its
    codes and its 1088 block scales.  A scheduling wave holds three thread blocks per SM and a row is two of them, so the
    1024-row call crosses several waves on every served part."""
    dev = _device_or_skip(SWIGLU_WIDTH, SWIGLU)
    k = swiglu_entry(dev)
    x, gate, up = make_swiglu_x(WAVE_ROWS, dev, seed=310)
    scale = scale_tensor(bits, dev)
    replayed = assert_replays(lambda: run(k, x, scale), repeats=3)
    swiglu_reference(replayed, gate, up, scale, f"the gate / up source, batch invariance: the {WAVE_ROWS}-row call")
    full = logical(replayed)
    singles = [rows_of(k, x[r : r + 1], scale) for r in range(WAVE_ROWS)]
    alone = {name: torch.cat([one[name] for one in singles]) for name in full}
    assert_bitwise(alone, full, f"the gate / up source: every row alone vs inside {WAVE_ROWS} rows")
    for inside in INSIDE:
        batch = rows_of(k, x[:inside], scale)
        assert_bitwise(batch, {name: t[:inside] for name, t in alone.items()}, f"the gate / up source: the first {inside} rows as one call vs each row alone")
    reverse = list(range(WAVE_ROWS - 1, -1, -1))
    flipped = rows_of(k, take(x, reverse), scale)
    assert_bitwise({name: t.flip(0) for name, t in flipped.items()}, alone, "the gate / up source: the reversed batch")


def test_swiglu_source_insertion_removal_reordering_duplicates_and_neighbours():
    """A 130-row call of ONE operand set of the gate / up source (two scale bands), then the same rows with a row inserted near
    the head, with three rows removed, permuted, and with one row twice in the call: every row keeps the bytes it has in the
    first call and the inserted row writes the bytes it writes alone.  The same row among REDRAWN neighbours -- at position 5
    of 64 rows and at position 128 of 160 rows -- keeps its bytes."""
    dev = _device_or_skip(SWIGLU_WIDTH, SWIGLU)
    n = 130
    k = swiglu_entry(dev)
    x = make_swiglu_x(n + 1, dev, seed=710)[0]  # row n is the row to insert
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    base = rows_of(k, x[:n], scale)
    new_row = rows_of(k, x[n:], scale)
    every = {name: torch.cat([base[name], new_row[name]]) for name in base}  # the bytes of operand row r at index r
    orders = {
        "a row inserted at position 5": list(range(5)) + [n] + list(range(5, n)),
        "rows 3, 11 and the last removed": [r for r in range(n) if r not in (3, 11, n - 1)],
        "a permutation": torch.randperm(n, generator=torch.Generator(device="cpu").manual_seed(8)).tolist(),
        "row 2 twice": [0, 1, 2, 2, 3, 4, 5, 6, 7],
    }
    for what, order in orders.items():
        got = rows_of(k, take(x, order), scale)
        assert_bitwise(got, pick(every, order), f"the gate / up source: {what}")
    alone = rows_of(k, x[2:3], scale)
    for position, others in ((5, 63), (128, 159)):
        other = make_swiglu_x(others, dev, seed=411 + others)[0]
        mixed = torch.cat([other[:position], x[2:3], other[position:]]).contiguous()
        got = rows_of(k, mixed, scale)
        assert_bitwise(pick(got, [position]), alone, f"the gate / up source: the row at position {position} among {others} redrawn neighbours")


def test_swiglu_source_inputs_are_unmodified():
    """``x`` and ``scale`` hold the bytes they held before the launches of the gate / up source -- every launch arm, caller-owned
    and entry-owned outputs, at 1, 17 and 1024 rows."""
    dev = _device_or_skip(SWIGLU_WIDTH, SWIGLU)
    x = make_swiglu_x(WAVE_ROWS, dev, seed=89)[0]
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    before = snapshot(dict(x=x, scale=scale))
    launches = 0
    for arm in LAUNCH_ARMS:
        k = swiglu_entry(dev, arm)
        for rows in (1, 17, WAVE_ROWS):
            run(k, x[:rows], scale)
            k(x[:rows], scale)
            launches += 2
    torch.cuda.synchronize()
    assert_bitwise(snapshot(dict(x=x, scale=scale)), before, f"the inputs after {launches} launches of the gate / up source")


def test_swiglu_source_one_gate_or_up_value_moves_one_block():
    """Locality of the gate / up source: a change of ONE gate value or of ONE up value moves the eight code bytes and the one
    scale byte of the block of ITS CHANNEL and no other byte of the call -- for the first and the last channel of a block, in
    the first and the last block of a row and on both sides of the seam between a row's two thread blocks (blocks 543 and
    544), in the first row, a row in the middle and the last row.  The gate value of channel ``c`` is column
    ``128 (c // 64) + c % 64`` of ``x`` and its up value sits 64 columns behind it, so a kernel that paired a gate with the
    up value of another channel moves another block here.  The operand's values are small (no block scale saturates; every
    gate is at least 0.5 in magnitude and every up value at least 0.02) and the changed value makes its channel the block's
    new maximum, so the block's scale byte and its codes do move."""
    dev = _device_or_skip(SWIGLU_WIDTH, SWIGLU)
    rows, blocks, half = 5, SWIGLU_WIDTH // BLOCK, SWIGLU_WIDTH // BLOCK // 2
    k = swiglu_entry(dev)
    gen = torch.Generator(device="cpu").manual_seed(556)
    sign = lambda: torch.where(torch.rand(rows, SWIGLU_WIDTH, generator=gen) < 0.5, -1.0, 1.0)  # noqa: E731
    gate = (sign() * (0.5 + torch.rand(rows, SWIGLU_WIDTH, generator=gen) * 2.5)).to(BF16)
    up = (sign() * (0.02 + torch.rand(rows, SWIGLU_WIDTH, generator=gen) * 0.1)).to(BF16)
    x = interleave_gate_up(gate, up).to(dev)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    base = rows_of(k, x, scale)
    assert int(base["scales"].max()) < 0x7E
    for row in (0, 2, rows - 1):
        for block in (0, half - 1, half, blocks - 1):
            for element in (0, BLOCK - 1):
                channel = block * BLOCK + element
                column = 2 * SWIGLU_HALF * (channel // SWIGLU_HALF) + channel % SWIGLU_HALF
                for what, at, value in (("gate", column, 100.0), ("up", column + SWIGLU_HALF, 50.0)):
                    changed = x.clone()
                    changed[row, at] = value  # the channel's value becomes the block's new maximum: its scale and its codes move
                    got = rows_of(k, changed, scale)
                    codes_differ = (got["codes"] != base["codes"]).cpu()
                    scales_differ = (got["scales"] != base["scales"]).cpu()
                    outside_codes = codes_differ.clone()
                    outside_codes[row, block * (BLOCK // 2) : (block + 1) * (BLOCK // 2)] = False
                    outside_scales = scales_differ.clone()
                    outside_scales[row, block] = False
                    where = f"the {what} value of channel ({row}, {channel}), column {at} of x"
                    assert not bool(outside_codes.any()) and not bool(outside_scales.any()), f"{where}: a byte outside the channel's block moved"
                    own_codes = codes_differ[row, block * (BLOCK // 2) : (block + 1) * (BLOCK // 2)]
                    assert bool(scales_differ[row, block]) and bool(own_codes.any()), f"{where}: the block's own bytes did not move"
