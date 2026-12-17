# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Determinism of the gated RMSNorm + quantize prefill step (``cudnn.norm.frost.GatedNormQuantPrefill``), raw bytes throughout:
bitwise replay into fresh buffers under side-stream contention at 1, 17, 297 and 2048 rows; a fresh entry on fresh identical
operands; a launch on a side stream; batch invariance of every row -- alone (a one-row call) against the same row inside the
first 2 .. 1024 rows of ONE operand set, inside the reversed batch, after an insertion, a removal and a permutation of its
neighbours, duplicated inside one call, and with every other row redrawn or replaced by rows of huge values; the inputs
unmodified by a launch; a change of ONE element of ``o`` moving bytes of its own head only, of ONE element of ``z`` moving its
own element only, and a change of the scale moving codes only; the row ceiling call across scheduling waves; the row ceiling and
the empty call as typed declines; and the goldens (two small cases, recorded with ``CUDNN_DETERMINISM_RECORD=<new dir>`` only
after the replay and the references pass).

DIRECTIONS.  The step is an INFERENCE step: forward only.  It has no backward entry, no gradient and no state, so this module
has no backward cell -- that direction does not exist by contract; it is not a coverage gap of an existing path.  The results are
the buffers a launch writes: ``codes`` and, in the form that has it, ``out``.  The entry owns no output and no scratch.  An empty
call (zero rows) is not served: it is a typed decline, pinned below, so there is no empty-sequence cell.

WHAT IS HELD FIXED.  An element's bytes are a function of its head's values of ``o``, of its own ``z`` and weight, and of the
scale: the sum of squares of a head is a FIXED tree inside the row's thread block (a balanced tree over a thread's eight
elements, a butterfly over the sixteen lanes of the head -- its shape is that of 128 elements, whatever the row count), and
there is no split, no pick and no knob that selects another association, so there is nothing to pin across batch layouts
besides the operands.  The cells build the operands ONCE and slice / permute them (the row under test is never redrawn).  Every
output is a fresh caller-owned, sentinel-filled buffer, so a reused buffer cannot make a comparison pass.  The independent
references are separate checks and gate the goldens: the static rule on the launch's own bf16 output here
(``gated_norm_quant_prefill_utils.assert_static_codes``), and every byte against the fused decode step in the functional
module."""

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from gated_norm_quant_prefill_utils import (  # noqa: E402
    BF16,
    HEAD_DIM,
    HEADS,
    WIDTH,
    _device_or_skip,
    as_bytes,
    assert_static_codes,
    fresh_outputs,
    make_entry,
    make_operands,
    run,
)

from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot  # noqa: E402

from cudnn.norm.frost.kernel import gated_norm_quant_prefill_config as kcfg  # noqa: E402

pytestmark = [pytest.mark.L0]

MAX_ROWS = kcfg.MAX_ROWS
#: the row counts a batch-invariance cell runs as ONE call besides its whole operand set
INSIDE = (2, 3, 8, 16, 17, 64, 129, 160)
FORMS = (False, True)
FORM_IDS = ("codes", "out-and-codes")


def rows_of(k, operands):
    """The bytes of one launch, snapshotted before the next one."""
    return as_bytes(snapshot(run(k, operands)))


def first(operands, rows):
    """The first ``rows`` rows of ONE operand set (views: the values are not moved)."""
    return operands[0][:rows], operands[1][:rows], operands[2], operands[3]


def take(operands, order):
    """The rows ``order`` of ONE operand set as a new contiguous call, ``o`` and ``z`` by the same order (the values are moved,
    never redrawn; the weight and the scale are the set's)."""
    index = torch.tensor(order, dtype=torch.long, device=operands[0].device)
    return operands[0][index].contiguous(), operands[1][index].contiguous(), operands[2], operands[3]


def pick(results, order):
    """The rows ``order`` of per-row results."""
    index = torch.tensor(order, dtype=torch.long, device=next(iter(results.values())).device)
    return {name: t[index] for name, t in results.items()}


def wave_edges(dev, below=MAX_ROWS):
    """The row counts below ``below`` at which a scheduling wave of this part can end: every multiple of its SM count.  A wave
    runs one or two thread blocks per SM -- the compiled kernel's registers decide, not the config -- and an edge of each is
    such a multiple."""
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    return list(range(sms, below, sms))


@pytest.mark.parametrize("bf16", FORMS, ids=FORM_IDS)
@pytest.mark.parametrize("rows", (1, 17, 297, 2048), ids=lambda rows: f"rows{rows}")
def test_replay(rows, bf16):
    """Eight executions into fresh buffers under side-stream contention: every byte of the codes (and of ``out``) matches the
    first execution; then the independent reference on the form that writes ``out``."""
    dev = _device_or_skip()
    k = make_entry(dev, bf16=bf16)
    operands = make_operands(rows, dev, seed=200 + rows, kind="structured")
    expected = assert_replays(lambda: run(k, operands), repeats=8)
    if bf16:
        assert_static_codes(expected, operands[3], label=f"replay rows {rows}")


def test_replay_on_a_fresh_entry_and_fresh_operands():
    """Two entries, two identical operand sets drawn afresh: byte-identical (the entry, the operand storage and every output
    all fresh)."""
    dev = _device_or_skip()

    def once():
        return snapshot(run(make_entry(dev, bf16=True), make_operands(24, dev, seed=9, kind="structured")))

    assert_bitwise(once(), once(), "fresh entry")


@pytest.mark.parametrize("bf16", FORMS, ids=FORM_IDS)
def test_launch_on_a_side_stream_writes_the_same_bytes(bf16):
    """The entry launches on torch's CURRENT stream of its device: the same call under a side stream (ordered after the
    operands' producer stream) writes the bytes of the default-stream call."""
    dev = _device_or_skip()
    k = make_entry(dev, bf16=bf16)
    operands = make_operands(17, dev, seed=61, kind="structured")
    want = snapshot(run(k, operands))
    side = torch.cuda.Stream(dev)
    side.wait_stream(torch.cuda.current_stream(dev))  # the operands were produced on the current stream
    with torch.cuda.stream(side):
        got = snapshot(run(k, operands))
    side.synchronize()
    assert_bitwise(got, want, "side stream vs the current stream")


def test_batch_invariance():
    """ONE operand set of 1024 rows.  Every row alone (a one-row call) writes the bytes it writes inside the 1024-row call,
    inside every shorter call that holds it (the first 2 .. 160 rows and the rows around this part's first two scheduling-wave
    edges) and inside the reversed batch.  What changes between "alone" and "inside" is the grid, the row's thread block and the
    scheduling wave it runs in."""
    dev = _device_or_skip()
    rows = 1024
    k = make_entry(dev, bf16=True)
    operands = make_operands(rows, dev, seed=300, kind="structured")
    full = assert_replays(lambda: run(k, operands), repeats=3)
    assert_static_codes(full, operands[3], label=f"batch invariance: the {rows}-row call")
    full = as_bytes(full)
    singles = [rows_of(k, take(operands, [r])) for r in range(rows)]
    alone = {name: torch.cat([one[name] for one in singles]) for name in full}
    assert_bitwise(alone, full, f"every row alone vs inside {rows} rows")
    around = {n for edge in wave_edges(dev)[:2] for n in (edge - 1, edge, edge + 1) if 1 < n < rows}
    for inside in sorted({*INSIDE, *around}):
        batch = rows_of(k, first(operands, inside))
        assert_bitwise(batch, {name: t[:inside] for name, t in alone.items()}, f"the first {inside} rows as one call vs each row alone")
    reverse = list(range(rows - 1, -1, -1))
    flipped = rows_of(k, take(operands, reverse))
    assert_bitwise({name: t.flip(0) for name, t in flipped.items()}, alone, "the reversed batch")


def test_insertion_removal_and_reordering():
    """A 40-row call of ONE operand set, then the same rows with a row inserted near the head, with three rows removed and
    permuted: every row keeps the bytes it has in the first call, and the inserted row writes the bytes it writes alone."""
    dev = _device_or_skip()
    n = 40
    k = make_entry(dev, bf16=True)
    operands = make_operands(n + 1, dev, seed=700, kind="structured")  # row n is the row to insert
    base = rows_of(k, first(operands, n))
    new_row = rows_of(k, take(operands, [n]))
    every = {name: torch.cat([base[name], new_row[name]]) for name in base}  # the bytes of operand row r at index r
    orders = {
        "a row inserted at position 5": list(range(5)) + [n] + list(range(5, n)),
        "rows 3, 11 and the last removed": [r for r in range(n) if r not in (3, 11, n - 1)],
        "a permutation": torch.randperm(n, generator=torch.Generator(device="cpu").manual_seed(7)).tolist(),
    }
    for what, order in orders.items():
        got = rows_of(k, take(operands, order))
        assert_bitwise(got, pick(every, order), what)


def test_duplicated_row_and_neighbour_isolation():
    """A row twice in one call: both copies equal its alone bytes.  The same row among REDRAWN neighbours -- other values around
    it, another position, a taller call -- and between two rows of the largest finite magnitude keeps its bytes: a head's sum
    is its own."""
    dev = _device_or_skip()
    k = make_entry(dev, bf16=True)
    operands = make_operands(8, dev, seed=400)
    o, z, weight, scale = operands
    alone = rows_of(k, take(operands, [2]))
    got = rows_of(k, take(operands, [0, 1, 2, 2, 3, 4, 5, 6, 7]))
    assert_bitwise(pick(got, [2]), alone, "a duplicated row, first copy")
    assert_bitwise(pick(got, [3]), alone, "a duplicated row, second copy")
    for position, others in ((5, 63), (299, 600)):
        other_o, other_z, _, _ = make_operands(others, dev, seed=401 + others)
        mixed_o = torch.cat([other_o[:position], o[2:3], other_o[position:]]).contiguous()
        mixed_z = torch.cat([other_z[:position], z[2:3], other_z[position:]]).contiguous()
        got = rows_of(k, (mixed_o, mixed_z, weight, scale))
        assert_bitwise(pick(got, [position]), alone, f"the row at position {position} among {others} redrawn neighbours")
    huge = torch.full((1, WIDTH), 3.0e38, dtype=BF16, device=dev)  # a head of these has an infinite sum of squares: its output is zeros
    zeros = torch.zeros((1, WIDTH), dtype=BF16, device=dev)
    got = rows_of(k, (torch.cat([huge, o[2:3], -huge]).contiguous(), torch.cat([zeros, z[2:3], zeros]).contiguous(), weight, scale))
    assert_bitwise(pick(got, [1]), alone, "the row between two rows of huge values")


def test_inputs_are_unmodified():
    """``o``, ``z``, the weight and the scale hold the bytes they held before the launches -- both forms, at 1, 17 and 1024
    rows."""
    dev = _device_or_skip()
    operands = make_operands(1024, dev, seed=88, kind="structured")
    names = ("o", "z", "weight", "scale")
    before = snapshot(dict(zip(names, operands)))
    launches = 0
    for bf16 in FORMS:
        k = make_entry(dev, bf16=bf16)
        for rows in (1, 17, 1024):
            run(k, first(operands, rows))
            launches += 1
    torch.cuda.synchronize()
    assert_bitwise(snapshot(dict(zip(names, operands))), before, f"the inputs after {launches} launches")


def test_one_element_moves_its_own_head_only():
    """Locality.  A change of ONE element of ``o`` that makes it its head's largest moves that element's ``out`` and bytes of
    other elements of ITS head (the head's reciprocal root moved) and no byte of any other head or row.  A change of ONE element
    of ``z`` moves that element's ``out`` and no byte of any other element.  For elements of the first and the last vector of the first, a middle
    and the last head, in the first row, a row in the middle and the last row."""
    dev = _device_or_skip()
    rows = 9
    k = make_entry(dev, bf16=True)
    operands = make_operands(rows, dev, seed=555)
    base = rows_of(k, operands)
    for row in (0, 4, rows - 1):
        for head, column in ((0, 0), (0, 7), (23, 64), (HEADS - 1, HEAD_DIM - 8), (HEADS - 1, HEAD_DIM - 1)):
            where = f"element ({row}, {head}, {column})"
            changed = operands[0].clone()
            view = changed.view(rows, HEADS, HEAD_DIM)
            view[row, head, column] = 64.0 * float(view[row, head].float().abs().max())  # far above every other element of its head
            got = rows_of(k, (changed, *operands[1:]))
            outside = torch.ones(rows, HEADS, dtype=torch.bool, device=dev)
            outside[row, head] = False
            for name in ("out", "codes"):
                differ = (got[name] != base[name]).view(rows, HEADS, HEAD_DIM)
                assert not bool(differ[outside].any()), f"{where} of o: a byte of {name} outside its head moved"
                own = differ[row, head]
                assert int(own.sum()) > 1 and (name == "codes" or bool(own[column])), f"{where} of o: {int(own.sum())} elements of {name} of its head moved"
            changed = operands[1].clone()
            view = changed.view(rows, HEADS, HEAD_DIM)
            view[row, head, column] = -view[row, head, column] + 9.0
            got = rows_of(k, (operands[0], changed, *operands[2:]))
            for name in ("out", "codes"):
                differ = (got[name] != base[name]).view(rows, HEADS, HEAD_DIM)
                moved = int(differ.sum())
                assert moved == int(differ[row, head, column]) and (name == "codes" or moved == 1), f"{where} of z: {moved} elements of {name} moved"


def test_the_scale_moves_codes_only():
    """The scale enters behind the rounding to bf16: another scale writes the same ``out``, bit for bit, and other codes -- and
    those are the static rule under that scale.  The two ends of the scale's contract are among them: at ``2**-100`` every
    nonzero output saturates, at ``2**100`` every code is a zero."""
    dev = _device_or_skip()
    k = make_entry(dev, bf16=True)
    o, z, weight, scale = make_operands(33, dev, seed=77, kind="structured")
    base = snapshot(run(k, (o, z, weight, scale)))
    for value in (0.5, 0.013, 3.0e-5, 7.0, 2.0**-100, 2.0**100):
        other = torch.tensor([value], dtype=scale.dtype, device=dev)
        got = snapshot(run(k, (o, z, weight, other)))
        assert_bitwise({"out": got["out"]}, {"out": base["out"]}, f"out under the scale {value}")
        assert bool((as_bytes(got)["codes"] != as_bytes(base)["codes"]).any()), f"the scale {value} moved no code"
        assert_static_codes(got, other, label=f"the scale {value}")


def test_the_row_ceiling_call():
    """The 16384-row call -- 2048 distinct rows, eight times -- three executions under side-stream contention.  Every copy of
    the 2048 rows writes the bytes of the first copy (a row's bytes do not depend on its position or on the scheduling wave it
    runs in), and the first copy writes the bytes of the 2048-row call; rows on both sides of this part's first scheduling-wave
    edges, alone, write the bytes they write inside.  How many rows were compared alone is one line of the run's "measured"
    section, never an assertion: the kernel holds no state between thread blocks."""
    dev = _device_or_skip()
    import frost_routing

    k = make_entry(dev, bf16=True)
    distinct, copies = 2048, MAX_ROWS // 2048
    o, z, weight, scale = make_operands(distinct, dev, seed=900)
    operands = (o.repeat(copies, 1), z.repeat(copies, 1), weight, scale)
    assert operands[0].shape[0] == MAX_ROWS
    full = as_bytes(assert_replays(lambda: run(k, operands), repeats=3))
    part = rows_of(k, (o, z, weight, scale))
    for copy in range(copies):
        assert_bitwise({name: t[copy * distinct : (copy + 1) * distinct] for name, t in full.items()}, part, f"copy {copy} of the rows inside {MAX_ROWS} rows")
    edges = {r for edge in wave_edges(dev)[:4] + wave_edges(dev)[-2:] for r in (edge - 1, edge, edge + 1) if 0 <= r < MAX_ROWS}
    rows = sorted(edges | {0, MAX_ROWS // 2 - 1, MAX_ROWS // 2, MAX_ROWS - 1})
    singles = [rows_of(k, take(operands, [r])) for r in rows]
    alone = {name: torch.cat([one[name] for one in singles]) for name in full}
    assert_bitwise(alone, pick(full, rows), f"rows {rows} alone vs inside {MAX_ROWS} rows")
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    frost_routing.measured(
        "gated RMSNorm + quantize prefill step, the row ceiling call",
        f"{copies} copies of {distinct} rows compared inside the {MAX_ROWS}-row call; rows compared alone against it: {len(rows)} (around multiples of {sms} SMs)",
    )


def test_row_ceiling_is_the_typed_decline():
    """The row ceiling and the empty call decline by type -- never a launch, never another provider."""
    dev = _device_or_skip()
    k = make_entry(dev, bf16=True)
    o, z, weight, scale = make_operands(2, dev, seed=25)
    snapshot(run(k, (o, z, weight, scale)))
    sentinel = fresh_outputs(2, dev, True)
    tall = (o[:1].expand(MAX_ROWS + 1, WIDTH), z[:1].expand(MAX_ROWS + 1, WIDTH), weight, scale)
    with pytest.raises(NotImplementedError, match=f"at most {MAX_ROWS} rows"):
        k(*tall, **sentinel)
    with pytest.raises(ValueError, match="at least one row"):
        k(o[:0], z[:0], weight, scale, **sentinel)
    torch.cuda.synchronize()
    want = fresh_outputs(2, dev, True)
    assert_bitwise(as_bytes(sentinel), as_bytes(want), "a declined call launches nothing")


@pytest.mark.parametrize("case, rows", [pytest.param("random", 1, id="random-rows1"), pytest.param("structured", 8, id="structured-rows8")])
def test_golden(case, rows):
    """Two small cases -- one random row, and eight structured rows (a head of zeros, of negative zeros, of values whose
    squares underflow, of values whose sum of squares overflows, ONE value in the first / the last column of a head, a gate of
    zeros, of the largest negative magnitude and of 40, a gate sweep): three executions, the independent reference, the form
    without ``out`` on the same operands (it writes the same codes, so the one golden holds for both forms), then the saved
    hashes of ``out`` and of the codes.  Recorded into a NEW directory with ``CUDNN_DETERMINISM_RECORD`` only after the replay
    and reference cells pass; a change of these hashes is a change of the rounding chain and needs a stated numerical reason."""
    dev = _device_or_skip()
    k = make_entry(dev, bf16=True)
    operands = make_operands(rows, dev, seed=500 + rows, kind=case)
    label = f"golden {case} rows {rows}"
    actual = assert_replays(lambda: run(k, operands), repeats=3)
    assert_static_codes(actual, operands[3], label=label)
    other = snapshot(run(make_entry(dev, bf16=False), operands))
    assert_bitwise(other, {"codes": actual["codes"]}, f"{label}: the form without out")
    assert_golden(f"gated-norm-quant-prefill-h{HEADS}x{HEAD_DIM}-{case}-rows{rows}", dict(zip(("o", "z", "weight", "scale"), operands)), actual)
