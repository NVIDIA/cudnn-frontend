# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The schedule of a BF16 activation against an FP32 weight picks a near-best plan on recorded cells.

``tf32_widen_cells.json.gz`` holds, per (GPU, N, K, M) cell, the time of every leg the sweep ran: the cast pass and the
shared-memory widen at their own records, the tensor-memory widen at each record of the swept subset, and the default the
schedule picked when the cell was recorded. Each cell carries the hardware profile the schedule keys on, so the test replays
the pick on a CPU host and prices it: regret = t(pick) / t(fastest leg the kernel still runs). A leg whose record the kernel
no longer admits (``_schedule.tf32_admits``) is no plan the schedule could pick, so it is not the bar; a record the kernel
runs but the cost model does not rank still is.

Bounds, per GPU: the geomean <= ``GEOMEAN_BOUND``, and every cell <= ``CELL_BOUND`` x (1 + the larger round-to-round spread,
(max - min) / median, of the two legs compared): two legs cannot be ranked closer than they move between rounds. A pick the sweep did not time (a record
outside the swept subset, or one that moved since) is stale; more than ``STALE_BOUND`` of the cells fails the test, and the
fixture is then regenerated with ``benchmark/gemm/batch_invariant_tf32_widen_cells.py``.
"""

import functools
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

FIXTURE = Path(__file__).with_name("tf32_widen_cells.json.gz")
CELL_BOUND = 1.25
GEOMEAN_BOUND = 1.05
STALE_BOUND = 0.02


@functools.lru_cache(maxsize=1)
def _cells():
    with gzip.open(FIXTURE, "rt") as fh:
        return json.load(fh)["cells"]


def _pick(cell):
    from cudnn.gemm.batch_invariant import _schedule as S

    part = S.PART_TABLE[cell["family"]]
    caps = tuple(tuple(c) for c in cell["capacities"])
    geo = S._schedule_for_profile.__wrapped__(cell["m"], cell["n"], cell["k"], "k", "tf32", 1, part, cell["sm_count"], cell["l2"], caps, True)
    return f"{geo.widen}:{geo.knobs}"


@functools.lru_cache(maxsize=2)
def _records(split):
    from cudnn.gemm.batch_invariant._knobs import knob_product

    return {str(knobs): knobs for knobs in knob_product(cta_chunks=split, in_fmt="tf32")}


def _runs(cell, leg):
    """Whether the kernel still runs the timed leg ``widen:record`` at the cell's shape."""
    from cudnn.gemm.batch_invariant import _schedule as S

    widen, _, record = leg.partition(":")
    knobs = _records(cell["chunks"] > 1).get(record)
    return knobs is not None and S.tf32_admits(knobs, cell["m"], cell["n"], cell["k"], "k", cell["chunks"], widen)


def test_tf32_widen_schedule_is_near_best():
    regrets, stale, worst = defaultdict(list), [], []
    for cell in _cells():
        us = {key: t for key, t in cell["us"].items() if key != "fp32"}
        pick = _pick(cell)
        if pick not in us:
            stale.append((cell["gpu"], cell["n"], cell["k"], cell["m"], pick))
            continue
        best = next(key for key in sorted(us, key=us.get) if key == pick or _runs(cell, key))
        regret = us[pick] / us[best]
        regrets[cell["gpu"]].append(regret)
        if regret > CELL_BOUND * (1 + max(cell["spread"][pick], cell["spread"][best])):
            worst.append((round(regret, 3), cell["gpu"], cell["n"], cell["k"], cell["m"], pick, best))
    assert len(stale) <= STALE_BOUND * len(_cells()), f"{len(stale)} stale cells, regenerate the fixture: {stale[:5]}"
    assert not worst, f"cells past {CELL_BOUND}x the fastest leg (widened by its noise): {sorted(worst, reverse=True)[:5]}"
    for gpu, values in regrets.items():
        geomean = math.exp(sum(map(math.log, values)) / len(values))
        assert geomean <= GEOMEAN_BOUND, f"{gpu}: geomean regret {geomean:.3f} over {len(values)} cells"
