# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Determinism of the batch-invariant collectives (forward only; they have no backward).

Each rank replays every collective with fresh outputs under concurrent GPU work, and checks that an all-reduced row
keeps its bytes when the batch around it shrinks, grows, is reordered, duplicates rows or changes its other rows; when
the all-reduce placement is pinned either way; and when the row is summed by reduce-scatter or reduce instead. A size
whose fold threads loop over several vectors is included. The CPU reference defines every byte, so no golden is kept:
a golden would only repeat it.
"""

import pytest

from communication.batch_invariant.collective_workers import determinism_worker


@pytest.mark.parametrize(
    "backend, world",
    [
        pytest.param("gloo", 3, marks=pytest.mark.L0, id="fwd-bf16-f16-f32-gloo-3"),
        pytest.param("nccl", 2, marks=pytest.mark.L0, id="fwd-bf16-f16-f32-nccl-2"),
    ],
)
def test_collectives_replay_and_are_batch_invariant(spawn_ranks, backend, world):
    spawn_ranks(determinism_worker, backend, world)
