# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test-suite conftest for the FROST DSL SDPA engines."""

import os

import pytest

# Most host threads a test process gives torch's CPU reference math (sdpa.ci_mode.use_cpu_reference). One process per GPU on a
# many-core host would otherwise each start one thread per core, and concurrent runs stall in the float64 reference.
_CPU_REFERENCE_THREADS = 16


@pytest.fixture(autouse=True, scope="module")
def _cap_cpu_reference_threads():
    """Cap torch's intra-op CPU threads for each module here, restoring them after it, unless OMP_NUM_THREADS already chose a
    count or torch is not installed."""
    if os.environ.get("OMP_NUM_THREADS"):
        yield
        return
    try:
        import torch
    except ImportError:
        yield
        return

    previous = torch.get_num_threads()
    torch.set_num_threads(min(_CPU_REFERENCE_THREADS, previous))
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def _frost_opt_in(monkeypatch):
    """The FROST manifest rows are opt-in; this suite exercises them.

    Per test rather than at import, so the flag cannot leak into the rest of a
    full ``pytest test/python`` session and silently opt everything in."""
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")


def pytest_collection_modifyitems(config, items):
    """The d512 2x2 twin arm (``d512_arm`` in test_sdpa_fwd_dsl_sm100.py) changes only what a d512 plan lowers to:
    drop the ``two_by_two`` cell of every callspec whose id names another flavor, so `-k "d512 or dsv4"` lists each
    d512 id exactly twice and the other flavors' ids stay single."""
    keep, drop = [], []
    for item in items:
        cs = getattr(item, "callspec", None)
        twin = cs is not None and cs.params.get("d512_arm") == "two_by_two"
        if twin and not ("d512" in item.nodeid or "dsv4" in item.nodeid):
            drop.append(item)
        else:
            keep.append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep

    from pr_grid_cases import select_pr_grids

    select_pr_grids(config, items)
