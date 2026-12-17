# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import time

import pytest
import torch
import torch.distributed as dist


def _require(backend, world):
    """Skip in the parent, before spawning: a skip inside a rank would fail the test instead."""
    if not dist.is_available():
        pytest.skip("torch.distributed is not available")
    if backend == "nccl":
        if not dist.is_nccl_available():
            pytest.skip("torch was built without NCCL")
        if torch.cuda.device_count() < world:
            pytest.skip(f"NCCL with {world} ranks needs {world} GPUs; found {torch.cuda.device_count()}")
    from cudnn.communication.batch_invariant._plan import require_fold_dsl

    try:
        require_fold_dsl(torch.cuda.current_device())
    except ImportError as error:
        pytest.skip(str(error))


@pytest.fixture
def spawn_ranks(tmp_path):
    """``spawn_ranks(worker, backend, world)`` runs ``worker(rank, world, store, backend)`` in ``world`` processes and
    fails the test when a rank raises or the ranks outlive the deadline."""

    def run(worker, backend, world, timeout_seconds=900):
        import torch.multiprocessing as mp

        _require(backend, world)
        context = mp.spawn(worker, args=(world, str(tmp_path / "store"), backend), nprocs=world, join=False)
        deadline = time.monotonic() + timeout_seconds
        while not context.join(timeout=1.0):
            if time.monotonic() > deadline:
                for process in context.processes:
                    if process.is_alive():
                        process.terminate()
                for process in context.processes:
                    process.join(timeout=30)
                pytest.fail(f"{worker.__name__} on {world} {backend} ranks did not finish within {timeout_seconds} s")

    return run
