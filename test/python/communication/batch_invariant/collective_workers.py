# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bodies of the spawned ranks of the batch-invariant collective tests.

Each worker runs in its own process (``rank`` from ``torch.multiprocessing.spawn``) and joins a group through a file
store. gloo moves CUDA tensors through the host, so any number of ranks share one GPU; NCCL ranks take a GPU each. Every
rank issues the same sequence of collectives. A failed check raises, which fails the spawning test.
"""

from datetime import timedelta

import torch
import torch.distributed as dist

from communication.batch_invariant.collective_reference import KINDS, ROOTED, contributions, expected, fold
from determinism_utils import assert_replays
from test_utils import bitwise_bits

DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SENTINEL = 0x5A


def _init(rank, world, init_file, backend):
    device = torch.device("cuda", rank if backend == "nccl" else 0)
    torch.cuda.set_device(device)
    extra = {"device_id": device} if backend == "nccl" else {}
    dist.init_process_group(backend, init_method=f"file://{init_file}", rank=rank, world_size=world, timeout=timedelta(seconds=180), **extra)
    return device


def _ops(kind, x, group=None, root=None):
    import cudnn

    function = getattr(cudnn.ops, f"{kind}_forward")
    kwargs = {"root": root} if kind in ROOTED else {}
    return function(x, group=group, batch_invariant=True, **kwargs)["output"]


def _pinned(placement, x):
    """all_reduce on a pinned placement; None when the placement does not apply to ``x``."""
    from cudnn.communication.batch_invariant.api import _collective

    try:
        return _collective("all_reduce", x, None, None, placement)["output"]
    except ValueError as error:
        assert placement in str(error), error
        return None


class _Graph:
    """One collective graph, built once; ``out is x`` binds the input and the output to one buffer."""

    def __init__(self, kind, x, group=None, root=None):
        import cudnn

        self.graph = cudnn.pygraph(compute_data_type=cudnn.data_type.FLOAT)
        self.x = self.graph.tensor_like(x)
        attrs = {} if group is None else {"group": group}
        if kind in ROOTED:
            attrs["root"] = root
        self.y = getattr(self.graph, kind)(self.x, **attrs)
        self.y.set_output(True)
        self.graph.build()
        assert self.graph.selected_engine.name == "batch_invariant_collective", self.graph.selected_engine
        self.workspace = torch.empty(self.graph.get_workspace_size(), dtype=torch.uint8, device=x.device)

    def __call__(self, x, out):
        self.graph.execute({self.x: x, self.y: out}, self.workspace)
        return out


def _poisoned(shape, dtype, device):
    out = torch.empty(shape, dtype=dtype, device=device)
    out.view(torch.uint8).fill_(_SENTINEL)
    return out


def _assert_same(got, want, label):
    assert got is not None, f"{label}: no output"
    assert (
        tuple(got.shape) == tuple(want.shape) and got.dtype == want.dtype
    ), f"{label}: got {tuple(got.shape)} {got.dtype}, want {tuple(want.shape)} {want.dtype}"
    a, b = bitwise_bits(got.detach().cpu().reshape(-1)), bitwise_bits(want.detach().cpu().reshape(-1))
    differ = torch.count_nonzero(a != b).item()
    assert differ == 0, f"{label}: {differ}/{a.numel()} bytes differ"


def _check_kind(kind, xs, rank, device, label, group=None, group_rank=None):
    """``kind`` through both forms against the reference; a rank without an output keeps its poisoned buffer."""
    world = len(xs)
    group_rank = rank if group_rank is None else group_rank
    root = world - 1 if kind in ROOTED else None
    want = expected(kind, xs, group_rank, root or 0)
    x = xs[group_rank].to(device)
    got = _ops(kind, x, group=group, root=root)
    if want is None:
        assert got is None, f"ops {label}: a rank without an output received one"
    else:
        _assert_same(got, want, f"ops {label}")
    out = _poisoned(expected(kind, xs, 0, 0).shape, x.dtype, device)
    _Graph(kind, x, group=group, root=root)(x, out)
    if want is None:
        assert bool((out.view(torch.uint8) == _SENTINEL).all()), f"graph {label}: wrote the output of a rank without one"
    else:
        _assert_same(out, want, f"graph {label}")
    _assert_same(x, xs[group_rank], f"input of {label}")


def reference_worker(rank, world, init_file, backend):
    """Every collective, both forms, three dtypes, against the CPU reference; in-place graphs, pinned all-reduce
    placements, empty inputs and a subgroup whose group ranks differ from the global ones."""
    device = _init(rank, world, init_file, backend)
    try:
        for dtype in DTYPES:
            two_shot_runs = 0
            # 16-byte rows (vector fold, two-shot eligible), odd rows (scalar fold), and a 3-d input.
            for shape in ((world * 6, 40), (world * 2, 3), (world * 4, 3, 24)):
                xs = contributions(world, shape, dtype, seed=31 * shape[0] + shape[-1] + dtype.itemsize)
                for kind in KINDS:
                    _check_kind(kind, xs, rank, device, f"{kind} {dtype} {shape} rank {rank}/{world}")
                x = xs[rank].to(device)
                for kind in ("all_reduce", "reduce", "broadcast"):
                    root = world - 1 if kind in ROOTED else None
                    buffer = x.clone()
                    _Graph(kind, x, root=root)(buffer, buffer)
                    want = expected(kind, xs, rank, root or 0)
                    _assert_same(buffer, xs[rank] if want is None else want, f"in-place graph {kind} {dtype} {shape}")
                for placement in ("one_shot", "two_shot"):
                    got = _pinned(placement, x)
                    if got is not None:
                        _assert_same(got, fold(xs), f"{placement} all_reduce {dtype} {shape}")
                        two_shot_runs += placement == "two_shot"
            assert two_shot_runs, f"no shape ran the two-shot all-reduce for {dtype}"
            empty = [torch.empty((0, 16), dtype=dtype)] * world
            for kind in KINDS:
                root = world - 1 if kind in ROOTED else None
                want = expected(kind, empty, rank, root or 0)
                got = _ops(kind, empty[rank].to(device), root=root)
                assert (got is None) == (want is None), f"empty {kind}"
                if want is not None:
                    _assert_same(got, want, f"empty {kind} {dtype}")
        _check_subgroup(rank, world, device)
        torch.cuda.synchronize()
    finally:
        dist.destroy_process_group()


def _check_subgroup(rank, world, device):
    """Ranks 1..N-1 as a group: its rank r is global rank r + 1, and its root names a group rank."""
    members = list(range(1, world))
    group = dist.new_group(members)  # every rank takes part in creating it
    xs = contributions(world, (len(members) * 4, 24), torch.bfloat16, seed=7)
    if rank not in members:
        try:
            _ops("all_reduce", xs[rank].to(device), group=group)
        except ValueError as error:
            assert "not a member" in str(error), error
        else:
            raise AssertionError("a rank outside the group ran its collective")
        return
    for kind in KINDS:
        _check_kind(kind, xs[1:], rank, device, f"subgroup {kind} global rank {rank}", group=group, group_rank=members.index(rank))


def _outputs(out, x):
    # A rank without an output reports its input, which the collective must leave unchanged.
    return {"output": out} if out is not None else {"input": x}


def determinism_worker(rank, world, init_file, backend):
    """Replays and batch invariance: a row's bytes do not change with the rows around it, their number, order or
    duplicates, the placement, or the collective that sums it."""
    device = _init(rank, world, init_file, backend)
    try:
        for dtype in DTYPES:
            rows = 48 * world
            xs = contributions(world, (rows, 5120), dtype, seed=dtype.itemsize)
            x = xs[rank].to(device)
            full = _ops("all_reduce", x)
            _assert_same(full, fold(xs), f"all_reduce {dtype}")
            generator = torch.Generator().manual_seed(11)
            batches = {
                "one row": torch.tensor([rows // 2]),
                "prefix": torch.arange(world * 2),
                "strided": torch.arange(1, rows, 7),
                "reordered": torch.randperm(rows, generator=generator),
                "duplicated": torch.cat([torch.arange(5), torch.arange(5)]),
            }
            for name, index in batches.items():
                index = index.to(device)
                _assert_same(_ops("all_reduce", x[index].contiguous()), full[index], f"{name} rows {dtype}")
                graph_in = x[index].contiguous()
                _assert_same(_Graph("all_reduce", graph_in)(graph_in, torch.empty_like(graph_in)), full[index], f"graph {name} rows {dtype}")
            # Changed neighbours: rows outside ``keep`` come from other inputs; the kept rows keep their bytes.
            keep = torch.arange(0, rows, 3, device=device)
            others = contributions(world, (rows, 5120), dtype, seed=100 + dtype.itemsize)
            mixed = others[rank].to(device)
            mixed[keep] = x[keep]
            _assert_same(_ops("all_reduce", mixed)[keep], full[keep], f"changed neighbours {dtype}")
            for placement in ("one_shot", "two_shot"):
                got = _pinned(placement, x)
                assert got is not None, f"{placement} does not apply to {tuple(x.shape)}"
                _assert_same(got, full, f"{placement} {dtype}")
            _assert_same(_ops("reduce_scatter", x), full.chunk(world)[rank], f"reduce_scatter rows {dtype}")
            root = world - 1
            reduced = _ops("reduce", x, root=root)
            if rank == root:
                _assert_same(reduced, full, f"reduce {dtype}")
            for kind in KINDS:
                kind_root = root if kind in ROOTED else None
                assert_replays(lambda: _outputs(_ops(kind, x, root=kind_root), x), repeats=4)
            graph = _Graph("all_reduce", x)
            assert_replays(lambda: {"output": graph(x, torch.empty_like(x))}, repeats=4)
        # Large enough that a fold thread takes several elements (odd rows), or several 16-byte vectors on parts of up to
        # 192 SMs: the grid-stride loop of the fold.
        for hidden in (256 * 1024, 256 * 1024 - 1):
            xs = contributions(world, (world * 4, hidden), torch.bfloat16, seed=hidden)
            x = xs[rank].to(device)
            want = fold(xs)
            _assert_same(_ops("all_reduce", x), want, f"large all_reduce {hidden}")
            for placement in ("one_shot", "two_shot"):
                got = _pinned(placement, x)
                if got is not None:
                    _assert_same(got, want, f"large {placement} {hidden}")
            _assert_same(_ops("reduce_scatter", x), want.chunk(world)[rank], f"large reduce_scatter {hidden}")
        torch.cuda.synchronize()
    finally:
        dist.destroy_process_group()


def execute_contract_worker(rank, world, init_file, backend):
    """A warm graph execute neither allocates nor synchronizes the host, a direct call does not synchronize, and an
    execute captured in a CUDA graph replays on changed inputs (python/cudnn/AGENTS.md Rules 3, 8, R9)."""
    device = _init(rank, world, init_file, backend)
    try:
        assert world == 1, "the expected values below are the identity of a one-rank group"
        x = torch.randn(64, 256, dtype=torch.bfloat16, device=device)
        for kind in KINDS:
            root = 0 if kind in ROOTED else None
            graph = _Graph(kind, x, root=root)
            out = torch.empty_like(x)
            graph(x, out)
            _ops(kind, x, root=root)
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            torch.cuda.set_sync_debug_mode("error")
            try:
                for _ in range(3):
                    graph(x, out)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"] - before
            assert allocated == 0, f"{kind}: a warm graph execute made {allocated} allocations"
            torch.cuda.set_sync_debug_mode("error")
            try:
                _ops(kind, x, root=root)  # allocates its output and workspace, never blocks the host
            finally:
                torch.cuda.set_sync_debug_mode("default")

            captured = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            try:
                with torch.cuda.graph(captured, stream=stream):
                    torch.cuda.set_sync_debug_mode("error")
                    try:
                        graph(x, out)
                    finally:
                        torch.cuda.set_sync_debug_mode("default")
                fresh = torch.randn_like(x)
                x.copy_(fresh)
                out.view(torch.uint8).fill_(_SENTINEL)
                captured.replay()
                torch.cuda.synchronize()
                _assert_same(out, fresh, f"replayed {kind}")
            finally:
                captured.reset()
    finally:
        dist.destroy_process_group()
