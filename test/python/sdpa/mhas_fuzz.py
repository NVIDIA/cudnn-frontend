# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fuzz axes of the MHAS random sweeps (forward): a random plan, and capture -> rebind -> replay.

Random plan.
A drawn case serves the graph with one random advertised plan instead of the heuristic walk: either an entry of the
graph's heuristic list, or a FROST forward engine with a random knob set over its heuristic knobs. The draw comes from
its own stream (``draw_axes``), never from the sweep's geometry or data RNG, so a case that does not draw the axis runs
exactly as before.

A drawn plan that declines the graph (``engines.base.decline_types()``) is outside its envelope: draw again, and after
``ATTEMPTS`` declines fall back to the heuristic walk. Any other build error propagates and fails the case. The served
choice is written to ``cfg.plan_pin``, so the repro line printed after it replays that plan.

Capture -> rebind -> replay. After the case's own checks, the served plan is captured into a CUDA graph over the case's
buffers. New inputs (new data, new per-batch lengths within the declared capacity, a new block table) are written into
those same buffers and the graph is replayed: its outputs must be byte-equal to an eager execute of the same plan on
freshly allocated tensors holding the same inputs, which are then checked against the reference. A backend plan is also
recorded with ``populate_cuda_graph`` and pointed at a third set of buffers with ``update_cuda_graph``.
"""

import copy
import functools
import os
import random

import cudnn
import pytest
import torch

ATTEMPTS = 10
# A tuple of ints only: str hashes are salted per process, int tuples are not.
_SALT_PLAN = 0x6D686173
_SALT_REBIND = 0x72626E64

# Values a knob draw picks from. A value outside an engine's domain is a typed decline, so one grid serves every row.
KNOB_GRID = {
    "SCHED_POLICY": (0, 1, 2),
    "TILE_M": (64, 128, 256),
    "TILE_N": (64, 128, 256),
    "TILE_CGA_M": (1, 2),
    "PACK_GQA": (0, 1),
    "SPLIT_KV": (1, 2, 3, 4, 8),
    "SWAP_AB": (0, 1),
    "CLUSTER_K_REDUCE": (0, 1),
    "KV_CHUNK_SPLIT": (0, 1),
    "SPLIT_KV_RUNTIME": (0, 1),
}


# Heuristic entries that crash the process on backends below the version shown (an illegal address kills the worker):
# the axis redraws instead of serving them. Drop an entry once no CI lane runs a backend below its version.
KNOWN_CRASHES = {
    ((9, 0), "eng9_k24=1_k27=0_k38=0_k40=3_k41=3"): ("NVIDIA/cudnn-frontend#3385", 93000),
}


def plan_probability():
    return float(os.environ.get("MHAS_FUZZ_PLAN_P", "0.25"))


def rebind_probability():
    return float(os.environ.get("MHAS_FUZZ_REBIND_P", "0.15"))


def draw_axes(cfg, test_no):
    """Draw this case's fuzz axes from a stream keyed on ``test_no`` alone. Forward (inference) cases without an
    explicit pin only."""
    rng = random.Random(hash((tuple(test_no), _SALT_PLAN)))
    if cfg.is_infer and not cfg.plan_pin and rng.random() < plan_probability():
        cfg.fuzz_plan_seed = rng.randint(1, 2**31 - 1)
    rng = random.Random(hash((tuple(test_no), _SALT_REBIND)))
    if cfg.is_infer and rng.random() < rebind_probability():
        cfg.fuzz_rebind_seed = rng.randint(1, 2**31 - 1)


def _knob_overrides(rng):
    members = rng.sample(sorted(KNOB_GRID), rng.randint(1, 3))
    return {m: rng.choice(KNOB_GRID[m]) for m in members}


def _heuristic_knobs(graph, n_heur):
    """{engine_id: {knob member name: int}} of the first heuristic entry of each engine (index < n_heur only: plans
    appended by earlier draws are not a base)."""
    out = {}
    for index in range(n_heur):
        try:
            engine_id, knobs = graph.get_engine_and_knobs_at_index(index)
        except NotImplementedError:
            continue
        out.setdefault(engine_id, {cudnn.knob_type(int(k)).name: int(v) for k, v in knobs.items()})
    return out


def _candidate(rng, graph, n_heur, offered, owners, base):
    """One pin: ``{"index", "name"}`` for a heuristic entry, or ``{"engine", "knobs", "exact"}`` for a FROST knob draw
    over that engine's heuristic knobs (the full set, so a replay does not depend on the list it lands in)."""
    engines = sorted(offered if owners is None else set(owners) & set(offered))
    if owners is None and (not engines or rng.random() < 0.5):
        index = rng.randrange(n_heur)
        # The heuristic list depends on the FROST opt-in; the pin records it so test_repro can restore it.
        frost = os.environ.get("CUDNN_FRONTEND_ENABLE_FROST_ENGINES") == "1"
        return {"index": index, "name": graph.get_plan_name_at_index(index), "frost": frost}
    if not engines:
        return None
    engine = rng.choice(engines)
    return {"engine": engine, "knobs": {**base.get(offered[engine], {}), **_knob_overrides(rng)}, "exact": True}


def _print_pinned_repro(cfg, label):
    """test_repro replays the pin, not the draw (the draw depends on the calling sweep's owner restriction)."""
    seed, cfg.fuzz_plan_seed = cfg.fuzz_plan_seed, None
    try:
        print(label)
        print(cfg.to_repro_cmd(os.path.join(os.path.dirname(__file__), "graph", "test_mhas_v2.py")))
    finally:
        cfg.fuzz_plan_seed = seed


def fuzz_plan(graph, cfg, apply_pin):
    """Select and build one random plan on a planned graph; ``apply_pin(graph, cfg)`` applies ``cfg.plan_pin``.
    Returns with the plan built, or raises the walk's own decline when no plan serves the graph."""
    from cudnn.engines.base import decline_types
    from cudnn.engines.manifest import MANIFEST

    rng = random.Random(cfg.fuzz_plan_seed)
    n_heur = graph.get_execution_plan_count()
    family = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd")
    offered = family.offered_ids(graph)
    owners = getattr(cfg, "fuzz_plan_owners", None)
    base = _heuristic_knobs(graph, n_heur)
    for _ in range(ATTEMPTS):
        pin = _candidate(rng, graph, n_heur, offered, owners, base)
        if pin is None:
            break
        issue, fixed_in = KNOWN_CRASHES.get((torch.cuda.get_device_capability(), pin.get("name")), (None, 0))
        if issue and cudnn.backend_version() < fixed_in:
            print(f"@@@@ fuzz plan skipped: {pin}: known crash, {issue}")
            continue
        cfg.plan_pin = pin
        try:
            try:
                apply_pin(graph, cfg)
            except ValueError as e:
                # Appending the plan refused the knob set (or the harness could not resolve the row for this device).
                print(f"@@@@ fuzz plan refused: {pin}: {str(e)[:160]}")
                cfg.plan_pin = None
                continue
            try:
                graph.check_support()
                graph.build_plans()
            except decline_types() as e:
                print(f"@@@@ fuzz plan declined: {pin}: {str(e)[:160]}")
                cfg.plan_pin = None
                continue
        except BaseException:
            # Any other failure is a finding about this candidate: test_repro drops the draw, so print its pin now.
            _print_pinned_repro(cfg, "@@@@ repro of the failing fuzz candidate:")
            raise
        print(f"@@@@ fuzz plan: {graph.get_plan_name_at_index(graph._plan_index)} (plan_pin={pin})")
        _print_pinned_repro(cfg, "@@@@ repro of the served plan:")
        return
    # Nothing drawn served the graph: walk the heuristic list as an unfuzzed case would.
    print("@@@@ fuzz plan: fallback to the heuristic walk")
    cfg.plan_pin = None
    last = None
    for index in range(n_heur):
        graph.select_plan(index)
        try:
            graph.check_support()
            graph.build_plans()
            return
        except decline_types() as e:
            last = e
    raise cudnn.cudnnGraphNotSupportedError(f"no plan in the heuristic list serves the graph: {last}")


def rebind_config(cfg):
    """The rebind inputs: a copy of ``cfg`` with a new data seed and, where the layout carries per-batch lengths, new
    lengths no longer than the case's own (so every buffer keeps its size). Packed capacities stay the case's."""
    rng = random.Random(cfg.fuzz_rebind_seed)
    new = copy.deepcopy(cfg)
    new.rng_data_seed = rng.randint(1, 2**31 - 1)
    new.fuzz_rebind_seed = None
    if cfg.is_padding and not cfg.ragged_origin_rows:
        new.seq_len_q = [rng.randint(min(1, int(n)), int(n)) for n in cfg.seq_len_q]
        new.seq_len_kv = [rng.randint(min(1, int(n)), int(n)) for n in cfg.seq_len_kv]
        if cfg.is_ragged:
            from .random_config import packed_token_capacity

            new.total_q = cfg.total_q or packed_token_capacity(cfg.seq_len_q)
            new.total_kv = cfg.total_kv or packed_token_capacity(cfg.seq_len_kv)
    return new


def _bytes(t):
    # A size-1 trailing dim keeps its stride through contiguous(); flatten first.
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def _same_layout(a, b):
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        return type(a) is type(b)
    return a.shape == b.shape and a.stride() == b.stride() and a.dtype == b.dtype and a.device == b.device


def _device_tensors(pack):
    return {u: t for u, t in pack.items() if isinstance(t, torch.Tensor) and t.is_cuda}


class _Rebind:
    """State of one capture -> rebind -> replay: the first harness run records, the second replays."""

    def __init__(self):
        self.mode = None  # None, "record" or "replay"
        self.captured = None
        self.graph = self.pack = self.workspace = self.plan = None
        self.results = []

    def clear(self):
        if self.captured is not None:
            self.captured.reset()
        self.__init__()


_STATE = _Rebind()


def _plan_name(graph):
    try:
        return graph.get_plan_name_at_index(graph._plan_index)
    except Exception:  # noqa: BLE001  a label only
        return None


def _capture(graph, pack, workspace, handle):
    """Capture one execute of ``graph`` over ``pack`` (warm-up first). execute launches on the handle's stream, so the
    handle is pointed at the stream being captured and restored after."""
    captured = torch.cuda.CUDAGraph()
    home = cudnn.get_stream(handle)
    try:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            cudnn.set_stream(handle=handle, stream=side.cuda_stream)
            graph.execute(pack, workspace, handle=handle)
        torch.cuda.current_stream().wait_stream(side)
        with torch.cuda.graph(captured):
            cudnn.set_stream(handle=handle, stream=torch.cuda.current_stream().cuda_stream)
            graph.execute(pack, workspace, handle=handle)
    except BaseException:
        captured.reset()
        raise
    finally:
        cudnn.set_stream(handle=handle, stream=home)
    return captured


def _output_uids(graph, pack):
    return {int(t.uid) for t in graph.get_outputs() if t.uid is not None} & set(pack)


def _raw(t):
    """One-byte dtypes as uint8: torch has no CUDA fill / copy kernels for some of them (packed FP4)."""
    return t.view(torch.uint8) if t.element_size() == 1 and t.dtype not in (torch.uint8, torch.int8, torch.bool) else t


def _copy(dst, src):
    _raw(dst).copy_(_raw(src))
    return dst


def _poison(t):
    """Fill with a value no kernel writes on every element (NaN / all-ones), so a launch that writes nothing shows."""
    if t.element_size() == 1 and t.dtype not in (torch.uint8, torch.int8, torch.bool):
        _raw(t).fill_(0xFF)  # NaN in E4M3 / E5M2, -6 in each packed E2M1 nibble
    elif t.dtype.is_floating_point:
        t.fill_(float("nan"))
    elif t.dtype == torch.bool:
        t.fill_(True)
    else:
        t.fill_(-1 if t.dtype.is_signed else torch.iinfo(t.dtype).max)
    return t


def _poisoned_like(t):
    return _poison(torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=t.device))


def _eager_reference(graph, pack, outs, workspace, handle):
    """Eager execute over ``pack``'s inputs into fresh poisoned outputs: the bytes a replay into poisoned outputs must
    reproduce, written regions and untouched (still poisoned) regions alike."""
    ref = {u: (_poisoned_like(t) if u in outs else t) for u, t in pack.items()}
    graph.execute(ref, workspace, handle=handle)
    torch.cuda.synchronize()
    return ref


def _compare(label, got, ref, outs):
    bad = [u for u in sorted(outs) if not torch.equal(_bytes(got[u]), _bytes(ref[u]))]
    return [f"{label} vs eager: buffers {bad} differ"] if bad else []


def execute_forward(graph, pack, workspace, handle):
    """The harnesses' forward execute. Outside a rebind it is ``graph.execute``. Recording, it executes and then captures
    the graph over the case's buffers. Replaying (the harness's second run, on the rebound inputs), it writes this run's
    inputs into the captured buffers and poisons the captured outputs, replays, and byte-compares the outputs with an
    eager execute into fresh poisoned outputs; this run's own buffers are executed eagerly as usual, so the harness's
    reference check is unchanged."""
    state = _STATE
    if state.mode == "replay" and state.captured is not None:
        mine = _device_tensors(pack)
        theirs = _device_tensors(state.pack)
        if set(mine) != set(theirs) or not all(_same_layout(theirs[u], mine[u]) for u in mine) or _plan_name(graph) != state.plan:
            state.results.append("skipped: the rebound case binds different buffers or another plan")
            graph.execute(pack, workspace, handle=handle)
            return
        outs = _output_uids(graph, mine)
        if not outs:
            state.results.append("no output buffer identified in the variant pack")
            graph.execute(pack, workspace, handle=handle)
            return
        graph.execute(pack, workspace, handle=handle)
        torch.cuda.synchronize()
        ref = _eager_reference(graph, pack, outs, workspace, handle)
        if all(torch.equal(_bytes(ref[u]), _bytes(_poisoned_like(ref[u]))) for u in outs):
            state.results.append("skipped: the eager execute wrote no output element")
            return
        if getattr(graph, "selected_engine", None) is None:
            # Before the rebound inputs are copied in: the recorded buffers still hold the first run's inputs, so an
            # update that leaves one input pointer stale reads different values.
            state.results += _backend_update_cuda_graph(state.graph, state.pack, state.workspace, handle, pack, ref, outs)
        for u, t in mine.items():
            if u in outs:
                _poison(theirs[u])
            else:
                _copy(theirs[u], t)
        state.captured.replay()
        torch.cuda.synchronize()
        state.results += _compare("replay", theirs, ref, outs)
        state.results.append("compared")
        return
    graph.execute(pack, workspace, handle=handle)
    if state.mode == "record" and state.captured is None:
        torch.cuda.synchronize()
        state.captured = _capture(graph, pack, workspace, handle)
        state.graph, state.pack, state.workspace, state.plan = graph, dict(pack), workspace, _plan_name(graph)


def _backend_update_cuda_graph(graph, pack, workspace, handle, new_pack, ref, outs):
    """Backend plan: record over ``pack`` with populate_cuda_graph, re-point it with update_cuda_graph at fresh buffers
    (copies of ``new_pack``'s inputs, poisoned outputs), launch, and compare the outputs with ``ref``. An update that
    keeps the recorded pointers leaves the fresh outputs poisoned and fails."""
    from cuda.bindings import runtime as cudart

    print("@@@@ rebind: backend plan, also re-pointed with update_cuda_graph")
    fresh = {
        u: (_poisoned_like(t) if u in outs else _copy(torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=t.device), t))
        for u, t in _device_tensors(new_pack).items()
    }
    ptrs = lambda p: {int(u): t.data_ptr() for u, t in _device_tensors(p).items()}
    ws = workspace.data_ptr() if isinstance(workspace, torch.Tensor) else int(workspace or 0)
    err, cuda_graph = cudart.cudaGraphCreate(0)
    assert err == cudart.cudaError_t.cudaSuccess, err
    graph_exec = None
    try:
        graph.populate_cuda_graph(handle, ptrs(pack), ws, int(cuda_graph))
        graph.update_cuda_graph(handle, ptrs(fresh), ws, int(cuda_graph))
        err, graph_exec = cudart.cudaGraphInstantiate(cuda_graph, 0)
        assert err == cudart.cudaError_t.cudaSuccess, err
        torch.cuda.synchronize()
        err = cudart.cudaGraphLaunch(graph_exec, torch.cuda.current_stream().cuda_stream)[0]
        assert err == cudart.cudaError_t.cudaSuccess, err
        torch.cuda.synchronize()
    finally:
        if graph_exec is not None:
            cudart.cudaGraphExecDestroy(graph_exec)
        cudart.cudaGraphDestroy(cuda_graph)
    return _compare("update_cuda_graph", fresh, ref, outs)


def with_rebind(run):
    """Wrap a harness entry ``run(cfg, request, cudnn_handle, ...)``: a forward case that drew the rebind axis runs
    twice, recording and then replaying (``execute_forward``). The second run's routing tally is not counted."""

    @functools.wraps(run)
    def wrapped(cfg, request, cudnn_handle, *args, **kwargs):
        if not (cfg.is_infer and getattr(cfg, "fuzz_rebind_seed", None)) or _STATE.mode is not None or request.config.getoption("--perf"):
            return run(cfg, request, cudnn_handle, *args, **kwargs)
        import frost_routing

        _STATE.mode = "record"
        try:
            run(cfg, request, cudnn_handle, *args, **kwargs)
            if _STATE.captured is None:
                return
            new = rebind_config(cfg)
            print(f"@@@@ rebind: data seed {new.rng_data_seed}, seq_len_q {new.seq_len_q}, seq_len_kv {new.seq_len_kv}")
            tally, last = frost_routing.snapshot(), (getattr(frost_routing, "LAST_PLAN", None), getattr(frost_routing, "LAST_ARMS", None))
            _STATE.mode = "replay"
            try:
                run(new, request, cudnn_handle, *args, **kwargs)
            finally:
                frost_routing.COUNTS.clear()
                frost_routing.COUNTS.update(tally)
                frost_routing.LAST_PLAN, frost_routing.LAST_ARMS = last
            failures = [r for r in _STATE.results if r not in ("compared",) and not r.startswith("skipped")]
            print(f"@@@@ rebind: {_STATE.results}")
            if failures:
                pytest.fail(f"capture -> rebind -> replay: {failures}", pytrace=False)
        finally:
            _STATE.clear()

    return wrapped
