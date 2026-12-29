# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Native SM120 per-tensor FP8 backward graph checks."""

import pytest
import torch
import test_sdpa_bwd_fp8_sm107 as fp8
from frost_test_utils import requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl]


@pytest.fixture(autouse=True)
def native(monkeypatch):
    if torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("requires native SM120/SM121")
    monkeypatch.setattr(fp8, "_ENGINE", "sdpa_bwd_sm120_fp8")


@pytest.mark.parametrize("dims", [(64, 64), (128, 128), (192, 128), (256, 256), (512, 512), (504, 248), (40, 8)])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mask", ["full", "causal", "swa"])
def test_native_graph(monkeypatch, dims, dtype, mask):
    monkeypatch.setattr(fp8, "_D", dims[0])
    run = fp8._run_fp8(
        b=2, hq=4, hkv=2, sq=19, skv=37, d_v=dims[1], causal=mask != "full", left=7 if mask == "swa" else None, grad_dtype=dtype, runs=2, ws_poison=255
    ).check()
    for outputs in (run.outs, run.amax):
        for name in outputs[0]:
            assert torch.equal(outputs[0][name].view(torch.uint8), outputs[1][name].view(torch.uint8)), name


def test_default_planning_serves_fp8(monkeypatch):
    """Flag unset, nothing pinned: the backend has no FP8 backward on SM120, so the walk reaches the trailing FP8 row and its
    gradients pass the reference."""
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    monkeypatch.setattr(fp8, "_D", 128)
    run = fp8._run_fp8(b=2, hq=4, hkv=2, sq=19, skv=37, causal=True, pin=False)
    engine = run.graph.selected_engine
    assert engine is not None and engine.name == "sdpa_bwd_sm120_fp8", engine
    run.check()


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float16, torch.bfloat16], ids=["e4m3", "fp16", "bf16"])
@pytest.mark.parametrize("width", [192, 512])
def test_replay_batch_and_golden(monkeypatch, dtype, width):
    monkeypatch.setattr(fp8, "_D", width)
    d512 = fp8
    import cudnn
    from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
    from frost_test_utils import select_engine

    run = d512._run_fp8(b=3, hq=2, hkv=1, sq=17, skv=33, causal=True, left=9, grad_dtype=dtype, seed=91457).check()
    sources = {name: value.clone() for name, value in run.inputs.items()}
    scalars = {name: run.pack[run.ts[name]].clone() for name in d512._SCALARS}
    before = snapshot({**sources, **scalars})
    plans = {}

    def prepare(order):
        batch = len(order)
        if batch not in plans:
            dt = {torch.float8_e4m3fn: cudnn.data_type.FP8_E4M3, torch.float16: cudnn.data_type.HALF, torch.bfloat16: cudnn.data_type.BFLOAT16}[dtype]
            graph, ports = d512._graph_and_ports(
                batch, 2, 17, width, hkv=1, skv=33, causal=True, left_bound=9, deterministic=True, grad_dtypes=(dt,) * 3, scale=run.scale
            )
            graph.validate()
            graph.build_operation_graph()
            graph.create_execution_plans([cudnn.heur_mode.A])
            select_engine(graph, "sdpa_bwd_sm120_fp8")
            graph.check_support()
            graph.build_plans()
            assert graph.get_workspace_size() < 4 * batch * 2 * 128 + 256
            plans[batch] = graph, ports, torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8)
        graph, ports, workspace = plans[batch]
        inputs = {name: torch.cat([value[i : i + 1] for i in order], 0) for name, value in sources.items()}
        out = {name: torch.empty((batch, *run.outs_t[name].shape[1:]), device="cuda", dtype=dtype) for name in run.outs_t}
        am = {name: torch.empty_like(value) for name, value in run.amax_t.items()}
        pack = {ports[name]: value if name == "stats" else d512._view_bhsd(value) for name, value in inputs.items()}
        pack.update({ports[name]: value for name, value in scalars.items()})
        pack.update({ports[name]: d512._view_bhsd(value) for name, value in out.items()})
        pack.update({ports["amax_" + name]: value for name, value in am.items()})

        def execute():
            for value in (*out.values(), *am.values()):
                value.fill_(float("nan"))
            workspace.fill_(255)
            graph.execute(pack, workspace)
            return {**out, **{"amax_" + name: value for name, value in am.items()}}

        return graph, pack, workspace, inputs, out, am, execute

    single = [snapshot(prepare([i])[-1]()) for i in range(3)]
    for i, result in enumerate(single):
        assert_bitwise({name: result[name] for name in run.outs_t}, {name: value[i : i + 1] for name, value in run.outs[0].items()}, "singleton")
    baseline = None
    for order in ([0, 1, 2], [2, 0, 1], [1, 0, 1, 2], [0, 2, 1] * 43):
        graph, pack, workspace, inputs, out, am, execute = prepare(order)
        result = assert_replays(execute, repeats=3)
        expected = {name: torch.cat([single[i][name] for i in order], 0) for name in out}
        expected.update({"amax_" + name: torch.stack([single[i]["amax_" + name] for i in order]).amax(0) for name in am})
        assert_bitwise(result, expected, "reordered/duplicated batch")
        if len(order) == 3 and order[0] == 0:
            baseline = result
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            graph.execute(pack, workspace)
        inputs["dO"].view(torch.uint8).bitwise_xor_(128)
        eager_changed = snapshot(execute())
        for name in out:
            torch.testing.assert_close(eager_changed[name].float(), -result[name].float(), atol=0, rtol=0)
        for value in (*out.values(), *am.values()):
            value.fill_(float("nan"))
        workspace.fill_(255)
        captured.replay()
        assert_bitwise(snapshot({**out, **{"amax_" + name: value for name, value in am.items()}}), eager_changed, "changed-input CUDA Graph")
        torch.cuda.set_sync_debug_mode("error")
        try:
            graph.execute(pack, workspace)
        finally:
            torch.cuda.set_sync_debug_mode("default")
    assert_bitwise(snapshot({**sources, **scalars}), before, "inputs preserved")
    assert_golden("sdpa_sm120_fp8_bwd_d" + str(width) + "_" + str(dtype).split(".")[-1], before, baseline)


@pytest.mark.parametrize("shape", [(65, 33, 4, 4, False, None), (129, 257, 8, 1, True, 127), (97, 19, 4, 2, False, 7)])
@pytest.mark.parametrize("width", [64, 192, 512])
def test_longer_and_keyless_graph(monkeypatch, shape, width):
    monkeypatch.setattr(fp8, "_D", width)
    sq, skv, hq, hkv, causal, left = shape
    fp8._run_fp8(sq=sq, skv=skv, hq=hq, hkv=hkv, causal=causal, left=left, grad_dtype=torch.float16, runs=2, ws_poison=255).check()


def test_omitted_amax_capture_and_rebinding(monkeypatch):
    from determinism_utils import snapshot, assert_bitwise

    monkeypatch.setattr(fp8, "_D", 192)
    run = fp8._run_fp8(b=2, hq=4, hkv=1, sq=33, skv=65, d_v=128, causal=True, left=17, grad_dtype=torch.bfloat16, request_amax=()).check()
    graph, pack, ws = run.graph, run.pack, run.workspace
    before = snapshot(run.outs_t)
    rebound = {key: value.clone() for key, value in pack.items()}
    fresh_ws = torch.empty_like(ws)
    graph.execute(rebound, fresh_ws)
    out = {name: rebound[run.ts[name]].permute(0, 2, 1, 3) for name in run.outs_t}
    assert_bitwise(snapshot(out), before, "fresh pointers")
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture):
        graph.execute(rebound, fresh_ws)
    rebound[run.ts["descale_dP"]].mul_(2.0)
    graph.execute(rebound, fresh_ws)
    changed = snapshot(out)
    expected = {name: value * (1 if name == "dV" else 2) for name, value in before.items()}
    assert_bitwise(changed, expected, "nonreciprocal device descale doubles dQ/dK only")
    for value in out.values():
        value.fill_(float("nan"))
    fresh_ws.fill_(255)
    capture.replay()
    assert_bitwise(snapshot(out), changed, "device scale change under capture")
    torch.cuda.set_sync_debug_mode("error")
    try:
        graph.execute(rebound, fresh_ws)
    finally:
        torch.cuda.set_sync_debug_mode("default")


@pytest.mark.parametrize("s_descale_mul", [0.25, 2.0])
@pytest.mark.parametrize("grad_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "e4m3"])
def test_non_reciprocal_s_scales(monkeypatch, s_descale_mul, grad_dtype):
    """dS uses unscaled P; only the dV path consumes scale_s / descale_s."""
    monkeypatch.setattr(fp8, "_D", 128)
    fp8._run_fp8(
        b=2,
        hq=4,
        hkv=2,
        sq=65,
        skv=37,
        causal=True,
        left=17,
        grad_dtype=grad_dtype,
        s_descale_mul=s_descale_mul,
    ).check()


def test_non_reciprocal_descale_s_device_mutation(monkeypatch):
    """Doubling device descale_s scales only dV and amax_dV, leaving dQ, dK, and amax_dP bitwise unchanged."""
    from determinism_utils import assert_bitwise, snapshot

    monkeypatch.setattr(fp8, "_D", 128)
    run = fp8._run_fp8(b=2, hq=4, hkv=2, sq=33, skv=65, causal=True, left=17, grad_dtype=torch.bfloat16).check()
    graph, pack, ws = run.graph, run.pack, run.workspace
    out = {name: pack[run.ts[name]].permute(0, 2, 1, 3) for name in run.outs_t}
    amax = {name: pack[run.ts["amax_" + name]] for name in run.amax_t}
    before = snapshot({**out, **{"amax_" + name: value for name, value in amax.items()}})

    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture):
        graph.execute(pack, ws)
    pack[run.ts["descale_s"]].mul_(2.0)
    for value in (*out.values(), *amax.values()):
        value.fill_(float("nan"))
    ws.fill_(255)
    capture.replay()
    after = snapshot({**out, **{"amax_" + name: value for name, value in amax.items()}})
    expected = {key: value * 2 if key in ("dV", "amax_dV") else value for key, value in before.items()}
    assert_bitwise(after, expected, "doubling device descale_s scales dV and amax_dV only")


def _check_masked_arrives(entry: str, *, expected: int) -> None:
    """Walk PTX def-use chains backwards from each non-expect_tx mbarrier.arrive and verify
    its address depends on both a kernel-parameter mask (`ld.param`) and stage loads (`ldmatrix`/`ld.shared`)."""
    import re

    reg_re = re.compile(r"%[a-z]+\d+")
    no_result = ("st.", "bra", "barrier", "bar.", "cp.async", "fence", "mbarrier.init", "ret", "prefetch", "griddepcontrol", "trap", "exit")
    stage_loads = ("ldmatrix", "ld.shared")
    insts = []
    for raw in entry.splitlines():
        text = raw.strip()
        if "mma.sync" in text:  # inline-asm MMA: keep the instruction itself, drop the accumulator movs
            text = text[text.index("mma.sync") :].split("; }")[0]
        elif not text or text.startswith(("//", ".", "$", "{", "}")) or text.endswith(":"):
            continue
        text = text.rstrip(";").strip()
        pred = ""
        if text.startswith("@"):
            head, _, text = text.partition(" ")
            pred = head.lstrip("@!")
            text = text.strip()
        op, _, ops = text.expandtabs(1).partition(" ")
        op, ops = op.strip(), ops.strip()
        results, rest = [], ops
        if not op.startswith(no_result):
            if ops.startswith("{"):
                grp, _, rest = ops.partition("}")
                results = reg_re.findall(grp)
            else:
                first, _, rest = ops.partition(",")
                if first.strip().startswith("%"):
                    results = reg_re.findall(first)
                else:
                    rest = ops
        srcs = reg_re.findall(rest) + ([pred] if pred.startswith("%") else [])
        insts.append((op, results, srcs, raw.strip()))

    defs = {}
    for idx, (_, results, _, _) in enumerate(insts):
        for r in results:
            defs.setdefault(r, []).append(idx)

    def closure(regs):
        seen, todo, visited = set(), list(regs), set()
        while todo:
            r = todo.pop()
            if r in visited:
                continue
            visited.add(r)
            for idx in defs.get(r, ()):
                if idx in seen:
                    continue
                seen.add(idx)
                if insts[idx][0].startswith((*stage_loads, "ld.param")):
                    continue
                todo.extend(insts[idx][2])
        return seen

    arrives = [inst for inst in insts if inst[0].startswith("mbarrier.arrive") and "expect_tx" not in inst[0]]
    assert len(arrives) == expected, [a[3] for a in arrives]
    for _, _, _, line in arrives:
        m = re.search(r"\[([^\]]+)\]", line)
        assert m, line
        dep_ok = False
        for idx in sorted(closure(reg_re.findall(m.group(1)))):
            op, _, srcs, _ = insts[idx]
            if not op.startswith("and.") or len(srcs) != 2:
                continue
            for mask_r, val_r in ((srcs[0], srcs[1]), (srcs[1], srcs[0])):
                mask_c = closure([mask_r])
                val_c = closure([val_r])
                has_param = any(insts[i][0].startswith("ld.param") for i in mask_c)
                mask_has_load = any(insts[i][0].startswith(stage_loads) for i in mask_c)
                val_has_load = any(insts[i][0].startswith(stage_loads) for i in val_c)
                if has_param and not mask_has_load and val_has_load:
                    dep_ok = True
                    break
            if dep_ok:
                break
        assert dep_ok, f"mbarrier.arrive missing release_zero mask & stage-load dependence: {line}"


@pytest.mark.parametrize("width", [128, 512])
@pytest.mark.parametrize("shape", [(131, 137, True, None), (259, 259, True, 65)], ids=["asym_causal", "swa_259"])
def test_nonaligned_multi_tile_sequences(monkeypatch, width, shape):
    sq, skv, causal, left = shape
    monkeypatch.setattr(fp8, "_D", width)
    run = fp8._run_fp8(b=2, hq=4, hkv=2, sq=sq, skv=skv, causal=causal, left=left, grad_dtype=torch.float8_e4m3fn, runs=2, ws_poison=255).check()
    for outputs in (run.outs, run.amax):
        for name in outputs[0]:
            assert torch.equal(outputs[0][name].view(torch.uint8), outputs[1][name].view(torch.uint8)), name


def _run_child(code, env, cwd, timeout=180):
    from pathlib import Path
    import subprocess
    import sys
    import cudnn

    preamble = (
        "import faulthandler, sys\n"
        "from pathlib import Path\n"
        f"faulthandler.dump_traceback_later({max(timeout - 15, 1)}, exit=True)\n"
        'sys.meta_path[:] = [f for f in sys.meta_path if "editable" not in str(f).lower()]\n'
        "sys.path[:0] = sys.argv[1:4]\n"
        "import cudnn\n"
        "assert Path(cudnn.__file__).resolve().parent.parent == Path(sys.argv[1]).resolve(), cudnn.__file__\n"
    )
    argv = [
        sys.executable,
        "-c",
        preamble + code,
        str(Path(cudnn.__file__).resolve().parent.parent),
        str(Path(__file__).resolve().parents[2]),
        str(Path(__file__).resolve().parent),
    ]
    try:
        proc = subprocess.run(argv, env=env, cwd=str(cwd), text=True, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"subprocess timed out after {timeout}s:\n{exc.stdout}\n{exc.stderr}")
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.host_only(120)
def test_ptx_pins_release_zero_mask(tmp_path):
    """Rule 11: both dQ and dK/dV mbarrier.arrive sites depend on release_zero and stage loads."""
    import os
    import re

    code = (
        "import os, torch, cudnn, test_sdpa_bwd_fp8_sm107 as fp8\n"
        "fp8._D = 128\n"
        "g, _ = fp8._graph_and_ports(b=2, h=4, s=64, d=128, hkv=2, skv=64, causal=True, "
        "grad_dtypes=(cudnn.data_type.FP8_E4M3,) * 3)\n"
        "g.validate(); g.build_operation_graph(); g.create_execution_plans([cudnn.heur_mode.A]); "
        "g.check_support(); g.build_plans()\n"
    )
    env = dict(
        os.environ,
        CUTE_DSL_KEEP="ptx",
        CUTE_DSL_DUMP_DIR=str(tmp_path),
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="1",
        CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO="0",
    )
    _run_child(code, env, tmp_path)
    ptx_files = list(tmp_path.rglob("*.ptx"))
    assert ptx_files, "expected dumped PTX"
    checked = 0
    for ptx_path in ptx_files:
        text = ptx_path.read_text()
        for entry in re.split(r"(?=\.visible \.entry\s+)", text):
            if "delta_kernel" in entry.splitlines()[0] or "mbarrier.arrive" not in entry:
                continue
            _check_masked_arrives(entry, expected=1)
            checked += 1
    assert checked == 2, f"expected dQ and dK/dV kernel entries with masked mbarrier.arrive, got {checked}"


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("gpu_exclusive")
@pytest.mark.parametrize("width", [128, 512])
def test_warm_stress_multi_refill(monkeypatch, width):
    """Rule 11 runtime check: warm and SMEM-poisoned back-to-back launches stay bit-exact against cold launches."""
    import warm_stress

    monkeypatch.setattr(fp8, "_D", width)
    tile_n = 64 if width <= 128 else 32
    seq = 256
    hq, hkv = 4, 2
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    ctas_per_b = (seq // 32) * hkv
    b = max(6, (2 * sm_count + ctas_per_b - 1) // ctas_per_b)
    run = fp8._run_fp8(b=b, hq=hq, hkv=hkv, sq=seq, skv=seq, causal=True, grad_dtype=torch.float8_e4m3fn).check()
    outputs = {}
    for name in run.outs_t:
        view = run.pack[run.ts[name]]
        backing = view.permute(0, 2, 1, 3)
        assert backing.is_contiguous() and backing.data_ptr() == view.data_ptr(), name
        outputs[name] = backing
    outputs.update({"amax_" + name: run.pack[run.ts["amax_" + name]] for name in run.amax_t})
    # Launch count covers both dQ (tile_m=32) and dK/dV grids across >= 2 CTAs/SM.
    case = warm_stress.StressCase(
        name=f"sm120_fp8_bwd_d{width}_s{seq}",
        launch=lambda: run.graph.execute(run.pack, run.workspace),
        outputs=outputs,
        thread_blocks=ctas_per_b * b,
        refills_per_launch=seq // tile_n,
    )
    warm_stress.assert_warm_stress(case, warm=150, poisoned=150, budget_s=20.0)


def test_compiled_cache_reload_roundtrip(tmp_path):
    """Verify compiled-cache save and fresh-process disk reload with cute.compile forbidden."""
    import os

    cache_dir = str(tmp_path / "cache")
    common = (
        "import torch, cudnn, test_sdpa_bwd_fp8_sm107 as fp8\n"
        "from cudnn.frost import compiled_cache\n"
        "fp8._ENGINE = 'sdpa_bwd_sm120_fp8'\n"
        "fp8._D = 128\n"
    )
    writer = common + (
        "run = fp8._run_fp8(b=2, hq=4, hkv=2, sq=65, skv=97, causal=True, grad_dtype=torch.bfloat16, seed=4242).check()\n"
        "torch.save({k: v.cpu() for k, v in run.outs[0].items()}, " + repr(str(tmp_path / "ref.pt")) + ")\n"
        "assert compiled_cache.stats()['misses'] >= 1 and compiled_cache.stats()['export_failed'] == 0, compiled_cache.stats()\n"
    )
    reader = common + (
        "import cutlass.cute as cute\n"
        "def forbid(*a, **kw):\n"
        "    raise AssertionError('unexpected cute.compile on warm disk cache')\n"
        "cute.compile = forbid\n"
        "before_hits = compiled_cache.stats()['hits']\n"
        "run = fp8._run_fp8(b=2, hq=4, hkv=2, sq=65, skv=97, causal=True, grad_dtype=torch.bfloat16, seed=4242).check()\n"
        "after_hits = compiled_cache.stats()['hits']\n"
        "assert after_hits > before_hits, (before_hits, after_hits, compiled_cache.stats())\n"
        "ref = torch.load(" + repr(str(tmp_path / "ref.pt")) + ", weights_only=True)\n"
        "for k, v in ref.items():\n"
        "    assert torch.equal(run.outs[0][k].cpu().view(torch.uint8), v.view(torch.uint8)), k\n"
    )
    env = dict(
        os.environ,
        CUDNN_FRONTEND_COMPILED_CACHE=cache_dir,
        CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO="0",
    )
    env.pop("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", None)
    _run_child(writer, env, tmp_path)
    _run_child(reader, env, tmp_path)
