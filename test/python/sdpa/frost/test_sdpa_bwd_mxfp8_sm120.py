# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Native SM120 canonical block-scale backward numerical checks."""

import pytest
import torch
import test_sdpa_bwd_mxfp8_sm100 as mx
from frost_test_utils import requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl]


@pytest.fixture(autouse=True)
def native(monkeypatch):
    if torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("requires native SM120/SM121")
    monkeypatch.setattr(mx, "_ENGINE", "sdpa_bwd_sm120_mxfp8")
    original = mx._plan_index
    monkeypatch.setattr(mx, "_plan_index", lambda graph: original(graph, "sdpa_bwd_sm120_mxfp8"))
    with torch.cuda.stream(torch.cuda.Stream()):
        yield


@pytest.mark.parametrize("dims", [(64, 64), (128, 128), (192, 128), (256, 256), (512, 512), (504, 248), (40, 8)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mask", ["full", "causal", "swa"])
def test_native_graph(dims, dtype, mask):
    kw = {"left_bound": 9} if mask == "swa" else {}
    _check_gradients(mx._run(b=2, hq=4, hkv=2, sq=19, skv=37, d=dims[0], dv=dims[1], out_dt=dtype, causal=mask != "full", repeat_outputs=3, **kw))


def _check_gradients(run):
    # Cosine alone cannot detect an erroneous common scale. Bound magnitude
    # error separately for each gradient against the independent MXFP8 oracle.
    for name, actual, reference in zip(("dQ", "dK", "dV"), run.expected, run.reference):
        assert torch.isfinite(actual).all(), name
        relative_l2 = (actual.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-20)
        assert relative_l2 < 0.05, f"{name} relative L2 error: {relative_l2.item()}"
    return run


def test_default_planning_serves_mxfp8(monkeypatch):
    """Flag unset, nothing pinned: no backend MXFP8 backward plan builds on SM120, so the walk reaches the trailing MXFP8 row
    and its gradients pass the reference."""
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    run = mx._run(b=2, hq=4, hkv=2, sq=19, skv=37, d=128, dv=128, out_dt=torch.bfloat16, causal=True, pin=False)
    engine = run.graph.selected_engine
    assert engine is not None and engine.name == "sdpa_bwd_sm120_mxfp8", engine
    _check_gradients(run)


def _independent_run(mx, monkeypatch, width, **kwargs):
    original = torch.randn
    generator = torch.Generator(device="cpu").manual_seed(118037)

    def randn(*shape, **options):
        device = options.pop("device", None)
        return original(*shape, **options, generator=generator, device="cpu").to(device)

    with monkeypatch.context() as patch, torch.cuda.stream(torch.cuda.Stream()):
        patch.setattr(torch, "randn", randn)
        return _check_gradients(mx._run(d=width, **kwargs))


@pytest.mark.parametrize("width", [128, 512])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_replay_batch_and_golden(monkeypatch, dtype, width):
    import cudnn
    from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
    from frost_test_utils import select_engine
    from cudnn.sdpa.bwd.kernels.sm100.prepared_d192_fp8_host import sf_geometry, sf_geometry_t

    run = _independent_run(mx, monkeypatch, width, b=3, hq=2, hkv=1, sq=17, skv=33, out_dt=dtype, causal=True, left_bound=9)
    sources = {n: run.pack[t].clone() for n, t in run.refs.items() if n not in ("dq", "dk", "dv")}
    before = snapshot(sources)
    plans = {}

    def reorder(name, value, order):
        if name.startswith("sf_"):
            kv = name in ("sf_k", "sf_k_T", "sf_v")
            h, s = (1, 33) if kv else (2, 17)
            if name.endswith("_T"):
                shape, _ = sf_geometry_t(3, h, s, width)
                data = value.view(torch.uint8).reshape(shape).reshape((width + 127) // 128, 3, h, *shape[2:])
                return torch.cat([data[:, i : i + 1] for i in order], 1).contiguous().reshape(-1)
            shape, _ = sf_geometry(3, h, s, width)
            data = value.view(torch.uint8).reshape(shape)
            return torch.cat([data[i : i + 1] for i in order], 0).contiguous().reshape(-1)
        data = torch.cat([value[i : i + 1] for i in order], 0)
        return data.contiguous() if name == "stats" else mx._to_bshd(data)

    def prepare(order):
        b = len(order)
        if b not in plans:
            graph, ports, outputs = mx._build_graph(
                b, 2, 1, 17, 33, width, out_dt=dtype, scale=run.scale, use_causal_mask=True, left_bound=9, use_deterministic_algorithm=True
            )
            graph.create_execution_plans([cudnn.heur_mode.A])
            select_engine(graph, "sdpa_bwd_sm120_mxfp8")
            graph.check_support()
            graph.build_plans()
            assert graph.get_workspace_size() < 4 * b * 2 * 128 + 256
            plans[b] = graph, ports, outputs, torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8)
        graph, ports, outputs, workspace = plans[b]
        inputs = {name: reorder(name, value, order) for name, value in sources.items()}
        grads = {name: mx._to_bshd(torch.empty((b, *x.shape[1:]), device="cuda", dtype=dtype)) for name, x in zip(("dQ", "dK", "dV"), run.expected)}
        pack = {ports[name]: value for name, value in inputs.items()}
        pack.update(zip(outputs[:3], grads.values()))

        def execute():
            for x in grads.values():
                x.fill_(float("nan"))
            workspace.fill_(255)
            graph.execute(pack, workspace)
            return grads

        return graph, pack, workspace, inputs, grads, execute

    singles = [snapshot(prepare([i])[-1]()) for i in range(3)]
    for i in range(3):
        assert_bitwise(singles[i], {n: v[i : i + 1] for n, v in zip(("dQ", "dK", "dV"), run.expected)}, "singleton")
    baseline = None
    for order in ([0, 1, 2], [2, 0, 1], [1, 0, 1, 2], [0, 2, 1] * 43):
        graph, pack, workspace, inputs, grads, execute = prepare(order)
        got = assert_replays(execute, repeats=3)
        expected = {n: torch.cat([singles[i][n] for i in order], 0) for n in grads}
        assert_bitwise(got, expected, "batch reorder and duplicate")
        if order == [0, 1, 2]:
            baseline = got
        capture = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(capture):
                graph.execute(pack, workspace)
            inputs["dO"].view(torch.uint8).bitwise_xor_(128)
            inputs["dO_T"].view(torch.uint8).bitwise_xor_(128)
            inputs["dO_f16"].neg_()
            changed = snapshot(execute())
            for n in grads:
                torch.testing.assert_close(changed[n], -got[n], rtol=0, atol=0)
            # Changing a scale atom after capture must be read by the captured path.
            inputs["sf_dO"].view(torch.uint8).add_(1)
            changed_scale = snapshot(execute())
            assert any(not torch.equal(changed_scale[n].view(torch.uint8), changed[n].view(torch.uint8)) for n in grads)
            for x in grads.values():
                x.fill_(float("nan"))
            workspace.fill_(255)
            capture.replay()
            assert_bitwise(snapshot(grads), changed_scale, "captured payload and canonical SF mutation")
            torch.cuda.set_sync_debug_mode("error")
            try:
                graph.execute(pack, workspace)
            finally:
                torch.cuda.set_sync_debug_mode("default")
        finally:
            capture.reset()
    assert_bitwise(snapshot(sources), before, "inputs preserved")
    assert_golden("sdpa_sm120_mxfp8_bwd_d" + str(width) + "_" + str(dtype).split(".")[-1], before, baseline)


@pytest.mark.parametrize("dims", [(64, 64), (192, 128), (512, 512)])
@pytest.mark.parametrize("shape", [(65, 33, 4, 4, False, None), (129, 257, 8, 1, True, 127), (97, 19, 4, 2, False, 7)])
def test_longer_and_keyless(monkeypatch, dims, shape):
    sq, sk, h, hk, causal, left = shape
    kw = {} if left is None else {"left_bound": left}
    _independent_run(mx, monkeypatch, dims[0], dv=dims[1], b=2, hq=h, hkv=hk, sq=sq, skv=sk, out_dt=torch.float16, causal=causal, repeat_outputs=3, **kw)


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
    kw = {} if left is None else {"left_bound": left}
    _independent_run(mx, monkeypatch, width, b=2, hq=4, hkv=2, sq=sq, skv=skv, out_dt=torch.bfloat16, causal=causal, repeat_outputs=2, **kw)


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
    """Rule 11: both dQ and dK/dV mb_empty[0]/mb_empty[1] mbarrier.arrive sites depend on release_zero and stage loads."""
    import os
    import re

    code = (
        "import torch, cudnn, test_sdpa_bwd_mxfp8_sm100 as mx\n"
        "g, _, _ = mx._build_graph(2, 4, 2, 64, 64, 128, dv=128, out_dt=torch.bfloat16, scale=128**-0.5, use_causal_mask=True)\n"
        "g.create_execution_plans([cudnn.heur_mode.A]); g.check_support(); g.build_plans()\n"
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
            _check_masked_arrives(entry, expected=2)
            checked += 1
    assert checked == 2, f"expected dQ and dK/dV kernel entries with 2 masked mbarrier.arrive sites each, got {checked}"


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("gpu_exclusive")
@pytest.mark.parametrize("width", [128, 512])
def test_warm_stress_multi_refill(monkeypatch, width):
    """Rule 11 runtime check: warm and SMEM-poisoned back-to-back launches stay bit-exact against cold launches."""
    import warm_stress

    tile_n = 64 if width <= 128 else 32
    seq = 256
    hq, hkv = 4, 2
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    ctas_per_b = (seq // 32) * hkv
    b = max(6, (2 * sm_count + ctas_per_b - 1) // ctas_per_b)
    run = _independent_run(mx, monkeypatch, width, b=b, hq=hq, hkv=hkv, sq=seq, skv=seq, out_dt=torch.bfloat16, causal=True)
    outputs = {}
    for name in ("dq", "dk", "dv"):
        view = run.pack[run.refs[name]]
        backing = view.permute(0, 2, 1, 3)
        assert backing.is_contiguous() and backing.data_ptr() == view.data_ptr(), name
        outputs[name] = backing
    case = warm_stress.StressCase(
        name=f"sm120_mxfp8_bwd_d{width}_s{seq}",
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
        "import torch, cudnn, test_sdpa_bwd_mxfp8_sm100 as mx\n"
        "from cudnn.frost import compiled_cache\n"
        "mx._ENGINE = 'sdpa_bwd_sm120_mxfp8'\n"
        "orig_pi = mx._plan_index\n"
        "mx._plan_index = lambda graph: orig_pi(graph, 'sdpa_bwd_sm120_mxfp8')\n"
    )
    writer = common + (
        "run = mx._run(b=2, hq=4, hkv=2, sq=65, skv=97, d=128, dv=128, out_dt=torch.bfloat16, causal=True, seed=4242)\n"
        "torch.save([x.cpu() for x in run.expected], " + repr(str(tmp_path / "ref.pt")) + ")\n"
        "assert compiled_cache.stats()['misses'] >= 1 and compiled_cache.stats()['export_failed'] == 0, compiled_cache.stats()\n"
    )
    reader = common + (
        "import cutlass.cute as cute\n"
        "def forbid(*a, **kw):\n"
        "    raise AssertionError('unexpected cute.compile on warm disk cache')\n"
        "cute.compile = forbid\n"
        "before_hits = compiled_cache.stats()['hits']\n"
        "run = mx._run(b=2, hq=4, hkv=2, sq=65, skv=97, d=128, dv=128, out_dt=torch.bfloat16, causal=True, seed=4242)\n"
        "after_hits = compiled_cache.stats()['hits']\n"
        "assert after_hits > before_hits, (before_hits, after_hits, compiled_cache.stats())\n"
        "ref = torch.load(" + repr(str(tmp_path / "ref.pt")) + ", weights_only=True)\n"
        "for got, exp in zip(run.expected, ref):\n"
        "    assert torch.equal(got.cpu().view(torch.uint8), exp.view(torch.uint8))\n"
    )
    env = dict(
        os.environ,
        CUDNN_FRONTEND_COMPILED_CACHE=cache_dir,
        CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO="0",
    )
    env.pop("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", None)
    _run_child(writer, env, tmp_path)
    _run_child(reader, env, tmp_path)
