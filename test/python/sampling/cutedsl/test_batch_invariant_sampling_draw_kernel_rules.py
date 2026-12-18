# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kernel-rule pins of the batch-invariant draw class ``sample.icdf.v1`` (``cudnn.sampling.batch_invariant.draw_kernel``
and the stream conformance kernel of ``stream_kernel``).

* Rule 6: every compiled entry is a ``cudnn_kernel_cutlass_*`` symbol.
* Rule 11, in the control-flow graph of the PTX (the truncated draw's walker: buffers told apart by address against the
  kernel's allocation order). Every path from an ``xbuf`` load to a rewrite of ``xbuf`` passes a release computed from the
  load: a CTA barrier whose barrier ID is a release-zero fold of it, or a CTA barrier behind a store of such a fold to the
  thread's ``sink`` word; every register barrier ID is such a fold. In a logits member with several warps the sum pass's
  exchange rewrites ``xbuf`` after the max pass's loads, so such a release exists; the probabilities member exchanges once.
  Every path from a remote load (``ld.shared::cluster``: the exchanges' ``cbuf`` words and the integer reduction's ``icbuf``
  words) to a rewrite of its buffer or to the exit passes a ``barrier.cluster.arrive`` behind a sink store of a fold
  computed from the load, so no remote load is pending when a peer may rewrite or exit. The release-zero is the kernel's
  last parameter and is used only by those masks. A warm stress of a cross-warp member and two cluster members bounds the
  rate at run time.
* PDL: the ``griddepcontrol.wait`` precedes every global access and the trigger is the kernel's last word.
* A gather index of 2^31 or more reads its source row (L1).
* Rule 7: an old DSL, a DSL without the part's target or compiler, and another architecture decline through every public
  draw (the two plain draws, the five truncated draws, ``log_probs_forward`` with a filter) before a draw kernel module is
  imported (fresh subprocesses).
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest
import torch

import cudnn
from test_batch_invariant_sampling_draw_support_kernel_rules import _assert_pdl_placement, _cluster_arrive, _cta_barrier, _Graph, _shared_writes, _sink_releases
from test_batch_invariant_sampling_kernel_rules import _Walk, _dsl_floor_skip

# (name, dtype, N, config, from logits, per-row temperature, index gather, log-probability): a logits member with eight
# warps (the xbuf release), a logits register cluster with four warps, a gather and every optional operand (the xbuf
# release, the cbuf release and the exit release), and a probabilities cluster (the exit release alone)
PTX_MEMBERS = (
    ("xwarp_logits", "bf16", 4097, "T256_R1_V1", True, False, False, True),
    ("cluster_logits", "bf16", 32000, "T128_R1_V8_C4", True, True, True, True),
    ("cluster_probs", "f32", 32000, "T64_R1_V4_C8", False, False, False, False),
)


def _layout(member):
    """``[(buffer, start, end)]`` of a member's dynamic shared memory in the kernel's allocation order (16-byte aligned)."""
    from cudnn.quantize.batch_invariant.fp_interface.cute import get_cutlass_dtype
    from cudnn.sampling.batch_invariant import draw_kernel as K
    from cudnn.sampling.batch_invariant import schedule as S

    _, dt, N, cfg, logits, trow, idx, lp = member
    k = K.DrawRowKernel(get_cutlass_dtype(dt), S.padded_blocks(N), S.parse_config(cfg), logits, trow, idx, lp)
    lanes, out, off = 32, [], 0

    def alloc(name, nbytes):
        nonlocal off
        off = (off + 15) // 16 * 16
        out.append((name, off, off + nbytes))
        off += nbytes

    if k.stage_tile:
        alloc("smem_x", k.tile_bytes)
    if k.W > 1:
        alloc("xbuf", k.rows * k.n_entries * k.W * lanes * 4)
        alloc("ibuf", k.rows * 2 * k.W * lanes * 4)
    if k.C > 1:
        alloc("cbuf", k.rows * k.n_entries_cta * lanes * 4)
        alloc("icbuf", k.rows * 2 * lanes * 4)
    if k.W > 1 or k.C > 1:
        alloc("sink", k.num_threads * 4)
    return out


@pytest.fixture(scope="module")
def member_ptx(tmp_path_factory):
    """The PTX entries of ``PTX_MEMBERS`` and of the stream conformance kernel (``"stream_words"``), compiled for sm_100a in
    a fresh process (``CUTE_DSL_KEEP=ptx``) through the shipping compile paths into an empty compiled cache."""
    _dsl_floor_skip()
    out = tmp_path_factory.mktemp("draw_ptx")
    (out / "dump").mkdir()  # the DSL writes its dumps only into an existing directory
    probe = textwrap.dedent("""
        import contextlib, glob, shutil, sys
        from pathlib import Path
        out = Path(sys.argv[1])
        from cudnn.sampling.batch_invariant import draw_kernel as K, schedule as S, stream_kernel as SK
        K.compile_options = SK.compile_options = lambda device: "--enable-tvm-ffi --gpu-arch=sm_100a"  # any host
        SK.device_context = lambda device: contextlib.nullcontext()  # compile-only: no context is needed

        def dump(name, compile_fn):
            before = set(glob.glob(str(out / "dump" / "**" / "*.ptx"), recursive=True))
            compile_fn()
            new = sorted(set(glob.glob(str(out / "dump" / "**" / "*.ptx"), recursive=True)) - before)
            assert len(new) == 1, (name, new)
            shutil.copy(new[0], out / f"{name}.ptx")

        for spec in sys.argv[2:]:
            name, dt, N, cfg, logits, trow, idx, lp = spec.split(":")
            flags = [f == "1" for f in (logits, trow, idx, lp)]
            _, compile_fn = K._spec(dt, S.padded_blocks(int(N)), S.parse_config(cfg), *flags, False)
            dump(name, lambda: compile_fn(0))
        dump("stream_words", lambda: SK.get_stream_words_kernel.__wrapped__(0))
        """)
    pkg_parent = str(Path(cudnn.__file__).resolve().parents[1])
    env = dict(
        os.environ,
        CUTE_DSL_KEEP="ptx",
        CUTE_DSL_DUMP_DIR=str(out / "dump"),
        CUTE_DSL_ARCH="sm_100a",
        CUDNN_FRONTEND_COMPILED_CACHE=str(out / "cache"),
        PYTHONPATH=pkg_parent + os.pathsep + os.environ.get("PYTHONPATH", ""),
    )
    specs = [f"{n}:{dt}:{N}:{cfg}:{int(a)}:{int(b)}:{int(c)}:{int(d)}" for n, dt, N, cfg, a, b, c, d in PTX_MEMBERS]
    run = subprocess.run([sys.executable, "-c", probe, str(out), *specs], env=env, capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, f"stdout={run.stdout[-3000:]}\nstderr={run.stderr[-3000:]}"
    entries = {}
    for name in [m[0] for m in PTX_MEMBERS] + ["stream_words"]:
        text = (out / f"{name}.ptx").read_text(encoding="utf-8")
        found = text.split(".visible .entry ")[1:]
        assert len(found) == 1, (name, len(found))
        entries[name] = found[0]
    return entries


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.host_only(100)
def test_kernel_entries_carry_the_cudnn_prefix(member_ptx):
    """Rule 6: ``set_name_prefix("cudnn")`` right after each kernel (the draw kernels, the stream conformance kernel), the
    "cutlass" kept in the symbol."""
    for name, entry in member_ptx.items():
        assert entry.startswith("cudnn_kernel_cutlass_kernel_"), (name, entry[:120])


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.host_only(100)
def test_xbuf_release_barrier_depends_on_the_max_pass_exchange(member_ptx):
    """Rule 11, ``xbuf``: every path from an ``xbuf`` load to a rewrite of ``xbuf`` passes a CTA barrier whose barrier ID is
    computed from the load, or a CTA barrier behind a sink store of a release-zero fold computed from it (the form a
    register barrier ID's cost may move the release to); every register barrier ID is a release-zero fold of loaded words.
    In the logits members the sum pass's exchange rewrites ``xbuf`` behind the max pass's loads; the probabilities member
    exchanges once, so none of its ``xbuf`` loads reaches a rewrite."""
    for member in PTX_MEMBERS:
        name = member[0]
        layout = _layout(member)
        g = _Graph(member_ptx[name])
        writes = _shared_writes(g, layout)
        pair_barriers = _sink_releases(g, writes, _cta_barrier)
        reg_barriers = [i for i, ins in enumerate(g.ins) if ins[1].startswith("barrier.sync") and ins[3]]
        for b in reg_barriers:
            assert g.masked(b) and g.loads_reaching(b), (name, g.ins[b][0], g.ins[b][4])
        loads = [i for i, ins in enumerate(g.ins) if ins[1].startswith("ld.shared") and "::cluster" not in ins[1] and g.buffer(ins[4], layout) == "xbuf"]
        rewrites = writes.get("xbuf", set())
        assert loads and rewrites, name
        reached = [li for li in loads if g.search(li, lambda i: False, lambda i, w=rewrites: i in w) is not None]
        assert bool(reached) == member[4], (name, len(reached))
        for li in reached:
            covering = {b for b in reg_barriers if li in g.loads_reaching(b)}
            covering |= {b for s, b in pair_barriers.items() if li in g.loads_reaching(s)}
            bad = g.search(li, lambda i, cov=covering: i in cov, lambda i, w=rewrites: i in w)
            assert bad is None, (name, g.ins[li][4], g.ins[bad][0], g.ins[bad][4])


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.host_only(100)
def test_cluster_releases_follow_a_store_of_the_remote_loads(member_ptx):
    """Rule 11, ``cbuf`` / ``icbuf``: every path from an ``ld.shared::cluster`` (the exchanges' ``cbuf`` words, the integer
    reduction's ``icbuf`` words) to a rewrite of its buffer or to the exit passes a ``barrier.cluster.arrive`` behind a sink
    store of a release-zero fold computed from the load."""
    for member in PTX_MEMBERS:
        name = member[0]
        if "_C" not in member[3]:
            continue
        layout = _layout(member)
        g = _Graph(member_ptx[name])
        writes = _shared_writes(g, layout)
        exits = {i for i, ins in enumerate(g.ins) if ins[1].startswith(("ret", "exit"))}
        pair_arrives = _sink_releases(g, writes, _cluster_arrive)
        loads = [i for i, ins in enumerate(g.ins) if ins[1].startswith("ld.shared::cluster")]
        assert loads and pair_arrives, name
        kinds = set()
        for li in loads:
            buf = g.buffer(g.ins[li][4], layout)
            assert buf in ("cbuf", "icbuf"), (name, g.ins[li][4], buf)
            kinds.add(buf)
            covering = {a for s, a in pair_arrives.items() if li in g.loads_reaching(s)}
            out = writes.get(buf, set()) | exits
            bad = g.search(li, lambda i, cov=covering: i in cov, lambda i, out=out: i in out)
            assert bad is None, (name, g.ins[li][4], g.ins[bad][0], g.ins[bad][4])
        assert kinds == {"cbuf", "icbuf"}, (name, kinds)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.host_only(100)
def test_the_release_zero_has_no_other_use(member_ptx):
    """The release-zero parameter is read only by the masks (an ``and``): a compare or a branch on it would let the
    compiler fold the dependence away (Rule 11)."""
    for name in [m[0] for m in PTX_MEMBERS]:
        walk = _Walk(member_ptx[name])
        assert walk.rz_regs, name
        frontier, masks, other = set(walk.rz_regs), [], []
        for _, op, results, sources, text in walk.ins:  # forward, through register copies
            if not frontier.intersection(sources):
                continue
            if op.startswith(("mov.", "cvt.")):
                frontier.update(results)
            elif op.startswith("and."):
                masks.append(text)
            else:
                other.append(text)
        assert masks and not other, (name, other)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.host_only(100)
def test_pdl_wait_comes_first_and_the_trigger_last(member_ptx):
    """PDL: the ``griddepcontrol.wait`` precedes every global access on every path, every path to the exit passes the
    ``launch_dependents`` trigger, and no global write or cluster barrier follows it."""
    for name in [m[0] for m in PTX_MEMBERS]:
        _assert_pdl_placement(name, _Graph(member_ptx[name]))


# ---------------------------------------------------------------------------------------------------------------- warm stress
_STRESS = (
    # (name, dtype, N, config, from logits, CTAs per SM): the xbuf release (eight warps, two passes), a register cluster with
    # all three releases, a probabilities cluster with the exit release alone -- launched in more waves than the SMs hold, so
    # that a CTA's freed shared memory is taken by a later CTA of the same launch while its peers may still read it
    ("xwarp_logits_T256", torch.bfloat16, 32000, "T256_R1_V8", True, 3),
    ("cluster_logits_C4", torch.bfloat16, 32000, "T128_R1_V8_C4", True, 3),
    ("cluster_probs_C8", torch.float32, 32000, "T64_R1_V4_C8", False, 16),
)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("warm_stress")
@pytest.mark.parametrize("name,dtype,N,cfg,from_logits,per_sm", _STRESS, ids=[s[0] for s in _STRESS])
def test_warm_stress_exchange_buffer_reuse(sampling_device, name, dtype, N, cfg, from_logits, per_sm):
    """Rule 11 rate bound: warm and shared-memory-poisoned launches of members whose exchange buffers are rewritten inside a
    launch, or freed at a CTA's exit while its peers read them, every output byte (the tokens and, for logits, the drawn
    tokens' log-probabilities) compared with the cold launches."""
    import warm_stress
    from cudnn.sampling.batch_invariant import draw_api, schedule

    config = schedule.parse_config(cfg)
    sms = torch.cuda.get_device_properties(sampling_device).multi_processor_count
    M = max(1, (per_sm * sms) // config.cluster) * config.rows_per_cta
    gen = torch.Generator().manual_seed(17)
    if from_logits:
        x = (torch.randn(M, N, generator=gen) * 4.0).to(dtype).to(sampling_device)
    else:
        x = torch.rand(M, N, generator=gen).to(dtype).to(sampling_device)
    seeds = torch.randint(-(2**62), 2**62, (M,), generator=gen).to(sampling_device)
    offsets = torch.randint(0, 2**40, (M,), generator=gen).to(sampling_device)
    tokens = torch.empty(M, dtype=torch.int32, device=sampling_device)
    outputs = {"samples": tokens}
    logp = None
    if from_logits:
        logp = torch.empty(M, dtype=torch.float32, device=sampling_device)
        outputs["logp"] = logp

    def launch():
        draw_api.draw(x, seeds, offsets, from_logits=from_logits, config=config, out=tokens, logprob_out=logp, return_valid=False)

    launch()  # compile before the stress (and its watchdog-free launch blocks) start
    torch.cuda.synchronize(sampling_device)
    warm_stress.build_launchers(sampling_device)
    validation = warm_stress.stress_validation(sampling_device)
    case = warm_stress.StressCase(
        name=f"sample.icdf.v1 {name} N={N} {cfg} {'logits' if from_logits else 'probs'}",
        launch=launch,
        outputs=outputs,
        thread_blocks=-(-M // config.rows_per_cta) * config.cluster,
        refills_per_launch=1,
    )
    warm_stress.assert_warm_stress(case, validation=validation)


# ---------------------------------------------------------------------------------------------------------------- wide indices
@pytest.mark.L1
def test_gather_index_beyond_int32_reads_its_row(sampling_device):
    """A gather index of 2^31 or more into a source of more than 2^31 rows reads that row (the kernel keeps the gathered row
    64-bit): the one-element rows of weight 1 draw token 0, the rows of weight 0 draw nothing. Skips when the GPU cannot
    hold the 4.3 GB source."""
    try:
        x = torch.ones(2**31 + 8, 1, dtype=torch.bfloat16, device=sampling_device)
    except torch.OutOfMemoryError:
        pytest.skip("the source of 2^31 + 8 rows does not fit this GPU")
        return
    x[2**31 + 4 :] = 0
    idx = torch.tensor([3, 2**31 + 4, 2**31 + 2, 2**31 - 1], dtype=torch.int64, device=sampling_device)
    seeds = torch.tensor([11, 12, 13, 14], dtype=torch.int64, device=sampling_device)
    offsets = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=sampling_device)
    r = cudnn.ops.sampling.from_probs_forward(x, batch_invariant=True, indices=idx, seed=seeds, offset=offsets, return_valid=True)
    samples, valid = r["samples"].tolist(), r["valid"].tolist()
    assert samples == [0, -1, 0, 0] and valid == [True, False, True, True], (samples, valid)


# ---------------------------------------------------------------------------------------------------------------- DSL gate
@pytest.mark.L0
def test_dsl_and_arch_gates_decline_before_kernel_import(sampling_device):
    """Rule 7 detector: fresh subprocesses decline an old DSL, a DSL without the SM107 target, an SM107 DSL compiler below
    CUDA 13.4 or unreported, and another architecture -- through every public draw (the two plain draws, the five
    truncated draws, ``log_probs_forward`` with a filter) -- before a draw, truncated-draw or row kernel module is
    imported."""
    pkg_root = str(Path(cudnn.__file__).resolve().parents[1])
    src_cudnn = str(Path(__file__).resolve().parents[4] / "python" / "cudnn")
    probe = """
import importlib, os, pkgutil, sys
pkg_root, src_cudnn, case = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, pkg_root)
for m in pkgutil.iter_modules():
    if m.name.startswith("__editable___nvidia_cudnn_frontend_"):
        importlib.import_module(m.name).MAPPING["cudnn"] = os.path.join(pkg_root, "cudnn")

import pytest, torch, cudnn
if os.path.isdir(src_cudnn) and src_cudnn not in cudnn.__path__:
    cudnn.__path__.insert(0, src_cudnn)
import cudnn.ops
import cudnn.frost.buffers as buffers
from cudnn.quantize.batch_invariant import api as quant_api

KERNEL_MODULES = (
    "cudnn.sampling.batch_invariant.draw_kernel",
    "cudnn.sampling.batch_invariant.stream_kernel",
    "cudnn.sampling.batch_invariant.kernel",
    "cudnn.sampling.batch_invariant.draw_support_kernel",
    "cudnn.sampling.batch_invariant.support_kernel",
    "cudnn.sampling.batch_invariant.draw_support_tail",
)
assert not any(m in sys.modules for m in KERNEL_MODULES)

x = torch.zeros(3, 1000, device="cuda", dtype=torch.bfloat16)
seed = torch.zeros(3, device="cuda", dtype=torch.int64)
offset = torch.arange(3, device="cuda", dtype=torch.int64)
ids = torch.zeros(3, device="cuda", dtype=torch.int64)
keys = dict(batch_invariant=True, seed=seed, offset=offset)
calls = (
    lambda: cudnn.ops.sampling.from_probs_forward(x, batch_invariant=True, seed=seed, offset=offset, return_valid=True),
    lambda: cudnn.ops.sampling.from_logits_forward(x, batch_invariant=True, seed=seed, offset=offset, temperature=0.7, return_logprob=True),
    lambda: cudnn.ops.sampling.top_k_from_probs_forward(x, 5, **keys),
    lambda: cudnn.ops.sampling.top_p_from_probs_forward(x, 0.9, **keys),
    lambda: cudnn.ops.sampling.min_p_from_probs_forward(x, 0.1, **keys),
    lambda: cudnn.ops.sampling.top_k_top_p_from_probs_forward(x, 5, 0.9, **keys),
    lambda: cudnn.ops.sampling.top_k_top_p_from_logits_forward(x, 5, 0.9, temperature=0.7, return_logprob=True, return_kept_logprob=True, **keys),
    lambda: cudnn.ops.sampling.log_probs_forward(x, ids, None, batch_invariant=True, top_k=5),
)

if case == "old_dsl":
    buffers.cutedsl_state = lambda: (True, ("nvidia-cutlass-dsl", "4.7.0"))
    quant_api.cutedsl_requirement_error = lambda what, floor=None: buffers.cutedsl_requirement_error(what, floor=floor)
    error, match = ImportError, r"4\\.8\\.0"
elif case == "sm107_missing_target":
    torch.cuda.get_device_capability = lambda device=None: (10, 7)
    quant_api.cutedsl_arch_requirement_error = lambda cc: "installed CuTe DSL lacks sm_107a target"
    error, match = ImportError, "sm_107a"
elif case == "sm107_old_compiler":
    torch.cuda.get_device_capability = lambda device=None: (10, 7)
    quant_api.cutedsl_arch_requirement_error = lambda cc: None
    quant_api._dsl_compiler_version = lambda: (13, 3)
    error, match = ImportError, r"CUDA 13\\.4"
elif case == "sm107_unknown_compiler":
    torch.cuda.get_device_capability = lambda device=None: (10, 7)
    quant_api.cutedsl_arch_requirement_error = lambda cc: None
    quant_api._dsl_compiler_version = lambda: None
    error, match = ImportError, r"CUDA 13\\.4"
elif case == "sm90_arch":
    torch.cuda.get_device_capability = lambda device=None: (9, 0)
    error, match = NotImplementedError, "SM100"
else:
    raise AssertionError(case)
for call in calls:
    with pytest.raises(error, match=match):
        call()

assert not any(m in sys.modules for m in KERNEL_MODULES), [m for m in KERNEL_MODULES if m in sys.modules]
"""
    for case in ("old_dsl", "sm107_missing_target", "sm107_old_compiler", "sm107_unknown_compiler", "sm90_arch"):
        run = subprocess.run([sys.executable, "-c", probe, pkg_root, src_cudnn, case], capture_output=True, text=True, timeout=300)
        assert run.returncode == 0, f"{case} failed:\nstdout={run.stdout}\nstderr={run.stderr}"
