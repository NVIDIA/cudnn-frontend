# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kernel-rule pins of the batch-invariant row class ``lse.row`` (``cudnn.sampling.batch_invariant.kernel``).

* Rule 6: every compiled entry is a ``cudnn_kernel_cutlass_*`` symbol.
* Rule 11: the rendering orders every release of an exchange buffer behind the values the thread loaded from it. Every
  CTA barrier in front of an ``xbuf`` rewrite depends, through an ``and`` with the release-zero, on every ``ld.shared``
  result since the previous CTA barrier: through its barrier ID, or through the value of a shared store between those loads
  and the barrier in the same basic block. Every ``barrier.cluster.arrive`` after a cross-CTA exchange follows, in the same
  basic block, a store of the fold of every ``ld.shared::cluster`` result since the previous arrive. The release-zero is the
  kernel's last parameter and is used only by those masks. A warm stress of a cross-warp member and two cluster members
  bounds the rate at run time (the bf16 members against the exact CPU model).
* PDL: ``griddepcontrol.wait`` comes before the first global memory access, ``griddepcontrol.launch_dependents`` after the
  last global store.
* Rule 7: an old DSL, a DSL without the part's target or compiler, and another architecture decline before the kernel
  module is imported (fresh subprocesses).
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import textwrap

import pytest
import torch

import cudnn

KERNEL_MODULE = "cudnn.sampling.batch_invariant.kernel"

# (name, dtype, N, config, mode, per-row temperature, token-id slots): a cross-warp member, a register cluster with
# cross-warp exchanges, a live-CTA re-reading cluster in the group form, a narrow-vector re-reading cluster in the
# mixed-width group form, and a register cluster forming 64 token ids per row
PTX_MEMBERS = (
    ("xwarp", "bf16", 4097, "T256_R1_V1", "SOFTMAX", False, 1),
    ("cluster", "bf16", 32000, "T128_R1_V8_C4", "LOGP_LSE", False, 1),
    ("live", "f32", 151936, "T128_R1_V4_RR_C8", "SOFTMAX", True, 1),
    ("mixw", "f32", 32000, "T128_R1_V1_RR_C4", "LOG_SOFTMAX", False, 1),
    ("kids", "bf16", 151936, "T256_R1_V8_C8", "LOGP", True, 64),
)

_REGISTER = re.compile(r"%[a-z]+\d+")
_NO_RESULT = ("st.", "bra", "bar.", "barrier", "cp.async", "fence", "ret", "prefetch", "griddepcontrol", "trap", "exit", "mbarrier")
_CONTROL = ("label", "bra", "brx", "call", "ret", "exit", "trap")


def _dsl_floor_skip():
    from cudnn.frost.buffers import cutedsl_requirement_error

    err = cutedsl_requirement_error("batch-invariant sampling (lse.row)", floor=(4, 8, 0))
    if err is not None:
        pytest.skip(err)


def _units(name: str):
    """(warps per row, CTAs per row) of a PTX member."""
    from cudnn.sampling.batch_invariant.schedule import parse_config

    cfg = parse_config(next(m[3] for m in PTX_MEMBERS if m[0] == name))
    return cfg.warps_per_row, cfg.cluster


def _parse(entry: str):
    """The entry's instructions as ``(line, opcode, results, sources, text)`` (predicate registers count as sources); a
    label is an entry of opcode ``label``."""
    out = []
    for number, raw in enumerate(entry.splitlines(), start=1):
        text = raw.strip()
        if text.endswith(":") and not text.startswith("//"):
            out.append((number, "label", [], [], text))
            continue
        if not text or text.startswith(("//", ".", "{", "}", "$")):
            continue
        text = text.rstrip(";").strip()
        predicate = ""
        if text.startswith("@"):
            head, _, text = text.partition(" ")
            predicate, text = head.lstrip("@!"), text.strip()
        opcode, _, operands = text.expandtabs(1).partition(" ")
        operands = operands.strip()
        results, rest = [], operands
        if not opcode.startswith(_NO_RESULT):
            if operands.startswith("{"):
                group, _, rest = operands.partition("}")
                results = _REGISTER.findall(group)
            else:
                first, _, rest = operands.partition(",")
                results = _REGISTER.findall(first)
        sources = _REGISTER.findall(rest) + ([predicate] if predicate.startswith("%") else [])
        out.append((number, opcode, results, sources, raw.strip()))
    return out


class _Walk:
    """Definition-use walk over one entry (flow-insensitive: every definition of a register counts)."""

    def __init__(self, entry: str):
        self.ins = _parse(entry)
        params = [int(n) for n in re.findall(r"_param_(\d+)\b", entry)]
        self.rz_param = f"_param_{max(params)}"  # the release-zero: the kernel's last parameter
        self.defs = {}
        for i, (_, _, results, _, _) in enumerate(self.ins):
            for r in results:
                self.defs.setdefault(r, []).append(i)
        self.rz_regs = {r for (_, op, results, _, text) in self.ins if op.startswith("ld.param") and self.rz_param + "]" in text for r in results}

    def closure(self, registers, reached=None):
        """Indices of the instructions the registers are computed from; a load ends the walk (not through its address).
        ``reached`` (a set) collects the registers on the way."""
        seen, todo, visited = set(), list(registers), set() if reached is None else reached
        while todo:
            r = todo.pop()
            if r in visited:
                continue
            visited.add(r)
            for i in self.defs.get(r, ()):
                if i in seen:
                    continue
                seen.add(i)
                if self.ins[i][1].startswith("ld."):
                    continue
                todo.extend(self.ins[i][3])
        return seen

    def masked_loads(self, register, kind):
        """The destination registers of ``kind`` loads that ``register`` is computed from through an ``and`` with the
        release-zero parameter (empty when no such mask is on the way); a vector load counts only the registers the value
        reads."""
        loaded = set()
        for i in self.closure([register]):
            _, op, _, sources, _ = self.ins[i]
            if not op.startswith("and.") or len(sources) != 2:
                continue
            for mask, value in ((sources[0], sources[1]), (sources[1], sources[0])):
                mask_from = self.closure([mask])
                if not mask_from or any(self.ins[j][1].startswith("ld.") and not self.ins[j][1].startswith("ld.param") for j in mask_from):
                    continue
                if not any(r in self.rz_regs for j in mask_from for r in self.ins[j][2]):
                    continue
                reached = set()
                for j in self.closure([value], reached):
                    if kind(self.ins[j][1]):
                        loaded.update(r for r in self.ins[j][2] if r in reached)
        return loaded

    def release_dependence(self, site: int, after: int, kind):
        """The ``kind`` loads the release at ``site`` is computed from through the release-zero mask: through its barrier ID
        when that is a register (a dependent barrier), else through the value of the last local shared store between
        instruction ``after`` and the release with no label or branch in between (the store form: the store cannot issue
        before the loads returned, the release cannot pass the store). Empty when neither."""
        body = self.ins[site][4].rstrip(";").strip()
        if body.startswith("@"):
            return set()  # a predicated release need not execute
        first = body.expandtabs(1).partition(" ")[2].split(",")[0].strip()
        if _REGISTER.fullmatch(first):
            return self.masked_loads(first, kind)
        for i in range(site - 1, after, -1):
            _, op, _, _, text = self.ins[i]
            if op.startswith(_CONTROL):
                return set()
            if _local_shared_store(op):
                value = _stored_value(text)
                return self.masked_loads(value, kind) if value and not text.startswith("@") else set()
        return set()

    def fold_store(self, i: int) -> bool:
        """Instruction ``i`` stores a value computed through an ``and`` with the release-zero (a release's sink store)."""
        value = _stored_value(self.ins[i][4])
        return value is not None and bool(self.masked_loads(value, lambda op: True))


def _stored_value(text: str):
    """The register a store writes (the last register operand; None for an immediate)."""
    found = _REGISTER.findall(text.rstrip(";").split(",")[-1])
    return found[0] if found else None


def _xbuf_load(op: str) -> bool:
    return op.startswith("ld.shared") and not op.startswith("ld.shared::cluster")


def _cbuf_load(op: str) -> bool:
    return op.startswith("ld.shared::cluster")


def _local_shared_store(op: str) -> bool:
    return op.startswith("st.shared") and not op.startswith("st.shared::cluster")


def _cta_barrier(op: str) -> bool:
    """A CTA-wide barrier: ``bar.sync`` / ``barrier.sync`` (aligned or not; an immediate or a register barrier ID)."""
    return op.startswith(("bar.sync", "barrier.sync", "bar.red", "barrier.red"))


def _global_access(op: str) -> bool:
    """A global memory access (a generic address counts; parameter, shared, local and constant spaces do not)."""
    if not op.startswith(("ld.", "st.", "red.", "atom.", "cp.")):
        return False
    return ".global" in op or not any(f".{space}" in op for space in ("param", "shared", "local", "const"))


@pytest.fixture(scope="module")
def member_ptx(tmp_path_factory):
    """The PTX entries of ``PTX_MEMBERS``, compiled for sm_100a in a fresh process (``CUTE_DSL_KEEP=ptx``) through the
    shipping compile path of :mod:`cudnn.sampling.batch_invariant.kernel` into an empty compiled cache."""
    _dsl_floor_skip()
    out = tmp_path_factory.mktemp("lse_row_ptx")
    (out / "dump").mkdir()  # the DSL writes its dumps only into an existing directory
    probe = textwrap.dedent("""
        import glob, os, shutil, sys
        from pathlib import Path
        out = Path(sys.argv[1])
        from cudnn.sampling.batch_invariant import kernel as K, schedule as S, spec as P
        K.compile_options = lambda device: "--enable-tvm-ffi --gpu-arch=sm_100a"  # the owner lane's target, any host
        for spec in sys.argv[2:]:
            name, dt, N, cfg, mode, trow, slots = spec.split(":")
            cfg = S.parse_config(cfg)
            for old in glob.glob(str(out / "dump" / "**" / "*.ptx"), recursive=True):
                os.remove(old)  # the dump names are truncated: two members can share one
            _, compile_fn = K._spec(dt, S.padded_blocks(int(N)), cfg, getattr(P, mode), trow == "1", False, int(slots))
            compile_fn(0)
            new = sorted(glob.glob(str(out / "dump" / "**" / "*.ptx"), recursive=True))
            assert len(new) == 1, (name, new)
            shutil.copy(new[0], out / f"{name}.ptx")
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
    specs = [f"{n}:{dt}:{N}:{cfg}:{mode}:{int(t)}:{slots}" for n, dt, N, cfg, mode, t, slots in PTX_MEMBERS]
    run = subprocess.run([sys.executable, "-c", probe, str(out), *specs], env=env, capture_output=True, text=True, timeout=1200)
    assert run.returncode == 0, f"stdout={run.stdout[-3000:]}\nstderr={run.stderr[-3000:]}"
    entries = {}
    for name, *_ in PTX_MEMBERS:
        text = (out / f"{name}.ptx").read_text(encoding="utf-8")
        found = text.split(".visible .entry ")[1:]
        assert len(found) == 1, (name, len(found))
        entries[name] = found[0]
    return entries


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.host_only(100)
def test_kernel_entries_carry_the_cudnn_prefix(member_ptx):
    """Rule 6: ``set_name_prefix("cudnn")`` right after the kernel, the "cutlass" kept in the symbol."""
    for name, entry in member_ptx.items():
        assert entry.startswith("cudnn_kernel_cutlass_kernel_"), (name, entry[:120])


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.host_only(100)
def test_xbuf_releases_depend_on_the_previous_exchange(member_ptx):
    """Rule 11, ``xbuf``: every CTA barrier with ``xbuf`` loads since the previous CTA barrier and a shared-memory data
    store behind it (a release) depends, through an ``and`` with the release-zero parameter, on every word the thread loaded
    in that window (at least one per warp of the row) -- through its barrier ID, or through the value of a shared store
    between the window's last load and the barrier in the same basic block; the members have at least one release."""
    for name, entry in member_ptx.items():
        walk = _Walk(entry)
        warps, _ = _units(name)
        barriers = [i for i, ins in enumerate(walk.ins) if _cta_barrier(ins[1])]
        # a data store rewrites an exchange buffer; the store of a release-zero fold (the sink) does not
        stores = [i for i, ins in enumerate(walk.ins) if _local_shared_store(ins[1]) and not walk.fold_store(i)]
        releases = 0
        for prev, site in zip([-1] + barriers, barriers):
            loads = [i for i in range(prev + 1, site) if _xbuf_load(walk.ins[i][1])]
            if not loads or not any(i > site for i in stores):
                continue  # a publishing barrier, or nothing rewritten behind it
            window = {r for i in loads for r in walk.ins[i][2]}
            loaded = walk.release_dependence(site, loads[-1], _xbuf_load)
            assert len(window) >= warps, (name, walk.ins[site][4], sorted(window))
            assert window <= loaded, (name, walk.ins[site][4], sorted(window - loaded))
            releases += 1
        assert releases, (name, "no xbuf release")


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.host_only(100)
def test_cluster_arrives_follow_a_store_of_the_remote_loads(member_ptx):
    """Rule 11, ``cbuf``: every ``barrier.cluster.arrive`` with remote loads since the previous arrive (a release) keeps its
    release semantics and follows, in the same basic block and after the window's last load, a ``st.shared`` whose value is
    computed, through an ``and`` with the release-zero parameter, from every ``ld.shared::cluster`` result of that window
    (at least one per CTA of the cluster); the cluster members have at least one release."""
    for name, entry in member_ptx.items():
        _, ctas = _units(name)
        if ctas == 1:
            continue
        walk = _Walk(entry)
        arrives = [i for i, ins in enumerate(walk.ins) if ins[1].startswith("barrier.cluster.arrive")]
        releases = 0
        for prev, site in zip([-1] + arrives, arrives):
            loads = [i for i in range(prev + 1, site) if _cbuf_load(walk.ins[i][1])]
            if not loads:
                continue  # a publishing arrive
            assert ".relaxed" not in walk.ins[site][1], (name, walk.ins[site][4])
            window = {r for i in loads for r in walk.ins[i][2]}
            loaded = walk.release_dependence(site, loads[-1], _cbuf_load)
            assert len(window) >= ctas, (name, walk.ins[site][4], sorted(window))
            assert window <= loaded, (name, walk.ins[site][4], sorted(window - loaded))
            releases += 1
        assert releases, (name, "no cbuf release")


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.host_only(100)
def test_the_release_zero_has_no_other_use(member_ptx):
    """The release-zero parameter is read only by the masks (an ``and``): a compare or a branch on it would let the
    compiler fold the dependence away (Rule 11)."""
    for name, entry in member_ptx.items():
        walk = _Walk(entry)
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
def test_pdl_wait_precedes_global_accesses_and_trigger_follows_stores(member_ptx):
    """PDL, on by default for the public ops (python/cudnn/AGENTS.md: an outcome test cannot see a misplaced wait or
    trigger): ``griddepcontrol.wait`` comes before the first global memory access, so nothing is read or written before
    the previous kernel's writes are visible, and ``griddepcontrol.launch_dependents`` comes after the last global store."""
    for name, entry in member_ptx.items():
        ins = _parse(entry)
        waits = [i for i, x in enumerate(ins) if x[1].startswith("griddepcontrol.wait")]
        triggers = [i for i, x in enumerate(ins) if x[1].startswith("griddepcontrol.launch_dependents")]
        accesses = [i for i, x in enumerate(ins) if _global_access(x[1])]
        stores = [i for i in accesses if ins[i][1].startswith(("st.", "red.", "atom."))]
        assert waits and accesses and min(waits) < min(accesses), (name, waits, ins[min(accesses)][4] if accesses else None)
        assert triggers and stores and min(triggers) > max(stores), (name, triggers, ins[max(stores)][4] if stores else None)


# ---------------------------------------------------------------------------------------------------------------- warm stress
_STRESS = (
    # (name, dtype, N, config, mode, rows): a cross-warp member, a register cluster, a live-CTA re-reading cluster; ~3 CTAs / SM
    ("xwarp_T256", torch.bfloat16, 32000, "T256_R1_V8", "SOFTMAX", 3),
    ("cluster_C4", torch.bfloat16, 32000, "T128_R1_V8_C4", "SOFTMAX", 3),
    ("live_C8", torch.float32, 151936, "T128_R1_V4_RR_C8", "LOGP_LSE", 3),
)
_REFERENCED = ("xwarp_T256", "cluster_C4")  # the exact CPU model is cheap at these sizes: an independent byte reference


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("warm_stress")
@pytest.mark.parametrize("name,dtype,N,cfg,mode,per_sm", _STRESS, ids=[s[0] for s in _STRESS])
def test_warm_stress_exchange_buffer_reuse(sampling_device, name, dtype, N, cfg, mode, per_sm):
    """Rule 11 rate bound: warm and shared-memory-poisoned launches of members that rewrite ``xbuf`` / ``cbuf`` within a
    launch, every output byte compared with the exact CPU model (``sampling_reference.lse_reference``) where it is cheap,
    else with the cold launches."""
    import warm_stress
    from cudnn.sampling.batch_invariant import api, schedule, spec

    config = schedule.parse_config(cfg)
    sms = torch.cuda.get_device_properties(sampling_device).multi_processor_count
    live = config.live_ctas(N) if config.stage == "reread" and config.cluster > 1 else config.cluster
    M = max(1, (per_sm * sms) // live) * config.rows_per_cta
    gen = torch.Generator().manual_seed(11)
    x = (torch.randn(M, N, generator=gen) * 4.0).to(dtype).to(sampling_device)
    m = getattr(spec, mode)
    reference = None
    if m.row_output:
        out = torch.empty_like(x)
        outputs = {"probs": out}
        if name in _REFERENCED:
            import sampling_reference

            reference = {"probs": sampling_reference.lse_reference(x)["probs"].to(sampling_device).contiguous()}

        def launch():
            api.lse_row(m, x, config=config, out=out)

    else:
        ids = torch.randint(0, N, (M,), generator=gen).to(sampling_device)
        logp = torch.empty(M, dtype=torch.float32, device=sampling_device)
        lse = torch.empty(M, dtype=torch.float32, device=sampling_device)
        outputs = {"logp": logp, "lse": lse}

        def launch():
            api.lse_row(m, x, 0.8, ids, config=config, logp_out=logp, lse_out=lse)

    launch()  # compile before the stress (and its watchdog-free launch blocks) start
    torch.cuda.synchronize(sampling_device)
    warm_stress.build_launchers(sampling_device)
    validation = warm_stress.stress_validation(sampling_device)
    case = warm_stress.StressCase(
        name=f"lse.row {name} N={N} {cfg} {mode}",
        launch=launch,
        outputs=outputs,
        thread_blocks=-(-M // config.rows_per_cta) * live,
        refills_per_launch=1,
        reference=reference,
    )
    warm_stress.assert_warm_stress(case, validation=validation)


# ---------------------------------------------------------------------------------------------------------------- DSL gate
@pytest.mark.L0
def test_dsl_and_arch_gates_decline_before_kernel_import(sampling_device):
    """Rule 7 detector: fresh subprocesses decline an old DSL, a DSL without the SM107 target, an SM107 DSL compiler below
    CUDA 13.4 or unreported, and another architecture -- through all three public functions -- before the kernel module
    is imported."""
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

KERNEL_MODULES = ("cudnn.sampling.batch_invariant.kernel",)
assert not any(m in sys.modules for m in KERNEL_MODULES)

x = torch.zeros(3, 1000, device="cuda", dtype=torch.bfloat16)
ids = torch.zeros(3, device="cuda", dtype=torch.int64)
calls = (
    lambda: cudnn.ops.sampling.softmax_forward(x, batch_invariant=True),
    lambda: cudnn.ops.sampling.log_softmax_forward(x, 0.7, batch_invariant=True),
    lambda: cudnn.ops.sampling.log_probs_forward(x, ids, batch_invariant=True, return_lse=True),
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
