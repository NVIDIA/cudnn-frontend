#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source-level invariants of python/cudnn, checked without importing the package.

Usage: ``check_python_invariants.py [FILE ...]`` (pre-commit passes the staged
python files). Exit status 1 when any file violates a rule:

* kernel-name-prefix (python/cudnn/AGENTS.md Rule 6): under ``KERNEL_PREFIX_ROOTS``,
  every ``@cute.kernel`` / ``@cute.experimental.kernel`` definition is followed
  immediately by ``<name>.set_name_prefix("cudnn", ...)``.
* device-0: no ``get_device_properties(0)`` / ``get_device_capability(0)`` in
  python/cudnn; the graph API builds for the device in scope. A line that must
  name device 0 carries ``# allow-device-0`` with the reason next to it.
* no-binding-oracle: python/cudnn never imports the test-only binding references
  (``*binding_reference*``); production binds through the native binders.
* decode-kernel-inline-ptx: the decode-step kernel modules under
  ``TILE_LIBRARY_KERNEL_ROOTS`` take every instruction from ``cudnn.frost.tile_dsl``;
  they never call ``inline_ptx``.
* two-phase-barrier: in ``TWO_PHASE_BARRIERS``, a function that arrives on the
  barrier more than once waits on phase 0 before its second arrive, and waits on
  phase 1 before it deallocates tensor memory.
* sm107-desc-version: under ``SM107_FWD_ROOT`` every ``SmemTile(...)`` passes
  ``desc_version=DESC_VERSION`` (a tile without it reads the wrong descriptor
  version and produces NaN).
* sm107-running-max: every cc 10.7 forward prefill kernel (``prefill_*.py``,
  ``*/kernel.py``) steps its online-softmax max through
  ``running_max_step_finite_sentinel`` or ``row_max_for_exp2``; each
  ``running_max_step_finite_sentinel`` call passes the raw tile max first and a
  ``masked=`` guard (an inlined step turns a fully masked leading tile into NaN).
* sdpa-fwd-lru-cache (python/cudnn/AGENTS.md Rule 4): under
  ``SDPA_FWD_KERNELS_ROOT``, only the allowlisted device-keyed metadata/SM80
  helpers may use ``@lru_cache``, and none may be unbounded (``maxsize=None``).
  Kernel compile entry points leave reuse and entry recording to
  ``compiled_cache``.
* gemm templates (run on the whole template set when any file under
  python/cudnn/gemm/frost/ is checked):
  - epilogue-parity: every template belongs to exactly one group per
    ``@@EPILOGUE_{SETUP,DRAIN}@@`` region, and the region text is identical
    within its group (the drain of cluster-reduction templates is compared
    without its ``cluster_k_reduce`` arm).
  - packed-ldtm: ``SHAPE_16X32BX2`` is guarded within three lines by
    ``epi_packed_lanes`` or ``mma_inst_shape_mnk[0] == 64``, never by the per-CTA M.
  - moe-swap-ab-sync: each ``*_swap_ab`` MoE template has the same warp-role
    regions and producer barriers as its unswapped twin.
  - mailbox-release: scheduler-mailbox acknowledgements in the MoE block-scale
    templates are not ``relaxed``, and each template keeps the number of them per
    mailbox that ``MAILBOX_ACKS`` declares (a deleted acknowledgement is a lost release).
  - descriptor-hoist: every tcgen05 template builds its SMEM descriptors
    (``Tcgen05SmemDesc.build``) outside every runtime loop, into ``*root*`` names,
    and advances each root's start address inside a runtime loop.
  - swizzle-host (dense SM100/SM103 templates; MoE resolves per group on device):
    ``_kernel`` never calls ``_auto_swizzle_w``; one that
    rasterizes with ``_l2_swizzle_tile`` takes ``swizzle_w`` as an argument and its
    ``_host`` resolves it; in a mixed-CGA template every ``_l2_swizzle_tile`` call
    passes a compile-time ``identity=``. ``tile_helpers.l2_swizzle_tile`` returns
    before any arithmetic under ``const_expr(identity)`` and divides only under a
    ``swizzle_w`` test.
  - mixed-cga: a template with ``fallback_cluster_shape_mnk`` rejects non power-of-two
    preferred and fallback cluster shapes at module level, never divides by a live
    cluster dimension, and shifts only by module-level (host-constant) ``*_shift`` names.
"""

from __future__ import annotations

import ast
import re
import sys
import textwrap
from pathlib import Path

KERNEL_PREFIX_ROOTS = (
    "python/cudnn/QSA/",
    "python/cudnn/attention_gate/",
    "python/cudnn/attention_prepare/",
    "python/cudnn/conv/",
    "python/cudnn/gemm/",
    "python/cudnn/moe/batch_invariant/",
    "python/cudnn/linear_attention/batch_invariant/",
    "python/cudnn/norm/",
    "python/cudnn/sdpa/",
    "python/cudnn/engram/",
    "python/cudnn/rope/",
    "python/cudnn/quantize/",
    "python/cudnn/row_quantize/",
    "python/cudnn/row_argmax/",
    "python/cudnn/linear_attention/frost/common/state_snapshot.py",
    "python/cudnn/linear_attention/frost/common/head_wave.py",
)


DEVICE0_ROOT = "python/cudnn/"
DEVICE0_PRAGMA = "# allow-device-0"

TILE_LIBRARY_KERNEL_ROOTS = (
    "python/cudnn/attention_gate/frost/kernel/",
    "python/cudnn/attention_prepare/frost/kernel/",
    "python/cudnn/gemm/frost/projection_decode/kernel/",
    "python/cudnn/gemm/frost/swiglu_decode/kernel/",
    "python/cudnn/norm/frost/kernel/",
    "python/cudnn/row_quantize/frost/kernel/",
)

TWO_PHASE_BARRIERS = {"python/cudnn/gemm/frost/projection_decode/kernel/fp8_projection_decode_e4m3.py": "bar_tmem_alloc"}

SM107_FWD_ROOT = "python/cudnn/sdpa/fwd/kernels/sm107/"
SM90_D128_MULTI_Q = "python/cudnn/sdpa/fwd/kernels/sm90/d128_f16_multi_q/kernel.py"
_RAW_TILE_MAX = ("raw_max", "current_max_unscaled", "current_max_raw")

SDPA_FWD_KERNELS_ROOT = "python/cudnn/sdpa/fwd/kernels/"
SDPA_FWD_DEVICE_KEYED_LRU_CACHES = frozenset(
    {
        ("python/cudnn/sdpa/fwd/kernels/forward_metadata.py", "compile_metadata"),
        ("python/cudnn/sdpa/fwd/kernels/packed_lse.py", "compile_packed_lse"),
        ("python/cudnn/sdpa/fwd/kernels/varlen_metadata.py", "compile_metadata"),
        ("python/cudnn/sdpa/fwd/kernels/sm80/prepared_host.py", "compile_thd_host"),
    }
)

GEMM_ROOT = "python/cudnn/gemm/frost/"
GEMM_TEMPLATE_DIRS = ("python/cudnn/gemm/frost/sm100/kernel_templates", "python/cudnn/gemm/frost/sm120/kernel_templates")

_PLAIN = ("sm100_matmul.py", "sm100_matmul_mainloop.py")
_BS = ("sm100_block_scale_matmul.py", "sm103_block_scale_matmul.py")
_MOE = ("sm100_moe_grouped_matmul_fwd.py", "sm100_moe_grouped_matmul_fwd_gather_mode.py")
_MOE_SWAP = ("sm100_moe_grouped_matmul_fwd_swap_ab.py", "sm100_moe_grouped_matmul_fwd_gather_mode_swap_ab.py")
_MOE_BS = ("sm100_moe_grouped_block_scale_matmul_fwd.py", "sm100_moe_grouped_block_scale_matmul_fwd_gather_mode.py")
_MOE_BS_SWAP = ("sm100_moe_grouped_block_scale_matmul_fwd_swap_ab.py", "sm100_moe_grouped_block_scale_matmul_fwd_gather_mode_swap_ab.py")
# sm120 uses warp-scoped MMA and shares no epilogue region with the tcgen05 templates; its group is only declared.
_SM120 = (
    "sm120_matmul.py",
    "sm120_block_scale_matmul.py",
    "sm120_moe_grouped_matmul_fwd.py",
    "sm120_moe_grouped_block_scale_matmul_fwd.py",
    "sm120_moe_grouped_matmul_fwd_swap_ab.py",
    "sm120_moe_grouped_block_scale_matmul_fwd_swap_ab.py",
)
# SETUP depends on the drain layout; DRAIN also splits MoE (no TMA store, store bounded by the routed group) and swap-AB.
EPILOGUE_GROUPS = {
    "SETUP": {"plain": _PLAIN, "moe": _MOE + _MOE_SWAP, "block_scale": _BS + _MOE_BS + _MOE_BS_SWAP, "sm120": _SM120},
    "DRAIN": {
        "plain": _PLAIN,
        "block_scale": _BS,
        "moe": _MOE,
        "moe_block_scale": _MOE_BS,
        "moe_swap_ab": _MOE_SWAP,
        "moe_block_scale_swap_ab": _MOE_BS_SWAP,
        "sm120": _SM120,
    },
}
_UNCOMPARED_GROUPS = ("sm120",)
_CLUSTER_REDUCE_DRAINS = ("plain", "block_scale")
_EPILOGUE_MARKER = re.compile(r"^[ \t]*# *@@EPILOGUE_(SETUP|DRAIN):(BEGIN|END)@@[ \t]*$")

_KERNEL_DECORATORS = ("cute.kernel", "cute.experimental.kernel")
_DEVICE_QUERIES = ("get_device_properties", "get_device_capability")


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted_name(node.value)}.{node.attr}"
    return ""


def _is_cute_kernel(node: ast.AST) -> bool:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    return any(_dotted_name(d.func if isinstance(d, ast.Call) else d) in _KERNEL_DECORATORS for d in node.decorator_list)


def _is_cudnn_name_prefix(statement, kernel_name: str) -> bool:
    if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
        return False
    call = statement.value
    if _dotted_name(call.func) != f"{kernel_name}.set_name_prefix":
        return False
    return len(call.args) == 1 and isinstance(call.args[0], ast.Constant) and call.args[0].value == "cudnn"


def missing_name_prefixes(tree: ast.AST, scope: tuple = ()) -> list:
    """``"<line>:<qualified name>"`` of each kernel not followed by its cuDNN name prefix."""
    missing = []
    for _, value in ast.iter_fields(tree):
        if isinstance(value, list):
            for index, statement in enumerate(value):
                if _is_cute_kernel(statement):
                    following = value[index + 1] if index + 1 < len(value) else None
                    if not _is_cudnn_name_prefix(following, statement.name):
                        missing.append(f"{statement.lineno}:{'.'.join((*scope, statement.name))}")
            children = value
        else:
            children = [value]
        for child in children:
            if isinstance(child, ast.AST):
                child_scope = (*scope, child.name) if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) else scope
                missing.extend(missing_name_prefixes(child, child_scope))
    return missing


def device0_queries(tree: ast.AST, lines: list) -> list:
    """Line numbers of device-property queries that name device 0 literally."""
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, (ast.Attribute, ast.Name)):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        if name not in _DEVICE_QUERIES:
            continue
        args = list(node.args[:1]) + [kw.value for kw in node.keywords if kw.arg == "device"]
        if any(isinstance(a, ast.Constant) and a.value == 0 and not isinstance(a.value, bool) for a in args):
            if DEVICE0_PRAGMA not in lines[node.lineno - 1]:
                hits.append(node.lineno)
    return hits


def binding_oracle_imports(tree: ast.AST) -> list:
    """Line numbers of imports of a test-only binding reference."""
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names = [node.module or ""] + [alias.name for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        if any("binding_reference" in name for name in names):
            hits.append(node.lineno)
    return hits


def inline_ptx_uses(tree: ast.AST) -> list:
    """Line numbers that name ``inline_ptx``."""
    return sorted(
        {
            node.lineno
            for node in ast.walk(tree)
            if (isinstance(node, ast.Name) and node.id == "inline_ptx") or (isinstance(node, ast.Attribute) and node.attr == "inline_ptx")
        }
    )


def two_phase_barrier_errors(tree: ast.AST, barrier: str) -> list:
    """``"<line>:<function>: <reason>"`` for each function that orders its phases without a wait."""
    errors = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        ops = []
        for node in ast.walk(fn):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            on_barrier = bool(node.args) and isinstance(node.args[0], ast.Name) and node.args[0].id == barrier
            if node.func.attr == "mbarrier_arrive" and on_barrier:
                ops.append((node.lineno, "arrive"))
            elif node.func.attr == "mbarrier_wait" and on_barrier:
                phase = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else None
                if phase is None:
                    errors.append(f"{node.lineno}:{fn.name}: the phase of a wait on {barrier} is not a literal")
                ops.append((node.lineno, f"wait {phase}"))
            elif node.func.attr == "dealloc_tmem":
                ops.append((node.lineno, "deallocate"))
        if not any(op != "deallocate" for _, op in ops):
            continue
        seen = []
        for line, op in sorted(ops):
            if op == "arrive" and "arrive" in seen and "wait 0" not in seen:
                errors.append(f"{line}:{fn.name}: second arrive on {barrier} before a phase-0 wait")
            if op == "deallocate" and "wait 1" not in seen:
                errors.append(f"{line}:{fn.name}: deallocate before a phase-1 wait on {barrier}")
            seen.append(op)
    return errors


def sm107_desc_version_errors(tree: ast.AST) -> list:
    return [
        f"{c.lineno}: SmemTile without desc_version=DESC_VERSION"
        for c in ast.walk(tree)
        if isinstance(c, ast.Call)
        and ast.unparse(c.func).split(".")[-1] == "SmemTile"
        and not any(k.arg == "desc_version" and isinstance(k.value, ast.Name) and k.value.id == "DESC_VERSION" for k in c.keywords)
    ]


def sm107_running_max_errors(tree: ast.AST) -> list:
    calls = [c for c in ast.walk(tree) if isinstance(c, ast.Call)]
    sentinel = [c for c in calls if ast.unparse(c.func).split(".")[-1] == "running_max_step_finite_sentinel"]
    exp2 = [c for c in calls if ast.unparse(c.func).split(".")[-1] == "row_max_for_exp2"]
    if not sentinel and not exp2:
        return ["1: the running-max step is neither running_max_step_finite_sentinel nor row_max_for_exp2"]
    return [
        f"{c.lineno}: running_max_step_finite_sentinel needs the raw tile max first and a masked= guard"
        for c in sentinel
        if not (c.args and isinstance(c.args[0], ast.Name) and c.args[0].id in _RAW_TILE_MAX and any(k.arg == "masked" for k in c.keywords))
    ]


def _lru_cache_decorator(decorator: ast.AST) -> tuple[bool, bool]:
    """Return ``(is_lru_cache, is_unbounded)`` for a function decorator AST node."""
    call = decorator if isinstance(decorator, ast.Call) else None
    target = decorator.func if call is not None else decorator
    name = _dotted_name(target)
    if name not in ("lru_cache", "functools.lru_cache"):
        return False, False
    if call is None:
        return True, False
    for kw in call.keywords:
        if kw.arg == "maxsize":
            return True, isinstance(kw.value, ast.Constant) and kw.value.value is None
    if call.args:
        return True, isinstance(call.args[0], ast.Constant) and call.args[0].value is None
    return True, False


def sdpa_fwd_lru_cache_errors(rel: str, tree: ast.AST) -> list:
    """Flag non-allowlisted or unbounded ``@lru_cache`` decorators under ``SDPA_FWD_KERNELS_ROOT``."""
    errors = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            is_lru, is_unbounded = _lru_cache_decorator(dec)
            if not is_lru:
                continue
            if (rel, node.name) not in SDPA_FWD_DEVICE_KEYED_LRU_CACHES:
                errors.append(f"{node.lineno}: {node.name} must not carry @lru_cache; leave reuse and entry recording to compiled_cache (Rule 4)")
            elif is_unbounded:
                errors.append(f"{node.lineno}: {node.name} uses unbounded @lru_cache; keep an explicit bound such as maxsize=128 (Rule 4)")
    return errors


def check_file(path: str, text: str) -> list:
    rel = Path(path).as_posix()
    if rel.startswith("./"):
        rel = rel[2:]
    in_prefix_root = rel.startswith(KERNEL_PREFIX_ROOTS)
    in_device0_root = rel.startswith(DEVICE0_ROOT)
    if not (in_prefix_root or in_device0_root):
        return []
    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as exc:
        return [f"{rel}:{exc.lineno}: cannot parse: {exc.msg}"]
    errors = []
    if in_prefix_root:
        for offender in missing_name_prefixes(tree):
            line, name = offender.split(":", 1)
            errors.append(f'{rel}:{line}: kernel {name} needs {name.rsplit(".", 1)[-1]}.set_name_prefix("cudnn", ...) right after it (Rule 6)')
    if in_device0_root:
        for line in device0_queries(tree, text.splitlines()):
            errors.append(f"{rel}:{line}: device property query names device 0; use the device in scope (or mark the line {DEVICE0_PRAGMA!r})")
    if rel.startswith(DEVICE0_ROOT):
        for line in binding_oracle_imports(tree):
            errors.append(f"{rel}:{line}: production code imports a test-only binding reference")
    if rel.startswith(TILE_LIBRARY_KERNEL_ROOTS):
        for line in inline_ptx_uses(tree):
            errors.append(f"{rel}:{line}: decode-step kernel spells an instruction inline; take it from cudnn.frost.tile_dsl")
    if rel.startswith(SM107_FWD_ROOT):
        errors.extend(f"{rel}:{e}" for e in sm107_desc_version_errors(tree))
        name = rel[len(SM107_FWD_ROOT) :]
        if (name.startswith("prefill_") and "/" not in name) or (name.count("/") == 1 and name.endswith("/kernel.py")):
            errors.extend(f"{rel}:{e}" for e in sm107_running_max_errors(tree))
    if rel.startswith(SDPA_FWD_KERNELS_ROOT):
        errors.extend(f"{rel}:{e}" for e in sdpa_fwd_lru_cache_errors(rel, tree))
    if rel in TWO_PHASE_BARRIERS:
        errors.extend(f"{rel}:{e}" for e in two_phase_barrier_errors(tree, TWO_PHASE_BARRIERS[rel]))
    if rel == SM90_D128_MULTI_Q:
        errors.extend(f"{rel}:{e}" for e in sm90_d128_multi_q_errors(tree))
    return errors


def sm90_d128_multi_q_errors(tree: ast.AST) -> list:
    parents = _parent_map(tree)
    errors = []

    def guards(node):
        return [ast.unparse(a.test) for a in _ancestors(node, parents) if isinstance(a, ast.If)]

    def arg0(call):
        return ast.unparse(call.args[0]) if len(call.args) == 1 and not call.keywords else None

    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    q_releases = [c for c in calls if ast.unparse(c.func) == "bars.mb_tma_q_empty.arrive"]
    if len(q_releases) != 5 or not (
        any("release_q" in g for c in q_releases for g in guards(c))
        and any("o_in_v" in g and "o_in_q" not in g for c in q_releases for g in guards(c))
        and any("o_in_q" in g for c in q_releases for g in guards(c))
    ):
        errors.append(f"1: expected 5 Q EMPTY release sites across separate-O, o_in_v, and o_in_q paths, got {len(q_releases)}")

    for barrier, phase in (("q_full", "q_full_phase"), ("q_empty", "q_empty_phase")):
        fns = [
            fn
            for fn in ast.walk(tree)
            if isinstance(fn, ast.FunctionDef)
            and any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == phase for t in n.targets) for n in ast.walk(fn))
        ]
        waits = [c for fn in fns for c in ast.walk(fn) if isinstance(c, ast.Call) and ast.unparse(c.func) == f"bars.mb_tma_{barrier}.wait"]
        flips = [
            n
            for fn in fns
            for loop in ast.walk(fn)
            if isinstance(loop, ast.While)
            for n in ast.walk(loop)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == phase for t in n.targets)
            and f"next_q_phase({phase})" in ast.unparse(n.value)
        ]
        if len(fns) != 1 or not waits or any(arg0(w) != phase for w in waits) or len(flips) != 1:
            errors.append(f"1: persistent {barrier} waits must pass carried {phase} and flip it once inside the item loop")

    store_waits = [c for c in calls if ast.unparse(c.func) == "tma_store_wait"]
    deferred = [w for w in store_waits if not any("elect_sync" in g or "local_tid == 0" in g for g in guards(w))]
    if not store_waits or any(arg0(w) != "0" for w in store_waits):
        errors.append("1: every tma_store_wait must drain all groups with literal 0")
    if len(deferred) < 3 or any(
        any("row_base" in g or "q_output_limit" in g for g in guards(w)) or not any("WARP_SIZE" in g for g in guards(w)) for w in deferred
    ):
        errors.append("1: deferred tma_store_wait(0) sites must run across warp 0 outside row/elect guards")

    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        fn_calls = [c for c in ast.walk(fn) if isinstance(c, ast.Call)]
        commits = [c for c in fn_calls if ast.unparse(c.func) == "tma_store_commit"]
        if not commits:
            continue
        stages = [c for c in fn_calls if ast.unparse(c.func) in ("store_fragment", "self.store_fp8_fragment")]
        p_waits = [w for w in deferred if fn in _ancestors(w, parents) and any("not self.o_in" in g for g in guards(w))]
        s_waits = [
            w for w in deferred if fn in _ancestors(w, parents) and any("not self.o_in" not in g and ("o_in_q" in g or "o_in_v" in g) for g in guards(w))
        ]
        rel_v = [c for c in fn_calls if ast.unparse(c.func) == "bars.mb_o_empty[o_slot].arrive"]
        rel_q = [
            c for c in fn_calls if ast.unparse(c.func) == "bars.mb_tma_q_empty.arrive" and any("not self.o_in" not in g and "o_in_q" in g for g in guards(c))
        ]
        if not (
            stages
            and p_waits
            and s_waits
            and len(rel_q) == 1
            and len(rel_v) == 1
            and max(w.lineno for w in p_waits) < min(s.lineno for s in stages)
            and max(s.lineno for s in stages) < min(c.lineno for c in commits) < min(w.lineno for w in s_waits) < min(rel_q[0].lineno, rel_v[0].lineno)
        ):
            errors.append(f"{fn.lineno}: epilogue must wait on prior separate-O stores before staging and drain shared O stores before releasing Q/V")
    return errors


def epilogue_region(text: str, name: str) -> str:
    """The dedented text between a template's ``@@EPILOGUE_<name>:BEGIN@@`` / ``END@@`` markers."""
    lines = text.splitlines(keepends=True)
    begin = [i for i, line in enumerate(lines) if (m := _EPILOGUE_MARKER.match(line.rstrip("\n"))) and m.groups() == (name, "BEGIN")]
    end = [i for i, line in enumerate(lines) if (m := _EPILOGUE_MARKER.match(line.rstrip("\n"))) and m.groups() == (name, "END")]
    if len(begin) != 1 or len(end) != 1 or end[0] < begin[0]:
        raise ValueError(f"needs exactly one @@EPILOGUE_{name}:BEGIN@@ ... END@@ pair")
    return textwrap.dedent("".join(lines[begin[0] + 1 : end[0]]))


def base_drain(source: str) -> str:
    """The drain without the cluster-reduction arm and its root-CTA ``write_epilogue`` predicate."""

    class BaseDrain(ast.NodeTransformer):
        def visit_If(self, node):
            if ast.unparse(node.test) == "cutlass.const_expr(cluster_k_reduce)":
                return None
            node = self.generic_visit(node)
            if isinstance(node.test, ast.Name) and node.test.id == "write_epilogue":
                return node.body
            if isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.And):
                node.test.values = [v for v in node.test.values if not (isinstance(v, ast.Name) and v.id == "write_epilogue")]
            return node

    return ast.unparse(BaseDrain().visit(ast.parse(source)))


def epilogue_parity_errors(texts: dict) -> list:
    errors = []
    for region, groups in EPILOGUE_GROUPS.items():
        declared = [name for names in groups.values() for name in names]
        twice = sorted({name for name in declared if declared.count(name) > 1})
        missing, gone = sorted(set(texts) - set(declared)), sorted(set(declared) - set(texts))
        if twice or missing or gone:
            errors.append(f"{region} epilogue groups out of date: in two groups {twice}, undeclared {missing}, not on disk {gone}")
            continue
        for group, names in groups.items():
            if group in _UNCOMPARED_GROUPS:
                continue
            regions = {}
            for name in names:
                try:
                    regions[name] = epilogue_region(texts[name], region)
                except ValueError as exc:
                    errors.append(f"{name}: {exc}")
            if len(regions) != len(names):
                continue
            if region == "DRAIN" and group in _CLUSTER_REDUCE_DRAINS:
                try:
                    regions = {name: base_drain(text) for name, text in regions.items()}
                except SyntaxError as exc:
                    errors.append(f"{group}: a {region} epilogue region does not parse: {exc.msg}")
                    continue
            ref = names[0]
            if not regions[ref].strip():
                errors.append(f"{ref}: empty {region} epilogue region")
            for name in names[1:]:
                if regions[name] != regions[ref]:
                    errors.append(f"{name}: {region} epilogue region differs from {ref} (group {group!r}); keep the group identical")
    return errors


def packed_ldtm_errors(name: str, text: str) -> list:
    lines = text.splitlines()
    guards = ("epi_packed_lanes", "mma_inst_shape_mnk[0] == 64")
    return [
        f"{name}:{i}: SHAPE_16X32BX2 is guarded by neither epi_packed_lanes nor the hardware MMA M (a 2-CTA m=128 tile also has 64 rows per CTA)"
        for i, line in enumerate(lines, 1)
        if "SHAPE_16X32BX2" in line and not any(g in w for w in lines[max(0, i - 3) : i] for g in guards)
    ]


def _moe_pipeline(text: str, swap_ab: bool):
    """Warp-role regions and producer barrier calls of a MoE template's ``_kernel``, with the swap-AB role renames normalized."""
    kernel = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "_kernel")
    token_sf_count = "num_sfb_operands" if swap_ab else "num_sfa_operands"
    for call in ast.walk(kernel):
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "nvvm.mbarrier_init" and ast.unparse(call.args[0]) == "sf_full_mbar_ptr.subview(i)":
            for name in ast.walk(call.args[1]):
                if isinstance(name, ast.Name) and name.id == token_sf_count:
                    name.id = "num_token_sf_operands"
    for mma in (n for n in kernel.body if isinstance(n, ast.If) and ast.unparse(n.test) == "warp_idx == mma_warp_id"):
        first = mma.body[0]
        # The swapped bulk path skips only the register redistribution; normalize exactly that prologue.
        if isinstance(first, ast.If) and ast.unparse(first.test) == "cutlass.const_expr(not moe_combine_swap_bulk_enabled)" and not first.orelse:
            mma.body[:1] = first.body
    regions = [
        ast.dump(n, include_attributes=False)
        for n in kernel.body
        if isinstance(n, ast.If) and ast.unparse(n.test) in ("warp_idx == 0", "warp_idx == mma_warp_id")
    ]
    producer = [n for n in kernel.body if isinstance(n, ast.If) and ast.unparse(n.test) == "warp_idx == tma_warp_id"]
    barriers = [
        ast.dump(c, include_attributes=False)
        for p in producer
        for c in ast.walk(p)
        if isinstance(c, ast.Call) and ast.unparse(c.func).startswith("nvvm.mbarrier_")
    ]
    return regions, barriers


def moe_swap_ab_errors(texts: dict) -> list:
    errors = []
    for stem in ("sm100_moe_grouped_matmul_fwd", "sm100_moe_grouped_block_scale_matmul_fwd"):
        plain, swapped = f"{stem}.py", f"{stem}_swap_ab.py"
        if plain not in texts or swapped not in texts:
            continue
        regions, barriers = _moe_pipeline(texts[plain], False)
        if not regions or not barriers:
            errors.append(f"{plain}: no warp-role regions or producer barriers found")
        elif _moe_pipeline(texts[swapped], True) != (regions, barriers):
            errors.append(f"{swapped}: warp-role regions or producer barriers differ from {plain}")
    return errors


_MAILBOXES = ("sched_empty_mbar_ptr", "sched_bcast_empty_mbar_ptr")
# Acknowledgements per mailbox in each MoE block-scale template; a template not listed here is an error.
MAILBOX_ACKS = {
    "sm100_moe_grouped_block_scale_matmul_fwd.py": {"sched_empty_mbar_ptr": 5, "sched_bcast_empty_mbar_ptr": 1},
    "sm100_moe_grouped_block_scale_matmul_fwd_swap_ab.py": {"sched_empty_mbar_ptr": 5, "sched_bcast_empty_mbar_ptr": 1},
    "sm100_moe_grouped_block_scale_matmul_fwd_gather_mode.py": {"sched_empty_mbar_ptr": 9},
    "sm100_moe_grouped_block_scale_matmul_fwd_gather_mode_swap_ab.py": {"sched_empty_mbar_ptr": 9},
}


def mailbox_release_errors(name: str, text: str, required=None) -> list:
    errors = []
    found = {}
    for call in ast.walk(ast.parse(text)):
        if not isinstance(call, ast.Call) or ast.unparse(call.func) != "nvvm.mbarrier_arrive" or not call.args:
            continue
        mailboxes = {n.id for n in ast.walk(call.args[0]) if isinstance(n, ast.Name)} & set(_MAILBOXES)
        for mailbox in mailboxes:
            found[mailbox] = found.get(mailbox, 0) + 1
        if mailboxes:
            relaxed = next((kw.value for kw in call.keywords if kw.arg == "relaxed"), ast.Constant(False))
            if not (isinstance(relaxed, ast.Constant) and relaxed.value is False):
                errors.append(
                    f"{name}:{call.lineno}: a scheduler-mailbox acknowledgement must release (relaxed=False): empty slots still carry a write-after-read hazard"
                )
    if required is not None and found != required:
        errors.append(f"{name}: scheduler-mailbox acknowledgements per mailbox are {found}, MAILBOX_ACKS declares {required}")
    return errors


_LOOPS = (ast.For, ast.AsyncFor, ast.While)


def _parent_map(tree: ast.AST) -> dict:
    return {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}


def _ancestors(node, parents):
    while node in parents:
        node = parents[node]
        yield node


def _assigned_names(node) -> set:
    targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, (ast.AnnAssign, ast.AugAssign)) else []
    return {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}


def _names(node) -> set:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _top_function(tree: ast.AST, name: str):
    return next((n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name), None)


def _calls(root, suffix):
    return [n for n in ast.walk(root) if isinstance(n, ast.Call) and ast.unparse(n.func).endswith(suffix)]


def descriptor_hoist_errors(name: str, text: str) -> list:
    tree = ast.parse(text)
    parents = _parent_map(tree)
    builds = _calls(tree, "Tcgen05SmemDesc.build")
    if not builds:
        return [f"{name}: a tcgen05 template builds no SMEM descriptor (Tcgen05SmemDesc.build)"]
    errors, roots = [], set()
    for build in builds:
        chain = list(_ancestors(build, parents))
        assignment = next((a for a in chain if isinstance(a, (ast.Assign, ast.AnnAssign))), None)
        targets = _assigned_names(assignment) if assignment is not None else set()
        if any(isinstance(a, _LOOPS) for a in chain):
            errors.append(f"{name}:{build.lineno}: SMEM descriptor built inside a runtime loop; build its root once and advance its address")
        elif not targets or not all("root" in t for t in targets):
            errors.append(f"{name}:{build.lineno}: SMEM descriptor built into {sorted(targets)}, not a *root* name")
        roots |= {t for t in targets if "root" in t}
    advanced = set()
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "advance_start_address":
            if any(isinstance(a, _LOOPS) for a in _ancestors(call, parents)):
                advanced |= _names(call.func.value) & roots
    errors.extend(f"{name}: descriptor root {r} never advances its start address in a runtime loop" for r in sorted(roots - advanced))
    return errors


def swizzle_host_errors(name: str, text: str) -> list:
    tree = ast.parse(text)
    kernel, host = _top_function(tree, "_kernel"), _top_function(tree, "_host")
    if kernel is None:
        return []
    errors = [f"{name}:{c.lineno}: _kernel resolves the L2 swizzle width; resolve it once in _host" for c in _calls(kernel, "_auto_swizzle_w")]
    if _calls(tree, "_l2_swizzle_tile"):
        if "swizzle_w" not in {a.arg for a in kernel.args.args}:
            errors.append(f"{name}: _kernel rasterizes with _l2_swizzle_tile but does not take swizzle_w")
        if host is None or not _calls(host, "_auto_swizzle_w"):
            errors.append(f"{name}: _host does not resolve the L2 swizzle width (_auto_swizzle_w)")
    if "fallback_cluster_shape_mnk" in text:
        for call in _calls(tree, "_l2_swizzle_tile"):
            identity = [kw.value for kw in call.keywords if kw.arg == "identity"]
            if len(identity) != 1 or "tile_swizzle_n" not in _names(identity[0]):
                errors.append(f"{name}:{call.lineno}: mixed-CGA L2 swizzle call needs identity= from the pinned width (tile_swizzle_n)")
    return errors


def l2_helper_errors(name: str, text: str) -> list:
    helper = _top_function(ast.parse(text), "l2_swizzle_tile")
    if helper is None:
        return [f"{name}: l2_swizzle_tile is missing"]
    errors = []
    body = [n for n in helper.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    first = body[0] if body else None
    if not (isinstance(first, ast.If) and ast.unparse(first.test) == "cutlass.const_expr(identity)" and isinstance(first.body[-1], ast.Return)):
        errors.append(f"{name}:{helper.lineno}: l2_swizzle_tile must return first under cutlass.const_expr(identity)")
    parents = _parent_map(helper)
    for op in ast.walk(helper):
        if isinstance(op, ast.BinOp) and isinstance(op.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            if not any(isinstance(a, ast.If) and "swizzle_w" in _names(a.test) for a in _ancestors(op, parents)):
                errors.append(f"{name}:{op.lineno}: l2_swizzle_tile divides outside the swizzle_w != 1 branch")
    return errors


_LIVE_CLUSTER = {"cluster_m", "cluster_n", "cluster_size", "cdim_x", "cdim_y"}


def mixed_cga_errors(name: str, text: str) -> list:
    tree = ast.parse(text)
    errors = []
    guards = [n.test for n in tree.body if isinstance(n, ast.If) and any(isinstance(r, ast.Raise) for r in ast.walk(n))]
    for shape in ("cluster_shape_mnk", "fallback_cluster_shape_mnk"):
        if not any(shape in _names(g) and any(isinstance(b, ast.BinOp) and isinstance(b.op, ast.BitAnd) for b in ast.walk(g)) for g in guards):
            errors.append(f"{name}: no module-level power-of-two guard on {shape}")
    module_names = {t for n in tree.body for t in _assigned_names(n)}
    for fn in (n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        for op in ast.walk(fn):
            if not isinstance(op, ast.BinOp):
                continue
            if isinstance(op.op, (ast.Div, ast.FloorDiv, ast.Mod)) and _names(op.right) & _LIVE_CLUSTER:
                errors.append(f"{name}:{op.lineno}: runtime division by a live cluster dimension in {ast.unparse(op)!r}")
            if isinstance(op.op, ast.RShift):
                shifts = {n for n in _names(op.right) if n.endswith("_shift")}
                if shifts - module_names:
                    errors.append(f"{name}:{op.lineno}: shift by {sorted(shifts - module_names)}, not a module-level host constant")
    return errors


def gemm_template_errors(root: Path) -> list:
    paths = sorted(p for d in GEMM_TEMPLATE_DIRS for p in (root / d).glob("sm*.py"))
    texts = {p.name: p.read_text(encoding="utf-8") for p in paths}
    errors = epilogue_parity_errors(texts)
    helper = root / GEMM_ROOT / "tile_helpers.py"
    errors.extend(l2_helper_errors(helper.as_posix(), helper.read_text(encoding="utf-8")))
    for name, text in texts.items():
        errors.extend(packed_ldtm_errors(name, text))
        if "_moe_" not in name and not name.startswith("sm120_"):  # MoE resolves its per-group raster on device; sm120 is not covered
            errors.extend(swizzle_host_errors(name, text))
        if not name.startswith("sm120_"):
            errors.extend(descriptor_hoist_errors(name, text))
        if "fallback_cluster_shape_mnk" in text:
            errors.extend(mixed_cga_errors(name, text))
        if name.startswith("sm100_moe_grouped_block_scale_matmul_fwd"):
            if name not in MAILBOX_ACKS:
                errors.append(f"{name}: an MoE block-scale template missing from MAILBOX_ACKS")
            errors.extend(mailbox_release_errors(name, text, MAILBOX_ACKS.get(name, {})))
    return errors + moe_swap_ab_errors(texts)


def lean_shortcut_errors(root: Path) -> list:
    lean_dirs = sorted(root.glob("test/python/**/lean"))
    errors = []
    for lean_dir in lean_dirs:
        axioms_path = lean_dir / "Axioms.lean"
        allow_native_decide = set()
        if axioms_path.exists():
            axioms_text = axioms_path.read_text(encoding="utf-8")
            # `Axioms.lean` explicitly enumerates any named theorems allowed to use `native_decide` (`BIK.<name>`).
            allow_native_decide = set(re.findall(r"``(?:[A-Za-z0-9_]+\.)*([A-Za-z0-9_]+)", axioms_text))
        for path in sorted(p for p in lean_dir.rglob("*.lean") if ".lake" not in p.parts):
            if path.name == "Axioms.lean":
                continue
            text = path.read_text(encoding="utf-8")
            text = re.sub(r"/-.*?-/", " ", text, flags=re.DOTALL)
            text = re.sub(r"--[^\n]*", " ", text)
            for m in re.finditer(r"\b(sorry|admit)\b", text):
                errors.append(f"{path.as_posix()}: forbidden Lean proof shortcut {m.group(1)!r}")
            for m in re.finditer(r"\bnative_decide\b", text):
                prefix = text[: m.start()]
                theorems = re.findall(r"\btheorem\s+([A-Za-z0-9_']+)", prefix)
                thm = theorems[-1] if theorems else None
                if thm not in allow_native_decide:
                    errors.append(f"{path.as_posix()}: forbidden Lean proof shortcut 'native_decide' (theorem {thm!r} not allowlisted in Axioms.lean)")
    return errors


def main(argv: list) -> int:
    errors = []
    for path in argv:
        if path.endswith(".py"):
            errors.extend(check_file(path, Path(path).read_text(encoding="utf-8")))
    if any(Path(p).as_posix().removeprefix("./").startswith(GEMM_ROOT) for p in argv):
        errors.extend(gemm_template_errors(Path(".")))
    if any("batch_invariant" in Path(p).as_posix() for p in argv):
        errors.extend(lean_shortcut_errors(Path(".")))
    for error in errors:
        print(error)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
