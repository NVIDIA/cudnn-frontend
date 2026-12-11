# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Detect offline compiler probes during pytest collection without executing test code."""

import ast
import inspect
from functools import lru_cache
from pathlib import Path
import textwrap

import pytest

_TEST_ROOT = str(Path(__file__).resolve().parent) + "/"
_PROBES = {
    "run_sass_probe",
    "nvdisasm_candidates",
    "_nvdisasm_candidates",
    "_nvdisasm_for_sm107",
    "_disassemblers",
    "kernel_sass",
    "ptx_entry",
    "ptx_kernel_md5s",
    "assert_release_dependence",
}
_LAUNCH = {"launch", "execute", "replay", "cuLaunchKernel", "cuLaunchKernelEx", "cudaLaunchKernel", "cudaLaunchKernelEx"}


@lru_cache(maxsize=8)
def _definitions(filename):
    tree = ast.parse(Path(filename).read_bytes(), filename)
    return {
        min([node.lineno, *(dec.lineno for dec in node.decorator_list)]): node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _calls(statements):
    """A nested kernel declaration describes device code and does not launch it."""
    pending = list(statements)
    # Helpers may return a launch closure that the caller invokes (often as part of a tuple).
    reachable = {
        part.id for stmt in statements for expr in ast.walk(stmt) if isinstance(expr, ast.Return) for part in ast.walk(expr) if isinstance(part, ast.Name)
    }
    reachable.update(_name(expr.func) for stmt in statements for expr in ast.walk(stmt) if isinstance(expr, ast.Call))
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in reachable and not any(_name(d) in {"jit", "kernel"} for d in node.decorator_list):
                pending.extend(node.body)
            continue
        if isinstance(node, (ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Call):
            yield node
        pending.extend(ast.iter_child_nodes(node))


def _name(expr):
    return expr.id if isinstance(expr, ast.Name) else expr.attr if isinstance(expr, ast.Attribute) else ""


def _cuda_fill(call):
    return _name(call.func) in {"zeros", "ones", "full", "rand", "randn", "arange"} and any(
        arg.arg == "device" and isinstance(arg.value, ast.Constant) and str(arg.value.value).startswith("cuda") for arg in call.keywords
    )


@lru_cache(maxsize=None)
def _direct_operations(fn):
    code = fn.__code__
    node = _definitions(code.co_filename).get(code.co_firstlineno)
    if node is None:
        return set(), False, ()
    probes, launches, helpers = set(), False, []
    # A direct call of the callable returned by cute.compile is a device launch.
    compiled = {
        target.id
        for stmt in ast.walk(node)
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call) and _name(stmt.value.func) in {"compile", "_compile"}
        for target in stmt.targets
        if isinstance(target, ast.Name)
    }
    aliases = {a.asname: a.name for stmt in ast.walk(node) if isinstance(stmt, ast.ImportFrom) for a in stmt.names if a.asname}
    for call in _calls(node.body):
        name = _name(call.func)
        name = aliases.get(name, name)
        if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
            module = fn.__globals__.get(call.func.value.id)
            value = vars(module).get(name) if inspect.ismodule(module) else None
        else:
            value = fn.__globals__.get(name)
        if inspect.isfunction(value):
            helper = inspect.unwrap(value)
            if inspect.isfunction(helper) and helper.__code__.co_filename.startswith(_TEST_ROOT):
                helpers.append(helper)
                name = helper.__name__
        if name in _PROBES or (name == "compile" and isinstance(call.func, ast.Attribute) and _name(call.func.value) == "cute"):
            probes.add(name)
        launches |= (
            name in _LAUNCH
            or name in compiled
            or name == "compiled"
            or _cuda_fill(call)
            or (isinstance(call.func, ast.Call) and _name(call.func.func) == "compile")
        )
    # Some probes build real CUDA input tensors in a child Python interpreter.
    if "subprocess" in code.co_names:
        for value in code.co_consts:
            if isinstance(value, str) and "device=" in value and "cuda" in value:
                try:
                    child = ast.parse(textwrap.dedent(value))
                except SyntaxError:
                    continue
                launches |= any(_cuda_fill(call) or _name(call.func) in _LAUNCH for call in _calls(child.body))
    return probes, launches, helpers


@lru_cache(maxsize=None)
def _may_probe(fn):
    # Most tests do not inspect generated code. Avoid parsing their modules during collection.
    todo, seen = [fn], set()
    while todo:
        fn = inspect.unwrap(todo.pop())
        if not inspect.isfunction(fn) or fn in seen or not fn.__code__.co_filename.startswith(_TEST_ROOT):
            continue
        seen.add(fn)
        names = fn.__code__.co_names + fn.__code__.co_freevars
        if fn.__name__ in _PROBES or not _PROBES.isdisjoint(names) or ("cute" in names and "compile" in names):
            return True
        for name in names:
            value = fn.__globals__.get(name)
            if inspect.isfunction(value):
                todo.append(value)
            elif inspect.ismodule(value) and str(vars(value).get("__file__", "")).startswith(_TEST_ROOT):
                todo.extend(obj for key in names if inspect.isfunction(obj := vars(value).get(key)))
    return False


@lru_cache(maxsize=None)
def _offline_probes(functions):
    if not any(_may_probe(fn) for fn in functions):
        return ()
    pending = list(functions)
    seen, probes = set(), set()
    while pending:
        fn = inspect.unwrap(pending.pop())
        if not inspect.isfunction(fn) or fn in seen or not fn.__code__.co_filename.startswith(_TEST_ROOT):
            continue
        seen.add(fn)
        found, launches, helpers = _direct_operations(fn)
        if launches:
            return ()
        probes.update(found)
        pending.extend(helpers)
    return tuple(sorted(probes))


def _fixtures(item):
    info = item._fixtureinfo
    pending = list(info.argnames)
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        defs = info.name2fixturedefs.get(name)
        if defs:
            fixture = defs[-1]
            yield fixture.func
            pending.extend(fixture.argnames)


def require_host_only_markers(items):
    missing = {}
    for item in items:
        if isinstance(item, pytest.Function) and item.get_closest_marker("host_only") is None:
            functions = (item.function, *_fixtures(item))
            probes = _offline_probes(functions)
            if probes:
                missing.setdefault(functions, f"{item.nodeid} ({', '.join(probes)})")
    if missing:
        raise pytest.UsageError("Compile/disassembly tests require @pytest.mark.host_only(owner_cc):\n  " + "\n  ".join(missing.values()))
