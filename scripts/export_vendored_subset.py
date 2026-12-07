#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export a subset of the ``cudnn`` Python package for vendoring into another package.

A project that ships its own copy of this package (for example ``torch._vendor.cudnn_frontend``)
must be able to load it in the same process as a separately installed ``nvidia-cudnn-frontend``.
This tool copies the modules reachable from the requested entry modules and renames, in the copy:

* the package root: import statements and module paths held in strings (``"cudnn.engines.manifest"``);
* the torch operator namespace: ``torch.library.Library("cudnn", ...)``, ``"cudnn::op"`` schema names
  and ``torch.ops.cudnn``;
* the on-disk cache directories (``~/.cache/cudnn_frontend/...``), so neither copy prunes or reads the
  other's entries.

The kernel symbol prefix (``set_name_prefix("cudnn", ...)``) and the environment variables are kept. Any other
string that names the package (``"cudnn"``, or a ``"cudnn.x"`` path that is not a module) fails the export with its
location: a reference the exporter cannot classify would otherwise reach the copy unchanged and point at the
original package.

Which modules are copied: every module imported by an ``import`` statement (at any depth, also inside
functions) of a copied module, transitively, plus the parent packages. A module named only in a string
(the lazy export tables, the engine manifest) is copied only when something imports it; otherwise the
string stays a dangling reference, which the lazy tables and the manifest report as unavailable when
used. ``--follow PACKAGE`` copies every module of a subpackage, with what those import: FROST engines
are named only in the manifest, and their kernels are templates loaded by file path, so neither is
reached by imports. ``--follow cudnn.sdpa`` lets the copy serve FROST SDPA plans wherever the CuTe DSL
runtime is installed. ``--include`` adds modules explicitly.

The native extension (``_compiled_module``) is not built here. Build it with
``CUDNN_FRONTEND_PYTHON_NB_DOMAIN`` set to a domain of your own and pass it with ``--extension``.

Usage::

    export_vendored_subset.py --out DIR --root torch._vendor.cudnn_frontend \\
        --op-namespace torch_vendor_cudnn --cache-name torch_vendor_cudnn_frontend \\
        --entry cudnn.torch [--follow PREFIX ...] [--include MODULE ...] [--extension PATH] [--check]

``--check`` then imports every entry module of the copy in a fresh interpreter (with ``DIR`` on
``sys.path``) and fails if anything imports the original ``cudnn`` package.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

SOURCE_ROOT = "cudnn"
SOURCE_DIR = Path(__file__).resolve().parent.parent / "python" / SOURCE_ROOT
OP_NAMESPACE = "cudnn"
CACHE_NAME = "cudnn_frontend"
DATA_SUFFIXES = (".json", ".yaml", ".yml", ".txt", ".csv")
_KEPT_CALLS = ("set_name_prefix",)  # calls whose "cudnn" argument is not the package (the kernel symbol prefix)
_MODULE_PATH = re.compile(r"^cudnn(\.[A-Za-z_][A-Za-z0-9_]*)+(:[A-Za-z_][A-Za-z0-9_.]*)?$")


def module_file(source_dir: Path, module: str) -> Optional[Path]:
    """The file defining ``module`` (``cudnn.a.b``) under ``source_dir``, or None."""
    parts = module.split(".")
    if parts[0] != SOURCE_ROOT:
        return None
    base = source_dir.joinpath(*parts[1:])
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    py = base.with_suffix(".py")
    return py if py.is_file() and len(parts) > 1 else None


def module_name(source_dir: Path, path: Path) -> str:
    rel = path.relative_to(source_dir).with_suffix("")
    parts = [SOURCE_ROOT, *rel.parts]
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _resolve_relative(module: str, is_package: bool, level: int, name: Optional[str]) -> str:
    base = module.split(".")
    if not is_package:
        base = base[:-1]
    if level > 1:
        base = base[: len(base) - (level - 1)]
    return ".".join(base + ([name] if name else []))


def imported_modules(source_dir: Path, module: str, tree: ast.AST) -> Set[str]:
    """Modules of the package that ``tree`` imports, including ``from X import submodule``."""
    is_package = module_file(source_dir, module).name == "__init__.py"
    found: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names if a.name.split(".")[0] == SOURCE_ROOT)
        elif isinstance(node, ast.ImportFrom):
            target = _resolve_relative(module, is_package, node.level, node.module) if node.level else node.module
            if not target or target.split(".")[0] != SOURCE_ROOT:
                continue
            found.add(target)
            found.update(f"{target}.{a.name}" for a in node.names if module_file(source_dir, f"{target}.{a.name}"))
    return {m for m in found if module_file(source_dir, m)}


def package_modules(source_dir: Path, package: str) -> List[str]:
    """Every module of ``package`` (``cudnn.a``) and its subpackages."""
    init = module_file(source_dir, package)
    if init is None or init.name != "__init__.py":
        raise SystemExit(f"error: --follow {package} is not a package of {source_dir}")
    return sorted(module_name(source_dir, f) for f in init.parent.rglob("*.py") if "__pycache__" not in f.parts)


def closure(source_dir: Path, entries: Iterable[str]) -> Set[str]:
    todo = list(entries)
    seen: Set[str] = set()
    while todo:
        mod = todo.pop()
        if mod in seen:
            continue
        path = module_file(source_dir, mod)
        if path is None:
            if source_dir.joinpath(*mod.split(".")[1:]).is_dir():
                continue  # a namespace package (no __init__.py): its modules are copied, it has no file
            raise SystemExit(f"error: {mod} is not a module of {source_dir}")
        seen.add(mod)
        parts = mod.split(".")
        todo.extend(".".join(parts[:i]) for i in range(1, len(parts)))
        todo.extend(imported_modules(source_dir, mod, ast.parse(path.read_text(), str(path))))
    return seen


@dataclass
class Renames:
    root: str
    op_namespace: str
    cache_name: str
    edits: List[Tuple[int, int, str]] = field(default_factory=list)
    dangling: Set[str] = field(default_factory=set)
    unclassified: List[str] = field(default_factory=list)


def _offsets(source: bytes) -> List[int]:
    starts = [0]
    for line in source.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    return starts


def _span(starts: List[int], node: ast.AST) -> Tuple[int, int]:
    return starts[node.lineno - 1] + node.col_offset, starts[node.end_lineno - 1] + node.end_col_offset


def _new_module(r: Renames, name: str) -> str:
    return r.root + name[len(SOURCE_ROOT) :]


def _rename_string(r: Renames, source_dir: Path, kept: Set[str], value: str, keyword: Optional[str], call: Optional[str]) -> Optional[str]:
    if value.startswith(f"{OP_NAMESPACE}::"):
        return r.op_namespace + value[len(OP_NAMESPACE) :]
    if value == OP_NAMESPACE and call == "Library":
        return r.op_namespace
    if value == SOURCE_ROOT and (keyword == "package" or call == "import_module"):
        return r.root
    if value.startswith(CACHE_NAME) and re.fullmatch(r"[A-Za-z0-9_]+", value):
        return r.cache_name + value[len(CACHE_NAME) :]
    if _MODULE_PATH.match(value):
        mod = value.split(":")[0]
        while mod and not module_file(source_dir, mod):
            mod = mod.rpartition(".")[0]
        if mod:
            if mod not in kept:
                r.dangling.add(mod)
            return _new_module(r, value)
    return None


def rewrite(source_dir: Path, path: Path, kept: Set[str], r: Renames) -> str:
    """The source of ``path`` with the package root, op namespace and cache names renamed."""
    raw = path.read_bytes()
    tree = ast.parse(raw, str(path))
    starts = _offsets(raw)
    edits: List[Tuple[int, int, str]] = []
    parents: Dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def call_context(node: ast.AST) -> Tuple[Optional[str], Optional[str]]:
        parent = parents.get(node)
        if isinstance(parent, ast.keyword):
            return parent.arg, None
        if isinstance(parent, ast.Call) and node in parent.args:
            func = parent.func
            return None, func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        return None, None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] == SOURCE_ROOT for a in node.names):
            names = []
            for a in node.names:
                if a.name.split(".")[0] != SOURCE_ROOT:
                    names.append(a.name + (f" as {a.asname}" if a.asname else ""))
                elif a.asname:
                    names.append(f"{_new_module(r, a.name)} as {a.asname}")
                elif a.name == SOURCE_ROOT:
                    names.append(f"{r.root} as {SOURCE_ROOT}")
                else:  # `import cudnn.a.b` binds `cudnn` and loads cudnn.a.b
                    names += [_new_module(r, a.name), f"{r.root} as {SOURCE_ROOT}"]
            edits.append((*_span(starts, node), "import " + ", ".join(names)))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.split(".")[0] == SOURCE_ROOT:
            begin, end = _span(starts, node)
            text = raw[begin:end].decode()
            new = re.sub(rf"^from\s+{SOURCE_ROOT}\b", f"from {r.root}", text, count=1)
            edits.append((begin, end, new))
        elif isinstance(node, ast.Attribute) and node.attr == OP_NAMESPACE:
            value = node.value
            if isinstance(value, ast.Attribute) and value.attr == "ops" and isinstance(value.value, ast.Name) and value.value.id == "torch":
                begin, end = _span(starts, node)
                edits.append((end - len(OP_NAMESPACE), end, r.op_namespace))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if isinstance(parents.get(node), ast.JoinedStr):
                new = _rename_string(r, source_dir, kept, node.value, None, None) if node.value.startswith((f"{OP_NAMESPACE}::", CACHE_NAME)) else None
                if new is None and node.value.startswith(CACHE_NAME):
                    new = r.cache_name + node.value[len(CACHE_NAME) :]
                if new is not None:
                    begin, end = _span(starts, parents[node])
                    segment = raw[begin:end].decode()
                    edits.append((begin, end, segment.replace(node.value, new, 1)))
                elif parents[node].values[0] is node and re.fullmatch(rf"{SOURCE_ROOT}(\.[A-Za-z_][A-Za-z0-9_]*)*\.?", node.value):
                    r.unclassified.append(f"{path}:{node.lineno}: f-string starting {node.value!r}")
                continue
            keyword, call = call_context(node)
            new = _rename_string(r, source_dir, kept, node.value, keyword, call)
            if new is None and ((node.value == SOURCE_ROOT and call not in _KEPT_CALLS) or _MODULE_PATH.match(node.value)):
                r.unclassified.append(f"{path}:{node.lineno}: {node.value!r}")
            if new is not None:
                begin, end = _span(starts, node)
                literal = raw[begin:end].decode()
                quote = literal[-1]
                if not literal.endswith(quote * 3) and "\\" not in literal and literal.lstrip("rRbBuU")[0] == quote:
                    edits.append((begin, end, literal[: len(literal) - len(node.value) - 1] + new + quote))
                else:
                    raise SystemExit(f"error: {path}:{node.lineno}: cannot rewrite the string literal {literal}")
    out = raw
    for begin, end, new in sorted(set(edits), reverse=True):
        out = out[:begin] + new.encode() + out[end:]
    return out.decode()


def export(args: argparse.Namespace) -> Dict[str, object]:
    source_dir = Path(args.source).resolve()
    followed = [m for package in args.follow for m in package_modules(source_dir, package)]
    modules = closure(source_dir, [*args.entry, *args.include, *followed, SOURCE_ROOT])
    r = Renames(args.root, args.op_namespace, args.cache_name)
    out_dir = Path(args.out).resolve().joinpath(*args.root.split("."))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    packages = set()
    for mod in sorted(modules):
        src = module_file(source_dir, mod)
        dst = out_dir / src.relative_to(source_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(rewrite(source_dir, src, modules, r))
        if src.name == "__init__.py":
            packages.add(src.parent)
    for pkg in packages:
        for data in pkg.iterdir():
            if data.is_file() and data.suffix in DATA_SUFFIXES:
                shutil.copy2(data, out_dir / data.relative_to(source_dir))
    if r.unclassified:
        raise SystemExit("error: strings naming the package that the exporter cannot classify:\n  " + "\n  ".join(r.unclassified))
    # Namespace parents of the root (torch/_vendor/...) are the embedding project's, not created here.
    if args.extension:
        shutil.copy2(args.extension, out_dir / Path(args.extension).name)
    return {
        "root": args.root,
        "modules": len(modules),
        "files": sum(1 for _ in out_dir.rglob("*") if _.is_file()),
        "dangling": sorted(r.dangling),
    }


_CHECK = r"""
import importlib, sys
class _Refuse:
    def find_spec(self, name, path=None, target=None):
        if name == %(source)r or name.startswith(%(source)r + "."):
            raise ImportError("the vendored copy imported the original package: " + name)
sys.meta_path.insert(0, _Refuse())
for entry in %(entries)r:
    importlib.import_module(entry)
print("imported", len([m for m in sys.modules if m == %(root)r or m.startswith(%(root)r + ".")]), "modules")
"""


def check(args: argparse.Namespace) -> None:
    entries = [_new_module(Renames(args.root, "", ""), e) for e in args.entry]
    code = _CHECK % {"source": SOURCE_ROOT, "entries": entries, "root": args.root}
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(args.out).resolve()), os.environ.get("PYTHONPATH", "")]))
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True, help="directory that receives <root as a path>")
    p.add_argument("--root", required=True, help="dotted package name of the copy, e.g. torch._vendor.cudnn_frontend")
    p.add_argument("--op-namespace", required=True, help="torch.library namespace of the copy")
    p.add_argument("--cache-name", required=True, help="replaces 'cudnn_frontend' in on-disk cache directory names")
    p.add_argument("--entry", action="append", required=True, help="module the embedding project imports (repeatable)")
    p.add_argument("--follow", action="append", default=[], help="copy every module of this subpackage, e.g. cudnn.sdpa (repeatable)")
    p.add_argument("--include", action="append", default=[], help="extra module to copy with its imports (repeatable)")
    p.add_argument("--extension", help="a _compiled_module built with CUDNN_FRONTEND_PYTHON_NB_DOMAIN set")
    p.add_argument("--source", default=str(SOURCE_DIR), help=argparse.SUPPRESS)
    p.add_argument("--check", action="store_true", help="import the entries of the copy in a fresh interpreter")
    args = p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*", args.root) or args.root == SOURCE_ROOT:
        p.error("--root must be a dotted module name other than 'cudnn'")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.op_namespace) or args.op_namespace == OP_NAMESPACE:
        p.error("--op-namespace must be an identifier other than 'cudnn'")
    if not re.fullmatch(r"[A-Za-z0-9_]+", args.cache_name) or args.cache_name == CACHE_NAME:
        p.error("--cache-name must be a directory name other than 'cudnn_frontend'")
    if any(f != SOURCE_ROOT and not f.startswith(SOURCE_ROOT + ".") for f in args.follow):
        p.error("--follow takes a subpackage of 'cudnn', e.g. cudnn.sdpa")
    report = export(args)
    print(json.dumps(report, indent=2))
    if args.check:
        check(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
