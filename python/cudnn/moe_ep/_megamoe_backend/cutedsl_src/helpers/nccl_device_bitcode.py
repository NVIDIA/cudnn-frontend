# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Inline-friendly NCCL device bitcode for register-specialized kernels.

IR transformation adapted from FlashInfer commit
fa9dde96e0ecf668d2222c8f7765744ac184728e (BSD-3-Clause):
https://github.com/flashinfer-ai/flashinfer/commit/fa9dde96e0ecf668d2222c8f7765744ac184728e
See THIRD_PARTY_LICENSES.txt in the frontend repository.

The upstream performance observation is on Hopper. Blackwell code generation
and performance must be checked independently. Valid assert failures still trap,
but their device diagnostic message is lost when __assertfail is inlined.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
from typing import Dict, List, Tuple
from pathlib import Path
import json
import threading
import warnings

# Bump when the rewrite changes so cached copies are regenerated.
_REWRITE_VERSION = 3

_INTRINSIC = re.compile(r"^@llvm\.")


def _split_top_level(s: str) -> List[str]:
    """Split ``s`` on commas that are not nested in (), [], {} or <>."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
            continue
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def _literal_struct(name: str, types: Dict[str, str]) -> str:
    """Expand a named struct type into the literal struct the DSL passes."""
    body = types[name].strip()
    packed = body.startswith("<{") and body.endswith("}>")
    if not packed and not (body.startswith("{") and body.endswith("}")):
        raise ValueError(f"unsupported NCCL struct type: {name}: {body}")
    fields = _split_top_level(body[2:-2] if packed else body[1:-1])

    def expand(t: str) -> str:
        t = t.strip()
        if t in types:
            return _literal_struct(t, types)
        m = re.fullmatch(r"\[(\d+) x (.+)\]", t)
        if m:
            return f"[{m.group(1)} x {expand(m.group(2))}]"
        return t

    return ("<{ " if packed else "{ ") + ", ".join(expand(f) for f in fields) + (" }>" if packed else " }")


def _rewrite(txt: str) -> str:
    """Rewrite textual LLVM IR of ``libnccl_device.bc`` (see module docstring)."""
    types = {
        m.group(1): m.group(2)
        for m in re.finditer(r"^(%[\w.\"$:]+) = type (\{.*\}|<\{.*\}>)$", txt, re.M)
    }
    groups = {
        int(m.group(1)): m.group(2)
        for m in re.finditer(r"^attributes #(\d+) = \{ (.*) \}$", txt, re.M)
    }
    nxt = max(groups) + 1

    def new_group(attrs: str) -> int:
        nonlocal nxt
        groups[nxt] = attrs
        nxt += 1
        return nxt - 1

    # 1. Every definition always inlines.
    inline_of: Dict[int, int] = {}

    def to_inline(gid: int) -> int:
        if gid not in inline_of:
            keep = [
                a
                for a in groups[gid].split()
                if a not in ("noinline", "optnone", "inlinehint", "alwaysinline")
            ]
            inline_of[gid] = new_group(" ".join(["alwaysinline"] + keep))
        return inline_of[gid]

    def fix_define(m: "re.Match[str]") -> str:
        line = m.group(0)
        g = re.search(r"#(\d+)(?=[^#]*\{$)", line)
        if not g:
            return line
        return line[: g.start(1)] + str(to_inline(int(g.group(1)))) + line[g.end(1) :]

    txt = re.sub(r"^define [^\n]*\{$", fix_define, txt, flags=re.M)

    # 2. By-value wrappers for the C entry points taking byval structs.
    wrap_group = new_group("alwaysinline convergent nounwind")
    wrappers = []
    for m in list(
        re.finditer(
            r"^define dso_local ([^@\n]*?) ?@([A-Za-z]\w*)\((.*)\) [^\n]*\{$", txt, re.M
        )
    ):
        ret, name, sig = m.group(1).split()[-1], m.group(2), m.group(3)
        params = _split_top_level(sig)
        if not any("byval(" in p for p in params):
            continue
        w_params, body, args = [], [], []
        for i, p in enumerate(params):
            ty = p.split()[0]
            bv = re.search(r"byval\((%[\w.\"$:]+)\)", p)
            if bv:
                lit = _literal_struct(bv.group(1), types)
                w_params.append(f"{lit} %p{i}")
                body.append(f"  %m{i} = alloca {bv.group(1)}, align 8")
                body.append(f"  store {lit} %p{i}, ptr %m{i}, align 4")
                args.append(f"ptr byval({bv.group(1)}) %m{i}")
            else:
                ext = (
                    " zeroext"
                    if "zeroext" in p.split()
                    else (" signext" if "signext" in p.split() else "")
                )
                w_params.append(f"{ty} %p{i}")
                args.append(f"{ty}{ext} %p{i}")
        call = f"call {ret} @{name}.impl({', '.join(args)})"
        tail = (
            f"  %r = {call}\n  ret {ret} %r"
            if ret != "void"
            else f"  {call}\n  ret void"
        )
        wrappers.append(
            f"define dso_local {ret} @{name}({', '.join(w_params)}) #{wrap_group} {{\n"
            + "\n".join(body)
            + f"\n{tail}\n}}\n"
        )
        txt = re.sub(r"@" + name + r"(?![\w.])", f"@{name}.impl", txt)
        txt = re.sub(
            r"^define dso_local (?=[^@\n]*@" + re.escape(name) + r"\.impl\()",
            "define internal ",
            txt,
            count=1,
            flags=re.M,
        )

    # 3. Indirect calls -> compare-and-direct-call chains over the functions
    # whose address is taken (the ncclCoopAny vtables).
    taken = set(
        re.findall(r"ptr (@[\w.$]+)", "\n".join(re.findall(r"^@.*$", txt, re.M)))
    )
    sig_of: Dict[str, Tuple[str, Tuple[str, ...]]] = {}
    for m in re.finditer(
        r"^define [^@\n]*?(\S+) (@[\w.$]+)\((.*)\)[^\n]*\{$", txt, re.M
    ):
        if m.group(2) in taken:
            sig_of[m.group(2)] = (
                m.group(1),
                tuple(p.split()[0] for p in _split_top_level(m.group(3))),
            )
    conv = new_group("convergent nounwind")
    disp = new_group("alwaysinline convergent nounwind")
    dispatchers: Dict[Tuple[str, Tuple[str, ...]], str] = {}

    def dispatcher(ret: str, ptys: Tuple[str, ...]) -> str:
        key = (ret, ptys)
        if key in dispatchers:
            return dispatchers[key]
        cands = sorted(f for f, s in sig_of.items() if s == key)
        if not cands:
            raise RuntimeError(
                f"indirect call {ret}({', '.join(ptys)}) has no candidate target"
            )
        name = f"@nccl.dispatch.{len(dispatchers)}"
        dispatchers[key] = name
        formals = ", ".join(f"{t} %a{i}" for i, t in enumerate(ptys))
        actuals = ", ".join(f"{t} %a{i}" for i, t in enumerate(ptys))
        lines = [
            f"define internal {ret} {name}(ptr %f, {formals}) #{disp} {{",
            "entry:",
        ]
        for i, fn in enumerate(cands):
            lines += [
                f"  %e{i} = icmp eq ptr %f, {fn}",
                f"  br i1 %e{i}, label %c{i}, label %n{i}",
                f"c{i}:",
            ]
            if ret == "void":
                lines += [f"  call void {fn}({actuals}) #{conv}", "  ret void"]
            else:
                lines += [
                    f"  %r{i} = call {ret} {fn}({actuals}) #{conv}",
                    f"  ret {ret} %r{i}",
                ]
            lines.append(f"n{i}:")
        lines += ["  call void @llvm.trap()", "  unreachable", "}"]
        wrappers.append("\n".join(lines) + "\n")
        return name

    def fix_indirect(m: "re.Match[str]") -> str:
        ret, callee, args = m.group(1), m.group(2), _split_top_level(m.group(3))
        ptys = tuple(a.split()[0] for a in args)
        actual = ", ".join(
            f"{t} {a.split()[-1]}" for t, a in zip(ptys, args, strict=True)
        )
        return f"call {ret} {dispatcher(ret, ptys)}(ptr {callee}, {actual})"

    txt = re.sub(
        r"call (?:noundef |signext |zeroext )*(void|i\d+|ptr|float|double) (%[\w.]+)"
        r"\(((?:[^()\n]|\([^()\n]*\))*)\)",
        fix_indirect,
        txt,
    )
    left = re.findall(r"call [^@\n]*?%[\w.]+\(", txt)
    if left:
        raise RuntimeError(f"{len(left)} indirect calls left, e.g. {left[0]!r}")

    # 4. External declarations: only __assertfail may remain; give it a trap body.
    externs = [
        m.group(1)
        for m in re.finditer(r"^declare [^@\n]*(@[\w.$]+)\(", txt, re.M)
        if not _INTRINSIC.match(m.group(1))
    ]
    for ext in externs:
        if ext != "@__assertfail":
            raise RuntimeError(f"unexpected external function {ext} in NCCL bitcode")
        m = re.search(r"^declare [^\n]*@__assertfail\(([^)]*)\)[^\n]*$", txt, re.M)
        formals = ", ".join(
            f"{p.split()[0]} %a{i}" for i, p in enumerate(_split_top_level(m.group(1)))
        )
        trap = new_group("alwaysinline cold noreturn nounwind")
        txt = (
            txt[: m.start()]
            + f"define internal void @__assertfail({formals}) #{trap} {{\n"
            "  call void @llvm.trap()\n  unreachable\n}\n" + txt[m.end() :]
        )
    if "declare void @llvm.trap()" not in txt:
        txt += "\ndeclare void @llvm.trap() cold noreturn nounwind\n"

    txt = re.sub(r"^attributes #\d+ = \{ .* \}\n?", "", txt, flags=re.M)
    txt += "\n" + "\n".join(wrappers)
    txt += (
        "\n"
        + "\n".join(f"attributes #{k} = {{ {v} }}" for k, v in sorted(groups.items()))
        + "\n"
    )
    # 5. The comparison dispatchers above must not keep function addresses
    # alive. On Blackwell, even a call-free PTX module with those addresses
    # enters ptxas C7504 ABI compatibility mode and loses register reallocation.
    # These are private vtable slots: use one non-null identity per callback,
    # preserving equality and direct-call selection without exposing callable
    # addresses. Every consumer of these slots was devirtualized above.
    for index, fn in enumerate(sorted(sig_of), 1):
        identity = f"inttoptr (i64 {0x4e43434c00000000 + index} to ptr)"
        symbol = re.escape(fn) + r"(?![\w.$])"
        txt = re.sub(r"ptr " + symbol, "ptr " + identity, txt)
        txt = re.sub(r"(icmp (?:eq|ne) ptr [^\n]*?, )" + symbol,
                     lambda m: m.group(1) + identity, txt)
        for line in txt.splitlines():
            if re.search(symbol, line) and not (line.startswith("define ") or
                    re.search(r"\bcall\b[^@]*" + symbol + r"\(", line)):
                raise RuntimeError(f"unsupported callback address escape: {line}")
        def internalize(m):
            line = re.sub(r"^define (?:(?:linkonce_odr|weak_odr|linkonce|weak|dso_local|"
                          r"dso_preemptable|available_externally|internal|private)\s+)*",
                          "define internal ", m.group(0))
            return re.sub(r"\s+comdat(?:\([^)]*\))?", "", line)
        txt = re.sub(r"^define [^\n]*" + symbol + r"\([^\n]*\{$",
                     internalize, txt, flags=re.M)
    return txt


def rewrite_nccl_device_bitcode(data: bytes) -> bytes:
    """Return the inline-friendly rewrite of ``libnccl_device.bc`` bytes."""
    import llvmlite.binding as llvm

    mod = llvm.parse_assembly(_rewrite(str(llvm.parse_bitcode(data))))
    mod.verify()
    return mod.as_bitcode()


_LOCK = threading.RLock()
_STATE = None


def _validate_prepared(path, source_sha256):
    path = Path(path)
    info = json.loads(path.with_suffix('.json').read_text())
    if info.get('rewrite_version') != _REWRITE_VERSION or info.get('source_sha256') != source_sha256:
        raise ValueError('prepared NCCL bitcode does not match this source/rewrite version')
    if not 20 <= info['writer_llvm'][0] <= 23:
        raise ValueError('prepared NCCL bitcode requires an unsupported LLVM reader')
    if hashlib.sha256(path.read_bytes()).hexdigest() != info['sha256']:
        raise ValueError('prepared NCCL bitcode checksum mismatch')
    return dict(info, path=str(path.resolve()))


def prepare_inline_bitcode(source, cache_dir=None):
    """Build a private copy; never modify the NCCL installation.

    A prebuilt copy can be shared with GPU workers that do not have llvmlite.
    Its sidecar is checked against the installed input and output byte hashes.
    """
    source = Path(source)
    data = source.read_bytes()
    source_hash = hashlib.sha256(data).hexdigest()
    prebuilt = os.environ.get('MEGAMOE_NCCL_INLINE_BITCODE_PATH')
    if prebuilt:
        return _validate_prepared(prebuilt, source_hash)
    try:
        import llvmlite.binding as llvm
    except ImportError as exc:
        raise RuntimeError('NCCL inlining needs llvmlite (LLVM 20–23), or a validated '
                           'MEGAMOE_NCCL_INLINE_BITCODE_PATH prepared with this module; '
                           'MEGAMOE_NCCL_INLINE_BITCODE=0 explicitly selects stock bitcode') from exc
    writer = tuple(llvm.llvm_version_info)
    if not 20 <= writer[0] <= 23:
        raise RuntimeError(f'unsupported llvmlite LLVM writer: {writer}; expected 20–23')
    key = hashlib.sha256(data + f'v{_REWRITE_VERSION}-llvm{writer}'.encode()).hexdigest()
    directory = Path(cache_dir or os.environ.get('MEGAMOE_NCCL_BITCODE_CACHE') or
                     Path(os.environ.get('XDG_CACHE_HOME', tempfile.gettempdir())) /
                     f'megamoe-nccl-bitcode-{os.getuid()}')
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'libnccl_device_inline_{key}.bc'
    # Serialize the pair of atomic writes across the torchrun workers.
    import fcntl
    with (directory / (key + '.lock')).open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists() and path.with_suffix('.json').exists():
            return _validate_prepared(path, source_hash)
        output = rewrite_nccl_device_bitcode(data)
        info = dict(rewrite_version=_REWRITE_VERSION, source_sha256=source_hash,
                    sha256=hashlib.sha256(output).hexdigest(), writer_llvm=list(writer))
        for target, payload in ((path, output), (path.with_suffix('.json'),
                                (json.dumps(info, indent=2) + '\n').encode())):
            fd, temporary = tempfile.mkstemp(dir=directory, prefix='.nccl-inline-')
            try:
                with os.fdopen(fd, 'wb') as handle:
                    handle.write(payload)
                os.chmod(temporary, 0o644)
                os.replace(temporary, target)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
    return dict(info, path=str(path.resolve()))


class _BitcodeRollbackError(RuntimeError):
    """The original linkage could not be restored; stock fallback is unsafe."""


def _redirect_sources(bindings, replacement, modules):
    """Redirect externs and already materialized FFIs together, or roll back."""
    previous = bindings._BC
    changes = []
    seen = set()
    count = 0
    for name, module in list(modules.items()):
        if not name.startswith('nccl.core.device.cute') or module is None:
            continue
        for obj in list(vars(module).values()):
            if id(obj) in seen or getattr(obj, 'source', None) is not previous:
                continue
            seen.add(id(obj)); count += 1
            changes.append((obj, previous))
            for ffi in getattr(obj, 'ffis', {}).values():
                if id(ffi) in seen:
                    continue
                if getattr(ffi, 'source', None) is not previous:
                    raise RuntimeError('nccl4py cached FFI references another bitcode source')
                seen.add(id(ffi)); changes.append((ffi, previous))
    if not count:
        raise RuntimeError('no nccl4py extern references the expected device bitcode')
    applied = []
    try:
        for obj, old in changes:
            applied.append((obj, old))
            obj.source = replacement
        bindings._BC = replacement
    except Exception as exc:
        rollback_errors = []
        for obj, old in reversed(applied):
            try:
                if obj.source is not old:
                    obj.source = old
            except Exception as rollback_error:
                rollback_errors.append(rollback_error)
        try:
            if bindings._BC is not previous:
                bindings._BC = previous
        except Exception as rollback_error:
            rollback_errors.append(rollback_error)
        if rollback_errors:
            raise _BitcodeRollbackError('could not restore original NCCL device linkage') from exc
        raise
    return count


def use_inline_nccl_device_bitcode(*, mode=None):
    """Select process-wide GIN linkage before tracing the first GIN kernel.

    Default attempts inline. Missing dependencies or rewrite/redirect failures
    warn and fall back to stock. Returned mode/hashes describe actual linkage.
    Use MEGAMOE_NCCL_INLINE_BITCODE=0 for a separate-process stock control.
    An explicit mode selects the implementation contract before the first trace.
    """
    global _STATE
    if mode not in (None, 'stock', 'inline'):
        raise ValueError('NCCL bitcode mode must be stock or inline')
    flag = ('1' if mode == 'inline' else '0') if mode is not None else os.environ.get('MEGAMOE_NCCL_INLINE_BITCODE', '1')
    if flag not in ('0', '1'):
        raise ValueError('MEGAMOE_NCCL_INLINE_BITCODE must be 0 or 1')
    mode = 'inline' if flag == '1' else 'stock'
    with _LOCK:
        if _STATE is not None:
            if _STATE['requested_mode'] != mode:
                raise RuntimeError('NCCL bitcode mode is process-wide; use a fresh process to change it')
            return dict(_STATE)
        from nccl.core.device.cute import _bindings
        source = Path(_bindings._BC.path)
        original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        result = dict(mode='stock', requested_mode=mode, source_sha256=original_hash,
                      sha256=original_hash, path=str(source.resolve()), patched_externs=0)
        if mode == 'inline':
            try:
                from cutlass.cute import BitCode
                prepared = prepare_inline_bitcode(source)
                count = _redirect_sources(_bindings, BitCode(prepared['path']), sys.modules)
                result = dict(prepared, mode='inline', requested_mode=mode, patched_externs=count)
            except _BitcodeRollbackError:
                raise
            except Exception as exc:
                result['fallback_reason'] = f'{type(exc).__name__}: {exc}'
                warnings.warn(
                    'Could not inline NCCL device bitcode (' + result['fallback_reason']
                    + '); using stock bitcode. Install the nccl-inline extra or provide '
                    'MEGAMOE_NCCL_INLINE_BITCODE_PATH to enable inlining.',
                    RuntimeWarning, stacklevel=2)
        _STATE = result
        return dict(result)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare_inline_bitcode(args.source, args.cache_dir), indent=2))
