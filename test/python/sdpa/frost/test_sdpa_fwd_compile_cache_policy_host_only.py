# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SDPA forward kernel compile entry points must delegate reuse to compiled_cache."""

import ast
from pathlib import Path

import cudnn
import pytest

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

# Explicitly device-keyed metadata/SM80 helpers that remain bounded with maxsize=128.
_ALLOWED_DEVICE_KEYED_LRU_CACHES = {
    ("forward_metadata.py", "compile_metadata"),
    ("packed_lse.py", "compile_packed_lse"),
    ("varlen_metadata.py", "compile_metadata"),
    ("sm80/prepared_host.py", "compile_thd_host"),
}


def _lru_cache_call(decorator):
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if isinstance(target, ast.Name) and target.id == "lru_cache":
        return decorator if isinstance(decorator, ast.Call) else None
    if isinstance(target, ast.Attribute) and target.attr == "lru_cache":
        return decorator if isinstance(decorator, ast.Call) else None
    return False


def _is_unbounded_lru_cache(call):
    if call is None:
        return True
    for kw in call.keywords:
        if kw.arg == "maxsize":
            return isinstance(kw.value, ast.Constant) and kw.value.value is None
    if call.args:
        return isinstance(call.args[0], ast.Constant) and call.args[0].value is None
    return False


def test_sdpa_fwd_kernels_have_no_outer_argument_only_lru_cache():
    """No SDPA forward kernel compile function carries an argument-only/unbounded lru_cache."""
    kernels_root = Path(cudnn.__file__).resolve().parent / "sdpa" / "fwd" / "kernels"
    found = {}
    unbounded = []
    for path in sorted(kernels_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(kernels_root).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                call = _lru_cache_call(dec)
                if call is False:
                    continue
                found[(rel, node.name)] = call
                if _is_unbounded_lru_cache(call):
                    unbounded.append(f"{rel}:{node.lineno}:{node.name}")
    assert not unbounded, "unbounded @lru_cache found on SDPA forward kernel helpers:\n" + "\n".join(unbounded)
    assert set(found) == _ALLOWED_DEVICE_KEYED_LRU_CACHES, (
        f"unexpected lru_cache set: extra={sorted(set(found) - _ALLOWED_DEVICE_KEYED_LRU_CACHES)}, "
        f"missing={sorted(_ALLOWED_DEVICE_KEYED_LRU_CACHES - set(found))}"
    )
