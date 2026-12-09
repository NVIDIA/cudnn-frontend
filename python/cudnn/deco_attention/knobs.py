# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Switch set the DeCo kernel template is rendered with.

The kernel, its config factory and the launcher read the active set while a template is loaded; ``use`` scopes it.
Every switch is performance-only: all sets compute the same function. The per-architecture defaults are the fastest
sets measured against the TensorRT-LLM DeCo kernel; switches measured slower stay in the template, off.
``CUDNN_DECO_KNOBS`` (a comma-separated set) replaces the default, for experiments only.
"""

import contextlib
import os
import threading

DEFAULTS = {
    (10, 0): "cga1,onessum,pv144,land100,ldtmspin,ldearly,landab,relld,relearly,allarr,sw128,mc2,mcfwd,ones4k,onearr,"
    "pvtry,sstry,pftry,kvtry,fmx,nclamp,s1,voteu,sowait",
    (10, 3): "cga1,onessum,k96,pv144,ldtmspin,ldearly,landab,relld,ones4k,mc2,mcfwd,onearr,sowait,ptail,qkpre",
}

_LOCK = threading.RLock()
_ACTIVE = ""


def for_capability(cc) -> str:
    override = os.environ.get("CUDNN_DECO_KNOBS")
    return DEFAULTS[tuple(cc)] if override is None else override


def active() -> str:
    return _ACTIVE


def has(name: str) -> bool:
    return name in _ACTIVE.split(",")


@contextlib.contextmanager
def use(ko: str):
    """Make ``ko`` the active set for the duration (template loads are serialized under it)."""
    global _ACTIVE
    with _LOCK:
        prev, _ACTIVE = _ACTIVE, ko
        try:
            yield
        finally:
            _ACTIVE = prev
