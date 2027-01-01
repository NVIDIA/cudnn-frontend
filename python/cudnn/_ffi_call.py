# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TVM-FFI positional calls and wrapper compatibility for cache export."""

import inspect
from typing import Callable, NamedTuple


class BoundCall(NamedTuple):
    entry: Callable
    owner: object  # Keeps the execution engine or loaded module alive through replay.
    args: tuple


def matches_wrapper(wrapper, parameters, spec):
    """Can the cache recreate the runtime wrapper from this executor spec?"""
    scope = getattr(wrapper, "__globals__", {})
    if "__i_unpack" in scope:
        return False  # The cache format cannot express a dataclass conversion.
    expected = [(n, inspect.Parameter.POSITIONAL_OR_KEYWORD) for n in spec.arg_names]
    expected.extend((n, inspect.Parameter.KEYWORD_ONLY) for n in spec.kwonly_names)
    if expected != [(p.name, p.kind) for p in parameters.values()]:
        return False

    # TVM-FFI substitutes some defaults inside the wrapper body. The executor
    # and wrapper must refer to the same objects, including non-scalar defaults.
    defaults = dict(zip(reversed(spec.arg_names), reversed(spec.arg_defaults)))
    defaults.update(spec.kwonly_defaults)
    for name, param in parameters.items():
        value = param.default
        if "__i_MISSING" in scope and value is scope["__i_MISSING"]:
            value = scope["__i_arg_defaults"][name]
        if value is not defaults.get(name, inspect.Parameter.empty):
            return False
    return True
