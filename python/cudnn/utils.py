# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Weight initialization utilities. Importing this module needs no tensor framework."""

__all__ = ["oblivious_uniform"]


def __getattr__(name: str):
    if name == "oblivious_uniform":
        from .oblivious_uniform.api import oblivious_uniform

        globals()[name] = oblivious_uniform
        return oblivious_uniform
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
