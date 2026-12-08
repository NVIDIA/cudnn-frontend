# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Memoize CuTe callables for the device selected by the public entry point."""

from functools import cache, wraps

import torch

from cudnn.frost.compiled_cache import compile_cached as compile_cached
from cudnn.quantize.batch_invariant.blocks import compile_options as compile_options
from cudnn.quantize.batch_invariant.layout import sanitize_symbol_name as sanitize_symbol_name

__all__ = ["compile_cached", "compile_options", "device_cache", "sanitize_symbol_name"]


def device_cache(fn):
    @cache
    def build(ordinal, *args, **kwargs):
        return fn(*args, **kwargs)

    @wraps(fn)
    def cached(*args, **kwargs):
        return build(torch.cuda.current_device(), *args, **kwargs)

    return cached
