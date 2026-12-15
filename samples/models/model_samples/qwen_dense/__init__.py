# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The dense Qwen 3.5-architecture family: ``QwenDense`` (geometry, layer order, load, step and prompt pass) and its provider
tables; ``PromptPass``, the prompt pass of a model as a plan resolves it; ``QwenDenseDrafter``, the loader of a
checkpoint's drafter and its draft pass on reference blocks; ``wiring``, the block calls of every pass in order."""

from .drafter import QwenDenseDrafter
from .model import Geometry, PromptPass, QwenDense

__all__ = ["Geometry", "PromptPass", "QwenDense", "QwenDenseDrafter"]
