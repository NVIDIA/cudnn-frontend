# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The dense Qwen 3.5-architecture family: ``QwenDense`` (geometry, layer order, load and step) and its provider table;
``QwenDenseDrafter``, the loader of a checkpoint's drafter and its draft pass, run through the blocks of a plan;
``wiring``, the block calls of every pass in order."""

from .drafter import QwenDenseDrafter
from .model import Geometry, QwenDense

__all__ = ["Geometry", "QwenDense", "QwenDenseDrafter"]
