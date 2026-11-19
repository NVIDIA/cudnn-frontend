# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plain depthwise convolution using declaration-only CuTe DSL compilation."""

from .engine_base import ConvFamilyEngine
from .depthwise_configs import SELECTOR, require_supported


def compiler_major():
    # The shared version/target gate runs first. This imports compiler metadata,
    # never a kernel; framework/toolkit versions do not identify the DSL flavor.
    from cutlass.base_dsl.version_info import CUDA_VERSION

    return CUDA_VERSION.major


class ConvDepthwiseEngine(ConvFamilyEngine):
    name = "conv_depthwise"
    supported_sms = (100, 103, 107)
    selector = SELECTOR

    def _support(self, graph, device):
        facts = super()._support(graph, device)
        major = compiler_major()
        if major != 13:
            raise NotImplementedError(f"{self.name}: requires the CUDA 13 CuTe DSL compiler; found CUDA {major}")
        try:
            require_supported(facts)
        except ValueError as exc:
            raise NotImplementedError(f"{self.name}: {exc}") from None
        return facts

    def compile(self, facts, config, layout):
        from .depthwise_compiler import compile_depthwise

        return compile_depthwise(facts, config)
