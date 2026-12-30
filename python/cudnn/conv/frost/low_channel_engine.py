# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Low-channel convolution and FP32 bias/ReLU epilogues using CuTe DSL."""

from .engine_base import ConvFamilyEngine
from .low_channel_configs import SELECTOR, require_supported

DSL_COMPILER_FLOORS = {(10, 7): (13, 4)}


def dsl_compiler_version():
    # The shared version/target gate runs first. This imports compiler metadata,
    # never a kernel; framework/toolkit versions do not identify the DSL flavor.
    from cutlass.base_dsl.version_info import CUDA_VERSION

    return (int(CUDA_VERSION.major), int(CUDA_VERSION.minor))


def dsl_compiler_error(device_cc):
    compiler = dsl_compiler_version()
    floor = DSL_COMPILER_FLOORS.get(tuple(device_cc), (13, 0))
    if compiler[0] == 13 and compiler >= floor:
        return None
    return (
        f"conv_low_channel on compute capability {device_cc[0]}.{device_cc[1]} requires the CUDA 13 CuTe DSL compiler "
        f"at version {floor[0]}.{floor[1]} or newer; found CUDA {compiler[0]}.{compiler[1]}"
    )


class ConvLowChannelEngine(ConvFamilyEngine):
    name = "conv_low_channel"
    supported_sms = (100, 103, 107)
    selector = SELECTOR

    def _support(self, graph, device):
        facts = super()._support(graph, device)
        error = dsl_compiler_error(facts.device_cc)
        if error:
            raise NotImplementedError(error)
        try:
            require_supported(facts)
        except ValueError as exc:
            raise NotImplementedError(f"{self.name}: {exc}") from None
        return facts

    def compile(self, facts, config, layout):
        from .low_channel_compiler import compile_low_channel

        return compile_low_channel(facts, config)
