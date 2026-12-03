# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from .swiglu.api import (
    GroupedGemmSwigluSm100,
    grouped_gemm_swiglu_wrapper_sm100,
)

from .dswiglu.api import (
    GroupedGemmDswigluSm100,
    grouped_gemm_dswiglu_wrapper_sm100,
)

from .quant.api import (
    GroupedGemmQuantSm100,
    grouped_gemm_quant_wrapper_sm100,
)

from .srelu.api import (
    GroupedGemmSreluSm100,
    grouped_gemm_srelu_wrapper_sm100,
)

from .dsrelu.api import (
    GroupedGemmDsreluSm100,
    grouped_gemm_dsrelu_wrapper_sm100,
)

from .glu.api import (
    GroupedGemmGluSm100,
    GroupedGemmGluSm90,
    grouped_gemm_glu_wrapper_sm100,
    grouped_gemm_glu_wrapper_sm90,
)

from .glu_hadamard.api import (
    GroupedGemmGluHadamardSm100,
    grouped_gemm_glu_hadamard_wrapper_sm100,
)

from .glu_hadamard_quant.api import (
    GroupedGemmGluHadamardQuantSm100,
    grouped_gemm_glu_hadamard_quant_wrapper_sm100,
)

from .dglu.api import (
    GroupedGemmDgluSm100,
    GroupedGemmDgluSm90,
    grouped_gemm_dglu_wrapper_sm100,
    grouped_gemm_dglu_wrapper_sm90,
)

from .wgrad.api import (
    GroupedGemmWgradSm100,
    GroupedGemmWgradSm90,
    get_grouped_gemm_wgrad_workspace_size_sm100,
    grouped_gemm_wgrad_wrapper_sm100,
    grouped_gemm_wgrad_wrapper_sm90,
)

from .unfused.api import (
    GroupedGemmSm100,
    GroupedGemmSm90,
    grouped_gemm_wrapper_sm100,
    grouped_gemm_wrapper_sm90,
)

from .prepared import PreparedGroupedGemm, prepare_grouped_gemm

# Features a caller can check with getattr(module, name, False).
#: The grouped GEMM class APIs and wrapper functions take int64 offsets as well as int32 ones with torch
#: tensors; JAX arrays, through the *_jax_* entry points or a wrapper, take int32 only.
INT64_OFFSETS = True
#: The MXFP8 dGLU kernels skip the column-quantized D when sfd_col_tensor is None.
DGLU_OPTIONAL_SFD_COL = True
#: The SM90 plain grouped GEMM takes streaming_output_notify (N_CHUNK), as the SM100 one does.
SM90_STREAMING_OUTPUT_NOTIFY = True

__all__ = [
    "PreparedGroupedGemm",
    "prepare_grouped_gemm",
    "GroupedGemmSwigluSm100",
    "grouped_gemm_swiglu_wrapper_sm100",
    "GroupedGemmDswigluSm100",
    "grouped_gemm_dswiglu_wrapper_sm100",
    "GroupedGemmQuantSm100",
    "grouped_gemm_quant_wrapper_sm100",
    "GroupedGemmSreluSm100",
    "grouped_gemm_srelu_wrapper_sm100",
    "GroupedGemmDsreluSm100",
    "grouped_gemm_dsrelu_wrapper_sm100",
    "GroupedGemmGluSm100",
    "grouped_gemm_glu_wrapper_sm100",
    "GroupedGemmGluSm90",
    "grouped_gemm_glu_wrapper_sm90",
    "GroupedGemmGluHadamardSm100",
    "grouped_gemm_glu_hadamard_wrapper_sm100",
    "GroupedGemmGluHadamardQuantSm100",
    "grouped_gemm_glu_hadamard_quant_wrapper_sm100",
    "GroupedGemmDgluSm100",
    "grouped_gemm_dglu_wrapper_sm100",
    "GroupedGemmDgluSm90",
    "grouped_gemm_dglu_wrapper_sm90",
    "GroupedGemmWgradSm100",
    "GroupedGemmWgradSm90",
    "get_grouped_gemm_wgrad_workspace_size_sm100",
    "grouped_gemm_wgrad_wrapper_sm100",
    "grouped_gemm_wgrad_wrapper_sm90",
    "GroupedGemmSm100",
    "grouped_gemm_wrapper_sm100",
    "GroupedGemmSm90",
    "grouped_gemm_wrapper_sm90",
    "grouped_gemm_jax_sm100",
    "grouped_gemm_glu_jax_sm100",
    "grouped_gemm_dglu_jax_sm100",
    "grouped_gemm_dsrelu_jax_sm100",
    "grouped_gemm_wgrad_jax_sm100",
    "grouped_gemm_quant_jax_forward",
    "grouped_gemm_srelu_jax_forward",
    "grouped_gemm_glu_hadamard_jax_forward",
    "grouped_gemm_glu_hadamard_quant_jax_forward",
    "INT64_OFFSETS",
    "DGLU_OPTIONAL_SFD_COL",
]

# Lazy: the jax entry points import jax/cutlass.jax, which must not be pulled in
# for torch-only users.
_JAX_LAZY_EXPORTS = {
    "grouped_gemm_jax_sm100": ".unfused",
    "grouped_gemm_glu_jax_sm100": ".glu",
    "grouped_gemm_dglu_jax_sm100": ".dglu",
    "grouped_gemm_dsrelu_jax_sm100": ".dsrelu",
    "grouped_gemm_wgrad_jax_sm100": ".wgrad",
    "grouped_gemm_quant_jax_forward": ".quant",
    "grouped_gemm_srelu_jax_forward": ".srelu",
    "grouped_gemm_glu_hadamard_jax_forward": ".glu_hadamard",
    "grouped_gemm_glu_hadamard_quant_jax_forward": ".glu_hadamard_quant",
}


def __getattr__(name):
    module_name = _JAX_LAZY_EXPORTS.get(name)
    if module_name is not None:
        import importlib

        return getattr(importlib.import_module(module_name, __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
