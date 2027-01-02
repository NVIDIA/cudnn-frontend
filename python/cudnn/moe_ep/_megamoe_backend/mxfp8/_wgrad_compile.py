# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preparation, compilation and launch of the MXFP8 MoE weight-gradient kernels (Blackwell SM100/SM103 and Rubin SM107).

The kernel reads the WGrad operands that training forward/backward already
wrote, in place: no operand is copied, transposed or re-padded.

- ``fc1_a`` / ``fc1_b`` / ``fc2_a`` are token-major (MN-major in the GEMM view)
  and every expert segment is one contiguous block, so dW1 uses the
  ``tensor_ragged`` input order (per-expert TMA bounds).
- ``fc2_b`` is ``(P, H)`` with stride ``(1, P)``: K-major with the global pool
  pitch. Only ``tensor2d`` can address that, and ``tensor2d`` lets the last K
  tile of an expert run past the segment end. The K tile is therefore pinned
  to the token padding, so every segment is a whole number of K tiles.
- Every scale carrier is passed as a zero-copy ``(round_up(rows, 128), P / 32)``
  view of its leading storage; per-expert scale blocks start at
  ``round_up(rows, 128) * expert_begin / 32`` in both producers and the kernel.
- Tiles are chosen so that M and N are whole multiples of the tile and K is
  a whole multiple of the K tile. No TMA box is then clipped, which is the
  condition under which the kernel needs no readable tail after a plane.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import torch

from ..._config import ResolvedMoeEpConfig
from ._arch import MegaMoeArchitecture, architecture_for
from ._cutedsl import (
    MEGAMOE_CUTEDSL_MIN_VERSION,
    _cutlass_installed,
    require_megamoe_cutedsl,
    require_rubin_wgrad_cutedsl,
    rubin_wgrad_cutedsl_error,
)

WGRAD_TILE_K = 128
_SF_VEC_SIZE = 32
_WORKSPACE_ALIGNMENT = 128
_MIN_WORKSPACE_BYTES = 128

# (tile_m, tile_n), most preferred first. M = 512 is the Rubin B-reuse tile;
# Blackwell GroupedGemmWgradSm100 supports M/N in (128, 256).
_TILE_CANDIDATES = ((512, 256), (256, 256), (256, 128), (128, 128))
_BLACKWELL_TILE_CANDIDATES = ((256, 256), (256, 128), (128, 256), (128, 128))

_OUTPUT_DTYPES = (torch.bfloat16, torch.float32)


def _is_blackwell_arch(architecture: tuple[int, int]) -> bool:
    return architecture in ((10, 0), (10, 3))


@dataclass(frozen=True)
class Mxfp8WgradProblem:
    """One per-expert WGrad GEMM: ``out[e] (m, n) = A[e] (m, K_e) @ B[e] (K_e, n)``."""

    name: str
    m: int
    n: int
    a_k_major: bool
    b_k_major: bool
    input_order: str


@dataclass(frozen=True)
class Mxfp8WgradGemm(Mxfp8WgradProblem):
    """A standalone GEMM with its selected tile and cluster."""

    mma_tiler_mnk: tuple[int, int, int]
    cluster_shape_mn: tuple[int, int]

    @property
    def use_2cta_instrs(self) -> bool:
        return self.mma_tiler_mnk[0] >= 256


@dataclass(frozen=True)
class Mxfp8WgradVariant:
    """Output specialization compiled into one kernel."""

    output_dtype: torch.dtype
    n_major: bool
    storage: str
    accumulate: bool
    concurrent: bool = False


@dataclass(frozen=True)
class PreparedMxfp8Wgrad:
    device: torch.device
    architecture: tuple[int, int]
    experts: int
    pool_rows: int
    token_padding: int
    fc1: Mxfp8WgradGemm
    fc2: Mxfp8WgradGemm
    local_workspace_bytes: int
    local_workspace_zero_bytes: int

    def gemm(self, name: str) -> Mxfp8WgradGemm:
        return self.fc1 if name == "fc1" else self.fc2

    def abi(self) -> dict[str, object]:
        def gemm_abi(gemm: Mxfp8WgradGemm) -> dict[str, object]:
            return {
                "m": gemm.m,
                "n": gemm.n,
                "a_k_major": gemm.a_k_major,
                "b_k_major": gemm.b_k_major,
                "input_order": gemm.input_order,
                "mma_tiler_mnk": list(gemm.mma_tiler_mnk),
                "cluster_shape_mn": list(gemm.cluster_shape_mn),
            }

        return {
            "pool_rows": self.pool_rows,
            "token_padding": self.token_padding,
            "fc1": gemm_abi(self.fc1),
            "fc2": gemm_abi(self.fc2),
            "local_workspace_bytes": self.local_workspace_bytes,
            "local_workspace_zero_bytes": self.local_workspace_zero_bytes,
        }


@dataclass(frozen=True)
class CompiledMxfp8Wgrad:
    key: tuple
    callable: Any
    backend: str = "rubin"
    workspace_bytes: int = 0
    transpose_ab: bool = False


_COMPILE_LOCK = threading.RLock()
_COMPILE_CACHE: dict[tuple, CompiledMxfp8Wgrad] = {}


def select_wgrad_tile(
    m: int,
    n: int,
    *,
    architecture: tuple[int, int] = (10, 7),
) -> tuple[tuple[int, int, int], tuple[int, int]] | None:
    """Pick the first tile whose M and N divide the problem exactly."""

    candidates = _BLACKWELL_TILE_CANDIDATES if _is_blackwell_arch(architecture) else _TILE_CANDIDATES
    for tile_m, tile_n in candidates:
        if m % tile_m or n % tile_n:
            continue
        cluster = (2, 1) if tile_m >= 256 else (1, 1)
        return (tile_m, tile_n, WGRAD_TILE_K), cluster
    return None


def wgrad_input_order(a_k_major: bool, b_k_major: bool) -> str:
    """``tensor_ragged`` for per-expert contiguous blocks, else ``tensor2d``.

    ``tensor_ragged`` assumes a K-major operand's pitch is its expert's token
    count, so a K-major operand with the global pool pitch needs ``tensor2d``.
    """

    return "tensor2d" if (a_k_major or b_k_major) else "tensor_ragged"


def wgrad_problems(hidden: int, intermediate: int) -> tuple[Mxfp8WgradProblem, Mxfp8WgradProblem]:
    # Both paths transpose token-major A. Only fc2_b has unit stride along the pool.
    def problem(name, m, n, b_k_major):
        order = wgrad_input_order(False, b_k_major)
        return Mxfp8WgradProblem(name, m, n, False, b_k_major, order)

    return problem("fc1", hidden, 2 * intermediate, False), problem("fc2", intermediate, hidden, True)


def _gemm(problem: Mxfp8WgradProblem, *, architecture: tuple[int, int] = (10, 7)) -> Mxfp8WgradGemm:
    selected = select_wgrad_tile(problem.m, problem.n, architecture=architecture)
    if selected is None:
        raise ValueError(f"no WGrad tile divides the {problem.name} GEMM ({problem.m} x {problem.n})")
    tile, cluster = selected
    input_order = "tensor2d" if _is_blackwell_arch(architecture) else problem.input_order
    return Mxfp8WgradGemm(
        name=problem.name,
        m=problem.m,
        n=problem.n,
        a_k_major=problem.a_k_major,
        b_k_major=problem.b_k_major,
        input_order=input_order,
        mma_tiler_mnk=tile,
        cluster_shape_mn=cluster,
    )


def _cutlass_dtype(dtype: torch.dtype):
    import cutlass

    if dtype is torch.bfloat16:
        return cutlass.BFloat16
    if dtype is torch.float32:
        return cutlass.Float32
    raise ValueError(f"WGrad output dtype must be one of {_OUTPUT_DTYPES}, got {dtype}")


def build_wgrad_problem_desc(
    gemm: Mxfp8WgradProblem,
    *,
    experts: int,
    token_padding: int,
    variant: Mxfp8WgradVariant,
):
    import cutlass
    from cutlass.cute.nvgpu import OperandMajorMode

    from ...._cutlass_compat import LayoutEnum
    from ..cutedsl_src.api import ProblemDesc

    return ProblemDesc(
        {
            "expert_count": experts,
            "hidden": gemm.m,
            "intermediate": gemm.n,
            "a_dtype": cutlass.Float8E4M3FN,
            "b_dtype": cutlass.Float8E4M3FN,
            "sf_dtype": cutlass.Float8E8M0FNU,
            "output_dtype": _cutlass_dtype(variant.output_dtype),
            "acc_dtype": cutlass.Float32,
            "ab_quant_kind": "mxfp8_e4m3",
            "a_major_mode": OperandMajorMode.K if gemm.a_k_major else OperandMajorMode.MN,
            "b_major_mode": OperandMajorMode.K if gemm.b_k_major else OperandMajorMode.MN,
            "output_layout": LayoutEnum.ROW_MAJOR if variant.n_major else LayoutEnum.COL_MAJOR,
            "input_order": gemm.input_order,
            "output_storage_mode": variant.storage,
            "global_scale_mode": "none",
            "accumulate_on_output": variant.accumulate,
            "fix_pad_size": token_padding,
        }
    )


def _build_kernel(
    gemm: Mxfp8WgradGemm,
    *,
    experts: int,
    token_padding: int,
    variant: Mxfp8WgradVariant,
):
    from ..cutedsl_src.api import ImplDesc
    from ..cutedsl_src.kernel_src.rubin.training.traditional.wgrad.block_scaled_moe_wgrad_kernel import (
        BlockScaledMoeWgradKernel,
    )

    problem = build_wgrad_problem_desc(gemm, experts=experts, token_padding=token_padding, variant=variant)
    impl = ImplDesc(
        {
            "mma_tiler_mnk": gemm.mma_tiler_mnk,
            "cluster_shape_mn": gemm.cluster_shape_mn,
            "use_2cta_instrs": gemm.use_2cta_instrs,
        }
    )
    return BlockScaledMoeWgradKernel(problem, impl)


def wgrad_unavailable_reason(architecture: tuple[int, int] | MegaMoeArchitecture) -> str | None:
    """Return why this process cannot run MoeEp WGrad on ``architecture``, or None."""

    kernel_architecture = architecture if isinstance(architecture, MegaMoeArchitecture) else architecture_for(architecture)
    if not kernel_architecture.supports_training_wgrad:
        return f"MoeEp training WGrad is not supported on {kernel_architecture.name}"
    if _is_blackwell_arch(kernel_architecture.compute_capability):
        try:
            require_megamoe_cutedsl()
        except RuntimeError as exc:
            return str(exc)
        if not _cutlass_installed():
            return f"MoeEp training WGrad requires nvidia-cutlass-dsl>={'.'.join(map(str, MEGAMOE_CUTEDSL_MIN_VERSION))}; " "no CUTLASS DSL is installed"
        return None
    return rubin_wgrad_cutedsl_error()


def _should_transpose_blackwell_wgrad(
    gemm: Mxfp8WgradGemm,
    variant: Mxfp8WgradVariant,
) -> bool:
    """Swap D = A @ B to D^T = B^T @ A^T so M-contiguous BF16 dense outputs
    become N-contiguous (stride[-1] == 1) and unlock the Blackwell global-descriptor
    dense/A-reuse WGrad kernels."""
    return (
        variant.storage == "dense"
        and not variant.n_major
        and not variant.accumulate
        and variant.output_dtype is torch.bfloat16
        and gemm.mma_tiler_mnk[:2] == (256, 256)
        and gemm.cluster_shape_mn == (2, 1)
        and gemm.input_order == "tensor2d"
    )


def _build_blackwell_wgrad_api(
    prepared: PreparedMxfp8Wgrad,
    gemm: Mxfp8WgradGemm,
    variant: Mxfp8WgradVariant,
    *,
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    output: torch.Tensor,
    transpose_ab: bool = False,
):
    from ....gemm.cutedsl.grouped.wgrad._blockscaled_api import GroupedGemmWgradBlockScaledAPI

    experts = prepared.experts
    m = gemm.m
    n = gemm.n
    if transpose_ab:
        mat_a, mat_b = mat_b.transpose(0, 1), mat_a.transpose(0, 1)
        scale_a, scale_b = scale_b, scale_a
        output = output.mT
        m, n = n, m
    # FP8 samples supply only layout descriptors. Reuse the validated operands
    # instead of duplicating the entire receive pool and dense gradients on a miss.
    # Offset validation reads values on the host, so keep the sample synthetic.
    common = dict(
        sample_a=mat_a,
        sample_b=mat_b,
        sample_sfa=scale_a,
        sample_sfb=scale_b,
        sample_offsets=torch.zeros((experts,), dtype=torch.int32, device="cpu"),
        sf_vec_size=_SF_VEC_SIZE,
        mma_tiler_mn=gemm.mma_tiler_mnk[:2],
        cluster_shape_mn=gemm.cluster_shape_mn,
        accumulate_on_output=variant.accumulate,
        # The full CLC grid can starve a concurrent replay. Split the
        # resident cluster budget between the two chains until the drain.
        atomic_counter_claim=variant.concurrent,
        persistent_grid_divisor=2 if variant.concurrent else 1,
        input_order=gemm.input_order,
    )
    if variant.storage == "dense":
        api = GroupedGemmWgradBlockScaledAPI(**common, sample_wgrad=output)
    else:
        expert_stride = (n, 1) if variant.n_major else (1, m)
        sample_expert = torch.empty_strided((m, n), expert_stride, dtype=variant.output_dtype, device=prepared.device)
        api = GroupedGemmWgradBlockScaledAPI(
            **common,
            sample_wgrad_expert=sample_expert,
            num_experts=experts,
            wgrad_shape=(m, n),
            wgrad_dtype=variant.output_dtype,
        )
    if not api.check_support():
        raise RuntimeError(f"Blackwell GroupedGemmWgradSm100 rejected {gemm.name} variant {variant}")
    api.compile()
    return api


def prepare_wgrad(
    resolved_config: ResolvedMoeEpConfig,
    *,
    pool_rows: int,
    token_padding: int,
    sf_padding: int,
    device: torch.device,
    architecture: tuple[int, int],
) -> PreparedMxfp8Wgrad:
    """Plan both WGrad GEMMs; raises when this configuration cannot run them."""

    # The K tile equals the token padding so that tensor2d never reads past a
    # segment; see the module docstring.
    if token_padding != WGRAD_TILE_K or sf_padding != WGRAD_TILE_K:
        raise ValueError(f"MoeEp WGrad requires token and SF padding {WGRAD_TILE_K}, " f"got {token_padding} and {sf_padding}")
    if pool_rows % token_padding:
        raise ValueError(f"WGrad pool rows {pool_rows} are not a multiple of the token padding {token_padding}")
    blackwell = _is_blackwell_arch(architecture)
    if blackwell:
        require_megamoe_cutedsl()
    else:
        require_rubin_wgrad_cutedsl()
    model = resolved_config.public_config.model
    hidden = int(model.hidden_size)
    intermediate = int(model.intermediate_size)
    experts = int(resolved_config.topology.experts_per_rank)
    fc1, fc2 = (_gemm(problem, architecture=architecture) for problem in wgrad_problems(hidden, intermediate))
    workspace_bytes = 0
    zero_bytes = 0
    if blackwell:
        from ....gemm.cutedsl.grouped.wgrad.api import get_grouped_gemm_wgrad_workspace_size_sm100

        for mode in ("dense", "discrete"):
            workspace_bytes = max(
                workspace_bytes,
                int(
                    get_grouped_gemm_wgrad_workspace_size_sm100(
                        experts,
                        output_mode=mode,
                        input_order="tensor2d",
                        atomic_counter_claim=True,
                    )
                ),
            )
    else:
        default_variant = Mxfp8WgradVariant(
            output_dtype=torch.bfloat16,
            n_major=True,
            storage="dense",
            accumulate=False,
        )
        for gemm in (fc1, fc2):
            kernel = _build_kernel(
                gemm,
                experts=experts,
                token_padding=token_padding,
                variant=default_variant,
            )
            workspace_bytes = max(workspace_bytes, int(kernel.get_workspace_size()))
            zero_bytes = max(zero_bytes, int(kernel.require_zero_workspace_leading_bytes))
    canonical_device = torch.device(device)
    if canonical_device.type == "cuda" and canonical_device.index is None:
        canonical_device = torch.device("cuda", torch.cuda.current_device())
    return PreparedMxfp8Wgrad(
        device=canonical_device,
        architecture=architecture,
        experts=experts,
        pool_rows=int(pool_rows),
        token_padding=int(token_padding),
        fc1=fc1,
        fc2=fc2,
        local_workspace_bytes=max(workspace_bytes, _MIN_WORKSPACE_BYTES),
        local_workspace_zero_bytes=zero_bytes,
    )


def compile_wgrad_or_get(
    prepared: PreparedMxfp8Wgrad,
    gemm: Mxfp8WgradGemm,
    variant: Mxfp8WgradVariant,
    *,
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    output: torch.Tensor,
) -> CompiledMxfp8Wgrad:
    """Return the cached callable; compiling during capture is an error."""

    # Only the dense kernel family and its stage count depend on the pool size.
    dense_token_bucket = 0
    if variant.storage == "dense" and _is_blackwell_arch(prepared.architecture):
        from ....gemm.cutedsl.grouped.wgrad._blockscaled_api import dense_output_token_class

        dense_token_bucket = dense_output_token_class(prepared.pool_rows, prepared.experts, rubin=False)
    key = (
        gemm,
        variant,
        mat_a.dtype,
        prepared.experts,
        prepared.token_padding,
        dense_token_bucket,
        prepared.device.index,
        prepared.architecture,
    )
    with _COMPILE_LOCK:
        cached = _COMPILE_CACHE.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(prepared.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "MoeEp WGrad kernel must be compiled before CUDA graph capture; " "run training_wgrad eagerly once with the same outputs first"
                )
            if _is_blackwell_arch(prepared.architecture):
                from ....gemm.cutedsl.grouped.wgrad.api import get_grouped_gemm_wgrad_workspace_size_sm100

                require_megamoe_cutedsl()
                transpose_ab = _should_transpose_blackwell_wgrad(gemm, variant)
                api = _build_blackwell_wgrad_api(
                    prepared,
                    gemm,
                    variant,
                    mat_a=mat_a,
                    mat_b=mat_b,
                    scale_a=scale_a,
                    scale_b=scale_b,
                    output=output,
                    transpose_ab=transpose_ab,
                )
                ws_bytes = int(
                    get_grouped_gemm_wgrad_workspace_size_sm100(
                        prepared.experts,
                        output_mode=variant.storage,
                        input_order=gemm.input_order,
                        atomic_counter_claim=variant.concurrent,
                    )
                )
                if ws_bytes > prepared.local_workspace_bytes:
                    raise RuntimeError(f"Blackwell WGrad requires {ws_bytes} bytes, prepared {prepared.local_workspace_bytes}")
                compiled = CompiledMxfp8Wgrad(key=key, callable=api, backend="blackwell", workspace_bytes=ws_bytes, transpose_ab=transpose_ab)
            else:
                require_rubin_wgrad_cutedsl()
                kernel = _build_kernel(
                    gemm,
                    experts=prepared.experts,
                    token_padding=prepared.token_padding,
                    variant=variant,
                )
                if int(kernel.get_workspace_size()) > prepared.local_workspace_bytes:
                    raise RuntimeError(
                        "Rubin WGrad workspace grew past the prepared region: " f"{kernel.get_workspace_size()} > {prepared.local_workspace_bytes}"
                    )
                # Dynamic token extent divisible by the token padding; every other
                # extent is static, so one artifact serves every routing distribution.
                compiled = CompiledMxfp8Wgrad(key=key, callable=kernel.aot_compile(), backend="rubin")
        _COMPILE_CACHE[key] = compiled
        return compiled


def scale_view(scale: torch.Tensor, rows: int, pool_rows: int) -> torch.Tensor:
    """Zero-copy ``(round_up(rows, 128), pool_rows / 32)`` view of a scale carrier."""

    rows_padded = (rows + 127) // 128 * 128
    columns = pool_rows // _SF_VEC_SIZE
    if tuple(scale.shape) == (rows_padded, columns) and scale.is_contiguous():
        return scale
    if not scale.is_contiguous():
        raise ValueError("WGrad scale carriers must be contiguous")
    flat = scale.view(-1)
    if flat.numel() < rows_padded * columns:
        raise ValueError(f"WGrad scale carrier holds {flat.numel()} elements; " f"{rows_padded * columns} are required")
    return flat[: rows_padded * columns].view(rows_padded, columns)


def discrete_output_view(
    pointers: torch.Tensor,
    dtype: torch.dtype,
    shape: tuple[int, int, int],
) -> torch.Tensor:
    """View an int64 pointer table as the kernel's zero-stride output template."""

    return torch.as_strided(pointers.view(dtype), shape, (0, 0, 0))


def launch_wgrad(
    compiled: CompiledMxfp8Wgrad,
    *,
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    output: torch.Tensor,
    expert_offsets: torch.Tensor,
    workspace: torch.Tensor,
    stream: torch.cuda.Stream,
    discrete_pointers: torch.Tensor | None = None,
) -> None:
    import cuda.bindings.driver as cuda

    address = int(workspace.data_ptr())
    if address % _WORKSPACE_ALIGNMENT:
        raise ValueError(f"WGrad workspace address {address:#x} is not {_WORKSPACE_ALIGNMENT}-byte aligned")
    cu_stream = cuda.CUstream(stream.cuda_stream)
    if compiled.backend == "blackwell":
        ws_view = workspace.narrow(0, 0, compiled.workspace_bytes) if compiled.workspace_bytes > 0 else workspace
        if compiled.transpose_ab:
            mat_a, mat_b = mat_b.transpose(0, 1), mat_a.transpose(0, 1)
            scale_a, scale_b = scale_b, scale_a
            output = output.mT
        if discrete_pointers is not None:
            compiled.callable.execute(
                mat_a,
                mat_b,
                scale_a,
                scale_b,
                expert_offsets,
                wgrad_ptrs=discrete_pointers,
                current_stream=cu_stream,
                descriptor_workspace=ws_view,
            )
        else:
            compiled.callable.execute(
                mat_a,
                mat_b,
                scale_a,
                scale_b,
                expert_offsets,
                wgrad_tensor=output,
                current_stream=cu_stream,
                descriptor_workspace=ws_view,
            )
        return
    compiled.callable(
        mat_a,
        mat_b,
        scale_a,
        scale_b,
        output,
        expert_offsets,
        address,
        cu_stream,
        None,
        None,
    )


__all__ = [
    "CompiledMxfp8Wgrad",
    "Mxfp8WgradGemm",
    "Mxfp8WgradVariant",
    "PreparedMxfp8Wgrad",
    "WGRAD_TILE_K",
    "compile_wgrad_or_get",
    "discrete_output_view",
    "launch_wgrad",
    "prepare_wgrad",
    "scale_view",
    "select_wgrad_tile",
    "wgrad_input_order",
    "wgrad_unavailable_reason",
]
