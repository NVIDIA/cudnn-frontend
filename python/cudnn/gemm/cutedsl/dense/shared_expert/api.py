# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared-expert dense GEMM: FC1 / FC2 forward (optional SwiGLU epilogue) and the FC1 dGLU backward, BF16 or MXFP8,
on SM100 and SM107 (Rubin). Torch tensors only.

Tile schedulers: ``clc`` (cluster launch control), ``static`` (MXFP8 only) and ``counter``: tiles claimed from a
4-byte int32 workspace counter that the caller zeroes before the launch. A counter launch splits into a base and a
PDL tail on one counter: the base sets ``launch_pdl_dependents_at_entry`` and runs on ``max_active_clusters`` clusters,
the tail sets ``use_pdl`` and runs on the rest; the counter is zeroed once, before the base. The base releases its dependents
(``griddepcontrol.launch_dependents``) at kernel entry, from every thread before any warp-role branch, and never waits. The tail
never launches dependents and issues ``griddepcontrol.wait`` from every thread after the last role has finished, so it
waits for the base only at its exit.
"""

import logging
from typing import Any, Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cuda.bindings import driver as cuda
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.runtime import from_dlpack, make_fake_stream, make_ptr

from cudnn._api import cudnn_api, kernel_range
from cudnn._cutlass_compat import LayoutEnum
from cudnn._cutlass_helpers.static_persistent_tile_scheduler import StaticPersistentTileScheduler
from cudnn._torch_stream import device_context, stream_context
from cudnn.api_base import APIBase, TupleDict, ceil_div, get_device_type
from cudnn.tensor_adapter import get_compute_capability, has_tcgen05

from .moe_dense_tile_claim import CLAIM_WORKSPACE_BYTES, ClaimedTileScheduler

RECIPES = ("bf16", "mxfp8")
SCHEDULERS = ("clc", "static", "counter")
EPILOGUES = ("none", "swiglu")
SF_VEC_SIZE = 32
#: CUDA compiler floor of the CuTe DSL by compute capability (AGENTS.md Rule 7).
DSL_COMPILER_FLOORS = {(10, 7): (13, 4)}
#: (instruction K, tile K) of a Rubin kernel by recipe.
_RUBIN_MMA_K = {"bf16": (16, 64), "mxfp8": (64, 128)}
_SCHEDULER_TYPES = {"clc": utils.ClcDynamicPersistentTileScheduler, "static": StaticPersistentTileScheduler, "counter": ClaimedTileScheduler}

_logger = logging.getLogger(__name__)


def _dsl_compiler_version() -> Optional[Tuple[int, int]]:
    try:
        from cutlass.base_dsl.version_info import CUDA_VERSION

        return (int(CUDA_VERSION.major), int(CUDA_VERSION.minor))
    except Exception:  # noqa: BLE001 - do not decline on an unreadable version field
        return None


@cudnn_api(stability="experimental")
def shared_expert_gemm_workspace_size(scheduler: str = "counter") -> int:
    """Bytes of the caller-zeroed workspace a scheduler needs (zero except for ``counter``)."""
    return CLAIM_WORKSPACE_BYTES if scheduler == "counter" else 0


def _get_rubin_kernel(recipe: str, direction: str):
    """The sm107 kernel class of a recipe and direction (imported on first use)."""
    if direction == "dglu":
        from . import moe_dense_gemm_dglu_rubin as module

        return module.MoEDenseGemmDgluBf16Kernel if recipe == "bf16" else module.BlockScaledMoEDenseGemmDgluKernel
    if recipe == "bf16":
        from .moe_dense_gemm_rubin import MoEDenseGemmBf16Kernel

        return MoEDenseGemmBf16Kernel
    from .moe_blockscaled_dense_gemm_rubin import BlockScaledMoEDenseGemmKernel

    return BlockScaledMoEDenseGemmKernel


def _get_blackwell_kernel(recipe: str, direction: str):
    """The sm100 kernel class of a recipe and direction (imported on first use)."""
    if direction == "dglu":
        from . import moe_dense_gemm_dglu_sm100 as module

        return module.MoEDenseGemmDgluBf16Kernel if recipe == "bf16" else module.BlockScaledMoEDenseGemmDgluKernel
    if recipe == "bf16":
        from .moe_dense_gemm_sm100 import MoEDenseGemmBf16Kernel

        return MoEDenseGemmBf16Kernel
    from .moe_blockscaled_dense_gemm_sm100 import BlockScaledMoEDenseGemmKernel

    return BlockScaledMoEDenseGemmKernel


def _as_mkl(tensor, rows: int, columns: int):
    """A contiguous [rows, columns] torch tensor as the BF16 kernels' (rows, columns, 1) cute tensor."""
    return from_dlpack(tensor.as_strided((rows, columns, 1), (columns, 1, rows * columns)), assumed_align=16).mark_layout_dynamic(leading_dim=1)


def _pointer(dtype, tensor, alignment: int):
    return make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=alignment)


def _scale_atom_elements(rows: int, k: int) -> int:
    """Elements of an operand's SF atoms: rows padded to 128, scale blocks to 4."""
    return ceil_div(rows, 128) * 128 * ceil_div(ceil_div(k, SF_VEC_SIZE), 4) * 4


class SharedExpertGemm(APIBase):
    """Shared-expert dense GEMM of one configuration; shapes are per call (the compiled kernel is shape-generic).

    direction "forward": C = A B^T [M, N], with epilogue "swiglu": C is the act [M, N / 2] of W1's interleaved
    gate / up blocks of 32 columns and, with store_preactivation, H = A B^T [M, N] too.
    direction "dglu": dH [M, 2N] from d_act = A B^T [M, N] and the forward's H [M, 2N]; store_preactivation: also
    the act [M, N].
    A [M, K] and B [N, K] are K-major; MXFP8: float8_e4m3fn with float8_e8m0fnu SF atoms (rows padded to 128 and
    scale blocks to 4, swizzled), BF16 otherwise.
    """

    def __init__(
        self,
        direction: str = "forward",
        recipe: str = "bf16",
        scheduler: str = "clc",
        epilogue: str = "none",
        store_preactivation: bool = False,
        mma_tiler_mn: Tuple[int, int] = (256, 256),
        cluster_shape_mn: Tuple[int, int] = (2, 1),
        swizzle_size: int = 1,
        raster_order: str = "m",
        use_pdl: bool = False,
        launch_pdl_dependents_at_entry: bool = False,
        max_active_clusters: Optional[int] = None,
    ):
        super().__init__()
        self._warn_experimental_api()
        self.direction = direction
        self.recipe = recipe
        self.scheduler = scheduler
        self.epilogue = "dswiglu" if direction == "dglu" else epilogue
        self.store_preactivation = store_preactivation
        self.mma_tiler_mn = tuple(mma_tiler_mn)
        self.cluster_shape_mn = tuple(cluster_shape_mn)
        self.swizzle_size = swizzle_size
        self.raster_order = raster_order
        self.use_pdl = use_pdl
        self.launch_pdl_dependents_at_entry = launch_pdl_dependents_at_entry
        self.max_active_clusters = max_active_clusters
        self._max_clusters = None

    def check_support(self) -> bool:
        self._value_error_if(self.direction not in ("forward", "dglu"), f"direction must be forward or dglu, got {self.direction}")
        self._value_error_if(self.recipe not in RECIPES, f"recipe must be one of {RECIPES}, got {self.recipe}")
        self._value_error_if(self.scheduler not in SCHEDULERS, f"scheduler must be one of {SCHEDULERS}, got {self.scheduler}")
        self._value_error_if(self.direction == "forward" and self.epilogue not in EPILOGUES, f"epilogue must be one of {EPILOGUES}, got {self.epilogue}")
        self._value_error_if(self.scheduler == "static" and self.recipe != "mxfp8", "the static scheduler is MXFP8 only")
        self._value_error_if(
            (self.use_pdl or self.launch_pdl_dependents_at_entry) and self.scheduler != "counter",
            "use_pdl and launch_pdl_dependents_at_entry need scheduler='counter'",
        )
        self._value_error_if(
            self.max_active_clusters is not None and self.scheduler == "clc",
            "max_active_clusters does not apply to the clc scheduler",
        )
        self._value_error_if(self.raster_order not in ("m", "n"), f"raster_order must be m or n, got {self.raster_order}")
        self._value_error_if(
            self.store_preactivation and self.direction == "forward" and self.epilogue == "none",
            "store_preactivation needs epilogue='swiglu'",
        )
        self._check_tile_and_cluster()

        if not self._cuda_is_available():
            raise RuntimeError("CUDA is not available")
        major, minor = get_compute_capability()
        if not has_tcgen05(major):
            raise RuntimeError(f"shared expert GEMM requires SM100+ compute capability with tcgen05 (not cc 12.x), found SM{major}{minor}")
        if (major, minor) not in ((10, 0), (10, 7)):
            raise NotImplementedError(f"shared expert GEMM supports SM100 and SM107, found SM{major}{minor}")
        from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_requirement_error

        reason = cutedsl_requirement_error("shared expert GEMM", require_installed=True) or cutedsl_arch_requirement_error((major, minor))
        compiler_floor = DSL_COMPILER_FLOORS.get((major, minor))
        compiler = _dsl_compiler_version() if reason is None and compiler_floor is not None else None
        if compiler is not None and compiler < compiler_floor:
            reason = (
                f"shared expert GEMM on SM{major}{minor} needs a CuTe DSL that compiles with CUDA "
                f"{compiler_floor[0]}.{compiler_floor[1]} or newer; the installed DSL compiles with CUDA {compiler[0]}.{compiler[1]}."
            )
        if reason:
            raise NotImplementedError(reason)
        self._is_supported = True
        return True

    def _check_tile_and_cluster(self) -> None:
        """Static legality of the MMA tiler and the cluster shape (the kernels' own rules)."""
        tiler_m, tiler_n = self.mma_tiler_mn
        cluster_m, cluster_n = self.cluster_shape_mn
        if self.recipe == "bf16":
            tiler_ms, tiler_ns, cluster_max = (64, 128, 256), range(32, 257, 32), 16
        else:
            tiler_ms, tiler_ns, cluster_max = (128, 256, 512) if self._is_rubin_kernel and self.direction == "forward" else (128, 256), (64, 128, 192, 256), 4
        self._value_error_if(tiler_m not in tiler_ms, f"mma_tiler_mn[0] must be one of {tiler_ms} for {self.recipe}, got {tiler_m}")
        self._value_error_if(tiler_n not in tiler_ns, f"mma_tiler_mn[1] must be one of {tuple(tiler_ns)} for {self.recipe}, got {tiler_n}")
        power_of_2 = lambda x: x > 0 and (x & (x - 1)) == 0
        self._value_error_if(
            not (power_of_2(cluster_m) and power_of_2(cluster_n)) or cluster_m * cluster_n > 16 or max(cluster_m, cluster_n) > cluster_max,
            f"cluster_shape_mn must be powers of 2 with at most 16 CTAs (each dim at most {cluster_max} for {self.recipe}), got {self.cluster_shape_mn}",
        )
        self._value_error_if(cluster_m % (2 if tiler_m >= 256 else 1) != 0, "cluster_shape_mn[0] must be even for 256-row MMA tiles")

    @staticmethod
    def _cuda_is_available() -> bool:
        from cudnn.tensor_adapter import cuda_is_available

        return cuda_is_available()

    def _kernel_class(self):
        return (_get_rubin_kernel if self._is_rubin_kernel else _get_blackwell_kernel)(self.recipe, self.direction)

    def _build_kernel(self):
        kernel_class = self._kernel_class()
        flags = dict(
            scheduler_type=_SCHEDULER_TYPES[self.scheduler],
            launch_dependents_at_entry=self.launch_pdl_dependents_at_entry,
            use_pdl=self.use_pdl,
            epilogue_activation=self.epilogue,
            store_preactivation=self.store_preactivation,
        )
        tiler_m, tiler_n = self.mma_tiler_mn
        if self._is_rubin_kernel and (self.recipe, self.direction) != ("mxfp8", "dglu"):
            instruction_k, tile_k = _RUBIN_MMA_K[self.recipe]
            mma_tiler, mma_inst_shape = (tiler_m, tiler_n, tile_k), (min(tiler_m, 256), tiler_n, instruction_k)
            if self.recipe == "bf16":
                return kernel_class(
                    acc_dtype=cutlass.Float32,
                    use_2cta_instrs=mma_inst_shape[0] == 256,
                    mma_tiler=mma_tiler,
                    mma_inst_shape=mma_inst_shape,
                    cluster_shape_mn=self.cluster_shape_mn,
                    use_tma_store=True,
                    swizzle_size=self.swizzle_size,
                    raster_along=self.raster_order,
                    **flags,
                )
            return kernel_class(
                SF_VEC_SIZE,
                mma_inst_shape,
                mma_tiler,
                self.cluster_shape_mn,
                swizzle_size=self.swizzle_size,
                raster_order=self.raster_order,
                **flags,
            )
        if self.recipe == "bf16":
            return kernel_class(
                acc_dtype=cutlass.Float32,
                use_2cta_instrs=tiler_m == 256,
                mma_tiler_mn=self.mma_tiler_mn,
                cluster_shape_mn=self.cluster_shape_mn,
                use_tma_store=True,
                swizzle_size=self.swizzle_size,
                raster_along=self.raster_order,
                **flags,
            )
        return kernel_class(
            SF_VEC_SIZE,
            self.mma_tiler_mn,
            self.cluster_shape_mn,
            swizzle_size=self.swizzle_size,
            raster_order=self.raster_order,
            **flags,
        )

    def _clusters(self) -> Optional[int]:
        if self.scheduler == "clc":
            return None
        if self.max_active_clusters is not None:
            return self.max_active_clusters
        return utils.HardwareInfo().get_max_active_clusters(self.cluster_shape_mn[0] * self.cluster_shape_mn[1])

    def _workspace_arguments(self, workspace_ptr):
        return (workspace_ptr,) if self.scheduler == "counter" else ()

    def compile(self) -> None:
        self._ensure_support_checked()
        if self._compiled_kernel is not None:
            return
        self._kernel = self._build_kernel()
        self._max_clusters = self._clusters()
        clusters = self._max_clusters
        stream = make_fake_stream(use_tvm_ffi_env_stream=False)
        workspace = self._workspace_arguments(make_ptr(cutlass.Uint8, 0, cute.AddressSpace.gmem, assumed_align=4))
        gated = self.store_preactivation
        if self.recipe == "bf16":
            tensors = [_fake_mkl() for _ in range(3)]
            if self.direction == "dglu":
                keywords = {"preactivation": (_fake_mkl() if gated else None, _fake_mkl())}
            else:
                keywords = {"preactivation": _fake_mkl()} if gated else {}
            arguments = (*tensors, stream, *((clusters, *workspace) if self.scheduler == "counter" else ()))
        else:
            pointer = lambda dtype, alignment: make_ptr(dtype, 0, cute.AddressSpace.gmem, assumed_align=alignment)
            h = pointer(cutlass.BFloat16, 16)
            if self.direction == "dglu":
                keywords = {"preactivation_ptr": (h if gated else None, pointer(cutlass.BFloat16, 16))}
            else:
                keywords = {"preactivation_ptr": h} if gated else {}
            layouts = (OperandMajorMode.K, OperandMajorMode.K, LayoutEnum.ROW_MAJOR)
            arguments = (
                pointer(cutlass.Float8E4M3FN, 16),
                pointer(cutlass.Float8E4M3FN, 16),
                pointer(cutlass.Float8E8M0FNU, 32),
                pointer(cutlass.Float8E8M0FNU, 32),
                pointer(cutlass.BFloat16, 16),
                layouts,
                (cutlass.Int32(0),) * 4,
                clusters,
                stream,
                *workspace,
            )
        self._compiled_kernel = cute.compile(self._kernel, *arguments, **keywords)

    def _check_operand(self, tensor, name: str, shape: Tuple[int, int], dtype, device=None):
        self._value_error_if(not isinstance(tensor, torch.Tensor), f"{name} must be a torch tensor")
        self._value_error_if(tuple(tensor.shape) != tuple(shape), f"{name} must have shape {tuple(shape)}, got {tuple(tensor.shape)}")
        self._value_error_if(tensor.dtype != dtype, f"{name} must be {dtype}, got {tensor.dtype}")
        self._value_error_if(not tensor.is_contiguous() or tensor.data_ptr() % 16 != 0, f"{name} must be contiguous and 16-byte aligned")
        self._value_error_if(not tensor.is_cuda, f"{name} must be a CUDA tensor")
        self._value_error_if(device is not None and tensor.device != device, f"{name} must be on {device}, got {tensor.device}")

    def _check_scales(self, scales, name: str, rows: int, k: int, device):
        self._value_error_if(scales is None, f"{name} is required for mxfp8")
        self._value_error_if(not isinstance(scales, torch.Tensor) or scales.device != device, f"{name} must be a torch tensor on {device}")
        self._value_error_if(scales.dtype != torch.float8_e8m0fnu, f"{name} must be float8_e8m0fnu, got {scales.dtype}")
        self._value_error_if(not scales.is_contiguous() or scales.data_ptr() % 32 != 0, f"{name} must be contiguous and 32-byte aligned")
        self._value_error_if(scales.numel() != _scale_atom_elements(rows, k), f"{name} must hold {_scale_atom_elements(rows, k)} SF atom elements")

    def _check_shape(self, m: int, n: int, k: int):
        """The kernel's own can_implement for this problem (K-major A and B, row-major C)."""
        kernel, mnkl = self._kernel, (m, n, k, 1)
        if self.recipe == "bf16":
            ok = kernel.can_implement(mnkl, cutlass.BFloat16, cutlass.BFloat16, cutlass.BFloat16, "k", "k", "n")
        else:
            self._value_error_if(k % SF_VEC_SIZE != 0, f"K must be a multiple of {SF_VEC_SIZE} for mxfp8")
            tiles = (kernel.mma_tiler, kernel.mma_inst_shape) if hasattr(kernel, "mma_inst_shape") else (kernel.mma_tiler[:2],)
            ok = kernel.can_implement(
                mnkl,
                cutlass.Float8E4M3FN,
                cutlass.Float8E4M3FN,
                cutlass.Float8E8M0FNU,
                cutlass.BFloat16,
                "k",
                "k",
                "n",
                SF_VEC_SIZE,
                *tiles,
                kernel.cluster_shape_mn,
            )
        self._value_error_if(not ok, f"problem (M={m}, N={n}, K={k}) is not supported by this configuration")

    def execute(
        self,
        a_tensor: Any,
        b_tensor: Any,
        c_tensor: Any,
        a_scales: Optional[Any] = None,
        b_scales: Optional[Any] = None,
        preactivation_tensor: Optional[Any] = None,
        act_tensor: Optional[Any] = None,
        workspace: Optional[Any] = None,
        current_stream: Optional[cuda.CUstream] = None,
    ) -> None:
        """Launch on tensors of any shape the configuration supports. forward: c_tensor C, preactivation_tensor H
        (store_preactivation); dglu: c_tensor dH, preactivation_tensor the forward's H, act_tensor the act
        (store_preactivation). workspace: a zeroed uint8 tensor for the counter scheduler."""
        self._runtime_error_if(self._compiled_kernel is None, "SharedExpertGemm not compiled; call compile() first")
        self._value_error_if(not isinstance(a_tensor, torch.Tensor) or not isinstance(b_tensor, torch.Tensor), "a and b must be torch tensors")
        self._value_error_if(a_tensor.ndim != 2 or b_tensor.ndim != 2, "a and b must be 2D")
        m, k = a_tensor.shape
        n = b_tensor.shape[0]
        device = a_tensor.device
        data_dtype = torch.bfloat16 if self.recipe == "bf16" else torch.float8_e4m3fn
        self._check_operand(a_tensor, "a", (m, k), data_dtype, device)
        self._check_operand(b_tensor, "b", (n, k), data_dtype, device)
        wide = 2 * n if self.direction == "dglu" else (n // 2 if self.epilogue == "swiglu" else n)
        self._check_operand(c_tensor, "c" if self.direction == "forward" else "dh", (m, wide), torch.bfloat16, device)
        if self.recipe == "mxfp8":
            self._check_scales(a_scales, "a_scales", m, k, device)
            self._check_scales(b_scales, "b_scales", n, k, device)
        else:
            self._value_error_if(a_scales is not None or b_scales is not None, "a_scales and b_scales apply to mxfp8 only")
        if self.direction == "dglu":
            self._check_operand(preactivation_tensor, "h", (m, 2 * n), torch.bfloat16, device)
            self._value_error_if((act_tensor is not None) != self.store_preactivation, "act_tensor exactly when store_preactivation")
            if act_tensor is not None:
                self._check_operand(act_tensor, "act", (m, n), torch.bfloat16, device)
        else:
            self._value_error_if(act_tensor is not None, "act_tensor applies to the dglu direction only")
            self._value_error_if((preactivation_tensor is not None) != self.store_preactivation, "preactivation_tensor exactly when store_preactivation")
            if self.store_preactivation:
                self._check_operand(preactivation_tensor, "preactivation", (m, n), torch.bfloat16, device)
        if self.scheduler == "counter":
            self._value_error_if(
                not isinstance(workspace, torch.Tensor) or workspace.dtype != torch.uint8 or workspace.numel() < CLAIM_WORKSPACE_BYTES,
                f"the counter scheduler needs a uint8 workspace of at least {CLAIM_WORKSPACE_BYTES} bytes, zeroed by the caller",
            )
            self._value_error_if(
                workspace.device != device or not workspace.is_contiguous() or workspace.data_ptr() % 4 != 0,
                f"the workspace must be a contiguous 4-byte aligned tensor on {device}",
            )
        else:
            self._value_error_if(workspace is not None, "workspace applies to scheduler='counter' only")
        self._check_shape(m, n, k)
        with device_context(device), stream_context(current_stream, device):
            stream = self._get_default_stream(current_stream)
            workspace_ptr = None if workspace is None else _pointer(cutlass.Uint8, workspace, 4)
            gated = self.store_preactivation
            if self.recipe == "bf16":
                tensors = (_as_mkl(a_tensor, m, k), _as_mkl(b_tensor, n, k), _as_mkl(c_tensor, m, wide))
                if self.direction == "dglu":
                    keywords = {"preactivation": (_as_mkl(act_tensor, m, n) if gated else None, _as_mkl(preactivation_tensor, m, 2 * n))}
                else:
                    keywords = {"preactivation": _as_mkl(preactivation_tensor, m, n)} if gated else {}
                with kernel_range("shared_expert_gemm"):
                    self._compiled_kernel(*tensors, stream, *self._workspace_arguments(workspace_ptr), **keywords)
                return
            h = _pointer(cutlass.BFloat16, preactivation_tensor, 16) if preactivation_tensor is not None else None
            if self.direction == "dglu":
                keywords = {"preactivation_ptr": (_pointer(cutlass.BFloat16, act_tensor, 16) if gated else None, h)}
            else:
                keywords = {"preactivation_ptr": h} if gated else {}
            with kernel_range("shared_expert_gemm"):
                self._compiled_kernel(
                    _pointer(cutlass.Float8E4M3FN, a_tensor, 16),
                    _pointer(cutlass.Float8E4M3FN, b_tensor, 16),
                    _pointer(cutlass.Float8E8M0FNU, a_scales, 32),
                    _pointer(cutlass.Float8E8M0FNU, b_scales, 32),
                    _pointer(cutlass.BFloat16, c_tensor, 16),
                    (m, n, k, 1),
                    stream,
                    *self._workspace_arguments(workspace_ptr),
                    **keywords,
                )


def _fake_mkl():
    return from_dlpack(torch.zeros((16, 16, 1), dtype=torch.bfloat16), assumed_align=16).mark_layout_dynamic(leading_dim=1)


_cache_of_SharedExpertGemm_objects = {}


def _cached(
    device, direction, recipe, scheduler, epilogue, store_preactivation, mma_tiler_mn, cluster_shape_mn, swizzle_size, raster_order, use_pdl, at_entry, clusters
):
    key = (
        get_device_type(),
        str(device),
        direction,
        recipe,
        scheduler,
        epilogue,
        store_preactivation,
        tuple(mma_tiler_mn),
        tuple(cluster_shape_mn),
        swizzle_size,
        raster_order,
        use_pdl,
        at_entry,
        clusters,
    )
    api = _cache_of_SharedExpertGemm_objects.get(key)
    if api is None:
        _logger.debug("shared expert GEMM: compiling a new kernel")
        api = SharedExpertGemm(
            direction, recipe, scheduler, epilogue, store_preactivation, mma_tiler_mn, cluster_shape_mn, swizzle_size, raster_order, use_pdl, at_entry, clusters
        )
        api.check_support()
        with torch.cuda.device(device):
            api.compile()
        _cache_of_SharedExpertGemm_objects[key] = api
    return api


@cudnn_api(stability="experimental")
def shared_expert_gemm_forward(
    a_tensor: Any,
    b_tensor: Any,
    c_tensor: Optional[Any] = None,
    a_scales: Optional[Any] = None,
    b_scales: Optional[Any] = None,
    preactivation_tensor: Optional[Any] = None,
    workspace: Optional[Any] = None,
    recipe: str = "bf16",
    scheduler: str = "clc",
    epilogue: str = "none",
    store_preactivation: bool = False,
    mma_tiler_mn: Tuple[int, int] = (256, 256),
    cluster_shape_mn: Tuple[int, int] = (2, 1),
    swizzle_size: int = 1,
    raster_order: str = "m",
    use_pdl: bool = False,
    launch_pdl_dependents_at_entry: bool = False,
    max_active_clusters: Optional[int] = None,
    current_stream: Optional[cuda.CUstream] = None,
) -> TupleDict:
    """C = A B^T [M, N] (epilogue "swiglu": the act [M, N / 2]; store_preactivation: also H [M, N]).

    Outputs are allocated unless passed in (pass them under graph capture; a base / tail pair passes the same ones). scheduler "counter": workspace is
    a uint8 tensor of shared_expert_gemm_workspace_size("counter") bytes, zeroed by the caller; use_pdl and
    launch_pdl_dependents_at_entry mark the tail and the base of a pair (see the module docstring)."""
    device = a_tensor.device
    with device_context(device), stream_context(current_stream, device):
        m, n = a_tensor.shape[0], b_tensor.shape[0]
        if c_tensor is None:
            c_tensor = torch.empty((m, n // 2 if epilogue == "swiglu" else n), dtype=torch.bfloat16, device=a_tensor.device)
        if store_preactivation and preactivation_tensor is None:
            preactivation_tensor = torch.empty((m, n), dtype=torch.bfloat16, device=a_tensor.device)
        api = _cached(
            a_tensor.device,
            "forward",
            recipe,
            scheduler,
            epilogue,
            store_preactivation,
            mma_tiler_mn,
            cluster_shape_mn,
            swizzle_size,
            raster_order,
            use_pdl,
            launch_pdl_dependents_at_entry,
            max_active_clusters,
        )
        api.execute(a_tensor, b_tensor, c_tensor, a_scales, b_scales, preactivation_tensor, None, workspace, current_stream)
        return TupleDict(c_tensor=c_tensor, preactivation_tensor=preactivation_tensor if store_preactivation else None)


@cudnn_api(stability="experimental")
def shared_expert_gemm_dglu_backward(
    a_tensor: Any,
    b_tensor: Any,
    h_tensor: Any,
    dh_tensor: Optional[Any] = None,
    act_tensor: Optional[Any] = None,
    a_scales: Optional[Any] = None,
    b_scales: Optional[Any] = None,
    workspace: Optional[Any] = None,
    recipe: str = "bf16",
    scheduler: str = "clc",
    store_act: bool = False,
    mma_tiler_mn: Tuple[int, int] = (256, 256),
    cluster_shape_mn: Tuple[int, int] = (2, 1),
    swizzle_size: int = 1,
    raster_order: str = "m",
    use_pdl: bool = False,
    launch_pdl_dependents_at_entry: bool = False,
    max_active_clusters: Optional[int] = None,
    current_stream: Optional[cuda.CUstream] = None,
) -> TupleDict:
    """SwiGLU backward of the shared expert's FC1: dH [M, 2I] from d_act = A B^T [M, I] (A: dY [M, H], B: W2 [I, H])
    and the forward's H [M, 2I]; store_act: also the act [M, I]. Scheduler and base / tail arguments as in
    shared_expert_gemm_forward."""
    device = a_tensor.device
    with device_context(device), stream_context(current_stream, device):
        m, n = a_tensor.shape[0], b_tensor.shape[0]
        if dh_tensor is None:
            dh_tensor = torch.empty((m, 2 * n), dtype=torch.bfloat16, device=a_tensor.device)
        if store_act and act_tensor is None:
            act_tensor = torch.empty((m, n), dtype=torch.bfloat16, device=a_tensor.device)
        api = _cached(
            a_tensor.device,
            "dglu",
            recipe,
            scheduler,
            "dswiglu",
            store_act,
            mma_tiler_mn,
            cluster_shape_mn,
            swizzle_size,
            raster_order,
            use_pdl,
            launch_pdl_dependents_at_entry,
            max_active_clusters,
        )
        api.execute(a_tensor, b_tensor, dh_tensor, a_scales, b_scales, h_tensor, act_tensor, workspace, current_stream)
        return TupleDict(dh_tensor=dh_tensor, act_tensor=act_tensor if store_act else None)
