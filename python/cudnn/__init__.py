# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import glob
import os
import sys
import sysconfig
import importlib


def is_windows():
    return sys.platform.startswith("win")


module_name = ".Release._compiled_module" if is_windows() else "._compiled_module"

_pybind_module = importlib.import_module(module_name, package=__name__)

symbols_to_import = [
    "backend_version",
    "backend_version_string",
    "get_last_error_string",
    "norm_forward_phase",
    "reduction_mode",
    "behavior_note",
    "cuda_graph_retention",
    "knob_type",
    "FRONTEND_KNOB_TYPE_BASE",
    "is_frontend_knob_type",
    "create_kernel_cache",
    "create_device_properties",
    "numerical_note",
    "build_plan_policy",
    "data_type",
    "tensor_reordering",
    "heur_mode",
    "tensor",
    "knob",
    "cudnnGraphNotSupportedError",
    "diagonal_alignment",
    "attention_implementation",
    "moe_grouped_matmul_mode",
    "scalar_type",
    "reshape_mode",
    "custom_reduction_identity",
]

for symbol_name in symbols_to_import:
    globals()[symbol_name] = getattr(_pybind_module, symbol_name)

# Built only when the extension was compiled with them.
_OPTIONAL_PYBIND_SYMBOLS = (
    "causal_conv1d_forward",
    "causal_conv1d_backward",
    "causal_conv1d_nwh_forward",
    "causal_conv1d_nwh_backward",
    "b2b_causal_conv1d_forward",
    "b2b_causal_conv1d_backward",
    "gnn_agg_op",
    "gnn_agg_hg_basis_post_forward",
    "gnn_agg_hg_basis_post_backward",
    "gnn_agg_simple_forward",
    "gnn_agg_simple_backward",
    "gnn_activation_op",
    "gnn_mha_gat_forward",
    "gnn_mha_gat_backward",
    "gnn_mha_gat_v2_forward",
    "gnn_mha_gat_v2_backward",
    "gnn_mha_simple_forward",
    "gnn_mha_simple_backward",
    "fft_causal_conv1d_forward",
    "fft_causal_conv1d_backward",
    "long_fft_causal_conv1d_get_buffer_sizes",
    "long_fft_causal_conv1d_forward",
    "long_fft_causal_conv1d_backward",
)
for _optional_symbol in _OPTIONAL_PYBIND_SYMBOLS:
    if hasattr(_pybind_module, _optional_symbol):
        globals()[_optional_symbol] = getattr(_pybind_module, _optional_symbol)


def sdpa_capabilities() -> frozenset:
    """Names of the SDPA binding capabilities this build of cudnn-frontend provides, as a frozenset of ``str``.

    Each name ``<cap>`` is a ``supports_<cap>`` flag of the native SDPA binder (``_SdpaThdBinder``): a packed (THD)
    split or stride contract the compiled extension honors -- ``"stats_stride_override"``, ``"nonpaged_packed_split"``,
    ``"paged_split_sink"``, ... A caller that needs one asks ``"<cap>" in cudnn.sdpa_capabilities()``; the binder's
    flags stay as they are, so a caller written against them keeps working. The set is append-only: a capability is
    never renamed or removed. Empty on a build without the binder. Host Python only: no device, no framework import.
    """
    binder = getattr(_pybind_module, "_SdpaThdBinder", None)
    if binder is None:
        return frozenset()
    names = []
    for attr in dir(binder):
        if attr.startswith("supports_") and getattr(binder, attr, False) is True:
            names.append(attr[len("supports_") :])
    return frozenset(names)


from ._handle import Handle, DeviceInfo

# Type alias for the annotations that reference ``cudnn.handle`` (a supplied handle
# is a cudnn.Handle, or a bare int for a framework-created foreign handle).
handle = Handle


def create_handle():
    """Create a cuDNN handle, returned as a first-class :class:`cudnn.Handle`.

    The Handle wraps the backend ``cudnnHandle_t`` and is bound to the current
    CUDA device. Anywhere the backend needs the raw ``cudnnHandle_t`` it is
    extracted explicitly via ``to_backend_handle()`` (grep it to trace every
    handoff) -- the Handle is never silently coerced to an int, so a Handle that
    reaches a binding unconverted fails loudly rather than being magically cast.
    """
    raw = _pybind_module.create_handle()
    ordinal = None
    try:
        from .frost.device import current_device

        ordinal = current_device()
    except Exception:
        ordinal = None  # no GPU visible / cuda-python absent: resolve lazily on .device
    # Seed the stream from the backend's actual stream (a fresh handle runs on
    # stream 0) so a python plan and a backend plan on this handle agree on the
    # stream, instead of the python side falling back to torch's current stream.
    return Handle(raw, ordinal, _pybind_module.get_stream(raw))


def set_stream(handle, stream):
    """Set the CUDA stream a cuDNN handle runs on (wraps the compiled ``cudnnSetStream``).

    ``cudnnSetStream`` is not free: for a non-null stream it issues several CUDA driver queries
    on every call (green-context detection, stream priority, priority range) to maintain cuDNN's
    internal per-priority stream pool, even when the stream is unchanged -- ~2.4us/call on
    Blackwell. Frameworks that call this before every ``execute`` pay it every iteration, so the
    :class:`cudnn.Handle` remembers its last stream and skips the backend call when it has not
    changed; a steady-state loop pays it once. (Assumes a Handle is not driven from two streams
    concurrently, which is the normal single-stream case; a caller that does needs its own handle
    per stream regardless.)
    """
    if not isinstance(handle, Handle):
        raise TypeError(f"cudnn.set_stream expects a cudnn.Handle (from cudnn.create_handle()), got {type(handle).__name__}")
    if handle.stream == stream:
        return
    if handle.backend_handle is not None:
        _pybind_module._raw_set_stream(handle.backend_handle, stream)
    handle.stream = stream


def get_stream(handle):
    """The CUDA stream a :class:`cudnn.Handle` runs on -- the cached ``Handle.stream``, no
    backend round-trip."""
    if not isinstance(handle, Handle):
        raise TypeError(f"cudnn.get_stream expects a cudnn.Handle (from cudnn.create_handle()), got {type(handle).__name__}")
    return handle.stream


def destroy_handle(handle):
    """Destroy a :class:`cudnn.Handle` (wraps the compiled binding). The backend handle is cleared
    after destruction so a reused Handle object cannot pass a released ``cudnnHandle_t`` back to
    C++ (a double-destroy or a later set_stream)."""
    if not isinstance(handle, Handle):
        raise TypeError(f"cudnn.destroy_handle expects a cudnn.Handle (from cudnn.create_handle()), got {type(handle).__name__}")
    backend = handle.backend_handle
    if backend is None:
        handle.stream = None
        return None
    _pybind_module._raw_destroy_handle(backend)
    handle.backend_handle = None
    handle.stream = None
    return None


from .datatypes import _library_type, _is_torch_tensor

__version__ = "1.36.0"
# Keep in sync with the JAX dependency minimum in pyproject.toml.
CUTEDSL_MIN_JAX_VERSION = (0, 9, 1)
CUTEDSL_MIN_JAX_VERSION_STR = ".".join(map(str, CUTEDSL_MIN_JAX_VERSION))


def _tensor(
    self,
    dim,
    stride,
    data_type=data_type.NOT_SET,
    is_virtual=False,
    is_pass_by_value=False,
    ragged_offset=None,
    reordering_type=tensor_reordering.NONE,
    name="",
    uid=-1,
    ragged_offset_multiplier=1,
):
    """
    Create a tensor.

    Args:
        dim (List[int]): The dimensions of the tensor.
        stride (List[int]): The strides of the tensor.
        data_type (cudnn.data_type): The data type of the tensor.
        is_virtual (bool): Flag indicating if the tensor is virtual.
        is_pass_by_value (bool): Flag indicating if the tensor is passed by value.
        ragged_offset (cudnn_tensor): The ragged offset tensor.
        reordering_type (cudnn.tensor_reordering): The reordering type of the tensor.
        name (str): The name of the tensor.
        ragged_offset_multiplier (int): Unit size of ragged offsets in tensor elements. A value of 1 means no multiplier.

    Returns:
        cudnn_tensor: The created tensor.
    """
    return self._make_tensor(
        dim=dim,
        stride=stride,
        data_type=_library_type(data_type),
        is_virtual=is_virtual,
        is_pass_by_value=is_pass_by_value,
        ragged_offset=ragged_offset,
        reordering_type=reordering_type,
        name=name,
        uid=uid,
        ragged_offset_multiplier=ragged_offset_multiplier,
    )


def _set_data_type(
    self,
    data_type=data_type.NOT_SET,
):
    return self._set_data_type(_library_type(data_type))


_pybind_module.tensor.set_data_type = _set_data_type
_pybind_module.backend_graph.tensor = _tensor


def load_cudnn():
    # First look at python site packages
    lib_path = glob.glob(os.path.join(sysconfig.get_path("purelib"), "nvidia/cudnn/bin/cudnn64_9.dll"))

    if lib_path:
        assert len(lib_path) == 1, f"Found {len(lib_path)} libcudnn.dll.x in nvidia-cudnn-cuXX."
        lib = ctypes.windll.LoadLibrary(lib_path[0])
    else:  # Fallback
        lib = ctypes.windll.LoadLibrary("cudnn64_9.dll")

    handle = ctypes.cast(lib._handle, ctypes.c_void_p).value
    _pybind_module._set_dlhandle_cudnn(handle)


def _cudnn_wheel_lib_on_sys_path():
    """The nvidia-cudnn-cuXX (or nvidia-cudnn-jit) wheel's libcudnn.so.x in any
    sys.path entry, for wheels installed outside purelib: ``pip install --user``,
    ``pip install --target`` plus PYTHONPATH, or the base environment of a
    ``--system-site-packages`` venv."""
    for sub in ("nvidia/cudnn/lib", "nvidia/cudnn_jit/lib"):
        for base in sys.path:
            # The import system only looks at str entries, so skip the rest too.
            if not base or not isinstance(base, str):
                continue
            lib_path = glob.glob(os.path.join(base, sub, "libcudnn.so.*[0-9]"))
            if lib_path:
                return lib_path
    return []


def _dlopen_cudnn():
    # Honor the dynamic linker search path before packaged cuDNN so local backend
    # builds can override the wheel dependency during development.
    for library_dir in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if not library_dir:
            continue
        for library_name in ("libcudnn.so.9", "libcudnn.so"):
            library_path = os.path.join(library_dir, library_name)
            if not os.path.exists(library_path):
                continue
            lib = ctypes.CDLL(library_path)
            handle = ctypes.cast(lib._handle, ctypes.c_void_p).value
            _pybind_module._set_dlhandle_cudnn(handle)
            return

    # Then look at python site packages
    lib_path = glob.glob(os.path.join(sysconfig.get_path("purelib"), "nvidia/cudnn/lib/libcudnn.so.*[0-9]"))

    if not lib_path:
        lib_path = glob.glob(os.path.join(sysconfig.get_path("purelib"), "nvidia/cudnn_jit/lib/libcudnn.so.*[0-9]"))

    if not lib_path:
        lib_path = _cudnn_wheel_lib_on_sys_path()

    if lib_path:
        assert len(lib_path) == 1, f"Found {len(lib_path)} libcudnn.so.x in nvidia-cudnn-cuXX."
        lib = ctypes.CDLL(lib_path[0])
    else:  # Fallback
        try:
            lib = ctypes.CDLL("libcudnn.so.9")
        except Exception:
            try:
                lib = ctypes.CDLL("libcudnn.so")
            except Exception:
                lib = None

    if lib is not None:
        handle = ctypes.cast(lib._handle, ctypes.c_void_p).value
        _pybind_module._set_dlhandle_cudnn(handle)


if is_windows():
    load_cudnn()
else:
    _dlopen_cudnn()

# The graph API: a Python-native IR with pluggable execution backends. The
# public ``cudnn.pygraph`` IS the Python class; the C++ graph builder stays
# internal at ``cudnn._pybind_module.backend_graph`` and is reached only through
# lowering (a graph is pure-Python or pure-C++, never mixed). Imported before
# .graph/.wrapper, which reference cudnn.pygraph at module load.
from .graph_types import NodeType, Tensor
from ._pygraph import pygraph, GraphContext
from .nodes import Node

from .graph import graph, jit, graph_cache
from . import reduction_modifiers

from typing import Any

_EAGER_PUBLIC_NAMES = (
    *symbols_to_import,
    *(symbol for symbol in _OPTIONAL_PYBIND_SYMBOLS if symbol in globals()),
    "create_handle",
    "destroy_handle",
    "get_stream",
    "set_stream",
    "Handle",
    "DeviceInfo",
    "__version__",
    "CUTEDSL_MIN_JAX_VERSION",
    "CUTEDSL_MIN_JAX_VERSION_STR",
    "NodeType",
    "Tensor",
    "pygraph",
    "GraphContext",
    "Node",
    "graph",
    "jit",
    "graph_cache",
    "reduction_modifiers",
    "sdpa_capabilities",
)
__all__ = [*_EAGER_PUBLIC_NAMES, "Graph", "wrapper"]

_OPTIONAL_DEPENDENCY_INSTALL_HINT = "Install with 'pip install nvidia-cudnn-frontend[cutedsl]'"
_MOE_EP_INSTALL_HINT = "Install with 'pip install " '"nvidia-cudnn-frontend[cutedsl,comm]" torch torch-c-dlpack-ext\''
_MOE_EP_OPTIONAL_IMPORTS = {
    "moe_ep",
    "BlockScaledTensor",
    "MoeEp",
    "MoeEpConfig",
    "MoeEpDataPathConfig",
    "MoeEpFc1WeightLayout",
    "MoeEpModelConfig",
    "MoeEpParallelConfig",
    "MoeEpAutotuneCandidateResult",
    "MoeEpAutotuneResult",
    "MoeEpBackwardWeightStaging",
    "MoeEpBackwardWeights",
    "MoeEpForwardWeightStaging",
    "MoeEpForwardWeights",
    "MoeEpNativeBackwardWeights",
    "MoeEpNativeDiscreteBackwardWeights",
    "MoeEpNativeDiscreteForwardWeights",
    "MoeEpNativeDiscreteWeight",
    "MoeEpNativeForwardWeights",
    "MoeEpNativeWeight",
    "MoeEpNativeWeightLayout",
    "MoeEpNativeWeightStorageMode",
    "MoeEpNvfp4BackwardWeights",
    "MoeEpNvfp4ForwardWeights",
    "MoeEpNvfp4FusedForwardWeights",
    "MoeEpTrainingBackwardOutputs",
    "MoeEpTrainingDiscreteWgradOutputs",
    "MoeEpTrainingForwardOutputs",
    "MoeEpTrainingWgradOperands",
    "MoeEpTrainingWgradOutputs",
    "MoeEpW4A8",
    "MoeEpW4A8MemoryPolicy",
    "MoeEpW4A8MemoryPlan",
    "MoeEpW4A8Weights",
    "MoeEpTrainingSavedState",
    "MoeEpTuningConfig",
    "MoeEpWgradLayout",
    "MoeFormat",
    "MoeTensor",
    "nvfp4_moe_ep_apply",
    "pack_backward_weights",
    "pack_forward_weights",
}
_OPTIONAL_DEPENDENCY_INSTALL_HINTS = {
    "AlignedHCABackward": "Install with 'pip install nvidia-cudnn-frontend[cutedsl,triton]' and install a CUDA-enabled torch build",
    "aligned_hca_backward_wrapper": "Install with 'pip install nvidia-cudnn-frontend[cutedsl,triton]' and install a CUDA-enabled torch build",
    "MhcProjectionBackward": "Install with pip install 'nvidia-cudnn-frontend[cutile,triton]' 'cuda-tile>=1.5' and install a CUDA-enabled torch build",
    "mhc_projection_backward": "Install with pip install 'nvidia-cudnn-frontend[cutile,triton]' 'cuda-tile>=1.5' and install a CUDA-enabled torch build",
    "RopeQDQInplace": "Install with 'pip install nvidia-cudnn-frontend[triton]' and install a CUDA-enabled torch build",
    "rope_qdq_inplace": "Install with 'pip install nvidia-cudnn-frontend[triton]' and install a CUDA-enabled torch build",
    "EngramGateSavedForward": "Install nvidia-cudnn-frontend[triton] and a CUDA-enabled torch build",
    "EngramGateSavedBackward": "Install nvidia-cudnn-frontend[triton] and a CUDA-enabled torch build",
    "engram_gate_saved_forward": "Install nvidia-cudnn-frontend[triton] and a CUDA-enabled torch build",
    "engram_gate_saved_backward": "Install nvidia-cudnn-frontend[triton] and a CUDA-enabled torch build",
    "Nvfp4AttentionQatBackward": "Install with 'pip install nvidia-cudnn-frontend[cutedsl,triton]' and install a CUDA-enabled torch build",
    "nvfp4_attention_qat_backward": "Install with 'pip install nvidia-cudnn-frontend[cutedsl,triton]' and install a CUDA-enabled torch build",
    "gated_attention_block": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
    "GdnDecodeFused": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
    "GdnVerifyFused": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
    "GdpBlockFused": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
    "SharedExpertDecode": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
    "AttentionGateQuantDecode": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
    "AttentionGateRowQuantDecode": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
    "Fp8ProjectionDecode": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
    "AddNormQuantDecode": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
    "NormPairQuantDecode": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
    "GatedNormQuantPrefill": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
    "SwigluFp4Decode": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
    "AttentionPrepareDecode": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
    "RowQuantizeFp4Decode": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
    "RowQuantizeFp8Decode": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
    "RowArgmaxDecode": "Install with 'pip install nvidia-cudnn-frontend[cutedsl]' and install a CUDA-enabled torch build",
}
_OPTIONAL_DEPENDENCY_INSTALL_HINTS.update({name: _MOE_EP_INSTALL_HINT for name in _MOE_EP_OPTIONAL_IMPORTS})

_LAZY_OPTIONAL_IMPORTS = {
    # the gated attention block (its package had no entry here, so `from cudnn import gated_attention_block_forward` failed)
    "gated_attention_block_forward": (".gated_attention_block", "gated_attention_block_forward"),
    "gated_attention_block_backward": (".gated_attention_block", "gated_attention_block_backward"),
    "GatedAttentionBlockFwd": (".gated_attention_block", "GatedAttentionBlockFwd"),
    "GatedAttentionBlockBwd": (".gated_attention_block", "GatedAttentionBlockBwd"),
    # the fused GDN decode / MTP verify step entries for SM100- and SM120-class parts: direct-call kernels with the FlashInfer Qwen 3.5 GDN block's
    # argument contract (also `cudnn.linear_attention.frost.GdnDecodeFused` / `GdnVerifyFused`); their FlashInfer backend registration is
    # the explicit import of `cudnn.linear_attention.frost.flashinfer_gdn_backend`, never reached from here
    "GdnDecodeFused": (".linear_attention.frost.gdn_decode_fused", "GdnDecodeFused"),
    "GdnVerifyFused": (".linear_attention.frost.gdn_verify_fused", "GdnVerifyFused"),
    # the fused GDP block (convolution, gates, the call-invariant recurrence, norm): one direct-call entry for prefill and decode
    "GdpBlockFused": (".linear_attention.frost.gdp_block_fused", "GdpBlockFused"),
    # the shared-expert decode kernel pair (bf16 shared expert next to a routed MoE, SM100-class parts): a direct-call entry like the GDN
    # steps (also `cudnn.moe.frost.SharedExpertDecode`)
    "SharedExpertDecode": (".moe.frost.shared_expert_decode", "SharedExpertDecode"),
    # the attention gate + quantize decode step (the sigmoid output gate of an attention block fused with the static E4M3 quantization of
    # the following projection's input, SM100-class parts): a direct-call entry like the steps above (also
    # `cudnn.attention_gate.frost.AttentionGateQuantDecode`)
    "AttentionGateQuantDecode": (".attention_gate.frost.gate_quant_decode", "AttentionGateQuantDecode"),
    # the attention gate + row quantize decode step (the sigmoid output gate of an attention block fused with the dynamic FP8 quantization
    # of the gated rows, each under its own scale -- E4M3 codes, one fp32 scale per row -- in one launch, SM100-class parts): a direct-call
    # entry like the steps above (also `cudnn.attention_gate.frost.AttentionGateRowQuantDecode`)
    "AttentionGateRowQuantDecode": (".attention_gate.frost.gate_row_quant_decode", "AttentionGateRowQuantDecode"),
    # the FP8 split-K projection for decode rows (E4M3 x E4M3 -> bf16, 1 .. 32 rows as one token tile and up to 8,192 rows as a grid of
    # token tiles, SM100-class parts): a direct-call entry like the GDN steps (also `cudnn.gemm.Fp8ProjectionDecode`, with its
    # `ProjectionGeometry` / `ProjectionForm`)
    "Fp8ProjectionDecode": (".gemm.frost.projection_decode.fp8_projection_decode", "Fp8ProjectionDecode"),
    # the add + RMSNorm + quantize decode step (the residual add, the RMSNorm and the quantization of the following projection's input --
    # bf16, FP8 E4M3 or NVFP4 -- in one launch, SM100-class parts): a direct-call entry like the steps above (also
    # `cudnn.norm.frost.AddNormQuantDecode`)
    "AddNormQuantDecode": (".norm.frost.add_norm_quant_decode", "AddNormQuantDecode"),
    # the norm pair + quantize decode step (two RMSNorms and the dynamic FP8 quantization of their outputs side by side under ONE scale
    # per row -- E4M3 codes of both halves, one fp32 scale per row -- in one launch, SM100-class parts): a direct-call entry like the
    # steps above (also `cudnn.norm.frost.NormPairQuantDecode`)
    "NormPairQuantDecode": (".norm.frost.norm_pair_quant_decode", "NormPairQuantDecode"),
    # the gated RMSNorm + quantize prefill step (the gated norm of a linear-attention layer per head of 128 with the static FP8
    # quantization of its output -- E4M3 codes, optionally the bf16 output beside them -- in one launch at prompt row counts, the bytes
    # of the fused decode step, SM100-class parts): a direct-call entry like the steps above (also
    # `cudnn.norm.frost.GatedNormQuantPrefill`)
    "GatedNormQuantPrefill": (".norm.frost.gated_norm_quant_prefill", "GatedNormQuantPrefill"),
    # the gate / up product of an FP4 MLP for decode rows with SiLU(gate) x up and the FP4 re-quantisation in one launch (block-scaled FP4
    # in and out, 1 .. 64 rows as one token tile and up to 8,192 rows as several, SM100-class parts): a direct-call entry like the steps
    # above (also `cudnn.gemm.SwigluFp4Decode`, with its `SwigluGeometry`)
    "SwigluFp4Decode": (".gemm.frost.swiglu_decode.swiglu_fp4_decode", "SwigluFp4Decode"),
    # the attention preparation decode step (per token the RMSNorm and the rotation of the query and key head rows, the gate rows copied
    # and the keys and values written into paged pools, in one launch, SM100-class parts): a direct-call entry like the steps above (also
    # `cudnn.attention_prepare.frost.AttentionPrepareDecode`, with its `AttentionPrepareGeometry`)
    "AttentionPrepareDecode": (".attention_prepare.frost.prepare_decode", "AttentionPrepareDecode"),
    # the FP4 row quantization decode step (the block-scaled FP4 quantization of bf16 rows under a global scale -- E2M1 codes, one E4M3
    # block scale per sixteen elements in the 128 x 4 scale layout -- in one launch, SM100-class parts): a direct-call entry like the
    # steps above (also `cudnn.row_quantize.frost.RowQuantizeFp4Decode`)
    "RowQuantizeFp4Decode": (".row_quantize.frost.row_quantize_fp4_decode", "RowQuantizeFp4Decode"),
    # the FP8 row quantization decode step (the dynamic FP8 quantization of bf16 rows, each under its own scale -- E4M3 codes, one fp32
    # scale per row: the row maximum over 448 with a floor -- in one launch, SM100-class parts): a direct-call entry like the steps
    # above (also `cudnn.row_quantize.frost.RowQuantizeFp8Decode`)
    "RowQuantizeFp8Decode": (".row_quantize.frost.row_quantize_fp8_decode", "RowQuantizeFp8Decode"),
    # the row argmax decode step (per row of a bf16 slab the lowest column of the row maximum, or the entry of an id table at that
    # column, in one launch, SM100-class parts): a direct-call entry like the steps above (also
    # `cudnn.row_argmax.frost.RowArgmaxDecode`)
    "RowArgmaxDecode": (".row_argmax.frost.row_argmax_decode", "RowArgmaxDecode"),
    "CompactGqaBackward": (".sdpa.bwd", "CompactGqaBackward"),
    "compact_gqa_backward": (".sdpa.bwd", "compact_gqa_backward"),
    "TailRoPEForward": (".rope", "TailRoPEForward"),
    "tail_rope": (".rope", "tail_rope"),
    "VisionRoPEBackward": (".rope", "VisionRoPEBackward"),
    "vision_rope_backward_wrapper": (".rope", "vision_rope_backward_wrapper"),
    "RopeQDQInplace": (".rope", "RopeQDQInplace"),
    "rope_qdq_inplace": (".rope", "rope_qdq_inplace"),
    "EngramGateSavedForward": (".engram", "EngramGateSavedForward"),
    "EngramGateSavedBackward": (".engram", "EngramGateSavedBackward"),
    "engram_gate_saved_forward": (".engram", "engram_gate_saved_forward"),
    "engram_gate_saved_backward": (".engram", "engram_gate_saved_backward"),
    # The gated attention block (a model-level FROST API): `import cudnn; cudnn.gated_attention_block.<name>` resolves the
    # package on first attribute access, like `gnn` / `moe_ep` below; it imports torch and cuda-python, so never eagerly here.
    "gated_attention_block": (".gated_attention_block", None),
    "gnn": (".gnn", None),
    "moe_ep": (".moe_ep", None),
    "BlockScaledTensor": (".moe_ep", "BlockScaledTensor"),
    "MoeEp": (".moe_ep", "MoeEp"),
    "MoeEpConfig": (".moe_ep", "MoeEpConfig"),
    "MoeEpDataPathConfig": (".moe_ep", "MoeEpDataPathConfig"),
    "MoeEpFc1WeightLayout": (".moe_ep", "MoeEpFc1WeightLayout"),
    "MoeEpModelConfig": (".moe_ep", "MoeEpModelConfig"),
    "MoeEpParallelConfig": (".moe_ep", "MoeEpParallelConfig"),
    "MoeEpAutotuneCandidateResult": (
        ".moe_ep",
        "MoeEpAutotuneCandidateResult",
    ),
    "MoeEpAutotuneResult": (".moe_ep", "MoeEpAutotuneResult"),
    "MoeEpBackwardWeightStaging": (".moe_ep", "MoeEpBackwardWeightStaging"),
    "MoeEpBackwardWeights": (".moe_ep", "MoeEpBackwardWeights"),
    "MoeEpForwardWeightStaging": (".moe_ep", "MoeEpForwardWeightStaging"),
    "MoeEpForwardWeights": (".moe_ep", "MoeEpForwardWeights"),
    "MoeEpNativeBackwardWeights": (".moe_ep", "MoeEpNativeBackwardWeights"),
    "MoeEpNativeDiscreteBackwardWeights": (
        ".moe_ep",
        "MoeEpNativeDiscreteBackwardWeights",
    ),
    "MoeEpNativeDiscreteForwardWeights": (
        ".moe_ep",
        "MoeEpNativeDiscreteForwardWeights",
    ),
    "MoeEpNativeDiscreteWeight": (".moe_ep", "MoeEpNativeDiscreteWeight"),
    "MoeEpNativeForwardWeights": (".moe_ep", "MoeEpNativeForwardWeights"),
    "MoeEpNativeWeight": (".moe_ep", "MoeEpNativeWeight"),
    "MoeEpNativeWeightLayout": (".moe_ep", "MoeEpNativeWeightLayout"),
    "MoeEpNativeWeightStorageMode": (
        ".moe_ep",
        "MoeEpNativeWeightStorageMode",
    ),
    "MoeEpNvfp4BackwardWeights": (".moe_ep", "MoeEpNvfp4BackwardWeights"),
    "MoeEpNvfp4ForwardWeights": (".moe_ep", "MoeEpNvfp4ForwardWeights"),
    "MoeEpNvfp4FusedForwardWeights": (".moe_ep", "MoeEpNvfp4FusedForwardWeights"),
    "MoeEpTrainingBackwardOutputs": (".moe_ep", "MoeEpTrainingBackwardOutputs"),
    "MoeEpTrainingDiscreteWgradOutputs": (
        ".moe_ep",
        "MoeEpTrainingDiscreteWgradOutputs",
    ),
    "MoeEpTrainingForwardOutputs": (".moe_ep", "MoeEpTrainingForwardOutputs"),
    "MoeEpTrainingWgradOperands": (
        ".moe_ep",
        "MoeEpTrainingWgradOperands",
    ),
    "MoeEpTrainingWgradOutputs": (".moe_ep", "MoeEpTrainingWgradOutputs"),
    "MoeEpW4A8": (".moe_ep", "MoeEpW4A8"),
    "MoeEpW4A8MemoryPolicy": (".moe_ep", "MoeEpW4A8MemoryPolicy"),
    "MoeEpW4A8MemoryPlan": (".moe_ep", "MoeEpW4A8MemoryPlan"),
    "MoeEpW4A8Weights": (".moe_ep", "MoeEpW4A8Weights"),
    "MoeEpTrainingSavedState": (".moe_ep", "MoeEpTrainingSavedState"),
    "MoeEpTuningConfig": (".moe_ep", "MoeEpTuningConfig"),
    "MoeEpWgradLayout": (".moe_ep", "MoeEpWgradLayout"),
    "MoeFormat": (".moe_ep", "MoeFormat"),
    "MoeTensor": (".moe_ep", "MoeTensor"),
    "nvfp4_moe_ep_apply": (".moe_ep", "nvfp4_moe_ep_apply"),
    "pack_backward_weights": (".moe_ep", "pack_backward_weights"),
    "pack_forward_weights": (".moe_ep", "pack_forward_weights"),
    "FlexAttentionBwd": (".flex_attention", "FlexAttentionBwd"),
    "FlexAttentionFwd": (".flex_attention", "FlexAttentionFwd"),
    "create_mask_plan": (".flex_attention", "create_mask_plan"),
    "flex_attn_func": (".flex_attention", "flex_attn_func"),
    "sdpa_torch": (".sdpa.fwd.torch_op", "sdpa"),
    "BSA": (".block_sparse_attention", "BSA"),
    "block_sparse_attention_forward": (".block_sparse_attention", "block_sparse_attention_forward"),
    "block_sparse_attention_fp8_forward": (".block_sparse_attention", "block_sparse_attention_fp8_forward"),
    "block_sparse_attention_backward": (".block_sparse_attention", "block_sparse_attention_backward"),
    "block_sparse_attention_backward_metadata": (".block_sparse_attention", "block_sparse_attention_backward_metadata"),
    "kpage_prepare_layout": (".block_sparse_attention", "kpage_prepare_layout"),
    "KPageLayout": (".block_sparse_attention", "KPageLayout"),
    "BsaBackwardMetadata": (".block_sparse_attention", "BsaBackwardMetadata"),
    "Nvfp4AttentionQatBackward": (".sdpa.bwd", "Nvfp4AttentionQatBackward"),
    "nvfp4_attention_qat_backward": (".sdpa.bwd", "nvfp4_attention_qat_backward"),
    "DSA": (".deepseek_sparse_attention", "DSA"),
    "AlignedHCABackward": (".deepseek_sparse_attention", "AlignedHCABackward"),
    "aligned_hca_backward_wrapper": (".deepseek_sparse_attention", "aligned_hca_backward_wrapper"),
    "CSA": (".csa", "CSA"),
    "CSACompressorForward": (".csa", "CSACompressorForward"),
    "CSACompressorBackward": (".csa", "CSACompressorBackward"),
    "csa_compressor_forward_wrapper": (".csa", "csa_compressor_forward_wrapper"),
    "csa_compressor_backward_wrapper": (".csa", "csa_compressor_backward_wrapper"),
    "NSA": (".native_sparse_attention", "NSA"),
    "GemmSwigluSm100": (".gemm.cutedsl.dense.swiglu", "GemmSwigluSm100"),
    "gemm_swiglu_wrapper_sm100": (
        ".gemm.cutedsl.dense.swiglu",
        "gemm_swiglu_wrapper_sm100",
    ),
    "gemm_swiglu_jax_sm100": (".gemm.cutedsl.dense.swiglu", "gemm_swiglu_jax_sm100"),
    "gemm_srelu_jax_sm100": (".gemm.cutedsl.dense.srelu", "gemm_srelu_jax_sm100"),
    "MhcProjectionBackward": (".gemm.mhc_projection_bwd", "MhcProjectionBackward"),
    "mhc_projection_backward": (".gemm.mhc_projection_bwd", "mhc_projection_backward"),
    "gemm_dsrelu_jax_sm100": (".gemm.cutedsl.dense.dsrelu", "gemm_dsrelu_jax_sm100"),
    "GemmSreluSm100": (".gemm.cutedsl.dense.srelu", "GemmSreluSm100"),
    "gemm_srelu_wrapper_sm100": (
        ".gemm.cutedsl.dense.srelu",
        "gemm_srelu_wrapper_sm100",
    ),
    "GemmDsreluSm100": (".gemm.cutedsl.dense.dsrelu", "GemmDsreluSm100"),
    "gemm_dsrelu_wrapper_sm100": (
        ".gemm.cutedsl.dense.dsrelu",
        "gemm_dsrelu_wrapper_sm100",
    ),
    "GemmAmaxSm100": (".gemm.cutedsl.dense.amax", "GemmAmaxSm100"),
    "gemm_amax_wrapper_sm100": (".gemm.cutedsl.dense.amax", "gemm_amax_wrapper_sm100"),
    "gemm_amax_jax_sm100": (".gemm.cutedsl.dense.amax", "gemm_amax_jax_sm100"),
    "GemmProjRopeMxfp8Bf16InSm100": (
        ".gemm.cutedsl.dense.proj_rope_mxfp8",
        "GemmProjRopeMxfp8Bf16InSm100",
    ),
    "GemmProjRopeMxfp8Mxfp8InSm100": (
        ".gemm.cutedsl.dense.proj_rope_mxfp8",
        "GemmProjRopeMxfp8Mxfp8InSm100",
    ),
    "gemm_proj_rope_mxfp8_wrapper_sm100": (
        ".gemm.cutedsl.dense.proj_rope_mxfp8",
        "gemm_proj_rope_mxfp8_wrapper_sm100",
    ),
    "gemm_proj_rope_mxfp8_jax_sm100": (
        ".gemm.cutedsl.dense.proj_rope_mxfp8",
        "gemm_proj_rope_mxfp8_jax_sm100",
    ),
    "RmsNormRhtAmaxSm100": (".rmsnorm_rht_amax", "RmsNormRhtAmaxSm100"),
    "rmsnorm_rht_amax_wrapper_sm100": (
        ".rmsnorm_rht_amax",
        "rmsnorm_rht_amax_wrapper_sm100",
    ),
    "Conv3dRmsNormSiluPadSm100": (
        ".conv.cutedsl",
        "Conv3dRmsNormSiluPadSm100",
    ),
    "Conv3dRmsNormSiluSm100": (
        ".conv.cutedsl",
        "Conv3dRmsNormSiluSm100",
    ),
    "Conv3dBiasResidualPadSm100": (
        ".conv.cutedsl",
        "Conv3dBiasResidualPadSm100",
    ),
    "CausalConv3dWithCacheSm100": (
        ".conv.cutedsl",
        "CausalConv3dWithCacheSm100",
    ),
    "Conv3dRawSm100": (
        ".conv.cutedsl",
        "Conv3dRawSm100",
    ),
    "RmsNormSiluPadSm100": (
        ".conv.cutedsl",
        "RmsNormSiluPadSm100",
    ),
    "pack_conv3d_weight_sm100": (
        ".conv.cutedsl",
        "pack_conv3d_weight_sm100",
    ),
    "pack_causal_conv3d_weight_sm100": (
        ".conv.cutedsl",
        "pack_causal_conv3d_weight_sm100",
    ),
    "conv3d_rmsnorm_silu_pad_wrapper_sm100": (
        ".conv.cutedsl",
        "conv3d_rmsnorm_silu_pad_wrapper_sm100",
    ),
    "conv3d_rmsnorm_silu_wrapper_sm100": (
        ".conv.cutedsl",
        "conv3d_rmsnorm_silu_wrapper_sm100",
    ),
    "conv3d_bias_residual_pad_wrapper_sm100": (
        ".conv.cutedsl",
        "conv3d_bias_residual_pad_wrapper_sm100",
    ),
    "causal_conv3d_with_cache_wrapper_sm100": (
        ".conv.cutedsl",
        "causal_conv3d_with_cache_wrapper_sm100",
    ),
    "conv3d_raw_wrapper_sm100": (
        ".conv.cutedsl",
        "conv3d_raw_wrapper_sm100",
    ),
    "rmsnorm_silu_pad_wrapper_sm100": (
        ".conv.cutedsl",
        "rmsnorm_silu_pad_wrapper_sm100",
    ),
    "grouped_gemm": (".gemm.cutedsl.grouped", None),
    "GroupedGemmSm100": (".gemm.cutedsl.grouped", "GroupedGemmSm100"),
    "grouped_gemm_wrapper_sm100": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_wrapper_sm100",
    ),
    "GroupedGemmSm90": (".gemm.cutedsl.grouped", "GroupedGemmSm90"),
    "grouped_gemm_wrapper_sm90": (".gemm.cutedsl.grouped", "grouped_gemm_wrapper_sm90"),
    "grouped_gemm_jax_sm100": (".gemm.cutedsl.grouped", "grouped_gemm_jax_sm100"),
    "grouped_gemm_glu_jax_sm100": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_glu_jax_sm100",
    ),
    "grouped_gemm_dglu_jax_sm100": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_dglu_jax_sm100",
    ),
    "grouped_gemm_dsrelu_jax_sm100": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_dsrelu_jax_sm100",
    ),
    "grouped_gemm_wgrad_jax_sm100": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_wgrad_jax_sm100",
    ),
    "grouped_gemm_quant_jax_forward": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_quant_jax_forward",
    ),
    "grouped_gemm_srelu_jax_forward": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_srelu_jax_forward",
    ),
    "grouped_gemm_glu_hadamard_jax_forward": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_glu_hadamard_jax_forward",
    ),
    "grouped_gemm_glu_hadamard_quant_jax_forward": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_glu_hadamard_quant_jax_forward",
    ),
    "discrete_grouped_gemm_swiglu_jax_sm100": (
        ".gemm.cutedsl.discrete_grouped",
        "discrete_grouped_gemm_swiglu_jax_sm100",
    ),
    "discrete_grouped_gemm_dswiglu_jax_sm100": (
        ".gemm.cutedsl.discrete_grouped",
        "discrete_grouped_gemm_dswiglu_jax_sm100",
    ),
    "GroupedGemmSwigluSm100": (".gemm.cutedsl.grouped", "GroupedGemmSwigluSm100"),
    "grouped_gemm_swiglu_wrapper_sm100": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_swiglu_wrapper_sm100",
    ),
    "GroupedGemmDswigluSm100": (".gemm.cutedsl.grouped", "GroupedGemmDswigluSm100"),
    "grouped_gemm_dswiglu_wrapper_sm100": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_dswiglu_wrapper_sm100",
    ),
    "GroupedGemmSreluSm100": (".gemm.cutedsl.grouped", "GroupedGemmSreluSm100"),
    "grouped_gemm_srelu_wrapper_sm100": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_srelu_wrapper_sm100",
    ),
    "GroupedGemmDsreluSm100": (".gemm.cutedsl.grouped", "GroupedGemmDsreluSm100"),
    "grouped_gemm_dsrelu_wrapper_sm100": (".gemm.cutedsl.grouped", "grouped_gemm_dsrelu_wrapper_sm100"),
    "hstu_attention_forward": (".hstu.hstu_attention", "hstu_attention_forward"),
    "hstu_attention_backward": (".hstu.hstu_attention", "hstu_attention_backward"),
    "hstu_lmsd_forward": (".hstu.hstu_lmsd", "hstu_lmsd_forward"),
    "hstu_lmsd_backward": (".hstu.hstu_lmsd", "hstu_lmsd_backward"),
    "GroupedGemmQuantSm100": (".gemm.cutedsl.grouped", "GroupedGemmQuantSm100"),
    "grouped_gemm_quant_wrapper_sm100": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_quant_wrapper_sm100",
    ),
    "GroupedGemmGluSm100": (".gemm.cutedsl.grouped", "GroupedGemmGluSm100"),
    "grouped_gemm_glu_wrapper_sm100": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_glu_wrapper_sm100",
    ),
    "GroupedGemmGluHadamardSm100": (
        ".gemm.cutedsl.grouped",
        "GroupedGemmGluHadamardSm100",
    ),
    "grouped_gemm_glu_hadamard_wrapper_sm100": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_glu_hadamard_wrapper_sm100",
    ),
    "GroupedGemmGluHadamardQuantSm100": (
        ".gemm.cutedsl.grouped",
        "GroupedGemmGluHadamardQuantSm100",
    ),
    "grouped_gemm_glu_hadamard_quant_wrapper_sm100": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_glu_hadamard_quant_wrapper_sm100",
    ),
    "GroupedGemmDgluSm100": (".gemm.cutedsl.grouped", "GroupedGemmDgluSm100"),
    "grouped_gemm_dglu_wrapper_sm100": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_dglu_wrapper_sm100",
    ),
    "GroupedGemmWgradSm100": (".gemm.cutedsl.grouped", "GroupedGemmWgradSm100"),
    "get_grouped_gemm_wgrad_workspace_size_sm100": (
        ".gemm.cutedsl.grouped",
        "get_grouped_gemm_wgrad_workspace_size_sm100",
    ),
    "grouped_gemm_wgrad_wrapper_sm100": (
        ".gemm.cutedsl.grouped",
        "grouped_gemm_wgrad_wrapper_sm100",
    ),
    "discrete_grouped_gemm": (".gemm.cutedsl.discrete_grouped", None),
    "DiscreteGroupedGemmSwigluSm100": (
        ".gemm.cutedsl.discrete_grouped",
        "DiscreteGroupedGemmSwigluSm100",
    ),
    "discrete_grouped_gemm_swiglu_wrapper_sm100": (
        ".gemm.cutedsl.discrete_grouped",
        "discrete_grouped_gemm_swiglu_wrapper_sm100",
    ),
    "DiscreteGroupedGemmDswigluSm100": (
        ".gemm.cutedsl.discrete_grouped",
        "DiscreteGroupedGemmDswigluSm100",
    ),
    "discrete_grouped_gemm_dswiglu_wrapper_sm100": (
        ".gemm.cutedsl.discrete_grouped",
        "discrete_grouped_gemm_dswiglu_wrapper_sm100",
    ),
}


def _load_optional_symbol(name: str) -> Any:
    module_name, attr_name = _LAZY_OPTIONAL_IMPORTS[name]
    try:
        module = importlib.import_module(module_name, package=__name__)
        value = module if attr_name is None else getattr(module, attr_name)
    except Exception as e:
        raise ImportError(_optional_dependency_message(name, e)) from e

    globals()[name] = value
    return value


# `cuda` (cuda-python) is deliberately NOT here: it is a separate dependency the
# `[cutedsl]` extra installs, so a missing `cuda` wants that install, not a DSL upgrade.
_DSL_STACK_MODULES = ("cutlass", "tvm_ffi", "nvidia_cutlass_dsl", "cudnn")


def _missing_non_dsl_module(error: BaseException):
    """Name of the missing module when the failure is a ModuleNotFoundError outside
    the CuTe DSL stack, else None.

    Walks the exception chain; the first ModuleNotFoundError decides. ``cudnn``
    counts as the DSL stack because a kernel package failing to import on an old
    DSL surfaces as a missing cudnn.* submodule.
    """
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, ModuleNotFoundError):
            name = error.name or ""
            top = name.split(".", 1)[0]
            return name if top and top not in _DSL_STACK_MODULES else None
        error = error.__cause__ or error.__context__
    return None


def _optional_dependency_message(name: str, error: Exception) -> str:
    install_hint = _OPTIONAL_DEPENDENCY_INSTALL_HINTS.get(name, _OPTIONAL_DEPENDENCY_INSTALL_HINT)
    # A DSL that is installed but below the floor must not be reported as a
    # missing dependency: "pip install [cutedsl]" would change nothing. The
    # converse holds too: a failure that is plainly NOT the DSL's -- a missing
    # third-party module such as torch -- must not be blamed on the DSL version
    # just because an old DSL happens to be installed.
    missing = _missing_non_dsl_module(error)
    if missing is not None:
        # Name the module: the install hint alone does not fetch a missing framework
        # (torch, jax) and only fetches cuda-python via the extra.
        return f"{name} requires the {missing!r} module, which is not installed. {install_hint}: {error}"
    try:
        from .frost.buffers import cutedsl_requirement_error

        too_old = cutedsl_requirement_error(name)
    except Exception:
        too_old = None
    if too_old is not None:
        return f"{too_old}: {error}"
    return f"{name} requires optional dependencies. {install_hint}: {error}"


def __getattr__(name: str) -> Any:
    if name in ("Graph", "wrapper"):
        _wrapper = importlib.import_module(".wrapper", __name__)
        globals()["wrapper"] = _wrapper
        globals()["Graph"] = _wrapper.Graph
        return globals()[name]

    if name in ("ops", "experimental"):
        # Use importlib rather than "from . import <name>" to avoid infinite
        # recursion. The cycle:
        #   1. cudnn.<name> accessed → __getattr__("<name>") fires
        #   2. "from . import <name>" → _handle_fromlist(cudnn, ["<name>"], ...)
        #   3. _handle_fromlist calls hasattr(cudnn, "<name>")
        #   4. not in __dict__ yet → __getattr__("<name>") again → goto 1
        # importlib.import_module bypasses _handle_fromlist entirely.
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module

    if name == "torch":
        # `import cudnn; cudnn.torch.install()` works like `import cudnn.torch`.
        # Deferred so `import cudnn` never
        # eagerly imports torch; the submodule raises its own descriptive error
        # when torch (or the 2.13+ flash-impl registry) is unavailable — which
        # is why this is NOT a _LAZY_OPTIONAL_IMPORTS entry: that path would
        # blame the `[cutedsl]` extra for a missing framework.
        _torch_mod = importlib.import_module(".torch", __name__)
        globals()["torch"] = _torch_mod
        return _torch_mod

    if name == "fla":
        # `import cudnn; cudnn.fla.accelerate_fla()` works like `import cudnn.fla`.
        # Deferred so `import cudnn` never eagerly imports torch / the FLA shim.
        _fla = importlib.import_module(".fla", __name__)
        globals()["fla"] = _fla
        return _fla

    if name in _LAZY_OPTIONAL_IMPORTS:
        return _load_optional_symbol(name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
