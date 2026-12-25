# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One pointer entry for dense per-tensor FP8 delta, dK / dV and dQ launches at D_QK in {128, 192}, D_V = 128."""

import pathlib
import threading

from typing import Optional

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver

from cudnn.frost.compiled_cache import compile_cached
from cudnn.frost.template_loader import load_template

from cudnn.sdpa.bwd.d128_contract import ABI_VERSION, WORKSPACE_SLACK
from cudnn.sdpa.bwd.kernels.sm100._d128_thd_chain import _origin_row, launch_thd_setup
from cudnn.sdpa.bwd.kernels.sm100._prepared_d128_common import _io, thd_carve, thd_lengths, thd_stats_view
from cudnn.sdpa.bwd.kernels.bprop_chain_common import dot_do_o_host
from cudnn.sdpa.bwd.kernels.sm100.fp8_pair.helpers import delta_d192_fp8_host as delta_host, delta_thd_host
from cudnn.sdpa.bwd.kernels.sm100.fp8_pair import contract as pair
from cudnn.frost.pdl import graph_pdl_default

EXP2_FMA_SPLIT_SMS = frozenset((100,))
K64_SMS = frozenset((107,))
SM107_LINE_PARAMS = (64, 8, 1)  # MMA K step, scheduler L2 budget (MiB), dependent launch of the dQ kernel
SPEC = globals().get("FROST_TEMPLATE_PARAMS")
HEAD_DIMS = (192, 128) if SPEC is None else (int(SPEC[0]), int(SPEC[1]))


def _sm107_line(spec):
    return len(spec) > 5 and spec[5] == SM107_LINE_PARAMS[0]


WIDE_DELTA = SPEC is not None and _sm107_line(SPEC)


def _spec(dqk, dv, sm, mx, window):
    """(D_QK, D_V, exp2 FMA split, block-scale mode, window): the kernel pair a prepared host is bound to."""
    base = (int(dqk), int(dv), int(sm) in EXP2_FMA_SPLIT_SMS, bool(mx), int(window))
    if int(sm) in (120, 121):
        return base + ("sm120",)
    line = SM107_LINE_PARAMS[:2] + (SM107_LINE_PARAMS[2] if graph_pdl_default() else 0,)
    return base + (line if int(sm) in K64_SMS and (int(dqk), int(dv)) == (192, 128) else ())


def _pair_modules(spec):
    """The FP8 pair's dK/dV and dQ template modules for ``spec`` (cached by the loader, so one rendering per spec)."""
    here = pathlib.Path(__file__).resolve()
    tag = f"sdpa_bwd_d{spec[0]}x{spec[1]}_{'mxfp8' if spec[3] else 'fp8'}{'_fma' if spec[2] else ''}_w{spec[4]}{'_k64_l2' + str(spec[6]) + ('_pdl' if spec[7] else '') if _sm107_line(spec) else ''}"
    return load_template(str(here.parent.parent / pair.DKDV_FILE), spec, tag=f"{tag}_dkdv"), load_template(
        str(here.parent.parent / pair.DQ_FILE), spec, tag=f"{tag}_dq"
    )


def _kernel_hosts(spec):
    here = pathlib.Path(__file__).resolve()
    if len(spec) == 6 and spec[5] == "sm120":
        from cudnn.sdpa.bwd.kernels.sm120.fp8 import contract as fp8
        from cudnn.sdpa.bwd.kernels.sm120.mxfp8 import contract as mxfp8

        fmt = "mxfp8" if spec[3] else "fp8"
        module = load_template(str(here.parent.parent / (mxfp8 if spec[3] else fp8).KERNEL_FILE), spec, tag=f"sdpa_bwd_sm120_{fmt}")
        return module.dkdv_host, module.dq_host
    if tuple(spec[:2]) == (512, 512) or (tuple(spec[:2]) == (256, 256) and not spec[3]):
        from cudnn.sdpa.bwd.kernels.sm100.d512_fp8 import contract as d512_fp8
        from cudnn.sdpa.bwd.kernels.sm100.d512_mxfp8 import contract as d512_mxfp8

        fmt = "mxfp8" if spec[3] else "fp8"
        module = load_template(str(here.parent.parent / (d512_mxfp8 if spec[3] else d512_fp8).KERNEL_FILE), spec, tag=f"sdpa_bwd_d{spec[0]}_{fmt}_w{spec[4]}")
        return module.dkdv_host, module.dq_host
    dkdv, dq = _pair_modules(spec)
    return dkdv.host, dq.host


def _specialized(spec):
    """The prepared-host module bound to ``spec``; its kernel bindings never change after import."""
    return load_template(
        __file__,
        spec,
        tag=f"sdpa_bwd_d{spec[0]}x{spec[1]}_{'mxfp8' if spec[3] else 'fp8'}{'_k64_l2' + str(spec[6]) + ('_pdl' if spec[7] else '') if _sm107_line(spec) else ''}_host",
    )


if SPEC is None:
    from cudnn.sdpa.bwd.kernels.sm100.fp8_pair.dkdv import host as dkdv_host
    from cudnn.sdpa.bwd.kernels.sm100.fp8_pair.dq import host as dq_host
else:
    dkdv_host = dq_host = None
_BIND_LOCK = threading.Lock()


def _bind():
    """Bind this module's kernel pair on the first compile; the pair is fixed by ``SPEC`` and never changes."""
    global dkdv_host, dq_host, delta_host
    with _BIND_LOCK:
        if dkdv_host is None:
            dkdv_host, dq_host = _kernel_hosts(tuple(SPEC))
            if len(SPEC) == 6 and SPEC[5] == "sm120":
                from cudnn.sdpa.bwd.kernels.sm120._fp8_common import delta_host as native_delta

                delta_host = native_delta


FP8_SCALARS = (
    "descale_q",
    "descale_k",
    "descale_v",
    "descale_s",
    "scale_s",
    "descale_o",
    "descale_dO",
    "descale_dP",
    "scale_dQ",
    "scale_dK",
    "scale_dV",
    "scale_dP",
)
FP8_AMAX = ("amax_dQ", "amax_dK", "amax_dV", "amax_dP")
_SCALAR_GEOMETRY = ((1,), (1,))


def workspace_layout(batch, heads, sq, split=1, heads_kv=0, skv=0, dqk=0, dv=0):
    """Return the aligned-payload-relative regions and the advertised allocation bytes: the fp32 delta rows over the
    128-rounded S_q and, under a dK / dV head split, the fp32 dK then dV partial planes ``[batch * split, 128-rounded
    S_kv, H_kv, D]``."""
    if any(type(n) is not int or n <= 0 for n in (batch, heads, sq, split)):
        raise ValueError("dense d192 fp8 workspace dimensions must be positive integers")
    if split > 1 and any(type(n) is not int or n <= 0 for n in (heads_kv, skv, dqk, dv)):
        raise ValueError("the dK / dV head split requires positive KV dimensions")
    rounded = (sq + 127) // 128 * 128
    regions = [(0, (batch, heads, rounded), (heads * rounded, rounded, 1))]
    total = 4 * batch * heads * rounded
    if split > 1:
        rows = (skv + 127) // 128 * 128
        for d in (dqk, dv):
            total = (total + 255) // 256 * 256
            regions.append((total, (split * batch, rows, heads_kv, d), (rows * heads_kv * d, heads_kv * d, d, 1)))
            total += 4 * split * batch * rows * heads_kv * d
    regions = tuple(regions)
    total += WORKSPACE_SLACK
    if total > 2**63 - 1:
        raise ValueError("dense d192 fp8 workspace exceeds the signed pointer range")
    return regions, total


def sf_geometry(batch, heads, rows, d=128):
    """(shape, strides) of a rowwise block-scale tensor viewed as (batch, head, 128-row tile, 4 per 128-wide group, 128) bytes."""
    tiles, groups = (int(rows) + 127) // 128, (int(d) + 127) // 128
    return ((int(batch), int(heads), tiles, 4 * groups, 128), (int(heads) * tiles * 512 * groups, tiles * 512 * groups, 512 * groups, 128, 1))


def sf_geometry_t(batch, heads, rows, d):
    """(shape, strides) of a columnwise block-scale tensor viewed as (128-row d tile, head plane, 128-row tile, 4, 128) bytes."""
    tiles, dtiles, planes = (int(rows) + 127) // 128, (int(d) + 127) // 128, int(batch) * int(heads)
    return ((dtiles, planes, tiles, 4, 128), (planes * tiles * 512, tiles * 512, 512, 128, 1))


@cute.jit
def _view(ptr: cute.Pointer, geometry: cutlass.Constexpr):
    return cute.make_tensor(ptr, cute.make_layout(geometry[0], stride=geometry[1]))


@cute.jit
def _optional_view(ptr: Optional[cute.Pointer]):
    if cutlass.const_expr(ptr is None):
        return None
    return _view(ptr, _SCALAR_GEOMETRY)


@cute.jit
def _scratch(payload: cutlass.Int64, region: cutlass.Constexpr):
    offset, shape, strides = region
    pointer = cute.make_ptr(cutlass.Float32, payload + cutlass.Int64(offset), cute.AddressSpace.gmem, assumed_align=256)
    return _view(pointer, (shape, strides))


@cute.jit
def host(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    do_ptr: cute.Pointer,
    lse_ptr: cute.Pointer,
    dq_ptr: cute.Pointer,
    dk_ptr: cute.Pointer,
    dv_ptr: cute.Pointer,
    descale_q_ptr: cute.Pointer,
    descale_k_ptr: cute.Pointer,
    descale_v_ptr: cute.Pointer,
    descale_s_ptr: cute.Pointer,
    scale_s_ptr: cute.Pointer,
    descale_o_ptr: cute.Pointer,
    descale_do_ptr: cute.Pointer,
    descale_dp_ptr: cute.Pointer,
    scale_dq_ptr: cute.Pointer,
    scale_dk_ptr: cute.Pointer,
    scale_dv_ptr: cute.Pointer,
    scale_dp_ptr: cute.Pointer,
    amax_dq_ptr: Optional[cute.Pointer],
    amax_dk_ptr: Optional[cute.Pointer],
    amax_dv_ptr: Optional[cute.Pointer],
    amax_dp_ptr: Optional[cute.Pointer],
    workspace: cutlass.Int64,
    scale: cutlass.Float32,
    geometry: cutlass.Constexpr,
    regions: cutlass.Constexpr,
    causal: cutlass.Constexpr[bool],
    ratio: cutlass.Constexpr[int],
    stream: driver.CUstream,
    split: cutlass.Constexpr[int] = 1,
):
    q = _view(q_ptr, geometry[0])
    k = _view(k_ptr, geometry[1])
    v = _view(v_ptr, geometry[2])
    o = _view(o_ptr, geometry[3])
    do = _view(do_ptr, geometry[4])
    lse = _view(lse_ptr, geometry[5])
    dq = _view(dq_ptr, geometry[6])
    dk = _view(dk_ptr, geometry[7])
    dv = _view(dv_ptr, geometry[8])
    descale_q, descale_k, descale_v = _view(descale_q_ptr, _SCALAR_GEOMETRY), _view(descale_k_ptr, _SCALAR_GEOMETRY), _view(descale_v_ptr, _SCALAR_GEOMETRY)
    descale_s, scale_s = _view(descale_s_ptr, _SCALAR_GEOMETRY), _view(scale_s_ptr, _SCALAR_GEOMETRY)
    descale_o, descale_do, descale_dp = _view(descale_o_ptr, _SCALAR_GEOMETRY), _view(descale_do_ptr, _SCALAR_GEOMETRY), _view(descale_dp_ptr, _SCALAR_GEOMETRY)
    scale_dq, scale_dk, scale_dv, scale_dp = (
        _view(scale_dq_ptr, _SCALAR_GEOMETRY),
        _view(scale_dk_ptr, _SCALAR_GEOMETRY),
        _view(scale_dv_ptr, _SCALAR_GEOMETRY),
        _view(scale_dp_ptr, _SCALAR_GEOMETRY),
    )
    amax_dq, amax_dk, amax_dv, amax_dp = _optional_view(amax_dq_ptr), _optional_view(amax_dk_ptr), _optional_view(amax_dv_ptr), _optional_view(amax_dp_ptr)
    payload = (workspace + cutlass.Int64(255)) & cutlass.Int64(-256)
    delta = _scratch(payload, regions[0])
    if cutlass.const_expr(WIDE_DELTA):
        delta_host(o, do, delta, descale_o, descale_do, amax_dq, amax_dk, amax_dv, amax_dp, stream, True)
    else:
        delta_host(o, do, delta, descale_o, descale_do, amax_dq, amax_dk, amax_dv, amax_dp, stream)
    dkdv_host(
        q,
        k,
        v,
        do,
        lse,
        delta,
        dk,
        dv,
        descale_q,
        descale_k,
        descale_v,
        descale_s,
        scale_s,
        descale_do,
        descale_dp,
        scale_dk,
        scale_dv,
        scale_dp,
        amax_dk,
        amax_dv,
        amax_dp,
        scale,
        causal,
        stream,
        ratio,
        # Only the SM100 pair's dK / dV host takes a split; the SM120 host this module also binds does not.
        **({"split": split, "dk_part": _scratch(payload, regions[1]), "dv_part": _scratch(payload, regions[2])} if cutlass.const_expr(split > 1) else {}),
    )
    dq_host(
        q,
        k,
        v,
        do,
        lse,
        delta,
        dq,
        descale_q,
        descale_k,
        descale_v,
        descale_s,
        scale_s,
        descale_do,
        descale_dp,
        scale_dq,
        scale_dp,
        amax_dq,
        None,
        scale,
        causal,
        stream,
        ratio,
    )


def compile_host(geometry, regions, grad_dtype, causal, sm, amax_requested, dqk=192, dv=128, ratio=1, window=0, input_dtype=cutlass.Float8E4M3FN, split=1):
    """Compile from declarations only; addresses and scale remain runtime slots."""
    spec = _spec(dqk, dv, sm, False, window)
    if input_dtype == cutlass.Float8E5M2:
        spec += ("e5m2",)
    if spec != SPEC:
        return _specialized(spec).compile_host(geometry, regions, grad_dtype, causal, sm, amax_requested, dqk, dv, ratio, window, input_dtype, split)
    _bind()
    head_dims = spec[:2]
    types = [input_dtype] * 5 + [cutlass.Float32] + [grad_dtype] * 3
    args = [cute.runtime.make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=4 if i == 5 else 16) for i, t in enumerate(types)]
    args += [cute.runtime.make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4) for _ in FP8_SCALARS]
    args += [cute.runtime.make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4) if requested else None for requested in amax_requested]
    return compile_cached(
        host,
        *args,
        cutlass.Int64(0),
        cutlass.Float32(1),
        geometry,
        regions,
        bool(causal),
        int(ratio),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        int(split),
        options=f"--enable-tvm-ffi --gpu-arch sm_{sm}a",
        cache_key=repr(
            (
                "sdpa_bwd_sm100_d192_fp8",
                ABI_VERSION,
                str(input_dtype),
                geometry,
                regions,
                str(grad_dtype),
                bool(causal),
                sm,
                tuple(amax_requested),
                head_dims,
                int(ratio),
                int(window),
                int(split),
            )
        ),
        symbol="frost_sdpa_bwd_sm100_d192_fp8_prepared",
    )


@cute.jit
def host_mx(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    do_ptr: cute.Pointer,
    lse_ptr: cute.Pointer,
    dq_ptr: cute.Pointer,
    dk_ptr: cute.Pointer,
    dv_ptr: cute.Pointer,
    qt_ptr: cute.Pointer,
    kt_ptr: cute.Pointer,
    dot_ptr: cute.Pointer,
    do16_ptr: cute.Pointer,
    sfq_ptr: cute.Pointer,
    sfqt_ptr: cute.Pointer,
    sfk_ptr: cute.Pointer,
    sfkt_ptr: cute.Pointer,
    sfv_ptr: cute.Pointer,
    sfdo_ptr: cute.Pointer,
    sfdot_ptr: cute.Pointer,
    amax_dq_ptr: Optional[cute.Pointer],
    amax_dk_ptr: Optional[cute.Pointer],
    amax_dv_ptr: Optional[cute.Pointer],
    workspace: cutlass.Int64,
    scale: cutlass.Float32,
    geometry: cutlass.Constexpr,
    sf_geoms: cutlass.Constexpr,
    regions: cutlass.Constexpr,
    causal: cutlass.Constexpr[bool],
    ratio: cutlass.Constexpr[int],
    stream: driver.CUstream,
):
    """The block-scale (MXFP8) chain: delta from the half O / dO, then the dK/dV and dQ kernels over the fp8 payloads, their transposed copies and the seven scale tensors."""
    q, k, v = _view(q_ptr, geometry[0]), _view(k_ptr, geometry[1]), _view(v_ptr, geometry[2])
    o16, do = _view(o_ptr, geometry[3]), _view(do_ptr, geometry[4])
    lse = _view(lse_ptr, geometry[5])
    dq, dk, dv = _view(dq_ptr, geometry[6]), _view(dk_ptr, geometry[7]), _view(dv_ptr, geometry[8])
    qt, kt, dot = _view(qt_ptr, geometry[0]), _view(kt_ptr, geometry[1]), _view(dot_ptr, geometry[4])
    do16 = _view(do16_ptr, geometry[3])
    sf_q, sf_qt = _view(sfq_ptr, sf_geoms[0]), _view(sfqt_ptr, sf_geoms[1])
    sf_k, sf_kt = _view(sfk_ptr, sf_geoms[2]), _view(sfkt_ptr, sf_geoms[3])
    sf_v, sf_do, sf_dot = _view(sfv_ptr, sf_geoms[4]), _view(sfdo_ptr, sf_geoms[5]), _view(sfdot_ptr, sf_geoms[6])
    amax_dq, amax_dk, amax_dv = _optional_view(amax_dq_ptr), _optional_view(amax_dk_ptr), _optional_view(amax_dv_ptr)
    payload = (workspace + cutlass.Int64(255)) & cutlass.Int64(-256)
    delta = _scratch(payload, regions[0])
    if cutlass.const_expr(len(SPEC) == 6 and SPEC[5] == "sm120"):
        delta_host(o16, do16, delta, None, None, amax_dq, amax_dk, amax_dv, None, stream)
    else:
        dot_do_o_host(o16, do16, delta, None, None, 128, HEAD_DIMS[0], HEAD_DIMS[1], 64, False, False, stream)
    dkdv_host(
        q,
        k,
        v,
        do,
        lse,
        delta,
        dk,
        dv,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        amax_dk,
        amax_dv,
        None,
        scale,
        causal,
        stream,
        ratio,
        qt=qt,
        dot=dot,
        sf_q=sf_q,
        sf_qt=sf_qt,
        sf_k=sf_k,
        sf_v=sf_v,
        sf_do=sf_do,
        sf_dot=sf_dot,
    )
    dq_host(
        q,
        k,
        v,
        do,
        lse,
        delta,
        dq,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        amax_dq,
        None,
        scale,
        causal,
        stream,
        ratio,
        kt=kt,
        sf_q=sf_q,
        sf_do=sf_do,
        sf_k=sf_k,
        sf_kt=sf_kt,
        sf_v=sf_v,
    )


def compile_host_mx(geometry, sf_geoms, regions, out_dtype, causal, sm, ratio=1, dqk=128, dv=128, window=0, amax_requested=(False, False, False)):
    """Compile the block-scale chain from declarations only; the kernel templates run in block-scale mode with a left sliding window of ``window`` keys (0 = none)."""
    if any(amax_requested) and sm not in (120, 121):
        raise NotImplementedError("MXFP8 gradient amax outputs require the native SM120/SM121 path")
    spec = _spec(dqk, dv, sm, True, window)
    if spec != SPEC:
        return _specialized(spec).compile_host_mx(geometry, sf_geoms, regions, out_dtype, causal, sm, ratio, dqk, dv, window, amax_requested)
    _bind()
    head_dims = spec[:2]
    fp8 = cutlass.Float8E4M3FN
    types = (fp8, fp8, fp8, out_dtype, fp8, cutlass.Float32, out_dtype, out_dtype, out_dtype, fp8, fp8, fp8, out_dtype) + (cutlass.Int8,) * 7
    args = [cute.runtime.make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=4 if i == 5 else 16) for i, t in enumerate(types)]
    args += [cute.runtime.make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4) if requested else None for requested in amax_requested]
    return compile_cached(
        host_mx,
        *args,
        cutlass.Int64(0),
        cutlass.Float32(1),
        geometry,
        sf_geoms,
        regions,
        bool(causal),
        int(ratio),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        options=f"--enable-tvm-ffi --gpu-arch sm_{sm}a",
        cache_key=repr(
            (
                "sdpa_bwd_sm100_d192_mxfp8_amax_v1",
                ABI_VERSION,
                tuple(amax_requested),
                geometry,
                sf_geoms,
                regions,
                str(out_dtype),
                bool(causal),
                sm,
                head_dims,
                int(ratio),
                int(window),
            )
        ),
        symbol="frost_sdpa_bwd_sm100_d192_mxfp8_prepared",
    )


# ---------------------------------------------------------------------------------------------------- packed THD (D128 pair)
@cute.jit
def host_thd(
    t_q: cutlass.Int64,
    t_kv: cutlass.Int64,
    t_q_phys: cutlass.Int64,
    t_kv_phys: cutlass.Int64,
    max_sq: cutlass.Int64,
    max_skv: cutlass.Int64,
    stats_head_stride: cutlass.Int64,
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    do_ptr: cute.Pointer,
    stats_ptr: cute.Pointer,
    dq_ptr: cute.Pointer,
    dk_ptr: cute.Pointer,
    dv_ptr: cute.Pointer,
    q_lens_ptr: cute.Pointer,
    kv_lens_ptr: cute.Pointer,
    descale_q_ptr: cute.Pointer,
    descale_k_ptr: cute.Pointer,
    descale_v_ptr: cute.Pointer,
    descale_s_ptr: cute.Pointer,
    scale_s_ptr: cute.Pointer,
    descale_o_ptr: cute.Pointer,
    descale_do_ptr: cute.Pointer,
    descale_dp_ptr: cute.Pointer,
    scale_dq_ptr: cute.Pointer,
    scale_dk_ptr: cute.Pointer,
    scale_dv_ptr: cute.Pointer,
    scale_dp_ptr: cute.Pointer,
    amax_dq_ptr: Optional[cute.Pointer],
    amax_dk_ptr: Optional[cute.Pointer],
    amax_dv_ptr: Optional[cute.Pointer],
    amax_dp_ptr: Optional[cute.Pointer],
    ro_q_ptr: Optional[cute.Pointer],
    ro_k_ptr: Optional[cute.Pointer],
    ro_v_ptr: Optional[cute.Pointer],
    ro_o_ptr: Optional[cute.Pointer],
    ro_do_ptr: Optional[cute.Pointer],
    ro_dq_ptr: Optional[cute.Pointer],
    ro_dk_ptr: Optional[cute.Pointer],
    ro_dv_ptr: Optional[cute.Pointer],
    ro_stats_ptr: Optional[cute.Pointer],
    workspace: cutlass.Int64,
    scale: cutlass.Float32,
    lens_form: cutlass.Int32,
    config: cutlass.Constexpr,
    origin_specs: cutlass.Constexpr,
    causal: cutlass.Constexpr[bool],
    stream: driver.CUstream,
):
    """Packed THD chain on the FP8 pair: shared setup (prefixes, port origins, seven clipped maps per sequence), the compact
    delta, then the dK / dV and dQ kernels on 3D (tile, head, sequence) grids.  No host reads, copies or allocation."""
    batch, heads, heads_kv, token_major = config
    dqk, dv_dim = HEAD_DIMS
    q, k, v = _io(q_ptr, t_q_phys, heads, dqk), _io(k_ptr, t_kv_phys, heads_kv, dqk), _io(v_ptr, t_kv_phys, heads_kv, dv_dim)
    o, do = _io(o_ptr, t_q_phys, heads, dv_dim), _io(do_ptr, t_q_phys, heads, dv_dim)
    dq, dk, dv = _io(dq_ptr, t_q_phys, heads, dqk), _io(dk_ptr, t_kv_phys, heads_kv, dqk), _io(dv_ptr, t_kv_phys, heads_kv, dv_dim)
    stats = thd_stats_view(stats_ptr, t_q_phys, heads, stats_head_stride, token_major)
    descale_q, descale_k, descale_v = _view(descale_q_ptr, _SCALAR_GEOMETRY), _view(descale_k_ptr, _SCALAR_GEOMETRY), _view(descale_v_ptr, _SCALAR_GEOMETRY)
    descale_s, scale_s = _view(descale_s_ptr, _SCALAR_GEOMETRY), _view(scale_s_ptr, _SCALAR_GEOMETRY)
    descale_o, descale_do, descale_dp = _view(descale_o_ptr, _SCALAR_GEOMETRY), _view(descale_do_ptr, _SCALAR_GEOMETRY), _view(descale_dp_ptr, _SCALAR_GEOMETRY)
    scale_dq, scale_dk, scale_dv, scale_dp = (
        _view(scale_dq_ptr, _SCALAR_GEOMETRY),
        _view(scale_dk_ptr, _SCALAR_GEOMETRY),
        _view(scale_dv_ptr, _SCALAR_GEOMETRY),
        _view(scale_dp_ptr, _SCALAR_GEOMETRY),
    )
    amax_dq, amax_dk, amax_dv, amax_dp = _optional_view(amax_dq_ptr), _optional_view(amax_dk_ptr), _optional_view(amax_dv_ptr), _optional_view(amax_dp_ptr)
    _, delta, meta, origins, maps = thd_carve(workspace, batch, heads, t_q, 0)
    ro_ptrs = (ro_q_ptr, ro_k_ptr, ro_v_ptr, ro_o_ptr, ro_do_ptr, ro_dq_ptr, ro_dk_ptr, ro_dv_ptr, ro_stats_ptr)
    q_lens, kv_lens, ro = thd_lengths(q_lens_ptr, kv_lens_ptr, ro_ptrs, batch)
    dkdv_module, dq_module = _pair_modules(tuple(SPEC))
    templates = dkdv_module.thd_templates(q, k, v, do, dq, dk, dv)
    launch_thd_setup(templates, q, k, v, do, dq, dk, dv, meta, origins, maps, q_lens, kv_lens, ro, origin_specs, lens_form, batch, stream, dq_origin=True)
    delta_thd_host(
        o,
        do,
        delta,
        descale_o,
        descale_do,
        amax_dq,
        amax_dk,
        amax_dv,
        amax_dp,
        meta,
        origins,
        cutlass.Int32(max_sq),
        _origin_row(origin_specs, 3),
        _origin_row(origin_specs, 4),
        stream,
    )
    grad_dtype = dq.element_type
    stats_origin = _origin_row(origin_specs, 8)
    dkdv_module.host_thd(
        templates,
        stats,
        delta,
        maps,
        meta,
        origins,
        descale_q,
        descale_k,
        descale_v,
        descale_s,
        scale_s,
        descale_do,
        descale_dp,
        scale_dk,
        scale_dv,
        scale_dp,
        amax_dk,
        amax_dv,
        amax_dp,
        cutlass.Int32(max_sq),
        cutlass.Int32(max_skv),
        heads_kv,
        stats_origin,
        scale,
        causal,
        grad_dtype,
        stream,
        heads // heads_kv,
    )
    dq_module.host_thd(
        templates,
        stats,
        delta,
        maps,
        meta,
        origins,
        descale_q,
        descale_k,
        descale_v,
        descale_s,
        scale_s,
        descale_do,
        descale_dp,
        scale_dq,
        scale_dp,
        amax_dq,
        None,
        cutlass.Int32(max_sq),
        cutlass.Int32(max_skv),
        heads,
        stats_origin,
        scale,
        causal,
        grad_dtype,
        stream,
        heads // heads_kv,
    )


def compile_host_thd(config, origin_specs, origin_dtypes, grad_dtype, causal, sm, amax_requested, d=128, window=0):
    """Compile the packed chain (D_QK = D_V = ``d``, left window of ``window`` keys) from declarations only; capacities,
    envelopes and addresses are runtime slots."""
    spec = _spec(d, d, sm, False, window)
    if spec != SPEC:
        return _specialized(spec).compile_host_thd(config, origin_specs, origin_dtypes, grad_dtype, causal, sm, amax_requested, d, window)
    fp8 = cutlass.Float8E4M3FN
    types = [fp8] * 5 + [cutlass.Float32] + [grad_dtype] * 3 + [cutlass.Int32] * 2
    args = [cute.runtime.make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=4 if i == 5 or i >= 9 else 16) for i, t in enumerate(types)]
    args += [cute.runtime.make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4) for _ in FP8_SCALARS]
    args += [cute.runtime.make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4) if requested else None for requested in amax_requested]
    ro_types = {"int32": (cutlass.Int32, 4), "int64": (cutlass.Int64, 8)}
    args += [
        None if name is None else cute.runtime.make_ptr(ro_types[name][0], 16, cute.AddressSpace.gmem, assumed_align=ro_types[name][1])
        for name in origin_dtypes
    ]
    key = ("sdpa_bwd_sm100_d128_fp8_pair_thd", ABI_VERSION, config, origin_specs, origin_dtypes, str(grad_dtype), bool(causal), sm, tuple(amax_requested), spec)
    return compile_cached(
        host_thd,
        *([cutlass.Int64(0)] * 7),
        *args,
        cutlass.Int64(0),
        cutlass.Float32(1),
        cutlass.Int32(0),
        config,
        origin_specs,
        bool(causal),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        options=f"--enable-tvm-ffi --gpu-arch sm_{sm}a",
        cache_key=repr(key),
        symbol="frost_sdpa_bwd_sm100_d128_fp8_thd_prepared",
    )
