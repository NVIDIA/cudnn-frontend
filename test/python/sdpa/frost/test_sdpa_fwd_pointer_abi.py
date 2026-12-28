# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Boundary contracts of the explicit f16/bf16 SDPA host entry."""

import math
from pathlib import Path

import pytest
import torch

from frost_test_utils import launch_f16, requires_blackwell, requires_dsl, requires_pre_rubin_blackwell

pytestmark = [pytest.mark.L0, requires_dsl]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "host_attr,flag", [("_host", None), ("_host_prepared", "_prepared_fp8"), ("_host_prepared", "_prepared_mxfp8"), ("_host_thd_split", "packed_thd_split")]
)
def test_host_order_reused_but_each_compiled_wrapper_still_checked(monkeypatch, host_attr, flag):
    """Template metadata may be shared; mutable plan lists and compiled ABI checks may not."""
    from types import SimpleNamespace

    from cudnn.sdpa.fwd import prepared

    def host(q, tile: "Constexpr", stream):
        pass

    def compiled(q, stream):
        pass

    def new_entry(q, extra, stream):
        pass

    km = SimpleNamespace(__name__="test_host", _host=host, _host_prepared=host, _host_thd_split=host)
    api = SimpleNamespace(_k_mod=km, _compiled_kernel=compiled, **({flag: True} if flag else {}))
    monkeypatch.setattr(prepared, "positional_entry", lambda fn: fn)
    _, _, order = prepared._positional_order(api)
    order.clear()
    signature = prepared.inspect.signature

    def no_repeat_host(entry):
        assert entry is not host, "Repeated immutable template-host inspection"
        return signature(entry)

    monkeypatch.setattr(prepared.inspect, "signature", no_repeat_host)
    assert prepared._positional_order(api) == (compiled, compiled, ["q", "stream"])
    api._compiled_kernel = new_entry
    with pytest.raises(NotImplementedError, match="disagrees with the compiled wrapper"):
        prepared._positional_order(api)
    setattr(km, host_attr, new_entry)
    assert prepared._positional_order(api) == (new_entry, new_entry, ["q", "extra", "stream"])


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "module,entry",
    [("prepared_host", n) for n in ("host", "paged_host", "bias_host", "fp8_host", "fp8_paged_host")] + [("prepared_mxfp8_host", "host")],
)
def test_sm120_prepared_host_entries_end_with_stream(module, entry):
    """The positional launcher reads the runtime slots of every SM120 prepared host and requires ``stream`` last."""
    import importlib

    from cudnn.sdpa.fwd import prepared

    host = getattr(importlib.import_module(f"cudnn.sdpa.fwd.kernels.sm120.{module}"), entry)
    assert prepared._host_parameter_order(host)[-1] == "stream"


def _load(arch, template, d_qk, d_v, **overrides):
    from cudnn.frost.template_loader import load_template
    from cudnn.sdpa.fwd import api_dsl
    from cudnn.sdpa.fwd.config_sm100 import TemplateParams

    values = dict(dtype_qkv=3, seq_kv_lens_present=True, cta_mma=1 if template.startswith("decode") else 2)
    if template == "decode_d256_f16":
        values["decode_q_tile"] = 16
    values.update(overrides)
    folders = {
        "decode_d128_f16": "d128_f16_single_q",
        "decode_d256_f16": "d256_f16_swap_ab",
        "prefill_d128_f16": "d128_f16_multi_q",
        "prefill_d192_d128_f16": "d192_f16_multi_q",
        "prefill_d256_f16": "d256_f16_lookahead",
        "prefill_d512_f16": "d512_f16_role_split",
        "prefill_d128_mxfp8": "d128_mxfp8_multi_q",
        "prefill_d192_d128_mxfp8": "d192_mxfp8_multi_q",
        "prefill_d256_mxfp8": "d256_mxfp8_single_q",
        "prefill_d512_mxfp8": "d512_mxfp8_slice_recompute" if arch == "sm100" else "d512_mxfp8_role_split",
    }
    path = Path(api_dsl.__file__).parent / "kernels" / arch / folders[template] / "kernel.py"
    return load_template(str(path), TemplateParams(**values), tag=f"pointer_abi_{arch}_{template}_{d_qk}_{d_v}")


# The f16/bf16 hosts the direct tests drive through ``launch_f16``: (arch tree, kernel file, d_qk, d_v).
_F16_HOSTS = [
    ("sm100", "decode_d128_f16", 128, 128),
    ("sm100", "decode_d256_f16", 256, 256),
    ("sm100", "prefill_d128_f16", 128, 128),
    ("sm100", "prefill_d192_d128_f16", 192, 128),
    ("sm100", "prefill_d256_f16", 256, 256),
    ("sm100", "prefill_d512_f16", 512, 512),
    ("sm107", "prefill_d128_f16", 128, 128),
    ("sm107", "prefill_d192_d128_f16", 192, 128),
    ("sm107", "prefill_d512_f16", 512, 512),
    ("sm107", "decode_d256_f16", 256, 256),
]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("arch,template,d_qk,d_v", _F16_HOSTS)
def test_direct_launcher_fills_every_required_slot_of_the_host(arch, template, d_qk, d_v):
    """``launch_f16`` is the direct tests' binder for the explicit host ABI.  Its signature filter DROPS a keyword the host
    does not carry, but it cannot invent one the host requires: a slot appended to a host without a Python default (the
    d128 prefill hosts' ten score / bias / kv_mask / inv_scale slots, explicit so the compiled host persists) is a
    ``TypeError`` at the call unless the launcher names it.  Pinned on the host for every f16 host of both arch trees:
    the keyword set is captured through a recorder standing in for the compiled callable (CPU tensors supply the strides
    and addresses; nothing is compiled or launched) and compared with the host's required runtime slots."""
    import inspect

    try:
        mod = _load(arch, template, d_qk, d_v)
    except NotImplementedError as e:
        if "sm_107a" in str(e):
            pytest.skip(str(e))  # Rule 7: below the sm_107a DSL floor the Rubin host declines typed; the pin runs where it loads
        raise
    host_params = inspect.signature(mod._host).parameters
    required = [n for n, p in host_params.items() if "Constexpr" not in str(p.annotation) and p.default is inspect.Parameter.empty]
    b, h, sq, skv = 1, 2, 4, 256  # the decode tiles' row guard: S_q x HEADS_PER_TILE <= N_Q
    q = torch.zeros((b, sq, h, d_qk), dtype=torch.float16)
    k = torch.zeros((b, skv, h, d_qk), dtype=torch.float16)
    v = torch.zeros((b, skv, h, d_v), dtype=torch.float16)
    o = torch.zeros((b, sq, h, d_v), dtype=torch.float16)
    lse = torch.zeros((b, h, sq), dtype=torch.float32)
    captured = {}
    launch_f16(
        lambda **kw: captured.update(kw),
        q,
        k,
        v,
        o,
        lse,
        torch.zeros(h, dtype=torch.float32),
        torch.zeros(b, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int64),
        (b, h, h, sq, skv, 0),
        1.0,
        0,
        0,
        host=mod._host,
    )
    assert set(captured) <= set(host_params), sorted(set(captured) - set(host_params))  # the filter passes nothing the host lacks
    missing = [n for n in required if n not in captured]
    assert not missing, f"{arch}/{template}: launch_f16 names no value for the host's required slots {missing}"


@requires_blackwell
@pytest.mark.parametrize("arch,template,d_qk,d_v", _F16_HOSTS)
def test_page_table_singleton_batch_stride_is_int64(arch, template, d_qk, d_v):
    """An unused singleton stride above int32 is legal without a huge allocation.

    Exercise the compiled FFI boundary and check both O and LSE, so merely widening
    the annotation while leaving an int32 compile placeholder remains RED. Templates
    without paged KV check their unused ABI slot on a dense launch, not paged support.
    """
    major, minor = torch.cuda.get_device_capability()
    if (arch == "sm107") != ((major, minor) == (10, 7)):
        pytest.skip("run each template on its native architecture")

    import cuda.bindings.driver as cuda_driver

    # Every SM100 template but the d512 prefill wires paged KV; on the Rubin line only the decode tile does.
    paged = template.startswith("decode") or (arch == "sm100" and template != "prefill_d512_f16")
    mod = _load(arch, template, d_qk, d_v, **(dict(paged_kv=True, page_size=128) if paged else {}))
    fn = mod.compile(d_qk=d_qk, d_v=d_v, has_lse=True, paged_hnd=False)
    gen = torch.Generator(device="cuda").manual_seed(17)
    q = torch.randn((1, 4, 2, d_qk), device="cuda", dtype=torch.float16, generator=gen)
    k = torch.randn((2, 128, 2, d_qk), device="cuda", dtype=torch.float16, generator=gen)
    v = torch.randn((2, 128, 2, d_v), device="cuda", dtype=torch.float16, generator=gen)
    o = torch.full((1, 4, 2, d_v), float("nan"), device="cuda", dtype=torch.float16)
    lse = torch.full((1, 2, 4), float("nan"), device="cuda", dtype=torch.float32)
    k_table = torch.tensor([[1, 0]], device="cuda", dtype=torch.int32).as_strided((1, 2), (2**31 + 32, 1))
    v_table = torch.tensor([[0, 1]], device="cuda", dtype=torch.int32).as_strided((1, 2), (2**31 + 32, 1))
    lens = torch.tensor([193], device="cuda", dtype=torch.int32)
    scale = 1.0 / math.sqrt(d_qk)

    def launch_dense_with_unused_table_strides(**kwargs):
        kwargs["table_strides"] = (2**31 + 32, 1)
        fn(**kwargs)

    launch_f16(
        fn if paged else launch_dense_with_unused_table_strides,
        q,
        k if paged else k.view(1, 256, 2, d_qk),
        v if paged else v.view(1, 256, 2, d_v),
        o,
        lse,
        torch.zeros(2, device="cuda", dtype=torch.float32),
        lens,
        torch.zeros(1, device="cuda", dtype=torch.int64),
        (1, 2, 2, 4, 256, 0),
        scale * math.log2(math.e),
        0,
        0,
        block_table_tensor=k_table if paged else None,
        block_table_v_tensor=v_table if paged else None,
        page_size=128,
        stream=cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream),
        host=mod._host,
    )
    keys = (k[[1, 0]] if paged else k).reshape(256, 2, d_qk)[:193].double()
    values = v.reshape(256, 2, d_v)[:193].double()
    scores = torch.einsum("qhd,khd->hqk", q[0].double(), keys) * scale
    expected_o = torch.einsum("hqk,khd->qhd", scores.softmax(-1), values)
    torch.testing.assert_close(o[0].float(), expected_o.float(), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(lse[0], scores.logsumexp(-1).float(), atol=2e-3, rtol=2e-3)


@pytest.mark.cpu_only_test
def test_gate_in_combine_binding_keeps_the_plans_device_check():
    """The d256 decode tile's gated split binds G outside the native dense binder (prepared.CombineGate), whose
    operand check therefore never sees it: the binding keeps the plan's CUDA device itself -- a gate observed on the
    CPU or on another CUDA device is the native binder's own typed error before any launch, an unknown device (a bare
    address) stays admitted, and the bound frame carries G's address with its strides in the combine's BSHD order."""
    from cudnn.sdpa.fwd.prepared import _DLPACK_CPU, _DLPACK_CUDA, BufferFacts, CombineGate

    seen = []
    gate = CombineGate(lambda *frame: seen.append(frame), "bfloat16", (2, 4, 1, 256), (_DLPACK_CUDA, 1))
    shape, strides = (2, 4, 1, 256), (1024, 256, 1024, 1)  # BHSD facts of a (B, S_q, H, D)-contiguous gate

    def facts(device, ptr=4096):
        return BufferFacts(ptr, "bfloat16", device, 2048, shape, strides)

    for off in ((_DLPACK_CPU, 0), (_DLPACK_CUDA, 0)):
        with pytest.raises(ValueError, match="gate must be on this plan's CUDA device"):
            gate.bind(facts(off))
        with pytest.raises(RuntimeError, match="no gate bound"):
            gate(1, 2, 3, 4, 5, 6, 7, 8, 9)  # a refused bind leaves nothing for the launch to consume
    gate.bind(facts((_DLPACK_CUDA, 1)))
    gate(1, 2, 3, 4, 5, 6, 7, 8, 9)
    gate.bind(facts((-1, -1)))  # a bare address: device unknown, admitted as the native binder admits it
    gate(1, 2, 3, 4, 5, 6, 7, 8, 9)
    assert [f[8:10] for f in seen] == [(4096, (1024, 1024, 256, 1))] * 2, seen


@requires_pre_rubin_blackwell
@pytest.mark.parametrize("d", [128, 256])
def test_direct_decode_launch_rejects_wrong_packed_head_ratio(d):
    """Reject an invalid private-call contract before any pointer is bound or launched."""
    mod = _load("sm100", f"decode_d{d}_f16", d, d, pack_gqa=True, qh_per_kh=4)
    with pytest.raises(ValueError, match="PACK_GQA requires"):
        launch_f16(None, *([None] * 8), (1, 4, 2, 1, 128, 0), 1.0, 0, 0, host=mod._host)


def _fixed_tile_host(n_q, heads_per_tile, token_units):
    """A stand-in host entry whose module namespace carries the three fields the row guard reads."""
    namespace = {"N_Q": n_q, "HEADS_PER_TILE": heads_per_tile}
    if token_units is not None:
        namespace["Q_TOKEN_UNITS"] = token_units
    exec("def host():\n    pass", namespace)
    return namespace["host"]


@pytest.mark.cpu_only_test
def test_direct_decode_row_guard_yields_to_the_token_unit_axis():
    """The direct driver's row guard is the fixed-tile contract: a body without ``Q_TOKEN_UNITS`` rejects
    ``S_q x HEADS_PER_TILE > N_Q``; a body that declares the axis covers the same shape as token units."""
    from frost_test_utils import check_decode_q_rows

    check_decode_q_rows(_fixed_tile_host(16, 2, None), 8)
    with pytest.raises(ValueError, match="decode Q rows exceed the compiled 16-row tile"):
        check_decode_q_rows(_fixed_tile_host(16, 2, None), 17)
    with pytest.raises(ValueError, match="decode Q rows exceed"):
        check_decode_q_rows(_fixed_tile_host(16, 2, False), 17)
    check_decode_q_rows(_fixed_tile_host(16, 2, True), 17)


@requires_pre_rubin_blackwell
def test_direct_d256_decode_launch_follows_the_token_unit_contract(monkeypatch):
    """The compiled d256 decode body declares the token-unit axis, so ``S_q = 17`` on the 16-row tile is served as
    ``ceil(17 / Q_BOX_TOKENS)`` units and the direct driver does not reject it; with the flag cleared on the same
    namespace (a fixed-tile body) the old rejection holds."""
    import inspect

    from frost_test_utils import check_decode_q_rows

    mod = _load("sm100", "decode_d256_f16", 256, 256)
    namespace = inspect.unwrap(mod._host).__globals__
    assert namespace["Q_TOKEN_UNITS"] is True and 17 * namespace["HEADS_PER_TILE"] > namespace["N_Q"]
    check_decode_q_rows(mod._host, 17)
    monkeypatch.setitem(namespace, "Q_TOKEN_UNITS", False)
    with pytest.raises(ValueError, match="decode Q rows exceed"):
        check_decode_q_rows(mod._host, 17)


@requires_pre_rubin_blackwell
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("splits", [1, 2])
def test_d256_paged_host_rebinds_table_column_stride(batch, splits):
    """One compiled host handles unit, nonunit, then unit strides, including wide unused slots."""
    import cuda.bindings.driver as cuda_driver

    h, d, page_size = 8, 256, 16
    mod = _load("sm100", "decode_d256_f16", d, d, paged_kv=True, page_size=page_size, pack_gqa=True, qh_per_kh=h, split_kv=splits)
    fn = mod.compile(d_qk=d, d_v=d, has_lse=True, paged_hnd=False)
    gen = torch.Generator(device="cuda").manual_seed(912)
    q = torch.randn((batch, 1, h, d), device="cuda", dtype=torch.float16, generator=gen)
    sinks = torch.zeros(h, device="cuda", dtype=torch.float32)
    desc = torch.zeros(1, device="cuda", dtype=torch.int64)
    scale = 1.0 / math.sqrt(d)
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)

    for pages, column_stride in ((16, 1), (16, 3), (16, 1), (1, 2**31 + 32)):
        num_pages = batch * pages + 2
        k = torch.randn((num_pages, page_size, 1, d), device="cuda", dtype=torch.float16, generator=gen)
        v = torch.randn((num_pages, page_size, 1, d), device="cuda", dtype=torch.float16, generator=gen)
        # Padding holds a valid, deliberately different page: reading it exposes
        # a mistaken unit-stride path without an out-of-bounds page access.
        v[0].fill_(42.0)
        batch_stride = 2**31 + 32 if batch == 1 else (pages - 1) * column_stride + 3
        span = (batch - 1) * batch_stride + (pages - 1) * column_stride + 1
        tables = []
        for reverse in (False, True):
            table = torch.zeros(span, device="cuda", dtype=torch.int32).as_strided((batch, pages), (batch_stride, column_stride))
            ids = torch.arange(1, batch * pages + 1, device="cuda", dtype=torch.int32).view(batch, pages)
            table.copy_(ids.flip(1) if reverse else ids)
            tables.append(table)
        k_table, v_table = tables
        lens = torch.full((batch,), pages * page_size - 3, device="cuda", dtype=torch.int32)
        o = torch.full((batch * splits, 1, h, d), float("nan"), device="cuda", dtype=torch.float32 if splits > 1 else q.dtype)
        lse = torch.full((batch * splits, h, 1), float("nan"), device="cuda", dtype=torch.float32)
        launch_f16(
            fn,
            q,
            k,
            v,
            o,
            lse,
            sinks,
            lens,
            desc,
            (batch, h, 1, 1, pages * page_size, 0),
            scale * math.log2(math.e),
            0,
            0,
            o_partial_f32=o if splits > 1 else None,
            block_table_tensor=k_table,
            block_table_v_tensor=v_table,
            page_size=page_size,
            stream=stream,
            host=mod._host,
        )
        length = pages * page_size - 3
        tiles = (length + 127) // 128
        for b in range(batch):
            keys = k[k_table[b].long()].reshape(-1, d).double()
            values = v[v_table[b].long()].reshape(-1, d).double()
            for split in range(splits):
                begin = (split * (tiles // splits) + min(split, tiles % splits)) * 128
                end = min(begin + (tiles // splits + (split < tiles % splits)) * 128, length)
                out_index = b + split * batch
                if begin >= end:
                    assert torch.count_nonzero(o[out_index]) == 0
                    assert torch.isneginf(lse[out_index]).all()
                else:
                    scores = (q[b, 0].double() @ keys[begin:end].T) * scale
                    expected = scores.softmax(-1) @ values[begin:end]
                    torch.testing.assert_close(o[out_index, 0].float(), expected.float(), atol=2e-3, rtol=2e-3)
                    torch.testing.assert_close(lse[out_index, :, 0], scores.logsumexp(-1).float(), atol=2e-3, rtol=2e-3)


@pytest.mark.cpu_only_test
@pytest.mark.host_only(80)
@pytest.mark.parametrize("d", [256, 512])
def test_mxfp8_v_scale_plane_stride_multiplies_in_int64(d, monkeypatch):
    """Trace the real descriptor expression; a late Int64 cast cannot repair overflow."""
    import cutlass
    import cutlass.cute as cute
    from cudnn.sdpa.fwd.kernels import _mxfp8_host

    mod = _load("sm100", f"prefill_d{d}_mxfp8", d, d, dtype_qkv=0, dtype_o=2, cta_mma=1)
    original = mod.tmap.create_tensor_map_tiled
    observed = []

    def inspect_descriptor(*args, **kwargs):
        # Q/K SF are rank five; dense V SF has a separate D-plane axis.
        if len(kwargs.get("global_dims", ())) == 4 and kwargs.get("dtype") is cutlass.Uint8:
            stride = kwargs["global_strides"][1]
            widths = []

            def visit(value):
                owner = value.owner
                if hasattr(owner, "operands"):
                    if owner.name == "arith.muli":
                        widths.append(str(value.type))
                    for operand in owner.operands:
                        visit(operand)

            visit(stride.ir_value())
            observed.append((type(stride), widths))
            # This is a compiler arithmetic probe, never a device launch.
            raise RuntimeError("inspected V scale plane stride")
        return original(*args, **kwargs)

    def uncached(fn, *args, **kwargs):
        kwargs.pop("cache_key", None)
        kwargs.pop("symbol", None)
        kwargs.pop("portable", None)
        kwargs["options"] += " --gpu-arch=sm_100a"
        return cute.compile(fn, *args, **kwargs)

    monkeypatch.setattr(mod.tmap, "create_tensor_map_tiled", inspect_descriptor)
    monkeypatch.setattr(_mxfp8_host, "_compile_cached", uncached)
    with pytest.raises(RuntimeError, match="inspected V scale plane stride"):
        mod.compile_prepared(d_qk=d, d_v=d)
    assert len(observed) == 1
    dtype, widths = observed[0]
    assert dtype is cutlass.Int64
    assert len(widths) >= 3 and set(widths) == {"i64"}


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
@pytest.mark.parametrize("has_amax", [False, True])
def test_mxfp8_prepared_amax_flag_reaches_compiler(d, dv, has_amax, monkeypatch):
    """The host artifact and specialization cache key must describe the same Amax flag."""
    import inspect
    from cudnn.sdpa.fwd.kernels import _mxfp8_host

    template = "prefill_d192_d128_mxfp8" if d == 192 else f"prefill_d{d}_mxfp8"
    mod = _load("sm100", template, d, dv, dtype_qkv=0, dtype_o=2, cta_mma=1)
    observed = []
    sentinel = object()

    def compiler(fn, *args, **kwargs):
        bound = inspect.signature(fn).bind(*args, stream=kwargs["stream"])
        observed.append(bound.arguments["has_amax"])
        return sentinel

    mod.compile_prepared.cache_clear()
    monkeypatch.setattr(_mxfp8_host, "_compile_cached", compiler)
    try:
        assert mod.compile_prepared(d_qk=d, d_v=dv, has_amax=has_amax) is sentinel
        assert observed == [has_amax]
    finally:
        mod.compile_prepared.cache_clear()
