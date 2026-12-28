# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-only spill gate: every probed FROST SDPA kernel compiles with no stack frame and no local memory.

A stack frame in a warp-specialized kernel means registers went to local memory, usually the FP32 accumulators. The
outputs stay bit-identical, so no numerics test sees it; the kernel only runs slower. Each case trace-compiles one body
for its target in a child process with no GPU (``CUDA_VISIBLE_DEVICES=""``, ``CUTE_DSL_ARCH``) and reads the frames from
the cubin's ELF (``frost_test_utils.cubin_frames``), so it launches nothing and needs no toolkit binary.

A case may carry a frame only if ``_ALLOWED`` lists it with a reason and a ceiling that holds on every supported DSL, and
the allowance covers one function, the case's kernel. A listed kernel that grows past its ceiling fails, and so does a
second function or any other body that starts to spill.
"""

import glob
import json
import os
import re
import subprocess
import sys

import pytest
from frost_test_utils import arch_known_to_the_dsl, cubin_frames, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.cpu_only_test]

_PROBE = r"""
import json, sys
case = json.loads(sys.argv[1])
import cutlass
from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_FP16

body, arch = case["body"], case["arch"]
DT = {"bf16": DTYPE_BF16, "fp16": DTYPE_FP16}[case["dtype"]]
CDT = {"bf16": cutlass.BFloat16, "fp16": cutlass.Float16}[case["dtype"]]
B, S, HKV = 1, 1024, 8
HQ = HKV * case["ratio"]
d, dv, causal = case["d"], case["dv"], case["causal"]


def bshd(h, dd):
    return (S * h * dd, dd, h * dd, 1)


def bwd_geometry():
    def g(h, dd):
        return ((B, S, h, dd), (S * h * dd, h * dd, dd, 1))

    return (g(HQ, d), g(HKV, d), g(HKV, dv), g(HQ, dv), g(HQ, dv), ((B, HQ, S), (HQ * S, S, 1)), g(HQ, d), g(HKV, d), g(HKV, dv))


if body == "sm90_fwd":
    from cudnn.sdpa.fwd.api_dsl import _load_kernel_template
    from cudnn.sdpa.fwd.config_sm90 import TemplateParams

    file = {64: "sm90/d64_f16_one_wg/kernel.py", 128: "sm90/d128_f16_multi_q/kernel.py"}.get(d, "sm90/f16_three_wg/kernel.py")
    mod = _load_kernel_template(file, TemplateParams(dtype_qkv=DT, causal=causal, has_lse=True, qh_per_kh=HQ // HKV), tag="spill_gate_sm90")
    mod.compile(B, HQ, HKV, S, S, bshd(HQ, d), bshd(HKV, d), bshd(HKV, dv), bshd(HQ, dv), (HQ * S, S, 1), d_qk=d, d_v=dv)
elif body == "sm90_bwd":
    from cudnn.sdpa.bwd.d128_contract import relay_workspace_layout
    from cudnn.sdpa.bwd.kernels.sm90 import prepared_host

    prepared_host.compile_host(bwd_geometry(), relay_workspace_layout(B, HQ, S, d)[0], CDT, 0 if causal else None, ratio=HQ // HKV)
elif body in ("sm100_fwd", "sm100_fwd_decode", "sm100_fwd_bias_f32"):
    import inspect

    from cudnn.sdpa.fwd.api_dsl import _exp2_fma_split_for, _load_kernel_template, _load_sm100_kernel_module, supported_cgas_for
    from cudnn.sdpa.fwd.config_sm100 import TemplateParams

    cc = {"sm_100a": (10, 0), "sm_103a": (10, 3)}[arch]
    mask = {"window_right": 0, "bottom_right": True} if causal else {}
    if body == "sm100_fwd_decode":  # TILE_CGA_M=1 on the d128 half flavor is the decode tile
        params = TemplateParams(dtype_qkv=DT, dtype_o=DT, cta_mma=1, **mask)
    else:
        cta = max(supported_cgas_for((d, dv), fp8=False, device_cc=cc))
        bias = {"bias_mode": 4, "bias_f32": int(body == "sm100_fwd_bias_f32")} if body.startswith("sm100_fwd_bias") else {}
        params = TemplateParams(dtype_qkv=DT, dtype_o=DT, cta_mma=cta, qh_per_kh=HQ // HKV, exp2_fma_split=_exp2_fma_split_for(cc, kind="f16", flavor=(d, dv)), **mask, **bias)
    if (d, dv) == (192, 128):
        from cudnn.sdpa.fwd.kernels.sm100.d192_f16_multi_q.contract import KERNEL_FILE, NAME, Geometry

        mod = _load_kernel_template(KERNEL_FILE, Geometry(cga=params.cta_mma).configure_params(params), NAME)
    else:
        mod = _load_sm100_kernel_module((d, dv), params, fp8=False, pertensor=False, rubin=False)
    kw = {"d_qk": d, "d_v": dv, "has_bias": body.startswith("sm100_fwd_bias")}
    mod.compile(**{k: v for k, v in kw.items() if k in inspect.signature(mod.compile).parameters})
elif body == "sm100_bwd":
    from cudnn.sdpa.bwd.d128_contract import workspace_layout
    from cudnn.sdpa.bwd.kernels.sm100.d128_f16_accum.prepared_host import compile_host_accum

    compile_host_accum(bwd_geometry(), workspace_layout(B, HQ, S, d)[0], CDT, causal, int(arch[3:6]), 0)
elif body in ("sm120_fwd", "sm120_fwd_bias", "sm120_fwd_bias_io"):
    from cudnn.sdpa.fwd.api_dsl import _load_sm120_kernel_module
    from cudnn.sdpa.fwd.config_sm120 import TemplateParams

    tiles = {256: {"q_tile": 64, "kv_tile": 64}, 512: {"q_tile": 64, "kv_tile": 32}}.get(d, {})
    params = TemplateParams(dtype_qkv=DT, dtype_o=DT, window_right=0 if causal else None, **tiles)
    mod = _load_sm120_kernel_module({256: (256, 256), 512: (512, 512)}.get(d), params)  # None: the general template
    bias = {"sm120_fwd_bias": {"bias_dtype": "float32"}, "sm120_fwd_bias_io": {"bias_dtype": "io"}}.get(body, {})
    mod.compile((12, 0), b=B, qh=HQ, kh=HKV, sq=S, skv=S, d_qk=d, d_v=dv, **bias)
elif body == "sm120_bwd":
    import os

    import cudnn.sdpa.bwd.api_dsl as bwd_api
    from cudnn.frost.template_loader import load_template
    from cudnn.sdpa.bwd.config_sm120 import TemplateParams

    path = os.path.join(os.path.dirname(bwd_api.__file__), "kernels", bwd_api._SM120_KERNEL_FILE)
    mod = load_template(path, TemplateParams(dtype_qkv=DT, is_causal=causal, causal_top_left=causal), tag="spill_gate_sm120_bwd")
    mod.compile((12, 0), b=B, qh=HQ, sq=S, skv=S, d_qk=d, d_v=dv, kvh=HKV)
elif body in ("sm120_bwd_wide", "sm80_bwd"):
    import math
    from types import SimpleNamespace

    import cudnn.sdpa.bwd.api_dsl as bwd_api
    from cudnn.sdpa.bwd.api_dsl_sm120_wide import SdpaBwdDslSm120Wide
    from cudnn.sdpa.bwd.config_sm80 import bwd_params_for_flavor
    from cudnn.sdpa.bwd.kernels.sm80 import prepared_host

    overrides = SdpaBwdDslSm120Wide._native_template_overrides if body == "sm120_bwd_wide" else ()
    policy = bwd_api._sm80_bwd_sched_policy(is_causal=causal, deterministic=False, thd=False)
    params = bwd_params_for_flavor("llama", io_bf16=case["dtype"] == "bf16", d_qk=d, d_v=dv, is_causal=causal, sched_policy=policy, **dict(overrides))
    mod = bwd_api._load_sm80_bwd_module(params)
    api = SimpleNamespace(
        batch_size=B, h_q=HQ, h_kv=HKV, s_q_max=S, s_k_max=S, flavor_d_qk=d, flavor_d_v=dv,
        thd=False, _use_d64=False, deterministic=False, _has_bias=False, sink_desc=None, _native_template_overrides=overrides,
    )
    regions, _ = prepared_host.workspace_regions(api)
    zeros = tuple((regions[i][0], math.prod(regions[i][1])) if regions[i] is not None else (0, 0) for i in (0, 4, 5, 6))
    tag = f"spill_gate_{body}_{d}x{dv}_{case['dtype']}"
    prepared_host._compile_artifact(mod, None, bwd_geometry() + (None,) * 6, regions, zeros, CDT, cutlass.Float32, 0, 0, B, False, False, None, tag, 0)
else:
    raise SystemExit("unknown body " + body)
print("COMPILED")
"""

# (target, body, d_qk, d_v, Q heads per KV head). Causal, the arm the 4.9.0 regression hit; half precision only.
_CASES = [
    ("sm_80", "sm80_bwd", 192, 128, 8),
    ("sm_80", "sm80_bwd", 192, 192, 8),
    ("sm_80", "sm80_bwd", 256, 256, 8),
    ("sm_90a", "sm90_fwd", 64, 64, 8),
    ("sm_90a", "sm90_fwd", 128, 128, 8),
    ("sm_90a", "sm90_fwd", 256, 256, 8),
    ("sm_90a", "sm90_bwd", 128, 128, 8),
    ("sm_90a", "sm90_bwd", 192, 128, 8),
    ("sm_100a", "sm100_fwd", 128, 128, 8),
    ("sm_100a", "sm100_fwd", 192, 128, 8),
    ("sm_100a", "sm100_fwd", 256, 256, 8),
    ("sm_100a", "sm100_fwd", 512, 512, 8),
    ("sm_100a", "sm100_fwd_decode", 128, 128, 8),
    ("sm_100a", "sm100_fwd_bias_f32", 128, 128, 8),
    ("sm_100a", "sm100_fwd_bias_f32", 192, 128, 8),
    ("sm_100a", "sm100_fwd_bias_f32", 256, 256, 8),
    ("sm_100a", "sm100_bwd", 128, 128, 1),
    ("sm_103a", "sm100_fwd", 128, 128, 8),
    ("sm_103a", "sm100_bwd", 128, 128, 1),
    ("sm_120a", "sm120_fwd", 128, 128, 8),
    ("sm_120a", "sm120_fwd", 256, 256, 8),
    ("sm_120a", "sm120_fwd", 512, 512, 8),
    ("sm_120a", "sm120_fwd_bias", 64, 64, 8),
    ("sm_120a", "sm120_fwd_bias", 72, 72, 8),
    ("sm_120a", "sm120_fwd_bias", 80, 80, 8),
    ("sm_120a", "sm120_fwd_bias", 128, 128, 8),
    ("sm_120a", "sm120_fwd_bias_io", 64, 64, 8),
    ("sm_120a", "sm120_fwd_bias_io", 72, 72, 8),
    ("sm_120a", "sm120_fwd_bias_io", 80, 80, 8),
    ("sm_120a", "sm120_fwd_bias_io", 128, 128, 8),
    ("sm_120a", "sm120_bwd", 128, 128, 8),
    ("sm_120a", "sm120_bwd", 256, 256, 8),
    ("sm_120a", "sm120_bwd_wide", 512, 512, 8),
    ("sm_120a", "sm120_bwd_wide", 576, 512, 8),
]

# (target, body, d_qk, d_v) -> (ceiling bytes for stack + local, reason). Ceilings are the largest frame measured on
# cutlass-dsl 4.8.0, 4.8.1 and 4.9.0 (sm_100a and sm_103a alike); a ceiling above it would hide a regression.
_ALLOWED = {
    ("sm_90a", "sm90_bwd", 128, 128): (8, "one 32-bit value spilled on the compute loop's masked-tile branch; not the accumulators"),
    ("sm_100a", "sm100_fwd", 128, 128): (112, "pre-existing: 64-bit values of one role's item loop go to the stack on every supported DSL"),
    ("sm_103a", "sm100_fwd", 128, 128): (112, "pre-existing: 64-bit values of one role's item loop go to the stack on every supported DSL"),
    ("sm_100a", "sm100_fwd", 256, 256): (24, "pre-existing frame on every supported DSL"),
    ("sm_100a", "sm100_fwd_decode", 128, 128): (8, "pre-existing frame on every supported DSL"),
    ("sm_100a", "sm100_fwd_bias_f32", 128, 128): (112, "the plain body's pre-existing frame; the FP32 bias read adds none"),
    ("sm_100a", "sm100_fwd_bias_f32", 256, 256): (24, "the plain body's pre-existing frame; the FP32 bias read adds none"),
}

# Called subroutines with frames of their own that never run on the steady-state path: the IEEE-division slow path (only
# for operands the fast path cannot divide) and the tcgen05 guardrail traps (only on a TMEM allocation fault).
_LIBDEVICE = re.compile(r"^\$?__internal_\d+_\$__cuda_sm\w+_(slowpath|tcgen05_guardrail_trap)")


def _frames(tmp_path, case):
    dump = tmp_path / "dump"
    dump.mkdir()
    probe = tmp_path / "probe.py"  # a file, not -c: the DSL preprocessor re-reads kernel sources through inspect
    probe.write_text(_PROBE)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",  # host-only by construction
        CUTE_DSL_ARCH=case["arch"],
        CUTE_DSL_KEEP="cubin",
        CUTE_DSL_DUMP_DIR=str(dump),
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="1",  # a cache hit compiles nothing and dumps no cubin
    )
    proc = subprocess.run([sys.executable, str(probe), json.dumps(case)], env=env, capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0 and "COMPILED" in proc.stdout, f"{case} failed to compile:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
    cubins = glob.glob(os.path.join(dump, "**", "*.cubin"), recursive=True)
    assert cubins, f"{case}: no cubin kept in {dump}"
    frames = {}
    for cubin in cubins:
        for fn, frame in cubin_frames(cubin).items():
            frames[fn] = max(frames.get(fn, (0, 0)), frame, key=sum)
    return frames


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize("arch, body, d, dv, ratio", _CASES, ids=[f"{a}-{b}-d{d}x{dv}" for a, b, d, dv, _ in _CASES])
def test_frost_kernel_has_no_stack_frame(tmp_path, arch, body, d, dv, ratio, dtype):
    if not arch_known_to_the_dsl(arch):
        pytest.skip(f"this cutlass-dsl has no {arch}")
    frames = _frames(tmp_path, {"arch": arch, "body": body, "d": d, "dv": dv, "ratio": ratio, "dtype": dtype, "causal": True})
    ceiling, reason = _ALLOWED.get((arch, body, d, dv), (0, ""))
    framed = {fn: f for fn, f in frames.items() if not _LIBDEVICE.match(fn) and sum(f)}
    kernel = max(framed, key=lambda fn: sum(framed[fn]), default=None)  # the allowance covers this one function only
    over = {fn: f for fn, f in framed.items() if fn != kernel or sum(f) > ceiling}
    assert not over, (
        f"{arch} {body} d{d}x{dv} {dtype}: (stack, local) bytes above the ceiling {ceiling}"
        f"{' (' + reason + ')' if reason else ''}: {over}. A frame here usually means accumulators spilled; see the module docstring."
    )
