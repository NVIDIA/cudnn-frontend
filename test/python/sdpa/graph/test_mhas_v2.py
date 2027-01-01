# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
This script tests cuDNN front-end attention.
The recommended way to run tests:
> pytest -vv -s -rA test_mhas_v2.py
"""

import cudnn
import pytest
import math
import contextlib
import random
import torch
import sys
import os
from datetime import datetime

from sdpa.random_config import (
    ExecConfig,
    generate_test_seeds,
    mhas_random_fraction,
    RandomizationContext,
    RandomBatchSize,
    RandomBlockSize,
    RandomSequenceLength,
    RandomHiddenDimSize,
    RandomHeadGenerator,
    RandomChoice,
    SlidingWindowMaskGenerator,
    get_strides_from_layout,
    padded_origin_rows,
)
from sdpa.fp16 import exec_sdpa, exec_sdpa_every_plan
from sdpa.fp8 import exec_sdpa_fp8
from sdpa.mxfp8 import exec_sdpa_mxfp8
from sdpa.mhas_fuzz import draw_axes
from sdpa.blocked import blocked_reason, fetch_blocked_tests
from sdpa.helpers import print_section_begin, print_section_end
from sdpa.softmax_knobs import served_softmax_knob_sets, knob_set_for_case, knob_set_label, is_default_knob_set
import frost_routing
from sdpa.graph import test_sdpa_sm90_zero_kv_compat as _sm90_zero_kv_compat


@pytest.mark.L0
class TestSM90ZeroKVCompatibility:
    """Keep the versioned compatibility checks in the maintained graph CI entry."""

    test_default_zero_kv_and_changed_length_capture = staticmethod(_sm90_zero_kv_compat.test_default_zero_kv_and_changed_length_capture)
    test_zero_kv_layouts_use_safe_default = staticmethod(_sm90_zero_kv_compat.test_zero_kv_layouts_use_safe_default)
    test_zero_kv_backend_fix_boundary_is_current = staticmethod(_sm90_zero_kv_compat.test_zero_kv_backend_fix_boundary_is_current)


def _random_cases(num_tests, rng_seed, *, extra_l0=None, witnesses=()):
    # The geometry hashes the whole tuple, including the original draw count.
    seeds = generate_test_seeds(num_tests=num_tests, rng_seed=rng_seed)
    fraction = mhas_random_fraction()
    compact = (
        extra_l0 is not None
        and not int(os.environ.get("MHAS_NUM_TESTS", "0"))
        and not int(os.environ.get("MHAS_SEED_OFFSET", "0"))
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (10, 0)
    )
    deeper = {idx for idx, _, _ in seeds if compact and idx % 2 == 0 and idx not in extra_l0}
    if fraction < 1:
        # Apply the floor independently to the existing L0 and L1 populations.
        kept = set(witnesses)
        for group in (False, True):
            indices = [idx for idx, _, _ in seeds if (idx in deeper) == group]
            kept.update(indices[: max(4, math.ceil(len(indices) * fraction))])
        seeds = [seed for seed in seeds if seed[0] in kept]
        deeper.difference_update(witnesses)

    cases = []
    for seed in seeds:
        idx = seed[0]
        marks = () if extra_l0 is None else (pytest.mark.L1 if idx in deeper else pytest.mark.L0,)
        cases.append(pytest.param(seed, marks=(*marks, pytest.mark.mhas_random), id=f"test{idx}"))
    return pytest.mark.parametrize("test_no", cases)


# fmt: off

if __name__ == "__main__":
    print("This is pytest script.")
    sys.exit(0)

class SDPATestConfig:
    __slots__ = ['gpu_arch', 'gpu_info', 'cudnn_ver', 'blocked_tests', 'implementation', 'cfg']

    def __init__(self, *, gpu_arch, gpu_info, cudnn_ver, blocked_tests, implementation):
        assert type(gpu_arch) == type(gpu_info) == type(cudnn_ver) == str, "expecting strings as arguments"
        assert isinstance(blocked_tests, list), "argument 'blocked_tests' must be list"

        # Initialize all attributes to None.
        for k in self.__slots__:
            setattr(self, k, None)

        self.gpu_arch      = gpu_arch
        self.gpu_info      = gpu_info
        self.cudnn_ver     = cudnn_ver
        self.blocked_tests = blocked_tests

        self.implementation = implementation

        self.cfg = ExecConfig()


    def showConfig(self, test_no, request):
        if request.node.get_closest_marker("mhas_random") is not None:
            draw_axes(self.cfg, test_no)
        is_dryrun = request.config.option.dryrun
        print()
        print_section_begin("DRY-RUN" if is_dryrun else "")
        print(f"#### Test #{test_no[0]} of {test_no[1]} at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "\n")
        print(f"test_name        = {request.node.name}")
        print(f"platform_info    = {self.gpu_arch} ({self.gpu_info}), cudnn_ver={self.cudnn_ver}")
        print()
        print(self.cfg.to_repro_cmd(request.module.__file__))
        print(flush=True)


@pytest.fixture(scope="package")
def env_info(request):
    assert torch.cuda.is_available(), "no CUDA device"

    gpu_type = torch.cuda.get_device_capability()
    gpu_name = torch.cuda.get_device_name()
    device   = torch.device('cuda:0')
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count

    gpu_arch     = f"SM_{gpu_type[0]}{gpu_type[1]}"
    gpu_info     = f"{sm_count} SM-s, {gpu_name}"
    cudnn_ver    = str(torch.backends.cudnn.version())

    blocked_tests = fetch_blocked_tests(gpu_arch, cudnn_ver)

    return {"gpu_arch": gpu_arch, "gpu_info": gpu_info, "cudnn_ver": cudnn_ver, "blocked_tests": blocked_tests}

# These options are common to all test lists
data_type_options      = {torch.float16 : 1, torch.bfloat16 : 2}
diag_alignment_options = [cudnn.diagonal_alignment.TOP_LEFT, cudnn.diagonal_alignment.BOTTOM_RIGHT]
implementation_options = [cudnn.attention_implementation.AUTO, cudnn.attention_implementation.COMPOSITE, cudnn.attention_implementation.UNIFIED]
implementation_names   = ['cudnn.attention_implementation.AUTO', 'cudnn.attention_implementation.COMPOSITE', 'cudnn.attention_implementation.UNIFIED']

# sink_token in the s_q == 1 sweeps: the FROST SM100 f16/bf16 engine serves it (dense and
# paged; FROST engines are opt-in via CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1), the cuDNN
# backend engines decline it (C++ support surface), and exec_sdpa can only report that
# decline as a WAIVED skip -- so the sweeps draw the sink only when FROST is on. Both arms
# carry the same total weight (4), i.e. the same randint(0, 3) call: the two modes consume
# the rng identically and a config differs between them in the sink flag alone (CPython's
# randint rejection-samples 32-bit words, so the total weight, not the number of options,
# fixes the consumption; checked identical over 20000 seeds).
def _frost_engines_enabled(engine="sdpa_fwd_prefill_sm100"):
    # Whether the manifest OFFERS the row: the SM100/SM120 f16 rows are default
    # candidates (placed per measured shard), the others still answer to
    # CUDNN_FRONTEND_ENABLE_FROST_ENGINES.
    from cudnn.engines.manifest import MANIFEST
    fam = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd")
    return engine in fam.offered_ids()

def _frost_sm100_unavailable_reason(engine="sdpa_fwd_prefill_sm100"):
    """Why the FROST SM100 f16/bf16 row would NOT serve a graph here, or None when it
    would: the engine must be offered by the manifest, the device a pre-Rubin Blackwell (cc 10.0-10.6,
    the row's arch domain) and a CuTe DSL at the FROST floor importable (the row declines
    without one and the native backend then serves the graph)."""
    if not _frost_engines_enabled(engine):
        return f"{engine} is not offered by the manifest (opt-in row without CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1)"
    major, minor = torch.cuda.get_device_capability()
    if not (100 <= major * 10 + minor <= 106):
        return f"{engine} serves cc 10.0-10.6 only; device is cc {major}.{minor}"
    from cudnn.frost.buffers import cutedsl_state, cutedsl_too_old
    installed, version = cutedsl_state()
    if not installed or cutedsl_too_old(version):
        return "needs the cutedsl extra (nvidia-cutlass-dsl) at the FROST floor"
    return None

def _sq1_sink_token():
    # Draw the sink only where the FROST SM100 row can serve it (opt-in AND arch AND DSL,
    # not the opt-in alone): elsewhere a sink at s_q == 1 is declined by every engine and
    # exec_sdpa could only report it as a WAIVED skip, silently losing the draw.
    if _frost_sm100_unavailable_reason() is None:
        return RandomChoice({True : 1, False : 3})
    return RandomChoice({False : 4})

# # ==================================
# # L0 fprop tests
# # ==================================
@_random_cases(512, 888, witnesses=(387,))
@pytest.mark.L0
def test_sdpa_random_fwd_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[1,4]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=8192, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1":0, "s_q=s_kv":5, "s_q=random":10, "s_q>s_kv":3}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=256, d_v_min=1, d_v_max=256, head_dim_distribution={"d_qk=d_v":1, "d_qk=random":1}, with_high_probability=[(64,64), (128,128), (192,128), (256, 256)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 0, "padded" : 1, "full" : 1}),
        with_sink_token=RandomChoice({True : 1, False : 3}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.showConfig(test_no, request)

    exec_sdpa(test.cfg, request, cudnn_handle)


@_random_cases(128, 888)
@pytest.mark.L1
def test_sdpa_random_fwd_unified_L1(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[1,4]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=8192, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1":0, "s_q=s_kv":5, "s_q=random":10, "s_q>s_kv":3}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=256, d_v_min=1, d_v_max=256, head_dim_distribution={"d_qk=d_v":1, "d_qk=random":1}, with_high_probability=[(64,64), (128,128), (192,128), (256, 256)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_bias=RandomChoice({True : 1, False : 3}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 0, "padded" : 1, "cu_padded" : 1, "full" : 1}),
        with_unfuse_fma=RandomChoice({True : 1, False : 1}),  # Randomly enable unfuse_fma for SM100
        with_sink_token=RandomChoice({True : 1, False : 3}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.implementation = getattr(cudnn.attention_implementation, request.config.getoption("--implementation") or "", cudnn.attention_implementation.UNIFIED)
    test.showConfig(test_no, request)

    exec_sdpa(test.cfg, request, cudnn_handle)


# # ==================================
# # L0 bprop tests
# # ==================================

# Additional seeds cover passing head dimensions and feature pairs missing from the odd draws.
@_random_cases(512, 844, extra_l0={2, 12, 54, 296, 300, 324, 326, 366, 452}, witnesses=(76, 130, 262, 319, 468))
def test_sdpa_random_bwd_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=8, max=16),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=8192, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1":0, "s_q=s_kv":5, "s_q=random":10, "s_q>s_kv":3}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=512, d_v_min=1, d_v_max=512, head_dim_distribution={"d_qk=d_v":5, "d_qk=random":1}, with_high_probability=[(64,64), (128,128), (192,128), (256,256), (512,512)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 0, "padded" : 4, "full" : 1}),
        is_deterministic=RandomChoice({True : 3, False : 1}),
        with_sink_token=RandomChoice({True : 1, False : 3}),
        with_stats_log2=RandomChoice({True : 1, False : 3}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_infer = False
    test.showConfig(test_no, request)

    exec_sdpa(test.cfg, request, cudnn_handle)


# # =====================================================
# # L0 bprop tests on the unified SDPA backward node
# # =====================================================

# Dense FP16/BF16 backward without masks, bias, dropout, sink or the deterministic algorithm: the
# feature set the unified backward node accepts today (cuDNN 9.29+, SM80 and up). Forces the
# UNIFIED implementation on the backward graph (overridable with --implementation) and compares
# dQ/dK/dV against the reference like every other backward test; configs the unified node still
# rejects route to COMPOSITE under AUTO, so this test is the one that must actually run unified.
@pytest.mark.parametrize("test_no", generate_test_seeds(num_tests=128, rng_seed=999), ids=lambda p: f"test{p[0]}")
@pytest.mark.L0
def test_sdpa_random_bwd_unified_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[1, 2, 4]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=2048, s_kv_min=1, s_kv_max=2048, s_q_distribution={"s_q=1":0, "s_q=s_kv":5, "s_q=random":10, "s_q>s_kv":3}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=8, d_qk_max=128, d_v_min=8, d_v_max=128, head_dim_distribution={"d_qk=d_v":5, "d_qk=random":1}, with_high_probability=[(64,64), (128,128)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 1, "ragged_mult" : 1, "cu_ragged" : 1, "cu_ragged_mult" : 1, "padded" : 1, "cu_padded" : 1, "full" : 2}),  # ragged/padded/cu_seq_len reach the unified engine on SM80/SM90/SM100/SM107
        is_deterministic=RandomChoice({True : 1, False : 3}),
        with_sink_token=RandomChoice({True : 1, False : 3}),
        is_alibi=RandomChoice({True : 1, False : 4}),
        is_bias=RandomChoice({True : 1, False : 4}),
        is_dropout=RandomChoice({True : 1, False : 4}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_infer = False
    test.cfg.implementation = getattr(cudnn.attention_implementation, request.config.getoption("--implementation") or "", cudnn.attention_implementation.UNIFIED)
    # Half the bias draws also request dBias (drawn after the config, so the geometry of existing seeds is unchanged).
    # The unified backward serves dBias on its SM80/SM90 variants (SM80 on Blackwell-class devices); graphs it cannot
    # serve are waived as unsupported like the other draws.
    test.cfg.with_dbias = bool(test.cfg.is_bias) and rng.random() < 0.5
    if test.cfg.is_dropout:
        test.cfg.dropout_prob = 0.1
    test.showConfig(test_no, request)

    exec_sdpa(test.cfg, request, cudnn_handle)


# # ==================================
# # L0 fprop tests with s_q=1
# # ==================================

@_random_cases(256, 111)
@pytest.mark.L0
def test_sdpa_random_sq1_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=32),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=1, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1":100, "s_q=s_kv":1, "s_q=random":0}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=128, d_v_min=1, d_v_max=128, head_dim_distribution={"d_qk=d_v":1, "d_qk=random":1}, with_high_probability=[(128,128), (192,128)]),
        head_count=RandomHeadGenerator(min=1, max=32, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        # ragged = packed-THD decode (the serving shape); was never drawn here,
        # which is how the d=192 THD-decode view overflow (GitHub #980) hid.
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 1, "padded" : 1, "full" : 1}),
        with_sink_token=_sq1_sink_token(),
        # dropout not supported with s_q==1
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.showConfig(test_no, request)

    exec_sdpa(test.cfg, request, cudnn_handle)


@_random_cases(32, 111)
@pytest.mark.L1
def test_sdpa_random_sq1_unified_L1(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=32),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=1, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1":100, "s_q=s_kv":1, "s_q=random":0}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=128, d_v_min=1, d_v_max=128, head_dim_distribution={"d_qk=d_v":1, "d_qk=random":1}, with_high_probability=[(64,64), (128,128), (192,128)]),
        head_count=RandomHeadGenerator(min=1, max=32, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 0}),  # Modified from non-unified test
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 0, "padded" : 0, "full" : 1}),
        with_sink_token=_sq1_sink_token(),
        # dropout not supported with s_q==1
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.implementation = getattr(cudnn.attention_implementation, request.config.getoption("--implementation") or "", cudnn.attention_implementation.UNIFIED)
    test.showConfig(test_no, request)

    exec_sdpa(test.cfg, request, cudnn_handle)


# fmt: on


@pytest.mark.L0
@pytest.mark.skipif(cudnn.backend_version() < 92400, reason="ragged offset multiplier requires cuDNN >= 9.24")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("offset_dtype,use_multiplier", [(torch.int32, True), (torch.int64, False)], ids=["int32_tokens", "int64_elements"])
@pytest.mark.parametrize(
    "s_q,h_q,ragged_stats",
    [(1, 8, True), (1, 8, False), (1, 2, True), (2, 8, True)],
    ids=["decode_gqa_ragged", "decode_gqa_padded_stats", "decode_mha_ragged", "prefill_gqa_ragged"],
)
def test_sdpa_ragged_decode_stats(cudnn_handle, request, dtype, offset_dtype, use_multiplier, s_q, h_q, ragged_stats):
    """Single-token GQA must write every head's LSE, even when O is correct."""
    from cudnn.engines.engine_ids import is_backend_engine

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("unified SDPA requires SM80 or newer")

    b, h_kv, d = 3, 2, 128
    kv_lengths = [128, 256, 128]
    rng = torch.Generator(device="cuda").manual_seed(6783545)
    q_gpu = torch.randn(b * s_q, h_q, d, device="cuda", dtype=dtype, generator=rng)
    k_gpu = torch.randn(sum(kv_lengths), h_kv, d, device="cuda", dtype=dtype, generator=rng)
    v_gpu = torch.randn(k_gpu.shape, device="cuda", dtype=dtype, generator=rng)
    o_gpu = torch.full_like(q_gpu, float("nan"))
    stats_gpu = torch.full((b, s_q, h_q, 1), float("nan"), device="cuda").transpose(1, 2)
    cu_q_gpu = torch.arange(b + 1, dtype=torch.int32, device="cuda") * s_q
    cu_kv_gpu = torch.tensor([0, 128, 384, 512], dtype=torch.int32, device="cuda")

    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=cudnn_handle,
    )
    pack = {}

    def offset(cu, token_stride):
        data = cu.to(offset_dtype) * (1 if use_multiplier else token_stride)
        desc = graph.tensor_like(data)
        pack[desc] = data
        return desc

    def packed_tensor(data, heads, max_seq, cu):
        desc = graph.tensor(dim=[b, heads, max_seq, d], stride=[max_seq * heads * d, d, heads * d, 1])
        desc.set_ragged_offset(offset(cu, heads * d))
        if use_multiplier:
            desc.set_ragged_offset_multiplier(heads * d)
        pack[desc] = data
        return desc

    q = packed_tensor(q_gpu, h_q, s_q, cu_q_gpu)
    k = packed_tensor(k_gpu, h_kv, max(kv_lengths), cu_kv_gpu)
    v = packed_tensor(v_gpu, h_kv, max(kv_lengths), cu_kv_gpu)
    cu_q, cu_kv = graph.tensor_like(cu_q_gpu), graph.tensor_like(cu_kv_gpu)
    pack.update({cu_q: cu_q_gpu, cu_kv: cu_kv_gpu})
    o, stats = graph.sdpa(
        q=q,
        k=k,
        v=v,
        generate_stats=True,
        attn_scale=d**-0.5,
        use_padding_mask=True,
        cu_seq_len_q=cu_q,
        cu_seq_len_kv=cu_kv,
        implementation=cudnn.attention_implementation.UNIFIED,
    )
    o.set_output(True).set_dim([b, h_q, s_q, d]).set_stride([s_q * h_q * d, d, h_q * d, 1])
    o.set_ragged_offset(offset(cu_q_gpu, h_q * d))
    if use_multiplier:
        o.set_ragged_offset_multiplier(h_q * d)
    stats.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim(stats_gpu.shape).set_stride(stats_gpu.stride())
    if ragged_stats:
        stats.set_ragged_offset(offset(cu_q_gpu, h_q))
        if use_multiplier:
            stats.set_ragged_offset_multiplier(h_q)
    pack.update({o: o_gpu, stats: stats_gpu})

    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A])
    # Pin backend plans: a FROST pass cannot prove this native codegen regression.
    backend_plans = [i for i in range(graph.get_execution_plan_count()) if is_backend_engine(graph.get_engine_and_knobs_at_index(i)[0])]
    if not backend_plans:
        pytest.skip("no unified backend plan on this device")
    graph.check_support()
    # The native 10X/107 decode emitters (global indices 10/18) fail NVRTC on ragged s_q == 1 before
    # cuDNN 9.29 (NVBug 6813175). The heuristic usually ranks eng8 first for decode, so on fixed
    # backends the native plans are run explicitly.
    native = [i for i in backend_plans if graph.get_engine_and_knobs_at_index(i)[0] in (10, 18)]
    plans = backend_plans[:1]
    if s_q == 1 and cudnn.backend_version() >= 92900:
        plans += [i for i in native if i not in plans]
        if torch.cuda.get_device_capability() in ((10, 0), (10, 7)):
            assert native, "no native 10X/107 plan offered for ragged decode"
    elif s_q == 1 and plans[0] in native:
        request.node.add_marker(
            pytest.mark.xfail(
                strict=True,
                raises=cudnn.cudnnGraphNotSupportedError,
                reason="cuDNN < 9.29: native 10X/107 ragged-decode plan fails NVRTC (NVBug 6813175)",
            )
        )

    # Independent fp64 reference; check O as well as every q head's Stats.
    kv_start = 0
    o_refs, stats_refs = [], []
    for batch, kv_len in enumerate(kv_lengths):
        q_ref = q_gpu[batch * s_q : (batch + 1) * s_q].double().transpose(0, 1)
        k_ref = k_gpu[kv_start : kv_start + kv_len].double().transpose(0, 1).repeat_interleave(h_q // h_kv, dim=0)
        v_ref = v_gpu[kv_start : kv_start + kv_len].double().transpose(0, 1).repeat_interleave(h_q // h_kv, dim=0)
        scores = (q_ref @ k_ref.transpose(-1, -2)) * d**-0.5
        o_refs.append((scores.softmax(-1) @ v_ref).transpose(0, 1).to(dtype))
        stats_refs.append(scores.logsumexp(-1).float().unsqueeze(-1))
        kv_start += kv_len

    stats_failures = []
    for index in plans:
        name = graph.get_plan_name_at_index(index)
        print("Ragged Stats backend plan:", name)
        o_gpu.fill_(float("nan"))
        stats_gpu.fill_(float("nan"))
        graph.build_plan_at_index(index)
        workspace = torch.empty(max(graph.get_workspace_size_plan_at_index(index), 1), dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()  # Inputs were created on the torch stream; the fixture handle owns another stream.
        graph.execute_plan_at_index(pack, workspace, index, handle=cudnn_handle)
        torch.cuda.synchronize()
        for batch, o_ref in enumerate(o_refs):
            torch.testing.assert_close(o_gpu[batch * s_q : (batch + 1) * s_q], o_ref, atol=5e-3, rtol=1e-2, msg=lambda m: f"{name}: {m}")
        try:
            torch.testing.assert_close(stats_gpu, torch.stack(stats_refs), atol=1e-4, rtol=1e-4)
        except AssertionError as e:
            stats_failures.append(f"{name}: {e}")

    # Known issue on older backends (NVBug 6783545). Register only AFTER all O
    # checks, so an unrelated plan/build/output failure is never an expected failure.
    # A backport to an older version is an XPASS that asks us to retire this marker.
    if cudnn.backend_version() < 92700 and s_q == 1 and h_q > h_kv and ragged_stats:
        request.node.add_marker(pytest.mark.xfail(strict=True, raises=AssertionError, reason="cuDNN < 9.27: ragged decode GQA Stats (NVBug 6783545)"))
    assert not stats_failures, "\n".join(stats_failures)


# fmt: off

# # =====================================================
# # L0 lean attention, s_kv=513..4096
# # =====================================================

@_random_cases(256, 222)
@pytest.mark.L0
def test_sdpa_random_lean_attn_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=32),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=1, s_kv_min=513, s_kv_max=8192, s_q_distribution={"s_q=1":100, "s_q=s_kv":0, "s_q=random":0}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=128, d_v_min=1, d_v_max=128, head_dim_distribution={"d_qk=d_v":1, "d_qk=random":1}, with_high_probability=[(64,64), (128,128), (192,128)]),
        head_count=RandomHeadGenerator(min=1, max=32, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        # ragged = packed-THD decode against a long KV (GitHub #980 coverage).
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 1, "padded" : 1, "full" : 1}),
        with_sink_token=_sq1_sink_token(),
        # dropout not supported with s_q==1
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.showConfig(test_no, request)

    exec_sdpa(test.cfg, request, cudnn_handle)


@_random_cases(128, 222)
@pytest.mark.L1
def test_sdpa_random_lean_attn_unified_L1(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=32),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=1, s_kv_min=513, s_kv_max=8192, s_q_distribution={"s_q=1":100, "s_q=s_kv":0, "s_q=random":0}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=128, d_v_min=1, d_v_max=128, head_dim_distribution={"d_qk=d_v":1, "d_qk=random":1}, with_high_probability=[(128,128), (192,128)]),
        head_count=RandomHeadGenerator(min=1, max=32, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 0}),  # Modified from non-unified test
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 0, "padded" : 1, "full" : 1}),
        with_sink_token=_sq1_sink_token(),
        # dropout not supported with s_q==1
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.implementation = getattr(cudnn.attention_implementation, request.config.getoption("--implementation") or "", cudnn.attention_implementation.UNIFIED)
    test.showConfig(test_no, request)

    exec_sdpa(test.cfg, request, cudnn_handle)

# # =====================================================================
# # L0 paged decode / MTP, GQA groups that do not divide the 128-row tile
# # (FROST partial PackGQA: G=12 packs 4, G=6 packs 2, G=3 / G=5 unpacked)
# # =====================================================================

def _require_frost_sm100(engine="sdpa_fwd_prefill_sm100"):
    """The functions below ASSERT that a FROST engine served the graph, so they
    run only where that engine is offered: a pre-Rubin Blackwell (cc 10.0-10.6)
    with the FROST engines opted in (read the frontend's way, as the s_q == 1
    sweeps' sink draw does -- _frost_engines_enabled) and a usable CuTe DSL (the
    row declines without one and the native backend could then serve the graph,
    which the routing assertion must not count as a failure of FROST).
    Elsewhere they skip instead of failing. Same prerequisites as the s_q == 1
    sweeps' sink draw (_frost_sm100_unavailable_reason)."""
    reason = _frost_sm100_unavailable_reason(engine)
    if reason is not None:
        pytest.skip(f"{reason}: this test asserts FROST routing")


def _require_frost_fp8_paged_leads():
    """Paged FP8 is backend-first by placement (placement._place_sm100_fp8), so the
    default walk reaches the FROST FP8 row only with the opt-in flag, which ranks it first."""
    _require_frost_sm100(FROST_FP8_ENGINE)
    from cudnn.engines.manifest import opt_in_engines_enabled

    if not opt_in_engines_enabled():
        pytest.skip("paged FP8 is backend-first without CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1: this test asserts FROST routing")


def _exec_sdpa_on_frost(
    cfg, request, cudnn_handle, engine="sdpa_fwd_prefill_sm100", cga=None, template=None, plan_hook=None, knobs=None, tensor_initializer=None, tensor_checker=None
):
    """exec_sdpa, then assert the FROST engine served the graph: the harness
    tallies the serving engine in frost_routing after build_plans, and a FROST
    decline silently falls through to the native backend, so a green run alone
    proves nothing about routing.  (A WAIVED skip inside exec_sdpa skips before
    the assertion.)  Two optional pins name WHICH plan of that engine served it:
    ``cga`` pins the selected plan's TILE_CGA_M knob (frost_routing.LAST_PLAN):
    on sdpa_fwd_prefill_sm100's d128 flavor 1 IS the decode tile and 2 the
    prefill pipeline, so a test that means the d128 decode tile asserts the
    tile, not just the engine; ``template`` pins the kernel template the plan
    lowered onto -- the SM100 d256 flavor lowers onto decode_d256_f16 or
    prefill_d256_f16, tallied as "frost:<engine>:<template>".  ``plan_hook``
    reaches the graph between create_execution_plans and check_support
    (sdpa.fp16.exec_sdpa): a test-side plan pin (graph.create_execution_plan +
    select_plan, strict) or a recorder of the offered plan list.  ``knobs``
    asserts the SERVED plan's public knobs (SdpaFwdKnobs fields: sched_policy,
    tile_m, tile_n, cga, pack_gqa, split_kv) -- used together with a ``plan_hook``
    pin, where the pin is the contract and never the heuristic's winner, or for a
    tile-fit contract (cga=1 / pack_gqa=False on an MHA graph).
    ``tensor_initializer`` is exec_sdpa's (a sink-value override, for one);
    ``tensor_checker`` too (an exact check on the outputs before the tolerance
    compare)."""
    from cudnn.sdpa.fwd.kernels.sm100.half_flavor_contract import padded_shape

    engines = (engine,)
    # Width ownership includes the existing padded envelopes. Keep logical
    # tensor dimensions in cfg; only the owner lookup uses the covering tile.
    owner_shape = padded_shape(cfg) if torch.cuda.get_device_capability() in ((10, 0), (10, 3)) else (cfg.d_qk, cfg.d_v)
    small_owners = {
        "prefill_d128_f16": "sdpa_fwd_sm100_d128_multi_q",
        "decode_d128_f16": "sdpa_fwd_sm100_d128_single_q",
    }
    if owner_shape in ((32, 32), (64, 64)):
        small_owners["decode_d64_f16_quadrant"] = "sdpa_fwd_sm100_d64_quadrant"
    else:
        small_owners["decode_d256_f16"] = "sdpa_fwd_sm100_d256_swap_ab"
    owners = {
        (32, 32): small_owners,
        (64, 64): small_owners,
        (128, 128): small_owners,
        # Exact D192/V128 paged MTP (s_q >= 2) rides the D256 swap-AB tile at its envelope.
        (192, 128): {"prefill_d192_d128_f16": "sdpa_fwd_sm100_d192_multi_q",
                     "decode_d128_f16": "sdpa_fwd_sm100_d128_single_q",
                     "decode_d256_f16": "sdpa_fwd_sm100_d256_swap_ab"},
        (256, 256): {"prefill_d256_f16": "sdpa_fwd_sm100_d256_lookahead",
                     "decode_d256_f16": "sdpa_fwd_sm100_d256_swap_ab"},
        (512, 512): {"prefill_d512_f16": "sdpa_fwd_sm100_d512_role_split",
                     "prefill_d512_f16_2x2": "sdpa_fwd_sm100_d512_2x2",
                     "decode_d256_f16": "sdpa_fwd_sm100_d256_swap_ab"},
        (576, 512): {"prefill_d512_f16_2x2": "sdpa_fwd_sm100_d512_2x2"},
    }.get(owner_shape)
    if engine == "sdpa_fwd_prefill_sm100" and owners is not None:
        # Preserve the concrete owner/body assertion after splitting a row.
        engines = (owners[template],) if template in owners else tuple(owners.values())
        if template == "decode_d128_f16" and owner_shape in ((32, 32), (64, 64)):
            # The legacy module held both single-Q and quadrant cooperation.
            # Their new owners retain separate, concrete body identities.
            engines = (owners[template], owners["decode_d64_f16_quadrant"])
    if engine == "sdpa_fwd_prefill_sm107":
        from cudnn.sdpa.fwd.kernels.sm107.half_flavor_contract import padded_shape as rubin_padded_shape

        ordinary = ("sdpa_fwd_sm107_d128_multi_q",)
        shared_single = ("sdpa_fwd_sm107_shared_single_q",)
        lookahead = ("sdpa_fwd_sm107_d256_lookahead",)
        # D64 / D128 single-token decode may ride the shared swap-AB row.
        swap = ("sdpa_fwd_sm107_shared_swap_ab",)
        small = {"prefill_d128_f16": ordinary + ("sdpa_fwd_sm107_small_batch_pair",), "decode_d128_f16": shared_single, "decode_d256_f16": swap}
        rubin_owners = {
            (32, 32): small,
            (64, 64): small,
            (128, 128): {"prefill_d128_f16": ordinary, "decode_d128_f16": shared_single, "prefill_d256_f16": lookahead, "decode_d256_f16": swap},
            # D192/V128 decode rides the D256 swap-AB tile at its envelope.
            (192, 128): {
                "prefill_d192_d128_f16": ordinary + ("sdpa_fwd_sm107_d192_multi_q",),
                "decode_d128_f16": shared_single,
                "decode_d256_f16": ("sdpa_fwd_sm107_d256_swap_ab",),
            },
            (256, 256): {"prefill_d256_f16": lookahead + ("sdpa_fwd_sm107_shared_d256_lookahead",), "decode_d256_f16": ("sdpa_fwd_sm107_d256_swap_ab",)},
            (512, 512): {"prefill_d512_f16": ("sdpa_fwd_sm107_d512_role_split",), "prefill_d512_f16_2x2": ("sdpa_fwd_sm107_d512_2x2",)},
            (576, 512): {"prefill_d512_f16_2x2": ("sdpa_fwd_sm107_d512_2x2",)},
        }.get(rubin_padded_shape(cfg))
        if rubin_owners is not None:
            engines = rubin_owners[template] if template in rubin_owners else tuple(name for group in rubin_owners.values() for name in group)
    keys = [[f"frost:{name}" for name in engines]]
    if template:
        keys.append([f"frost:{name}:" + ("decode_d64_f16_quadrant" if name == "sdpa_fwd_sm100_d64_quadrant" else template) for name in engines])
    before = [sum(frost_routing.snapshot().get(k, 0) for k in group) for group in keys]
    # The assertion is "FROST served it": opt FROST in for the call so the placement
    # tree (sdpa/fwd/placement.py) ranks ours first even on a shard measured behind
    # the backend -- the routing, not the default winner, is under test here.
    # Random-plan axis: knobs only, on the asserted rows; off where the call asserts a template, a CGA or knobs.
    if template or cga is not None or knobs is not None or plan_hook is not None:
        cfg.fuzz_plan_seed = None
    cfg.fuzz_plan_owners = engines
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
        exec_sdpa(cfg, request, cudnn_handle, tensor_initializer=tensor_initializer, plan_hook=plan_hook, tensor_checker=tensor_checker)
    after = [sum(frost_routing.snapshot().get(k, 0) for k in group) for group in keys]
    for key, b, a in zip(keys, before, after):
        assert a == b + 1, f"expected {key!r} to serve this graph; routing tally: {frost_routing.snapshot()}"
    if cga is not None:
        served, got = frost_routing.LAST_PLAN
        assert served in engines and got is not None and got.cga == cga, f"expected TILE_CGA_M={cga} on {engine!r}, got {served} {got}"
    if knobs is not None:
        served, got = frost_routing.LAST_PLAN
        assert served in engines and got is not None, f"expected {knobs} on {engine!r}, got {served} {got}"
        for name, want in knobs.items():
            have = getattr(got, name)
            assert (bool(have) if isinstance(want, bool) else have) == want, f"expected {name}={want} on {engine!r}, got {got}"


@_random_cases(64, 2004)
@pytest.mark.L0
def test_sdpa_fwd_paged_gqa_partial_pack_frost_L0(env_info, test_no, request, cudnn_handle):

    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=32, with_high_probability=[4, 32]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=8, s_kv_min=8, s_kv_max=4096, s_q_distribution={"s_q=1":2, "s_q=s_kv":0, "s_q=random":3}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=128, d_qk_max=128, d_v_min=128, d_v_max=128, head_dim_distribution={"d_qk=d_v":1}),
        # GQA groups over 8 KV heads that do not divide the 128-row Q tile: 96/8 (G=12, packs 4),
        # 48/8 (G=6, packs 2), 24/8 (G=3, unpacked), 40/8 (G=5, unpacked).
        head_count=RandomChoice({(96, 8, 8) : 3, (48, 8, 8) : 2, (24, 8, 8) : 1, (40, 8, 8) : 1}),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=3, no_mask=1),
        diag_align=RandomChoice({cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"padded" : 1}),
        # page sizes the FROST paged contract serves (a multiple of 8 dividing the 128-row KV tile)
        block_size=RandomBlockSize(min=16, max=128, with_high_probability=[16, 32, 128]),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_paged = True
    test.showConfig(test_no, request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle)


@_random_cases(48, 6607857)
@pytest.mark.L0
def test_sdpa_fwd_paged_thd_decode_frost_L0(env_info, test_no, request, cudnn_handle):
    """FlashInfer's prefill-style paged graph at one token per sequence (nvbug
    6607857): ragged Q/O/Stats (ragged offsets + per-batch lengths) over page
    pools + block tables at S_q == 1, d128, GQA.  Every other ragged graph keeps
    the cga2 prefill THD leg; this one must ride the d128 decode tile's ragged-Q
    leg (TILE_CGA_M=1, PackGQA, KV split + combine placing the ragged rows) --
    asserted through the routing tally and the serving template."""

    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=32, with_high_probability=[4, 8]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=1, s_kv_min=16, s_kv_max=8192, s_q_distribution={"s_q=1":100, "s_q=s_kv":0, "s_q=random":0}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=128, d_qk_max=128, d_v_min=128, d_v_max=128, head_dim_distribution={"d_qk=d_v":1}),
        head_count=RandomChoice({(64, 8, 8) : 2, (32, 8, 8) : 2, (16, 2, 2) : 1, (8, 8, 8) : 1}),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=1),
        diag_align=RandomChoice({cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 1}),
        # page sizes the FROST paged contract serves (a multiple of 8 dividing the 128-row KV tile)
        block_size=RandomBlockSize(min=16, max=128, with_high_probability=[16, 32, 128]),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_paged = True
    test.showConfig(test_no, request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, cga=1, template="decode_d128_f16")


def _require_frost_sm120(engine="sdpa_fwd_sm120_f16_general"):
    """Skip unless ``engine`` is offered on an SM120-family part (cc 12.x) with a usable CuTe DSL."""
    if not _frost_engines_enabled(engine):
        pytest.skip(f"{engine} is not offered by the manifest (opt-in row without CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1)")
    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip(f"{engine} serves cc 12.x only")
    from cudnn.frost.buffers import cutedsl_state, cutedsl_too_old

    installed, version = cutedsl_state()
    if not installed or cutedsl_too_old(version):
        pytest.skip("needs the cutedsl extra (nvidia-cutlass-dsl) at the FROST floor")


@_random_cases(48, 120120)
@pytest.mark.L0
def test_sdpa_fwd_paged_thd_prefill_frost_sm120_L0(env_info, test_no, request, cudnn_handle):
    """The serving prefill graph on SM120: ragged Q/O/Stats over page pools and block tables
    (per-batch KV lengths, recycled pages), with causal, sliding-window and sink variants."""

    _require_frost_sm120()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[1, 4]),
        s_q_s_kv = RandomSequenceLength(s_q_min=2, s_q_max=1024, s_kv_min=16, s_kv_max=4096, s_q_distribution={"s_q=1":0, "s_q=s_kv":2, "s_q=random":3}),
        # Through 240: (256, 256) tiles belong to the D256 engine, not the pinned general tile.
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=64, d_qk_max=240, d_v_min=64, d_v_max=240, head_dim_distribution={"d_qk=d_v":3, "d_qk=random":1}, with_high_probability=[(64, 64), (128, 128), (192, 128), (192, 192)]),
        head_count=RandomChoice({(64, 8, 8) : 2, (32, 8, 8) : 1, (8, 1, 1) : 1, (16, 16, 16) : 1}),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=3, left_window_only=1, no_mask=1),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 2}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 1}),
        with_sink_token=RandomChoice({True : 1, False : 3}),
        block_size=RandomBlockSize(min=16, max=128, with_high_probability=[16, 32, 64]),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_paged = True
    test.showConfig(test_no, request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, engine="sdpa_fwd_sm120_f16_general")


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.L0
def test_sdpa_fwd_paged_thd_short_gqa_packed_frost_sm120_L0(env_info, d, request, cudnn_handle):
    """A short THD prefill over a 16-token page pool on SM120: 64 query heads over 8 KV heads, 16 sequences of 1-64 ragged query
    tokens (partial packed tiles, a one-token sequence) over 64-4096 keys, bottom-right causal. The general tile must serve it
    with the GQA group packed into each Q tile."""
    _require_frost_sm120()

    seq_len_q = [64, 63, 1, 2, 17, 32, 33, 48, 64, 5, 16, 15, 40, 64, 9, 31]
    seq_len_kv = [4096, 4095, 64, 4000, 1025, 1024, 777, 512, 513, 300, 2047, 129, 256, 2048, 100, 3072]
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=3120 + d,
        rng_geom_seed=3120 + d,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_cu_seq_len=False,
        is_ragged=True,
        is_dropout=False,
        is_determin=False,
        batches=len(seq_len_q),
        d_qk=d,
        d_v=d,
        s_q=max(seq_len_q),
        s_kv=max(seq_len_kv),
        h_q=64,
        h_k=8,
        h_v=8,
        block_size=16,
        diag_align=cudnn.diagonal_alignment.BOTTOM_RIGHT,
        left_bound=None,
        right_bound=0,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        implementation=cudnn.attention_implementation.AUTO,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, 2), request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, engine="sdpa_fwd_sm120_f16_general", knobs={"pack_gqa": True})


PARTIAL_PACK_PINNED_S_Q = [1, 2]


@pytest.mark.parametrize("s_q", PARTIAL_PACK_PINNED_S_Q, ids=["decode", "mtp2_bottom_right"])
@pytest.mark.L0
def test_sdpa_fwd_paged_gqa_partial_pack_pinned_frost_L0(env_info, s_q, request, cudnn_handle):
    """96 query heads over 8 KV heads (GQA ratio 12) at d128 over a 16-token page
    pool, b=32, mixed KV lengths <= 4096 -- the paged decode shape FlashInfer's
    cuDNN backend sends; bottom-right causal at s_q=2 (MTP).  Pinned so a
    bisect lands on one config.  FROST must serve it: the d128 f16 kernel packs
    4 of the 12 heads per token row-group (partial PackGQA) instead of running
    one live row per 512-row cluster."""
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=2004,
        rng_geom_seed=2004,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_cu_seq_len=False,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=32,
        d_qk=128,
        d_v=128,
        s_q=s_q,
        s_kv=4096,
        h_q=96,
        h_k=8,
        h_v=8,
        block_size=16,
        diag_align=cudnn.diagonal_alignment.BOTTOM_RIGHT,
        left_bound=None,
        right_bound=0 if s_q > 1 else None,
        seq_len_q=[s_q] * 32,
        # tile / page boundaries, a partial last page, 1-token and 0-token sequences
        seq_len_kv=[4096, 4095, 4000, 3073, 3072, 2048, 2047, 1536, 1025, 1024, 1000, 777, 513, 512, 511, 300,
                    257, 256, 255, 200, 129, 128, 127, 100, 65, 64, 33, 17, 16, 15, 1, 0],
        implementation=cudnn.attention_implementation.AUTO,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, len(PARTIAL_PACK_PINNED_S_Q)), request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle)

# # ==================================================================
# # L0 pinned decode graphs with an attention sink (FROST-served)
# # ==================================================================
#
# sink_token at s_q==1 is served by the FROST SM100 f16/bf16 engine
# (sdpa_fwd_prefill_sm100), dense and paged; the cuDNN backend engines still
# decline it (C++ support surface), so exec_sdpa's WAIVED skip cannot tell a
# still-rejecting validator from a working feature. The s_q == 1 sweeps draw the
# sink natively when FROST is on (_sq1_sink_token); the pinned graphs here
# ASSERT that FROST served them (_require_frost_sm100 / _exec_sdpa_on_frost above).
#
# Two tiles can serve them since #1094: on the d128 flavor a decode / MTP shape
# (s_q * PACK_G <= 128) rides the d128 decode tile (sm100/d128_f16_single_q/kernel.py,
# TILE_CGA_M=1), whose sink fold carries the same keyless-row select as the
# prefill kernels'; every other flavor's decode graph runs its prefill kernel.
# The routing tally names the engine only, so each pinned graph asserts its
# tile (cga=): the two d128-envelope graphs the decode tile, the d256 pair the
# prefill kernel (prefill_d256_f16.py -- (256, 256) has no decode tile,
# engines.py cgas_by_d_shape lists (128, 128) and (192, 128) only).

@pytest.mark.L0
def test_sdpa_paged_decode_sink_sliding_window_frost_L0(env_info, request, cudnn_handle):
    """Deterministic decode graph as FlashInfer hands it to cuDNN for a d=64,
    64/8-head model with an attention sink and a 128-token left window (the
    GPT-OSS decode shape): bf16, paged KV (page 16), s_q=1, s_kv=2048 with mixed
    per-batch lengths (a full cache, a page-unaligned one, 129 = one KV tile plus
    a token, 16 = one page), sink_token, diagonal_band_left_bound=128 under
    BOTTOM_RIGHT alignment with right_bound=0. Served by FROST on the d128 decode
    tile (d128 envelope, PackGQA group 8: 1 * 8 <= 128 rows; TILE_CGA_M=1
    asserted); the backend engines decline sink at s_q==1."""
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=2002,
        rng_geom_seed=2002,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=4,
        d_qk=64,
        d_v=64,
        s_q=1,
        s_kv=2048,
        h_q=64,
        h_k=8,
        h_v=8,
        block_size=16,
        diag_align=cudnn.diagonal_alignment.BOTTOM_RIGHT,
        left_bound=128,
        right_bound=0,
        seq_len_q=[1, 1, 1, 1],
        seq_len_kv=[2048, 1337, 129, 16],
        with_sink_token=True,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, 1), request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, cga=1)


@pytest.mark.L0
def test_sdpa_paged_decode_sink_keyless_rows_frost_L0(env_info, request, cudnn_handle):
    """Multi-token decode geometry from the review of PR #1095: bf16, paged KV
    (page 16), d=128, 4/1 heads, s_q=4 under BOTTOM_RIGHT alignment with
    right_bound=0, one batch holding a single live key -- three of its four rows
    have no key at all, so the sink is their whole mass and O must be 0 -- and one
    with a full 128-key cache, sink_token. The harness draws the sink from
    N(0, 0.5); the -120 sink that underflowed the FROST fold on exactly this
    geometry is pinned in test/python/sdpa/frost/test_sdpa_fwd_paged_sm100.py
    (test_paged_graph_keyless_rows_sink_magnitude). The backend can serve an
    s_q=4 sink graph too; the routing assertion keeps FROST the engine under test,
    on the d128 decode tile (4 * 4 <= 128 rows; TILE_CGA_M=1 asserted). The d256
    twin below runs the same geometry on the prefill kernel."""
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=1095,
        rng_geom_seed=1095,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=2,
        d_qk=128,
        d_v=128,
        s_q=4,
        s_kv=128,
        h_q=4,
        h_k=1,
        h_v=1,
        block_size=16,
        diag_align=cudnn.diagonal_alignment.BOTTOM_RIGHT,
        right_bound=0,
        seq_len_q=[4, 4],
        seq_len_kv=[1, 128],
        with_sink_token=True,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, 1), request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, cga=1)


PAGED_DECODE_SINK_D256_CASES = [
    # case_id, s_q, batches, h_q, h_kv, s_kv, left_bound, seq_len_kv, template
    # S_q * G <= 16 packed Q rows lower onto the d256 decode tile (decode_d256_f16);
    # more rows stay on the prefill kernel (prefill_d256_f16) -- config_sm100.decode_d256_q_tile.
    ("gpt_oss_shaped_sq1", 1, 4, 64, 8, 2048, 128, [2048, 1337, 129, 16], "decode_d256_f16"),
    ("keyless_rows_sq4", 4, 2, 4, 1, 128, None, [1, 128], "decode_d256_f16"),
    ("keyless_rows_sq32_prefill_tile", 32, 2, 4, 1, 128, None, [1, 128], "prefill_d256_f16"),
]

@pytest.mark.parametrize("case_id,s_q,batches,h_q,h_kv,s_kv,left_bound,seq_len_kv,template", PAGED_DECODE_SINK_D256_CASES, ids=[c[0] for c in PAGED_DECODE_SINK_D256_CASES])
@pytest.mark.L0
def test_sdpa_paged_decode_sink_d256_frost_L0(env_info, case_id, s_q, batches, h_q, h_kv, s_kv, left_bound, seq_len_kv, template, request, cudnn_handle):
    """The two pinned sink graphs above at d=256, plus a prefill-tile case. The
    (256, 256) flavor lowers a decode-shaped graph (S_q * G <= 16 packed Q rows)
    onto the d256 decode tile, decode_d256_f16.py, whose sink fold keeps the sink
    logit on keyless rows (O := 0, LSE := sink) like the prefill kernels' select
    from #1095; more rows run prefill_d256_f16.py's PAGED_KV specialization with
    the prefill fold. ``template`` pins which one served (frost_routing tally).
    gpt_oss_shaped_sq1: bf16, paged (page 16), s_q=1, 64/8 heads (8 rows), sink +
    left window 128 under BOTTOM_RIGHT with right_bound=0, the d64 graph's mixed
    lengths. keyless_rows_sq4: bf16, paged, 4/1 heads, s_q=4 (16 rows), one batch
    with a single live key (three keyless rows) and one with a full 128-key cache
    -- test_paged_graph_keyless_rows_sink_magnitude[d256]'s geometry with the
    harness's N(0, 0.5) sink. keyless_rows_sq32_prefill_tile: the same at s_q=32
    (128 rows: above the routed maximum, so the prefill kernel serves it; 31
    keyless rows in the one-key batch)."""
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=1256,
        rng_geom_seed=1256,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=batches,
        d_qk=256,
        d_v=256,
        s_q=s_q,
        s_kv=s_kv,
        h_q=h_q,
        h_k=h_kv,
        h_v=h_kv,
        block_size=16,
        diag_align=cudnn.diagonal_alignment.BOTTOM_RIGHT,
        left_bound=left_bound,
        right_bound=0,
        seq_len_q=[s_q] * batches,
        seq_len_kv=seq_len_kv,
        with_sink_token=True,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, len(PAGED_DECODE_SINK_D256_CASES)), request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, template=template)

# # ==================================
# # L0 ragged tests
# # ==================================

@_random_cases(256, 888, witnesses=(1,))
@pytest.mark.L0
def test_sdpa_random_fwd_ragged_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[1,4]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=8192, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1":0, "s_q=s_kv":5, "s_q=random":10, "s_q>s_kv":3}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=256, d_v_min=1, d_v_max=256, head_dim_distribution={"d_qk=d_v":1, "d_qk=random":1}, with_high_probability=[(64,64), (128,128), (192,128), (256, 256)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 1, "padded" : 0, "full" : 0}),
        with_sink_token=RandomChoice({True : 1, False : 3}),
        ragged_stats_layout=RandomChoice({"token_major" : 1, "head_major" : 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.showConfig(test_no, request)

    exec_sdpa(test.cfg, request, cudnn_handle)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("side,seq_lens,minimum,default_capacity", [
    ("q", [], 256, 320),
    ("kv", [], 128, 192),
    ("q", [0, 7], 7, 64),
    ("kv", [0, 7], 7, 64),
    ("q", [0, 0], 0, 64),
    ("kv", [0, 0], 0, 64),
])
def test_ragged_capacity_uses_effective_seq_lens(side, seq_lens, minimum, default_capacity):
    cfg = ExecConfig(
        batches=2, h_q=8, h_k=8, h_v=8, s_q=128, s_kv=64, d_qk=128, d_v=128,
        data_type=torch.float16, is_ragged=True, **{f"seq_len_{side}": seq_lens},
    )
    total = f"total_{side}"
    cfg.fill_derived_fields()
    assert getattr(cfg, total) == default_capacity

    setattr(cfg, total, minimum)
    cfg.fill_derived_fields()
    assert getattr(cfg, total) == minimum

    setattr(cfg, total, minimum - 1)
    with pytest.raises(AssertionError, match=total):
        cfg.fill_derived_fields()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_ragged_stride_gaps_stable_under_stride_overrides():
    """The seeded per-tensor token and head gaps must not depend on which strides
    were explicitly provided, head gaps must respect the 16-byte rule, and turning
    head gaps off must leave the token gaps of the same seed unchanged."""
    from sdpa.random_config import ExecConfig, compute_packed_strides

    names = ("q", "k", "v", "o")
    base = dict(
        batches=2, h_q=8, h_k=8, h_v=8, s_q=64, s_kv=64, d_qk=128, d_v=128,
        data_type=torch.float16, is_ragged=True, rng_geom_seed=7,
    )
    plain = ExecConfig(**base)
    plain.fill_derived_fields()
    token_only = ExecConfig(**base, with_ragged_head_gap=False)
    token_only.fill_derived_fields()

    pinned_q = (64 * 8 * 128, 128, 8 * 128, 1)  # explicit packed Q, no gap
    pinned = ExecConfig(**base, stride_q=pinned_q)
    pinned.fill_derived_fields()
    assert pinned.stride_q == pinned_q
    assert (pinned.stride_k, pinned.stride_v, pinned.stride_o) == (plain.stride_k, plain.stride_v, plain.stride_o)

    quantum = 16 // plain.data_type.itemsize
    head_gaps, token_gaps = [], []
    for name in names:
        _, h, _, d = getattr(plain, f"shape_{name}")
        _, head_stride, token_stride, _ = getattr(plain, f"stride_{name}")
        head_gap, token_gap = head_stride - d, token_stride - h * head_stride
        assert head_gap >= 0 and head_gap % quantum == 0
        assert token_gap >= 0 and token_gap % (h * d) == 0
        # the head-gap knob must not disturb the token gap drawn for the same seed
        _, off_head_stride, off_token_stride, _ = getattr(token_only, f"stride_{name}")
        assert off_head_stride == d and off_token_stride - h * d == token_gap
        head_gaps.append(head_gap)
        token_gaps.append(token_gap)
    assert any(head_gaps) and any(token_gaps)

    # Auto-packed fallbacks: cu / multiplier offset forms (#538) and 1-byte
    # (fp8) data types (#537) derive packed strides regardless of the default.
    packed = {n: compute_packed_strides(getattr(plain, f"shape_{n}")) for n in names}
    for override in (dict(is_cu_seq_len=True), dict(with_ragged_offset_multiplier=True), dict(data_type=torch.float8_e4m3fn)):
        cfg = ExecConfig(**{**base, **override})
        cfg.fill_derived_fields()
        assert all(getattr(cfg, f"stride_{n}") == packed[n] for n in names), override


# Fixed public-contract regressions complement the seeded compact-origin sweeps.
_PHYSICAL_ORIGIN_CASES = [
    ("bfloat16", 128), ("float16", 512),
    ("float8_e4m3fn", 128), ("float8_e4m3fn", 512),
    ("float8_e5m2", 128), ("float8_e5m2", 512),
]


def _physical_origin_cfg(dtype_name, width):
    cfg = ExecConfig(
        data_type=getattr(torch, dtype_name), output_type=torch.bfloat16,
        rng_geom_seed=2451, rng_data_seed=2452,
        is_infer=True, is_padding=True, is_ragged=True,
        is_cu_seq_len=dtype_name == "float16", is_bias=False,
        is_alibi=False, is_block_mask=False, is_dropout=False,
        is_determin=False, batches=3, h_q=4, h_k=2, h_v=2,
        s_q=129, s_kv=147, d_qk=width, d_v=width,
        seq_len_q=[33, 65, 17], seq_len_kv=[17, 147, 80],
        fwd_stats=True, right_bound=0,
        diag_align=cudnn.diagonal_alignment.TOP_LEFT,
        declare_total_seq_len=True,
        ragged_origin_rows={
            "q": [16, 80, 192, 224], "k": [32, 96, 288, 384],
            "v": [64, 192, 384, 480], "o": [0, 64, 160, 224],
            "stats": [8, 64, 192, 224],
        },
    )
    cfg.fill_derived_fields()
    if dtype_name == "float16":
        cfg.ragged_stats_layout = "head_major"
        cfg.stride_stats = (cfg.s_q, cfg.total_q, 1, 1)
    return cfg


def _exec_physical_origin_case(cfg, request, cudnn_handle, *, mxfp8=False):
    cfg.is_mxfp8 = mxfp8
    print(cfg.to_repro_cmd(request.module.__file__), flush=True)
    runner = exec_sdpa_mxfp8 if mxfp8 else exec_sdpa_fp8 if cfg.data_type.itemsize == 1 else exec_sdpa
    runner(cfg, request, cudnn_handle)


@pytest.mark.L0
@pytest.mark.parametrize("dtype_name,width", _PHYSICAL_ORIGIN_CASES)
def test_sdpa_physical_origins_L0(dtype_name, width, request, cudnn_handle):
    """Logical lengths never specify Q/K/V/O/Stats physical row placement."""
    _exec_physical_origin_case(_physical_origin_cfg(dtype_name, width), request, cudnn_handle)


@pytest.mark.L0
@pytest.mark.parametrize("dtype_name,width", [case for case in _PHYSICAL_ORIGIN_CASES if case[0].startswith("float8_")])
def test_sdpa_physical_origins_mxfp8_L0(dtype_name, width, request, cudnn_handle):
    """Data gaps never change MXFP8's packed logical scale-tile coordinates."""
    _exec_physical_origin_case(_physical_origin_cfg(dtype_name, width), request, cudnn_handle, mxfp8=True)


@pytest.mark.L0
def test_sdpa_physical_origins_backend_L0(request, cudnn_handle):
    # Keep an explicit backend control for the shared storage contract. FP8
    # support is provider-dependent; its default and native cases above/below
    # cover it without requiring a backend plan that SM120 does not offer.
    cfg = _physical_origin_cfg("bfloat16", 128)
    cfg.plan_pin = {"engine": "backend"}
    _exec_physical_origin_case(cfg, request, cudnn_handle)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_physical_origin_pack_reference_and_repro():
    """A wrong compact interpretation must disagree even in the host oracle."""
    from sdpa.helpers import convert_uniform_to_packed, convert_packed_to_uniform, ragged_live_rows

    cfg = _physical_origin_cfg("bfloat16", 128)
    restored = ExecConfig.deserialize(cfg.serialize())
    assert restored.serialize() == cfg.serialize()
    for port in ("q", "k", "v", "o", "stats"):
        lengths = cfg.seq_len_kv if port in ("k", "v") else cfg.seq_len_q
        rows = cfg.ragged_origin_rows[port]
        capacity = cfg.total_kv if port in ("k", "v") else cfg.total_q
        lens = torch.tensor(lengths, dtype=torch.int32)
        uniform = torch.arange(3 * 2 * 147 * 8, dtype=torch.float32).reshape(3, 2, 147, 8)
        packed = convert_uniform_to_packed(uniform, lens, capacity, origins=rows)
        expected = uniform.clone()
        for i, length in enumerate(lengths):
            expected[i, :, length:] = 0
        torch.testing.assert_close(convert_packed_to_uniform(packed, lens, 147, origins=rows), expected, rtol=0, atol=0)
        assert not torch.equal(convert_packed_to_uniform(packed, lens, 147), expected), port
        live = ragged_live_rows(lengths, capacity, rows)
        assert int(live.sum()) == sum(lengths)
        assert torch.isnan(packed[~live]).all(), port


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("port", ["q", "k", "v", "o", "stats"])
def test_physical_origin_capacity_covers_each_port(port):
    cfg = _physical_origin_cfg("bfloat16", 128)
    cfg.ragged_origin_rows[port] = [row + 1024 for row in cfg.ragged_origin_rows[port]]
    field = "total_kv" if port in ("k", "v") else "total_q"
    with pytest.raises(AssertionError, match=field):
        cfg.fill_derived_fields()
    setattr(cfg, field, None)
    cfg.fill_derived_fields()
    assert getattr(cfg, field) >= cfg.ragged_origin_rows[port][-1]


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("rows", [[0, 16, 192, 224], [0, 64, 160], [0, -1, 160, 224]])
def test_physical_origin_rejects_invalid_storage(rows):
    cfg = _physical_origin_cfg("bfloat16", 128)
    cfg.ragged_origin_rows["q"] = rows
    with pytest.raises(AssertionError, match="q:"):
        cfg.fill_derived_fields()


# TransformerEngine's declaration contracts. TE builds graphs the seeded sweeps rarely draw: attn_scale bound at
# runtime (pass-by-value), THD with cu_seqlens_padded offsets, max_total_seq_len bucketed above the buffers, fused
# [.., 2|3, H, D] K/V or QKV records, token-major Stats. Each case runs EVERY offered plan with the opt-in FROST rows
# on (exec_sdpa_every_plan): a wrong row behind a non-default plan is still reachable through autotuning or a pin.
_TE_LENS = ([33, 65, 17], [47, 147, 80])
_TE_LAYOUT_IDS = ["bshd", "sbhd", "bshd_bs2hd", "sbhd_sb2hd", "bshd_bsh2d", "sbhd_sbh2d", "bs3hd", "sb3hd", "bsh3d", "sbh3d", "thd", "thd_t2hd", "thd_t3hd", "thd_th2d", "th3d"]


def _te_ragged(layout):
    from sdpa.random_config import _TE_LAYOUTS

    return _TE_LAYOUTS[layout]["q"][0] == "t"


def _te_fused_qkv(layout):
    """One fused QKV record per token: self-attention, so Q and K/V share lengths and heads."""
    from sdpa.random_config import _TE_LAYOUTS

    return _TE_LAYOUTS[layout]["q"][1] == 3
_TE_SCALES = {
    "const": (False, 1.0),
    "runtime": (True, 1.0),
    "runtime_neg": (True, -0.5),
    "runtime_zero": (True, 0.0),
}
_TE_MASKS = {
    "none": (None, None, cudnn.diagonal_alignment.TOP_LEFT),
    "causal": (None, 0, cudnn.diagonal_alignment.TOP_LEFT),
    "causal_br": (None, 0, cudnn.diagonal_alignment.BOTTOM_RIGHT),
}


_TE_BWD_BATCH = 32


def _te_bucket(tokens):
    """TE's max_total_seq_len bucket: the next power of two, at least 1024."""
    return max(1024, 1 << (tokens - 1).bit_length())


def _te_cfg(*, dtype, layout, d_qk, d_v, h_q, h_kv, mask, scale, train, padded=True, bucketed=True, seed=3087, bind="natural"):
    ragged = _te_ragged(layout)
    lens_q, lens_kv = _TE_LENS
    if _te_fused_qkv(layout):
        lens_kv = lens_q  # one fused QKV record per token: self-attention
    if ragged and train:
        # TE's THD backward buckets the batch to 32; the padding sequences are empty.
        lens_q, lens_kv = (list(lens) + [0] * (_TE_BWD_BATCH - len(lens)) for lens in (lens_q, lens_kv))
    runtime, factor = _TE_SCALES[scale]
    left_bound, right_bound, diag_align = _TE_MASKS[mask]
    cfg = ExecConfig(
        data_type=dtype, rng_geom_seed=seed, rng_data_seed=seed + 1,
        is_infer=not train, is_padding=ragged, is_ragged=ragged, is_cu_seq_len=False,
        is_bias=False, is_alibi=False, is_block_mask=False, is_dropout=False, is_determin=False,
        batches=len(lens_q), h_q=h_q, h_k=h_kv, h_v=h_kv,
        s_q=max(lens_q), s_kv=max(lens_kv), d_qk=d_qk, d_v=d_v,
        seq_len_q=list(lens_q) if ragged else [], seq_len_kv=list(lens_kv) if ragged else [],
        fwd_stats=True, left_bound=left_bound, right_bound=right_bound, diag_align=diag_align,
        attn_scale_value=factor * d_qk ** -0.5, runtime_attn_scale=runtime, te_layout=layout, te_bind_natural=bind == "natural",
        with_ragged_token_gap=False, with_ragged_head_gap=False,
    )
    cfg.shape_stats = (cfg.batches, h_q, cfg.s_q, 1)
    if ragged:
        rng = random.Random(seed)
        # One padded offset array per side, shared by every port of that side, as TE's cu_seqlens_padded is.
        rows_q = padded_origin_rows(lens_q, rng) if padded else None
        rows_kv = padded_origin_rows(lens_kv, rng) if padded else None
        if padded:
            cfg.ragged_origin_rows = {"q": rows_q, "o": rows_q, "stats": rows_q, "k": rows_kv, "v": rows_kv}
        # Buffers sized to the real (padded) token count; the bucket is declared on top of it.
        cfg.total_q = rows_q[-1] if padded else sum(lens_q)
        cfg.total_kv = rows_kv[-1] if padded else sum(lens_kv)
        if bucketed:
            cfg.declare_total_seq_len = True
            cfg.declared_token_slack = _te_bucket(max(cfg.total_q, cfg.total_kv)) - max(cfg.total_q, cfg.total_kv)
        cfg.ragged_stats_layout = "token_major"
        cfg.stride_stats = get_strides_from_layout(cfg.shape_stats, "bshd")
    cfg.fill_derived_fields()
    return cfg


def _run_te_case(cfg, request, cudnn_handle, monkeypatch):
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    print(cfg.to_repro_cmd(request.module.__file__), flush=True)
    exec_sdpa_every_plan(cfg, request, cudnn_handle)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("layout", [name for name in _TE_LAYOUT_IDS if name not in ("thd",)])
def test_te_layout_strides_are_views_of_fused_buffers(layout):
    """te_layout strides equal the strides of torch views into TE's physical [.., n, H, D] / [.., H, n, D] buffers,
    and the natural-shape tensor TE binds is that same view."""
    from sdpa.random_config import _TE_LAYOUTS, te_layout_strides, te_natural_view

    b, h, s, d = 2, 3, 5, 8
    shapes = {name: (b, h, s, d) for name in ("q", "k", "v", "o")}
    strides = te_layout_strides(layout, shapes)
    for name, (outer, n, *where) in _TE_LAYOUTS[layout].items():
        inner = (h, n, d) if where == ["h"] else (n, h, d)
        lead = (b * s,) if outer == "t" else (s, b) if outer == "sb" else (b, s)
        record = torch.empty(lead + inner)
        natural = record[..., 0, :] if where == ["h"] else record[..., 0, :, :]  # (.., h, d)
        if outer == "t":
            assert strides[name][1:] == (natural.stride(1), natural.stride(0), natural.stride(2)), name
            continue
        declared = natural.permute(1, 2, 0, 3) if outer == "sb" else natural.permute(0, 2, 1, 3)
        assert strides[name] == declared.stride(), name
        assert te_natural_view(layout, declared).shape == natural.shape and te_natural_view(layout, declared).stride() == natural.stride(), name


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("seed", range(16))
def test_padded_origin_rows_differ_from_length_prefix(seed):
    lens = [random.Random(seed).randint(0, 9) for _ in range(1 + seed % 4)]
    rows = padded_origin_rows(lens, random.Random(seed))
    prefix = [sum(lens[:i]) for i in range(len(lens) + 1)]
    assert len(rows) == len(lens) + 1 and rows[0] == 0
    assert all(start + length <= end for start, end, length in zip(rows, rows[1:], lens))
    assert rows != prefix and (len(lens) == 1 or rows[1:-1] != prefix[1:-1])


_FP16_IDS = {torch.float16: "fp16", torch.bfloat16: "bf16"}

# Serving-engine sliding-window caches (#3194): requests of mixed lengths over 16-token pages, a 128-key window under
# bottom-right causal. Every page wholly before a request's first visible key, and every dead table slot, holds NaN.
_WINDOW_LENS = {"prefill": ([256, 100, 256], [3000, 1337, 520]), "decode": ([1, 1, 1], [3000, 1337, 129])}


def _paged_window_cfg(*, dtype, d, phase, batch_invariant, tail=False, h_q=32, h_kv=8, seed=3194, block_size=16, d_v=None):
    lens_q, lens_kv = _WINDOW_LENS[phase]
    cfg = ExecConfig(
        data_type=dtype, rng_geom_seed=seed, rng_data_seed=seed + 1,
        is_alibi=False, is_infer=True, is_paged=True, is_bias=False, is_block_mask=False, is_padding=True,
        is_ragged=False, is_dropout=False, is_determin=False,
        batches=len(lens_q), d_qk=d, d_v=d if d_v is None else d_v, s_q=max(lens_q), s_kv=max(lens_kv), h_q=h_q, h_k=h_kv, h_v=h_kv,
        block_size=block_size, diag_align=cudnn.diagonal_alignment.BOTTOM_RIGHT, left_bound=128, right_bound=0,
        seq_len_q=list(lens_q), seq_len_kv=list(lens_kv),
        paged_nan_dead_pages=True, paged_nan_before_window=True, paged_nan_tail_rows=tail, batch_invariant=batch_invariant,
    )
    cfg.fill_derived_fields()
    return cfg


@pytest.mark.L0
@pytest.mark.parametrize("train", [False, True], ids=["fwd", "bwd"])
@pytest.mark.parametrize("d", [128, 512])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=_FP16_IDS.get)
def test_sdpa_te_thd_contract_L0(dtype, d, train, request, cudnn_handle, monkeypatch):
    """TE's THD graph: padded offsets, bucketed capacity, packed K/V [T, 2, H, D], token-major Stats, runtime scale."""
    cfg = _te_cfg(dtype=dtype, layout="thd_t2hd", d_qk=d, d_v=d, h_q=8, h_kv=4, mask="causal_br", scale="runtime_neg", train=train)
    _run_te_case(cfg, request, cudnn_handle, monkeypatch)


@pytest.mark.L0
@pytest.mark.parametrize("train", [False, True], ids=["fwd", "bwd"])
@pytest.mark.parametrize("layout", ["bshd_bs2hd", "sb3hd"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=_FP16_IDS.get)
def test_sdpa_te_dense_contract_L0(dtype, layout, train, request, cudnn_handle, monkeypatch):
    """TE's dense graphs on interleaved K/V and QKV records, with a runtime scale."""
    cfg = _te_cfg(dtype=dtype, layout=layout, d_qk=128, d_v=128, h_q=4, h_kv=4, mask="causal", scale="runtime", train=train)
    _run_te_case(cfg, request, cudnn_handle, monkeypatch)




@pytest.mark.L1
@pytest.mark.parametrize("train", [False, True], ids=["fwd", "bwd"])
@pytest.mark.parametrize("bind", ["natural", "declared"])
@pytest.mark.parametrize("scale", list(_TE_SCALES))
@pytest.mark.parametrize("layout", _TE_LAYOUT_IDS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=_FP16_IDS.get)
def test_sdpa_te_layout_x_scale_L1(dtype, layout, scale, bind, train, request, cudnn_handle, monkeypatch):
    """Every TE layout crossed with every attn_scale form (constant; runtime positive, negative, zero), each port bound
    as TE binds it (natural shape) and as the declared (B, H, S, D) view."""
    h_kv = 8 if _te_fused_qkv(layout) else 4
    cfg = _te_cfg(dtype=dtype, layout=layout, d_qk=128, d_v=128, h_q=8, h_kv=h_kv, mask="causal_br", scale=scale, train=train, bind=bind)
    _run_te_case(cfg, request, cudnn_handle, monkeypatch)


@pytest.mark.L1
@pytest.mark.parametrize("train", [False, True], ids=["fwd", "bwd"])
@pytest.mark.parametrize("mask", list(_TE_MASKS))
@pytest.mark.parametrize("h_q,h_kv", [(8, 4), (4, 4)], ids=["gqa", "mha"])
@pytest.mark.parametrize("d_qk,d_v", [(64, 64), (128, 128), (192, 128), (256, 256), (512, 512)], ids=lambda d: f"d{d}")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=_FP16_IDS.get)
def test_sdpa_te_thd_head_dims_L1(dtype, d_qk, d_v, h_q, h_kv, mask, train, request, cudnn_handle, monkeypatch):
    """TE's THD graph (padded offsets, bucketed capacity, packed K/V, token-major Stats, runtime scale) across head
    dims, GQA/MHA and causal top-left / bottom-right."""
    layout = "thd_t2hd" if d_qk == d_v else "thd"
    cfg = _te_cfg(dtype=dtype, layout=layout, d_qk=d_qk, d_v=d_v, h_q=h_q, h_kv=h_kv, mask=mask, scale="runtime", train=train)
    _run_te_case(cfg, request, cudnn_handle, monkeypatch)


@pytest.mark.L1
@pytest.mark.parametrize("train", [False, True], ids=["fwd", "bwd"])
@pytest.mark.parametrize("scale", ["const", "runtime"])
@pytest.mark.parametrize("layout", ["bshd", "sbhd", "bshd_bs2hd", "sbhd_sb2hd", "bs3hd", "bsh3d"])
@pytest.mark.parametrize("d", [64, 128, 256, 512])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=_FP16_IDS.get)
def test_sdpa_te_dense_head_dims_L1(dtype, d, layout, scale, train, request, cudnn_handle, monkeypatch):
    """TE's dense graphs on interleaved records across head dims, bound as TE binds them (natural shape)."""
    h_kv = 8 if _te_fused_qkv(layout) else 4
    cfg = _te_cfg(dtype=dtype, layout=layout, d_qk=d, d_v=d, h_q=8, h_kv=h_kv, mask="causal", scale=scale, train=train)
    _run_te_case(cfg, request, cudnn_handle, monkeypatch)


@pytest.mark.L1
@pytest.mark.parametrize("train", [False, True], ids=["fwd", "bwd"])
@pytest.mark.parametrize("padded,bucketed", [(False, False), (True, False), (False, True)], ids=["packed", "padded", "bucketed"])
@pytest.mark.parametrize("scale", ["const", "runtime"])
@pytest.mark.parametrize("d", [128, 256, 512])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=_FP16_IDS.get)
def test_sdpa_te_thd_offsets_x_capacity_L1(dtype, d, scale, padded, bucketed, train, request, cudnn_handle, monkeypatch):
    """Padded offsets and bucketed capacity one at a time, so a failure names the contract that broke."""
    cfg = _te_cfg(dtype=dtype, layout="thd", d_qk=d, d_v=d, h_q=8, h_kv=4, mask="causal", scale=scale, train=train, padded=padded, bucketed=bucketed)
    _run_te_case(cfg, request, cudnn_handle, monkeypatch)


@_random_cases(128, 888)
@pytest.mark.L1
def test_sdpa_random_fwd_ragged_unified_L1(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[1,4]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=8192, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1":0, "s_q=s_kv":5, "s_q=random":10, "s_q>s_kv":3}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=256, d_v_min=1, d_v_max=256, head_dim_distribution={"d_qk=d_v":1, "d_qk=random":1}, with_high_probability=[(128,128), (192,128), (256, 256)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=10),  # Modified from non-unified test
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 0}),  # Modified from non-unified test
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 1, "cu_ragged" : 1, "padded" : 0, "full" : 0}),
        with_sink_token=RandomChoice({True : 1, False : 3}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.implementation = getattr(cudnn.attention_implementation, request.config.getoption("--implementation") or "", cudnn.attention_implementation.UNIFIED)
    test.showConfig(test_no, request)

    exec_sdpa(test.cfg, request, cudnn_handle)


# The ragged offset multiplier (CUDNN_ATTR_TENSOR_RAGGED_OFFSET_MULTIPLIER) is only
# supported on the unified SDPA forward engine; backward/composite engines reject a
# non-default multiplier. The attribute itself requires cuDNN 9.24.0.
@pytest.mark.skipif(
    cudnn.backend_version() < 92400,
    reason="ragged offset multiplier requires cuDNN >= 9.24.0",
)
@_random_cases(128, 888)
@pytest.mark.L1
def test_sdpa_random_fwd_ragged_offset_multiplier_unified_L1(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.UNIFIED)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[1,4]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=8192, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1":0, "s_q=s_kv":5, "s_q=random":10, "s_q>s_kv":3}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=256, d_v_min=1, d_v_max=256, head_dim_distribution={"d_qk=d_v":1, "d_qk=random":1}, with_high_probability=[(128,128), (192,128), (256, 256)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 0}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged_mult" : 1, "cu_ragged_mult" : 1}),
        with_sink_token=RandomChoice({True : 1, False : 3}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    # Multiplier is only supported on the unified forward engine.
    test.cfg.implementation = cudnn.attention_implementation.UNIFIED
    test.showConfig(test_no, request)

    exec_sdpa(test.cfg, request, cudnn_handle)


# Additional seeds cover passing head dimensions and feature pairs missing from the odd draws.
@_random_cases(384, 888, extra_l0={32, 34, 78, 114, 186, 208}, witnesses=(38, 46, 130, 214, 370))
def test_sdpa_random_bwd_ragged_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=8, max=16),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=8192, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1":0, "s_q=s_kv":5, "s_q=random":10, "s_q>s_kv":3}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=256, d_v_min=1, d_v_max=256, head_dim_distribution={"d_qk=d_v":5, "d_qk=random":1}, with_high_probability=[(64,64), (128,128), (192,128), (256,256)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 1, "padded" : 0, "full" : 0}),
        is_deterministic=RandomChoice({True : 3, False : 1}),
        ragged_stats_layout=RandomChoice({"token_major" : 1, "head_major" : 1}),
        with_sink_token=RandomChoice({True : 1, False : 3}),
        with_stats_log2=RandomChoice({True : 1, False : 3}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_infer = False
    test.showConfig(test_no, request)

    if request.node.name in test.blocked_tests:
        pytest.skip(f"blocked test: {request.node.name}")
    exec_sdpa(test.cfg, request, cudnn_handle)


# # ==================================
# # L0 paged tests
# # ==================================

@_random_cases(384, 888)
@pytest.mark.L0
def test_sdpa_fwd_paged_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[1,4]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=64, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1":0, "s_q=s_kv":5, "s_q=random":10, "s_q>s_kv":3}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=128, d_v_min=1, d_v_max=128, head_dim_distribution={"d_qk=d_v":1, "d_qk=random":1}, with_high_probability=[(64,64), (128,128), (192,128)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 0, "padded" : 1, "full" : 0}),
        block_size=RandomBlockSize(min=1, max=1024, with_high_probability=[1,32,128]),
        with_sink_token=RandomChoice({True : 1, False : 3}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_paged = True
    test.showConfig(test_no, request)

    exec_sdpa(test.cfg, request, cudnn_handle)


@_random_cases(128, 888)
@pytest.mark.L0
def test_sdpa_fwd_paged_unified_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[1,4]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=64, s_kv_min=1, s_kv_max=512, s_q_distribution={"s_q=1":0, "s_q=s_kv":5, "s_q=random":10, "s_q>s_kv":3}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=128, d_v_min=1, d_v_max=128, head_dim_distribution={"d_qk=d_v":1, "d_qk=random":1}, with_high_probability=[(128,128), (192,128)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=10),  # Modified from non-unified test
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 0}),  # Modified from non-unified test
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 0, "padded" : 1, "cu_padded" : 1, "full" : 0}),
        block_size=RandomBlockSize(min=1, max=1024, with_high_probability=[1,32,128]),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_paged = True
    test.cfg.implementation = getattr(cudnn.attention_implementation, request.config.getoption("--implementation") or "", cudnn.attention_implementation.UNIFIED)
    test.showConfig(test_no, request)

    exec_sdpa(test.cfg, request, cudnn_handle)

# # ==========================================================
# # L0 paged decode on the FROST SM100 row (split-KV, ragged max)
# # ==========================================================

@_random_cases(128, 2001)
@pytest.mark.L0
def test_sdpa_fwd_paged_decode_split_frost_L0(env_info, test_no, request, cudnn_handle):
    """Paged decode (s_q=1) with the declared KV maximum drawn freely -- almost
    never a multiple of the 128-row KV tile, the FlashInfer spelling -- at a
    small batch, where the heuristic proposes a KV split. Every draw stays
    inside the SM100 row's paged contract (d_qk == d_v <= 256, page size a
    multiple of 8 dividing 128 or a multiple of it, padded, sink-free so the
    KV split is proposed) and must be served by FROST; the reference check
    covers the split + combine path.
    Own seed and function: widening test_sdpa_fwd_paged_L0 would reshuffle
    every downstream draw of that sweep."""
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=4, with_high_probability=[1,2]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=1, s_kv_min=129, s_kv_max=16384, s_q_distribution={"s_q=1":1}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=32, d_qk_max=256, d_v_min=32, d_v_max=256, head_dim_distribution={"d_qk=d_v":1}, with_high_probability=[(64,64), (128,128), (256,256)]),
        head_count=RandomHeadGenerator(min=1, max=16, head_group_options=(1, 4, 2)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=2, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"padded" : 1}),
        block_size=RandomBlockSize(min=8, max=1024, with_high_probability=[16,32,64,128]),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_paged = True
    test.showConfig(test_no, request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle)


PAGED_DECODE_SPLIT_FROST_CASES = [
    # (id, diag_align, right_bound): bottom-right causal is FlashInfer's MTP
    # spelling; no mask is its plain decode spelling (the one the split gate
    # over-declined: with no band covering the KV tail, a declared max that is
    # not a 128-multiple was mistaken for synthesized KV-tail padding).
    ("brcm",    cudnn.diagonal_alignment.BOTTOM_RIGHT, 0),
    ("no_mask", cudnn.diagonal_alignment.TOP_LEFT,     None),
]

@pytest.mark.parametrize("case_id,diag_align,right_bound", PAGED_DECODE_SPLIT_FROST_CASES, ids=[c[0] for c in PAGED_DECODE_SPLIT_FROST_CASES])
@pytest.mark.L0
def test_sdpa_fwd_paged_decode_split_frost_pinned_L0(env_info, case_id, diag_align, right_bound, request, cudnn_handle):
    """The FlashInfer paged-decode shape the split over-decline hit, pinned so a
    bisect lands on it: b=2, GQA 8:1, d=128, page 16, s_q=1, declared KV max
    4000 (not a multiple of the 128-row KV tile), per-batch lengths [4000, 3000].
    FROST must serve it; its leading plan is the KV split."""
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=2001,
        rng_geom_seed=2001,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_cu_seq_len=False,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=2,
        d_qk=128,
        d_v=128,
        s_q=1,
        s_kv=4000,
        h_q=8,
        h_k=1,
        h_v=1,
        block_size=16,
        diag_align=diag_align,
        left_bound=None,
        right_bound=right_bound,
        seq_len_q=[1, 1],
        seq_len_kv=[4000, 3000],
        implementation=cudnn.attention_implementation.AUTO,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, len(PAGED_DECODE_SPLIT_FROST_CASES)), request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle)

# # ==================================
# # L0 fprop block mask tests
# # ==================================

@_random_cases(32, 888, witnesses=(4,))
@pytest.mark.L0
def test_sdpa_random_fwd_unified_block_mask_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[1,4]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=8192, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1":0, "s_q=s_kv":5, "s_q=random":10, "s_q>s_kv":3}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=128, d_v_min=1, d_v_max=128, head_dim_distribution={"d_qk=d_v":1, "d_qk=random":1}, with_high_probability=[(128,128), (192,128)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 0}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 0, "padded" : 0, "full" : 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_block_mask = True
    test.cfg.implementation = cudnn.attention_implementation.UNIFIED
    test.showConfig(test_no, request)

    exec_sdpa(test.cfg, request, cudnn_handle)

# # ==================================
# # L0 paged KV with MLA-shaped head dims (d_qk != d_v) on the FROST SM100 row
# # ==================================

# The routing gate and the served-engine assertion are the shared
# _require_frost_sm100() / _exec_sdpa_on_frost() above.


def _paged_mla_randomization(s_q_s_kv):
    """The paged MLA sweep space shared by the decode and prefill-shaped fuzzes:
    the native d192x128 flavor and mixed dims such as (256, 128) / (64, 192) that
    ride the d256 envelope, page sizes {16, 32, 64, 128} (the FlashInfer / vLLM
    range), MHA and GQA head groups, every mask family, both f16 dtypes."""
    return RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[1,8]),
        s_q_s_kv=s_q_s_kv,
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=8, d_qk_max=256, d_v_min=8, d_v_max=256, head_dim_distribution={"d_qk=d_v":1, "d_qk=random":2}, with_high_probability=[(192,128), (256,128), (64,192)]),
        head_count=RandomHeadGenerator(min=4, max=32, head_group_options=(1, 1, 0)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=4, left_window_only=2, right_window_only=1, band_around_diag=1, no_mask=6),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 2}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 0, "padded" : 1, "full" : 0}),
        block_size=RandomBlockSize(min=16, max=128, with_high_probability=[16,32,64,128]),
    )


@_random_cases(64, 2006)
@pytest.mark.L0
def test_sdpa_fwd_paged_mla_decode_L0(env_info, test_no, request, cudnn_handle):
    """Paged decode / MTP (s_q in [1, 8]) over MLA-shaped head dims: the native
    d192x128 flavor ((192, 128); envelope for e.g. (136, 72)) and mixed dims such as
    (256, 128) / (64, 192) on the d256 envelope, next to the square draws the d128 /
    d256 flavors already served. Every graph must run and must be served by FROST
    (asserted through the routing tally): under the opt-in the row leads wherever it
    is eligible. At these shapes the d192x128 and d256 flavors run their prefill tile
    (only d128 has a decode tile; the tracker's gaps table records the measured
    d192x128 decode gap and its follow-up); the reference check covers the paged
    loader either way."""
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with _paged_mla_randomization(
        RandomSequenceLength(s_q_min=1, s_q_max=8, s_kv_min=2, s_kv_max=8192, s_q_distribution={"s_q=1":6, "s_q=s_kv":0, "s_q=random":4, "s_q>s_kv":0}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_paged = True
    test.showConfig(test_no, request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle)


@_random_cases(64, 2007)
@pytest.mark.L0
def test_sdpa_fwd_paged_mla_frost_L0(env_info, test_no, request, cudnn_handle):
    """Paged PREFILL-shaped queries (s_q in [64, 256]: chunked prefill over a paged
    cache) with MLA-shaped head dims on the FROST SM100 engine -- the d192x128 paged
    loader under every mask, page size and head group the decode sweep draws, at a Q
    extent where its prefill geometry is the right tile (B200 32/8, s_q=64,
    bottom-right causal: 244 us on FROST vs 917 us on the backend's prefill engine).
    Every graph that runs must be served by FROST (asserted through the routing
    tally). The s_q = s_kv branch of the sequence generator is off: it does not clamp
    to s_q_max and would draw full-square prefills up to 8192 rows."""
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with _paged_mla_randomization(
        RandomSequenceLength(s_q_min=64, s_q_max=256, s_kv_min=64, s_kv_max=8192, s_q_distribution={"s_q=1":0, "s_q=s_kv":0, "s_q=random":10, "s_q>s_kv":0}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_paged = True
    test.showConfig(test_no, request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle)


@pytest.mark.L0
def test_sdpa_fwd_paged_d192x128_decode_frost_L0(env_info, request, cudnn_handle):
    """Deterministic decode over a paged (192, 128) cache: b=8, 32/32 heads (a
    Kimi-Linear-class MLA layer), s_q=1, page 16, bf16, mixed per-batch KV lengths
    up to 4096 incl. a page/tile-boundary length, a one-token and a single-page
    sequence -- FlashInfer's spelling (no mask, per-batch seq_len_q of 1). Must run
    and must be served by sdpa_fwd_prefill_sm100 (a native decline fails here
    instead of passing green). This is the shape the d192x128 paged loader was
    measured on (the tracker's gaps table) and where its decode tile will land."""
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=2006,
        rng_geom_seed=2006,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=8,
        d_qk=192,
        d_v=128,
        s_q=1,
        s_kv=4096,
        h_q=32,
        h_k=32,
        h_v=32,
        block_size=16,
        diag_align=cudnn.diagonal_alignment.TOP_LEFT,
        left_bound=None,
        right_bound=None,
        seq_len_q=[1, 1, 1, 1, 1, 1, 1, 1],
        seq_len_kv=[4096, 3000, 17, 1, 2048, 129, 4095, 512],
        implementation=cudnn.attention_implementation.AUTO,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, 1), request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle)


@pytest.mark.parametrize("d_qk, d_v, h_q, h_kv", [(256, 128, 32, 32), (64, 192, 32, 8)], ids=["d256x128_mha", "d64x192_gqa"])
@pytest.mark.L0
def test_sdpa_fwd_paged_envelope_decode_frost_L0(env_info, request, cudnn_handle, d_qk, d_v, h_q, h_kv):
    """Deterministic decode over a paged cache on the mixed-dims ENVELOPE shapes this
    row newly admits onto the d256 flavor -- (256, 128) 32/32 MHA and (64, 192) 32/8
    GQA, head dims FROST serves zero-padded to the flavor's width. b=8, s_q=1, page
    16, bf16, mixed per-batch KV lengths up to 4096. Must run and must be served by
    FROST: the head-dim gate is the flavor the lowering SELECTS, and the previous
    "exactly one dim > 128" approximation declined both (INVERTED from a decline)."""
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=2008,
        rng_geom_seed=2008,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=8,
        d_qk=d_qk,
        d_v=d_v,
        s_q=1,
        s_kv=4096,
        h_q=h_q,
        h_k=h_kv,
        h_v=h_kv,
        block_size=16,
        diag_align=cudnn.diagonal_alignment.TOP_LEFT,
        left_bound=None,
        right_bound=None,
        seq_len_q=[1, 1, 1, 1, 1, 1, 1, 1],
        seq_len_kv=[4096, 3000, 17, 1, 2048, 129, 4095, 512],
        implementation=cudnn.attention_implementation.AUTO,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, 1), request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle)


@pytest.mark.L0
def test_sdpa_fwd_paged_d192x128_prefill_frost_L0(env_info, request, cudnn_handle):
    """Deterministic prefill-shaped queries over a paged (192, 128) cache: b=4, 32/8
    GQA, s_q=128 with per-batch query lengths (a full chunk, a partial chunk, one
    token, a chunk as long as its KV), page 16, bf16, bottom-right causal, mixed KV
    lengths up to 4096 -- chunked prefill on a Kimi-Linear-class layer. Must run and
    must be served by FROST (a native decline fails here instead of passing green)."""
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=2007,
        rng_geom_seed=2007,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=4,
        d_qk=192,
        d_v=128,
        s_q=128,
        s_kv=4096,
        h_q=32,
        h_k=8,
        h_v=8,
        block_size=16,
        diag_align=cudnn.diagonal_alignment.BOTTOM_RIGHT,
        left_bound=None,
        right_bound=0,
        seq_len_q=[128, 77, 1, 128],
        seq_len_kv=[4096, 3000, 129, 128],
        implementation=cudnn.attention_implementation.AUTO,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, 1), request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle)

# # ==================================
# # L0 paged d512 (DSv4-class) tests on the FROST SM100 engine
# # ==================================
#
# The d512 f16/bf16 flavor of sdpa_fwd_prefill_sm100 serves paged KV: native
# 512/512 and the (256, 512] envelope zero-padded. Every config below runs
# unpinned and must land on FROST -- the routing gate and the served-engine
# assertion are the shared _require_frost_sm100() / _exec_sdpa_on_frost() above
# (which opts FROST in for the call, so the default placement is not what is
# under test here; the kernels are: paged decode within 16 packed rows lowers
# onto the swap-AB decode tile on cc 10.0, the rest onto the d512 prefill
# tiles).

def _require_paged_d512_env():
    """Environment gates for the d512 paged configs below, checked BEFORE the
    strict wrapper so a missing prerequisite stays a skip: cuDNN >= 9.24.0 (the
    qualified forward floor for zero-length KV entries), then
    _require_frost_sm100() -- the SM100 class (cc 10.0-10.6) and a
    usable CuTe DSL (a missing or too-old DSL is a skip, not a failure: the
    native backend serving the graph then is a legitimate fallback, not a
    FROST regression)."""
    if cudnn.backend_version() < 92400:
        pytest.skip("zero sequence length forward SDPA is qualified on cuDNN 9.24.0 or higher")
    _require_frost_sm100()


@contextlib.contextmanager
def _must_run(request):
    """A function that claims every one of its draws is covered must not lose
    draws to the harness's WAIVED skips: inside this block a skip FAILS (dry runs
    excepted). Environment gates run before it (_require_paged_d512_env)."""
    try:
        yield
    except pytest.skip.Exception as e:
        if request.config.option.dryrun:
            raise
        pytest.fail(f"this config must run, not skip: {e}", pytrace=False)


@_random_cases(64, 2010)
@pytest.mark.L0
def test_sdpa_fwd_paged_d512_frost_L0(env_info, test_no, request, cudnn_handle):
    """Paged KV decode / speculative-decode (s_q in [1, 8]) on the d512 (DSv4-class)
    f16/bf16 flavor of the FROST SM100 engine: head dims in (256, 512] select the
    d512 kernel (d=384 rides its envelope zero-padded), GQA / MQA, page sizes
    16 .. 128, per-batch KV lengths incl. 0 and 1, no mask or (bottom-right)
    causal. Every draw must run on FROST unpinned -- strict (_must_run), so a
    WAIVED skip fails instead of silently thinning the claimed coverage. The KV
    pool extent draws from 2: a 1-token pool under s_q=1 is the s_q == s_kv == 1
    geometry the harness waives as a known issue (sdpa/fp16.py), which strict
    would fail (1 draw in ~1800 at s_kv_min=1); per-batch KV lengths still draw
    0 and 1."""
    _require_paged_d512_env()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[1,8]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=8, s_kv_min=2, s_kv_max=4096, s_q_distribution={"s_q=1":4, "s_q=s_kv":0, "s_q=random":4, "s_q>s_kv":0}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=264, d_qk_max=512, d_v_min=264, d_v_max=512, head_dim_distribution={"d_qk=d_v":1, "d_qk=random":1}, with_high_probability=[(512,512), (384,384)]),
        head_count=RandomHeadGenerator(min=1, max=32, head_group_options=(0, 2, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=1, no_mask=2),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 2}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 0, "padded" : 1, "full" : 0}),
        block_size=RandomBlockSize(min=16, max=128, with_high_probability=[16,32,64,128]),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_paged = True
    test.showConfig(test_no, request)

    with _must_run(request):
        _exec_sdpa_on_frost(test.cfg, request, cudnn_handle)


def _paged_d512_pinned_cfg(*, batches, s_q, h_q, h_kv, seq_len_q, seq_len_kv):
    """b x (h_q / h_kv) x s_q, d_qk = d_v = 512, padded paged KV (page 16) up to
    4096, bf16, inference, no mask -- the FlashInfer paged-wrapper contract."""
    cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=2010,
        rng_geom_seed=2010,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_cu_seq_len=False,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=batches,
        d_qk=512,
        d_v=512,
        s_q=s_q,
        s_kv=4096,
        h_q=h_q,
        h_k=h_kv,
        h_v=h_kv,
        block_size=16,
        diag_align=cudnn.diagonal_alignment.TOP_LEFT,
        left_bound=None,
        right_bound=None,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
    )
    cfg.fill_derived_fields()
    return cfg


PAGED_D512_PINNED_KV_HEADS = [1, 8]


@pytest.mark.parametrize("h_kv", PAGED_D512_PINNED_KV_HEADS, ids=["mqa_64_1", "gqa_64_8"])
@pytest.mark.L0
def test_sdpa_fwd_paged_d512_decode_frost_pinned_L0(env_info, h_kv, request, cudnn_handle):
    """DSv4-class d512 paged decode, pinned: b=8, 64 q heads over 1 (MQA) or 8
    (GQA) KV heads, d_qk = d_v = 512, s_q=1, mixed KV lengths up to 4096 incl. 0
    and 1, page 16, bf16 -- the FlashInfer decode-wrapper shape. Must run (a
    WAIVED skip fails) and be served by FROST under the opt-in; a bisect of the
    measured decode gap on this shape lands here."""
    _require_paged_d512_env()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = _paged_d512_pinned_cfg(batches=8, s_q=1, h_q=64, h_kv=h_kv, seq_len_q=[1] * 8, seq_len_kv=[4096, 1, 0, 300, 1024, 2048, 77, 129])
    test.showConfig((request.node.name, len(PAGED_D512_PINNED_KV_HEADS)), request)

    with _must_run(request):
        _exec_sdpa_on_frost(test.cfg, request, cudnn_handle)


@pytest.mark.L0
def test_sdpa_fwd_paged_d512_prefill_frost_pinned_L0(env_info, request, cudnn_handle):
    """Paged PREFILL-shaped d512 (chunked prefill over a page pool), pinned: b=4,
    GQA 16:2, d_qk = d_v = 512, s_q=128 with per-batch q lengths incl. partial
    chunks, KV lengths up to 4096, page 16, bf16, no mask. Must run (strict) and
    be served by FROST under the opt-in -- the routing tally must show FROST."""
    _require_paged_d512_env()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = _paged_d512_pinned_cfg(batches=4, s_q=128, h_q=16, h_kv=2, seq_len_q=[128, 100, 128, 64], seq_len_kv=[4096, 300, 1024, 2048])
    test.showConfig((request.node.name, 1), request)

    with _must_run(request):
        _exec_sdpa_on_frost(test.cfg, request, cudnn_handle)

# # ==================================
# # L0 fprop bias tests
# # ==================================

@_random_cases(32, 888)
@pytest.mark.L0
def test_sdpa_random_fwd_bias_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[1,4]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=4096, s_kv_min=1, s_kv_max=4096, s_q_distribution={"s_q=1":0, "s_q=s_kv":5, "s_q=random":10, "s_q>s_kv":3}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=128, d_v_min=1, d_v_max=128, head_dim_distribution={"d_qk=d_v":1, "d_qk=random":1}, with_high_probability=[(64,64), (128,128), (192,128)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=1),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 0, "padded" : 1, "full" : 1}),
        is_bias=RandomChoice({True : 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.showConfig(test_no, request)

    exec_sdpa(test.cfg, request, cudnn_handle)

# # ==================================
# # L0 bprop bias tests
# # ==================================

@_random_cases(32, 888, witnesses=(9,))
@pytest.mark.L0
def test_sdpa_random_bwd_bias_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=8, max=16),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=4096, s_kv_min=1, s_kv_max=4096, s_q_distribution={"s_q=1":0, "s_q=s_kv":5, "s_q=random":10, "s_q>s_kv":3}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=1, d_qk_max=256, d_v_min=1, d_v_max=256, head_dim_distribution={"d_qk=d_v":5, "d_qk=random":1}, with_high_probability=[(64,64), (128,128), (192,128), (256,256)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 0, "padded" : 4, "full" : 1}),
        is_bias=RandomChoice({True : 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_infer = False
    test.showConfig(test_no, request)

    if request.node.name in test.blocked_tests:
        pytest.skip(blocked_reason(request.node.name))
    exec_sdpa(test.cfg, request, cudnn_handle)


# # ==================================
# # L0 FP8 fprop tests
# # ==================================

@_random_cases(384, 999, witnesses=(69, 136))
@pytest.mark.L0
def test_sdpa_fp8_fwd_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[4]),
        s_q_s_kv=RandomSequenceLength(s_q_min=1, s_q_max=8192, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1": 2, "s_q=s_kv": 5, "s_q=random": 2}),
        # d up to 256: the fp8 forward sweep stopped at 192 while the backward
        # sweep drew 256, which is how the d=256 fp8 forward defect (GitHub
        # #981, FROST d256 fp8 TMEM race under masking) went unexercised here.
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=64, d_qk_max=256, d_v_min=64, d_v_max=256, head_dim_distribution={"d_qk=d_v": 2, "d_qk=random": 1}, with_high_probability=[(64, 64), (128, 128), (192, 128), (256, 256)]),
        head_count=RandomHeadGenerator(min=1, max=16, head_group_options=(1, 5, 2)),
        data_type=RandomChoice({torch.float8_e4m3fn: 2, torch.float8_e5m2: 1}),
        output_type=RandomChoice({torch.float8_e4m3fn: 1, torch.float8_e5m2: 1, torch.float16: 2}),
        # Block-scaled O epilogue (FROST d128 per-tensor FP8 only): FP4 O + E4M3
        # scales per 16 d (16) or E4M3 O + UE8M0 scales per 32 d (32), with the
        # sf_o output. exec_sdpa_fp8 folds it to 0 on configs the epilogue does
        # not serve (paged / ragged / d != 128), so the draw stays a plain fp8 run there.
        o_block_scale=RandomChoice({0: 6, 16: 1, 32: 1}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        # KNOWN GAP: a dense "padded" draw currently runs as full — exec_sdpa_fp8
        # binds seq_len tensors only for the paged and ragged paths, so the
        # padding mask is never applied here (only the ragged fp8 suites below
        # exercise real padding).
        is_ragged_or_padded_or_full=RandomChoice({"ragged": 0, "padded": 1, "full": 1}),
        with_sink_token=RandomChoice({True : 1, False : 2}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)
    test.cfg.implementation = getattr(cudnn.attention_implementation, request.config.getoption("--implementation") or "", cudnn.attention_implementation.AUTO)
    test.showConfig(test_no, request)

    # Randomly enable unfuse_fma via environment variable for SM100
    unfuse_fma = rng.choice([True, False])
    test.cfg.with_unfuse_fma = unfuse_fma
    if unfuse_fma:
        os.environ["CUDNN_UNFUSE_FMA"] = "1"
    elif "CUDNN_UNFUSE_FMA" in os.environ:
        del os.environ["CUDNN_UNFUSE_FMA"]

    compute_capability = torch.cuda.get_device_capability()
    if compute_capability[0] == 10:
        rescale_threshold = rng.choice([0.0, 2.0, 4.0])
    else:
        rescale_threshold = 0.0
    test.cfg.rescale_threshold = rescale_threshold
    os.environ["CUDNN_RESCALE_THRESHOLD"] = str(test.cfg.rescale_threshold)

    if request.node.name in test.blocked_tests:
        pytest.skip(f"blocked test: {request.node.name}")
    try:
        exec_sdpa_fp8(test.cfg, request, cudnn_handle)
    finally:
        if "CUDNN_UNFUSE_FMA" in os.environ:
            del os.environ["CUDNN_UNFUSE_FMA"]
        if "CUDNN_RESCALE_THRESHOLD" in os.environ:
            del os.environ["CUDNN_RESCALE_THRESHOLD"]


# # ==================================
# # L0 FP8 bprop tests
# # ==================================

@_random_cases(384, 998, witnesses=(33, 62, 212, 310, 332))
@pytest.mark.L0
def test_sdpa_fp8_bwd_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=4, with_high_probability=[1, 2]),
        s_q_s_kv=RandomSequenceLength(s_q_min=64, s_q_max=8192, s_kv_min=64, s_kv_max=8192, s_q_distribution={"s_q=1": 0, "s_q=s_kv": 5, "s_q=random": 5}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=64, d_qk_max=192, d_v_min=64, d_v_max=128, head_dim_distribution={"d_qk=d_v": 1, "d_qk=random": 0}, with_high_probability=[(64, 64), (128, 128), (192, 128)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float8_e4m3fn: 1}),
        output_type=RandomChoice({torch.float8_e4m3fn: 1, torch.float16: 1}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged": 0, "padded": 0, "full": 1}),
        is_deterministic=RandomChoice({True: 1, False: 1}),
        with_sink_token=RandomChoice({True : 1, False : 2}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    # The backward graph follows --implementation (AUTO by default); the forward stays on AUTO.
    test.cfg.bwd_implementation = getattr(cudnn.attention_implementation, request.config.getoption("--implementation") or "AUTO")
    test.cfg.is_infer = False
    test.showConfig(test_no, request)

    test.cfg.rescale_threshold = 0.0
    os.environ["CUDNN_RESCALE_THRESHOLD"] = str(test.cfg.rescale_threshold)

    if request.node.name in test.blocked_tests:
        pytest.skip(f"blocked test: {request.node.name}")
    try:
        exec_sdpa_fp8(test.cfg, request, cudnn_handle)
    finally:
        if "CUDNN_RESCALE_THRESHOLD" in os.environ:
            del os.environ["CUDNN_RESCALE_THRESHOLD"]


# # ==================================
# # L0 FP8 paged attention tests
# # ==================================

@_random_cases(32, 997)
@pytest.mark.L0
def test_sdpa_fp8_fwd_paged_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=4, with_high_probability=[1, 2]),
        s_q_s_kv=RandomSequenceLength(s_q_min=64, s_q_max=256, s_kv_min=64, s_kv_max=512, s_q_distribution={"s_q=1": 0, "s_q=s_kv": 5, "s_q=random": 5}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=64, d_qk_max=128, d_v_min=64, d_v_max=128, head_dim_distribution={"d_qk=d_v": 1, "d_qk=random": 0}, with_high_probability=[(64, 64), (128, 128)]),
        head_count=RandomHeadGenerator(min=1, max=4, head_group_options=(1, 2, 0)),
        data_type=RandomChoice({torch.float8_e4m3fn: 2, torch.float8_e5m2: 1}),
        output_type=RandomChoice({torch.float8_e4m3fn: 1, torch.float8_e5m2: 1, torch.float16: 1}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT: 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged": 0, "padded": 1, "full": 0}),
        block_size=RandomBlockSize(min=16, max=128, with_high_probability=[16, 32, 64]),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_paged = True
    test.showConfig(test_no, request)

    compute_capability = torch.cuda.get_device_capability()
    if compute_capability[0] == 10:
        rescale_threshold = rng.choice([0.0, 2.0, 4.0])
    else:
        rescale_threshold = 0.0
    test.cfg.rescale_threshold = rescale_threshold
    os.environ["CUDNN_RESCALE_THRESHOLD"] = str(test.cfg.rescale_threshold)

    if request.node.name in test.blocked_tests:
        pytest.skip(f"blocked test: {request.node.name}")
    try:
        exec_sdpa_fp8(test.cfg, request, cudnn_handle)
    finally:
        if "CUDNN_RESCALE_THRESHOLD" in os.environ:
            del os.environ["CUDNN_RESCALE_THRESHOLD"]


# # ==================================
# # L0 FP8 paged decode / paged prefill on the FROST SM100 per-tensor FP8 engine
# # ==================================
#
# FlashInfer-shaped fp8 KV-cache decode / MTP: sdpa_fp8 over E4M3/E5M2 page pools,
# s_q in [1, 8] ("s_q=1" weighted), GQA, page sizes {16, 32, 64, 128}, per-batch KV
# lengths (partial last pages, zero-length sequences), and the masks a decode step
# spells: none (plain decode), a causal upper bound top-left or bottom-right (MTP,
# each batch's diagonal anchored at its own KV length) and a left sliding window.
# Every request has >= 1 query token (the harness zeroes a dead Q row on BOTH sides
# of the compare, so a draw of all-zero Q lengths would pass vacuously).
#
# Routing. FROST engines are opt-in; under the opt-in the fp8 row's proposal leads the
# plan list for every paged fp8 graph it accepts, and every draw of the decode fuzz is
# inside its paged envelope (d <= 128 at the fp8 graphs' 16-granularity, dense Q,
# contract page sizes, bottom-right only under a causal bound), so each config ASSERTS
# that sdpa_fwd_prefill_sm100_fp8 served it over the DEFAULT walk: the harness only
# tallies which engine ran, and a silent fall-through to the backend would otherwise
# hide a decline. The pinned cases are the FlashInfer-shaped 64/4 decode graph (the
# capability win: without a Stats output cuDNN 9.26's backend engine fails to build it)
# and a prefill-shaped chunked-prefill graph. All three opt in to the harness's
# dead-page NaN poison (cfg.paged_nan_dead_pages): the FROST kernel promises a TMA-OOB
# page -1 for every table slot past a sequence's live pages, so a dereferenced dead slot
# fails the compare instead of passing silently. The harness pages K/V as HND pools
# ([pages, H_kv, page, D]) only; NHD pools are covered by the strict twins' hnd
# parametrization in test/python/sdpa/frost/test_sdpa_fwd_paged_sm100.py. The measured
# gap to the backend's decode engine at decode shapes is a kernel follow-up
# (SUPPORT_MATRIX_TRACKER.md gaps table: fp8 d128 decode tile), not a routing rule.

FROST_FP8_ENGINE = "sdpa_fwd_prefill_sm100_fp8"
FROST_FP8_ENGINE_KEY = f"frost:{FROST_FP8_ENGINE}"

def _exec_sdpa_fp8_expect_frost(cfg, request, cudnn_handle, strict=True, engine=FROST_FP8_ENGINE):
    """The fp8 twin of _exec_sdpa_on_frost: exec_sdpa_fp8, then assert the FROST FP8
    engine ``engine`` (the SM100 row by default; the cc 10.7 sweeps pass their own row's
    name) served the graph (the harness only tallies which engine ran; a decline falls
    through to the backend silently). ``strict`` turns the harness's own skips (a validator
    rejection, "unsupported forward graph") into failures: a config that claims FROST
    coverage must run."""
    import frost_routing
    from cudnn.sdpa.fwd.kernels.sm100.fp8_flavor_contract import padded_shape

    owners = {
        (64, 64): ("sdpa_fwd_sm100_d128_fp8_multi_q", "sdpa_fwd_sm100_d128_fp8_dual_kv", "sdpa_fwd_sm100_d128_fp8_swap_ab"),
        (128, 128): ("sdpa_fwd_sm100_d128_fp8_multi_q", "sdpa_fwd_sm100_d128_fp8_dual_kv", "sdpa_fwd_sm100_d128_fp8_swap_ab"),
        (192, 128): ("sdpa_fwd_sm100_d192_fp8_multi_q",),
        (256, 256): ("sdpa_fwd_sm100_d256_fp8_single_q", "sdpa_fwd_sm100_d128_fp8_swap_ab"),
        (512, 512): ("sdpa_fwd_sm100_d512_fp8_role_split",),
    }
    owner_shape = padded_shape(cfg) if torch.cuda.get_device_capability() in ((10, 0), (10, 3)) else (cfg.d_qk, cfg.d_v)
    names = owners.get(owner_shape, (engine,)) if engine == FROST_FP8_ENGINE else (engine,)
    if engine == "sdpa_fwd_prefill_sm107_fp8":
        from cudnn.sdpa.fwd.kernels.sm107.fp8_flavor_contract import padded_shape as rubin_padded_shape

        names = {
            (64, 64): ("sdpa_fwd_sm107_d128_fp8_multi_q",),
            (128, 128): ("sdpa_fwd_sm107_d128_fp8_multi_q", "sdpa_fwd_sm107_d128_fp8_swap_ab"),
            (192, 128): ("sdpa_fwd_sm107_d192_fp8_multi_q",),
            (256, 256): ("sdpa_fwd_sm107_d256_fp8_single_q", "sdpa_fwd_sm107_d128_fp8_swap_ab"),
            (512, 512): ("sdpa_fwd_sm107_d512_fp8_role_split",),
        }.get(rubin_padded_shape(cfg), (engine,))
    keys = tuple(f"frost:{name}" for name in names)
    before = sum(frost_routing.snapshot().get(key, 0) for key in keys)
    cfg.fuzz_plan_owners = names  # random-plan axis: knobs only, on the asserted rows
    try:
        exec_sdpa_fp8(cfg, request, cudnn_handle)
    except pytest.skip.Exception as e:
        if strict and not request.config.option.dryrun:
            pytest.fail(f"FROST-asserting fp8 config must run, not skip: {e}", pytrace=False)
        raise
    after = sum(frost_routing.snapshot().get(key, 0) for key in keys)
    assert after == before + 1, f"expected {keys} to serve this graph; routing tally: {frost_routing.snapshot()}"


@pytest.mark.L0
@pytest.mark.parametrize("b,h,hk,d,skv,page,dtype,qlens,kvlens", [
    (4, 7, 7, 64, 175, 128, torch.float8_e5m2, [2, 2, 7, 1], [34, 133, 121, 32]),
    (5, 5, 1, 96, 3439, 32, torch.float8_e4m3fn, [1, 1, 5, 3, 1], [3050, 128, 2572, 2010, 3009]),
])
def test_sdpa_fp8_paged_equal_head_and_query_axes(request, cudnn_handle, monkeypatch, b, h, hk, d, skv, page, dtype, qlens, kvlens):
    """BSHD allocation axes must bind as BHSD even when H == S hides the swap."""
    _require_frost_fp8_paged_leads()
    cfg = ExecConfig(
        data_type=dtype, output_type=dtype, rng_geom_seed=827, rng_data_seed=1045226910,
        is_infer=True, is_paged=True, paged_nan_dead_pages=True, is_padding=True,
        is_ragged=False, is_cu_seq_len=False, batches=b, h_q=h, h_k=hk, h_v=hk,
        s_q=h, s_kv=skv, d_qk=d, d_v=d, block_size=page, seq_len_q=qlens, seq_len_kv=kvlens,
        diag_align=cudnn.diagonal_alignment.TOP_LEFT, rescale_threshold=4.0,
    )
    cfg.fill_derived_fields()
    monkeypatch.setenv("CUDNN_RESCALE_THRESHOLD", "4.0")
    _exec_sdpa_fp8_expect_frost(cfg, request, cudnn_handle)


@_random_cases(64, 2005)
@pytest.mark.L0
def test_sdpa_fp8_fwd_paged_decode_frost_L0(env_info, test_no, request, cudnn_handle):
    """Decode / MTP-shaped (s_q <= 8) fp8 paged graphs over the DEFAULT plan walk, each
    asserting the FROST fp8 row served it (block note above); a harness skip stays a skip."""
    _require_frost_fp8_paged_leads()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=16, with_high_probability=[8, 16]),
        s_q_s_kv=RandomSequenceLength(s_q_min=1, s_q_max=8, s_kv_min=1, s_kv_max=4096, s_q_distribution={"s_q=1": 6, "s_q=s_kv": 0, "s_q=random": 4}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=64, d_qk_max=128, d_v_min=64, d_v_max=128, head_dim_distribution={"d_qk=d_v": 1, "d_qk=random": 0}, with_high_probability=[(64, 64), (128, 128)], multiple_of=16),
        head_count=RandomHeadGenerator(min=4, max=32, head_group_options=(1, 6, 1)),
        data_type=RandomChoice({torch.float8_e4m3fn: 2, torch.float8_e5m2: 1}),
        output_type=RandomChoice({torch.float8_e4m3fn: 1, torch.float8_e5m2: 1, torch.float16: 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=5, causal=3, left_window_only=2),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT: 1, cudnn.diagonal_alignment.BOTTOM_RIGHT: 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged": 0, "padded": 1, "full": 0}),
        block_size=RandomBlockSize(min=16, max=128, with_high_probability=[16, 32, 64, 128]),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_paged = True
    test.cfg.paged_nan_dead_pages = True
    # A decode / MTP step has at least one query token per request; the KV lengths stay
    # free (0 and partial-page sequences are the point of the paged draw).
    test.cfg.seq_len_q = [max(1, n) for n in test.cfg.seq_len_q]
    # Bottom-right alignment needs a causal upper bound (right_bound == 0 on the causal and
    # sliding-window draws); a no-mask draw is plain decode and stays top-left.
    if test.cfg.right_bound is None:
        test.cfg.diag_align = cudnn.diagonal_alignment.TOP_LEFT
    # The FROST FP8 kernels bake a 4-binade lazy-rescale threshold (config_sm100.rescale_threshold)
    # and the backend honors the same value; the reference mirrors what it is handed, so pin it.
    test.cfg.rescale_threshold = 4.0
    test.showConfig(test_no, request)

    if request.node.name in test.blocked_tests:
        pytest.skip(f"blocked test: {request.node.name}")
    try:
        # Set inside the try, after the blocked-test skip: a config that skips must not
        # leak the value into the worker (the serializers read it into later graphs' JSON).
        os.environ["CUDNN_RESCALE_THRESHOLD"] = str(test.cfg.rescale_threshold)
        _exec_sdpa_fp8_expect_frost(test.cfg, request, cudnn_handle, strict=False)
    finally:
        if "CUDNN_RESCALE_THRESHOLD" in os.environ:
            del os.environ["CUDNN_RESCALE_THRESHOLD"]


@pytest.mark.L0
def test_sdpa_fp8_fwd_paged_decode_pinned_frost_L0(env_info, request, cudnn_handle):
    """FlashInfer-shaped fp8 KV-cache decode: B=32, 64/4 heads (PackGQA), d128, S_q=1,
    page 16, mixed per-batch KV lengths up to 4096 (partial last pages, a zero-length
    and a one-token sequence, page and tile boundaries); e4m3 pools, f16 O. Over the
    default walk, asserting the FROST fp8 row served it (what a bisect of this path
    needs; a harness skip fails). Without Stats (the FlashInfer spelling) cuDNN 9.26's
    backend engine fails to build this graph -- the real-data twin over that spelling
    is test_paged_graph_fp8_flashinfer_shaped_decode_default_walk in
    test/python/sdpa/frost/test_sdpa_fwd_paged_sm100.py."""
    _require_frost_fp8_paged_leads()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.float8_e4m3fn,
        output_type=torch.float16,
        rng_data_seed=2005,
        rng_geom_seed=2005,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        paged_nan_dead_pages=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=32,
        d_qk=128,
        d_v=128,
        s_q=1,
        s_kv=4096,
        h_q=64,
        h_k=4,
        h_v=4,
        block_size=16,
        diag_align=cudnn.diagonal_alignment.TOP_LEFT,
        left_bound=None,
        right_bound=None,
        seq_len_q=[1] * 32,
        seq_len_kv=[4096, 1, 0, 17, 16, 15, 128, 129, 127, 2048, 3000, 4095, 33, 1000, 1279, 512,
                    4096, 7, 8, 9, 640, 1023, 1024, 1025, 2047, 300, 77, 2500, 3999, 100, 200, 4000],
        rescale_threshold=4.0,
        implementation=cudnn.attention_implementation.AUTO,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, 1), request)

    try:
        os.environ["CUDNN_RESCALE_THRESHOLD"] = str(test.cfg.rescale_threshold)
        _exec_sdpa_fp8_expect_frost(test.cfg, request, cudnn_handle, strict=True)
    finally:
        if "CUDNN_RESCALE_THRESHOLD" in os.environ:
            del os.environ["CUDNN_RESCALE_THRESHOLD"]


@pytest.mark.L0
def test_sdpa_fp8_fwd_paged_prefill_pinned_frost_L0(env_info, request, cudnn_handle):
    """Paged (chunked) prefill over fp8 pools: B=4, 16/2 heads (PackGQA), d128, s_q=128,
    page 16, e4m3 pools, f16 O, per-batch Q lengths (full, partial, one token) and KV
    lengths (full, partial last page, one token, zero). Over the default walk, asserting
    the FROST fp8 row served it (a fall-through to the backend or a harness skip fails)."""
    _require_frost_fp8_paged_leads()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.float8_e4m3fn,
        output_type=torch.float16,
        rng_data_seed=2006,
        rng_geom_seed=2006,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        paged_nan_dead_pages=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=4,
        d_qk=128,
        d_v=128,
        s_q=128,
        s_kv=1024,
        h_q=16,
        h_k=2,
        h_v=2,
        block_size=16,
        diag_align=cudnn.diagonal_alignment.TOP_LEFT,
        left_bound=None,
        right_bound=None,
        seq_len_q=[128, 100, 1, 64],
        seq_len_kv=[1024, 300, 17, 0],
        rescale_threshold=4.0,
        implementation=cudnn.attention_implementation.AUTO,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, 1), request)

    try:
        os.environ["CUDNN_RESCALE_THRESHOLD"] = str(test.cfg.rescale_threshold)
        _exec_sdpa_fp8_expect_frost(test.cfg, request, cudnn_handle, strict=True)
    finally:
        if "CUDNN_RESCALE_THRESHOLD" in os.environ:
            del os.environ["CUDNN_RESCALE_THRESHOLD"]


# # ==================================
# # L0 FP8 THD (ragged) fprop tests
# # ==================================

@_random_cases(32, 996)
@pytest.mark.L0
def test_sdpa_fp8_fwd_ragged_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=4, with_high_probability=[1, 2]),
        s_q_s_kv=RandomSequenceLength(s_q_min=64, s_q_max=256, s_kv_min=64, s_kv_max=512, s_q_distribution={"s_q=1": 0, "s_q=s_kv": 5, "s_q=random": 5}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=64, d_qk_max=128, d_v_min=64, d_v_max=128, head_dim_distribution={"d_qk=d_v": 1, "d_qk=random": 0}, with_high_probability=[(64, 64), (128, 128)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float8_e4m3fn: 2, torch.float8_e5m2: 1}),
        output_type=RandomChoice({torch.float8_e4m3fn: 1, torch.float8_e5m2: 1, torch.float16: 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT: 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged": 1, "cu_ragged": 1, "cu_ragged_mult": 1, "padded": 0, "full": 0}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)
    test.showConfig(test_no, request)

    compute_capability = torch.cuda.get_device_capability()
    if compute_capability[0] == 10:
        rescale_threshold = rng.choice([0.0, 2.0, 4.0])
    else:
        rescale_threshold = 0.0
    test.cfg.rescale_threshold = rescale_threshold
    os.environ["CUDNN_RESCALE_THRESHOLD"] = str(test.cfg.rescale_threshold)

    if request.node.name in test.blocked_tests:
        pytest.skip(f"blocked test: {request.node.name}")
    try:
        exec_sdpa_fp8(test.cfg, request, cudnn_handle)
    finally:
        if "CUDNN_RESCALE_THRESHOLD" in os.environ:
            del os.environ["CUDNN_RESCALE_THRESHOLD"]


# # ==================================
# # L0 FP8 THD (ragged) bprop tests
# # ==================================

@pytest.mark.skipif(
    cudnn.backend_version() <= 92100,
    reason="ragged FP8 backward requires cuDNN > 9.21.0",
)
@_random_cases(32, 995, witnesses=(31,))
@pytest.mark.L0
def test_sdpa_fp8_bwd_ragged_L0(env_info, test_no, request, cudnn_handle):

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=4, with_high_probability=[1, 2]),
        s_q_s_kv=RandomSequenceLength(s_q_min=64, s_q_max=8192, s_kv_min=64, s_kv_max=8192, s_q_distribution={"s_q=1": 0, "s_q=s_kv": 5, "s_q=random": 5}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=64, d_qk_max=128, d_v_min=64, d_v_max=128, head_dim_distribution={"d_qk=d_v": 1, "d_qk=random": 0}, with_high_probability=[(64, 64), (128, 128)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float8_e4m3fn: 1}),
        output_type=RandomChoice({torch.float8_e4m3fn: 1, torch.float16: 1}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT: 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged": 1, "padded": 0, "full": 0}),
        is_deterministic=RandomChoice({True: 1, False: 1}),
        with_sink_token=RandomChoice({True: 1, False: 2}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    # The backward graph follows --implementation (AUTO by default); the forward stays on AUTO.
    test.cfg.bwd_implementation = getattr(cudnn.attention_implementation, request.config.getoption("--implementation") or "AUTO")
    test.cfg.is_infer = False
    test.showConfig(test_no, request)

    test.cfg.rescale_threshold = 0.0
    os.environ["CUDNN_RESCALE_THRESHOLD"] = str(test.cfg.rescale_threshold)

    if request.node.name in test.blocked_tests:
        pytest.skip(f"blocked test: {request.node.name}")
    try:
        exec_sdpa_fp8(test.cfg, request, cudnn_handle)
    finally:
        if "CUDNN_RESCALE_THRESHOLD" in os.environ:
            del os.environ["CUDNN_RESCALE_THRESHOLD"]


# # ==================================
# # L0 MXFP8 fprop tests
# # ==================================

@_random_cases(384, 1001, witnesses=(34, 241))
@pytest.mark.L0
def test_sdpa_mxfp8_fwd_L0(env_info, test_no, request, cudnn_handle):
    if torch.cuda.get_device_capability() < (10, 0):
        pytest.skip("MXFP8 SDPA requires Blackwell (SM100+)")

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=4),
        s_q_s_kv=RandomSequenceLength(s_q_min=128, s_q_max=8192, s_kv_min=128, s_kv_max=8192, s_q_distribution={"s_q=1": 0, "s_q=s_kv": 1, "s_q=random": 1}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=64, d_qk_max=256, d_v_min=64, d_v_max=256, head_dim_distribution={"d_qk=d_v": 1, "d_qk=random": 0}, with_high_probability=[(64, 64), (128, 128), (192, 128), (256, 256)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float8_e4m3fn: 3, torch.float8_e5m2: 1}),
        output_type=RandomChoice({torch.float16: 2, torch.bfloat16: 1}),  # FP16 more often for tighter tolerance testing
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        # full-only: the sdpa_mxfp8 API has no seq_len/padding arguments, so a
        # "padded" draw would silently run dense-full (exec_sdpa_mxfp8 never
        # reads seq_len_q/kv) and inflate padded coverage. When the API grows
        # seq-len support, re-add padded/ragged draws — the shared
        # packed_token_capacity / convert_uniform_to_packed helpers then give
        # the NaN-poisoned capacity tails that catch the GitHub #624 class.
        is_ragged_or_padded_or_full=RandomChoice({"full": 1}),
        with_sink_token=RandomChoice({True : 1, False : 2}),
        # Block-scaled O on the FROST d128 MXFP8 kernel: FP4 O + E4M3/16 scales (16)
        # or E4M3 O + UE8M0/32 scales (32) with the sf_o output. exec_sdpa_mxfp8
        # folds it to 0 on configs the epilogue does not serve (d != 128, unfuse_fma,
        # a ragged KV tail without a covering causal band, FROST engines off, a block
        # size the arch's MXFP8 engine row does not serve such as 16 on SM120), so the draw
        # stays a plain mxfp8 run there.
        o_block_scale=RandomChoice({0: 6, 16: 1, 32: 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_mxfp8 = True
    test.cfg.implementation = getattr(cudnn.attention_implementation, request.config.getoption("--implementation") or "", cudnn.attention_implementation.AUTO)

    # Randomly enable unfuse_fma via environment variable for SM100
    unfuse_fma = rng.choice([True, False])
    test.cfg.with_unfuse_fma = unfuse_fma
    if unfuse_fma:
        os.environ["CUDNN_UNFUSE_FMA"] = "1"
    elif "CUDNN_UNFUSE_FMA" in os.environ:
        del os.environ["CUDNN_UNFUSE_FMA"]

    compute_capability = torch.cuda.get_device_capability()
    if compute_capability[0] == 10:
        rescale_threshold = rng.choice([0.0, 2.0, 4.0])
    else:
        rescale_threshold = 0.0
    test.cfg.rescale_threshold = rescale_threshold
    os.environ["CUDNN_RESCALE_THRESHOLD"] = str(test.cfg.rescale_threshold)

    test.showConfig(test_no, request)

    if request.node.name in test.blocked_tests:
        pytest.skip(f"blocked test: {request.node.name}")
    try:
        exec_sdpa_mxfp8(test.cfg, request, cudnn_handle)
    finally:
        if "CUDNN_UNFUSE_FMA" in os.environ:
            del os.environ["CUDNN_UNFUSE_FMA"]
        if "CUDNN_RESCALE_THRESHOLD" in os.environ:
            del os.environ["CUDNN_RESCALE_THRESHOLD"]

# # ==================================
# # L0 MXFP8 paged KV cache on the FROST SM100 MXFP8 row
# # ==================================
#
# sdpa_mxfp8 over page pools whose F8_128x4 descales page with K/V (page_size % 128). The
# cuDNN backend declines every MXFP8 paged graph, so each config asserts FROST routing.

FROST_MXFP8_ENGINE = "sdpa_fwd_prefill_sm100_mxfp8"
FROST_MXFP8_ENGINE_KEY = f"frost:{FROST_MXFP8_ENGINE}"
# Default-offered (behind the backend) since 2026-11-16; the backend declines paged MXFP8, so the default walk reaches it (#2630).
FROST_MXFP8_D256_OWNER = "sdpa_fwd_sm100_d256_mxfp8_single_q"


def _exec_sdpa_mxfp8_expect_frost(cfg, request, cudnn_handle, strict=True, engine=FROST_MXFP8_ENGINE):
    """exec_sdpa_mxfp8, then assert the FROST MXFP8 row ``engine`` (the SM100 row by default;
    the cc 10.7 sweeps pass their own row's name) served the graph; with ``strict`` a harness
    skip (every engine declined) is a failure, so an unserved config cannot pass silently."""
    if engine == _cc107_engine("mxfp8"):
        engine = _cc107_mxfp8_owner(cfg.d_qk, cfg.d_v)
    owners = {
        (64, 64): ("sdpa_fwd_sm100_d128_mxfp8_multi_q",),
        (128, 128): ("sdpa_fwd_sm100_d128_mxfp8_multi_q",),
        (192, 128): ("sdpa_fwd_sm100_d192_mxfp8_multi_q",),
        (256, 256): ("sdpa_fwd_sm100_d256_mxfp8_single_q",),
        (512, 512): ("sdpa_fwd_sm100_d512_mxfp8_slice_recompute", "sdpa_fwd_sm100_d512_mxfp8_retained_p"),
    }
    names = owners.get((cfg.d_qk, cfg.d_v), (engine,)) if engine == FROST_MXFP8_ENGINE else (engine,)
    keys = tuple(f"frost:{name}" for name in names)
    before = sum(frost_routing.snapshot().get(key, 0) for key in keys)
    cfg.fuzz_plan_owners = names  # random-plan axis: knobs only, on the asserted rows
    try:
        exec_sdpa_mxfp8(cfg, request, cudnn_handle)
    except pytest.skip.Exception as e:
        if strict and not request.config.option.dryrun:
            pytest.fail(f"FROST-asserting mxfp8 config must run, not skip: {e}", pytrace=False)
        raise
    after = sum(frost_routing.snapshot().get(key, 0) for key in keys)
    assert after == before + 1, f"expected {keys} to serve this graph; routing tally: {frost_routing.snapshot()}"


def _run_mxfp8_paged(test, test_no, request, cudnn_handle):
    test.showConfig(test_no, request)
    if request.node.name in test.blocked_tests:
        pytest.skip(f"blocked test: {request.node.name}")
    try:
        os.environ["CUDNN_RESCALE_THRESHOLD"] = str(test.cfg.rescale_threshold)
        _exec_sdpa_mxfp8_expect_frost(test.cfg, request, cudnn_handle)
    finally:
        if "CUDNN_RESCALE_THRESHOLD" in os.environ:
            del os.environ["CUDNN_RESCALE_THRESHOLD"]


@_random_cases(64, 2006)
@pytest.mark.L0
def test_sdpa_mxfp8_fwd_paged_decode_frost_L0(env_info, test_no, request, cudnn_handle):
    """Decode / MTP-shaped (s_q <= 8) MXFP8 paged graphs at page sizes 128 / 256, d256, over the
    default plan walk, each asserting the FROST MXFP8 row served it."""
    _require_frost_sm100(FROST_MXFP8_D256_OWNER)

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=16, with_high_probability=[4, 16]),
        s_q_s_kv=RandomSequenceLength(s_q_min=1, s_q_max=8, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1": 6, "s_q=s_kv": 0, "s_q=random": 4}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=256, d_qk_max=256, d_v_min=256, d_v_max=256, head_dim_distribution={"d_qk=d_v": 1}),
        head_count=RandomHeadGenerator(min=2, max=32, head_group_options=(1, 8, 2)),
        data_type=RandomChoice({torch.float8_e4m3fn: 2, torch.float8_e5m2: 1}),
        output_type=RandomChoice({torch.float16: 1, torch.bfloat16: 1}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=5, causal=3, left_window_only=2),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT: 1, cudnn.diagonal_alignment.BOTTOM_RIGHT: 1}),
        is_ragged_or_padded_or_full=RandomChoice({"padded": 1}),
        with_sink_token=RandomChoice({True: 1, False: 3}),
        block_size=RandomBlockSize(min=128, max=256, with_high_probability=[128, 256]),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_mxfp8 = True
    test.cfg.is_paged = True
    # A decode / MTP step has at least one query token per request. KV lengths stay free.
    test.cfg.seq_len_q = [max(1, n) for n in test.cfg.seq_len_q]
    # Bottom-right alignment needs a causal upper bound.
    if test.cfg.right_bound is None:
        test.cfg.diag_align = cudnn.diagonal_alignment.TOP_LEFT
    # The FROST MXFP8 kernels bake the 4-binade lazy-rescale threshold.
    test.cfg.rescale_threshold = 4.0
    _run_mxfp8_paged(test, test_no, request, cudnn_handle)


MXFP8_PAGED_PINNED_CASES = [
    # (id, batches, h_q, h_kv, s_q, s_kv, block_size, diag_align, right_bound, seq_len_kv)
    ("qwen35_decode", 32, 32, 2, 1, 4096, 128, cudnn.diagonal_alignment.TOP_LEFT, None, [4096, 1, 0, 129, 2049, 4095, 130, 3000] * 4),
    ("qwen35_mtp4_br", 8, 32, 2, 4, 4096, 128, cudnn.diagonal_alignment.BOTTOM_RIGHT, 0, [4096, 4, 700, 129, 2049, 4095, 130, 3000]),
    ("chunked_prefill_512", 2, 8, 2, 512, 8192, 256, cudnn.diagonal_alignment.BOTTOM_RIGHT, 0, [8192, 700]),
]


@pytest.mark.parametrize("case_id,batches,h_q,h_kv,s_q,s_kv,block_size,diag_align,right_bound,seq_len_kv", MXFP8_PAGED_PINNED_CASES, ids=[c[0] for c in MXFP8_PAGED_PINNED_CASES])
@pytest.mark.L0
def test_sdpa_mxfp8_fwd_paged_pinned_frost_L0(env_info, case_id, batches, h_q, h_kv, s_q, s_kv, block_size, diag_align, right_bound, seq_len_kv, request, cudnn_handle):
    """Qwen3.5-shaped MXFP8 paged decode / MTP and a chunked-prefill step, pinned."""
    _require_frost_sm100(FROST_MXFP8_D256_OWNER)
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.float8_e4m3fn,
        output_type=torch.bfloat16,
        rng_data_seed=2006,
        rng_geom_seed=2006,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_mxfp8=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=batches,
        d_qk=256,
        d_v=256,
        s_q=s_q,
        s_kv=s_kv,
        h_q=h_q,
        h_k=h_kv,
        h_v=h_kv,
        block_size=block_size,
        diag_align=diag_align,
        right_bound=right_bound,
        rescale_threshold=4.0,
        seq_len_q=[s_q] * batches,
        seq_len_kv=list(seq_len_kv),
    )
    test.cfg.fill_derived_fields()
    _run_mxfp8_paged(test, (request.node.name, len(MXFP8_PAGED_PINNED_CASES)), request, cudnn_handle)


@pytest.mark.L0
def test_sdpa_mxfp8_fwd_narrow_band_phantom_frost_L0(env_info, request, cudnn_handle):
    """A narrow top-left band peels a head phantom KV step whose tile is also the whole unmasked band (#1604: GPU hang)."""
    _require_frost_sm100(FROST_MXFP8_ENGINE)
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.float8_e4m3fn,
        output_type=torch.float16,
        rng_data_seed=1058998424,
        rng_geom_seed=1604,
        is_alibi=False,
        is_infer=True,
        is_paged=False,
        is_mxfp8=True,
        o_block_scale=32,
        is_bias=False,
        is_block_mask=False,
        is_padding=False,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=4,
        d_qk=128,
        d_v=128,
        s_q=157,
        s_kv=545,
        h_q=4,
        h_k=4,
        h_v=4,
        diag_align=cudnn.diagonal_alignment.TOP_LEFT,
        left_bound=1,
        right_bound=29,
        rescale_threshold=2.0,
    )
    test.cfg.fill_derived_fields()
    _run_mxfp8_paged(test, (request.node.name, 1), request, cudnn_handle)


# # ==================================
# # L0 MXFP8 bprop tests
# # ==================================

# Retain every passing MXFP8 seed in the GB200 baseline and representative declines.
@_random_cases(512, 1002, extra_l0={
        6, 10, 12, 16, 30, 46, 48, 54, 70, 74, 92, 98, 102, 114, 120, 122, 128, 130, 156, 164, 170, 174, 178, 184,
        204, 206, 224, 236, 238, 240, 244, 264, 268, 270, 282, 294, 304, 306, 316, 322, 332, 334, 340, 346, 348, 358,
        360, 362, 364, 388, 394, 398, 414, 426, 428, 440, 442, 444, 456, 464, 472, 476, 494, 496, 502, 504,
    }, witnesses=(59, 450))
@pytest.mark.skipif(cudnn.backend_version() < 92900, reason="Known MXFP8 backward amax issue in cuDNN < 9.29")
def test_sdpa_mxfp8_bwd_L0(env_info, test_no, request, cudnn_handle):
    if torch.cuda.get_device_capability() < (10, 0):
        pytest.skip("MXFP8 SDPA requires Blackwell (SM100+)")

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # d_qk = d_v = 256 is served by the frontend-only FROST engine
    # (sdpa_bwd_sm100_mxfp8, opt-in, BSHD-physical only); the cuDNN backend
    # serves up to d_qk=192/d_v=128. Draws no engine serves skip.
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=4),
        s_q_s_kv=RandomSequenceLength(s_q_min=256, s_q_max=8192, s_kv_min=256, s_kv_max=8192, s_q_distribution={"s_q=1": 0, "s_q=s_kv": 1, "s_q=random": 1}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=64, d_qk_max=256, d_v_min=64, d_v_max=256, head_dim_distribution={"d_qk=d_v": 1, "d_qk=random": 0}, with_high_probability=[(64, 64), (128, 128), (192, 128), (256, 256)]),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float8_e4m3fn: 2, torch.float8_e5m2: 0}),
        output_type=RandomChoice({torch.float16: 2, torch.bfloat16: 1}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged": 0, "padded": 0, "full": 1}),
        is_deterministic=RandomChoice({True: 1, False: 0}),
        with_sink_token=RandomChoice({True : 1, False : 2}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)
        test.cfg.use_causal_mask = test.cfg.left_bound is None and test.cfg.right_bound == 0

    test.cfg.is_mxfp8 = True
    # The backward graph follows --implementation (AUTO by default); the forward stays on AUTO.
    test.cfg.bwd_implementation = getattr(cudnn.attention_implementation, request.config.getoption("--implementation") or "AUTO")
    test.cfg.is_infer = False

    test.cfg.rescale_threshold = 0.0
    os.environ["CUDNN_RESCALE_THRESHOLD"] = str(test.cfg.rescale_threshold)

    test.showConfig(test_no, request)

    if request.node.name in test.blocked_tests:
        pytest.skip(f"blocked test: {request.node.name}")
    try:
        exec_sdpa_mxfp8(test.cfg, request, cudnn_handle)
    finally:
        if "CUDNN_RESCALE_THRESHOLD" in os.environ:
            del os.environ["CUDNN_RESCALE_THRESHOLD"]

# # ===================
# # Single repro test
# # ===================

MIXED_SEQ_LEN_FORM_CASES = [
    ("q", cudnn.diagonal_alignment.TOP_LEFT, None),
    ("kv", cudnn.diagonal_alignment.TOP_LEFT, None),
    ("q", cudnn.diagonal_alignment.BOTTOM_RIGHT, 0),
    ("kv", cudnn.diagonal_alignment.BOTTOM_RIGHT, 0),
]


@pytest.mark.parametrize(
    "cu_sides,diag_align,right_bound",
    MIXED_SEQ_LEN_FORM_CASES,
    ids=["cu_q", "cu_kv", "cu_q_brcm", "cu_kv_brcm"],
)
@pytest.mark.L0
def test_sdpa_mixed_seq_len_forms_L0(env_info, cu_sides, diag_align, right_bound, request, cudnn_handle):
    """Mixed-form sequence lengths: cumulative on one side, per-batch on the other.

    Deterministic configs with non-uniform per-batch lengths, so misreading one
    side's form cannot produce a passing result. The bottom-right causal cases
    guard the DiagonalBandMask alignment derivation, which must treat the two
    sides' forms independently. Requires cuDNN 9.25+ (skips below via exec_sdpa).
    """
    # Mixed forms are gated in the UNIFIED surface; request it explicitly rather
    # than relying on AUTO resolving to it.
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.UNIFIED)
    test.cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=1234,
        rng_geom_seed=5678,
        is_alibi=False,
        is_infer=True,
        is_paged=False,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_cu_seq_len=True,
        cu_seq_len_sides=cu_sides,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=4,
        d_qk=64,
        d_v=64,
        s_q=256,
        s_kv=512,
        h_q=3,
        h_k=3,
        h_v=3,
        diag_align=diag_align,
        left_bound=None,
        right_bound=right_bound,
        seq_len_q=[128, 100, 256, 37],
        seq_len_kv=[96, 64, 512, 200],
        implementation=cudnn.attention_implementation.UNIFIED,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, len(MIXED_SEQ_LEN_FORM_CASES)), request)

    exec_sdpa(test.cfg, request, cudnn_handle)


# # ==================================
# # L0 paged decode / MTP tests on the FROST d128 decode tile (SM100, opt-in)
# # ==================================

# The routing gate and the served-engine assertion are the shared
# _require_frost_sm100() / _exec_sdpa_on_frost(..., cga=1) above: cga=1 pins the
# d128 DECODE tile behind sdpa_fwd_prefill_sm100's TILE_CGA_M knob.


@_random_cases(128, 2008)
@pytest.mark.L0
def test_sdpa_fwd_paged_decode_tile_frost_L0(env_info, test_no, request, cudnn_handle):
    """Paged decode / MTP shapes the FROST d128 decode tile serves: s_q in [1, 8]
    (mostly 1), GQA groups that divide the 128-row tile (4/8/16), one that does
    not (96/8: G=12 packs 4 -- partial PackGQA -- with three packed heads per KV
    head) and MQA, d in
    {64, 128} (d64 rides the d128 envelope), page sizes 16..128, no mask /
    bottom-right causal / sliding window. No sink draw here: the decode tile's sink
    arm is pinned by test_sdpa_paged_decode_sink_* above. Asserts the decode tile served the graph.
    """
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=32, with_high_probability=[1,8,32]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=8, s_kv_min=16, s_kv_max=4096, s_q_distribution={"s_q=1":6, "s_q=random":4}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=64, d_qk_max=128, d_v_min=64, d_v_max=128, head_dim_distribution={"d_qk=d_v":1}, with_high_probability=[(64,64), (128,128)]),
        head_count=RandomChoice({(64, 4, 4) : 3, (64, 8, 8) : 3, (32, 2, 2) : 2, (16, 1, 1) : 1, (8, 8, 8) : 1, (96, 8, 8) : 2}),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=4, left_window_only=2, no_mask=6),
        diag_align=RandomChoice({cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"padded" : 1}),
        block_size=RandomBlockSize(min=16, max=128, with_high_probability=[16,32,64,128]),
        with_sink_token=RandomChoice({False : 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    # (head_count is a RandomChoice of (h_q, h_k, h_v) triples, not a
    # RandomHeadGenerator: every group here rides the decode tile -- 4 / 8 / 16
    # / MQA / MHA pack whole, 96/8 packs 4 of its 12 heads (s_q * 4 <= 32 rows).)
    test.cfg.is_paged = True
    # Decode / MTP: every batch carries all its s_q query tokens (FlashInfer's contract).
    test.cfg.seq_len_q = [test.cfg.s_q] * test.cfg.batches
    test.cfg.fill_derived_fields()
    test.showConfig(test_no, request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, cga=1)


@pytest.mark.L0
def test_sdpa_fwd_paged_decode_tile_flashinfer_pinned_L0(env_info, request, cudnn_handle):
    """The FlashInfer paged-decode shape (Qwen3-235B: b=32, H=64/4, d=128, s_q=1,
    s_kv=4096, page 16, bf16, padding mask, no causal mask) pinned deterministically,
    asserting FROST's d128 decode tile (TILE_CGA_M=1) serves it. This is the shape
    the decode tile was measured on (B200: 117.9 us prefill tile -> decode tile, see
    sm100/d128_f16_single_q/kernel.py); a git bisect of that number lands here.
    """
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=2008,
        rng_geom_seed=2008,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_cu_seq_len=False,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=32,
        d_qk=128,
        d_v=128,
        s_q=1,
        s_kv=4096,
        h_q=64,
        h_k=4,
        h_v=4,
        block_size=16,
        diag_align=cudnn.diagonal_alignment.TOP_LEFT,
        left_bound=None,
        right_bound=None,
        seq_len_q=[1] * 32,
        seq_len_kv=[4096, 1, 129, 4000, 2048, 17, 4096, 3333] * 4,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, 1), request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, cga=1)


@_random_cases(128, 2003)
@pytest.mark.L0
def test_sdpa_fwd_paged_decode_mtp_frost_L0(env_info, test_no, request, cudnn_handle):
    """Paged GQA decode (S_q=1) and MTP (S_q in [2, 8]) on the FROST SM100 d128
    flavor: bottom-right causal weighted, head groups up to 16:1 (incl. a group
    that does not divide the tile), page sizes 16..128, padded per-batch lengths.
    Every draw is inside the FROST paged contract and every unit fits one decode
    tile (S_q * PACK_G <= 128), so the d128 decode tile (TILE_CGA_M=1) must serve
    it -- a wider fuzz of that tile than test_sdpa_fwd_paged_decode_tile_frost_L0:
    top-left alignment, right-window and band masks, any d_qk / d_v <= 128,
    batches to 64, KV to 8192."""
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    # Create the randomization context within the test
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=64, with_high_probability=[8,32]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=8, s_kv_min=8, s_kv_max=8192, s_q_distribution={"s_q=1":6, "s_q=random":4}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=8, d_qk_max=128, d_v_min=8, d_v_max=128, head_dim_distribution={"d_qk=d_v":3, "d_qk=random":1}, with_high_probability=[(128,128), (64,64)]),
        head_count=RandomChoice({(64, 4, 4) : 3, (64, 8, 8) : 2, (16, 4, 4) : 1, (24, 2, 2) : 1, (8, 1, 1) : 1, (32, 32, 32) : 1}),  # (h_q, h_k, h_v): 16:1, 8:1, 4:1, 12:1 (partial PackGQA: packs 4 of 12), MQA, MHA
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=4, right_window_only=1, band_around_diag=1, no_mask=6),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 3}),
        is_ragged_or_padded_or_full=RandomChoice({"padded" : 1}),
        block_size=RandomBlockSize(min=16, max=128, with_high_probability=[16,32,64,128]),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_paged = True
    # Decode / MTP: every batch carries all its s_q query tokens (FlashInfer's contract).
    test.cfg.seq_len_q = [test.cfg.s_q] * test.cfg.batches
    test.cfg.fill_derived_fields()
    test.showConfig(test_no, request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, cga=1)


# FlashInfer's cudnn paged decode graph (Qwen3-235B-style 64/4 heads, d128, page 16) and its MTP sibling.
FI_PAGED_DECODE_CASES = [
    # (s_q, diag_align, right_bound, cga): cga pins the tile behind sdpa_fwd_prefill_sm100's
    # TILE_CGA_M knob -- 1 the d128 decode tile (S_q * PACK_G <= 128), 2 the prefill pipeline.
    (1,  cudnn.diagonal_alignment.TOP_LEFT,     None, 1),  # S_q=1, no mask: the wrapper's spelling today
    (4,  cudnn.diagonal_alignment.BOTTOM_RIGHT, 0,    1),  # MTP S_q=4, bottom-right causal: 64 packed rows
    (16, cudnn.diagonal_alignment.BOTTOM_RIGHT, 0,    2),  # 16 speculative tokens: 256 packed rows, one cga2 cluster
]


@pytest.mark.parametrize("s_q,diag_align,right_bound,cga", FI_PAGED_DECODE_CASES, ids=["decode_sq1", "mtp_sq4_brcm", "chunk_sq16_brcm_prefill_tile"])
@pytest.mark.L0
def test_sdpa_fwd_paged_decode_fi_shapes_frost_L0(env_info, s_q, diag_align, right_bound, cga, request, cudnn_handle):
    """FlashInfer's paged decode graph pinned: b=32, 64/4 heads, d128 bf16, page 16,
    per-batch KV lengths mixed up to 4096 (page and tile boundaries, 1, and for the
    causal cases a length below S_q), served by the FROST SM100 engine on the tile
    the heuristics select for the unit's rows: the decode tile for decode and MTP,
    the cga2 prefill tile (on the plain scheduler -- the one-cluster rule) for a
    16-token speculative chunk whose 256 packed rows overflow one decode tile."""
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    seq_len_kv = [4096, 4095, 4080, 3000, 2048, 2047, 1024, 129, 128, 127, 100, 17, 16, 15, 8, 1] * 2
    seq_len_kv[-1] = 3  # below S_q for MTP: keyless bottom-right rows
    test.cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=2003,
        rng_geom_seed=2003,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_cu_seq_len=False,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=32,
        d_qk=128,
        d_v=128,
        s_q=s_q,
        s_kv=4096,
        h_q=64,
        h_k=4,
        h_v=4,
        block_size=16,
        diag_align=diag_align,
        left_bound=None,
        right_bound=right_bound,
        seq_len_q=[s_q] * 32,
        seq_len_kv=seq_len_kv,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, len(FI_PAGED_DECODE_CASES)), request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, cga=cga)


@pytest.mark.L0
def test_sdpa_fwd_dense_mtp_decode_tile_sink_keyless_rows_frost_L0(env_info, request, cudnn_handle):
    """Multi-token decode geometry from the review of PR #1094: bf16, dense padded
    KV (declared s_kv=128), d=128, 4/1 heads, s_q=4 under BOTTOM_RIGHT alignment
    with right_bound=0, one batch holding a single live key -- three of its four
    rows have no key at all, so the sink is their whole mass and O must be 0 --
    and one with all 128 keys, sink_token, on the d128 decode tile. Dense because
    the FROST row declines paged + sink today. The harness draws the sink from
    N(0, 0.5); the -120 sink that underflowed the decode tile's fold on exactly
    this geometry (O = NaN, LSE = -inf) is pinned in
    test/python/sdpa/frost/test_sdpa_fwd_decode_d128_sm100.py
    (test_decode_kernel_keyless_rows_sink_magnitude and its graph-path twin).
    The backend can serve an s_q=4 sink graph too; the routing assertion keeps
    the decode tile the kernel under test.
    """
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=1094,
        rng_geom_seed=1094,
        is_alibi=False,
        is_infer=True,
        is_paged=False,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_cu_seq_len=False,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=2,
        d_qk=128,
        d_v=128,
        s_q=4,
        s_kv=128,
        h_q=4,
        h_k=1,
        h_v=1,
        diag_align=cudnn.diagonal_alignment.BOTTOM_RIGHT,
        left_bound=None,
        right_bound=0,
        seq_len_q=[4, 4],
        seq_len_kv=[1, 128],
        with_sink_token=True,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, 1), request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, cga=1)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_sdpa_thd_batch_stride_int32_overflow_L0(env_info, request, cudnn_handle):
    """Packed-THD decode whose whole-buffer size exceeds INT32_MAX elements.

    The FROST THD views bound the extent-1 batch dim with ``T * token_stride``;
    the kernel ABI checks every stride against the int32 range, so a packed KV
    buffer of more than 2^31 elements failed at execute with "Out of bound
    k_tensor.strides[0]" (GitHub #980, found by the dsv3/kimi_k3 model suites:
    h=128, d_qk=192, ~57k packed KV tokens). The random sweeps in this file
    cannot reach that boundary within their memory budget (their largest packed
    stride is 32 * 8192 * 32 * 192 = 1.6e9), so this pins it deterministically:
    128 heads x d_qk=192 x 90,800 packed KV tokens = 2.23e9 > 2^31. K alone is
    4.4 GiB -- that size is the bug's precondition, not a knob.
    """
    # Peak is about 8.4 GiB. Other processes on the card (CUDA contexts, other pipelines) can still hold memory.
    if torch.cuda.mem_get_info()[0] < 10 * 2**30:
        pytest.skip("needs 10 GiB free: a >4 GiB packed K buffer plus V and reference")
    seq_len_kv = [11400] * 4 + [11300] * 4  # 90,800 tokens; each K token is 128*192 elements
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=980,
        rng_geom_seed=980,
        is_alibi=False,
        is_infer=True,
        is_paged=False,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_cu_seq_len=False,
        is_ragged=True,
        with_ragged_token_gap=False,  # packed contract: token stride = h*d exactly
        with_ragged_head_gap=False,
        is_dropout=False,
        is_determin=False,
        batches=len(seq_len_kv),
        d_qk=192,
        d_v=64,  # keeps V at ~1.5 GiB; only K needs to cross the boundary
        s_q=1,
        s_kv=max(seq_len_kv),
        h_q=128,
        h_k=128,
        h_v=128,
        diag_align=cudnn.diagonal_alignment.TOP_LEFT,
        left_bound=None,
        right_bound=None,
        seq_len_q=[1] * len(seq_len_kv),
        seq_len_kv=seq_len_kv,
    )
    test.cfg.fill_derived_fields()
    assert sum(seq_len_kv) * test.cfg.h_k * test.cfg.d_qk > 2**31, "config must cross the int32 element boundary"
    test.showConfig((request.node.name, 1), request)

    exec_sdpa(test.cfg, request, cudnn_handle)


# # ==================================
# # L0 paged decode d256 (FROST decode tile) tests
# # ==================================

# The two templates the SM100 d256 row lowers onto (frost_routing tallies
# "frost:<engine>:<template>", sdpa/helpers.note_frost_routing); the gate and the
# routing assertion are the shared _require_frost_sm100 / _exec_sdpa_on_frost.
FROST_D256_DECODE_TEMPLATE = "decode_d256_f16"
FROST_D256_PREFILL_TEMPLATE = "prefill_d256_f16"
# Packed Q rows (S_q x GQA group) the adapter routes onto the decode tile
# (config_sm100.D256_DECODE_ROUTED_MAX_Q_ROWS); the prefill d256 tile serves the rest.
FROST_D256_DECODE_MAX_ROWS = 16


def _decode_d256_heads(rng):
    """Head groups the decode tile packs whole: 8:1 (two tokens per 16-row tile at
    S_q = 1) and 16:1 (one), over 1, 2 or 4 KV heads (Qwen3-Next 16/2, Qwen3.5 32/2)."""
    group = rng.choice([8, 16])
    h_k = rng.choice([1, 2, 4])
    return group * h_k, h_k, h_k


@_random_cases(128, 2009)
@pytest.mark.L0
def test_sdpa_fwd_paged_decode_d256_frost_L0(env_info, test_no, request, cudnn_handle):
    """Decode-shaped paged d256 (Qwen3-Next / Qwen3.5 class): S_q in [1, 8] over 8:1
    and 16:1 groups, page sizes 16..128, both diagonal alignments with causal /
    sliding-window / band masks, mixed per-batch lengths (zeros included); inference
    graphs (the harness runs a backward otherwise, and paged KV is forward-only).
    The FROST engine row must serve every config -- the decode tile
    (sm100/d256_f16_swap_ab/kernel.py) while S_q x group <= 16 rows, the prefill d256 tile
    above that -- so the routing tally is asserted: a decline would fall back to
    the backend silently and pass on the wrong kernel, and a decode-shaped draw
    quietly served by the prefill tile would pass on the slower one.
    """
    _require_frost_sm100()

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[4, 8]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=8, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1":6, "s_q=random":4}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=256, d_qk_max=256, d_v_min=256, d_v_max=256, head_dim_distribution={"d_qk=d_v":1}),
        head_count=_decode_d256_heads,
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, band_around_diag=5, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 2}),
        is_ragged_or_padded_or_full=RandomChoice({"padded" : 1}),
        block_size=RandomBlockSize(min=16, max=128, with_high_probability=[16,32,64,128]),
        with_sink_token=RandomChoice({False : 1}),  # the paged d256 sink arm is pinned above (test_sdpa_paged_decode_sink_d256_frost_L0)
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_paged = True
    test.showConfig(test_no, request)

    # A packed group (8 or 16 divides the tile) rides the decode tile while its
    # S_q x group rows fit; past that the prefill d256 tile serves the graph.
    decode_shaped = test.cfg.s_q * (test.cfg.h_q // test.cfg.h_k) <= FROST_D256_DECODE_MAX_ROWS
    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, template=FROST_D256_DECODE_TEMPLATE if decode_shaped else None)


# (model heads, s_q, diagonal alignment, right bound, the template that must serve it)
D256_DECODE_PINNED_CASES = [
    (32, 1, cudnn.diagonal_alignment.TOP_LEFT,     None, FROST_D256_DECODE_TEMPLATE),   # Qwen3.5 32/2: 16 packed rows
    (32, 2, cudnn.diagonal_alignment.BOTTOM_RIGHT, 0,    FROST_D256_PREFILL_TEMPLATE),  # Qwen3.5 MTP: 32 rows, the unrouted wide tile
    (16, 2, cudnn.diagonal_alignment.BOTTOM_RIGHT, 0,    FROST_D256_DECODE_TEMPLATE),   # Qwen3-Next 16/2 MTP: 16 packed rows
]


@pytest.mark.parametrize("h_q,s_q,diag_align,right_bound,expect_template", D256_DECODE_PINNED_CASES, ids=["qwen35_sq1", "qwen35_sq2_brcm", "qwen3next_sq2_brcm"])
@pytest.mark.L0
def test_sdpa_fwd_paged_decode_d256_qwen35_frost_L0(env_info, h_q, s_q, diag_align, right_bound, expect_template, request, cudnn_handle):
    """Qwen3.5 / Qwen3-Next decode as served: b=32, 32/2 or 16/2 heads, d=256, page
    16, mixed KV lengths up to 4096 -- the S_q = 1 step and the S_q = 2 MTP step
    (bottom-right causal).  Pins WHICH template serves each: the decode tile
    (`decode_d256_f16`) for the 16-row shapes it was built for, and the prefill
    d256 tile for the 32-row Qwen3.5 MTP step -- the 32-column decode tile is
    compiled but not routed (an eager regression: 90 us unsplit / 96-103 us split
    against the prefill tile's 66 us on B200), so a change that routes it must
    come with the numbers and flip this pin.
    """
    _require_frost_sm100()

    rng = random.Random(2009)
    seq_len_kv = [rng.randint(s_q, 4096) for _ in range(32)]
    seq_len_kv[0] = 4096
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=2009,
        rng_geom_seed=2009,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_cu_seq_len=False,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=32,
        d_qk=256,
        d_v=256,
        s_q=s_q,
        s_kv=4096,
        h_q=h_q,
        h_k=2,
        h_v=2,
        diag_align=diag_align,
        left_bound=None,
        right_bound=right_bound,
        seq_len_q=[s_q] * 32,
        seq_len_kv=seq_len_kv,
        block_size=16,
    )
    test.cfg.fill_derived_fields()
    test.showConfig((request.node.name, len(D256_DECODE_PINNED_CASES)), request)

    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, template=expect_template)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("d_qk,d_v", [(128, 128), (192, 128), (256, 256), (512, 512)])
@pytest.mark.parametrize("binder", ["native", "python"])
def test_sdpa_thd_output_stride_int64(d_qk, d_v, binder, monkeypatch):
    """Every half THD arch/flavor preserves wide strides through device descriptor setup."""
    import math
    from sdpa.frost.frost_test_utils import _dsl_usable

    major, minor = torch.cuda.get_device_capability()
    sm = major * 10 + minor
    if not 100 <= sm < 120:
        pytest.skip("requires an SM100 or SM107 attention engine")
    usable, reason = _dsl_usable()
    if not usable:
        pytest.skip(reason)
    from cudnn.sdpa.fwd.engines import engine_name
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    b, hq, hk, ql, kl = 2, 4, 2, 1, 64
    row_stride = 2**32 + hq * d_v
    if torch.cuda.mem_get_info()[0] < 2 * row_stride + 2**30:
        pytest.skip("wide physical row-stride regression needs 9 GiB free")
    bf16, i32 = cudnn.data_type.BFLOAT16, cudnn.data_type.INT32
    graph = cudnn.pygraph(io_data_type=bf16, intermediate_data_type=cudnn.data_type.FLOAT,
                          compute_data_type=cudnn.data_type.FLOAT, is_override_shape_enabled=True)
    def lengths(name):
        dtype = cudnn.data_type.INT64 if name == "off_o" else i32
        return graph.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=dtype, name=name)
    cu_q, cu_kv = lengths("cu_q"), lengths("cu_kv")
    off_q, off_k, off_v, off_o, off_lse = [lengths(n) for n in ("off_q", "off_k", "off_v", "off_o", "off_lse")]
    def operand(name, h, s, d, offset):
        return graph.tensor(dim=[b, h, s, d], stride=[s * h * d, d, h * d, 1], data_type=bf16,
                            name=name).set_ragged_offset(offset)
    q, k, v = operand("q", hq, ql, d_qk, off_q), operand("k", hk, kl, d_qk, off_k), operand("v", hk, kl, d_v, off_v)
    o, stats = graph.sdpa(q=q, k=k, v=v, generate_stats=True, attn_scale=1 / math.sqrt(d_qk),
                         use_padding_mask=True, cu_seq_len_q=cu_q, cu_seq_len_kv=cu_kv,
                         max_total_seq_len_q=b * ql, max_total_seq_len_kv=b * kl)
    o.set_output(True).set_dim([b, hq, ql, d_v]).set_stride([ql * hq * d_v, d_v, hq * d_v, 1]).set_ragged_offset(off_o)
    stats.set_output(True).set_dim([b, hq, ql, 1]).set_stride([ql * hq, 1, hq, 1]).set_data_type(cudnn.data_type.FLOAT).set_ragged_offset(off_lse)
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A])
    want = engine_name(arch="sm107" if sm >= 107 else "sm100")
    if sm in (100, 103) and (d_qk, d_v) == (128, 128):
        want = "sdpa_fwd_sm100_d128_multi_q"
    elif sm in (100, 103) and (d_qk, d_v) == (192, 128):
        want = "sdpa_fwd_sm100_d192_multi_q"
    elif sm in (100, 103) and (d_qk, d_v) == (256, 256):
        want = "sdpa_fwd_sm100_d256_lookahead"
    elif sm in (100, 103) and (d_qk, d_v) == (512, 512):
        want = "sdpa_fwd_sm100_d512_2x2"
    elif sm == 107:
        want = {(128, 128): "sdpa_fwd_sm107_d128_multi_q", (192, 128): "sdpa_fwd_sm107_d192_multi_q",
                (256, 256): "sdpa_fwd_sm107_d256_lookahead", (512, 512): "sdpa_fwd_sm107_d512_2x2"}[(d_qk, d_v)]
    names = [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]
    graph.select_plan(next(i for i, name in enumerate(names) if name == want or name.startswith(want + "[")))
    graph.check_support()
    graph.build_plans()
    spec = graph._compiled_plans[graph._plan_index]._prepared.spec
    if binder == "native":
        assert spec.native is not None
    elif hasattr(spec, "native"):
        from sdpa.frost import sdpa_binding_reference as binding_reference

        binding_reference.use_reference(spec)  # Compare the independent Python binder with the same compiled host.
    q_buf = torch.zeros((b * ql, hq, d_qk), device="cuda", dtype=torch.bfloat16)
    k_buf = torch.zeros((b * kl, hk, d_qk), device="cuda", dtype=torch.bfloat16)
    v_buf = torch.ones((b * kl, hk, d_v), device="cuda", dtype=torch.bfloat16)
    v_buf[kl:] *= 2
    o_buf = torch.empty_strided((b * ql, hq, d_v), (row_stride, d_v, 1), device="cuda", dtype=torch.bfloat16)
    lse_buf = torch.empty((b * ql, hq), device="cuda", dtype=torch.float32)
    cq = torch.arange(b + 1, device="cuda", dtype=torch.int32) * ql
    ck = torch.arange(b + 1, device="cuda", dtype=torch.int32) * kl
    pack = {q: q_buf, k: k_buf, v: v_buf, o: o_buf, stats: lse_buf, cu_q: cq, cu_kv: ck,
            off_q: cq * hq * d_qk, off_k: ck * hk * d_qk, off_v: ck * hk * d_v,
            off_o: cq.to(torch.int64) * row_stride, off_lse: cq * hq}
    workspace = torch.empty(max(graph.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    overrides = dict(override_uids=[o.get_uid()], override_shapes=[[b, hq, ql, d_v]],
                     override_strides=[[hq * d_v, d_v, row_stride, 1]])
    expected = torch.ones((b * ql, hq, d_v), device="cuda", dtype=torch.bfloat16)
    expected[ql:] *= 2
    captured = torch.cuda.CUDAGraph()
    try:
        for replay in (False, True):
            if replay:
                with torch.cuda.graph(captured):
                    graph.execute(pack, workspace, **overrides)
                v_buf.mul_(0.5)
                expected.mul_(0.5)
            o_buf.fill_(float("nan"))
            lse_buf.fill_(float("nan"))
            if replay:
                captured.replay()
            else:
                graph.execute(pack, workspace, **overrides)
            torch.testing.assert_close(o_buf, expected, atol=0, rtol=0)
            torch.testing.assert_close(lse_buf, torch.full_like(lse_buf, math.log(kl)), atol=2e-6, rtol=0)
    finally:
        captured.reset()

# # =====================================================================
# # L0 cc 10.7 sweeps with uniform softmax-lever knob sets (the FROST cc 10.7 rows)
# # =====================================================================
#
# graph.sdpa / sdpa_fp8 / sdpa_mxfp8 carry two python-only FORWARD attributes that only the cc 10.7
# FROST rows serve: softmax_precision=HALF (the f16x2 exponent arm of the quantized kernels) and
# attn_scale_prefolded=True (the caller pre-multiplied Q by attn_scale * log2 e; the kernel applies no
# scale).  Each sweep below draws its geometry like the sweep it twins -- own seed and own draw
# order, so no existing case moves -- over the four EXACT kernel flavors, and assigns the case's knob
# set from its CASE INDEX over the set the row serves for that family / flavor / path
# (sdpa/softmax_knobs.py, the served-domain mirror): exactly uniform, and no rng consumed.  A SET
# attribute makes the graph backend-unlowerable, so a set the rows decline would surface as a
# WAIVED skip -- these sweeps turn that into a failure for every non-default set, and every case
# asserts that the row served it (FROST opted in per call, as _exec_sdpa_on_frost does).  The
# quantized sweeps pin unfuse_fma off and the lazy-rescale threshold at the kernels' baked 4.0.
# Volume: the base count of the twinned sweep times _CC107_SWEEP_MULT (env MHAS_CC107_MULT); off a
# cc 10.7 device the sweeps are not collected at all, so every other lane's count is unchanged.

_CC107_SWEEP_MULT = int(os.environ.get("MHAS_CC107_MULT", "4"))
_CC107_FLAVORS = RandomChoice({(128, 128): 1, (192, 128): 1, (256, 256): 1, (512, 512): 1})


def _device_is_cc107():
    try:
        major, minor = torch.cuda.get_device_capability()
    except Exception:
        return False
    return 107 <= major * 10 + minor <= 119


# Collection gate of the cc 10.7-only functions: the device, or CUDNN_TEST_TIER_ARCH=cc107 (the tiers' override,
# tiers/README.md), so test_tiers.py and `--collect-only` can list the cc 10.7 SMOKE cells on any host; the in-test
# _require_frost_sm107 gate still skips them on a run device that is not cc 10.7.
_CC107_DEVICE = _device_is_cc107() or os.environ.get("CUDNN_TEST_TIER_ARCH", "").strip().lower() == "cc107"


def _cc107_engine(family):
    """The cc 10.7 FROST forward row of a dtype family ("half", "fp8", "mxfp8")."""
    from cudnn.sdpa.fwd.engines import engine_name
    return engine_name(arch="sm107", fp8=family == "fp8", mxfp8=family == "mxfp8")


def _cc107_mxfp8_owner(d_qk, d_v):
    """The cc 10.7 MXFP8 body that serves an exact head shape; the row keeps only shapes it does not delegate."""
    from cudnn.sdpa.fwd.kernels.sm107 import mxfp8_contract
    return mxfp8_contract.owner_of_shape((d_qk, d_v)) if (d_qk, d_v) in mxfp8_contract.SHAPES else _cc107_engine("mxfp8")


def _mxfp8_engines_of(row):
    """The MXFP8 row and every MXFP8 engine of its arch line (the explicit bodies its exact shapes delegate to)."""
    from cudnn.sdpa.fwd import engines
    lo = next(s.capabilities.sm_lo for s in engines.ENGINE_SPECS if s.name == row)
    return [s.name for s in engines.ENGINE_SPECS if s.capabilities.is_mxfp8 and s.capabilities.sm_lo == lo]


def _frost_sm107_unavailable_reason(engine):
    """Why the cc 10.7 FROST row ``engine`` would NOT serve a graph here, or None when it would: a
    cc 10.7-11.9 device, the row offered by the manifest -- asked flag-less first (the half and MXFP8 rows are
    default candidates), then with CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1 for the rows that answer to the flag
    (the per-tensor FP8 row; the lever sweeps opt in per call) -- and a CuTe DSL at the FROST floor.  This asks
    whether the row EXISTS here; whether it is offered BY DEFAULT is the separate contract of
    _require_frost_sm107_default (the default-walk / pin / decline tests)."""
    major, minor = torch.cuda.get_device_capability()
    if not (107 <= major * 10 + minor <= 119):
        return f"{engine} serves cc 10.7-11.9 only; device is cc {major}.{minor}"
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
        offered = _frost_engines_enabled(engine)
        if not offered:
            mp.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
            offered = _frost_engines_enabled(engine)
    if not offered:
        return f"{engine} is not offered by the manifest even with CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1"
    from cudnn.frost.buffers import cutedsl_state, cutedsl_too_old
    installed, version = cutedsl_state()
    if not installed or cutedsl_too_old(version):
        return "needs the cutedsl extra (nvidia-cutlass-dsl) at the FROST floor"
    return None


def _require_frost_sm107(engine):
    """Twin of _require_frost_sm100 for the cc 10.7 rows (the SM100 gate keeps its cc 10.0-10.6
    domain): the sweeps below ASSERT routing onto ``engine``, so elsewhere they skip."""
    reason = _frost_sm107_unavailable_reason(engine)
    if reason is not None:
        pytest.skip(f"{reason}: this test asserts FROST routing")


def _cc107_sweep(base_count, rng_seed, *, witnesses=()):
    """Parametrize a cc 10.7-only sweep over ``base_count * _CC107_SWEEP_MULT`` seeded cases (a fresh
    seed: the geometry hash depends on the count, which is why these are new functions rather than a
    multiplier on the existing sweeps).  Off a cc 10.7 device the function is not collected at all
    (pytest honours ``__test__ = False``), so every other lane's collection count is unchanged; the
    in-test _require_frost_sm107 gate still covers a collection device that differs from the run device."""
    def decorate(fn):
        if not _CC107_DEVICE:
            fn.__test__ = False
            return fn
        return _random_cases(base_count * _CC107_SWEEP_MULT, rng_seed, witnesses=witnesses)(fn)
    return decorate


def _cc107_only(fn):
    """A cc 10.7-only (non-sweep) function: not collected off a cc 10.7 device, as _cc107_sweep."""
    if not _CC107_DEVICE:
        fn.__test__ = False
    return fn


def _cc107_bshd_dense_strides(cfg, rng):
    """The cc 10.7 half row serves BSHD-physical Q/K/V/O only (its capability row claims no dense-layout
    normalization, unlike the SM100 half row), while the shared draw randomizes the B/H/S stride order
    of dense graphs -- which would route such cases to the backend.  Re-derive the dense strides in
    BSHD order, keeping a padded-stride fuzz (gaps drawn from the geometry rng AFTER the context's own
    draws, so the geometry itself is unchanged; Stats compact token-major).  Ragged configs keep their
    packed layouts, which are BSHD over (H, S, D) already."""
    if cfg.is_ragged:
        return
    elem_align = 16 // cfg.data_type.itemsize
    for name in ("q", "k", "v", "o"):
        gaps = [0, 0, 0, 0]
        if rng.randint(0, 1) == 0:
            gaps = [rng.randint(0, 8) for _ in range(3)] + [elem_align * rng.randint(0, 2)]
        setattr(cfg, f"stride_{name}", get_strides_from_layout(getattr(cfg, f"shape_{name}"), "bshd", gaps))
    cfg.stride_stats = get_strides_from_layout(cfg.shape_stats, "bshd")


def _assign_cc107_knob_set(cfg, test_no, family):
    """Store the case's knob set on the cfg -- so the repro string carries it -- from the set the row
    serves for its family / flavor / path: served[(case - 1) % len(served)].  The default set is stored as
    an EXPLICIT softmax_precision=FLOAT: the same f32 pipeline, but a SET attribute keeps the graph on the
    python engines, so these FROST-asserting sweeps never consult the cuDNN backend (a backend plan build
    is wasted work here, and on cc 10.7 the 9.26 backend crashes planning MXFP8 single-query graphs;
    ``sdpa/fwd/backend_guard.py`` keeps that query out of planning on every known cuDNN build, and the
    default-walk sweep exercises it)."""
    served = served_softmax_knob_sets(family, cfg.d_qk, cfg.d_v, paged=bool(cfg.is_paged), thd=bool(cfg.is_ragged))
    precision, cfg.attn_scale_prefolded = knob_set_for_case(served, test_no[0])
    cfg.softmax_precision = cudnn.data_type.FLOAT if precision is None else precision
    return served


def _expected_softmax_arms(cfg, knob, family):
    """The arm tag (api_dsl.softmax_arms_of) the knob set must have compiled: the exponent ("f16" under
    HALF, else "f32"), "+fold" under the pre-folded scale, and "+fused" when both levers are set on a
    stats-less build and the DSL carries the fused op.  The paged bodies and the single-CTA half legs
    carry no arm constants and read "f32" -- the mirror never draws a lever there."""
    from cudnn.frost.tile_dsl.softmax_f16 import FUSED_SHIFT_CVT_AVAILABLE

    precision, prefolded = knob
    half_exp = precision == cudnn.data_type.HALF
    tag = "f16" if half_exp else "f32"
    if prefolded:
        tag += "+fold"
    if family == "half":
        stats = bool(cfg.is_train or getattr(cfg, "fwd_stats", None) is True)
    else:
        stats = bool(cfg.is_train or getattr(cfg, "fwd_stats", None) is not False)
    if half_exp and prefolded and not stats and FUSED_SHIFT_CVT_AVAILABLE:
        tag += "+fused"
    return tag


def _exec_cc107(test, request, cudnn_handle, family):
    """Run one cc 10.7 case on its FROST row: opt FROST in for the call (and hand the kernels' baked
    lazy-rescale threshold to the engine the way the quantized sweeps do), dispatch to the family's
    expect-frost helper -- which asserts the row's routing tally advanced by one -- and FAIL, not
    skip, when a NON-default knob set waives: the served-domain mirror or the row's claim is wrong.
    A default knob set may still waive for an unrelated reason (a skip, as today)."""
    cfg = test.cfg
    engine = _cc107_engine(family)
    knob = (cfg.softmax_precision, bool(cfg.attn_scale_prefolded))
    non_default = not is_default_knob_set(knob)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
        mp.delenv("CUDNN_UNFUSE_FMA", raising=False)
        if cfg.rescale_threshold is not None:
            mp.setenv("CUDNN_RESCALE_THRESHOLD", str(cfg.rescale_threshold))
        try:
            if family == "half":
                _exec_sdpa_on_frost(cfg, request, cudnn_handle, engine=engine)
            elif family == "fp8":
                _exec_sdpa_fp8_expect_frost(cfg, request, cudnn_handle, strict=False, engine=engine)
            else:
                _exec_sdpa_mxfp8_expect_frost(cfg, request, cudnn_handle, strict=False, engine=engine)
        except pytest.skip.Exception as e:
            if non_default and not request.config.option.dryrun:
                layout = "paged THD" if cfg.is_paged else "ragged" if cfg.is_ragged else "padded" if cfg.is_padding else "dense"
                pytest.fail(
                    f"knob set {knob_set_label(knob)} on {request.node.name} ({family}, d={cfg.d_qk}x{cfg.d_v}, {layout}) must run on "
                    f"{engine}, not skip -- the served-domain mirror (sdpa/softmax_knobs.py) or the row's claim is wrong: {e}",
                    pytrace=False,
                )
            raise
    if request.config.option.dryrun:
        return
    # The row served it (asserted above); now the ARM: a lever request that silently traced the default
    # chain would pass every numerical check (the fold is numerically neutral, HALF is within tolerance),
    # so the compiled executor's arm tag is the detector.
    expected = _expected_softmax_arms(cfg, knob, family)
    assert frost_routing.LAST_ARMS == expected, (
        f"knob set {knob_set_label(knob)} on {request.node.name} ({family}, d={cfg.d_qk}x{cfg.d_v}) compiled softmax arms "
        f"{frost_routing.LAST_ARMS!r}, expected {expected!r}"
    )


@_cc107_sweep(512, 10701)
@pytest.mark.L0
def test_sdpa_fwd_cc107_half_L0(env_info, test_no, request, cudnn_handle):
    """Half (f16/bf16) prefill on the cc 10.7 row: test_sdpa_random_fwd_L0's draw over the four exact
    flavors with ragged (THD) added and the forward Stats drawn on / off; knob sets {FLOAT, FLOAT+fold}
    (THD (192, 128): FLOAT only, see sdpa/softmax_knobs.py)."""
    _require_frost_sm107(_cc107_engine("half"))

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[1,4]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=8192, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1":0, "s_q=s_kv":5, "s_q=random":10, "s_q>s_kv":3}),
        d_qk_d_v=_CC107_FLAVORS,
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 1, "padded" : 1, "full" : 1}),
        with_sink_token=RandomChoice({True : 1, False : 3}),
        fwd_stats=RandomChoice({True : 1, False : 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    _cc107_bshd_dense_strides(test.cfg, rng)
    _assign_cc107_knob_set(test.cfg, test_no, "half")
    test.showConfig(test_no, request)

    _exec_cc107(test, request, cudnn_handle, "half")


@_cc107_sweep(256, 10702)
@pytest.mark.L0
def test_sdpa_sq1_cc107_half_L0(env_info, test_no, request, cudnn_handle):
    """Half decode on the cc 10.7 row (dense d128 rides the shared decode tile since issue #1472; the other
    flavors and THD run the prefill bodies, split-KV on d128 / d192x128): test_sdpa_random_sq1_L0's draw over the four exact
    flavors, ragged (packed THD) / padded / full, a causal draw for the MTP rows, Stats on / off;
    knob sets {FLOAT, FLOAT+fold} (THD (192, 128): FLOAT only)."""
    _require_frost_sm107(_cc107_engine("half"))

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=32),
        # "s_q=random" draws the MTP step length 1..4 (a quarter of the cases).
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=4, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1":3, "s_q=random":1}),
        d_qk_d_v=_CC107_FLAVORS,
        head_count=RandomHeadGenerator(min=1, max=32, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(no_mask=3, causal=1),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 1, "padded" : 1, "full" : 1}),
        with_sink_token=RandomChoice({True : 1, False : 3}),
        fwd_stats=RandomChoice({True : 1, False : 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    # Bottom-right alignment needs a causal upper bound; a no-mask draw is plain decode and stays top-left.
    if test.cfg.right_bound is None:
        test.cfg.diag_align = cudnn.diagonal_alignment.TOP_LEFT
    _cc107_bshd_dense_strides(test.cfg, rng)
    _assign_cc107_knob_set(test.cfg, test_no, "half")
    test.showConfig(test_no, request)

    _exec_cc107(test, request, cudnn_handle, "half")


@_cc107_sweep(384, 10703)
@pytest.mark.L0
def test_sdpa_fwd_paged_cc107_half_L0(env_info, test_no, request, cudnn_handle):
    """Paged KV on the cc 10.7 row -- half d128 / d256 with ragged (THD) Q, the paged form that row serves
    (through the shared Blackwell paged bodies; sink-free here -- the sink draw lives in
    test_sdpa_fwd_paged_thd_sink_cc107_half_L0): test_sdpa_fwd_paged_L0's
    prefill-shaped draw (s_q <= 64) over power-of-two page sizes 8..1024 (the paged contract: a
    multiple of 8 dividing the 128-row KV tile, or a multiple of the tile), Stats on / off.  The
    paged bodies apply the scale in-kernel, so the knob set is FLOAT throughout; routing is still
    asserted."""
    _require_frost_sm107(_cc107_engine("half"))

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[1,4]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=64, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1":0, "s_q=s_kv":5, "s_q=random":10, "s_q>s_kv":3}),
        d_qk_d_v=RandomChoice({(128, 128): 1, (256, 256): 1}),
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged" : 1}),
        block_size=RandomBlockSize(min=8, max=1024, with_high_probability=[16, 32, 64, 128]),
        fwd_stats=RandomChoice({True : 1, False : 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_paged = True
    _assign_cc107_knob_set(test.cfg, test_no, "half")
    test.showConfig(test_no, request)

    _exec_cc107(test, request, cudnn_handle, "half")


@_cc107_sweep(384, 10704)
@pytest.mark.L0
def test_sdpa_fp8_fwd_cc107_L0(env_info, test_no, request, cudnn_handle):
    """Per-tensor FP8 prefill + decode (s_q == 1 at weight 2/9, as test_sdpa_fp8_fwd_L0) on the cc 10.7
    FP8 row over the four exact flavors, dense / padded / ragged (THD), e4m3:e5m2 2:1, every output
    dtype, block-scaled O on d128 (the harness folds it off elsewhere), Stats on / off; knob sets
    {FLOAT, HALF} (the fold is declined on per-tensor FP8 by contract)."""
    _require_frost_sm107(_cc107_engine("fp8"))

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=8, with_high_probability=[4]),
        s_q_s_kv=RandomSequenceLength(s_q_min=1, s_q_max=8192, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1": 2, "s_q=s_kv": 5, "s_q=random": 2}),
        d_qk_d_v=_CC107_FLAVORS,
        head_count=RandomHeadGenerator(min=1, max=16, head_group_options=(1, 5, 2)),
        data_type=RandomChoice({torch.float8_e4m3fn: 2, torch.float8_e5m2: 1}),
        output_type=RandomChoice({torch.float8_e4m3fn: 1, torch.float8_e5m2: 1, torch.float16: 2}),
        o_block_scale=RandomChoice({0: 6, 16: 1, 32: 1}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged": 1, "padded": 1, "full": 1}),
        with_sink_token=RandomChoice({True : 1, False : 2}),
        fwd_stats=RandomChoice({True : 1, False : 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    # The FROST rows decline unfuse_fma and bake the 4-binade lazy-rescale threshold.
    test.cfg.with_unfuse_fma = False
    test.cfg.rescale_threshold = 4.0
    _assign_cc107_knob_set(test.cfg, test_no, "fp8")
    test.showConfig(test_no, request)

    if request.node.name in test.blocked_tests:
        pytest.skip(f"blocked test: {request.node.name}")
    _exec_cc107(test, request, cudnn_handle, "fp8")


@_cc107_sweep(384, 10705)
@pytest.mark.L0
def test_sdpa_mxfp8_fwd_cc107_L0(env_info, test_no, request, cudnn_handle):
    """MXFP8 prefill + decode on the cc 10.7 MXFP8 row (s_q_min = 1, so s_q == 1 is drawn; that row
    runs decode on its prefill bodies): test_sdpa_mxfp8_fwd_L0's draw over the four exact flavors
    (d192x128 is cga2-only, dense d256 leads with the cga2 pair and its THD / split / paged legs with cga1 -- the heuristics pick), FULL layout, both output dtypes,
    block-scaled O on d128, Stats on / off (the fused HALF+fold arm is stats-less only, so both must be
    drawn); all four knob sets {FLOAT, HALF} x {in-kernel scale, fold}."""
    _require_frost_sm107(_cc107_engine("mxfp8"))

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=4),
        s_q_s_kv=RandomSequenceLength(s_q_min=1, s_q_max=8192, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1": 2, "s_q=s_kv": 5, "s_q=random": 2}),
        d_qk_d_v=_CC107_FLAVORS,
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float8_e4m3fn: 3, torch.float8_e5m2: 1}),
        output_type=RandomChoice({torch.float16: 2, torch.bfloat16: 1}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        # full-only: sdpa_mxfp8 has no dense seq-len arguments (see test_sdpa_mxfp8_fwd_L0).
        is_ragged_or_padded_or_full=RandomChoice({"full": 1}),
        with_sink_token=RandomChoice({True : 1, False : 2}),
        o_block_scale=RandomChoice({0: 6, 16: 1, 32: 1}),
        fwd_stats=RandomChoice({True : 1, False : 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_mxfp8 = True
    # e5m2 P casts with an attention sink hit a known one-code edge in near-fully-masked causal rows (the
    # kernel's and the reference's fp8 P quantization disagree by one code; the same class as the per-tensor
    # ``known_e5m2_edge_on_rubin`` marker, and independent of the levers) -- keep the sink on e4m3 draws.
    if test.cfg.data_type == torch.float8_e5m2:
        test.cfg.with_sink_token = False
    # The FROST MXFP8 rows serve BSHD-physical Q/K/V/O only (the harness's plain dense draws are
    # BHSD, which routes them to the backend); every case here asserts the row served it.
    test.cfg.bshd_layout = True
    # The FROST rows decline unfuse_fma and bake the 4-binade lazy-rescale threshold.
    test.cfg.with_unfuse_fma = False
    test.cfg.rescale_threshold = 4.0
    _assign_cc107_knob_set(test.cfg, test_no, "mxfp8")
    test.showConfig(test_no, request)

    if request.node.name in test.blocked_tests:
        pytest.skip(f"blocked test: {request.node.name}")
    _exec_cc107(test, request, cudnn_handle, "mxfp8")


# ---- P2: SM107 paged THD + sink (paged half attention with sinks for packed serving queries) ----
#
# The cc 10.7 half row serves paged KV through the shared Blackwell d128 / d256 bodies compiled for sm_107a
# (api_dsl._load_sm100_kernel_module's Rubin paged arm, module tag sdpa_fwd_sm107_<d>_paged; the executor's
# kernel_template is the file stem "prefill_d128_f16" / "prefill_d256_f16", which a PAGED graph on cc 10.7 reaches
# through that arm only -- the cc 10.7 siblings raise on paged_kv at module scope -- so the stem is the pinned stand-in
# for the loader's module tag until a cc 10.7-native paged body exists, when the pin must move to the tag).  Those
# bodies carry the
# paged-validated sink fold: a keyless row stores O := 0 / LSE := sink, sinks are indexed per packed query head, so
# PackGQA composes.  Before this block the row declined every paged graph with a sink on cc 10.7; the cuDNN 9.26
# backend serves paged THD + sink at s_q >= 2 and has no engine for a sink at s_q == 1, so paged decode with sinks
# had no plan at all through the common API.  Every must-serve cell is strict (_must_run); sink x split-KV stays
# declined on every row; no cell pins a plan-list order or a heuristic winner (placement and tuning: issue #1472).

_P2_KV24 = [4096, 4095, 4000, 3073, 2048, 1025, 1000, 513, 512, 300, 257, 129, 128, 65, 17, 16, 15, 1, 0, 2047, 1536, 777, 255, 33]
_P2_Q148 = [1] * 8 + [4] * 8 + [8] * 8
_P2_TEMPLATE = {128: "prefill_d128_f16", 256: "prefill_d256_f16"}


def _require_p2_env():
    """Environment gates BEFORE the strict block: forward zero-length entries are qualified on cuDNN >= 9.24; the row must be offered
    on a cc 10.7 device with a DSL that targets sm_107a (_require_frost_sm107)."""
    if cudnn.backend_version() < 92400:
        pytest.skip("zero sequence length forward SDPA is qualified on cuDNN 9.24.0 or higher")
    _require_frost_sm107(_cc107_engine("half"))


def _p2_cfg(*, dtype, d, h_q, h_kv, b, s_q, seq_len_q, s_kv, seq_len_kv, page, left_bound=None, right_bound=0,
            diag_align=cudnn.diagonal_alignment.BOTTOM_RIGHT, stats=False, stats_layout="token_major", pool="hnd",
            sink=None, poison=True, ragged=True, seed=10720, with_sink=True, cu_seq_len=False, declare_total=False, stats_log2=False, paged=True):
    cfg = ExecConfig(
        data_type=dtype, rng_data_seed=seed, rng_geom_seed=seed, is_alibi=False, is_infer=True, is_paged=paged,
        paged_nan_dead_pages=poison, is_bias=False, is_block_mask=False, is_padding=True, is_cu_seq_len=cu_seq_len,
        is_ragged=ragged, is_dropout=False, is_determin=False, batches=b, d_qk=d, d_v=d, s_q=s_q, s_kv=s_kv,
        h_q=h_q, h_k=h_kv, h_v=h_kv, block_size=page, diag_align=diag_align, left_bound=left_bound,
        right_bound=right_bound, seq_len_q=list(seq_len_q), seq_len_kv=list(seq_len_kv), with_sink_token=with_sink,
        fwd_stats=stats, ragged_stats_layout=stats_layout if ragged else None, paged_pool_layout=pool,
        sink_token_value=sink, with_stats_log2=stats_log2, declare_total_seq_len=declare_total,
        implementation=cudnn.attention_implementation.AUTO,
    )
    if ragged and stats_layout == "head_major":
        from sdpa.random_config import packed_token_capacity
        t_q = packed_token_capacity(cfg.seq_len_q)
        cfg.stride_stats = (h_q * t_q, t_q, 1, 1)   # [h, t] packed Stats, as RandomizationContext derives it
    cfg.fill_derived_fields()
    if not ragged:
        _cc107_bshd_dense_strides(cfg, random.Random(seed))   # the row serves BSHD-physical dense Q / O only
    return cfg


def _p2_keyless_rows(cfg):
    """Packed token indices of the rows that see NO key under the cell's mask -- a request with an empty cache; under
    bottom-right causal (right_bound 0) the first len_q - len_kv rows of a request whose cache is shorter than its query
    count; under top-left causal with a left window the rows whose window ends past the cache.  Such a row holds the
    sink's mass alone and its contract is exact: O := 0, LSE := sink (the kernels SELECT both; see the sink fold in
    sm100/d128_f16_multi_q/kernel.py)."""
    rows, base = [], 0
    bottom_right = cfg.diag_align == cudnn.diagonal_alignment.BOTTOM_RIGHT
    for len_q, len_kv in zip(cfg.seq_len_q, cfg.seq_len_kv):
        if len_kv == 0:
            keyless = range(len_q)
        elif cfg.right_bound == 0 and bottom_right:
            keyless = range(max(0, len_q - len_kv))
        elif cfg.right_bound == 0 and cfg.left_bound is not None:
            keyless = [i for i in range(len_q) if i - cfg.left_bound > len_kv - 1]
        else:
            keyless = ()
        rows.extend(base + i for i in keyless)
        base += len_q
    return rows


def _p2_exact_keyless_checker(cfg):
    """exec_sdpa tensor_checker asserting the keyless rows BIT-EXACT (torch.equal) before the tolerance compare: O == 0
    on every head and, with natural-log Stats, LSE == the head's sink logit (base-2 Stats scale the sink and are left
    to the tolerance compare).  None when the cell has no keyless row."""
    rows = _p2_keyless_rows(cfg)
    if not rows:
        return None
    from sdpa.fp16 import TensorUid
    shown = f"{rows[:8]}{'...' if len(rows) > 8 else ''}"

    def check(tensors):
        idx = torch.tensor(rows, device="cuda", dtype=torch.int64)
        o = tensors[TensorUid.o][idx]
        assert torch.equal(o, torch.zeros_like(o)), f"keyless rows {shown}: O must be exactly 0 (the sink holds the row's whole mass)"
        with_lse = tensors.get(TensorUid.stats) is not None and not cfg.with_stats_log2
        if with_lse:
            lse = tensors[TensorUid.stats][idx]
            sink = tensors[TensorUid.sink_token].reshape(1, -1, 1).expand_as(lse)
            assert torch.equal(lse, sink), f"keyless rows {shown}: LSE must be exactly the head's sink logit"
        print(f"@@@@ P2 keyless rows exact: {len(rows)} row(s) O == 0" + (" and LSE == sink" if with_lse else ""))

    return check


def _p2_frost(cfg, request, cudnn_handle, *, cga=None, pin=None):
    """Run strictly on the cc 10.7 half row: an explicit softmax_precision=FLOAT (the f32 pipeline the row runs
    anyway) keeps the graph on the python engines as the sibling cc 10.7 sweeps do, so a FROST decline is the
    failure text instead of a backend fallback; _exec_sdpa_on_frost pins the row and the shared paged template;
    _must_run turns a WAIVED skip into a failure.  ``pin`` appends + selects one explicit knob set
    (ExecConfig.plan_pin); without one, SPLIT_KV=1 is pinned over the row's first set: a sink graph without a window
    may split by default on cc 10.7, and this route covers the unsplit shared paged body (the default twin runs the
    split).  The cell's keyless rows are asserted bit-exact (_p2_exact_keyless_checker).  Returns the served plan's
    knobs (asserted unsplit, never a winner)."""
    engine = _cc107_engine("half")
    cfg.softmax_precision = cudnn.data_type.FLOAT
    cfg.plan_pin = {"engine": engine, "knobs": pin if pin is not None else {"SPLIT_KV": 1}}
    with _must_run(request):
        _exec_sdpa_on_frost(cfg, request, cudnn_handle, engine=engine, cga=cga, template=_P2_TEMPLATE[cfg.d_qk], tensor_checker=_p2_exact_keyless_checker(cfg))
    if request.config.option.dryrun:
        return None
    served, knobs = frost_routing.LAST_PLAN
    owner = "sdpa_fwd_sm107_d128_multi_q" if cfg.d_qk == 128 else "sdpa_fwd_sm107_shared_d256_lookahead"
    assert served == owner and knobs is not None, frost_routing.LAST_PLAN
    assert knobs.split_kv in (None, 1), f"this route pins an unsplit plan, yet the served plan was {knobs}"
    print(f"@@@@ P2 plan on {engine}: TILE_CGA_M={knobs.cga} PACK_GQA={knobs.pack_gqa} SCHED_POLICY={knobs.sched_policy}")
    return knobs


def _p2_default(cfg, request, cudnn_handle):
    """The user's route: graph.sdpa through the common plan walk with NO opt-in flag and NO python-only attribute,
    so the backend is planned too and placement decides (Rule 9: both routes through the same caller code;
    outputs asserted, the serving engine only printed)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
        with _must_run(request):
            exec_sdpa(cfg, request, cudnn_handle)
    if not request.config.option.dryrun:
        print(f"@@@@ P2 default walk served by {frost_routing.LAST_PLAN[0] or 'the cuDNN backend'}")


@_cc107_sweep(192, 10720, witnesses=(340,))
@pytest.mark.L0
def test_sdpa_fwd_paged_thd_sink_cc107_half_L0(env_info, test_no, request, cudnn_handle):
    """Paged KV on the cc 10.7 half row with the attention sink DRAWN 1:1: ragged (THD) Q over d128 / d256 pools; a
    decode / verification arm (even cases: s_q <= 8, per-request query counts U(0, s_q) so 0 / 1 / 4 / 8-token
    requests mix in one packed batch, b <= 16) and a chunked-prefill arm (odd cases: s_q 64..256, b <= 8); GQA groups
    8 / 16 / MQA / MHA / 12 (12 cannot pack: unpacked); page sizes 8..1024; bottom-right (or top-left) causal / left
    window / right band / band around the diagonal / no mask; the per-batch lengths as seq_len_q/kv or as the cu_seq_len
    (B+1 prefix-sum) form 3:1, the packed totals declared (max_total_seq_len_q/kv) 1:4; Stats off / token-major /
    head-major (single-request head-major batches included, #1482: test_sdpa_paged_thd_sink_head_major_batch_one_cc107_L0);
    HND / NHD pools; dead pool pages
    NaN-poisoned; f16:bf16 1:2.  The sink-free half is the control (served before this change); every case is strict
    and asserts routing onto the row and the f32 arm (_exec_cc107); a served sink graph under a left window is unsplit
    (without one the heuristics may split it)."""
    _require_p2_env()
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]
    rng = random.Random(geom_seed)
    decode_arm = test_no[0] % 2 == 0
    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=16, with_high_probability=[4, 8, 16]) if decode_arm else RandomBatchSize(min=1, max=8, with_high_probability=[1, 4]),
        s_q_s_kv=(RandomSequenceLength(s_q_min=1, s_q_max=8, s_kv_min=16, s_kv_max=8192, s_q_distribution={"s_q=1": 1, "s_q=random": 3})
                  if decode_arm else
                  RandomSequenceLength(s_q_min=64, s_q_max=256, s_kv_min=64, s_kv_max=8192, s_q_distribution={"s_q=random": 3, "s_q=s_kv": 1, "s_q>s_kv": 1})),
        d_qk_d_v=RandomChoice({(128, 128): 1, (256, 256): 1}),
        head_count=RandomChoice({(64, 8, 8): 3, (64, 4, 4): 2, (32, 2, 2): 2, (16, 1, 1): 1, (8, 8, 8): 1, (48, 4, 4): 1}),
        data_type=RandomChoice({torch.float16: 1, torch.bfloat16: 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=3, left_window_only=1, right_window_only=1, band_around_diag=1, no_mask=1),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT: 1, cudnn.diagonal_alignment.BOTTOM_RIGHT: 2}),
        is_ragged_or_padded_or_full=RandomChoice({"ragged": 3, "cu_ragged": 1}),
        block_size=RandomBlockSize(min=8, max=1024, with_high_probability=[16, 64, 128]),
        with_sink_token=RandomChoice({True: 1, False: 1}),
        fwd_stats=RandomChoice({True: 1, False: 1}),
        ragged_stats_layout=RandomChoice({"token_major": 1, "head_major": 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)
    cfg = test.cfg
    if cfg.right_bound is None:   # bottom-right alignment needs a causal upper bound (as test_sdpa_sq1_cc107_half_L0)
        cfg.diag_align = cudnn.diagonal_alignment.TOP_LEFT
    cfg.is_paged = True
    cfg.paged_nan_dead_pages = True
    cfg.paged_pool_layout = "nhd" if rng.random() < 0.5 else "hnd"   # drawn AFTER the context: geometry unchanged
    cfg.declare_total_seq_len = rng.random() < 0.25   # also after the context: the packed totals declared (max_total_seq_len_q/kv)
    # A single-request batch declaring head-major Stats (1, h, s_q, 1) over the capacity-strided [h, t_q] buffer with
    # s_q below the 64-rounded packed capacity t_q is served since #1482 (the native THD binder bounds the declaration's
    # logical rows by b * s_q, not by the packed-Q capacity), so b == 1 head-major draws stay head-major.
    _assign_cc107_knob_set(cfg, test_no, "half")
    test.showConfig(test_no, request)
    with _must_run(request):
        _exec_cc107(test, request, cudnn_handle, "half")
    # A random-plan draw (cfg.plan_pin) serves its own knobs; only the heuristic walk owes an unsplit plan here.
    if cfg.with_sink_token and cfg.left_bound is not None and not cfg.plan_pin and not request.config.option.dryrun:
        assert frost_routing.LAST_PLAN[1].split_kv in (None, 1), frost_routing.LAST_PLAN


_P2_PINNED = [
    # kwargs of _p2_cfg plus "id"; every case runs as a "frost" (row pinned) and a "default" (flag-free common-API) twin.
    dict(id="vllm_verify_d128_64x8_p16", dtype=torch.bfloat16, d=128, h_q=64, h_kv=8, b=24, s_q=8, seq_len_q=_P2_Q148, s_kv=4096, seq_len_kv=_P2_KV24, page=16),
    dict(id="vllm_verify_d128_64x8_p128_stats", dtype=torch.bfloat16, d=128, h_q=64, h_kv=8, b=24, s_q=8, seq_len_q=_P2_Q148, s_kv=4096, seq_len_kv=_P2_KV24, page=128, stats=True),
    dict(id="vllm_verify_d128_64x4_p16_nhd", dtype=torch.bfloat16, d=128, h_q=64, h_kv=4, b=24, s_q=8, seq_len_q=_P2_Q148, s_kv=4096, seq_len_kv=_P2_KV24, page=16, pool="nhd"),
    dict(id="vllm_verify_d128_64x8_p16_fp16_stats_hm", dtype=torch.float16, d=128, h_q=64, h_kv=8, b=24, s_q=8, seq_len_q=_P2_Q148, s_kv=4096, seq_len_kv=_P2_KV24, page=16, stats=True, stats_layout="head_major"),
    dict(id="vllm_verify_d256_32x2_p16", dtype=torch.bfloat16, d=256, h_q=32, h_kv=2, b=24, s_q=8, seq_len_q=_P2_Q148, s_kv=4096, seq_len_kv=_P2_KV24, page=16),
    dict(id="vllm_verify_d256_32x2_p128_stats_nhd", dtype=torch.bfloat16, d=256, h_q=32, h_kv=2, b=24, s_q=8, seq_len_q=_P2_Q148, s_kv=4096, seq_len_kv=_P2_KV24, page=128, stats=True, pool="nhd"),
    dict(id="decode_q1_d128_64x8_p16", dtype=torch.bfloat16, d=128, h_q=64, h_kv=8, b=24, s_q=1, seq_len_q=[1] * 24, s_kv=4096, seq_len_kv=_P2_KV24, page=16),
    dict(id="decode_q1_d128_64x8_p128_stats_nhd", dtype=torch.bfloat16, d=128, h_q=64, h_kv=8, b=24, s_q=1, seq_len_q=[1] * 24, s_kv=4096, seq_len_kv=_P2_KV24, page=128, stats=True, pool="nhd"),
    dict(id="decode_q1_d256_32x2_p16_stats", dtype=torch.bfloat16, d=256, h_q=32, h_kv=2, b=24, s_q=1, seq_len_q=[1] * 24, s_kv=4096, seq_len_kv=_P2_KV24, page=16, stats=True),
    dict(id="no_mask_q1_d128_64x8_p16_tl", dtype=torch.bfloat16, d=128, h_q=64, h_kv=8, b=24, s_q=1, seq_len_q=[1] * 24, s_kv=4096, seq_len_kv=_P2_KV24, page=16, right_bound=None, diag_align=cudnn.diagonal_alignment.TOP_LEFT),
    dict(id="left_window128_d128_64x8_p16", dtype=torch.bfloat16, d=128, h_q=64, h_kv=8, b=24, s_q=8, seq_len_q=_P2_Q148, s_kv=4096, seq_len_kv=_P2_KV24, page=16, left_bound=128),
    dict(id="top_left_window128_d128_64x8_p64_fp16", dtype=torch.float16, d=128, h_q=64, h_kv=8, b=24, s_q=8, seq_len_q=_P2_Q148, s_kv=4096, seq_len_kv=_P2_KV24, page=64, left_bound=128, diag_align=cudnn.diagonal_alignment.TOP_LEFT),
    dict(id="gpt_oss_shaped_q1_window128_d128_64x8_sink10", dtype=torch.bfloat16, d=128, h_q=64, h_kv=8, b=4, s_q=1, seq_len_q=[1] * 4, s_kv=2048, seq_len_kv=[2048, 1337, 129, 16], page=16, left_bound=128, stats=True, sink=10.0),
    dict(id="chunked_prefill_d128_32x8_p16_stats", dtype=torch.bfloat16, d=128, h_q=32, h_kv=8, b=4, s_q=128, seq_len_q=[128, 77, 1, 128], s_kv=4096, seq_len_kv=[4096, 3000, 129, 128], page=16, stats=True),
    dict(id="chunked_prefill_d256_16x2_p64_fp16_nhd", dtype=torch.float16, d=256, h_q=16, h_kv=2, b=4, s_q=128, seq_len_q=[128, 77, 1, 128], s_kv=4096, seq_len_kv=[4096, 3000, 129, 128], page=64, pool="nhd"),
    dict(id="mha_zero_q_d128_16x16_p16", dtype=torch.bfloat16, d=128, h_q=16, h_kv=16, b=8, s_q=8, seq_len_q=[1, 0, 4, 8, 0, 1, 4, 8], s_kv=2048, seq_len_kv=[2048, 2048, 1, 0, 16, 17, 128, 129], page=16),
    dict(id="keyless_rows_d128_4x1_sink_m120_stats", dtype=torch.bfloat16, d=128, h_q=4, h_kv=1, b=2, s_q=4, seq_len_q=[4, 4], s_kv=128, seq_len_kv=[1, 128], page=16, stats=True, sink=-120.0),
    dict(id="keyless_rows_d128_4x1_sink_m5_fp16_stats_nhd", dtype=torch.float16, d=128, h_q=4, h_kv=1, b=2, s_q=4, seq_len_q=[4, 4], s_kv=128, seq_len_kv=[1, 128], page=16, stats=True, pool="nhd", sink=-5.0),
    dict(id="keyless_rows_d128_4x1_sink_p3", dtype=torch.bfloat16, d=128, h_q=4, h_kv=1, b=2, s_q=4, seq_len_q=[4, 4], s_kv=128, seq_len_kv=[1, 128], page=16, sink=3.0),
    dict(id="keyless_rows_d128_4x1_sink_p10_stats", dtype=torch.bfloat16, d=128, h_q=4, h_kv=1, b=2, s_q=4, seq_len_q=[4, 4], s_kv=128, seq_len_kv=[1, 128], page=16, stats=True, sink=10.0),
    dict(id="keyless_rows_d256_4x1_sink_m120_stats", dtype=torch.bfloat16, d=256, h_q=4, h_kv=1, b=2, s_q=4, seq_len_q=[4, 4], s_kv=128, seq_len_kv=[1, 128], page=16, stats=True, sink=-120.0),
    dict(id="keyless_rows_d256_4x1_sink_p3_p128_nhd", dtype=torch.bfloat16, d=256, h_q=4, h_kv=1, b=2, s_q=4, seq_len_q=[4, 4], s_kv=128, seq_len_kv=[1, 128], page=128, pool="nhd", sink=3.0),
    dict(id="decode_q1_d128_64x8_p16_stats_hm", dtype=torch.bfloat16, d=128, h_q=64, h_kv=8, b=24, s_q=1, seq_len_q=[1] * 24, s_kv=4096, seq_len_kv=_P2_KV24, page=16, stats=True, stats_layout="head_major"),
    dict(id="vllm_verify_d128_64x8_p16_cu_seq_len", dtype=torch.bfloat16, d=128, h_q=64, h_kv=8, b=24, s_q=8, seq_len_q=_P2_Q148, s_kv=4096, seq_len_kv=_P2_KV24, page=16, cu_seq_len=True),
    dict(id="vllm_verify_d128_64x8_p16_bounded_stats_hm", dtype=torch.bfloat16, d=128, h_q=64, h_kv=8, b=24, s_q=8, seq_len_q=_P2_Q148, s_kv=4096, seq_len_kv=_P2_KV24, page=16, stats=True, stats_layout="head_major", declare_total=True),
    dict(id="vllm_verify_d256_32x2_p128_cu_seq_len_bounded_stats", dtype=torch.bfloat16, d=256, h_q=32, h_kv=2, b=24, s_q=8, seq_len_q=_P2_Q148, s_kv=4096, seq_len_kv=_P2_KV24, page=128, stats=True, cu_seq_len=True, declare_total=True),
    dict(id="vllm_verify_d128_64x8_p16_stats_log2", dtype=torch.bfloat16, d=128, h_q=64, h_kv=8, b=24, s_q=8, seq_len_q=_P2_Q148, s_kv=4096, seq_len_kv=_P2_KV24, page=16, stats=True, stats_log2=True),
    dict(id="vllm_verify_d128_16x4_p16_stats_nhd", dtype=torch.bfloat16, d=128, h_q=16, h_kv=4, b=24, s_q=8, seq_len_q=_P2_Q148, s_kv=4096, seq_len_kv=_P2_KV24, page=16, stats=True, pool="nhd"),
]
_P2_PINNED_CELLS = [pytest.param(case, route, id=f"{case['id']}-{route}") for case in _P2_PINNED for route in ("frost", "default")]


@_cc107_only
@pytest.mark.L0
@pytest.mark.parametrize("case,route", _P2_PINNED_CELLS)
def test_sdpa_paged_thd_sink_verify_cc107_pinned_L0(env_info, case, route, request, cudnn_handle):
    """Serving-shaped paged verify / decode / chunked-prefill graphs with a sink on cc 10.7, pinned so a bisect lands
    on one config: ragged Q over page pools (per-batch lengths, or the cu_seq_len prefix-sum form, with or without the
    packed totals declared), bottom-right (or top-left) causal, mixed per-batch KV lengths (tile and page boundaries, a
    partial last page, one-key and empty caches -> keyless rows: O := 0, LSE := sink, asserted bit-exact on the frost
    route), per-request query counts 1 / 4 / 8 (and 0) in one packed batch, Stats off / token-major / head-major /
    base-2 (head-major on these multi-request batches; the single-request declaration below the packed capacity is
    the detector cell below), HND and NHD pools, f16 / bf16, a left window, GQA 8 / 16 / 4, sink logits at the fold's
    far ends.  Dead pool pages are NaN-poisoned on BOTH routes (neither provider reads a dead table slot).
    route="frost": the row must serve it on the shared paged body (template pinned); route="default": the flag-free
    common-API walk must run and be right (backend or row, whichever placement picks -- printed, not asserted)."""
    _require_p2_env()
    kwargs = dict(case)
    kwargs.pop("id")
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = _p2_cfg(**kwargs)
    if route == "frost":
        test.cfg.softmax_precision = cudnn.data_type.FLOAT   # the route's attribute (as _p2_frost sets it), printed into the repro
    test.showConfig((request.node.name, len(_P2_PINNED_CELLS)), request)
    if route == "frost":
        _p2_frost(test.cfg, request, cudnn_handle)
    else:
        _p2_default(test.cfg, request, cudnn_handle)


_P2_PINS = [  # d, TILE_CGA_M, PACK_GQA, h_q, h_kv -- every cluster width x packing the sink contract admits
    (128, 2, 0, 64, 8), (128, 2, 1, 64, 8), (128, 1, 0, 64, 8), (128, 1, 1, 64, 8), (128, 2, 1, 32, 2), (128, 2, 1, 16, 4), (128, 1, 1, 16, 4),
    (256, 2, 0, 32, 2), (256, 2, 1, 32, 2), (256, 2, 1, 16, 4),
]


@_cc107_only
@pytest.mark.L0
@pytest.mark.parametrize("d,cga,pack,h_q,h_kv", _P2_PINS, ids=[f"d{d}-cga{c}-pack{p}-{hq}x{hk}" for d, c, p, hq, hk in _P2_PINS])
def test_sdpa_paged_thd_sink_plan_pins_cc107_L0(env_info, d, cga, pack, h_q, h_kv, request, cudnn_handle):
    """Explicit knob admission with a sink (not a winner pin): d128 cga2 and the cga1 two-slab body x PackGQA
    (groups 4, 8 and 16), d256 cga2 x PackGQA (groups 16 and 4), all unsplit, on the verify geometry with Stats.  Each
    set is appended through graph.create_execution_plan and selected strictly, so a decline FAILS and a degraded plan
    cannot pass; TILE_CGA_M / PACK_GQA are read back from the served plan.  Since issue #1472's plan-ordering
    measurement the default heuristics propose the two-slab cga1 set first with a sink where the wave rule prefers it
    (the P3 cell 8 default variant); the explicit pins qualify every class regardless of what the walk ranks first."""
    _require_p2_env()
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = _p2_cfg(dtype=torch.bfloat16, d=d, h_q=h_q, h_kv=h_kv, b=24, s_q=8, seq_len_q=_P2_Q148, s_kv=4096, seq_len_kv=_P2_KV24, page=16, stats=True, seed=10722 + 10 * cga + pack)
    pin = {"TILE_CGA_M": cga, "PACK_GQA": pack, "SPLIT_KV": 1}
    # The route and the pin are part of the case: set before showConfig so the repro string replays them.
    test.cfg.softmax_precision = cudnn.data_type.FLOAT
    test.cfg.plan_pin = {"engine": _cc107_engine("half"), "knobs": pin}
    test.showConfig((request.node.name, len(_P2_PINS)), request)
    knobs = _p2_frost(test.cfg, request, cudnn_handle, cga=cga, pin=pin)
    if knobs is not None:
        assert bool(knobs.pack_gqa) == bool(pack) and knobs.cga == cga, knobs


def _p2_planned_graph(cfg, cudnn_handle):
    """The harness's forward graph, declared by create_forward_graph(plan=False) and planned HERE, so a cell can pin
    a plan and assert the typed decline the harness would otherwise report as a FAIL.  Returns the tensors too
    (keep them alive while the graph is used)."""
    from sdpa import fp16 as fp16_harness
    fp16_harness.validate_config(cfg)
    rng = torch.Generator(device="cuda").manual_seed(cfg.rng_data_seed)
    _, tensors, _, _ = fp16_harness.allocate_tensors(cfg, rng)
    graph, _ = fp16_harness.create_forward_graph(cfg, tensors, cudnn_handle, plan=False)
    graph.validate()
    graph.build_operation_graph()
    try:
        graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    except cudnn.cudnnGraphNotSupportedError as e:
        # An EMPTY list raises here (the python-only attribute keeps the backend out and the row proposes nothing);
        # the graph is frozen with its facts attached, so the cell can still append and pin its own plan.
        print(f"@@@@ no engine proposed a plan ({e}); the cell pins its own")
    return graph, tensors


@_cc107_only
@pytest.mark.L0
@pytest.mark.parametrize("d", [256])
def test_sdpa_paged_thd_sink_split_declines_cc107_L0(env_info, d, request, cudnn_handle):
    """D256 sink x split-KV stays declined on the paged THD leg: every plan the row
    proposes for a paged THD + sink graph is unsplit, and pinning SPLIT_KV=2 on its own proposal through
    create_execution_plan is a typed decline at build, never a degraded plan.  (TILE_CGA_M=2 is the row's cluster
    domain under a split; a cga1 pin would decline on the cga domain first and mask the reason under test.)"""
    _require_p2_env()
    cfg = _p2_cfg(dtype=torch.bfloat16, d=d, h_q=32, h_kv=8, b=4, s_q=8, seq_len_q=[1, 4, 8, 8], s_kv=4096, seq_len_kv=[4096, 2048, 129, 16], page=16)
    cfg.softmax_precision = cudnn.data_type.FLOAT   # python engines only: the plan list is the row's proposals
    graph, _tensors = _p2_planned_graph(cfg, cudnn_handle)
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs
    want = "sdpa_fwd_sm107_shared_d256_lookahead"
    names = [graph.get_plan_name_at_index(i) for i in range(graph.get_execution_plan_count())]
    ours = [i for i, name in enumerate(names) if name == want or name.startswith(want + "[")]
    assert ours, f"the row must propose a plan for paged THD + sink on cc 10.7; plans: {names}"
    for i in ours:
        assert SdpaFwdKnobs.from_public(graph.get_engine_and_knobs_at_index(i)[1]).split_kv in (None, 1), names[i]
    engine_id, knobs = graph.get_engine_and_knobs_at_index(ours[0])
    graph.create_execution_plan(engine_id, {**knobs, cudnn.knob_type.SPLIT_KV: 2, cudnn.knob_type.TILE_CGA_M: 2})
    graph.select_plan(graph.get_execution_plan_count() - 1)
    graph.check_support()   # facts-level: paged THD + sink IS served
    with pytest.raises((NotImplementedError, cudnn.cudnnGraphNotSupportedError), match="sink-free") as decline:
        graph.build_plans()   # knob-level: the pinned split is the typed decline
    print(f"@@@@ P2 split decline: {decline.value}")


@_cc107_only
@pytest.mark.L0
def test_sdpa_paged_sink_dense_queries_cc107_L0(env_info, request, cudnn_handle):
    """Native D128 now serves dense padded paged queries with a sink. Pin and execute the FROST row,
    checking O against the harness reference instead of retaining the former THD-only refusal."""
    _require_p2_env()
    cfg = _p2_cfg(dtype=torch.bfloat16, d=128, h_q=32, h_kv=8, b=4, s_q=8, seq_len_q=[1, 4, 8, 8], s_kv=4096, seq_len_kv=[4096, 2048, 129, 16], page=16, ragged=False, poison=False)
    _p2_frost(cfg, request, cudnn_handle, cga=2, pin={"TILE_CGA_M": 2, "PACK_GQA": 0, "SPLIT_KV": 1})


# The first MULT=4 sweep failure (test340): d256 64/8, one 4-token request in a packed batch of ONE, s_q 5, page 128,
# head-major Stats over the 64-token capacity -- the single-request head-major declaration the native THD binder rejected
# before #1482.
_P2_HEAD_MAJOR_B1 = dict(dtype=torch.bfloat16, d=256, h_q=64, h_kv=8, b=1, s_q=5, seq_len_q=[4], s_kv=1731, seq_len_kv=[889], page=128,
                         right_bound=None, diag_align=cudnn.diagonal_alignment.TOP_LEFT, stats=True, stats_layout="head_major")


@_cc107_only
@pytest.mark.L0
@pytest.mark.parametrize("with_sink", [True, False], ids=["sink", "no_sink"])
def test_sdpa_paged_thd_sink_head_major_batch_one_cc107_L0(env_info, with_sink, request, cudnn_handle):
    """Must-serve cell (#1482): a single-request (b == 1) packed batch declaring head-major Stats (1, h, s_q, 1) over a
    capacity-strided [h, t_q] buffer with s_q < t_q.  check_support and build_plans accept it (the row serves it,
    unsplit); before #1482 the first execute raised ``ValueError: cudnn.sdpa: head-major lse_tensor logical shape must
    cover bounded packed Q`` because the native THD binder bounded the declaration's logical rows against the packed-Q
    capacity.  It now bounds them by b * s_q, the most rows the kernel writes, so the graph serves and O / Stats are
    checked.  The SM100 twin is test_sdpa_thd_head_major_batch_one_frost_L0."""
    _require_p2_env()
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = _p2_cfg(**_P2_HEAD_MAJOR_B1, with_sink=with_sink)
    test.cfg.softmax_precision = cudnn.data_type.FLOAT
    test.showConfig((request.node.name, 2), request)
    _p2_frost(test.cfg, request, cudnn_handle)


@pytest.mark.L0
@pytest.mark.parametrize("paged", [True, False], ids=["paged", "nonpaged"])
@pytest.mark.parametrize("with_sink", [True, False], ids=["sink", "no_sink"])
def test_sdpa_thd_head_major_batch_one_frost_L0(env_info, paged, with_sink, request, cudnn_handle):
    """SM100 twin of test_sdpa_paged_thd_sink_head_major_batch_one_cc107_L0 (#1482): the single-request head-major
    Stats declaration below the packed-Q capacity serves on sdpa_fwd_prefill_sm100, paged and nonpaged, with and
    without a sink."""
    _require_frost_sm100()
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = _p2_cfg(**_P2_HEAD_MAJOR_B1, with_sink=with_sink, paged=paged)
    test.cfg.softmax_precision = cudnn.data_type.FLOAT
    test.showConfig((request.node.name, 2), request)
    _exec_sdpa_on_frost(test.cfg, request, cudnn_handle)


def _p2_fp8_pools_graph(form):
    """graph.sdpa_fp8 over paged K/V pools with a sink (per-tensor FP8 E4M3 in, bf16 O; d128 32/8, b 4, s_q 8, KV 4096, page
    16, bottom-right causal), queries packed ("thd": Q / O carry ragged offsets, the pools stay dense -- the paged THD form
    sdpa.fp16 declares) or dense. Declared directly to pin the sink/softmax capability boundary independently of the
    shared fp8 harness's randomized data and output checks; the operands follow that harness: BSHD
    queries, [pages, H, page, D] pools, row-major (b, 1, pages, 1) block tables, scalar (de)scales, the FLOAT softmax."""
    b, h_q, h_kv, s_q, s_kv, d, page = 4, 32, 8, 8, 4096, 128, 16
    e4m3, f32, i32, i64 = cudnn.data_type.FP8_E4M3, cudnn.data_type.FLOAT, cudnn.data_type.INT32, cudnn.data_type.INT64
    table = (s_kv + page - 1) // page
    g = cudnn.pygraph(io_data_type=e4m3, intermediate_data_type=f32, compute_data_type=f32)
    q = g.tensor(dim=(b, h_q, s_q, d), stride=(s_q * h_q * d, d, h_q * d, 1), data_type=e4m3)
    k = g.tensor(dim=(table * b, h_kv, page, d), stride=(page * h_kv * d, page * d, d, 1), data_type=e4m3)
    v = g.tensor(dim=(table * b, h_kv, page, d), stride=(page * h_kv * d, page * d, d, 1), data_type=e4m3)
    k_table = g.tensor(dim=(b, 1, table, 1), stride=(table, table, 1, 1), data_type=i32)
    v_table = g.tensor(dim=(b, 1, table, 1), stride=(table, table, 1, 1), data_type=i32)
    seq_q = g.tensor(dim=(b,), stride=(1,), data_type=i32)
    seq_kv = g.tensor(dim=(b,), stride=(1,), data_type=i32)
    if form == "thd":
        q.set_ragged_offset(g.tensor(dim=(b + 1,), stride=(1,), data_type=i64))
    scalars = [g.tensor(dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=f32) for _ in range(6)]
    sink = g.tensor(dim=(1, h_q, 1, 1), stride=(h_q, 1, 1, 1), data_type=f32)
    o, _stats, _amax_s, amax_o = g.sdpa_fp8(
        q=q, k=k, v=v, descale_q=scalars[0], descale_k=scalars[1], descale_v=scalars[2], scale_s=scalars[3], descale_s=scalars[4], scale_o=scalars[5],
        generate_stats=False, attn_scale=0.125, use_causal_mask=False, use_padding_mask=True, seq_len_q=seq_q, seq_len_kv=seq_kv,
        paged_attention_k_table=k_table, paged_attention_v_table=v_table, paged_attention_max_seq_len_kv=s_kv,
        right_bound=0, diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT, sink_token=sink, softmax_precision=cudnn.data_type.FLOAT,
    )
    o.set_output(True).set_dim((b, h_q, s_q, d)).set_stride((s_q * h_q * d, d, h_q * d, 1)).set_data_type(cudnn.data_type.BFLOAT16)
    if form == "thd":
        o.set_ragged_offset(g.tensor(dim=(b + 1,), stride=(1,), data_type=i64))
    amax_o.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(f32)
    return g


def _p2_pinned_fp8_pools_plan(form):
    """_p2_fp8_pools_graph with the D128 FP8 multi-Q plan pinned by engine id through create_execution_plan, so the
    implementation, not the walk, answers.  The explicit FLOAT softmax keeps the backend out of planning (as the
    quantized cc 10.7 sweeps do)."""
    graph = _p2_fp8_pools_graph(form)
    graph.validate()
    graph.build_operation_graph()
    try:
        graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    except cudnn.cudnnGraphNotSupportedError as e:
        print(f"@@@@ no engine proposed a plan ({e}); the cell pins its own")
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd.kernels.sm107.d128_fp8_multi_q.contract import NAME

    engine_id = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()[NAME]
    graph.create_execution_plan(engine_id, {})
    graph.select_plan(graph.get_execution_plan_count() - 1)
    return graph


@_cc107_only
@pytest.mark.L0
@pytest.mark.parametrize("form", ["thd"])
def test_sdpa_paged_sink_fp8_pools_decline_cc107_L0(env_info, form, request, cudnn_handle, monkeypatch):
    """Per-tensor FP8 pools with a sink and packed THD queries keep a typed decline on cc 10.7 at the GRAPH level: the
    D128 FP8 multi-Q row pages only dense queries (test_sdpa_fwd_dsl_sm107.py::test_sm107_fp8_paged_sink_declines is
    the host-only facts twin)."""
    _require_p2_env()
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")  # include the explicit FP8 owner regardless of default placement
    graph = _p2_pinned_fp8_pools_plan(form)
    with pytest.raises((NotImplementedError, cudnn.cudnnGraphNotSupportedError), match="paged") as decline:
        graph.check_support()
    print(f"@@@@ P2 fp8 pools decline ({form}): {decline.value}")


@_cc107_only
@pytest.mark.L0
def test_sdpa_paged_sink_fp8_pools_dense_served_cc107_L0(env_info, request, cudnn_handle, monkeypatch):
    """Dense queries over the same per-tensor FP8 pools with a sink are served by the D128 FP8 multi-Q row; numerics are
    covered by test_sdpa_fp8_sm107.py::TestNativeSmallMidFp8Paged::test_sink."""
    _require_p2_env()
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")  # include the explicit FP8 owner regardless of default placement
    _p2_pinned_fp8_pools_plan("dense").check_support()
# ---- P6a: SM107 paged MXFP8 pools (sdpa_mxfp8 over F8_128x4 descale pools on the cc 10.7 MXFP8 row) ----------------
#
# EXACTLY the SM100 paged MXFP8 contract (#1214) on cc 10.7, d128 / d256, dense queries: K/V pools [num_pages, H_kv, page, D]
# (HND or NHD), descale_k [num_pages, H_kv, page, ceil4(D/32)] and descale_v [num_pages, H_kv, page/32, D] F8_128x4 pools
# (V plane-major across the whole pool for D > 128), page % 128 == 0, (B, 1, max_pages, 1) int32 tables (V's own allowed),
# causal / bottom-right / SWA / padding + sink composed, Stats optional, Amax_O asserted.  The cuDNN backend declines every
# MXFP8 paged graph, so every served cell asserts the row served it and FAILS on a waive (_must_run around _exec_cc107);
# every served cell carries an explicit softmax_precision, so the backend is never consulted (9.26 crashes planning MXFP8
# s_q == 1 d128 graphs on cc 10.7); the declines stay typed and change neither dtype nor paging.  Seeds 10760-10769.

_P6A_FLAVORS = RandomChoice({(128, 128): 1, (256, 256): 1})
# page_size % 128 == 0: the power-of-two draw yields 128 / 256, the listed values ride the 50 % high-probability branch
# verbatim (RandomIntValue returns a listed entry as is), so 384 -- three 128-row tiles per page, the TILES_PER_PAGE the
# tile_in_page / slot arithmetic and the SF descriptors' num_tiles extent never see at 128 / 256 -- is drawn too.
_P6A_PAGE_SIZES = RandomBlockSize(min=128, max=256, with_high_probability=[128, 256, 384])
_P6A_DECODE_MASKS = SlidingWindowMaskGenerator(no_mask=4, causal=3, left_window_only=2, band_around_diag=1)
_P6A_PREFILL_MASKS = SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10)


def _p6a_paged_levers(cfg, rng):
    """Dead-page poison always; V behind its own page permutation and NHD pools each at 1/2; one batch snapped to whole
    pages and one to a single live key at 1/4; the last batch emptied at 1/8.  Drawn from the geometry rng AFTER the
    context, so the seeded geometry is unchanged."""
    cfg.paged_nan_dead_pages = True
    cfg.paged_distinct_v_table = rng.randint(0, 1) == 1
    cfg.paged_pool_layout = "nhd" if rng.randint(0, 1) == 1 else None
    if cfg.batches >= 2 and rng.randint(0, 3) == 0:
        cfg.seq_len_kv[0] = min(cfg.s_kv, cfg.block_size * max(1, cfg.s_kv // cfg.block_size))
        cfg.seq_len_kv[1] = 1
    if rng.randint(0, 7) == 0:
        cfg.seq_len_kv[-1] = 0


def _run_p6a_cell(test, test_no, request, cudnn_handle):
    cfg = test.cfg
    cfg.is_mxfp8 = True
    cfg.is_paged = True
    # The FROST rows decline unfuse_fma and bake the 4-binade lazy-rescale threshold.
    cfg.with_unfuse_fma = False
    cfg.rescale_threshold = 4.0
    if cfg.data_type == torch.float8_e5m2:
        cfg.with_sink_token = False  # e5m2 + sink one-code edge (see test_sdpa_mxfp8_fwd_cc107_L0)
    if cfg.right_bound is None:
        cfg.diag_align = cudnn.diagonal_alignment.TOP_LEFT  # bottom-right needs a causal upper bound
    _assign_cc107_knob_set(cfg, test_no, "mxfp8")  # {FLOAT, HALF} over pools; the fold is declined over paged KV
    test.showConfig(test_no, request)
    if request.node.name in test.blocked_tests:
        pytest.skip(f"blocked test: {request.node.name}")
    with _must_run(request):
        _exec_cc107(test, request, cudnn_handle, "mxfp8")


@_cc107_sweep(128, 10760)
@pytest.mark.L0
def test_sdpa_mxfp8_fwd_paged_cc107_L0(env_info, test_no, request, cudnn_handle):
    """Decode / MTP-shaped (s_q <= 8) MXFP8 pools: d128 / d256, page 128 / 256 / 384 (one, two and three 128-row tiles per
    page), GQA groups (1, 8, 2) up to 64/8, e4m3 (sink 1:2) / e5m2, f16 / bf16 O, none / causal / BR / SWA / band, padded KV
    with empty, single-key, partial and whole-page sequences, Stats on / off, HND / NHD, distinct K/V tables, dead-page NaN
    poison; FLOAT and HALF arms."""
    _require_frost_sm107(_cc107_engine("mxfp8"))

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=16, with_high_probability=[4, 16]),
        s_q_s_kv=RandomSequenceLength(s_q_min=1, s_q_max=8, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1": 6, "s_q=s_kv": 0, "s_q=random": 4}),
        d_qk_d_v=_P6A_FLAVORS,
        head_count=RandomHeadGenerator(min=2, max=64, head_group_options=(1, 8, 2)),
        data_type=RandomChoice({torch.float8_e4m3fn: 3, torch.float8_e5m2: 1}),
        output_type=RandomChoice({torch.float16: 1, torch.bfloat16: 2}),
        with_sliding_mask=_P6A_DECODE_MASKS,
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT: 1, cudnn.diagonal_alignment.BOTTOM_RIGHT: 1}),
        is_ragged_or_padded_or_full=RandomChoice({"padded": 1}),
        with_sink_token=RandomChoice({True: 1, False: 2}),
        block_size=_P6A_PAGE_SIZES,
        fwd_stats=RandomChoice({True: 1, False: 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.seq_len_q = [max(1, n) for n in test.cfg.seq_len_q]  # a decode / MTP step has >= 1 query token per request
    _p6a_paged_levers(test.cfg, rng)
    _run_p6a_cell(test, test_no, request, cudnn_handle)


@_cc107_sweep(64, 10761)
@pytest.mark.L0
def test_sdpa_mxfp8_fwd_paged_prefill_cc107_L0(env_info, test_no, request, cudnn_handle):
    """Chunked-prefill-shaped (64 <= s_q <= 512, dense padded-Q trim) MXFP8 pools: the same levers (page 128 / 256 / 384)
    with the dense cc 10.7 mask mix (right windows and bands included), KV 64..8192, batches <= 4, GQA groups up to 32/4;
    the per-request Q lengths stay U(0, s_q) including zeros (the padded-Q trim is served)."""
    _require_frost_sm107(_cc107_engine("mxfp8"))

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=4),
        s_q_s_kv=RandomSequenceLength(s_q_min=64, s_q_max=512, s_kv_min=64, s_kv_max=8192, s_q_distribution={"s_q=1": 0, "s_q=s_kv": 2, "s_q=random": 6, "s_q>s_kv": 2}),
        d_qk_d_v=_P6A_FLAVORS,
        head_count=RandomHeadGenerator(min=2, max=32, head_group_options=(1, 8, 2)),
        data_type=RandomChoice({torch.float8_e4m3fn: 3, torch.float8_e5m2: 1}),
        output_type=RandomChoice({torch.float16: 1, torch.bfloat16: 2}),
        with_sliding_mask=_P6A_PREFILL_MASKS,
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT: 1, cudnn.diagonal_alignment.BOTTOM_RIGHT: 1}),
        is_ragged_or_padded_or_full=RandomChoice({"padded": 1}),
        with_sink_token=RandomChoice({True: 1, False: 2}),
        block_size=_P6A_PAGE_SIZES,
        fwd_stats=RandomChoice({True: 1, False: 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    _p6a_paged_levers(test.cfg, rng)
    _run_p6a_cell(test, test_no, request, cudnn_handle)


_TL, _BR = cudnn.diagonal_alignment.TOP_LEFT, cudnn.diagonal_alignment.BOTTOM_RIGHT
_E4, _E5, _F, _H = torch.float8_e4m3fn, torch.float8_e5m2, cudnn.data_type.FLOAT, cudnn.data_type.HALF
_Q = [4096, 1, 0, 129, 2049, 4095, 130, 3000]
# (id, d, b, h_q, h_kv, s_q, s_kv, page, diag, right_bound, left_bound, seq_len_kv, sink, sink_value, nhd, distinct_v, stats, dtype, precision[, O dtype])
# -- the optional 20th column is the O dtype (bf16 when absent): the row's e4m3 O over pools is declared as such.
P6A_PAGED_MXFP8_PINNED_CASES = [
    ("qwen35_decode_d256",                 256, 32, 32, 2,   1, 4096, 128, _TL, None, None, _Q * 4,                                       False, None,   False, True,  True,  _E4, _F),
    ("qwen35_decode_sink_nhd_d256",        256, 32, 32, 2,   1, 4096, 128, _TL, None, None, _Q * 4,                                       True,  None,   True,  True,  False, _E4, _H),
    ("qwen35_mtp4_br_d256",                256,  8, 32, 2,   4, 4096, 128, _BR, 0,    None, [4096, 4, 700, 129, 2049, 4095, 130, 3000],   False, None,   False, False, True,  _E4, _F),
    ("qwen35_mtp4_br_sink_d128",           128,  8, 32, 2,   4, 4096, 128, _BR, 0,    None, [4096, 4, 700, 129, 2049, 4095, 130, 3000],   True,  None,   True,  True,  True,  _E4, _F),
    ("llama_decode_d128_64_8",             128, 16, 64, 8,   1, 4096, 128, _TL, None, None, _Q * 2,                                       False, None,   True,  True,  False, _E4, _H),
    ("llama_verify8_br_sink_d128_64_8",    128, 16, 64, 8,   8, 4096, 128, _BR, 0,    None, [4096, 8, 7, 129, 2049, 4095, 130, 3000] * 2, True,  None,   False, True,  True,  _E4, _F),
    ("swa128_sink_d128_page256",           128,  8, 64, 8,   4, 8192, 256, _BR, 0,    128,  [8192, 4, 300, 257, 4097, 8191, 256, 5000],   True,  None,   False, True,  True,  _E4, _F),
    ("chunked_prefill_512_d256_page256",   256,  2,  8, 2, 512, 8192, 256, _BR, 0,    None, [8192, 700],                                  False, None,   False, True,  True,  _E4, _F),
    ("chunked_prefill_512_sink_d128",      128,  2, 32, 8, 512, 8192, 256, _BR, 0,    None, [8192, 700],                                  True,  None,   True,  True,  True,  _E4, _H),
    ("keyless_rows_sink_pos_d128",         128,  2,  4, 1,   4,  128, 128, _BR, 0,    None, [1, 128],                                     True,  3.0,    False, True,  True,  _E4, _F),
    ("keyless_rows_sink_neg_d256",         256,  2,  8, 2,   4,  256, 128, _BR, 0,    None, [1, 256],                                     True,  -120.0, True,  False, True,  _E4, _F),
    ("all_empty_sink_d128",                128,  2,  8, 2,   2,  256, 128, _TL, None, None, [0, 0],                                       True,  None,   False, False, True,  _E4, _F),
    ("single_key_e5m2_d256",               256,  3,  8, 2,   8,  384, 128, _BR, 0,    None, [1, 300, 256],                                False, None,   False, True,  True,  _E5, _F),
    ("e5m2_decode_half_d128",              128,  4, 16, 2,   1, 2048, 128, _TL, None, None, [2048, 1, 0, 129],                            False, None,   True,  True,  False, _E5, _H),
    ("smoke_decode_sink_d128_p128",        128,  2,  8, 2,   1,  300, 128, _TL, None, None, [300, 0],                                     True,  None,   False, True,  False, _E4, _F),
    ("smoke_prefill_sink_stats_d256_p256", 256,  1,  8, 2, 256,  700, 256, _BR, 0,    None, [700],                                        True,  None,   True,  False, True,  _E4, _F),
    ("smoke_mtp_swa_nhd_d128_p256",        128,  2, 16, 2,   8, 1024, 256, _BR, 0,    128,  [1024, 129],                                  False, None,   True,  True,  True,  _E5, _F),
    # three / four 128-row tiles per page (TILES_PER_PAGE the sweeps draw rarely / never), lengths at a page + 1 boundary
    ("mtp4_sink_stats_d128_page384",       128,  4, 16, 2,   4, 2048, 384, _BR, 0,    None, [2048, 1, 385, 1000],                         True,  None,   False, True,  True,  _E4, _F),
    ("decode_nhd_half_d256_page512",       256,  4, 16, 2,   1, 4096, 512, _TL, None, None, [4096, 513, 0, 1024],                         False, None,   True,  True,  False, _E4, _H),
    # e4m3 O over pools, declared as such (the harness keeps bf16 / f16 O in the sweeps)
    ("e4m3_out_decode_sink_stats_d128",    128,  4, 16, 2,   2, 2048, 128, _BR, 0,    None, [2048, 1, 129, 1000],                         True,  None,   False, True,  True,  _E4, _F, _E4),
    ("e4m3_out_prefill_nhd_half_d256",     256,  2,  8, 2, 128, 2048, 256, _BR, 0,    None, [2048, 700],                                  False, None,   True,  True,  False, _E4, _H, _E4),
]


def _p6a_pinned_cfg(case):
    """The ExecConfig of one P6A_PAGED_MXFP8_PINNED_CASES row (19 columns, plus the optional O dtype)."""
    (case_id, d, b, h_q, h_kv, s_q, s_kv, page, diag, right_bound, left_bound, seq_len_kv, sink, sink_value, nhd, distinct_v, stats, dtype, precision, *rest) = case
    cfg = ExecConfig(
        data_type=dtype,
        output_type=rest[0] if rest else torch.bfloat16,
        rng_data_seed=10762,
        rng_geom_seed=10762,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_mxfp8=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=b,
        d_qk=d,
        d_v=d,
        s_q=s_q,
        s_kv=s_kv,
        h_q=h_q,
        h_k=h_kv,
        h_v=h_kv,
        block_size=page,
        diag_align=diag,
        right_bound=right_bound,
        left_bound=left_bound,
        rescale_threshold=4.0,
        seq_len_q=[s_q] * b,
        seq_len_kv=list(seq_len_kv),
        with_sink_token=sink,
        sink_token_value=sink_value,
        paged_nan_dead_pages=True,
        paged_pool_layout="nhd" if nhd else None,
        paged_distinct_v_table=distinct_v,
        fwd_stats=stats,
        softmax_precision=precision,
        attn_scale_prefolded=False,
    )
    cfg.fill_derived_fields()
    return cfg


@_cc107_only
@pytest.mark.parametrize("case", P6A_PAGED_MXFP8_PINNED_CASES, ids=[c[0] for c in P6A_PAGED_MXFP8_PINNED_CASES])
@pytest.mark.L0
def test_sdpa_mxfp8_fwd_paged_cc107_pinned_L0(env_info, case, request, cudnn_handle):
    """Qwen3.5 decode / MTP / chunked prefill and Llama GQA over MXFP8 pools on the cc 10.7 row, sink variants, keyless
    rows with a dominant (+3) and an absent (-120) sink (O := 0, LSE := sink), empty and single-key sequences, e5m2,
    HND / NHD, distinct K/V tables, Stats, both softmax arms, pages of 1 / 2 / 3 / 4 tiles, e4m3 O.  Collected on cc 10.7
    only (_cc107_only, as the sibling lanes' pins; the tiers' CUDNN_TEST_TIER_ARCH=cc107 override lists the smoke_* cells
    on any host) and strict there."""
    _require_frost_sm107(_cc107_engine("mxfp8"))
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = _p6a_pinned_cfg(case)
    test.showConfig((request.node.name, len(P6A_PAGED_MXFP8_PINNED_CASES)), request)
    if request.node.name in test.blocked_tests:
        pytest.skip(f"blocked test: {request.node.name}")
    with _must_run(request):
        _exec_cc107(test, request, cudnn_handle, "mxfp8")


# (pinned case, scheduler policy): every policy the row admits over pools -- d128 NATURAL / LPT / LPT_L2, d256 NATURAL.
_P6A_PLAN_PINS = [("qwen35_mtp4_br_sink_d128", "NATURAL"), ("qwen35_mtp4_br_sink_d128", "LPT"), ("qwen35_mtp4_br_sink_d128", "LPT_L2"), ("qwen35_mtp4_br_d256", "NATURAL")]


@_cc107_only
@pytest.mark.L0
@pytest.mark.parametrize("case_id,policy", _P6A_PLAN_PINS, ids=[f"{c}-{p}" for c, p in _P6A_PLAN_PINS])
def test_sdpa_mxfp8_paged_cc107_plan_pins_L0(env_info, case_id, policy, request, cudnn_handle):
    """Explicit plan selection over MXFP8 pools through the harness's shared ``ExecConfig.plan_pin`` (the MXFP8 harness
    honours it as the f16 one does: the knob set is appended through graph.create_execution_plan and selected strictly, so a
    decline FAILS and a degraded plan cannot pass): every scheduler policy the row admits over pools -- d128 NATURAL / LPT
    / LPT_L2 (sink + Stats), d256 NATURAL -- on the Qwen3.5 MTP geometry, each checked against the reference and its Amax_O
    (test_sdpa_fwd_paged_mxfp8_sm107.py pins the policies' bit-identity; this is the cell the cc 10.7 CI lane runs), the
    served plan's SCHED_POLICY read back.  Qualification of the knob domain, never a winner."""
    from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL

    _require_frost_sm107(_cc107_engine("mxfp8"))
    value = {"NATURAL": SCHED_NATURAL, "LPT": SCHED_LPT, "LPT_L2": SCHED_LPT_L2}[policy]
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = _p6a_pinned_cfg(next(c for c in P6A_PAGED_MXFP8_PINNED_CASES if c[0] == case_id))
    engine = _cc107_mxfp8_owner(test.cfg.d_qk, test.cfg.d_v)
    test.cfg.plan_pin = {"engine": engine, "knobs": {"SCHED_POLICY": value}}
    test.showConfig((request.node.name, len(_P6A_PLAN_PINS)), request)
    with _must_run(request):
        _exec_cc107(test, request, cudnn_handle, "mxfp8")
    if request.config.option.dryrun:
        return
    served, knobs = frost_routing.LAST_PLAN
    assert served == engine and knobs is not None and knobs.sched_policy == value, (policy, frost_routing.LAST_PLAN)
    print(f"@@@@ P6a plan pin on {engine}: SCHED_POLICY={knobs.sched_policy} TILE_CGA_M={knobs.cga} SPLIT_KV={knobs.split_kv}")


def _p6a_pool_graph(*, d=128, d_v=None, page=128, s_q=1, b=2, h=8, kh=2, max_pages=4, thd=False, sink=False, sf_o=False, bhsd_q=False, prefolded=False):
    """sdpa_mxfp8 over HND pools + pool-shaped descales + (B, 1, max_pages, 1) tables (the shape of
    test_sdpa_graph_analyzer._mk_paged_mxfp8, built here with cudnn.pygraph directly), optionally ragged Q/O (THD), a sink, a
    block-scaled E4M3 O with its UE8M0 sf_o plane (sdpa.fp8.block_scaled_o_sf_dims(b, h, s_q, d_v, 32)), BHSD queries or
    the pre-folded scale.  Returns (graph, {name: tensor handle}) -- the handles are the declaration snapshot."""
    from sdpa.fp8 import block_scaled_o_sf_dims

    d_v = d if d_v is None else d_v
    e4m3, e8m0, f32, i32 = cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E8M0, cudnn.data_type.FLOAT, cudnn.data_type.INT32
    g = cudnn.pygraph(io_data_type=e4m3, intermediate_data_type=f32, compute_data_type=f32)
    num_pages = b * max_pages + 3

    def _c4(n):
        return -(-n // 4) * 4

    def _sf(dims, dtype=e8m0):
        return g.tensor(dim=dims, stride=(dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1), data_type=dtype, reordering_type=cudnn.tensor_reordering.F8_128x4)

    q_stride = (h * s_q * d, s_q * d, d, 1) if bhsd_q else (s_q * h * d, d, h * d, 1)
    o_stride = (h * s_q * d_v, s_q * d_v, d_v, 1) if bhsd_q else (s_q * h * d_v, d_v, h * d_v, 1)
    decl = dict(
        q=g.tensor(dim=(b, h, s_q, d), stride=q_stride, data_type=e4m3),
        k=g.tensor(dim=(num_pages, kh, page, d), stride=(kh * page * d, page * d, d, 1), data_type=e4m3),
        v=g.tensor(dim=(num_pages, kh, page, d_v), stride=(kh * page * d_v, page * d_v, d_v, 1), data_type=e4m3),
        descale_q=_sf((b, h, -(-s_q // 128) * 128, _c4(d // 32))),
        descale_k=_sf((num_pages, kh, page, _c4(d // 32))),
        descale_v=_sf((num_pages, kh, page // 32, d_v)),
        k_table=g.tensor(dim=(b, 1, max_pages, 1), stride=(max_pages, max_pages, 1, 1), data_type=i32),
        v_table=g.tensor(dim=(b, 1, max_pages, 1), stride=(max_pages, max_pages, 1, 1), data_type=i32),
        seq_len_q=g.tensor(dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i32),
        seq_len_kv=g.tensor(dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i32),
    )
    if thd:  # ragged Q/O: packed tokens + (B+1,) offsets
        decl["q"].set_ragged_offset(g.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i32))
    kw = {}
    if sink:
        decl["sink_token"] = kw["sink_token"] = g.tensor(dim=(1, h, 1, 1), stride=(h, 1, 1, 1), data_type=f32)
    if sf_o:
        sf_dims = block_scaled_o_sf_dims(b, h, s_q, d_v, 32)
        decl["sf_o"] = kw["sf_o"] = g.tensor(dim=sf_dims, stride=(sf_dims[1] * sf_dims[2] * sf_dims[3], sf_dims[2] * sf_dims[3], sf_dims[3], 1), data_type=e8m0)
    if prefolded:
        kw["attn_scale_prefolded"] = True
    o, _, amax_o = g.sdpa_mxfp8(
        q=decl["q"],
        k=decl["k"],
        v=decl["v"],
        descale_q=decl["descale_q"],
        descale_k=decl["descale_k"],
        descale_v=decl["descale_v"],
        attn_scale=None if prefolded else d**-0.5,
        generate_stats=False,
        use_padding_mask=True,
        seq_len_q=decl["seq_len_q"],
        seq_len_kv=decl["seq_len_kv"],
        paged_attention_k_table=decl["k_table"],
        paged_attention_v_table=decl["v_table"],
        paged_attention_max_seq_len_kv=max_pages * page,
        **kw,
    )
    o.set_output(True).set_dim((b, h, s_q, d_v)).set_stride(o_stride).set_data_type(e4m3 if sf_o else cudnn.data_type.BFLOAT16)
    if thd:
        o.set_ragged_offset(g.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i32))
    amax_o.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(f32)
    decl["o"], decl["amax_o"] = o, amax_o
    return g, decl


_P6A_DECLINES = {
    # case: (builder kwargs, substring of the ROW's reason, engines.analyze_for(spec, g)[1])
    "page_64": (dict(page=64), "multiple of 128"),
    "thd_queries": (dict(thd=True), "THD"),  # the generic THD decline (the row has thd=False until stage 2)
    "d192x128_pools": (dict(d=192, d_v=128), "d128, d256 kernel flavors only"),
    "d512_pools": (dict(d=512, d_v=512), "d128, d256 kernel flavors only"),
    "sf_o_over_pools": (dict(sf_o=True), "block-scaled O"),
    "d64": (dict(d=64), "d128, d256 kernel flavors only"),  # 20565 serves dense D64 only
    "bhsd_queries": (dict(bhsd_q=True, s_q=4), None),  # native-layout positive control
    "prefolded_scale": (dict(prefolded=True), "paged-KV kernel bodies"),  # control
}


def _p6a_declaration_snapshot(decl):
    return {n: (tuple(t.get_dim()), tuple(t.get_stride()), t.get_data_type()) for n, t in decl.items()}


@_cc107_only
@pytest.mark.parametrize("case", sorted(_P6A_DECLINES))
@pytest.mark.L0
def test_sdpa_mxfp8_paged_cc107_declines_L0(case, request):
    """Off-contract requests over MXFP8 pools on cc 10.7 are TYPED declines: the row names its reason; the declaration itself
    is valid (validate / build_operation_graph pass -- an unrelated ValueError there would not be this decline); the decline
    is the PLANNING error, because the cuDNN backend has no engine for MXFP8 pools and the row proposes nothing, so
    create_execution_plans raises the typed cudnnGraphNotSupportedError ("no engine ... proposed a plan") with an EMPTY plan
    list; and no tensor's dtype, dims or strides moved -- never a dtype or paging change.  page_64 / thd_queries /
    d192x128_pools / d512_pools / sf_o_over_pools are RED before the row-aware admission (the reason is the generic 'graph
    uses paged attention' today); the three controls pin the precedence of the earlier rules.  (Once the planning error
    quotes the rows' reasons -- the P1 lane's decline_reasons -- the needle can move onto the error text itself.)"""
    _require_frost_sm107(_cc107_engine("mxfp8"))
    from cudnn.sdpa.fwd import engines

    kw, expected = _P6A_DECLINES[case]
    engine = _cc107_mxfp8_owner(kw.get("d", 128), kw.get("d_v") or kw.get("d", 128))
    g, decl = _p6a_pool_graph(**kw)
    before = _p6a_declaration_snapshot(decl)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
        spec = next(s for s in engines.ENGINE_SPECS if s.name == engine)
        reason = engines.analyze_for(spec, g)[1]
        if expected is None:
            assert reason is None, (case, reason)
            g.validate()
            g.build_operation_graph()
            g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
            names = [g.get_plan_name_at_index(i) for i in range(g.get_execution_plan_count())]
            assert any(n == engine or n.startswith(engine + "[") for n in names), names
            assert _p6a_declaration_snapshot(decl) == before
            return
        assert reason is not None and expected in reason, (case, reason)
        g.validate()
        g.build_operation_graph()
        with pytest.raises(cudnn.cudnnGraphNotSupportedError) as ei:
            g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        assert "no engine" in str(ei.value), (case, str(ei.value))
        assert g.plans == [], (case, [g.get_plan_name_at_index(i) for i in range(len(g.plans))])
    assert _p6a_declaration_snapshot(decl) == before, str(ei.value)
    print(f"@@@@ P6a decline ({case}): row: {reason}; planning: {ei.value}")


@_cc107_only
@pytest.mark.L0
def test_sdpa_mxfp8_paged_cc107_split_with_sink_declines_L0(request):
    """split_kv > 1 over MXFP8 pools on cc 10.7 is a typed knob mismatch, never a degraded split: the row's split-KV serves
    dense graphs only, so the sink-free pool graph is declined by that clause and the sink graph by the shared sink rule."""
    _require_frost_sm107(_cc107_engine("mxfp8"))
    engine = _cc107_mxfp8_owner(128, 128)
    from cudnn.sdpa.fwd import engines

    spec = next(s for s in engines.ENGINE_SPECS if s.name == engine)
    served = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
        for with_sink in (False, True):
            g, _ = _p6a_pool_graph(sink=with_sink)
            facts, reason = engines.analyze_for(spec, g)
            assert reason is None, (with_sink, reason)  # the unsplit graph IS served, with and without the sink
            served[with_sink] = facts
    split2 = engines.SdpaFwdKnobs(split_kv=2)
    assert spec.capabilities.split_kv_supported
    why = engines.mismatch(spec.capabilities, served[False], split2)
    assert why is not None and "serves dense graphs with half outputs only" in why, why
    why_sink = engines.mismatch(spec.capabilities, served[True], split2)
    assert why_sink is not None and "sink-free" in why_sink, why_sink
    print(f"@@@@ P6a split declines: pools: {why}; sink: {why_sink}")


# # =====================================================================
# # ---- P3: cc 10.7 decode-shaped sink plans (issue #1472) ----
# # =====================================================================
#
# Issue #1472: dense BF16 d128 GQA graphs with an attention sink under bottom-right causal masking at decode / verify
# depth (B128 64/8 Q8 KV2056) ran the cc 10.7 half row's 512-row two-CTA prefill tile UNPACKED: one (batch, q-head) unit
# per 2-CTA cluster with 8 live rows, the KV head re-streamed once per query head.  The row now lowers dense d128 half
# graphs (the d64 envelope included; not with the pre-folded scale) onto the shared SM100 d128 bodies compiled for
# cc 10.7: the 128-row DECODE tile at TILE_CGA_M=1 (sm100/d128_f16_single_q/kernel.py) and the prefill body under PackGQA at
# cga2 (sm100/d128_f16_multi_q/kernel.py).  The cells below assert the CONTRACT through the common graph API (test/AGENTS.md:
# outputs and declines, never a workload winner): the tile-fit rule S_q * pack_g <= 128 names the served width (the
# SM100 precedent, _exec_sdpa_on_frost(cga=1)); explicit pins (ExecConfig.plan_pin -- graph.create_execution_plan +
# select_plan, strict, and part of the printed config so a --repro replay pins the same plan) prove every newly admitted
# plan class against the fp32 reference; admission is asserted through
# get_engine_and_knobs_at_index, never rank; and the one pair that stays declined -- an attention sink with split-KV
# (the shared combine is not sink-aware) -- is pinned.  cc 10.7 only (the row is the cc 10.7 half row).

_P3_PINS = {
    "p1n": dict(cga=1, pack_gqa=True, split_kv=1, sched=0),
    "p1l": dict(cga=1, pack_gqa=True, split_kv=1, sched=1),
    "u1n": dict(cga=1, pack_gqa=False, split_kv=1, sched=0),
    "u1l": dict(cga=1, pack_gqa=False, split_kv=1, sched=1),
    "p2n": dict(cga=2, pack_gqa=True, split_kv=1, sched=0),
    "p2l": dict(cga=2, pack_gqa=True, split_kv=1, sched=1),
    "u2n": dict(cga=2, pack_gqa=False, split_kv=1, sched=0),
    "u2l": dict(cga=2, pack_gqa=False, split_kv=1, sched=1),
    "p1s2": dict(cga=1, pack_gqa=True, split_kv=2, sched=0),
    "p1s4": dict(cga=1, pack_gqa=True, split_kv=4, sched=0),
    "u1s2": dict(cga=1, pack_gqa=False, split_kv=2, sched=0),
    "p2s2": dict(cga=2, pack_gqa=True, split_kv=2, sched=0),
    "u2s2": dict(cga=2, pack_gqa=False, split_kv=2, sched=0),
}


def _cc107_half_plan_sets(graph):
    """{(PACK_GQA, TILE_CGA_M, SPLIT_KV)} of the cc 10.7 half row's entries in the ranked plan list -- ADMISSION, read
    through get_engine_and_knobs_at_index, never rank."""
    from cudnn.engines.engine_ids import is_python_engine
    from sdpa.frost.frost_test_utils import half_engine_names
    kt, engines, out = cudnn.knob_type, half_engine_names("sm107"), set()
    for i in range(graph.get_execution_plan_count()):
        if not is_python_engine(graph.plans[i].engine_id):
            continue
        name = graph.get_plan_name_at_index(i)
        if name.split("[", 1)[0] not in engines:
            continue
        _, knobs = graph.get_engine_and_knobs_at_index(i)
        public = {int(k): int(v) for k, v in knobs.items()}
        out.add((public.get(int(kt.PACK_GQA), 0), public.get(int(kt.TILE_CGA_M), 2), public.get(int(kt.SPLIT_KV), 1)))
    return out


def _record_cc107_half_plans():
    """A plan_hook that only RECORDS the row's offered knob sets (``hook.offered``); the default walk serves the graph."""
    def hook(graph):
        hook.offered = _cc107_half_plan_sets(graph)
    hook.offered = None
    hook.pins = False  # records only: a decline of the default walk stays the harness's WAIVED skip (_must_run fails it)
    return hook


def _p3_plan_pin(name):
    """ExecConfig.plan_pin for a _P3_PINS entry: ONE explicit cc 10.7 half plan (TILE 128x128 with the given width / packing /
    split / scheduler) that the harness appends through graph.create_execution_plan and selects (sdpa.fp16._apply_plan_pin;
    strict, so a declined set FAILS the case instead of walking on to another plan) and that a ``--repro`` replay carries,
    the pin being part of the printed config.  The pin is the contract under test, never the heuristic's winner."""
    pin = _P3_PINS[name]
    knobs = {"TILE_M": 128, "TILE_N": 128, "TILE_CGA_M": pin["cga"], "PACK_GQA": int(pin["pack_gqa"]), "SPLIT_KV": pin["split_kv"], "SCHED_POLICY": pin["sched"]}
    return {"engine": _cc107_engine("half"), "knobs": knobs}


def _pin_knobs(cfg, name):
    """Pin the _P3_PINS entry ``name`` on ``cfg`` (ExecConfig.plan_pin; set before showConfig so the repro string carries
    it) and return (knobs=, template=) for _exec_sdpa_on_frost: the served plan must carry exactly the pinned knobs on the
    tile its width names (cga1 = the shared decode tile; cga2 = a prefill body -- the Rubin one unpacked, the shared SM100
    one packed: both share the file stem, so the pack_gqa knob plus the numerics are the evidence for the shared body, and
    test_sdpa_fwd_dsl_sm107.py pins the loader's file choice)."""
    pin = _P3_PINS[name]
    cfg.plan_pin = _p3_plan_pin(name)
    knobs = dict(cga=pin["cga"], pack_gqa=pin["pack_gqa"], split_kv=pin["split_kv"], sched_policy=pin["sched"])
    return knobs, ("decode_d128_f16" if pin["cga"] == 1 else "prefill_d128_f16")


def _issue_sinks(h_q):
    """tensor_initializer: the issue's per-head sinks linspace(7, 10, H_q) (the harness draws N(0, 0.5) otherwise)."""
    from sdpa.fp16 import TensorUid
    def init(tensors, rng):
        sink = tensors[TensorUid.sink_token]
        sink.copy_(torch.linspace(7.0, 10.0, h_q, device=sink.device, dtype=torch.float32).reshape(1, h_q, 1, 1))
    return init


def _const_sink(value):
    """tensor_initializer: one sink logit for every head (the -120 that once underflowed the keyless-row fold, +3, -5)."""
    from sdpa.fp16 import TensorUid
    def init(tensors, rng):
        tensors[TensorUid.sink_token].fill_(float(value))
    return init


def _p3_dense_cfg(*, b, h_q, h_kv, s_q, s_kv, d=128, dtype=torch.bfloat16, causal=True, sink=True, stats=False, seq_len_q=None, seq_len_kv=None, left_bound=None, seed=1472):
    """A dense BSHD cc 10.7 half ExecConfig (the dense MTP sink keyless-rows literal above, re-strided for the cc 10.7
    row): ONE causal spelling (diag_align=BOTTOM_RIGHT, right_bound=0; TOP_LEFT and no bound otherwise), per-batch lengths
    when given (every batch carries all its S_q tokens unless seq_len_q says otherwise), the sink on, Stats optional, and an
    explicit softmax_precision=FLOAT so the graph never consults the backend during planning (_assign_cc107_knob_set)."""
    padded = bool(seq_len_kv) or bool(seq_len_q)
    cfg = ExecConfig(
        data_type=dtype,
        rng_data_seed=seed,
        rng_geom_seed=seed,
        is_alibi=False,
        is_infer=True,
        is_paged=False,
        is_bias=False,
        is_block_mask=False,
        is_padding=padded,
        is_cu_seq_len=False,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=b,
        d_qk=d,
        d_v=d,
        s_q=s_q,
        s_kv=s_kv,
        h_q=h_q,
        h_k=h_kv,
        h_v=h_kv,
        diag_align=cudnn.diagonal_alignment.BOTTOM_RIGHT if causal else cudnn.diagonal_alignment.TOP_LEFT,
        left_bound=left_bound,
        right_bound=0 if causal else None,
        seq_len_q=list(seq_len_q) if seq_len_q else ([s_q] * b if padded else []),
        seq_len_kv=list(seq_len_kv) if seq_len_kv else ([s_kv] * b if padded else []),
        with_sink_token=sink,
        softmax_precision=cudnn.data_type.FLOAT,
        fwd_stats=stats,
    )
    cfg.fill_derived_fields()
    _cc107_bshd_dense_strides(cfg, random.Random(seed))
    return cfg


@_cc107_sweep(192, 10731)
@pytest.mark.L0
def test_sdpa_fwd_cc107_d128_decode_tile_L0(env_info, test_no, request, cudnn_handle):
    """The default walk over the decode-tile band of the cc 10.7 half row (issue #1472): a dense d128 (the d64 envelope
    included) half graph whose live rows per packed head fit one 128-row tile -- S_q * pack_g <= 128, every draw here --
    is SERVED by the row and matches the reference; which admitted plan the walk ranks first (the shared decode tile
    at TILE_CGA_M=1 today, heuristics._d128_decode_tile_fits) is a tuning choice pinned by the host contract tests
    (test_sdpa_fwd_heuristics.py::test_sm107_d128_decode_shaped_sets_ride_the_decode_tile), and each body is pinned
    explicitly by test_sdpa_fwd_cc107_d128_shared_leg_pins_L0 -- neither the route nor the packing is asserted here.
    A FLOAT+fold draw (the pre-folded scale is an arm of the Rubin prefill body only: engines.effective_cgas keeps it
    on cga2 and PackGQA is declined there) can only be served unpacked on the cga2 prefill tile with the fold arm
    compiled -- an admission contract, asserted.  Decode / MTP draw: batches up to 128, S_q 1..8, GQA groups that
    divide the tile, MHA, and 96/8 (12 does not divide 128: unpacked, still one tile), f16 / bf16, no mask /
    bottom-right causal / left window, padded (every batch carries all its S_q tokens; keyless rows with a sink write
    O = 0 / LSE = sink) or full, sink 1:1, Stats 1:1; sink-free small-batch draws also exercise the decode body's dense
    split + the shared combine on cc 10.7 (the split count is not asserted either)."""
    engine = _cc107_engine("half")
    _require_frost_sm107(engine)

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=128, with_high_probability=[1, 32, 128]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=8, s_kv_min=16, s_kv_max=8192, s_q_distribution={"s_q=1":1, "s_q=random":1}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=64, d_qk_max=128, d_v_min=64, d_v_max=128, head_dim_distribution={"d_qk=d_v":1}, with_high_probability=[(64,64), (128,128)]),
        head_count=RandomChoice({(64, 8, 8) : 3, (64, 4, 4) : 3, (32, 8, 8) : 2, (16, 16, 16) : 1, (8, 8, 8) : 1, (64, 16, 16) : 1, (96, 8, 8) : 1}),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=4, left_window_only=2, no_mask=4),
        diag_align=RandomChoice({cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"padded" : 1, "full" : 1}),
        with_sink_token=RandomChoice({True : 1, False : 1}),
        fwd_stats=RandomChoice({True : 1, False : 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    cfg = test.cfg
    # Bottom-right alignment needs a causal upper bound; a no-mask draw is plain decode and stays top-left.
    if cfg.right_bound is None:
        cfg.diag_align = cudnn.diagonal_alignment.TOP_LEFT
    if cfg.is_padding:
        cfg.seq_len_q = [cfg.s_q] * cfg.batches  # decode / MTP: every batch carries all its query tokens
    _cc107_bshd_dense_strides(cfg, rng)
    fold = test_no[0] % 4 == 0
    cfg.softmax_precision = cudnn.data_type.FLOAT
    cfg.attn_scale_prefolded = fold
    test.showConfig(test_no, request)

    with _must_run(request):
        if fold:
            _exec_sdpa_on_frost(cfg, request, cudnn_handle, engine=engine, cga=2, template="prefill_d128_f16", knobs={"pack_gqa": False})
            assert frost_routing.LAST_ARMS == "f32+fold", frost_routing.LAST_ARMS
        else:
            _exec_sdpa_on_frost(cfg, request, cudnn_handle, engine=engine)
            assert frost_routing.LAST_ARMS == "f32", frost_routing.LAST_ARMS


@_cc107_sweep(128, 10732)
@pytest.mark.L0
def test_sdpa_fwd_cc107_d128_shared_leg_pins_L0(env_info, test_no, request, cudnn_handle):
    """Numerics of every plan class the cc 10.7 half row admits on dense d128 half graphs since issue #1472, through
    EXPLICIT pins (ExecConfig.plan_pin: graph.create_execution_plan + select_plan, strict, replayed by --repro): the decode
    tile (cga1) packed / unpacked under
    NATURAL and LPT, PackGQA at cga2 on the shared prefill body, and -- sink-free, full, KV a tile multiple -- the dense
    split on both tiles (packed cga1 split 2 / 4, unpacked cga1 split 2, packed and unpacked cga2 split 2: the shared
    combine on cc 10.7).  The draw picks the variant by case index among those its geometry admits (a packed cga1 pin
    needs S_q * G <= 128, an unpacked one S_q <= 128: the band the heuristics propose cga1 in -- an over-tile cga1 pin
    still BUILDS, the dense decode grid spanning several 128-row Q tiles, and is covered by the envelope cells; a split
    needs at least as many KV tiles).  Exact d128, b 1..32, S_q 1..256, S_kv
    128..8192, GQA 4 / 8 / 16 / MHA, f16 / bf16, causal / left window / no mask, padded / full, sink 1:1, Stats 1:1;
    FLOAT softmax (no fold: the shared bodies apply the scale in-kernel)."""
    engine = _cc107_engine("half")
    _require_frost_sm107(engine)

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=32, with_high_probability=[1, 8]),
        s_q_s_kv = RandomSequenceLength(s_q_min=1, s_q_max=256, s_kv_min=128, s_kv_max=8192, s_q_distribution={"s_q=random":1}),
        d_qk_d_v=RandomHiddenDimSize(d_qk_min=128, d_qk_max=128, d_v_min=128, d_v_max=128, head_dim_distribution={"d_qk=d_v":1}),
        head_count=RandomChoice({(64, 8, 8) : 2, (64, 4, 4) : 2, (32, 8, 8) : 2, (16, 16, 16) : 1, (8, 2, 2) : 1, (8, 8, 8) : 1}),
        data_type=RandomChoice({torch.float16 : 1, torch.bfloat16 : 2}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=3, left_window_only=1, no_mask=2),
        diag_align=RandomChoice({cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        is_ragged_or_padded_or_full=RandomChoice({"padded" : 1, "full" : 2}),
        with_sink_token=RandomChoice({True : 1, False : 1}),
        fwd_stats=RandomChoice({True : 1, False : 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    cfg = test.cfg
    if cfg.right_bound is None:
        cfg.diag_align = cudnn.diagonal_alignment.TOP_LEFT
    _cc107_bshd_dense_strides(cfg, rng)
    cfg.softmax_precision = cudnn.data_type.FLOAT
    group = cfg.h_q // cfg.h_k
    packable = group > 1 and 128 % group == 0
    fit_packed = cfg.s_q * group <= 128
    fit_unpacked = cfg.s_q <= 128
    kv_tiles = cfg.s_kv // 128
    splittable = not cfg.with_sink_token and not cfg.is_padding and cfg.s_kv % 128 == 0
    variants = [
        ("p1n", packable and fit_packed),
        ("p1l", packable and fit_packed),
        ("u1n", fit_unpacked),
        ("u1l", fit_unpacked),
        ("p2n", packable),
        ("p2l", packable),
        ("u2l", True),
        ("p1s2", packable and fit_packed and splittable and kv_tiles >= 2),
        ("p1s4", packable and fit_packed and splittable and kv_tiles >= 4),
        ("u1s2", fit_unpacked and splittable and kv_tiles >= 2),
        ("p2s2", packable and splittable and kv_tiles >= 2),
        ("u2s2", splittable and kv_tiles >= 2),
    ]
    admissible = [name for name, ok in variants if ok]
    name = admissible[test_no[0] % len(admissible)]
    knobs, template = _pin_knobs(cfg, name)
    print(f"@@@@ P3 explicit pin {name}: {_P3_PINS[name]} (admissible: {admissible})")
    test.showConfig(test_no, request)  # the printed config carries plan_pin: a --repro replay pins the same plan

    with _must_run(request):
        _exec_sdpa_on_frost(cfg, request, cudnn_handle, engine=engine, knobs=knobs, template=template)


_P3_ISSUE_SHAPES = {
    "b128_64x8_q8_kv2056": dict(b=128, h_q=64, h_kv=8, s_q=8, s_kv=2056),
    "b128_64x4_q4_kv2052": dict(b=128, h_q=64, h_kv=4, s_q=4, s_kv=2052),
    "b1_64x4_q512_kv512": dict(b=1, h_q=64, h_kv=4, s_q=512, s_kv=512),
}
_P3_SINK_VERIFY_CASES = (
    [("b128_64x8_q8_kv2056", plan, False) for plan in ("default", "p1n", "p1l", "u1n", "p2n", "u2n")]
    + [("b128_64x8_q8_kv2056", plan, True) for plan in ("default", "p1n")]
    + [("b128_64x4_q4_kv2052", plan, False) for plan in ("default", "p1n", "p1l", "u1n", "p2n", "u2n")]
    + [("b1_64x4_q512_kv512", plan, False) for plan in ("default", "u2l", "p2l")]
)


@_cc107_only
@pytest.mark.L0
@pytest.mark.parametrize("shape,plan,stats", _P3_SINK_VERIFY_CASES, ids=lambda x: x if isinstance(x, str) else ("stats" if x else "nostats"))
def test_sdpa_fwd_cc107_sink_verify_pinned_L0(env_info, request, cudnn_handle, shape, plan, stats):
    """The issue #1472 cells (bf16, dense BSHD, bottom-right causal, sinks linspace(7, 10, H_q)) on the cc 10.7 half
    row.  ``default``: the default walk's tile-fit contract -- the two B128 verify shapes (64 / 128 live rows per packed
    KV head) are served on the shared decode tile (TILE_CGA_M=1) and the row OFFERS both the packed and the unpacked cga1
    set (admission, not rank); the B1 Q512 prefill-shaped cell keeps cga2 and offers both packings there.  The other
    plans are EXPLICIT pins of every class the row admits on the shape: decode tile packed NATURAL / LPT and unpacked,
    PackGQA at cga2 on the shared prefill body, the unpacked cga2 Rubin body; the Stats twin runs the first shape's
    default and packed decode-tile plans with the LSE checked too."""
    engine = _cc107_engine("half")
    _require_frost_sm107(engine)
    geo = _P3_ISSUE_SHAPES[shape]
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = _p3_dense_cfg(**geo, stats=stats)
    pinned = _pin_knobs(test.cfg, plan) if plan != "default" else None
    test.showConfig((request.node.name, 1), request)
    sinks = _issue_sinks(geo["h_q"])

    with _must_run(request):
        if pinned is None:
            hook = _record_cc107_half_plans()
            if geo["s_q"] * (geo["h_q"] // geo["h_kv"]) <= 128:
                _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, engine=engine, cga=1, template="decode_d128_f16", plan_hook=hook, tensor_initializer=sinks)
                assert {(1, 1, 1), (0, 1, 1)} <= hook.offered, hook.offered
            else:
                _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, engine=engine, plan_hook=hook, tensor_initializer=sinks)
                assert {(0, 2, 1), (1, 2, 1)} <= hook.offered, hook.offered
        else:
            knobs, template = pinned
            _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, engine=engine, knobs=knobs, template=template, tensor_initializer=sinks)


_P3_KEYLESS_CASES = {
    "g4_sink_default": dict(h_q=4, h_kv=1, sink=None, seq_len_q=[4, 4]),
    "g8_sink_minus120": dict(h_q=8, h_kv=1, sink=-120.0, seq_len_q=[4, 4]),
    "g16_sink_plus3": dict(h_q=16, h_kv=1, sink=3.0, seq_len_q=[4, 4]),
    "mha_sink_minus5": dict(h_q=1, h_kv=1, sink=-5.0, seq_len_q=[4, 4]),
    "g4_padded_trim": dict(h_q=4, h_kv=1, sink=None, seq_len_q=[2, 4]),
}


@_cc107_only
@pytest.mark.L0
@pytest.mark.parametrize("case", sorted(_P3_KEYLESS_CASES))
def test_sdpa_fwd_cc107_decode_tile_sink_keyless_rows_L0(env_info, request, cudnn_handle, case):
    """The keyless-row sink contract on the shared decode tile, cc 10.7 (the SM100 dense MTP geometry above): bf16,
    dense padded KV (declared 128), d128, s_q=4 under bottom-right causal with right_bound=0, one batch holding a single
    live key -- three of its four rows have no key, so the sink is their whole mass and O must be 0 with LSE = sink --
    and one with all 128 keys; Stats on.  Groups 4 / 8 / 16 pack on the tile, MHA rides it unpacked; the -120 sink that
    once underflowed the fold (exp(sink - max) -> 0 in fp32), +3 and -5 pin the magnitude independence; the padded-Q
    trim keeps precedence over the sink (trimmed rows O = 0 / LSE = -inf).  The fp32 reference seeds keyless rows as
    m = sink, l = 1."""
    engine = _cc107_engine("half")
    _require_frost_sm107(engine)
    c = _P3_KEYLESS_CASES[case]
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = _p3_dense_cfg(b=2, h_q=c["h_q"], h_kv=c["h_kv"], s_q=4, s_kv=128, stats=True, seq_len_q=c["seq_len_q"], seq_len_kv=[1, 128], seed=1094)
    test.showConfig((request.node.name, 1), request)
    init = _const_sink(c["sink"]) if c["sink"] is not None else None

    with _must_run(request):
        _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, engine=engine, cga=1, template="decode_d128_f16", tensor_initializer=init)


_P3_ENVELOPE_CASES = {
    # GPT-OSS uses the native D64 single-Q body on SM107; pin its unpacked cga1 plan.
    "gpt_oss_d64_sink_swa": dict(cfg=dict(b=4, h_q=64, h_kv=8, s_q=4, s_kv=4096, d=64, left_bound=128, stats=True, seq_len_q=[4] * 4, seq_len_kv=[4096, 4095, 129, 1]), pin="u1n", cga=None, knobs=None, template="decode_d128_f16"),
    "mha_q8_sink": dict(cfg=dict(b=8, h_q=8, h_kv=8, s_q=8, s_kv=2048), pin=None, cga=1, knobs=dict(pack_gqa=False), template="decode_d128_f16"),
    "fp16_b64_q8_kv8192": dict(cfg=dict(b=64, h_q=64, h_kv=8, s_q=8, s_kv=8192, dtype=torch.float16), pin=None, cga=1, knobs=None, template="decode_d128_f16"),
    "mha_decode_small": dict(cfg=dict(b=1, h_q=4, h_kv=4, s_q=1, s_kv=128, causal=False, stats=True), pin=None, cga=1, knobs=None, template="decode_d128_f16"),
    "packed_cga2_small": dict(cfg=dict(b=1, h_q=8, h_kv=2, s_q=64, s_kv=256), pin="p2n", cga=None, knobs=None, template=None),
    # over-tile cga1 pins (issue #1472's B1 64/4 Q512 cell): the dense decode grid spans several 128-row Q tiles, unpacked
    # (4 tiles per head) and packed (64 tiles per KV head) -- the heuristics propose cga1 only inside the tile-fit band
    "over_tile_cga1_unpacked_q512": dict(cfg=dict(b=1, h_q=64, h_kv=4, s_q=512, s_kv=512), pin="u1n", cga=None, knobs=None, template=None),
    "over_tile_cga1_packed_q512": dict(cfg=dict(b=1, h_q=64, h_kv=4, s_q=512, s_kv=512), pin="p1n", cga=None, knobs=None, template=None),
    # Logical head envelopes must also reach a concrete owner after the split.
    "head_d24": dict(cfg=dict(b=2, h_q=4, h_kv=4, s_q=8, s_kv=256, d=24), pin=None, cga=None, knobs=None, template=None),
    "head_d80": dict(cfg=dict(b=2, h_q=4, h_kv=4, s_q=8, s_kv=256, d=80), pin=None, cga=None, knobs=None, template=None),
    "head_d176": dict(cfg=dict(b=2, h_q=4, h_kv=4, s_q=8, s_kv=256, d=176), pin=None, cga=None, knobs=None, template=None),
    "head_d384": dict(cfg=dict(b=2, h_q=4, h_kv=4, s_q=8, s_kv=256, d=384), pin=None, cga=None, knobs=None, template=None),
}


@_cc107_only
@pytest.mark.L0
@pytest.mark.parametrize("case", sorted(_P3_ENVELOPE_CASES))
def test_sdpa_fwd_cc107_decode_tile_envelope_pinned_L0(env_info, request, cudnn_handle, case):
    """Dense attention boundary cases on cc 10.7 (issue #1472): GPT-OSS d64 with a left window, sinks, mixed cache
    lengths and Stats on its native tile; MHA (8/8, S_q 8) on the unpacked decode tile; fp16 B64 over an 8k cache;
    the smallest decode graph with Stats and no mask (SMOKE); the smallest PackGQA pin at cga2 on the shared prefill
    body (8/2, S_q 64: 256 rows per unit, past the tile; SMOKE); and two over-tile cga1 pins (B1 64/4 Q512, unpacked and
    packed: a decode grid of several Q tiles per unit, which an explicit pin reaches and the heuristics never propose).
    Pins go through ExecConfig.plan_pin (strict; replayed by --repro)."""
    engine = _cc107_engine("half")
    _require_frost_sm107(engine)
    c = _P3_ENVELOPE_CASES[case]
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = _p3_dense_cfg(**c["cfg"])
    knobs, template = _pin_knobs(test.cfg, c["pin"]) if c["pin"] else (c["knobs"], c["template"])
    template = c["template"] or template
    test.showConfig((request.node.name, 1), request)

    with _must_run(request):
        _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, engine=engine, cga=c["cga"], template=template, knobs=knobs)


_P3_SPLIT_SHAPES = {
    "b1_64x8_q1_kv16384": dict(b=1, h_q=64, h_kv=8, s_q=1, s_kv=16384),
    "b4_64x8_q8_kv32768": dict(b=4, h_q=64, h_kv=8, s_q=8, s_kv=32768),
    "b1_64x8_q32_kv16384": dict(b=1, h_q=64, h_kv=8, s_q=32, s_kv=16384),  # 32 x 8 = 256 packed rows: past the tile
}
_P3_SPLIT_CASES = [
    ("b1_64x8_q1_kv16384", "p1s2"),
    ("b1_64x8_q1_kv16384", "p1s4"),
    ("b1_64x8_q1_kv16384", "u1s2"),
    ("b1_64x8_q1_kv16384", "default"),
    ("b4_64x8_q8_kv32768", "p1s4"),
    ("b4_64x8_q8_kv32768", "default"),
    ("b1_64x8_q32_kv16384", "p2s2"),
    ("b1_64x8_q32_kv16384", "default"),
]


@_cc107_only
@pytest.mark.L0
@pytest.mark.parametrize("shape,plan", _P3_SPLIT_CASES, ids=lambda x: x)
def test_sdpa_fwd_cc107_sink_free_decode_split_pins_L0(env_info, request, cudnn_handle, shape, plan):
    """Sink-free small-batch long-KV decode on cc 10.7 (bf16, dense, bottom-right causal, Stats on): the row admits a
    split on BOTH shared bodies -- packed cga1 split 2 / 4 and unpacked cga1 split 2 on the decode tile, packed cga2
    split 2 on the shared prefill body (the adapter's cc 10.7 split + PackGQA clause is lifted for the shared dense legs:
    a heuristic-listed packed split must build, honored-or-never-listed) -- each pinned explicitly and checked against
    the fp32 reference incl. the recombined LSE (Rule S4: natural-log partials).  ``default`` asserts routing only (the
    split count is the wave model's choice, not a contract)."""
    engine = _cc107_engine("half")
    _require_frost_sm107(engine)
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = _p3_dense_cfg(**_P3_SPLIT_SHAPES[shape], sink=False, stats=True)
    pinned = _pin_knobs(test.cfg, plan) if plan != "default" else None
    test.showConfig((request.node.name, 1), request)

    with _must_run(request):
        if pinned is None:
            _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, engine=engine)
        else:
            knobs, template = pinned
            _exec_sdpa_on_frost(test.cfg, request, cudnn_handle, engine=engine, knobs=knobs, template=template)


@_cc107_only
@pytest.mark.L0
@pytest.mark.parametrize("shape", ["b128_64x8_q8_kv2056", "b4_32x8_q4_kv1024"], ids=lambda x: x)
def test_sdpa_fwd_cc107_sink_split_pins_L0(request, cudnn_handle, shape):
    """The existing sink decode proposals remain legal and an explicit split folds the sink once."""
    engine = _cc107_engine("half")
    _require_frost_sm107(engine)
    b, h_q, h_kv, s_q, s_kv = dict(b128_64x8_q8_kv2056=(128, 64, 8, 8, 2056), b4_32x8_q4_kv1024=(4, 32, 8, 4, 1024))[shape]
    d, kt = 128, cudnn.knob_type
    torch.manual_seed(1472)
    q, k, v = [torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16).transpose(1, 2) for h, s in ((h_q, s_q), (h_kv, s_kv), (h_kv, s_kv))]
    o = torch.empty(b, s_q, h_q, d, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    sink = torch.linspace(7.0, 10.0, h_q, device="cuda", dtype=torch.float32).reshape(1, h_q, 1, 1)
    cudnn.set_stream(handle=cudnn_handle, stream=torch.cuda.current_stream().cuda_stream)

    def build():
        g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT, handle=cudnn_handle)
        q_t, k_t, v_t, s_t = [g.tensor_like(x) for x in (q, k, v, sink)]
        o_t, _ = g.sdpa(q=q_t, k=k_t, v=v_t, attn_scale=d ** -0.5, generate_stats=False, use_causal_mask_bottom_right=True, sink_token=s_t)
        o_t.set_output(True).set_dim(list(o.shape)).set_stride(list(o.stride())).set_data_type(cudnn.data_type.BFLOAT16)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        return g, {q_t: q, k_t: k, v_t: v, s_t: sink, o_t: o}

    offered = _cc107_half_plan_sets(build()[0])
    assert {(1, 1, 1), (0, 1, 1)} <= offered, offered
    g, bindings = build()
    from sdpa.fp16 import _sm107_half_plan_record
    engine_id, public = _sm107_half_plan_record(g, {kt.PACK_GQA: 1, kt.TILE_CGA_M: 1, kt.SPLIT_KV: 2, kt.SCHED_POLICY: 0, kt.TILE_M: 128, kt.TILE_N: 128})
    g.create_execution_plan(engine_id, public)
    g.select_plan(g.get_execution_plan_count() - 1)
    g.check_support()
    g.build_plans()
    workspace = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    g.execute(bindings, workspace, handle=cudnn_handle)
    torch.cuda.synchronize()
    mask = torch.arange(s_kv, device="cuda")[None, :] > torch.arange(s_q, device="cuda")[:, None] + s_kv - s_q
    for batch in range(b):
        keys = k[batch].double().repeat_interleave(h_q // h_kv, 0)
        values = v[batch].double().repeat_interleave(h_q // h_kv, 0)
        scores = (q[batch].double() @ keys.transpose(-1, -2)) * d ** -0.5
        scores.masked_fill_(mask, -torch.inf)
        scores = torch.cat([scores, sink.double().reshape(h_q, 1, 1).expand(h_q, s_q, 1)], dim=-1)
        ref = scores.softmax(-1)[..., :-1] @ values
        torch.testing.assert_close(o[batch].double(), ref, atol=4e-3, rtol=4e-3)


_P3_PAGED_SINK_KV = [2056, 2048, 1025, 513, 300, 129, 128, 16, 15, 1, 0, 1536, 777, 255, 33, 4, 2047, 64, 17, 1024, 2000, 511, 96, 7]


@_cc107_only
@pytest.mark.L0
@pytest.mark.parametrize("plan", ["default", "p2n", "u2n", "p1n", "u1n"], ids=lambda x: x)
@pytest.mark.parametrize("page", [16, 128], ids=lambda p: f"page{p}")
def test_sdpa_fwd_cc107_paged_thd_sink_plans_L0(env_info, request, cudnn_handle, page, plan):
    """The paged serving contract (cc 10.7 paged THD queries with an attention sink) under P3's plan pins: the vLLM
    verify shape (bf16, HND page pools, 64/8 d128, B24 with 1 / 4 / 8 tokens per request, mixed caches up to 2056 keys
    incl. 0 / 1 / 15 / 16 / 129, bottom-right causal, sinks linspace(7, 10, H_q), Stats).  ``default`` asserts routing
    and ADMISSION (the packed set at the two-slab cga1 width -- the serving plan the paged table measured for 192 units,
    with or without the sink -- and an unpacked runner are offered, none splits -- the sink); the pins run every class
    the row admits there: PackGQA / unpacked at cga2 and at cga1 (the two-slab paged prefill body,
    supports_paged_prefill_cga1), all on the shared prefill body (template prefill_d128_f16 -- the decode tile has no THD
    leg).  RED while the row declines paged KV with a sink ("Rubin paged KV requires THD without an attention sink")."""
    engine = _cc107_engine("half")
    _require_frost_sm107(engine)
    cfg = ExecConfig(
        data_type=torch.bfloat16,
        rng_data_seed=1472,
        rng_geom_seed=1472,
        is_alibi=False,
        is_infer=True,
        is_paged=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=True,
        is_cu_seq_len=False,
        is_ragged=True,
        is_dropout=False,
        is_determin=False,
        batches=24,
        d_qk=128,
        d_v=128,
        s_q=8,
        s_kv=2056,
        h_q=64,
        h_k=8,
        h_v=8,
        block_size=page,
        diag_align=cudnn.diagonal_alignment.BOTTOM_RIGHT,
        left_bound=None,
        right_bound=0,
        seq_len_q=[1] * 8 + [4] * 8 + [8] * 8,
        seq_len_kv=list(_P3_PAGED_SINK_KV),
        with_sink_token=True,
        softmax_precision=cudnn.data_type.FLOAT,
        fwd_stats=True,
    )
    cfg.fill_derived_fields()
    pinned = _pin_knobs(cfg, plan) if plan != "default" else None
    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    test.cfg = cfg
    test.showConfig((request.node.name, 1), request)
    sinks = _issue_sinks(64)

    with _must_run(request):
        if pinned is None:
            hook = _record_cc107_half_plans()
            _exec_sdpa_on_frost(cfg, request, cudnn_handle, engine=engine, template="prefill_d128_f16", plan_hook=hook, tensor_initializer=sinks)
            assert (1, 1, 1) in hook.offered and any(pack == 0 for pack, _, _ in hook.offered), hook.offered
            assert all(split == 1 for _, _, split in hook.offered), hook.offered
        else:
            knobs, _ = pinned
            _exec_sdpa_on_frost(cfg, request, cudnn_handle, engine=engine, knobs=knobs, template="prefill_d128_f16", tensor_initializer=sinks)


# ---- P1: SM107 MXFP8 default provider (graph.sdpa_mxfp8 through the common Graph API, no opt-in flag) ----
# The cc 10.7 MXFP8 row (sdpa_fwd_prefill_sm107_mxfp8) is a DEFAULT manifest candidate that leads the backend on exact
# cc 10.7 (sdpa/fwd/placement.py): a supported dense BSHD MXFP8 graph selects it through the ordinary [A, FALLBACK] walk
# with CUDNN_FRONTEND_ENABLE_FROST_ENGINES deleted and no softmax lever (so the cuDNN backend is planned and ranked behind
# it); explicit diagnostic selection keeps working both ways on that same plan list; the contracts the row does not serve
# decline with a typed error naming the row's reason and the backend's, and nothing is coerced on the way.


def _require_frost_sm107_default(engine):
    """The default-walk contract gate of the pin / decline tests: ``engine`` must be offered WITHOUT
    CUDNN_FRONTEND_ENABLE_FROST_ENGINES (a manifest default slot).  Device and DSL gates skip as usual
    (_require_frost_sm107); a missing default offer on a cc 10.7 device with the DSL is the regression these tests
    exist for, so it FAILS."""
    _require_frost_sm107(engine)
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
        offered = _frost_engines_enabled(engine)
    assert offered, (
        f"{engine} must be a default manifest candidate (engines/manifest.py: EngineSlot without opt_in); "
        f"it is offered only with CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1"
    )


def _exec_mxfp8_default_walk(cfg, request, cudnn_handle):
    """The DEFAULT plan walk of one cc 10.7 MXFP8 case: CUDNN_FRONTEND_ENABLE_FROST_ENGINES DELETED (placement.py ranks,
    the backend is planned like any caller's graph) and no softmax lever, so the row must win the walk, not just serve
    under the flag.  Strict: every draw is inside the row's declared domain, so a harness waive fails."""
    assert cfg.softmax_precision is None and not cfg.attn_scale_prefolded, "the default walk draws no lever"
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
        mp.delenv("CUDNN_UNFUSE_FMA", raising=False)
        mp.setenv("CUDNN_RESCALE_THRESHOLD", str(cfg.rescale_threshold))
        _exec_sdpa_mxfp8_expect_frost(cfg, request, cudnn_handle, strict=True, engine=_cc107_engine("mxfp8"))


@_cc107_sweep(192, 10711)
@pytest.mark.L0
def test_sdpa_mxfp8_fwd_default_walk_cc107_L0(env_info, test_no, request, cudnn_handle):
    """P1: a supported cc 10.7 MXFP8 graph selects the FROST row through the COMMON Graph API -- the opt-in flag
    deleted, no softmax lever (the cuDNN backend IS consulted and ranked), the default [A, FALLBACK] walk.
    test_sdpa_mxfp8_fwd_cc107_L0's draw with its own seed: four exact flavors, FULL, BSHD, e4m3 / e5m2 in, f16 / bf16
    out, every mask, sink on e4m3, Stats on / off, block-scaled O on d128 (admitted flag-less because the harness fold
    follows the manifest), s_q == 1 drawn (the backend planning-crash domain: below the fixed backend the frontend
    records a decline instead of asking, sdpa/fwd/backend_guard.py).  Every case must be served by the row on the f32
    softmax arm.  RED before the flip: the backend serves every BSHD draw and the s_q == 1 cells without a sink take the
    xdist worker down."""
    engine = _cc107_engine("mxfp8")
    _require_frost_sm107_default(engine)  # a manifest regression back to opt-in reads as ONE named failure, not a routing tally

    test = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)

    geom_seed = abs(hash(test_no))
    data_seed = test_no[2]

    rng = random.Random(geom_seed)

    with RandomizationContext(
        batches=RandomBatchSize(min=1, max=4),
        s_q_s_kv=RandomSequenceLength(s_q_min=1, s_q_max=8192, s_kv_min=1, s_kv_max=8192, s_q_distribution={"s_q=1": 2, "s_q=s_kv": 5, "s_q=random": 2}),
        d_qk_d_v=_CC107_FLAVORS,
        head_count=RandomHeadGenerator(min=1, max=8, head_group_options=(1, 4, 1)),
        data_type=RandomChoice({torch.float8_e4m3fn: 3, torch.float8_e5m2: 1}),
        output_type=RandomChoice({torch.float16: 2, torch.bfloat16: 1}),
        with_sliding_mask=SlidingWindowMaskGenerator(causal=10, left_window_only=5, right_window_only=5, band_around_diag=10, no_mask=10),
        diag_align=RandomChoice({cudnn.diagonal_alignment.TOP_LEFT : 1, cudnn.diagonal_alignment.BOTTOM_RIGHT : 1}),
        # full-only: sdpa_mxfp8 has no dense seq-len arguments (see test_sdpa_mxfp8_fwd_L0).
        is_ragged_or_padded_or_full=RandomChoice({"full": 1}),
        with_sink_token=RandomChoice({True : 1, False : 2}),
        o_block_scale=RandomChoice({0: 6, 16: 1, 32: 1}),
        fwd_stats=RandomChoice({True : 1, False : 1}),
    ) as randomization_ctx:
        test.cfg = randomization_ctx(rng, data_seed, geom_seed)

    test.cfg.is_mxfp8 = True
    # The e5m2 + sink one-code edge, as the lever sweep: keep the sink on e4m3 draws.
    if test.cfg.data_type == torch.float8_e5m2:
        test.cfg.with_sink_token = False
    # The row's layout; a BHSD declaration is backend territory (Rule 2: no hidden layout copy).
    test.cfg.bshd_layout = True
    # The FROST rows decline unfuse_fma and bake the 4-binade lazy-rescale threshold.
    test.cfg.with_unfuse_fma = False
    test.cfg.rescale_threshold = 4.0
    # No lever on purpose (softmax_precision unset, attn_scale_prefolded False): the backend is planned and ranked.
    test.showConfig(test_no, request)

    if request.node.name in test.blocked_tests:
        pytest.skip(f"blocked test: {request.node.name}")
    _exec_mxfp8_default_walk(test.cfg, request, cudnn_handle)
    if not request.config.option.dryrun:
        expected = _expected_softmax_arms(test.cfg, (None, False), "mxfp8")
        assert frost_routing.LAST_ARMS == expected, f"default walk compiled {frost_routing.LAST_ARMS!r}, expected {expected!r}"


# Explicit diagnostic selection on the default (flag-less) plan list: two dense BSHD graphs the before-probe measured with
# backend plans present (d128 causal + sink, d256 dense), fwd_stats=False so the graphs equal the measured contracts; four
# pins each.  ``backend_builds``: whether the backend can BUILD the plan it offers for the graph on the measured backends
# (cuDNN 9.26.0.51 and 9.27.0.28 on cc 10.7): d128 causal + sink runs on eng16; the d256 MXFP8 plans (eng16 / eng3) are
# offered but fail to build (NVRTC: CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED), so a backend pin there must surface
# the backend's own typed decline through the strict pin -- and never run the row.  A backend that builds them is accepted
# too (the pin then runs against the reference like the d128 graph's).  A backend that declines the d256 graph at support
# check lists no plan for it: that empty backend list is accepted only as the backend's shape decline
# (``_p1_backend_shape_decline``), and a backend pin must then surface the decline the graph recorded for it
# (``pygraph._backend_declined``).  Any other empty backend list -- on a graph the backend serves, without a typed decline
# on record, or declined for another reason -- fails every pin.
_P1_PIN_GRAPHS = {
    "d128_causal_sink": dict(d=128, s=1024, b=2, h_q=8, h_kv=2, causal=True, sink=True, backend_builds=True),
    "d256_dense": dict(d=256, s=1024, b=2, h_q=8, h_kv=2, causal=False, sink=False, backend_builds=False),
}
# The measured per-plan signature of the backend's d256 / d512 build failure (the strict pin re-raises the plan's own
# text) and the walk-exhaustion header a barred walk raises when every backend entry failed to build.
_P1_BACKEND_BUILD_FAILURE = ("COMPILATION_FAILED", "no plan in the list could be built")
# The backend's support-check decline of a head dim its MXFP8 kernels do not cover: the status and the parameter it names.
_P1_BACKEND_SHAPE_DECLINE = ("NOT_SUPPORTED_SHAPE", "d_qk")
_P1_PINS = ("backend_first", "frost_by_name", "frost_replay", "deselect_frost")
_P1_PIN_CELLS = [(g, p) for g in _P1_PIN_GRAPHS for p in _P1_PINS]


def _p1_pin_cfg(graph_case):
    c = _P1_PIN_GRAPHS[graph_case]
    cfg = ExecConfig(
        data_type=torch.float8_e4m3fn,
        output_type=torch.bfloat16,
        rng_data_seed=10712,
        rng_geom_seed=10712,
        is_alibi=False,
        is_infer=True,
        is_paged=False,
        is_mxfp8=True,
        is_bias=False,
        is_block_mask=False,
        is_padding=False,
        is_ragged=False,
        is_dropout=False,
        is_determin=False,
        batches=c["b"],
        d_qk=c["d"],
        d_v=c["d"],
        s_q=c["s"],
        s_kv=c["s"],
        h_q=c["h_q"],
        h_k=c["h_kv"],
        h_v=c["h_kv"],
        diag_align=cudnn.diagonal_alignment.TOP_LEFT,
        right_bound=0 if c["causal"] else None,
        with_sink_token=c["sink"],
        rescale_threshold=4.0,
        fwd_stats=False,
        bshd_layout=True,
    )
    cfg.fill_derived_fields()
    return cfg


def _p1_is_backend_plan(g, i):
    """Whether plan ``i`` of the ranked list is the backend's (a native engine id, or the delegating backend_heuristics
    entry, which has no (engine_id, knobs) record)."""
    from cudnn.engines.engine_ids import is_backend_engine
    try:
        return is_backend_engine(g.get_engine_and_knobs_at_index(i)[0])
    except NotImplementedError:
        return True


def _p1_backend_shape_decline(graph_case):
    """Whether the backend's first heuristic mode declines the graph for its head dim.  Asked of a second declaration of
    the graph planned with that mode alone: a graph planned with several modes records only its last mode's error, which
    does not name the shape."""
    c = _P1_PIN_GRAPHS[graph_case]
    g, _ = _p1_mxfp8_graph(
        b=c["b"], hq=c["h_q"], hk=c["h_kv"], sq=c["s"], skv=c["s"], d=c["d"], dv=c["d"], stats=False, sink=c["sink"], causal="tl" if c["causal"] else None
    )
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    declined = g._backend_declined
    return isinstance(declined, cudnn.cudnnGraphNotSupportedError) and all(t in str(declined) for t in _P1_BACKEND_SHAPE_DECLINE)


def _p1_plan_pin(pin, frost, graph_case):
    """A ``plan_pin`` for exec_sdpa_mxfp8: applied to the dense forward graph between create_execution_plans and
    check_support (every failure through pytest.fail -- see exec_sdpa_mxfp8).  For the caller to tell a backend pin's
    failures apart: ``apply.backend_listed``, whether the list held a backend plan, and ``apply.backend_declined``, the
    decline the graph recorded for an empty backend list that was accepted as the backend's shape decline (None
    otherwise)."""
    from cudnn.engines.manifest import MANIFEST

    frost_id = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()[frost]
    backend_builds = _P1_PIN_GRAPHS[graph_case]["backend_builds"]

    def apply(g):
        names = [g.get_plan_name_at_index(i) for i in range(g.get_execution_plan_count())]
        fi = [i for i, n in enumerate(names) if n == frost or n.startswith(frost + "[")]
        bi = [i for i in range(len(names)) if _p1_is_backend_plan(g, i)]
        if not fi:
            pytest.fail(f"the default (flag-less) plan list has no {frost} plan: {names}", pytrace=False)
        apply.backend_listed = bool(bi)
        if not bi:
            # Normal only as the backend's shape decline of a graph it cannot serve: a typed decline on record here, and
            # the head-dim diagnostic from the backend's first heuristic mode.  The FROST pins then run the row and
            # deselect_frost bars it, so the walk raises the recorded decline; backend_first has no plan to select.
            declined = g._backend_declined
            typed = isinstance(declined, cudnn.cudnnGraphNotSupportedError)
            if backend_builds or not typed or not _p1_backend_shape_decline(graph_case):
                pytest.fail(
                    f"the default plan list has no backend plan to pin (cuDNN {cudnn.backend_version_string()}, backend_builds={backend_builds}, "
                    f"recorded backend decline: {declined!r}): {names}",
                    pytrace=False,
                )
            apply.backend_declined = declined
            if pin == "backend_first":
                pytest.fail(f"no backend plan to pin, the backend declined the graph: {declined}", pytrace=False)
        if pin == "backend_first":
            g.select_plan(bi[0])
        elif pin == "frost_by_name":
            g.select_plan(fi[0])
        elif pin == "frost_replay":
            engine_id, knobs = g.get_engine_and_knobs_at_index(fi[0])
            if engine_id != frost_id or not knobs:
                pytest.fail(f"unexpected replay record for the row: {(engine_id, knobs)}", pytrace=False)
            g.create_execution_plan(engine_id, knobs)  # appends; resolves WITHOUT the flag once the slot is a default one
            g.select_plan(g.get_execution_plan_count() - 1)
        else:
            g.deselect_engines([frost])

    apply.backend_listed, apply.backend_declined = False, None
    return apply


@_cc107_only
@pytest.mark.L0
@pytest.mark.parametrize("graph_case,pin", _P1_PIN_CELLS, ids=[f"{g}-{p}" for g, p in _P1_PIN_CELLS])
def test_sdpa_mxfp8_cc107_explicit_plan_pins_L0(env_info, graph_case, pin, request, cudnn_handle):
    """Explicit diagnostic selection on the default (flag-less) plan list of a dense BSHD cc 10.7 MXFP8 graph: the
    first backend plan pinned by engine id (select_plan, strict), the FROST row pinned by plan name, the row's
    (engine_id, knobs) record replayed through create_execution_plan, and the row barred with deselect_engines so the
    walk lands on the backend.  The harness executes every pin against the MXFP8 reference; Amax_O on a backend pin
    xfails with BACKEND_AMAX_O_ISSUE only (Rule 9: outputs and declines, never plan order).  A backend pin on a graph
    whose backend plans do not build on the measured backends (``backend_builds=False``) must surface the backend's own
    typed build failure through the strict pin / the barred walk -- or, where the backend lists no plan for the graph,
    its shape decline as the graph recorded it -- a decline, never a silent fall-through to the row."""
    cfg = _p1_pin_cfg(graph_case)
    frost = _cc107_mxfp8_owner(cfg.d_qk, cfg.d_v)
    _require_frost_sm107_default(frost)
    backend_pin = pin in ("backend_first", "deselect_frost")
    backend_builds = _P1_PIN_GRAPHS[graph_case]["backend_builds"]
    plan_pin = _p1_plan_pin(pin, frost, graph_case)
    key, native = f"frost:{frost}", "native:mxfp8-fwd"
    served = True
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
        mp.delenv("CUDNN_UNFUSE_FMA", raising=False)
        mp.setenv("CUDNN_RESCALE_THRESHOLD", "4.0")
        before = frost_routing.snapshot()
        try:
            with _must_run(request):
                exec_sdpa_mxfp8(cfg, request, cudnn_handle, plan_pin=plan_pin)
        except pytest.fail.Exception as e:
            # _must_run turned a harness WAIVED skip into a failure.  Legitimate for exactly one case: a backend pin on a
            # graph the backend cannot serve here -- the strict pin (or the walk with the row barred) surfaces the
            # backend's own typed build failure of a plan it listed, or the very decline the graph recorded for an empty
            # backend list the pin accepted as the backend's shape decline.  Everything else is the failure it is.
            declined = plan_pin.backend_declined
            build_failure = plan_pin.backend_listed and any(t in str(e) for t in _P1_BACKEND_BUILD_FAILURE)
            typed = build_failure or (declined is not None and str(declined) in str(e))
            if not (backend_pin and not backend_builds and typed):
                raise
            served = False
    after = frost_routing.snapshot()
    if pin in ("frost_by_name", "frost_replay"):
        assert after.get(key, 0) == before.get(key, 0) + 1 and frost_routing.LAST_PLAN[0] == frost, frost_routing.LAST_PLAN
    else:
        assert after.get(key, 0) == before.get(key, 0), "a backend pin must not run the row"
        if served:
            assert after.get(native, 0) == before.get(native, 0) + 1 and frost_routing.LAST_PLAN == (None, None), frost_routing.LAST_PLAN
        else:
            assert after.get(native, 0) == before.get(native, 0), "a backend plan that did not build cannot have served"


@_cc107_only
@pytest.mark.L0
@pytest.mark.parametrize("pin", ("backend_first", "frost_by_name"))
@pytest.mark.parametrize("error", ("import_error", "other_decline", "build_failure_text"))
def test_sdpa_mxfp8_cc107_explicit_plan_pins_unrelated_backend_error_L0(env_info, error, pin, request, cudnn_handle, monkeypatch):
    """An empty backend list that is not the backend's shape decline of the d256 graph fails the explicit-plan test: a
    backend that cannot be lowered to, a typed decline that does not name the head dim, and one whose text reads like
    a plan's build failure although no plan was listed."""
    from cudnn._pygraph import cudnn_graph_not_supported, pygraph

    def stub(self):
        if error == "import_error":
            raise ImportError("stub backend: missing binding")
        raise cudnn_graph_not_supported("stub backend: " + ("declined" if error == "other_decline" else _P1_BACKEND_BUILD_FAILURE[0]))

    monkeypatch.setattr(pygraph, "_lower_backend_graph", stub)
    with pytest.raises(pytest.fail.Exception, match="no backend plan to pin"):
        test_sdpa_mxfp8_cc107_explicit_plan_pins_L0(env_info, "d256_dense", pin, request, cudnn_handle)


_P1_FP8_DTYPES = {"e4m3": "FP8_E4M3", "e5m2": "FP8_E5M2"}
_P1_O_DTYPES = {"bf16": "BFLOAT16", "f16": "HALF", "e4m3": "FP8_E4M3", "e5m2": "FP8_E5M2"}


def _p1_mxfp8_graph(b=2, hq=8, hk=2, sq=128, skv=2048, d=128, dv=128, page=0, bshd=True, thd=False, stats=True, sink=False, dtype_in="e4m3", o_dtype="bf16", causal=None, unaligned_k=False):
    """One graph.sdpa_mxfp8 graph declared the way test/python/sdpa/mxfp8.py declares it -- dense BSHD / BHSD, paged
    pools behind (b, 1, table, 1) block tables under a padding mask, or the THD twin (ragged offsets on Q/K/V/O/Stats,
    (b, 1, 1, 1) INT32 lengths, dense-capacity SF tensors, token-major packed Stats) -- and the dict of every tensor it
    declared.  ``dtype_in`` e4m3 / e5m2 inputs, ``o_dtype`` bf16 / f16 / e4m3 / e5m2 output, ``causal`` None / "tl" /
    "br" (a zero right band, top-left or bottom-right aligned).  For the decline cells: nothing is ever executed."""
    import math
    ceil_div = lambda a, m: -(-a // m)
    itype = getattr(cudnn.data_type, _P1_FP8_DTYPES[dtype_in])
    g = cudnn.pygraph(io_data_type=itype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    T = {}
    d_scale_pad = ceil_div(ceil_div(d, 32), 4) * 4
    dv_pad = ceil_div(dv, 128) * 128

    def sf(dims, name):
        T[name] = g.tensor(dim=dims, stride=(dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1),
                           data_type=cudnn.data_type.FP8_E8M0, reordering_type=cudnn.tensor_reordering.F8_128x4, name=name)

    def ro(name):
        T[name] = g.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64, name=name)
        return T[name]

    kw = dict(attn_scale=1.0 / math.sqrt(d), generate_stats=stats)
    if thd:
        stride_o = (sq * hq * dv, dv, hq * dv, 1)
        T["q"] = g.tensor(dim=(b, hq, sq, d), stride=(sq * hq * d, d, hq * d, 1), data_type=itype, name="q")
        T["k"] = g.tensor(dim=(b, hk, skv, d), stride=(skv * hk * d, d, hk * d, 1), data_type=itype, name="k")
        T["v"] = g.tensor(dim=(b, hk, skv, dv), stride=(skv * hk * dv, dv, hk * dv, 1), data_type=itype, name="v")
        T["q"].set_ragged_offset(ro("ro_q"))
        T["k"].set_ragged_offset(ro("ro_k"))
        T["v"].set_ragged_offset(ro("ro_v"))
        T["seq_len_q"] = g.tensor(dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_len_q")
        T["seq_len_kv"] = g.tensor(dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_len_kv")
        sf((b, hq, ceil_div(sq, 128) * 128, d_scale_pad), "sf_q")
        sf((b, hk, ceil_div(skv, 128) * 128, d_scale_pad), "sf_k")
        sf((b, hk, ceil_div(skv, 128) * 4, dv_pad), "sf_v")
        kw.update(use_padding_mask=True, seq_len_q=T["seq_len_q"], seq_len_kv=T["seq_len_kv"])
    else:
        s_q_pad = ceil_div(sq, 128) * 128
        s_kv_pad = ceil_div(skv, 128) * 128
        s_kv_scale_pad = ceil_div(ceil_div(skv, 32), 4) * 4
        b_kv, s_rows = b, skv
        if page:
            table = ceil_div(skv, page)
            b_kv, s_rows = table * b, page
            s_kv_pad = page
            s_kv_scale_pad = ceil_div(page, 32)
        q_stride = (sq * hq * d, d, hq * d, 1) if bshd else (hq * sq * d, sq * d, d, 1)
        stride_o = (sq * hq * dv, dv, hq * dv, 1) if bshd else (hq * sq * dv, sq * dv, dv, 1)
        k_stride = (skv * hk * d, d, hk * d, 1) if (bshd and not page) else (hk * s_rows * d, s_rows * d, d, 1)
        if unaligned_k:
            k_stride = (hk * s_rows * (d + 1), s_rows * (d + 1), d + 1, 1)
        v_stride = (skv * hk * dv, dv, hk * dv, 1) if (bshd and not page) else (hk * s_rows * dv, s_rows * dv, dv, 1)
        T["q"] = g.tensor(dim=(b, hq, sq, d), stride=q_stride, data_type=itype, name="q")
        T["k"] = g.tensor(dim=(b_kv, hk, s_rows, d), stride=k_stride, data_type=itype, name="k")
        T["v"] = g.tensor(dim=(b_kv, hk, s_rows, dv), stride=v_stride, data_type=itype, name="v")
        sf((b, hq, s_q_pad, d_scale_pad), "sf_q")
        sf((b_kv, hk, s_kv_pad, d_scale_pad), "sf_k")
        sf((b_kv, hk, s_kv_scale_pad, dv_pad), "sf_v")
        if page:
            T["seq_len_kv"] = g.tensor(dim=(b,), stride=(1,), data_type=cudnn.data_type.INT32, name="seq_len_kv")
            T["seq_len_q"] = g.tensor(dim=(b,), stride=(1,), data_type=cudnn.data_type.INT32, name="seq_len_q")
            T["k_table"] = g.tensor(dim=(b, 1, table, 1), stride=(table, table, 1, 1), data_type=cudnn.data_type.INT32, name="k_table")
            T["v_table"] = g.tensor(dim=(b, 1, table, 1), stride=(table, table, 1, 1), data_type=cudnn.data_type.INT32, name="v_table")
            kw.update(use_padding_mask=True, seq_len_kv=T["seq_len_kv"], seq_len_q=T["seq_len_q"],
                      paged_attention_k_table=T["k_table"], paged_attention_v_table=T["v_table"], paged_attention_max_seq_len_kv=skv)
    kw.update(q=T["q"], k=T["k"], v=T["v"], descale_q=T["sf_q"], descale_k=T["sf_k"], descale_v=T["sf_v"])
    if sink:
        T["sink"] = g.tensor(dim=(1, hq, 1, 1), stride=(hq, 1, 1, 1), data_type=cudnn.data_type.FLOAT, name="sink")
        kw["sink_token"] = T["sink"]
    if causal:
        kw.update(diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT if causal == "br" else cudnn.diagonal_alignment.TOP_LEFT, diagonal_band_right_bound=0)
    o, st, amax = g.sdpa_mxfp8(**kw)
    o.set_output(True).set_dim((b, hq, sq, dv)).set_stride(stride_o).set_data_type(getattr(cudnn.data_type, _P1_O_DTYPES[o_dtype]))
    T["o"] = o
    if thd:
        o.set_ragged_offset(ro("ro_o"))
    if stats:
        st.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        if thd:
            st.set_dim((b, hq, sq, 1)).set_stride((sq * hq, 1, hq, 1))
            st.set_ragged_offset(ro("ro_stats"))
        else:
            st.set_dim((b, hq, sq, 1)).set_stride((hq * sq, sq, 1, 1))
        T["stats"] = st
    amax.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
    T["amax"] = amax
    return g, T


_P1_ROW_PAGE = "paged MXFP8 KV needs page_size to be a multiple of 128"  # the row's page-size clause (P6a): pools page in whole 128-row F8_128x4 SF atoms
_P1_ROW_EXACT = "serves exact native shapes"
_P1_ROW_LAYOUT = "k: native dense forward"
# Since #1488 the row claims THD at d256 only (thd_d_shapes): a THD graph at another head dim is declined by the generic
# THD-shape clause, which sits ahead of the row's own cc 10.7 clause in engines.mismatch.
_P1_ROW_THD_LEG = "THD (ragged) rides the packed native-tile leg on this engine"
_P1_BACKEND_PAGED = "MXFP8 SDPA over paged K/V caches is not supported by the cuDNN backend."
_P1_BACKEND_K_STRIDE = "K: stride 129 of dimension 2 times element size 1 bytes is not a multiple of the tensor's 16-byte alignment"
_P1_GUARD = "backend crashes the process while planning or building single-query MXFP8 SDPA graphs on cc 10.0 / 10.3 / 10.7"
_P1_GUARD_TAIL = "the backend is not consulted for this graph"
_P1_DECLINE_CASES = {  # id: (graph kwargs, expectation, the row's reason -- unread once the expectation is "frost")
    "paged_page64":  (dict(page=64, sq=8),                 "decline",      _P1_ROW_PAGE),  # pools page in 128-row atoms: 64 declines on the row AND the backend
    "paged_page128": (dict(page=128, sq=8),                "frost",        _P1_ROW_PAGE),  # P6a: the row serves page-128 F8_128x4 pools with dense queries
    "thd":           (dict(thd=True),                      "frost_absent", _P1_ROW_THD_LEG),  # d128 THD: the THD-shape clause (d256 only since #1488); the backend may plan it and NaNs / hangs at execute, so never executed
    "d64":           (dict(d=64, dv=64),                   "frost",        None),  # 20565's D64 flavor
    "d200":          (dict(d=200, dv=200),                 "frost_absent", _P1_ROW_EXACT),
    "sq1_bhsd":      (dict(sq=1, bshd=False, stats=False), "frost",        None),  # native layout, backend remains guarded
    "sq1_unaligned_k": (dict(sq=1, stats=False, unaligned_k=True), "guard", _P1_ROW_LAYOUT),  # both the native row and the backend (guarded or not) decline
}


@_cc107_only
@pytest.mark.L0
@pytest.mark.parametrize("case", list(_P1_DECLINE_CASES))
def test_sdpa_mxfp8_cc107_unsupported_requests_decline_L0(case, request):
    """Unsupported cc 10.7 MXFP8 requests decline with a typed error naming the row's reason (and the backend's when it
    declines too); no tensor's dtype / dims / strides and no paging is re-declared on the way; nothing is executed.
    ``decline``: planning raises with both reasons.  ``frost_absent``: the backend may legitimately claim the graph, so
    the row's absence and its reason (graph-level check_support) are asserted and nothing runs; when planning declines
    the error names the row's reason too.  ``guard``: below the fixed backend the frontend answers without consulting
    (or lowering for) the backend; at or above it the backend is asked and planning raises with both reasons, the
    backend's being the frontend's stride-alignment check on K.  ``frost``: the row serves the request (the P6a hand-off
    for paged 128 pools, one value in the table): its check_support passes, the flag-less plan list carries the row,
    nothing runs."""
    import re
    from cudnn.engines import manifest
    try:
        from cudnn.sdpa.fwd.backend_guard import SQ1_MXFP8_PLANNING_CRASH_FIXED_IN as fixed_in
    except ImportError:  # no guard module in this tree: every known backend is treated as crashing
        fixed_in = None

    kwargs, expectation, row_reason = _P1_DECLINE_CASES[case]
    frost = _cc107_mxfp8_owner(kwargs.get("d", 128), kwargs.get("dv", 128))
    _require_frost_sm107_default(frost)
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
        g, tensors = _p1_mxfp8_graph(**kwargs)
        snap = lambda: {k: (tuple(t.get_dim()), tuple(t.get_stride()), t.get_data_type()) for k, t in tensors.items()}
        before = snap()
        row = next((e for e in manifest.engines_for(g) if e.name == frost), None)
        assert row is not None, f"{frost} is not offered flag-less"
        if expectation == "frost":
            row.check_support(g)  # the row admits the graph: no NotImplementedError
            g.validate()
            g.build_operation_graph()
            g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
            names = [g.get_plan_name_at_index(i) for i in range(g.get_execution_plan_count())]
            assert any(n == frost or n.startswith(frost + "[") for n in names), names
            assert snap() == before, "planning must not re-declare any tensor"
            return
        error = None
        try:
            g.validate()
            g.build_operation_graph()
            g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        except (cudnn.cudnnGraphNotSupportedError, ValueError) as e:  # ValueError: the python validator's own rejections
            error = e
        with pytest.raises(NotImplementedError, match=re.escape(row_reason)):  # the row's typed reason, always
            row.check_support(g)
        names = [] if error is not None else [g.get_plan_name_at_index(i) for i in range(g.get_execution_plan_count())]
        assert not any(n == frost or n.startswith(frost + "[") for n in names), names
        if expectation == "decline":
            assert isinstance(error, cudnn.cudnnGraphNotSupportedError), error
            msg = str(error)
            assert row_reason in msg and _P1_BACKEND_PAGED in msg and "python engines declined:" in msg, msg
        elif expectation == "frost_absent":
            if error is not None:
                # Both sides named: the backend's own text and, through decline_reasons, the row's reason (d200 / d224:
                # the backend's head-dim validator and the row's exact-shape clause).
                assert isinstance(error, cudnn.cudnnGraphNotSupportedError) and row_reason in str(error), error
            else:
                assert names and all(_p1_is_backend_plan(g, i) for i in range(len(names))), names
        else:  # guard
            if fixed_in is None or cudnn.backend_version() < fixed_in:
                assert isinstance(error, cudnn.cudnnGraphNotSupportedError), error
                assert _P1_GUARD in str(error) and _P1_GUARD_TAIL in str(error) and row_reason in str(error), str(error)
                assert g._lowered_graph is None, "the guard must answer before any C++ lowering"
            else:
                assert isinstance(error, cudnn.cudnnGraphNotSupportedError), error
                msg = str(error)
                assert row_reason in msg and _P1_BACKEND_K_STRIDE in msg and _P1_GUARD not in msg and "python engines declined:" in msg, msg
        assert snap() == before, "a decline must not re-declare any tensor"


# The guard's version bound (sdpa/fwd/backend_guard.py: SQ1_MXFP8_PLANNING_CRASH_FIXED_IN) is a measurement; this detector
# keeps it current over the WHOLE trigger matrix the constant documents: dense / THD, Stats on / off, BSHD / BHSD, batch
# 1 / 2 / 4, KV 128 / 2048 / 4096, no mask / causal top-left / bottom-right, bf16 / f16 / e4m3 / e5m2 O, E4M3 / E5M2 inputs,
# and the d192x128 / d256 / d512 flavors the backend declines -- and over the whole backend LIFECYCLE a serving graph goes
# through: the heuristics query (create_execution_plans), then, with the FROST row barred so the backend's own plan is the
# candidate, check_support and build_plans (nothing executes).  cuDNN 9.28.0 moved the crash from the first stage to the
# last: its heuristics plan every contract, and building the backend's BHSD s_q == 1 plan killed an xdist worker on the cc
# 10.7 CI lane -- a detector that stopped at planning called it clean.  One child interpreter walks the contracts in order
# with the guard DISABLED inside it (the constant set to 0, so backend_guard() answers None), printing BEGIN / STAGE / RESULT
# lines; a crash is rc 139 / -11 of that child, never of the test runner, its stage is the last STAGE line the contract
# printed, and the walk resumes in a fresh child right after the contract that took the previous one down -- one process
# measures a clean backend, one process per crash a crashing one.  The sink contract is the control: every known backend
# plans AND builds it, which proves the probe reaches the backend's heuristics and its plan build at all.
_P1_CRASH_CONTROL = dict(sq=1, stats=False, sink=True)
_P1_CRASH_MATRIX = {
    "dense_sq1": dict(sq=1, stats=False),
    "dense_sq1_stats": dict(sq=1, stats=True),
    "thd_sq1": dict(sq=1, thd=True, stats=False),
    "thd_sq1_stats": dict(sq=1, thd=True, stats=True),
    "bhsd_sq1": dict(sq=1, bshd=False, stats=False),
    "bhsd_sq1_stats": dict(sq=1, bshd=False, stats=True),
    "b1_h1_sq1": dict(b=1, hq=1, hk=1, sq=1, stats=False),
    "b4_sq1": dict(b=4, sq=1, stats=False),
    "kv128_sq1": dict(sq=1, skv=128, stats=False),
    "kv4096_sq1": dict(sq=1, skv=4096, stats=False),
    "causal_tl_sq1": dict(sq=1, stats=False, causal="tl"),
    "causal_br_sq1": dict(sq=1, stats=False, causal="br"),
    "o_f16_sq1": dict(sq=1, stats=False, o_dtype="f16"),
    "o_e4m3_sq1": dict(sq=1, stats=False, o_dtype="e4m3"),
    "o_e5m2_sq1": dict(sq=1, stats=False, o_dtype="e5m2"),
    "e5m2_in_sq1": dict(sq=1, stats=False, dtype_in="e5m2"),
    "e5m2_in_thd_sq1": dict(sq=1, thd=True, stats=False, dtype_in="e5m2"),
    "e5m2_in_bhsd_sq1_stats": dict(sq=1, bshd=False, stats=True, dtype_in="e5m2"),
    "d192x128_sq1": dict(sq=1, d=192, dv=128, stats=False),
    "d256_sq1": dict(sq=1, d=256, dv=256, stats=False),
    "d512_sq1": dict(sq=1, d=512, dv=512, stats=False),
}
_P1_CRASH_PROBE = """
import os, sys
os.environ.pop("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", None)
sys.path[:0] = {paths!r}
import cudnn
import cudnn.sdpa.fwd.backend_guard as guard_module
guard_module.SQ1_MXFP8_PLANNING_CRASH_FIXED_IN = 0  # the guard disabled: the backend is consulted, its plan is built
import test_mhas_v2 as harness
def short(e):
    return (type(e).__name__ + ": " + str(e)[:160]).replace(chr(10), " ")
for name, kwargs in {items!r}:
    print("BEGIN", name, flush=True)
    g, _ = harness._p1_mxfp8_graph(**kwargs)
    try:
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    except Exception as e:
        print("RESULT", name, "DECLINED", short(e), flush=True)
        continue
    n = g.get_execution_plan_count()
    print("STAGE", name, "planned", n, flush=True)
    g.deselect_engines({rows!r})  # the backend's plans alone are the candidates from here on
    try:
        g.check_support()
    except Exception as e:
        print("RESULT", name, "PLANNED", n, "plans; backend plans: none supported --", short(e), flush=True)
        continue
    print("STAGE", name, "supported", flush=True)
    try:
        g.build_plans()
    except Exception as e:
        print("RESULT", name, "PLANNED", n, "plans; backend build failed --", short(e), flush=True)
        continue
    print("RESULT", name, "BUILT", n, "plans; the backend plan built", flush=True)
"""


def _p1_crash_probe(items, timeout=2400, row=None):
    """Walk the (name, kwargs) contracts in child interpreters, resuming after every crash: {name: (rc, text, stage)} where rc
    is 0 (text = the RESULT line), 139 / -11 (the child died on this contract; text = the child's last lines, stage = the
    last STAGE it printed: "plan" when none, else "support" after "planned" or "build" after "supported") or the child's
    other exit code (a probe error, neither a plan nor a crash)."""
    import subprocess

    here = os.path.dirname(os.path.abspath(__file__))
    paths = [here, os.path.dirname(os.path.dirname(here))]  # this module; test/python (the sdpa harness, frost_routing)
    results = {}
    start = 0
    while start < len(items):
        batch = items[start:]
        script = _P1_CRASH_PROBE.format(paths=paths, items=batch, rows=_mxfp8_engines_of(row or _cc107_engine("mxfp8")))
        p = subprocess.run([sys.executable, "-c", script], cwd=paths[1], capture_output=True, text=True, timeout=timeout)
        lines = [l for l in (p.stdout + p.stderr).splitlines() if l.strip() and "RuntimeWarning" not in l and "AttrBuilder" not in l]
        seen, stage = 0, "plan"
        for l in lines:
            if l.startswith("RESULT "):
                _, name, text = l.split(" ", 2)
                results[name] = (0, text, None)
                seen, stage = seen + 1, "plan"
            elif l.startswith("STAGE "):
                stage = {"planned": "support", "supported": "build"}.get(l.split()[2], stage)
        if seen == len(batch):
            break
        results[batch[seen][0]] = (p.returncode if p.returncode != 0 else 1, "\n".join(lines[-6:]), stage)
        start += seen + 1
    return results


def _p1_crash_verdict(rc, text, stage):
    """One word per contract for the measured record: crash@plan / crash@support / crash@build, built(n), planned(n; ...),
    declined(...), error(rc)."""
    if rc in (139, -11):
        return f"crash@{stage}"
    if rc == 0 and text.startswith("BUILT"):
        return f"built({text.split()[1]})"
    if rc == 0 and text.startswith("PLANNED"):
        n, _, rest = text[len("PLANNED "):].partition("; ")
        reason = rest.split(" -- ", 1)[-1].split(" for ")[0][:60]  # the backend's first clause, not its engine-config dump
        return f"planned({n.split()[0]}; {rest.split(' -- ')[0]}: {reason!r})"
    if rc == 0:
        return f"declined({text[len('DECLINED '):][:60]!r})"
    return f"error(rc {rc})"


@_cc107_only
@pytest.mark.L0
def test_sdpa_mxfp8_cc107_backend_planning_crash_guard_is_current_L0(request):
    """The backend guard's version bound is a measurement, kept current here: with the guard disabled in a child
    interpreter, the installed cuDNN backend plans, supports and builds its own plan for the whole single-query MXFP8
    trigger matrix (one child while it is clean, one more per crash).  Below the recorded fix version (or while none is
    known) at least one contract must take its child down at some stage -- a backend that gets every contract through
    planning AND building cleanly means SQ1_MXFP8_PLANNING_CRASH_FIXED_IN is stale and this test FAILS with the version to
    record (the re-measure procedure sits next to the constant).  At or above the recorded version no contract may crash,
    and the per-contract, per-stage record under "measured" in the run summary is the qualification of that record.
    cc 10.7 only; kept in the FULL tier because it is the tripwire that retires the guard."""
    if not _device_is_cc107():
        pytest.skip("the backend planning crash is a cc 10.7 measurement")
    _assert_sq1_mxfp8_crash_guard_is_current(request, _cc107_engine("mxfp8"), "cc 10.7")


@pytest.mark.L0
def test_sdpa_mxfp8_cc100_backend_planning_crash_guard_is_current_L0(request):
    """The cc 10.0 / 10.3 twin of the cc 10.7 detector: the same trigger matrix and version bound, with the SM100 MXFP8
    row barred.  There the backend's plan build segfaults in the SM100 decode emitter."""
    try:
        cc = torch.cuda.get_device_capability()
    except Exception:
        cc = None
    if cc not in ((10, 0), (10, 3)):
        pytest.skip("the cc 10.0 / 10.3 single-query MXFP8 crash measurement")
    from cudnn.sdpa.fwd.engines import engine_name

    _assert_sq1_mxfp8_crash_guard_is_current(request, engine_name(arch="sm100", mxfp8=True), f"cc {cc[0]}.{cc[1]}")


def _assert_sq1_mxfp8_crash_guard_is_current(request, row, device_label):
    from cudnn.sdpa.fwd.backend_guard import SQ1_MXFP8_PLANNING_CRASH_FIXED_IN as fixed_in

    if request.config.option.dryrun:
        pytest.skip("dry run mode")
    control = _p1_crash_probe([("sink_control", _P1_CRASH_CONTROL)], row=row)["sink_control"]
    assert control[0] == 0 and control[1].startswith("BUILT"), f"the sink control must plan and build on the backend (rc {control[0]}):\n{control[1]}"
    results = _p1_crash_probe(list(_P1_CRASH_MATRIX.items()), row=row)
    summary = {name: _p1_crash_verdict(rc, text.splitlines()[-1] if rc == 0 else text, stage) for name, (rc, text, stage) in results.items()}
    crashed = sorted(name for name, (rc, _, _) in results.items() if rc in (139, -11))
    errored = {name: text for name, (rc, text, _) in results.items() if rc not in (0, 139, -11)}
    missing = [name for name in _P1_CRASH_MATRIX if name not in results]
    assert not errored and not missing, f"probe error(s), neither a plan nor a crash: {errored}; unmeasured: {missing}; per contract: {summary}"
    version = cudnn.backend_version_string()
    # The per-contract record is the qualification of the constant: into the run's terminal summary (CI log) through
    # frost_routing.measured -- a passed test's captured stdout never reaches that log.
    frost_routing.measured(
        f"{device_label} single-query MXFP8 backend plan / support / build with the guard disabled, cuDNN {version}",
        f"sink_control={_p1_crash_verdict(*control)} " + " ".join(f"{name}={verdict}" for name, verdict in summary.items()),
    )
    if fixed_in is None or cudnn.backend_version() < fixed_in:
        assert crashed, (
            f"cuDNN {version} planned, supported and built every contract of the single-query MXFP8 trigger matrix cleanly: "
            f"SQ1_MXFP8_PLANNING_CRASH_FIXED_IN={fixed_in} is stale -- re-measure the whole matrix per sdpa/fwd/backend_guard.py "
            f"and record {cudnn.backend_version()}; per contract: {summary}"
        )
    else:
        assert not crashed, f"cuDNN {version} still crashes {crashed}: SQ1_MXFP8_PLANNING_CRASH_FIXED_IN={fixed_in} names a build that is not clean; per contract: {summary}"


@pytest.mark.skipif("not config.getoption('--repro')", reason="used with '--repro' only")
@pytest.mark.L0
@pytest.mark.L1
@pytest.mark.L2
@pytest.mark.L3
@pytest.mark.L4
def test_repro(env_info, request, cudnn_handle):
    import ast
    repro_str = request.config.getoption("--repro")
    cfg = SDPATestConfig(**env_info, implementation=cudnn.attention_implementation.AUTO)
    cfg.cfg = ExecConfig.deserialize(ast.literal_eval(repro_str))
    # A random-plan case is replayed by the pinned repro it printed once served; its draw alone does not replay.
    cfg.cfg.fuzz_plan_seed = None
    cfg.showConfig((1,1), request)

    # Set environment variables from config
    if hasattr(cfg.cfg, 'with_unfuse_fma') and cfg.cfg.with_unfuse_fma:
        os.environ["CUDNN_UNFUSE_FMA"] = "1"
    elif "CUDNN_UNFUSE_FMA" in os.environ:
        del os.environ["CUDNN_UNFUSE_FMA"]

    if hasattr(cfg.cfg, 'rescale_threshold') and cfg.cfg.rescale_threshold is not None:
        os.environ["CUDNN_RESCALE_THRESHOLD"] = str(cfg.cfg.rescale_threshold)
    elif "CUDNN_RESCALE_THRESHOLD" in os.environ:
        del os.environ["CUDNN_RESCALE_THRESHOLD"]

    # The softmax levers (softmax_precision / attn_scale_prefolded) are served by the cc 10.7 FROST rows
    # only (the fp8 row opt-in), so a repro of a lever case opts FROST in for the call (as the sweeps that
    # produced it did); a lever-free repro keeps the ambient engine selection.
    lever_case = cfg.cfg.softmax_precision is not None or bool(cfg.cfg.attn_scale_prefolded)
    # A pinned FROST engine (a served random-plan draw, or a hand pin) needs the opt-in rows offered. A heuristic-index
    # pin names a position in a list that depends on the opt-in, so it restores the recorded opt-in either way.
    pin = cfg.cfg.plan_pin if isinstance(cfg.cfg.plan_pin, dict) else {}
    lever_case = lever_case or pin.get("engine", "backend") != "backend"
    frost_opt_in = pin.get("frost") if "index" in pin else None  # a hand index pin may omit it: keep the ambient
    if frost_opt_in is None and lever_case:
        frost_opt_in = True
    try:
        with pytest.MonkeyPatch.context() as mp:
            if frost_opt_in:
                mp.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
            elif frost_opt_in is False:
                mp.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
            if cfg.cfg.is_mxfp8:
                exec_sdpa_mxfp8(cfg.cfg, request, cudnn_handle)
            elif cfg.cfg.data_type in (torch.float8_e4m3fn, torch.float8_e5m2):
                exec_sdpa_fp8(cfg.cfg, request, cudnn_handle)
            else:
                exec_sdpa(cfg.cfg, request, cudnn_handle)
    finally:
        # Clean up environment variables
        if "CUDNN_UNFUSE_FMA" in os.environ:
            del os.environ["CUDNN_UNFUSE_FMA"]
        if "CUDNN_RESCALE_THRESHOLD" in os.environ:
            del os.environ["CUDNN_RESCALE_THRESHOLD"]


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("contraction", ["qk", "pv", "dkv", "outer", "empty_batch", "empty_rows", "empty_cols", "empty_reduction"])
def test_sdpa_reference_matmul(contraction, dtype):
    """Unbatched reference GEMMs preserve layouts, GQA broadcasting and autograd."""
    import math
    from sdpa.fp16_ref import _mm, _mm_unbatched

    def values(shape):
        # Small dyadic data makes CPU FP64 an exact oracle, including under TF32.
        return ((torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape) % 17 - 8) / 8).to(device="cuda", dtype=dtype)

    def bshd(s, h, d):
        return values((2, s, h, d)).permute(0, 2, 1, 3).unflatten(1, (2, h // 2))

    if contraction == "qk":
        a, b = bshd(5, 6, 4), bshd(7, 2, 4).transpose(-1, -2)
    elif contraction == "pv":
        a, b = bshd(5, 6, 7), bshd(7, 2, 4)
    elif contraction in ("dkv", "outer"):
        s = 259 if contraction == "dkv" else 1
        a, b = bshd(s, 6, 7).transpose(-1, -2), bshd(s, 6, 4)
    else:
        batch = 0 if contraction == "empty_batch" else 2
        m = 0 if contraction == "empty_rows" else 5
        n = 0 if contraction == "empty_cols" else 7
        k = 0 if contraction == "empty_reduction" else 4
        a, b = values((batch, 2, 3, m, k)), values((batch, 2, 1, k, n))

    a.requires_grad_()
    b.requires_grad_()
    a_cpu = a.detach().cpu().double().requires_grad_()
    b_cpu = b.detach().cpu().double().requires_grad_()
    expected = torch.matmul(a_cpu, b_cpu)
    weights = values(expected.shape)
    expected_grads = torch.autograd.grad(expected, (a_cpu, b_cpu), weights.cpu().double())
    for matmul in (_mm_unbatched, _mm):
        for gradients in (False, True):
            with torch.set_grad_enabled(gradients):
                actual = matmul(a, b)
            assert actual.dtype == dtype and actual.device == a.device
            torch.testing.assert_close(actual.cpu().double(), expected, atol=0, rtol=0)
            if gradients:
                grads = torch.autograd.grad(actual, (a, b), weights)
                for grad, expected_grad in zip(grads, expected_grads):
                    torch.testing.assert_close(grad.cpu().double(), expected_grad, atol=0, rtol=0)


@pytest.mark.L0
class TestSM120EmptyQueryCompatibility:
    from sdpa.graph import test_sdpa_sm120_empty_q_compat as _compat
    test_backend_boundary = staticmethod(_compat.test_sm120_empty_query_backend_fix_boundary)
    test_cold_packed_empty = staticmethod(_compat.test_sm120_cold_packed_empty_query)
    test_default_and_capture = staticmethod(_compat.test_sm120_empty_query_default_and_changed_capture)
    test_length_transports = staticmethod(_compat.test_sm120_empty_query_length_transports)



@pytest.mark.L0
@pytest.mark.parametrize("tail", [False, True], ids=["pages", "pages_tail"])
@pytest.mark.parametrize("batch_invariant", [False, True], ids=["default", "bi"])
@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=_FP16_IDS.get)
def test_sdpa_paged_window_recycled_pages_L0(dtype, phase, batch_invariant, tail, request, cudnn_handle, monkeypatch):
    """Paged forward under a sliding window, every plan: K/V pages wholly before each request's window and dead table
    slots hold NaN (and, with tail, the unwritten rows past seq_len_kv in the last live page), and O must not change
    (masked keys get zero weight, #3194)."""
    cfg = _paged_window_cfg(dtype=dtype, d=128, phase=phase, batch_invariant=batch_invariant, tail=tail)
    _run_te_case(cfg, request, cudnn_handle, monkeypatch)


@pytest.mark.L1
@pytest.mark.parametrize("batch_invariant", [False, True], ids=["default", "bi"])
@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("d,d_v", [(64, 64), (192, 128), (192, 192), (256, 256), (512, 512)], ids=lambda d: f"d{d}")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=_FP16_IDS.get)
def test_sdpa_paged_window_recycled_pages_head_dims_L1(dtype, d, d_v, phase, batch_invariant, request, cudnn_handle, monkeypatch):
    cfg = _paged_window_cfg(dtype=dtype, d=d, d_v=d_v, phase=phase, batch_invariant=batch_invariant)
    _run_te_case(cfg, request, cudnn_handle, monkeypatch)


def _frost_fwd_engines(fmt):
    """The FROST forward rows of one quantized format (every arch: a row for another arch declines)."""
    from cudnn.engines.manifest import MANIFEST

    family = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd")
    return sorted(name for name in family.offered_ids() if ("mxfp8" in name) == (fmt == "mxfp8") and "fp8" in name)


@pytest.mark.L1
@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("d_qk,d_v", [(64, 64), (128, 128), (192, 128), (256, 256), (512, 512)], ids=lambda d: f"d{d}")
@pytest.mark.parametrize("fmt", ["fp8", "mxfp8"])
def test_sdpa_paged_window_recycled_pages_fp8_L1(fmt, d_qk, d_v, phase, request, cudnn_handle, monkeypatch):
    """FP8 / MXFP8 pools under a sliding window, every FROST row of the format pinned in turn: K/V pages wholly before each
    request's window and dead table slots hold NaN (MXFP8: NaN scales too), and O must not change (#3269)."""
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    monkeypatch.setenv("CUDNN_RESCALE_THRESHOLD", "4.0")
    lens_q, lens_kv = _WINDOW_LENS[phase]
    mx = fmt == "mxfp8"
    cfg = ExecConfig(
        data_type=torch.float8_e4m3fn, output_type=torch.bfloat16, is_mxfp8=mx, rng_geom_seed=3269, rng_data_seed=3270,
        is_alibi=False, is_infer=True, is_paged=True, is_bias=False, is_block_mask=False, is_padding=True,
        is_ragged=False, is_dropout=False, is_determin=False,
        batches=len(lens_q), d_qk=d_qk, d_v=d_v, s_q=max(lens_q), s_kv=max(lens_kv), h_q=32, h_k=8, h_v=8,
        block_size=128 if mx else 16, diag_align=cudnn.diagonal_alignment.BOTTOM_RIGHT, left_bound=128, right_bound=0,
        seq_len_q=list(lens_q), seq_len_kv=list(lens_kv), rescale_threshold=4.0,
        paged_nan_dead_pages=True, paged_nan_before_window=True,
    )
    cfg.fill_derived_fields()
    from cudnn.engines.base import decline_types

    run = exec_sdpa_mxfp8 if mx else exec_sdpa_fp8
    served, declined, wrong = [], [], []
    for name in _frost_fwd_engines(fmt):
        cfg.plan_pin = {"engine": name}
        try:
            run(cfg, request, cudnn_handle)
        except pytest.skip.Exception as e:
            declined.append(f"{name}: {str(e)[:80]}")
            continue
        except (pytest.fail.Exception, AssertionError) as e:
            # The harness wraps a strict pin's build-time decline in pytest.fail; the original rides on __context__.
            # Only a decline type is a row outside its envelope -- any other build error is a regression.
            (declined if isinstance(e.__context__, decline_types()) else wrong).append((name, str(e)[:200]))
            continue
        served.append(name)
    print(f"@@@@ every row: served={served} declined={len(declined)} wrong={wrong}")
    if wrong:
        pytest.fail(f"rows that mis-serve the graph: {wrong}", pytrace=False)
    if not served:
        pytest.skip(f"no FROST {fmt} row serves the graph: {declined[:4]}")


@pytest.mark.L1
@pytest.mark.parametrize("block_size", [1, 2, 4])
@pytest.mark.parametrize("d", [128, 256])
def test_sdpa_paged_window_recycled_pages_gather_L1(d, block_size, request, cudnn_handle, monkeypatch):
    """Batch-invariant paged decode on pages of 1 / 2 / 4 keys (the gather stage) under a sliding window, NaN in the
    pages wholly before the window."""
    cfg = _paged_window_cfg(dtype=torch.bfloat16, d=d, phase="decode", batch_invariant=True, block_size=block_size)
    _run_te_case(cfg, request, cudnn_handle, monkeypatch)
