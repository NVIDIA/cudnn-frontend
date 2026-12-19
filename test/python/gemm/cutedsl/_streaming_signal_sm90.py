# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared by the streaming signal tests of the SM90 BF16 grouped GEMM kernels: the plain and GLU forward kernels
(cooperative 128x256 and pingpong 128x192) and the dGLU (cooperative 128x256), all at cluster (2, 1), so one ``signal[]``
entry is a 256-row M tile.  Every GEMM is called through its public ``cudnn.ops`` function
(``grouped_gemm_forward``, ``grouped_gemm_glu_forward``, ``grouped_gemm_dglu_backward``) with the streaming keywords.

- "plain": A [rows, K] x B [E, N, K] -> C, D = prob * C.
- "glu": the same with a fused SwiGLU, N = 2 * FFN interleaved gate / up columns, D [rows, FFN].
- "dglu": dY [rows, K] x W2 [E, FFN, K] with the saved C [rows, 2 FFN] -> D [rows, 2 FFN] and dprob [rows]
  (``deterministic=True``: reduced from one slot per (row, N tile), so it is independent of the tile order; with
  ``use_pdl``, which rejects deterministic dprob, accumulated atomically).

The signal workspace is caller-owned: sized by ``streaming_signal_workspace_offsets`` and reset by
``reset_streaming_signal_workspace``, both kernel-free.
"""

import pytest
import torch

from gemm.cutedsl._streaming_signal import BIG_EXPERT, MANY_EXPERTS_64, ROWS_ALIGNMENT
from gemm.cutedsl._streaming_signal import make_problem as make_base_problem
from gemm.cutedsl._streaming_signal_blockscaled import ATOMIC_DPROB_TOLERANCE, cluster_cap, cu_stream, raw

HIDDEN = 512
FFN = 512
KINDS = ("plain", "glu", "dglu")
KIND_IDS = {"plain": "fprop-bf16-plain", "glu": "fprop-bf16-glu", "dglu": "bprop-bf16-dglu"}
#: schedule -> (CTA tile, pingpong).  The dGLU has the cooperative schedule only.
SCHEDULES = {"cooperative": ((128, 256), False), "pingpong": ((128, 192), True)}
KIND_SCHEDULES = [(kind, schedule) for kind in KINDS for schedule in SCHEDULES if not (kind == "dglu" and schedule == "pingpong")]

# Rows per expert.  More than 32 experts take the batch opener several lane rounds; an expert of more than 16 M tiles
# needs several batches.
ROUTINGS = {
    "uneven": [700, 0, 256, 1],
    "many_experts_64": MANY_EXPERTS_64,
    "many_experts_128_small": [(256, 300, 512, 600, 768)[i % 5] for i in range(128)],
    "big_expert": BIG_EXPERT,
}


@pytest.fixture(autouse=True)
def require_sm90():
    """Every test here: an SM90 GPU and a CuTe DSL that is new enough and targets it."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_state, cutedsl_too_old
    from cudnn.tensor_adapter import has_wgmma

    cc = torch.cuda.get_device_capability()
    if not has_wgmma(cc[0]):
        pytest.skip("an SM90 GPU is required")
    installed, version = cutedsl_state()
    if not installed or cutedsl_too_old(version):
        pytest.skip(f"the CuTe DSL is older than the library floor: {version}")
    reason = cutedsl_arch_requirement_error(cc)
    if reason is not None:
        pytest.skip(reason)


def levels(cases, l0, ids):
    """``cases`` as pytest params: L0 for those in ``l0``, L1 for the rest."""
    return [pytest.param(*case, marks=pytest.mark.L0 if case in l0 else pytest.mark.L1, id=ids(*case)) for case in cases]


def kernel_class(kind):
    if kind == "dglu":
        from cudnn.gemm.cutedsl.grouped.dglu.moe_grouped_gemm_dglu_sm90 import MoEGroupedGemmDgluBf16KernelSm90 as cls
    elif kind == "glu":
        from cudnn.gemm.cutedsl.grouped.glu.moe_grouped_gemm_glu_sm90 import MoEGroupedGemmGluBf16KernelSm90 as cls
    else:
        from cudnn.gemm.cutedsl.grouped.unfused.moe_grouped_gemm_sm90 import MoEGroupedGemmBf16KernelSm90 as cls
    return cls


def make_kernel(kind, experts, schedule="cooperative", **options):
    """A kernel object (constructor checks only; the GEMMs run through ``Gemm``), cluster (2, 1)."""
    import cutlass
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode

    tile, pingpong = SCHEDULES[schedule]
    common = dict(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=False,
        mma_tiler_mn=tile,
        cluster_shape_mn=(2, 1),
        vectorized_f32=False,
        expert_cnt=experts,
        weight_mode=MoEWeightMode.DENSE,
        use_dynamic_sched=True,
    )
    if kind == "dglu":
        assert not pingpong, "the SM90 dGLU has the cooperative schedule only"
        return kernel_class(kind)(**{**common, "act_func": "dswiglu", "deterministic": True, **options})
    extra = dict(generate_c=True, enable_bias=False, pingpong=pingpong)
    if kind == "glu":
        extra["act_func"] = "swiglu"
    return kernel_class(kind)(**{**common, **extra, **options})


def signal_options(kind, capacity, variant):
    """``variant``: "signal" (every M tile from signal[]), or "signal_layout_pdl" (also the PDL options; the forward
    kernels with the producer-written layout)."""
    options = dict(streaming_signal_capacity=capacity)
    if variant == "signal_layout_pdl":
        options.update(use_pdl=True, launch_pdl_dependents_at_entry=True)
        if kind != "dglu":
            options["device_layout"] = True
    return options


def gemm_n(kind):
    """The GEMM N: B's rows per expert."""
    return 2 * FFN if kind == "glu" else FFN


def make_problem(kind, tokens_per_expert, seed=0, rows=None):
    """Expert-major rows padded to ROWS_ALIGNMENT (padding rows hold data too); the dGLU also gets C and beta."""
    problem = make_base_problem(tokens_per_expert, gemm_n(kind), HIDDEN, seed=seed, rows=rows)
    if kind == "dglu":
        generator = torch.Generator(device="cuda").manual_seed(seed + 1000)
        experts = len(tokens_per_expert)
        # The forward's saved pre-activation (gate | up), wide enough to reach the activation's tails.
        problem["c"] = (torch.randn(problem["rows"], 2 * FFN, generator=generator, device="cuda") * 4).to(torch.bfloat16)
        problem["beta"] = torch.rand(experts, generator=generator, device="cuda") + 0.5
    problem["kind"] = kind
    return problem


def capacity_of(problem):
    return problem["rows"] // ROWS_ALIGNMENT


def valid_rows(problem):
    return int(problem["offsets"][-1].item())


def aligned_offsets(problem):
    """``padded_offsets`` for a call without ``device_layout``: a copy of the view ``layout[1:]`` (4 bytes past the
    layout's start) in its own allocation, because the functions compile ``padded_offsets`` 16-byte aligned (only
    ``device_layout`` takes the 4-byte aligned view)."""
    return problem["offsets"].clone()


class Gemm:
    """One ``cudnn.ops`` call configuration of ``kind`` and ``schedule``.  ``options`` are the streaming keywords (and any
    other keyword of the function: the rejection tests; they override the defaults); ``clusters`` caps the persistent
    grid; ``deterministic`` (the dGLU) defaults to True, and to False with ``use_pdl``, whose dprob is then accumulated
    atomically into the caller's zeroed buffer."""

    def __init__(self, kind, experts, schedule="cooperative", clusters=None, **options):
        self.kind, self.experts, self.schedule, self.clusters = kind, experts, schedule, clusters
        self.use_pdl = bool(options.get("use_pdl"))
        if kind == "dglu":
            options.setdefault("deterministic", not self.use_pdl)
            self.deterministic = options["deterministic"]
        else:
            self.deterministic = True
        self.options = options
        self.capacity = options.get("streaming_signal_capacity")
        self.device_layout = bool(options.get("device_layout"))

    @property
    def signal(self):
        return self.capacity is not None

    def offsets(self):
        """The kernel-free byte map of this configuration's signal workspace."""
        from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import streaming_signal_workspace_offsets

        return streaming_signal_workspace_offsets(streaming_signal_capacity=self.capacity, num_experts=self.experts)

    def new_workspace(self):
        """A zeroed caller-owned signal workspace, or None without the input signal."""
        return torch.zeros(self.offsets()["total_bytes"], device="cuda", dtype=torch.uint8) if self.signal else None

    def reset(self, workspace, all_complete=False):
        """The input signal's reset: claim counter and scheduler state 0, every M tile not ready (or ready)."""
        from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import reset_streaming_signal_workspace

        reset_streaming_signal_workspace(workspace, all_complete=all_complete, streaming_signal_capacity=self.capacity, num_experts=self.experts)

    def call(self, problem, workspace=None, stream=None, c=None, d=None, dprob=None):
        """One call on ``stream`` (default: current); returns the function's outputs.  ``c`` / ``d``: preallocated plain
        GEMM outputs.  With ``use_pdl`` the GEMM is the programmatic dependent of the launch before it, which must not be
        the workspace reset or a zero fill: a short spin kernel goes first, as the producer does in the contract's order
        (reset, producer, GEMM)."""
        import cudnn
        from gemm.cutedsl.test_grouped_gemm_sm90 import override_schedule

        stream = stream or torch.cuda.current_stream()
        kind = self.kind
        kwargs = dict(
            a_tensor=problem["a"],
            alpha_tensor=problem["alpha"],
            b_tensor=problem["b"],
            prob_tensor=problem["prob"].view(-1),
            mma_tiler_mn=SCHEDULES[self.schedule][0],
            cluster_shape_mn=(2, 1),
            current_stream=cu_stream(stream),
        )
        if kind == "plain":
            function = cudnn.ops.grouped_gemm_forward
            kwargs.update(c_dtype=torch.bfloat16, d_dtype=torch.bfloat16, generate_c=True, c_tensor=c, d_tensor=d)
        elif kind == "glu":
            function = cudnn.ops.grouped_gemm_glu_forward
            kwargs.update(sfa_tensor=None, c_dtype=torch.bfloat16, d_dtype=torch.bfloat16, generate_c=True, act_func="swiglu")
        else:
            function = cudnn.ops.grouped_gemm_dglu_backward
            kwargs.update(sfa_tensor=None, c_tensor=problem["c"], beta_tensor=problem["beta"], d_dtype=torch.bfloat16, act_func="dswiglu")
        # The configuration's keywords last: they override the defaults above (the rejection tests).
        kwargs = {**kwargs, **self.options}
        if workspace is not None:
            kwargs["streaming_signal_workspace"] = workspace
        with torch.cuda.stream(stream), cluster_cap(self.clusters, 2), override_schedule(self.schedule):
            if "padded_offsets" not in kwargs:
                # The copy is made on the GEMM's stream, ahead of it (and of the spin kernel below).
                kwargs["padded_offsets"] = problem["layout"][1:] if self.device_layout else aligned_offsets(problem)
            if kind == "dglu" and "dprob_tensor" not in kwargs:
                kwargs["dprob_tensor"] = torch.zeros(problem["rows"], device="cuda", dtype=torch.float32) if dprob is None else dprob
            if self.use_pdl:
                torch.cuda._sleep(1000)
            return function(**kwargs)

    def outputs(self, problem, result):
        """The outputs by name, over the experts' rows (rows past the last expert are not written)."""
        rows = valid_rows(problem)
        if self.kind == "dglu":
            named = {"d": result["d_row_tensor"], "dprob": result["dprob_tensor"].view(-1)}
        else:
            named = {"c": result["c_tensor"], "d": result["d_tensor"]}
        return {name: value[:rows] for name, value in named.items()}

    def __call__(self, problem, prepare_workspace=None):
        """A fresh workspace, ``prepare_workspace(workspace)`` (for the input signal by default: every M tile ready), one
        call; returns the outputs over the experts' rows."""
        workspace = self.new_workspace()
        if prepare_workspace is None and self.signal:
            prepare_workspace = lambda ws: self.reset(ws, all_complete=True)  # noqa: E731
        if prepare_workspace is not None:
            prepare_workspace(workspace)
        return self.outputs(problem, self.call(problem, workspace))


def exact(gemm, outputs):
    """The outputs compared byte for byte: all, except an atomically accumulated dprob."""
    return {name: value for name, value in outputs.items() if gemm.deterministic or name != "dprob"}


def assert_same_bytes(got, want, label="", gemm=None):
    """Raw-byte equal outputs (``gemm`` given: its atomic dprob within ATOMIC_DPROB_TOLERANCE instead)."""
    for name, expected in want.items():
        actual = got[name]
        assert actual.shape == expected.shape, f"{label} {name}: shape {tuple(actual.shape)} vs {tuple(expected.shape)}"
        if gemm is not None and not gemm.deterministic and name == "dprob":
            scale = expected.abs().max().item()
            torch.testing.assert_close(actual, expected, atol=ATOMIC_DPROB_TOLERANCE * scale, rtol=ATOMIC_DPROB_TOLERANCE)
            continue
        assert torch.equal(raw(actual.contiguous()), raw(expected.contiguous())), f"{label} {name}: bytes differ"


def signal_view(gemm, workspace):
    """``signal[]`` (one int32 per 256-row M tile) as a view of ``workspace`` (kernel-free offsets)."""
    offsets = gemm.offsets()
    word = offsets["signal"] // 4
    return workspace.view(torch.int32)[word : word + offsets["streaming_signal_capacity"]]


def release_order(order, capacity):
    """The order in which the producer releases the M tiles."""
    if order == "in_order":
        return list(range(capacity))
    if order == "reverse":
        return list(reversed(range(capacity)))
    return torch.randperm(capacity, generator=torch.Generator().manual_seed(capacity)).tolist()


def run_with_producer(gemm, problem, final_a, orders, final_layout=None):
    """Per release order: the GEMM is called while every signal[] entry reads not-ready and A holds NaN (and, with
    ``final_layout``, the layout reads -1); a producer on another stream (launched first, after a sleep) writes the
    layout, then A one M tile at a time in that order, each followed by its signal[] entry.  Reading any tile early
    carries NaN into the outputs.  Returns {order: outputs}."""
    # One call with every M tile ready compiles and loads the module: under lazy loading a first launch waits for
    # running work.
    gemm(problem)
    torch.cuda.synchronize()
    gemm_stream, producer_stream = torch.cuda.Stream(), torch.cuda.Stream()
    results = {}
    for order in orders:
        workspace = gemm.new_workspace()
        signal = signal_view(gemm, workspace)
        problem["a"].fill_(float("nan"))
        if final_layout is not None:
            problem["layout"].fill_(-1)
        gemm_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(gemm_stream):
            gemm.reset(workspace)
            dprob = torch.zeros(problem["rows"], device="cuda", dtype=torch.float32) if gemm.kind == "dglu" else None
        producer_stream.wait_stream(gemm_stream)
        # Producer launches go before the GEMM's, so no host launch waits for the spinning GEMM.
        with torch.cuda.stream(producer_stream):
            torch.cuda._sleep(20_000_000)
            if final_layout is not None:
                problem["layout"].copy_(final_layout)
            for tile in release_order(order, signal.numel()):
                rows_of_tile = slice(tile * ROWS_ALIGNMENT, (tile + 1) * ROWS_ALIGNMENT)
                problem["a"][rows_of_tile].copy_(final_a[rows_of_tile])
                signal[tile].fill_(tile)
        result = gemm.call(problem, workspace, gemm_stream, dprob=dprob)
        torch.cuda.synchronize()
        results[order] = {name: value.clone() for name, value in gemm.outputs(problem, result).items()}
    problem["a"].copy_(final_a)
    if final_layout is not None:
        problem["layout"].copy_(final_layout)
    return results
