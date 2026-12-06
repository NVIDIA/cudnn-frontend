# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared by the streaming signal tests of the SM100 block-scaled grouped GEMMs, on top of #2810's BF16 helper: problems,
the wrapper calls, the N_CHUNK consumer and the fake input producer.  Every GEMM is launched through its public wrapper
(``grouped_gemm_quant_wrapper_sm100``, ``grouped_gemm_glu_wrapper_sm100``, ``grouped_gemm_dglu_wrapper_sm100``) with the
streaming keywords; only the chunk consumer is a test kernel.

Kinds (K = 512, cluster (2, 1) with the 2-CTA 256 x 256 tile unless ``one_cta``, dense weights, dynamic scheduler):

- "quant": the MXFP8 MoE quant GEMM (FC2), A [rows, K] x B [E, N, K] -> BF16 D [rows, N]; N_CHUNK output notify.
- "glu": the MXFP8 SwiGLU GEMM (FC1), N = gate and up -> BF16 C [rows, N] and D [rows, N / 2] (on SM107 an E4M3 D with
  its row scales, ``glu_d_dtype``); the input signal.
- "dglu_bf16", "dglu": the BF16 and MXFP8 dSwiGLU GEMMs, dY [rows, K] x W2 [E, N, K] with the saved C [rows, 2N] ->
  D [rows, 2N] (BF16; the MXFP8 one E4M3 row and column quantized, with their E8M0 scales) and dprob [rows]
  (``deterministic=True``: reduced from per-N-tile slots); the input signal.

On SM107 the same wrappers run the Rubin twins of "glu" and "dglu" (with ``compact_sfa_sf_warp`` they read the compact
rows in the 128-lane SFA TMEM layout, no SF warp); "quant" skips there (no N_CHUNK yet).  The Rubin dGLU takes
``deterministic=True`` too (one dprob slot per N tile), so dprob is compared byte for byte on both, except with
``use_pdl`` (atomic, within ``ATOMIC_DPROB_TOLERANCE``).

MXFP8 operands are E4M3 codes with E8M0 exponents, kept row-major (``a_exp``, ``b_exp``) and as the swizzled SF atoms
(``sfa``, ``sfb``, the wrappers' flat scale buffers); with ``compact_sfa_sf_warp`` the wrapper takes ``a_exp``.  A
problem of the "nvfp4" recipe (variants with the "nvfp4_" prefix; the Rubin GLU only) holds E2M1 codes with E4M3 scales
in the same fields.

The signal workspace is caller-owned: sized by ``streaming_signal_workspace_offsets`` (or for N_CHUNK
``streaming_output_notify_offsets``) and reset by ``reset_streaming_signal_workspace``, all kernel-free.
"""

import contextlib
import os

import pytest
import torch

from gemm.cutedsl import _streaming_signal as bf16
from gemm.cutedsl._streaming_signal import ROWS_ALIGNMENT, padded
from gemm.cutedsl.test_grouped_gemm_streaming_signal import levels, release_order, require_sm10x  # noqa: F401  (re-exported)

HIDDEN = 512
SF_VEC_SIZE = 32
#: Scale-factor vector size by recipe.
SF_VEC_SIZES = {"mxfp8": SF_VEC_SIZE, "nvfp4": 16}
#: Scale-factor atom: 128 rows x 4 scales, 512 bytes (tcgen05 block-scaled MMA layout).
SF_ATOM_COLS = 4
#: NaN as an E4M3 code, in both bytes of a BF16 and as an E8M0 scale: a tile read before its producer wrote it carries
#: NaN into the outputs.
POISON = 0xFF
#: The default N of each kind: the GLU's gate and up, the dGLU's W2 rows.
N = {"quant": 1024, "glu": 1024, "dglu_bf16": 512, "dglu": 512}
#: Parameter ids: direction, recipe, GEMM.
KIND_IDS = {"quant": "fprop-mxfp8-fc2", "glu": "fprop-mxfp8-glu", "dglu_bf16": "bprop-bf16-dglu", "dglu": "bprop-mxfp8-dglu"}
# More than 32 experts take the batch opener several lane rounds; an expert of more than 16 M tiles needs several batches;
# with many small experts one opening publishes several batches.
ROUTINGS = {
    "uneven": [700, 0, 256, 1],
    "many_experts_64": bf16.MANY_EXPERTS_64,
    "small_experts_64": bf16.SMALL_EXPERTS_64,
    "big_expert": bf16.BIG_EXPERT,
}
#: dprob accumulated with atomics (the dGLU with ``use_pdl``, which rejects ``deterministic=True``): the summation order
#: varies, so it is compared within this tolerance (relative, and absolute against dprob's largest magnitude: rows whose
#: partial sums cancel keep only the absolute rounding error) instead of byte for byte.
ATOMIC_DPROB_TOLERANCE = 1e-5


def is_rubin():
    return tuple(torch.cuda.get_device_capability()) == (10, 7)


def require_kind(kind):
    """Skip what this GPU's GEMM of ``kind`` does not take: on SM107 the quant GEMM's N_CHUNK."""
    if is_rubin() and kind == "quant":
        pytest.skip("N_CHUNK on the SM107 (Rubin) quant GEMM is not wired yet")


def require_recipe(kind, recipe):
    """Skip a recipe this GPU's GEMM of ``kind`` does not take through the streaming options: NVFP4 on the Rubin GLU
    only."""
    if recipe == "nvfp4" and not (kind == "glu" and is_rubin()):
        pytest.skip("NVFP4 streaming signal cases: the SM107 (Rubin) GLU only")


def variant_recipe(variant):
    """The recipe a variant runs: "nvfp4" with the "nvfp4_" prefix, else "mxfp8"."""
    return "nvfp4" if variant.startswith("nvfp4_") else "mxfp8"


# ---- Problems ----


def swizzle_sf(scales):
    """Row-major scales [rows, cols] (rows % 128 == 0, cols % 4 == 0) -> the flat SF-atom bytes the GEMMs read:
    128-row blocks outermost, then 4-column atoms, each atom 32 x (4 x 4) bytes."""
    rows, cols = scales.shape
    return scales.view(rows // 128, 4, 32, cols // 4, 4).permute(0, 3, 2, 1, 4).contiguous().view(-1)


def unswizzle_sf(atoms, rows, cols):
    """The inverse of ``swizzle_sf``: flat SF-atom bytes -> row-major scales [rows, cols]."""
    return atoms.view(torch.uint8).reshape(rows // 128, cols // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(rows, cols)


def sf_cols(k, sf_vec_size=SF_VEC_SIZE):
    """Scale columns per row, padded to whole atoms."""
    return -(-k // (sf_vec_size * SF_ATOM_COLS)) * SF_ATOM_COLS


def mxfp8_codes(rows, k, generator):
    """E4M3 codes [rows, k] and E8M0 exponents [rows, sf_cols(k)] (2^-3 .. 2^3; padding columns 2^0)."""
    codes = (torch.randn(rows, k, generator=generator, device="cuda") * 2).to(torch.float8_e4m3fn)
    exponents = torch.full((rows, sf_cols(k)), 127, dtype=torch.uint8, device="cuda")
    exponents[:, : k // SF_VEC_SIZE] = torch.randint(124, 131, (rows, k // SF_VEC_SIZE), generator=generator, device="cuda", dtype=torch.uint8)
    return codes, exponents


def nvfp4_codes(rows, k, generator):
    """E2M1 codes [rows, k] (two per byte; every byte is two finite codes) and E4M3 scales [rows, sf_cols(k, 16)]
    (2^-3 .. 2^3, the byte (e + 7) << 3; padding columns 2^0)."""
    sf_vec_size = SF_VEC_SIZES["nvfp4"]
    codes = torch.randint(0, 256, (rows, k // 2), generator=generator, device="cuda", dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    scales = torch.full((rows, sf_cols(k, sf_vec_size)), 7 << 3, dtype=torch.uint8, device="cuda")
    scales[:, : k // sf_vec_size] = torch.randint(4, 11, (rows, k // sf_vec_size), generator=generator, device="cuda", dtype=torch.uint8) << 3
    return codes, scales


def complete(problem):
    """The derived fields: offsets (inclusive row ends, a 16-byte aligned copy of ``layout[1:]``), sizes and the swizzled
    SF atoms."""
    experts, n, k = problem["b"].shape
    if problem.get("recipe") == "nvfp4":
        k *= 2  # two E2M1 codes per byte
    problem.update(offsets=problem["layout"][1:].clone(), rows=problem["a"].shape[0], n=n, k=k)
    if "a_exp" in problem:
        problem["sfa"] = swizzle_sf(problem["a_exp"])
        problem["sfb"] = torch.cat([swizzle_sf(problem["b_exp"][e]) for e in range(experts)])
    return problem


def make_problem(kind, tokens_per_expert, n=None, k=HIDDEN, seed=0, recipe="mxfp8", require=True):
    """Expert-major rows padded to ROWS_ALIGNMENT (padding rows hold data too): A [rows, k], B [experts, n, k], alpha,
    prob [rows, 1, 1]; the scale bytes ``a_exp`` [rows, sf_cols(k)] and ``b_exp`` [experts, n, sf_cols(k)] (MXFP8: E8M0
    exponents; NVFP4: E4M3 scales); the dGLU's C [rows, 2n] and beta [experts].  ``require=False`` builds a recipe this
    GPU's GEMM does not take with the streaming options (the rejection tests)."""
    if require:
        require_recipe(kind, recipe)
    n = n or N[kind]
    experts = len(tokens_per_expert)
    if kind == "dglu_bf16":
        problem = bf16.make_problem(tokens_per_expert, n, k, seed=seed)
    else:
        generator = torch.Generator(device="cuda").manual_seed(seed)
        rows = max(sum(padded(tokens) for tokens in tokens_per_expert), ROWS_ALIGNMENT)
        codes = nvfp4_codes if recipe == "nvfp4" else mxfp8_codes
        a, a_exp = codes(rows, k, generator)
        b, b_exp = codes(experts * n, k, generator)
        layout = torch.zeros(experts + 1, device="cuda", dtype=torch.int32)
        layout[1:] = torch.tensor([padded(tokens) for tokens in tokens_per_expert], device="cuda", dtype=torch.int64).cumsum(0).to(torch.int32)
        alpha = torch.rand(experts, generator=generator, device="cuda") + 0.5
        prob = torch.rand(rows, 1, 1, generator=generator, device="cuda")
        problem = dict(a=a, a_exp=a_exp, b=b.view(experts, n, -1), b_exp=b_exp.view(experts, n, -1), layout=layout, alpha=alpha, prob=prob)
    problem["recipe"] = recipe
    if kind.startswith("dglu"):
        generator = torch.Generator(device="cuda").manual_seed(seed + 1000)
        problem["c"] = (torch.randn(problem["a"].shape[0], 2 * n, generator=generator, device="cuda") * 2).to(torch.bfloat16)
        problem["beta"] = torch.rand(experts, generator=generator, device="cuda") + 0.5
    return complete(problem)


def valid_rows(problem):
    return int(problem["offsets"][-1].item())


# ---- The wrapper calls ----


def trigger_options(kind):
    """The PDL trigger at entry; the GLU also with its device layout."""
    if kind == "glu":
        return dict(device_layout=True, use_pdl=True, launch_pdl_dependents_at_entry=True)
    return dict(use_pdl=True, launch_pdl_dependents_at_entry=True)


def variant_options(kind, problem, variant):
    """Wrapper keywords of an input-signal ``variant``: "signal" (one flag per M tile), "trigger" (the signal and
    ``trigger_options``), "entry" (the entry trigger alone, on the stock dynamic scheduler: without use_pdl, which the
    scheduler counter reset would be the primary of); a "compact" prefix adds ``compact_sfa_sf_warp`` ("compact" alone: on
    the stock dynamic scheduler), before which an "nvfp4_" prefix names the recipe (``variant_recipe``, the problem's)."""
    options = {}
    variant = variant.removeprefix("nvfp4_")
    if variant.startswith("compact"):
        options["compact_sfa_sf_warp"] = True
    if variant.endswith(("signal", "trigger")):
        options["streaming_signal_capacity"] = problem["rows"] // ROWS_ALIGNMENT
    if variant.endswith("trigger"):
        options.update(trigger_options(kind))
    if variant.endswith("entry"):
        options["launch_pdl_dependents_at_entry"] = True
    return options


def cu_stream(stream=None):
    import cuda.bindings.driver as cuda

    return cuda.CUstream((stream or torch.cuda.current_stream()).cuda_stream)


@contextlib.contextmanager
def cluster_cap(clusters, cluster_size):
    """At most ``clusters`` persistent clusters for the wrapper calls inside (the wrappers' cluster overlap margin, part
    of their cache keys); None leaves the full grid."""
    if clusters is None:
        yield
        return
    from cutlass.utils import HardwareInfo

    margin = HardwareInfo().get_max_active_clusters(cluster_size) - clusters
    assert margin >= 0, f"{clusters} clusters exceed the grid"
    saved = os.environ.get("CUDNNFE_CLUSTER_OVERLAP_MARGIN")
    os.environ["CUDNNFE_CLUSTER_OVERLAP_MARGIN"] = str(margin)
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("CUDNNFE_CLUSTER_OVERLAP_MARGIN")
        else:
            os.environ["CUDNNFE_CLUSTER_OVERLAP_MARGIN"] = saved


def e8m0(x):
    return x.view(torch.float8_e8m0fnu)


def glu_d_dtype(problem):
    """The GLU's D: BF16, except E4M3 for MXFP8 on SM107, where compact SFA rows need an FP8 D (with a 16-bit D the SFD
    outputs the MXFP8 recipe writes leave too few A/B stages), so every SM107 MXFP8 GLU case uses one."""
    return torch.float8_e4m3fn if is_rubin() and problem["recipe"] == "mxfp8" else torch.bfloat16


def scales(problem, x):
    """The scale bytes ``x`` of ``problem`` as its recipe's scale type (MXFP8: E8M0; NVFP4: E4M3)."""
    return x.view(torch.float8_e4m3fn) if problem.get("recipe") == "nvfp4" else e8m0(x)


def discrete_weights(problem):
    """Wrapper keywords of per-expert B (and SFB) pointer tables for discrete weights; ``problem`` keeps the pointed-to
    copies alive."""
    experts, n, _ = problem["b"].shape
    weights = [problem["b"][e].contiguous() for e in range(experts)]
    options = dict(b_ptrs=torch.tensor([w.data_ptr() for w in weights], device="cuda", dtype=torch.int64), n=n, b_dtype=problem["b"].dtype)
    if "sfb" in problem:
        expert_scales = list(scales(problem, problem["sfb"]).chunk(experts))
        weights += expert_scales
        options["sfb_ptrs"] = torch.tensor([s.data_ptr() for s in expert_scales], device="cuda", dtype=torch.int64)
    problem["discrete_weights"] = weights
    return options


class Gemm:
    """One wrapper configuration of ``kind``.  ``options`` are the wrapper's streaming keywords (and any other wrapper
    keyword: the rejection tests); ``clusters`` caps the persistent grid; ``deterministic`` (the dGLU) defaults to True,
    and to False with ``use_pdl``, whose dprob is then accumulated atomically into the caller's zeroed buffer.  The recipe is the problem's.  ``require=False`` builds a GEMM this GPU does not take (the rejection
    tests)."""

    def __init__(self, kind, experts, one_cta=False, clusters=None, require=True, **options):
        if require:
            require_kind(kind)
        self.kind, self.experts, self.one_cta, self.clusters = kind, experts, one_cta, clusters
        self.use_pdl = bool(options.get("use_pdl"))
        if kind.startswith("dglu"):
            options.setdefault("deterministic", not self.use_pdl)
            self.deterministic = options["deterministic"]
        else:
            self.deterministic = True
        self.options = options
        self.capacity = options.get("streaming_signal_capacity")
        self.notify = options.get("streaming_output_notify")
        self.device_layout = bool(options.get("device_layout"))
        self.compact = bool(options.get("compact_sfa_sf_warp"))

    @property
    def signal(self):
        return self.capacity is not None

    @property
    def cluster_size(self):
        return 1 if self.one_cta else 2

    def workspace_bytes(self):
        """The caller-owned workspace a streaming option needs (kernel-free helpers), or None."""
        from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import streaming_output_notify_offsets, streaming_signal_workspace_offsets

        if self.signal:
            return streaming_signal_workspace_offsets(streaming_signal_capacity=self.capacity, num_experts=self.experts)["total_bytes"]
        if self.notify is not None:
            return streaming_output_notify_offsets(streaming_output_notify=self.notify)["total_bytes"]
        return None

    def new_workspace(self):
        nbytes = self.workspace_bytes()
        return None if nbytes is None else torch.zeros(nbytes, device="cuda", dtype=torch.uint8)

    def reset(self, workspace, all_complete=False):
        """The input signal's reset: claim counter and scheduler state 0, every M tile not ready (or ready)."""
        from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import reset_streaming_signal_workspace

        reset_streaming_signal_workspace(workspace, all_complete=all_complete, streaming_signal_capacity=self.capacity, num_experts=self.experts)

    def call(self, problem, workspace=None, stream=None, d=None, dprob=None):
        """One wrapper call on ``stream`` (default: current); returns the wrapper's outputs.  With ``use_pdl`` the GEMM
        is the programmatic dependent of the launch before it, which must not be the workspace reset or a zero fill: a
        short spin kernel goes first, as the producer does in the contract's order (reset, producer, GEMM)."""
        from cudnn import grouped_gemm_dglu_wrapper_sm100, grouped_gemm_glu_wrapper_sm100, grouped_gemm_quant_wrapper_sm100

        stream = stream or torch.cuda.current_stream()
        kind = self.kind
        kwargs = dict(
            a_tensor=problem["a"],
            sfa_tensor=None,
            padded_offsets=problem["layout"][1:] if self.device_layout else problem["offsets"],
            alpha_tensor=problem["alpha"],
            prob_tensor=problem["prob"].view(-1),
            mma_tiler_mn=(128, 256) if self.one_cta else (256, 256),
            cluster_shape_mn=(1, 1) if self.one_cta else (2, 1),
            vector_f32=True,
            use_dynamic_sched=True,
            current_stream=cu_stream(stream),
        )
        if kind != "dglu_bf16":
            kwargs.update(sfa_tensor=scales(problem, problem["a_exp"] if self.compact else problem["sfa"]), sf_vec_size=SF_VEC_SIZES[problem["recipe"]])
        if kind in ("glu", "dglu") and problem["recipe"] == "mxfp8":
            # The MXFP8 GLU and dGLU always quantize D (the BF16 D of the GLU too, whose SFD is not compared).
            kwargs["norm_const_tensor"] = torch.ones(1, device="cuda", dtype=torch.float32)
        if "b_ptrs" not in self.options:
            kwargs["b_tensor"] = problem["b"]
            if "sfb" in problem:
                kwargs["sfb_tensor"] = scales(problem, problem["sfb"])
        if kind == "quant":
            wrapper = grouped_gemm_quant_wrapper_sm100
            kwargs.update(d_dtype=torch.bfloat16, d_tensor=d, generate_amax=False)
        elif kind == "glu":
            wrapper = grouped_gemm_glu_wrapper_sm100
            kwargs.update(c_dtype=torch.bfloat16, d_dtype=glu_d_dtype(problem), generate_c=True, act_func="swiglu")
        else:
            wrapper = grouped_gemm_dglu_wrapper_sm100
            kwargs.update(
                c_tensor=problem["c"],
                beta_tensor=problem["beta"],
                d_dtype=torch.float8_e4m3fn if kind == "dglu" and problem["recipe"] == "mxfp8" else torch.bfloat16,
                act_func="dswiglu",
            )
        # The configuration's keywords last: they override the defaults above (the rejection tests).
        kwargs.update(self.options)
        if workspace is not None:
            kwargs["streaming_signal_workspace"] = workspace
        with torch.cuda.stream(stream), cluster_cap(self.clusters, self.cluster_size):
            if kind.startswith("dglu"):
                kwargs["dprob_tensor"] = torch.zeros(problem["rows"], device="cuda", dtype=torch.float32) if dprob is None else dprob
            if self.use_pdl:
                torch.cuda._sleep(1000)
            return wrapper(**kwargs)

    def outputs(self, problem, result):
        """The outputs by name, over the experts' rows (the MXFP8 dGLU's scales unswizzled to row-major, the column
        scales transposed to one row per 32 rows of D; without the column outputs, d_col and sfd_col are left out)."""
        rows = valid_rows(problem)
        kind = self.kind
        if kind == "quant":
            named = {"d": result["d_tensor"]}
        elif kind == "glu":
            named = {"c": result["c_tensor"], "d": result["d_tensor"]}
            if glu_d_dtype(problem) != torch.bfloat16:
                m, n_out = result["d_tensor"].shape[:2]
                named["sfd_row"] = unswizzle_sf(result["sfd_row_tensor"], m, n_out // SF_VEC_SIZE)
        else:
            named = {"d": result["d_row_tensor"], "dprob": result["dprob_tensor"].view(-1)}
            if kind == "dglu" and problem["recipe"] == "mxfp8":
                m, two_n = result["d_row_tensor"].shape
                named["sfd_row"] = unswizzle_sf(result["sfd_row_tensor"], m, two_n // SF_VEC_SIZE)
                if result["sfd_col_tensor"] is not None:  # generate_d_col=False leaves out D col and its scales
                    named.update(d_col=result["d_col_tensor"], sfd_col=unswizzle_sf(result["sfd_col_tensor"], two_n, m // SF_VEC_SIZE).t())
        return select_rows(named, slice(0, rows))

    def __call__(self, problem, prepare_workspace=None):
        """A fresh workspace, ``prepare_workspace(workspace)`` (for the input signal by default: every M tile ready), one
        call; returns (outputs over the experts' rows, workspace)."""
        workspace = self.new_workspace()
        if prepare_workspace is None and self.signal:
            prepare_workspace = lambda ws: self.reset(ws, all_complete=True)  # noqa: E731
        if prepare_workspace is not None:
            prepare_workspace(workspace)
        return self.outputs(problem, self.call(problem, workspace)), workspace


def stock(kind, experts, one_cta=False):
    """The stock dynamic scheduler, no streaming option (the dGLU with deterministic dprob)."""
    return Gemm(kind, experts, one_cta)


def select_rows(outputs, rows):
    """``outputs`` over the row slice ``rows`` (aligned to 32 rows: the column scales hold one row per 32 rows of D)."""
    return {name: value[slice(rows.start // SF_VEC_SIZE, rows.stop // SF_VEC_SIZE)] if name == "sfd_col" else value[rows] for name, value in outputs.items()}


def raw(value):
    return value.view(torch.uint8) if value.element_size() == 1 else value.view(torch.int16) if value.element_size() == 2 else value.view(torch.int32)


def exact(gemm, outputs):
    """The outputs compared byte for byte: all, except an atomically accumulated dprob."""
    return {name: value for name, value in outputs.items() if gemm.deterministic or name != "dprob"}


def assert_same_bytes(got, want, label="", gemm=None):
    """Raw-byte equal outputs (``gemm`` given: its atomic dprob within ATOMIC_DPROB_TOLERANCE instead)."""
    for name in want:
        if gemm is not None and not gemm.deterministic and name == "dprob":
            scale = want[name].abs().max().item()
            torch.testing.assert_close(got[name], want[name], atol=ATOMIC_DPROB_TOLERANCE * scale, rtol=ATOMIC_DPROB_TOLERANCE)
            continue
        assert torch.equal(raw(got[name]), raw(want[name])), f"{label}: {name} differs from the stock scheduler"


def has_nan(outputs):
    """A NaN in any output: a float NaN, or the E8M0 NaN scale."""
    for name, value in outputs.items():
        if name.startswith("sfd"):
            if (value.view(torch.uint8) == 0xFF).any():
                return True
        elif torch.isnan(value.float()).any():
            return True
    return False


# ---- Batch invariance (the determinism suite) ----

# One target expert keeps its rows, codes, scales, B, alpha, prob (and the dGLU's C and beta) while its neighbors change.
# Four expert slots each (empty slots pad the count), so one compiled GEMM serves every packing.
BANK_TOKENS = {"target": 700, "n300": 300, "n513": 513, "r1": 1, "r255": 255, "r257": 257}
PACKINGS = {
    "alone": ["target", None, None, None],
    "neighbors": ["n300", "target", "n513", None],
    "empty_neighbors": [None, "target", None, None],
    "ragged": ["r1", "r255", "target", "r257"],
    "reordered": ["n513", "n300", None, "target"],
    "duplicated": ["target", "n300", "target", None],
}
SLOTS = 4
BATCH_ROWS = max(sum(padded(BANK_TOKENS[key]) for key in packing if key) for packing in PACKINGS.values())
ROW_KEYS = ("a", "a_exp", "prob", "c")


def pack(bank, packing):
    """A problem of SLOTS experts in ``packing`` order over BATCH_ROWS rows, each copied from ``bank`` (a problem over
    BANK_TOKENS; empty slots: zero codes, unit scales); returns it and the target's row ranges."""
    ends = [0] + bank["offsets"].tolist()
    packed = {}
    for name in ROW_KEYS + ("b", "b_exp", "alpha", "beta"):
        if name in bank:
            value = torch.zeros((BATCH_ROWS if name in ROW_KEYS else SLOTS, *bank[name].shape[1:]), device="cuda", dtype=bank[name].dtype)
            packed[name] = value.fill_(127) if name.endswith("_exp") else value.fill_(1) if value.dtype == torch.float32 else value
    layout = torch.zeros(SLOTS + 1, device="cuda", dtype=torch.int32)
    begin, target_rows = 0, []
    for slot, key in enumerate(packing):
        if key is not None:
            e = list(BANK_TOKENS).index(key)
            end = begin + ends[e + 1] - ends[e]
            for name, value in packed.items():
                if name in ROW_KEYS:
                    value[begin:end] = bank[name][ends[e] : ends[e + 1]]
                else:
                    value[slot] = bank[name][e]
            if key == "target":
                target_rows.append(slice(begin, end))
            begin = end
        layout[slot + 1] = begin
    packed.update(layout=layout, recipe=bank["recipe"])
    return complete(packed), target_rows


# ---- N_CHUNK output notify (FC2) ----


def notify_config(d_cols, chunk, clusters_beside_consumer=1, caller_reset=False):
    from cudnn.gemm.cutedsl.grouped.moe_streaming_output_chunk_tile_scheduler import (
        StreamingOutputNotifyConfig,
        StreamingOutputNotifyMode,
        streaming_output_notify_capacity,
    )

    capacity = streaming_output_notify_capacity(chunk, d_cols)
    return StreamingOutputNotifyConfig(
        StreamingOutputNotifyMode.N_CHUNK, chunk, capacity, caller_reset=caller_reset, clusters_beside_consumer=clusters_beside_consumer
    )


def notify_gemm(experts, d_cols, chunk, one_cta=False, clusters_beside_consumer=1, caller_reset=False, clusters=None, require=True, **options):
    """The quant GEMM with N_CHUNK output notify over D's ``d_cols`` columns in chunks of ``chunk``; ``options`` override
    the wrapper keywords (the dependent launch at entry by default; the rejection tests)."""
    options = {"launch_pdl_dependents_at_entry": True, **options}
    notify = notify_config(d_cols, chunk, clusters_beside_consumer, caller_reset)
    return Gemm("quant", experts, one_cta, clusters, require, streaming_output_notify=notify, **options)


def cluster_id(one_cta):
    return "cluster11" if one_cta else "cluster21"


def dequantize(codes, exponents):
    k = codes.shape[-1]
    # A lookup of exact powers of two (E8M0 exponent e is 2^(e - 127)).
    powers = torch.tensor([2.0**e for e in range(-127, 129)], device="cuda")
    return codes.float() * powers[exponents[..., : k // SF_VEC_SIZE].long()].repeat_interleave(SF_VEC_SIZE, dim=-1)


def quant_reference(problem):
    """float32 D = alpha[e] * prob * (SFA * A) @ (SFB * B[e])^T over the experts' rows, from the unswizzled codes and scales."""
    a = dequantize(problem["a"], problem["a_exp"])
    out, begin = torch.zeros(problem["rows"], problem["n"], device="cuda"), 0
    for expert, end in enumerate(problem["offsets"].tolist()):
        out[begin:end] = problem["alpha"][expert] * (a[begin:end] @ dequantize(problem["b"][expert], problem["b_exp"][expert]).T)
        begin = end
    return out * problem["prob"][:, 0, :]


def chunk_signal(gemm, workspace):
    """The N_CHUNK ``signal[]``, one int32 per N chunk, as a view of ``workspace`` (kernel-free offsets)."""
    from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import streaming_output_notify_offsets

    offsets = streaming_output_notify_offsets(streaming_output_notify=gemm.notify)
    return workspace[offsets["signal"] : offsets["signal"] + 4 * offsets["capacity"]].view(torch.int32)


def chunk_words(rows, n, chunk):
    """The int32 words of a row-major BF16 D [rows, n] in each N chunk: (word indices, CSR begin per chunk).  Each chunk
    lists its rows in the order its last tiles finish (even chunks walk M forward, so last row first; odd chunks first
    row first), so a consumer reads the most recently stored rows right after the publication."""
    indices, begins = [], [0]
    for u, first_col in enumerate(range(0, n, chunk)):
        cols = torch.arange(first_col // 2, min(first_col + chunk, n) // 2, device="cuda", dtype=torch.int64)
        row_order = torch.arange(rows, device="cuda", dtype=torch.int64)
        if u % 2 == 0:
            row_order = row_order.flip(0)
        indices.append((row_order[:, None] * (n // 2) + cols[None, :]).reshape(-1))
        begins.append(begins[-1] + indices[-1].numel())
    return torch.cat(indices).to(torch.int32), torch.tensor(begins, device="cuda", dtype=torch.int32)


CONSUMER_THREADS = 256
# How long a consumer block waits for its chunk before it gives up and reports the chunk as missing.
CONSUMER_TIMEOUT_S = 60
# ``late[u]`` of a chunk the consumer saw published.
PUBLISHED = -(2**31)


def _consumer_module():
    """The chunk consumer, built once: block u acquire-waits (thread 0) for ``signal[u] == u``, then copies chunk u's
    words of ``src`` into ``dst`` with gpu-scope loads, so every chunk is read the moment it is published. A block that
    waits longer than CONSUMER_TIMEOUT_S stores the last ``signal[u]`` it read in ``late[u]`` and copies nothing."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cutlass_dsl import Int32

    @cute.kernel
    def consume(signal: cute.Tensor, src: cute.Tensor, dst: cute.Tensor, words: cute.Tensor, begins: cute.Tensor, late: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        u, _, _ = cute.arch.block_idx()
        if tidx == 0:
            start = cute.arch.globaltimer()
            waiting = Int32(1)
            while waiting == Int32(1):
                seen = cute.arch.load((signal.iterator + u).llvm_ptr, Int32, sem="acquire", scope="gpu")
                if seen == u:
                    waiting = Int32(0)
                elif cute.arch.globaltimer() - start > cutlass.Int64(CONSUMER_TIMEOUT_S * 1_000_000_000):
                    waiting = Int32(0)
                    late[u] = seen
        cute.arch.sync_threads()
        if late[u] == Int32(PUBLISHED):
            for i in cutlass.range(begins[u] + tidx, begins[u + 1], CONSUMER_THREADS, unroll=1):
                word = words[i]
                dst[word] = cute.arch.load((src.iterator + word).llvm_ptr, Int32, sem="relaxed", scope="gpu")

    @cute.jit
    def launch(
        signal: cute.Tensor,
        src: cute.Tensor,
        dst: cute.Tensor,
        words: cute.Tensor,
        begins: cute.Tensor,
        late: cute.Tensor,
        chunks: cutlass.Constexpr,
        stream,
        use_pdl: cutlass.Constexpr,
    ):
        consume(signal, src, dst, words, begins, late).launch(grid=(chunks, 1, 1), block=(CONSUMER_THREADS, 1, 1), stream=stream, use_pdl=use_pdl)

    return launch


_CONSUMERS = {}


def chunk_consumer(signal, d, words, begins, use_pdl=False):
    """A launcher of the chunk consumer over ``d``'s words; returns (launch(stream), snapshot, late): ``snapshot`` is
    the int32 copy each chunk's words land in, -1 bytes where nothing was copied; ``late[u]`` is PUBLISHED, or the last
    ``signal[u]`` read when chunk u was not published within CONSUMER_TIMEOUT_S (see ``missing_chunks``)."""
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    src = d.view(torch.int32).view(-1)
    snapshot = torch.full_like(src, -1)
    late = torch.full((begins.numel() - 1,), PUBLISHED, dtype=torch.int32, device=d.device)
    args = [from_dlpack(x, assumed_align=4) for x in (signal, src, snapshot, words, begins, late)]
    key = (use_pdl, tuple(tuple(x.shape) for x in (signal, src, words, begins)))
    if key not in _CONSUMERS:
        _CONSUMERS[key] = cute.compile(_consumer_module(), *args, begins.numel() - 1, cu_stream(), use_pdl)

    def launch(stream):
        _CONSUMERS[key](*args, cu_stream(stream))

    return launch, snapshot, late


def missing_chunks(late):
    """The chunks a consumer gave up on and the last value it read for each, as an assertion message ("" when every
    chunk was published)."""
    missing = torch.nonzero(late != PUBLISHED).flatten().tolist()
    seen = late[missing].tolist()
    return f"chunks {missing} not published within {CONSUMER_TIMEOUT_S} s (first {missing[0]}; last values read {seen})" if missing else ""


# ---- The fake input producer: signal[] -> the GEMM ----


def signal_view(gemm, workspace):
    """The input signal's ``signal[]`` (one int32 per 256-row M tile) as a view of ``workspace`` (kernel-free offsets)."""
    from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import streaming_signal_workspace_offsets

    offsets = streaming_signal_workspace_offsets(streaming_signal_capacity=gemm.capacity, num_experts=gemm.experts)
    word = offsets["signal"] // 4
    return workspace.view(torch.int32)[word : word + offsets["streaming_signal_capacity"]]


def poison_inputs(problem, late):
    """NaN in the operands ``late`` names ("a", "sfa" or "both"; SFA in both forms, atoms and compact rows); returns
    their final bytes."""
    final = {name: problem[name].view(torch.uint8).clone() for name in ("a", "sfa", "a_exp") if name in problem}
    if late in ("a", "both"):
        problem["a"].view(torch.uint8).fill_(POISON)
    if late in ("sfa", "both"):
        problem["sfa"].fill_(POISON)
        problem["a_exp"].fill_(POISON)
    return final


def produce_tiles(problem, final, late, signal, order):
    """The fake producer, enqueued on the current stream: per M tile in ``order``, write the late operands' rows and SFA
    bytes (``[t * 256 * Kc, (t + 1) * 256 * Kc)`` of the atoms, and the compact rows), then ``signal[t] = t``."""
    sf_bytes = ROWS_ALIGNMENT * sf_cols(problem["k"], SF_VEC_SIZES[problem["recipe"]])
    for tile in order:
        rows = slice(tile * ROWS_ALIGNMENT, (tile + 1) * ROWS_ALIGNMENT)
        if late in ("a", "both"):
            problem["a"].view(torch.uint8)[rows].copy_(final["a"][rows])
        if late in ("sfa", "both"):
            sf = slice(tile * sf_bytes, (tile + 1) * sf_bytes)
            problem["sfa"][sf].copy_(final["sfa"][sf])
            problem["a_exp"][rows].copy_(final["a_exp"][rows])
        signal[tile].fill_(tile)


def producer_case(kind, variant, routing):
    """The signal GEMM called last on its stream with every M tile not ready, A (dY) and its scales poisoned and, with
    ``device_layout``, the layout -1; a producer stream writes them tile by tile in order, in reverse and in a seeded
    random order.  Returns (gemm, the stock scheduler's outputs, {order: outputs})."""
    tokens = ROUTINGS[routing]
    problem = make_problem(kind, tokens, seed=7, recipe=variant_recipe(variant))
    expected, _ = stock(kind, len(tokens))(problem)
    # A few clusters only, so the producer finds free SMs while the GEMM waits.
    gemm = Gemm(kind, len(tokens), clusters=4, **variant_options(kind, problem, variant))
    capacity, late = problem["rows"] // ROWS_ALIGNMENT, "a" if kind == "dglu_bf16" else "both"
    gemm(problem)  # compiles and loads the module: under lazy loading a first launch waits for running work
    torch.cuda.synchronize()
    final_layout = problem["layout"].clone()
    gemm_stream, producer_stream = torch.cuda.Stream(), torch.cuda.Stream()
    results = {}
    for order in ("in_order", "reverse", "random"):
        workspace = gemm.new_workspace()
        final = poison_inputs(problem, late)
        if gemm.device_layout:
            problem["layout"].fill_(-1)
        signal = signal_view(gemm, workspace)
        gemm_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(gemm_stream):
            gemm.reset(workspace)
            dprob = torch.zeros(problem["rows"], device="cuda", dtype=torch.float32) if kind.startswith("dglu") else None
        producer_stream.wait_stream(gemm_stream)
        # Producer work goes before the GEMM's launch, so no host launch waits for the spinning GEMM; the sleep makes the
        # GEMM wait first.
        with torch.cuda.stream(producer_stream):
            torch.cuda._sleep(20_000_000)
            if gemm.device_layout:
                problem["layout"].copy_(final_layout)
            produce_tiles(problem, final, late, signal, release_order(order, capacity))
        result = gemm.call(problem, workspace, gemm_stream, dprob=dprob)
        torch.cuda.synchronize()
        results[order] = {name: value.clone() for name, value in gemm.outputs(problem, result).items()}
    return gemm, expected, results
