# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the graph block of a prompt pass of the model sample (``samples/models``): the two projections of a
linear-attention layer on a graph the sample builds itself with cuDNN Frontend's public graph API
(``fe.batch_invariant_matmul_fp8``, ``providers/fe_graph.py``) -- the multiply of the stored 8-bit codes and the product
of the two static scales, under the numerical note ``BATCH_INVARIANT`` -- at the rows of a pass behind the decode step's
own rows.

A stand-in for the package runs here: a graph that records what the adapter declares, plans nothing and, when it is
executed, computes the reference multiply's arithmetic on the tensors it is handed.  With it these tests hold
everything of the block but the engine's own arithmetic, which the GPU cells of ``test/python/linear_attention/frost``
judge in the band of the rows:

* the rows: every row count of a pass, from 2 to 8,192, is served by exactly one row of a stack or by the chain -- no
  gap, no overlap --; what a row names; where the chain serves; what no row serves;
* the plan of a pass on stated device facts: the adapters, the table lines, the kernels the kernel check expects at
  every call, and what the adapter declines when it is asked;
* the merge rule: the graph's rows name the weight the graph reads with one scale (``one_scale``); a plan under the
  default rule has the graph, a plan under a rule that keeps one scale per weight row the chain, by name;
* the adapter on the stand-in: the graph as it is declared -- the tensors with their shapes, strides and types, the
  three operations, the note --, built once per row count and weight shape and before any call, its engine read back
  and held; the stored weight handed over as a view, no copy; and every decline: another engine, a graph nothing
  plans, a call at another row count than its plan's, a block no plan checked, a weight in another form; a graph
  kept under the name the tensors of its device state, also where its plan was handed ``cuda`` with no ordinal; the
  elements of the two scales made before the first call, from the scales the family states for the block's calls,
  and a call that makes no tensor and declines a scale nobody stated, by the block and the call site;
* the checks of a pass whose projections run the adapter: one line per row in the band of the rows, a planted fault
  in each multiply failing its own line alone;
* the kernel check of a traced pass on written-out records: a call of the graph is held to the kernels of ITS
  engine -- a kernel of another operation's engine in it fails, and so does the graph's kernel anywhere else;
* the kernel check of the FIRST pass of a plan, on a seeded model whose scales are not 1.0, with a stand-in for the
  profiler that writes what each call of the graph did: a kernel of the engine and nothing else, for the plan of the
  load and for one resolved behind it;
* the lines the table renders of the rows for a README (``configs.readme_table``): the graph's from the first row
  count of each row, and the line of the row in front of it below;
* the bf16 multiply beside the block (``fe_graph.MatmulBf16Graph``), which makes the gate values of a linear-attention
  layer of a pass: the graph of one operation as it is declared, both operands read where they stand, and every decline.

No GPU, no weights on disk, no profiler."""

import contextlib
import dataclasses
import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

pytestmark = [pytest.mark.L0]

MODELS = Path(__file__).resolve().parents[3] / "samples" / "models"
LA, FA = "linear_attention", "full_attention"
ROUTE = "prompt-pass"
IN, OUT, RECURRENCE = "projection.fp8.in", "projection.fp8.out", "linear_attention.prompt"
IN_SITE, OUT_SITE = "linear_attention.qkvz", "linear_attention.out"
KEY, CHAIN_KEY = "fe.batch_invariant_matmul_fp8", "torch_ref.linear"
ENTRY_KEY, LIBRARY_KEY = "fe.fp8_projection_decode", "flashinfer.bmm_fp8"  # the decode step's rows, in front of the graph's
ENTRY = "cudnn.pygraph matmul x two scalar scales, numerical note BATCH_INVARIANT"
ENGINE = "batch_invariant_gemm"
BAND = "bf16_rounding"
BYTE_LINES = ["recurrent state", "history", "attention cache", "last rows", "first new token"]
PUBLISHED = {IN: (16384, 5120), OUT: (5120, 6144)}  # the weight of each multiply at the published widths: out features x in features
TINY = {IN: (48, 64), OUT: (64, 16)}  # ... and at the widths of the small model of these tests
# a kernel of the graph's engine, by the name a profiler record carries: it names the tile of its multiply
KERNEL = (
    "cudnn_kernel_cutlass_kernel_cudnngemmbatch_invariant_quantizedkernelScaledBlockGemm_object_at__TiledMMA_ThrLayoutVMNK21111000_PermutationMNK____"
    "MMAAtom_ThrID21_ShapeMNK25625632_TVLayoutA2128321_0"
)
OTHER_ENGINE = "cudnn_kernel_cutlass_frost_gdn_prefill_bf16_h16x48_d128"  # a kernel of another operation's engine
AROUND = "cudnn_kernel_cutlass_frost_state_snapshot"  # a kernel of cuDNN Frontend that no entry names
CHAIN_KERNEL = "void at::native::(anonymous namespace)::elementwise_kernel<at::native::mul>(int)"
FILL_KERNEL = (  # what ``torch.full`` launches on a device, as a profile names it
    "void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<float>, std::array<char*, 1ul> >"
    "(int, at::native::FillFunctor<float>, std::array<char*, 1ul>)"
)
GATHER = "void at::native::(anonymous namespace)::indexSelectLargeIndex<float, int>(int)"
#: the blocks of the MLP and of the head, the block of an attention layer and the add + RMSNorm + quantise, which have kernel rows of
#: a pass of their own (``test_model_samples_prompt_mlp_head.py``, ``test_model_samples_prompt_block.py``,
#: ``test_model_samples_prompt_norm.py``): where a test of this module states the whole list of what serves a pass, or writes out the
#: launches of one, they are held to their chains.  A pass with the norm's row AND the graph's rows is planned in the norm's module.
BEHIND = ("mlp.gate_up", "mlp.down", "attention.prompt", "output_head.quantize", "output_head", "add_norm_quantize")
#: the row of the linear-attention block that runs the public operation alone, between the chain's functions: the default row of a
#: pass runs the conv and the gated norm on their entries beside it (``test_model_samples_prompt_layer.py``)
OPERATION_KEY = "fe.gated_delta_net+torch_ref.gdn_chains"


@pytest.fixture(scope="module", autouse=True)
def helper_layer():
    """``samples/models`` on ``sys.path`` for this module only: the path and every ``model_samples`` module leave with it."""
    sys.path.insert(0, str(MODELS))
    yield
    sys.path.remove(str(MODELS))
    for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
        del sys.modules[name]


@pytest.fixture(autouse=True)
def no_graph_is_kept(helper_layer):
    """The graphs of the process are the adapter's own cache: each test starts with none and leaves none behind."""
    from model_samples.providers import fe_graph

    fe_graph._GRAPHS.clear(), fe_graph._BF16_GRAPHS.clear()
    yield
    fe_graph._GRAPHS.clear(), fe_graph._BF16_GRAPHS.clear()


# ---------------------------------------------------------------------- the stand-in package
class _Tensor:
    """A tensor of the stand-in graph: what the adapter declared of it."""

    def __init__(self, name="", dim=(), stride=(), data_type=None):
        self.name, self.dim, self.stride, self.data_type, self.output = name, list(dim), list(stride), data_type, False

    def set_output(self, flag):
        self.output = bool(flag)
        return self

    def set_data_type(self, kind):
        self.data_type = kind
        return self


class _Graph:
    """A graph of the stand-in package: it records its declaration, is planned by ``build`` as the package says, and
    executes the reference multiply's arithmetic on the tensors it is handed -- the code values of both operands
    accumulated in fp64, the product of the two scale elements applied to the sums, one rounding to bf16."""

    def __init__(self, package, **kinds):
        self.package, self.kinds, self.tensors, self.nodes, self.notes, self.built = package, kinds, {}, [], None, False
        package.graphs.append(self)

    def tensor(self, name, dim, stride, data_type):
        self.tensors[name] = _Tensor(name, dim, stride, data_type)
        return self.tensors[name]

    def matmul(self, A, B):
        self.nodes.append(("matmul", A, B, _Tensor("product")))
        return self.nodes[-1][-1]

    def mul(self, a, b):
        self.nodes.append(("mul", a, b, _Tensor(f"scaled {len(self.nodes)}")))
        return self.nodes[-1][-1]

    def select_numeric_notes(self, notes):
        self.notes = list(notes)

    def build(self):
        if self.package.decline is not None:
            raise self.package.decline
        self.built = True

    @property
    def selected_engine(self):
        return types.SimpleNamespace(name=self.package.engine) if self.built else None

    def get_workspace_size(self):
        return self.package.workspace

    def execute(self, pack, workspace):
        if self.package.refuse is not None:
            raise self.package.refuse
        named = self.tensors
        activation, weight = pack[named["activation"]], pack[named["weight"]]
        # a graph of the multiply alone declares no scale element: its sums are the output
        scales = tuple(pack[named[name]] for name in ("activation_scale", "weight_scale") if name in named)
        out = pack[self.nodes[-1][-1]]
        self.package.handed.append((activation, weight, *scales, out, workspace))
        product = activation.to(torch.float64) @ weight.to(torch.float64)
        if scales:
            product = product * (float(scales[0]) * float(scales[1]))
        if self.package.spoil is not None:
            product = self.package.spoil(tuple(weight.shape), product)
        out.copy_(product.to(torch.bfloat16))


def _package(engine=ENGINE, workspace=0):
    """A stand-in for the installed package, as far as the adapter reads it."""

    class NotSupported(Exception):
        """The graph's own "not supported": none of ``NotImplementedError``."""

    package = types.SimpleNamespace(
        __version__="a stand-in",
        data_type=types.SimpleNamespace(FLOAT="FLOAT", FP8_E4M3="FP8_E4M3", BFLOAT16="BFLOAT16"),
        numerical_note=types.SimpleNamespace(BATCH_INVARIANT="BATCH_INVARIANT"),
        cudnnGraphNotSupportedError=NotSupported,
        engine=engine,
        workspace=workspace,
        decline=None,  # what ``build`` raises
        refuse=None,  # what ``execute`` raises
        spoil=None,  # ``spoil(weight shape, product)``: a planted fault of one multiply
        unmet=False,  # whether the installation lacks the engine's toolchain target
        graphs=[],
        handed=[],
    )
    package.pygraph = lambda **kinds: _Graph(package, **kinds)
    return package


def _adapter(package):
    """The adapter on ``package``: on the CPU, where no device is made the current one, and asking nothing of the
    installation.  A plan of a CPU session states no device memory; this one builds as a plan on a device does."""
    from model_samples.providers import fe_graph

    class OnAStandIn(fe_graph.MatmulFp8GraphBlock):
        first_use_devices = ("cpu",)

        def _cudnn(self):
            return package

        def _on(self, device):
            return contextlib.nullcontext()

        def _installed(self):
            return None

        def _unmet(self):
            return package.unmet

        def first_use(self, sequences, tokens):
            self.facts = dataclasses.replace(self.facts, total_bytes=self.facts.total_bytes or 1 << 30)
            super().first_use(sequences, tokens)

    return OnAStandIn


def _tiny_model(kinds=(LA, FA, LA)):
    from model_samples.qwen_dense import Geometry, QwenDense

    geometry = Geometry(
        layer_kinds=kinds,
        hidden=64,
        vocab=272,
        mlp=96,
        la_key_heads=1,
        la_value_heads=2,
        la_head_dim=8,
        attn_heads=4,
        attn_kv_heads=2,
        attn_head_dim=8,
        rotary_dim=4,
    )
    return QwenDense(geometry, reductions=("tiny geometry",))


@contextlib.contextmanager
def _the_graph_rows_run_on(package, first=None):
    """Inside: the graph's rows of the two projections serve every GPU class and the small model's weight shapes, and
    their adapter is the real one on ``package``.  ``first``: the first row count of both rows (default: the table's)."""
    from model_samples import providers
    from model_samples.providers import fe_graph
    from model_samples.qwen_dense import configs

    fe_graph._GRAPHS.clear()  # the graphs of the process are of ONE package: another stand-in starts with none
    table, registry = configs.PROMPT_PROVIDERS, providers.factories
    declared = {block: list(table[block]) for block in (IN, OUT)}
    for block, site in ((IN, IN_SITE), (OUT, OUT_SITE)):
        fields = tuple(zip(("OUT_FEATURES", "IN_FEATURES"), TINY[block]))
        for index, row in enumerate(table[block]):
            if row.key == KEY:
                rows = row.rows if first is None else (first, row.rows[1])
                table[block][index] = dataclasses.replace(row, classes=("any",), widths=(), sites=((site, fields),), rows=rows)
    providers.factories = lambda: dict(registry(), **{KEY: _adapter(package)})
    try:
        yield
    finally:
        for block, rows in declared.items():
            table[block][:] = rows
        providers.factories = registry


def _pair(sequences, capacity, **more):
    """Two sessions of the small model on one load, on the CPU: one feeds its prompt through decode steps of the reference
    stack, the other in prompt passes that are planned on the stack ``native`` -- so the graph's rows serve them where
    their row counts hold the pass -- while its decode steps stay the reference stack's.  -> ``(decode, passes)``,
    loaded; to be used inside ``_the_graph_rows_run_on``."""
    from model_samples import Session, TextIO

    class PassesOnTheRows(Session):
        def _resolve(self, tokens, model=None, overrides=None, stack=None, **named):
            if model is not None and model is self.pass_model and stack is None:  # a pass of this session, not its reference plan
                stack = "native"
            return super()._resolve(tokens, model, overrides, stack, **named)

    model = _tiny_model()
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=sequences, stack="reference", device="cpu", capacity=capacity)
    decode = Session(model, text, **common)
    passes = PassesOnTheRows(model, text, share=decode, prefill=ROUTE, **common, **more)
    decode.plan_table([passes])
    decode.load()
    passes.load()
    return decode, passes


def _prompts(sequences, tokens, seed=1, vocab=272):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (tokens,), generator=generator) for _ in range(sequences)]


def _line(checks, name):
    return next((line for line in checks.lines if line.startswith(f"  {name} ")), "")


def _verdicts(checks):
    """Line name -> the verdict the line ends in, for every line of a comparison behind its first."""
    return {line[2:20].strip(): line.rsplit("    ", 1)[-1] for line in checks.lines[1:] if line.startswith("  ") and not line.startswith("    ")}


def _judged(checks, block):
    """The lines of ``block`` under ``blocks of a pass``."""
    return [line for line in checks.lines if line.startswith(f"    {block} ")]


def _block(package, block=OUT, rows=64, facts=None, shape=None, **options):
    """The adapter of ``block``'s graph row on ``package``, for a pass of ``rows`` rows of one sequence on a stated device
    with its memory: checked by its plan, not yet built.  ``shape``: another weight shape than the published one."""
    from model_samples.blocks import DeviceFacts
    from model_samples.qwen_dense import QwenDense, configs

    row = next(row for row in configs.PROMPT_PROVIDERS[block] if row.key == KEY)
    if shape is not None:
        row = dataclasses.replace(row, sites=((row.sites[0][0], tuple(zip(("OUT_FEATURES", "IN_FEATURES"), shape))),))
    facts = DeviceFacts((10, 0), "a stated device", 152, 1 << 34, 1 << 34) if facts is None else facts
    made = _adapter(package)(row, QwenDense().pass_model(), facts, {"device": "cpu", **options})
    made.check_support(1, rows)
    return made


def _operands(rows, shape, seed=2, scales=(0.03125, 0.0078125)):
    """``(qx, weight)`` of a call: 8-bit codes of a normal draw with one scale each, the weight with its stored codes and
    the bf16 copy of their values, as a load of a session with a pass keeps both."""
    from model_samples.weights import Dequantized, ScaledTensor

    n, k = shape
    generator = torch.Generator().manual_seed(seed)
    e4m3 = torch.float8_e4m3fn
    codes = torch.randn(rows, k, generator=generator).to(e4m3).view(torch.uint8)
    stored = torch.randn(n, k, generator=generator).to(e4m3).view(torch.uint8)
    return ScaledTensor(codes, scales[0]), Dequantized(stored.view(e4m3).to(torch.bfloat16), scales[1], ScaledTensor(stored, scales[1]))


# ---------------------------------------------------------------------- the rows
@pytest.mark.cpu_only_test
def test_every_row_count_of_a_pass_is_served_by_exactly_one_row_or_by_the_chain():
    """The table of a pass has, for each projection, the decode step's row, the graph's row behind it and the chain.
    On compute capability 10.0, 10.3 and 10.7, in each of the two stacks that have the rows, every row count from 2 to 8,192 is
    held by exactly one row above the chain or by none -- then the chain serves: the ranges do not overlap and leave
    no row count out.  The graph's row is where the table says: from ``GRAPH_IN_FIRST`` rows for the in-projection,
    right behind the entry's last, and from ``GRAPH_OUT_FIRST`` rows of the stack for the out-projection, to the rows
    of a pass.  What counts is the rows of a pass, never its tokens.  On every other stack and GPU class -- a class
    of 10.x the rows do not name included -- and for a model of other widths the chain serves; a pass of more rows
    than a pass has is no row's."""
    from model_samples import blocks, providers, tie_out
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe_graph
    from model_samples.qwen_dense import QwenDense, configs

    table, last = configs.PROMPT_PROVIDERS, configs.PASS_ROWS
    named, others = ((10, 0), (10, 3), (10, 7)), ((9, 0), (10, 1), (10, 2), (8, 0), (12, 0))
    assert providers.factories()[KEY] is fe_graph.MatmulFp8GraphBlock and providers.ENTRY_NAMES[KEY] == ENTRY and KEY in providers.KEYS
    assert configs.GRAPH_IN_FIRST == 33 and set(configs.GRAPH_OUT_FIRST) == {"native", "fe-entries"} == set(configs.CHECKED_STACKS)
    assert all(2 <= first <= last for first in configs.GRAPH_OUT_FIRST.values())
    firsts = {IN: {stack: configs.GRAPH_IN_FIRST for stack in configs.CHECKED_STACKS}, OUT: dict(configs.GRAPH_OUT_FIRST)}
    for block, site in ((IN, IN_SITE), (OUT, OUT_SITE)):
        rows = [row for row in table[block] if row.key == KEY]
        assert rows and [row.key for row in table[block]][-1] == CHAIN_KEY and table[block][-1].fallback == "reference chain"
        assert sorted(stack for row in rows for stack in row.stacks) == sorted(firsts[block]), "each stack has one row of the graph"
        for row in rows:
            first = row.rows[0]
            assert all(firsts[block][stack] == first for stack in row.stacks), "the stacks of a row start at its first row count"
            assert (row.classes, row.sequences, row.tokens, row.rows) == (("cc10.0", "cc10.3", "cc10.7"), (1, None), (2, None), (first, last))
            assert (row.band, row.fallback, row.form, row.measured, row.batch_invariant) == (BAND, "", (), (), ()) and row.band in tie_out.BANDS
            assert row.serves == f"rows {first:,}-{last:,}" and row.sites == ((site, tuple(zip(fe_graph.SHAPE_FIELDS, PUBLISHED[block]))),)
            assert row.one_scale == (site,) and row.serves_merge(None) and row.serves_merge(None, "largest_scale") and not row.serves_merge(None, "own_scale")
            assert all(row.serves_class(cc) for cc in named)
            assert not any(row.serves_class(cc) for cc in others), "the classes the row names, each by its name, and no more"
    assert next(row for row in table[IN] if row.key == ENTRY_KEY).rows == (2, configs.GRAPH_IN_FIRST - 1), "the entry's row ends in front of it"
    assert next(row for row in table[OUT] if row.key == LIBRARY_KEY).rows == (2, configs.GRAPH_OUT_FIRST["native"] - 1)
    assert all(row.one_scale == () for block in (IN, OUT) for row in table[block] if row.key != KEY), "the graph's rows alone name a weight"

    published, tiny = QwenDense().pass_model(), _tiny_model().pass_model()

    def selected(block, cc, sequences, tokens, stack, model=published):
        return blocks.select_row(block, table[block], DeviceFacts(cc), sequences, tokens, stack, None, model).key

    in_front = {(IN, "native"): ENTRY_KEY, (IN, "fe-entries"): ENTRY_KEY, (OUT, "native"): LIBRARY_KEY, (OUT, "fe-entries"): CHAIN_KEY}
    for (block, stack), below in in_front.items():
        first = firsts[block][stack]
        above = [row for row in table[block] if stack in row.stacks and not row.fallback]
        for count in range(2, last + 1):
            holding = [row.key for row in above if row.serves_run(1, count)]
            assert len(holding) == (0 if below == CHAIN_KEY and count < first else 1), (block, stack, count, holding)
            assert selected(block, (10, 0), 1, count, stack) == (below if count < first else KEY), (block, stack, count)
        # the other two classes the rows name: the same row at the row counts on either side of each row's first and last
        for cc in named[1:]:
            for count in (2, first - 1, first, first + 1, 1024, last):
                assert selected(block, cc, 1, count, stack) == selected(block, (10, 0), 1, count, stack), (block, stack, cc, count)
        # rows, not tokens: the same row count of several sequences
        for sequences, tokens in ((2, first // 2), (first, 2) if first % 2 == 0 else (1, first), (16, 512), (128, 64)):
            if sequences * tokens >= first:
                assert selected(block, (10, 0), sequences, tokens, stack) == KEY, (block, stack, sequences, tokens)
        assert selected(block, (10, 0), 1, first - 1, stack) != KEY and selected(block, (10, 0), 1, 1, stack) == CHAIN_KEY
        # what no row serves: more rows than a pass has
        with pytest.raises(NotImplementedError, match=rf"this run has 1 sequences x {last + 1} tokens per sequence$"):
            selected(block, (10, 0), 1, last + 1, stack)
    # where the chain serves: the other stacks, the other GPU classes -- a 10.x class the rows do not name included --, a model of other widths
    for block in (IN, OUT):
        for count in (2, 33, 64, 1024, last):
            for stack in ("fe-cublas", "reference"):
                assert selected(block, (10, 0), 1, count, stack) == CHAIN_KEY, (block, stack, count)
            for cc in others:
                assert all(selected(block, cc, 1, count, stack) == CHAIN_KEY for stack in configs.EVERY), (block, cc, count)
            assert selected(block, (10, 0), 1, count, "native", model=tiny) == CHAIN_KEY, "a model of other widths than the weight the row names"


@pytest.mark.cpu_only_test
def test_the_plan_of_a_pass_on_the_graph_on_stated_device_facts(monkeypatch):
    """A dry plan of a pass of the published model on compute capability 10.0: the longest pass of one sequence has both
    projections on the graph's adapter in both stacks, with the weight shape of its one call site, the stored 8-bit
    codes as its weight and one line each in the plan's table.  The kernel table says how the row is checked -- by
    name, at least one kernel of the engine a call -- and prints the form of the one call site whole; the kernel check
    expects that engine at every call of both.  What the adapter declines when it is asked: a part of one token, a
    merge rule that keeps a scale per weight row -- asked directly: a plan under such a rule never builds it --, an
    installation without the note or below the toolchain floor -- each a SKIP by name --, and a row that names a field
    the graph does not take, a wrong table."""
    import importlib.metadata as metadata

    from model_samples import blocks, census, loop
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe, fe_graph
    from model_samples.qwen_dense import QwenDense, configs

    passes = QwenDense().pass_model()
    table = configs.PROMPT_PROVIDERS
    # the linear-attention block, the MLP, the attention layer, the head and the norm on their chains: their rows are not this module's
    on_chain = {RECURRENCE: "torch_ref.gdn_prompt", **{block: table[block][-1].key for block in BEHIND}}

    def planned(sequences, tokens, stack="native", facts=DeviceFacts((10, 0)), **options):
        return blocks.plan(table, passes.regimes, facts, sequences, tokens, stack, on_chain, model=passes, options=options or None, source=passes.table_source)

    for stack in configs.CHECKED_STACKS:
        longest = planned(1, passes.chunk(1), stack)
        assert passes.chunk(1) == 8192 and (longest.rows[IN].key, longest.rows[OUT].key) == (KEY, KEY), stack
        for block, site in ((IN, IN_SITE), (OUT, OUT_SITE)):
            made = longest[block]
            assert type(made) is fe_graph.MatmulFp8GraphBlock and (made.provider, made.entry, made.compiles) == ("cuDNN FE", ENTRY, True)
            assert made.stored_weights and made.stored_layout is None, "the stored codes as the checkpoint has them: no layout of the block's own"
            assert made._shape(site) == PUBLISHED[block] and made._sites() == (site,) and made._rows == 8192
            assert [(kernel.id, kernel.origin, kernel.relation, kernel.launches) for kernel in made.kernels] == [(ENGINE, "cuDNN FE", "engine", None)]
            assert not made.captures and made.serving() == ("", ()), "a pass is not recorded; nothing served yet"
        lines = {line.split()[0]: line for line in longest.table().splitlines()[2:13]}
        assert lines[IN].split()[1:4] == ["48", "cuDNN", "FE"] and f"  {ENTRY}  " in lines[IN] and "  rows 33-8,192  " in lines[IN]
        assert lines[OUT].split()[1:4] == ["48", "cuDNN", "FE"] and f"  rows {configs.GRAPH_OUT_FIRST[stack]}-8,192  " in lines[OUT]
        served = loop.served_by(longest)
        assert served["kernels"] == [IN, OUT] and not served["copies"] and loop.pass_fallbacks(served), "other blocks stay on a fallback row"
        said = census.table(longest)
        for block in (IN, OUT):
            n, k = PUBLISHED[block]
            line = next(line for line in said.splitlines() if line.split()[:1] == [block])
            assert f"  {ENTRY} [OUT_FEATURES {n}, IN_FEATURES {k}]  " in line and f"  {ENGINE}  " in line and "forms, by call site" not in line
            assert line.endswith("by name, at least one a call: the operation's own plan, printed")
        assert f"  {IN} at {IN_SITE}:" not in said, "a row with one call site prints its form on its line"
        sites = [site for site in census.expected(longest, passes) if site.block in (IN, OUT)]
        assert len(sites) == 96 and all(site.facts is None and not site.wrong and site.entry == ENTRY for site in sites)
        assert {(site.block, site.site) for site in sites} == {(IN, IN_SITE), (OUT, OUT_SITE)}
        assert all([(kernel.id, kernel.relation) for kernel in site.kernels] == [(ENGINE, "engine")] for site in sites)

    # what the adapter declines while a run is planned
    made = planned(1, 64)[OUT]
    with pytest.raises(NotImplementedError, match="serves a prompt pass of two tokens per sequence or more; a part of one is a decode step"):
        made.check_support(1, 1)
    # the in-projection's weight is merged from several stored tensors: a rule that keeps each part's scale leaves it one per row.
    # Which weights a rule leaves one scale is the family's to say, per call site; the model of a pass does not say, so the adapter
    # of a pass under another rule than the default says no for both multiplies: nothing is assumed of a weight.  It is asked
    # directly here: the rows of the table name the weight they take with one scale, so a plan under another rule builds the chain (the merge rule, below)
    family = passes.model
    assert family.scale_per_row(IN_SITE, "own_scale") and not family.scale_per_row(OUT_SITE, "own_scale") and not family.scale_per_row(IN_SITE, "largest_scale")
    assert not hasattr(passes, "scale_per_row")
    declined = f"^{ENTRY} takes one scale per weight; the merge rule 'own_scale' keeps one per weight row"
    for block in (IN, OUT):
        row = next(row for row in table[block] if row.key == KEY)
        with pytest.raises(NotImplementedError, match=declined):
            fe_graph.MatmulFp8GraphBlock(row, passes, DeviceFacts((10, 0)), {"merge_rule": "own_scale"}).check_support(1, 64)
        fe_graph.MatmulFp8GraphBlock(row, passes, DeviceFacts((10, 0)), {"merge_rule": "largest_scale"}).check_support(1, 64)
    installed = metadata.version
    monkeypatch.setattr(metadata, "version", lambda name: "4.7.9" if name == "nvidia-cutlass-dsl" else installed(name))
    assert fe.DSL_FLOOR == (4, 8, 0)
    with pytest.raises(NotImplementedError, match=rf"{ENTRY} needs nvidia-cutlass-dsl >= 4\.8\.0; this is 4\.7\.9$"):
        planned(1, 64)
    monkeypatch.setattr(metadata, "version", lambda name: "4.8.0" if name == "nvidia-cutlass-dsl" else installed(name))
    monkeypatch.setattr(fe_graph.MatmulFp8GraphBlock, "_cudnn", lambda self: types.SimpleNamespace(__version__="1.0.0", data_type=cudnn.data_type))
    with pytest.raises(
        NotImplementedError, match="needs nvidia-cudnn-frontend whose graph takes the numerical note BATCH_INVARIANT on 8-bit operands; this is 1.0.0"
    ):
        planned(1, 64)
    monkeypatch.undo()
    # a wrong table: a field the graph does not take, and a shape that is left out
    row = next(row for row in table[OUT] if row.key == KEY)
    for fields, said in (
        ((("OUT_FEATURES", 5120), ("IN_FEATURES", 6144), ("TOKEN_TILE", 64)), "names TOKEN_TILE"),
        ((("OUT_FEATURES", 5120),), "does not name IN_FEATURES"),
    ):
        wrong = dataclasses.replace(row, sites=((OUT_SITE, fields),))
        with pytest.raises(
            ValueError, match=rf"provider row {KEY}: its form at {OUT_SITE} {said}; this adapter builds its graph from OUT_FEATURES, IN_FEATURES"
        ):
            fe_graph.MatmulFp8GraphBlock(wrong, passes, DeviceFacts((10, 0)), {}).check_support(1, 64)


# ---------------------------------------------------------------------- the merge rule
@pytest.mark.cpu_only_test
def test_the_graph_serves_the_default_merge_rule_and_the_chain_a_rule_that_keeps_one_scale_per_weight_row(monkeypatch):
    """The graph reads ONE scale per operand, so its rows name the call site whose merged weight they take with one
    (``ProviderRow.one_scale``): which runs a row serves is data of the table, asked before an adapter is built.
    Accept: under ``largest_scale``, the default, the plan of a pass has the graph's row for both projections.  Reject:
    under ``own_scale``, which keeps one scale per weight row, the graph's row is no row of the run and the chain
    behind it serves, by name and with the reason a table prints, in both stacks -- no adapter of the graph is built,
    the plan keeps why the row was passed over (``declined``), and a row in
    front of the graph's is asked as before.  A session on the route ``prompt-pass`` with that rule and the step's
    in-projection on another row plans, and what it says serves its pass names the chain for both projections.  A
    selection no row serves by its rule says so in the selection's words, with no adapter built: a table with the
    graph's row alone, and a caller who names the row.  Stated device facts, no load."""
    from model_samples import Session, TextIO, blocks, loop
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe_graph
    from model_samples.qwen_dense import QwenDense, configs

    full = QwenDense()
    passes = full.pass_model()
    table = configs.PROMPT_PROVIDERS
    # the linear-attention block, the MLP, the attention layer, the head and the norm on their chains: their rows are not this module's
    on_chain = {RECURRENCE: "torch_ref.gdn_prompt", **{block: table[block][-1].key for block in BEHIND}}

    def planned(tokens, stack, merge_rule=None, **named):
        options = None if merge_rule is None else {"merge_rule": merge_rule}
        return blocks.plan(
            table, passes.regimes, DeviceFacts((10, 0)), 1, tokens, stack, {**on_chain, **named}, model=passes, options=options, source=passes.table_source
        )

    def keys(plan):
        return plan.rows[IN].key, plan.rows[OUT].key

    # the sentence of the graph's row: of a plan that passed the row over, and of a selection no row serves
    passed_over = f"{ENTRY} takes one scale per weight; the merge rule 'own_scale' keeps one per weight row"
    for stack in configs.CHECKED_STACKS:
        for tokens in (configs.GRAPH_OUT_FIRST[stack], 1024, passes.chunk(1)):
            # accept: the default rule, named or not
            assert keys(planned(tokens, stack)) == keys(planned(tokens, stack, "largest_scale")) == (KEY, KEY), (stack, tokens)
            # reject: the graph's row is not the run's -- the chain behind it is, by name, and no adapter of the graph is built
            ruled = planned(tokens, stack, "own_scale")
            assert keys(ruled) == (CHAIN_KEY, CHAIN_KEY), (stack, tokens)
            assert all(ruled.rows[block].fallback == "reference chain" and type(ruled[block]) is not fe_graph.MatmulFp8GraphBlock for block in (IN, OUT))
            assert all(ruled.declined[block] == passed_over for block in (IN, OUT)), "why the graph's row was passed over, in the row that serves"
            served = loop.served_by(ruled)
            assert not {IN, OUT} & set(served["kernels"]) and {IN, OUT} <= set(served["chains"]), "the lists of a run name the chain"
        # a row in front of the graph's names no such weight: one row past the entry's last the out-projection is where it was
        below = LIBRARY_KEY if stack == "native" else CHAIN_KEY
        assert keys(planned(configs.GRAPH_IN_FIRST, stack)) == (KEY, below) and keys(planned(configs.GRAPH_IN_FIRST, stack, "own_scale")) == (CHAIN_KEY, below)

    # the selection alone, on the table as it is
    def selected(block, tokens, **rule):
        return blocks.select_row(block, table[block], DeviceFacts((10, 0)), 1, tokens, "native", None, passes, **rule).key

    for block in (IN, OUT):
        assert selected(block, 64) == selected(block, 64, merge_rule="largest_scale") == KEY and selected(block, 64, merge_rule="own_scale") == CHAIN_KEY
    # a selection no row serves by its rule: said by the selection, in the words of the row
    unserved = f'^{passed_over}: load with the merge rule "largest_scale", or select another declared row of the block with --provider$'
    alone = {OUT: [row for row in table[OUT] if row.key == KEY]}
    with pytest.raises(NotImplementedError, match=unserved):
        blocks.plan(alone, passes.regimes, DeviceFacts((10, 0)), 1, 64, "native", model=passes, options={"merge_rule": "own_scale"})
    assert blocks.plan(alone, passes.regimes, DeviceFacts((10, 0)), 1, 64, "native", model=passes).rows[OUT].key == KEY
    for block in (IN, OUT):
        with pytest.raises(NotImplementedError, match=unserved):
            planned(64, "native", "own_scale", **{block: KEY})  # a caller who names the row: a key does not widen what a row serves
        assert planned(64, "native", "largest_scale", **{block: KEY}).rows[block].key == KEY

    # a session with that rule: the step's in-projection on another row (its own entry takes one scale per weight), the pass on the chains
    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 0, 200 << 30)))
    monkeypatch.setattr(blocks.Plan, "memory", lambda self, need, *more: "sentence")
    monkeypatch.setattr(blocks.Plan, "first_use", lambda self: None)
    text = TextIO.synthetic(full.geometry.vocab)

    def session(stack, merge_rule):
        made = Session(
            full, text, sequences=1, stack=stack, device="cuda:0", capacity=600, prefill=ROUTE, overrides={IN: "cublas.bf16_dequantized"}, merge_rule=merge_rule
        )
        made.plan_table()
        return made

    for stack in configs.CHECKED_STACKS:
        default, ruled = session(stack, "largest_scale"), session(stack, "own_scale")
        assert default.pass_chunk == ruled.pass_chunk == 8192
        assert keys(default.pass_plans[8192]) == (KEY, KEY) and {IN, OUT} <= set(default.pass_blocks()["kernels"]), stack
        assert keys(ruled.pass_plans[8192]) == (CHAIN_KEY, CHAIN_KEY) and {IN, OUT} <= set(ruled.pass_blocks()["chains"]), stack
        assert IN in default.stored_weights() and IN not in ruled.stored_weights(), "the load keeps the 8-bit codes for the graph alone"
        # the block of an attention layer asks the load for the in-projection of ITS call site in its own band order; the graph names no
        # weight row, so the run has one row order of that weight -- and with a graph that multiplied on one row order alone, a wrong table
        assert f"{IN} at full_attention.qkv" in default.stored_layouts() and IN not in default.stored_layouts(), stack
        with monkeypatch.context() as fixed:
            fixed.setattr(fe_graph.MatmulFp8GraphBlock, "any_row_order", False)
            wrong = rf"^the provider table is wrong: two plans of this run multiply on two layouts of the stored weight of {IN} at full_attention\.qkv "
            with pytest.raises(ValueError, match=wrong):
                default.stored_layouts()
        assert {IN, OUT} <= set(loop.pass_fallbacks(ruled.pass_blocks())) and not {IN, OUT} & set(loop.pass_fallbacks(default.pass_blocks()))
        # behind the load a part is asked as its plan asks: one row past the entry's last the in-projection's row is the chain, and no block is moved
        kept = dict(stored=ruled.stored_weights(), uncopied=ruled.uncopied_weights())  # what its load keeps
        ruled.weights = types.SimpleNamespace(**kept, layers=())  # ... of no layer: the gate / up entry of the part's plan is handed the scales of no call
        part = configs.GRAPH_IN_FIRST
        assert ruled._unkept_rows(part, {}) == () and keys(ruled.pass_plan(part)) == (CHAIN_KEY, LIBRARY_KEY if stack == "native" else CHAIN_KEY), stack


# ---------------------------------------------------------------------- the adapter
@pytest.mark.cpu_only_test
def test_the_adapter_declares_the_graph_and_hands_over_the_stored_weight_as_a_view():
    """What the adapter declares, read back from the stand-in: two 8-bit tensors -- the operand ``[rows, K]`` in row
    order and the weight ``[K, N]`` with the strides of the STORED ``[N, K]`` rows --, two fp32 elements for the scales,
    the multiply, the product of the two scales, their product as the bf16 output, the compute types fp32 and the
    numerical note ``BATCH_INVARIANT`` alone.  A plan builds the graph of its rows before any call (``first_use``) and
    once per row count and weight shape for the process; ``compile`` launches it once on zero operands.  A call hands
    over the operand's codes and the stored weight's codes in place -- the weight as its transposed view, no byte
    copied --, the two scales as the fp32 elements made before the call, an output of its own, and returns what the
    graph wrote: the reference multiply's bytes on these operands.  A weight the load kept in another block's row order is multiplied
    on as it is kept, and the rows written on it carry that order (``weights.BandOrderRows``).  Nothing of the
    process's environment is set."""
    from model_samples.providers import fe_graph, torch_ref
    from model_samples.weights import BandOrderRows, BandOrderWeight, Dequantized

    environment = dict(os.environ)
    package = _package(workspace=24)
    made = _block(package, OUT, rows=64)
    assert not package.graphs and not fe_graph._GRAPHS, "a plan that is only checked builds nothing"
    made.first_use(1, 64)
    assert len(package.graphs) == 1 and list(fe_graph._GRAPHS) == [("cpu", 64, 5120, 6144)]
    graph = package.graphs[0]
    kinds = package.data_type
    assert graph.kinds == {"intermediate_data_type": kinds.FLOAT, "compute_data_type": kinds.FLOAT} and graph.built
    declared = {name: (tensor.dim, tensor.stride, tensor.data_type) for name, tensor in graph.tensors.items()}
    assert declared == {
        "activation": ([64, 6144], [6144, 1], kinds.FP8_E4M3),
        "weight": ([6144, 5120], [1, 6144], kinds.FP8_E4M3),  # [K, N] at the strides of the stored [N, K] rows
        "activation_scale": ([1], [1], kinds.FLOAT),
        "weight_scale": ([1], [1], kinds.FLOAT),
    }
    named = graph.tensors
    (first, a, b, product), (second, sa, sb, scale), (third, left, right, out) = graph.nodes
    assert (first, second, third) == ("matmul", "mul", "mul") and (a, b) == (named["activation"], named["weight"])
    assert (sa, sb) == (named["activation_scale"], named["weight_scale"]) and (left, right) == (product, scale)
    assert out.output and out.data_type == kinds.BFLOAT16 and not any(tensor.output for tensor in named.values())
    assert graph.notes == [package.numerical_note.BATCH_INVARIANT], "the one thing the graph asks of its plan"
    built = fe_graph._GRAPHS[("cpu", 64, 5120, 6144)]
    assert built.engine == ENGINE and built.graph is graph and tuple(built.workspace.shape) == (24,) and built.workspace.dtype == torch.uint8

    # once per row count and weight shape, for the process: a second plan of the same pass finds it; another row count is another graph
    again = _block(package, OUT, rows=64)
    again.first_use(1, 64)
    assert len(package.graphs) == 1
    wider = _block(package, OUT, rows=128)
    wider.first_use(1, 128)
    of_in = _block(package, IN, rows=64)
    of_in.first_use(1, 64)
    assert sorted(fe_graph._GRAPHS) == [("cpu", 64, 5120, 6144), ("cpu", 64, 16384, 5120), ("cpu", 128, 5120, 6144)] and len(package.graphs) == 3
    # the first launch, on zero operands and before any pass
    made.compile(1, 64)
    assert len(package.graphs) == 3 and len(package.handed) == 1
    activation, weight, one, other, zeros, workspace = package.handed.pop()
    assert (tuple(activation.shape), tuple(weight.shape), float(one), float(other)) == ((64, 6144), (6144, 5120), 1.0, 1.0)
    assert not activation.view(torch.uint8).any() and not weight.view(torch.uint8).any() and not zeros.any() and workspace is built.workspace

    # a call: the stored codes in place, the elements of its two scales made before it
    qx, weight = _operands(64, PUBLISHED[OUT])
    made.make_scale_elements(OUT, [(qx.scale, weight.stored.scale)])
    out = made(qx, weight, site=OUT_SITE)
    activation, handed, sa, sb, written, workspace = package.handed.pop()
    e4m3 = torch.float8_e4m3fn
    assert activation.dtype == e4m3 and activation.data_ptr() == qx.codes.data_ptr() and tuple(activation.shape) == (64, 6144)
    assert handed.dtype == e4m3 and handed.data_ptr() == weight.stored.codes.data_ptr(), "the stored weight itself: no copy, no second layout"
    assert (tuple(handed.shape), handed.stride()) == ((6144, 5120), (1, 6144)) and not handed.is_contiguous()
    assert (sa.dtype, sb.dtype, tuple(sa.shape), tuple(sb.shape)) == (torch.float32, torch.float32, (1,), (1,))
    assert (float(sa), float(sb)) == (qx.scale, weight.stored.scale) and workspace is built.workspace
    assert out is written and out.dtype == torch.bfloat16 and tuple(out.shape) == (64, 5120) and out.is_contiguous()
    twin = torch_ref.linear(qx, weight, torch.float64)
    assert torch.equal(out, twin), "the stand-in computes the reference multiply on what it is handed: the weight is the right way round"
    assert made.serving() == ("cudnn.pygraph matmul, 64 rows", (("OUT_FEATURES", 5120), ("IN_FEATURES", 6144)))
    # the elements of the scales are the ones made before the first call, the output is each call's own
    second = made(qx, weight, site=OUT_SITE)
    _, _, sa_again, sb_again, _, _ = package.handed.pop()
    assert sa_again is sa and sb_again is sb and second is not out and torch.equal(second, out)
    # a weight the load kept in another block's row order: nothing of the graph names a weight row, so the block multiplies on the codes
    # as they are kept -- the same view, no gather -- and the rows it wrote say whose order their columns stand in
    assert made.any_row_order and made.compared(out) is out, "rows on the checkpoint's order are plain: nothing to carry"
    back = torch.randperm(5120, generator=torch.Generator().manual_seed(5))  # row n of the checkpoint's order is row back[n] of the kept weight
    kept = BandOrderWeight(weight.stored.codes.index_select(0, torch.argsort(back)), weight.stored.scale, back)
    assert torch.equal(kept.row_major().codes, weight.stored.codes) and not torch.equal(kept.codes, weight.stored.codes)
    banded = made(qx, Dequantized(weight.data, weight.scale, kept), site=OUT_SITE)
    _, handed, _, _, _, _ = package.handed.pop()
    assert handed.data_ptr() == kept.codes.data_ptr(), "the weight as the load kept it: no copy, no second layout"
    assert type(banded) is BandOrderRows and banded.back is back and not torch.equal(banded.as_subclass(torch.Tensor), out)
    assert torch.equal(made.compared(banded), out), "the same products, column for column, in the checkpoint's order"
    assert dict(os.environ) == environment, "the adapter sets nothing of the process"


@pytest.mark.cpu_only_test
def test_the_adapter_declines_by_name_and_never_builds_in_a_call():
    """Every decline of the adapter.  While the run is planned (``first_use``): a graph that is planned on another
    engine than the one the row is held to, by both names -- a SKIP --; a graph nothing plans where the installation
    lacks the engine's toolchain target, a SKIP too; and a graph nothing plans on an installation that has it -- then
    the row names rows or a weight shape the engine does not serve, a wrong table, with the graph's own sentence.
    Nothing is kept of a graph that was declined.  In a call: another row count than the plan's -- although a graph of
    that row count exists in the process --, a block no plan checked, a weight without stored codes or with a scale
    per row, an operand that is no static 8-bit tensor, another weight shape, and a decline of the executed graph;
    none of them builds a graph.  A plan on stated device facts without memory, and one for another device type,
    build nothing."""
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe_graph
    from model_samples.weights import Dequantized, ScaledTensor

    # another engine under the note
    package = _package(engine="some_other_engine")
    made = _block(package, OUT, rows=64)
    with pytest.raises(fe_graph.OtherEngine, match=rf"64 rows x weight 5120 x 6144 is planned on some_other_engine under the note .* held to {ENGINE}$"):
        made.first_use(1, 64)
    assert issubclass(fe_graph.OtherEngine, NotImplementedError) and not fe_graph._GRAPHS
    package.engine = ""
    with pytest.raises(fe_graph.OtherEngine, match="is planned on a plan that states no engine of the package under the note"):
        made.first_use(1, 64)
    # a graph nothing plans: the installation's, or the table's
    package = _package()
    made = _block(package, OUT, rows=64)
    for decline in (package.cudnnGraphNotSupportedError("no engine proposed a plan for this graph"), NotImplementedError("the engine needs another target")):
        package.decline, package.unmet = decline, True
        with pytest.raises(NotImplementedError, match=rf"^{ENTRY} declines this installation at its first use: {decline}$"):
            made.first_use(1, 64)
        package.unmet = False
        with pytest.raises(ValueError, match=rf"^the provider table is wrong: the row of {KEY} names 64 rows x weight 5120 x 6144, and no plan .*: {decline}$"):
            made.first_use(1, 64)
    package.decline = RuntimeError("anything else is not a decline")
    with pytest.raises(RuntimeError, match="anything else is not a decline"):
        made.first_use(1, 64)
    assert not fe_graph._GRAPHS, "nothing is kept of a graph that was not planned"
    # a plan on stated device facts without memory, and one for another device type: nothing is built
    package = _package()
    dry = _block(package, OUT, rows=64, facts=DeviceFacts((10, 0)))
    fe_graph.MatmulFp8GraphBlock.first_use(dry, 1, 64)
    elsewhere = _block(package, OUT, rows=64, device="meta")
    elsewhere.first_use(1, 64)
    assert fe_graph.MatmulFp8GraphBlock.first_use_devices == ("cuda",) and not package.graphs and not fe_graph._GRAPHS

    # in a call
    made = _block(package, OUT, rows=64)
    made.first_use(1, 64)
    wider = _block(package, OUT, rows=65)
    wider.first_use(1, 65)
    qx, weight = _operands(64, PUBLISHED[OUT])
    one_more, _ = _operands(65, PUBLISHED[OUT])
    made.make_scale_elements(OUT, [(qx.scale, weight.stored.scale)])
    assert len(package.graphs) == 2 and tuple(made(qx, weight, site=OUT_SITE).shape) == (64, 5120)
    said = "is one graph per row count, built with the plan of its pass; this block is of the plan of a pass of 64 rows and is called with 65 rows: "
    with pytest.raises(ValueError, match=f"^{ENTRY} {said}a pass of another size has a plan, and a graph, of its own"):
        made(one_more, weight, site=OUT_SITE)  # a graph of 65 rows exists in the process: it is another plan's
    unchecked = _adapter(package)(made.row, made.model, made.facts, made.options)
    with pytest.raises(ValueError, match="this block is of the plan of no pass and is called with 64 rows"):
        unchecked(qx, weight, site=OUT_SITE)
    unbuilt = _block(package, OUT, rows=66)  # checked by its plan, its graph not built: a call does not build it
    with pytest.raises(ValueError, match="this block is of the plan of a pass of 66 rows and is called with 66 rows"):
        unbuilt(_operands(66, PUBLISHED[OUT])[0], weight, site=OUT_SITE)
    copy_alone = Dequantized(weight.data, weight.scale)
    with pytest.raises(ValueError, match="multiplies on the stored 8-bit weight with its one scale; the weight of this call has no stored 8-bit codes"):
        made(qx, copy_alone, site=OUT_SITE)
    per_row = Dequantized(weight.data, weight.scale, ScaledTensor(weight.stored.codes, torch.full((5120,), 0.5)))
    with pytest.raises(ValueError, match="the weight of this call has one scale per weight row"):
        made(qx, per_row, site=OUT_SITE)
    with pytest.raises(ValueError, match="multiplies static 8-bit codes; this block is handed one scale per row"):
        made(ScaledTensor(qx.codes, torch.full((64,), 0.5)), weight, site=OUT_SITE)
    with pytest.raises(ValueError, match="multiplies static 8-bit codes; this block is handed Tensor"):
        made(qx.codes, weight, site=OUT_SITE)
    narrow, _ = _operands(64, (5120, 6136))
    with pytest.raises(ValueError, match=r"multiplies rows of 6144 codes by a weight 5120 x 6144, both in row order; this call has an operand \(64, 6136\)"):
        made(narrow, weight, site=OUT_SITE)
    with pytest.raises(ValueError, match=f"^provider row {KEY}: no form for the call site '{IN_SITE}'; the row names {OUT_SITE}$"):
        made(qx, weight, site=IN_SITE)  # the call site of the other multiply: the row names its own alone
    assert len(package.graphs) == 2 and sorted(fe_graph._GRAPHS) == [("cpu", 64, 5120, 6144), ("cpu", 65, 5120, 6144)], "no call built a graph"
    package.refuse = package.cudnnGraphNotSupportedError("the plan does not take these operands")
    with pytest.raises(RuntimeError, match=f"^{ENTRY} declined the operands of this pass: the plan does not take these operands$"):
        made(qx, weight, site=OUT_SITE)
    package.unmet = True
    with pytest.raises(RuntimeError, match=f"^{ENTRY} declines this installation at its first launch: the plan does not take these operands$"):
        made.compile(1, 64)


@pytest.mark.cpu_only_test
def test_a_plan_on_cuda_without_an_ordinal_finds_the_graph_kept_under_the_name_a_tensor_of_the_device_states(monkeypatch):
    """A session of the helper layer may name its device ``cuda``, with no ordinal.  Every tensor made there states the
    ordinal, and a call looks its graph up by the device of its operand.  So a graph is kept under the name of its
    device WITH the ordinal -- for ``cuda`` the current CUDA device's --, whichever of the two names its plan was
    handed: the plan of a session on ``cuda`` and a call on that session's operands are one key.  No GPU is needed
    here: the current device is stated, the graph of that device is a stand-in kept under the name a tensor of it
    states, and a plan that does not find it there builds, which this package refuses."""
    from model_samples.providers import fe_graph

    package = _package()
    package.decline = AssertionError("the plan did not find the graph of its device and builds another")
    on_the_device = str(torch.device("cuda", 1))  # what the operand of a call on that device states
    fe_graph._GRAPHS[(on_the_device, 64, 5120, 6144)] = "the graph of 64 rows on that device"
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    for device in ("cuda", torch.device("cuda"), "cuda:1", torch.device("cuda", 1)):
        made = _block(package, OUT, rows=64, device=device)
        made.first_use_devices = ("cuda",)
        made.first_use(1, 64)  # found: nothing is built
    assert not package.graphs and list(fe_graph._GRAPHS) == [(on_the_device, 64, 5120, 6144)], "one graph of the device under one name"
    # ``cuda`` is the CURRENT device: with another one current, the graph of device 1 is not this plan's
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    elsewhere = _block(package, OUT, rows=64, device="cuda")
    elsewhere.first_use_devices = ("cuda",)
    with pytest.raises(AssertionError, match="^the plan did not find the graph of its device and builds another$"):
        elsewhere.first_use(1, 64)
    assert list(fe_graph._GRAPHS) == [(on_the_device, 64, 5120, 6144)], "nothing is kept of a graph that was not planned"


@pytest.mark.cpu_only_test
def test_a_call_looks_up_the_elements_of_its_scales_and_makes_no_tensor(monkeypatch):
    """The two scales of a call are bound as fp32 elements that exist before the call: whoever holds the plan and the
    weights hands the block the scales of its calls (``make_scale_elements``), and a call looks its two up.  A call
    builds no tensor from a value: every constructor that fills one -- from host values, which is a copy that waits
    for the stream, or on the device, which is a launch of PyTorch's the row does not declare -- is refused here while
    the call runs.  The elements hold the scales as fp32 and are the same objects at every call.  A scale nobody stated
    is declined by the block and the call site, with nothing handed to the graph -- also the 1.0 of the first launch
    (``compile``), whose elements are that launch's own -- and so is every scale of a block no hand-over reached."""
    package = _package()
    made = _block(package, OUT, rows=64)
    made.first_use(1, 64)
    made.compile(1, 64)
    package.handed.clear()
    qx, weight = _operands(64, PUBLISHED[OUT], scales=(0.1, 0.01171875))  # neither is 1.0; the first is no fp32 value
    assert made.scale_elements, "the adapter says that its entry binds its scales as elements"
    made.make_scale_elements(OUT, [(qx.scale, weight.stored.scale), (qx.scale, None)])  # a call's pair; no static scale where one is per row

    def refused(*args, **kwargs):
        raise AssertionError("a call built a tensor from a value")

    with monkeypatch.context() as inside:
        for constructor in ("tensor", "as_tensor", "from_numpy", "full", "ones", "zeros"):
            inside.setattr(torch, constructor, refused)
        made(qx, weight, site=OUT_SITE)
        _, _, sa, sb, _, _ = package.handed.pop()
        made(qx, weight, site=OUT_SITE)
        _, _, sa_again, sb_again, _, _ = package.handed.pop()
        # a scale no hand-over stated: declined by name, nothing made for it and nothing handed to the graph
        for unstated in (1.0, 0.25):  # the scale of the first launch, and any other
            other, _ = _operands(64, PUBLISHED[OUT], scales=(unstated, weight.stored.scale))
            said = rf"^{ENTRY}, {OUT} at {OUT_SITE}: no element on cpu for the static scale {unstated!r}\. The elements of a block's static scales are made "
            with pytest.raises(ValueError, match=said + r"before its first call, .* this block holds 2 on cpu\. A call makes none: "):
                made(other, weight, site=OUT_SITE)
        unreached = _block(package, OUT, rows=64)
        with pytest.raises(ValueError, match=rf"^{ENTRY}, a block no plan handed its scales at {OUT_SITE}: no element on cpu for the static scale 0\.1\. "):
            unreached(qx, weight, site=OUT_SITE)
    assert not package.handed and unreached.serving() == ("", ()), "a declined call reached no graph"
    assert (sa.dtype, sb.dtype, tuple(sa.shape), tuple(sb.shape)) == (torch.float32, torch.float32, (1,), (1,))
    assert torch.equal(sa, torch.tensor([qx.scale], dtype=torch.float32)) and torch.equal(sb, torch.tensor([weight.stored.scale], dtype=torch.float32))
    assert float(sa) != qx.scale and float(sb) == weight.stored.scale, "the scale as fp32: rounded once, where it is no fp32 value"
    assert sa_again is sa and sb_again is sb, "made before the first call, looked up by every call"
    # a second hand-over of the same scales makes nothing: the elements a call binds are the first ones
    made.make_scale_elements(OUT, [(qx.scale, weight.stored.scale)])
    made(qx, weight, site=OUT_SITE)
    _, _, sa_bound, _, _, _ = package.handed.pop()
    assert sa_bound is sa


# ---------------------------------------------------------------------- the checks of a pass
@pytest.mark.cpu_only_test
def test_the_checks_of_a_pass_whose_projections_run_the_graph():
    """``tie_out.prompt_checks`` on a session whose passes run both projections on the adapter, over the stand-in.  The
    plan of each pass size builds the graph of ITS rows at both weight shapes, before the pass; every call of a row is
    judged against its twin -- the chain -- in the band of the row and with the bars of a row-wise block, the chain's
    result goes on, and every byte line is gated against decode steps of the reference stack and passes.  A pass of
    fewer rows than the first of the out-projection's row runs that multiply on its chain and the in-projection on
    the graph."""
    from model_samples import tie_out
    from model_samples.providers import fe_graph

    package = _package()
    with _the_graph_rows_run_on(package):
        decode, passes = _pair(2, 80)
        full = passes.pass_plans[passes.pass_chunk]
        assert (full.rows[IN].key, full.rows[OUT].key) == (KEY, KEY) and passes.weights is not None
        chunk_rows = 2 * passes.pass_chunk
        assert sorted(fe_graph._GRAPHS) == sorted(("cpu", chunk_rows, *TINY[block]) for block in (IN, OUT)), "the full chunk's graphs, built with the load"
        assert [tuple(handed[0].shape)[0] for handed in package.handed] == [chunk_rows] * 2, "... and launched once each on zero operands"
        package.handed.clear()
        # 2 sequences x 40 tokens: 80 rows, on both rows
        checks = tie_out.prompt_checks(passes, decode, _prompts(2, 40, seed=5))
        plan = passes.pass_plans[40]
        assert (plan.rows[IN].key, plan.rows[OUT].key, plan.rows[RECURRENCE].key) == (KEY, KEY, "torch_ref.gdn_prompt")
        assert {("cpu", 80, *TINY[IN]), ("cpu", 80, *TINY[OUT])} <= set(fe_graph._GRAPHS) and len(fe_graph._GRAPHS) == 4
        shapes = [(tuple(handed[0].shape), tuple(handed[1].shape)) for handed in package.handed]
        of_in, of_out = ((80, 64), (64, 48)), ((80, 16), (16, 64))
        assert {shape: shapes.count(shape) for shape in set(shapes)} == {
            of_in: 4,
            of_out: 4,
        }, "the held pass and the pass as the run makes it: one call a layer each"
        verdicts = _verdicts(checks)
        assert checks.judged == 7 and list(verdicts) == ["parts", "position", *BYTE_LINES, "blocks of a pass", "hand-over"], checks.text()
        assert [verdicts[name] for name in ("parts", "position", *BYTE_LINES, "blocks of a pass")] == ["PASS"] * 8, checks.text()
        assert _line(checks, "blocks of a pass").startswith("  blocks of a pass  2 of 2 kernel rows of the passes inside their bands against ")
        for block in (IN, OUT):
            judged = _judged(checks, block)
            assert len(judged) == 1 and judged[0].split()[1:3] == ["2", "calls"] and judged[0].endswith(f"[band: {BAND}]  PASS"), judged
            distance = float(judged[0].split("largest distance ", 1)[1].split(" ", 1)[0])
            assert distance <= 1.0 and "of a pass: the cosine of a row of a bf16 output >= " in judged[0], judged
        assert f"    band {BAND}: {tie_out.BANDS[BAND]}" in checks.lines
        assert (passes.state.position, decode.state.position, passes.pass_tap) == (0, 0, None), "both sessions reset, the hook taken off"
        # 2 sequences x 24 tokens: 48 rows -- behind the in-projection's first row count, in front of the out-projection's
        package.handed.clear()
        shorter = tie_out.prompt_checks(passes, decode, _prompts(2, 24, seed=6))
        plan = passes.pass_plans[24]
        assert (plan.rows[IN].key, plan.rows[OUT].key) == (KEY, CHAIN_KEY)
        assert {(tuple(handed[0].shape), tuple(handed[1].shape)) for handed in package.handed} == {((48, 64), (64, 48))}
        assert [_verdicts(shorter)[name] for name in ("parts", "position", *BYTE_LINES, "blocks of a pass")] == ["PASS"] * 8, shorter.text()
        assert _line(shorter, "blocks of a pass").startswith("  blocks of a pass  1 of 1 kernel row of the passes inside their bands against ")
        assert len(_judged(shorter, IN)) == 1 and not _judged(shorter, OUT), "the out-projection ran its chain: nothing of the graph is judged there"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("block", [IN, OUT], ids=["in-projection", "out-projection"])
def test_a_planted_fault_of_one_multiply_fails_the_line_of_its_row_alone(block):
    """A fault planted in the graph of ONE multiply -- the first row of its result half larger, far beyond one bf16
    rounding -- fails the line of that row, in the band's words, and the comparison with it; the line of the other
    multiply and the byte lines still pass, because behind a row the chain's result goes on.  A result at four times its
    value -- what a scale that is off gives -- fails the line as well.  The same pass without a fault passes: the
    control."""
    from model_samples import tie_out

    other = OUT if block == IN else IN
    transposed = tuple(reversed(TINY[block]))  # the weight as the graph is handed it: [K, N]

    def half_larger(shape, product):
        if shape == transposed:
            product = product.clone()
            product[0] = product[0] * 1.5
        return product

    def run(spoil):
        package = _package()
        package.spoil = spoil
        with _the_graph_rows_run_on(package):
            decode, passes = _pair(2, 80)
            return tie_out.prompt_checks(passes, decode, _prompts(2, 40, seed=7))

    clean = run(None)
    assert [_verdicts(clean)[name] for name in (*BYTE_LINES, "blocks of a pass")] == ["PASS"] * 6, clean.text()
    assert _judged(clean, block)[0].endswith(f"[band: {BAND}]  PASS") and _judged(clean, other)[0].endswith(f"[band: {BAND}]  PASS")
    for spoil in (half_larger, lambda shape, product: product * 4.0 if shape == transposed else product):
        beyond = run(spoil)
        verdicts = _verdicts(beyond)
        assert not beyond.ok and verdicts["blocks of a pass"] == "FAIL" and [verdicts[name] for name in BYTE_LINES] == ["PASS"] * 5, beyond.text()
        assert _judged(beyond, block)[0].endswith(f"[band: {BAND}]  FAIL") and _judged(beyond, other)[0].endswith(f"[band: {BAND}]  PASS")


# ---------------------------------------------------------------------- the kernel check of a pass
def _records(census, sites, change=None):
    """Launch records of one traced pass over ``sites``, written out: every call launches kernels of its block -- the
    lookup its gather, a chain PyTorch's kernels, a call of the graph ONE kernel of its engine -- and is ended by the
    host read of the check; ``change(index, site, records, launch)`` alters the records of one call."""
    records, clock = [], [0.0]

    def launch(name, kind="kernel", size=None):
        clock[0] += 1.0
        return census.Launch(name, kind, clock[0], clock[0] + 0.5, bytes=size)

    for index, site in enumerate(sites):
        if site.block == "embedding":
            call = [launch(GATHER)]
        elif site.block in (IN, OUT):
            call = [launch(KERNEL)]
        else:
            call = [launch(CHAIN_KERNEL), launch(CHAIN_KERNEL)]
        if change is not None:
            call = change(index, site, call, launch)
        records += [*call, launch(f"{census.HOST_READ} (Device -> Pageable)", census.COPY, census.CALL_MARK_BYTES)]
    return records


@pytest.mark.cpu_only_test
def test_the_kernel_check_holds_a_call_of_the_graph_to_the_kernels_of_its_engine():
    """``census.TracedPass`` on written-out records of a pass whose projections run the graph.  The engine's kernels are a
    family of their own, by name; a call of the graph that launches one passes, and what it launched is printed with
    its count, never gated.  It fails by the call's name: a call of the graph without a kernel of its engine; a
    kernel of ANOTHER operation's engine in a call of the graph -- an operation is held to the kernels of its own
    engine --; the graph's kernel in a call of a chain.  A kernel of cuDNN Frontend that no entry names is allowed
    beside the engine's own, and printed."""
    from model_samples import blocks, census
    from model_samples.blocks import DeviceFacts
    from model_samples.qwen_dense import QwenDense, configs

    passes = QwenDense().pass_model()
    # the linear-attention block, the MLP, the attention layer, the head and the norm on their chains: the records below are written
    # for the graph's calls and for chains
    on_chain = {RECURRENCE: "torch_ref.gdn_prompt", **{block: configs.PROMPT_PROVIDERS[block][-1].key for block in BEHIND}}
    plan = blocks.plan(configs.PROMPT_PROVIDERS, passes.regimes, DeviceFacts((10, 0)), 1, 8192, "native", on_chain, model=passes, source=passes.table_source)
    sites = census.expected(plan, passes)
    graphs = [index for index, site in enumerate(sites) if site.block in (IN, OUT)]
    assert len(sites) == passes.calls_per_pass() == 421 and len(graphs) == 96
    launch = census.Launch(KERNEL, "kernel", 0.0, 1.0)
    assert census.canonical(launch) == ENGINE and ENGINE in dict(census.FAMILIES) and census.ENGINE_AROUND == "cudnn_fe"
    assert census.canonical(census.Launch(OTHER_ENGINE, "kernel", 0.0, 1.0)) == "gdn_forward"
    assert census.canonical(census.Launch(AROUND, "kernel", 0.0, 1.0)) == "cudnn_fe"

    traced = census.TracedPass.of(sites, _records(census, sites))
    assert traced.judge() == (census.PASS, [])
    assert traced.summary().endswith("; 96 of 96 calls of an operation with an engine of its own launched its kernels")
    details = traced.details()
    assert len(details) == 4 and details[1] == details[3] == f"  1 x {census._short(KERNEL)}" and len(KERNEL) > 96
    assert details[0].startswith(f"{IN} (layers ") and details[0].endswith("): cudnn.pygraph launched 1 kernel of cuDNN Frontend a call (printed, not gated)")
    assert details[2].startswith(f"{OUT} (layers ")
    first = graphs[0]
    chain = next(index for index, site in enumerate(sites) if site.block == "add_norm_quantize")
    name = sites[first].name

    def judged(change):
        return census.TracedPass.of(sites, _records(census, sites, change=change)).judge()

    # the graph's call launched no kernel of its engine
    status, sentences = judged(lambda index, site, call, launch: [launch(CHAIN_KERNEL)] if index == first else call)
    assert status == census.FAIL and len(sentences) == 2 and sentences[1] == f"{name}: no kernel of {ENTRY} was launched ({ENGINE}: none among 1 launches)"
    assert sentences[0].startswith(f"{name}: launched pytorch "), "... and the row declares no family of PyTorch's"
    # a kernel of another operation's engine in the graph's call: no kernel of this row
    status, sentences = judged(lambda index, site, call, launch: [*call, launch(OTHER_ENGINE)] if index == first else call)
    assert status == census.FAIL and sentences == [f"{name}: launched gdn_forward ({OTHER_ENGINE!r}), which the row of its block does not declare"]
    lone = census.TracedPass.of(sites, _records(census, sites, change=lambda index, site, call, launch: [launch(OTHER_ENGINE)] if index == first else call))
    assert lone.engine_launches(first) == 0 and lone.launched(first) == {} and lone.judge()[0] == census.FAIL
    assert lone.summary().endswith("; 95 of 96 calls of an operation with an engine of its own launched its kernels")
    # the graph's kernel in a call of a chain
    status, sentences = judged(lambda index, site, call, launch: [*call, launch(KERNEL)] if index == chain else call)
    assert status == census.FAIL and sentences == [
        f"{sites[chain].name}: launched {ENGINE} ({census._short(KERNEL)}), which the row of its block does not declare"
    ]
    # a kernel of cuDNN Frontend that no entry names, beside the engine's own: allowed, and printed
    around = census.TracedPass.of(sites, _records(census, sites, change=lambda index, site, call, launch: [*call, launch(AROUND)] if index == first else call))
    assert around.judge() == (census.PASS, []) and around.launched(first) == {KERNEL: 1, AROUND: 1}
    # two kernels of the engine in one call: its plan for the shape, never gated
    twice = census.TracedPass.of(sites, _records(census, sites, change=lambda index, site, call, launch: [*call, launch(KERNEL)] if index == first else call))
    assert twice.judge() == (census.PASS, []) and twice.engine_launches(first) == 2


@pytest.mark.cpu_only_test
def test_a_kernel_of_the_graphs_engine_is_no_kernel_of_the_recurrence():
    """The other direction of the same rule, on a pass whose linear-attention layers run the public operation: a kernel
    of the graph's engine in a call of the operation fails by that call's name."""
    from model_samples import blocks, census
    from model_samples.blocks import DeviceFacts
    from model_samples.qwen_dense import QwenDense, configs

    passes = QwenDense().pass_model()
    # the row of the operation alone, and the MLP, the attention layer, the head and the norm on their chains: the records are written for these rows
    selected = {RECURRENCE: OPERATION_KEY, **{block: configs.PROMPT_PROVIDERS[block][-1].key for block in BEHIND}}
    plan = blocks.plan(configs.PROMPT_PROVIDERS, passes.regimes, DeviceFacts((10, 0)), 1, 8192, "native", selected, model=passes, source=passes.table_source)
    sites = census.expected(plan, passes)
    operation = next(index for index, site in enumerate(sites) if site.block == RECURRENCE)
    assert [(kernel.id, kernel.relation) for kernel in sites[operation].kernels if kernel.relation == "engine"] == [("gdn_forward", "engine")]

    def change(index, site, call, launch):
        if site.block == RECURRENCE:
            call = [*call, launch(OTHER_ENGINE)]
        return [*call, launch(KERNEL)] if index == operation else call

    assert (
        census.TracedPass.of(sites, _records(census, sites, change=lambda index, site, call, launch: change(-1, site, call, launch))).judge()[0] == census.PASS
    )
    status, sentences = census.TracedPass.of(sites, _records(census, sites, change=change)).judge()
    said = f"{sites[operation].name}: launched {ENGINE} ({census._short(KERNEL)}), which the row of its block does not declare"
    assert status == census.FAIL and sentences == [said]


# ---------------------------------------------------------------------- what served the passes of a prompt
@pytest.mark.cpu_only_test
def test_what_served_the_two_projections_in_the_passes_of_a_prompt_is_read_from_the_parts_it_was_fed_in(monkeypatch):
    """What a run says served the passes of a prompt it fed (``Session.fed_blocks``: the list of a performance report and
    of its first-token line) is read from the plan of every part, with the graph's rows in the table.  The full
    chunk's plan -- the table of a pass a run prints before the load, ``Session.pass_blocks`` -- names the graph for
    both projections, and a short prompt runs neither on it.  On the stack of the entries a prompt of 26 tokens runs
    the out-projection on its chain, and the lists of that prompt name the chain; a prompt of a full chunk and a short
    remainder names the block in both lists, each time with the passes it is said of.  A block every pass has on a
    kernel row -- the in-projection on its entry in one pass and on the graph in the other, the out-projection of the
    sample's stack on the library's multiply and on the graph -- is named once, and the plan of each part has the
    row it ran.  Rows count, not tokens.  Stated device facts, no load."""
    from model_samples import Session, TextIO, blocks, loop
    from model_samples.qwen_dense import QwenDense, configs

    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 0, 200 << 30)))
    monkeypatch.setattr(blocks.Plan, "memory", lambda self, need, *more: "sentence")
    monkeypatch.setattr(blocks.Plan, "first_use", lambda self: None)
    monkeypatch.setattr(blocks.Plan, "make_scale_elements", lambda self, scales: None)  # ... and nothing is made on the stated device
    full = QwenDense()
    text = TextIO.synthetic(full.geometry.vocab)
    for block in BEHIND:  # the MLP, the attention layer, the head and the norm on their chains: their rows are not this module's, and its lists are whole
        monkeypatch.setitem(configs.PROMPT_PROVIDERS, block, configs.PROMPT_PROVIDERS[block][-1:])

    def loaded(stack, sequences=1):
        session = Session(full, text, sequences=sequences, stack=stack, device="cuda:0", capacity=600, prefill=ROUTE)
        session.plan_table()
        session.weights = types.SimpleNamespace(stored=session.stored_weights(), uncopied=session.uncopied_weights())  # what its load keeps
        return session

    def fed(session, tokens):
        """``(the parts of a prompt of ``tokens`` tokens as a run prints them, what served the passes among them)``."""
        parts = session.prompt_parts(tokens)
        return loop.parts_text(parts), session.fed_blocks(parts)

    def rows(session, tokens):
        """The rows of the two projections in the plan of a pass of ``tokens`` tokens per sequence."""
        plan = session.pass_plan(tokens)
        return plan.rows[IN].key, plan.rows[OUT].key

    def of_passes(label, tokens):
        return f"{label} (passes of {tokens} tokens)"

    # the stack of the entries alone: the out-projection is on its chain below the graph's first row count
    entries = loaded("fe-entries")
    of_chunk = entries.pass_blocks()  # of the full chunk: what the table of a pass and the line before the load say
    assert entries.pass_chunk == 8192 and rows(entries, 8192) == (KEY, KEY)
    assert of_chunk["kernels"] == [IN, RECURRENCE, OUT] and of_chunk["copies"] == [] and not {IN, OUT} & set(of_chunk["chains"])
    # a short prompt: its one pass ran the chain, and the list names it -- the full chunk's names the graph of a pass that did not run
    parts, short = fed(entries, 26)
    assert parts == "26 tokens" and rows(entries, 26) == (ENTRY_KEY, CHAIN_KEY)
    assert short != of_chunk and short == loop.served_by(entries.pass_plans[26]), "read from the plan the pass runs on"
    assert short["kernels"] == [IN, RECURRENCE] and short["copies"] == [] and OUT in short["chains"]
    assert [label for label in short["chains"] if label != OUT] == of_chunk["chains"]
    assert loop.pass_blocks_text(short) == f"of a pass a kernel serves {IN}, {RECURRENCE}; a reference chain serves {', '.join(short['chains'])}"
    assert OUT in loop.pass_fallbacks(short), "the out-projection of that prompt ran on a fallback row"
    # a full chunk and a short remainder: the block is on the graph in one pass and on its chain in the other, and each list says of which
    parts, both = fed(entries, 8192 + 26)
    assert parts == "8,192 + 26 tokens" and both["kernels"] == [IN, RECURRENCE, of_passes(OUT, "8,192")] and both["copies"] == []
    assert both["chains"] == [of_passes(OUT, 26) if label == OUT else label for label in short["chains"]]
    said = loop.pass_blocks_text(both)
    assert said.startswith(f"of a pass a kernel serves {IN}, {RECURRENCE}, {of_passes(OUT, '8,192')}; a reference chain serves ")
    assert f"{of_passes(OUT, 26)}, " in said.split("; ")[1] and of_passes(OUT, 26) in loop.pass_fallbacks(both)
    assert fed(entries, 3 * 8192 + 2)[1]["kernels"][2] == of_passes(OUT, "8,192"), "three full chunks and a remainder of two tokens: 3 x 8,192 + 2"
    # a remainder of 33 to 63 tokens: the in-projection on the graph in both passes, the out-projection still served two ways
    assert fed(entries, 8192 + 33)[1]["kernels"] == [IN, RECURRENCE, of_passes(OUT, "8,192")] and rows(entries, 33) == (KEY, CHAIN_KEY)
    # passes that are all served as the full chunk is: its lists, word for word
    for tokens, parts in ((64, "64 tokens"), (8192, "8,192 tokens"), (8192 + 64, "8,192 + 64 tokens"), (2 * 8192 + 1, "2 x 8,192 tokens + 1 decode step")):
        assert fed(entries, tokens) == (parts, of_chunk), tokens
    # rows, not tokens: at four sequences a pass of 15 tokens is 60 rows and one of 16 tokens 64
    four = loaded("fe-entries", sequences=4)
    assert four.pass_chunk == 2048 and fed(four, 15)[1] == short and fed(four, 16)[1] == four.pass_blocks() == of_chunk

    # the sample's stack: both projections on a kernel row in every pass -- the lists of every prompt are the full chunk's, and each pass has its rows
    native = loaded("native")
    nominal = native.pass_blocks()
    assert native.pass_chunk == 8192 and rows(native, 8192) == (KEY, KEY) and nominal == of_chunk
    for tokens, parts, of_part in (
        (26, "26 tokens", (ENTRY_KEY, LIBRARY_KEY)),
        (8192 + 26, "8,192 + 26 tokens", (ENTRY_KEY, LIBRARY_KEY)),
        (8192 + 33, "8,192 + 33 tokens", (KEY, LIBRARY_KEY)),
        (8192 + 64, "8,192 + 64 tokens", (KEY, KEY)),
    ):
        assert fed(native, tokens) == (parts, nominal) and rows(native, tokens % 8192) == of_part, tokens
    assert fed(native, 26)[1] == loop.served_by(native.pass_plans[26]), "read from the plan the pass runs on"


def _first_pass_traced(monkeypatch, passes, tokens):
    """``tie_out.pass_kernel_check`` of a pass of ``tokens`` tokens per sequence of ``passes``, with a stand-in for the
    profiler that runs the pass and writes its records from what every call DID: a chain's launches, the lookup's
    gather, one kernel of the engine for a call of the graph -- and, for a call of the graph, one fill kernel of
    PyTorch's for every tensor the call filled on the device.  -> ``(status, lines, calls)``, ``calls`` the calls of
    the graph in the order of the pass as ``(block, layer, tensors filled on the device, tensors built from host
    values)``."""
    from model_samples import census, tie_out

    calls, read = [], tie_out._CallMarks.__call__

    def counted(constructor, seen):
        make = getattr(torch, constructor)

        def counting(*args, **named):
            seen.append(constructor)
            return make(*args, **named)

        return counting

    def observed(self, name, layer, block, operands):
        filled, built = [], []
        with monkeypatch.context() as inside:
            if name in (IN, OUT):  # a call of the graph: what it constructs is counted, and constructed as before
                for constructor in ("full", "ones", "zeros"):
                    inside.setattr(torch, constructor, counted(constructor, filled))
                for constructor in ("tensor", "as_tensor", "from_numpy"):
                    inside.setattr(torch, constructor, counted(constructor, built))
            out = read(self, name, layer, block, operands)
        calls.append((name, layer, len(filled), len(built)))
        return out

    def with_its_fills(index, site, call, launch):
        return [*call, *(launch(FILL_KERNEL) for _ in range(calls[index][2]))]

    def profiler(step, count, device=None, records=None, **more):
        assert count == 1 and not calls
        step(0)
        sites = census.expected(passes.pass_plans[tokens], passes.pass_model)
        assert [(name, layer) for name, layer, _, _ in calls] == [(site.block, site.layer) for site in sites], "a host read behind every call of the wiring"
        records.extend(_records(census, sites, change=with_its_fills))
        return None, "a stand-in ran the pass"

    monkeypatch.setattr(tie_out._CallMarks, "__call__", observed)
    monkeypatch.setattr(tie_out, "trace_steps", profiler)
    prompt = torch.stack(_prompts(passes.sequences, tokens, seed=9)).to(torch.int32)
    status, _, lines = tie_out.pass_kernel_check(passes, prompt, [(0, tokens)])
    return status, lines, [call for call in calls if call[0] in (IN, OUT)]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("tokens", [64, 40], ids=["the plan of the load", "a plan resolved behind the load"])
def test_the_first_pass_of_a_plan_launches_nothing_but_the_engines_kernel_in_a_call_of_the_graph(monkeypatch, tokens):
    """The kernel check of the FIRST pass of a plan, on a seeded model whose scales are not 1.0: a session is loaded and
    one pass is traced before any other pass has called the blocks of its plan -- the full chunk's plan, which the
    load resolved, and the plan of another size, which the check's own lookup resolves in front of its window.  Every
    call of the graph then meets the two scales of ITS layer for the first time.  The line ``kernels, a pass`` holds:
    each call of the graph launched a kernel of its engine and nothing else, so no call filled an element on the
    device, and none built one from host values either.  The elements the graph is handed are the scales the load
    fixed for the two operands of each call, none of them 1.0 -- and those are what the family states for the calls
    of the block (``static_scales``), from which the session made the elements before the pass."""
    from model_samples import census
    from model_samples.providers import fe_graph

    package = _package()
    with _the_graph_rows_run_on(package):
        decode, passes = _pair(2, 80, pass_rows=128)  # a full chunk of 64 tokens per sequence: 128 rows
        assert passes.pass_chunk == 64 and list(passes.pass_plans) == [64], "loaded with the full chunk's plan; no pass has run"
        model, weights = passes.model, passes.weights
        recurrent = [layer for layer in weights.layers if layer.kind == "linear_attention"]
        scales = {  # what the calls of each block bind, a pair a layer: read from the load, operand by operand
            IN: tuple((layer.in_quant.scale, layer.in_proj.stored.scale) for layer in recurrent),
            OUT: tuple((layer.gdn.out_scale_value, layer.out_proj.stored.scale) for layer in recurrent),
        }
        every = [scale for calls in scales.values() for pair in calls for scale in pair]
        assert len(recurrent) == 2 and all(isinstance(scale, float) and 0.0 < scale < 1.0 for scale in every), "a seeded model's scales: none of them 1.0"
        assert len({pair[1] for calls in scales.values() for pair in calls}) == 4, "... and every weight has its own"
        package.handed.clear()
        status, lines, calls = _first_pass_traced(monkeypatch, passes, tokens)
        plan = passes.pass_plans[tokens]
        assert (plan.rows[IN].key, plan.rows[OUT].key) == (KEY, KEY) and (tokens == 64 or plan[IN] is not passes.pass_plans[64][IN])
        assert not [line for line in lines if "which the row of its block does not declare" in line], lines
        assert (
            status == census.PASS and lines[0].startswith("  kernels, a pass   of a prompt pass: ") and lines[0].endswith(f" (2 x {tokens} tokens)    PASS")
        ), lines
        assert "; 4 of 4 calls of an operation with an engine of its own launched its kernels" in lines[0], lines[0]
        assert calls == [(IN, 0, 0, 0), (OUT, 0, 0, 0), (IN, 2, 0, 0), (OUT, 2, 0, 0)], "a call of the graph neither fills a tensor nor builds one"
        # what the graph was handed: the elements of the two scales of each call's own layer, as fp32
        handed = [(tuple(weight.shape), float(sa), float(sb)) for _, weight, sa, sb, _, _ in package.handed]
        as_fp32 = {block: torch.tensor(scales[block], dtype=torch.float32).tolist() for block in (IN, OUT)}
        wanted = [(tuple(reversed(TINY[block])), *as_fp32[block][layer]) for layer in (0, 1) for block in (IN, OUT)]
        assert handed == wanted, "each call binds the elements of its own layer's scales"
        assert sorted(fe_graph._GRAPHS) == sorted(("cpu", 2 * size, *TINY[block]) for size in {64, tokens} for block in (IN, OUT))
        # the family states exactly these for the calls of a block at its site -- what the session made the elements from
        stated = {IN: model.static_scales(weights, IN, IN_SITE), OUT: model.static_scales(weights, OUT, OUT_SITE)}
        assert stated == scales, "a tuple a call: (the operand's scale, the weight's)"
        other = {IN: "full_attention.qkv", OUT: "full_attention.out"}  # without a site: the calls of a block at every call site
        assert all(sorted(model.static_scales(weights, b)) == sorted(stated[b] + model.static_scales(weights, b, other[b])) for b in stated)
        assert all(len(model.static_scales(weights, b)) == len(weights.layers) for b in stated) and model.static_scales(weights, IN, "no such site") == ()
        unstated = r"no static scales are stated for the calls of mlp\.down; they are for projection\.fp8\.in, projection\.fp8\.out, mlp\.gate_up$"
        with pytest.raises(ValueError, match=unstated):
            model.static_scales(weights, "mlp.down")


# ---------------------------------------------------------------------- the lines of the rows as the table renders them
@pytest.mark.cpu_only_test
def test_the_readme_names_the_rows_of_the_graph_as_the_table_renders_them():
    """The lines the table of a pass renders for a README (``configs.readme_table``), in both stacks that have the graph's
    rows: at the rows of the longest pass both projections are the graph's line, with the weight shape of its one call
    site; each row's line starts at its first row count as the table has it, and one row below it the line is the one
    of the row in front -- the decode entry, the library's multiply, or the chain.  The lines are the same on the
    three GPU classes the rows name, but for the linear-attention layer's, whose first row names one class
    (``test_model_samples_prompt_op.py``).  On the other two stacks and on another GPU class the table renders the
    chain's line."""
    from model_samples.qwen_dense import QwenDense, configs

    passes = QwenDense().pass_model()
    calls, titles = passes.calls_text(), configs.PROMPT_BLOCK_TITLES

    def rendered(stack, tokens, cc=(10, 0)):
        of_pass = dict(table=configs.PROMPT_PROVIDERS, titles=titles, per="pass (64 layers)", tokens=tokens, tokens_of=passes.tokens_of)
        lines = configs.readme_table(calls, stack, cc, **of_pass).splitlines()
        return {block: line for block, line in zip(configs.PROMPT_PROVIDERS, lines[2:])}

    def but_the_layer(lines):  # every line but the linear-attention layer's
        return {block: line for block, line in lines.items() if block != "linear_attention.prompt"}

    graph = {block: f"| {titles[block]} | 48 | `{KEY}` | {ENTRY} [OUT_FEATURES {n}, IN_FEATURES {k}] |" for block, (n, k) in PUBLISHED.items()}
    for stack in configs.CHECKED_STACKS:
        lines = rendered(stack, configs.PASS_ROWS)
        assert all(lines[block] == graph[block] for block in (IN, OUT)), stack
        # the first row count of each row: the graph's line from there, the line of the row in front of it one row below
        first_in, first_out = configs.GRAPH_IN_FIRST, configs.GRAPH_OUT_FIRST[stack]
        assert rendered(stack, first_in)[IN] == graph[IN] and f"| `{ENTRY_KEY}` | " in rendered(stack, first_in - 1)[IN], stack
        below = LIBRARY_KEY if stack == "native" else CHAIN_KEY
        assert rendered(stack, first_out)[OUT] == graph[OUT] and f"| `{below}` | " in rendered(stack, first_out - 1)[OUT], stack
        for cc in ((10, 3), (10, 7)):  # the other two classes the rows name: the lines of compute capability 10.0
            assert all(
                but_the_layer(rendered(stack, tokens, cc)) == but_the_layer(rendered(stack, tokens))
                for tokens in (first_in - 1, first_in, first_out - 1, first_out, configs.PASS_ROWS)
            )
    # where the chain serves, the table renders the chain's line
    for stack, cc in (("fe-cublas", (10, 0)), ("reference", (10, 7)), ("native", (10, 1)), ("fe-entries", (12, 0))):
        lines = rendered(stack, configs.PASS_ROWS, cc)
        assert all(f"| `{CHAIN_KEY}` | " in lines[block] and lines[block].endswith("fallback: reference chain |") for block in (IN, OUT)), (stack, cc)


# ---------------------------------------------------------------------- the bf16 multiply of one part of a block
BF16_KEY = "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+fe.batch_invariant_matmul_bf16"  # the row whose adapter owns it
BF16_ENTRY = "cudnn.pygraph matmul of bf16 operands, numerical note BATCH_INVARIANT"


def _bf16_multiply(package, rows=None):
    """``fe_graph.MatmulBf16Graph`` on ``package``, on the CPU, where no device is made the current one.  The adapter that
    owns it is a stand-in: the key of its row, and what it says of the installation's toolchain.  ``rows``: the rows of
    the pass that adapter's plan was checked for, as its ``check_support`` states them; without them it is the
    multiply of no plan."""
    from model_samples.providers import fe_graph

    class OnAStandIn(fe_graph.MatmulBf16Graph):
        def _cudnn(self):
            return package

        def _on(self, device):
            return contextlib.nullcontext()

    made = OnAStandIn(types.SimpleNamespace(row=types.SimpleNamespace(key=BF16_KEY), _unmet=lambda: package.unmet))
    if rows is not None:
        made.rows = rows
    return made


@pytest.mark.cpu_only_test
def test_the_bf16_multiply_declares_one_operation_and_reads_both_operands_where_they_stand():
    """``fe_graph.MatmulBf16Graph``, the multiply the linear-attention layer of a prompt pass makes its gate values with:
    a graph of ONE operation under the note ``BATCH_INVARIANT`` -- bf16 rows in row order, the stored bf16 weight as
    its transposed view, a bf16 output, fp32 between them, no scale --, built once per row count and weight shape, its
    engine read back and held.  A call binds the rows it is handed and the weight's own storage: no copy of either."""
    from model_samples.providers import fe_graph

    package = _package()
    rows, n, k = 6, 4, 16
    multiply = _bf16_multiply(package, rows=rows)
    assert multiply.entry == BF16_ENTRY and multiply.installed() is None
    multiply.first_use("cpu", rows, n, k)
    multiply.first_use("cpu", rows, n, k)  # found, not built again
    assert len(package.graphs) == 1 and list(fe_graph._BF16_GRAPHS) == [("cpu", rows, n, k)] and not fe_graph._GRAPHS, "one graph, in a cache of its own"
    graph = package.graphs[0]
    assert graph.kinds == dict(intermediate_data_type="FLOAT", compute_data_type="FLOAT") and graph.notes == ["BATCH_INVARIANT"] and graph.built
    activation, weight = graph.tensors["activation"], graph.tensors["weight"]
    assert (activation.dim, activation.stride, activation.data_type) == ([rows, k], [k, 1], "BFLOAT16")
    assert (weight.dim, weight.stride, weight.data_type) == ([k, n], [1, k], "BFLOAT16"), "the stored [n, k] rows, transposed in place"
    assert len(graph.tensors) == 2 and [node[0] for node in graph.nodes] == ["matmul"], "one operation: no scale element, no second multiply"
    out = graph.nodes[0][-1]
    assert graph.nodes[0][1:3] == (activation, weight) and out.output and out.data_type == "BFLOAT16"
    assert fe_graph._BF16_GRAPHS[("cpu", rows, n, k)].engine == ENGINE
    generator = torch.Generator().manual_seed(4)
    x = torch.randn((rows, k), generator=generator).to(torch.bfloat16)
    w = torch.randn((n, k), generator=generator).to(torch.bfloat16)
    made = multiply(x, w)
    handed = package.handed[-1]
    assert handed[0] is x and tuple(handed[1].shape) == (k, n) and handed[1].untyped_storage().data_ptr() == w.untyped_storage().data_ptr(), "no copy"
    assert made.shape == (rows, n) and made.dtype == torch.bfloat16 and handed[2] is made, "the output is a buffer of the call's own"
    assert torch.equal(made, (x.double() @ w.double().T).to(torch.bfloat16))


@pytest.mark.cpu_only_test
def test_the_bf16_multiply_declines_by_name_and_never_builds_in_a_call():
    """What the multiply declines.  A call at the rows of its plan whose graph no first use built is a ``ValueError``
    that names the count, and builds nothing; an operand that is not bf16, not one contiguous block or not of the weight's width
    is a ``ValueError`` that names it -- nothing is copied to make it fit, and nothing is executed.  At its first use:
    a plan on another engine under the note is a SKIP that names both engines; a graph nothing plans is the
    installation's (a SKIP) where the owning adapter says its toolchain is unmet and a wrong table (an ERROR)
    otherwise; and a package whose graph takes no such note is a SKIP that names it."""
    import re

    from model_samples.providers import fe_graph

    package = _package()
    multiply = _bf16_multiply(package, rows=6)
    x, w = torch.zeros((6, 16), dtype=torch.bfloat16), torch.zeros((4, 16), dtype=torch.bfloat16)
    not_built = (
        "is one graph per row count, built with the plan of its pass; this multiply is of the plan of a pass of 6 rows and is called with 6 rows x "
        "weight 4 x 16: a pass of another size has a plan, and a graph, of its own"
    )
    with pytest.raises(ValueError, match=not_built):
        multiply(x, w)
    assert not package.graphs and not fe_graph._BF16_GRAPHS, "a call never builds"
    multiply.first_use("cpu", 6, 4, 16)
    for operand, weight, said in (
        (x.float(), w, r"an operand \(6, 16\) torch\.float32 and a weight \(4, 16\) torch\.bfloat16$"),
        (
            torch.zeros((6, 32), dtype=torch.bfloat16)[:, ::2],
            w,
            r"an operand \(6, 16\) torch\.bfloat16, not contiguous and a weight \(4, 16\) torch\.bfloat16$",
        ),
        (
            x,
            torch.zeros((4, 32), dtype=torch.bfloat16)[:, ::2],
            r"an operand \(6, 16\) torch\.bfloat16 and a weight \(4, 16\) torch\.bfloat16, not contiguous$",
        ),
        (
            x,
            torch.zeros((4, 8), dtype=torch.bfloat16),
            r"bf16 rows of 8 values by a contiguous bf16 weight 4 x 8, .* an operand \(6, 16\) torch\.bfloat16 and a weight \(4, 8\)",
        ),
    ):
        with pytest.raises(ValueError, match=said):
            multiply(operand, weight)
    assert not package.handed, "nothing was executed"
    other = _package(engine="another_engine")
    said = f"the bf16 graph of 7 rows x weight 4 x 16 is planned on another_engine under the note BATCH_INVARIANT; the row of {BF16_KEY} is held to {ENGINE}"
    with pytest.raises(fe_graph.OtherEngine, match=re.escape(said)):
        _bf16_multiply(other).first_use("cpu", 7, 4, 16)
    assert ("cpu", 7, 4, 16) not in fe_graph._BF16_GRAPHS, "a graph on another engine is not kept"
    declining = _package()
    declining.decline = declining.cudnnGraphNotSupportedError("no engine serves this graph")
    said = (
        f"the provider table is wrong: the row of {BF16_KEY} names 8 rows x weight 4 x 16 for its bf16 multiply, and no plan under the note "
        "BATCH_INVARIANT serves that graph: no engine serves this graph"
    )
    with pytest.raises(ValueError, match=re.escape(said)):
        _bf16_multiply(declining).first_use("cpu", 8, 4, 16)
    declining.unmet = True
    with pytest.raises(NotImplementedError, match=rf"^{re.escape(BF16_ENTRY)} declines this installation at its first use: no engine serves this graph$"):
        _bf16_multiply(declining).first_use("cpu", 8, 4, 16)
    bare = _package()
    del bare.numerical_note
    with pytest.raises(NotImplementedError, match="whose graph takes the numerical note BATCH_INVARIANT on bf16 operands; this is a stand-in"):
        _bf16_multiply(bare).installed()


@pytest.mark.cpu_only_test
def test_a_call_of_the_bf16_multiply_is_held_to_the_rows_of_its_plan():
    """The built graphs are a cache of the process, which outlives the multiply that built them: a graph of a call's
    shape can be there and be another plan's.  A multiply serves the row count its owning adapter's plan was checked
    for and no other.  One of no plan, and one of the plan of another pass, called where the graph of the call's rows
    exists, are a ``ValueError`` that names both counts; so is one at its own rows whose graph no first use built.
    None of them executes a graph or builds one."""
    import re

    from model_samples.providers import fe_graph

    package = _package()
    x, w = torch.ones((6, 16), dtype=torch.bfloat16), torch.ones((4, 16), dtype=torch.bfloat16)
    planned = _bf16_multiply(package, rows=6)
    planned.first_use("cpu", 6, 4, 16)
    assert tuple(planned(x, w).shape) == (6, 4) and len(package.handed) == 1, "the rows of its own plan: served"
    said = "is one graph per row count, built with the plan of its pass; this multiply is of the plan of {} and is called with 6 rows x weight 4 x 16: "
    with pytest.raises(ValueError, match=f"^{re.escape(BF16_ENTRY)} {said.format('no pass')}a pass of another size has a plan, and a graph, of its own"):
        _bf16_multiply(package)(x, w)  # no plan checked this one: the graph of 6 rows in the process is another's
    with pytest.raises(ValueError, match=said.format("a pass of 8 rows")):
        _bf16_multiply(package, rows=8)(x, w)  # the plan of another pass
    with pytest.raises(ValueError, match="this multiply is of the plan of a pass of 8 rows and is called with 8 rows x weight 4 x 16: "):
        _bf16_multiply(package, rows=8)(torch.ones((8, 16), dtype=torch.bfloat16), w)  # its own rows: a call does not build the graph
    assert len(package.handed) == 1 and list(fe_graph._BF16_GRAPHS) == [("cpu", 6, 4, 16)], "no refused call executed or built a graph"
