# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The fused GDP block (``cudnn.linear_attention.frost.gdp_block_fused``): the typed declines of its host entry (host-only,
CPU tensors) and, on a cc 10.x device, what it promises: a prefill, a chunked prefill and one-token decode calls return
the same bytes, a packed call returns each sequence's solo bytes, the entry equals its stages run apart, the
recurrence's slot guards reach the block's output, a declined call writes no slot, no call reads a device value on the
host, and a captured call replays."""

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from cudnn.linear_attention.frost import gdp_block_fused as entry  # noqa: E402

pytestmark = [pytest.mark.L0]

K, V, N = entry.KEY_DIM, entry.VALUE_DIM, entry.STEPS
NAMES = ("x", "cu_seqlens", "conv_weight", "A_log", "dt_bias", "norm_weight")
SLOT_NAMES = ("state", "open_chunk", "conv_state", "state_indices", "positions", "out")


@pytest.mark.cpu_only_test
def test_widths_per_head_count():
    assert (entry.row_channels(24), entry.conv_channels(24), entry.out_channels(24)) == (18528, 16896, 1536)
    assert (entry.row_channels(6), entry.conv_channels(6), entry.out_channels(6)) == (4632, 4224, 384)
    block = entry.GdpBlockFused("cpu", 80)
    assert (block.row_channels, block.conv_channels, block.out_channels) == (61760, 56320, 5120)


@pytest.mark.cpu_only_test
def test_the_promise_is_stated_and_has_no_other_mode():
    block = entry.GdpBlockFused("cpu", 6)
    assert block.batch_invariant is True and block.call_invariant is True
    for name in ("batch_invariant", "call_invariant"):
        with pytest.raises(NotImplementedError, match=name):
            entry.GdpBlockFused("cpu", 6, **{name: False})
        with pytest.raises(NotImplementedError, match=name):
            entry.GdpBlockFused("cpu", 6, **{name: 1})


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("heads", (0, 1, 7, 82, 128, -6))
def test_declines_an_unserved_head_count_by_name(heads):
    with pytest.raises(NotImplementedError, match="even head count"):
        entry.GdpBlockFused("cpu", heads)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("heads", (6.0, "6", None, True))
def test_declines_a_head_count_that_is_not_an_int(heads):
    with pytest.raises(ValueError, match="heads must be an int"):
        entry.GdpBlockFused("cpu", heads)


def operands(heads=6, lens=(5,), slots=3, device="cpu", seed=0, open_chunk_size=64):
    """One call's operands: ``(positional, keyword)`` of :class:`GdpBlockFused`, every sequence at position 0."""
    g = torch.Generator().manual_seed(seed)
    tokens, conv = sum(lens), entry.conv_channels(heads)
    cu = [0]
    for n in lens:
        cu.append(cu[-1] + n)
    positional = dict(
        x=(torch.randn(tokens, entry.row_channels(heads), generator=g) * 0.5).to(torch.bfloat16),
        cu_seqlens=torch.tensor(cu, dtype=torch.int32),
        conv_weight=(torch.randn(conv, 1, entry.TAPS, generator=g) * 0.5).to(torch.bfloat16),
        A_log=torch.empty(heads).uniform_(0.02, 0.1, generator=g).log(),
        dt_bias=torch.full((heads,), -4.0),
        norm_weight=(1 + 0.1 * torch.randn(heads * V, generator=g)).to(torch.bfloat16),
    )
    keyword = dict(
        state=torch.zeros(slots, heads, V, K),
        open_chunk=torch.zeros(slots, open_chunk_size, dtype=torch.uint8),
        conv_state=torch.zeros(slots, entry.TAPS - 1, conv, dtype=torch.bfloat16),
        state_indices=torch.arange(len(lens), dtype=torch.int32),
        positions=torch.zeros(len(lens), dtype=torch.int64),
        out=torch.empty(tokens, heads * V, dtype=torch.bfloat16),
    )
    return {n: t.to(device) for n, t in positional.items()}, {n: t.to(device) for n, t in keyword.items()}


def host_check(positional, keyword, heads=6, **kw):
    return entry.check_binding(heads, *(positional[n] for n in NAMES), *(keyword[n] for n in SLOT_NAMES), **kw)


@pytest.mark.cpu_only_test
def test_a_call_past_the_k_row_range_is_declined_by_name():
    positional, keyword = operands(lens=(5,))
    most = ((1 << 31) - 1) // (entry.STEPS * 6 * K)
    wide = torch.empty(1, entry.row_channels(6), dtype=torch.bfloat16).expand(most + 1, -1)
    with pytest.raises(ValueError, match=f"a call holds at most {most} tokens at 6 heads"):
        host_check({**positional, "x": wide}, keyword, device="cpu")


@pytest.mark.cpu_only_test
def test_a_window_call_takes_rows_of_either_size_on_the_host():
    from cudnn.linear_attention.frost.common.gdp_slot import slot_tables

    counts = torch.ones(1, dtype=torch.int32)
    for size in (slot_tables(6, 6, 6).size, slot_tables(6, 6, 6, True).size):
        positional, keyword = operands(lens=(5,), open_chunk_size=size)
        assert host_check(positional, keyword, device="cpu") == (5, 1)
        assert host_check(positional, keyword, device="cpu", num_accepted_tokens=counts) == (5, 1)


@pytest.mark.cpu_only_test
def test_served_operands_pass_the_host_checks():
    positional, keyword = operands(lens=(5, 1, 9))
    assert host_check(positional, keyword, device="cpu") == (15, 3)
    positional["conv_weight"] = positional["conv_weight"].reshape(-1, entry.TAPS)
    keyword["state_indices"] = keyword["state_indices"].long()
    keyword["positions"] = keyword["positions"].int()
    assert host_check(positional, keyword) == (15, 3)


def misaligned(t):
    """``t``'s values in a buffer that starts two bytes off a 16-byte boundary."""
    raw = torch.empty(t.numel() * t.element_size() + 32, dtype=torch.uint8)
    offset = (-raw.data_ptr()) % 16 + 2
    view = raw[offset : offset + t.numel() * t.element_size()].view(t.dtype).reshape(t.shape)
    view.copy_(t)
    return view


def mutations():
    conv, row = entry.conv_channels(6), entry.row_channels(6)
    return {
        "x is not a tensor": ("x", lambda p, k: [[0.0]], TypeError),
        "x fp32": ("x", lambda p, k: p["x"].float(), TypeError),
        "x of another head count": ("x", lambda p, k: p["x"][:, : row - 2], ValueError),
        "x with rows 8 bytes apart": ("x", lambda p, k: torch.zeros(5, row + 4, dtype=torch.bfloat16)[:, :row], ValueError),
        "x misaligned": ("x", lambda p, k: misaligned(p["x"]), ValueError),
        "cu_seqlens fp32": ("cu_seqlens", lambda p, k: p["cu_seqlens"].float(), TypeError),
        "cu_seqlens without a sequence": ("cu_seqlens", lambda p, k: p["cu_seqlens"][:1], ValueError),
        "conv_weight of another width": ("conv_weight", lambda p, k: p["conv_weight"][: conv - 8], ValueError),
        "A_log bf16": ("A_log", lambda p, k: p["A_log"].to(torch.bfloat16), TypeError),
        "dt_bias of another head count": ("dt_bias", lambda p, k: p["dt_bias"][:4], ValueError),
        "norm_weight of another width": ("norm_weight", lambda p, k: p["norm_weight"][:-1], ValueError),
        "state of another head count": ("state", lambda p, k: torch.zeros(3, 8, V, K), ValueError),
        "state bf16": ("state", lambda p, k: k["state"].to(torch.bfloat16), TypeError),
        "open_chunk of another pool": ("open_chunk", lambda p, k: k["open_chunk"][:2], ValueError),
        "conv_state of another pool": ("conv_state", lambda p, k: k["conv_state"][:2], ValueError),
        "conv_state fp32": ("conv_state", lambda p, k: k["conv_state"].float(), TypeError),
        "conv_state with strided channels": ("conv_state", lambda p, k: torch.zeros(3, 3, 2 * conv, dtype=torch.bfloat16)[:, :, ::2], ValueError),
        "state_indices of another length": ("state_indices", lambda p, k: torch.zeros(2, dtype=torch.int32), ValueError),
        "positions fp32": ("positions", lambda p, k: k["positions"].float(), TypeError),
        "positions of another length": ("positions", lambda p, k: torch.zeros(2, dtype=torch.int64), ValueError),
        "out of another length": ("out", lambda p, k: k["out"][:4], ValueError),
        "out fp32": ("out", lambda p, k: k["out"].float(), TypeError),
        "out strided": ("out", lambda p, k: torch.zeros(5, 2 * 6 * V, dtype=torch.bfloat16)[:, ::2], ValueError),
    }


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("case", sorted(mutations()))
def test_typed_declines_name_the_operand(case):
    name, change, error = mutations()[case]
    positional, keyword = operands()
    target = positional if name in positional else keyword
    target[name] = change(positional, keyword)
    with pytest.raises(error, match=name):
        host_check(positional, keyword)


@pytest.mark.cpu_only_test
def test_a_pool_without_a_slot_is_declined():
    from cudnn.linear_attention import gated_delta_product_open_chunk_size
    from cudnn.linear_attention.ops.gdp_open_chunk import check_open_chunk

    positional, keyword = operands(lens=(1,), slots=0, open_chunk_size=gated_delta_product_open_chunk_size(6))
    with pytest.raises(ValueError, match="at least one slot"):
        host_check(positional, keyword)
    q, k, v = torch.zeros(1, 6, K, dtype=torch.bfloat16), torch.zeros(N, 6, K, dtype=torch.bfloat16), torch.zeros(N, 6, V, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="at least one row"):
        check_open_chunk(
            keyword["open_chunk"], keyword["positions"], q, k, v, torch.zeros(1, 6), torch.zeros(N, 6), keyword["state"], keyword["state_indices"], N
        )


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("name", NAMES + SLOT_NAMES)
def test_an_operand_with_the_lazy_negative_bit_is_declined(name):
    """A view whose values are the negation of its stored bytes (``Tensor.is_neg()``): the kernels would read the bytes."""
    positional, keyword = operands()
    both = {**positional, **keyword}
    both[name] = torch._neg_view(both[name])
    assert both[name].is_neg()
    with pytest.raises(NotImplementedError, match=f"{name} without the lazy negative bit"):
        entry.check_binding(6, *(both[n] for n in NAMES + SLOT_NAMES), device="cpu")
    with pytest.raises(NotImplementedError, match="lazy negative bit"):
        entry.GdpBlockFused("cpu", 6)(*(both[n] for n in NAMES), **{n: both[n] for n in SLOT_NAMES})
    if name in NAMES or name == "out":
        with pytest.raises(NotImplementedError, match="lazy negative bit"):
            entry.GdpBlockFused("cpu", 6)(*(both[n] for n in NAMES), out=both["out"])


@pytest.mark.cpu_only_test
def test_the_dsl_gate_names_a_compiler_that_cannot_target_the_part(monkeypatch):
    from cudnn.frost import buffers

    if not buffers.cutedsl_state()[0] or entry._dsl_error((10, 0)) is not None:
        pytest.skip("needs a CuTe DSL that serves cc 10.0")
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: (12, 9))
    monkeypatch.setattr(buffers, "cutedsl_arch_requirement_error", lambda cc: None)
    monkeypatch.setattr(entry, "cutedsl_arch_requirement_error", lambda cc: None)
    assert "CUDA 13.4" in entry._dsl_error((10, 7)) and entry._dsl_error((10, 0)) is None


@pytest.mark.cpu_only_test
def test_conv_state_slots_must_not_share_rows():
    positional, keyword = operands(slots=4)
    conv = entry.conv_channels(6)
    shared = torch.zeros(6, conv, dtype=torch.bfloat16).unfold(0, 3, 1).permute(0, 2, 1)  # slot i is rows i, i + 1, i + 2
    assert tuple(shared.shape) == (4, 3, conv)
    with pytest.raises(ValueError, match="conv_state"):
        host_check(positional, {**keyword, "conv_state": shared})


@pytest.mark.cpu_only_test
def test_a_written_buffer_must_not_overlap_another_operand():
    positional, keyword = operands()
    row, width = entry.row_channels(6), 6 * V
    shared = torch.zeros(5, row, dtype=torch.bfloat16)
    positional["x"] = shared
    keyword["out"] = shared.reshape(-1)[: 5 * width].reshape(5, width)
    with pytest.raises(ValueError, match="out must not alias x"):
        host_check(positional, keyword)
    positional, keyword = operands()
    conv = entry.conv_channels(6)
    pool = torch.zeros(3 * 3 * conv + conv, dtype=torch.bfloat16)
    keyword["conv_state"] = pool[: 3 * 3 * conv].reshape(3, 3, conv)
    positional["norm_weight"] = pool[3 * 3 * conv - 8 : 3 * 3 * conv - 8 + 6 * V]
    with pytest.raises(ValueError, match="conv_state must not alias norm_weight"):
        host_check(positional, keyword)


@pytest.mark.cpu_only_test
def test_an_operand_that_requires_grad_is_declined():
    positional, keyword = operands()
    positional["norm_weight"].requires_grad_()
    with pytest.raises(NotImplementedError, match="forward only: norm_weight"):
        host_check(positional, keyword)
    with torch.no_grad():
        assert host_check(positional, keyword) == (5, 1)


def test_every_operand_lives_on_the_entry_device_and_a_cpu_call_is_declined():
    positional, keyword = operands()
    block = entry.GdpBlockFused("cpu", 6)
    for _ in range(20):  # every call, not only the first of a shape
        with pytest.raises(NotImplementedError, match="CUDA tensors only"):
            block(*(positional[n] for n in NAMES), **keyword)
    with pytest.raises(NotImplementedError, match="compute capability"):
        entry.check_support(6, *(positional[n] for n in NAMES), *(keyword[n] for n in SLOT_NAMES), device_cc=(9, 0))
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match="one device"):
            host_check(positional, keyword, device="cuda")


def saved_record(heads, tokens, device="cpu", fill=None):
    """A :class:`GdpBlockSaved` of fresh caller buffers, optionally filled."""
    rows = {name: torch.empty(shape, dtype=dtype, device=device) for name, (shape, dtype) in entry.saved_shapes(heads, tokens).items()}
    if fill is not None:
        for t in rows.values():
            t.fill_(fill)
    return entry.GdpBlockSaved(**rows)


@pytest.mark.cpu_only_test
def test_the_saved_record_names_its_buffers():
    block = entry.GdpBlockFused("cpu", 6)
    shapes = block.saved_shapes(5)
    assert tuple(shapes) == entry.SAVED_NAMES == tuple(f.name for f in entry.dataclasses.fields(entry.GdpBlockSaved))
    assert shapes["q"] == ((5, 6, K), torch.bfloat16) and shapes["k"] == ((15, 6, K), torch.bfloat16) and shapes["v"] == ((15, 6, V), torch.bfloat16)
    assert shapes["gate"] == ((5, 6), torch.float32) and shapes["beta"] == ((15, 6), torch.float32) and shapes["core"] == ((5, 6, V), torch.bfloat16)
    assert sum(torch.empty(shape, dtype=dtype).numel() * torch.empty(0, dtype=dtype).element_size() for shape, dtype in shapes.values()) == 1552 * 6 * 5
    from cudnn.linear_attention import frost

    assert frost.GdpBlockSaved is entry.GdpBlockSaved


def saved_mutations():
    """name -> (change of the record given the call's operands, exception, message)."""

    def swap(field, make):
        def change(saved, positional, keyword):
            return entry.dataclasses.replace(saved, **{field: make(getattr(saved, field), positional, keyword)})

        return change

    cases = {"not a record": (lambda saved, positional, keyword: (saved.q, saved.k), TypeError, "saved must be a GdpBlockSaved")}
    for field in entry.SAVED_NAMES:
        cases[f"{field} is no tensor"] = (swap(field, lambda t, p, k: None), TypeError, f"saved.{field} must be a torch.Tensor")
        cases[f"{field} dtype"] = (swap(field, lambda t, p, k: t.double()), TypeError, f"saved.{field} must be torch")
        cases[f"{field} shape"] = (
            swap(field, lambda t, p, k: torch.empty((t.shape[0] + 1, *t.shape[1:]), dtype=t.dtype)),
            ValueError,
            f"saved.{field} must be \\[",
        )
        cases[f"{field} strides"] = (
            swap(field, lambda t, p, k: torch.empty((*t.shape[:-1], 2 * t.shape[-1]), dtype=t.dtype)[..., ::2]),
            ValueError,
            f"saved.{field} must be contiguous",
        )
        cases[f"{field} alignment"] = (
            swap(field, lambda t, p, k: torch.empty(t.numel() + 1, dtype=t.dtype)[1:].view(t.shape)),
            ValueError,
            f"saved.{field} must start at a 16-byte aligned",
        )
        cases[f"{field} lazy negative"] = (swap(field, lambda t, p, k: torch._neg_view(t)), NotImplementedError, f"saved.{field} without the lazy negative bit")
        cases[f"{field} requires grad"] = (
            swap(field, lambda t, p, k: t.requires_grad_()),
            NotImplementedError,
            f"saved.{field} is written in place and cannot require grad",
        )
    cases["core is out"] = (swap("core", lambda t, p, k: k["out"].view(t.shape)), ValueError, "must not alias")
    cases["q is a view inside a larger buffer"] = (swap("q", lambda t, p, k: torch.empty(2 * t.numel(), dtype=t.dtype)[: t.numel()].view(t.shape)), None, None)
    cases["gate overlaps A_log"] = (None, ValueError, "saved.gate must not alias A_log")
    cases["k overlaps v"] = (None, ValueError, "saved.k must not alias saved.v")
    return cases


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("case", sorted(saved_mutations()))
def test_a_saved_record_is_declined_by_field(case):
    change, error, message = saved_mutations()[case]
    heads, tokens = 6, 5
    positional, keyword = operands(heads, (tokens,))
    saved = saved_record(heads, tokens)
    if case == "gate overlaps A_log":
        pool = torch.empty(tokens * heads + heads)
        saved = entry.dataclasses.replace(saved, gate=pool[: tokens * heads].view(tokens, heads))
        positional["A_log"] = pool[tokens * heads - 2 : tokens * heads - 2 + heads].copy_(positional["A_log"])
    elif case == "k overlaps v":
        pool = torch.empty(saved.k.numel() + saved.v.numel(), dtype=torch.bfloat16)
        k = pool[: saved.k.numel()].view(saved.k.shape)
        saved = entry.dataclasses.replace(saved, k=k, v=pool[k.numel() - 64 * heads : k.numel() - 64 * heads + saved.v.numel()].view(saved.v.shape))
    else:
        saved = change(saved, positional, keyword)
    block = entry.GdpBlockFused("cpu", heads)
    call = dict(out=keyword["out"], saved=saved)
    if error is None:  # a served record: the call goes on to the device gate
        error, message = NotImplementedError, "CUDA tensors only"
    for _ in range(3):
        with pytest.raises(error, match=message):
            block(*(positional[n] for n in NAMES), **call)
    with pytest.raises(error, match=message if message != "CUDA tensors only" else "CUDA tensors only|compute capability"):
        block.compile(*(positional[n] for n in NAMES), **call)


@pytest.mark.cpu_only_test
def test_a_call_on_slots_declines_a_saved_record():
    positional, keyword = operands()
    with pytest.raises(NotImplementedError, match="saved is written by a stateless call only"):
        entry.GdpBlockFused("cpu", 6)(*(positional[n] for n in NAMES), **keyword, saved=saved_record(6, 5))


# ---- device ----


def served_device():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    cc = torch.cuda.get_device_capability(0)
    if not entry.cc_supported(cc):
        pytest.skip(f"{entry.NAME} serves compute capability {entry.SUPPORTED_CC_TEXT}; this device is {cc[0]}.{cc[1]}")
    msg = entry._dsl_error(cc)
    if msg is not None:
        pytest.skip(msg)
    return torch.device("cuda", 0)


def bits_equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool((a.contiguous().view(-1).view(torch.uint8) == b.contiguous().view(-1).view(torch.uint8)).all())


class Model:
    """One layer's parameters and a slot pool whose buffers start with arbitrary bytes."""

    def __init__(self, heads, slots, device, seed=0, spec=0, long=False):
        from cudnn.linear_attention import gated_delta_product_open_chunk_size

        self.heads, self.device = heads, device
        positional, _ = operands(heads, (1,), slots, device, seed)
        self.weights = [positional[n] for n in NAMES[2:]]
        self.block = entry.GdpBlockFused(device, heads)
        g = torch.Generator(device=device).manual_seed(seed + 1)
        self.state = torch.randn(slots, heads, V, K, generator=g, device=device)
        size = gated_delta_product_open_chunk_size(heads, long_sequences=long)
        self.open_chunk = torch.randint(0, 255, (slots, size), generator=g, device=device, dtype=torch.uint8)
        self.conv_state = torch.randn(slots, entry.conv_state_rows(spec), entry.conv_channels(heads), generator=g, device=device).to(torch.bfloat16)

    def rows(self, tokens, seed):
        g = torch.Generator().manual_seed(seed)
        return (torch.randn(tokens, entry.row_channels(self.heads), generator=g) * 0.5).to(torch.bfloat16).to(self.device)

    def call(self, x, lens, slots, positions, index_dtype=torch.int32, accepted=None):
        cu = [0]
        for n in lens:
            cu.append(cu[-1] + n)
        out = torch.empty(x.shape[0], self.heads * V, dtype=torch.bfloat16, device=self.device)
        window = {} if accepted is None else {"num_accepted_tokens": torch.tensor(accepted, dtype=torch.int32, device=self.device)}
        self.block(
            x, torch.tensor(cu, dtype=index_dtype, device=self.device), *self.weights,
            state=self.state, open_chunk=self.open_chunk, conv_state=self.conv_state,
            state_indices=torch.tensor(slots, dtype=index_dtype, device=self.device), positions=torch.tensor(positions, dtype=torch.int64, device=self.device), out=out,
            **window,
        )  # fmt: skip
        return out

    def windows(self, xs, starts, slots, drafts, accepts, seed=5):
        """Decode the sequences ``xs`` in window calls behind a prefill of ``starts[i]`` tokens: every call brings each
        unfinished sequence its next token and up to ``drafts[i]`` drafts (within the window limit), of which the next
        call keeps all, the ``first`` or a ``random`` number.  A kept draft is the sequence's own row, a dropped one
        another row.  Returns each sequence's kept rows, the prefill's in front."""
        import random

        from cudnn.linear_attention import gated_delta_product_window_limit as limit

        n = len(xs)
        outs = [[] for _ in range(n)]
        live = [i for i in range(n) if starts[i]]
        if live:
            out = self.call(torch.cat([xs[i][: starts[i]] for i in live]), [starts[i] for i in live], [slots[i] for i in live], [0] * len(live))
            for i, piece in zip(live, out.split([starts[i] for i in live])):
                outs[i].append(piece)
        at, kept, rng = list(starts), [1] * n, random.Random(seed)
        noise = self.rows(64, seed + 100)
        while any(at[i] < xs[i].shape[0] for i in range(n)):
            live = [i for i in range(n) if at[i] < xs[i].shape[0]]
            rows, counts, taken = [], [], []
            for i in live:
                count = min(drafts[i] + 1, limit(at[i]), xs[i].shape[0] - at[i])
                a = {"all": count, "first": 1, "random": rng.randint(1, count)}[accepts[i]]
                rows += [xs[i][at[i] : at[i] + a], noise[rng.randrange(40) :][: count - a]]
                counts.append(count)
                taken.append(a)
            out = self.call(torch.cat(rows), counts, [slots[i] for i in live], [at[i] for i in live], accepted=[kept[i] for i in live])
            for i, a, piece in zip(live, taken, out.split(counts)):
                outs[i].append(piece[:a])
                at[i] += a
                kept[i] = a
        return [torch.cat(pieces) for pieces in outs]

    def stateless(self, x, lens, index_dtype=torch.int32):
        cu = [0]
        for n in lens:
            cu.append(cu[-1] + n)
        out = torch.empty(x.shape[0], self.heads * V, dtype=torch.bfloat16, device=self.device)
        return self.block(x, torch.tensor(cu, dtype=index_dtype, device=self.device), *self.weights, out=out)

    def cuts(self, x, cuts, slot):
        return torch.cat([self.call(x[a:b], [b - a], [slot], [a]) for a, b in cuts])


@pytest.mark.parametrize("heads", (6, 24))
def test_prefill_equals_chunked_prefill_equals_decode(heads):
    device = served_device()
    model = Model(heads, 4, device)
    tokens = 150
    x = model.rows(tokens, 3)
    one = model.cuts(x, [(0, tokens)], 0)
    assert bool(torch.isfinite(one.float()).all())
    for label, cuts, slot in (
        ("chunked", [(0, 70), (70, 139), (139, tokens)], 1),
        ("cuts on block boundaries", [(0, 64), (64, 128), (128, tokens)], 2),
        ("prefill then one token per call", [(0, 101)] + [(t, t + 1) for t in range(101, tokens)], 3),
        ("one token per call from the first", [(t, t + 1) for t in range(70)], 1),
        ("open tokens, then past the block in one call", [(0, 63), (63, 129), (129, tokens)], 2),
        ("a call that ends two rows into a chunk", [(0, 10), (10, tokens)], 3),
    ):
        got = model.cuts(x, cuts, slot)
        assert bits_equal(got, one[: cuts[-1][1]]), label


def test_prefill_equals_chunked_prefill_equals_decode_past_the_first_boundary():
    """A sequence past 8192 tokens, on ``open_chunk`` rows of the long size: the recurrence cuts it at the anchored
    schedule's boundaries, and the block's calls on a slot (cut on and around them, one token per call across them) and
    its stateless call return the same bytes."""
    device = served_device()
    model = Model(6, 4, device, long=True)
    tokens = 10400
    x = model.rows(tokens, 5)
    one = model.cuts(x, [(0, tokens)], 0)
    assert bool(torch.isfinite(one.float()).all())
    assert bits_equal(model.stateless(x, [tokens]), one), "stateless"
    for label, cuts, slot in (
        ("cut on and around the boundaries", [(0, 8191), (8191, 8192), (8192, 10239), (10239, 10241), (10241, tokens)], 1),
        ("one token per call over the first boundary", [(0, 8150)] + [(t, t + 1) for t in range(8150, 8260)] + [(8260, tokens)], 2),
        ("one token per call over the second boundary", [(0, 10200)] + [(t, t + 1) for t in range(10200, 10300)] + [(10300, tokens)], 3),
    ):
        assert bits_equal(model.cuts(x, cuts, slot), one), label


def span_carry(model, sequences, seed=3):
    """The three carry buffers of a span call of ``sequences`` sequences, with arbitrary first contents: ``open_piece``
    holds ``PIECE_FILL``, a finite value, so a row the call left and a row a refusal filled with NaN differ."""
    g = torch.Generator(device=model.device).manual_seed(seed)
    state = torch.randn(sequences, model.heads, V, K, generator=g, device=model.device)
    conv_state = torch.randn(sequences, entry.TAPS - 1, entry.conv_channels(model.heads), generator=g, device=model.device).to(torch.bfloat16)
    return state, conv_state, torch.full((sequences, model.heads, 256, K), PIECE_FILL, device=model.device)


PIECE_FILL = 5.0


def span(model, x, lens, positions, carry, **kw):
    """One span call over the rows ``x`` of sequences of ``lens`` tokens that start at ``positions``."""
    cu = torch.tensor([sum(lens[:i]) for i in range(len(lens) + 1)], dtype=torch.int32, device=model.device)
    out = torch.empty(x.shape[0], model.heads * V, dtype=torch.bfloat16, device=model.device)
    state, conv_state, open_piece = carry
    got = model.block(
        x, cu, *model.weights, state=state, conv_state=conv_state,
        positions=torch.tensor(positions, dtype=torch.int64, device=model.device), out=out, open_piece=open_piece, **kw,
    )  # fmt: skip
    assert got is out
    return out


def slot_long_region(model, slot):
    """A long-size slot's long region as fp32 ``[heads, 256, K]``: the layout of an ``open_piece`` row."""
    from cudnn.linear_attention.frost.common.gdp_slot import LONG_BYTES, slot_tables

    start = slot_tables(model.heads, model.heads, model.heads, True).long
    return model.open_chunk[slot, start : start + model.heads * LONG_BYTES].clone().view(torch.float32).view(model.heads, 256, K)


@pytest.mark.parametrize("cuts", ([4096], [8192, 10240], [9216, 10240, 10304], [64, 8128, 10368]), ids=("first-piece", "boundaries", "mixed", "block-ends"))
def test_span_calls_return_the_bytes_of_the_stateless_call(cuts):
    """A sequence run as span calls cut at multiples of 64, each span in carry buffers of its own that receive the three
    rows the span in front left: the outputs joined are the stateless call's bytes, and the rows a span leaves are the
    slot's after a prefill of the same tokens (the pool row, the convolution rows, and past token 8192 the long region)."""
    device = served_device()
    model = Model(6, 4, device, long=True)
    tokens = 10400
    x = model.rows(tokens, 5)
    one = model.stateless(x, [tokens])
    assert bool(torch.isfinite(one.float()).all())
    outs, at, carry = [], 0, None
    for slot, cut in enumerate(cuts + [tokens]):
        last = carry
        carry = span_carry(model, 1, seed=slot)
        if at:
            carry[0].copy_(last[0])
            carry[1].copy_(last[1])
        if at >= 8192:
            carry[2].copy_(last[2])
        versions = [t._version for t in carry]
        outs.append(span(model, x[at:cut], [cut - at], [at], carry))
        assert all(t._version > was for t, was in zip(carry, versions)), cut
        if cut % 64 == 0:
            model.call(x[:cut], [cut], [slot % 4], [0])
            assert bits_equal(carry[0][0], model.state[slot % 4]), f"state row at {cut}"
            assert bits_equal(carry[1][0], model.conv_state[slot % 4]), f"conv_state row at {cut}"
            if cut >= 8192:
                assert bits_equal(carry[2][0], slot_long_region(model, slot % 4)), f"open_piece row at {cut}"
        at = cut
    assert bits_equal(torch.cat(outs), one), cuts


def test_packed_span_calls_return_each_sequence_bytes_and_write_the_saved_record():
    """Spans of several sequences and whole short sequences in one call, then the rest of each: every sequence's rows
    joined are the stateless call's, and a ``saved`` record handed to a span call holds the stateless call's
    intermediate rows of the same tokens."""
    device = served_device()
    model = Model(6, 4, device, long=True)
    lens = [10400, 300, 1, 9000]
    x = torch.cat([model.rows(n, 20 + i) for i, n in enumerate(lens)])
    starts = [sum(lens[:i]) for i in range(len(lens))]
    whole = saved_record(6, x.shape[0], device)
    one = model.block(x, torch.tensor(starts + [x.shape[0]], dtype=torch.int32, device=device), *model.weights, saved=whole)
    first = [(0, 0, 8192), (1, 0, 300), (2, 0, 1), (3, 0, 4096)]
    second = [(3, 4096, 9000), (0, 8192, 10400)]
    carry_a = span_carry(model, 4)
    rows_a = torch.cat([x[starts[i] + a : starts[i] + b] for i, a, b in first])
    out_a = span(model, rows_a, [b - a for _, a, b in first], [a for _, a, _ in first], carry_a)
    carry_b = span_carry(model, 2, seed=9)
    carry_b[0].copy_(carry_a[0][[3, 0]])
    carry_b[1].copy_(carry_a[1][[3, 0]])
    carry_b[2][1].copy_(carry_a[2][0])
    rows_b = torch.cat([x[starts[i] + a : starts[i] + b] for i, a, b in second])
    saved = saved_record(6, rows_b.shape[0], device, fill=7)
    out_b = span(model, rows_b, [b - a for _, a, b in second], [a for _, a, _ in second], carry_b, saved=saved)
    at = 0
    for spans, out in ((first, out_a), (second, out_b)):
        at = 0
        for i, a, b in spans:
            assert bits_equal(out[at : at + b - a], one[starts[i] + a : starts[i] + b]), (i, a, b)
            at += b - a
    at = 0
    for i, a, b in second:
        lo, n = starts[i] + a, b - a
        for name, per in (("q", 1), ("k", N), ("v", N), ("gate", 1), ("beta", N), ("core", 1)):
            got, want = getattr(saved, name), getattr(whole, name)
            assert bits_equal(got[at * per : (at + n) * per], want[lo * per : (lo + n) * per]), (name, i)
        at += n


def test_a_span_call_declines_by_name_and_refuses_a_position_on_the_device():
    """The typed declines of a span call (slot operands or window counts beside ``open_piece``, a missing carry operand, a carry buffer of
    another shape or dtype, an operand that requires grad, carry buffers that share bytes), none of which writes a row;
    and a position that is no multiple of 64 gives that sequence NaN rows and leaves the other sequence's bytes."""
    device = served_device()
    model = Model(6, 4, device, long=True)
    lens = [200, 130]
    x = model.rows(330, 4)
    one = model.stateless(x, lens)
    cu = torch.tensor([0, 200, 330], dtype=torch.int32, device=device)
    state, conv_state, piece = span_carry(model, 2)
    kept = [t.clone() for t in (state, conv_state)]
    positions = torch.zeros(2, dtype=torch.int64, device=device)
    good = dict(state=state, conv_state=conv_state, positions=positions, open_piece=piece)
    with pytest.raises(TypeError, match="neither open_chunk nor state_indices"):
        model.block(x, cu, *model.weights, **good, state_indices=torch.zeros(2, dtype=torch.int32, device=device))
    with pytest.raises(TypeError, match="neither open_chunk nor state_indices"):
        model.block(x, cu, *model.weights, **good, open_chunk=model.open_chunk)
    with pytest.raises(TypeError, match="num_accepted_tokens are the counts of a window call on slots; a span call .open_piece. takes none"):
        model.block(x, cu, *model.weights, **good, num_accepted_tokens=torch.ones(2, dtype=torch.int32, device=device))
    for name in ("state", "conv_state", "positions"):
        with pytest.raises(TypeError, match=f"; {name} must be a torch.Tensor"):
            model.block(x, cu, *model.weights, **{**good, name: None})
    for name, wrong in (("state", state[:1]), ("conv_state", conv_state[:, :2]), ("open_piece", piece[:, :, :128]), ("positions", positions[:1])):
        with pytest.raises(ValueError, match=f": {name} of a span call must be a contiguous"):
            model.block(x, cu, *model.weights, **{**good, name: wrong})
    for name, wrong in (("state", state.double()), ("open_piece", piece.half()), ("positions", positions.float())):
        with pytest.raises(TypeError, match=f": {name} must be torch"):
            model.block(x, cu, *model.weights, **{**good, name: wrong})
    with pytest.raises(NotImplementedError, match="forward only"):
        model.block(x.clone().requires_grad_(True), cu, *model.weights, **good)
    cu1 = torch.tensor([0, 330], dtype=torch.int32, device=device)
    for name, index in (("state", 0), ("conv_state", 1), ("open_piece", 2), ("positions", 3)):
        for with_saved in (False, True):
            one_row = [*span_carry(model, 1), positions[:1].clone()]
            one_row[2].fill_(4.0)
            wide = torch.cat([one_row[index], one_row[index]])[::2]
            rows = dict(zip(("state", "conv_state", "open_piece", "positions"), one_row)) | {name: wide}
            held = [t.clone() for t in rows.values()]
            out = torch.full((330, 6 * V), 9, dtype=torch.bfloat16, device=device)
            saved = saved_record(6, 330, device, fill=7) if with_saved else None
            with pytest.raises(ValueError, match=f"{name} of a span call must be a contiguous"):
                model.block(x, cu1, *model.weights, **rows, out=out, **({"saved": saved} if with_saved else {}))
            assert all(
                torch.equal(t, h) for t, h in zip(rows.values(), held)
            ), f"a one-row {name} with a row stride of two rows is refused, the carry unwritten"
            assert bool((out == 9).all()), name
            if with_saved:
                assert all(bool((getattr(saved, field.name) == 7).all()) for field in entry.dataclasses.fields(saved)), name
    shared = torch.zeros(piece.numel() + state.numel(), device=device)
    with pytest.raises(ValueError, match="must not alias"):
        model.block(
            x, cu, *model.weights, **{**good, "state": shared[: state.numel()].view_as(state), "open_piece": shared[64 : 64 + piece.numel()].view_as(piece)}
        )
    assert bits_equal(state, kept[0]) and bits_equal(conv_state, kept[1]) and bool((piece == PIECE_FILL).all())
    for bad in (32, -64, 2**40, 2**63 - 64):
        carry = span_carry(model, 2)
        out = span(model, x, lens, [bad, 0], carry)
        assert bool(torch.isnan(out[:200].float()).all()), bad
        assert bool(torch.isnan(carry[0][0]).all()) and bool(torch.isnan(carry[2][0]).all()), f"the carry of the span refused at {bad}"
        assert bits_equal(out[200:], one[200:]), bad
        assert bool((carry[2][1] == PIECE_FILL).all()), f"the open_piece row beside the span refused at {bad}"
        behind = span(model, x[:64], [64], [256], [t[:1] for t in carry])
        assert bool(torch.isnan(behind.float()).all()), f"the span behind the one refused at {bad}"
    carry = span_carry(model, 2)
    cu32 = torch.tensor([0, 200, 330], dtype=torch.int32, device=device)
    out = torch.empty(330, 6 * V, dtype=torch.bfloat16, device=device)
    model.block(
        x, cu32, *model.weights, state=carry[0], conv_state=carry[1], positions=torch.zeros(2, dtype=torch.int32, device=device), out=out, open_piece=carry[2]
    )
    assert bits_equal(out, one), "int32 positions"


def test_a_span_call_refuses_offsets_that_wrap_in_32_bits():
    """``cu_seqlens`` that leave the call's rows or wrap in 32 bits (int32 and int64) in a span call: every row of the
    output is NaN, and the rows around the output and around the call's carry rows keep their bytes."""
    device = served_device()
    model = Model(6, 4, device, long=True)
    x = model.rows(8, 3)
    one = model.stateless(x, [4, 4])
    patterns = (
        ([0, 4, 2**32 + 8], torch.int64),
        ([2**32, 2**32 + 4, 2**32 + 8], torch.int64),
        ([0, 2**32 + 4, 8], torch.int64),
        ([2**31 - 1, -(2**31), 8], torch.int32),
        ([0, 4, 8], torch.int32),
    )
    for offsets, dtype in patterns:
        carry = span_carry(model, 4)  # rows 0 and 3 stand guard
        kept = [t.clone() for t in carry]
        out = torch.full((24, model.heads * V), 9, dtype=torch.bfloat16, device=device)
        model.block(
            x, torch.tensor(offsets, dtype=dtype, device=device), *model.weights, state=carry[0][1:3], conv_state=carry[1][1:3],
            positions=torch.zeros(2, dtype=torch.int64, device=device), out=out[8:16], open_piece=carry[2][1:3],
        )  # fmt: skip
        if offsets == [0, 4, 8]:
            assert bits_equal(out[8:16], one), "offsets in range"
        else:
            assert bool(torch.isnan(out[8:16].float()).all()), offsets
            filled = bool(torch.isnan(carry[0][1:3]).all()) and bool(torch.isnan(carry[2][1:3]).all())
            assert filled, f"the state and open_piece rows of the call refused whole, {offsets}"
        assert bool((out[:8] == 9).all()) and bool((out[16:] == 9).all()), offsets
        for t, was in zip(carry, kept):
            assert bits_equal(t[0], was[0]) and bits_equal(t[3], was[3]), offsets


def test_a_span_call_keeps_the_carry_of_a_sequence_without_tokens():
    """A sequence without tokens in a span call of several is not run: at position 0 as at position 64 its ``state``,
    ``conv_state`` and ``open_piece`` rows keep their bytes, and the sequences around it, which start at position 0
    from rows of other contents, return the stateless call's bytes.  At a refused position its ``state`` and
    ``open_piece`` rows are NaN and its ``conv_state`` row keeps its bytes."""
    device = served_device()
    model = Model(6, 2, device)
    x = model.rows(130, 8)
    one = model.stateless(x, [70, 60])
    for at in (0, 64):
        carry = span_carry(model, 3)
        kept = [t.clone() for t in carry]
        out = span(model, x, [70, 0, 60], [0, at, 0], carry)
        assert bits_equal(out, one), at
        for name, t, was in zip(("state", "conv_state", "open_piece"), carry, kept):
            assert bits_equal(t[1], was[1]), f"the {name} row of the sequence without tokens at position {at}"
            assert not bits_equal(t[0], was[0]) or name == "open_piece", f"the {name} row of a sequence with tokens at position 0"
    kept = [t.clone() for t in span_carry(model, 3)]
    for bad in (32, -64, 2**40):
        carry = span_carry(model, 3)
        assert bits_equal(span(model, x, [70, 0, 60], [0, bad, 0], carry), one), bad
        assert bool(torch.isnan(carry[0][1]).all()) and bool(torch.isnan(carry[2][1]).all()), f"the carry of the sequence without tokens refused at {bad}"
        assert bool((carry[2][2] == PIECE_FILL).all()), bad
        assert bits_equal(carry[1][1], kept[1][1]), f"the conv_state row of the sequence without tokens refused at {bad}"


def test_a_span_call_without_any_token_is_declined():
    """A call holds at least one token: a span call without any raises on the host whatever its positions say, and the
    three carry buffers keep their bytes."""
    device = served_device()
    model = Model(6, 2, device)
    for positions in ([0, 0], [32, -64]):
        carry = span_carry(model, 2)
        kept = [t.clone() for t in carry]
        with pytest.raises(ValueError, match="at least one token"):
            span(model, model.rows(0, 8), [0, 0], positions, carry)
        for t, was in zip(carry, kept):
            assert bits_equal(t, was), positions


def test_the_span_table_is_made_by_the_first_span_call():
    """Constructing the block and running calls on slots and stateless calls does no device work for span calls: the
    table of a span call's sequences is absent until the first span call, which makes it once."""
    device = served_device()
    model = Model(6, 2, device)
    assert model.block._rows_of is None
    x = model.rows(70, 2)
    one = model.stateless(x, [70])
    model.call(x, [70], [0], [0])
    assert model.block._rows_of is None, "calls on slots and stateless calls make no span table"
    carry = span_carry(model, 1)
    assert bits_equal(span(model, x, [70], [0], carry), one)
    table = model.block._rows_of
    assert table is not None and table.dtype == torch.int32 and bool((table == torch.arange(table.shape[0], device=device)).all())
    span(model, x, [70], [0], span_carry(model, 1))
    assert model.block._rows_of is table


def test_a_span_call_repeated_past_the_launcher_threshold_follows_its_carry():
    """One span-call signature repeated 24 times, each from the rows the call in front left and at its own position:
    the launcher's replays return each span's bytes and move the carry."""
    device = served_device()
    model = Model(6, 4, device, long=True)
    tokens = 8192 + 24 * 64
    x = model.rows(tokens, 6)
    one = model.stateless(x, [tokens])
    carry = span_carry(model, 1)
    assert bits_equal(span(model, x[:8192], [8192], [0], carry), one[:8192])
    for at in range(8192, tokens, 64):
        assert bits_equal(span(model, x[at : at + 64], [64], [at], carry), one[at : at + 64]), at


def decline_of(run):
    """``(type, message)`` of what ``run`` raises; ``None`` when it returns."""
    try:
        run()
    except Exception as error:  # noqa: BLE001
        return type(error), str(error)
    return None


def compile_cases():
    """name -> a change of one call's ``(positional, keyword)``: the calls the host checks decline, of every kind of call."""

    def stateless(p, k):
        for name in SLOT_NAMES[:5]:
            del k[name]

    def span(p, k):
        conv = entry.conv_channels(6)
        del k["open_chunk"], k["state_indices"]
        k.update(state=torch.zeros(1, 6, V, K), conv_state=torch.zeros(1, entry.TAPS - 1, conv, dtype=torch.bfloat16), open_piece=torch.zeros(1, 6, 256, K))

    def after(first, then):
        return lambda p, k: (first(p, k), then(p, k))

    cases = {"served operands": lambda p, k: None, "stateless": stateless, "span": span}
    for name, (operand, change, _) in mutations().items():
        cases[name] = lambda p, k, operand=operand, change=change: (p if operand in p else k).__setitem__(operand, change(p, k))
    cases.update(
        {
            "window counts": lambda p, k: k.update(num_accepted_tokens=torch.ones(1, dtype=torch.int32)),
            "window counts int64": lambda p, k: k.update(num_accepted_tokens=torch.ones(1, dtype=torch.int64)),
            "window counts of another length": lambda p, k: k.update(num_accepted_tokens=torch.ones(2, dtype=torch.int32)),
            "saved on slots": lambda p, k: k.update(saved=saved_record(6, 5)),
            "x requires grad": lambda p, k: p.update(x=p["x"].clone().requires_grad_(True)),
            "state with the lazy negative bit": lambda p, k: k.update(state=torch._neg_view(k["state"])),
            "stateless with one slot operand": lambda p, k: k.update(state=None),
            "stateless with window counts": after(stateless, lambda p, k: k.update(num_accepted_tokens=torch.ones(1, dtype=torch.int32))),
            "stateless x requires grad": after(stateless, lambda p, k: p.update(x=p["x"].clone().requires_grad_(True))),
            "stateless out requires grad": after(stateless, lambda p, k: k.update(out=k["out"].clone().requires_grad_(True))),
            "stateless out is no tensor": after(stateless, lambda p, k: k.update(out=[0.0])),
            "stateless x with the lazy negative bit": after(stateless, lambda p, k: p.update(x=torch._neg_view(p["x"]))),
            "stateless saved": after(stateless, lambda p, k: k.update(saved=saved_record(6, 5))),
            "stateless saved of another length": after(stateless, lambda p, k: k.update(saved=saved_record(6, 4))),
            "span with state_indices": after(span, lambda p, k: k.update(state_indices=torch.zeros(1, dtype=torch.int32))),
            "span with open_chunk": after(span, lambda p, k: k.update(open_chunk=torch.zeros(1, 64, dtype=torch.uint8))),
            "span with window counts": after(span, lambda p, k: k.update(num_accepted_tokens=torch.ones(1, dtype=torch.int32))),
            "span without conv_state": after(span, lambda p, k: k.update(conv_state=None)),
            "span without positions": after(span, lambda p, k: k.update(positions=None)),
            "span open_piece fp16": after(span, lambda p, k: k.update(open_piece=k["open_piece"].half())),
            "span open_piece of another length": after(span, lambda p, k: k.update(open_piece=torch.zeros(2, 6, 256, K))),
            "span state of the slot pool": after(span, lambda p, k: k.update(state=torch.zeros(3, 6, V, K))),
            "span x requires grad": after(span, lambda p, k: p.update(x=p["x"].clone().requires_grad_(True))),
            "span out requires grad": after(span, lambda p, k: k.update(out=k["out"].clone().requires_grad_(True))),
            "span state is open_piece": after(span, lambda p, k: k.update(state=k["open_piece"][:, :, :V])),
            "span saved": after(span, lambda p, k: k.update(saved=saved_record(6, 5))),
            "span saved of another length": after(span, lambda p, k: k.update(saved=saved_record(6, 4))),
        }
    )
    return cases


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("case", sorted(compile_cases()))
def test_compile_declines_what_the_call_declines(case):
    """``compile()`` raises what the call of the same operands raises, type and message, for every kind of call."""
    positional, keyword = operands()
    compile_cases()[case](positional, keyword)
    block = entry.GdpBlockFused("cpu", 6)
    args = [positional[n] for n in NAMES]
    called = decline_of(lambda: block(*args, **keyword))
    assert called is not None, "an entry built for the CPU declines every call"
    assert decline_of(lambda: block.compile(*args, **keyword)) == called


WARM_KINDS = ("stateless", "slots", "decode", "window", "span")
WARM_LENS = {"decode": [1, 1], "window": [3, 2]}
WARM_CLASSES = {kind: (kind, None, False) for kind in WARM_KINDS}  # name -> kind, lens, slot rows of the long size
WARM_CLASSES.update({"slots-long": ("slots", None, True), "stateless-past-8192": ("stateless", [8300], False)})


def call_operands(model, kind, lens=None, seed=41):
    """``(positional, keyword)`` of one call of ``kind`` of ``model``'s block: sequences of ``lens`` tokens from position 0."""
    lens = lens or WARM_LENS.get(kind, [70, 9])
    device, n, tokens = model.device, len(lens), sum(lens)
    cu = torch.tensor([sum(lens[:i]) for i in range(n + 1)], dtype=torch.int32, device=device)
    keyword = dict(out=torch.full((tokens, model.heads * V), 3.0, dtype=torch.bfloat16, device=device))
    if kind == "span":
        state, conv_state, open_piece = span_carry(model, n, seed)
        keyword.update(state=state, conv_state=conv_state, positions=torch.zeros(n, dtype=torch.int64, device=device), open_piece=open_piece)
    elif kind != "stateless":
        keyword.update(
            state=model.state, open_chunk=model.open_chunk, conv_state=model.conv_state,
            state_indices=torch.arange(n, dtype=torch.int32, device=device), positions=torch.zeros(n, dtype=torch.int64, device=device),
        )  # fmt: skip
        if kind == "window":
            keyword["num_accepted_tokens"] = torch.ones(n, dtype=torch.int32, device=device)
    return [model.rows(tokens, seed), cu, *model.weights], keyword


def warm_model(kind, device, long=False):
    return Model(6, 3, device, spec=3 if kind == "window" else 0, long=long)


def guarded(t):
    """``t``'s values in the middle of a larger buffer of other bytes: ``(the view, the whole buffer)``."""
    size = t.numel() * t.element_size()
    whole = torch.full((size + 128,), 0xA5, dtype=torch.uint8, device=t.device)
    view = whole[64 : 64 + size].view(t.dtype).view(t.shape)
    view.copy_(t)
    return view, whole


@pytest.mark.parametrize("kind", WARM_KINDS)
def test_compile_writes_no_operand_and_nothing_around_it(kind):
    """``compile()`` of every kind of call, each operand a view inside a larger buffer: no byte of any operand or of the
    storage around it changes and no version moves; the call behind it then returns the bytes
    and leaves the slot or carry rows of the same call made without ``compile()``."""
    device = served_device()
    positional, keyword = call_operands(warm_model(kind, device), kind)
    reference = call_operands(warm_model(kind, device), kind)
    block = entry.GdpBlockFused(device, 6)
    held = {name: guarded(t) for name, t in {**dict(zip(NAMES, positional)), **keyword}.items()}
    was = {name: (whole.clone(), view._version) for name, (view, whole) in held.items()}
    args, kw = [held[name][0] for name in NAMES], {name: held[name][0] for name in keyword}
    for _ in range(2):  # in front of any call of this shape, then with everything built
        assert block.compile(*args, **kw) is None
        torch.cuda.synchronize()
        for name, (view, whole) in held.items():
            assert bits_equal(whole, was[name][0]), f"compile() changed bytes of {name} or around it"
            assert view._version == was[name][1] and view.grad_fn is None and not view.requires_grad, name
    got = block(*args, **kw)
    expected = block(*reference[0], **reference[1])
    assert bits_equal(got, expected)
    for name in keyword:
        assert bits_equal(held[name][0], reference[1][name]), f"{name} after the call"
        assert bool((held[name][1][:64] == 0xA5).all()) and bool((held[name][1][-64:] == 0xA5).all()), f"the bytes around {name}"


def test_compile_of_a_call_with_grad_records_nothing():
    """``compile()`` of a stateless call whose operands require grad, grad enabled, into a caller's ``out``: no graph
    reaches ``out``, no version moves and no byte changes; the call behind it records its graph and keeps its bytes."""
    device = served_device()
    model = warm_model("stateless", device)
    positional, keyword = call_operands(model, "stateless", [33, 5])
    leaves = [positional[0].clone().requires_grad_(True), positional[1], *(t.clone().requires_grad_(True) for t in positional[2:])]
    out = keyword["out"]
    kept, versions = out.clone(), [t._version for t in (*leaves, out)]
    assert model.block.compile(*leaves, out=out) is None
    torch.cuda.synchronize()
    assert out.grad_fn is None and not out.requires_grad and bits_equal(out, kept)
    assert [t._version for t in (*leaves, out)] == versions
    with torch.no_grad():
        plain = model.block(*positional)
    got = model.block(*leaves, out=out)
    assert got.requires_grad and bits_equal(got.detach(), plain)


def test_compile_of_a_call_the_launcher_replays_launches_nothing():
    """``compile()`` between the one-token steps of a signature the launcher already replays: it replays nothing, so no
    operand byte or version moves, and every step returns the bytes of the run without it."""
    from cudnn import cpp_launcher

    device = served_device()
    steps, runs, recordings = cpp_launcher.HOT_CALLS + 8, [], getattr(entry.block_call, "recordings", {})
    recordings.clear()  # what is recorded below is this test's signature
    for compiled in (True, False):
        model = warm_model("decode", device)
        positional, keyword = call_operands(model, "decode")
        tensors, outs = (*positional, *keyword.values()), []
        for step in range(steps):
            keyword["positions"].fill_(step)
            if compiled and step in (2, steps - 4):
                torch.cuda.synchronize()
                kept = [(t.clone(), t._version) for t in tensors]
                assert model.block.compile(*positional, **keyword) is None
                torch.cuda.synchronize()
                assert all(bits_equal(t, was) and t._version == version for t, (was, version) in zip(tensors, kept)), step
            outs.append(model.block(*positional, **keyword).clone())
        runs.append(outs)
    if cpp_launcher.ENABLED and not cpp_launcher.VERIFY:
        assert any(not isinstance(seen, int) for seen in recordings.values()), "the steps were never recorded"
    assert all(bits_equal(got, plain) for got, plain in zip(*runs))
    with cpp_launcher._building(), pytest.raises(RuntimeError, match="building"):
        model.block.compile(*positional, **keyword)


@pytest.mark.cpu_only_test
def test_building_holds_the_launches_of_its_thread_only():
    """Inside ``cpp_launcher._building()`` a launch on the calling thread does not run and one on another thread does;
    nesting is refused, and the launcher is as it was behind the block, also when the block raises."""
    import threading

    from cudnn import cpp_launcher

    ran = []

    def kernel(name):
        ran.append(name)
        return name

    assert cpp_launcher.launch(kernel, "before") == "before"
    with cpp_launcher._building():
        assert cpp_launcher.launch(kernel, "inside") is None
        other = threading.Thread(target=cpp_launcher.launch, args=(kernel, "another thread"))
        other.start()
        other.join()
        with pytest.raises(RuntimeError, match="building"):
            with cpp_launcher._building():
                pass
        assert cpp_launcher.launch(kernel, "behind the refused block") is None
    assert cpp_launcher.launch(kernel, "behind") == "behind"
    with pytest.raises(KeyError):
        with cpp_launcher._building():
            raise KeyError("raised inside")
    assert cpp_launcher.launch(kernel, "behind a raise") == "behind a raise"
    assert ran == ["before", "another thread", "behind", "behind a raise"]


def test_compile_declines_on_the_device_what_the_call_declines():
    """The declines only a served device reaches (the grad refusals of each kind of call, a view with the lazy negative
    bit, an inference-mode ``out`` of a call with grad, carry rows that share bytes, more sequences than a span call
    serves, and declines raised behind the binding checks: the recurrence's slot checks, a saved record on the path
    that skips its checks): ``compile()`` raises the call's error, and neither writes a row."""
    device = served_device()
    model = warm_model("slots", device)
    cases = []
    for kind in ("slots", "window", "span", "stateless"):
        positional, keyword = call_operands(model if kind != "window" else warm_model(kind, device), kind)
        if kind != "stateless":
            cases.append((f"{kind}: x requires grad", [positional[0].clone().requires_grad_(True), *positional[1:]], keyword))
        cases.append((f"{kind}: a weight with the lazy negative bit", [*positional[:3], torch._neg_view(positional[3]), *positional[4:]], keyword))
        cases.append((f"{kind}: out requires grad", positional, {**keyword, "out": keyword["out"].clone().requires_grad_(True)}))
    positional, keyword = call_operands(model, "stateless")
    with torch.inference_mode():
        made_in_inference = torch.zeros_like(keyword["out"])
    cases.append(
        ("stateless: an inference out of a call with grad", [positional[0].clone().requires_grad_(True), *positional[1:]], dict(out=made_in_inference))
    )
    positional, keyword = call_operands(model, "span")
    cases.append(("span: state inside open_piece", positional, {**keyword, "state": keyword["open_piece"][:, :, :V]}))
    many = entry.MAX_SPAN_SEQUENCES + 1
    cu = torch.arange(many + 1, dtype=torch.int32, device=device)
    carry = dict(
        state=torch.zeros(many, 6, V, K, device=device), conv_state=torch.zeros(many, entry.TAPS - 1, entry.conv_channels(6), dtype=torch.bfloat16, device=device),
        positions=torch.zeros(many, dtype=torch.int64, device=device), open_piece=torch.zeros(many, 6, 256, K, device=device),
    )  # fmt: skip
    cases.append(("span: too many sequences", [model.rows(many, 3), cu, *model.weights], carry))
    positional, keyword = call_operands(model, "slots")
    short = torch.zeros(3, model.open_chunk.shape[1] - 16, dtype=torch.uint8, device=device)
    cases.append(("slots: open_chunk rows of another size", positional, {**keyword, "open_chunk": short}))
    cases.append(("slots: x is no tensor", [[[0.0]], *positional[1:]], keyword))
    long = Model(6, 3, device, spec=3, long=True)
    positional, keyword = call_operands(long, "window")
    cases.append(("window: slot rows of the long size", positional, keyword))
    positional, keyword = call_operands(model, "stateless")
    cases.append(("stateless: a saved record of another length", positional, {**keyword, "saved": saved_record(6, 78, device)}))
    cases.append(("stateless: saved is no record", positional, {**keyword, "saved": (1, 2)}))
    cases.append(("stateless: out is no tensor", positional, {"out": [0.0]}))
    for name, args, kw in cases:
        written = [t for t in kw.values() if isinstance(t, torch.Tensor) and t.shape[0] < many]
        kept = [t.detach().clone() for t in written]
        called = decline_of(lambda: model.block(*args, **kw))
        assert called is not None and called[0] in (NotImplementedError, ValueError, TypeError), name
        assert decline_of(lambda: model.block.compile(*args, **kw)) == called, name
        assert all(bits_equal(t.detach(), was) for t, was in zip(written, kept)), name


WARM_PROCESS = """
import faulthandler
import hashlib
import json
import sys

faulthandler.dump_traceback_later(float(sys.argv[5]))
import cudnn
import torch

cudnn.__path__[:] = json.loads(sys.argv[1])
sys.path.insert(0, sys.argv[2])
import test_gdp_block_fused as t
from cudnn.frost import compiled_cache
from cudnn.linear_attention.ops import gdp

kind, lens, long = t.WARM_CLASSES[sys.argv[3]]
device = torch.device("cuda", 0)
model = t.warm_model(kind, device, long)
positional, keyword = t.call_operands(model, kind, lens)
operands = [*positional, *keyword.values()]


def digest_of(tensors):
    digest = hashlib.sha256()
    for t in tensors:
        digest.update(t.contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


held, versions = digest_of(operands), [t._version for t in operands]
if sys.argv[4] == "compile":
    model.block.compile(*positional, **keyword)
    torch.cuda.synchronize()
kept = digest_of(operands) == held and [t._version for t in operands] == versions
before, plans = dict(compiled_cache.stats()), len(gdp.fprop_cache)
out = model.block(*positional, **keyword)
torch.cuda.synchronize()
after = compiled_cache.stats()
built = sum(after[name] - before[name] for name in ("hits", "misses", "bypassed", "memo_hits", "lookup_hits")) + len(gdp.fprop_cache) - plans
print("WARM", built, digest_of([keyword[name] for name in sorted(keyword)]), kept, t.entry.__file__)
"""


@pytest.mark.parametrize("case", sorted(WARM_CLASSES))
def test_the_first_call_behind_compile_builds_nothing(case, tmp_path):
    """In a fresh process, ``compile()`` of each kind and size class of call changes no byte or version of its operands,
    the first call behind it loads or compiles no kernel and builds no plan (the same call without ``compile()`` does),
    and that call returns and leaves the bytes of the call alone."""
    import json
    import os
    import subprocess
    import sys

    served_device()
    here, limit = os.path.dirname(os.path.abspath(__file__)), 900
    roots = [os.path.dirname(os.path.dirname(os.path.abspath(cudnn.__file__))), os.path.dirname(os.path.dirname(here))]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([*roots, os.environ.get("PYTHONPATH", "")]))
    seen = {}
    for mode in ("compile", "call"):
        command = [sys.executable, "-c", WARM_PROCESS, json.dumps(list(cudnn.__path__)), here, case, mode, str(limit * 0.9)]
        try:
            run = subprocess.run(command, env=env, cwd=tmp_path, capture_output=True, text=True, timeout=limit)
        except subprocess.TimeoutExpired as late:
            text = [part.decode(errors="replace") if isinstance(part, bytes) else part or "" for part in (late.stdout, late.stderr)]
            raise AssertionError(f"the {mode} process of {case} timed out\n{text[0][-2000:]}\n{text[1][-6000:]}") from None
        lines = [line.split(maxsplit=4) for line in run.stdout.splitlines() if line.startswith("WARM ")]
        assert run.returncode == 0 and len(lines) == 1, run.stdout[-2000:] + run.stderr[-3000:]
        seen[mode] = (int(lines[0][1]), lines[0][2])
        assert os.path.realpath(lines[0][4]) == os.path.realpath(entry.__file__), "the fresh process imported another tree"
        assert lines[0][3] == "True", "compile(), first in its process, changed a byte or a version of an operand"
    assert seen["compile"][0] == 0, f"the first call ({case}) behind compile() built {seen['compile'][0]} kernels or plans"
    assert seen["call"][0] > 0, "the count sees the builds of a first call"
    assert seen["compile"][1] == seen["call"][1], "the bytes of the call behind compile() are those of the call alone"


@pytest.mark.parametrize("heads", (6, 24))
def test_a_stateless_call_returns_the_bytes_of_the_calls_on_slots(heads):
    """The call without slot operands (every sequence whole, from a zero state): one sequence against the prefill and
    the one-token calls of a slot, a packed call against each sequence alone, and no slot buffer written."""
    device = served_device()
    model = Model(heads, 2, device)
    kept = [t.clone() for t in (model.state, model.open_chunk, model.conv_state)]
    x = model.rows(400, 9)
    whole = model.stateless(x, [400])
    assert bool(torch.isfinite(whole.float()).all())
    for t, was in zip((model.state, model.open_chunk, model.conv_state), kept):
        assert bits_equal(t, was)
    assert bits_equal(whole, model.cuts(x, [(0, 400)], 0))
    assert bits_equal(whole[:70], model.cuts(x, [(t, t + 1) for t in range(70)], 1))
    lens = [150, 1, 64, 400, 2, 129, 3, 65, 7]
    packed = model.stateless(torch.cat([x[:n] for n in lens]), lens, index_dtype=torch.int64)
    at = 0
    for n in lens:
        assert bits_equal(packed[at : at + n], whole[:n]), n
        at += n
    with_empty = model.stateless(torch.cat([x[:5], x[:200]]), [5, 0, 200])
    assert bits_equal(with_empty[:5], whole[:5]) and bits_equal(with_empty[5:], whole[:200])


@pytest.mark.parametrize("heads", (6, 24))
def test_a_stateless_call_writes_its_intermediate_rows_into_the_saved_record(heads):
    """``saved=``: ``out`` keeps its bytes, the record holds the recurrence's operands and its output (the op run on the
    record's rows returns ``core``, the stages run apart on a slot hold the same operands), on a first call and on the
    calls the launcher replays, with and without grad, and every written buffer's version moves."""
    from cudnn.linear_attention import gated_delta_product

    device = served_device()
    model = Model(heads, 9, device)
    lens = [150, 1, 64, 0, 200, 2, 129, 3, 65, 7]
    x = torch.cat([model.rows(400, 9)[:n] for n in lens])
    tokens = x.shape[0]
    cu = torch.tensor([sum(lens[:i]) for i in range(len(lens) + 1)], dtype=torch.int32, device=device)
    want = model.stateless(x, lens)
    assert bool(torch.isfinite(want.float()).all())
    kept = None
    known = set(getattr(entry.stateless_call, "recordings", ()))
    for call in range(24):
        saved = saved_record(heads, tokens, device, fill=7) if call % 2 == 0 else saved
        versions = [getattr(saved, name)._version for name in entry.SAVED_NAMES]
        out = torch.full_like(want, 3)
        assert model.block(x, cu, *model.weights, out=out, saved=saved) is out
        assert bits_equal(out, want), call
        assert all(getattr(saved, name)._version > was for name, was in zip(entry.SAVED_NAMES, versions)), call
        rows = [getattr(saved, name) for name in entry.SAVED_NAMES]
        assert all(bool(torch.isfinite(t.float()).all()) for t in rows), call
        if kept is None:
            kept = [t.clone() for t in rows]
        for name, t, was in zip(entry.SAVED_NAMES, rows, kept):
            assert bits_equal(t, was), (call, name)
    from cudnn import cpp_launcher

    if cpp_launcher.ENABLED and not cpp_launcher.VERIFY:
        added = [state for key, state in entry.stateless_call.recordings.items() if key not in known]
        assert added and all(type(state) is not int for state in added)  # the signature with a record was recorded: later calls replayed it
    live = [n for n in lens if n]
    cu_live = torch.tensor([sum(live[:i]) for i in range(len(live) + 1)], dtype=torch.int32, device=device)
    core = gated_delta_product(*kept[:5], cu_live, N, scale=K**-0.5, batch_invariant=True, call_invariant=True, gate_domain="linear")
    assert bits_equal(core[0] if isinstance(core, tuple) else core, kept[5])
    apart = stages(model, x, live, list(range(len(live))), [0] * len(live))
    for name, was in zip(entry.SAVED_NAMES[:5], kept):
        assert bits_equal(apart[name], was), name
    assert bits_equal(apart["o"], kept[5]) and bits_equal(apart["out"], want)
    # with grad: the same bytes in out and in the record, and the backward runs
    leaves = [x.clone().requires_grad_()] + [w.clone().requires_grad_() for w in model.weights]
    saved = saved_record(heads, tokens, device, fill=7)
    versions = [getattr(saved, name)._version for name in entry.SAVED_NAMES]
    out = model.block(leaves[0], cu, *leaves[1:], saved=saved)
    assert out.grad_fn is not None and bits_equal(out.detach(), want)
    assert all(getattr(saved, name)._version > was for name, was in zip(entry.SAVED_NAMES, versions))
    for name, was in zip(entry.SAVED_NAMES, kept):
        assert bits_equal(getattr(saved, name), was) and not getattr(saved, name).requires_grad, name
    out.float().sum().backward()
    assert all(leaf.grad is not None and bool(torch.isfinite(leaf.grad.float()).all()) for leaf in leaves)
    # without grad a field that requires grad is written like any other; an inference-tensor record has no version to move
    with torch.no_grad():
        leaf = entry.dataclasses.replace(saved_record(heads, tokens, device, fill=7), core=torch.zeros_like(kept[5]).requires_grad_())
        assert bits_equal(model.block(x, cu, *model.weights, saved=leaf), want) and bits_equal(leaf.core, kept[5])
    with torch.inference_mode():
        frozen = saved_record(heads, tokens, device, fill=7)
        assert bits_equal(model.block(x, cu, *model.weights, saved=frozen), want)
    assert all(bits_equal(getattr(frozen, name), was) for name, was in zip(entry.SAVED_NAMES, kept))


def test_a_stateless_call_declines_an_out_that_is_no_tensor_by_name():
    device = served_device()
    model = Model(6, 1, device)
    cu = torch.tensor([0, 5], dtype=torch.int32, device=device)
    with pytest.raises(TypeError, match="out must be a torch.Tensor"), torch.no_grad():
        model.block(model.rows(5, 1), cu, *model.weights, out=[[0.0]])
    slots = dict(state=model.state, open_chunk=model.open_chunk, conv_state=model.conv_state)
    index = torch.zeros(1, dtype=torch.int32, device=device)
    with pytest.raises(TypeError, match="out must be a torch.Tensor"), torch.no_grad():
        model.block(model.rows(5, 1), cu, *model.weights, **slots, state_indices=index, positions=index, out=[[0.0]])


def test_a_replayed_stateless_call_declines_a_saved_record_it_cannot_write():
    device = served_device()
    model = Model(6, 1, device)
    x = model.rows(30, 6)
    cu = torch.tensor([0, 30], dtype=torch.int32, device=device)
    saved = saved_record(6, 30, device)
    known = set(getattr(entry.stateless_call, "recordings", ()))
    for _ in range(20):
        want = model.block(x, cu, *model.weights, saved=saved).clone()
    from cudnn import cpp_launcher

    if cpp_launcher.ENABLED and not cpp_launcher.VERIFY:
        added = [state for key, state in entry.stateless_call.recordings.items() if key not in known]
        assert added and all(type(state) is not int for state in added)  # the next calls would be replayed
    kept = [getattr(saved, name).clone() for name in entry.SAVED_NAMES]
    out = torch.empty_like(want)
    for label, record, error, message in (
        (
            "misaligned",
            entry.dataclasses.replace(saved, q=torch.empty(saved.q.numel() + 1, dtype=torch.bfloat16, device=device)[1:].view(saved.q.shape)),
            ValueError,
            "saved.q must start at a 16-byte aligned",
        ),
        ("core is out", entry.dataclasses.replace(saved, core=out.view(saved.core.shape)), ValueError, "saved.core must not alias out"),
        ("a missing field", entry.dataclasses.replace(saved, v=None), TypeError, "saved.v must be a torch.Tensor"),
        ("a short record", saved_record(6, 29, device), ValueError, "saved.q must be"),
    ):
        with pytest.raises(error, match=message):
            model.block(x, cu, *model.weights, out=out, saved=record)
        with pytest.raises(error, match=message):  # and through the graph of a call with grad
            model.block(x.clone().requires_grad_(), cu, *model.weights, out=torch.empty_like(want) if label != "core is out" else out, saved=record)
    lazy = entry.dataclasses.replace(saved, gate=torch._neg_view(saved.gate))
    with pytest.raises(NotImplementedError, match="saved.gate without the lazy negative bit"):
        model.block(x, cu, *model.weights, saved=lazy)
    wants_grad = entry.dataclasses.replace(saved, core=saved.core.clone().requires_grad_())
    with pytest.raises(NotImplementedError, match="saved.core is written in place and cannot require grad"):
        model.block(x, cu, *model.weights, saved=wants_grad)
    shared = torch.empty(saved.q.numel() + 64, dtype=torch.bfloat16, device=device)
    overlapping = entry.dataclasses.replace(
        saved, q=shared[: saved.q.numel()].view(saved.q.shape), core=shared[64 : 64 + saved.core.numel()].view(saved.core.shape)
    )
    with pytest.raises(ValueError, match="must not alias"):
        model.block(x, cu, *model.weights, saved=overlapping)
    for name, was in zip(entry.SAVED_NAMES, kept):
        assert bits_equal(getattr(saved, name), was), name
    assert bits_equal(model.block(x, cu, *model.weights, saved=saved), want)
    saved_graph = (saved.gate * torch.ones((), device=device, requires_grad=True)).sum()
    model.block(x, cu, *model.weights, saved=saved)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        saved_graph.backward()


def test_a_saved_field_may_share_a_version_counter_with_an_input_of_a_call_with_grad():
    """``x`` and fields of the record as disjoint views of one tensor share its version counter: the call's bump of the
    fields comes in front of the versions autograd keeps of its inputs, so the backward runs."""
    device = served_device()
    model = Model(6, 1, device)
    x = model.rows(30, 6)
    cu = torch.tensor([0, 30], dtype=torch.int32, device=device)
    with torch.no_grad():
        apart = saved_record(6, 30, device)
        want = model.block(x, cu, *model.weights, saved=apart).clone()
    grads = []
    for shared in (False, True):
        saved = saved_record(6, 30, device)
        rows = x.clone()
        if shared:
            flat = torch.zeros(x.numel() + saved.q.numel() + saved.core.numel(), dtype=torch.bfloat16, device=device)
            rows = flat[: x.numel()].view(x.shape).copy_(x)
            q = flat[x.numel() : x.numel() + saved.q.numel()].view(saved.q.shape)
            saved = entry.dataclasses.replace(saved, q=q, core=flat[x.numel() + saved.q.numel() :].view(saved.core.shape))
            assert rows._version == q._version  # one counter
        weights = [*model.weights[:3], model.weights[3].clone().requires_grad_()]
        out = model.block(rows, cu, *weights, saved=saved)
        assert bits_equal(out.detach(), want) and bits_equal(rows, x), shared
        for name in entry.SAVED_NAMES:
            assert bits_equal(getattr(saved, name), getattr(apart, name)), (shared, name)
        out.float().sum().backward()
        grads.append(weights[3].grad.float())
    assert bool(torch.isfinite(grads[0]).all()) and float((grads[0] - grads[1]).abs().max()) <= 1e-3 * float(grads[0].abs().max())


def test_a_call_declined_in_front_of_its_first_launch_bumps_no_version(monkeypatch):
    """A graph that saved a buffer stays valid through a call its checks decline (nothing was written); a failure
    behind the first launch still moves the versions of what the call may have written."""
    from cudnn.linear_attention.frost.kernel import gdp_block_f16 as kernels

    device = served_device()
    model = Model(6, 2, device)
    x = model.rows(30, 6)
    cu = torch.tensor([0, 30], dtype=torch.int32, device=device)
    index = torch.zeros(1, dtype=torch.int32, device=device)
    slots = dict(state=model.state, open_chunk=model.open_chunk, conv_state=model.conv_state)

    def versions(*tensors):
        return [t._version for t in tensors]

    short = saved_record(6, 29, device, fill=1)
    earlier = (short.gate * torch.ones((), device=device, requires_grad=True)).sum()
    out = torch.zeros(30, 6 * V, dtype=torch.bfloat16, device=device)
    fields = [getattr(short, name) for name in entry.SAVED_NAMES]
    before = versions(out, *fields)
    for grad in (False, True):
        with pytest.raises(ValueError, match="saved.q must be"):
            model.block(x.clone().requires_grad_(grad), cu, *model.weights, out=out, saved=short)
    assert versions(out, *fields) == before
    earlier.backward()  # the graph on the record's gate is intact
    written = (out, model.state, model.open_chunk, model.conv_state)
    before = versions(*written)
    with pytest.raises(TypeError, match="open_chunk is missing"), torch.no_grad():
        model.block(x, cu, *model.weights, **{**slots, "open_chunk": None}, state_indices=index, positions=index, out=out)
    with pytest.raises(ValueError, match="state must be"), torch.no_grad():
        model.block(x, cu, *model.weights, **{**slots, "state": model.state[:, :, :, :-1]}, state_indices=index, positions=index, out=out)
    with pytest.raises(ValueError, match="out must be"), torch.no_grad():
        model.block(x, cu, *model.weights, out=out[:29])
    assert versions(*written) == before

    def fail_post_launch(*args, **kwargs):
        raise RuntimeError("the post launch failed")

    monkeypatch.setattr(kernels, "run_post", fail_post_launch)
    rows = model.rows(33, 7)  # a row count no earlier call had: the launcher runs the call's Python
    cu = torch.tensor([0, 33], dtype=torch.int32, device=device)
    record = saved_record(6, 33, device)
    out = torch.zeros(33, 6 * V, dtype=torch.bfloat16, device=device)
    fields = [getattr(record, name) for name in entry.SAVED_NAMES]
    for grad in (False, True):
        before = versions(out, *fields)
        with pytest.raises(RuntimeError, match="the post launch failed"):
            model.block(rows.clone().requires_grad_(grad), cu, *model.weights, out=out, saved=record)
        assert all(now > was for now, was in zip(versions(out, *fields), before)), grad
    written = (out, model.state, model.open_chunk, model.conv_state)
    before = versions(*written)
    with pytest.raises(RuntimeError, match="the post launch failed"), torch.no_grad():
        model.block(rows, cu, *model.weights, **slots, state_indices=index, positions=index, out=out)
    assert all(now > was for now, was in zip(versions(*written), before))


def test_a_stateless_call_with_offsets_that_do_not_partition_the_rows_is_refused():
    device = served_device()
    model = Model(6, 1, device)
    x = model.rows(20, 2)
    for cu in ([0, 12, 19], [1, 12, 20], [0, 15, 12, 20], [0, 30, 20]):
        out = torch.zeros(20, 6 * V, dtype=torch.bfloat16, device=device)
        model.block(x, torch.tensor(cu, dtype=torch.int32, device=device), *model.weights, out=out)
        assert bool(torch.isnan(out.float()).all()), cu


def test_a_stateless_call_with_grad_keeps_the_bytes_and_returns_the_torch_model_gradients():
    """With grad enabled the stateless call returns the kernels' bytes, and its backward the gradients of
    ``torch_block`` (fp32 torch around the op's default recurrence), seeded at the kernels' output, for the operands
    that require grad; a step against them lowers a loss computed by the kernels.  The head count is this test's own,
    so its first call, which compiles, is the one whose operands require grad."""
    device = served_device()
    heads = 8
    model = Model(heads, 1, device)
    lens = [70, 0, 5, 130]
    x = model.rows(sum(lens), 13)
    cu = torch.tensor([0, 70, 70, 75, 205], dtype=torch.int32, device=device)
    target = torch.randn(x.shape[0], heads * V, generator=torch.Generator().manual_seed(3)).to(device)

    def loss_of(out):
        return (out.float() - target).square().mean()

    def close(a, b):
        return float((a.float() - b.float()).abs().max()) <= 1e-3 * float(b.float().abs().max())

    leaves = [t.clone().requires_grad_(True) for t in (x, *model.weights)]
    out = model.block(leaves[0], cu, *leaves[1:])
    model.block.compile(leaves[0], cu, *leaves[1:])
    with torch.no_grad():
        plain = model.block(x, cu, *model.weights)
    assert out.requires_grad and bits_equal(out.detach(), plain)
    out.retain_grad()
    loss_of(out).backward()
    twins = [t.clone().requires_grad_(True) for t in (x, *model.weights)]
    by_torch = entry.torch_block(twins[0], cu, *twins[1:], heads)
    assert ((by_torch - plain.float()).abs().mean() / plain.float().abs().mean()).item() < 0.01  # the model is the block
    want = torch.autograd.grad(by_torch, twins, out.grad.float())  # seeded at the kernels' output
    for name, leaf, grad in zip(("x", "conv_weight", "A_log", "dt_bias", "norm_weight"), leaves, want):
        assert leaf.grad is not None and leaf.grad.dtype == leaf.dtype and leaf.grad.shape == leaf.shape, name
        assert bool(torch.isfinite(leaf.grad.float()).all()) and float(leaf.grad.float().abs().max()) > 0, name
        assert close(leaf.grad, grad), name  # the default recurrence's backward does not repeat its bytes
    # only the operands that require grad get one; a caller's ``out`` that is a view carries the graph
    only = [x.clone().requires_grad_(True), model.weights[0], model.weights[1].clone().requires_grad_(True), model.weights[2], model.weights[3]]
    wide = torch.zeros(x.shape[0] + 16, heads * V, dtype=torch.bfloat16, device=device)
    again = model.block(only[0], cu, *only[1:], out=wide[8 : 8 + x.shape[0]])
    assert bits_equal(again.detach(), plain) and bits_equal(wide[8 : 8 + x.shape[0]].detach(), plain)
    assert not bool(wide[:8].any()) and not bool(wide[8 + x.shape[0] :].any())
    with torch.autocast("cuda", dtype=torch.bfloat16):  # the backward keeps its fp32 inside autocast
        loss_of(wide[8 : 8 + x.shape[0]]).backward()  # and through the buffer the view belongs to
    assert close(only[0].grad, leaves[0].grad) and close(only[2].grad, leaves[2].grad) and only[1].grad is None
    with torch.no_grad():
        base = float(loss_of(plain))
        a_log = model.weights[1] - 0.05 * leaves[2].grad / leaves[2].grad.abs().max()
        dt_bias = model.weights[2] - 0.05 * leaves[3].grad / leaves[3].grad.abs().max()
        assert float(loss_of(model.block(x, cu, model.weights[0], a_log, dt_bias, model.weights[3]))) < base
    # declines: a second derivative, an ``out`` that requires grad or that autograd cannot write through, a refused call
    twice = [t.clone().requires_grad_(True) for t in (x, *model.weights)]
    with pytest.raises(NotImplementedError, match="create_graph"):
        torch.autograd.grad(model.block(twice[0], cu, *twice[1:]).float().square().sum(), twice[2], create_graph=True)
    with pytest.raises(NotImplementedError, match="cannot require grad"):
        model.block(twice[0], cu, *twice[1:], out=torch.zeros_like(plain).requires_grad_(True))
    with pytest.raises(NotImplementedError, match="cannot require grad"):
        model.block.compile(twice[0], cu, *twice[1:], out=torch.zeros_like(plain).requires_grad_(True))
    with torch.inference_mode():
        made_in_inference = torch.zeros_like(plain)
    with pytest.raises(NotImplementedError, match="inference tensor"):
        model.block(twice[0], cu, *twice[1:], out=made_in_inference)
    with torch.no_grad():
        assert bits_equal(model.block(x, cu, *model.weights, out=made_in_inference), plain)
    with torch.no_grad():
        made_without_grad = torch.zeros(x.shape[0] + 8, heads * V, dtype=torch.bfloat16, device=device)[: x.shape[0]]
    with pytest.raises(NotImplementedError, match="view autograd cannot write through"):
        model.block(twice[0], cu, *twice[1:], out=made_without_grad)
    refused = model.block(twice[0], torch.tensor([0, 12, 19], dtype=torch.int32, device=device), *twice[1:])
    assert bool(torch.isnan(refused.float()).all())
    with pytest.raises(ValueError, match="cu_seqlens"):
        refused.float().sum().backward()
    # a stateless call without grad still tells a graph that saved out's earlier rows
    buffer = torch.ones_like(plain)
    scale = torch.ones((), device=device, requires_grad=True)
    stale = (buffer * scale.to(torch.bfloat16)).sum()  # the product saves ``buffer`` for its backward
    model.block(x, cu, *model.weights, out=buffer)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        stale.backward()


@pytest.mark.parametrize("slots", (False, True))
def test_a_first_call_without_grad_takes_operands_that_require_grad(slots):
    """Under ``torch.no_grad()`` a parameter that requires grad is an operand like any other, on the first call of a head
    count (the one that compiles) as on the later ones."""
    device = served_device()
    heads = 12 if slots else 10
    model = Model(heads, 1, device)
    x = model.rows(40, 4)
    weights = [torch.nn.Parameter(t.clone()) for t in model.weights]
    cu = torch.tensor([0, 40], dtype=torch.int32, device=device)
    kw = {}
    if slots:
        kw = dict(
            state=model.state, open_chunk=model.open_chunk, conv_state=model.conv_state,
            state_indices=torch.zeros(1, dtype=torch.int32, device=device), positions=torch.zeros(1, dtype=torch.int64, device=device),
            out=torch.empty(40, heads * V, dtype=torch.bfloat16, device=device),
        )  # fmt: skip
    with torch.no_grad():
        got = model.block(x, cu, *weights, **kw)
        want = model.stateless(x, [40])
    assert not got.requires_grad and bits_equal(got, want)


@pytest.mark.cpu_only_test
def test_a_call_with_some_slot_operands_is_declined():
    positional, keyword = operands()
    block = entry.GdpBlockFused("cpu", 6)
    for name in ("state", "open_chunk", "conv_state", "state_indices", "positions"):
        with pytest.raises(TypeError, match=name):
            block(*positional.values(), **{**keyword, name: None})
    stateless = (*positional.values(), None, None, None, None, None, keyword["out"])
    assert entry.check_binding(6, *stateless, device="cpu") == (5, 1)


def test_a_packed_call_returns_each_sequence_solo_bytes_and_continues_from_its_slots():
    device = served_device()
    model = Model(6, 5, device)
    x = model.rows(200, 5)
    one = model.cuts(x, [(0, 200)], 4)
    lens = [80, 200, 37]
    packed = model.call(torch.cat([x[:n] for n in lens]), lens, [3, 0, 2], [0, 0, 0])
    at = 0
    for n in lens:
        assert bits_equal(packed[at : at + n], one[:n])
        at += n
    again = model.call(torch.cat([x[80:200], x[37:100]]), [120, 63], [3, 2], [80, 37])
    assert bits_equal(again[:120], one[80:200]) and bits_equal(again[120:], one[37:100])
    one_each = model.call(torch.cat([x[100:101], x[200 - 1 : 200]]), [1, 1], [2, 1], [100, 0])
    assert bits_equal(one_each[:1], one[100:101])


def test_int64_index_operands_give_the_same_bytes():
    device = served_device()
    model = Model(6, 3, device)
    x = model.rows(90, 7)
    a = model.call(x, [50, 40], [0, 1], [0, 0], index_dtype=torch.int32)
    b = model.call(x, [50, 40], [2, 1], [0, 0], index_dtype=torch.int64)
    assert bits_equal(a, b)


def stage_buffers(model, x, lens, slots, positions):
    """The buffers of the block's kernels over the model's slots, and the compiled kernels."""
    from cudnn.linear_attention.frost.kernel import gdp_block_f16 as kernels

    h, dev, t = model.heads, model.device, x.shape[0]
    cu = [0]
    for n in lens:
        cu.append(cu[-1] + n)
    conv_weight, a_log, dt_bias, norm_weight = model.weights
    buffers = dict(
        x=x, cu_seqlens=torch.tensor(cu, dtype=torch.int32, device=dev), positions=torch.tensor(positions, dtype=torch.int64, device=dev),
        cu_safe=torch.empty(len(cu), dtype=torch.int32, device=dev), open_chunk=model.open_chunk,
        state_indices=torch.tensor(slots, dtype=torch.int32, device=dev), conv_weight=conv_weight, conv_state=model.conv_state, a_log=a_log, dt_bias=dt_bias,
        norm_weight=norm_weight, out=torch.empty(t, h * V, dtype=torch.bfloat16, device=dev),
        q=torch.empty(t, h, K, dtype=torch.bfloat16, device=dev), k=torch.empty(t * N, h, K, dtype=torch.bfloat16, device=dev),
        v=torch.empty(t * N, h, V, dtype=torch.bfloat16, device=dev), gate=torch.empty(t, h, device=dev), beta=torch.empty(t * N, h, device=dev),
        state=model.state,
    )  # fmt: skip
    buffers["accepted"] = buffers["kept"] = buffers["cu_safe"]  # a call without counts reads neither
    stream = torch.cuda.current_stream(dev).cuda_stream
    return buffers, kernels.build_block({**buffers, "o": buffers["out"]}, heads=h, device=dev.index, stream=stream), stream


def stages(model, x, lens, slots, positions):
    """The block's stages run apart on the same slots: its ``pre`` launch, the op, its ``post`` launch."""
    from cudnn.linear_attention import gated_delta_product
    from cudnn.linear_attention.frost.kernel import gdp_block_f16 as kernels

    buffers, compiled, stream = stage_buffers(model, x, lens, slots, positions)
    kernels.run_pre(compiled, buffers, heads=buffers["state"].shape[1], stream=stream)
    core = gated_delta_product(
        buffers["q"], buffers["k"], buffers["v"], buffers["gate"], buffers["beta"], buffers["cu_safe"], N,
        scale=K**-0.5, batch_invariant=True, call_invariant=True, gate_domain="linear",
        initial_state=model.state, state_indices=buffers["state_indices"], open_chunk=model.open_chunk, positions=buffers["positions"],
    )  # fmt: skip
    buffers["o"] = core[0] if isinstance(core, tuple) else core
    kernels.run_post(compiled, buffers, heads=buffers["state"].shape[1], stream=stream)
    return buffers


@pytest.mark.parametrize("heads", (6, 24))
def test_the_rows_a_prep_thread_walks_change_no_byte(heads, monkeypatch):
    """A long call's prep threads walk several rows each; the operands are the same bytes for any run length."""
    from cudnn.linear_attention.frost.kernel import gdp_block_f16 as kernels

    device = served_device()
    model = Model(heads, 6, device)
    lens, slots, positions = [1, 2, 3, 4, 150, 61, 9, 600, 300], [5, 0, 3, 1, 2, 4, 9, 1, 0], [0, 7, 0, 2, 0, 5, 3, 0, 40]
    buffers, compiled, stream = stage_buffers(model, model.rows(sum(lens), 11), lens, slots, positions)
    names = ("q", "k", "v", "gate", "beta")
    assert kernels.prep_run(sum(lens)) > 1
    kernels.run_pre(compiled, buffers, heads=heads, stream=stream)
    want = [buffers[name].clone() for name in names]
    assert all(bool(torch.isfinite(rows.float()).all()) for rows in want)
    for run in (1, 2, 3, 5, kernels.MAX_RUN, 4 * kernels.MAX_RUN):
        monkeypatch.setattr(kernels, "prep_run", lambda total, run=run: run)
        for name in names:
            buffers[name].fill_(7)
        kernels.run_pre(compiled, buffers, heads=heads, stream=stream)
        for name, rows in zip(names, want):
            assert bits_equal(buffers[name], rows), (run, name)


def test_the_entry_equals_its_stages_run_apart_and_its_slots_serve_the_op():
    device = served_device()
    a, b = Model(6, 2, device), Model(6, 2, device)
    x = a.rows(100, 9)
    first = a.call(x[:77], [77], [1], [0])
    apart = stages(b, x[:77], [77], [1], [0])
    assert bits_equal(first, apart["out"])
    for name in ("state", "open_chunk", "conv_state"):
        assert bits_equal(getattr(a, name)[1], getattr(b, name)[1]), name
    # the stages continue from the entry's slot and the entry from the stages' slot
    assert bits_equal(stages(a, x[77:], [23], [1], [77])["out"], b.call(x[77:], [23], [1], [77]))


def reference(model, x):
    """The block of one sequence from position 0 in fp32 torch around the op's recurrence."""
    import torch.nn.functional as F

    from cudnn.linear_attention import gated_delta_product

    h, t = model.heads, x.shape[0]
    conv = entry.conv_channels(h)
    conv_weight, a_log, dt_bias, norm_weight = model.weights
    z, mixed, b, a = x.float().split([h * V, conv, N * h, h], dim=-1)
    y = F.conv1d(mixed.t().unsqueeze(0), conv_weight.float().reshape(conv, 1, entry.TAPS), padding=entry.TAPS - 1, groups=conv)[0, :, :t].t()
    y = F.silu(y.to(torch.bfloat16).float()).to(torch.bfloat16).float()
    v, k, q = y.split([N * h * V, N * h * K, h * K], dim=-1)
    k, q = k.reshape(t * N, h, K), q.reshape(t, h, K)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    gate = (-a_log.exp() * F.softplus(a + dt_bias)).exp()
    beta = b.sigmoid().to(torch.bfloat16).float().reshape(t * N, h)
    core = gated_delta_product(
        q.to(torch.bfloat16).contiguous(), k.to(torch.bfloat16).contiguous(), v.reshape(t * N, h, V).to(torch.bfloat16).contiguous(), gate.contiguous(), beta.contiguous(),
        torch.tensor([0, t], dtype=torch.int32, device=x.device), N,
        scale=K**-0.5, batch_invariant=True, call_invariant=True, gate_domain="linear", initial_state=torch.zeros(1, h, V, K, device=x.device),
    )  # fmt: skip
    core = (core[0] if isinstance(core, tuple) else core).float().reshape(t, h, V)
    hs = core * F.silu(z).reshape(t, h, V)
    hs = hs * torch.rsqrt(hs.square().mean(-1, keepdim=True) + 1e-5)
    return hs.reshape(t, h * V) * norm_weight.float()


def test_the_block_matches_a_torch_model_of_its_stages():
    device = served_device()
    model = Model(6, 1, device)
    x = model.rows(96, 11)
    got = model.call(x, [96], [0], [0]).float()
    want = reference(model, x)
    assert (got - want).abs().max().item() < 0.1
    assert ((got - want).abs().mean() / want.abs().mean()).item() < 0.01


def test_a_strongly_negative_gate_input_keeps_its_decay():
    """Where ``1 + exp(a + dt_bias)`` rounds to one, the gate still decays by ``exp(-exp(A_log) exp(a + dt_bias))``."""
    import torch.nn.functional as F

    device = served_device()
    model = Model(6, 1, device)
    for a_log, shifted in ((18.0, -18.0), (17.0, -17.0), (12.0, -12.0), (0.5, -3.0)):
        model.weights[1] = torch.full((6,), a_log, device=device)
        x = model.rows(4, 2)
        x[:, -6:] = shifted - float(model.weights[2][0])
        buffers, compiled, stream = stage_buffers(model, x, [4], [0], [0])
        from cudnn.linear_attention.frost.kernel import gdp_block_f16 as kernels

        kernels.run_pre(compiled, buffers, heads=6, stream=stream)
        want = (-model.weights[1].exp() * F.softplus(x[:, -6:].float() + model.weights[2])).exp()
        assert torch.allclose(buffers["gate"], want, rtol=2e-2, atol=1e-6), (a_log, shifted, buffers["gate"][0], want[0])


def test_the_gate_keeps_the_source_rounding_above_the_cancelled_tail():
    """Both sides of the transition: where ``1 + e^x`` is still above one in fp32 the gate is that of ``log(1 + e^x)``
    in fp32 (the rounding of the implementation this block's bytes follow, far from ``log1p`` there), and just below
    it is that of ``e^x``."""
    device = served_device()
    model = Model(6, 1, device)
    from cudnn.linear_attention.frost.kernel import gdp_block_f16 as kernels

    for shifted, tail in ((-16.0, False), (-16.625, False), (-16.75, True), (-17.0, True)):
        model.weights[1] = torch.full((6,), -shifted, device=device)
        x = model.rows(4, 2)
        x[:, -6:] = shifted - float(model.weights[2][0])
        buffers, compiled, stream = stage_buffers(model, x, [4], [0], [0])
        kernels.run_pre(compiled, buffers, heads=6, stream=stream)
        xa = x[:, -6:].float() + model.weights[2]
        grown = xa.exp()
        assert bool(((1 + grown) == 1).all()) == tail, shifted
        want = (-model.weights[1].exp() * (grown if tail else (1 + grown).log())).exp()
        assert torch.allclose(buffers["gate"], want, rtol=1e-3, atol=1e-6), (shifted, buffers["gate"][0], want[0])
        by_log1p = (-model.weights[1].exp() * torch.log1p(grown)).exp()
        assert tail == torch.allclose(buffers["gate"], by_log1p, rtol=2e-2), shifted


@pytest.mark.parametrize("warm", (False, True))
def test_a_slot_call_tells_a_graph_that_saved_its_buffers(warm):
    """``out`` and the slot buffers do not require grad, yet a graph may have saved them: a slot call bumps their
    versions, on a replayed call as on the first, so the backward of such a graph raises instead of reading new bytes."""
    device = served_device()
    model = Model(6, 1, device)
    x = model.rows(30, 8)
    if warm:
        from cudnn import cpp_launcher

        for _ in range(20):
            model.call(x, [30], [0], [0])
        if cpp_launcher.ENABLED and not cpp_launcher.VERIFY:
            assert any(type(state) is not int for state in entry.block_call.recordings.values())  # the next call replays
    out = torch.ones(30, 6 * V, dtype=torch.bfloat16, device=device)
    model.state.fill_(1.0)
    model.conv_state.fill_(1.0)
    scale = torch.ones((), device=device, requires_grad=True)
    graphs = dict(out=(out * scale.to(torch.bfloat16)).sum(), state=(model.state * scale).sum(), conv_state=(model.conv_state * scale.to(torch.bfloat16)).sum())
    before = model.open_chunk._version
    model.block(
        x, torch.tensor([0, 30], dtype=torch.int32, device=device), *model.weights,
        state=model.state, open_chunk=model.open_chunk, conv_state=model.conv_state,
        state_indices=torch.zeros(1, dtype=torch.int32, device=device), positions=torch.zeros(1, dtype=torch.int64, device=device), out=out,
    )  # fmt: skip
    assert model.open_chunk._version > before
    for name, graph in graphs.items():
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            graph.backward()
    with torch.inference_mode():
        made = [t.clone() for t in (model.state, model.open_chunk, model.conv_state, out)]
        want = out.clone()
    for context in (torch.inference_mode(), torch.no_grad()):
        with context:
            got = model.block(
                x, torch.tensor([0, 30], dtype=torch.int32, device=device), *model.weights,
                state=made[0], open_chunk=made[1], conv_state=made[2],
                state_indices=torch.zeros(1, dtype=torch.int32, device=device), positions=torch.zeros(1, dtype=torch.int64, device=device), out=made[3],
            )  # fmt: skip
            assert bits_equal(got, want)


def test_a_warmed_call_declines_a_lazy_negative_view():
    device = served_device()
    model = Model(6, 1, device)
    x = model.rows(30, 6)
    for _ in range(20):
        want = model.call(x, [30], [0], [0])
    lazy = torch._neg_view(-x)
    assert lazy.is_neg() and bool((lazy == x).all())
    kept = [t.clone() for t in (model.state, model.open_chunk, model.conv_state)]
    with pytest.raises(NotImplementedError, match="lazy negative bit"):
        model.call(lazy, [30], [0], [0])
    with pytest.raises(NotImplementedError, match="lazy negative bit"):
        model.stateless(lazy, [30])
    for t, was in zip((model.state, model.open_chunk, model.conv_state), kept):
        assert bits_equal(t, was)
    assert bits_equal(model.call(x, [30], [0], [0]), want)


def test_the_slot_guards_reach_the_output():
    device = served_device()
    model = Model(6, 4, device)
    x = model.rows(120, 13)
    one = model.cuts(x, [(0, 120)], 3)
    model.call(torch.cat([x[:50], x[:50]]), [50, 50], [0, 1], [0, 0])
    # sequence 0 resumes at the wrong position, sequence 1 at the right one
    out = model.call(torch.cat([x[60:70], x[50:60]]), [10, 10], [0, 1], [60, 50])
    assert bool(torch.isnan(out[:10].float()).all())
    assert bits_equal(out[10:], one[50:60])
    # the refused slot stays refused until a call at position 0
    assert bool(torch.isnan(model.call(x[50:60], [10], [0], [50]).float()).all())
    assert bits_equal(model.call(x[:30], [30], [0], [0]), one[:30])
    # a slot outside the pool, and one slot named by two sequences
    assert bool(torch.isnan(model.call(x[:5], [5], [9], [0]).float()).all())
    twice = model.call(torch.cat([x[:8], x[:8], x[:8]]), [8, 8, 8], [2, 2, 1], [0, 0, 0])
    assert bool(torch.isnan(twice[:16].float()).all()) and bits_equal(twice[16:], one[:8])


def offsets_call(model, x, cu, positions, dtype=torch.int32):
    """Two sequences of ``x``'s rows on slots 0 and 1 under the offsets ``cu``."""
    device = model.device
    out = torch.empty(x.shape[0], 6 * V, dtype=torch.bfloat16, device=device)
    model.block(
        x, torch.tensor(cu, dtype=dtype, device=device), *model.weights, state=model.state, open_chunk=model.open_chunk, conv_state=model.conv_state,
        state_indices=torch.tensor([0, 1], dtype=torch.int32, device=device), positions=torch.tensor(positions, dtype=torch.int64, device=device), out=out,
    )  # fmt: skip
    torch.cuda.synchronize()
    return out


def unsorted_offsets(a, b):
    """Offsets of two sequences of ``a`` rows each (``b = 2 a`` rows) that do not partition the call's rows."""
    return [
        ([0, a, b - 1], torch.int32),  # the last row belongs to no sequence
        ([1, a, b], torch.int32),  # nor the first
        ([1 << 30, a, b], torch.int32),  # a first offset far behind the rows
        ([-(1 << 30), a, b], torch.int32),  # and far in front of them
        ([-(1 << 31)] * 3, torch.int32),
        ([0, a, -(1 << 31)], torch.int32),  # differences that wrap
        ([0, a, (1 << 31) - 1], torch.int32),
        ([-(1 << 31) + 1, a, b], torch.int32),
        ([(1 << 31) - 1, -(1 << 31), b], torch.int32),
        ([a, b, 0], torch.int32),  # disjoint ranges that are not sorted
        ([0, b, a], torch.int32),  # ranges that overlap
        ([0, a, (1 << 32) + b], torch.int64),  # sorted only as 32-bit values
        ([0, a, b + 1], torch.int32),  # one row past the call
    ]


@pytest.mark.parametrize("tokens, cu, dtype", [(n, cu, dtype) for n in (5, 1) for cu, dtype in unsorted_offsets(n, 2 * n)])
def test_offsets_that_do_not_partition_the_rows_refuse_the_call_and_write_no_slot(tokens, cu, dtype):
    device = served_device()
    model = Model(6, 4, device)
    x = model.rows(60, 21)
    one = model.cuts(x, [(0, 60)], 3)
    model.call(torch.cat([x[:20], x[:20]]), [20, 20], [0, 1], [0, 0])  # the slots are in use: the taps come from them
    kept = {name: getattr(model, name).clone() for name in ("state", "open_chunk", "conv_state")}
    out = offsets_call(model, torch.cat([x[20 : 20 + tokens], x[20 : 20 + tokens]]), cu, [20, 20], dtype)
    assert bool(torch.isnan(out.float()).all())
    for name, before in kept.items():
        assert bits_equal(getattr(model, name), before), name
    # both sequences go on from their slots as if the call had not been made
    assert bits_equal(model.call(torch.cat([x[20:40], x[20:40]]), [20, 20], [0, 1], [20, 20]), torch.cat([one[20:40], one[20:40]]))


def test_one_unsorted_offset_among_many_refuses_the_call():
    device = served_device()
    n = 100
    model, alone = Model(6, n, device), Model(6, 1, device)
    x = model.rows(3, 27)
    want = alone.cuts(x, [(0, 1), (1, 2), (2, 3)], 0)
    everyone, lens = list(range(n)), [1] * n
    assert bits_equal(model.call(x[:1].repeat(n, 1), lens, everyone, [0] * n), want[:1].repeat(n, 1))
    kept = {name: getattr(model, name).clone() for name in ("state", "open_chunk", "conv_state")}
    for at in (77, 3, n - 1):  # offsets that different threads of the check read
        cu = list(range(n + 1))
        cu[at], cu[at + 1] = cu[at + 1], cu[at]
        out = torch.empty(n, 6 * V, dtype=torch.bfloat16, device=device)
        model.block(
            x[1:2].repeat(n, 1), torch.tensor(cu, dtype=torch.int32, device=device), *model.weights, state=model.state, open_chunk=model.open_chunk,
            conv_state=model.conv_state, state_indices=torch.tensor(everyone, dtype=torch.int32, device=device), positions=torch.ones(n, dtype=torch.int64, device=device), out=out,
        )  # fmt: skip
        torch.cuda.synchronize()
        assert bool(torch.isnan(out.float()).all()), at
        for name, before in kept.items():
            assert bits_equal(getattr(model, name), before), (name, at)
    assert bits_equal(model.call(x[1:2].repeat(n, 1), lens, everyone, [1] * n), want[1:2].repeat(n, 1))
    # a ragged partition of the same size, empty sequences included
    lens = [2 if i % 7 == 0 else 0 if i % 5 == 0 else 1 for i in range(n)]
    rows = torch.cat([x[2:3]] * sum(lens))
    out = model.call(rows, lens, everyone, [2] * n)
    assert bits_equal(out[0], want[2])


def test_two_token_calls_and_an_empty_sequence_keep_the_bytes():
    device = served_device()
    model = Model(6, 4, device)
    x = model.rows(41, 25)
    one = model.cuts(x, [(0, 41)], 3)
    assert bits_equal(model.cuts(x, [(t, min(t + 2, 41)) for t in range(0, 41, 2)], 0), one)
    packed = model.call(torch.cat([x[:5], x[:7]]), [5, 0, 7], [1, 0, 2], [0, 41, 0])
    assert bits_equal(packed[:5], one[:5]) and bits_equal(packed[5:], one[:7])


def test_an_operand_that_requires_grad_is_declined_on_a_replayed_signature():
    device = served_device()
    model = Model(6, 1, device)
    x = model.rows(40, 23)
    for t in range(30):
        model.call(x[t : t + 1], [1], [0], [t])
    weights = list(model.weights)
    weights[1] = weights[1].clone().requires_grad_(True)
    from cudnn import cpp_launcher

    if cpp_launcher.ENABLED and not cpp_launcher.VERIFY:  # the signature is replayed: the launcher holds its recording
        assert any(type(state) is not int for state in entry.block_call.recordings.values())
    out = torch.empty(1, 6 * V, dtype=torch.bfloat16, device=device)
    with pytest.raises(NotImplementedError, match="requires grad"):
        model.block(
            x[30:31], torch.tensor([0, 1], dtype=torch.int32, device=device), *weights, state=model.state, open_chunk=model.open_chunk, conv_state=model.conv_state,
            state_indices=torch.tensor([0], dtype=torch.int32, device=device), positions=torch.tensor([30], dtype=torch.int64, device=device), out=out,
        )  # fmt: skip


def test_a_declined_call_writes_no_slot():
    device = served_device()
    model = Model(6, 2, device)
    x = model.rows(90, 15)
    model.call(x[:70], [70], [1], [0])  # past a 64-token boundary: the pool row holds a state
    kept = {name: getattr(model, name).clone() for name in ("state", "open_chunk", "conv_state")}
    assert bool(kept["state"][1].abs().sum() > 0)
    for position in (70, 0):  # at position 0 the restart kernel would zero the state row
        with pytest.raises(ValueError, match="open_chunk"):  # the op's own check of the buffer's size
            out = torch.empty(20, 6 * V, dtype=torch.bfloat16, device=device)
            model.block(
                x[70:], torch.tensor([0, 20], dtype=torch.int32, device=device), *model.weights, state=model.state, open_chunk=model.open_chunk[:, :-16],
                conv_state=model.conv_state, state_indices=torch.tensor([1], dtype=torch.int32, device=device), positions=torch.tensor([position], dtype=torch.int64, device=device), out=out,
            )  # fmt: skip
        torch.cuda.synchronize()
        for name, before in kept.items():
            assert bits_equal(getattr(model, name), before), (name, position)


@pytest.mark.parametrize("length", (1, 2, 3, 5))
def test_a_position_at_the_int64_limit_writes_inside_its_slot(length):
    """The convolution state's row index never adds the position to a row count: the largest int64 position (which the
    recurrence refuses) stores inside its own slot."""
    device = served_device()
    model = Model(6, 3, device)
    x = model.rows(40, 29)
    model.call(x[:20], [10, 10], [0, 2], [0, 0])
    kept = model.conv_state.clone()
    out = model.call(x[20 : 20 + length], [length], [1], [2**63 - 1])
    torch.cuda.synchronize()
    assert bool(torch.isnan(out.float()).all())
    assert bits_equal(model.conv_state[[0, 2]], kept[[0, 2]])


def test_a_warm_call_reads_no_device_value_on_the_host():
    from cudnn import cpp_launcher

    if cpp_launcher.VERIFY:
        pytest.skip("the launcher's verify mode compares each call's results on the host")
    device = served_device()
    model = Model(6, 2, device)
    x = model.rows(70, 17)
    model.call(x[:69], [69], [0], [0])
    lens, slots, positions = [1], [0], [69]
    cu = torch.tensor([0, 1], dtype=torch.int32, device=device)
    index = torch.tensor(slots, dtype=torch.int32, device=device)
    position = torch.tensor(positions, dtype=torch.int64, device=device)
    out = torch.empty(1, 6 * V, dtype=torch.bfloat16, device=device)
    row = x[69:70].clone()
    kw = dict(state=model.state, open_chunk=model.open_chunk, conv_state=model.conv_state, state_indices=index, positions=position, out=out)
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        model.block(row, cu, *model.weights, **kw)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert bool(torch.isfinite(out.float()).all())


def test_a_captured_decode_call_replays():
    device = served_device()
    eager, graphed = Model(6, 2, device), Model(6, 2, device)
    x = eager.rows(80, 19)
    want = eager.cuts(x, [(0, 60)] + [(t, t + 1) for t in range(60, 80)], 1)
    graphed.call(x[:60], [60], [1], [0])
    graphed.call(x[60:61], [1], [1], [60])  # warm: the shape's first call compiles
    row = torch.empty(1, x.shape[1], dtype=torch.bfloat16, device=device)
    cu = torch.tensor([0, 1], dtype=torch.int32, device=device)
    index = torch.tensor([1], dtype=torch.int32, device=device)
    position = torch.zeros(1, dtype=torch.int64, device=device)
    out = torch.empty(1, 6 * V, dtype=torch.bfloat16, device=device)
    kw = dict(state=graphed.state, open_chunk=graphed.open_chunk, conv_state=graphed.conv_state, state_indices=index, positions=position, out=out)
    row.copy_(x[61:62])
    position.fill_(61)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graphed.block(row, cu, *graphed.weights, **kw)
    got = []
    for t in range(61, 80):
        row.copy_(x[t : t + 1])
        position.fill_(t)
        graph.replay()
        got.append(out.clone())
    assert bits_equal(torch.cat(got), want[61:])


# ---- window calls (num_accepted_tokens) ----


@pytest.mark.cpu_only_test
def test_conv_state_rows_follow_the_drafts():
    assert [entry.conv_state_rows(n) for n in (0, 1, 5, 20)] == [3, 4, 8, 23]
    assert entry.GdpBlockFused.conv_state_rows() == 3 and entry.GdpBlockFused("cpu", 6).conv_state_rows(20) == 23
    for bad in (-1, 21):
        with pytest.raises(NotImplementedError, match="0 to 20 drafts"):
            entry.conv_state_rows(bad)
    for bad in (1.0, "1", None, True):
        with pytest.raises(ValueError, match="num_spec_tokens must be an int"):
            entry.conv_state_rows(bad)


@pytest.mark.cpu_only_test
def test_window_operands_pass_or_are_declined_by_name():
    conv = entry.conv_channels(6)
    positional, keyword = operands(lens=(5, 3))
    counts = torch.ones(2, dtype=torch.int32)
    for rows in (3, 4, 23):
        wide = {**keyword, "conv_state": torch.zeros(3, rows, conv, dtype=torch.bfloat16)}
        assert host_check(positional, wide, num_accepted_tokens=counts) == (8, 2)
        assert host_check(positional, wide) == (8, 2)
    with pytest.raises(NotImplementedError, match="0 to 20 drafts"):
        host_check(positional, {**keyword, "conv_state": torch.zeros(3, 24, conv, dtype=torch.bfloat16)})
    with pytest.raises(ValueError, match="conv_state must be"):
        host_check(positional, {**keyword, "conv_state": torch.zeros(3, 2, conv, dtype=torch.bfloat16)})
    for bad, error in (
        (counts.long(), TypeError),
        (counts.float(), TypeError),
        ([1, 1], TypeError),
        (counts[:1], ValueError),
        (torch.ones(4, dtype=torch.int32)[::2], ValueError),
        (torch.ones(2, 1, dtype=torch.int32), ValueError),
    ):
        with pytest.raises(error, match="num_accepted_tokens"):
            host_check(positional, keyword, num_accepted_tokens=bad)
    block = entry.GdpBlockFused("cpu", 6)
    with pytest.raises(TypeError, match="num_accepted_tokens are the counts of a window call on slots"):
        block(*(positional[n] for n in NAMES), num_accepted_tokens=counts)
    with pytest.raises(NotImplementedError, match="CUDA tensors only"):
        block(*(positional[n] for n in NAMES), **keyword, num_accepted_tokens=counts)


@pytest.mark.parametrize("start, drafts, accept", [(21, 1, "first"), (22, 20, "random"), (43, 5, "all"), (63, 20, "first"), (63, 3, "random")])
def test_window_calls_return_the_bytes_of_a_prefill(start, drafts, accept):
    """A sequence decoded in window calls (drafts 1 to 20, all kept, none or a random number) from the tokens that
    straddle a chunk and from a block's last token: the kept rows are the one prefill's, across a block boundary, and
    the slot then serves one-token calls."""
    device = served_device()
    model = Model(6, 2, device, spec=drafts)
    tokens = start + 80
    x = model.rows(tokens + 5, 23)
    one = model.cuts(x, [(0, tokens + 5)], 0)
    got = model.windows([x[:tokens]], [start], [1], [drafts], [accept])[0]
    assert bits_equal(got, one[:tokens])
    steps = torch.cat([model.call(x[t : t + 1], [1], [1], [t]) for t in range(tokens, tokens + 5)])
    assert bits_equal(steps, one[tokens:])


@pytest.mark.parametrize("heads", (6, 24))
def test_packed_window_calls_return_each_sequence_solo_bytes(heads):
    """A batch whose sequences stand at different positions (one on a block's last token), hold different numbers of
    drafts and keep different numbers of them, on permuted slots: each sequence's kept rows are those of its prefill."""
    device = served_device()
    model = Model(heads, 6, device, spec=20)
    lens, starts = [150, 100, 90, 77, 140], [63, 21, 0, 64, 127]
    xs = [model.rows(n, 31 + i) for i, n in enumerate(lens)]
    want = [model.cuts(x, [(0, x.shape[0])], 0) for x in xs]
    got = model.windows(xs, starts, [3, 1, 5, 2, 4], [20, 5, 1, 3, 20], ["random", "first", "all", "random", "random"])
    for i in range(len(lens)):
        assert bits_equal(got[i], want[i]), i


def test_window_calls_mix_with_prefill_and_decode_calls():
    """Windows, then a prefill from the kept position (a call of many tokens with ``num_accepted_tokens``), a one-token
    call behind a window that kept everything, and a one-token window call that drops the drafts in front of it."""
    device = served_device()
    model = Model(6, 2, device, spec=5)
    x = model.rows(200, 41)
    noise = model.rows(8, 42)
    one = model.cuts(x, [(0, 200)], 0)
    got = [model.call(x[:30], [30], [1], [0])]
    got.append(model.call(torch.cat([x[30:33], noise[:3]]), [6], [1], [30], accepted=[1])[:3])
    got.append(model.call(x[33:140], [107], [1], [33], accepted=[3]))  # a prefill behind three kept tokens
    got.append(model.call(x[140:144], [4], [1], [140], accepted=[107]))  # every token of the call in front is kept
    got.append(model.call(x[144:145], [1], [1], [144]))  # a decode step behind a window that kept everything
    got.append(model.call(torch.cat([x[145:147], noise[3:7]]), [6], [1], [145], accepted=[1])[:2])
    got.append(model.call(x[147:148], [1], [1], [147], accepted=[2]))  # one token: drops the four drafts
    got.append(model.call(x[148:200], [52], [1], [148]))
    assert bits_equal(torch.cat(got), one)


def test_decode_on_a_slot_sized_for_windows_keeps_its_bytes():
    """Prefill, chunked prefill and one-token calls on a slot whose ``conv_state`` holds drafts return the bytes of a
    three-row slot."""
    device = served_device()
    plain, wide = Model(6, 2, device), Model(6, 2, device, spec=20)
    x = plain.rows(150, 3)
    cuts = [(0, 101)] + [(t, t + 1) for t in range(101, 150)]
    want = plain.cuts(x, cuts, 1)
    assert bits_equal(wide.cuts(x, cuts, 1), want)
    assert bits_equal(wide.cuts(x, [(0, 2), (2, 70), (70, 150)], 0), want)


def test_a_window_call_the_slot_cannot_serve_is_refused():
    """NaN rows, for that sequence alone, and the slot refused until position 0: a count that does not lead to the
    position, a position further behind the held tokens than ``conv_state`` holds inputs for, and any step back on a
    three-row slot.  A three-row slot serves window calls that drop nothing."""
    device = served_device()
    x = Model(6, 1, device).rows(120, 51)

    def run(spec, window, position, accepted, good=True):
        model = Model(6, 3, device, spec=spec)
        one = model.cuts(x, [(0, 120)], 0)
        model.call(torch.cat([x[:30], x[:30]]), [30, 30], [1, 2], [0, 0])
        model.call(torch.cat([x[30 : 30 + window]] * 2), [window, window], [1, 2], [30, 30], accepted=[1, 1])
        out = model.call(
            torch.cat([x[30 + window : 34 + window], x[position : position + 4]]), [4, 4], [1, 2], [30 + window, position], accepted=[window, accepted]
        )
        assert bits_equal(out[:4], one[30 + window : 34 + window]), "the sequence beside it"
        if good:
            assert bits_equal(out[4:], one[position : position + 4])
            return
        assert bool(torch.isnan(out[4:].float()).all())
        again = model.call(x[position : position + 1], [1], [2], [position], accepted=[1])
        assert bool(torch.isnan(again.float()).all())
        assert bits_equal(model.call(x[:40], [40], [2], [0]), one[:40]), "restarted"

    run(5, 6, 33, 3)
    run(5, 6, 33, 4, good=False)  # the count is one too large
    run(5, 6, 31, 2, good=False)  # the count is one too large for the position
    run(2, 6, 34, 4)  # two rows back: within the slot's rows
    run(2, 6, 33, 3, good=False)  # three rows back on a slot that holds two drafts
    run(0, 4, 33, 3, good=False)  # a three-row slot holds no draft
    run(0, 4, 34, 4)  # nothing dropped


def test_a_captured_window_call_replays_with_other_counts():
    device = served_device()
    width, tokens = 4, 60
    eager, graphed = Model(6, 3, device, spec=3), Model(6, 3, device, spec=3)
    xs = [eager.rows(tokens, 61), eager.rows(tokens, 62)]
    want = [eager.cuts(x, [(0, tokens)], 0) for x in xs]
    noise = eager.rows(8, 63)
    at = [2, 10]
    first = graphed.call(torch.cat([xs[0][:2], xs[1][:10]]), at, [1, 2], [0, 0])
    got = [[first[:2]], [first[2:]]]
    rows = torch.empty(2 * width, xs[0].shape[1], dtype=torch.bfloat16, device=device)
    cu = torch.tensor([0, width, 2 * width], dtype=torch.int32, device=device)
    index = torch.tensor([1, 2], dtype=torch.int32, device=device)
    positions = torch.tensor(at, dtype=torch.int64, device=device)
    counts = torch.ones(2, dtype=torch.int32, device=device)
    out = torch.empty(2 * width, 6 * V, dtype=torch.bfloat16, device=device)
    kw = dict(
        state=graphed.state,
        open_chunk=graphed.open_chunk,
        conv_state=graphed.conv_state,
        state_indices=index,
        positions=positions,
        out=out,
        num_accepted_tokens=counts,
    )
    graph = None
    for step in range(8):
        keep = [(step + i) % width + 1 for i in range(2)]
        for i in range(2):
            rows[i * width : i * width + keep[i]].copy_(xs[i][at[i] : at[i] + keep[i]])
            rows[i * width + keep[i] : (i + 1) * width].copy_(noise[: width - keep[i]])
        if step < 2:
            graphed.block(rows, cu, *graphed.weights, **kw)  # warm: the shape's first call compiles
        elif graph is None:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                debug = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")  # no value of a device tensor is read on the host
                try:
                    graphed.block(rows, cu, *graphed.weights, **kw)
                finally:
                    torch.cuda.set_sync_debug_mode(debug)
            graph.replay()
        else:
            graph.replay()
        for i in range(2):
            got[i].append(out[i * width : i * width + keep[i]].clone())
            at[i] += keep[i]
        positions.copy_(torch.tensor(at, dtype=torch.int64, device=device))
        counts.copy_(torch.tensor(keep, dtype=torch.int32, device=device))
    last = graphed.call(torch.cat([xs[0][at[0] :], xs[1][at[1] :]]), [tokens - at[0], tokens - at[1]], [1, 2], at, accepted=counts.tolist())
    assert bits_equal(torch.cat([*got[0], last[: tokens - at[0]]]), want[0])
    assert bits_equal(torch.cat([*got[1], last[tokens - at[0] :]]), want[1])


def test_a_window_call_at_position_zero_restarts_the_slot_also_without_tokens():
    """Position 0 zeroes the slot's state row, so the slot must not keep the count it held: a call at the old count is
    refused, whether the restarting sequence brought tokens or none, and the sequence beside it is exact."""
    device = served_device()
    model = Model(6, 3, device, spec=5)
    x = model.rows(110, 71)
    one = model.cuts(x, [(0, 110)], 0)
    model.call(torch.cat([x[:100], x[:100]]), [100, 100], [1, 2], [0, 0])
    out = model.call(x[100:104], [4, 0], [1, 2], [100, 0], accepted=[1, 1])  # slot 2 restarts with no token
    assert bits_equal(out, one[100:104])
    late = model.call(x[100:101], [1], [2], [100], accepted=[1])
    assert bool(torch.isnan(late.float()).all()), "the count the slot held before its restart"
    assert bits_equal(model.call(x[:40], [40], [2], [0], accepted=[1]), one[:40])


def test_decode_steps_behind_a_window_end_its_count():
    """One-token calls behind a window move the slot on: a later window call starts at the count the slot holds with a
    count of 1, and a count taken from the window in front of the steps is refused."""
    device = served_device()
    model = Model(6, 3, device, spec=5)
    x = model.rows(60, 79)
    one = model.cuts(x, [(0, 60)], 0)
    model.call(torch.cat([x[:30], x[:30]]), [30, 30], [1, 2], [0, 0])
    model.call(torch.cat([x[30:36], x[30:36]]), [6, 6], [1, 2], [30, 30], accepted=[1, 1])
    for t in (36, 37):
        model.call(torch.cat([x[t : t + 1]] * 2), [1, 1], [1, 2], [t, t])
    out = model.call(torch.cat([x[38:42], x[33:37]]), [4, 4], [1, 2], [38, 33], accepted=[1, 3])
    assert bits_equal(out[:4], one[38:42])
    assert bool(torch.isnan(out[4:].float()).all())


@pytest.mark.parametrize("restart", ["prefill", "steps"])
def test_a_restart_without_counts_ends_the_slots_window(restart):
    """Calls without counts that restart a slot and bring it to the count its last window call left end that window: a
    count taken from it is refused (slot 2), and a count of 1 at the held count serves (slot 1)."""
    device = served_device()
    model = Model(6, 3, device, spec=5)
    x = model.rows(40, 81)
    one = model.cuts(x, [(0, 40)], 0)
    model.call(torch.cat([x[:6], x[:6]]), [6, 6], [1, 2], [0, 0], accepted=[1, 1])
    if restart == "prefill":
        model.call(torch.cat([x[:6], x[:6]]), [6, 6], [1, 2], [0, 0])
    else:
        for t in range(6):
            model.call(torch.cat([x[t : t + 1]] * 2), [1, 1], [1, 2], [t, t])
    out = model.call(torch.cat([x[6:10], x[4:8]]), [4, 4], [1, 2], [6, 4], accepted=[1, 4])
    assert bits_equal(out[:4], one[6:10])
    assert bool(torch.isnan(out[4:].float()).all())


def test_a_count_of_one_serves_a_window_call_at_the_held_count():
    device = served_device()
    model = Model(6, 2, device, spec=5)
    x = model.rows(120, 73)
    one = model.cuts(x, [(0, 120)], 0)
    got = [model.call(x[:30], [30], [1], [0], accepted=[1]), model.call(x[30:70], [40], [1], [30], accepted=[1])]
    got.append(model.call(x[70:76], [6], [1], [70], accepted=[1]))
    got.append(model.call(x[76:120], [44], [1], [76], accepted=[6]))
    assert bits_equal(torch.cat(got), one)


def test_a_non_finite_draft_reaches_the_rows_of_its_call_only():
    """A NaN in a dropped draft's key input: rows of that call may be NaN (never finite and wrong), and once the draft
    is dropped every row is exact again, as is the sequence beside it."""
    device = served_device()
    model = Model(6, 3, device, spec=5)
    x = model.rows(80, 75)
    one = model.cuts(x, [(0, 80)], 0)
    model.call(torch.cat([x[:37], x[:37]]), [37, 37], [1, 2], [0, 0])
    bad = model.rows(4, 76)
    bad[:, 6 * V + 3 * 6 * V + 7] = float("nan")
    out = model.call(torch.cat([x[37:39], bad, x[37:43]]), [6, 6], [1, 2], [37, 37], accepted=[1, 1])
    assert bits_equal(out[6:], one[37:43]), "the sequence beside it"
    kept = out[:2]
    wrong = (kept.view(torch.int16) != one[37:39].view(torch.int16)).any(-1)
    assert bool(torch.isnan(kept.float()).any(-1)[wrong].all()), "a kept row that differs holds a NaN"
    assert bits_equal(model.call(x[39:80], [41], [1], [39], accepted=[2]), one[39:])


def test_compile_takes_the_counts_of_a_window_call():
    device = served_device()
    model = Model(6, 2, device, spec=3)
    x = model.rows(4, 77)
    kept = [t.clone() for t in (model.state, model.open_chunk, model.conv_state)]
    model.block.compile(
        x, torch.tensor([0, 4], dtype=torch.int32, device=device), *model.weights, state=model.state, open_chunk=model.open_chunk, conv_state=model.conv_state,
        state_indices=torch.zeros(1, dtype=torch.int32, device=device), positions=torch.zeros(1, dtype=torch.int64, device=device),
        out=torch.empty(4, 6 * V, dtype=torch.bfloat16, device=device), num_accepted_tokens=torch.ones(1, dtype=torch.int32, device=device),
    )  # fmt: skip
    for t, was in zip((model.state, model.open_chunk, model.conv_state), kept):
        assert bits_equal(t, was)


def test_a_window_call_on_rows_of_the_default_size_stops_at_token_8192():
    """On ``open_chunk`` rows of the default size a window call runs inside a sequence's first 8192 tokens: one that
    would pass token 8192 gives NaN rows for its sequence and leaves the slot refused, while the sequence beside it
    keeps its bytes and nothing around ``out`` or beside the two slots is written.  Rows of the long size take the
    same calls (and windows past token 8192: the tests of windows on rows of the long size)."""
    device = served_device()
    wide = Model(6, 2, device, spec=5, long=True)
    x = wide.rows(8192, 79)
    one = Model(6, 1, device).cuts(x, [(0, 8192)], 0)
    got = [wide.call(x[:100], [100], [1], [0], accepted=[1])]
    got.append(wide.call(torch.cat([x[100:103], x[:3]]), [6], [1], [100], accepted=[100])[:3])
    got.append(wide.call(x[103:150], [47], [1], [103], accepted=[3]))
    assert bits_equal(torch.cat(got), one[:150]), "window calls on rows of the long size"

    model = Model(6, 4, device, spec=5)  # slots 0 and 3 stand guard
    model.call(torch.cat([x[:8188], x[:40]]), [8188, 40], [1, 2], [0, 0])
    guard = [t[[0, 3]].clone() for t in (model.state, model.open_chunk, model.conv_state)]
    canary = torch.full((10, 6 * V), 3.0, dtype=torch.bfloat16, device=device)

    def window(rows, position, count, at):
        """Sequence 1 brings ``rows`` at ``position``, sequence 2 four tokens at ``at``; ``out`` lies between guard rows."""
        n = rows.shape[0]
        out = canary[1 : n + 5]
        model.block(
            torch.cat([rows, x[at : at + 4]]), torch.tensor([0, n, n + 4], dtype=torch.int32, device=device), *model.weights,
            state=model.state, open_chunk=model.open_chunk, conv_state=model.conv_state,
            state_indices=torch.tensor([1, 2], dtype=torch.int32, device=device), positions=torch.tensor([position, at], dtype=torch.int64, device=device),
            out=out, num_accepted_tokens=torch.tensor([count, 1], dtype=torch.int32, device=device),
        )  # fmt: skip
        assert bits_equal(out[n:], one[at : at + 4]), "the sequence beside it"
        assert bool((canary[0] == 3.0).all()) and bool((canary[n + 5 :] == 3.0).all()), "the rows around out"
        return out[:n].clone()

    assert bits_equal(window(x[8188:8191], 8188, 1, 40), one[8188:8191]), "a window in front of token 8192"
    refused = window(torch.cat([x[8190:8192], x[:2]]), 8190, 2, 41)
    assert bool(torch.isnan(refused.float()).all()), "a window that would pass token 8192"
    assert int(model.open_chunk[1, :8].view(torch.int64)[0]) == -1, "the refused sequence's slot"
    for t, was in zip((model.state, model.open_chunk, model.conv_state), guard):
        assert bits_equal(t[[0, 3]], was), "the slots beside the call's"


LONG_WINDOWS = [
    (100, 5, "random"),
    (8150, 5, "random"),
    (8180, 20, "random"),
    (8191, 20, "first"),
    (10200, 20, "all"),
    (10230, 1, "random"),
    (32700, 20, "random"),
]


@pytest.mark.parametrize("start, drafts, accept", LONG_WINDOWS)
def test_window_calls_on_rows_of_the_long_size_return_the_bytes_of_a_prefill(start, drafts, accept):
    """A sequence on ``open_chunk`` rows of the long size decoded in window calls inside the first 8192 tokens, across
    token 8192 and across later boundaries of the recurrence's schedule: the kept rows are the one prefill's, the slot
    then serves one-token calls, and its state row and long region are the prefill's."""
    device = served_device()
    model = Model(6, 2, device, spec=drafts, long=True)
    tokens = start + 150
    x = model.rows(tokens + 5, 23)
    one = model.cuts(x, [(0, tokens + 5)], 0)
    got = model.windows([x[:tokens]], [start], [1], [drafts], [accept])[0]
    assert bits_equal(got, one[:tokens])
    steps = torch.cat([model.call(x[t : t + 1], [1], [1], [t]) for t in range(tokens, tokens + 5)])
    assert bits_equal(steps, one[tokens:])
    assert bits_equal(model.state[1], model.state[0]), "the state row"
    if tokens + 5 >= 8192 + 64:  # the long region is live from the first boundary on
        assert bits_equal(slot_long_region(model, 1), slot_long_region(model, 0)), "the long region"


@pytest.mark.parametrize("start", [100, 8191, 8255, 10239])
def test_a_window_on_rows_of_the_long_size_serves_every_accepted_count(start):
    """A window of 1, 5 and 20 drafts at ``start`` (inside a block; on the token that closes the block in front of
    token 8192, a later block and a later boundary of the schedule), then every count of kept tokens, a second window
    and a call of many tokens: the kept rows are the one prefill's, and the slot's state row and long region are those
    the same rows leave fed one per call."""
    device = served_device()
    model = Model(6, 3, device, spec=20, long=True)
    x = model.rows(start + 40, 51)
    noise = model.rows(24, 52)
    one = model.cuts(x, [(0, start + 40)], 0)
    model.call(x[:start], [start], [2], [0])
    after = {}
    for t in range(start, start + 36):  # one row per call: the slot behind each
        assert bits_equal(model.call(x[t : t + 1], [1], [2], [t]), one[t : t + 1]), t
        after[t + 1] = model.state[2].clone(), slot_long_region(model, 2).clone()
    model.call(x[:start], [start], [1], [0])
    base = [t.clone() for t in (model.state, model.open_chunk, model.conv_state)]
    for drafts in (1, 5, 20):
        for kept in range(1, drafts + 2):
            for t, was in zip((model.state, model.open_chunk, model.conv_state), base):
                t.copy_(was)
            name = f"{drafts} drafts, {kept} kept"
            rows = torch.cat([x[start : start + kept], noise[: drafts + 1 - kept]])
            got = [model.call(rows, [drafts + 1], [1], [start], accepted=[1])[:kept]]
            at = start + kept
            got.append(model.call(torch.cat([x[at : at + 2], noise[5:6]]), [3], [1], [at], accepted=[kept])[:2])
            got.append(model.call(x[at + 2 : at + 14], [12], [1], [at + 2], accepted=[2]))
            assert bits_equal(torch.cat(got), one[start : at + 14]), name
            assert bits_equal(model.state[1], after[at + 14][0]), f"{name}: the state row"
            if at + 14 >= 8192:  # the long region is live from the first boundary on
                assert bits_equal(slot_long_region(model, 1), after[at + 14][1]), f"{name}: the long region"


def test_packed_window_calls_on_rows_of_the_long_size_return_each_sequence_solo_bytes():
    """A batch on rows of the long size whose sequences stand inside the first 8192 tokens, in front of token 8192 and
    behind later boundaries, hold different numbers of drafts and keep different numbers of them, on permuted slots:
    each sequence's kept rows are those of its prefill."""
    device = served_device()
    model = Model(6, 6, device, spec=20, long=True)
    lens, starts = [8300, 200, 10300, 8260], [8170, 40, 10230, 8191]
    xs = [model.rows(n, 31 + i) for i, n in enumerate(lens)]
    want = [model.cuts(x, [(0, x.shape[0])], 0) for x in xs]
    got = model.windows(xs, starts, [3, 1, 5, 2], [20, 5, 1, 3], ["random", "first", "all", "random"])
    for i in range(len(lens)):
        assert bits_equal(got[i], want[i]), i


@pytest.mark.parametrize("boundary", [8192, 8256, 10240])
def test_window_calls_on_rows_of_the_long_size_mix_with_decode_calls_across_a_boundary(boundary):
    """Around token 8192, a block close behind it and a later boundary of the schedule, on rows of the long size:
    windows in front, one-token calls across, windows behind a one-token call, a window that drops drafts, a long one
    cut back, one whose kept rows pass the next block close, and a prefill from the kept position."""
    device = served_device()
    model = Model(6, 2, device, spec=20, long=True)
    b = boundary
    x = model.rows(b + 130, 41)
    noise = model.rows(8, 42)
    one = model.cuts(x, [(0, b + 130)], 0)
    got = [model.call(x[: b - 7], [b - 7], [1], [0])]
    got.append(model.call(x[b - 7 : b - 1], [6], [1], [b - 7], accepted=[1])[:3])  # five drafts, two of them kept
    got.append(model.call(x[b - 4 : b - 1], [3], [1], [b - 4], accepted=[3]))
    got.append(model.call(x[b - 1 : b], [1], [1], [b - 1]))  # the one-token call that closes the block
    got.append(model.call(x[b : b + 1], [1], [1], [b]))
    got.append(model.call(x[b + 1 : b + 6], [5], [1], [b + 1], accepted=[1]))
    got.append(model.call(x[b + 6 : b + 7], [1], [1], [b + 6]))
    got.append(model.call(torch.cat([x[b + 7 : b + 9], noise[:2]]), [4], [1], [b + 7], accepted=[1])[:2])
    got.append(model.call(x[b + 9 : b + 30], [21], [1], [b + 9], accepted=[2])[:10])
    got.append(model.call(x[b + 19 : b + 20], [1], [1], [b + 19], accepted=[10]))  # one row: drops the rest
    got.append(model.call(x[b + 20 : b + 21], [1], [1], [b + 20]))
    got.append(model.call(x[b + 21 : b + 27], [6], [1], [b + 21], accepted=[1])[:4])
    got.append(model.call(x[b + 25 : b + 70], [45], [1], [b + 25], accepted=[4]))  # past the next block close
    got.append(model.call(x[b + 70 : b + 76], [6], [1], [b + 70], accepted=[45]))
    got.append(model.call(x[b + 76 :], [54], [1], [b + 76], accepted=[6]))
    assert bits_equal(torch.cat(got), one)
    assert bits_equal(model.state[1], model.state[0]), "the state row"
    assert bits_equal(slot_long_region(model, 1), slot_long_region(model, 0)), "the long region"


def test_slot_buffers_of_another_size_are_declined_by_shape():
    """The block takes its slot buffers by their shapes: ``open_chunk`` rows of a size that is neither the default nor
    the long one, or another row count than the pool's, and a ``conv_state`` of another row count are declined before
    a launch, in a plain call and in a window call, and no slot buffer is written."""
    from cudnn.linear_attention import gated_delta_product_open_chunk_size as size

    device = served_device()
    model = Model(6, 2, device, spec=5)
    x = model.rows(4, 91)
    good = model.open_chunk, model.conv_state
    kept = [t.clone() for t in (model.state, model.open_chunk, model.conv_state)]
    short, long = size(6), size(6, long_sequences=True)
    for shape in ((2, short + 16), (2, long + 16), (3, short), (-(-2 * long // short), short)):
        model.open_chunk = torch.zeros(shape, dtype=torch.uint8, device=device)
        for accepted in (None, [1]):
            with pytest.raises(ValueError, match="open_chunk must be"):
                model.call(x, [4], [1], [0], accepted=accepted)
    model.open_chunk = good[0]
    model.conv_state = torch.zeros(3, *good[1].shape[1:], dtype=torch.bfloat16, device=device)
    for accepted in (None, [1]):
        with pytest.raises(ValueError, match="conv_state must be"):
            model.call(x, [4], [1], [0], accepted=accepted)
    model.conv_state = good[1]
    for t, was in zip((model.state, model.open_chunk, model.conv_state), kept):
        assert bits_equal(t, was), "a declined call writes no slot buffer"


def test_a_pool_of_one_slot_keeps_the_blocks_stride_rule():
    """The block holds the state pool to its rule on every axis, also on a pool of one slot: a padded, 16-byte aligned
    slot stride returns the dense pool's bytes and writes nothing around the slot's row, and a slot stride of 1 or off
    the 16-byte grid is declined by name with nothing written."""
    device = served_device()
    dense = Model(6, 1, device)
    x = dense.rows(70, 93)
    want = dense.call(x, [70], [0], [0]), dense.state.clone()
    row = 6 * V * K
    for step, served in ((row + 512, True), (1, False), (row + 2, False)):
        model = Model(6, 1, device)
        base = torch.full((row + 8192,), 0.25, device=device)
        model.state = base.as_strided((1, 6, V, K), (step, V * K, K, 1), 4096)
        model.state.copy_(Model(6, 1, device).state)
        was = base.clone()
        if served:
            assert bits_equal(model.call(x, [70], [0], [0]), want[0]), f"slot stride {step}"
            assert bits_equal(model.state, want[1]), f"slot stride {step}: the slot's row"
            assert bool((base[:4096] == 0.25).all()) and bool((base[4096 + row :] == 0.25).all()), f"slot stride {step}: around the row"
        else:
            with pytest.raises(ValueError, match="state needs .* non-overlapping row, head and slot strides"):
                model.call(x, [70], [0], [0])
            assert bits_equal(base, was), f"slot stride {step}: a declined call writes nothing"
