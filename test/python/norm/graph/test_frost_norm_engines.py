# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the norm cuDNN-graph engine layer (facts + probe logic).

These exercise the pure, frontend-independent logic — ``graph_analyzer.analyze``
(node -> :class:`NormGraphFacts`), the per-engine ``mismatch`` accept/reject, and
engine registration — using synthetic cuDNN norm nodes that mirror the real
``cudnn._pygraph`` schema (node types ``LAYERNORM``/``LAYERNORM_BWD``/...; ports
``input``/``scale``/``bias``/``grad``; outputs ``Y``/``mean``/``inv_var``/``DX``/
``DScale``/``DBias``; backward takes ``mean``/``inv_variance`` as inputs).

End-to-end graph execution (``select_engines`` -> ``execute``) requires a built
cuDNN frontend and a real graph, and is not exercised here.

    pytest test/python/norm/graph/test_frost_norm_engines.py
"""

import dataclasses
import os
import sys
import types


import cudnn
import pytest
import torch  # noqa: E402

pytest.importorskip("cudnn.norm", reason="frost norm engines require a built cudnn frontend")

from cudnn.norm import graph_analyzer as ga  # noqa: E402
from cudnn.norm.config_sm100 import NormVariant as NV  # noqa: E402
from cudnn.norm.fprop import engines as fe  # noqa: E402
from cudnn.norm.bprop import engines as be  # noqa: E402

pytestmark = pytest.mark.cpu_only_test

_DT = cudnn.data_type


class _T:
    def __init__(self, dim):
        self._d = tuple(dim)

    def get_dim(self):
        return self._d

    def get_stride(self):
        s = [1] * len(self._d)
        for i in range(len(self._d) - 2, -1, -1):
            s[i] = s[i + 1] * self._d[i + 1]
        return tuple(s)

    def get_data_type(self):
        return _DT.HALF

    def get_name(self):
        return ""

    def get_uid(self):
        return 0


class _Node:
    def __init__(self, ntype, params, inputs, outputs):
        self.node_type = types.SimpleNamespace(name=ntype)
        self.params = params
        self.inputs = inputs
        self.outputs = outputs


class _Graph:
    def __init__(self, node):
        self.nodes = [node]


def _facts(node):
    return dataclasses.replace(ga.analyze(_Graph(node)), device_cc=(10, 0))


def main():
    ok = True

    def expect(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    D = 256
    # LayerNorm forward (real cuDNN spelling)
    ln = _Node(
        "LAYERNORM", {"epsilon": 1e-5}, {"input": _T([8, D]), "scale": _T([D]), "bias": _T([D])}, {"Y": _T([8, D]), "mean": _T([8, 1]), "inv_var": _T([8, 1])}
    )
    f = _facts(ln)
    expect(f.variant == NV.LAYER_NORM and f.phase == "fprop", "LAYERNORM -> LN fprop")
    expect(f.normalized_shape == (D,) and f.has_beta and f.has_mean, "LN normalized_shape/flags")
    # One fprop engine + one bprop engine, each serving all variants.
    fcap = fe.ENGINE_SPECS[0].capabilities
    bcap = be.ENGINE_SPECS[0].capabilities
    expect(fe.mismatch(fcap, f) is None, "fprop engine accepts LN")

    # RMSNorm forward (no bias, no mean output)
    rms = _Node("RMSNORM", {"epsilon": 1e-5}, {"input": _T([8, D]), "scale": _T([D])}, {"Y": _T([8, D]), "inv_var": _T([8, 1])})
    fr = _facts(rms)
    expect(fr.variant == NV.RMS_NORM and not fr.has_mean and not fr.has_beta, "RMSNORM flags")
    expect(fe.mismatch(fcap, fr) is None, "fprop engine accepts RMS (same engine)")

    # BatchNorm forward with running stats
    bn = _Node(
        "BATCHNORM",
        {"epsilon": 1e-5, "momentum": 0.1},
        {"input": _T([16, 8, 4]), "scale": _T([8]), "bias": _T([8]), "in_running_mean": _T([8]), "in_running_var": _T([8])},
        {"Y": _T([16, 8, 4]), "mean": _T([8]), "inv_var": _T([8]), "next_running_mean": _T([8]), "next_running_var": _T([8])},
    )
    fbn = _facts(bn)
    expect(fbn.variant == NV.BATCH_NORM and fbn.wants_running_stats and fbn.training, "BATCHNORM running-stats")
    expect(fe.mismatch(fcap, fbn) is None, "fprop engine accepts BatchNorm (same engine)")

    # BatchNorm inference -> training False
    bni = _Node(
        "BATCHNORM_INFERENCE", {}, {"input": _T([16, 8, 4]), "mean": _T([8]), "inv_variance": _T([8]), "scale": _T([8]), "bias": _T([8])}, {"Y": _T([16, 8, 4])}
    )
    expect(not _facts(bni).training, "BATCHNORM_INFERENCE -> training=False")

    # LayerNorm backward (mean/inv_variance are inputs; grad = DY)
    lnb = _Node(
        "LAYERNORM_BWD",
        {},
        {"grad": _T([8, D]), "input": _T([8, D]), "scale": _T([D]), "mean": _T([8, 1]), "inv_variance": _T([8, 1])},
        {"DX": _T([8, D]), "DScale": _T([D]), "DBias": _T([D])},
    )
    fb = _facts(lnb)
    expect(fb.phase == "bprop" and fb.variant == NV.LAYER_NORM, "LAYERNORM_BWD -> LN bprop")
    expect(fb.dy_t is not None and fb.mean_t is not None and fb.dscale_t is not None, "LN bwd ports resolved")
    expect(be.mismatch(bcap, fb) is None, "bprop engine accepts LN bwd")
    expect(fe.mismatch(fcap, fb) is not None, "fprop engine rejects bprop graph")

    # Arch rows: the SM90 rows run the same kernels on cc 9.0 only; the SM100 rows
    # also serve Blackwell SM103 and Rubin SM107.
    fspec = {spec.name: spec.capabilities for spec in fe.ENGINE_SPECS}
    bspec = {spec.name: spec.capabilities for spec in be.ENGINE_SPECS}
    for cc, fwd_ok, bwd_ok in (
        ((9, 0), "norm_fprop_sm90", "norm_bprop_sm90"),
        ((10, 0), "norm_fprop_sm100", "norm_bprop_sm100"),
        ((10, 3), "norm_fprop_sm100", "norm_bprop_sm100"),
        ((10, 7), "norm_fprop_sm100", "norm_bprop_sm100"),
        ((10, 9), None, None),
        ((12, 0), None, None),
        ((8, 0), None, None),
    ):
        for name, cap in fspec.items():
            for facts in (f, fbn):
                accepted = fe.mismatch(cap, dataclasses.replace(facts, device_cc=cc)) is None
                expect(accepted == (name == fwd_ok), f"{name} {'accepts' if name == fwd_ok else 'rejects'} {facts.variant.value} on cc {cc}")
        for name, cap in bspec.items():
            accepted = be.mismatch(cap, dataclasses.replace(fb, device_cc=cc)) is None
            expect(accepted == (name == bwd_ok), f"{name} {'accepts' if name == bwd_ok else 'rejects'} LN bwd on cc {cc}")

    # Non-norm graph -> analyze returns None
    other = _Node("MATMUL", {}, {"a": _T([4, 4])}, {"c": _T([4, 4])})
    expect(ga.analyze(_Graph(other)) is None, "non-norm node -> analyze None")

    # Manifest: the norm families are on offer, one engine each, ids in their own
    # block. The manifest is the ONLY way a python engine exists publicly -- there
    # is no registration call -- so this asserts against it, not a registry.
    from cudnn.engines import manifest as mf

    fams = {fam.name: fam for fam in mf.MANIFEST if fam.name.startswith("frost_norm")}
    expect(set(fams) == {"frost_norm_fwd", "frost_norm_bwd"}, f"2 norm families: {sorted(fams)}")
    # The SM90 rows are opt-in: offered only under CUDNN_FRONTEND_ENABLE_FROST_ENGINES.
    saved = os.environ.pop(mf._ENABLE_ENV, None)
    try:
        offered = {n: fam.offered_ids() for n, fam in fams.items()}
        expect(set(offered["frost_norm_fwd"]) == {"norm_fprop_sm100"}, f"fwd slot: {offered['frost_norm_fwd']}")
        expect(set(offered["frost_norm_bwd"]) == {"norm_bprop_sm100"}, f"bwd slot: {offered['frost_norm_bwd']}")
        os.environ[mf._ENABLE_ENV] = "1"
        offered = {n: fam.offered_ids() for n, fam in fams.items()}
        expect(set(offered["frost_norm_fwd"]) == {"norm_fprop_sm100", "norm_fprop_sm90"}, f"fwd slots (opt-in): {offered['frost_norm_fwd']}")
        expect(set(offered["frost_norm_bwd"]) == {"norm_bprop_sm100", "norm_bprop_sm90"}, f"bwd slots (opt-in): {offered['frost_norm_bwd']}")
        expect(offered["frost_norm_fwd"]["norm_fprop_sm90"] == fams["frost_norm_fwd"].engine_id + 1, "norm_fprop_sm90 takes slot 1")
        expect(offered["frost_norm_bwd"]["norm_bprop_sm90"] == fams["frost_norm_bwd"].engine_id + 1, "norm_bprop_sm90 takes slot 1")
    finally:
        os.environ.pop(mf._ENABLE_ENV, None)
        if saved is not None:
            os.environ[mf._ENABLE_ENV] = saved
    blocks = sorted((fam.engine_id, fam.engine_id + mf.FAMILY_BLOCK) for fam in mf.MANIFEST)
    expect(all(a[1] <= b[0] for a, b in zip(blocks, blocks[1:])), "engine-id blocks do not overlap")
    for node, fam in (
        ("LAYERNORM", "frost_norm_fwd"),
        ("RMSNORM", "frost_norm_fwd"),
        ("BATCHNORM", "frost_norm_fwd"),
        ("LAYERNORM_BWD", "frost_norm_bwd"),
        ("BATCHNORM_BWD", "frost_norm_bwd"),
    ):
        expect(mf._ANCHOR_NODE_TO_FAMILY.get(node) == fam, f"{node} anchors to {fam}")
    expect(fe.mismatch(fcap, f, requested=object()) is not None, "wrong knob vocabulary rejected")

    print("\n" + ("ALL PASS" if ok else "SOME FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()


@pytest.mark.L0
def test_frost_norm_engines():
    """pytest entry point; this module also runs standalone via ``__main__``."""
    try:
        main()
    except SystemExit as exc:
        assert not exc.code, "checks failed -- see captured stdout"


@pytest.mark.L0
def test_has_tmem_follows_the_current_device(monkeypatch):
    """The BatchNorm TMEM tier follows the build or current device: with an SM100 and an SM90
    part in one process, each gets its own answer, in either query order."""
    from types import SimpleNamespace

    import cudnn._device
    import cudnn.frost.device
    from cudnn.norm import utils

    caps = {0: (10, 0), 1: (9, 0)}
    current = [0]
    monkeypatch.setattr(cudnn.frost.device, "current_device", lambda: current[0])
    monkeypatch.setattr(cudnn._device, "device_info", lambda device: SimpleNamespace(compute_capability=caps[device]))
    for order in ((0, 1), (1, 0)):
        for device in order:
            current[0] = device
            assert utils.has_tmem() is (caps[device][0] == 10), (order, device)


@pytest.mark.L0
@pytest.mark.parametrize("phase", ["fprop", "bprop"])
@pytest.mark.parametrize(
    "target,compiler,match",
    [(False, (13, 4), r"SM107.*sm_107a.*4.8.0"), (True, (12, 9), r"SM107.*CUDA 13.4.*CUDA 12.9"), (True, (13, 3), r"SM107.*CUDA 13.4.*CUDA 13.3")],
)
def test_sm107_missing_dsl_target_declines_before_lowering(monkeypatch, phase, target, compiler, match):
    from cudnn.frost import buffers
    from cudnn.norm.fprop.engine import FrostNormFwdEngine
    from cudnn.norm.bprop.engine import FrostNormBwdEngine

    node = _Node(
        "LAYERNORM",
        {"epsilon": 1e-5},
        {"input": _T([8, 256]), "scale": _T([256]), "bias": _T([256])},
        {"Y": _T([8, 256]), "mean": _T([8, 1]), "inv_var": _T([8, 1])},
    )
    facts = dataclasses.replace(_facts(node), phase=phase, device_cc=(10, 7))
    module, cls = (fe, FrostNormFwdEngine) if phase == "fprop" else (be, FrostNormBwdEngine)
    monkeypatch.setattr(module, "analyze_for", lambda graph: facts)
    monkeypatch.setattr(buffers, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: target)
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: compiler)

    def unexpected_primitives(what):
        pytest.fail("unsupported SM107 reached the primitive import check")

    monkeypatch.setattr(buffers, "cutedsl_primitives_error", unexpected_primitives)
    engine = cls(module.ENGINE_SPECS[0], 21000)
    with pytest.raises(NotImplementedError, match=match):
        engine.check_support(_Graph(node))

    # A DSL that knows the target passes the same otherwise-valid graph.
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: (13, 4))
    monkeypatch.setattr(buffers, "cutedsl_primitives_error", lambda what: None)
    engine.check_support(_Graph(node))
