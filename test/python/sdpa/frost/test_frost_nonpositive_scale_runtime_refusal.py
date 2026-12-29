# SPDX-License-Identifier: Apache-2.0

"""Nonpositive-scale guard checks accept only the backend's specific runtime refusal."""

from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

_REFUSAL = "SDPA requires a finite, positive attention scale; CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND"


@pytest.fixture(params=["forward", "backward-detector", "backward-plans"])
def scale_guard_case(monkeypatch, request):
    import torch
    import test_sdpa_backend_guard as forward
    import test_sdpa_bwd_backend_guard as backward

    is_forward = request.param == "forward"
    is_detector = request.param != "backward-plans"
    module = forward if is_forward else backward
    guard = forward._bg if is_forward else backward.guard
    cc = (10, 7)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: cc)
    monkeypatch.setattr(guard, "NONPOSITIVE_SCALE_NAN_FIXED_IN", None)
    if is_forward:
        monkeypatch.setattr(module, "_requires_nonpositive_scale_device", lambda: None)
        monkeypatch.setattr(guard, "NONPOSITIVE_SCALE_NAN_ENGINES", {cc: (1, 2)})
    else:
        monkeypatch.setattr(module, "_guarded_part", lambda: cc)
        monkeypatch.setattr(guard, "NONPOSITIVE_SCALE_NAN_NATIVE_ENGINES", {cc: (1, 2)})
        monkeypatch.setattr(guard, "NONPOSITIVE_SCALE_NAN_TAIL_ENGINES", {cc: (1, 2)})
        monkeypatch.setattr(guard, "backend_engine_guard", lambda *args: {})
    graph = SimpleNamespace(
        plans=[SimpleNamespace(engine_id=1), SimpleNamespace(engine_id=2)],
        create_execution_plans=lambda *args: None,
        _facts_for=lambda *args: None,
        get_plan_name_at_index=lambda index: f"engine-{index + 1}",
    )
    output = SimpleNamespace(fill_=lambda value: None)
    if is_forward:
        monkeypatch.setattr(module, "_nonpositive_scale_graph", lambda scale: (graph, {}, output, None))
        invoke = lambda: module.test_nonpositive_scale_engine_guard_is_current(monkeypatch)
    else:
        monkeypatch.setattr(module, "_nonpositive_scale_case", lambda *args: (graph, {}, {}, None, None))
        if is_detector:
            invoke = lambda: module.test_nonpositive_scale_guard_is_current(monkeypatch)
        else:
            invoke = lambda: module.test_nonpositive_scale_backend_plans_are_right_or_withheld(monkeypatch, 0.0, False)
    return SimpleNamespace(module=module, graph=graph, invoke=invoke, forward=is_forward, detector=is_detector)


@pytest.mark.parametrize(
    "failure,executable",
    [
        (RuntimeError(_REFUSAL), True),
        (RuntimeError(_REFUSAL), False),
        (RuntimeError("SDPA requires a finite, positive attention scale"), False),
        (RuntimeError("CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND"), False),
        (RuntimeError("unrelated execution failure"), False),
        (ValueError(_REFUSAL), False),
    ],
    ids=["refused-and-executable", "all-refused", "message-only", "status-only", "unrelated", "wrong-exception-type"],
)
def test_nonpositive_scale_runtime_refusal_is_narrow(monkeypatch, scale_guard_case, failure, executable):
    case = scale_guard_case
    calls, checked = [], []
    if not executable:
        case.graph.plans = case.graph.plans[:1]

    def execute(*args):
        index = args[-1]
        calls.append(index)
        if index == 0:
            raise failure

    def wrong(*args):
        checked.append(True)
        return case.detector

    monkeypatch.setattr(case.module, "_run_plan" if case.forward else "_run_backend_plan", execute)
    monkeypatch.setattr(case.module, "_nonpositive_scale_wrong" if case.forward else "_gradients_wrong", wrong)
    known = isinstance(failure, RuntimeError) and str(failure) == _REFUSAL
    if not known:
        with pytest.raises(type(failure)) as caught:
            case.invoke()
        assert caught.value is failure
        assert calls == [0] and not checked
    elif not executable:
        with pytest.raises(pytest.skip.Exception, match="no executable (guarded|backend) plans"):
            case.invoke()
        assert calls == ([0, 0] if case.detector else [0]) and not checked
    else:
        case.invoke()
        repeats = 2 if case.detector else 1
        assert calls == ([0, 1] if executable else [0]) * repeats
        assert len(checked) == (repeats if executable else 0)


@pytest.mark.parametrize("numerically_wrong", [False, True], ids=["correct-output", "wrong-output"])
def test_nonpositive_scale_executable_plans_keep_numerical_checks(monkeypatch, scale_guard_case, numerically_wrong):
    case = scale_guard_case
    checked = []

    def wrong(*args):
        checked.append(True)
        return numerically_wrong

    monkeypatch.setattr(case.module, "_run_plan" if case.forward else "_run_backend_plan", lambda *args: None)
    monkeypatch.setattr(case.module, "_nonpositive_scale_wrong" if case.forward else "_gradients_wrong", wrong)
    if numerically_wrong != case.detector:
        with pytest.raises(AssertionError):
            case.invoke()
    else:
        case.invoke()
    assert checked
