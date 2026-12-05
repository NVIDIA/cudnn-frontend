# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextvars
import logging
import threading
from contextlib import contextmanager

_experimental_api_warnings_emitted = set()
_experimental_api_warnings_lock = threading.Lock()
_lowering_graph_plan = contextvars.ContextVar("cudnn_lowering_graph_plan", default=False)


@contextmanager
def lowering_graph_plan():
    """Scope in which a graph plan builds its adapter: the caller used the graph API, not the experimental class."""
    token = _lowering_graph_plan.set(True)
    try:
        yield
    finally:
        _lowering_graph_plan.reset(token)


def is_lowering_graph_plan() -> bool:
    return _lowering_graph_plan.get()


def warn_experimental_api_once(logger: logging.Logger, api_name: str) -> None:
    """Emit the experimental API warning once per API class per process."""
    with _experimental_api_warnings_lock:
        if api_name in _experimental_api_warnings_emitted:
            return
        _experimental_api_warnings_emitted.add(api_name)

    logger.warning("%s is an experimental API", api_name)


def _reset_experimental_api_warning_registry() -> None:
    """Reset experimental API warning state for tests."""
    with _experimental_api_warnings_lock:
        _experimental_api_warnings_emitted.clear()
