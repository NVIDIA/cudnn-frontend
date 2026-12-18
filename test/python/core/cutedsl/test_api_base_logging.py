# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging

import pytest

from cudnn._experimental_warnings import _reset_experimental_api_warning_registry, lowering_graph_plan, warn_experimental_api_once


@pytest.mark.host_only_test
@pytest.mark.L0
def test_experimental_api_warning_emits_once_per_api(caplog):
    logger = logging.getLogger("cudnn.test.experimental")
    _reset_experimental_api_warning_registry()

    try:
        with caplog.at_level(logging.WARNING, logger=logger.name):
            warn_experimental_api_once(logger, "FirstExperimentalApi")
            warn_experimental_api_once(logger, "FirstExperimentalApi")
            warn_experimental_api_once(logger, "SecondExperimentalApi")

        messages = [record.getMessage() for record in caplog.records]
        assert messages == [
            "FirstExperimentalApi is an experimental API",
            "SecondExperimentalApi is an experimental API",
        ]
    finally:
        _reset_experimental_api_warning_registry()


@pytest.mark.host_only_test
@pytest.mark.L0
def test_an_adapter_built_by_a_graph_plan_does_not_warn(caplog):
    from cudnn import api_base

    class _Adapter:
        _logger = logging.getLogger("cudnn.test.experimental.adapter")

    adapter = _Adapter()
    _reset_experimental_api_warning_registry()
    try:
        with caplog.at_level(logging.WARNING, logger=adapter._logger.name):
            with lowering_graph_plan():
                api_base.APIBase._warn_experimental_api(adapter)
            assert not caplog.records, "a graph plan lowers the adapter: the caller did not use the experimental class"
            api_base.APIBase._warn_experimental_api(adapter)
        assert [record.getMessage() for record in caplog.records] == ["_Adapter is an experimental API"]
    finally:
        _reset_experimental_api_warning_registry()
