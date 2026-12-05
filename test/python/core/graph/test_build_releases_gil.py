# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A graph build releases the GIL while it runs native code, so other Python threads
(a serving loop) keep running while a plan is built on a worker thread."""

import sys
import threading
import time

import cudnn
import pytest
import torch


def _conv_graph(handle):
    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.HALF,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=handle,
    )
    x = graph.tensor(dim=[8, 64, 56, 56], stride=[64 * 56 * 56, 1, 64 * 56, 64], data_type=cudnn.data_type.HALF)
    w = graph.tensor(dim=[64, 64, 3, 3], stride=[64 * 9, 1, 64 * 3, 64], data_type=cudnn.data_type.HALF)
    y = graph.conv_fprop(image=x, weight=w, padding=[1, 1], stride=[1, 1], dilation=[1, 1])
    graph.relu(input=y).set_output(True)
    return graph


@pytest.mark.L0
def test_another_python_thread_runs_during_a_build(cudnn_handle):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    # Imports and one-time setup on the build path may release the GIL themselves.
    _conv_graph(cudnn_handle).build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])

    ticks = [0]
    go, stop = threading.Event(), threading.Event()

    def spin():
        go.wait()
        while not stop.is_set():
            ticks[0] += 1
            time.sleep(1e-4)  # hands the GIL back, so the builder can return

    spinner = threading.Thread(target=spin)
    spinner.start()
    graph = _conv_graph(cudnn_handle)
    interval = sys.getswitchinterval()
    # With an effectively infinite switch interval the GIL changes hands only when
    # its holder releases it, so the spinner can tick during build() only if the
    # build itself releases the GIL.
    sys.setswitchinterval(1000.0)
    try:
        go.set()
        before = ticks[0]
        graph.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        during = ticks[0] - before
    finally:
        sys.setswitchinterval(interval)
        stop.set()
        spinner.join()
    assert during > 0
