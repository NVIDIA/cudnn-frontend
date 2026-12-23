# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend-independent linear-attention operation contracts (torch custom-op wrappers)."""

import atexit
from importlib import import_module

_gdn = import_module(".gdn", __name__)
_gdn2 = import_module(".gdn2", __name__)
_gdp = import_module(".gdp", __name__)
_kda = import_module(".kda", __name__)
_mamba2 = import_module(".mamba2", __name__)
from .gdn import gated_delta_net, gated_delta_net_summary_bwd, gated_delta_net_summary
from .gdn2 import gated_delta_net_v2, gated_delta_net_v2_summary_bwd, gated_delta_net_v2_summary
from .gdp import (
    gated_delta_product,
    gated_delta_product_open_chunk_size,
    gated_delta_product_summary,
    gated_delta_product_summary_bwd,
    gated_delta_product_window_limit,
)
from .gdp import gated_delta_product_train_state_rows, gated_delta_product_train_state_slots
from .kda import kimi_delta_attention, kimi_delta_attention_summary_bwd, kimi_delta_attention_summary
from .mamba2 import mamba2, mamba2_summary_bwd, mamba2_summary


def _clear_graph_caches_at_exit() -> None:
    """Release cached pygraphs before interpreter teardown."""
    # Cached pygraphs retain nanobind-backed metadata. Release it while the
    # extension types are still alive instead of relying on module teardown order.
    for module in (_gdn, _gdn2, _gdp, _kda, _mamba2):
        module.fprop_cache.clear()
        module.bprop_cache.clear()
        module.summary_cache.clear()


atexit.register(_clear_graph_caches_at_exit)

__all__ = [
    "gated_delta_net",
    "kimi_delta_attention",
    "gated_delta_net_v2",
    "gated_delta_product",
    "gated_delta_product_open_chunk_size",
    "gated_delta_product_window_limit",
    "gated_delta_product_train_state_rows",
    "gated_delta_product_train_state_slots",
    "gated_delta_net_summary",
    "kimi_delta_attention_summary",
    "gated_delta_net_v2_summary",
    "gated_delta_product_summary",
    "gated_delta_net_summary_bwd",
    "kimi_delta_attention_summary_bwd",
    "gated_delta_net_v2_summary_bwd",
    "gated_delta_product_summary_bwd",
    "mamba2",
    "mamba2_summary",
    "mamba2_summary_bwd",
]
