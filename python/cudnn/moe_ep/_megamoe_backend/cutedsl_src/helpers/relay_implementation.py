# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Validate the selectable Blackwell internode implementation."""


def relay_implementation(impl_desc):
    implementation = impl_desc.get("relay_implementation", "optimized")
    if implementation not in ("legacy", "optimized"):
        raise ValueError("relay_implementation must be legacy or optimized")
    if implementation == "legacy":
        if (impl_desc.get("tile_queue_policy", "fifo") != "fifo"
                or impl_desc.get("token_in_queue_policy", "dense") != "dense"
                or impl_desc.get("macro_batch_mode", "off") != "off"):
            raise ValueError("legacy relay requires FIFO scheduling, dense token input and macro_batch_mode=off")
    return implementation
