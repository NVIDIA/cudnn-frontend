// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cudnn_frontend.h"

namespace cudnn_frontend {
namespace python_bindings {

// cuMemsetD32Async, resolved once through the runtime as cudnn_frontend_shim.h resolves its driver entry points, so a
// binder that zeroes a few workspace words before its launch never links libcuda and never calls back into Python for
// it (an earlier counter reset did: cuda-python's memset through cudnn.frost.buffers cost most of its 12.4 us per
// call). Null when the entry point is unavailable. Under stream capture the call records a memset node, so every replay
// zeroes the words again.
using PfnMemsetD32Async = CUresult (*)(CUdeviceptr, unsigned int, size_t, CUstream);
inline PfnMemsetD32Async
memset_d32_async() {
    static const auto fn =
        reinterpret_cast<PfnMemsetD32Async>(cudnn_frontend::detail::get_driver_entry_point("cuMemsetD32Async"));
    return fn;
}

}  // namespace python_bindings
}  // namespace cudnn_frontend
