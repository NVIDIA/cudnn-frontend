// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <nanobind/nanobind.h>

#include <string>

namespace cudnn_frontend::python_bindings {

// The Python package this extension belongs to: "cudnn", or the root of a copy vendored into another package. The
// module initializer sets it from the extension's own module name. Import the package and name process-wide
// registrations through it, never through a literal "cudnn": a vendored copy must not load an installed
// nvidia-cudnn-frontend, whose extension would then register the same types.
inline std::string &
extension_package() {
    static std::string name = "cudnn";
    return name;
}

// Imports `extension_package()` or, with a non-empty `submodule`, `extension_package().submodule`.
inline nanobind::module_
import_package(std::string const &submodule = {}) {
    std::string const name = submodule.empty() ? extension_package() : extension_package() + "." + submodule;
    return nanobind::module_::import_(name.c_str());
}

}  // namespace cudnn_frontend::python_bindings
