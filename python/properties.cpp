/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>
#include <optional>
#include <unordered_map>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "cudnn_frontend.h"

namespace py = nanobind;

namespace cudnn_frontend {

namespace python_bindings {

void
throw_if(bool const cond, cudnn_frontend::error_code_t const error_code, std::string const& error_msg);

namespace {

using Custom_reduction_identity = cudnn_frontend::graph::Custom_reduction_identity;

// The numbers ABCs include numpy scalars. A numpy bool is not a number, and a Python bool is refused explicitly.
bool
is_python_number(py::handle value, char const* abc_name) {
    return !py::isinstance<py::bool_>(value) && py::isinstance(value, py::module_::import_("numbers").attr(abc_name));
}

py::int_
python_index(py::handle value) {
    auto index = py::steal<py::int_>(PyNumber_Index(value.ptr()));
    if (!index) {
        throw py::python_error();
    }
    return index;
}

template <typename T>
T
checked_python_integer(py::handle value, char const* data_type_name) {
    if (!is_python_number(value, "Integral")) {
        throw py::type_error(
            (std::string("custom_reduction_identity value for ") + data_type_name + " must be an integer").c_str());
    }

    int64_t parsed = 0;
    try {
        parsed = py::cast<int64_t>(python_index(value));
    } catch (py::cast_error const&) {
        throw py::value_error(
            (std::string("custom_reduction_identity value is out of range for ") + data_type_name).c_str());
    }
    if constexpr (std::is_signed_v<T>) {
        if (parsed < static_cast<int64_t>(std::numeric_limits<T>::min()) ||
            parsed > static_cast<int64_t>(std::numeric_limits<T>::max())) {
            throw py::value_error(
                (std::string("custom_reduction_identity value is out of range for ") + data_type_name).c_str());
        }
    } else {
        if (parsed < 0 || static_cast<uint64_t>(parsed) > static_cast<uint64_t>(std::numeric_limits<T>::max())) {
            throw py::value_error(
                (std::string("custom_reduction_identity value is out of range for ") + data_type_name).c_str());
        }
    }
    return static_cast<T>(parsed);
}

// Infinities are valid identities (for example -inf for max). NaN is never an identity, and a finite value must be
// exactly representable; from_bits sets any other encoding.
template <typename T>
T
checked_python_floating(py::handle value, char const* data_type_name) {
    if (!is_python_number(value, "Real")) {
        throw py::type_error(
            (std::string("custom_reduction_identity value for ") + data_type_name + " must be a real number").c_str());
    }
    auto const not_exact = [&]() {
        return py::value_error((std::string("custom_reduction_identity value is not exactly representable as ") +
                                data_type_name + "; use custom_reduction_identity.from_bits for an exact encoding")
                                   .c_str());
    };
    auto const out_of_range = [&]() {
        return py::value_error(
            (std::string("custom_reduction_identity value is out of range for ") + data_type_name).c_str());
    };

    double parsed = 0.0;
    if (is_python_number(value, "Integral")) {
        auto const integer = python_index(value);
        parsed             = PyLong_AsDouble(integer.ptr());
        if (parsed == -1.0 && PyErr_Occurred()) {
            PyErr_Clear();
            throw out_of_range();
        }
        auto const restored = py::steal<py::object>(PyLong_FromDouble(parsed));
        if (!restored) {
            throw py::python_error();
        }
        const int equal = PyObject_RichCompareBool(restored.ptr(), integer.ptr(), Py_EQ);
        if (equal < 0) {
            throw py::python_error();
        }
        if (!equal) {
            throw not_exact();
        }
    } else {
        auto const as_float = py::steal<py::object>(PyNumber_Float(value.ptr()));
        if (!as_float) {
            if (PyErr_ExceptionMatches(PyExc_OverflowError)) {
                PyErr_Clear();
                throw out_of_range();
            }
            throw py::python_error();
        }
        parsed = PyFloat_AsDouble(as_float.ptr());
        // A wider type (for example numpy.longdouble) can hold a value that a double does not.
        if (!std::isnan(parsed)) {
            const int equal = PyObject_RichCompareBool(as_float.ptr(), value.ptr(), Py_EQ);
            if (equal < 0) {
                throw py::python_error();
            }
            if (!equal) {
                throw not_exact();
            }
        }
    }

    if (std::isnan(parsed)) {
        throw py::value_error((std::string("custom_reduction_identity value for ") + data_type_name +
                               " is NaN, which is not an identity; use custom_reduction_identity.from_bits for a NaN "
                               "encoding")
                                  .c_str());
    }
    if (std::isinf(parsed)) {
        return static_cast<T>(parsed);
    }
    if (std::fabs(parsed) > static_cast<double>(std::numeric_limits<T>::max())) {
        throw out_of_range();
    }
    auto const converted = static_cast<T>(parsed);
    if (static_cast<double>(converted) != parsed) {
        throw not_exact();
    }
    return converted;
}

Custom_reduction_identity
custom_reduction_identity_from_value(cudnn_frontend::DataType_t data_type, py::handle value) {
    switch (data_type) {
        case cudnn_frontend::DataType_t::INT8:
            return Custom_reduction_identity(checked_python_integer<int8_t>(value, "INT8"));
        case cudnn_frontend::DataType_t::UINT8:
            return Custom_reduction_identity(checked_python_integer<uint8_t>(value, "UINT8"));
        case cudnn_frontend::DataType_t::INT32:
            return Custom_reduction_identity(checked_python_integer<int32_t>(value, "INT32"));
        case cudnn_frontend::DataType_t::UINT32:
            return Custom_reduction_identity(checked_python_integer<uint32_t>(value, "UINT32"));
        case cudnn_frontend::DataType_t::INT64:
            return Custom_reduction_identity(checked_python_integer<int64_t>(value, "INT64"));
        case cudnn_frontend::DataType_t::FLOAT:
            return Custom_reduction_identity(checked_python_floating<float>(value, "FLOAT"));
        case cudnn_frontend::DataType_t::DOUBLE:
            return Custom_reduction_identity(checked_python_floating<double>(value, "DOUBLE"));
        case cudnn_frontend::DataType_t::BYTE_BOOLEAN:
            if (!py::isinstance<py::bool_>(value)) {
                throw py::type_error("custom_reduction_identity value for BYTE_BOOLEAN must be a bool");
            }
            return Custom_reduction_identity(
                cudnn_frontend::graph::Custom_reduction_byte_boolean{static_cast<uint8_t>(py::cast<bool>(value))});
        case cudnn_frontend::DataType_t::HALF:
        case cudnn_frontend::DataType_t::BFLOAT16:
        case cudnn_frontend::DataType_t::FP8_E4M3:
        case cudnn_frontend::DataType_t::FP8_E5M2:
            throw py::value_error(
                "HALF, BFLOAT16, and FP8 custom-reduction identities require "
                "custom_reduction_identity.from_bits(dtype, bits)");
        default:
            throw py::value_error("Unsupported custom-reduction identity data type");
    }
}

template <typename T>
Custom_reduction_identity
custom_reduction_identity_from_raw(uint64_t bits) {
    using raw_bits_t = typename cudnn_frontend::graph::serialization_detail::unsigned_scalar_bits<sizeof(T)>::type;
    return Custom_reduction_identity(
        cudnn_frontend::graph::serialization_detail::scalar_from_raw_bits<T>(static_cast<raw_bits_t>(bits)));
}

Custom_reduction_identity
custom_reduction_identity_from_bits(cudnn_frontend::DataType_t data_type, uint64_t bits) {
    auto const width = cudnn_frontend::detail::get_data_type_size(data_type);
    if (width == 0 || width > sizeof(bits)) {
        throw py::value_error("Unsupported custom-reduction identity data type");
    }
    if (width < sizeof(bits) && bits >= (uint64_t{1} << (width * 8))) {
        throw py::value_error("custom_reduction_identity bits do not fit the requested data type");
    }

    switch (data_type) {
        case cudnn_frontend::DataType_t::INT8:
            return custom_reduction_identity_from_raw<int8_t>(bits);
        case cudnn_frontend::DataType_t::UINT8:
            return Custom_reduction_identity(static_cast<uint8_t>(bits));
        case cudnn_frontend::DataType_t::INT32:
            return custom_reduction_identity_from_raw<int32_t>(bits);
        case cudnn_frontend::DataType_t::UINT32:
            return Custom_reduction_identity(static_cast<uint32_t>(bits));
        case cudnn_frontend::DataType_t::INT64:
            return custom_reduction_identity_from_raw<int64_t>(bits);
        case cudnn_frontend::DataType_t::HALF:
            return custom_reduction_identity_from_raw<half>(bits);
        case cudnn_frontend::DataType_t::FLOAT:
            return custom_reduction_identity_from_raw<float>(bits);
        case cudnn_frontend::DataType_t::DOUBLE:
            return custom_reduction_identity_from_raw<double>(bits);
        case cudnn_frontend::DataType_t::BFLOAT16:
            return custom_reduction_identity_from_raw<nv_bfloat16>(bits);
        case cudnn_frontend::DataType_t::FP8_E4M3:
            return Custom_reduction_identity(
                cudnn_frontend::graph::Custom_reduction_fp8_e4m3{static_cast<uint8_t>(bits)});
        case cudnn_frontend::DataType_t::FP8_E5M2:
            return Custom_reduction_identity(
                cudnn_frontend::graph::Custom_reduction_fp8_e5m2{static_cast<uint8_t>(bits)});
        case cudnn_frontend::DataType_t::BYTE_BOOLEAN:
            return Custom_reduction_identity(
                cudnn_frontend::graph::Custom_reduction_byte_boolean{static_cast<uint8_t>(bits)});
        default:
            throw py::value_error("Unsupported custom-reduction identity data type");
    }
}

}  // namespace

// The predicate lets ordinary execute calls avoid a Python context-manager
// allocation while foreign/cold threads enter and restore the target context.
std::optional<bool>
try_execution_context_matches(std::optional<std::intptr_t> stream, int device) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    using GetCurrent              = CUresult(CUDAAPI*)(CUcontext*);
    using StreamContext           = CUresult(CUDAAPI*)(CUstream, CUcontext*);
    using ContextDevice           = CUresult(CUDAAPI*)(CUdevice*);
    static const auto get_current = reinterpret_cast<GetCurrent>(detail::get_driver_entry_point("cuCtxGetCurrent"));
    static const auto stream_context =
        reinterpret_cast<StreamContext>(detail::get_driver_entry_point("cuStreamGetCtx"));
    static const auto context_device =
        reinterpret_cast<ContextDevice>(detail::get_driver_entry_point("cuCtxGetDevice"));
    if (!get_current || !stream_context || !context_device) return std::nullopt;

    CUcontext current = nullptr;
    if (get_current(&current) != CUDA_SUCCESS) return std::nullopt;
    if (current == nullptr) return false;
    const auto raw_stream = stream.value_or(0);
    if (raw_stream != 0 && raw_stream != reinterpret_cast<std::intptr_t>(CU_STREAM_LEGACY) &&
        raw_stream != reinterpret_cast<std::intptr_t>(CU_STREAM_PER_THREAD)) {
        CUcontext target = nullptr;
        if (stream_context(reinterpret_cast<CUstream>(raw_stream), &target) != CUDA_SUCCESS) return std::nullopt;
        return target == current;
    }
    CUdevice ordinal = 0;
    if (context_device(&ordinal) != CUDA_SUCCESS) return std::nullopt;
    return ordinal == device;
#else
    (void)stream;
    (void)device;
    return std::nullopt;
#endif
}

// The graph's Python context policy, in one native crossing. Unlike the backend
// shim's cold-thread repair, an explicit stream/device can replace a bound
// context. No CUDA work happens at import; unavailable entry points leave the
// existing Python implementation in charge.
bool
try_ensure_current_context(std::optional<std::intptr_t> stream, std::optional<int> device) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    using Init                    = CUresult(CUDAAPI*)(unsigned int);
    using GetCurrent              = CUresult(CUDAAPI*)(CUcontext*);
    using SetCurrent              = CUresult(CUDAAPI*)(CUcontext);
    using StreamContext           = CUresult(CUDAAPI*)(CUstream, CUcontext*);
    using ContextDevice           = CUresult(CUDAAPI*)(CUdevice*);
    using GetDevice               = CUresult(CUDAAPI*)(CUdevice*, int);
    using RetainPrimary           = CUresult(CUDAAPI*)(CUcontext*, CUdevice);
    static const auto init        = reinterpret_cast<Init>(detail::get_driver_entry_point("cuInit"));
    static const auto get_current = reinterpret_cast<GetCurrent>(detail::get_driver_entry_point("cuCtxGetCurrent"));
    static const auto set_current = reinterpret_cast<SetCurrent>(detail::get_driver_entry_point("cuCtxSetCurrent"));
    static const auto stream_context =
        reinterpret_cast<StreamContext>(detail::get_driver_entry_point("cuStreamGetCtx"));
    static const auto context_device =
        reinterpret_cast<ContextDevice>(detail::get_driver_entry_point("cuCtxGetDevice"));
    static const auto get_device = reinterpret_cast<GetDevice>(detail::get_driver_entry_point("cuDeviceGet"));
    static const auto retain_primary =
        reinterpret_cast<RetainPrimary>(detail::get_driver_entry_point("cuDevicePrimaryCtxRetain"));
    if (!init || !get_current || !set_current || !stream_context || !context_device || !get_device || !retain_primary)
        return false;
    static const bool initialized = init(0) == CUDA_SUCCESS;
    if (!initialized) return false;

    CUcontext current = nullptr;
    if (get_current(&current) != CUDA_SUCCESS) current = nullptr;
    const auto raw_stream = stream.value_or(0);
    if (raw_stream != 0 && raw_stream != reinterpret_cast<std::intptr_t>(CU_STREAM_LEGACY) &&
        raw_stream != reinterpret_cast<std::intptr_t>(CU_STREAM_PER_THREAD)) {
        CUcontext target = nullptr;
        if (stream_context(reinterpret_cast<CUstream>(raw_stream), &target) == CUDA_SUCCESS && target != nullptr) {
            if (target != current) set_current(target);
            return true;
        }
    }
    if (!device) {
        if (current != nullptr) return true;
        int ordinal = 0;
        if (detail::cuda_get_device(&ordinal) != cudaSuccess) return true;
        device = ordinal;
    } else if (current != nullptr) {
        CUdevice ordinal = 0;
        if (context_device(&ordinal) == CUDA_SUCCESS && ordinal == *device) return true;
    }
    // Different graphs can reach this process-wide cache from cold threads.
    // Serialize lookup AND retain, so each primary context is retained once.
    // No Python callbacks run while this lock is held. It is a no-op in a
    // GIL-enabled extension, where the binding still holds the GIL.
    static py::ft_mutex primary_contexts_mutex;
    static std::unordered_map<int, CUcontext> primary_contexts;
    CUcontext target = nullptr;
    {
        py::ft_lock_guard lock(primary_contexts_mutex);
        auto [entry, inserted] = primary_contexts.try_emplace(*device, nullptr);
        if (inserted) {
            CUdevice ordinal  = 0;
            CUcontext primary = nullptr;
            if (get_device(&ordinal, *device) == CUDA_SUCCESS && retain_primary(&primary, ordinal) == CUDA_SUCCESS)
                entry->second = primary;
        }
        target = entry->second;
    }
    if (target != nullptr) set_current(target);
    return true;
#else
    (void)stream;
    (void)device;
    return false;
#endif
}

class HandleManagement {
   public:
    static std::intptr_t
    create_handle() {
        cudnnHandle_t handle;
        auto status = detail::create_handle(&handle);
        throw_if(status != CUDNN_STATUS_SUCCESS,
                 cudnn_frontend::error_code_t::HANDLE_ERROR,
                 "cudnnHandle Create failed " + detail::get_last_error_string_());
        return reinterpret_cast<std::intptr_t>(handle);
    }

    static void
    destroy_handle(std::intptr_t handle) {
        auto status = detail::destroy_handle((cudnnHandle_t)handle);
        throw_if(status != CUDNN_STATUS_SUCCESS,
                 cudnn_frontend::error_code_t::HANDLE_ERROR,
                 "cudnnHandle Destroy failed " + detail::get_last_error_string_());
    }

    static void
    set_stream(std::intptr_t handle, std::intptr_t stream) {
        auto status = detail::set_stream((cudnnHandle_t)handle, (cudaStream_t)stream);
        throw_if(status != CUDNN_STATUS_SUCCESS,
                 cudnn_frontend::error_code_t::HANDLE_ERROR,
                 "cudnnSetStream failed " + detail::get_last_error_string_());
    }

    static std::intptr_t
    get_stream(std::intptr_t handle) {
        cudaStream_t streamId = nullptr;
        auto status           = detail::get_stream((cudnnHandle_t)handle, &streamId);
        throw_if(status != CUDNN_STATUS_SUCCESS,
                 cudnn_frontend::error_code_t::HANDLE_ERROR,
                 "cudnnGetStream failed " + detail::get_last_error_string_());

        return reinterpret_cast<std::intptr_t>(streamId);
    }
};

std::shared_ptr<cudnn_frontend::KernelCache>
create_kernel_cache_helper() {
    auto kernel_cache = std::make_shared<cudnn_frontend::KernelCache>();
    throw_if(kernel_cache == nullptr,
             cudnn_frontend::error_code_t::INVALID_VALUE,
             "kernel cache creation failed " + detail::get_last_error_string_());
    return kernel_cache;
}

std::string
kernel_cache_to_json_helper(std::shared_ptr<cudnn_frontend::KernelCache> const& kernel_cache) {
    std::string str_json;
    auto err = kernel_cache->to_json(str_json);
    throw_if(err.is_bad(), err.code, err.get_message());
    return str_json;
}

void
kernel_cache_from_json_helper(std::shared_ptr<cudnn_frontend::KernelCache> kernel_cache, std::string const& str_json) {
    auto err = kernel_cache->from_json(str_json);
    throw_if(err.is_bad(), err.code, err.get_message());
}

int64_t
kernel_cache_revision_helper(std::shared_ptr<cudnn_frontend::KernelCache> const& kernel_cache) {
    int64_t value = 0;
    auto err      = kernel_cache->revision(value);
    throw_if(err.is_bad(), err.code, err.get_message());
    return value;
}

int64_t
kernel_cache_size_helper(std::shared_ptr<cudnn_frontend::KernelCache> const& kernel_cache) {
    int64_t value = 0;
    auto err      = kernel_cache->size(value);
    throw_if(err.is_bad(), err.code, err.get_message());
    return value;
}

std::shared_ptr<cudnn_frontend::DeviceProperties>
create_device_properties_helper(int32_t device_id) {
    auto device_properties = std::make_shared<cudnn_frontend::DeviceProperties>();
    throw_if(device_properties == nullptr,
             cudnn_frontend::error_code_t::INVALID_VALUE,
             "device properties creation failed " + detail::get_last_error_string_());
    if (device_id >= 0) {
        auto err = device_properties->set_device_id(device_id).build();
        throw_if(!err.is_good(), err.code, err.get_message());
    }
    return device_properties;
}

std::shared_ptr<cudnn_frontend::DeviceProperties>
create_device_properties_helper(std::string const& json_str) {
    auto device_properties = std::make_shared<cudnn_frontend::DeviceProperties>();
    throw_if(device_properties == nullptr,
             cudnn_frontend::error_code_t::INVALID_VALUE,
             "device properties creation failed " + detail::get_last_error_string_());
    std::vector<uint8_t> serialization_buf(json_str.begin(), json_str.end());
    auto err = device_properties->deserialize(serialization_buf);
    throw_if(err.is_bad(), err.code, err.get_message());
    return device_properties;
}

std::string
serialize_device_properties_helper(std::shared_ptr<cudnn_frontend::DeviceProperties> const& device_properties) {
    std::vector<uint8_t> serialization_buf;
    auto err = device_properties->serialize(serialization_buf);
    throw_if(err.is_bad(), err.code, err.get_message());
    return std::string(serialization_buf.begin(), serialization_buf.end());
}

static std::string
get_last_error_string() {
    return detail::get_last_error_string_();
}

// Preserve pybind11's explicit integer conversion without changing enum
// equality or dictionary-key semantics by making them integer subclasses.
template <typename Enum, typename... Extra>
static py::enum_<Enum>
bind_enum(py::module_& m, char const* name, Extra const&... extra) {
    return py::enum_<Enum>(m, name, extra...).def("__int__", [](Enum value) {
        return static_cast<std::underlying_type_t<Enum>>(value);
    });
}

void
init_properties(py::module_& m) {
    bind_enum<cudnn_frontend::DataType_t>(m, "data_type")
        .value("FLOAT", cudnn_frontend::DataType_t::FLOAT)
        .value("DOUBLE", cudnn_frontend::DataType_t::DOUBLE)
        .value("HALF", cudnn_frontend::DataType_t::HALF)
        .value("INT8", cudnn_frontend::DataType_t::INT8)
        .value("INT32", cudnn_frontend::DataType_t::INT32)
        .value("INT8x4", cudnn_frontend::DataType_t::INT8x4)
        .value("UINT8", cudnn_frontend::DataType_t::UINT8)
        .value("UINT8x4", cudnn_frontend::DataType_t::UINT8x4)
        .value("INT8x32", cudnn_frontend::DataType_t::INT8x32)
        .value("BFLOAT16", cudnn_frontend::DataType_t::BFLOAT16)
        .value("INT64", cudnn_frontend::DataType_t::INT64)
        .value("BOOLEAN", cudnn_frontend::DataType_t::BOOLEAN)
        .value("FP8_E4M3", cudnn_frontend::DataType_t::FP8_E4M3)
        .value("FP8_E5M2", cudnn_frontend::DataType_t::FP8_E5M2)
        .value("FAST_FLOAT_FOR_FP8", cudnn_frontend::DataType_t::FAST_FLOAT_FOR_FP8)
        .value("FP8_E8M0", cudnn_frontend::DataType_t::FP8_E8M0)
        .value("FP8_E5M3", cudnn_frontend::DataType_t::FP8_E5M3)
        .value("FP4_E2M1", cudnn_frontend::DataType_t::FP4_E2M1)
        .value("INT4", cudnn_frontend::DataType_t::INT4)
        .value("UINT32", cudnn_frontend::DataType_t::UINT32)
        .value("BYTE_BOOLEAN", cudnn_frontend::DataType_t::BYTE_BOOLEAN)
        .value("NOT_SET", cudnn_frontend::DataType_t::NOT_SET);

    py::class_<Custom_reduction_identity>(m, "custom_reduction_identity")
        .def(
            "__init__",
            [](Custom_reduction_identity* self, cudnn_frontend::DataType_t data_type, py::object const& value) {
                new (self) Custom_reduction_identity(custom_reduction_identity_from_value(data_type, value));
            },
            py::arg("dtype"),
            py::arg("value"))
        .def_static("from_bits",
                    &custom_reduction_identity_from_bits,
                    py::arg("dtype"),
                    py::arg("bits"),
                    "Create an identity from its exact unsigned storage bits.")
        .def_prop_ro("data_type", &Custom_reduction_identity::get_data_type)
        .def_prop_ro("raw_hex", &Custom_reduction_identity::get_raw_hex)
        .def("__repr__", [](Custom_reduction_identity const& identity) {
            std::stringstream ss;
            ss << "<cudnn.custom_reduction_identity data_type=" << static_cast<int>(identity.get_data_type())
               << " raw_hex='" << identity.get_raw_hex() << "'>";
            return ss.str();
        });

    bind_enum<cudnn_frontend::TensorReordering_t>(m, "tensor_reordering")
        .value("NONE", cudnn_frontend::TensorReordering_t::NONE)
        .value("INT8x32", cudnn_frontend::TensorReordering_t::INT8x32)
        .value("F16x16", cudnn_frontend::TensorReordering_t::F16x16)
        .value("F8_128x4", cudnn_frontend::TensorReordering_t::F8_128x4);

    bind_enum<cudnn_frontend::graph::ScalarType>(m, "scalar_type")
        .value("RUNTIME_PARAM", cudnn_frontend::graph::ScalarType::RUNTIME_PARAM)
        .value("COMPILE_TIME_CONST", cudnn_frontend::graph::ScalarType::COMPILE_TIME_CONST);

    bind_enum<cudnn_frontend::ReshapeMode_t>(m, "reshape_mode")
        .value("VIEW_ONLY", cudnn_frontend::ReshapeMode_t::VIEW_ONLY)
        .value("LOGICAL", cudnn_frontend::ReshapeMode_t::LOGICAL);

    py::class_<cudnn_frontend::graph::Tensor_attributes>(m, "tensor")
        .def(py::init<>())
        .def("get_name", &cudnn_frontend::graph::Tensor_attributes::get_name)
        .def("set_name", &cudnn_frontend::graph::Tensor_attributes::set_name, py::rv_policy::reference)
        .def("get_data_type", &cudnn_frontend::graph::Tensor_attributes::get_data_type)
        .def("_set_data_type", &cudnn_frontend::graph::Tensor_attributes::set_data_type, py::rv_policy::reference)
        .def("get_dim", &cudnn_frontend::graph::Tensor_attributes::get_dim)
        .def("set_dim", &cudnn_frontend::graph::Tensor_attributes::set_dim, py::rv_policy::reference)
        .def("get_stride", &cudnn_frontend::graph::Tensor_attributes::get_stride)
        .def("set_stride", &cudnn_frontend::graph::Tensor_attributes::set_stride, py::rv_policy::reference)
        .def("get_is_virtual", &cudnn_frontend::graph::Tensor_attributes::get_is_virtual)
        .def("set_is_virtual", &cudnn_frontend::graph::Tensor_attributes::set_is_virtual, py::rv_policy::reference)
        .def(
            "set_output",
            [](cudnn_frontend::graph::Tensor_attributes& self,
               bool const is_output) -> cudnn_frontend::graph::Tensor_attributes& {
                self.set_is_virtual(!is_output);
                return self;
            },
            py::rv_policy::reference)  // NOTICE THATS ITS JUST ANOTHER NAME FOR SET_IS_VIRTUAL
        .def("get_is_pass_by_value", &cudnn_frontend::graph::Tensor_attributes::get_is_pass_by_value)
        .def("set_is_pass_by_value",
             &cudnn_frontend::graph::Tensor_attributes::set_is_pass_by_value,
             py::rv_policy::reference)
        .def("get_has_compile_time_constant", &cudnn_frontend::graph::Tensor_attributes::get_has_compile_time_constant)
        .def("get_uid", &cudnn_frontend::graph::Tensor_attributes::get_uid)
        .def("set_uid", &cudnn_frontend::graph::Tensor_attributes::set_uid, py::rv_policy::reference)
        .def("get_reordering_type", &cudnn_frontend::graph::Tensor_attributes::get_reordering_type)
        .def("set_reordering_type",
             &cudnn_frontend::graph::Tensor_attributes::set_reordering_type,
             py::rv_policy::reference)
        .def("get_alignment", &cudnn_frontend::graph::Tensor_attributes::get_alignment)
        .def("set_alignment", &cudnn_frontend::graph::Tensor_attributes::set_alignment, py::rv_policy::reference)
        .def("get_vector_count", &cudnn_frontend::graph::Tensor_attributes::get_vector_count)
        .def("get_vector_dimension", &cudnn_frontend::graph::Tensor_attributes::get_vector_dimension)
        .def("set_vector_count_and_dimension",
             &cudnn_frontend::graph::Tensor_attributes::set_vector_count_and_dimension,
             py::rv_policy::reference)
        .def("set_ragged_offset",
             &cudnn_frontend::graph::Tensor_attributes::set_ragged_offset,
             py::arg("ragged_offset").none(),
             py::rv_policy::reference)
        .def("get_ragged_offset_multiplier", &cudnn_frontend::graph::Tensor_attributes::get_ragged_offset_multiplier)
        .def("set_ragged_offset_multiplier",
             &cudnn_frontend::graph::Tensor_attributes::set_ragged_offset_multiplier,
             py::rv_policy::reference)
        .def("__repr__", [](cudnn_frontend::graph::Tensor_attributes const& props) {
            std::ostringstream out;
            out << json{props};
            return out.str();
        });

    bind_enum<cudnn_frontend::KnobType_t>(m, "knob_type")
        .value("NOT_SET", cudnn_frontend::KnobType_t::NOT_SET)
        .value("SWIZZLE", cudnn_frontend::KnobType_t::SWIZZLE)
        .value("TILE_SIZE", cudnn_frontend::KnobType_t::TILE_SIZE)
        .value("EDGE", cudnn_frontend::KnobType_t::EDGE)
        .value("MULTIPLY", cudnn_frontend::KnobType_t::MULTIPLY)
        .value("SPLIT_K_BUF", cudnn_frontend::KnobType_t::SPLIT_K_BUF)
        .value("TILEK", cudnn_frontend::KnobType_t::TILEK)
        .value("STAGES", cudnn_frontend::KnobType_t::STAGES)
        .value("REDUCTION_MODE", cudnn_frontend::KnobType_t::REDUCTION_MODE)
        .value("SPLIT_K_SLC", cudnn_frontend::KnobType_t::SPLIT_K_SLC)
        .value("IDX_MODE", cudnn_frontend::KnobType_t::IDX_MODE)
        .value("SPECFILT", cudnn_frontend::KnobType_t::SPECFILT)
        .value("KERNEL_CFG", cudnn_frontend::KnobType_t::KERNEL_CFG)
        .value("WORKSPACE", cudnn_frontend::KnobType_t::WORKSPACE)
        .value("TILE_CGA_M", cudnn_frontend::KnobType_t::TILE_CGA_M)
        .value("TILE_CGA_N", cudnn_frontend::KnobType_t::TILE_CGA_N)
        .value("BLOCK_SIZE", cudnn_frontend::KnobType_t::BLOCK_SIZE)
        .value("OCCUPANCY", cudnn_frontend::KnobType_t::OCCUPANCY)
        .value("ARRAY_SIZE_PER_THREAD", cudnn_frontend::KnobType_t::ARRAY_SIZE_PER_THREAD)
        .value("SPLIT_COLS", cudnn_frontend::KnobType_t::SPLIT_COLS)
        .value("TILE_ROWS", cudnn_frontend::KnobType_t::TILE_ROWS)
        .value("TILE_COLS", cudnn_frontend::KnobType_t::TILE_COLS)
        .value("LOAD_SIZE", cudnn_frontend::KnobType_t::LOAD_SIZE)
        .value("CTA_COUNT", cudnn_frontend::KnobType_t::CTA_COUNT)
        .value("STREAM_K", cudnn_frontend::KnobType_t::STREAM_K)
        .value("SPLIT_P_SLC", cudnn_frontend::KnobType_t::SPLIT_P_SLC)
        .value("TILE_M", cudnn_frontend::KnobType_t::TILE_M)
        .value("TILE_N", cudnn_frontend::KnobType_t::TILE_N)
        .value("WARP_SPEC_CFG", cudnn_frontend::KnobType_t::WARP_SPEC_CFG)
        .value("SWAP_AB", cudnn_frontend::KnobType_t::SWAP_AB)
        .value("INPUT_TMA_ENABLE", cudnn_frontend::KnobType_t::INPUT_TMA_ENABLE)
        .value("OUTPUT_TMA_ENABLE", cudnn_frontend::KnobType_t::OUTPUT_TMA_ENABLE)
        .value("TILE_CGA", cudnn_frontend::KnobType_t::TILE_CGA)
        .value("FULL_PRECISION_MATH", cudnn_frontend::KnobType_t::FULL_PRECISION_MATH)
        .value("SPLIT_K", cudnn_frontend::KnobType_t::SPLIT_K)
        .value("USE_TEX", cudnn_frontend::KnobType_t::USE_TEX)
        .value("KBLOCK", cudnn_frontend::KnobType_t::KBLOCK)
        .value("LDGA", cudnn_frontend::KnobType_t::LDGA)
        .value("LDGB", cudnn_frontend::KnobType_t::LDGB)
        .value("CHUNK_K", cudnn_frontend::KnobType_t::CHUNK_K)
        .value("SPLIT_H", cudnn_frontend::KnobType_t::SPLIT_H)
        .value("WINO_TILE", cudnn_frontend::KnobType_t::WINO_TILE)
        .value("CTA_SPLIT_K_MODE", cudnn_frontend::KnobType_t::CTA_SPLIT_K_MODE)
        .value("SLICED", cudnn_frontend::KnobType_t::SLICED)
        .value("SPLIT_RS", cudnn_frontend::KnobType_t::SPLIT_RS)
        .value("SINGLEBUFFER", cudnn_frontend::KnobType_t::SINGLEBUFFER)
        .value("LDGC", cudnn_frontend::KnobType_t::LDGC)
        .value("NUM_C_PER_BLOCK", cudnn_frontend::KnobType_t::NUM_C_PER_BLOCK)
        // frontend-only band (knobs.h): never handed to the backend
        .value("SCHED_POLICY", cudnn_frontend::KnobType_t::SCHED_POLICY)
        .value("PACK_GQA", cudnn_frontend::KnobType_t::PACK_GQA)
        .value("SPLIT_KV", cudnn_frontend::KnobType_t::SPLIT_KV)
        .value("PIPELINE_ARCH", cudnn_frontend::KnobType_t::PIPELINE_ARCH)
        .value("MMA_TILE_M", cudnn_frontend::KnobType_t::MMA_TILE_M)
        .value("MMA_TILE_N", cudnn_frontend::KnobType_t::MMA_TILE_N)
        .value("MMA_TILE_K", cudnn_frontend::KnobType_t::MMA_TILE_K)
        .value("CTA_GROUP", cudnn_frontend::KnobType_t::CTA_GROUP)
        .value("WARPS_M", cudnn_frontend::KnobType_t::WARPS_M)
        .value("WARPS_N", cudnn_frontend::KnobType_t::WARPS_N)
        .value("CLUSTER_K_REDUCE", cudnn_frontend::KnobType_t::CLUSTER_K_REDUCE)
        .value("KV_CHUNK_SPLIT", cudnn_frontend::KnobType_t::KV_CHUNK_SPLIT)
        .value("SPLIT_KV_RUNTIME", cudnn_frontend::KnobType_t::SPLIT_KV_RUNTIME)
        .value("A_WIDEN", cudnn_frontend::KnobType_t::A_WIDEN);
    m.attr("FRONTEND_KNOB_TYPE_BASE") = py::int_(cudnn_frontend::FRONTEND_KNOB_TYPE_BASE);
    m.def(
        "is_frontend_knob_type",
        [](cudnn_frontend::KnobType_t const knob_type) { return cudnn_frontend::is_frontend_knob_type(knob_type); },
        py::arg("knob_type"),
        "True for knobs in the frontend-only band (>= FRONTEND_KNOB_TYPE_BASE); they have no backend counterpart.");

    py::class_<cudnn_frontend::Knob>(m, "knob")
        .def(py::init<cudnn_frontend::KnobType_t, int64_t, int64_t, int64_t>(),
             py::arg("knob_type") = cudnn_frontend::KnobType_t::NOT_SET,
             py::arg("max_value") = py::none(),
             py::arg("min_value") = py::none(),
             py::arg("stride")    = py::none())
        .def_ro("type", &cudnn_frontend::Knob::type)
        .def_ro("max_value", &cudnn_frontend::Knob::maxValue)
        .def_ro("min_value", &cudnn_frontend::Knob::minValue)
        .def_ro("stride", &cudnn_frontend::Knob::stride)
        .def("__repr__", [](cudnn_frontend::Knob const& knob) {
            std::stringstream ss;
            json j;
            j["knob_type"] = knob.type;
            j["max_value"] = knob.maxValue;
            j["min_value"] = knob.minValue;
            j["stride"]    = knob.stride;
            ss << j.dump();
            return ss.str();
        });

    m.def("get_last_error_string", &get_last_error_string);

    py::class_<cudnn_frontend::KernelCache>(m, "kernel_cache")
        .def("serialize", &kernel_cache_to_json_helper)
        .def("deserialize", &kernel_cache_from_json_helper)
        .def("revision",
             &kernel_cache_revision_helper,
             R"pbdoc(
                Get a counter that shows if the contents of the kernel cache changed.

                An insertion, a replacement, a removal, or an eviction each add one to the counter.
                A lookup does not change the counter. Use this function, and not size(), to find if
                the cache changed. cuDNN can replace data that is already in the cache, so size()
                is not a reliable measure.

                The counter is local to the process. serialize() does not put the counter in its
                data, and deserialize() starts a new count.

                Returns:
                    int: The revision counter.
             )pbdoc")
        .def("size",
             &kernel_cache_size_helper,
             R"pbdoc(
                Get the number of entries in the kernel cache.

                Two different shapes can use the same entry, so this count does not track the
                number of shapes that were built.

                Returns:
                    int: The number of entries.
             )pbdoc");
    m.def("create_kernel_cache", &create_kernel_cache_helper);

    py::class_<cudnn_frontend::DeviceProperties>(m, "device_properties")
        .def("serialize", &serialize_device_properties_helper);
    m.def(
        "create_device_properties",
        static_cast<std::shared_ptr<cudnn_frontend::DeviceProperties> (*)(int32_t)>(&create_device_properties_helper));
    m.def("create_device_properties",
          static_cast<std::shared_ptr<cudnn_frontend::DeviceProperties> (*)(std::string const&)>(
              &create_device_properties_helper));

    m.def("create_handle", &HandleManagement::create_handle);
    // destroy_handle / set_stream are exposed under a raw name and wrapped in Python
    // (cudnn/__init__.py) to skip a redundant cudnnSetStream when the stream is unchanged,
    // matching how the graph execute binding (_execute) is wrapped as the public execute().
    m.def("_raw_destroy_handle", &HandleManagement::destroy_handle);
    m.def("get_stream", &HandleManagement::get_stream);
    m.def("_raw_set_stream", &HandleManagement::set_stream, py::arg("handle"), py::arg("stream"));
    m.def("_try_ensure_current_context",
          &try_ensure_current_context,
          py::arg("stream") = std::nullopt,
          py::arg("device") = std::nullopt);
    m.def("_try_execution_context_matches", &try_execution_context_matches, py::arg("stream"), py::arg("device"));

    bind_enum<cudnn_frontend::NormFwdPhase_t>(m, "norm_forward_phase")
        .value("INFERENCE", cudnn_frontend::NormFwdPhase_t::INFERENCE)
        .value("TRAINING", cudnn_frontend::NormFwdPhase_t::TRAINING)
        .value("NOT_SET", cudnn_frontend::NormFwdPhase_t::NOT_SET);

    bind_enum<cudnn_frontend::HeurMode_t>(m, "heur_mode")
        .value("A", cudnn_frontend::HeurMode_t::A)
        .value("B", cudnn_frontend::HeurMode_t::B)
        .value("FALLBACK", cudnn_frontend::HeurMode_t::FALLBACK)
        .value("OPENSOURCE", cudnn_frontend::HeurMode_t::OPENSOURCE);

    bind_enum<cudnn_frontend::ConvolutionMode_t>(m, "convolution_mode")
        .value("CONVOLUTION", cudnn_frontend::ConvolutionMode_t::CONVOLUTION)
        .value("CROSS_CORRELATION", cudnn_frontend::ConvolutionMode_t::CROSS_CORRELATION);

    bind_enum<cudnn_frontend::ReductionMode_t>(m, "reduction_mode")
        .value("ADD", cudnn_frontend::ReductionMode_t::ADD)
        .value("MUL", cudnn_frontend::ReductionMode_t::MUL)
        .value("MIN", cudnn_frontend::ReductionMode_t::MIN)
        .value("MAX", cudnn_frontend::ReductionMode_t::MAX)
        .value("AMAX", cudnn_frontend::ReductionMode_t::AMAX)
        .value("AVG", cudnn_frontend::ReductionMode_t::AVG)
        .value("NORM1", cudnn_frontend::ReductionMode_t::NORM1)
        .value("NORM2", cudnn_frontend::ReductionMode_t::NORM2)
        .value("MUL_NO_ZEROS", cudnn_frontend::ReductionMode_t::MUL_NO_ZEROS)
        .value("NOT_SET", cudnn_frontend::ReductionMode_t::NOT_SET);

    bind_enum<cudnn_frontend::BuildPlanPolicy_t>(m, "build_plan_policy")
        .value("HEURISTICS_CHOICE", cudnn_frontend::BuildPlanPolicy_t::HEURISTICS_CHOICE)
        .value("ALL", cudnn_frontend::BuildPlanPolicy_t::ALL);

    bind_enum<cudnn_frontend::NumericalNote_t>(m, "numerical_note")
        .value("TENSOR_CORE", cudnn_frontend::NumericalNote_t::TENSOR_CORE)
        .value("DOWN_CONVERT_INPUTS", cudnn_frontend::NumericalNote_t::DOWN_CONVERT_INPUTS)
        .value("REDUCED_PRECISION_REDUCTION", cudnn_frontend::NumericalNote_t::REDUCED_PRECISION_REDUCTION)
        .value("FFT", cudnn_frontend::NumericalNote_t::FFT)
        .value("NONDETERMINISTIC", cudnn_frontend::NumericalNote_t::NONDETERMINISTIC)
        .value("WINOGRAD", cudnn_frontend::NumericalNote_t::WINOGRAD)
        .value("WINOGRAD_TILE_4x4", cudnn_frontend::NumericalNote_t::WINOGRAD_TILE_4x4)
        .value("WINOGRAD_TILE_6x6", cudnn_frontend::NumericalNote_t::WINOGRAD_TILE_6x6)
        .value("WINOGRAD_TILE_13x13", cudnn_frontend::NumericalNote_t::WINOGRAD_TILE_13x13)
        .value("STRICT_NAN_PROP", cudnn_frontend::NumericalNote_t::STRICT_NAN_PROP)
        .value("FULL_PRECISION_MATH", cudnn_frontend::NumericalNote_t::FULL_PRECISION_MATH)
        .value("BATCH_INVARIANT", cudnn_frontend::NumericalNote_t::BATCH_INVARIANT);

    bind_enum<cudnn_frontend::CudaGraphRetention_t>(m, "cuda_graph_retention", R"pbdoc(
        How CUDA graphs recorded from a graph keep its execution plans' resources alive.

        PER_GRAPH (default): each CUDA graph recorded from the graph (stream capture of execute(), or the
        native CUDA graph API) holds a reference to what it uses, so it stays valid after the graph is gone;
        launching such a CUDA graph takes slightly longer. NONE: no references. Until every CUDA graph recorded from the graph, and every clone and graph exec
        of one, has finished its last launch and been destroyed, the application keeps the graph's execution
        plans and host-copy data alive and unchanged. Keeping the graph object alive is not enough if it is
        rebuilt or deserialized again in the meantime: that replaces them, so retire the old CUDA graphs first.

        Pass as pygraph(cuda_graph_retention=...); without it, the CUDNN_CUDA_GRAPH_RETENTION environment
        variable ("per_graph" or "none") decides.
    )pbdoc")
        .value("PER_GRAPH", cudnn_frontend::CudaGraphRetention_t::PER_GRAPH)
        .value("NONE", cudnn_frontend::CudaGraphRetention_t::NONE);
    // The mode in effect for a given explicit setting (else the environment variable, else PER_GRAPH), for
    // pygraph.get_cuda_graph_retention() before the graph is lowered.
    m.def(
        "_effective_cuda_graph_retention",
        [](std::optional<cudnn_frontend::CudaGraphRetention_t> retention) {
            return cudnn_frontend::detail::effective_cuda_graph_retention(retention);
        },
        py::arg("cuda_graph_retention").none());

    bind_enum<cudnn_frontend::BehaviorNote_t>(m, "behavior_note")
        .value("RUNTIME_COMPILATION", cudnn_frontend::BehaviorNote_t::RUNTIME_COMPILATION)
        .value("REQUIRES_FILTER_INT8x32_REORDER", cudnn_frontend::BehaviorNote_t::REQUIRES_FILTER_INT8x32_REORDER)
        .value("REQUIRES_BIAS_INT8x32_REORDER", cudnn_frontend::BehaviorNote_t::REQUIRES_BIAS_INT8x32_REORDER)
        .value("SUPPORTS_CUDA_GRAPH_NATIVE_API", cudnn_frontend::BehaviorNote_t::SUPPORTS_CUDA_GRAPH_NATIVE_API)
        .value("CUBLASLT_DEPENDENCY", cudnn_frontend::BehaviorNote_t::CUBLASLT_DEPENDENCY)
        .value("SUPPORTS_SDPA_STATS_STRIDE_OVERRIDE",
               cudnn_frontend::BehaviorNote_t::SUPPORTS_SDPA_STATS_STRIDE_OVERRIDE);

    bind_enum<cudnn_frontend::DiagonalAlignment_t>(m, "diagonal_alignment")
        .value("TOP_LEFT", cudnn_frontend::DiagonalAlignment_t::TOP_LEFT)
        .value("BOTTOM_RIGHT", cudnn_frontend::DiagonalAlignment_t::BOTTOM_RIGHT);

    bind_enum<cudnn_frontend::AttentionImplementation_t>(m, "attention_implementation")
        .value("AUTO", cudnn_frontend::AttentionImplementation_t::AUTO)
        .value("COMPOSITE", cudnn_frontend::AttentionImplementation_t::COMPOSITE)
        .value("UNIFIED", cudnn_frontend::AttentionImplementation_t::UNIFIED);

    bind_enum<cudnn_frontend::MoeGroupedMatmulMode_t>(m, "moe_grouped_matmul_mode")
        .value("NONE", cudnn_frontend::MoeGroupedMatmulMode_t::NONE)
        .value("GATHER", cudnn_frontend::MoeGroupedMatmulMode_t::GATHER)
        .value("SCATTER", cudnn_frontend::MoeGroupedMatmulMode_t::SCATTER)
        .value("COMBINE", cudnn_frontend::MoeGroupedMatmulMode_t::COMBINE);
}

}  // namespace python_bindings
}  // namespace cudnn_frontend
