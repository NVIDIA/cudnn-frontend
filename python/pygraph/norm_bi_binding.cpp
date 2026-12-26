// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Ordered native execution of a batch-invariant RMSNorm plan (python/cudnn/norm/batch_invariant/engine.py).
//
// The plan's Python execute checks and launches every execute geometry it has not seen, then records the geometry here:
// the kernel's positional tvm_ffi.Function, its grid and strides, and the bytes each buffer must hold. An ordered
// execute whose geometry is recorded is read, checked and launched here. Each call makes every check the Python execute
// makes on the buffers (pointer, alignment, extent, device, dtype, overlaps, the host scalars). When a check fails, the
// geometry is new, the current device is not the plan's, a host scalar names no device (the Python execute asks the
// runtime where it lives), or a buffer needs the Python observation path, the read result goes back to Python, which
// completes the execute, or raises its error, exactly as it does without this binder.
#include "variant_pack.h"
#include "cudnn_frontend.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

namespace py = nanobind;
namespace cudnn_frontend {
namespace python_bindings {
namespace {

// The buffers the kernel addresses, in the order the plan describes them.
enum Role : size_t { X, Scale, Y, Residual, Sum, Q, Factor, Sf, SfLinear, Rstd, NumRoles };
// The per-geometry integers the launch takes, in the plan's order.
enum Geometry : size_t { Rows, XLd, YLd, Grid, XHs, YHs, RLd, HLd, RHs, HHs, QLd, QHs, NumGeometry };

struct KeyHash {
    size_t
    operator()(const std::vector<int64_t> &key) const noexcept {
        size_t h = 1469598103934665603ull;
        for (int64_t v : key) h = (h ^ static_cast<size_t>(v)) * 1099511628211ull;
        return h;
    }
};

struct Launch {
    py::object fn;  // the kernel's positional tvm_ffi.Function
    std::array<int64_t, NumRoles> bytes{};
    std::array<int64_t, NumGeometry> geometry{};
    std::vector<uint8_t> same_rows;  // per in-place pair: the output and the input lie at the same rows
};

using PfnCtxGetCurrent = CUresult (*)(CUcontext *);
using PfnCtxGetDevice  = CUresult (*)(CUdevice *);

// The device of the calling thread's current context, or -1 when there is none or the driver cannot say.
int64_t
current_device() {
    static const auto get_current =
        reinterpret_cast<PfnCtxGetCurrent>(cudnn_frontend::detail::get_driver_entry_point("cuCtxGetCurrent"));
    static const auto get_device =
        reinterpret_cast<PfnCtxGetDevice>(cudnn_frontend::detail::get_driver_entry_point("cuCtxGetDevice"));
    if (!get_current || !get_device) return -1;
    CUcontext ctx = nullptr;
    if (get_current(&ctx) != CUDA_SUCCESS || ctx == nullptr) return -1;
    CUdevice device = -1;
    if (get_device(&device) != CUDA_SUCCESS) return -1;
    return static_cast<int64_t>(device);
}

class BatchInvariantRmsNormBinder {
   public:
    // ``slots``: the operand slot of each Role (-1 when the plan has no such buffer); ``aligns`` its byte alignment;
    // ``dtypes`` its declared DLPack (code, bits). ``eps`` and ``one`` are the (slot, code, bits) of the host FP32
    // epsilon and of the zero-centered scale's offset read at execute (slot -1 when the graph folds it); with
    // ``one_default`` the offset is a RUNTIME_PARAM, whose declared 1 an execute leaving its slot unbound takes.
    // ``disjoint`` pairs of Roles must not overlap; ``in_place`` (output, input, same element size) may overlap only as
    // the same rows. ``slot_of_uid`` maps an override uid to its slot. ``y_stored`` and ``sf_linear`` say whether the
    // kernel takes Y and the linear scale bytes.
    BatchInvariantRmsNormBinder(int64_t device,
                                std::vector<int64_t> slots,
                                std::vector<int64_t> aligns,
                                std::vector<std::pair<int64_t, int64_t>> dtypes,
                                std::tuple<int64_t, int64_t, int64_t> eps,
                                std::tuple<int64_t, int64_t, int64_t> one,
                                bool one_default,
                                std::vector<std::pair<int64_t, int64_t>> disjoint,
                                std::vector<std::tuple<int64_t, int64_t, bool>> in_place,
                                const py::dict &slot_of_uid,
                                bool y_stored,
                                bool sf_linear,
                                int64_t max_launches)
        : device_(device),
          eps_(eps),
          one_(one),
          one_default_(one_default),
          disjoint_(std::move(disjoint)),
          in_place_(std::move(in_place)),
          y_stored_(y_stored),
          sf_linear_(sf_linear),
          max_launches_(max_launches) {
        if (slots.size() != NumRoles || aligns.size() != NumRoles || dtypes.size() != NumRoles)
            throw py::value_error("batch_invariant_rmsnorm binder: one slot, alignment and dtype per buffer role");
        for (size_t r = 0; r < NumRoles; ++r) {
            slots_[r]  = slots[r];
            aligns_[r] = std::max<int64_t>(aligns[r], 1);
            dtypes_[r] = dtypes[r];
        }
        for (auto item : slot_of_uid) slot_of_uid_[py::cast<int64_t>(item.first)] = py::cast<int64_t>(item.second);
        indices_.assign(slots_.begin(), slots_.end());
        indices_.push_back(std::get<0>(eps_));
        indices_.push_back(std::get<0>(one_));
    }

    // Record the launch of the geometry of ``pack``'s ``overridden`` slots, as the Python execute made it.
    void
    remember(py::handle pack,
             const std::vector<int64_t> &overridden,
             py::object fn,
             const std::vector<int64_t> &bytes,
             const std::vector<int64_t> &geometry,
             const std::vector<uint8_t> &same_rows) {
        if (bytes.size() != NumRoles || geometry.size() != NumGeometry || same_rows.size() != in_place_.size())
            throw py::value_error("batch_invariant_rmsnorm binder: a launch record has the wrong arity");
        std::vector<int64_t> slots = overridden;
        std::sort(slots.begin(), slots.end());
        Launch launch;
        launch.fn = std::move(fn);
        std::copy(bytes.begin(), bytes.end(), launch.bytes.begin());
        std::copy(geometry.begin(), geometry.end(), launch.geometry.begin());
        launch.same_rows = same_rows;
        if (static_cast<int64_t>(launches_.size()) >= max_launches_) launches_.clear();
        launches_[key_of(pack, slots)] = std::move(launch);
    }

    // Read the buffers and launch a recorded geometry; else return the read result for Python to complete.
    py::object
    execute_ordered(py::handle schema,
                    py::handle buffers,
                    py::handle tensor_uids,
                    const py::dict &auto_bindings,
                    py::handle workspace,
                    py::handle override_uids,
                    py::handle override_shapes,
                    py::handle override_strides,
                    py::handle stream) {
        py::tuple read = read_ordered_binding(
            schema, buffers, tensor_uids, auto_bindings, workspace, override_uids, override_shapes, override_strides);
        if (!py::cast<py::list>(read[1]).empty() || read[2].is_none()) return read;
        std::vector<int64_t> overridden;
        if (!override_uids.is_none()) {
            for (auto uid : override_uids) {
                auto found = slot_of_uid_.find(py::cast<int64_t>(uid));
                if (found == slot_of_uid_.end()) return read;
                overridden.push_back(found->second);
            }
            std::sort(overridden.begin(), overridden.end());
        }
        auto found = launches_.find(key_of(read[0], overridden));
        if (found == launches_.end() || stream.is_none() || current_device() != device_) return read;
        const Launch &launch = found->second;

        std::unordered_set<int64_t> described;
        for (auto slot : py::cast<py::list>(read[3])) described.insert(py::cast<int64_t>(slot));
        const auto views = read_native_operand_views(read[0], indices_);
        std::array<int64_t, NumRoles> ptr{};
        for (size_t r = 0; r < NumRoles; ++r) {
            if (slots_[r] < 0) continue;
            const auto &v = views[r];
            if (!v.filled || !v.pointer || v.pointer % aligns_[r]) return read;
            if (v.observed_bytes >= 0 && v.observed_bytes < launch.bytes[r]) return read;
            if (v.device_type >= 0 && (v.device_type != kDLCUDA || v.device_id != device_)) return read;
            if (!described.count(slots_[r]) && (v.dtype.code != dtypes_[r].first || v.dtype.bits != dtypes_[r].second))
                return read;
            ptr[r] = v.pointer;
        }
        for (const auto &[a, b] : disjoint_) {
            if (ptr[a] < ptr[b] + launch.bytes[b] && ptr[b] < ptr[a] + launch.bytes[a]) return read;
        }
        for (size_t i = 0; i < in_place_.size(); ++i) {
            const auto [out, in, same_size] = in_place_[i];
            const bool overlap = ptr[out] < ptr[in] + launch.bytes[in] && ptr[in] < ptr[out] + launch.bytes[out];
            if (overlap && !(same_size && ptr[out] == ptr[in] && launch.same_rows[i])) return read;
        }
        float eps = 0.0f;
        if (!host_scalar(views[NumRoles], eps_, described, &eps)) return read;
        if (std::get<0>(one_) >= 0 && !(one_default_ && !views[NumRoles + 1].filled)) {
            float one = 0.0f;
            if (!host_scalar(views[NumRoles + 1], one_, described, &one) || one != 1.0f) return read;
        }

        const auto &g   = launch.geometry;
        py::object args = py::make_tuple(ptr[X],
                                         ptr[Scale],
                                         y_stored_ ? ptr[Y] : 0,
                                         ptr[Rstd],
                                         g[Rows],
                                         g[XLd],
                                         g[YLd],
                                         eps,
                                         g[Grid],
                                         g[XHs],
                                         g[YHs],
                                         ptr[Residual],
                                         ptr[Sum],
                                         g[RLd],
                                         g[HLd],
                                         g[RHs],
                                         g[HHs],
                                         ptr[Q],
                                         g[QLd],
                                         g[QHs],
                                         ptr[Factor],
                                         ptr[Sf],
                                         sf_linear_ ? py::object(py::int_(ptr[SfLinear])) : py::none(),
                                         py::borrow(stream));
        auto result     = py::steal<py::object>(PyObject_CallObject(launch.fn.ptr(), args.ptr()));
        if (!result) throw py::python_error();
        ++native_launches_;
        return py::none();
    }

    int64_t
    native_launches() const {
        return native_launches_;
    }

    size_t
    recorded() const {
        return launches_.size();
    }

   private:
    // A host FP32 scalar the launch reads, checked as the Python execute checks epsilon. A binding that names no device
    // (a bare address, a buffer without device metadata) is left to the Python execute, which asks the runtime.
    static bool
    host_scalar(const NativeOperandView &v,
                const std::tuple<int64_t, int64_t, int64_t> &spec,
                const std::unordered_set<int64_t> &described,
                float *value) {
        const auto [slot, code, bits] = spec;
        if (!v.filled || !v.pointer) return false;
        if (v.device_type != kDLCPU) return false;
        if (v.observed_bytes >= 0 && v.observed_bytes < 4) return false;
        if (!described.count(slot) && (v.dtype.code != code || v.dtype.bits != bits)) return false;
        std::memcpy(value, reinterpret_cast<const void *>(v.pointer), sizeof(float));
        return true;
    }

    // The geometry of ``slots`` (sorted): each slot, its rank, shape and strides, as the read pack holds them after the
    // overrides. The other row operands keep their declared rows, so these alone decide the launch.
    static std::vector<int64_t>
    key_of(py::handle pack, const std::vector<int64_t> &slots) {
        std::vector<int64_t> key;
        if (slots.empty()) return key;
        const auto views = read_native_operand_views(pack, slots);
        for (size_t i = 0; i < slots.size(); ++i) {
            key.push_back(slots[i]);
            key.push_back(static_cast<int64_t>(views[i].shape.size()));
            key.insert(key.end(), views[i].shape.begin(), views[i].shape.end());
            key.push_back(static_cast<int64_t>(views[i].stride.size()));
            key.insert(key.end(), views[i].stride.begin(), views[i].stride.end());
        }
        return key;
    }

    int64_t device_;
    std::array<int64_t, NumRoles> slots_{};
    std::array<int64_t, NumRoles> aligns_{};
    std::array<std::pair<int64_t, int64_t>, NumRoles> dtypes_{};
    std::tuple<int64_t, int64_t, int64_t> eps_;
    std::tuple<int64_t, int64_t, int64_t> one_;
    bool one_default_;
    std::vector<std::pair<int64_t, int64_t>> disjoint_;
    std::vector<std::tuple<int64_t, int64_t, bool>> in_place_;
    std::unordered_map<int64_t, int64_t> slot_of_uid_;
    bool y_stored_;
    bool sf_linear_;
    int64_t max_launches_;
    std::vector<int64_t> indices_;
    std::unordered_map<std::vector<int64_t>, Launch, KeyHash> launches_;
    int64_t native_launches_ = 0;
};

}  // namespace

void
init_norm_bi_binding(py::module_ &m) {
    py::class_<BatchInvariantRmsNormBinder>(m, "_BatchInvariantRmsNormBinder")
        .def(py::init<int64_t,
                      std::vector<int64_t>,
                      std::vector<int64_t>,
                      std::vector<std::pair<int64_t, int64_t>>,
                      std::tuple<int64_t, int64_t, int64_t>,
                      std::tuple<int64_t, int64_t, int64_t>,
                      bool,
                      std::vector<std::pair<int64_t, int64_t>>,
                      std::vector<std::tuple<int64_t, int64_t, bool>>,
                      const py::dict &,
                      bool,
                      bool,
                      int64_t>(),
             py::arg("device"),
             py::arg("slots"),
             py::arg("aligns"),
             py::arg("dtypes"),
             py::arg("eps"),
             py::arg("one"),
             py::arg("one_default"),
             py::arg("disjoint"),
             py::arg("in_place"),
             py::arg("slot_of_uid"),
             py::arg("y_stored"),
             py::arg("sf_linear"),
             py::arg("max_launches"))
        .def("remember",
             &BatchInvariantRmsNormBinder::remember,
             py::arg("pack"),
             py::arg("overridden"),
             py::arg("fn"),
             py::arg("bytes"),
             py::arg("geometry"),
             py::arg("same_rows"))
        .def("execute_ordered",
             &BatchInvariantRmsNormBinder::execute_ordered,
             py::arg("schema"),
             py::arg("buffers"),
             py::arg("tensor_uids"),
             py::arg("auto_bindings"),
             py::arg("workspace").none(),
             py::arg("override_uids").none(),
             py::arg("override_shapes").none(),
             py::arg("override_strides").none(),
             py::arg("stream").none())
        .def_prop_ro("native_launches", &BatchInvariantRmsNormBinder::native_launches)
        .def_prop_ro("recorded", &BatchInvariantRmsNormBinder::recorded);
}

}  // namespace python_bindings
}  // namespace cudnn_frontend
