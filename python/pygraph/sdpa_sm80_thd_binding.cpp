// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The standalone packed SM80 ABI shares one native binder across all flavors.
#include "sdpa_fixed_binding.h"
#include <array>

namespace py = nanobind;
namespace cudnn_frontend {
namespace python_bindings {
namespace {
class SdpaSm80ThdBinder : private FixedSdpaOperands {
    py::object fn_, owner_;
    int64_t h_, h_kv_, d_qk_, d_v_, n_seq_;
    bool has_sink_;

    Operand
    operand(const std::string &name, const std::string &dtype, int64_t alignment) const {
        Operand op;
        op.name      = name;
        op.dtype     = dtype;
        op.enabled   = true;
        op.alignment = alignment;
        if (dtype == "bfloat16") {
            op.code = kDLBfloat;
            op.bits = 16;
        } else if (dtype == "float16" || dtype == "float32") {
            op.code = kDLFloat;
            op.bits = dtype == "float16" ? 16 : 32;
        } else if (dtype == "int32" || dtype == "int64") {
            op.code = kDLInt;
            op.bits = dtype == "int32" ? 32 : 64;
        } else {
            invalid("unsupported packed operand dtype " + dtype);
        }
        return op;
    }

    std::vector<int64_t>
    strides(const NativeOperandView &f) const {
        if (!f.stride.empty()) {
            if (f.stride.size() != f.shape.size()) invalid("shape and stride ranks differ");
            return {f.stride.begin(), f.stride.end()};
        }
        std::vector<int64_t> result(f.shape.size(), 1);
        for (size_t i = result.size(); i > 1; --i) result[i - 2] = multiply(result[i - 1], f.shape[i - 1]);
        return result;
    }

    void
    storage(const Operand &op, const NativeOperandView &f, const std::vector<int64_t> &stride) const {
        if (!f.filled) invalid(op.name + " is required");
        if (f.device_type != kDLCUDA || f.device_id != device_)
            invalid(op.name + " must be on the compiled CUDA device");
        if (f.dtype.code != op.code || f.dtype.bits != op.bits || f.dtype.lanes != 1)
            invalid(op.name + " dtype differs from the compiled host");
        bool empty   = false;
        int64_t span = 1;
        for (size_t i = 0; i < f.shape.size(); ++i) {
            if (f.shape[i] < 0 || stride[i] < 0) invalid(op.name + " requires nonnegative extents and strides");
            empty = empty || f.shape[i] == 0;
        }
        if (!empty) {
            for (size_t i = 0; i < f.shape.size(); ++i) {
                const auto term = multiply(f.shape[i] - 1, stride[i]);
                if (span > std::numeric_limits<int64_t>::max() - term)
                    invalid(op.name + " storage span must fit in int64");
                span += term;
            }
        }
        const auto bytes = multiply(empty ? 0 : span, op.bits / 8);
        if (f.pointer < 0 || (bytes && !f.pointer) || f.pointer % op.alignment)
            invalid(op.name + " has an invalid or misaligned address");
        if (f.pointer) end(f.pointer, bytes);
        if (f.observed_bytes >= 0 && f.observed_bytes < bytes)
            invalid(op.name + " backing storage is too small for its strides");
    }

   public:
    explicit SdpaSm80ThdBinder(const py::object &spec)
        : FixedSdpaOperands("sdpa_fwd_sm80_thd", py::cast<int64_t>(spec.attr("device_index"))),
          fn_(spec.attr("fn")),
          owner_(spec.attr("artifact")),
          n_seq_(py::cast<int64_t>(spec.attr("n_seq"))),
          has_sink_(py::cast<bool>(spec.attr("has_sink"))) {
        const auto heads = py::cast<std::array<int64_t, 2>>(spec.attr("heads"));
        const auto dims  = py::cast<std::array<int64_t, 2>>(spec.attr("dimensions"));
        h_               = heads[0];
        h_kv_            = heads[1];
        d_qk_            = dims[0];
        d_v_             = dims[1];
        if (h_ <= 0 || h_kv_ <= 0 || h_ % h_kv_ || d_qk_ <= 0 || d_v_ <= 0 || n_seq_ <= 0 ||
            n_seq_ == std::numeric_limits<int64_t>::max())
            invalid("invalid immutable packed geometry");
        const auto dtype = py::cast<std::string>(spec.attr("dtype"));
        if (dtype != "float16" && dtype != "bfloat16") invalid("packed input requires half dtype");
        for (const auto &name : {"q", "k", "v", "o"}) operands_.push_back(operand(name, dtype, 16));
        operands_.push_back(operand("stats", "float32", 4));
        const auto prefixes = py::cast<std::array<std::string, 2>>(spec.attr("prefix_dtypes"));
        for (size_t i = 0; i < 2; ++i) {
            if (prefixes[i] != "int32" && prefixes[i] != "int64") invalid("prefix dtype requires int32 or int64");
            operands_.push_back(operand(i == 0 ? "cu_q" : "cu_k", prefixes[i], prefixes[i] == "int32" ? 4 : 8));
        }
        const auto sink = py::cast<std::string>(spec.attr("sink_dtype"));
        if (sink != "float16" && sink != "bfloat16" && sink != "float32") invalid("invalid sink dtype");
        operands_.push_back(operand("sink", sink, sink == "float32" ? 4 : 2));
    }

    py::tuple
    bind(py::handle pack, int64_t max_sq, double scale, int64_t right_bound, int64_t stream) const {
        if (max_sq <= 0 || right_bound < 0 || right_bound > INT32_MAX) invalid("invalid query bound or right window");
        if (scale == 0.0) {
            PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
            throw py::python_error();
        }
        const auto facts = read_native_operand_views(pack, {0, 1, 2, 3, 4, 5, 6, 7});
        std::array<std::vector<int64_t>, 8> stride;
        for (size_t i = 0; i < 8; ++i) {
            if (i == 7 && !has_sink_) {
                if (facts[i].filled) invalid("sink was not compiled into this specialization");
                continue;
            }
            const auto &f   = facts[i];
            const auto rank = i < 4 ? 4 : i == 4 ? 3 : 1;
            if (!f.filled || f.shape.size() != static_cast<size_t>(rank))
                invalid(operands_[i].name + " has an invalid packed rank");
            stride[i] = strides(f);
            storage(operands_[i], f, stride[i]);
            if (i < 4) {
                const auto heads = i == 0 || i == 3 ? h_ : h_kv_;
                const auto dim   = i < 2 ? d_qk_ : d_v_;
                if (f.shape[0] != 1 || f.shape[2] != heads || f.shape[3] != dim || stride[i][3] != 1)
                    invalid(operands_[i].name + " must match the compiled [1,T,H,D] geometry");
                for (size_t axis : {1, 2})
                    if (f.shape[axis] > 1 && stride[i][axis] % 8)
                        invalid(operands_[i].name + " requires 16-byte aligned rows and heads");
            } else if (i >= 5 && f.shape[0] != (i == 7 ? h_ : n_seq_ + 1)) {
                invalid(operands_[i].name + " has an incorrect element count");
            }
        }
        const auto tq = facts[0].shape[1], tkv = facts[1].shape[1];
        if (facts[2].shape[1] != tkv || facts[3].shape[1] != tq) invalid("packed token capacities must agree");
        if (facts[4].shape[0] != 1 || facts[4].shape[1] != h_ || facts[4].shape[2] != tq)
            invalid("Stats must be [1,Hq,Tq]");
        // The wrapper owns compact output allocations; their layouts are fixed
        // by this ABI even when an input is strided or has an empty capacity.
        const auto row = multiply(h_, d_v_);
        if ((tq > 1 && stride[3][1] != row) || (h_ > 1 && stride[3][2] != d_v_) ||
            (tq > 0 && h_ > 1 && stride[4][1] != tq) || (tq > 1 && stride[4][2] != 1))
            invalid("packed O and Stats must have their compact output layouts");
        py::list frame;
        for (size_t i = 0; i < 8; ++i)
            frame.append(i == 7 && !has_sink_ ? py::none() : py::object(py::int_(facts[i].pointer)));
        frame.append(py::int_(tq));
        frame.append(py::int_(tkv));
        frame.append(py::int_(max_sq));
        for (size_t i = 0; i < 3; ++i) {
            frame.append(py::int_(stride[i][1]));
            frame.append(py::int_(stride[i][2]));
        }
        frame.append(py::float_(scale * 1.4426950408889634));
        frame.append(py::float_(1.0 / scale));
        frame.append(py::int_(right_bound));
        frame.append(py::make_tuple(stride[5][0], stride[6][0], has_sink_ ? stride[7][0] : 1));
        frame.append(py::int_(stream));
        return py::tuple(frame);
    }

    void
    execute(py::handle pack, int64_t max_sq, double scale, int64_t right_bound, int64_t stream) const {
        const auto frame = bind(pack, max_sq, scale, right_bound, stream);
        auto result      = py::steal<py::object>(PyObject_CallObject(fn_.ptr(), frame.ptr()));
        if (!result) throw py::python_error();
    }
};

// The graph's SM80 THD plan: fixed declarations from build, observed storage per call.
// Role order: q k v o stats q_lens kv_lens sink block_table block_table_v ragged_q ragged_k ragged_v ragged_o
// ragged_stats. Every refusal of the Python adapter on the graph path is applied here, before any launch.
class SdpaSm80GraphThdBinder : private FixedSdpaOperands {
    static constexpr size_t kRoles = 15;
    enum Role : size_t { Q, K, V, O, STATS, QLENS, KVLENS, SINK, BT, BTV, RQ, RK, RV, RO, RSTATS };
    struct Slot {
        bool enabled = false, exact = false, capacity = false;
        uint8_t code = 0, bits = 0;
        int64_t alignment = 1, required = 0, row_span = 0, token_stride = 1;
        std::string name, dtype;
    };
    std::array<Slot, kRoles> slots_;
    py::object fn_, owner_;
    bool paged_, has_split_;
    int64_t h_, t_q_bound_, t_kv_bound_, s_q_max_, cu_q_offset_, cu_kv_offset_, partials_offset_;
    std::array<int64_t, 6> strides_;
    double scale_log2_, inv_scale_;
    int64_t right_bound_, sink_stride_, workspace_bytes_;
    // Stats: raw storage bound through the declared (head, token) strides, then the kernel's (head, token) pitches.
    int64_t lse_hs_ = 0, lse_ts_ = 0, lse_head_pitch_ = 0, lse_token_pitch_ = 0;

    static void
    dtype_code(Slot &slot) {
        if (slot.dtype == "bfloat16") {
            slot.code = kDLBfloat;
            slot.bits = 16;
        } else if (slot.dtype == "float16" || slot.dtype == "float32") {
            slot.code = kDLFloat;
            slot.bits = slot.dtype == "float16" ? 16 : 32;
        } else if (slot.dtype == "int32" || slot.dtype == "int64") {
            slot.code = kDLInt;
            slot.bits = slot.dtype == "int32" ? 32 : 64;
        } else {
            throw py::value_error(("sdpa_fwd_sm80_thd: unsupported operand dtype " + slot.dtype).c_str());
        }
    }

    static int64_t
    elements(const NativeOperandView &f, const Slot &slot) {
        return f.observed_bytes < 0 ? -1 : f.observed_bytes / (slot.bits / 8);
    }

    // Presence, device, dtype and address of one operand; false when the plan has none and none was bound.
    bool
    check(const Slot &slot, const NativeOperandView &f) const {
        if (!slot.enabled) {
            if (f.filled) invalid(slot.name + " was not compiled into this plan");
            return false;
        }
        if (!f.filled) invalid(slot.name + " is required by this plan");
        if (!((f.device_type == kDLCUDA && f.device_id == device_) || (f.device_type == -1 && f.device_id == -1)))
            invalid(slot.name + " must be on CUDA device " + std::to_string(device_));
        if (f.dtype.bits && (f.dtype.code != slot.code || f.dtype.bits != slot.bits || f.dtype.lanes != 1))
            invalid(slot.name + " must be " + slot.dtype);
        if (f.pointer < 0 || f.pointer % slot.alignment)
            invalid(slot.name + " base address must be " + std::to_string(slot.alignment) + "-byte aligned");
        const auto span = elements(f, slot);
        if (slot.capacity) return true;
        if (slot.exact) {
            if (f.observed_contiguous == 0 || (f.observed_numel >= 0 && f.observed_numel != slot.required) ||
                (span >= 0 && span != slot.required)) {
                std::string detail;
                if (f.observed_contiguous == 0) {
                    detail = "non-contiguous view";
                    if (f.observed_numel >= 0) detail += ", got " + std::to_string(f.observed_numel) + " elements";
                } else if (f.observed_numel >= 0 && f.observed_numel != slot.required) {
                    detail = "got " + std::to_string(f.observed_numel) + " elements";
                } else {
                    detail = "got " + std::to_string(span) + "-element span";
                }
                invalid(slot.name + " must be a contiguous " + std::to_string(slot.required) + "-element buffer (" +
                        detail + ")");
            }
        } else if (span >= 0 && span < slot.required) {
            invalid(slot.name + " storage is smaller than its declared span");
        }
        // An operand nothing is read from (empty Stats) may be a null address.
        if (slot.required) {
            if (!f.pointer) invalid(slot.name + " has a null address");
            end(f.pointer, multiply(slot.required, slot.bits / 8));
        }
        return true;
    }

    // Packed token capacity: the largest token whose row ends inside the observed span.
    int64_t
    capacity(const Slot &slot, const NativeOperandView &f) const {
        const auto span = elements(f, slot);
        if (span < 0) invalid(slot.name + " was passed as a bare address; a packed operand needs a sized buffer");
        return span < slot.row_span ? 0 : 1 + (span - slot.row_span) / slot.token_stride;
    }

   public:
    explicit SdpaSm80GraphThdBinder(const py::object &spec)
        : FixedSdpaOperands(py::cast<std::string>(spec.attr("name")), py::cast<int64_t>(spec.attr("device_index"))),
          fn_(spec.attr("fn")),
          owner_(spec.attr("artifact")),
          paged_(py::cast<bool>(spec.attr("paged"))),
          has_split_(py::cast<int64_t>(spec.attr("partials_offset")) >= 0),
          h_(py::cast<int64_t>(spec.attr("h"))),
          t_q_bound_(py::cast<int64_t>(spec.attr("t_q_bound"))),
          t_kv_bound_(py::cast<int64_t>(spec.attr("t_kv_bound"))),
          s_q_max_(py::cast<int64_t>(spec.attr("s_q_max"))),
          cu_q_offset_(py::cast<int64_t>(spec.attr("cu_q_offset"))),
          cu_kv_offset_(py::cast<int64_t>(spec.attr("cu_kv_offset"))),
          partials_offset_(py::cast<int64_t>(spec.attr("partials_offset"))),
          strides_(py::cast<std::array<int64_t, 6>>(spec.attr("strides"))),
          scale_log2_(py::cast<double>(spec.attr("scale_log2"))),
          inv_scale_(py::cast<double>(spec.attr("inv_scale"))),
          right_bound_(py::cast<int64_t>(spec.attr("right_bound"))),
          sink_stride_(py::cast<int64_t>(spec.attr("sink_stride"))),
          workspace_bytes_(py::cast<int64_t>(spec.attr("workspace_bytes"))) {
        const auto roles = py::cast<py::tuple>(spec.attr("roles"));
        if (roles.size() != kRoles) invalid("invalid THD role declarations");
        for (size_t i = 0; i < kRoles; ++i) {
            auto &slot = slots_[i];
            if (roles[i].is_none()) {
                slot.name = "operand " + std::to_string(i);
                continue;
            }
            slot.enabled   = true;
            slot.name      = py::cast<std::string>(roles[i].attr("name"));
            slot.dtype     = py::cast<std::string>(roles[i].attr("dtype"));
            slot.alignment = py::cast<int64_t>(roles[i].attr("alignment"));
            slot.required  = py::cast<int64_t>(roles[i].attr("required"));
            slot.exact     = py::cast<bool>(roles[i].attr("exact"));
            const auto cap = roles[i].attr("capacity");
            if (!cap.is_none()) {
                const auto pair   = py::cast<std::array<int64_t, 2>>(cap);
                slot.capacity     = true;
                slot.row_span     = pair[0];
                slot.token_stride = pair[1];
                if (slot.token_stride <= 0) invalid("invalid packed token stride");
            }
            if (slot.alignment <= 0) invalid("invalid operand alignment");
            dtype_code(slot);
        }
        const auto lse = spec.attr("lse");
        if (!lse.is_none()) {
            const auto v     = py::cast<std::array<int64_t, 4>>(lse);
            lse_hs_          = v[0];
            lse_ts_          = v[1];
            lse_head_pitch_  = v[2];
            lse_token_pitch_ = v[3];
        }
    }

    py::tuple
    bind(const py::handle &pack, const std::vector<int64_t> &indices, int64_t workspace, int64_t stream) const {
        if (indices.size() != kRoles) invalid("incorrect native THD role indices");
        const auto f = read_native_operand_views(pack, indices);
        // Same order as the adapter: sink, lengths, Stats presence, then the packed capacities.
        check(slots_[SINK], f[SINK]);
        if (!slots_[QLENS].enabled || !f[QLENS].filled || !slots_[KVLENS].enabled || !f[KVLENS].filled)
            invalid("SM80 THD requires Q and KV lengths");
        check(slots_[QLENS], f[QLENS]);
        check(slots_[KVLENS], f[KVLENS]);
        for (size_t r : {RQ, RK, RV, RO, RSTATS}) check(slots_[r], f[r]);
        if (slots_[STATS].enabled != f[STATS].filled) invalid("SM80 THD Stats presence must match the compiled plan");
        check(slots_[Q], f[Q]);
        check(slots_[O], f[O]);
        const int64_t o_cap = capacity(slots_[O], f[O]);
        int64_t t_q         = std::min(capacity(slots_[Q], f[Q]), o_cap);
        check(slots_[K], f[K]);
        check(slots_[V], f[V]);
        int64_t t_kv = t_kv_bound_;
        if (paged_) {
            check(slots_[BT], f[BT]);
            check(slots_[BTV], f[BTV]);
        } else {
            t_kv = std::min({t_kv, capacity(slots_[K], f[K]), capacity(slots_[V], f[V])});
        }
        t_q               = std::min(t_q, t_q_bound_);
        int64_t stats_cap = 0;
        if (slots_[STATS].enabled) {
            check(slots_[STATS], f[STATS]);
            const auto span = elements(f[STATS], slots_[STATS]);
            // The split combine bounds every Stats row by the observed capacity: a bare address would leave Stats
            // unwritten.
            if (span < 0) invalid("Stats was passed as a bare address; a packed Stats needs a sized buffer");
            const auto required = t_q == 0 ? 0 : multiply(h_ - 1, lse_hs_) + multiply(t_q - 1, lse_ts_) + 1;
            if (span >= 0 && span < required)
                invalid("SM80 THD Stats storage capacity " + std::to_string(span) +
                        " is smaller than the declared span " + std::to_string(required));
            const auto heads = multiply(h_ - 1, lse_head_pitch_);
            if (lse_token_pitch_ > 0 && span > heads) stats_cap = 1 + (span - 1 - heads) / lse_token_pitch_;
        }
        if (!workspace || workspace % 16) invalid("workspace must be non-null and 16-byte aligned");
        const auto ptr = [&](size_t r) { return f[r].filled ? py::object(py::int_(f[r].pointer)) : py::none(); };
        constexpr int64_t i32_max = 0x7FFFFFFF;
        py::list frame;
        for (size_t r : {Q, K, V, O, STATS}) frame.append(ptr(r));
        frame.append(py::int_(workspace + cu_q_offset_));
        frame.append(py::int_(workspace + cu_kv_offset_));
        frame.append(ptr(SINK));
        frame.append(py::int_(t_q));
        frame.append(py::int_(t_kv));
        frame.append(py::int_(s_q_max_));
        for (auto stride : strides_) frame.append(py::int_(stride));
        frame.append(py::float_(scale_log2_));
        frame.append(py::float_(inv_scale_));
        frame.append(py::int_(right_bound_));
        frame.append(py::make_tuple(1, 1, sink_stride_));
        frame.append(py::int_(stream));
        frame.append(paged_ ? ptr(BT) : py::none());
        frame.append(paged_ ? ptr(BTV) : py::none());
        for (size_t r : {RQ, RK, RV, RO, RSTATS}) frame.append(ptr(r));
        frame.append(has_split_ ? py::object(py::int_(workspace + partials_offset_)) : py::none());
        frame.append(py::make_tuple(std::min(o_cap, i32_max), std::min(stats_cap, i32_max)));
        frame.append(py::int_(workspace));
        frame.append(ptr(QLENS));
        frame.append(ptr(KVLENS));
        return py::tuple(frame);
    }

    void
    execute(const py::handle &pack, const std::vector<int64_t> &indices, int64_t workspace, int64_t stream) const {
        const auto frame = bind(pack, indices, workspace, stream);
        auto result      = py::steal<py::object>(PyObject_CallObject(fn_.ptr(), frame.ptr()));
        if (!result) throw py::python_error();
    }

    int64_t
    ordered_workspace_bytes() const {
        return workspace_bytes_;
    }

    // The graph's ordered execute without the Python normalizer. Overrides and producers the shared reader cannot
    // finish go back to Python, whose prepared launch binds or refuses them with this same binder.
    py::object
    execute_ordered(py::handle schema,
                    py::handle buffers,
                    py::handle tensor_uids,
                    const py::dict &auto_bindings,
                    py::handle workspace,
                    py::handle override_uids,
                    py::handle override_shapes,
                    py::handle override_strides,
                    const std::vector<int64_t> &indices,
                    py::object stream) const {
        DLDevice workspace_device{};
        auto read = read_ordered_binding(schema,
                                         buffers,
                                         tensor_uids,
                                         auto_bindings,
                                         workspace,
                                         override_uids,
                                         override_shapes,
                                         override_strides,
                                         &workspace_device);
        if (!override_uids.is_none() || !override_shapes.is_none() || !override_strides.is_none() ||
            !py::cast<py::list>(read[1]).empty() || read[2].is_none())
            return read;
        const auto extent = py::cast<py::tuple>(read[2]);
        const int64_t ptr = py::cast<int64_t>(extent[0]);
        if (workspace_bytes_) {
            if (!ptr)
                invalid("requires a " + std::to_string(workspace_bytes_) +
                        "-byte workspace but execute() received none; allocate graph.get_workspace_size() bytes");
            const int64_t bytes = py::cast<int64_t>(extent[1]);
            if (bytes < workspace_bytes_)
                invalid("needs a " + std::to_string(workspace_bytes_) + "-byte workspace, got " +
                        std::to_string(bytes) + " bytes (size it with graph.get_workspace_size())");
            if (workspace_device.device_type != kDLCUDA || workspace_device.device_id != device_)
                invalid("workspace must be on CUDA device " + std::to_string(device_));
        }
        execute(read[0], indices, ptr, stream.is_none() ? 0 : py::cast<int64_t>(py::int_(stream)));
        return py::none();
    }
};
}  // namespace

void
init_sdpa_sm80_thd_binding(py::module_ &m) {
    py::class_<SdpaSm80ThdBinder>(m, "_SdpaSm80ThdBinder")
        .def(py::init<const py::object &>())
        .def("bind", &SdpaSm80ThdBinder::bind)
        .def("execute", &SdpaSm80ThdBinder::execute);
    py::class_<SdpaSm80GraphThdBinder>(m, "_SdpaSm80GraphThdBinder")
        .def(py::init<const py::object &>())
        .def("bind", &SdpaSm80GraphThdBinder::bind)
        .def("execute", &SdpaSm80GraphThdBinder::execute)
        .def_prop_ro("ordered_workspace_bytes", &SdpaSm80GraphThdBinder::ordered_workspace_bytes)
        .def("execute_ordered",
             &SdpaSm80GraphThdBinder::execute_ordered,
             py::arg("schema"),
             py::arg("buffers"),
             py::arg("tensor_uids"),
             py::arg("auto_bindings"),
             py::arg("workspace").none(),
             py::arg("override_uids").none(),
             py::arg("override_shapes").none(),
             py::arg("override_strides").none(),
             py::arg("indices"),
             py::arg("stream").none());
}
}  // namespace python_bindings
}  // namespace cudnn_frontend
