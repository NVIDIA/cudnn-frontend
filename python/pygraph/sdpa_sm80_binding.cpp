// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// SM80 fixed forward contracts share native storage checks with half backward.
#include <array>
#include <cmath>

#include "sdpa_fixed_binding.h"

namespace py = nanobind;
namespace cudnn_frontend {
namespace python_bindings {
namespace {
class SdpaSm80FwdBinder : private FixedSdpaOperands {
    struct Carrier {
        int64_t numel   = 0;
        bool contiguous = false;
        std::vector<int64_t> shape, strides;
    };
    py::object fn_, owner_;
    std::vector<Carrier> carriers_;
    double scale_;
    // FP8 K/V plans take descale_v (o_scale) after the natural scale.
    bool o_scale_slot_;
    // Dense shape overrides: Q/K/V/O/Stats bind their live extents and strides, each within the declaration.
    bool bounded_;
    bool natural_bias_scale_;
    // The bias batch extent is part of the declaration; otherwise a declared batch of one reads the first plane.
    bool exact_bias_batch_;

    int64_t
    numel(std::span<const int64_t> shape) const {
        int64_t result = 1;
        for (auto n : shape) result = multiply(result, n);
        return result;
    }
    bool
    contiguous(const NativeOperandView &f) const {
        if (f.stride.empty()) return true;
        int64_t step = 1;
        for (size_t i = f.shape.size(); i > 0; --i) {
            if (f.shape[i - 1] != 1 && f.stride[i - 1] != step) return false;
            step = multiply(step, f.shape[i - 1]);
        }
        return true;
    }

    // Whether a bias view has the declared [B,H,SQ,SKV] extents, and strides wherever an axis has more than one
    // element. Axes are compared by position: an extent of one is a broadcast, so [H,1] and [1,SQ] planes differ even
    // when H == SQ.
    bool
    bias_matches(const NativeOperandView &f, const Carrier &carrier, bool exact_batch) const {
        if (f.shape.size() < 4 || (!f.stride.empty() && f.stride.size() != f.shape.size())) return false;
        int64_t compact = 1;
        for (size_t i = f.shape.size(); i > 0; --i) {
            const auto axis   = i - 1;
            const auto extent = f.shape[axis], stride = f.stride.empty() ? compact : f.stride[axis];
            compact = multiply(compact, extent);
            if (axis >= 4) {
                if (extent != 1) return false;
            } else if (axis == 0 && !exact_batch && carrier.shape[0] == 1) {
                if (extent < 1) return false;
            } else if (extent != carrier.shape[axis] || (extent > 1 && stride != carrier.strides[axis])) {
                return false;
            }
        }
        return true;
    }

    struct Live {
        std::vector<int64_t> shape, strides;
    };

    // Device, dtype, base alignment and backing storage of a bounded operand at its live geometry. Q/K/V/O are
    // (B, H, S, D) with a unit D stride; Stats is (B, H, S[, 1]). Outputs must not overlap themselves.
    Live
    live_operand(size_t i, const NativeOperandView &f) const {
        const auto &op = operands_[i];
        if (!op.enabled) invalid(op.name + " was not compiled into this specialization");
        if (!f.filled) invalid(op.name + " is required by this specialization");
        if (!((f.device_type == kDLCUDA && f.device_id == device_) || (f.device_type == -1 && f.device_id == -1)))
            invalid(op.name + " must be on CUDA device " + std::to_string(device_));
        if (f.dtype.bits && (f.dtype.code != op.code || f.dtype.bits != op.bits || f.dtype.lanes != 1))
            invalid(op.name + " must be " + op.dtype);
        if (f.pointer <= 0 || f.pointer % op.alignment)
            invalid(op.name + " base address must be " + std::to_string(op.alignment) + "-byte aligned");
        const auto &carrier = carriers_[i];
        Live live;
        live.shape.assign(f.shape.begin(), f.shape.end());
        live.strides.assign(f.stride.begin(), f.stride.end());
        if (live.shape.empty()) {
            live.shape   = carrier.shape;
            live.strides = carrier.strides;
        }
        if (live.strides.empty()) {
            live.strides.resize(live.shape.size());
            int64_t step = 1;
            for (size_t j = live.shape.size(); j > 0; --j) {
                live.strides[j - 1] = step;
                step                = multiply(step, live.shape[j - 1]);
            }
        }
        const bool stats = op.name == "stats";
        if (stats && live.shape.size() == 4 && live.shape[3] == 1) {
            live.shape.pop_back();
            live.strides.pop_back();
        }
        const size_t rank = stats ? 3 : 4;
        if (live.shape.size() != rank || live.strides.size() != rank)
            invalid(op.name + " must be rank " + std::to_string(rank) + " under shape overrides");
        if (live.shape[1] != carrier.shape[1] || (!stats && live.shape[3] != carrier.shape[3]))
            invalid(op.name + " must keep the declared head count" + (stats ? "" : " and head dim"));
        if (live.shape[0] < 1 || live.shape[0] > carrier.shape[0] || live.shape[2] < 1 ||
            live.shape[2] > carrier.shape[2])
            invalid(op.name + " live batch and sequence length must be positive and at most the declaration");
        const int64_t vector = stats ? 1 : 128 / op.bits;
        if (!stats && live.strides[3] != 1) invalid(op.name + " must have a unit head-dim stride");
        for (size_t j = 0; j + (stats ? 0 : 1) < rank; ++j)
            if (live.strides[j] < 0 || live.strides[j] % vector)
                invalid(op.name + " strides must be nonnegative multiples of " + std::to_string(vector) + " elements");
        int64_t span = 1;
        for (size_t j = 0; j < rank; ++j) span = span + multiply(live.shape[j] - 1, live.strides[j]);
        const int64_t bytes = multiply(span, op.bits / 8);
        if (f.observed_bytes >= 0 && f.observed_bytes < bytes)
            invalid(op.name + " backing storage is too small for its live extent");
        end(f.pointer, bytes);
        if (op.name == "o" || stats) {
            std::vector<std::pair<int64_t, int64_t>> axes;
            for (size_t j = 0; j < rank; ++j)
                if (live.shape[j] > 1) axes.emplace_back(live.strides[j], live.shape[j]);
            std::sort(axes.begin(), axes.end());
            int64_t reach = 1;
            for (const auto &[stride, extent] : axes) {
                if (stride < reach) invalid(op.name + " must not overlap itself");
                reach = reach + multiply(extent - 1, stride);
            }
        }
        return live;
    }

    void
    append_scales(py::list &frame, const py::object &scale, const py::object &o_scale) const {
        const double current_scale = scale.is_none() ? scale_ : py::cast<double>(scale);
        // The kernel folds the scale's sign into the scores at compile time (score_sign) and runs at |scale|, or 1 for
        // 0: its base-2 scale, then the one a bias plan reads, in the units its launch spec declares.
        if ((current_scale > 0) != (scale_ > 0) || (current_scale < 0) != (scale_ < 0))
            throw py::value_error("sdpa_fwd_sm80: attn_scale sign must match the compiled plan's");
        const double kernel_scale = current_scale == 0.0 ? 1.0 : std::fabs(current_scale);
        frame.append(py::float_(kernel_scale * 1.4426950408889634));
        frame.append(py::float_(natural_bias_scale_ ? kernel_scale : 1.0 / kernel_scale));
        if (o_scale_slot_) frame.append(py::float_(o_scale.is_none() ? 1.0 : py::cast<double>(o_scale)));
    }

    py::tuple
    bind_bounded(const std::vector<NativeOperandView> &facts, int64_t stream, const py::object &scale) const {
        std::array<Live, 4> io;
        for (size_t i = 0; i < 4; ++i) io[i] = live_operand(i, facts[i]);
        const auto &q = io[0].shape, &k = io[1].shape, &v = io[2].shape, &o = io[3].shape;
        if (k[0] != q[0] || v[0] != q[0] || o[0] != q[0]) invalid("q, k, v and o must share the live batch");
        if (v[2] != k[2]) invalid("k and v must share the live sequence length");
        if (o[2] != q[2]) invalid("o must match the live query length");
        py::list frame;
        for (size_t i = 0; i < 4; ++i) frame.append(py::int_(facts[i].pointer));
        Live stats;
        if (operands_[4].enabled) {
            stats = live_operand(4, facts[4]);
            if (stats.shape[0] != q[0] || stats.shape[2] != q[2])
                invalid("Stats must match the live batch and query length");
            frame.append(py::int_(facts[4].pointer));
        } else {
            validate(operands_[4], facts[4], operands_[4].name);
            frame.append(py::none());
            stats.strides = {0, 0, 0};
        }
        for (size_t i = 5; i < operands_.size(); ++i)
            if (validate(operands_[i], facts[i], operands_[i].name))
                invalid(operands_[i].name + " is not served under shape overrides");
        frame.append(py::int_(q[0]));
        frame.append(py::int_(q[2]));
        frame.append(py::int_(k[2]));
        for (const auto &live : io)
            for (size_t j : {size_t(0), size_t(2), size_t(1)}) frame.append(py::int_(live.strides[j]));
        for (size_t j = 0; j < 3; ++j) frame.append(py::int_(stats.strides[j]));
        append_scales(frame, scale, py::none());
        frame.append(py::int_(stream));
        return py::tuple(frame);
    }

   public:
    explicit SdpaSm80FwdBinder(const py::object &spec)
        : FixedSdpaOperands("sdpa_fwd_sm80", py::cast<int64_t>(spec.attr("device_index"))),
          fn_(spec.attr("fn")),
          owner_(spec.attr("artifact")),
          scale_(py::cast<double>(spec.attr("scale"))),
          o_scale_slot_(py::hasattr(spec, "kv_fp8") && py::cast<bool>(spec.attr("kv_fp8"))),
          bounded_(py::hasattr(spec, "bounded") && py::cast<bool>(spec.attr("bounded"))),
          // An unmarked spec comes from Python whose bias kernels fold 1 / |scale| into the bias.
          natural_bias_scale_(py::hasattr(spec, "natural_bias_scale") &&
                              py::cast<bool>(spec.attr("natural_bias_scale"))),
          exact_bias_batch_(py::hasattr(spec, "exact_bias_batch") && py::cast<bool>(spec.attr("exact_bias_batch"))) {
        const auto ops = py::cast<py::tuple>(spec.attr("operands"));
        std::vector<std::string> roles{"q", "k", "v", "o", "stats", "seq_kv", "seq_q", "sink", "bias"};
        if (ops.size() == 11) {
            roles.push_back("paged_k");
            roles.push_back("paged_v");
        } else if (ops.size() == 10) {
            roles.push_back("rope");
        } else if (ops.size() != 9) {
            invalid("invalid native forward operand declarations");
        }
        for (size_t i = 0; i < ops.size(); ++i) {
            Carrier carrier;
            py::object declared = py::none();
            if (!ops[i].is_none()) {
                auto shape         = py::cast<std::vector<int64_t>>(ops[i].attr("shape"));
                auto strides       = py::cast<std::vector<int64_t>>(ops[i].attr("strides"));
                declared           = py::make_tuple(shape, strides);
                carrier.shape      = shape;
                carrier.strides    = strides;
                carrier.numel      = numel(shape);
                carrier.contiguous = py::cast<bool>(ops[i].attr("contiguous"));
                if (roles[i] == "bias" && (shape.size() != 4 || strides.size() != 4))
                    invalid("invalid fixed bias declaration");
            }
            add_operand(roles[i], ops[i], declared);
            carriers_.push_back(std::move(carrier));
        }
    }

    py::tuple
    bind(const py::handle &pack,
         const std::vector<int64_t> &indices,
         int64_t stream,
         const py::object &scale,
         const std::vector<int64_t> &overridden,
         bool raw_storage,
         const py::object &o_scale = py::none()) const {
        if (indices.size() != operands_.size()) invalid("incorrect native forward role indices");
        if (!o_scale_slot_ && !o_scale.is_none()) invalid("o_scale (descale_v) is served by FP8 K/V plans only");
        const auto facts = read_native_operand_views(pack, indices);
        if (bounded_) {
            if (!o_scale.is_none()) invalid("o_scale (descale_v) is not served under shape overrides");
            return bind_bounded(facts, stream, scale);
        }
        py::list frame;
        for (size_t i = 0; i < operands_.size(); ++i) {
            const auto &op      = operands_[i];
            const auto &f       = facts[i];
            const auto &carrier = carriers_[i];
            if (!validate(op, f, op.name)) {
                frame.append(py::none());
                continue;
            }
            if (!f.shape.empty()) {
                if (!raw_storage && (op.name == "seq_q" || op.name == "seq_kv" || op.name == "sink")) {
                    if (!contiguous(f) || numel(f.shape) != carrier.numel)
                        invalid(op.name + " must be contiguous with " + std::to_string(carrier.numel) + " elements");
                } else if (!raw_storage && op.name == "stats") {
                    if (numel(f.shape) != carrier.numel || (carrier.contiguous && !contiguous(f)))
                        invalid("Stats must match the declared element count and storage layout");
                } else if (!raw_storage && op.name == "bias") {
                    if (f.shape.size() != 4 || !bias_matches(f, carrier, exact_bias_batch_))
                        invalid("bias must match the declared [B,H,SQ,SKV] extents and strides");
                } else if (!raw_storage && (op.name == "paged_k" || op.name == "paged_v")) {
                    if (f.shape.size() != 2 || f.shape[0] != carrier.shape[0] || f.shape[1] < carrier.shape[1])
                        invalid(op.name + " must cover the declared batch and logical page count");
                    const std::array<int64_t, 2> observed_stride =
                        f.stride.empty() ? std::array<int64_t, 2>{f.shape[1], 1}
                                         : std::array<int64_t, 2>{f.stride[0], f.stride[1]};
                    for (size_t axis = 0; axis < 2; ++axis)
                        if (carrier.shape[axis] > 1 && observed_stride[axis] != carrier.strides[axis])
                            invalid(op.name + " strides must match the declared page table");
                } else if ((!raw_storage ||
                            std::find(overridden.begin(), overridden.end(), indices[i]) != overridden.end()) &&
                           (op.name == "bias" ? !bias_matches(f, carrier, true)
                                              : geometry(f.shape, f.stride) != op.geometry)) {
                    invalid(op.name + " runtime geometry must match this fixed forward plan");
                }
            }
            frame.append(py::int_(f.pointer));
        }
        append_scales(frame, scale, o_scale);
        frame.append(py::int_(stream));
        return py::tuple(frame);
    }

    void
    execute(const py::handle &pack,
            const std::vector<int64_t> &indices,
            int64_t stream,
            const py::object &scale,
            const std::vector<int64_t> &overridden,
            bool raw_storage,
            const py::object &o_scale = py::none()) const {
        const auto frame = bind(pack, indices, stream, scale, overridden, raw_storage, o_scale);
        auto result      = py::steal<py::object>(PyObject_CallObject(fn_.ptr(), frame.ptr()));
        if (!result) throw py::python_error();
    }
};
}  // namespace

void
init_sdpa_sm80_binding(py::module_ &m) {
    py::class_<SdpaSm80FwdBinder>(m, "_SdpaSm80FwdBinder")
        .def_prop_ro_static("supports_paged_kv", [](py::handle) { return true; })
        .def_prop_ro_static("supports_fp8_kv", [](py::handle) { return true; })
        .def_prop_ro_static("supports_dense_bounded", [](py::handle) { return true; })
        // The binder reads the spec's bias fields: natural_bias_scale gets |scale| as the frame's second scale (1 /
        // |scale| without it, which is all that binders without this property pass), exact_bias_batch fixes the batch
        // extent.
        .def_prop_ro_static("supports_bias_declaration", [](py::handle) { return true; })
        .def(py::init<const py::object &>())
        .def("bind",
             &SdpaSm80FwdBinder::bind,
             py::arg("pack"),
             py::arg("indices"),
             py::arg("stream"),
             py::arg("scale").none(),
             py::arg("overridden"),
             py::arg("raw_storage"),
             py::arg("o_scale").none() = py::none())
        .def("execute",
             &SdpaSm80FwdBinder::execute,
             py::arg("pack"),
             py::arg("indices"),
             py::arg("stream"),
             py::arg("scale").none(),
             py::arg("overridden"),
             py::arg("raw_storage"),
             py::arg("o_scale").none() = py::none());
}
}  // namespace python_bindings
}  // namespace cudnn_frontend
