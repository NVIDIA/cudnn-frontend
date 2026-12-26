// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Fixed half-backward graph and standalone contracts. Storage observations and argument frames
// belong to each call; only declared metadata and compiled owners are retained.
#include "sdpa_fixed_binding.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <limits>
#include <string>
#include <utility>

#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace py = nanobind;
namespace cudnn_frontend {
namespace python_bindings {
namespace {
class SdpaBwdBinder : private FixedSdpaOperands {
    struct Carrier {
        int64_t elements = 0;
        std::vector<int64_t> allowed_numels;
        bool contiguous = false;
        int length_bit  = -1;
    };
    // Direct-write gradients must be disjoint after each binding, including raw graph pointers.
    // Interleaved gradients and dSink in unused row padding can share a bounding span.
    // Check bucketed gradients here too: launch guards see only the first element.
    struct Output {
        size_t index;
        int64_t block, period = 0;
        Geometry axes;
        int64_t minimum_gap = std::numeric_limits<int64_t>::max();
    };
    std::vector<Output> outputs_;
    std::vector<Carrier> carriers_;
    py::object fn_, owner_;
    int64_t workspace_bytes_;
    double scale_;
    bool scale_log2_, length_form_;
    std::vector<int64_t> runtime_ints_;  // framed before the stream (BwdLaunchSpec.runtime_ints)

    int64_t
    numel(const NativeOperandView &f) const {
        int64_t result = 1;
        for (auto n : f.shape) result = multiply(result, n);
        return result;
    }

    bool
    contiguous(const NativeOperandView &f) const {
        if (f.stride.empty()) return true;
        if (f.stride.size() != f.shape.size()) invalid("shape and stride ranks differ");
        int64_t step = 1;
        for (size_t i = f.shape.size(); i > 0; --i) {
            if (f.shape[i - 1] != 1 && f.stride[i - 1] != step) return false;
            step = multiply(step, f.shape[i - 1]);
        }
        return true;
    }

    static int64_t
    bound_extent(const Operand &op, const NativeOperandView &f) {
        return op.required < op.bytes && f.observed_bytes >= 0 ? std::min(op.bytes, f.observed_bytes) : op.bytes;
    }

    bool
    overlaps(const Output &a, int64_t ap, int64_t abytes, const Output &b, int64_t bp, int64_t bbytes) const {
        if (end(ap, abytes) <= bp || end(bp, bbytes) <= ap) return false;
        const auto period = std::gcd(a.period, b.period);
        if (period > 0) {
            auto delta = bp % period - ap % period;
            if (delta < 0) delta += period;
            if (delta >= a.block && period - delta >= b.block) return false;
        }
        if (a.axes == b.axes) {
            // Matching run starts may have different block widths. A shift
            // beyond the earlier block must leave the later block within
            // the next gap. Include the carry across every outer axis:
            // head/batch padding can defeat the GCD shortcut.
            if (ap <= bp) {
                if (bp - ap >= a.block && bp - ap <= b.minimum_gap) return false;
            } else if (ap - bp >= b.block && ap - bp <= a.minimum_gap) {
                return false;
            }
        }
        // Rare shared-storage layouts that the modular check cannot separate:
        // walk the sorted contiguous runs exactly, without allocating or
        // inspecting device data. Ordinary separate/interleaved buffers return
        // above in constant time.
        std::array<int64_t, 4> ai{}, bi{};
        auto advance = [](const Output &out, auto &index, int64_t &pointer) {
            for (size_t d = 0; d < out.axes.size(); ++d) {
                const auto [count, stride] = out.axes[d];
                if (++index[d] < count) {
                    pointer += stride;
                    return true;
                }
                index[d] = 0;
                pointer -= (count - 1) * stride;
            }
            return false;
        };
        while (true) {
            if (ap < bp + b.block && bp < ap + a.block) return true;
            if (ap + a.block <= bp) {
                if (!advance(a, ai, ap)) return false;
            } else if (!advance(b, bi, bp)) {
                return false;
            }
        }
    }

   public:
    SdpaBwdBinder(const py::object &spec, const py::tuple &declared)
        : FixedSdpaOperands(py::cast<std::string>(spec.attr("name")), py::cast<int64_t>(spec.attr("device_index"))),
          fn_(spec.attr("fn")),
          owner_(spec.attr("artifact")),
          workspace_bytes_(py::cast<int64_t>(spec.attr("workspace_bytes"))),
          scale_(py::cast<double>(spec.attr("scale"))),
          scale_log2_(py::cast<bool>(spec.attr("scale_log2"))),
          length_form_(py::cast<bool>(spec.attr("length_form"))),
          runtime_ints_(py::cast<std::vector<int64_t>>(py::getattr(spec, "runtime_ints", py::tuple()))) {
        if (workspace_bytes_ < 0 || device_ < 0) invalid("invalid fixed backward workspace or device");
        const auto roles = py::cast<std::vector<std::string>>(spec.attr("roles"));
        const auto ops   = py::cast<py::tuple>(spec.attr("operands"));
        if (roles.size() < ops.size() || declared.size() < ops.size()) invalid("invalid backward operand declarations");
        operands_.reserve(ops.size());
        carriers_.reserve(ops.size());
        bool bucketed = false;
        for (size_t i = 0; i < ops.size(); ++i) {
            const auto value = ops[i];
            if (!value.is_none() && (roles[i] == "dq" || roles[i] == "dk" || roles[i] == "dv") &&
                py::hasattr(value, "min_span")) {
                const auto min_span = py::cast<int64_t>(value.attr("min_span"));
                bucketed |= min_span >= 0 && min_span < py::cast<int64_t>(value.attr("span"));
            }
        }
        const bool sm120         = name_ == "sdpa_bwd_sm120";
        const bool check_outputs = sm120 || bucketed || name_ == "sdpa_bwd_sm80" || name_ == "sdpa_bwd_sm100" ||
                                   name_ == "sdpa_bwd_sm107_d512";
        for (size_t i = 0; i < ops.size(); ++i) {
            const auto value = ops[i];
            Carrier carrier;
            if (!value.is_none()) {
                if (py::cast<bool>(value.attr("opaque_bytes")))
                    invalid("opaque scale factors require the Python binder");
                auto shape       = py::cast<std::vector<int64_t>>(value.attr("shape"));
                carrier.elements = 1;
                for (auto n : shape) carrier.elements = multiply(carrier.elements, n);
                carrier.allowed_numels = py::cast<std::vector<int64_t>>(value.attr("allowed_numels"));
                carrier.contiguous     = roles[i] == "seq_q" || roles[i] == "seq_kv" || roles[i] == "sink" ||
                                     roles[i] == "dsink" || roles[i] == "bias" || roles[i] == "dbias";
                carrier.length_bit = roles[i] == "seq_q" ? 0 : roles[i] == "seq_kv" ? 1 : -1;
            }
            add_operand(roles[i], value, declared[i]);
            if (!value.is_none() && py::cast<int64_t>(value.attr("itemsize")) != operands_.back().bits / 8)
                invalid("operand dtype and element width disagree");
            if (!value.is_none() && check_outputs &&
                (roles[i] == "dq" || roles[i] == "dk" || roles[i] == "dv" ||
                 (sm120 && (roles[i] == "dsink" || roles[i] == "dbias")))) {
                auto shape   = py::cast<std::vector<int64_t>>(value.attr("shape"));
                auto strides = py::cast<std::vector<int64_t>>(value.attr("strides"));
                if (shape.size() > 4 || shape.size() != strides.size()) invalid("invalid gradient geometry");
                auto axes = geometry(shape, strides);
                std::sort(axes.begin(), axes.end(), [](auto a, auto b) { return a.second < b.second; });
                Output out{i, operands_.back().bits / 8, 0, {}};
                int64_t extent = out.block;
                for (auto [count, stride] : axes) {
                    stride = multiply(stride, operands_.back().bits / 8);
                    if (count < 1 || stride < extent) invalid("gradient strides must not overlap");
                    const auto tail = multiply(count - 1, stride);
                    if (tail > std::numeric_limits<int64_t>::max() - extent) invalid("gradient span exceeds int64");
                    const auto gap = stride - extent;
                    extent += tail;
                    if (out.axes.empty() && stride == out.block) {
                        out.block = multiply(out.block, count);
                    } else {
                        out.axes.emplace_back(count, stride);
                        out.period      = std::gcd(out.period, stride);
                        out.minimum_gap = std::min(out.minimum_gap, gap);
                    }
                }
                if (extent > operands_.back().bytes) invalid("gradient span is smaller than its declared geometry");
                outputs_.push_back(std::move(out));
            }
            carriers_.push_back(std::move(carrier));
        }
    }

    py::tuple
    bind(const py::handle &pack,
         const std::vector<int64_t> &indices,
         int64_t workspace,
         int64_t stream,
         const std::vector<int64_t> &overridden,
         const py::object &scale    = py::none(),
         bool raw_storage           = true,
         const py::object &declared = py::none()) const {
        if (workspace_bytes_ > 0 && (workspace <= 0 || workspace % 16)) invalid("needs an aligned caller workspace");
        const auto workspace_end = workspace_bytes_ > 0 ? end(workspace, workspace_bytes_) : 0;
        if (indices.size() != operands_.size()) invalid("incorrect native backward role indices");
        const auto facts            = read_native_operand_views(pack, indices);
        const auto runtime_geometry = declared.is_none() ? py::tuple() : py::tuple(declared);  // any sequence (#1631)
        if (!declared.is_none() && runtime_geometry.size() != operands_.size())
            invalid("incorrect standalone geometry count");
        int length_form = 0;
        py::list frame;
        for (size_t i = 0; i < operands_.size(); ++i) {
            const auto &op      = operands_[i];
            const auto &f       = facts[i];
            const auto &carrier = carriers_[i];
            const auto label    = op.name == "seq_q" || op.name == "seq_kv" ? op.name + "_lens" : op.name;
            if (!validate(op, f, label)) {
                frame.append(py::none());
                continue;
            }
            int64_t elements = 0;
            if (!raw_storage && !f.shape.empty() && (carrier.contiguous || !carrier.allowed_numels.empty())) {
                elements = numel(f);
                if (carrier.contiguous &&
                    (!contiguous(f) ||
                     (carrier.allowed_numels.empty()
                          ? elements != carrier.elements
                          : std::find(carrier.allowed_numels.begin(), carrier.allowed_numels.end(), elements) ==
                                carrier.allowed_numels.end())))
                    invalid(label + " must be contiguous with " + std::to_string(carrier.elements) + " elements");
                if (length_form_ && carrier.length_bit >= 0 && carrier.elements < std::numeric_limits<int64_t>::max() &&
                    elements == carrier.elements + 1)
                    length_form |= 1 << carrier.length_bit;
            }
            if (!f.shape.empty()) {
                if (!declared.is_none() && !runtime_geometry[i].is_none()) {
                    const auto value = py::tuple(py::handle(runtime_geometry[i]));
                    auto shape       = py::cast<std::vector<int64_t>>(value[0]);
                    auto stride      = py::cast<std::vector<int64_t>>(value[1]);
                    if (geometry(f.shape, f.stride) != geometry(shape, stride))
                        invalid(op.name + " runtime geometry must match this fixed backward plan");
                } else if (std::find(overridden.begin(), overridden.end(), indices[i]) != overridden.end() &&
                           geometry(f.shape, f.stride) != op.geometry) {
                    invalid(op.name + " runtime geometry must match this fixed backward plan");
                }
            }
            // Graph operands are raw storage under their declarations. A standalone
            // B+1 prefix includes one more live element than the graph's B lengths.
            const auto bytes = !raw_storage && !f.shape.empty() && !carrier.allowed_numels.empty()
                                   ? multiply(elements, op.bits / 8)
                                   : op.required;
            if (f.observed_bytes >= 0 && f.observed_bytes < bytes)
                invalid(op.name + " backing storage is too small for the bound length form");
            // The live extent: a port bound below its declared capacity (``required`` < ``bytes``) occupies the storage
            // it was bound with, not the one element its admission needs.
            const auto live_bytes  = op.required < op.bytes ? std::max(bytes, bound_extent(op, f)) : bytes;
            const auto operand_end = end(f.pointer, live_bytes);
            if (workspace_bytes_ > 0 && workspace < operand_end && f.pointer < workspace_end)
                invalid("caller workspace overlaps " + op.name);
            frame.append(py::int_(f.pointer));
        }
        for (size_t i = 0; i < outputs_.size(); ++i) {
            for (size_t j = i + 1; j < outputs_.size(); ++j) {
                const auto &a = outputs_[i];
                const auto &b = outputs_[j];
                // A port bound below its declared capacity (``required`` < ``bytes``) is bounded by the storage it was
                // bound with.
                const auto abytes = bound_extent(operands_[a.index], facts[a.index]);
                const auto bbytes = bound_extent(operands_[b.index], facts[b.index]);
                if (overlaps(a, facts[a.index].pointer, abytes, b, facts[b.index].pointer, bbytes))
                    invalid(operands_[a.index].name + " overlaps " + operands_[b.index].name);
            }
        }
        const auto scale_value = scale.is_none() ? scale_ : py::cast<double>(scale);
        frame.append(py::int_(workspace));
        if (scale_log2_) frame.append(py::float_(scale_value * 1.4426950408889634));
        frame.append(py::float_(scale_value));
        if (length_form_)
            frame.append(
                py::int_(length_form));  // Graph declarations bind B lengths; standalone also accepts B+1 prefixes.
        for (auto value : runtime_ints_) frame.append(py::int_(value));
        frame.append(py::int_(stream));
        return py::tuple(frame);
    }

    void
    execute(const py::handle &pack,
            const std::vector<int64_t> &indices,
            int64_t workspace,
            int64_t stream,
            const std::vector<int64_t> &overridden) const {
        const auto frame = bind(pack, indices, workspace, stream, overridden);
        auto result      = py::steal<py::object>(PyObject_CallObject(fn_.ptr(), frame.ptr()));
        if (!result) throw py::python_error();
    }
};
}  // namespace

void
init_sdpa_bwd_binding(py::module_ &m) {
    py::class_<SdpaBwdBinder>(m, "_SdpaBwdBinder")
        .def(py::init<const py::object &, const py::tuple &>())
        .def_prop_ro_static("supports_zero_workspace", [](py::object) { return true; })
        .def_prop_ro_static("supports_runtime_ints", [](py::object) { return true; })
        .def("bind",
             &SdpaBwdBinder::bind,
             py::arg("pack"),
             py::arg("indices"),
             py::arg("workspace"),
             py::arg("stream"),
             py::arg("overridden"),
             py::arg("scale")       = py::none(),
             py::arg("raw_storage") = true,
             py::arg("geometry")    = py::none())
        .def("execute", &SdpaBwdBinder::execute);
}
}  // namespace python_bindings
}  // namespace cudnn_frontend
