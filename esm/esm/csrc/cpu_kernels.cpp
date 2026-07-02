#include <torch/extension.h>

#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/core/dispatch/Dispatcher.h>

#include <optional>
#include <string_view>
#include <utility>

namespace {

at::Tensor call_reorder_linear_weight(const at::Tensor& weight, int64_t batch_size) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("mkldnn::_reorder_linear_weight", "")
                       .typed<at::Tensor(const at::Tensor&, std::optional<int64_t>)>();
  return op.call(weight, std::optional<int64_t>(batch_size));
}

at::Tensor call_linear_pointwise(
    const at::Tensor& x,
    const at::Tensor& packed_weight,
    const std::optional<at::Tensor>& bias,
    std::string_view attr,
    const std::optional<std::string_view>& algorithm) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("mkldnn::_linear_pointwise", "")
          .typed<at::Tensor(
              const at::Tensor&,
              const at::Tensor&,
              const std::optional<at::Tensor>&,
              std::string_view,
              c10::List<std::optional<at::Scalar>>,
              std::optional<std::string_view>)>();

  c10::List<std::optional<at::Scalar>> scalars;
  return op.call(x, packed_weight, bias, attr, scalars, algorithm);
}

at::Tensor call_scaled_dot_product_attention(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("aten::scaled_dot_product_attention", "")
                       .typed<at::Tensor(
                           const at::Tensor&,
                           const at::Tensor&,
                           const at::Tensor&,
                           const std::optional<at::Tensor>&,
                           double,
                           bool,
                           std::optional<double>,
                           bool)>();
  return op.call(q, k, v, std::optional<at::Tensor>(), 0.0, false, std::optional<double>(), false);
}

at::Tensor call_linear_pointwise_binary(
    const at::Tensor& x,
    const at::Tensor& other,
    const at::Tensor& packed_weight,
    const std::optional<at::Tensor>& bias,
    std::string_view attr) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("mkldnn::_linear_pointwise", "binary")
          .typed<at::Tensor(
              const at::Tensor&,
              const at::Tensor&,
              const at::Tensor&,
              const std::optional<at::Tensor>&,
              std::string_view)>();

  return op.call(x, other, packed_weight, bias, attr);
}

std::vector<int64_t> output_shape(const at::Tensor& x, int64_t out_features) {
  auto sizes = x.sizes().vec();
  sizes.back() = out_features;
  return sizes;
}

at::Tensor mean_pool_embeddings(
    const at::Tensor& x,
    const at::Tensor& tokens,
    int64_t padding_idx) {
  TORCH_CHECK(x.device().is_cpu(), "mean_pool_embeddings expects a CPU hidden-state tensor");
  TORCH_CHECK(tokens.device().is_cpu(), "mean_pool_embeddings expects CPU token ids");
  TORCH_CHECK(x.dim() == 3, "mean_pool_embeddings expects x with shape [batch, seq, hidden]");
  TORCH_CHECK(tokens.dim() == 2, "mean_pool_embeddings expects tokens with shape [batch, seq]");
  TORCH_CHECK(
      x.size(0) == tokens.size(0) && x.size(1) == tokens.size(1),
      "mean_pool_embeddings expects x and tokens to share batch/sequence dimensions");
  TORCH_CHECK(tokens.scalar_type() == at::kLong, "mean_pool_embeddings expects int64 token ids");

  auto output = at::zeros({x.size(0), x.size(2)}, x.options());
  if (x.numel() == 0 || output.numel() == 0) {
    return output;
  }

  const auto batch = x.size(0);
  const auto seq_len = x.size(1);
  const auto hidden = x.size(2);
  const auto x_stride_b = x.stride(0);
  const auto x_stride_t = x.stride(1);
  const auto x_stride_d = x.stride(2);
  const auto out_stride_b = output.stride(0);

  auto tok_acc = tokens.packed_accessor64<int64_t, 2>();

  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "mean_pool_embeddings", [&] {
    const auto* x_ptr = x.data_ptr<scalar_t>();
    auto* out_ptr = output.data_ptr<scalar_t>();

    at::parallel_for(0, batch, 1, [&](int64_t begin, int64_t end) {
      for (int64_t b = begin; b < end; ++b) {
        int64_t src_length = 0;
        for (int64_t t = 0; t < seq_len; ++t) {
          if (tok_acc[b][t] != padding_idx) {
            ++src_length;
          }
        }

        const int64_t valid_start = 1;
        const int64_t valid_end = src_length - 1;
        auto* out_row = out_ptr + b * out_stride_b;
        for (int64_t d = 0; d < hidden; ++d) {
          out_row[d] = scalar_t(0);
        }
        if (valid_end <= valid_start) {
          continue;
        }

        if (x_stride_d == 1) {
          for (int64_t t = valid_start; t < valid_end; ++t) {
            const auto* x_row = x_ptr + b * x_stride_b + t * x_stride_t;
            for (int64_t d = 0; d < hidden; ++d) {
              out_row[d] += x_row[d];
            }
          }
        } else {
          for (int64_t t = valid_start; t < valid_end; ++t) {
            const auto* x_row = x_ptr + b * x_stride_b + t * x_stride_t;
            for (int64_t d = 0; d < hidden; ++d) {
              out_row[d] += x_row[d * x_stride_d];
            }
          }
        }

        const scalar_t inv_count =
            static_cast<scalar_t>(1.0 / static_cast<double>(valid_end - valid_start));
        for (int64_t d = 0; d < hidden; ++d) {
          out_row[d] *= inv_count;
        }
      }
    });
  });

  return output;
}

at::Tensor segmented_attention(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& segment_offsets) {
  TORCH_CHECK(q.device().is_cpu(), "segmented_attention expects CPU tensors");
  TORCH_CHECK(k.device().is_cpu(), "segmented_attention expects CPU tensors");
  TORCH_CHECK(v.device().is_cpu(), "segmented_attention expects CPU tensors");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3, "segmented_attention expects [heads, tokens, dim]");
  TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(), "segmented_attention expects matching q/k/v shapes");
  TORCH_CHECK(segment_offsets.device().is_cpu(), "segment_offsets must be a CPU tensor");
  TORCH_CHECK(segment_offsets.scalar_type() == at::kLong, "segment_offsets must be int64");
  TORCH_CHECK(segment_offsets.dim() == 1, "segment_offsets must be a 1-D tensor");

  auto q_c = q.contiguous();
  auto k_c = k.contiguous();
  auto v_c = v.contiguous();
  auto offsets = segment_offsets.contiguous();
  auto output = at::zeros_like(q_c);
  auto offsets_acc = offsets.accessor<int64_t, 1>();
  const auto num_segments = offsets.size(0) - 1;
  for (int64_t seg = 0; seg < num_segments; ++seg) {
    const int64_t start = offsets_acc[seg];
    const int64_t end = offsets_acc[seg + 1];
    TORCH_CHECK(end >= start, "segment_offsets must be non-decreasing");
    if (end == start) {
      continue;
    }
    auto q_seg = q_c.slice(1, start, end).unsqueeze(0);
    auto k_seg = k_c.slice(1, start, end).unsqueeze(0);
    auto v_seg = v_c.slice(1, start, end).unsqueeze(0);
    auto out_seg = call_scaled_dot_product_attention(q_seg, k_seg, v_seg).squeeze(0);
    output.slice(1, start, end).copy_(out_seg);
  }
  return output;
}

class PackedLinearContext {
 public:
  PackedLinearContext(at::Tensor weight, std::optional<at::Tensor> bias, int64_t batch_size)
      : weight_(std::move(weight)),
        bias_(std::move(bias)),
        batch_size_(batch_size),
        packed_weight_(call_reorder_linear_weight(weight_, batch_size_)) {}

  at::Tensor linear(const at::Tensor& x) const {
    auto x_2d = x.reshape({-1, x.size(-1)});
    auto y = call_linear_pointwise(x_2d, packed_weight_, bias_, "none", std::string_view(""));
    return y.view(output_shape(x, weight_.size(0)));
  }

  at::Tensor linear_gelu(const at::Tensor& x) const {
    auto x_2d = x.reshape({-1, x.size(-1)});
    auto y =
        call_linear_pointwise(x_2d, packed_weight_, bias_, "gelu", std::string_view("none"));
    return y.view(output_shape(x, weight_.size(0)));
  }

  at::Tensor linear_add(const at::Tensor& x, const at::Tensor& other) const {
    auto x_2d = x.reshape({-1, x.size(-1)});
    auto other_2d = other.reshape({-1, other.size(-1)});
    auto y = call_linear_pointwise_binary(x_2d, other_2d, packed_weight_, bias_, "add");
    return y.view(other.sizes().vec());
  }

  int64_t batch_size() const {
    return batch_size_;
  }

 private:
  at::Tensor weight_;
  std::optional<at::Tensor> bias_;
  int64_t batch_size_;
  at::Tensor packed_weight_;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "mean_pool_embeddings",
      &mean_pool_embeddings,
      pybind11::arg("x"),
      pybind11::arg("tokens"),
      pybind11::arg("padding_idx"));
  m.def(
      "segmented_attention",
      &segmented_attention,
      pybind11::arg("q"),
      pybind11::arg("k"),
      pybind11::arg("v"),
      pybind11::arg("segment_offsets"));
  pybind11::class_<PackedLinearContext>(m, "PackedLinearContext")
      .def(pybind11::init<at::Tensor, std::optional<at::Tensor>, int64_t>())
      .def("linear", &PackedLinearContext::linear)
      .def("linear_gelu", &PackedLinearContext::linear_gelu)
      .def("linear_add", &PackedLinearContext::linear_add)
      .def_property_readonly("batch_size", &PackedLinearContext::batch_size);
}
