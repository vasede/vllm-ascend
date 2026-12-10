// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include <dlfcn.h>
#include <limits>
#include <string>
#include <unistd.h>
#include <torch/library.h>
#include "aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {
namespace {
std::string resolve_symbol_lib_realpath(const char* sym) {
  void* addr = GetOpApiFuncAddr(sym);
  if (addr == nullptr) {
    return "";
  }
  Dl_info info{};
  if (dladdr(addr, &info) == 0 || info.dli_fname == nullptr || info.dli_fbase == nullptr) {
    return "";
  }
  return real_path(std::string(info.dli_fname));
}

bool v2_vendor_kernel_config_exists(const std::string& opapi_lib_realpath) {
  const std::string suffix = "/op_api/lib/libcust_opapi.so";
  if (opapi_lib_realpath.size() <= suffix.size() ||
      opapi_lib_realpath.compare(opapi_lib_realpath.size() - suffix.size(), suffix.size(), suffix) != 0) {
    return false;
  }
  const std::string vendor_root = opapi_lib_realpath.substr(0, opapi_lib_realpath.size() - suffix.size());
  const std::string kernel_json =
      vendor_root + "/op_impl/ai_core/tbe/kernel/config/ascend950/mega_gdn_decode_strided_batch_v2.json";
  return access(kernel_json.c_str(), F_OK) == 0;
}

at::Tensor storage_span_v2(const at::Tensor& state) {
  TORCH_CHECK(state.dim() >= 2 && state.size(0) > 0, "Invalid MegaGdnDecodeV2 tensor rank/rows");
  int64_t row = 1;
  for (int64_t d = state.dim() - 1; d > 0; --d) {
    TORCH_CHECK(state.stride(d) == row, "Inner dimensions must be contiguous");
    row *= state.size(d);
  }
  const int64_t stride = state.stride(0);
  TORCH_CHECK(stride >= row, "Overlapping MegaGdnDecodeV2 rows/slots");
  const int64_t max_elems = std::numeric_limits<int64_t>::max() / state.element_size();
  TORCH_CHECK(state.size(0) - 1 <= (max_elems - row) / stride, "Tensor address overflow");
  // as_strided preserves the original storage_offset and allocates no data.
  return state.as_strided({(state.size(0) - 1) * stride + row}, {1}, state.storage_offset());
}
}  // namespace

std::string mega_gdn_decode_strided_batch_vendor_path() {
  return resolve_symbol_lib_realpath("aclnnMegaGdnDecodeStridedBatchGetWorkspaceSize");
}

std::string mega_gdn_decode_strided_batch_v2_vendor_path() {
  void* op_addr = GetOpApiFuncAddr("aclnnMegaGdnDecodeStridedBatchV2");
  void* ws_addr = GetOpApiFuncAddr("aclnnMegaGdnDecodeStridedBatchV2GetWorkspaceSize");
  if (op_addr == nullptr || ws_addr == nullptr) {
    return "";
  }
  Dl_info op_info{}, ws_info{};
  if (dladdr(op_addr, &op_info) == 0 || dladdr(ws_addr, &ws_info) == 0) {
    return "";
  }
  if (op_info.dli_fbase == nullptr || op_info.dli_fbase != ws_info.dli_fbase || ws_info.dli_fname == nullptr) {
    return "";
  }
  // Guard against multi-path ASCEND_CUSTOM_OPP_PATH where an older R3 vendor precedes R4:
  // if V1 resolves to a different shared object image than V2, CANN's TBE kernel loader would
  // inspect the preceding vendor first and miss MegaGdnDecodeStridedBatchV2's device kernel.
  void* v1_ws_addr = GetOpApiFuncAddr("aclnnMegaGdnDecodeStridedBatchGetWorkspaceSize");
  if (v1_ws_addr != nullptr) {
    Dl_info v1_info{};
    if (dladdr(v1_ws_addr, &v1_info) == 0 || v1_info.dli_fbase != ws_info.dli_fbase) {
      return "";
    }
  }
  std::string resolved = real_path(std::string(ws_info.dli_fname));
  if (resolved.empty() || !v2_vendor_kernel_config_exists(resolved)) {
    return "";
  }
  return resolved;
}

bool has_mega_gdn_decode_strided_batch_v2() {
  return !mega_gdn_decode_strided_batch_v2_vendor_path().empty();
}

bool has_mega_gdn_decode_v6_fastpath() {
  return has_mega_gdn_decode_strided_batch_v2();
}

void mega_gdn_decode_strided_batch_v2(
    const at::Tensor& qkv, const at::Tensor& z, const at::Tensor& b, const at::Tensor& a,
    const at::Tensor& conv_weight, const at::Tensor& conv_state, const at::Tensor& a_log,
    const at::Tensor& dt_bias, const at::Tensor& ssm_state, const at::Tensor& read_indices,
    const at::Tensor& write_indices, const at::Tensor& norm_weight, const at::Tensor& conv_out,
    const at::Tensor& out, bool fla_ssm_state_layout, bool enable_double_buf) {
  TORCH_CHECK(has_mega_gdn_decode_strided_batch_v2(),
              "aclnnMegaGdnDecodeStridedBatchV2 is unavailable or shadowed in the loaded custom op vendor library");
  TORCH_CHECK(qkv.dim() == 2 && qkv.size(0) >= 1 && qkv.size(0) <= 64, "Strided MegaGdnDecodeV2 requires 1<=B<=64");
  TORCH_CHECK(conv_state.dim() == 3 && conv_state.size(1) == 3 && conv_state.size(2) == qkv.size(1),
              "Invalid Conv state shape");
  TORCH_CHECK(ssm_state.dim() == 4 && z.dim() == 3 && z.size(0) == qkv.size(0) && z.size(2) == 128 &&
                  ssm_state.size(0) == conv_state.size(0) && ssm_state.size(1) == z.size(1) &&
                  ssm_state.size(2) == 128 && ssm_state.size(3) == 128,
              "Invalid SSM state shape");
  TORCH_CHECK(b.dim() == 2 && a.dim() == 2 && b.size(0) == qkv.size(0) && b.size(1) == z.size(1) &&
                  a.sizes() == b.sizes(),
              "Invalid GDN gate projection shape");
  for (const auto& t : {qkv, z, b, a}) {
    TORCH_CHECK(t.device() == qkv.device(), "Strided MegaGdnDecodeV2 inputs must reside on one device");
  }
  for (const auto& t : {conv_weight, a_log, dt_bias, read_indices, write_indices, norm_weight, conv_out, out}) {
    TORCH_CHECK(t.is_contiguous() && t.device() == qkv.device(),
                "Strided MegaGdnDecodeV2 requires dense weights/indices/outputs on one device");
  }
  TORCH_CHECK(conv_state.device() == qkv.device() && ssm_state.device() == qkv.device(), "State device mismatch");
  TORCH_CHECK(conv_out.sizes() == qkv.sizes() && out.sizes() == z.sizes(), "Output shape mismatch");
  for (const auto& t : {qkv, z, b, a, conv_weight, conv_state, norm_weight, conv_out, out}) {
    TORCH_CHECK(t.scalar_type() == at::kBFloat16, "BF16 activations/state required");
  }
  for (const auto& t : {a_log, dt_bias, ssm_state}) {
    TORCH_CHECK(t.scalar_type() == at::kFloat, "FP32 recurrent state and decay weights required");
  }
  TORCH_CHECK(read_indices.scalar_type() == at::kInt && write_indices.scalar_type() == at::kInt,
              "INT32 indices required");

  const bool dense_inputs = qkv.is_contiguous() && z.is_contiguous() && b.is_contiguous() && a.is_contiguous();
  at::Tensor qkv_arg = dense_inputs ? qkv : storage_span_v2(qkv);
  at::Tensor z_arg = dense_inputs ? z : storage_span_v2(z);
  at::Tensor b_arg = dense_inputs ? b : storage_span_v2(b);
  at::Tensor a_arg = dense_inputs ? a : storage_span_v2(a);
  int64_t qkv_row_stride = dense_inputs ? 0 : qkv.stride(0);
  int64_t z_row_stride = dense_inputs ? 0 : z.stride(0);
  int64_t b_row_stride = dense_inputs ? 0 : b.stride(0);
  int64_t a_row_stride = dense_inputs ? 0 : a.stride(0);

  auto flat_conv = storage_span_v2(conv_state), flat_ssm = storage_span_v2(ssm_state);
  int64_t slots = conv_state.size(0), conv_stride = conv_state.stride(0), ssm_stride = ssm_state.stride(0);
  EXEC_NPU_CMD(aclnnMegaGdnDecodeStridedBatchV2, qkv_arg, z_arg, b_arg, a_arg, conv_weight, flat_conv, a_log, dt_bias,
               flat_ssm, read_indices, write_indices, norm_weight, slots, conv_stride, ssm_stride,
               fla_ssm_state_layout, qkv_row_stride, z_row_stride, b_row_stride, a_row_stride, enable_double_buf,
               conv_out, flat_conv, flat_ssm, out);
}
}  // namespace vllm_ascend

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def("mega_gdn_decode_strided_batch_vendor_path() -> str");
  m.impl("mega_gdn_decode_strided_batch_vendor_path", c10::DispatchKey::CompositeExplicitAutograd,
         &vllm_ascend::mega_gdn_decode_strided_batch_vendor_path);
  m.def("mega_gdn_decode_strided_batch_v2_vendor_path() -> str");
  m.impl("mega_gdn_decode_strided_batch_v2_vendor_path", c10::DispatchKey::CompositeExplicitAutograd,
         &vllm_ascend::mega_gdn_decode_strided_batch_v2_vendor_path);
  m.def("has_mega_gdn_decode_strided_batch_v2() -> bool");
  m.impl("has_mega_gdn_decode_strided_batch_v2", c10::DispatchKey::CompositeExplicitAutograd,
         &vllm_ascend::has_mega_gdn_decode_strided_batch_v2);
  m.def("has_mega_gdn_decode_v6_fastpath() -> bool");
  m.impl("has_mega_gdn_decode_v6_fastpath", c10::DispatchKey::CompositeExplicitAutograd,
         &vllm_ascend::has_mega_gdn_decode_v6_fastpath);
  m.def("mega_gdn_decode_strided_batch_v2(Tensor qkv, Tensor z, Tensor b, Tensor a, Tensor conv_weight, "
        "Tensor(a!) conv_state, Tensor a_log, Tensor dt_bias, Tensor(b!) ssm_state, "
        "Tensor read_indices, Tensor write_indices, Tensor norm_weight, "
        "Tensor(c!) conv_out, Tensor(d!) out, bool fla_ssm_state_layout=False, "
        "bool enable_double_buf=True) -> ()");
  m.impl("mega_gdn_decode_strided_batch_v2", torch::kPrivateUse1, &vllm_ascend::mega_gdn_decode_strided_batch_v2);
}
