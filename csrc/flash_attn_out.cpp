// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include <ATen/Context.h>
#include <ATen/MemoryOverlap.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include "aclnn_torch_adapter/op_api_common.h"

namespace at_npu::native {
__attribute__((weak)) void ApplyDeterministicLevel(int64_t, bool, bool);
}
namespace c10_npu {
__attribute__((weak)) uint32_t GetDeterministicLevel();
}

namespace vllm_ascend {
namespace {
// Match cann_ops_transformer's ACLNN_CMD: deterministic level and task-queue
// stream ownership are part of the launch contract, not just the tensor ABI.
void apply_flash_determinism() {
  const bool enabled = at::globalContext().deterministicAlgorithms();
  if (at_npu::native::ApplyDeterministicLevel && c10_npu::GetDeterministicLevel) {
    at_npu::native::ApplyDeterministicLevel(c10_npu::GetDeterministicLevel(), enabled, true);
  } else {
    const auto result = aclrtCtxSetSysParamOpt(aclSysParamOpt::ACL_OPT_DETERMINISTIC, enabled ? 1 : 0);
    TORCH_CHECK(result == ACL_SUCCESS, "Cannot apply FlashAttn deterministic setting");
  }
}

template <typename... Args>
void launch_flash_attn(const at::Tensor& q, Args&... args) {
  const c10::OptionalDeviceGuard guard(q.device());
  static const auto get_workspace = GetOpApiFuncAddr("aclnnFlashAttnGetWorkspaceSize");
  static const auto execute = GetOpApiFuncAddr("aclnnFlashAttn");
  TORCH_CHECK(get_workspace && execute, "CANN aclnnFlashAttn is unavailable");
  static const auto init = reinterpret_cast<InitHugeMemThreadLocal>(GetOpApiFuncAddr("InitHugeMemThreadLocal"));
  static const auto uninit = reinterpret_cast<UnInitHugeMemThreadLocal>(GetOpApiFuncAddr("UnInitHugeMemThreadLocal"));
  static const auto release = reinterpret_cast<ReleaseHugeMem>(GetOpApiFuncAddr("ReleaseHugeMem"));
  const auto stream = c10_npu::getCurrentNPUStream().stream(false);
  if (c10_npu::check_enqueue_need_use(stream)) {
    TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "Cannot acquire FlashAttn stream");
  }
  if (init) init(nullptr, false);
  apply_flash_determinism();
  uint64_t workspace_size = 0;
  aclOpExecutor* executor = nullptr;
  auto workspace_size_ptr = &workspace_size;
  auto executor_ptr = &executor;
  auto converted = ConvertTypes(args..., workspace_size_ptr, executor_ptr);
  auto get_workspace_fn = ConvertToOpApiFunc(converted, get_workspace);
  const auto status = call(get_workspace_fn, converted);
  if (status != 0) {
    ReleaseConvertTypes(converted);
    if (release) release(nullptr, false);
    if (uninit) uninit(nullptr, false);
    TORCH_CHECK(false, "aclnnFlashAttnGetWorkspaceSize failed: ", aclGetRecentErrMsg());
  }
  at::Tensor workspace;
  void* workspace_addr = nullptr;
  if (workspace_size) {
    workspace = at::empty({static_cast<int64_t>(workspace_size)}, q.options().dtype(at::kByte));
    workspace_addr = workspace.data_ptr();
  }
  // Keep workspace on the submitting thread through command.Run(), as ACLNN_CMD does.
  auto handler = [converted, workspace_addr, workspace_size, executor, stream]() -> int {
    if (c10_npu::check_dequeue_need_use(stream)) {
      TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "Cannot acquire queued FlashAttn stream");
    }
    using Execute = int (*)(void*, uint64_t, aclOpExecutor*, const aclrtStream);
    const int result = reinterpret_cast<Execute>(execute)(workspace_addr, workspace_size, executor, stream);
    ReleaseConvertTypes(converted);
    if (release) release(nullptr, false);
    TORCH_CHECK(result == 0, "aclnnFlashAttn failed: ", aclGetRecentErrMsg());
    return result;
  };
  at_npu::native::OpCommand command;
  command.Name("aclnnFlashAttn");
  command.SetCustomHandler(handler);
  command.Run();
  if (uninit) uninit(nullptr, false);
}

void check_output(const at::Tensor& q, const at::Tensor& output) {
  TORCH_CHECK(q.dim() == 3 && output.sizes() == q.sizes(), "flash_attn_out requires matching TND output shape");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kHalf, "flash_attn_out requires BF16 or FP16");
  TORCH_CHECK(output.scalar_type() == q.scalar_type() && output.device() == q.device(),
              "flash_attn_out output dtype/device must match query");
  TORCH_CHECK(output.is_contiguous(), "flash_attn_out output must be contiguous");
  at::assert_no_internal_overlap(output);
}
}  // namespace

bool has_flash_attn_out() {
  return GetOpApiFuncAddr("aclnnFlashAttnGetWorkspaceSize") && GetOpApiFuncAddr("aclnnFlashAttn");
}

void flash_attn_out(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& output,
    const c10::optional<at::Tensor>& block_table, const c10::optional<at::Tensor>& cu_seqlens_q,
    const c10::optional<at::Tensor>& seqused_kv, const c10::optional<at::Tensor>& sinks,
    const c10::optional<at::Tensor>& attn_mask, const c10::optional<at::Tensor>& metadata,
    double scale, int64_t mask_mode, int64_t win_left, int64_t win_right,
    int64_t max_seqlen_q, int64_t max_seqlen_kv) {
  check_output(q, output);
  TORCH_CHECK(k.dim() == 4 && v.dim() == 4, "flash_attn_out requires PA_BBND key/value caches");
  TORCH_CHECK(IsOpInputBaseFormat(output), "flash_attn_out output requires a base storage format");
  for (const auto& input : {q, k, v}) {
    TORCH_CHECK(input.device() == output.device(), "flash_attn_out device mismatch");
    at::assert_no_overlap(output, input);
  }
  for (const auto& input : {block_table, cu_seqlens_q, seqused_kv, sinks, attn_mask, metadata}) {
    if (input.has_value()) {
      TORCH_CHECK(input->device() == output.device(), "flash_attn_out optional input device mismatch");
      at::assert_no_overlap(output, *input);
    }
  }
  const c10::optional<at::Tensor> absent;
  auto lse = at::empty({0}, q.options().dtype(at::kFloat));
  std::string layout_q = "TND", layout_kv = "PA_BBND", layout_out = "TND";
  auto lq = layout_q.data(), lk = layout_kv.data(), lo = layout_out.data();
  int64_t return_lse = 0;
  const double dropout_p = 0.0;
  // The current ACLNN ABI takes optional seed and offset tensors even with dropout disabled.
  launch_flash_attn(q, q, k, v, block_table, cu_seqlens_q, absent, absent, seqused_kv, sinks,
                   attn_mask, metadata, absent, absent, scale, mask_mode, win_left, win_right,
                   max_seqlen_q, max_seqlen_kv, lq, lk, lo, return_lse, dropout_p, output, lse);
}

void flash_attn_out_meta(
    const at::Tensor& q, const at::Tensor&, const at::Tensor&, const at::Tensor& output,
    const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
    const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
    const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
    double, int64_t, int64_t, int64_t, int64_t, int64_t) {
  check_output(q, output);
}
}  // namespace vllm_ascend

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def("has_flash_attn_out() -> bool");
  m.impl("has_flash_attn_out", c10::DispatchKey::CompositeExplicitAutograd, &vllm_ascend::has_flash_attn_out);
  m.def("flash_attn_out(Tensor q, Tensor k, Tensor v, Tensor(a!) output, Tensor? block_table, "
        "Tensor? cu_seqlens_q, Tensor? seqused_kv, Tensor? sinks, Tensor? attn_mask, Tensor? metadata, "
        "float scale, int mask_mode, int win_left, int win_right, int max_seqlen_q, int max_seqlen_kv) -> ()");
  m.impl("flash_attn_out", torch::kPrivateUse1, &vllm_ascend::flash_attn_out);
  m.impl("flash_attn_out", torch::kMeta, &vllm_ascend::flash_attn_out_meta);
}
