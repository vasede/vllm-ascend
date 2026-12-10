// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <limits>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "mega_gdn_decode_strided_batch_v2_tiling.h"
namespace optiling {
namespace {
bool ShapeV2(const gert::Shape& shape, std::initializer_list<int64_t> dims) {
  if (shape.GetDimNum() != dims.size()) return false;
  size_t i = 0;
  for (auto dim : dims) if (shape.GetDim(i++) != dim) return false;
  return true;
}
bool FitsV2(int64_t slots, int64_t stride, int64_t row, int64_t bytes, int64_t capacity) {
  if (slots < 1 || slots > std::numeric_limits<int32_t>::max() || stride < row) return false;
  const int64_t max_elems = std::numeric_limits<int64_t>::max() / bytes;
  if (slots - 1 > (max_elems - row) / stride) return false;
  return (slots - 1) * stride + row <= capacity;
}
}  // namespace
static ge::graphStatus TilingMegaGdnDecodeStridedBatchV2(gert::TilingContext* ctx) {
  const auto* attrs = ctx->GetAttrs();
  if (!attrs) return ge::GRAPH_FAILED;
  const auto* slots = attrs->GetAttrPointer<int64_t>(0);
  const auto* conv_stride = attrs->GetAttrPointer<int64_t>(1);
  const auto* ssm_stride = attrs->GetAttrPointer<int64_t>(2);
  const auto* fla = attrs->GetAttrPointer<bool>(3);
  const auto* qkv_stride_attr = attrs->GetAttrPointer<int64_t>(4);
  const auto* z_stride_attr = attrs->GetAttrPointer<int64_t>(5);
  const auto* b_stride_attr = attrs->GetAttrPointer<int64_t>(6);
  const auto* a_stride_attr = attrs->GetAttrPointer<int64_t>(7);
  const auto* dbl_buf_attr = attrs->GetAttrPointer<bool>(8);
  if (!slots || !conv_stride || !ssm_stride || !fla) return ge::GRAPH_FAILED;
  constexpr std::array<ge::DataType, 12> types = {
      ge::DT_BF16, ge::DT_BF16,  ge::DT_BF16,  ge::DT_BF16,  ge::DT_BF16,  ge::DT_BF16,
      ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16};
  for (size_t i = 0; i < types.size(); ++i) {
    if (!ctx->GetInputShape(i) || !ctx->GetInputDesc(i) || ctx->GetInputDesc(i)->GetDataType() != types[i]) {
      return ge::GRAPH_FAILED;
    }
  }
  const auto& conv_w = ctx->GetInputShape(4)->GetStorageShape();
  const auto& a_log = ctx->GetInputShape(6)->GetStorageShape();
  const auto& read_idx = ctx->GetInputShape(9)->GetStorageShape();
  if (conv_w.GetDimNum() != 2 || conv_w.GetDim(0) != 4 || a_log.GetDimNum() != 1 || read_idx.GetDimNum() != 1) {
    return ge::GRAPH_FAILED;
  }
  const int64_t batch = read_idx.GetDim(0);
  const int64_t c = conv_w.GetDim(1);
  const int64_t nv = a_log.GetDim(0);
  if (batch < 1 || batch > 64) return ge::GRAPH_FAILED;
  const int64_t qk = c - nv * 128;
  if (qk < 256 || qk % 256) return ge::GRAPH_FAILED;
  const int64_t nk = qk / 256;
  if (nk < 1 || nk > 16 || (nk & (nk - 1)) || nv % nk || nv / nk < 1 || nv / nk > 4) return ge::GRAPH_FAILED;

  const int64_t qkv_s = (qkv_stride_attr && *qkv_stride_attr > 0) ? *qkv_stride_attr : c;
  const int64_t z_s = (z_stride_attr && *z_stride_attr > 0) ? *z_stride_attr : (nv * 128);
  const int64_t b_s = (b_stride_attr && *b_stride_attr > 0) ? *b_stride_attr : nv;
  const int64_t a_s = (a_stride_attr && *a_stride_attr > 0) ? *a_stride_attr : nv;
  const bool dbl_buf = (dbl_buf_attr != nullptr) && *dbl_buf_attr;

  const auto& q = ctx->GetInputShape(0)->GetStorageShape();
  const auto& z = ctx->GetInputShape(1)->GetStorageShape();
  const auto& b_sh = ctx->GetInputShape(2)->GetStorageShape();
  const auto& a_sh = ctx->GetInputShape(3)->GetStorageShape();
  const bool q_ok = (q.GetDimNum() == 2 && ShapeV2(q, {batch, c}) && qkv_s == c) ||
                    (q.GetDimNum() == 1 && FitsV2(batch, qkv_s, c, 2, q.GetDim(0)));
  const bool z_ok = (z.GetDimNum() == 3 && ShapeV2(z, {batch, nv, 128}) && z_s == nv * 128) ||
                    (z.GetDimNum() == 1 && FitsV2(batch, z_s, nv * 128, 2, z.GetDim(0)));
  const bool b_ok = (b_sh.GetDimNum() == 2 && ShapeV2(b_sh, {batch, nv}) && b_s == nv) ||
                    (b_sh.GetDimNum() == 1 && FitsV2(batch, b_s, nv, 2, b_sh.GetDim(0)));
  const bool a_ok = (a_sh.GetDimNum() == 2 && ShapeV2(a_sh, {batch, nv}) && a_s == nv) ||
                    (a_sh.GetDimNum() == 1 && FitsV2(batch, a_s, nv, 2, a_sh.GetDim(0)));
  if (!q_ok || !z_ok || !b_ok || !a_ok) return ge::GRAPH_FAILED;

  const auto& conv = ctx->GetInputShape(5)->GetStorageShape();
  const auto& ssm = ctx->GetInputShape(8)->GetStorageShape();
  if (conv.GetDimNum() != 1 || ssm.GetDimNum() != 1 || !FitsV2(*slots, *conv_stride, 3 * c, 2, conv.GetDim(0)) ||
      !FitsV2(*slots, *ssm_stride, nv * 128 * 128, 4, ssm.GetDim(0)) ||
      !ShapeV2(ctx->GetInputShape(7)->GetStorageShape(), {nv}) ||
      !ShapeV2(ctx->GetInputShape(10)->GetStorageShape(), {batch}) ||
      !ShapeV2(ctx->GetInputShape(11)->GetStorageShape(), {128})) {
    return ge::GRAPH_FAILED;
  }
  auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
  if (platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND950) return ge::GRAPH_FAILED;
  uint64_t ub = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
  if (ub < 178688) return ge::GRAPH_FAILED;

  MegaGdnDecodeStridedBatchV2TilingData data;
  data.set_batch_size(batch);
  data.set_num_k_heads(nk);
  data.set_num_v_heads(nv);
  data.set_num_slots(*slots);
  data.set_conv_slot_stride(*conv_stride);
  data.set_ssm_slot_stride(*ssm_stride);
  data.set_qkv_row_stride(qkv_s);
  data.set_z_row_stride(z_s);
  data.set_b_row_stride(b_s);
  data.set_a_row_stride(a_s);
  data.SaveToBuffer(ctx->GetRawTilingData()->GetData(), ctx->GetRawTilingData()->GetCapacity());
  ctx->GetRawTilingData()->SetDataSize(data.GetDataSize());
  if (dbl_buf && batch > 1 && !(*fla)) {
    ctx->SetTilingKey(21);
  } else {
    ctx->SetTilingKey((batch == 1 ? 2 : 1) + (*fla ? 0 : 10));
  }
  const uint32_t block_dim =
      std::min<uint32_t>(std::max<int64_t>((c / 128) * ((batch + 1) / 2), batch * nv), platform.GetCoreNumAiv());
  if (block_dim == 0 || (batch * nv + block_dim - 1) / block_dim > 64) return ge::GRAPH_FAILED;
  ctx->SetBlockDim(block_dim);
  if (ctx->SetScheduleMode(1) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
  ctx->GetWorkspaceSizes(1)[0] = platform.GetLibApiWorkSpaceSize();
  return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(MegaGdnDecodeStridedBatchV2).Tiling(TilingMegaGdnDecodeStridedBatchV2);
}
