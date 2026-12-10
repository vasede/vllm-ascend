// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(MegaGdnDecodeStridedBatchV2TilingData)
TILING_DATA_FIELD_DEF(int64_t, batch_size);
TILING_DATA_FIELD_DEF(int64_t, num_k_heads);
TILING_DATA_FIELD_DEF(int64_t, num_v_heads);
TILING_DATA_FIELD_DEF(int64_t, num_slots);
TILING_DATA_FIELD_DEF(int64_t, conv_slot_stride);
TILING_DATA_FIELD_DEF(int64_t, ssm_slot_stride);
TILING_DATA_FIELD_DEF(int64_t, qkv_row_stride);
TILING_DATA_FIELD_DEF(int64_t, z_row_stride);
TILING_DATA_FIELD_DEF(int64_t, b_row_stride);
TILING_DATA_FIELD_DEF(int64_t, a_row_stride);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MegaGdnDecodeStridedBatchV2, MegaGdnDecodeStridedBatchV2TilingData)
}
