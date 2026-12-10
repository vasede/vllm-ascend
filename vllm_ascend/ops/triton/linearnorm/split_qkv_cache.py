# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Qwen BF16 TP4 preprocessing with direct paged-cache writes.

The context entry point follows unified_kv_cache_update's dependency model:
cache/slot tensors are resolved inside the opaque op, never baked into the
model's Dynamo trace. Its Q output orders the subsequent attention read.
The inner tensor-only op explicitly declares both cache mutations.
"""

import torch
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.attention.utils import notify_kv_cache_written
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import (
    triton_split_qkv_rmsnorm_mrope,
)
from vllm_ascend.ops.triton.triton_utils import extract_slice, insert_slice


@triton.jit
def split_qkv_rmsnorm_mrope_cache_kernel(
    qkv_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cache_ptr,
    positions_ptr,
    out_q_ptr,
    out_gate_ptr,
    EPS: tl.constexpr,
    SECTION_T: tl.constexpr,
    SECTION_H: tl.constexpr,
    SECTION_W: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    PLANE_STRIDE: tl.constexpr,
    POSITION_TOKEN_STRIDE: tl.constexpr,
    CACHE_ROW_STRIDE: tl.constexpr,
    CACHE_COL_STRIDE: tl.constexpr,
    CACHE_SIZE: tl.constexpr,
    key_cache_ptr,
    value_cache_ptr,
    slots_ptr,
    BLOCK_SIZE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    K_BLOCK_STRIDE: tl.constexpr,
    K_TOKEN_STRIDE: tl.constexpr,
    K_DIM_STRIDE: tl.constexpr,
    V_BLOCK_STRIDE: tl.constexpr,
    V_TOKEN_STRIDE: tl.constexpr,
    V_DIM_STRIDE: tl.constexpr,
):
    # Qwen3.6-27B TP4 decode: six gated Q heads and one K/V head.
    # Each program owns one head rather than serializing all heads on one AIV.
    token = tl.program_id(0)
    head = tl.program_id(1)
    qkv_ptr += token * 3584
    positions_ptr += token * POSITION_TOKEN_STRIDE
    out_q_ptr += token * 1536
    out_gate_ptr += token * 1536
    slots_ptr += token * SLOT_STRIDE
    if head == 7:
        d = tl.arange(0, 256)
        slot = tl.load(slots_ptr).to(tl.int64)
        offset = (slot // BLOCK_SIZE) * V_BLOCK_STRIDE + (slot % BLOCK_SIZE) * V_TOKEN_STRIDE
        value = tl.load(qkv_ptr + 3328 + d)
        tl.store(value_cache_ptr + offset + d * V_DIM_STRIDE, value, mask=(slot >= 0))
    else:
        is_q = head < 6
        d = tl.arange(0, 256)
        src = tl.where(is_q, head * 512, 3072)
        x = tl.load(qkv_ptr + src + d).to(tl.float32)
        qw = tl.load(q_weight_ptr + d, mask=is_q, other=0)
        kw = tl.load(k_weight_ptr + d, mask=~is_q, other=0)
        weight = tl.where(is_q, qw, kw)
        variance = tl.sum(x * x, 0) / 256
        normalized = (x * (1 / tl.sqrt(variance + EPS))) * weight

        # Select the plane before loading: two cache reads instead of six
        # masked reads plus additions. Cast before arithmetic to preserve the
        # materialized cache lookup's BF16 rounding.
        lane = tl.arange(0, 32)
        if INTERLEAVED:
            h = ((lane % 3) == 1) & (lane <= 3 * SECTION_H)
            w = ((lane % 3) == 2) & (lane <= 3 * SECTION_W)
        else:
            h = (lane >= SECTION_T) & (lane < SECTION_T + SECTION_H)
            w = (lane >= SECTION_T + SECTION_H) & (lane < SECTION_T + SECTION_H + SECTION_W)
        t_pos = tl.load(positions_ptr).to(tl.int64)
        h_pos = tl.load(positions_ptr + PLANE_STRIDE).to(tl.int64)
        w_pos = tl.load(positions_ptr + 2 * PLANE_STRIDE).to(tl.int64)
        position = tl.where(h, h_pos, tl.where(w, w_pos, t_pos))
        position = tl.where(position < 0, position + CACHE_SIZE, position)
        cache_offset = position * CACHE_ROW_STRIDE + lane * CACHE_COL_STRIDE
        cos = tl.load(cache_ptr + cache_offset).to(qkv_ptr.dtype.element_ty).to(tl.float32)
        sin = tl.load(cache_ptr + cache_offset + 32 * CACHE_COL_STRIDE).to(qkv_ptr.dtype.element_ty).to(tl.float32)
        # Rotate only the 64-element prefix; keep the remaining dimensions in
        # place rather than building a full-head partner vector.
        x1 = extract_slice(normalized, offsets=(0,), sizes=(32,), strides=(1,))
        x2 = extract_slice(normalized, offsets=(32,), sizes=(32,), strides=(1,))
        first = (-x2) * sin + x1 * cos
        second = x1 * sin + x2 * cos
        result = insert_slice(normalized, first, offsets=(0,), sizes=(32,), strides=(1,))
        result = insert_slice(result, second, offsets=(32,), sizes=(32,), strides=(1,))
        tl.store(out_q_ptr + head * 256 + d, result, mask=is_q)
        slot = tl.load(slots_ptr, mask=~is_q, other=-1).to(tl.int64)
        offset = (slot // BLOCK_SIZE) * K_BLOCK_STRIDE + (slot % BLOCK_SIZE) * K_TOKEN_STRIDE
        tl.store(key_cache_ptr + offset + d * K_DIM_STRIDE, result, mask=(~is_q) & (slot >= 0))
        gate = tl.load(qkv_ptr + head * 512 + 256 + d, mask=is_q, other=0)
        tl.store(out_gate_ptr + head * 256 + d, gate, mask=is_q)


def split_qkv_cache(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write token rows directly into BF16 PA_BBND caches."""
    if qkv.ndim != 2 or qkv.shape[1] != 3584 or qkv.dtype != torch.bfloat16 or not qkv.is_contiguous():
        raise ValueError("direct cache fusion requires contiguous BF16 QKV with shape [tokens, 3584]")
    num_tokens = qkv.shape[0]
    if any(c.ndim != 4 or c.shape[2:] != (1, 256) or c.dtype != qkv.dtype for c in (key_cache, value_cache)):
        raise ValueError("direct cache fusion requires BF16 [blocks, block_size, 1, 256] caches")
    if key_cache.shape != value_cache.shape or slot_mapping.ndim != 1 or slot_mapping.numel() < num_tokens:
        raise ValueError("cache shapes must agree and slot_mapping must cover every token row")
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError("slot_mapping must contain integer slot indices")
    if positions.ndim not in (1, 2) or (positions.ndim == 2 and positions.shape[0] != 3):
        raise ValueError("positions must have shape [tokens] or [3, tokens]")
    if positions.shape[-1] < num_tokens or cos_sin.ndim != 2 or cos_sin.shape[1] != 64:
        raise ValueError("positions and RoPE cache do not match rotary dimension 64")
    if q_weight.shape != (256,) or k_weight.shape != (256,):
        raise ValueError("Q/K norm weights must have 256 elements")
    if not q_weight.is_contiguous() or not k_weight.is_contiguous():
        raise ValueError("Q/K norm weights must be contiguous")
    if any(
        t.device != qkv.device for t in (q_weight, k_weight, cos_sin, positions, key_cache, value_cache, slot_mapping)
    ):
        raise ValueError("all inputs must reside on the same device")
    q = torch.empty(num_tokens, 1536, dtype=qkv.dtype, device=qkv.device)
    gate = torch.empty_like(q)
    if num_tokens == 0:
        return q, gate
    split_qkv_rmsnorm_mrope_cache_kernel[(num_tokens, 8)](
        qkv,
        q_weight,
        k_weight,
        cos_sin,
        positions,
        q,
        gate,
        eps,
        mrope_section[0],
        mrope_section[1],
        mrope_section[2],
        is_interleaved,
        positions.stride(0) if positions.ndim == 2 else 0,
        positions.stride(-1),
        cos_sin.stride(0),
        cos_sin.stride(1),
        cos_sin.shape[0],
        key_cache,
        value_cache,
        slot_mapping,
        key_cache.shape[1],
        slot_mapping.stride(0),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(3),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(3),
    )
    return q, gate


def split_qkv_cache_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return tuple(torch.empty(qkv.shape[0], 1536, dtype=qkv.dtype, device=qkv.device) for _ in range(2))


def qwen_split_cache(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    layer_name: str,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    o_proj_weight: torch.Tensor | None = None,
    o_proj_ratio: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    metadata, layer, cache, slots = get_attention_context(layer_name)
    if slots is None and metadata is not None:
        slots = metadata.slot_mapping
    is_bbnd_1head = (
        len(cache) == 2
        and cache[0].ndim == 4
        and cache[1].ndim == 4
        and cache[0].shape[2:] == (1, 256)
        and cache[1].shape == cache[0].shape
        and not layer.impl.use_bnsd_kv_cache
    )
    is_bnbd_1head_equiv = False
    if (
        not is_bbnd_1head
        and len(cache) == 2
        and cache[0].ndim == 4
        and cache[1].ndim == 4
        and layer.impl.use_bnsd_kv_cache
        and cache[0].shape[1] == 1
        and cache[0].shape[3] == 256
        and cache[1].shape == cache[0].shape
        and cache[0].is_contiguous()
        and cache[1].is_contiguous()
    ):
        try:
            from vllm_ascend.ascend_config import get_ascend_config
            is_bnbd_1head_equiv = bool(get_ascend_config().ascend_fusion_config.enable_flash_attn_pa_bnbd)
        except Exception:
            is_bnbd_1head_equiv = False
    can_fuse = (
        metadata is not None
        and metadata.num_prefills == 0
        and qkv.ndim == 2
        and qkv.shape[0] > 0
        and qkv.shape[1] == 3584
        and qkv.dtype == torch.bfloat16
        and qkv.is_contiguous()
        and slots is not None
        and slots.ndim == 1
        and slots.numel() >= qkv.shape[0]
        and (is_bbnd_1head or is_bnbd_1head_equiv)
        and cache[0].dtype == qkv.dtype
        and cache[1].dtype == qkv.dtype
    )
    if can_fuse:
        kc_arg = cache[0].view(cache[0].shape[0], cache[0].shape[2], 1, 256) if is_bnbd_1head_equiv else cache[0]
        vc_arg = cache[1].view(cache[1].shape[0], cache[1].shape[2], 1, 256) if is_bnbd_1head_equiv else cache[1]
        q, gate = torch.ops.vllm.ascend_split_qkv_cache(
            qkv,
            q_weight,
            k_weight,
            cos_sin,
            positions,
            kc_arg,
            vc_arg,
            slots,
            eps,
            mrope_section,
            is_interleaved,
        )
        if o_proj_weight is not None and o_proj_ratio > 0:
            from vllm_ascend.ops.mlp_weight_prefetch import _start_prefetch

            _start_prefetch(o_proj_weight, qkv, o_proj_ratio, num_tokens=qkv.shape[0])
    else:
        q, k, v, gate = triton_split_qkv_rmsnorm_mrope(
            qkv,
            q_weight,
            k_weight,
            cos_sin,
            6,
            1,
            256,
            eps,
            mrope_section,
            is_interleaved,
            rope_dim=64,
            has_gate=True,
            o_proj_weight=o_proj_weight,
            o_proj_ratio=o_proj_ratio,
            positions=positions,
        )
        if metadata is not None and len(cache) == 2:
            count = metadata.num_actual_tokens
            DeviceOperator.reshape_and_cache(
                k[:count].view(-1, 1, 256),
                v[:count].view(-1, 1, 256),
                cache[0],
                cache[1],
                slots[:count],
                use_bnsd=layer.impl.use_bnsd_kv_cache,
            )
    if metadata is not None and len(cache) == 2:
        notify_kv_cache_written(layer_name)
    return q, gate


def qwen_split_cache_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    layer_name: str,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    o_proj_weight: torch.Tensor | None = None,
    o_proj_ratio: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return tuple(torch.empty(qkv.shape[0], 1536, dtype=qkv.dtype, device=qkv.device) for _ in range(2))


direct_register_custom_op(
    op_name="ascend_split_qkv_cache",
    op_func=split_qkv_cache,
    fake_impl=split_qkv_cache_fake,
    mutates_args=["key_cache", "value_cache"],
)
direct_register_custom_op(
    op_name="ascend_qwen_split_cache",
    op_func=qwen_split_cache,
    fake_impl=qwen_split_cache_fake,
    # As with unified_kv_cache_update, caches live in ForwardContext. Both
    # returned tensors are consumed by attention/gating, ordering the write.
    # The inner op above exposes the actual cache mutations explicitly.
    mutates_args=[],
)
