# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Direct-output bridge to the unchanged CANN TND/paged FlashAttn kernel."""

import os
from importlib import import_module

import torch

from vllm_ascend.utils import bootstrap_custom_op_env

_ABI28_LOADED = False


def _ensure_abi28_bridge() -> bool:
    global _ABI28_LOADED
    if hasattr(torch.ops._C_ascend, "has_flash_attn_out_abi28"):
        return bool(torch.ops._C_ascend.has_flash_attn_out_abi28())
    if _ABI28_LOADED:
        return False
    _ABI28_LOADED = True
    so_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "_flash_attn_out_abi28.so")
    if os.path.exists(so_path):
        try:
            torch.ops.load_library(so_path)
            return bool(torch.ops._C_ascend.has_flash_attn_out_abi28())
        except Exception:
            return False
    return False


def get_flash_attn_out_op():
    """Resolve before graph capture; prefer 28-arg CANN 9.2.0 ABI bridge when present."""
    bootstrap_custom_op_env(include_vendor_lib=True)
    if _ensure_abi28_bridge():
        return flash_attn_out_abi28
    try:
        import_module("vllm_ascend.vllm_ascend_C")
    except ImportError:
        return None
    if not hasattr(torch.ops._C_ascend, "has_flash_attn_out") or not torch.ops._C_ascend.has_flash_attn_out():
        return None
    return flash_attn_out


def flash_attn_out_abi28(
    q,
    k,
    v,
    *,
    output,
    block_table,
    cu_seqlens_q,
    cu_seqlens_kv,
    seqused_q,
    seqused_kv,
    sinks,
    metadata,
    softmax_scale,
    mask_mode,
    attn_mask,
    win_left,
    win_right,
    max_seqlen_q,
    max_seqlen_kv,
    layout_q,
    layout_kv,
    layout_out,
    return_softmax_lse,
):
    if (layout_q, layout_kv, layout_out) != ("TND", "PA_BBND", "TND"):
        raise ValueError("flash_attn_out supports TND with PA_BBND caches")
    if cu_seqlens_kv is not None or seqused_q is not None or return_softmax_lse:
        raise ValueError("flash_attn_out requires paged KV lengths and no LSE output")
    torch.ops._C_ascend.flash_attn_out_abi28(
        q,
        k,
        v,
        output,
        block_table,
        cu_seqlens_q,
        seqused_kv,
        sinks,
        attn_mask,
        metadata,
        softmax_scale,
        mask_mode,
        win_left,
        win_right,
        max_seqlen_q,
        max_seqlen_kv,
    )


def flash_attn_out(
    q,
    k,
    v,
    *,
    output,
    block_table,
    cu_seqlens_q,
    cu_seqlens_kv,
    seqused_q,
    seqused_kv,
    sinks,
    metadata,
    softmax_scale,
    mask_mode,
    attn_mask,
    win_left,
    win_right,
    max_seqlen_q,
    max_seqlen_kv,
    layout_q,
    layout_kv,
    layout_out,
    return_softmax_lse,
):
    if (layout_q, layout_kv, layout_out) != ("TND", "PA_BBND", "TND"):
        raise ValueError("flash_attn_out supports TND with PA_BBND caches")
    if cu_seqlens_kv is not None or seqused_q is not None or return_softmax_lse:
        raise ValueError("flash_attn_out requires paged KV lengths and no LSE output")
    torch.ops._C_ascend.flash_attn_out(
        q,
        k,
        v,
        output,
        block_table,
        cu_seqlens_q,
        seqused_kv,
        sinks,
        attn_mask,
        metadata,
        softmax_scale,
        mask_mode,
        win_left,
        win_right,
        max_seqlen_q,
        max_seqlen_kv,
    )
