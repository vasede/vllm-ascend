# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Pack noninterleaved GDN QKVZ and BA projections in one launch."""

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_BLOCK = 1024
_PERSISTENT_AIV_PROGRAMS = 56


def _use_split_gdn_proj_v3() -> bool:
    from vllm_ascend.ascend_config import get_ascend_config

    try:
        return bool(get_ascend_config().ascend_fusion_config.fusion_ops_gdn_split_proj_v3)
    except RuntimeError:
        return False


@triton.jit
def _split_gdn_projection_kernel(
    qkvz_source,
    ba_source,
    qkv_out,
    z_out,
    b_out,
    a_out,
    QKVZ_ROW_STRIDE: tl.constexpr,
    BA_ROW_STRIDE: tl.constexpr,
    QKV_DIM: tl.constexpr,
    Z_DIM: tl.constexpr,
    BA_HALF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    columns = tile * BLOCK + tl.arange(0, BLOCK)

    qkv = tl.load(qkvz_source + row * QKVZ_ROW_STRIDE + columns, mask=columns < QKV_DIM, other=0)
    z = tl.load(qkvz_source + row * QKVZ_ROW_STRIDE + QKV_DIM + columns, mask=columns < Z_DIM, other=0)
    tl.store(qkv_out + row * QKV_DIM + columns, qkv, mask=columns < QKV_DIM)
    tl.store(z_out + row * Z_DIM + columns, z, mask=columns < Z_DIM)

    b = tl.load(ba_source + row * BA_ROW_STRIDE + columns, mask=columns < BA_HALF, other=0)
    a = tl.load(ba_source + row * BA_ROW_STRIDE + BA_HALF + columns, mask=columns < BA_HALF, other=0)
    tl.store(b_out + row * BA_HALF + columns, b, mask=columns < BA_HALF)
    tl.store(a_out + row * BA_HALF + columns, a, mask=columns < BA_HALF)


@triton.jit
def _split_gdn_proj_v3_tp4_kernel(
    qkvz_source,
    ba_source,
    qkv_out,
    z_out,
    b_out,
    a_out,
    num_tokens,
    QKVZ_ROW_STRIDE: tl.constexpr,
    BA_ROW_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    """2D vectorized persistent split for Qwen3.5-27B TP4 (2560 / 1536 / 12)."""
    pid = tl.program_id(0)
    num_row_blocks = tl.cdiv(num_tokens, BLOCK_M)
    c2048 = tl.arange(0, 2048)[None, :]
    c1024 = tl.arange(0, 1024)[None, :]
    c512 = tl.arange(0, 512)[None, :]
    cba = tl.arange(0, 16)[None, :]
    ba_col_mask = cba < 12

    for blk_idx in range(pid, num_row_blocks, NUM_PROGS):
        rows = blk_idx * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
        rmask = rows < num_tokens

        src_base = qkvz_source + rows * QKVZ_ROW_STRIDE
        qkv_dst = qkv_out + rows * 2560
        z_dst = z_out + rows * 1536

        q0 = tl.load(src_base + c2048, mask=rmask, other=0)
        tl.store(qkv_dst + c2048, q0, mask=rmask)
        q1 = tl.load(src_base + 2048 + c512, mask=rmask, other=0)
        tl.store(qkv_dst + 2048 + c512, q1, mask=rmask)

        z0 = tl.load(src_base + 2560 + c1024, mask=rmask, other=0)
        tl.store(z_dst + c1024, z0, mask=rmask)
        z1 = tl.load(src_base + 3584 + c512, mask=rmask, other=0)
        tl.store(z_dst + 1024 + c512, z1, mask=rmask)

        ba_mask = rmask & ba_col_mask
        ba_base = ba_source + rows * BA_ROW_STRIDE
        b_val = tl.load(ba_base + cba, mask=ba_mask, other=0)
        a_val = tl.load(ba_base + 12 + cba, mask=ba_mask, other=0)
        tl.store(b_out + rows * 12 + cba, b_val, mask=ba_mask)
        tl.store(a_out + rows * 12 + cba, a_val, mask=ba_mask)


@triton.jit
def _split_gdn_proj_v3_generic_kernel(
    qkvz_source,
    ba_source,
    qkv_out,
    z_out,
    b_out,
    a_out,
    num_tokens,
    QKVZ_ROW_STRIDE: tl.constexpr,
    BA_ROW_STRIDE: tl.constexpr,
    QKV_DIM: tl.constexpr,
    Z_DIM: tl.constexpr,
    BA_HALF: tl.constexpr,
    BA_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    """Generic 2D persistent split for arbitrary TP shards (TP2/TP4/TP8)."""
    pid = tl.program_id(0)
    num_row_blocks = tl.cdiv(num_tokens, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)[None, :]
    ba_cols = tl.arange(0, BA_PAD)[None, :]
    ba_col_mask = ba_cols < BA_HALF

    for blk_idx in range(pid, num_row_blocks, NUM_PROGS):
        rows = blk_idx * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
        rmask = rows < num_tokens
        src_base = qkvz_source + rows * QKVZ_ROW_STRIDE
        qkv_dst = qkv_out + rows * QKV_DIM
        z_dst = z_out + rows * Z_DIM

        for off in range(0, QKV_DIM, BLOCK_N):
            c = off + cols
            m = rmask & (c < QKV_DIM)
            v = tl.load(src_base + c, mask=m, other=0)
            tl.store(qkv_dst + c, v, mask=m)

        for off in range(0, Z_DIM, BLOCK_N):
            c = off + cols
            m = rmask & (c < Z_DIM)
            v = tl.load(src_base + QKV_DIM + c, mask=m, other=0)
            tl.store(z_dst + c, v, mask=m)

        ba_mask = rmask & ba_col_mask
        ba_base = ba_source + rows * BA_ROW_STRIDE
        b_val = tl.load(ba_base + ba_cols, mask=ba_mask, other=0)
        a_val = tl.load(ba_base + BA_HALF + ba_cols, mask=ba_mask, other=0)
        tl.store(b_out + rows * BA_HALF + ba_cols, b_val, mask=ba_mask)
        tl.store(a_out + rows * BA_HALF + ba_cols, a_val, mask=ba_mask)


def _split_gdn_projection_impl(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    mixed_qkv: torch.Tensor,
    z: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    qkv_dim: int,
    z_dim: int,
    ba_half: int,
) -> None:
    num_tokens = qkvz.shape[0]
    if (
        num_tokens >= 64
        and qkvz.stride(-1) == 1
        and ba.stride(-1) == 1
        and _use_split_gdn_proj_v3()
    ):
        block_m = 8
        n_progs = min(_PERSISTENT_AIV_PROGRAMS, triton.cdiv(num_tokens, block_m))
        if qkv_dim == 2560 and z_dim == 1536 and ba_half == 12:
            _split_gdn_proj_v3_tp4_kernel[(n_progs,)](
                qkvz,
                ba,
                mixed_qkv,
                z,
                b,
                a,
                num_tokens,
                qkvz.stride(0),
                ba.stride(0),
                BLOCK_M=block_m,
                NUM_PROGS=n_progs,
            )
            return
        ba_pad = triton.next_power_of_2(max(ba_half, 16))
        _split_gdn_proj_v3_generic_kernel[(n_progs,)](
            qkvz,
            ba,
            mixed_qkv,
            z,
            b,
            a,
            num_tokens,
            qkvz.stride(0),
            ba.stride(0),
            QKV_DIM=qkv_dim,
            Z_DIM=z_dim,
            BA_HALF=ba_half,
            BA_PAD=ba_pad,
            BLOCK_M=block_m,
            BLOCK_N=1024,
            NUM_PROGS=n_progs,
        )
        return

    _split_gdn_projection_kernel[(num_tokens, triton.cdiv(max(qkv_dim, z_dim, ba_half), _BLOCK))](
        qkvz,
        ba,
        mixed_qkv,
        z,
        b,
        a,
        qkvz.stride(0),
        ba.stride(0),
        qkv_dim,
        z_dim,
        ba_half,
        _BLOCK,
    )


def _split_gdn_projection_fake(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    mixed_qkv: torch.Tensor,
    z: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    qkv_dim: int,
    z_dim: int,
    ba_half: int,
) -> None:
    return None


direct_register_custom_op(
    op_name="ascend_split_gdn_projection",
    op_func=_split_gdn_projection_impl,
    mutates_args=["mixed_qkv", "z", "b", "a"],
    fake_impl=_split_gdn_projection_fake,
)


def split_gdn_projection(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    qkv_dim: int,
    z_dim: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens = qkvz.shape[0]
    ba_half = ba.shape[-1] // 2
    if num_tokens == 1 and qkvz.stride(-1) == 1 and ba.stride(-1) == 1:
        mixed_qkv = qkvz.narrow(-1, 0, qkv_dim)
        z = qkvz.narrow(-1, qkv_dim, z_dim).reshape(1, z_dim // head_v_dim, head_v_dim)
        b = ba.narrow(-1, 0, ba_half)
        a = ba.narrow(-1, ba_half, ba_half)
        return mixed_qkv, z, b, a

    mixed_qkv = torch.empty((num_tokens, qkv_dim), device=qkvz.device, dtype=qkvz.dtype)
    z = torch.empty((num_tokens, z_dim // head_v_dim, head_v_dim), device=qkvz.device, dtype=qkvz.dtype)
    b = torch.empty((num_tokens, ba_half), device=ba.device, dtype=ba.dtype)
    a = torch.empty_like(b)
    torch.ops.vllm.ascend_split_gdn_projection(qkvz, ba, mixed_qkv, z, b, a, qkv_dim, z_dim, ba_half)
    return mixed_qkv, z, b, a
