#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

from functools import lru_cache, wraps

import torch
import torch_npu
from einops import rearrange
from fla_npu.ops.ascendc import (
    causal_conv1d_fn,
    causal_conv1d_update,
    recurrent_gated_delta_rule,
)
from torch import nn
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.model_executor.utils import replace_parameter
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
from vllm.triton_utils import triton
from vllm.v1.attention.backend import AttentionBackend, AttentionMetadata  # type: ignore
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import record_attention_compute_start
from vllm_ascend.ops.gdn_attn_builder import AscendGDNFusedAttentionBackend
from vllm_ascend.ops.gdn_ba_overlap import can_overlap_gdn_qkvz_ba, gdn_ba_overlap_enabled
from vllm_ascend.ops.mega_gdn_decode import (
    mega_gdn_decode_enabled,
    prepare_mega_gdn_weights,
    run_mega_gdn_decode,
    supports_mega_gdn_decode,
)
from vllm_ascend.ops.qwen_notify_ranges import mark
from vllm_ascend.ops.shared_quant_proj import project_with_shared_quant
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule
from vllm_ascend.ops.triton.fla.fused_qkvzba_split_reshape import fused_qkvzba_split_reshape_cat
from vllm_ascend.ops.triton.fla.split_decode_qkv import split_decode_qkv
from vllm_ascend.ops.triton.fla.split_gdn_projection import split_gdn_projection
from vllm_ascend.ops.triton.fla.utils import clear_ssm_states
from vllm_ascend.ops.triton.fused_gdn_gating_l2norm import (
    fused_gdn_gating_l2norm,
    fusion_matches_l2norm_backend,
)
from vllm_ascend.ops.triton.mamba.causal_conv1d import extract_last_width
from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states, scatter_ssm_states_
from vllm_ascend.utils import attention_calculation_stream, get_weight_prefetch_method

logger = init_logger(__name__)

_PACKED_CONV_WEIGHT_NAME = "ascend_conv1d_weight"


@lru_cache(maxsize=1)
def _gate_norm_fusion_enabled() -> bool:
    """Read the fusion switch once; it cannot change within a process.

    The fused kernel reproduces one specific ``l2norm_fwd`` backend bit for
    bit, so it stays off when ``USE_DEFAULT_FLA_NORM`` selects another one.
    """
    from vllm_ascend.ascend_config import get_ascend_config

    if not get_ascend_config().ascend_fusion_config.fusion_ops_gdn_gate_norm:
        return False
    if not fusion_matches_l2norm_backend():
        logger.warning(
            "ascend_fusion_config.fusion_ops_gdn_gate_norm is set but "
            "USE_DEFAULT_FLA_NORM selects an l2norm backend the fused kernel "
            "does not mirror; keeping the unfused GDN gating path."
        )
        return False
    return True


@lru_cache(maxsize=1)
def _ba_fused_proj_enabled() -> bool:
    """Read the switch once; it cannot change within a process.

    The config field keeps its original name ``enable_gdn_ba_overlap_stream``
    so existing deployment scripts keep working, but the implementation is
    now a single fused matmul, not a side-stream overlap (see below).
    """
    from vllm_ascend.ascend_config import get_ascend_config

    return get_ascend_config().enable_gdn_ba_overlap_stream


def fuse_ba_into_qkvz(attn) -> None:
    """Append ba's output columns to the qkv(z) weight after loading.

    Called from the layer's ``process_weights_after_loading`` hook - after
    checkpoint weights are loaded and BEFORE compilation/capture, so no
    module mutation happens inside a dynamo-traced forward.

    Why NOT multi-stream: two Cube matmuls cannot run concurrently on Ascend
    even on separate streams. ops/kimi_kda.py states it explicitly ("the two
    Cube matmuls remain serialized"); that implementation only overlaps a
    Cube matmul with VECTOR work. Our ba GEMV and the qkv(z) projection are
    both Cube matmuls, so the earlier fork/join never hid the 5us ba kernel;
    it merely added two cross-stream events, one stream switch and two
    record_stream calls per layer (~4us x 48 layers ~= 0.2ms) - exactly the
    measured regression.

    Appending ba's 24 columns to the qkv(z) weight instead puts both
    projections in ONE Cube GEMM: N grows from 4096 to 4120 (+0.6%) and the
    separate 5us ba kernel disappears. No streams, no events, no extra kernel
    launches, bitwise-identical outputs. N stays EXACTLY main_cols+ba_cols:
    padding it was measured slower on every candidate (extra zero rows only
    add MTE2 traffic) and cannot restore MIX_AIC, which needs
    N <= n_aic*128 = 4096 on 950DT.

    Single storage, not two copies: the fused [qkvz | ba] tensor is the ONLY
    allocation. The two source linears' ``weight`` Parameters are rebound to
    views into its first / last rows, preserving their exact shapes (so
    quant_method, state_dict, layerwise reload and weight prefetch keep
    working) while dropping the duplicate ~40MiB qkvz copy - about 2GiB per
    rank over 48 GDN layers at TP4. Because the views share storage with the
    fused buffer, an in-place RL weight update (vLLM's
    ``replace_parameter(..., prefer_copy=True)``) copying into either source
    weight is visible to the GEMM immediately; the old double-copy path
    silently kept a stale fused weight after reload.

    The GEMM is memory-bound (MTE2 weight traffic dominates), so
    ``_next_layer_input_proj_target`` in mlp_weight_prefetch.py prefetches
    ``_fused_qkvz_ba_w`` - the tensor the GEMM actually reads - instead of
    the superseded 4096-row source weight.

    Only plain unquantized, non-LoRA, non-interleaved layouts qualify; if
    rebinding the source weights fails we fall back to keeping both originals
    alongside the fused copy (correct, just one extra copy). Everything else
    silently falls back to the original serial path (never slower than
    baseline).
    """
    if not _ba_fused_proj_enabled() or getattr(attn, "_ba_fused", False):
        return
    if getattr(attn, "gqa_interleaved_layout", False):
        return
    main = getattr(attn, "in_proj_qkv", None)
    if main is None:
        main = getattr(attn, "in_proj_qkvz", None)
    ba = getattr(attn, "in_proj_ba", None)
    if main is None or ba is None:
        return
    # LoRA replaces the linear with a wrapper holding the real weight under
    # base_layer; quant schemes carry separate scales. Both keep serial.
    if hasattr(main, "base_layer") or hasattr(ba, "base_layer"):
        return
    mw, bw = getattr(main, "weight", None), getattr(ba, "weight", None)
    if mw is None or bw is None or mw.dtype != bw.dtype:
        return
    if mw.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return
    if getattr(main, "bias", None) is not None or getattr(ba, "bias", None) is not None:
        return
    if getattr(main, "weight_scale", None) is not None or getattr(ba, "weight_scale", None) is not None:
        return
    main_cols, ba_cols = mw.shape[0], bw.shape[0]
    with torch.no_grad():
        fused_w = torch.cat([mw.detach(), bw.detach()], dim=0).contiguous()
    # Non-persistent buffer: follows .to(device) like the original weights,
    # is visible to dynamo as a plain tensor, and stays out of state_dict.
    attn.register_buffer("_fused_qkvz_ba_w", fused_w, persistent=False)
    attn._main_cols = main_cols
    attn._ba_cols = ba_cols
    attn._ba_fused = True
    # Point the two source Parameters at views of the fused tensor so there is
    # only ONE weight allocation. Rebinding ``.data`` (rather than assigning a
    # fresh Parameter) keeps every attribute vLLM attached to the Parameter -
    # weight_loader, shard offsets, quant scales - intact for layerwise
    # reload, and preserves the Parameter object identity ACL graphs captured.
    # Shapes stay identical, so an in-place RL weight update that copies into
    # either source weight now lands in the fused buffer the GEMM actually
    # reads (the old double-copy path kept a stale fused weight after reload).
    # On any failure keep the originals: correctness, not sharing, is the
    # hard requirement.
    try:
        mw.data = fused_w[:main_cols]
        bw.data = fused_w[main_cols:]
        attn._ba_fused_shared_storage = True
    except (RuntimeError, TypeError, AttributeError, ValueError):
        attn._ba_fused_shared_storage = False


def initialize_fused_ba_weight(layer: nn.Module) -> None:
    """Hook the qkv projection's post-load callback to fuse ba afterwards.

    Same mechanism as ``initialize_packed_conv_weight``: vLLM's loader calls
    ``quant_method.process_weights_after_loading(module)`` on every linear
    after the checkpoint is applied, so chaining onto it puts the fusion
    exactly between weight loading and graph capture - no module mutation
    is ever seen by dynamo. The switch is checked inside
    ``fuse_ba_into_qkvz``, at post-load time, not here: ascend_config is
    unavailable while patches are being imported.
    """
    main = getattr(layer, "in_proj_qkv", None)
    if main is None:
        main = getattr(layer, "in_proj_qkvz", None)
    quant_method = getattr(main, "quant_method", None)
    if quant_method is None:
        return
    process_weights_after_loading = getattr(quant_method, "process_weights_after_loading", None)
    if process_weights_after_loading is None:
        return

    # A quant_method instance may be shared by several linears; install the
    # wrapper once and collect every layer it must fuse, instead of stacking
    # one wrapper per layer on the same instance.
    layers = getattr(quant_method, "_ascend_ba_fuse_layers", None)
    if layers is None:
        layers = []
        quant_method._ascend_ba_fuse_layers = layers

        @wraps(process_weights_after_loading)
        def process_weights_and_fuse(*args, **kwargs):
            result = process_weights_after_loading(*args, **kwargs)
            for target in layers:
                fuse_ba_into_qkvz(target)
            return result

        quant_method.process_weights_after_loading = process_weights_and_fuse
    layers.append(layer)


def _fused_ba_inputs(
    attn,
    hidden_states: torch.Tensor,
    sp_num_tokens: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One GEMM for qkv(z) and ba, returning raw views for the layout splitter.

    The fused weight has exactly ``main_cols + ba_cols`` rows (4120 at TP4),
    so a single 2-way ``split`` (views, no extra kernel) hands the rest of
    the forward the same ``[qkv(z) | ba]`` tensors as the unfused path.

    Module-level on purpose: ``patch_qwen3_5.py`` injects this file's
    ``forward`` onto the *upstream* class by copying individual methods, so
    anything ``forward`` reaches through ``self`` must be on that copy list.
    Plain functions here resolve through the forward's own module globals.
    """
    if sp_num_tokens is not None:
        from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather

        hidden_states = sp_all_gather(hidden_states)[:sp_num_tokens]
    fused = torch.nn.functional.linear(hidden_states, attn._fused_qkvz_ba_w)
    main, ba = fused.split([attn._main_cols, attn._ba_cols], dim=-1)
    # Keep the shared row stride: split_gdn_projection accepts strided inputs
    # and packs QKV, Z, B and A together, including multi-token batches.
    return hidden_states, main, ba


@lru_cache(maxsize=1)
def _get_fla_gdn_prefill_op():
    try:
        from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd  # type: ignore[import-not-found]
    except ImportError:
        return None
    return chunk_gated_delta_rule_fwd


def _get_base_conv1d(layer: nn.Module) -> nn.Module:
    """Return the convolution module owning the base weight.

    LoRA replaces ``conv1d`` with a wrapper while retaining the original
    linear layer in ``base_layer``. The packed parameter must stay on that base
    module so layerwise reload materializes source and derived state together.
    """
    conv1d = layer.conv1d
    return getattr(conv1d, "base_layer", conv1d)


@torch.no_grad()
def _pack_conv_weights(conv1d: nn.Module) -> None:
    """Pack ``[D, 1, W]`` weights into the kernel's ``[W, D]`` layout."""
    source_weight = conv1d.weight
    if source_weight.is_meta:
        return

    packed_param = conv1d.get_parameter(_PACKED_CONV_WEIGHT_NAME)
    packed_weight = (
        source_weight.view(source_weight.size(0), source_weight.size(2))
        .transpose(0, 1)
        .to(device=packed_param.device, dtype=packed_param.dtype)
        .contiguous()
    )
    replace_parameter(
        conv1d,
        _PACKED_CONV_WEIGHT_NAME,
        packed_weight,
        prefer_copy=True,
    )


def initialize_packed_conv_weight(layer: nn.Module) -> None:
    """Register the packed weight and repack it after every source load."""
    conv1d = _get_base_conv1d(layer)
    source_weight = conv1d.weight
    if _PACKED_CONV_WEIGHT_NAME not in conv1d._parameters:
        conv1d.register_parameter(
            _PACKED_CONV_WEIGHT_NAME,
            nn.Parameter(
                torch.empty(
                    source_weight.size(2),
                    source_weight.size(0),
                    dtype=layer.model_config.dtype,
                    device=source_weight.device,
                ),
                requires_grad=False,
            ),
        )

    quant_method = getattr(conv1d, "quant_method", None)
    if quant_method is None:
        return
    process_weights_after_loading = getattr(quant_method, "process_weights_after_loading", None)
    if process_weights_after_loading is None:
        return

    @wraps(process_weights_after_loading)
    def process_weights_and_pack(*args, **kwargs):
        result = process_weights_after_loading(*args, **kwargs)
        _pack_conv_weights(conv1d)
        if mega_gdn_decode_enabled():
            prepare_mega_gdn_weights(layer)
        if conv1d.weight.device.type == "npu" and gdn_ba_overlap_enabled() and layer.tp_size > 0:
            attention_calculation_stream()
        return result

    quant_method.process_weights_after_loading = process_weights_and_pack


def _get_packed_conv_weights(layer: nn.Module) -> torch.Tensor:
    """Return the registered, kernel-layout convolution parameter."""
    return _get_base_conv1d(layer).get_parameter(_PACKED_CONV_WEIGHT_NAME)


def _normalize_causal_cache_indices(cache_indices: torch.Tensor) -> torch.Tensor:
    """Normalize 1D or 2D GDN cache indices to one index per request."""
    if cache_indices.dim() == 1:
        return cache_indices.contiguous()
    if cache_indices.dim() == 2:
        return cache_indices[:, 0].contiguous()
    raise ValueError(f"GDN causal cache_indices must be 1D or 2D, got shape={tuple(cache_indices.shape)}")


def _flatten_recurrent_state_indices(
    state_indices: torch.Tensor,
    total_tokens: int,
    query_start_loc: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce state indices to exactly one entry per recurrent token.

    ``torch_npu.npu_recurrent_gated_delta_rule`` requires
    ``len(ssm_state_indices) == T`` where T is the number of q/k/v rows.
    Block-table-derived index tensors carry one entry per request row, which
    also covers FIA/graph padding rows and requests scheduled with zero
    tokens, while speculative rows carry one entry per draft slot, including
    slots left unused when a sequence capped at max_model_len carries fewer
    than ``num_spec + 1`` query tokens. 1D indices follow the live-rows-first
    convention; 2D indices keep the first ``query_len`` slots of each row.
    """
    if state_indices.ndim == 1:
        # Plain slice: zero device work. The block-table column view is
        # strided and the kernel accepted strided input here before the fix,
        # so forcing contiguity would add a per-layer copy on the hot path.
        return state_indices[:total_tokens]
    num_seqs, num_slots = state_indices.shape
    if total_tokens == num_seqs * num_slots:
        return state_indices.reshape(-1).contiguous()
    if query_start_loc is None:
        raise ValueError("query_start_loc is required to flatten non-uniform speculative state indices")
    # Variable-length speculative sequences: map each token to its
    # (sequence, slot) pair on device. The output length is host-known
    # (total_tokens), so this path stays sync-free, unlike masked_select or
    # a CPU compaction whose output shape depends on device data.
    qsl = query_start_loc[: num_seqs + 1]
    lens = (qsl[1:] - qsl[:-1]).clamp_(min=0, max=num_slots)
    bounds = lens.cumsum(0)
    starts = bounds - lens
    token_ids = torch.arange(total_tokens, device=state_indices.device, dtype=qsl.dtype)
    seq_ids = torch.searchsorted(bounds, token_ids, right=True).clamp_(max=num_seqs - 1)
    slot_ids = (token_ids - starts[seq_ids]).clamp_(min=0, max=num_slots - 1)
    return state_indices[seq_ids, slot_ids].contiguous()


def _split_head_first_conv_output(
    output: torch.Tensor, num_k_heads: int, num_v_heads: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expose FLA's [H, T, D] convolution output as sequence-major Q/K/V.

    Keep the common attention interface [1, T, H, D] for mixed batches,
    the A5 BSND kernel, and fallback backends. These are views, not copies.
    """
    q, k, v = output.split((num_k_heads, num_k_heads, num_v_heads), dim=0)
    return tuple(part.transpose(0, 1).unsqueeze(0) for part in (q, k, v))


def _select_decode_qk(
    split_conv: bool,
    decode_conv_qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    query_non_spec: torch.Tensor,
    key_non_spec: torch.Tensor,
    num_decode_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the decode q/k of a mixed non-spec batch, as section 2.2 does.

    The split-conv1d path hands the decode rows over separately; otherwise they
    are the leading slice of the non-spec tensors.
    """
    if split_conv:
        assert decode_conv_qkv is not None
        return decode_conv_qkv[0], decode_conv_qkv[1]
    return query_non_spec[:, :num_decode_tokens], key_non_spec[:, :num_decode_tokens]


def _rearrange_decode_qkv(
    mixed_qkv: torch.Tensor,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expose contiguous token-major Q/K/V without an intermediate concat.

    Multi-token split views can have gaps between rows, so copy the three
    components into contiguous buffers in one launch. Single-token views
    need no copy.
    """
    num_tokens = mixed_qkv.shape[0]
    if num_tokens > 1 and mixed_qkv.device.type == "npu":
        return split_decode_qkv(mixed_qkv, key_dim, value_dim, head_k_dim, head_v_dim)
    query, key, value = mixed_qkv.split((key_dim, key_dim, value_dim), dim=-1)
    return (
        query.contiguous().view(1, num_tokens, key_dim // head_k_dim, head_k_dim),
        key.contiguous().view(1, num_tokens, key_dim // head_k_dim, head_k_dim),
        value.contiguous().view(1, num_tokens, value_dim // head_v_dim, head_v_dim),
    )


class AscendGatedDeltaNetAttention(GatedDeltaNetAttention):
    @torch.no_grad()
    def _pack_conv_weights(self) -> None:
        """Refresh the kernel-layout convolution parameter in place."""
        _pack_conv_weights(_get_base_conv1d(self))

    # Cached fused-op availability probe result, shared across all layers so the
    # smoke call runs at most once per process.
    _fused_chunk_available: bool | None = None

    @classmethod
    def _probe_fused_chunk(cls) -> bool:
        """Whether ``torch_npu.npu_chunk_gated_delta_rule`` can actually be used.

        The interface must exist AND a minimal smoke call must succeed (the op is
        unavailable on some CANN builds / devices). Any failure disables the
        fused path so we fall back to the Triton pipeline. The result is cached
        on the class, so only the first layer runs the smoke call.
        """
        if cls._fused_chunk_available is not None:
            return cls._fused_chunk_available

        if not hasattr(torch_npu, "npu_chunk_gated_delta_rule"):
            cls._fused_chunk_available = False
            return False

        # TODO(2026/8/6): The A5‑specific implementation is not available in the official release.
        # Invoking npu_chunk_gated_delta_rule will result in errors.
        # Remove this conditional block after the new A5 CANN package is released.
        try:
            # Minimal smoke call matching the op constraints (Dk == Dv == 128,
            # Nv % Nk == 0). B=1, one short sequence.
            device = torch.npu.current_device()
            dk = dv = 128
            nk, nv, seqlen = 1, 1, 64
            q = torch.zeros((seqlen, nk, dk), dtype=torch.bfloat16, device=device)
            k = torch.zeros((seqlen, nk, dk), dtype=torch.bfloat16, device=device)
            v = torch.zeros((seqlen, nv, dv), dtype=torch.bfloat16, device=device)
            beta = torch.full((seqlen, nv), 0.5, dtype=torch.bfloat16, device=device)
            g = torch.full((seqlen, nv), -0.1, dtype=torch.float32, device=device)
            initial_state = torch.zeros((1, nv, dv, dk), dtype=torch.bfloat16, device=device)
            actual_seq_lengths = torch.tensor([seqlen], dtype=torch.int32, device=device)
            torch_npu.npu_chunk_gated_delta_rule(
                q,
                k,
                v,
                beta=beta,
                initial_state=initial_state,
                actual_seq_lengths=actual_seq_lengths,
                scale=dk**-0.5,
                g=g,
            )
            torch.npu.synchronize()
            cls._fused_chunk_available = True
        except Exception:
            cls._fused_chunk_available = False
        return cls._fused_chunk_available

    @classmethod
    def _supports_host_metadata_prefill(cls) -> bool:
        """Whether an available fused prefill path only needs host metadata."""
        use_fla_gdn_prefill = get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_PREFILL)
        if use_fla_gdn_prefill and _get_fla_gdn_prefill_op() is not None:
            return True
        return cls._probe_fused_chunk()

    @staticmethod
    def _chunk_gated_delta_rule_fused(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused prefill path using ``torch_npu.npu_chunk_gated_delta_rule``.

        Drop-in replacement for the Triton ``chunk_gated_delta_rule`` pipeline
        (chunk_scaled_dot_kkt_fwd + solve_tril + recompute_w_u_fwd + ...).
        The fused CANN operator expects TND layout and does NOT apply q/k L2 norm
        or the chunk-local cumsum of ``g`` internally, so q/k are normalized here
        and the raw ``g`` is passed through.

        Args:
            q, k: ``[1, T, Nk, Dk]``   v: ``[1, T, Nv, Dv]``
            g, beta: ``[1, T, Nv]``    g is fp32 (<=0), beta is (0, 1).
            initial_state: ``[N, Nv, Dv, Dk]`` — same layout as ``ssm_state``,
                no transpose required.
            cu_seqlens: cumulative prefill query start locations ``[N+1]``.
            scale: query scaling factor (``Dk ** -0.5``).

        Returns:
            o: ``[1, T, Nv, Dv]`` and final_state: ``[N, Nv, Dv, Dk]``.
        """
        # TND layout: drop the leading batch dim (batch size is always 1 here).
        q = l2norm_fwd(q.contiguous()).squeeze(0).contiguous()  # [T, Nk, Dk]
        k = l2norm_fwd(k.contiguous()).squeeze(0).contiguous()  # [T, Nk, Dk]
        v = v.squeeze(0).contiguous()  # [T, Nv, Dv]
        g = g.squeeze(0).to(torch.float32).contiguous()  # [T, Nv]
        beta = beta.squeeze(0).to(v.dtype).contiguous()  # [T, Nv]

        # The fused op only supports a bfloat16 initial_state, while ssm_state may
        # be float32 (the recurrent path keeps fp32 state). Cast to bf16 here.
        initial_state = initial_state.to(torch.bfloat16).contiguous()

        # actual_seq_lengths is per-batch sequence length [N] (per the interface
        # doc), derived from the cumulative query_start_loc.
        actual_seq_lengths = torch.diff(cu_seqlens).to(torch.int32)

        o, final_state = torch_npu.npu_chunk_gated_delta_rule(
            q,
            k,
            v,
            beta=beta,
            initial_state=initial_state,
            actual_seq_lengths=actual_seq_lengths,
            scale=scale,
            g=g,
        )
        return o.unsqueeze(0), final_state

    def _split_ba_for_tp(self, ba: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self, "split_ba"):
            return self.split_ba(ba)
        return ba.chunk(2, dim=-1)

    def get_state_shape(
        self,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            self.tp_size,
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            self.conv_kernel_size,
            self.num_spec,
        )

    def _warmup_prefill_kernels(self, qkv_or_qkvz: torch.Tensor, v_dim: int) -> None:
        return

    def _warmup_prefill_kernels_v0202(self, mixed_qkv: torch.Tensor) -> None:
        return

    def get_attn_backend(self) -> type[AttentionBackend]:
        return AscendGDNFusedAttentionBackend

    def forward(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor = None,
        sp_num_tokens: int | None = None,
    ):
        """
        Forward pass with three parts:
        1. Input projection
        2. Core attention (custom op)
        3. Output projection

        ``sp_num_tokens`` is the full sequence's token count. Passing it means
        ``hidden_states`` holds only this rank's sequence-parallel shard, and
        the input projection all-gathers the rest - after its quantize, so the
        collective carries one byte per element instead of two. Everything
        from the core attention on sees the full rows either way.
        """
        num_tokens = sp_num_tokens if sp_num_tokens is not None else hidden_states.size(0)
        if hasattr(self, "in_proj_qkv"):
            if getattr(self, "_ba_fused", False):
                hidden_states, mixed_qkv, ba = _fused_ba_inputs(self, hidden_states, sp_num_tokens)
                z = self.in_proj_z(hidden_states)[0]
            else:
                mixed_qkv, ba, z = project_with_shared_quant(
                    self, hidden_states, ("in_proj_qkv", "in_proj_ba", "in_proj_z"), sp_num_tokens
                )
            b, a = self._split_ba_for_tp(ba)
            b = b.contiguous()
            a = a.contiguous()
            z = z.reshape(z.size(0), -1, self.head_v_dim)
        else:
            if not self.gqa_interleaved_layout:
                if getattr(self, "_ba_fused", False):
                    # With qkv splitting disabled this is one [QKVZ | BA]
                    # GEMM. Prefer it over the legacy two-projection overlap.
                    hidden_states, mixed_qkvz, ba = _fused_ba_inputs(self, hidden_states, sp_num_tokens)
                elif sp_num_tokens is None and can_overlap_gdn_qkvz_ba(self, hidden_states):
                    mixed_qkvz, ba = torch.ops.vllm.ascend_gdn_qkvz_ba_projection(
                        hidden_states, self.in_proj_qkvz.weight, self.in_proj_ba.weight, self.prefix
                    )
                else:
                    mixed_qkvz, ba = project_with_shared_quant(
                        self, hidden_states, ("in_proj_qkvz", "in_proj_ba"), sp_num_tokens
                    )
                num_tokens = mixed_qkvz.size(0)
                qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
                z_size = self.value_dim // self.tp_size
                if (
                    mixed_qkvz.device.type == "npu"
                    and mixed_qkvz.stride(-1) == 1
                    and ba.stride(-1) == 1
                    and not (self.disable_tp_for_ba_proj and self.tp_size > 1)
                ):
                    if mega_gdn_decode_enabled() and self.num_spec == 0:
                        core_attn_out = torch.empty(
                            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                            dtype=hidden_states.dtype,
                            device=hidden_states.device,
                        )
                        mark(getattr(self, "_sk_incoming", None), begin=False)
                        torch.ops.vllm.ascend_gdn_core_with_projection(mixed_qkvz, ba, core_attn_out, self.prefix)
                        mark(getattr(self, "_sk_outgoing", None), begin=True)
                        out, _ = self.out_proj(core_attn_out.flatten(-2))
                        if output is not None:
                            output[:num_tokens] = out
                        return out
                    mixed_qkv, z, b, a = split_gdn_projection(mixed_qkvz, ba, qkv_size, z_size, self.head_v_dim)
                else:
                    mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
                    z = z.reshape(z.size(0), -1, self.head_v_dim)
                    b, a = self._split_ba_for_tp(ba)
                    b = b.contiguous()
                    a = a.contiguous()
            else:
                projected_states_qkvz, projected_states_ba = project_with_shared_quant(
                    self, hidden_states, ("in_proj_qkvz", "in_proj_ba"), sp_num_tokens
                )
                num_tokens = projected_states_qkvz.size(0)

                mixed_qkv, z, b, a = fused_qkvzba_split_reshape_cat(
                    projected_states_qkvz,
                    projected_states_ba,
                    triton.cdiv(self.num_k_heads, self.tp_size),
                    triton.cdiv(self.num_v_heads, self.tp_size),
                    self.head_k_dim,
                    self.head_v_dim,
                )

        # ============================================================
        # Part 2: Core Attention (Custom Op)
        # ============================================================
        # The core writes every actual row. Its padded suffix is initialized
        # inside the core op, where the runtime token count is available.
        core_attn_out = torch.empty(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        mark(getattr(self, "_sk_incoming", None), begin=False)
        if mega_gdn_decode_enabled() and self.num_spec == 0:
            torch.ops.vllm.ascend_gdn_core_with_norm(mixed_qkv, z, b, a, core_attn_out, self.prefix)
            mark(getattr(self, "_sk_outgoing", None), begin=True)
            out, _ = self.out_proj(core_attn_out.flatten(-2))
            if output is not None:
                output[:num_tokens] = out
            return out

        torch.ops.vllm.qwen_gdn_attention_core(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            self.prefix,
            False,
        )

        # ============================================================
        # Part 3: Output Projection
        # ============================================================
        z_shape_og = z.shape
        # Reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        # The core op starts out_proj prefetch. This norm joins the prefetch
        # stream after its computation, immediately before the weight reader.
        prefetch_method = get_weight_prefetch_method()
        out_proj_ratio = (
            prefetch_method.get_attn_prefetch_ratio("linear_attention", "o")
            if prefetch_method is not None
            else 0.0
        )
        if out_proj_ratio > 0:
            core_attn_out = torch.ops.vllm.prefetch_gated_norm(
                core_attn_out,
                z,
                self.norm.weight,
                self.out_proj.weight,
                self.norm.eps,
                -1 if self.norm.group_size is None else self.norm.group_size,
                self.norm.norm_before_gate,
                out_proj_ratio,
                num_tokens,
            )
        else:
            core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = rearrange(core_attn_out, "... h d -> ... (h d)")
        mark(getattr(self, "_sk_outgoing", None), begin=True)
        out, _ = self.out_proj(core_attn_out)
        if output is not None:
            output[:num_tokens] = out
        return out

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        mega_z: torch.Tensor | None = None,
    ):
        """
        Core attention computation (called by custom op).
        """
        # Launch inside the existing mutating core custom op so compilation
        # cannot discard or move this fork past the core computation.
        from vllm_ascend.ops.mlp_weight_prefetch import _start_prefetch

        method = get_weight_prefetch_method()
        ratio = method.get_attn_prefetch_ratio("linear_attention", "o") if method is not None else 0.0
        if ratio > 0:
            _start_prefetch(self.out_proj.weight, mixed_qkv, ratio, num_tokens=mixed_qkv.shape[0])

        forward_context = get_forward_context()
        attn_metadata: AttentionMetadata = forward_context.attn_metadata

        if attn_metadata is None:
            # V1 profile run
            core_attn_out.zero_()
            return

        # Layerwise KV pool hooks must stay inside the custom op body: the
        # forward() caller region is traced by Dynamo in fullgraph mode, and
        # these side effects (thread locks, connector waits) would break the
        # graph. Waiting here still orders the deferred mamba state copy and
        # the layer load before conv/attention kernels touch mamba state.
        wait_for_kv_layer_from_connector(self.prefix)
        record_attention_compute_start()

        assert isinstance(attn_metadata, dict)
        attn_metadata = attn_metadata[self.prefix]
        assert isinstance(attn_metadata, GDNAttentionMetadata)
        spec_sequence_masks = attn_metadata.spec_sequence_masks
        spec_token_indx = attn_metadata.spec_token_indx
        non_spec_token_indx = attn_metadata.non_spec_token_indx
        spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor  # noqa: E501
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        self_kv_cache = self.kv_cache
        ssm_state = self_kv_cache[1]
        num_actual_tokens = attn_metadata.num_actual_tokens
        if num_actual_tokens < core_attn_out.shape[0]:
            core_attn_out[num_actual_tokens:].zero_()

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]

        # 1. Convolution sequence transformation
        conv_weights_T = _get_packed_conv_weights(self)
        if mega_z is not None:
            z_decode = mega_z[:num_actual_tokens]
            if supports_mega_gdn_decode(self, attn_metadata, mixed_qkv, z_decode, b, a, conv_weights_T, core_attn_out):
                run_mega_gdn_decode(self, attn_metadata, mixed_qkv, z_decode, b, a, conv_weights_T, core_attn_out)
                maybe_save_kv_layer_to_connector("", [])
                return True
        if not mixed_qkv.is_contiguous():
            mixed_qkv = mixed_qkv.contiguous()
        if not b.is_contiguous():
            b = b.contiguous()
        if not a.is_contiguous():
            a = a.contiguous()
        if spec_sequence_masks is not None:
            if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                mixed_qkv_spec = mixed_qkv
                mixed_qkv_non_spec = None
            else:
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
        else:
            mixed_qkv_spec = None
            mixed_qkv_non_spec = mixed_qkv

        # FLA's head-first convolution requires one common Q/K/V head width.
        # Other models retain the existing flat-output path.
        conv_head_num = 0
        if self.head_k_dim == self.head_v_dim and self.head_k_dim % 16 == 0:
            conv_head_num = (2 * self.num_k_heads + self.num_v_heads) // self.tp_size

        # 1.1: Process the multi-query part
        if spec_sequence_masks is not None:
            spec_causal_conv1d_meta = attn_metadata.spec_decode_metadata.spec_causal_conv1d
            spec_query_start_loc_device = spec_causal_conv1d_meta.query_start_loc
            output_spec = torch.empty_like(mixed_qkv_spec)
            output_spec = causal_conv1d_update(
                mixed_qkv_spec,
                self_kv_cache[0],
                conv_weights_T,
                bias=self.conv1d.bias,
                activation="silu" if self.activation else None,
                conv_state_indices=_normalize_causal_cache_indices(spec_causal_conv1d_meta.cache_indices),
                num_accepted_tokens=spec_causal_conv1d_meta.num_accepted_tokens,
                query_start_loc=spec_query_start_loc_device,
                max_query_len=self.num_spec + 1,
                null_block_id=0,
                out=output_spec,
            )
            mixed_qkv_spec = output_spec

        # Ordinary mixed batches keep decode token-major while prefill can
        # use head-first convolution output. PCP retains its collective path.
        split_conv = (
            spec_sequence_masks is None
            and attn_metadata.num_prefills > 0
            and attn_metadata.num_decodes > 0
            and get_pcp_group().world_size == 1
        )
        decode_conv_qkv = None

        # 1.2: Process the remaining part
        if attn_metadata.num_prefills > 0:
            if mixed_qkv_non_spec is not None:
                non_spec_causal_conv1d_meta = attn_metadata.non_spec_prefill_metadata.causal_conv1d
                query_start_loc_opt = non_spec_causal_conv1d_meta.query_start_loc
                cache_indices_opt = non_spec_causal_conv1d_meta.cache_indices
                initial_state_mode_opt = non_spec_causal_conv1d_meta.initial_state_mode
                if get_pcp_group().world_size > 1:
                    non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
                    assert non_spec_query_start_loc is not None
                    non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor
                    width = self.conv_kernel_size
                    state_len = width - 1
                    num_seqs = non_spec_query_start_loc.shape[0] - 1
                    prefill_seq_offset = max(0, num_seqs - attn_metadata.num_prefills)
                    prefill_cache_indices = non_spec_state_indices_tensor[prefill_seq_offset:]
                    mixed_qkv_non_spec_T = mixed_qkv_non_spec.transpose(0, 1)
                    last_width_prefill_x = extract_last_width(
                        mixed_qkv_non_spec_T, non_spec_query_start_loc[prefill_seq_offset:], state_len
                    )
                    pcp_rank = get_pcp_group().rank_in_group
                    all_last_width_prefill_x = get_pcp_group().all_gather(
                        last_width_prefill_x.unsqueeze(0).contiguous(), 0
                    )
                    if pcp_rank > 0 and prefill_cache_indices.shape[0] > 0:
                        self_kv_cache[0][prefill_cache_indices, :state_len, :] = all_last_width_prefill_x[
                            pcp_rank - 1, ...
                        ].transpose(-1, -2)
                    mixed_qkv_non_spec_output = causal_conv1d_fn(
                        mixed_qkv_non_spec,
                        conv_weights_T,
                        self.conv1d.bias,
                        conv_states=self_kv_cache[0],
                        query_start_loc=query_start_loc_opt,
                        cache_indices=_normalize_causal_cache_indices(cache_indices_opt),
                        has_initial_state=initial_state_mode_opt,
                        activation="silu" if self.activation else None,
                        pad_slot_id=PAD_SLOT_ID,
                        null_block_id=0,
                        head_num=conv_head_num,
                    )
                    mixed_qkv_non_spec = mixed_qkv_non_spec_output
                    if prefill_cache_indices.shape[0] > 0:
                        self_kv_cache[0][prefill_cache_indices, :state_len, :] = all_last_width_prefill_x[
                            -1, ...
                        ].transpose(-1, -2)
                else:
                    if split_conv:
                        num_decodes = attn_metadata.num_decodes
                        num_decode_tokens = attn_metadata.num_decode_tokens
                        decode_meta = attn_metadata.non_spec_decode_metadata.causal_conv1d
                        decode_input = mixed_qkv_non_spec[:num_decode_tokens]
                        decode_output = causal_conv1d_update(
                            decode_input,
                            self_kv_cache[0],
                            conv_weights_T,
                            bias=self.conv1d.bias,
                            activation="silu" if self.activation else None,
                            conv_state_indices=_normalize_causal_cache_indices(decode_meta.cache_indices[:num_decodes]),
                            query_start_loc=decode_meta.query_start_loc[: num_decodes + 1],
                            max_query_len=1,
                            null_block_id=0,
                            out=torch.empty_like(decode_input),
                        )
                        decode_conv_qkv = _rearrange_decode_qkv(
                            decode_output,
                            self.key_dim // self.tp_size,
                            self.value_dim // self.tp_size,
                            self.head_k_dim,
                            self.head_v_dim,
                        )
                        mixed_qkv_non_spec = mixed_qkv_non_spec[num_decode_tokens:]
                        query_start_loc_opt = attn_metadata.prefill_query_start_loc
                        cache_indices_opt = cache_indices_opt[num_decodes:]
                        if initial_state_mode_opt is not None:
                            initial_state_mode_opt = initial_state_mode_opt[num_decodes:]
                    mixed_qkv_non_spec_output = causal_conv1d_fn(
                        mixed_qkv_non_spec,
                        conv_weights_T,
                        self.conv1d.bias,
                        conv_states=self_kv_cache[0],
                        query_start_loc=query_start_loc_opt,
                        cache_indices=_normalize_causal_cache_indices(cache_indices_opt),
                        has_initial_state=initial_state_mode_opt,
                        activation="silu" if self.activation else None,
                        pad_slot_id=PAD_SLOT_ID,
                        null_block_id=0,
                        head_num=conv_head_num,
                    )
                    mixed_qkv_non_spec = mixed_qkv_non_spec_output
        elif attn_metadata.num_decodes > 0:
            non_spec_causal_conv1d_meta = attn_metadata.non_spec_decode_metadata.causal_conv1d
            non_spec_query_start_loc_device = non_spec_causal_conv1d_meta.query_start_loc
            output_non_spec = torch.empty_like(mixed_qkv_non_spec)
            output_non_spec = causal_conv1d_update(
                mixed_qkv_non_spec,
                self_kv_cache[0],
                conv_weights_T,
                bias=self.conv1d.bias,
                activation="silu" if self.activation else None,
                conv_state_indices=_normalize_causal_cache_indices(non_spec_causal_conv1d_meta.cache_indices),
                query_start_loc=non_spec_query_start_loc_device,
                max_query_len=1,
                null_block_id=0,
                out=output_non_spec,
            )
            mixed_qkv_non_spec = output_non_spec
        else:
            mixed_qkv_non_spec = None

        if mixed_qkv_spec is not None:
            query_spec, key_spec, value_spec = _rearrange_decode_qkv(
                mixed_qkv_spec,
                self.key_dim // self.tp_size,
                self.value_dim // self.tp_size,
                self.head_k_dim,
                self.head_v_dim,
            )
        else:
            query_spec, key_spec, value_spec = None, None, None
        if attn_metadata.num_prefills > 0 and mixed_qkv_non_spec is not None and conv_head_num:
            query_non_spec, key_non_spec, value_non_spec = _split_head_first_conv_output(
                mixed_qkv_non_spec,
                self.num_k_heads // self.tp_size,
                self.num_v_heads // self.tp_size,
            )
        elif attn_metadata.num_prefills == 0 and mixed_qkv_non_spec is not None:
            query_non_spec, key_non_spec, value_non_spec = _rearrange_decode_qkv(
                mixed_qkv_non_spec,
                self.key_dim // self.tp_size,
                self.value_dim // self.tp_size,
                self.head_k_dim,
                self.head_v_dim,
            )
        else:
            query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(mixed_qkv_non_spec)

        # 2. Recurrent attention
        # Any spec batch fuses, mixed included. The kernel sizes the gate
        # (num_tokens) and the norms (norm_rows) from separate arguments and the
        # two sections touch disjoint tensors, so a/b may span the whole batch
        # while q/k only hold the spec tokens. The gate therefore stays
        # full-batch exactly as in the unfused path, and the index_select below
        # slices the fused gate the same way it sliced the unfused one.
        fuse_gate_norm = (
            _gate_norm_fusion_enabled()
            and spec_sequence_masks is not None
            and query_spec is not None
            and key_spec is not None
        )
        # With MTP off the decode rows travel as non-spec tensors instead, and
        # their l2norm sits further down (2.2 for a mixed batch, 2.3 for a pure
        # decode one). Both have their q/k ready here, so the same single launch
        # applies; only the tensor it normalizes differs.
        #
        # A mixed non-spec batch normalizes just the decode slice: the prefill
        # half gets its l2norm inside chunk_gated_delta_rule
        # (use_qk_l2norm_in_kernel=True), not as a separate launch.
        fuse_decode_gate_norm = (
            _gate_norm_fusion_enabled()
            and spec_sequence_masks is None
            and attn_metadata.num_decodes > 0
            and query_non_spec is not None
            and key_non_spec is not None
        )
        fuse_mixed_decode = fuse_decode_gate_norm and attn_metadata.num_prefills > 0
        fuse_pure_decode = fuse_decode_gate_norm and attn_metadata.num_prefills == 0
        # Set by the mixed path so 2.2 picks up the already-normalized decode q/k.
        fused_decode_qk = None
        if fuse_gate_norm:
            g, beta, query_spec, key_spec = fused_gdn_gating_l2norm(
                self.A_log, a, b, self.dt_bias, query_spec, key_spec
            )
        elif fuse_pure_decode:
            # a/b were sliced to num_actual_tokens above, which for a pure decode
            # batch is exactly the decode rows, so both extents agree.
            g, beta, query_non_spec, key_non_spec = fused_gdn_gating_l2norm(
                self.A_log, a, b, self.dt_bias, query_non_spec, key_non_spec
            )
        elif fuse_mixed_decode:
            decode_q, decode_k = _select_decode_qk(
                split_conv, decode_conv_qkv, query_non_spec, key_non_spec, attn_metadata.num_decode_tokens
            )
            g, beta, fused_q, fused_k = fused_gdn_gating_l2norm(
                self.A_log, a, b, self.dt_bias, decode_q.contiguous(), decode_k.contiguous()
            )
            fused_decode_qk = (fused_q, fused_k)
        else:
            g, beta = DeviceOperator.fused_gdn_gating(self.A_log, a, b, self.dt_bias)
        if spec_sequence_masks is not None:
            if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                g_spec = g
                beta_spec = beta
                g_non_spec = None
                beta_non_spec = None
            else:
                g_spec = g.index_select(1, spec_token_indx)
                beta_spec = beta.index_select(1, spec_token_indx)
                g_non_spec = g.index_select(1, non_spec_token_indx)
                beta_non_spec = beta.index_select(1, non_spec_token_indx)
        else:
            g_spec = None
            beta_spec = None
            g_non_spec = g
            beta_non_spec = beta

        split_non_spec = (
            spec_sequence_masks is None and attn_metadata.num_prefills > 0 and attn_metadata.num_decodes > 0
        )
        num_decode_tokens = attn_metadata.num_decode_tokens

        # 2.1: Process the multi-query part
        if spec_sequence_masks is not None:
            actual_seq_lengths = attn_metadata.spec_decode_metadata.actual_seq_lengths
            if not fuse_gate_norm:
                query_spec = l2norm_fwd(query_spec)
                key_spec = l2norm_fwd(key_spec)
            core_attn_out_spec = recurrent_gated_delta_rule(
                query_spec.squeeze(0),
                key_spec.squeeze(0),
                value_spec.squeeze(0),
                ssm_state,
                g=g_spec.squeeze(0),
                beta=beta_spec.squeeze(0),
                scale=key_spec.shape[-1] ** -0.5,
                actual_seq_lengths=actual_seq_lengths,
                ssm_state_indices=_flatten_recurrent_state_indices(
                    spec_state_indices_tensor,
                    query_spec.shape[1],
                    spec_causal_conv1d_meta.query_start_loc,
                ),
                num_accepted_tokens=spec_causal_conv1d_meta.num_accepted_tokens.to(torch.int32),
            ).unsqueeze(0)
        else:
            core_attn_out_spec, last_recurrent_state = None, None

        # 2.2: Process non-spec-decode part in mixed non-spec batches
        if split_non_spec:
            assert g_non_spec is not None
            assert beta_non_spec is not None
            if split_conv:
                assert decode_conv_qkv is not None
                query_decode, key_decode, value_decode = decode_conv_qkv
            else:
                query_decode = query_non_spec[:, :num_decode_tokens]
                key_decode = key_non_spec[:, :num_decode_tokens]
                value_decode = value_non_spec[:, :num_decode_tokens]
            actual_seq_lengths = attn_metadata.non_spec_decode_metadata.actual_seq_lengths
            if fused_decode_qk is not None:
                query_decode, key_decode = fused_decode_qk
            else:
                query_decode = l2norm_fwd(query_decode.contiguous())
                key_decode = l2norm_fwd(key_decode.contiguous())
            core_attn_out_decode = recurrent_gated_delta_rule(
                query_decode.squeeze(0),
                key_decode.squeeze(0),
                value_decode.squeeze(0),
                ssm_state,
                g=g_non_spec[:, :num_decode_tokens].squeeze(0),
                beta=beta_non_spec[:, :num_decode_tokens].squeeze(0),
                scale=key_decode.shape[-1] ** -0.5,
                actual_seq_lengths=actual_seq_lengths,
                ssm_state_indices=_flatten_recurrent_state_indices(
                    non_spec_state_indices_tensor,
                    num_decode_tokens,
                ),
            ).unsqueeze(0)
        else:
            core_attn_out_decode = None

        # 2.3: Process the remaining part
        if attn_metadata.num_prefills > 0:
            prefill_query_start_loc = attn_metadata.prefill_query_start_loc
            prefill_state_indices = attn_metadata.prefill_state_indices
            prefill_has_initial_state = attn_metadata.prefill_has_initial_state
            assert prefill_query_start_loc is not None
            assert prefill_state_indices is not None
            assert prefill_has_initial_state is not None
            assert g_non_spec is not None
            assert beta_non_spec is not None
            if split_non_spec:
                if not split_conv:
                    query_non_spec = query_non_spec[:, num_decode_tokens:]
                    key_non_spec = key_non_spec[:, num_decode_tokens:]
                    value_non_spec = value_non_spec[:, num_decode_tokens:]
                g_non_spec = g_non_spec[:, num_decode_tokens:]
                beta_non_spec = beta_non_spec[:, num_decode_tokens:]

            use_fla_gdn_prefill = get_pcp_group().world_size == 1 and get_current_hardware_profile().supports(
                HardwareCapability.FLA_GDN_PREFILL
            )
            fla_gdn_prefill_op = _get_fla_gdn_prefill_op() if use_fla_gdn_prefill else None
            # The built-in fused operator is NPU-only. Keep CPU/unit-test
            # dispatch on the Triton-compatible path even when its availability
            # probe was cached globally.
            use_fused_chunk = (
                fla_gdn_prefill_op is None
                and query_non_spec.device.type != "cpu"
                and AscendGatedDeltaNetAttention._probe_fused_chunk()
                and get_pcp_group().world_size == 1
            )
            if fla_gdn_prefill_op is not None:
                initial_state = gather_ssm_states(
                    ssm_state,
                    prefill_state_indices,
                    prefill_has_initial_state,
                )
                (core_attn_out_non_spec, last_recurrent_state) = DeviceOperator.fla_gdn_prefill(
                    q=query_non_spec,
                    k=key_non_spec,
                    v=value_non_spec,
                    g=g_non_spec,
                    beta=beta_non_spec,
                    initial_state=initial_state,
                    scale=key_non_spec.shape[-1] ** -0.5,
                    prebuilt_meta=attn_metadata.non_spec_prefill_metadata.chunk,
                    fused_fwd=fla_gdn_prefill_op,
                )
                scatter_ssm_states_(
                    ssm_state,
                    prefill_state_indices,
                    last_recurrent_state.to(ssm_state.dtype).contiguous(),
                )
            elif use_fused_chunk:
                # Gather only the selected rows. Generic advanced indexing first
                # materializes the complete cache when ssm_state has a padded
                # batch stride under the hybrid KV-cache manager.
                initial_state = gather_ssm_states(
                    ssm_state,
                    prefill_state_indices,
                    prefill_has_initial_state,
                    output_dtype=torch.bfloat16,
                )
                core_attn_out_non_spec, last_recurrent_state = (
                    AscendGatedDeltaNetAttention._chunk_gated_delta_rule_fused(
                        q=query_non_spec,
                        k=key_non_spec,
                        v=value_non_spec,
                        g=g_non_spec,
                        beta=beta_non_spec,
                        initial_state=initial_state,
                        cu_seqlens=prefill_query_start_loc,
                        scale=key_non_spec.shape[-1] ** -0.5,
                    )
                )
                scatter_ssm_states_(
                    ssm_state,
                    prefill_state_indices,
                    last_recurrent_state,
                )
            else:
                initial_state = ssm_state[prefill_state_indices].transpose(-1, -2).contiguous()
                clear_ssm_states(initial_state, prefill_has_initial_state)
                (core_attn_out_non_spec, last_recurrent_state) = chunk_gated_delta_rule(
                    q=query_non_spec,
                    k=key_non_spec,
                    v=value_non_spec,
                    g=g_non_spec,
                    beta=beta_non_spec,
                    initial_state=initial_state,
                    output_final_state=True,
                    cu_seqlens=prefill_query_start_loc,
                    prebuilt_meta=attn_metadata.non_spec_prefill_metadata.chunk,
                    head_first=False,
                    use_qk_l2norm_in_kernel=True,
                )
                ssm_state[prefill_state_indices] = (
                    last_recurrent_state.transpose(-1, -2).contiguous().to(ssm_state.dtype)
                )
            if split_non_spec:
                core_attn_out_non_spec = torch.cat(
                    [core_attn_out_decode, core_attn_out_non_spec],
                    dim=1,
                )
        elif attn_metadata.num_decodes > 0:
            actual_seq_lengths = attn_metadata.non_spec_decode_metadata.actual_seq_lengths
            if not fuse_pure_decode:
                query_non_spec = l2norm_fwd(query_non_spec)
                key_non_spec = l2norm_fwd(key_non_spec)
            core_attn_out_non_spec = recurrent_gated_delta_rule(
                query_non_spec.squeeze(0),
                key_non_spec.squeeze(0),
                value_non_spec.squeeze(0),
                ssm_state,
                g=g_non_spec.squeeze(0) if g_non_spec is not None else g_non_spec,
                beta=beta_non_spec.squeeze(0) if beta_non_spec is not None else beta_non_spec,
                scale=key_non_spec.shape[-1] ** -0.5,
                actual_seq_lengths=actual_seq_lengths,
                ssm_state_indices=_flatten_recurrent_state_indices(
                    non_spec_state_indices_tensor,
                    num_decode_tokens,
                ),
            ).unsqueeze(0)
        else:
            core_attn_out_non_spec, last_recurrent_state = None, None

        # 3. Merge core attention output
        if spec_sequence_masks is not None and core_attn_out_non_spec is not None:
            merged_out = torch.empty(
                (1, num_actual_tokens, *core_attn_out_spec.shape[2:]),
                dtype=core_attn_out_non_spec.dtype,
                device=core_attn_out_non_spec.device,
            )
            merged_out.index_copy_(1, spec_token_indx, core_attn_out_spec)
            merged_out.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)
            core_attn_out[:num_actual_tokens] = merged_out.squeeze(0)
        elif spec_sequence_masks is not None:
            core_attn_out[:num_actual_tokens] = core_attn_out_spec.squeeze(0)
        else:
            core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)
        maybe_save_kv_layer_to_connector("", [])
