# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Dense MLP prefetch with issue ordering contained in compute ops.

Each op returns the real vector computation result consumed by the next
projection. This keeps the prefetch issue in the compiled graph without
aliasing an input or relying on unused, side-effect-only custom ops.
"""

import torch
import torch_npu
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.distributed.parallel_state import get_tp_group
from vllm.utils.torch_utils import direct_register_custom_op
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.ops.attention_gate import sigmoid_mul
from vllm_ascend.ops.gemma_norm_weight import gemma_norm_weight
from vllm_ascend.ops.weight_prefetch import MAX_PREFETCH_WEIGHT_SIZE, layer_idx_from_prefix, layers_of_model_instance
from vllm_ascend.utils import enable_custom_op, get_weight_prefetch_method, npu_stream_switch, prefetch_stream

from vllm_ascend.ops.swiglu_mlp import is_swiglu_mlp_batch, maybe_fused_dense_mlp, packed_swiglu_gate_weight

MLP_PREFETCH_TOKEN_THRESHOLD = 500


def _prefetch_token_threshold() -> int:
    method = get_weight_prefetch_method()
    if method is not None and hasattr(method, "max_prefetch_tokens"):
        return int(method.max_prefetch_tokens)
    return MLP_PREFETCH_TOKEN_THRESHOLD
# This tree has no allreduce_rmsnorm_fusion_pass module; only the constant
# is needed. 512 matches the reference tree's definition.
ALLREDUCE_NORM_FUSE_THRESHOLD = 512


def _uses_all_reduce_prefetch(projection):
    """Only suppress the Norm fallback for projections with a real issue site."""
    from vllm_ascend.ops.linear import AscendRowParallelLinear
    from vllm_ascend.ops.linear_op import MatmulAllreduceRowParallelOp

    if not getattr(projection, "reduce_results", False) or getattr(projection, "tp_size", 0) <= 1:
        return False
    op = getattr(projection, "custom_op", None)
    if isinstance(op, MatmulAllreduceRowParallelOp):
        return True
    return op is None and isinstance(projection, AscendRowParallelLinear) and projection.input_is_parallel


def _attention_gate_up_target(prefix):
    """Resolve only the current decoder's unfused Attention output reduction."""
    method = get_weight_prefetch_method()
    if method is None or not method.use_qwen_dense_mlp_prefetch:
        return None
    if not prefix.endswith((".self_attn.o_proj", ".linear_attn.out_proj")):
        return None
    idx = layer_idx_from_prefix(prefix)
    layers = layers_of_model_instance(_EXTRA_CTX.model_instance)
    if layers is None or idx is None or not 0 <= idx < len(layers):
        return None
    layer = layers[idx]
    attention = (
        getattr(layer, "self_attn", None)
        if prefix.endswith(".self_attn.o_proj")
        else getattr(layer, "linear_attn", None)
    )
    projection = (
        getattr(attention, "o_proj", None)
        if prefix.endswith(".self_attn.o_proj")
        else getattr(attention, "out_proj", None)
    )
    if (
        not _uses_all_reduce_prefetch(projection)
        or projection.prefix != prefix
        or not hasattr(layer.mlp, "gate_up_proj")
    ):
        return None
    ratio = float(method.mlp.prefetch_ratio.get("gate_up", 0))
    return layer.mlp.gate_up_proj.weight, ratio, packed_swiglu_gate_weight(layer.mlp)


def _next_layer_input_proj_target(prefix):
    """Resolve a down_proj to the NEXT decoder layer's input projection.

    The MLP down_proj all-reduce is the last collective of layer N, and the
    next large weight read is layer N+1's input projection, one AddRmsNorm
    later. That is the same fork/consume shape the gate_up prefetch already
    uses at o_proj, so reuse it. Measured at TP4: 22.48us idle window against
    a 17.25us MTE2 for in_proj_qkvz (40MiB).

    If that next layer is a GatedDeltaNet with ba fused into qkv(z), the
    reader is the 4120-row ``_fused_qkvz_ba_w`` buffer, not the 4096-row
    source weight - prefetch the fused buffer so the fetch lands on the
    tensor the GEMM actually reads.
    """
    method = get_weight_prefetch_method()
    if method is None or not method.is_qwen_dense:
        return None
    if not prefix.endswith(".mlp.down_proj"):
        return None
    idx = layer_idx_from_prefix(prefix)
    layers = layers_of_model_instance(_EXTRA_CTX.model_instance)
    if layers is None or idx is None or not 0 <= idx + 1 < len(layers):
        return None
    # Qwen3.5 alternates linear_attention and full_attention layers.
    nxt = layers[idx + 1]
    attention = getattr(nxt, "linear_attn", None) or getattr(nxt, "self_attn", None)
    projection = (
        getattr(attention, "in_proj_qkv", None)
        or getattr(attention, "in_proj_qkvz", None)
        or getattr(attention, "qkv_proj", None)
    )
    # With ba fused into qkv(z) (enable_gdn_ba_overlap_stream) the GEMM reads
    # the 4120-row _fused_qkvz_ba_w buffer, not the 4096-row source weight.
    # Prefetching the source weight would warm a tensor no kernel reads and
    # leave the real one cold in HBM (~5us/layer of extra MTE2 measured on
    # 950DT). Prefer the fused buffer whenever fusion is active.
    fused_weight = getattr(attention, "_fused_qkvz_ba_w", None)
    if fused_weight is not None and getattr(attention, "_ba_fused", False):
        weight = fused_weight
    else:
        weight = getattr(projection, "weight", None)
    if weight is None:
        return None
    # The ordinary row-parallel and matmul_and_reduce paths both issue at
    # this boundary. Do not add another prefetch around mlp.down_proj.
    down = getattr(getattr(layers[idx], "mlp", None), "down_proj", None)
    if not _uses_all_reduce_prefetch(down):
        return None
    attention_type = "linear_attention" if getattr(nxt, "linear_attn", None) is not None else "full_attention"
    ratio = method.get_attn_prefetch_ratio(attention_type, "qkv")
    return (weight, ratio) if ratio > 0 else None


def _all_reduce_prefetch_target(prefix):
    """Pick what this row-parallel all-reduce should overlap a prefetch of.

    Two disjoint fork points, both landing one AddRmsNorm before their reader:
      o_proj / out_proj -> this layer's mlp.gate_up_proj
      mlp.down_proj     -> next layer's in_proj_qkvz / qkv_proj
    """
    gate = _attention_gate_up_target(prefix)
    if gate is not None:
        weight, ratio, packed_gate = gate
        return weight, ratio, False, True, packed_gate
    target = _next_layer_input_proj_target(prefix)
    return (*target, True, True, None) if target is not None else None


def input_norm_qkv_prefetch_target(layer):
    """Find the QKV prefetch issued by the preceding decoder's down_proj."""
    down = getattr(getattr(layer, "mlp", None), "down_proj", None)
    prefix = getattr(down, "prefix", "")
    idx = layer_idx_from_prefix(prefix)
    layers = layers_of_model_instance(_EXTRA_CTX.model_instance)
    if layers is None or idx is None or idx <= 0 or idx >= len(layers) or layers[idx] is not layer:
        return None
    previous_down = getattr(getattr(layers[idx - 1], "mlp", None), "down_proj", None)
    previous_prefix = getattr(previous_down, "prefix", "")
    return _next_layer_input_proj_target(previous_prefix) if previous_prefix else None


def _gate_prefetch_weight(weight, packed_gate, x):
    # AddRmsNorm produces contiguous ND activations of this shape and dtype.
    return packed_gate if packed_gate is not None and is_swiglu_mlp_batch(x) else weight


def attention_all_reduce_with_prefetch(output, prefix):
    # MatmulAllreduceRowParallelOp already calls this inside a custom op.
    target = _all_reduce_prefetch_target(prefix)
    if target is None:
        return tensor_model_parallel_all_reduce(output)
    return all_reduce_with_weight_prefetch(output, *target)


def all_reduce_with_weight_prefetch(
    output: torch.Tensor,
    weight: torch.Tensor,
    ratio: float,
    reduce_first: bool,
    defer_join: bool = False,
    packed_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Keep the token gate and stream operations opaque to torch.compile.

    profile_run may trace with a prefill shape. The ordinary RowParallel
    path must call this through torch.ops so a later decode capture still
    evaluates the gate with its actual shape. Returning the reduction puts
    the op on the real data path; no unused, side-effect-only node is needed.
    ``reduce_first`` remains in the registered op schema for existing callers;
    both prefetch targets now use the same communication-first order.
    """
    weight = _gate_prefetch_weight(weight, packed_gate, output)
    size = _prefetch_size(weight, ratio)
    if size <= 0 or not 0 < output.shape[0] < _prefetch_token_threshold():
        return tensor_model_parallel_all_reduce(output)

    def launch_prefetch(ready: torch.npu.Event | None = None) -> None:
        stream = prefetch_stream()
        if ready is None:
            stream.wait_stream(torch_npu.npu.current_stream())
        else:
            stream.wait_event(ready)
        with npu_stream_switch(stream):
            # The stream wait supplies the dependency. The tensor dependency
            # is unused because the collective may update output in-place.
            torch_npu.npu_prefetch(weight, None, size, 0)

    if torch.distributed.is_initialized():
        tp_group = get_tp_group()
        if tp_group.world_size > 1:
            return tp_group.device_communicator.all_reduce_with_prefetch(output, launch_prefetch)

    output = tensor_model_parallel_all_reduce(output)
    launch_prefetch()
    # Prefetch only warms L2; the reduction and later matmul can read weight
    # directly even if the prefetch is still in flight.
    return output


def _all_reduce_with_weight_prefetch_fake(
    output: torch.Tensor,
    weight: torch.Tensor,
    ratio: float,
    reduce_first: bool,
    defer_join: bool = False,
    packed_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty_like(output)


def _prefetch_size(weight: torch.Tensor, ratio: float) -> int:
    method = get_weight_prefetch_method()
    cap = (method.max_prefetch_bytes if method is not None else None) or MAX_PREFETCH_WEIGHT_SIZE
    weight_bytes = weight.numel() * weight.element_size()
    return min(int(weight_bytes * ratio), weight_bytes, cap)


def _start_prefetch(weight: torch.Tensor, dependency: torch.Tensor, ratio: float, num_tokens: int | None = None):
    # Decide inside the op: profile_run may trace at a prefill size while
    # ACL graphs are subsequently captured at smaller decode sizes.
    size = _prefetch_size(weight, ratio)
    tokens = dependency.shape[0] if num_tokens is None else num_tokens
    if size <= 0 or not 0 < tokens < _prefetch_token_threshold():
        return None
    compute = torch_npu.npu.current_stream()
    stream = prefetch_stream()
    stream.wait_stream(compute)
    with npu_stream_switch(stream):
        torch_npu.npu_prefetch(weight, dependency, size, 0)
    return stream


def _finish_prefetch(stream):
    if stream is not None:
        torch_npu.npu.current_stream().wait_stream(stream)


def prefetch_gemma_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    ratio: float,
    attention_prefix: str = "",
    effective_norm_weight: bool = False,
    join_existing_prefetch: bool = False,
    packed_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if join_existing_prefetch:
        stream = (
            prefetch_stream()
            if _prefetch_size(weight, ratio) > 0 and 0 < x.shape[0] < _prefetch_token_threshold()
            else None
        )
    else:
        target = _attention_gate_up_target(attention_prefix) if attention_prefix else None
        prefetched = (
            target is not None
            and 0 < x.shape[0] < _prefetch_token_threshold()
            and _prefetch_size(_gate_prefetch_weight(target[0], target[2], x), target[1]) > 0
        )
        if not prefetched:
            _start_prefetch(_gate_prefetch_weight(weight, packed_gate, x), x, ratio)
    scale = norm_weight if effective_norm_weight else 1.0 + norm_weight
    if enable_custom_op():
        output, _, residual_out = torch.ops._C_ascend.npu_add_rms_norm_bias(x, residual, scale, None, epsilon)
    else:
        output, _, residual_out = torch_npu.npu_add_rms_norm(x, residual, scale, epsilon)
    return output, residual_out


def _prefetch_gemma_rms_norm_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    ratio: float,
    attention_prefix: str = "",
    effective_norm_weight: bool = False,
    join_existing_prefetch: bool = False,
    packed_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(residual)


def prefetch_swiglu(x: torch.Tensor, weight: torch.Tensor, ratio: float) -> torch.Tensor:
    _start_prefetch(weight, x, ratio)
    return torch_npu.npu_swiglu(x)


def attention_gate_with_prefetch(
    attn_output: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, ratio: float, fuse_gate: bool = False
) -> torch.Tensor:
    """Apply full_attention's output gate after o_proj prefetch was issued.

    triton_split_qkv_rmsnorm_mrope() issued that fetch before the attention
    core. The prefetch only warms L2, so o_proj need not wait for it to finish.
    """
    output = sigmoid_mul(attn_output, gate) if fuse_gate else attn_output * torch.sigmoid(gate)
    if _prefetch_size(weight, ratio) > 0 and 0 < attn_output.shape[0] < _prefetch_token_threshold():
        _finish_prefetch(prefetch_stream())
    return output


def _attention_gate_with_prefetch_fake(
    attn_output: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, ratio: float, fuse_gate: bool = False
) -> torch.Tensor:
    return torch.empty_like(attn_output)


def prefetch_gated_norm(
    x: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
    norm_before_gate: bool,
    ratio: float,
    num_tokens: int,
) -> torch.Tensor:
    """Apply gated norm after the GDN core launched out_proj prefetch."""
    from vllm_ascend.ops.layernorm import LayerNormFn

    out = LayerNormFn.apply(
        x, norm_weight, None, z, eps, None if group_size < 0 else group_size, norm_before_gate, True
    )
    if (
        ratio > 0
        and weight.numel() * weight.element_size() * ratio >= 1
        and 0 < num_tokens < _prefetch_token_threshold()
    ):
        _finish_prefetch(prefetch_stream())
    return out


def _prefetch_gated_norm_fake(
    x: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
    norm_before_gate: bool,
    ratio: float,
    num_tokens: int,
) -> torch.Tensor:
    return torch.empty_like(x)


def _prefetch_swiglu_fake(x: torch.Tensor, weight: torch.Tensor, ratio: float) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))


def dense_mlp_with_prefetch(layer, hidden_states, residual, method):
    """Use this decoder's weights directly, including for PP and MTP layers."""
    mlp = layer.mlp
    norm = layer.post_attention_layernorm
    attention = getattr(layer, "self_attn", None)
    projection = getattr(attention, "o_proj", None)
    if projection is None:
        projection = getattr(getattr(layer, "linear_attn", None), "out_proj", None)
    attention_prefix = getattr(projection, "prefix", "")
    # maybe_chunk_residual is not registered in this tree, and the dense MLP
    # prefetch path is gated on `not use_sp`, so there is no sequence-parallel
    # residual to chunk here.
    hidden_states, residual = torch.ops.vllm.prefetch_gemma_rms_norm(
        hidden_states,
        residual,
        gemma_norm_weight(norm),
        mlp.gate_up_proj.weight,
        norm.variance_epsilon,
        float(method.mlp.prefetch_ratio.get("gate_up", 0)),
        attention_prefix,
        True,
        packed_gate=packed_swiglu_gate_weight(mlp),
    )

    down_ratio = float(method.mlp.prefetch_ratio.get("down", 0))
    fused = maybe_fused_dense_mlp(mlp, hidden_states, down_ratio)
    if fused is not None:
        return fused, residual
    gate_up, _ = mlp.gate_up_proj(hidden_states)
    hidden_states = torch.ops.vllm.prefetch_swiglu(
        gate_up, mlp.down_proj.weight, down_ratio
    )
    # The row-parallel reduction owns next-layer QKV prefetch. Keeping a
    # second issue site here both duplicates it and exposes a token gate to
    # tracing at the prefill shape.
    hidden_states, _ = mlp.down_proj(hidden_states)
    return hidden_states, residual


direct_register_custom_op(
    op_name="all_reduce_with_weight_prefetch",
    op_func=all_reduce_with_weight_prefetch,
    fake_impl=_all_reduce_with_weight_prefetch_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="prefetch_gemma_rms_norm",
    op_func=prefetch_gemma_rms_norm,
    fake_impl=_prefetch_gemma_rms_norm_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="attention_gate_with_prefetch",
    op_func=attention_gate_with_prefetch,
    fake_impl=_attention_gate_with_prefetch_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="prefetch_gated_norm",
    op_func=prefetch_gated_norm,
    fake_impl=_prefetch_gated_norm_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="prefetch_swiglu",
    op_func=prefetch_swiglu,
    fake_impl=_prefetch_swiglu_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
