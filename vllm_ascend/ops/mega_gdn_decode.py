# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Non-speculative GDN decode using xLLM's MegaGdnDecode ACLNN operator."""

import functools
import glob
import hashlib
import json
import math
import os
from importlib import import_module

import torch
import torch.nn.functional as F
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm_ascend.ops.triton.fla.split_gdn_projection import split_gdn_projection
from vllm_ascend.utils import bootstrap_custom_op_env, get_weight_prefetch_method, is_950

HEAD_DIM = 128
CONV_HISTORY = 3
MAX_BATCH_SIZE = 32
SINGLE_LAUNCH_MAX_BATCH_B64 = 64
MAX_CACHE_SLOTS = 1024
STATE_IO_BLOCK = 1024
NORM_EPS = 1e-6
V1_CAPABILITIES_FILENAME = "mega_gdn_decode_strided_batch_capabilities.json"
KNOWN_UNPATCHED_V1_KERNEL_SHA256S = frozenset(
    {
        # Upstream 4244e8412, frozen R3 f0464c489, R4 v1 5e8ae542d, and R4 v2 ba2690cdd V1 .o
        "2691beac0f754fa28df8c2bf1e6e48b4ef6976d74f98d5009e74caa16aec0019",
    }
)
logger = init_logger(__name__)


def mega_gdn_decode_enabled() -> bool:
    # Configuration is immutable for a worker's lifetime.
    from vllm_ascend.ascend_config import get_ascend_config

    try:
        config = get_ascend_config()
    except RuntimeError:
        # Standalone layer utilities can run before worker configuration.
        return False
    return config.ascend_fusion_config.fusion_ops_mega_gdn_decode and is_950()


def _mega_gdn_single_launch_max_batch(layer) -> int:
    if not getattr(layer, "_mega_gdn_strided_batch_ready", False):
        return MAX_BATCH_SIZE
    from vllm_ascend.ascend_config import get_ascend_config

    try:
        fusion_cfg = get_ascend_config().ascend_fusion_config
    except RuntimeError:
        return MAX_BATCH_SIZE
    if getattr(fusion_cfg, "enable_mega_gdn_b64_single_launch", False):
        return SINGLE_LAUNCH_MAX_BATCH_B64
    return MAX_BATCH_SIZE


def _first_opp_vendor_for_configs(config_filenames: tuple[str, ...]) -> str | None:
    opp_env = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
    for raw_entry in opp_env.split(":"):
        entry = raw_entry.strip()
        if not entry:
            continue
        cfg_dir = os.path.join(entry, "op_impl", "ai_core", "tbe", "kernel", "config", "ascend950")
        if any(os.path.exists(os.path.join(cfg_dir, fn)) for fn in config_filenames):
            return os.path.realpath(entry)
    return None


def _opp_path_shadows_resolved_v2_vendor() -> bool:
    """Return True when ASCEND_CUSTOM_OPP_PATH prioritizes a legacy custom_transformer
    vendor ahead of the resolved V2 vendor library (e.g., R3_vendor:R4_vendor).
    """
    if not hasattr(torch.ops._C_ascend, "mega_gdn_decode_strided_batch_v2_vendor_path"):
        return False
    v2_opapi = torch.ops._C_ascend.mega_gdn_decode_strided_batch_v2_vendor_path()
    if not v2_opapi:
        return False
    suffix = "/op_api/lib/libcust_opapi.so"
    if not v2_opapi.endswith(suffix):
        return True
    v2_vendor_root = os.path.realpath(v2_opapi[: -len(suffix)])
    active_opp = _first_opp_vendor_for_configs(
        ("mega_gdn_decode_strided_batch.json", "mega_gdn_decode_strided_batch_v2.json")
    )
    return active_opp is not None and active_opp != v2_vendor_root


@functools.lru_cache(maxsize=32)
def _verify_v1_vendor_kernel_stamp(
    vendor_root: str,
    cap_path: str,
    cap_mtime_ns: int,
    obj_path: str,
    obj_mtime_ns: int,
    obj_size: int,
) -> bool:
    del vendor_root, cap_mtime_ns, obj_mtime_ns, obj_size
    try:
        with open(cap_path, encoding="utf-8") as cf:
            cap = json.load(cf)
        if not isinstance(cap, dict):
            return False
        if cap.get("phase1_pad_pair_mte3_v_barrier") is not True:
            return False
        if cap.get("is_batch_one_active_slot_guard") is not True:
            return False
        expected_sha = cap.get("v1_kernel_obj_sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            return False
        if expected_sha in KNOWN_UNPATCHED_V1_KERNEL_SHA256S:
            return False
        h = hashlib.sha256()
        with open(obj_path, "rb") as bf:
            for chunk in iter(lambda: bf.read(1 << 20), b""):
                h.update(chunk)
        actual_sha = h.hexdigest()
        return actual_sha == expected_sha and actual_sha not in KNOWN_UNPATCHED_V1_KERNEL_SHA256S
    except OSError:
        return False
    except ValueError:
        return False


def _is_active_v1_vendor_padding_safe() -> bool:
    """Inspect the actually loaded V1 custom_transformer vendor (NOT V2!) to verify:
    1) dladdr-resolved V1 opapi library belongs to a valid custom_transformer vendor root;
    2) ASCEND_CUSTOM_OPP_PATH does not shadow that V1 vendor root with an earlier vendor;
    3) The active V1 vendor carries a verified Phase-1 barrier capability stamp matching its
       actual compiled MegaGdnDecodeStridedBatch_*.o digest (rejecting frozen R3 AND previous
       R4 v2 ba2690cdd vendors where V2 exists in the same library while V1 is still unpatched).
    """
    vendor_path_fn = getattr(torch.ops._C_ascend, "mega_gdn_decode_strided_batch_vendor_path", None)
    if vendor_path_fn is None:
        return False
    v1_opapi = vendor_path_fn()
    suffix = "/op_api/lib/libcust_opapi.so"
    if not v1_opapi or not v1_opapi.endswith(suffix):
        return False
    v1_vendor_root = os.path.realpath(v1_opapi[: -len(suffix)])
    active_opp_v1 = _first_opp_vendor_for_configs(("mega_gdn_decode_strided_batch.json",))
    if active_opp_v1 is not None and active_opp_v1 != v1_vendor_root:
        return False
    cap_path = os.path.join(
        v1_vendor_root, "op_impl", "ai_core", "tbe", "kernel", "config", "ascend950", V1_CAPABILITIES_FILENAME
    )
    v1_bin_dir = os.path.join(
        v1_vendor_root, "op_impl", "ai_core", "tbe", "kernel", "ascend950", "mega_gdn_decode_strided_batch"
    )
    v1_objs = sorted(glob.glob(os.path.join(v1_bin_dir, "*.o")))
    if len(v1_objs) != 1 or not os.path.isfile(cap_path):
        return False
    try:
        cap_stat = os.stat(cap_path)
        obj_stat = os.stat(v1_objs[0])
    except OSError:
        return False
    return _verify_v1_vendor_kernel_stamp(
        v1_vendor_root, cap_path, cap_stat.st_mtime_ns, v1_objs[0], obj_stat.st_mtime_ns, obj_stat.st_size
    )


def _is_v1_strided_batch_padding_safe(layer) -> bool:
    explicit = getattr(layer, "_mega_gdn_strided_batch_padding_safe", None)
    has_vendor_probe = hasattr(torch.ops._C_ascend, "mega_gdn_decode_strided_batch_vendor_path")
    if explicit is not None:
        if not explicit:
            return False
        if has_vendor_probe:
            return _is_active_v1_vendor_padding_safe()
        return True
    if has_vendor_probe:
        return _is_active_v1_vendor_padding_safe()
    # Lightweight pure-CPU unit-test mocks without vllm_ascend_C vendor probe
    return True


def _is_v2_vendor_ready(layer) -> bool:
    ready = getattr(layer, "_mega_gdn_v6_fastpath_ready", None)
    if ready is None:
        ready = bool(
            hasattr(torch.ops._C_ascend, "mega_gdn_decode_strided_batch_v2")
            and hasattr(torch.ops._C_ascend, "has_mega_gdn_decode_strided_batch_v2")
            and torch.ops._C_ascend.has_mega_gdn_decode_strided_batch_v2()
            and not _opp_path_shadows_resolved_v2_vendor()
        )
    elif ready and _opp_path_shadows_resolved_v2_vendor():
        return False
    return bool(ready)


def _mega_gdn_v6_fastpath_enabled(layer) -> bool:
    from vllm_ascend.ascend_config import get_ascend_config

    try:
        fusion_cfg = get_ascend_config().ascend_fusion_config
    except RuntimeError:
        return False
    if not (bool(getattr(fusion_cfg, "enable_mega_gdn_v6_fastpath", False)) and is_950()):
        return False
    if not _is_v2_vendor_ready(layer):
        v1_vendor = (
            torch.ops._C_ascend.mega_gdn_decode_strided_batch_vendor_path()
            if hasattr(torch.ops._C_ascend, "mega_gdn_decode_strided_batch_vendor_path")
            else ""
        )
        raise RuntimeError(
            "enable_mega_gdn_v6_fastpath=True requires MegaGdnDecodeStridedBatchV2 in the active "
            "unshadowed custom_transformer OPP vendor package, but V2 is unavailable or shadowed "
            f"(resolved V1 vendor={v1_vendor!r}, "
            f"ASCEND_CUSTOM_OPP_PATH={os.environ.get('ASCEND_CUSTOM_OPP_PATH', '')!r}). "
            "Install the matching R4 custom_transformer vendor or set enable_mega_gdn_v6_fastpath=False."
        )
    return True


def _mega_gdn_effective_max_batch(layer) -> int:
    if not getattr(layer, "_mega_gdn_strided_batch_ready", False):
        return MAX_BATCH_SIZE
    single_limit = _mega_gdn_single_launch_max_batch(layer)
    from vllm_ascend.ascend_config import get_ascend_config

    try:
        fusion_cfg = get_ascend_config().ascend_fusion_config
    except RuntimeError:
        return single_limit
    if fusion_cfg.fusion_ops_mega_gdn_chunked_batch:
        return max(single_limit, int(fusion_cfg.mega_gdn_max_batch_size))
    return single_limit


def _has_valid_row_strided_inputs(
    qkv: torch.Tensor, z: torch.Tensor, b: torch.Tensor, a: torch.Tensor
) -> bool:
    batch, channels = qkv.shape
    nv = b.shape[1]
    if (
        qkv.stride(-1) != 1
        or z.stride(-1) != 1
        or z.stride(-2) != HEAD_DIM
        or b.stride(-1) != 1
        or a.stride(-1) != 1
    ):
        return False
    if batch > 1 and (
        qkv.stride(0) < channels
        or z.stride(0) < nv * HEAD_DIM
        or b.stride(0) < nv
        or a.stride(0) < nv
    ):
        return False
    return True


@torch.no_grad()
def prepare_mega_gdn_weights(layer: torch.nn.Module) -> None:
    """Refresh the FP32 bias after loading, including layerwise reload."""
    if not hasattr(layer, "dt_bias") or layer.dt_bias.is_meta:
        return
    if layer.dt_bias.device.type == "npu":
        # Load only after device selection, before any graph capture.
        bootstrap_custom_op_env(include_vendor_lib=True)
        import_module("vllm_ascend.vllm_ascend_C")
        if not hasattr(torch.ops._C_ascend, "mega_gdn_decode"):
            raise RuntimeError("Rebuild vllm_ascend_C to enable MegaGdnDecode")
        layer._mega_gdn_strided_ready = (
            hasattr(torch.ops._C_ascend, "has_mega_gdn_decode_strided")
            and torch.ops._C_ascend.has_mega_gdn_decode_strided()
        )
        layer._mega_gdn_strided_batch_ready = (
            hasattr(torch.ops._C_ascend, "has_mega_gdn_decode_strided_batch")
            and torch.ops._C_ascend.has_mega_gdn_decode_strided_batch()
        )
        layer._mega_gdn_strided_batch_padding_safe = (
            bool(layer._mega_gdn_strided_batch_ready) and _is_active_v1_vendor_padding_safe()
        )
        layer._mega_gdn_v6_fastpath_ready = (
            hasattr(torch.ops._C_ascend, "has_mega_gdn_decode_strided_batch_v2")
            and torch.ops._C_ascend.has_mega_gdn_decode_strided_batch_v2()
            and not _opp_path_shadows_resolved_v2_vendor()
        )
        _mega_gdn_v6_fastpath_enabled(layer)
    source = layer.dt_bias.detach().float().contiguous()
    name = "_mega_gdn_dt_bias"
    current = getattr(layer, name, None)
    if current is not None and current.shape == source.shape and current.device == source.device:
        current.copy_(source)
    else:
        layer.register_buffer(name, source.clone(), persistent=False)


def supports_mega_gdn_decode(layer, metadata, qkv, z, b, a, conv_weight, output) -> bool:
    """Only inspect host metadata; never synchronize device indices."""
    if (
        layer.num_spec != 0
        or metadata.num_prefills != 0
        or metadata.num_spec_decodes != 0
        or metadata.spec_sequence_masks is not None
        or metadata.num_decodes <= 0
        or layer.head_k_dim != HEAD_DIM
        or layer.head_v_dim != HEAD_DIM
        or layer.conv_kernel_size != CONV_HISTORY + 1
        or layer.conv1d.bias is not None
        or layer.activation not in ("silu", "swish")
        or layer.norm.eps != NORM_EPS
        or not layer.norm.norm_before_gate
        or layer.norm.group_size is not None
        or getattr(layer.norm, "activation", "silu") not in ("silu", "swish")
    ):
        return False
    batch, channels = qkv.shape
    nk = layer.num_k_heads // layer.tp_size
    nv = layer.num_v_heads // layer.tp_size
    max_batch = _mega_gdn_effective_max_batch(layer)
    if (
        not 1 <= batch <= max_batch
        or nk not in (1, 2, 4, 8, 16)
        or nv % nk != 0
        or not 1 <= nv // nk <= 4
        or channels != (2 * nk + nv) * HEAD_DIM
        or z.shape != (batch, nv, HEAD_DIM)
        or b.shape != (batch, nv)
        or a.shape != b.shape
        or conv_weight.shape != (CONV_HISTORY + 1, channels)
        or layer.norm.weight.shape != (HEAD_DIM,)
        or layer.A_log.shape != (nv,)
    ):
        return False
    conv, ssm = layer.kv_cache
    indices = metadata.non_spec_state_indices_tensor
    bias = getattr(layer, "_mega_gdn_dt_bias", None)
    if (
        conv.ndim != 3
        or conv.shape[1:] != (CONV_HISTORY, channels)
        or ssm.shape != (conv.shape[0], nv, HEAD_DIM, HEAD_DIM)
        or conv.shape[0] == 0
        or conv.dtype != torch.bfloat16
        or ssm.dtype != torch.float32
        or layer.A_log.dtype != torch.float32
        or bias is None
        or bias.shape != (nv,)
        or bias.dtype != torch.float32
        or indices is None
        or indices.ndim != 1
        or indices.numel() < batch
        or indices.dtype not in (torch.int32, torch.int64)
        or output.shape[1:] != z.shape[1:]
        or output.shape[0] < batch
        or not output.is_contiguous()
    ):
        return False
    tensors = (qkv, z, b, a, conv_weight, layer.norm.weight, output)
    if any(t.dtype != torch.bfloat16 for t in tensors):
        return False
    if any(t.device != qkv.device for t in (*tensors, conv, ssm, indices, bias, layer.A_log)):
        return False
    # Padded physical pages are supported; inner row layouts must be dense.
    return all(t[0].is_contiguous() and t.stride(0) >= math.prod(t.shape[1:]) for t in (conv, ssm))


@triton.jit
def _copy_decode_states(
    conv,
    ssm,
    indices,
    compact_conv,
    compact_ssm,
    compact_indices,
    conv_stride: tl.int64,
    ssm_stride: tl.int64,
    indices_stride,
    slots,
    conv_size: tl.constexpr,
    ssm_size: tl.constexpr,
    STORE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(1)
    tile = tl.program_id(0)
    offset = tile * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(indices + request * indices_stride).to(tl.int64)
    # Block zero is the model runner's dedicated graph-padding slot.
    live = (slot > 0) & (slot < slots)
    conv_mask = offset < conv_size
    ssm_mask = offset < ssm_size
    if STORE:
        cv = tl.load(compact_conv + request * conv_size + offset, conv_mask, other=0)
        sv = tl.load(compact_ssm + request * ssm_size + offset, ssm_mask, other=0)
        tl.store(conv + slot * conv_stride + offset, cv, conv_mask & live)
        tl.store(ssm + slot * ssm_stride + offset, sv, ssm_mask & live)
    else:
        cv = tl.load(conv + slot * conv_stride + offset, conv_mask & live, other=0)
        sv = tl.load(ssm + slot * ssm_stride + offset, ssm_mask & live, other=0)
        tl.store(compact_conv + request * conv_size + offset, cv, conv_mask)
        tl.store(compact_ssm + request * ssm_size + offset, sv, ssm_mask)
        if tile == 0:
            tl.store(compact_indices + request, request)


def _run_safe_torch_gdn_decode(layer, metadata, qkv, z, b, a, conv_weight, output) -> None:
    """Padding-safe, zero-host-sync PyTorch GDN decode fallback used when an un-upgraded or
    shadowed legacy custom_transformer vendor is active (avoiding unpatched V1 Phase-1 UB hazards).
    """
    conv, ssm = layer.kv_cache
    batch = qkv.shape[0]
    slots = conv.shape[0]
    nk = layer.num_k_heads // layer.tp_size
    nv = layer.num_v_heads // layer.tp_size

    idx_i64 = metadata.non_spec_state_indices_tensor[:batch].to(torch.int64)
    active = (idx_i64 > 0) & (idx_i64 < slots)
    safe_idx = torch.where(active, idx_i64, torch.zeros_like(idx_i64))

    qkv_c = qkv.contiguous()
    z_c = z.contiguous()
    b_f = b.contiguous().float()
    a_f = a.contiguous().float()
    w_f = conv_weight.contiguous().float()

    hist = conv[safe_idx]
    hist_term = (hist.float() * w_f[:CONV_HISTORY].unsqueeze(0)).sum(dim=1)
    curr_term = qkv_c.float() * w_f[CONV_HISTORY].unsqueeze(0)
    conv_raw = hist_term + curr_term
    conv_act_bf16 = F.silu(conv_raw).to(torch.bfloat16)

    c_f = conv_act_bf16.float()
    q, k, v = c_f.split([nk * HEAD_DIM, nk * HEAD_DIM, nv * HEAD_DIM], dim=-1)
    q = q.view(batch, nk, HEAD_DIM)
    q = (q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + NORM_EPS)) * (HEAD_DIM**-0.5)
    if nv != nk:
        q = q.repeat_interleave(nv // nk, dim=1)
    k = k.view(batch, nk, HEAD_DIM)
    k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + NORM_EPS)
    if nv != nk:
        k = k.repeat_interleave(nv // nk, dim=1)
    v = v.view(batch, nv, HEAD_DIM)

    alog_f = layer.A_log.float().unsqueeze(0)
    dtb_f = layer._mega_gdn_dt_bias.float().unsqueeze(0)
    decay = (-alog_f.exp() * F.softplus(a_f + dtb_f, threshold=20.0)).exp()
    beta = b_f.sigmoid()

    h_orig = ssm[safe_idx]
    h = h_orig * decay[:, :, None, None]
    pred = (h * k[:, :, None, :]).sum(dim=-1)
    delta = (v - pred) * beta[:, :, None]
    h_new = h + delta[:, :, :, None] * k[:, :, None, :]

    o_bf16 = (h_new * q[:, :, None, :]).sum(dim=-1).to(torch.bfloat16)
    o_f = o_bf16.float()
    y = o_f * torch.rsqrt(o_f.square().mean(dim=-1, keepdim=True) + NORM_EPS)
    nw_f = layer.norm.weight.float().view(1, 1, HEAD_DIM)
    y_bf16 = (y * nw_f * F.silu(z_c.float())).to(torch.bfloat16)
    output[:batch].copy_(torch.where(active[:, None, None], y_bf16, torch.zeros_like(y_bf16)))

    conv_upd = torch.cat([hist[:, 1:, :], qkv_c.unsqueeze(1)], dim=1)
    conv[safe_idx] = torch.where(active[:, None, None], conv_upd, hist)
    ssm[safe_idx] = torch.where(active[:, None, None, None], h_new, h_orig)


def run_mega_gdn_decode(layer, metadata, qkv, z, b, a, conv_weight, output) -> None:
    """Run after eligibility checks and KV connector waits; mutate live caches."""
    conv, ssm = layer.kv_cache
    batch = qkv.shape[0]
    indices = metadata.non_spec_state_indices_tensor[:batch]
    native_op = None
    single_limit = _mega_gdn_single_launch_max_batch(layer)
    v6_fastpath = _mega_gdn_v6_fastpath_enabled(layer)
    if not v6_fastpath and not _is_v1_strided_batch_padding_safe(layer):
        logger.warning_once(
            "Loaded custom_transformer OPP vendor lacks the Phase-1 padding-safe MegaGdnDecodeStridedBatch "
            "capability stamp (or is shadowed); using padding-safe PyTorch GDN decode instead of unpatched V1."
        )
        _run_safe_torch_gdn_decode(layer, metadata, qkv, z, b, a, conv_weight, output)
        return
    if batch > single_limit and getattr(layer, "_mega_gdn_strided_batch_ready", False):
        logger.info_once(
            "Using chunked MegaGdnDecodeStridedBatch (chunk=%d) for B>%d without state gather/scatter.",
            single_limit,
            single_limit,
        )
        index_arg = indices.to(torch.int32).contiguous()
        conv_w = conv_weight.contiguous()
        a_log = layer.A_log.contiguous()
        norm_w = layer.norm.weight.contiguous()
        qkv_c = qkv.contiguous()
        z_c = z.contiguous()
        b_c = b.contiguous()
        a_c = a.contiguous()
        num_chunks = (batch + single_limit - 1) // single_limit
        max_chunk = (batch + num_chunks - 1) // num_chunks
        conv_out = torch.empty((max_chunk, qkv.shape[1]), dtype=qkv.dtype, device=qkv.device)
        start = 0
        for chunk_idx in range(num_chunks):
            cur = (batch - start + (num_chunks - chunk_idx) - 1) // (num_chunks - chunk_idx)
            end = start + cur
            if v6_fastpath:
                torch.ops._C_ascend.mega_gdn_decode_strided_batch_v2(
                    qkv_c[start:end],
                    z_c[start:end],
                    b_c[start:end],
                    a_c[start:end],
                    conv_w,
                    conv,
                    a_log,
                    layer._mega_gdn_dt_bias,
                    ssm,
                    index_arg[start:end],
                    index_arg[start:end],
                    norm_w,
                    conv_out[:cur],
                    output[start:end],
                    False,
                    cur > 1,
                )
            else:
                torch.ops._C_ascend.mega_gdn_decode_strided_batch(
                    qkv_c[start:end],
                    z_c[start:end],
                    b_c[start:end],
                    a_c[start:end],
                    conv_w,
                    conv,
                    a_log,
                    layer._mega_gdn_dt_bias,
                    ssm,
                    index_arg[start:end],
                    index_arg[start:end],
                    norm_w,
                    conv_out[:cur],
                    output[start:end],
                    False,
                )
            start = end
        return
    if 1 <= batch <= single_limit and v6_fastpath:
        logger.info_once(
            "Using MegaGdnDecodeStridedBatchV2 for B1-%d with zero-copy strided views and double-buffered ssm_state.",
            single_limit,
        )
        index_arg = indices.to(torch.int32).contiguous()
        conv_out = torch.empty(qkv.shape, dtype=qkv.dtype, device=qkv.device)
        if _has_valid_row_strided_inputs(qkv, z, b, a):
            qkv_in, z_in, b_in, a_in = qkv, z, b, a
        else:
            qkv_in, z_in, b_in, a_in = qkv.contiguous(), z.contiguous(), b.contiguous(), a.contiguous()
        torch.ops._C_ascend.mega_gdn_decode_strided_batch_v2(
            qkv_in,
            z_in,
            b_in,
            a_in,
            conv_weight.contiguous(),
            conv,
            layer.A_log.contiguous(),
            layer._mega_gdn_dt_bias,
            ssm,
            index_arg,
            index_arg,
            layer.norm.weight.contiguous(),
            conv_out,
            output[:batch],
            False,
            batch > 1,
        )
        return
    if 1 <= batch <= single_limit and getattr(layer, "_mega_gdn_strided_batch_ready", False):
        logger.info_once(
            "Using MegaGdnDecodeStridedBatch for B1-%d without state gather/scatter.",
            single_limit,
        )
        native_op = torch.ops._C_ascend.mega_gdn_decode_strided_batch
    elif batch == 1 and getattr(layer, "_mega_gdn_strided_ready", False):
        logger.info_once("Using MegaGdnDecodeStrided for B1 without state gather/scatter.")
        native_op = torch.ops._C_ascend.mega_gdn_decode_strided
    if native_op is not None:
        index_arg = indices.to(torch.int32).contiguous()
        conv_out = torch.empty(qkv.shape, dtype=qkv.dtype, device=qkv.device)
        native_op(
            qkv.contiguous(),
            z.contiguous(),
            b.contiguous(),
            a.contiguous(),
            conv_weight.contiguous(),
            conv,
            layer.A_log.contiguous(),
            layer._mega_gdn_dt_bias,
            ssm,
            index_arg,
            index_arg,
            layer.norm.weight.contiguous(),
            conv_out,
            output[:batch],
            False,
        )
        return
    compact = not (conv.is_contiguous() and ssm.is_contiguous() and conv.shape[0] <= MAX_CACHE_SLOTS)
    logger.info_once("Using MegaGdnDecode for non-speculative pure decode (compact state cache: %s).", compact)
    if compact:
        conv_arg = torch.empty((batch, *conv.shape[1:]), dtype=conv.dtype, device=qkv.device)
        ssm_arg = torch.empty((batch, *ssm.shape[1:]), dtype=ssm.dtype, device=qkv.device)
        index_arg = torch.empty(batch, dtype=torch.int32, device=qkv.device)
        conv_size, ssm_size = math.prod(conv.shape[1:]), math.prod(ssm.shape[1:])
        grid = (triton.cdiv(max(conv_size, ssm_size), STATE_IO_BLOCK), batch)
        _copy_decode_states[grid](
            conv,
            ssm,
            indices,
            conv_arg,
            ssm_arg,
            index_arg,
            conv.stride(0),
            ssm.stride(0),
            indices.stride(0),
            conv.shape[0],
            conv_size,
            ssm_size,
            STORE=False,
            BLOCK=STATE_IO_BLOCK,
        )
    else:
        conv_arg, ssm_arg = conv, ssm
        index_arg = indices.to(torch.int32).contiguous()
    conv_out = torch.empty(qkv.shape, dtype=qkv.dtype, device=qkv.device)
    torch.ops._C_ascend.mega_gdn_decode(
        qkv.contiguous(),
        z.contiguous(),
        b.contiguous(),
        a.contiguous(),
        conv_weight.contiguous(),
        conv_arg,
        layer.A_log.contiguous(),
        layer._mega_gdn_dt_bias,
        ssm_arg,
        index_arg,
        index_arg,
        layer.norm.weight.contiguous(),
        conv_out,
        output[:batch],
        False,
    )
    if compact:
        _copy_decode_states[grid](
            conv,
            ssm,
            indices,
            conv_arg,
            ssm_arg,
            index_arg,
            conv.stride(0),
            ssm.stride(0),
            indices.stride(0),
            conv.shape[0],
            conv_size,
            ssm_size,
            STORE=True,
            BLOCK=STATE_IO_BLOCK,
        )


def ascend_gdn_core_with_norm(
    qkv: torch.Tensor, z: torch.Tensor, b: torch.Tensor, a: torch.Tensor, output: torch.Tensor, layer_name: str
) -> None:
    layer = get_forward_context().no_compile_layers[layer_name]
    fused = layer._forward_core(qkv, b, a, output, mega_z=z)
    method = get_weight_prefetch_method()
    ratio = method.get_attn_prefetch_ratio("linear_attention", "o") if method is not None else 0.0
    if fused:
        # The usual gated-norm op owns this join; mega already did the norm.
        from vllm_ascend.ops.mlp_weight_prefetch import _finish_prefetch, _prefetch_size, _prefetch_token_threshold
        from vllm_ascend.utils import prefetch_stream

        if (
            ratio > 0
            and _prefetch_size(layer.out_proj.weight, ratio) > 0
            and 0 < qkv.shape[0] < _prefetch_token_threshold()
        ):
            _finish_prefetch(prefetch_stream())
    else:
        flat = output.reshape(-1, output.shape[-1])
        z_flat = z.reshape(-1, z.shape[-1])
        if not z_flat.is_contiguous():
            z_flat = z_flat.contiguous()
        if ratio > 0:
            result = torch.ops.vllm.prefetch_gated_norm(
                flat,
                z_flat,
                layer.norm.weight,
                layer.out_proj.weight,
                layer.norm.eps,
                -1 if layer.norm.group_size is None else layer.norm.group_size,
                layer.norm.norm_before_gate,
                ratio,
                qkv.shape[0],
            )
        else:
            result = layer.norm(flat, z_flat)
        output.copy_(result.reshape_as(output))


def _ascend_gdn_core_with_norm_fake(
    qkv: torch.Tensor, z: torch.Tensor, b: torch.Tensor, a: torch.Tensor, output: torch.Tensor, layer_name: str
) -> None:
    return None


direct_register_custom_op(
    op_name="ascend_gdn_core_with_norm",
    op_func=ascend_gdn_core_with_norm,
    mutates_args=["output"],
    fake_impl=_ascend_gdn_core_with_norm_fake,
)


def _can_use_strided_projection_views(
    layer, qkvz: torch.Tensor, ba: torch.Tensor, qkv_dim: int, z_dim: int, layer_name: str
) -> bool:
    if not _mega_gdn_v6_fastpath_enabled(layer):
        return False
    num_tokens = qkvz.shape[0]
    single_limit = _mega_gdn_single_launch_max_batch(layer)
    if not (1 <= num_tokens <= single_limit):
        return False
    if qkvz.ndim != 2 or ba.ndim != 2 or ba.shape[0] != num_tokens:
        return False
    if qkvz.stride(-1) != 1 or ba.stride(-1) != 1:
        return False
    ba_half = ba.shape[-1] // 2
    if (
        ba_half <= 0
        or qkvz.shape[-1] != qkv_dim + z_dim
        or ba.shape[-1] != 2 * ba_half
        or z_dim % layer.head_v_dim != 0
    ):
        return False
    if num_tokens > 1 and (qkvz.stride(0) < qkv_dim + z_dim or ba.stride(0) < 2 * ba_half):
        return False
    try:
        attn_metadata = get_forward_context().attn_metadata
        if isinstance(attn_metadata, dict):
            attn_metadata = attn_metadata.get(getattr(layer, "prefix", layer_name))
    except Exception:
        attn_metadata = None
    if attn_metadata is None:
        return False
    num_actual = getattr(attn_metadata, "num_actual_tokens", num_tokens)
    return (
        getattr(layer, "num_spec", 0) == 0
        and getattr(attn_metadata, "num_prefills", 0) == 0
        and getattr(attn_metadata, "num_spec_decodes", 0) == 0
        and getattr(attn_metadata, "spec_sequence_masks", None) is None
        and getattr(attn_metadata, "num_decodes", 0) > 0
        and 1 <= num_actual <= single_limit
    )


def ascend_gdn_core_with_projection(
    qkvz: torch.Tensor, ba: torch.Tensor, output: torch.Tensor, layer_name: str
) -> None:
    """Split inside the opaque core, where token counts are concrete.

    A Python single-token branch outside this op is lost when Dynamo traces
    the multi-token path for vLLM's shared dynamic graph. Keeping the views
    internal also avoids exposing aliased custom-op outputs to functionalization.
    """
    layer = get_forward_context().no_compile_layers[layer_name]
    qkv_dim = (2 * layer.key_dim + layer.value_dim) // layer.tp_size
    z_dim = layer.value_dim // layer.tp_size
    if _can_use_strided_projection_views(layer, qkvz, ba, qkv_dim, z_dim, layer_name):
        ba_half = ba.shape[-1] // 2
        qkv = qkvz.narrow(-1, 0, qkv_dim)
        z = qkvz.narrow(-1, qkv_dim, z_dim).view(qkvz.shape[0], z_dim // layer.head_v_dim, layer.head_v_dim)
        b = ba.narrow(-1, 0, ba_half)
        a = ba.narrow(-1, ba_half, ba_half)
    else:
        qkv, z, b, a = split_gdn_projection(qkvz, ba, qkv_dim, z_dim, layer.head_v_dim)
    ascend_gdn_core_with_norm(qkv, z, b, a, output, layer_name)


def _ascend_gdn_core_with_projection_fake(
    qkvz: torch.Tensor, ba: torch.Tensor, output: torch.Tensor, layer_name: str
) -> None:
    return None


direct_register_custom_op(
    op_name="ascend_gdn_core_with_projection",
    op_func=ascend_gdn_core_with_projection,
    mutates_args=["output"],
    fake_impl=_ascend_gdn_core_with_projection_fake,
)
