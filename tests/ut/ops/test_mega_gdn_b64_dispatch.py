# SPDX-License-Identifier: Apache-2.0
import types
from unittest.mock import MagicMock, patch

import torch


def _make_fake_layer_and_inputs(batch: int, tp_size: int = 4):
    nk = 16 // tp_size
    nv = 48 // tp_size
    channels = (2 * nk + nv) * 128
    slots = 96
    conv = torch.zeros((slots, 3, channels), dtype=torch.bfloat16)
    ssm = torch.zeros((slots, nv, 128, 128), dtype=torch.float32)
    layer = types.SimpleNamespace(
        num_spec=0,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        conv1d=types.SimpleNamespace(bias=None),
        activation="silu",
        norm=types.SimpleNamespace(
            eps=1e-6,
            norm_before_gate=True,
            group_size=None,
            activation="silu",
            weight=torch.ones((128,), dtype=torch.bfloat16),
        ),
        num_k_heads=16,
        num_v_heads=48,
        tp_size=tp_size,
        kv_cache=(conv, ssm),
        A_log=torch.zeros((nv,), dtype=torch.float32),
        _mega_gdn_dt_bias=torch.zeros((nv,), dtype=torch.float32),
        _mega_gdn_strided_ready=True,
        _mega_gdn_strided_batch_ready=True,
    )
    metadata = types.SimpleNamespace(
        num_prefills=0,
        num_spec_decodes=0,
        spec_sequence_masks=None,
        num_decodes=batch,
        non_spec_state_indices_tensor=torch.arange(1, batch + 1, dtype=torch.int32),
    )
    qkv = torch.zeros((batch, channels), dtype=torch.bfloat16)
    z = torch.zeros((batch, nv, 128), dtype=torch.bfloat16)
    b = torch.zeros((batch, nv), dtype=torch.bfloat16)
    a = torch.zeros((batch, nv), dtype=torch.bfloat16)
    conv_w = torch.zeros((4, channels), dtype=torch.bfloat16)
    out = torch.zeros((batch, nv, 128), dtype=torch.bfloat16)
    return layer, metadata, qkv, z, b, a, conv_w, out


def test_mega_gdn_b64_single_launch_switch():
    from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
    from vllm_ascend.ops.mega_gdn_decode import run_mega_gdn_decode, supports_mega_gdn_decode

    def _cfg(b64_single: bool, chunked: bool):
        vc = MagicMock()
        vc.additional_config = {
            "ascend_fusion_config": {
                "fusion_ops_mega_gdn_decode": True,
                "enable_mega_gdn_b64_single_launch": b64_single,
                "fusion_ops_mega_gdn_chunked_batch": chunked,
                "mega_gdn_max_batch_size": 128,
            }
        }
        vc.model_config.is_deepseek_mla = False
        vc.model_config.dtype = torch.bfloat16
        vc.model_config.is_hybrid = True
        vc.model_config.use_mla = False
        vc.model_config.is_encoder_decoder = False
        vc.model_config.hf_text_config = types.SimpleNamespace()
        vc.parallel_config.enable_expert_parallel = False
        vc.parallel_config.tensor_parallel_size = 4
        vc.parallel_config.data_parallel_size = 1
        vc.parallel_config.prefill_context_parallel_size = 1
        vc.parallel_config.decode_context_parallel_size = 1
        vc.parallel_config.use_sequence_parallel_moe = False
        vc.scheduler_config = types.SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=16384)
        vc.kv_transfer_config = None
        vc.speculative_config = None
        vc.compilation_config.cudagraph_mode = None
        vc.observability_config.cudagraph_metrics = False
        vc.quant_config = None
        clear_ascend_config()
        init_ascend_config(vc)

    try:
        # 1) Default (b64_single=False, chunked=False): B=40 unsupported, B=32 supported
        _cfg(b64_single=False, chunked=False)
        args32 = _make_fake_layer_and_inputs(32)
        args40 = _make_fake_layer_and_inputs(40)
        assert supports_mega_gdn_decode(*args32) is True
        assert supports_mega_gdn_decode(*args40) is False

        # 2) Chunked baseline (b64_single=False, chunked=True): B=40 splits into 2 launches (20, 20)
        _cfg(b64_single=False, chunked=True)
        assert supports_mega_gdn_decode(*args40) is True
        observed_batches = []
        fake_ns = types.SimpleNamespace(
            mega_gdn_decode_strided_batch=lambda qkv, *rest: observed_batches.append(qkv.shape[0])
        )
        with patch.object(torch.ops, "_C_ascend", fake_ns, create=True):
            run_mega_gdn_decode(*args40)
        assert observed_batches == [20, 20]

        # 3) Upgraded single-launch (b64_single=True, chunked=False): B=36..64 supported in 1 launch!
        _cfg(b64_single=True, chunked=False)
        for b_sz in (36, 40, 44, 48, 64):
            args_b = _make_fake_layer_and_inputs(b_sz)
            assert supports_mega_gdn_decode(*args_b) is True
            observed = []
            fake_ns_single = types.SimpleNamespace(
                mega_gdn_decode_strided_batch=lambda qkv, *rest: observed.append(qkv.shape[0])
            )
            with patch.object(torch.ops, "_C_ascend", fake_ns_single, create=True):
                run_mega_gdn_decode(*args_b)
            assert observed == [b_sz]
        assert supports_mega_gdn_decode(*_make_fake_layer_and_inputs(65)) is False
    finally:
        clear_ascend_config()
