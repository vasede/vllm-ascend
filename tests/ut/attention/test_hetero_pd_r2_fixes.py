# SPDX-License-Identifier: Apache-2.0
import inspect
import types
from unittest.mock import MagicMock, patch

import numpy as np
import torch


def _make_mock_vllm_config(kv_transfer_config=None, additional_config=None, layout=None):
    from vllm.config import CacheConfig

    vllm_cfg = MagicMock()
    vllm_cfg.cache_config = CacheConfig(block_size=128)
    if layout is not None:
        vllm_cfg.cache_config.kv_cache_layout = layout
    vllm_cfg.kv_transfer_config = kv_transfer_config
    vllm_cfg.parallel_config = MagicMock()
    vllm_cfg.parallel_config.prefill_context_parallel_size = 1
    vllm_cfg.parallel_config.decode_context_parallel_size = 1
    vllm_cfg.parallel_config.tensor_parallel_size = 1
    vllm_cfg.parallel_config.data_parallel_size = 1
    vllm_cfg.parallel_config.use_sequence_parallel_moe = False
    vllm_cfg.model_config = MagicMock()
    vllm_cfg.model_config.dtype = torch.bfloat16
    vllm_cfg.model_config.is_hybrid = True
    vllm_cfg.model_config.use_mla = False
    vllm_cfg.model_config.is_encoder_decoder = False
    vllm_cfg.model_config.hf_text_config = types.SimpleNamespace()
    vllm_cfg.scheduler_config = types.SimpleNamespace(max_num_seqs=32, max_num_batched_tokens=16384)
    vllm_cfg.quant_config = None
    vllm_cfg.speculative_config = None
    vllm_cfg.compilation_config = MagicMock()
    vllm_cfg.compilation_config.cudagraph_mode = None
    vllm_cfg.observability_config = MagicMock()
    vllm_cfg.observability_config.cudagraph_metrics = False
    vllm_cfg.additional_config = additional_config or {}
    return vllm_cfg


def test_p1_1_hnd_auto_negotiation_without_env_var(monkeypatch):
    """P1 #1: Without VLLM_KV_CACHE_LAYOUT env var, CacheConfig layout resolved
    by MooncakeConnectorV2 (both before and via set_kv_cache_layout RPC after
    Impl.__init__) must propagate to get_kv_cache_shape and AscendFlashAttnImpl.
    """
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    import vllm.envs as envs_vllm
    monkeypatch.setattr(envs_vllm, "VLLM_KV_CACHE_LAYOUT", None, raising=False)

    from vllm.config import KVTransferConfig, set_current_vllm_config
    from vllm.v1.attention.backends.utils import (
        get_supported_kv_cache_layouts,
        record_kv_cache_layout,
        resolve_kv_cache_layout,
    )
    from vllm_ascend.distributed.kv_transfer import register_connector
    register_connector()
    from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
    from vllm_ascend.attention.flash_attn_v1 import (
        FLASH_ATTN_LAYOUT_PA_BNBD,
        AscendFlashAttnImpl,
    )

    clear_ascend_config()
    vllm_cfg = _make_mock_vllm_config(
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeConnectorV2",
            kv_role="kv_producer",
        ),
        additional_config={
            "enable_flash_attn": True,
            "ascend_fusion_config": {"enable_flash_attn_pa_bnbd": True},
        },
    )
    init_ascend_config(vllm_cfg)

    try:
        # 1) Simulate Worker.load_model() constructing Impl while kv_cache_layout is None
        with (
            set_current_vllm_config(vllm_cfg),
            patch(
                "vllm_ascend.attention.flash_attn_v1.get_flash_attn_ops",
                return_value=(MagicMock(), MagicMock()),
            ),
        ):
            impl = AscendFlashAttnImpl(
                num_heads=16,
                head_size=256,
                scale=1.0 / 16.0,
                num_kv_heads=4,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="auto",
                logits_soft_cap=None,
                attn_type="decoder",
                kv_sharing_target_layer_name=None,
            )

        # 2) EngineCore resolves layout -> LBHNC and sends set_kv_cache_layout RPC
        supported = [[m.name for m in get_supported_kv_cache_layouts([AscendAttentionBackend])]]
        layout = resolve_kv_cache_layout(vllm_cfg, supported, [])
        assert layout.name == "LBHNC"
        record_kv_cache_layout(vllm_cfg.cache_config, layout.name)

        # 3) initialize_kv_cache() calls get_kv_cache_shape (both inside and outside context)
        shape_outside_ctx = AscendAttentionBackend.get_kv_cache_shape(16, 128, 4, 256)
        with set_current_vllm_config(vllm_cfg):
            shape_inside_ctx = AscendAttentionBackend.get_kv_cache_shape(16, 128, 4, 256)

        assert shape_inside_ctx == (2, 16, 4, 128, 256)
        assert shape_outside_ctx == (2, 16, 4, 128, 256)
        assert impl.use_bnsd_kv_cache is True
        assert impl._layout_kv == FLASH_ATTN_LAYOUT_PA_BNBD
    finally:
        clear_ascend_config()


def test_p1_2_early_kv_write_scoped_to_mooncake_v2_consumer():
    """P1 #2: _use_split_cache_fusion must reject layerwise/non-MooncakeV2
    consumers whose wait_for_layer_load runs inside self.attn, while allowing
    request-fenced MooncakeConnectorV2 consumer with matching layout.
    """
    from vllm.config import KVTransferConfig, set_current_vllm_config
    from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
    from vllm_ascend.attention.flash_attn_v1 import AscendFlashAttnImpl
    from vllm_ascend.patch.worker.patch_qwen3_5 import _use_split_cache_fusion

    def _make_attn(connector_name: str, kv_role: str = "kv_consumer", layout: str = "LBHNC"):
        clear_ascend_config()
        vllm_cfg = _make_mock_vllm_config(
            kv_transfer_config=KVTransferConfig(
                kv_connector=connector_name,
                kv_role=kv_role,
            ),
            additional_config={
                "enable_flash_attn": True,
                "ascend_fusion_config": {
                    "fusion_ops_split_qkv_cache": True,
                    "enable_flash_attn_pa_bnbd": True,
                },
            },
            layout=layout,
        )
        init_ascend_config(vllm_cfg)
        with (
            set_current_vllm_config(vllm_cfg),
            patch(
                "vllm_ascend.attention.flash_attn_v1.get_flash_attn_ops",
                return_value=(MagicMock(), MagicMock()),
            ),
        ):
            impl = AscendFlashAttnImpl(
                num_heads=6,
                head_size=256,
                scale=1.0 / 16.0,
                num_kv_heads=1,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="auto",
                logits_soft_cap=None,
                attn_type="decoder",
                kv_sharing_target_layer_name=None,
            )
        attn_mod = MagicMock()
        attn_mod.attn.impl = impl
        attn_mod.attn.kv_sharing_target_layer_name = None
        attn_mod.num_heads = 6
        attn_mod.num_kv_heads = 1
        attn_mod.head_dim = 256
        attn_mod.rotary_emb.rotary_dim = 64
        attn_mod.attn_output_gate = True
        return attn_mod

    try:
        assert _use_split_cache_fusion(_make_attn("AscendStoreConnector", "kv_consumer")) is False
        assert _use_split_cache_fusion(_make_attn("MooncakeLayerwiseConnector", "kv_consumer")) is False
        assert _use_split_cache_fusion(_make_attn("MooncakeConnectorV2", "kv_both")) is False
        assert _use_split_cache_fusion(_make_attn("MooncakeConnectorV2", "kv_consumer")) is True
    finally:
        clear_ascend_config()


def test_p2_3_async_builder_uses_impl_layout_kv():
    """P2 #3: AscendFlashAttnMetadataBuilder.build must pass impl._layout_kv
    (PA_BNBD under HND/LBHNC) into make_plan and include it in plan cache keys.
    """
    from vllm_ascend.attention.flash_attn_v1 import (
        FLASH_ATTN_LAYOUT_PA_BNBD,
        AscendFlashAttnMetadataBuilder,
    )

    observed_kwargs = {}

    def fake_metadata_op(*args, **kwargs):
        observed_kwargs.update(kwargs)
        return torch.zeros((8,), dtype=torch.int32)

    fake_impl = MagicMock()
    fake_impl.num_heads = 6
    fake_impl.num_kv_heads = 1
    fake_impl.head_size = 256
    fake_impl._layout_kv = FLASH_ATTN_LAYOUT_PA_BNBD
    fake_impl._flash_attn_metadata_op = fake_metadata_op

    fake_layer = MagicMock()
    fake_layer.impl = fake_impl

    builder = AscendFlashAttnMetadataBuilder.__new__(AscendFlashAttnMetadataBuilder)
    builder.layer_names = ["model.layers.3.self_attn.attn"]
    builder._device_metadata_enabled = True
    builder._device_metadata_tasks = ()
    builder._async_buffers = {}
    builder.vllm_config = MagicMock()
    builder.vllm_config.compilation_config.cudagraph_mode = None
    builder.vllm_config.compilation_config.static_forward_context = {
        "model.layers.3.self_attn.attn": fake_layer
    }

    fake_meta = MagicMock()
    fake_meta.num_prefills = 0
    fake_meta.num_reqs = 4
    fake_meta.query_start_loc_gpu = torch.arange(5, dtype=torch.int32)
    fake_meta.seq_lens_gpu = torch.full((4,), 2200, dtype=torch.int32)

    common = MagicMock()
    common.query_start_loc_cpu = torch.arange(5, dtype=torch.int32)
    common.flash_attn_shared_plans = {}

    with (
        patch.object(
            AscendFlashAttnMetadataBuilder.__bases__[0],
            "build",
            return_value=fake_meta,
        ),
        patch("vllm_ascend.attention.flash_attn_v1._copy_flash_lengths"),
    ):
        builder.build(0, common)

    assert observed_kwargs.get("layout_kv") == FLASH_ATTN_LAYOUT_PA_BNBD
    shared_key = next(iter(common.flash_attn_shared_plans.keys()))
    buffer_key = next(iter(builder._async_buffers.keys()))
    assert FLASH_ATTN_LAYOUT_PA_BNBD in shared_key
    assert FLASH_ATTN_LAYOUT_PA_BNBD in buffer_key


def test_p2_4_mooncake_ports_config_priority_and_worker_acl(monkeypatch):
    """P2 #4:
    1) Handshake ports 21000 and 21350 must NOT collide on ASCEND_BASE_PORT.
    2) MOONCAKE_PROTOCOL=rdma must NOT skip cfg.mooncake_device_name.
    3) MooncakePullRecvingThread must initialize ACL context in ThreadPoolExecutor workers.
    """
    from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker, pull_worker
    from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import GlobalTE

    assert hasattr(base_worker, "_derive_ascend_base_port")
    p_21000 = base_worker._derive_ascend_base_port(21000)
    p_21350 = base_worker._derive_ascend_base_port(21350)
    assert p_21000 != p_21350
    assert 1024 <= p_21000 <= 65500
    assert 1024 <= p_21350 <= 65500

    monkeypatch.setenv("MOONCAKE_PROTOCOL", "rdma")
    monkeypatch.delenv("MOONCAKE_DEVICE_NAME", raising=False)
    clear_ascend_config()
    vllm_cfg = _make_mock_vllm_config(
        additional_config={
            "mooncake_protocol": "tcp",
            "mooncake_device_name": "roce_custom_bond0",
        },
    )
    init_ascend_config(vllm_cfg)
    try:
        te_holder = GlobalTE()
        fake_te = MagicMock()
        fake_te.initialize.return_value = 0
        fake_mod = types.SimpleNamespace(TransferEngine=lambda: fake_te)
        with patch.dict(
            "sys.modules",
            {"mooncake": types.SimpleNamespace(engine=fake_mod), "mooncake.engine": fake_mod},
        ):
            te_holder.get_transfer_engine("127.0.0.1", device_name=None)
        fake_te.initialize.assert_called_once_with(
            "127.0.0.1", "P2PHANDSHAKE", "rdma", "roce_custom_bond0"
        )
    finally:
        clear_ascend_config()

    init_src = inspect.getsource(pull_worker.MooncakePullRecvingThread.__init__)
    run_src = inspect.getsource(pull_worker.MooncakePullRecvingThread.run)
    assert "_init_transfer_worker_acl_context" in init_src
    assert "torch.empty" not in run_src




def test_p2_4_worker_acl_context_verification_and_custom_backend_registration():
    """Verify @register_backend decorates AscendAttentionBackend and
    _init_transfer_worker_acl_context binds & validates ACL context on worker threads.
    """
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm_ascend.attention import attention_v1
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_worker

    assert inspect.isclass(AscendAttentionBackend)
    assert not hasattr(attention_v1._is_bnsd_kv_cache_layout_name, "get_kv_cache_shape")
    assert inspect.getsource(AscendAttentionBackend).lstrip().startswith('@register_backend(AttentionBackendEnum.CUSTOM, "ASCEND")')

    fake_acl_rt = MagicMock()
    fake_acl_rt.set_context.return_value = 0
    fake_acl_rt.get_context.return_value = (123456, 0)
    fake_acl = types.SimpleNamespace(rt=fake_acl_rt)
    with (
        patch("torch.npu.set_device") as mock_set_dev,
        patch.dict("sys.modules", {"acl": fake_acl}),
    ):
        pull_worker._init_transfer_worker_acl_context("npu:0", 123456)
    mock_set_dev.assert_called_once_with("npu:0")
    fake_acl_rt.set_context.assert_called_once_with(123456)
    fake_acl_rt.get_context.assert_called_once()


def test_r2_v3_default_rdma_pp_gt_1_preserves_mlx5_bond_0_filter(monkeypatch):
    """Default RDMA (no env/config override) with PP>1 passes str(current_device())
    as device_name from V1 mooncake_connector and V2 base_worker; GlobalTE must
    preserve parent NIC filter default ("rdma", "mlx5_bond_0") instead of ("rdma", "0").
    """
    from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
    from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import GlobalTE

    monkeypatch.delenv("MOONCAKE_PROTOCOL", raising=False)
    monkeypatch.delenv("MOONCAKE_DEVICE_NAME", raising=False)
    clear_ascend_config()
    vllm_cfg = _make_mock_vllm_config(additional_config={})
    init_ascend_config(vllm_cfg)
    try:
        for pp_device_arg in (None, "0", "3"):
            te_holder = GlobalTE()
            fake_te = MagicMock()
            fake_te.initialize.return_value = 0
            fake_mod = types.SimpleNamespace(TransferEngine=lambda: fake_te)
            with patch.dict(
                "sys.modules",
                {"mooncake": types.SimpleNamespace(engine=fake_mod), "mooncake.engine": fake_mod},
            ):
                te_holder.get_transfer_engine("127.0.0.1", device_name=pp_device_arg)
            fake_te.initialize.assert_called_once_with(
                "127.0.0.1", "P2PHANDSHAKE", "rdma", "mlx5_bond_0"
            )
    finally:
        clear_ascend_config()


def test_r2_v3_shared_protocol_resolution_strips_whitespace(monkeypatch):
    """Configured protocol values like  ascend  must strip/normalize identically
    in port derivation (base_worker) and TransferEngine initialization.
    """
    import os
    from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker
    from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import (
        GlobalTE,
        resolve_mooncake_protocol,
    )

    monkeypatch.delenv("MOONCAKE_PROTOCOL", raising=False)
    monkeypatch.delenv("MOONCAKE_DEVICE_NAME", raising=False)
    monkeypatch.delenv("ASCEND_BASE_PORT", raising=False)
    clear_ascend_config()
    vllm_cfg = _make_mock_vllm_config(additional_config={"mooncake_protocol": " ascend "})
    ascend_cfg = init_ascend_config(vllm_cfg)
    try:
        assert resolve_mooncake_protocol(ascend_cfg) == "ascend"
        # Simulate base_worker.__init__ port derivation logic using shared resolver
        mc_proto = resolve_mooncake_protocol(ascend_cfg)
        if mc_proto == "ascend" and "ASCEND_BASE_PORT" not in os.environ:
            monkeypatch.setenv("ASCEND_BASE_PORT", str(base_worker._derive_ascend_base_port(21350)))
        assert os.environ.get("ASCEND_BASE_PORT") == str(base_worker._derive_ascend_base_port(21350))

        te_holder = GlobalTE()
        fake_te = MagicMock()
        fake_te.initialize.return_value = 0
        fake_mod = types.SimpleNamespace(TransferEngine=lambda: fake_te)
        with (
            patch("torch.npu.current_device", return_value=0),
            patch("torch.npu.set_device"),
            patch("torch.empty", return_value=torch.zeros(1)),
            patch.dict(
                "sys.modules",
                {"mooncake": types.SimpleNamespace(engine=fake_mod), "mooncake.engine": fake_mod},
            ),
        ):
            te_holder.get_transfer_engine("127.0.0.1", device_name=None)
        fake_te.initialize.assert_called_once_with("127.0.0.1", "P2PHANDSHAKE", "ascend", "")
    finally:
        clear_ascend_config()


def test_r2_v3_mooncake_base_worker_init_pp_gt_1_and_whitespace_protocol(monkeypatch):
    """Directly exercise MooncakeBaseConnectorWorker.__init__ under PP>1:
    1) Default RDMA (no env/config override, PP=2) passes (rdma, mlx5_bond_0);
    2) mooncake_protocol= ascend  derives ASCEND_BASE_PORT and passes (ascend, 0).
    """
    import os
    from vllm.config import KVTransferConfig
    from vllm_ascend.ascend_config import clear_ascend_config
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker
    from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import GlobalTE

    class _DummyWorker(base_worker.MooncakeBaseConnectorWorker):
        def register_kv_caches(self, kv_caches):
            pass
        def get_transfer_results(self):
            raise NotImplementedError
        def get_block_ids_with_load_errors(self):
            return set()
        def start_load_kv(self, metadata):
            pass

    def _run_worker_init(additional_config):
        clear_ascend_config()
        vllm_cfg = _make_mock_vllm_config(
            kv_transfer_config=KVTransferConfig(
                kv_connector="MooncakeConnectorV2",
                kv_role="kv_producer",
                kv_port=21350,
            ),
            additional_config=additional_config,
        )
        vllm_cfg.parallel_config.pipeline_parallel_size = 2
        vllm_cfg.parallel_config.data_parallel_rank_local = 0
        vllm_cfg.parallel_config.data_parallel_size_local = 1
        vllm_cfg.parallel_config.data_parallel_rank = 0
        kv_cache_cfg = types.SimpleNamespace(num_blocks=16, kv_cache_groups=[])
        te_holder = GlobalTE()
        fake_te = MagicMock()
        fake_te.initialize.return_value = 0
        fake_te.get_rpc_port.return_value = 45000
        fake_mod = types.SimpleNamespace(TransferEngine=lambda: fake_te)
        with (
            patch.object(base_worker, "global_te", te_holder),
            patch.object(base_worker, "get_tensor_model_parallel_rank", return_value=0),
            patch.object(base_worker, "get_tp_group", return_value=types.SimpleNamespace(world_size=1)),
            patch.object(base_worker, "get_pp_group", return_value=types.SimpleNamespace(rank_in_group=0)),
            patch.object(base_worker, "get_pcp_group", return_value=types.SimpleNamespace(rank_in_group=0, world_size=1)),
            patch.object(base_worker, "get_decode_context_model_parallel_world_size", return_value=1),
            patch.object(base_worker, "get_ip", return_value="127.0.0.1"),
            patch("torch.npu.current_device", return_value=0),
            patch("torch.npu.set_device"),
            patch("torch.empty", return_value=torch.zeros(1)),
            patch.dict(
                "sys.modules",
                {"mooncake": types.SimpleNamespace(engine=fake_mod), "mooncake.engine": fake_mod},
            ),
        ):
            _DummyWorker(vllm_cfg, "eng-0", kv_cache_cfg)
        return fake_te

    try:
        monkeypatch.delenv("MOONCAKE_PROTOCOL", raising=False)
        monkeypatch.delenv("MOONCAKE_DEVICE_NAME", raising=False)
        monkeypatch.delenv("ASCEND_BASE_PORT", raising=False)
        fake_te_rdma = _run_worker_init({})
        fake_te_rdma.initialize.assert_called_once_with(
            "127.0.0.1", "P2PHANDSHAKE", "rdma", "mlx5_bond_0"
        )
        assert "ASCEND_BASE_PORT" not in os.environ

        fake_te_ascend = _run_worker_init({"mooncake_protocol": " ascend "})
        assert os.environ.get("ASCEND_BASE_PORT") == str(base_worker._derive_ascend_base_port(21350))
        fake_te_ascend.initialize.assert_called_once_with(
            "127.0.0.1", "P2PHANDSHAKE", "ascend", "0"
        )
    finally:
        clear_ascend_config()
