# SPDX-License-Identifier: Apache-2.0
import importlib.util
import re
import types
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
import vllm_ascend.ops.mega_gdn_decode as mega
from vllm_ascend.ascend_config import clear_ascend_config, get_ascend_config, init_ascend_config


def _init_cfg(*, b64_single: bool = True, v6_fastpath: bool = False, chunked: bool = False):
    vc = MagicMock()
    vc.additional_config = {
        "ascend_fusion_config": {
            "fusion_ops_mega_gdn_decode": True,
            "enable_mega_gdn_b64_single_launch": b64_single,
            "enable_mega_gdn_v6_fastpath": v6_fastpath,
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


def _make_tp4_decode_fixture(batch: int, *, num_prefills: int = 0):
    nk, nv = 4, 12
    qkv_dim = (2 * nk + nv) * 128  # 2560
    z_dim = nv * 128  # 1536
    ba_cols = 2 * nv  # 24
    slots = 96
    conv = torch.zeros((slots, 3, qkv_dim), dtype=torch.bfloat16)
    ssm = torch.zeros((slots, nv, 128, 128), dtype=torch.float32)
    layer = types.SimpleNamespace(
        prefix="model.layers.0.linear_attn",
        num_spec=0,
        key_dim=2048,
        value_dim=6144,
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
        tp_size=4,
        kv_cache=(conv, ssm),
        A_log=torch.zeros((nv,), dtype=torch.float32),
        _mega_gdn_dt_bias=torch.zeros((nv,), dtype=torch.float32),
        _mega_gdn_strided_ready=True,
        _mega_gdn_strided_batch_ready=True,
        _mega_gdn_v6_fastpath_ready=True,
        out_proj=types.SimpleNamespace(weight=torch.zeros((5120, 1536), dtype=torch.bfloat16)),
    )
    meta = types.SimpleNamespace(
        num_prefills=num_prefills,
        num_spec_decodes=0,
        spec_sequence_masks=None,
        num_decodes=batch if num_prefills == 0 else 0,
        num_actual_tokens=batch,
        non_spec_state_indices_tensor=torch.arange(1, batch + 1, dtype=torch.int32),
    )
    # Simulate _fused_ba_inputs: single [batch, 4120] buffer split into [batch, 4096] and [batch, 24]
    fused = torch.arange(batch * (qkv_dim + z_dim + ba_cols), dtype=torch.float32).to(torch.bfloat16)
    fused = fused.view(batch, qkv_dim + z_dim + ba_cols)
    qkvz, ba = fused.split([qkv_dim + z_dim, ba_cols], dim=-1)
    conv_w = torch.zeros((4, qkv_dim), dtype=torch.bfloat16)
    output = torch.zeros((batch, nv, 128), dtype=torch.bfloat16)
    return layer, meta, fused, qkvz, ba, conv_w, output


def test_v6_fastpath_default_false_preserves_r3_15arg_and_split(monkeypatch):
    try:
        _init_cfg(b64_single=True, v6_fastpath=False)
        assert get_ascend_config().ascend_fusion_config.enable_mega_gdn_v6_fastpath is False
        monkeypatch.setattr(mega, "is_950", lambda: True)
        monkeypatch.setattr(mega, "get_weight_prefetch_method", lambda: None)

        layer, meta, _, qkvz, ba, conv_w, output = _make_tp4_decode_fixture(36)
        calls = []

        def _fake_op(*args):
            calls.append(args)

        fake_ns = types.SimpleNamespace(mega_gdn_decode_strided_batch=_fake_op)
        def _cpu_split(qkvz_in, ba_in, qkv_d, z_d, hv_d):
            bh = ba_in.shape[-1] // 2
            return (
                qkvz_in[:, :qkv_d].contiguous(),
                qkvz_in[:, qkv_d : qkv_d + z_d].contiguous().view(qkvz_in.shape[0], -1, hv_d),
                ba_in[:, :bh].contiguous(),
                ba_in[:, bh:].contiguous(),
            )

        split_spy = Mock(side_effect=_cpu_split)
        monkeypatch.setattr(mega, "split_gdn_projection", split_spy)

        def _core(qkv, b, a, out, mega_z=None):
            assert mega.supports_mega_gdn_decode(layer, meta, qkv, mega_z, b, a, conv_w, out)
            mega.run_mega_gdn_decode(layer, meta, qkv, mega_z, b, a, conv_w, out)
            return True

        layer._forward_core = _core
        ctx = types.SimpleNamespace(
            no_compile_layers={layer.prefix: layer},
            attn_metadata={layer.prefix: meta},
        )
        monkeypatch.setattr(mega, "get_forward_context", lambda: ctx)
        with patch.object(torch.ops, "_C_ascend", fake_ns, create=True):
            mega.ascend_gdn_core_with_projection(qkvz, ba, output, layer.prefix)

        assert split_spy.call_count == 1
        assert len(calls) == 1
        assert len(calls[0]) == 15  # Exact R3 15-arg call when v6_fastpath=False
        assert calls[0][0].is_contiguous()
    finally:
        clear_ascend_config()


@pytest.mark.parametrize("batch", [1, 2, 16, 32, 36, 40, 64])
def test_v6_fastpath_skips_split_and_passes_zero_copy_strided_views(monkeypatch, batch):
    try:
        _init_cfg(b64_single=True, v6_fastpath=True)
        monkeypatch.setattr(mega, "is_950", lambda: True)
        monkeypatch.setattr(mega, "get_weight_prefetch_method", lambda: None)

        layer, meta, fused, qkvz, ba, conv_w, output = _make_tp4_decode_fixture(batch)
        calls = []

        def _fake_v2_op(*args):
            calls.append(args)

        v1_spy = Mock(side_effect=AssertionError("V1 mega_gdn_decode_strided_batch must not run on v6 fastpath!"))
        fake_ns = types.SimpleNamespace(
            mega_gdn_decode_strided_batch=v1_spy,
            mega_gdn_decode_strided_batch_v2=_fake_v2_op,
            has_mega_gdn_decode_strided_batch_v2=lambda: True,
        )
        split_spy = Mock(side_effect=AssertionError("split_gdn_projection must not run on v6 decode fastpath!"))
        monkeypatch.setattr(mega, "split_gdn_projection", split_spy)

        def _core(qkv, b, a, out, mega_z=None):
            assert mega.supports_mega_gdn_decode(layer, meta, qkv, mega_z, b, a, conv_w, out)
            mega.run_mega_gdn_decode(layer, meta, qkv, mega_z, b, a, conv_w, out)
            return True

        layer._forward_core = _core
        ctx = types.SimpleNamespace(
            no_compile_layers={layer.prefix: layer},
            attn_metadata={layer.prefix: meta},
        )
        monkeypatch.setattr(mega, "get_forward_context", lambda: ctx)
        with patch.object(torch.ops, "_C_ascend", fake_ns, create=True):
            mega.ascend_gdn_core_with_projection(qkvz, ba, output, layer.prefix)

        split_spy.assert_not_called()
        assert len(calls) == 1
        args = calls[0]
        assert len(args) == 16
        qkv_arg, z_arg, b_arg, a_arg = args[:4]
        enable_double_buf = args[15]
        assert enable_double_buf is (batch > 1)
        # Zero-copy storage aliasing directly into fused [batch, 4120] output!
        elem_sz = fused.element_size()
        assert qkv_arg.data_ptr() == fused.data_ptr()
        assert z_arg.data_ptr() == fused.data_ptr() + 2560 * elem_sz
        assert b_arg.data_ptr() == fused.data_ptr() + 4096 * elem_sz
        assert a_arg.data_ptr() == fused.data_ptr() + 4108 * elem_sz
        if batch > 1:
            assert qkv_arg.stride() == (4120, 1)
            assert z_arg.stride() == (4120, 128, 1)
            assert b_arg.stride() == (4120, 1)
            assert a_arg.stride() == (4120, 1)
        torch.testing.assert_close(qkv_arg, fused[:, :2560], rtol=0, atol=0)
        torch.testing.assert_close(z_arg, fused[:, 2560:4096].reshape(batch, 12, 128), rtol=0, atol=0)
        torch.testing.assert_close(b_arg, fused[:, 4096:4108], rtol=0, atol=0)
        torch.testing.assert_close(a_arg, fused[:, 4108:4120], rtol=0, atol=0)
    finally:
        clear_ascend_config()


def test_v6_fastpath_prefill_and_over_limit_fallback_to_split(monkeypatch):
    try:
        _init_cfg(b64_single=True, v6_fastpath=True, chunked=True)
        monkeypatch.setattr(mega, "is_950", lambda: True)
        monkeypatch.setattr(mega, "get_weight_prefetch_method", lambda: None)

        # 1) Prefill batch (num_prefills=1) must use split_gdn_projection
        layer_p, meta_p, _, qkvz_p, ba_p, _, out_p = _make_tp4_decode_fixture(16, num_prefills=1)
        split_called = []

        def _fake_split(qkvz, ba, qkv_d, z_d, hv_d):
            split_called.append(qkvz.shape[0])
            bh = ba.shape[-1] // 2
            return (
                qkvz[:, :qkv_d].contiguous(),
                qkvz[:, qkv_d : qkv_d + z_d].contiguous().view(qkvz.shape[0], -1, hv_d),
                ba[:, :bh].contiguous(),
                ba[:, bh:].contiguous(),
            )

        monkeypatch.setattr(mega, "split_gdn_projection", _fake_split)
        layer_p._forward_core = lambda *a, **kw: True
        ctx_p = types.SimpleNamespace(
            no_compile_layers={layer_p.prefix: layer_p},
            attn_metadata={layer_p.prefix: meta_p},
        )
        monkeypatch.setattr(mega, "get_forward_context", lambda: ctx_p)
        mega.ascend_gdn_core_with_projection(qkvz_p, ba_p, out_p, layer_p.prefix)
        assert split_called == [16]

        # 2) B=80 (> single_limit=64) must also use split_gdn_projection
        layer_80, meta_80, _, qkvz_80, ba_80, _, out_80 = _make_tp4_decode_fixture(80)
        layer_80._forward_core = lambda *a, **kw: True
        ctx_80 = types.SimpleNamespace(
            no_compile_layers={layer_80.prefix: layer_80},
            attn_metadata={layer_80.prefix: meta_80},
        )
        monkeypatch.setattr(mega, "get_forward_context", lambda: ctx_80)
        mega.ascend_gdn_core_with_projection(qkvz_80, ba_80, out_80, layer_80.prefix)
        assert split_called == [16, 80]
    finally:
        clear_ascend_config()


def test_phase3_strided_ab_compaction_and_phase4_double_buf_event_balance():
    """Verify exact Phase 3 strided a/b compaction & Phase 4 hardware event 1:1 pairing across B=2..64."""
    nv = 12
    aiv_cores = 56
    for batch in (2, 3, 17, 32, 36, 38, 40, 63, 64):
        fused = torch.arange(batch * 4120, dtype=torch.int32)
        a_strided = fused.as_strided((batch, nv), (4120, 1), 4108)
        b_strided = fused.as_strided((batch, nv), (4120, 1), 4096)
        a_flat_expected = a_strided.contiguous().view(-1)
        b_flat_expected = b_strided.contiguous().view(-1)

        total_heads = batch * nv
        heads_per_core = total_heads // aiv_cores
        extra = total_heads % aiv_cores

        for cid in range(aiv_cores):
            start = cid * heads_per_core + (cid if cid < extra else extra)
            count = heads_per_core + (1 if cid < extra else 0)
            if count == 0:
                continue
            # Mirror exact Phase 3 C++ segment gather
            first_b = start // nv
            last_b = (start + count - 1) // nv
            compacted_a, compacted_b = [], []
            for r in range(first_b, last_b + 1):
                seg_first = start if r == first_b else r * nv
                seg_last = (start + count) if r == last_b else (r + 1) * nv
                col_start = seg_first - r * nv
                seg_len = seg_last - seg_first
                assert 1 <= seg_len <= 64
                compacted_a.extend(a_strided[r, col_start : col_start + seg_len].tolist())
                compacted_b.extend(b_strided[r, col_start : col_start + seg_len].tolist())
            assert compacted_a == a_flat_expected[start : start + count].tolist()
            assert compacted_b == b_flat_expected[start : start + count].tolist()

            # Mirror exact Phase 4 DoubleBufSsmState hardware flag state machine under active/padded patterns
            for active_pat in (
                [True] * batch,
                [i < batch - 2 for i in range(batch)],
                [i % 2 == 0 for i in range(batch)],
            ):
                hw_flags = {}

                def _set(p1, p2, ev):
                    assert not hw_flags.get((p1, p2, ev), False), f"Double set_flag on {(p1, p2, ev)}!"
                    hw_flags[(p1, p2, ev)] = True

                def _wait(p1, p2, ev):
                    assert hw_flags.get((p1, p2, ev), False), f"Unmatched wait_flag on {(p1, p2, ev)}!"
                    hw_flags[(p1, p2, ev)] = False

                defer_norm = 1 < count <= 8
                m2_v = [False, False]
                st_m3 = [False, False]
                vz_v = [False, False]
                out_m3 = False
                zero_m3 = False

                def _prefetch(h_idx, slot_p):
                    if not active_pat[h_idx // nv]:
                        return
                    if st_m3[slot_p]:
                        _wait("MTE3", "MTE2", slot_p)
                        st_m3[slot_p] = False
                    if vz_v[slot_p]:
                        _wait("V", "MTE2", 4 + slot_p)
                        vz_v[slot_p] = False
                    _set("MTE2", "V", 2 + slot_p)
                    m2_v[slot_p] = True

                _prefetch(start, 0)
                for t in range(count):
                    h_idx = start + t
                    cur = t & 1
                    nxt = (t + 1) & 1
                    if not active_pat[h_idx // nv]:
                        if t + 1 < count:
                            _prefetch(h_idx + 1, nxt)
                        if not defer_norm:
                            if zero_m3:
                                _wait("MTE3", "V", 4)
                                zero_m3 = False
                            _set("V", "MTE3", 4)
                            _wait("V", "MTE3", 4)
                            _set("MTE3", "V", 4)
                            zero_m3 = True
                        continue
                    _set("MTE2", "V", 6)
                    _wait("MTE2", "V", 6)
                    _set("V", "MTE2", 6)
                    _wait("V", "MTE2", 6)
                    if m2_v[cur]:
                        _wait("MTE2", "V", 2 + cur)
                        m2_v[cur] = False
                    if t + 1 < count:
                        _prefetch(h_idx + 1, nxt)
                    _set("V", "MTE3", cur)
                    _wait("V", "MTE3", cur)
                    _set("MTE3", "MTE2", cur)
                    st_m3[cur] = True
                    if not defer_norm:
                        if out_m3:
                            _wait("MTE3", "V", 5)
                            out_m3 = False
                        _set("V", "MTE3", 5)
                        _wait("V", "MTE3", 5)
                        _set("MTE3", "V", 5)
                        out_m3 = True
                    _set("V", "MTE2", 4 + cur)
                    vz_v[cur] = True

                if m2_v[0]:
                    _wait("MTE2", "V", 2)
                if m2_v[1]:
                    _wait("MTE2", "V", 3)
                if st_m3[0]:
                    _wait("MTE3", "MTE2", 0)
                if st_m3[1]:
                    _wait("MTE3", "MTE2", 1)
                if vz_v[0]:
                    _wait("V", "MTE2", 4)
                if vz_v[1]:
                    _wait("V", "MTE2", 5)
                if out_m3:
                    _wait("MTE3", "V", 5)
                if zero_m3:
                    _wait("MTE3", "V", 4)

                assert all(not v for v in hw_flags.values()), f"Sticky hardware flags left: {hw_flags}"


def test_example_proxy_separates_prefill_http_from_kv_cache(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    import httpx

    repo_root = Path(__file__).resolve().parents[3]
    proxy_path = repo_root / "examples" / "disaggregated_prefill_v1" / "load_balance_proxy_server_example.py"
    spec = importlib.util.spec_from_file_location("example_proxy_v3", proxy_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sched = mod.SharedProxyScheduler(
        [("127.0.0.1", 18100), ("127.0.0.1", 18101), ("127.0.0.1", 18102), ("127.0.0.1", 18103)],
        [("127.0.0.1", 18200)],
    )
    picks = [sched.begin_request(10.0) for _ in range(4)]
    assert [p["port"] for p in picks] == [18100, 18101, 18102, 18103]
    k3 = mod.server_key("127.0.0.1", 18103)
    sched.prefillers[k3].active_kv_cache = 50.0
    sched.release_prefill_http(k3)
    assert sched.begin_request(10.0)["port"] == 18103

    # Verify HTTP 200 with non-JSON or non-dict JSON body releases KV pressure and request_num cleanly
    sched2 = mod.SharedProxyScheduler([("127.0.0.1", 18100)], [("127.0.0.1", 18200)])
    rt = mod.WorkerRuntime(sched2)
    monkeypatch.setattr(mod, "runtime", rt)
    monkeypatch.setattr(mod, "global_args", types.SimpleNamespace(max_retries=0, retry_delay=0.01))
    fake_client = MagicMock(spec=httpx.AsyncClient)
    fake_client.base_url = "http://127.0.0.1:18100/v1"
    monkeypatch.setattr(rt, "get_client", AsyncMock(return_value=fake_client))

    bad_resp = MagicMock()
    bad_resp.json.side_effect = ValueError("not json")
    monkeypatch.setattr(mod, "send_request_to_service", AsyncMock(return_value=bad_resp))
    with pytest.raises(ValueError, match="not json"):
        asyncio.run(mod.assign_instances("completions", {"prompt": "hi", "max_tokens": 8}, 64, is_initial_request=True))
    srv = sched2.prefillers[mod.server_key("127.0.0.1", 18100)]
    assert srv.active_prefill_http == 0
    assert srv.active_kv_cache == 0.0
    assert sched2.request_num == 0


    non_dict_resp = MagicMock()
    non_dict_resp.json.return_value = [1, 2, 3]
    monkeypatch.setattr(mod, "send_request_to_service", AsyncMock(return_value=non_dict_resp))
    with pytest.raises(ValueError, match="Prefill response JSON must be a dict"):
        asyncio.run(mod.assign_instances("completions", {"prompt": "hi", "max_tokens": 8}, 64, is_initial_request=True))
    assert srv.active_prefill_http == 0
    assert srv.active_kv_cache == 0.0
    assert sched2.request_num == 0


def test_non_v2_dispatch_closes_legacy_v1_pad_pair_race_and_rejects_missing_v2(monkeypatch, tmp_path):
    """Regression test for R4 v2 P1 + #004864 R4 v2 (ba2690cdd) same-library V1/V2 counterexample:
    Replay the exact TP4 B=16 tail-padding sample `[53..61, 0, 63..66, -1, 0]` through
    `ascend_gdn_core_with_projection -> supports_mega_gdn_decode -> run_mega_gdn_decode`:
    1) (requested=True, v2_ready=False): raises clear RuntimeError without calling V1 or V2.
    2) (requested=False, v2_ready=False, v1_safe=False): never calls V1 on B=16 or B=80, executing
       padding-safe PyTorch GDN decode with exact +0.0 inactive rows and untouched slot 0 / canaries.
    3) (requested=False, v2_ready=True, v1_safe=False — exact ba2690cdd R4 v2 vendor counterexample!):
       even though V2 is ready in the same libcust_opapi.so with NO OPP shadowing, V1 lacks a verified
       Phase-1 barrier stamp, so fastpath=False MUST route to safe PyTorch decode and NEVER enter V1!
    4) (requested=False, v2_ready=True, v1_safe=True — stamped R4 v3 vendor): enters patched 15-arg V1.
    """
    import hashlib
    import json

    tail_pad_idx = [53, 54, 55, 56, 57, 58, 59, 60, 61, 0, 63, 64, 65, 66, -1, 0]

    def _cpu_split(qkvz_in, ba_in, qkv_d, z_d, hv_d):
        bh = ba_in.shape[-1] // 2
        return (
            qkvz_in[:, :qkv_d].contiguous(),
            qkvz_in[:, qkv_d : qkv_d + z_d].contiguous().view(qkvz_in.shape[0], -1, hv_d),
            ba_in[:, :bh].contiguous(),
            ba_in[:, bh:].contiguous(),
        )

    monkeypatch.setattr(mega, "is_950", lambda: True)
    monkeypatch.setattr(mega, "get_weight_prefetch_method", lambda: None)
    monkeypatch.setattr(mega, "split_gdn_projection", _cpu_split)

    try:
        # Case 1: (requested=True, ready=False) -> fail-fast RuntimeError, 0 V1/V2 calls
        _init_cfg(b64_single=True, v6_fastpath=True)
        layer_err, meta_err, _, qkvz_err, ba_err, conv_w_err, out_err = _make_tp4_decode_fixture(16)
        meta_err.non_spec_state_indices_tensor = torch.tensor(tail_pad_idx, dtype=torch.int32)
        layer_err._mega_gdn_v6_fastpath_ready = False
        v1_err_spy = Mock(side_effect=AssertionError("15-arg V1 must NOT run when requested=True, ready=False"))
        v2_err_spy = Mock(side_effect=AssertionError("16-arg V2 must NOT run when requested=True, ready=False"))
        fake_err_ns = types.SimpleNamespace(
            mega_gdn_decode_strided_batch=v1_err_spy,
            mega_gdn_decode_strided_batch_v2=v2_err_spy,
            has_mega_gdn_decode_strided_batch=lambda: True,
            has_mega_gdn_decode_strided_batch_v2=lambda: False,
            mega_gdn_decode_strided_batch_vendor_path=lambda: "/legacy/r3/libcust_opapi.so",
        )
        layer_err._forward_core = lambda qkv, b, a, out, mega_z=None: (
            mega.run_mega_gdn_decode(layer_err, meta_err, qkv, mega_z, b, a, conv_w_err, out) or True
        )
        ctx_err = types.SimpleNamespace(
            no_compile_layers={layer_err.prefix: layer_err},
            attn_metadata={layer_err.prefix: meta_err},
        )
        monkeypatch.setattr(mega, "get_forward_context", lambda: ctx_err)
        with patch.object(torch.ops, "_C_ascend", fake_err_ns, create=True):
            with pytest.raises(RuntimeError, match="enable_mega_gdn_v6_fastpath=True"):
                mega.ascend_gdn_core_with_projection(qkvz_err, ba_err, out_err, layer_err.prefix)
            with pytest.raises(RuntimeError, match="enable_mega_gdn_v6_fastpath=True"):
                mega.run_mega_gdn_decode(
                    layer_err,
                    meta_err,
                    qkvz_err[:, :2560].contiguous(),
                    qkvz_err[:, 2560:].contiguous().view(16, 12, 128),
                    ba_err[:, :12].contiguous(),
                    ba_err[:, 12:].contiguous(),
                    conv_w_err,
                    out_err,
                )
        v1_err_spy.assert_not_called()
        v2_err_spy.assert_not_called()

        # Case 2: (requested=False, ready=False) with strided conv/ssm + canaries + tail [-1, 0] -> safe Torch path
        _init_cfg(b64_single=True, v6_fastpath=False, chunked=True)
        torch.manual_seed(20261206 + 16 * 31 + 12 * 7)
        slots, nk, nv, qkv_dim, z_dim, ba_cols = 96, 4, 12, 2560, 1536, 24
        cr, sr = 3 * qkv_dim, nv * 128 * 128
        cs, ss = cr + 256, sr + 256
        stor_c = torch.full(((slots - 1) * cs + cr + 64,), 9.0, dtype=torch.bfloat16)
        stor_s = torch.full(((slots - 1) * ss + sr + 64,), 7.0, dtype=torch.float32)
        conv_pool = stor_c.as_strided((slots, 3, qkv_dim), (cs, qkv_dim, 1), storage_offset=32)
        ssm_pool = stor_s.as_strided((slots, nv, 128, 128), (ss, 128 * 128, 128, 1), storage_offset=32)
        init_c = (torch.randn((slots, 3, qkv_dim)) * 0.2).to(torch.bfloat16)
        init_s = torch.randn((slots, nv, 128, 128)) * 0.05
        conv_pool.copy_(init_c)
        ssm_pool.copy_(init_s)
        conv_pool[0].fill_(5.0)
        ssm_pool[0].fill_(6.0)

        layer_fb, meta_fb, _, _, _, _, _ = _make_tp4_decode_fixture(16)
        layer_fb.kv_cache = (conv_pool, ssm_pool)
        layer_fb.A_log = torch.randn((nv,), dtype=torch.float32) * 0.15 - 1.5
        layer_fb._mega_gdn_dt_bias = torch.randn((nv,), dtype=torch.float32) * 0.15
        layer_fb.norm.weight = (torch.ones((128,)) + 0.1 * torch.randn((128,))).to(torch.bfloat16)
        layer_fb._mega_gdn_v6_fastpath_ready = False
        meta_fb.non_spec_state_indices_tensor = torch.tensor(tail_pad_idx, dtype=torch.int32)

        fused_16 = (torch.randn((16, qkv_dim + z_dim + ba_cols)) * 0.3).to(torch.bfloat16)
        qkvz_16, ba_16 = fused_16.split([qkv_dim + z_dim, ba_cols], dim=-1)
        conv_w_16 = (torch.randn((4, qkv_dim)) * 0.2).to(torch.bfloat16)
        out_16 = torch.full((16, nv, 128), float("nan"), dtype=torch.bfloat16)

        v1_legacy_spy = Mock(side_effect=AssertionError("Legacy unpatched V1 must NOT be called when ready=False!"))
        fake_fb_ns = types.SimpleNamespace(
            mega_gdn_decode_strided_batch=v1_legacy_spy,
            has_mega_gdn_decode_strided_batch=lambda: True,
            has_mega_gdn_decode_strided_batch_v2=lambda: False,
            mega_gdn_decode_strided_batch_vendor_path=lambda: "/legacy/r3/op_api/lib/libcust_opapi.so",
        )

        def _core_fb(qkv, b, a, out, mega_z=None):
            assert mega.supports_mega_gdn_decode(layer_fb, meta_fb, qkv, mega_z, b, a, conv_w_16, out)
            mega.run_mega_gdn_decode(layer_fb, meta_fb, qkv, mega_z, b, a, conv_w_16, out)
            return True

        layer_fb._forward_core = _core_fb
        ctx_fb = types.SimpleNamespace(
            no_compile_layers={layer_fb.prefix: layer_fb},
            attn_metadata={layer_fb.prefix: meta_fb},
        )
        monkeypatch.setattr(mega, "get_forward_context", lambda: ctx_fb)
        with patch.object(torch.ops, "_C_ascend", fake_fb_ns, create=True):
            mega.ascend_gdn_core_with_projection(qkvz_16, ba_16, out_16, layer_fb.prefix)

        v1_legacy_spy.assert_not_called()
        assert torch.isfinite(out_16).all()
        inact_u16 = out_16[[9, 14, 15]].view(torch.uint16)
        assert (inact_u16 == 0).all(), "Inactive rows [9, 14, 15] must be exact +0.0 (0x0000)"
        assert torch.equal(conv_pool[0], torch.full_like(conv_pool[0], 5.0))
        assert torch.equal(ssm_pool[0], torch.full_like(ssm_pool[0], 6.0))
        assert torch.equal(stor_c[:32], torch.full((32,), 9.0, dtype=torch.bfloat16))
        assert torch.equal(stor_s[:32], torch.full((32,), 7.0, dtype=torch.float32))
        for s_gap in range(slots - 1):
            assert torch.equal(
                stor_c[32 + s_gap * cs + cr : 32 + (s_gap + 1) * cs],
                torch.full((256,), 9.0, dtype=torch.bfloat16),
            )
            assert torch.equal(
                stor_s[32 + s_gap * ss + sr : 32 + (s_gap + 1) * ss],
                torch.full((256,), 7.0, dtype=torch.float32),
            )
        # Verify active rows match independent row-by-row reference math bit-for-bit
        for row_i, sl in enumerate(tail_pad_idx):
            if sl <= 0:
                continue
            h_hist = init_c[sl].float()
            c_ref = torch.nn.functional.silu(
                (h_hist * conv_w_16[:3].float()).sum(0) + qkvz_16[row_i, :qkv_dim].float() * conv_w_16[3].float()
            ).to(torch.bfloat16)
            q_r, k_r, v_r = c_ref.float().split([nk * 128, nk * 128, nv * 128])
            q_r = (q_r.view(nk, 128) * torch.rsqrt(q_r.view(nk, 128).square().sum(-1, keepdim=True) + 1e-6)) / (
                128.0**0.5
            )
            q_r = q_r.repeat_interleave(nv // nk, 0)
            k_r = k_r.view(nk, 128) * torch.rsqrt(k_r.view(nk, 128).square().sum(-1, keepdim=True) + 1e-6)
            k_r = k_r.repeat_interleave(nv // nk, 0)
            v_r = v_r.view(nv, 128)
            dec = (
                -layer_fb.A_log.exp()
                * torch.nn.functional.softplus(ba_16[row_i, nv:].float() + layer_fb._mega_gdn_dt_bias, threshold=20.0)
            ).exp()
            bet = ba_16[row_i, :nv].float().sigmoid()
            h_s = init_s[sl] * dec[:, None, None]
            d_s = (v_r - (h_s * k_r[:, None, :]).sum(-1)) * bet[:, None]
            h_s = h_s + d_s[:, :, None] * k_r[:, None, :]
            o_b = (h_s * q_r[:, None, :]).sum(-1).to(torch.bfloat16).float()
            y_b = (
                o_b
                * torch.rsqrt(o_b.square().mean(-1, keepdim=True) + 1e-6)
                * layer_fb.norm.weight.float()
                * torch.nn.functional.silu(qkvz_16[row_i, qkv_dim:].view(nv, 128).float())
            ).to(torch.bfloat16)
            torch.testing.assert_close(ssm_pool[sl], h_s, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(out_16[row_i], y_b, rtol=1.6e-2, atol=1.6e-2)

        # Also verify B=80 (> single_limit=64) with ready=False never calls legacy V1
        layer_80, meta_80, _, qkvz_80, ba_80, conv_w_80, out_80 = _make_tp4_decode_fixture(80)
        layer_80._mega_gdn_v6_fastpath_ready = False
        idx_80 = list(range(1, 79)) + [-1, 0]
        meta_80.non_spec_state_indices_tensor = torch.tensor(idx_80, dtype=torch.int32)
        layer_80._forward_core = lambda qkv, b, a, out, mega_z=None: (
            mega.run_mega_gdn_decode(layer_80, meta_80, qkv, mega_z, b, a, conv_w_80, out) or True
        )
        ctx_80 = types.SimpleNamespace(
            no_compile_layers={layer_80.prefix: layer_80},
            attn_metadata={layer_80.prefix: meta_80},
        )
        monkeypatch.setattr(mega, "get_forward_context", lambda: ctx_80)
        with patch.object(torch.ops, "_C_ascend", fake_fb_ns, create=True):
            mega.ascend_gdn_core_with_projection(qkvz_80, ba_80, out_80, layer_80.prefix)
        v1_legacy_spy.assert_not_called()
        assert (out_80[[78, 79]].view(torch.uint16) == 0).all()

        # Case 3 (#004864 counterexample!): Previous R4 v2 (ba2690cdd) vendor installed alone, NO OPP shadowing,
        # V1 & V2 in same libcust_opapi.so -> V2 ready=True, fastpath=False, B=16 tail [-1, 0].
        # Because ba2690cdd's V1 .o lacks the Phase-1 barrier capability stamp, it MUST NOT enter V1!
        r4_v2_vendor = tmp_path / "r4_v2_ba2690cdd_vendor"
        (r4_v2_vendor / "op_api" / "lib").mkdir(parents=True)
        r4_v2_lib = r4_v2_vendor / "op_api" / "lib" / "libcust_opapi.so"
        r4_v2_lib.write_bytes(b"fake_r4_v2_opapi_with_v1_and_v2")
        r4_v2_cfg = r4_v2_vendor / "op_impl" / "ai_core" / "tbe" / "kernel" / "config" / "ascend950"
        r4_v2_cfg.mkdir(parents=True)
        (r4_v2_cfg / "mega_gdn_decode_strided_batch.json").write_text("{}")
        (r4_v2_cfg / "mega_gdn_decode_strided_batch_v2.json").write_text("{}")
        r4_v2_bin = (
            r4_v2_vendor
            / "op_impl"
            / "ai_core"
            / "tbe"
            / "kernel"
            / "ascend950"
            / "mega_gdn_decode_strided_batch"
        )
        r4_v2_bin.mkdir(parents=True)
        (r4_v2_bin / "MegaGdnDecodeStridedBatch_78a16ceec6bf654d444c78c5be3bcac3.o").write_bytes(
            b"unpatched_r4_v2_v1_kernel_obj"
        )
        monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", str(r4_v2_vendor))
        _init_cfg(b64_single=True, v6_fastpath=False)

        layer_v2old, meta_v2old, _, qkvz_v2old, ba_v2old, conv_w_v2old, out_v2old = _make_tp4_decode_fixture(16)
        meta_v2old.non_spec_state_indices_tensor = torch.tensor(tail_pad_idx, dtype=torch.int32)
        out_v2old.fill_(float("nan"))
        layer_v2old._mega_gdn_v6_fastpath_ready = None
        v1_r4v2_spy = Mock(
            side_effect=AssertionError("Old R4 v2 (ba2690cdd) unpatched V1 must NOT run when fastpath=False!")
        )
        v2_r4v2_calls = []
        fake_r4v2_ns = types.SimpleNamespace(
            mega_gdn_decode_strided_batch=v1_r4v2_spy,
            mega_gdn_decode_strided_batch_v2=lambda *a: v2_r4v2_calls.append(len(a)),
            has_mega_gdn_decode_strided_batch=lambda: True,
            has_mega_gdn_decode_strided_batch_v2=lambda: True,
            mega_gdn_decode_strided_batch_vendor_path=lambda: str(r4_v2_lib.resolve()),
            mega_gdn_decode_strided_batch_v2_vendor_path=lambda: str(r4_v2_lib.resolve()),
        )
        layer_v2old._forward_core = lambda qkv, b, a, out, mega_z=None: (
            mega.run_mega_gdn_decode(layer_v2old, meta_v2old, qkv, mega_z, b, a, conv_w_v2old, out) or True
        )
        ctx_v2old = types.SimpleNamespace(
            no_compile_layers={layer_v2old.prefix: layer_v2old},
            attn_metadata={layer_v2old.prefix: meta_v2old},
        )
        monkeypatch.setattr(mega, "get_forward_context", lambda: ctx_v2old)
        with patch.object(torch.ops, "_C_ascend", fake_r4v2_ns, create=True):
            assert mega._is_v2_vendor_ready(layer_v2old) is True
            assert mega._is_v1_strided_batch_padding_safe(layer_v2old) is False
            mega.ascend_gdn_core_with_projection(qkvz_v2old, ba_v2old, out_v2old, layer_v2old.prefix)
        v1_r4v2_spy.assert_not_called()
        assert v2_r4v2_calls == []
        assert torch.isfinite(out_v2old).all()
        assert (out_v2old[[9, 14, 15]].view(torch.uint16) == 0).all()

        # Also verify tampered stamp (mismatching .o SHA256 or known unpatched SHA256) still fails closed!
        (r4_v2_cfg / "mega_gdn_decode_strided_batch_capabilities.json").write_text(
            json.dumps(
                {
                    "phase1_pad_pair_mte3_v_barrier": True,
                    "is_batch_one_active_slot_guard": True,
                    "v1_kernel_obj_sha256": "0" * 64,
                }
            )
        )
        mega._verify_v1_vendor_kernel_stamp.cache_clear()
        with patch.object(torch.ops, "_C_ascend", fake_r4v2_ns, create=True):
            assert mega._is_v1_strided_batch_padding_safe(layer_v2old) is False

        # Case 4: Stamped R4 v3 vendor with matching patched V1 .o SHA256 -> enters patched 15-arg V1!
        patched_v1_bytes = b"patched_r4_v3_v1_kernel_with_phase1_mte3_v_barrier"
        patched_v1_sha = hashlib.sha256(patched_v1_bytes).hexdigest()
        (r4_v2_bin / "MegaGdnDecodeStridedBatch_78a16ceec6bf654d444c78c5be3bcac3.o").write_bytes(patched_v1_bytes)
        (r4_v2_cfg / "mega_gdn_decode_strided_batch_capabilities.json").write_text(
            json.dumps(
                {
                    "phase1_pad_pair_mte3_v_barrier": True,
                    "is_batch_one_active_slot_guard": True,
                    "v1_kernel_obj_sha256": patched_v1_sha,
                }
            )
        )
        mega._verify_v1_vendor_kernel_stamp.cache_clear()
        v1_r4v3_calls = []
        fake_r4v3_ns = types.SimpleNamespace(
            mega_gdn_decode_strided_batch=lambda *a: v1_r4v3_calls.append((len(a), a[9].tolist())),
            mega_gdn_decode_strided_batch_v2=lambda *a: v2_r4v2_calls.append(len(a)),
            has_mega_gdn_decode_strided_batch=lambda: True,
            has_mega_gdn_decode_strided_batch_v2=lambda: True,
            mega_gdn_decode_strided_batch_vendor_path=lambda: str(r4_v2_lib.resolve()),
            mega_gdn_decode_strided_batch_v2_vendor_path=lambda: str(r4_v2_lib.resolve()),
        )
        with patch.object(torch.ops, "_C_ascend", fake_r4v3_ns, create=True):
            assert mega._is_v1_strided_batch_padding_safe(layer_v2old) is True
            mega.ascend_gdn_core_with_projection(qkvz_v2old, ba_v2old, out_v2old, layer_v2old.prefix)
        assert v1_r4v3_calls == [(15, tail_pad_idx)]
    finally:
        clear_ascend_config()


def test_compiled_same_package_and_mixed_r3_r4_vendor_abi_probes(tmp_path):
    """Spawn clean subprocesses verifying:
    1) R4 vendor + R4 ext -> both V1 (15-arg) and V2 (16-arg) ready, dladdr resolves R4 libcust_opapi.so.
    2) R3 vendor + R4 ext -> V1 ready, V2/v6_fastpath False; both v6_fastpath=False and True safely route to 15-arg V1.
    3) Shadowed ASCEND_CUSTOM_OPP_PATH=R3_vendor:R4_vendor + R4 ext -> dladdr base mismatch forces V2 False.
    """
    import json
    import os
    import shutil
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[3]
    r4_vendor = repo_root / "vllm_ascend" / "_cann_ops_custom" / "vendors" / "custom_transformer"
    ext_candidates = list((repo_root / "vllm_ascend").glob("vllm_ascend_C*.so"))
    if not (r4_vendor / "op_api" / "lib" / "libcust_opapi.so").is_file() or not ext_candidates:
        pytest.skip("Compiled vllm_ascend_C and R4 custom_transformer vendor not present in this checkout")

    probe_code = """
import hashlib, importlib.util, json, os, sys, types
from pathlib import Path
from unittest.mock import MagicMock, patch
import torch, torch_npu

def _h(t):
    a = t.detach().cpu().contiguous()
    return hashlib.sha256(bytes(a.untyped_storage())[:a.numel() * a.element_size()]).hexdigest()

pinned_opp = os.environ["ASCEND_CUSTOM_OPP_PATH"]
pinned_ld = os.environ["LD_LIBRARY_PATH"]
repo = Path(os.environ["PYTHONPATH"])
ext_so = sorted((repo / "vllm_ascend").glob("vllm_ascend_C*.so"))[0]
spec = importlib.util.spec_from_file_location("vllm_ascend.vllm_ascend_C", ext_so)
mod = importlib.util.module_from_spec(spec)
sys.modules["vllm_ascend.vllm_ascend_C"] = mod
spec.loader.exec_module(mod)

v1_ready = bool(torch.ops._C_ascend.has_mega_gdn_decode_strided_batch())
v2_ready = bool(torch.ops._C_ascend.has_mega_gdn_decode_strided_batch_v2())
v6_ready = bool(torch.ops._C_ascend.has_mega_gdn_decode_v6_fastpath())
v1_path = torch.ops._C_ascend.mega_gdn_decode_strided_batch_vendor_path()
v2_path = torch.ops._C_ascend.mega_gdn_decode_strided_batch_v2_vendor_path()
v1_nargs = len(torch.ops._C_ascend.mega_gdn_decode_strided_batch.default._schema.arguments)
v2_nargs = len(torch.ops._C_ascend.mega_gdn_decode_strided_batch_v2.default._schema.arguments)

import vllm_ascend.ops.mega_gdn_decode as mega
from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
os.environ["ASCEND_CUSTOM_OPP_PATH"] = pinned_opp
os.environ["LD_LIBRARY_PATH"] = pinned_ld

tail_pad_idx = [53, 54, 55, 56, 57, 58, 59, 60, 61, 0, 63, 64, 65, 66, -1, 0]
route_results = {}
for flag in (False, True):
    vc = MagicMock()
    vc.additional_config = {
        "ascend_fusion_config": {
            "fusion_ops_mega_gdn_decode": True,
            "enable_mega_gdn_b64_single_launch": True,
            "enable_mega_gdn_v6_fastpath": flag,
            "fusion_ops_mega_gdn_chunked_batch": False,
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

    torch.manual_seed(20261206 + 16 * 31 + 12 * 7)
    batch, nk, nv, slots = 16, 4, 12, 96
    qkv_dim, z_dim, ba_cols = 2560, 1536, 24
    conv = (torch.randn((slots, 3, qkv_dim)) * 0.2).to(torch.bfloat16)
    ssm = torch.randn((slots, nv, 128, 128)) * 0.05
    conv[0].fill_(5.0)
    ssm[0].fill_(6.0)
    layer = types.SimpleNamespace(
        prefix="model.layers.0.linear_attn", num_spec=0, key_dim=2048, value_dim=6144,
        head_k_dim=128, head_v_dim=128, conv_kernel_size=4, conv1d=types.SimpleNamespace(bias=None),
        activation="silu",
        norm=types.SimpleNamespace(eps=1e-6, norm_before_gate=True, group_size=None, activation="silu",
                                   weight=torch.ones((128,), dtype=torch.bfloat16)),
        num_k_heads=16, num_v_heads=48, tp_size=4, kv_cache=(conv, ssm),
        A_log=torch.full((nv,), -1.5, dtype=torch.float32), _mega_gdn_dt_bias=torch.zeros((nv,), dtype=torch.float32),
        _mega_gdn_strided_ready=True, _mega_gdn_strided_batch_ready=v1_ready, _mega_gdn_v6_fastpath_ready=None,
        out_proj=types.SimpleNamespace(weight=torch.zeros((5120, 1536), dtype=torch.bfloat16)),
    )
    meta = types.SimpleNamespace(
        num_prefills=0, num_spec_decodes=0, spec_sequence_masks=None,
        num_decodes=batch, num_actual_tokens=batch,
        non_spec_state_indices_tensor=torch.tensor(tail_pad_idx, dtype=torch.int32),
    )
    fused = (torch.randn((batch, qkv_dim + z_dim + ba_cols)) * 0.3).to(torch.bfloat16)
    qkvz, ba = fused.split([qkv_dim + z_dim, ba_cols], dim=-1)
    conv_w = (torch.randn((4, qkv_dim)) * 0.2).to(torch.bfloat16)
    out = torch.full((batch, nv, 128), float("nan"), dtype=torch.bfloat16)
    dispatched = []
    raised = None

    def _cpu_split(qkvz_in, ba_in, qkv_d, z_d, hv_d):
        bh = ba_in.shape[-1] // 2
        return (
            qkvz_in[:, :qkv_d].contiguous(),
            qkvz_in[:, qkv_d : qkv_d + z_d].contiguous().view(qkvz_in.shape[0], -1, hv_d),
            ba_in[:, :bh].contiguous(),
            ba_in[:, bh:].contiguous(),
        )

    def _core(qkv, b, a, out_t, mega_z=None):
        assert mega.supports_mega_gdn_decode(layer, meta, qkv, mega_z, b, a, conv_w, out_t)
        mega.run_mega_gdn_decode(layer, meta, qkv, mega_z, b, a, conv_w, out_t)
        return True

    layer._forward_core = _core
    ctx = types.SimpleNamespace(no_compile_layers={layer.prefix: layer}, attn_metadata={layer.prefix: meta})
    with patch.object(mega, "is_950", lambda: True), \\
         patch.object(mega, "get_weight_prefetch_method", lambda: None), \\
         patch.object(mega, "get_forward_context", lambda: ctx), \\
         patch.object(mega, "split_gdn_projection", side_effect=_cpu_split) as split_m, \\
         patch.object(torch.ops._C_ascend, "mega_gdn_decode_strided_batch",
                      side_effect=lambda *a: dispatched.append(("v1", len(a), int(a[0].shape[0]), a[9].tolist()))), \\
         patch.object(torch.ops._C_ascend, "mega_gdn_decode_strided_batch_v2",
                      side_effect=lambda *a: dispatched.append(("v2", len(a), int(a[0].shape[0]), a[9].tolist()))):
        try:
            mega.ascend_gdn_core_with_projection(qkvz, ba, out, layer.prefix)
        except RuntimeError as exc:
            raised = type(exc).__name__ + ":" + str(exc)

    inact_pos_zero = bool(torch.isfinite(out[[9, 14, 15]]).all() and (out[[9, 14, 15]].view(torch.uint16) == 0).all())
    slot0_ok = bool(
        torch.equal(conv[0], torch.full_like(conv[0], 5.0)) and torch.equal(ssm[0], torch.full_like(ssm[0], 6.0))
    )
    route_results[str(flag)] = {
        "dispatched": dispatched,
        "split_calls": split_m.call_count,
        "raised": raised,
        "inact_pos_zero": inact_pos_zero,
        "slot0_ok": slot0_ok,
        "out_digest": _h(out) if raised is None and not dispatched else "",
        "ssm_digest": _h(ssm) if raised is None and not dispatched else "",
    }
    clear_ascend_config()

print("PROBE_JSON:" + json.dumps({
    "v1_ready": v1_ready, "v2_ready": v2_ready, "v6_ready": v6_ready,
    "v1_padding_safe": mega._is_active_v1_vendor_padding_safe(),
    "v1_path": v1_path, "v2_path": v2_path,
    "v1_nargs": v1_nargs, "v2_nargs": v2_nargs,
    "routes": route_results,
}))
"""

    def _run_probe(opp_path: str, ld_prefix: str) -> dict:
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = str(repo_root)
        env["ASCEND_CUSTOM_OPP_PATH"] = opp_path
        orig_ld = env.get("LD_LIBRARY_PATH", "")
        clean_ld = ":".join(p for p in orig_ld.split(":") if p and str(repo_root) not in p)
        env["LD_LIBRARY_PATH"] = f"{ld_prefix}:{clean_ld}" if clean_ld else ld_prefix
        proc = subprocess.run([sys.executable, "-c", probe_code], env=env, capture_output=True, text=True, check=True)
        for line in proc.stdout.splitlines():
            if line.startswith("PROBE_JSON:"):
                return json.loads(line[len("PROBE_JSON:") :])
        raise AssertionError(f"Missing PROBE_JSON in output: {proc.stdout}\\n{proc.stderr}")

    expected_idx = [53, 54, 55, 56, 57, 58, 59, 60, 61, 0, 63, 64, 65, 66, -1, 0]

    # 1) Same-package R4 vendor + R4 ext -> bundled R4 V1 (when False) and V2 (when True)
    r4_lib = str((r4_vendor / "op_api" / "lib" / "libcust_opapi.so").resolve())
    res_same = _run_probe(str(r4_vendor), str(r4_vendor / "op_api" / "lib"))
    assert res_same["v1_ready"] is True
    assert res_same["v2_ready"] is True
    assert res_same["v6_ready"] is True
    assert res_same["v1_path"] == r4_lib
    assert res_same["v2_path"] == r4_lib
    assert res_same["v1_nargs"] == 15
    assert res_same["v2_nargs"] == 16
    assert res_same["routes"]["False"]["raised"] is None
    assert res_same["routes"]["False"]["dispatched"] == [["v1", 15, 16, expected_idx]]
    assert res_same["routes"]["False"]["split_calls"] == 1
    assert res_same["routes"]["True"]["raised"] is None
    assert res_same["routes"]["True"]["dispatched"] == [["v2", 16, 16, expected_idx]]
    assert res_same["routes"]["True"]["split_calls"] == 0

    # 2) Mixed R3 vendor + R4 ext (frozen R3 repo when mounted, else synthetic vendor with V1 json only)
    r3_frozen_vendor = Path(
        "/mnt/share/clowder-qwen35-27b/vllm-ascend-b-r3/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
    )
    if (r3_frozen_vendor / "op_api" / "lib" / "libcust_opapi.so").is_file():
        r3_vendor = r3_frozen_vendor
    else:
        r3_vendor = tmp_path / "synthetic_r3_vendor"
        (r3_vendor / "op_api" / "lib").mkdir(parents=True)
        r3_cfg_dir = r3_vendor / "op_impl" / "ai_core" / "tbe" / "kernel" / "config" / "ascend950"
        r3_cfg_dir.mkdir(parents=True)
        shutil.copy2(
            r4_vendor / "op_api" / "lib" / "libcust_opapi.so",
            r3_vendor / "op_api" / "lib" / "libcust_opapi.so",
        )
        shutil.copy2(
            r4_vendor
            / "op_impl"
            / "ai_core"
            / "tbe"
            / "kernel"
            / "config"
            / "ascend950"
            / "mega_gdn_decode_strided_batch.json",
            r3_cfg_dir / "mega_gdn_decode_strided_batch.json",
        )

    r3_lib = str((r3_vendor / "op_api" / "lib" / "libcust_opapi.so").resolve())
    res_mixed = _run_probe(str(r3_vendor), str(r3_vendor / "op_api" / "lib"))
    assert res_mixed["v1_ready"] is True
    assert res_mixed["v2_ready"] is False
    assert res_mixed["v6_ready"] is False
    assert res_mixed["v1_path"] == r3_lib
    assert res_mixed["v2_path"] == ""
    assert res_mixed["routes"]["False"]["raised"] is None
    assert res_mixed["routes"]["False"]["dispatched"] == []
    assert res_mixed["routes"]["False"]["inact_pos_zero"] is True
    assert res_mixed["routes"]["False"]["slot0_ok"] is True
    assert res_mixed["routes"]["True"]["dispatched"] == []
    assert res_mixed["routes"]["True"]["raised"] is not None
    assert "enable_mega_gdn_v6_fastpath=True" in res_mixed["routes"]["True"]["raised"]

    # 3) Multi-path shadowed ASCEND_CUSTOM_OPP_PATH=R3_vendor:R4_vendor (R3 LD_LIBRARY_PATH first)
    res_shadowed = _run_probe(
        f"{r3_vendor}:{r4_vendor}",
        f"{r3_vendor / 'op_api' / 'lib'}:{r4_vendor / 'op_api' / 'lib'}",
    )
    assert res_shadowed["v1_ready"] is True
    assert res_shadowed["v2_ready"] is False
    assert res_shadowed["v6_ready"] is False
    assert res_shadowed["routes"]["False"]["raised"] is None
    assert res_shadowed["routes"]["False"]["dispatched"] == []
    assert res_shadowed["routes"]["False"]["inact_pos_zero"] is True
    assert res_shadowed["routes"]["False"]["slot0_ok"] is True
    assert res_shadowed["routes"]["False"]["out_digest"] == res_mixed["routes"]["False"]["out_digest"]
    assert res_shadowed["routes"]["False"]["ssm_digest"] == res_mixed["routes"]["False"]["ssm_digest"]
    assert res_shadowed["routes"]["True"]["dispatched"] == []
    assert "enable_mega_gdn_v6_fastpath=True" in (res_shadowed["routes"]["True"]["raised"] or "")

    # 4) Even if LD_LIBRARY_PATH puts R4 first while ASCEND_CUSTOM_OPP_PATH puts R3_vendor:R4_vendor first,
    # _opp_path_shadows_resolved_v2_vendor() must detect R3 OPP priority and block/fallback identically!
    res_opp_shadow = _run_probe(
        f"{r3_vendor}:{r4_vendor}",
        f"{r4_vendor / 'op_api' / 'lib'}:{r3_vendor / 'op_api' / 'lib'}",
    )
    assert res_opp_shadow["routes"]["False"]["raised"] is None
    assert res_opp_shadow["routes"]["False"]["dispatched"] == []
    assert res_opp_shadow["routes"]["False"]["out_digest"] == res_mixed["routes"]["False"]["out_digest"]
    assert res_opp_shadow["routes"]["True"]["dispatched"] == []
    assert "enable_mega_gdn_v6_fastpath=True" in (res_opp_shadow["routes"]["True"]["raised"] or "")

    # 5) Previous R4 v2 (ba2690cdd) vendor (#004864 counterexample!): same-library V1+V2, V2 ready=True,
    # NO OPP shadowing, but V1 .o is unpatched (frozen R3 2691beac0f75... or unstamped) without capabilities.json!
    r4_v2_old = tmp_path / "r4_v2_ba2690cdd_vendor"
    (r4_v2_old / "op_api" / "lib").mkdir(parents=True)
    shutil.copy2(r4_vendor / "op_api" / "lib" / "libcust_opapi.so", r4_v2_old / "op_api" / "lib" / "libcust_opapi.so")
    r4_v2_cfg_dir = r4_v2_old / "op_impl" / "ai_core" / "tbe" / "kernel" / "config" / "ascend950"
    r4_v2_cfg_dir.mkdir(parents=True)
    for cfg_name in ("mega_gdn_decode_strided_batch.json", "mega_gdn_decode_strided_batch_v2.json"):
        shutil.copy2(
            r4_vendor / "op_impl" / "ai_core" / "tbe" / "kernel" / "config" / "ascend950" / cfg_name,
            r4_v2_cfg_dir / cfg_name,
        )
    r4_v2_v1_bin = (
        r4_v2_old / "op_impl" / "ai_core" / "tbe" / "kernel" / "ascend950" / "mega_gdn_decode_strided_batch"
    )
    r4_v2_v2_bin = (
        r4_v2_old / "op_impl" / "ai_core" / "tbe" / "kernel" / "ascend950" / "mega_gdn_decode_strided_batch_v2"
    )
    r4_v2_v1_bin.mkdir(parents=True)
    r4_v2_v2_bin.mkdir(parents=True)
    r3_v1_objs = sorted(
        (
            r3_vendor / "op_impl" / "ai_core" / "tbe" / "kernel" / "ascend950" / "mega_gdn_decode_strided_batch"
        ).glob("*.o")
    )
    if r3_v1_objs:
        shutil.copy2(r3_v1_objs[0], r4_v2_v1_bin / r3_v1_objs[0].name)
    else:
        (r4_v2_v1_bin / "MegaGdnDecodeStridedBatch_78a16ceec6bf654d444c78c5be3bcac3.o").write_bytes(b"unpatched_v1")
    for f_v2 in (
        r4_vendor / "op_impl" / "ai_core" / "tbe" / "kernel" / "ascend950" / "mega_gdn_decode_strided_batch_v2"
    ).iterdir():
        shutil.copy2(f_v2, r4_v2_v2_bin / f_v2.name)

    res_r4_v2_old = _run_probe(str(r4_v2_old), str(r4_v2_old / "op_api" / "lib"))
    assert res_r4_v2_old["v1_ready"] is True
    assert res_r4_v2_old["v2_ready"] is True
    assert res_r4_v2_old["v6_ready"] is True
    assert res_r4_v2_old["v1_padding_safe"] is False
    # Fastpath=False MUST NOT enter ba2690cdd's unpatched V1 even though V2 ready=True!
    assert res_r4_v2_old["routes"]["False"]["raised"] is None
    assert res_r4_v2_old["routes"]["False"]["dispatched"] == []
    assert res_r4_v2_old["routes"]["False"]["inact_pos_zero"] is True
    assert res_r4_v2_old["routes"]["False"]["slot0_ok"] is True
    assert res_r4_v2_old["routes"]["False"]["out_digest"] == res_mixed["routes"]["False"]["out_digest"]
    # Fastpath=True CAN enter ba2690cdd's V2 (which already has the Phase-1 barrier)!
    assert res_r4_v2_old["routes"]["True"]["raised"] is None
    assert res_r4_v2_old["routes"]["True"]["dispatched"] == [["v2", 16, 16, expected_idx]]

    # 6) With opposite OPP and loader orders, compare against the vendor actually resolved by ACLNN.
    res_r4v2_shadow = _run_probe(
        f"{r4_v2_old}:{r4_vendor}",
        f"{r4_vendor / 'op_api' / 'lib'}:{r4_v2_old / 'op_api' / 'lib'}",
    )
    assert res_r4v2_shadow["v1_padding_safe"] is False
    assert res_r4v2_shadow["routes"]["False"]["raised"] is None
    assert res_r4v2_shadow["routes"]["False"]["dispatched"] == []
    assert res_r4v2_shadow["routes"]["False"]["out_digest"] == res_mixed["routes"]["False"]["out_digest"]
    v2_path = Path(res_r4v2_shadow["v2_path"]).resolve()
    old_v2_path = (r4_v2_old / "op_api" / "lib" / "libcust_opapi.so").resolve()
    fast_route = res_r4v2_shadow["routes"]["True"]
    if v2_path == old_v2_path:
        assert fast_route["raised"] is None
        assert fast_route["dispatched"] == [["v2", 16, 16, expected_idx]]
    else:
        assert v2_path == Path(r4_lib)
        assert fast_route["dispatched"] == []
        assert "enable_mega_gdn_v6_fastpath=True" in (fast_route["raised"] or "")


def test_phase1_conv_loop_drains_mte3_to_v_before_all_inactive_padding_pair():
    """Regression test for Phase-1 conv loop UB write-after-read hazard:
    When `conv_tile != vector_core_idx` and the new pair has `!(first_active || second_active)`
    (e.g., two trailing ACLGraph padding rows `(-1, 0)` in bucket B=16..20, or an odd-B trailing
    single padding row), the `if (first_active || second_active)` MTE2 prefetch block is skipped.
    Without an explicit `PIPE_MTE3 -> PIPE_V` barrier at loop entry, `ZeroConvOutput` (`PIPE_V`)
    immediately zeroes `kConvBuffer0 + kConvOutputHalf` while the previous tile's asynchronous
    `StoreConvBatch` (`PIPE_MTE3`) is still DMA-reading `kConvBuffer0 + kConvOutputHalf` to HBM.
    """
    repo_root = Path(__file__).resolve().parents[3]
    for rel_hdr in (
        "csrc/attention/mega_gdn_decode_strided_batch/op_kernel/mega_gdn_decode_strided_batch_pto_kernel.h",
        "csrc/attention/mega_gdn_decode_strided_batch_v2/op_kernel/mega_gdn_decode_strided_batch_v2_pto_kernel.h",
    ):
        kernel_hdr = (repo_root / rel_hdr).read_text()

        start = kernel_hdr.index("for (int32_t conv_tile = vector_core_idx; conv_tile < conv_task_count;")
        end = kernel_hdr.index("SyncAllAiv();", start)
        phase1_loop = kernel_hdr[start:end]

        guard_start = phase1_loop.index("if (conv_tile != vector_core_idx)")
        guard_open = phase1_loop.index("{", guard_start)
        depth = 0
        guard_close = guard_open
        for idx in range(guard_open, len(phase1_loop)):
            if phase1_loop[idx] == "{":
                depth += 1
            elif phase1_loop[idx] == "}":
                depth -= 1
                if depth == 0:
                    guard_close = idx
                    break
        loop_carry_guard = phase1_loop[guard_open : guard_close + 1]

        # Must drain BOTH MTE3->MTE2 (for active prefetch) AND MTE3->V (for all-inactive ZeroConvOutput)
        mte3_to_mte2 = re.findall(
            r"(set_flag|wait_flag)\s*\(\s*PIPE_MTE3\s*,\s*PIPE_MTE2\s*,\s*(EVENT_ID\d+)\s*\)",
            loop_carry_guard,
        )
        mte3_to_v = re.findall(
            r"(set_flag|wait_flag)\s*\(\s*PIPE_MTE3\s*,\s*PIPE_V\s*,\s*(EVENT_ID\d+)\s*\)",
            loop_carry_guard,
        )
        assert len(mte3_to_mte2) == 2 and mte3_to_mte2[0][0] == "set_flag" and mte3_to_mte2[1][0] == "wait_flag"
        assert mte3_to_mte2[0][1] == mte3_to_mte2[1][1]
        assert len(mte3_to_v) == 2 and mte3_to_v[0][0] == "set_flag" and mte3_to_v[1][0] == "wait_flag", (
            f"Missing 1:1 PIPE_MTE3->PIPE_V drain in {rel_hdr}: {loop_carry_guard}"
        )
        assert mte3_to_v[0][1] == mte3_to_v[1][1]
        # Ensure B=1 invalid/padding slots are guarded either in Run() or at kernel entry before Run<true, ...>
        entry_cpp = (repo_root / rel_hdr).with_name(Path(rel_hdr).name.replace("_pto_kernel.h", ".cpp")).read_text()
        has_entry_b1_guard = "data.batch_size == 1" in entry_cpp or "data.batch_size==1" in entry_cpp
        assert has_entry_b1_guard or ("IsBatchOne || IsActiveSlot" not in phase1_loop), (
            f"Missing B=1 invalid-slot guard in {rel_hdr}"
        )
