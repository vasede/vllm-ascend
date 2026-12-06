# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm_ascend.compilation import super_kernel_tail_reset as module


@pytest.fixture
def setup_reset(monkeypatch):
    stream = SimpleNamespace(device="npu:0", npu_stream=17)
    base = MagicMock()
    base.data_ptr.return_value = 4096
    ops = MagicMock()
    ops.get_captured_super_kernel_graph.return_value = 1234
    ops.get_super_kernel_tail_reset_offsets.return_value = [-512, 1024, 2048]
    ops.disable_super_kernel_tail_resets.return_value = 3
    fake_torch = MagicMock()
    fake_torch.npu.current_stream.return_value = stream
    fake_torch.zeros.return_value = base
    fake_torch.ops._C_ascend = ops
    monkeypatch.setattr(module, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "vllm_ascend.vllm_ascend_C", MagicMock())
    return fake_torch, stream, ops, base


def test_addresses_are_ready_before_graph_mutation(setup_reset, monkeypatch):
    fake_torch, stream, ops, base = setup_reset
    reset = module.SuperKernelTailReset()
    reset.capture_handle()
    ops.get_captured_super_kernel_graph.assert_called_once_with(17)
    sequence = []
    monkeypatch.setattr(reset, "_launch", lambda offsets: sequence.append("clear"))
    fake_torch.npu.synchronize.side_effect = lambda: sequence.append("synchronize")
    ops.disable_super_kernel_tail_resets.side_effect = lambda *args: sequence.append("disable") or 3
    graph = SimpleNamespace(replay=lambda: sequence.append("replay") or "result")
    reset.install(graph)
    assert reset.count == 3
    assert sequence == ["clear", "synchronize", "synchronize", "disable"]
    sequence.clear()
    assert graph.replay() == "result"
    assert sequence == ["replay", "clear"]
    ops.disable_super_kernel_tail_resets.assert_called_once_with(1234, 4096, [-512, 1024, 2048])


def test_no_tail_writes_keep_original_replay(setup_reset):
    fake_torch, stream, ops, base = setup_reset
    ops.get_super_kernel_tail_reset_offsets.return_value = []
    reset = module.SuperKernelTailReset()
    reset.capture_handle()
    original = MagicMock()
    graph = SimpleNamespace(replay=original)
    reset.install(graph)
    assert graph.replay is original
    ops.disable_super_kernel_tail_resets.assert_not_called()


def test_compilation_failure_precedes_mutation(setup_reset, monkeypatch):
    fake_torch, stream, ops, base = setup_reset
    reset = module.SuperKernelTailReset()
    reset.capture_handle()
    monkeypatch.setattr(reset, "_launch", MagicMock(side_effect=RuntimeError("compile failed")))
    with pytest.raises(RuntimeError, match="compile failed"):
        reset.install(SimpleNamespace(replay=MagicMock()))
    ops.disable_super_kernel_tail_resets.assert_not_called()


def test_replay_guard_prevents_launch_on_another_stream_or_thread(setup_reset, monkeypatch):
    fake_torch, stream, ops, base = setup_reset
    reset = module.SuperKernelTailReset()
    reset.capture_handle()
    launch = MagicMock()
    monkeypatch.setattr(reset, "_launch", launch)
    original = MagicMock()
    graph = SimpleNamespace(replay=original)
    reset.install(graph)
    # Capture and first replay may legitimately use different streams.
    replay_stream = object()
    fake_torch.npu.current_stream.return_value = replay_stream
    graph.replay()
    original.assert_called_once()
    launch.reset_mock()
    original.reset_mock()
    fake_torch.npu.current_stream.return_value = stream
    with pytest.raises(RuntimeError, match="one replay thread and stream"):
        graph.replay()
    fake_torch.npu.current_stream.return_value = replay_stream
    original_thread = module.get_ident()
    monkeypatch.setattr(module, "get_ident", lambda: original_thread + 1)
    with pytest.raises(RuntimeError, match="one replay thread and stream"):
        graph.replay()
    original.assert_not_called()
    launch.assert_not_called()


def test_graph_mutation_error_aborts_install(setup_reset, monkeypatch):
    fake_torch, stream, ops, base = setup_reset
    reset = module.SuperKernelTailReset()
    reset.capture_handle()
    monkeypatch.setattr(reset, "_launch", MagicMock())
    ops.disable_super_kernel_tail_resets.side_effect = RuntimeError("update failed")
    original = MagicMock()
    graph = SimpleNamespace(replay=original)
    with pytest.raises(RuntimeError, match="update failed"):
        reset.install(graph)
    assert graph.replay is original
