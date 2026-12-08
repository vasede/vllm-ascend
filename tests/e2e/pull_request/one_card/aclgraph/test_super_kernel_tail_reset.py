# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""NPU regression for scattered flags, replay ordering and irregular counts."""

import ctypes

import pytest
import torch
import torch_npu  # noqa: F401
import triton
from triton import language as tl

import vllm_ascend.vllm_ascend_C  # noqa: F401
from vllm_ascend.compilation.super_kernel_tail_reset import SuperKernelTailReset


@triton.jit
def sk_tail_reset_test_producer(flags, before, output, step, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.arange(0, BLOCK)
    old = tl.load(flags + index * 512, index < COUNT, other=0)
    tl.store(before + index, old, index < COUNT)
    value = tl.load(step)
    tl.store(output + index, value * (index + 1), index < COUNT)
    tl.store(flags + index * 512, 1, index < COUNT)


@pytest.mark.parametrize("count", [1, 35, 256])
def test_batched_reset_preserves_flags_and_graph_replay(count):
    torch.npu.set_device(0)
    runtime = ctypes.CDLL("libacl_rt.so")
    runtime.aclrtValueWrite.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p]
    runtime.aclrtValueWrite.restype = ctypes.c_int
    reset = SuperKernelTailReset()
    flags = torch.full((count * 512,), 123, dtype=torch.int64, device="npu")
    flags[::512] = 0
    before = torch.empty(count, dtype=torch.int64, device="npu")
    output = torch.empty_like(before)
    step = torch.ones(1, dtype=torch.int64, device="npu")
    block = triton.next_power_of_2(count)
    sk_tail_reset_test_producer[(1,)](flags, before, output, step, count, block)
    flags[::512] = 0
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        sk_tail_reset_test_producer[(1,)](flags, before, output, step, count, block)
        stream = torch.npu.current_stream().npu_stream
        for i in range(count):
            assert runtime.aclrtValueWrite(flags.data_ptr() + i * 4096, 0, 0, stream) == 0
        reset.capture_handle()
    reset.install(graph)
    assert reset.count == count
    expected = torch.full((count * 512,), 123, dtype=torch.int64)
    expected[::512] = 0
    # Queue multiple replays without a host synchronize between them.
    for iteration in range(20):
        step.fill_(iteration + 2)
        graph.replay()
    torch.npu.synchronize()
    assert torch.equal(flags.cpu(), expected)
    assert torch.count_nonzero(before.cpu()) == 0
    assert torch.equal(output.cpu(), torch.arange(1, count + 1, dtype=torch.int64) * 21)


def test_reset_rejects_writes_before_later_compute():
    torch.npu.set_device(0)
    runtime = ctypes.CDLL("libacl_rt.so")
    runtime.aclrtValueWrite.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p]
    reset = SuperKernelTailReset()
    flags = torch.zeros(512, dtype=torch.int64, device="npu")
    before = torch.empty(1, dtype=torch.int64, device="npu")
    output = torch.empty_like(before)
    step = torch.ones(1, dtype=torch.int64, device="npu")
    sk_tail_reset_test_producer[(1,)](flags, before, output, step, 1, 1)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        stream = torch.npu.current_stream().npu_stream
        assert runtime.aclrtValueWrite(flags.data_ptr(), 0, 0, stream) == 0
        sk_tail_reset_test_producer[(1,)](flags, before, output, step, 1, 1)
        reset.capture_handle()
    with pytest.raises(RuntimeError, match="interleaved"):
        reset.install(graph)


def test_batched_reset_keeps_interleaved_flag_clears():
    torch.npu.set_device(0)
    runtime = ctypes.CDLL("libacl_rt.so")
    runtime.aclrtValueWrite.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p]
    runtime.aclrtValueWrite.restype = ctypes.c_int
    reset = SuperKernelTailReset()
    flags = torch.zeros(1024, dtype=torch.int64, device="npu")
    interleaved_flag = flags[:512]
    tail_flag = flags[512:]
    before = torch.empty(1, dtype=torch.int64, device="npu")
    scratch = torch.empty_like(before)
    output = torch.empty_like(before)
    step = torch.ones_like(before)

    sk_tail_reset_test_producer[(1,)](interleaved_flag, scratch, output, step, 1, 1)
    flags.zero_()
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        stream = torch.npu.current_stream().npu_stream
        sk_tail_reset_test_producer[(1,)](interleaved_flag, scratch, output, step, 1, 1)
        assert runtime.aclrtValueWrite(interleaved_flag.data_ptr(), 0, 0, stream) == 0
        sk_tail_reset_test_producer[(1,)](interleaved_flag, before, output, step, 1, 1)
        sk_tail_reset_test_producer[(1,)](tail_flag, scratch, output, step, 1, 1)
        assert runtime.aclrtValueWrite(tail_flag.data_ptr(), 0, 0, stream) == 0
        reset.capture_handle()

    reset.install(graph)
    assert reset.count == 1
    for _ in range(3):
        graph.replay()
    torch.npu.synchronize()
    assert before.item() == 0
    assert interleaved_flag[0].item() == 1
    assert tail_flag[0].item() == 0
