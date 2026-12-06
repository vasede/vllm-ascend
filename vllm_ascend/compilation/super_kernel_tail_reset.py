# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from threading import get_ident

import torch
import triton
from triton import language as tl
from vllm.logger import logger

RESET_BLOCK_SIZE = 32


@triton.jit
def clear_super_kernel_flags(base, offsets, count: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offset = tl.load(offsets + index, index < count, other=0)
    tl.store(base + offset, 0, index < count)


class SuperKernelTailReset:
    """Own the per-graph addresses and clear them after its last consumer.

    Graph execution and reset are enqueued together on the replay stream.
    Holding the tensors in the replay closure preserves their lifetime until
    the owning graph is released. The graph itself owns the flag allocations.
    """

    def __init__(self):
        import vllm_ascend.vllm_ascend_C  # noqa: F401

        self.stream = torch.npu.current_stream()
        self.base = torch.zeros(1, dtype=torch.int64, device=self.stream.device)
        self.graph_handle = None

    def capture_handle(self):
        self.graph_handle = torch.ops._C_ascend.get_captured_super_kernel_graph(torch.npu.current_stream().npu_stream)

    def install(self, graph):
        offsets = torch.ops._C_ascend.get_super_kernel_tail_reset_offsets(self.graph_handle, self.base.data_ptr())
        if not offsets:
            logger.info("SuperKernel batched tail reset: no zero writes to replace.")
            return
        self.count = len(offsets)
        # Compile on a private scratch buffer before the graph is mutated.
        # The real addresses can only be cleared after the graph has finished.
        scratch_offsets = torch.zeros(self.count, dtype=torch.int64, device=self.stream.device)
        self._launch(scratch_offsets)
        torch.npu.synchronize()
        self.offsets = torch.tensor(offsets, dtype=torch.int64, device="cpu").to(self.stream.device)
        torch.npu.synchronize()
        original_replay = graph.replay
        replay_owner = None

        def replay_with_tail_reset(*args, **kwargs):
            nonlocal replay_owner
            current_owner = (get_ident(), torch.npu.current_stream())
            if replay_owner is None:
                self.base.record_stream(current_owner[1])
                self.offsets.record_stream(current_owner[1])
                replay_owner = current_owner
            elif current_owner != replay_owner:
                raise RuntimeError("SuperKernel batched tail reset must use one replay thread and stream")
            result = original_replay(*args, **kwargs)
            self._launch(self.offsets)
            return result

        disabled = torch.ops._C_ascend.disable_super_kernel_tail_resets(
            self.graph_handle, self.base.data_ptr(), offsets
        )
        if disabled != self.count:
            raise RuntimeError("SuperKernel tail reset task count changed while editing the graph")
        graph.replay = replay_with_tail_reset
        logger.info("SuperKernel batched tail reset enabled: %d zero writes replaced with one kernel.", disabled)

    def _launch(self, offsets):
        clear_super_kernel_flags[(triton.cdiv(self.count, RESET_BLOCK_SIZE),)](
            self.base, offsets, self.count, BLOCK=RESET_BLOCK_SIZE
        )
