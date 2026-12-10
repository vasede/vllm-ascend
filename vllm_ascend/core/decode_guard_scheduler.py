# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Decode-guard scheduler using upstream Scheduler.schedule(throttle_prefills=True)."""

from __future__ import annotations

import time

from vllm.logger import logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request


class _DecodeGuardMixin:
    def _init_decode_guard(self) -> None:
        from vllm_ascend.ascend_config import init_ascend_config

        ascend_cfg = init_ascend_config(self.vllm_config)
        self._decode_guard_cfg = ascend_cfg.scheduler_config.decode_guard_config
        self._waiting_enqueued_at: dict[str, float] = {}
        self._consecutive_tail_drain_steps: int = 0

        srf_cfg = ascend_cfg.scheduler_config.short_request_first_config
        if srf_cfg.enabled:
            from vllm_ascend.core.short_request_first_scheduler import install_short_request_first_waiting_queue

            install_short_request_first_waiting_queue(
                self,
                threshold=srf_cfg.threshold,
                long_max_wait_ms=srf_cfg.long_max_wait_ms,
            )
        logger.info(
            "DecodeGuardScheduler initialized: tail_drain_tokens=%d, max_tail_drain_steps=%d, "
            "min_waiting_prefills=%d, max_prefill_wait_ms=%.2f",
            self._decode_guard_cfg.tail_drain_tokens,
            self._decode_guard_cfg.max_tail_drain_steps,
            self._decode_guard_cfg.min_waiting_prefills,
            self._decode_guard_cfg.max_prefill_wait_ms,
        )

    def add_request(self, request: Request) -> None:
        self._waiting_enqueued_at[request.request_id] = time.monotonic()
        super().add_request(request)  # type: ignore[misc]

    @staticmethod
    def _remaining_decode_steps(request: Request) -> int:
        if request.max_tokens is None:
            return 1 << 30
        in_flight_drafts = max(0, request.num_output_placeholders - 1)
        effective_computed = request.num_computed_tokens - in_flight_drafts
        return (request.num_prompt_tokens + request.max_tokens - 1) - effective_computed

    def _should_force_pure_decode(self) -> bool:
        cfg = self._decode_guard_cfg
        if not cfg.enabled:
            return False

        if not self.waiting and not self.skipped_waiting:
            self._waiting_enqueued_at.clear()

        has_in_progress_prefill = any(r.is_prefill_chunk for r in self.running)
        has_waiting = bool(self.waiting or self.skipped_waiting)
        if not has_in_progress_prefill and not has_waiting:
            self._consecutive_tail_drain_steps = 0
            return False

        next_step = self.current_step + 1
        eligible_decodes = [
            r
            for r in self.running
            if not r.is_prefill_chunk
            and next_step >= getattr(r, "next_decode_eligible_step", 0)
            and self._remaining_decode_steps(r) > 0
        ]
        if not eligible_decodes:
            self._consecutive_tail_drain_steps = 0
            return False

        # Guard 1: Tail-drain nearly completed decode requests before admitting a
        # multi-hundred-ms prefill wave that would stall their final tokens.
        if cfg.tail_drain_tokens > 0:
            has_tail_req = any(self._remaining_decode_steps(r) <= cfg.tail_drain_tokens for r in eligible_decodes)
            if has_tail_req:
                if self._consecutive_tail_drain_steps < cfg.max_tail_drain_steps:
                    self._consecutive_tail_drain_steps += 1
                    return True
                self._consecutive_tail_drain_steps = 0
                return False
            self._consecutive_tail_drain_steps = 0

        # Guard 2: Coalesce newly arrived prefills into larger high-MFU batches
        # instead of fragmenting continuous ACLGraph decode steps.
        if (
            cfg.min_waiting_prefills > 1
            and not has_in_progress_prefill
            and 0 < len(self.waiting) < cfg.min_waiting_prefills
        ):
            try:
                head_req = self.waiting.peek_request()
                enqueued_at = self._waiting_enqueued_at.get(head_req.request_id)
            except IndexError:
                enqueued_at = None
            if enqueued_at is not None:
                wait_ms = (time.monotonic() - enqueued_at) * 1000.0
                if wait_ms < cfg.max_prefill_wait_ms:
                    return True

        return False

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if not throttle_prefills and self._should_force_pure_decode():
            saved_cap_bound = self.prefill_capacity_bound
            self.prefill_capacity_bound = False
            try:
                out = super().schedule(throttle_prefills=True)  # type: ignore[misc]
            finally:
                self.prefill_capacity_bound = saved_cap_bound
        else:
            out = super().schedule(throttle_prefills=throttle_prefills)  # type: ignore[misc]

        for new_req in out.scheduled_new_reqs:
            self._waiting_enqueued_at.pop(new_req.req_id, None)
        return out


class DecodeGuardScheduler(_DecodeGuardMixin, Scheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_decode_guard()


class DecodeGuardAsyncScheduler(_DecodeGuardMixin, AsyncScheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_decode_guard()
