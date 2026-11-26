# SPDX-License-Identifier: Apache-2.0
"""Accumulate graph faults on device and reject them at output retirement."""

from typing import Any

import torch


class PackedC8FaultReceipt:
    """One step's independent snapshot, copy event and owned host/GVA leases."""

    def __init__(
        self,
        device_fault: torch.Tensor,
        *,
        owners: tuple[Any, ...] = (),
        host_fault: torch.Tensor | None = None,
        ready_event: Any = None,
        rejection_ready_events: tuple[Any, ...] = (),
    ):
        self.device_fault: torch.Tensor | None = device_fault
        self.host_fault = host_fault
        self.ready_event = ready_event
        self.rejection_ready_events = rejection_ready_events
        self.owners = owners
        self._checked = False
        self._invalid = False

    def check(self) -> None:
        """Synchronize only outside graph, before publishing any token output."""
        if not self._checked:
            try:
                if self.ready_event is not None:
                    self.ready_event.synchronize()
                if self.host_fault is None:
                    assert self.device_fault is not None
                    self.host_fault = self.device_fault.to("cpu")
                self._invalid = bool(self.host_fault.any())
            except BaseException:
                # Draft copies use a different stream from this fault copy.
                # Rejection must retire them even when the fault DMA failed.
                self._retire_rejected_copies()
                raise
            if self._invalid:
                self._retire_rejected_copies()
            self._checked = True
            # Do not release these on a failed synchronization: DMA might
            # still own the registered host allocation and device snapshot.
            self.owners = ()
            self.device_fault = None
            self.ready_event = None
        if self._invalid:
            raise RuntimeError("packed C8 selection or copy mapping is invalid; refusing model output")

    def _retire_rejected_copies(self) -> None:
        for event in self.rejection_ready_events:
            event.synchronize()
        self.rejection_ready_events = ()


class PackedC8FaultState:
    """Stable address across target, MTP and graph capture/replay.

    Dummy/capture forwards may accumulate without a live step. A real step
    resets exactly once before metadata preparation, never per layer/forward.
    Snapshot and TP reduction are outside the captured model graph.
    """

    def __init__(self, device: torch.device):
        self.device_fault = torch.zeros(1, dtype=torch.int32, device=device)
        self.active = False

    def begin_step(self) -> None:
        if self.active:
            raise RuntimeError("packed C8 fault step must be snapshotted before reset")
        self.device_fault.zero_()
        self.active = True

    def accumulate(self, faults: torch.Tensor) -> None:
        if faults.device != self.device_fault.device or faults.dtype != torch.bool:
            raise ValueError("packed C8 faults must be BOOL on the cache device")
        # _assert_async lacks an NPU kernel; this is entirely device work.
        self.device_fault.bitwise_or_(faults.any().to(torch.int32).reshape(1))

    def snapshot(
        self,
        *,
        tp_group: Any = None,
        owners: tuple[Any, ...] = (),
        copy_stream: Any = None,
        rejection_ready_events: tuple[Any, ...] = (),
    ) -> PackedC8FaultReceipt:
        if not self.active:
            raise RuntimeError("packed C8 fault snapshot requires a live step")
        npu = self.device_fault.device.type != "cpu"
        if npu and torch.npu.is_current_stream_capturing():
            raise RuntimeError("packed C8 fault retirement must run outside graph capture")
        value = self.device_fault.clone()
        if tp_group is not None and tp_group.world_size > 1:
            value = tp_group.all_reduce(value)
        host_fault = None
        ready_event = None
        if npu and copy_stream is not None:
            # A per-output buffer/event prevents the next step's reset or
            # output DMA from overwriting an unretired result.
            host_fault = torch.empty(1, dtype=torch.int32, device="cpu", pin_memory=True)
            ready_event = torch.npu.Event()
            compute_stream = torch.npu.current_stream()
            with torch.npu.stream(copy_stream):
                copy_stream.wait_stream(compute_stream)
                host_fault.copy_(value, non_blocking=True)
                value.record_stream(copy_stream)
                ready_event.record()
        self.active = False
        return PackedC8FaultReceipt(
            value, owners=owners, host_fault=host_fault, ready_event=ready_event,
            rejection_ready_events=rejection_ready_events,
        )
