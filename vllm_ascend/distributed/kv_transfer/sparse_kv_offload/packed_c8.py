# SPDX-License-Identifier: Apache-2.0
"""Packed INT8 SFA cache layout and stream-ordered row copies.

One row has the same ABI as resident C8 SFA: INT8 latent, BF16 RoPE bytes,
then FP32 per-tile scale bytes. Host and hot caches keep that row unchanged.
This module does not dequantize or allocate a second BF16 cache.

Runner allocation, manager registration and PD metadata use the distinct
packed handle. Attention serving still needs LIM address translation,
current-token residency, causal masking and graph lifetime integration.
The configuration and backend serving guards remain.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

SFA_C8_TILE_SIZE = 128
SFA_C8_CACHE_BLOCK_SIZE = 128
PACKED_C8_HOST_ALIGNMENT = 2 * 1024 * 1024
PACKED_C8_GRAPH_PADDING_ROWS = 2
PACKED_C8_TAIL_BLOCKS = 2
_SIGNED_POINTER_LIMIT = 1 << 63


@dataclass(frozen=True)
class PackedC8Layout:
    latent_dim: int
    rope_dim: int
    tile_size: int = SFA_C8_TILE_SIZE

    def __post_init__(self) -> None:
        if any(type(value) is not int for value in (self.latent_dim, self.rope_dim, self.tile_size)):
            raise ValueError("packed C8 dimensions must be integers")
        if self.latent_dim <= 0 or self.tile_size <= 0 or self.latent_dim % self.tile_size:
            raise ValueError("packed C8 latent_dim must be positive and divisible by tile_size")
        if self.rope_dim < 0 or self.scale_offset % torch.float32.itemsize or self.row_bytes % torch.float32.itemsize:
            raise ValueError("packed C8 scale fields and row stride must be FP32-aligned")

    @property
    def scale_count(self) -> int:
        return self.latent_dim // self.tile_size

    @property
    def scale_offset(self) -> int:
        return self.latent_dim + self.rope_dim * torch.bfloat16.itemsize

    @property
    def row_bytes(self) -> int:
        return self.scale_offset + self.scale_count * torch.float32.itemsize

    @staticmethod
    def _field_rows(tensor: torch.Tensor, width: int, dtype: torch.dtype) -> torch.Tensor:
        if tensor.dtype != dtype:
            raise ValueError(f"packed C8 component dtype must be {dtype}, got {tensor.dtype}")
        if tensor.ndim < 2 or tensor.shape[-1] != width:
            raise ValueError(f"packed C8 component row width must be {width}")
        rows = math.prod(tensor.shape[:-1])
        return tensor.contiguous().view(rows, width)

    def pack(self, latent: torch.Tensor, rope: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        latent_rows = self._field_rows(latent, self.latent_dim, torch.int8)
        rope_rows = self._field_rows(rope, self.rope_dim, torch.bfloat16)
        scale_rows = self._field_rows(scales, self.scale_count, torch.float32)
        return self.pack_byte_components(latent_rows, rope_rows.view(torch.int8), scale_rows.view(torch.int8))

    def pack_byte_components(
        self, latent: torch.Tensor, rope_bytes: torch.Tensor, scale_bytes: torch.Tensor
    ) -> torch.Tensor:
        """Accept the native custom_kv_rmsnorm_rope INT8 byte-view outputs."""
        fields = (
            self._field_rows(latent, self.latent_dim, torch.int8),
            self._field_rows(rope_bytes, self.rope_dim * torch.bfloat16.itemsize, torch.int8),
            self._field_rows(scale_bytes, self.scale_count * torch.float32.itemsize, torch.int8),
        )
        if len({field.shape[0] for field in fields}) != 1:
            raise ValueError("packed C8 components must have the same token row count")
        if len({field.device for field in fields}) != 1:
            raise ValueError("packed C8 components must be on the same device")
        return torch.cat(fields, dim=-1)

    def rows(self, storage: torch.Tensor) -> torch.Tensor:
        """Validate a raw or paged packed backing before byte address math."""
        if storage.dtype != torch.int8:
            raise ValueError("packed C8 storage dtype must be int8")
        if not storage.is_contiguous():
            raise ValueError("packed C8 storage must be contiguous")
        if storage.numel() % self.row_bytes:
            raise ValueError("packed C8 storage has a truncated token row")
        if storage.ndim > 1 and storage.shape[-1] != self.row_bytes:
            raise ValueError(f"packed C8 storage last dimension must be {self.row_bytes}")
        return storage.view(storage.numel() // self.row_bytes, self.row_bytes)

    def components(self, storage: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return zero-copy field views; attention consumes the packed backing."""
        rows = self.rows(storage)
        return (
            rows[:, : self.latent_dim],
            rows[:, self.latent_dim : self.scale_offset].view(torch.bfloat16),
            rows[:, self.scale_offset :].view(torch.float32),
        )

    def page_view(self, raw: torch.Tensor, num_blocks: int, block_size: int) -> torch.Tensor:
        if type(num_blocks) is not int or type(block_size) is not int or num_blocks <= 0 or block_size <= 0:
            raise ValueError("packed C8 page dimensions must be positive integers")
        rows = self.rows(raw)
        if rows.shape[0] != num_blocks * block_size:
            raise ValueError("packed C8 raw bytes do not match the physical page count")
        return rows.view(num_blocks, block_size, 1, self.row_bytes)


@dataclass(frozen=True)
class PackedC8CacheBuffers:
    """One packed component; never reinterpret this as the BF16 six-tuple."""

    device_pages: torch.Tensor | None
    host_pages: torch.Tensor | None
    hot: torch.Tensor
    layout: PackedC8Layout


def get_packed_c8_offload_layout(spec: Any, attention_impl: Any) -> PackedC8Layout:
    """Check the actual layer ABI before any host/device allocation.

    GLM NoPE and RoPE layers can have different row sizes even though the
    global HF configuration advertises a single RoPE dimension.
    """
    layout = getattr(attention_impl, "sfa_c8_cache_layout", None)
    if (
        not isinstance(layout, PackedC8Layout)
        or not getattr(attention_impl, "uses_packed_sfa_main_cache", False)
        or getattr(spec, "cache_sparse_sfa_c8", False) is not True
        or getattr(spec, "cache_sparse_sfa_turboquant", False)
        or getattr(spec, "store_on_host", False) is not True
        or getattr(spec, "dtype", None) != torch.int8
        or getattr(spec, "block_size", None) != SFA_C8_CACHE_BLOCK_SIZE
        or getattr(spec, "num_kv_heads", None) != 1
        or getattr(spec, "scale_dim", 0) != 0
    ):
        raise ValueError("Packed C8 offload requires one INT8 host main cache with the layer's native C8 layout")
    if spec.head_size != layout.row_bytes or spec.page_size_bytes != SFA_C8_CACHE_BLOCK_SIZE * layout.row_bytes:
        raise ValueError("Packed C8 offload cache spec disagrees with its layer row bytes or physical page stride")
    return layout


def packed_c8_hot_shape(layout: PackedC8Layout, max_num_seqs: int, hot_tokens: int) -> tuple[int, int, int, int]:
    """One request-owned hot row plus a private arena for graph padding."""
    if (
        not isinstance(layout, PackedC8Layout)
        or type(max_num_seqs) is not int or max_num_seqs <= 0
        or type(hot_tokens) is not int or hot_tokens <= 0
        or hot_tokens % (PACKED_C8_TAIL_BLOCKS * SFA_C8_CACHE_BLOCK_SIZE)
    ):
        raise ValueError("Packed C8 hot arena requires positive request capacity and a 256-aligned hot token budget")
    shape = (
        2 * (max_num_seqs + PACKED_C8_GRAPH_PADDING_ROWS),
        hot_tokens + PACKED_C8_TAIL_BLOCKS * SFA_C8_CACHE_BLOCK_SIZE,
        1,
        layout.row_bytes,
    )
    if math.prod(shape) >= _SIGNED_POINTER_LIMIT:
        raise ValueError("Packed C8 hot arena exceeds signed INT64 addressing")
    return shape


def restore_packed_c8_pages(
    ptr: int,
    shape: tuple[int, ...],
    layout: PackedC8Layout,
    restore_int16: Callable[[int, list[int]], torch.Tensor],
) -> torch.Tensor:
    """Restore a non-owning byte view through the existing raw-GVA operator.

    The C++ INT16 operator uses CPU ``at::from_blob`` without a conversion or
    deleter. Reinterpreting its storage as INT8 preserves all packed fields.
    The shared pool must already be mapped on this TP rank and its owner must
    remain alive until all PD reads and stream-ordered copies finish.
    """
    if (
        not isinstance(layout, PackedC8Layout)
        or type(ptr) is not int or ptr <= 0 or ptr % PACKED_C8_HOST_ALIGNMENT
        or len(shape) != 4 or any(type(dim) is not int or dim <= 0 for dim in shape)
        or shape[1:3] != (SFA_C8_CACHE_BLOCK_SIZE, 1) or shape[3] != layout.row_bytes
    ):
        raise ValueError("packed C8 GVA pointer or page geometry is invalid")
    byte_count = math.prod(shape)
    if ptr >= _SIGNED_POINTER_LIMIT or byte_count > _SIGNED_POINTER_LIMIT - ptr:
        raise ValueError("packed C8 GVA range exceeds signed INT64 addressing")
    raw_shape = [byte_count // torch.int16.itemsize]
    raw = restore_int16(ptr, raw_shape)
    if (
        not isinstance(raw, torch.Tensor) or raw.device.type != "cpu"
        or raw.dtype != torch.int16 or list(raw.shape) != raw_shape
        or not raw.is_contiguous() or raw.data_ptr() != ptr
    ):
        raise RuntimeError("packed C8 GVA restore returned an incompatible raw INT16 view")
    return raw.view(torch.int8).view(shape)


def allocate_packed_c8_buffers(
    layout: PackedC8Layout,
    num_blocks: int,
    block_size: int,
    max_num_seqs: int,
    hot_tokens: int,
    tp_rank: int,
    host_allocator: Callable[[int], torch.Tensor],
    device_allocator: Callable[[int], torch.Tensor],
    keep_device_kv_cache: bool,
) -> PackedC8CacheBuffers:
    """Allocate single-component host/hot storage with real and dummy arenas.

    ``num_blocks`` is the physical cache page count after backend reshaping.
    The host callback must provide 2 MiB-aligned shared pinned INT8 storage
    (MemFabric offload.empty in production), not ordinary unregistered RAM.
    Only TP0 owns it; peer GVA restoration belongs to the manager integration.
    The device callback returns a private contiguous INT8 backing.
    """
    if (
        not isinstance(layout, PackedC8Layout)
        or any(type(value) is not int for value in (num_blocks, block_size, max_num_seqs, hot_tokens, tp_rank))
        or num_blocks <= 0 or block_size != SFA_C8_CACHE_BLOCK_SIZE or max_num_seqs <= 0 or tp_rank < 0
        or hot_tokens <= 0 or hot_tokens % (PACKED_C8_TAIL_BLOCKS * block_size)
        or type(keep_device_kv_cache) is not bool
    ):
        raise ValueError("packed C8 host/hot allocation geometry is invalid")
    request_rows, row_tokens, _, _ = packed_c8_hot_shape(layout, max_num_seqs, hot_tokens)
    host_bytes = num_blocks * block_size * layout.row_bytes
    hot_bytes = request_rows * row_tokens * layout.row_bytes
    if max(host_bytes, hot_bytes) >= _SIGNED_POINTER_LIMIT:
        raise ValueError("packed C8 allocation bytes exceed signed INT64 addressing")
    host_pages = None
    if tp_rank == 0:
        host_pages = layout.page_view(host_allocator(host_bytes), num_blocks, block_size)
        if host_pages.device.type != "cpu" or host_pages.data_ptr() % PACKED_C8_HOST_ALIGNMENT:
            raise ValueError("packed C8 shared host backing must be CPU and 2 MiB-aligned")
    device_pages = None
    if keep_device_kv_cache:
        device_pages = layout.page_view(device_allocator(host_bytes), num_blocks, block_size)
    hot = layout.page_view(device_allocator(hot_bytes), request_rows, row_tokens)
    if device_pages is not None and device_pages.device != hot.device:
        raise ValueError("packed C8 device pages and hot arena must share one device")
    # Captured dummy requests own a second private arena. Their rows must
    # contain initialized packed bytes even before the first real transfer.
    hot.zero_()
    return PackedC8CacheBuffers(device_pages, host_pages, hot, layout)


def translate_paged_rows(
    logical_ids: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    num_physical_blocks: int,
    *,
    allow_block_zero: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Translate source/hot logical rows without reading device values on CPU.

    Returns physical token IDs and a device fault mask. Padding and tokens
    outside the written prefix map to -1; missing/poisoned pages for written
    tokens, or impossible prefix lengths, additionally set the fault mask.
    The caller must surface faults as a failed request before reporting success;
    zero-length copies alone are not evidence of a valid attention selection.
    Host block 0 is reserved. Hot arena block 0 must be allowed explicitly.
    """
    if (
        type(block_size) is not int or block_size <= 0
        or type(num_physical_blocks) is not int or not 0 < num_physical_blocks < _SIGNED_POINTER_LIMIT // block_size
        or type(allow_block_zero) is not bool
    ):
        raise ValueError("packed C8 physical page geometry is invalid")
    if any(tensor.dtype not in (torch.int32, torch.int64) for tensor in (logical_ids, block_table, seq_lens)):
        raise ValueError("packed C8 page metadata must be int32 or int64")
    if (
        logical_ids.ndim != 2 or block_table.ndim != 2 or seq_lens.ndim != 1
        or logical_ids.shape[0] != block_table.shape[0] or seq_lens.shape[0] != logical_ids.shape[0]
        or block_table.shape[1] == 0
    ):
        raise ValueError("packed C8 page metadata row geometry is incompatible")
    if len({tensor.device for tensor in (logical_ids, block_table, seq_lens)}) != 1:
        raise ValueError("packed C8 page metadata must share one device")
    logical_capacity = block_table.shape[1] * block_size
    ids = logical_ids.to(torch.int64)
    lengths = seq_lens.to(torch.int64)[:, None]
    bad_length = (lengths < 0) | (lengths > logical_capacity)
    written = (ids >= 0) & (ids < lengths) & (ids < logical_capacity)
    safe_ids = ids.clamp(0, logical_capacity - 1)
    blocks = block_table.to(torch.int64).gather(1, safe_ids // block_size)
    lowest_block = 0 if allow_block_zero else 1
    bad_block = (blocks < lowest_block) | (blocks >= num_physical_blocks)
    faults = bad_length.expand_as(ids) | (written & bad_block)
    valid = written & ~faults
    safe_blocks = blocks.clamp(0, num_physical_blocks - 1)
    physical_ids = safe_blocks * block_size + safe_ids % block_size
    return physical_ids.masked_fill(~valid, -1), faults


class PackedC8CopyWorkspace:
    """Persistent byte-copy descriptors for current-token and selected rows.

    ``prepare_*`` must run on the same stream as ``submit``. NPU submission
    requires that stream explicitly and records device tensors on it. Shared
    host allocations must remain owned by the worker until stream completion.
    Reuse is stream-ordered; concurrent layers/streams need separate workspaces.
    CPU copy callbacks must complete their reads/writes before returning.
    """

    def __init__(self, capacity: int, device: torch.device) -> None:
        if type(capacity) is not int or not 0 < capacity < (1 << 31):
            raise ValueError("packed C8 descriptor capacity must be a positive INT32 count")
        self.capacity = capacity
        self.device = torch.device(device)
        self.sources = torch.zeros(capacity, dtype=torch.int64, device=self.device)
        self.destinations = torch.zeros_like(self.sources)
        self.lengths = torch.zeros(capacity, dtype=torch.int32, device=self.device)
        self.count = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.owners: tuple[torch.Tensor, ...] = ()
        self._prepared = False

    def _disarm(self) -> None:
        self._prepared = False
        self.count.zero_()
        self.lengths.zero_()

    def _check_ids(self, ids: torch.Tensor) -> None:
        if ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("packed C8 row IDs must be int32 or int64")
        if ids.ndim != 1 or not ids.is_contiguous():
            raise ValueError("packed C8 row IDs must be contiguous vectors")
        if ids.device != self.device:
            raise ValueError("packed C8 row IDs and copy descriptors must share a device")

    def prepare_writeback(
        self, current: torch.Tensor, slots: torch.Tensor, host: torch.Tensor, layout: PackedC8Layout
    ) -> None:
        self._disarm()
        self._check_ids(slots)
        rows = layout.rows(current)
        if rows.shape[0] != slots.numel():
            raise ValueError("current packed C8 row count must match slot_mapping")
        token_ids = torch.arange(rows.shape[0], dtype=torch.int64, device=self.device)
        self.prepare_rows(current, host, token_ids, slots, layout)

    def prepare_rows(
        self,
        source: torch.Tensor,
        destination: torch.Tensor,
        source_ids: torch.Tensor,
        destination_ids: torch.Tensor,
        layout: PackedC8Layout,
    ) -> None:
        self._disarm()
        self._check_ids(source_ids)
        self._check_ids(destination_ids)
        copies = source_ids.numel()
        if copies != destination_ids.numel():
            raise ValueError("packed C8 source and destination row counts must match")
        if copies > self.capacity:
            raise ValueError(f"packed C8 copy rows exceed descriptor capacity={self.capacity}")
        if layout.row_bytes >= (1 << 31):
            raise ValueError("packed C8 row bytes exceed INT32 descriptor length")
        source_rows, dest_rows = layout.rows(source), layout.rows(destination)
        src_capacity, dst_capacity = source_rows.shape[0], dest_rows.shape[0]
        if copies and (src_capacity == 0 or dst_capacity == 0):
            raise ValueError("packed C8 copies require nonempty source and destination")
        for storage in (source, destination):
            if storage.data_ptr() < 0 or storage.data_ptr() + storage.numel() >= _SIGNED_POINTER_LIMIT:
                raise ValueError("packed C8 storage addresses exceed signed INT64")
        if source.device == destination.device and max(source.data_ptr(), destination.data_ptr()) < min(
            source.data_ptr() + source.numel(), destination.data_ptr() + destination.numel()
        ):
            raise ValueError("packed C8 source and destination storage must not overlap")
        # Clamp in INT64 before multiplying so poisoned/padded IDs cannot
        # overflow or emit an out-of-allocation address, even for zero copies.
        source_ids64, dest_ids64 = source_ids.to(torch.int64), destination_ids.to(torch.int64)
        valid = (
            (source_ids64 >= 0) & (source_ids64 < src_capacity)
            & (dest_ids64 >= 0) & (dest_ids64 < dst_capacity)
        )
        safe_source = source_ids64.clamp(0, max(0, src_capacity - 1))
        safe_dest = dest_ids64.clamp(0, max(0, dst_capacity - 1))
        self.sources[:copies].copy_(source.data_ptr() + safe_source * layout.row_bytes)
        self.destinations[:copies].copy_(destination.data_ptr() + safe_dest * layout.row_bytes)
        self.lengths[:copies].copy_(valid.to(torch.int32) * layout.row_bytes)
        self.count.fill_(copies)
        # Device temporaries are also retained; submit records them on the
        # actual stream instead of assuming the default allocator stream.
        self.owners = (source, destination, source_ids, destination_ids, source_ids64, dest_ids64)
        self._prepared = True

    def submit(self, copy_impl: Callable[..., Any], *, stream: Any = None) -> None:
        if not self._prepared:
            raise RuntimeError("packed C8 copy descriptors must be prepared before submission")
        # Consume once, including failures, to avoid accidental duplicate
        # writes from stale descriptors after a failed prepare or transfer.
        self._prepared = False
        if self.device.type != "cpu":
            if stream is None:
                raise RuntimeError("packed C8 device submission requires the preparation stream")
            for tensor in (*self.owners, self.sources, self.destinations, self.lengths, self.count):
                if tensor.device == self.device:
                    tensor.record_stream(stream)
        result = copy_impl(self.sources, self.destinations, self.lengths, self.count, self.device)
        if result not in (None, 0):
            raise RuntimeError(f"packed C8 sparse_copy failed with result={result}")
