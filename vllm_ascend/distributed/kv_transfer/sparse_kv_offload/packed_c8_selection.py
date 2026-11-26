# SPDX-License-Identifier: Apache-2.0
"""LIM routing for packed C8, with causality in original-token coordinates.

Hot slot IDs only address storage. They never define causal positions. The
quant SFA consumer must use sparse_mode=0 after this explicit masking.
Device faults accumulate at a stable address and are rejected at output
retirement. Copy/attention still consume safe clamped addresses and padding.
"""

from dataclasses import dataclass

import torch

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.packed_c8 import (
    PACKED_C8_TAIL_BLOCKS,
    SFA_C8_CACHE_BLOCK_SIZE,
    translate_paged_rows,
)

PACKED_C8_MAX_QUERY_ROWS = 14
PACKED_C8_TAIL_TOKENS = PACKED_C8_TAIL_BLOCKS * SFA_C8_CACHE_BLOCK_SIZE


@dataclass(frozen=True)
class PackedC8Selection:
    attention_indices: torch.Tensor
    physical_hot_rows: torch.Tensor
    faults: torch.Tensor
    query_ends: torch.Tensor
    logical_lens: torch.Tensor
    hot_block_table: torch.Tensor


def _check_metadata(tensors: tuple[torch.Tensor, ...]) -> None:
    if any(tensor.dtype not in (torch.int32, torch.int64) for tensor in tensors):
        raise ValueError("packed C8 selection metadata must be INT32 or INT64")
    if len({tensor.device for tensor in tensors}) != 1:
        raise ValueError("packed C8 selection metadata must share one device")


def require_packed_c8_valid_mapping(faults: torch.Tensor, fault_state=None) -> None:
    """Record device faults; an unbound NPU consumer must fail closed."""
    if fault_state is not None:
        fault_state.accumulate(faults)
        return
    if faults.device.type != "cpu":
        raise RuntimeError("packed C8 device mapping requires a bound fault retirement state")
    # Standalone CPU routing/copy callers have no asynchronous serving output.
    if bool(faults.any()):
        raise RuntimeError("packed C8 selection or copy mapping is invalid")


def build_packed_c8_selection(
    *,
    source_ids: torch.Tensor,
    hot_ids: torch.Tensor,
    query_ends: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    cache_tokens: torch.Tensor,
    logical_lens: torch.Tensor,
    source_block_table: torch.Tensor,
    hot_block_table: torch.Tensor,
    num_source_blocks: int,
    num_hot_blocks: int,
) -> PackedC8Selection:
    """Translate a LIM selection plus its dense tail into virtual hot indices.

    Short requests have cache_tokens=0 and LIM directly selects original
    token IDs. Long requests select only the aligned offloaded prefix, then
    include the visible circular tail. Saved MTP reuse extents intentionally
    exclude newly computed tokens, matching the existing Copy-SFA path.
    """
    _check_metadata(
        (
            source_ids,
            hot_ids,
            query_ends,
            seq_lens,
            prefix_lens,
            cache_tokens,
            logical_lens,
            source_block_table,
            hot_block_table,
        )
    )
    if (
        source_ids.ndim != 3
        or source_ids.shape[0] == 0
        or source_ids.shape[0] >= (1 << 31)
        or source_ids.shape[1] != 1
        or source_ids.shape[-1] == 0
        or hot_ids.shape != source_ids.shape
        or query_ends.ndim != 1
        or query_ends.numel() == 0
        or any(vector.shape != query_ends.shape for vector in (seq_lens, prefix_lens, cache_tokens, logical_lens))
        or source_block_table.ndim != 2
        or hot_block_table.ndim != 2
        or source_block_table.shape[0] != query_ends.numel()
        or hot_block_table.shape[0] != query_ends.numel()
        or source_block_table.shape[1] == 0
        or hot_block_table.shape[1] == 0
        or hot_block_table.shape[1] * SFA_C8_CACHE_BLOCK_SIZE >= (1 << 31)
        or type(num_source_blocks) is not int
        or type(num_hot_blocks) is not int
        or num_source_blocks <= 0
        or not 0 < num_hot_blocks < (1 << 31)
    ):
        raise ValueError("packed C8 selection row geometry is incompatible")
    tokens = source_ids.shape[0]
    ends = query_ends.to(torch.int64)
    starts = torch.cat((ends.new_zeros(1), ends[:-1]))
    widths = ends - starts
    # Native TND kernels use these boundaries for query/output addresses.
    # A malformed segment invalidates the whole partition, including padding.
    query_fault = ((ends < starts) | (ends < 0) | (ends > tokens)).any() | (ends[-1] != tokens)
    active = logical_lens > 0
    faults = active & (
        (widths <= 0)
        | (widths > PACKED_C8_MAX_QUERY_ROWS)
        | (ends > tokens)
        | (starts < 0)
        | (seq_lens < widths)
        | (prefix_lens < 0)
        | (prefix_lens > seq_lens - widths)
        | (prefix_lens % SFA_C8_CACHE_BLOCK_SIZE != 0)
        | (cache_tokens < 0)
        | (cache_tokens % SFA_C8_CACHE_BLOCK_SIZE != 0)
        | (cache_tokens > prefix_lens)
        | (logical_lens < cache_tokens)
        | ((cache_tokens > 0) & (logical_lens - cache_tokens > PACKED_C8_TAIL_TOKENS))
        | ((cache_tokens > 0) & (logical_lens - cache_tokens > seq_lens - prefix_lens))
        | ((cache_tokens == 0) & (logical_lens > seq_lens))
        | (logical_lens > hot_block_table.shape[1] * SFA_C8_CACHE_BLOCK_SIZE)
    )
    faults |= (logical_lens < 0) | query_fault
    fallback_ends = torch.div(
        torch.arange(1, ends.numel() + 1, dtype=torch.int64, device=ends.device) * tokens,
        ends.numel(),
        rounding_mode="floor",
    )
    ends = torch.where(query_fault, fallback_ends, ends)
    starts = torch.cat((ends.new_zeros(1), ends[:-1]))
    widths = ends - starts
    positions = torch.arange(tokens, dtype=torch.int64, device=source_ids.device)
    # Search only the bounded monotonic partition. Never search poisoned ends.
    rows = torch.searchsorted(ends.contiguous(), positions, right=True).clamp_max(ends.numel() - 1)
    row_active = active[rows] & ~query_fault & (positions < ends[rows]) & (positions >= starts[rows])
    offsets = positions - starts[rows]
    cache = cache_tokens[rows].to(torch.int64)[:, None]
    prefix = prefix_lens[rows].to(torch.int64)[:, None]
    logical = logical_lens[rows].to(torch.int64)[:, None]
    original_seq = seq_lens[rows].to(torch.int64)[:, None]
    # Use the saved short extent under MTP reuse, rather than the latest seq.
    original_extent = torch.where(cache == 0, logical, prefix + logical - cache)
    visible = original_extent - widths[rows, None] + offsets[:, None] + 1
    src, dst = source_ids[:, 0].to(torch.int64), hot_ids[:, 0].to(torch.int64)
    selected = src >= 0
    invalid = selected & (
        (src >= original_seq)
        | (dst < 0)
        | ((cache > 0) & ((src >= prefix) | (dst >= cache)))
        | ((cache == 0) & (dst != src))
    )
    invalid |= ~selected & (dst >= 0)
    visible_selection = selected & ~invalid & (src < visible) & row_active[:, None]
    routed = dst.masked_fill(~visible_selection, -1)
    # Host mapping faults matter even for hits: stale pages must not be
    # accepted solely because old bytes happen to reside in the hot arena.
    _, source_faults = translate_paged_rows(
        src.masked_fill(~visible_selection, -1),
        source_block_table[rows],
        seq_lens[rows],
        SFA_C8_CACHE_BLOCK_SIZE,
        num_source_blocks,
    )
    tail_offsets = torch.arange(PACKED_C8_TAIL_TOKENS, dtype=torch.int64, device=src.device)[None, :]
    tail_sources = prefix + tail_offsets
    tail = (
        (cache + tail_offsets)
        .expand(tokens, -1)
        .masked_fill(
            ~((cache > 0) & (tail_offsets < logical - cache) & (tail_sources < visible) & row_active[:, None]), -1
        )
    )
    indices = torch.cat((routed, tail), dim=-1)
    # Quant SFA bounds sparse work by the logical KV extent. Gaps before
    # visible IDs can truncate later tiles, even though -1 is safe padding.
    # Keep the selected multiset and its order, packing all valid IDs first.
    # Both branches form a permutation, so scatter destinations never alias.
    valid = indices >= 0
    valid_prefix = valid.to(torch.int64).cumsum(dim=-1)
    padding_prefix = (~valid).to(torch.int64).cumsum(dim=-1)
    destinations = torch.where(valid, valid_prefix - 1, valid_prefix[:, -1:] + padding_prefix - 1)
    indices = torch.full_like(indices, -1).scatter_(-1, destinations, indices)
    physical, hot_faults = translate_paged_rows(
        indices,
        hot_block_table[rows],
        logical_lens[rows],
        SFA_C8_CACHE_BLOCK_SIZE,
        num_hot_blocks,
        allow_block_zero=True,
    )
    token_faults = row_active & (invalid.any(1) | source_faults.any(1) | hot_faults.any(1))
    reduced = torch.zeros_like(ends)
    reduced.scatter_add_(0, rows, token_faults.to(torch.int64))
    faults |= reduced > 0
    # Reject the whole affected row, and bound every native argument before
    # delayed output retirement. Inactive graph rows may hold stale tables.
    rejected = faults[rows, None]
    indices.masked_fill_(hot_faults | rejected, -1)
    physical.masked_fill_(rejected, -1)
    native_lengths = torch.where(faults, 0, logical_lens).clamp(
        0, hot_block_table.shape[1] * SFA_C8_CACHE_BLOCK_SIZE
    )
    native_table = hot_block_table.clamp(0, num_hot_blocks - 1)
    return PackedC8Selection(
        indices.to(torch.int32).unsqueeze(1).contiguous(),
        physical,
        faults,
        ends.to(torch.int32).contiguous(),
        native_lengths.to(torch.int32).contiguous(),
        native_table.to(torch.int32).contiguous(),
    )


def build_packed_c8_miss_rows(
    *,
    miss_source_ids: torch.Tensor,
    miss_hot_ids: torch.Tensor,
    miss_counts: torch.Tensor,
    prefix_lens: torch.Tensor,
    cache_tokens: torch.Tensor,
    source_block_table: torch.Tensor,
    hot_block_table: torch.Tensor,
    num_source_blocks: int,
    num_hot_blocks: int,
    reuse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Translate only the count-bounded LIM miss union; never copy hits."""
    _check_metadata(
        (miss_source_ids, miss_hot_ids, miss_counts, prefix_lens, cache_tokens, source_block_table, hot_block_table)
    )
    if (
        type(reuse) is not bool
        or miss_source_ids.ndim != 2
        or miss_hot_ids.shape != miss_source_ids.shape
        or any(vector.shape != (miss_source_ids.shape[0],) for vector in (miss_counts, prefix_lens, cache_tokens))
        or source_block_table.ndim != 2
        or hot_block_table.ndim != 2
        or source_block_table.shape[0] != miss_source_ids.shape[0]
        or hot_block_table.shape[0] != miss_source_ids.shape[0]
    ):
        raise ValueError("packed C8 miss row geometry is incompatible")
    if reuse:
        padding = torch.full_like(miss_source_ids, -1, dtype=torch.int64)
        return padding.reshape(-1), padding.clone().reshape(-1), torch.zeros_like(miss_counts, dtype=torch.bool)
    count = miss_counts.to(torch.int64)[:, None]
    src, dst = miss_source_ids.to(torch.int64), miss_hot_ids.to(torch.int64)
    live = torch.arange(src.shape[1], device=src.device)[None, :] < count
    invalid = live & ((src < 0) | (src >= prefix_lens[:, None]) | (dst < 0) | (dst >= cache_tokens[:, None]))
    source_rows, source_faults = translate_paged_rows(
        src.masked_fill(~live | invalid, -1),
        source_block_table,
        prefix_lens,
        SFA_C8_CACHE_BLOCK_SIZE,
        num_source_blocks,
    )
    hot_rows, hot_faults = translate_paged_rows(
        dst.masked_fill(~live | invalid, -1),
        hot_block_table,
        cache_tokens,
        SFA_C8_CACHE_BLOCK_SIZE,
        num_hot_blocks,
        allow_block_zero=True,
    )
    faults = (
        (miss_counts < 0)
        | (miss_counts > src.shape[1])
        | (miss_counts > cache_tokens)
        | invalid.any(1)
        | source_faults.any(1)
        | hot_faults.any(1)
    )
    source_rows.masked_fill_(invalid | source_faults | hot_faults, -1)
    hot_rows.masked_fill_(invalid | source_faults | hot_faults, -1)
    return source_rows.reshape(-1).contiguous(), hot_rows.reshape(-1).contiguous(), faults
