# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select a draft block's recent history without changing its bidirectional query block."""

import torch


def restrict_draft_history(kwargs, history_window):
    """Restrict paged TND FIA to exactly W history rows plus the whole query block.

    All queries in one DSpark block share the same history boundary. This is
    different from causal sliding attention, whose left boundary moves per query.
    Page selection is coarse; an explicit mask removes the leading partial page
    *before softmax*, so the surviving positions are renormalized by FIA.
    This helper uses host lengths and creates new buffers for eager execution.
    """
    if history_window == 0:
        return kwargs
    if type(history_window) is not int or history_window < 0:
        raise ValueError("draft_history_window must be a nonnegative integer.")
    if kwargs["input_layout"] != "TND_NTD" or kwargs["sparse_mode"] != 0 or kwargs["atten_mask"] is not None:
        raise ValueError("Recent draft history requires unmasked, non-causal TND MLA attention.")
    table, block_size = kwargs["block_table"], kwargs["block_size"]
    lengths, ends = kwargs["actual_seq_kvlen"], kwargs["actual_seq_qlen"]
    if not ends or len(lengths) != len(ends) or table.ndim != 2 or table.shape[0] != len(ends):
        raise ValueError("Draft history requires one KV length and page-table row per request.")
    width = ends[0]
    if width <= 0 or ends != [width * (i + 1) for i in range(len(ends))]:
        raise ValueError("Draft history requires a uniform bidirectional query block.")
    starts, cropped_lengths, offsets = [], [], []
    for length in lengths:
        # Zero KV length is the metadata builder's inactive padded request.
        if length != 0 and length < width:
            raise ValueError("Draft KV length must include the complete query block.")
        first = max(0, length - width - history_window)
        page_start, offset = divmod(first, block_size)
        kept = length - page_start * block_size
        count = (kept + block_size - 1) // block_size
        if page_start + count > table.shape[1]:
            raise ValueError("Draft history exceeds the provided page table.")
        starts.append((page_start, count))
        cropped_lengths.append(kept)
        offsets.append(offset)
    if all(start == 0 and offset == 0 for (start, _), offset in zip(starts, offsets)):
        return kwargs
    page_count = max(count for _, count in starts)
    selected = table.new_zeros((len(ends), page_count))
    for i, (first, count) in enumerate(starts):
        selected[i, :count].copy_(table[i, first : first + count])
    mask = None
    if any(offsets):
        # FIA defaultMask: True masks a key. The last partial page is excluded
        # by actual_seq_kvlen; leading invalid keys require this explicit mask.
        columns = torch.arange(page_count * block_size, device=table.device)
        left = torch.tensor(offsets, device=table.device)
        mask = (columns[None, :] < left[:, None])[:, None, None, :]
        mask = mask.expand(-1, 1, width, -1).contiguous()
    return {**kwargs, "block_table": selected, "actual_seq_kvlen": cropped_lengths, "atten_mask": mask}
