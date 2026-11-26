"""Pure token geometry for DCP-local main KV and replicated indexer reads."""


def _positive(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")


def _block_ids(ids, label):
    if any(type(x) is not int or x < 0 for x in ids):
        raise ValueError(f"{label} contains an invalid block id")


def chunk_blocks(block_ids, transferred_tokens, computed_tokens, finished, block_tokens, cp_size):
    _positive(block_tokens, "block_tokens")
    _positive(cp_size, "cp_size")
    _block_ids(block_ids, "source")
    if (type(transferred_tokens) is not int or type(computed_tokens) is not int
            or transferred_tokens < 0 or computed_tokens < transferred_tokens):
        raise ValueError("Invalid transferred/computed token range")
    global_width = block_tokens * cp_size
    start = transferred_tokens // global_width
    end = ((computed_tokens + global_width - 1) // global_width
           if finished else computed_tokens // global_width)
    end = max(start, end)
    if end > len(block_ids) or start > len(block_ids):
        raise ValueError(f"Chunk exceeds allocated CP blocks: [{start}, {end})/{len(block_ids)}")
    return list(block_ids[start:end]), start


def reconstruct_rows(source_ids, source_start, destination_ids, *, source_block_tokens,
                     destination_block_tokens, cp_size, cp_rank, interleave_tokens,
                     replicated, token_limit):
    """Return (source block, source offset, destination block, offset, tokens).

    Source block ids are rank-local scheduler ids. A replicated indexer expands
    each such id into ``cp_size`` contiguous blocks; main KV stores only this
    rank's interleaved tokens. Destination ids use the full sequence view.
    """
    for value, name in ((source_block_tokens, "source_block_tokens"),
                        (destination_block_tokens, "destination_block_tokens"),
                        (cp_size, "cp_size"), (interleave_tokens, "interleave_tokens")):
        _positive(value, name)
    if (type(cp_rank) is not int or not 0 <= cp_rank < cp_size
            or type(source_start) is not int or source_start < 0
            or type(token_limit) is not int or token_limit < 0):
        raise ValueError("Invalid CP rank, source offset or token limit")
    if source_block_tokens % interleave_tokens:
        raise ValueError("Interleave must divide the rank-local source block")
    _block_ids(source_ids, "source")
    _block_ids(destination_ids, "destination")
    result = []
    global_width = source_block_tokens * cp_size
    for relative, source_id in enumerate(source_ids):
        global_base = (source_start + relative) * global_width
        offsets = (range(0, global_width, destination_block_tokens) if replicated
                   else range(0, source_block_tokens, interleave_tokens))
        for source_offset in offsets:
            if replicated:
                global_token = global_base + source_offset
                count = min(destination_block_tokens, global_width - source_offset)
            else:
                global_token = (global_base + (source_offset // interleave_tokens)
                                * interleave_tokens * cp_size + cp_rank * interleave_tokens)
                count = interleave_tokens
            count = min(count, token_limit - global_token)
            if count <= 0:
                continue
            copied = 0
            while copied < count:
                destination_index, destination_offset = divmod(
                    global_token + copied, destination_block_tokens)
                if destination_index >= len(destination_ids):
                    raise ValueError(f"Incomplete destination at global token {global_token + copied}")
                length = min(count - copied, destination_block_tokens - destination_offset)
                result.append((source_id, source_offset + copied,
                               destination_ids[destination_index], destination_offset, length))
                copied += length
    return result
