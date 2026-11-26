"""Byte-level checks for DCP-local MLA and replicated indexer reconstruction."""

import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3]
MODULE = ROOT / "vllm_ascend/distributed/kv_transfer/kv_p2p/sfa_pd_rd2h/cp_transfer.py"


def load_module():
    if not MODULE.is_file():
        return None
    spec = importlib.util.spec_from_file_location("cp_transfer", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CPTransferTests(unittest.TestCase):
    def setUp(self):
        self.cp = load_module()

    def require_implementation(self):
        self.assertIsNotNone(self.cp, "DCP to Host reconstruction is not implemented")

    def verify_bytes(self, token_count, replicated, cp_size=16, block=128, interleave=128):
        self.require_implementation()
        source_count = (token_count + block * cp_size - 1) // (block * cp_size)
        source_ids = [5 + 2 * i for i in range(source_count)]
        dest_ids = [7 + 3 * i for i in range((token_count + block - 1) // block)]
        row_bytes = 3
        full = b"".join(bytes((t % 251, (t // 251) % 251, (t // 63001) % 251))
                        for t in range(token_count))
        destination = bytearray([255]) * ((max(dest_ids) + 1) * block * row_bytes)
        coverage = [0] * token_count
        ranks = (0,) if replicated else range(cp_size)
        for rank in ranks:
            source_tokens_per_block = block * (cp_size if replicated else 1)
            source = bytearray([254]) * ((max(source_ids) + 1) * source_tokens_per_block * row_bytes)
            for t in range(token_count):
                if not replicated and (t // interleave) % cp_size != rank:
                    continue
                local = t if replicated else (t // (interleave * cp_size)) * interleave + t % interleave
                source_index, offset = divmod(local, source_tokens_per_block)
                start = (source_ids[source_index] * source_tokens_per_block + offset) * row_bytes
                source[start:start + row_bytes] = full[t * row_bytes:(t + 1) * row_bytes]
            rows = self.cp.reconstruct_rows(
                source_ids, 0, dest_ids, source_block_tokens=block, destination_block_tokens=block,
                cp_size=cp_size, cp_rank=rank, interleave_tokens=interleave,
                replicated=replicated, token_limit=token_count,
            )
            for src_id, src_offset, dst_id, dst_offset, count in rows:
                src = (src_id * source_tokens_per_block + src_offset) * row_bytes
                dst = (dst_id * block + dst_offset) * row_bytes
                destination[dst:dst + count * row_bytes] = source[src:src + count * row_bytes]
                logical = dest_ids.index(dst_id) * block + dst_offset
                for t in range(logical, logical + count):
                    coverage[t] += 1
        recovered = b"".join(
            destination[(dest_ids[t // block] * block + t % block) * row_bytes:
                        (dest_ids[t // block] * block + t % block + 1) * row_bytes]
            for t in range(token_count)
        )
        self.assertEqual(recovered, full)
        self.assertEqual(coverage, [1] * token_count)

    def test_main_fragments_reconstruct_exactly_once(self):
        for n in (1, 127, 129, 2048, 4096 + 73):
            with self.subTest(tokens=n):
                self.verify_bytes(n, False)

    def test_replicated_indexer_expands_noncontiguous_blocks(self):
        for n in (1, 2047, 2048, 4096 + 73):
            with self.subTest(tokens=n):
                self.verify_bytes(n, True)

    def test_multiple_interleave_stripes_in_one_source_block(self):
        self.verify_bytes(4096 + 99, False, cp_size=4, block=256, interleave=64)
        self.verify_bytes(4096 + 99, True, cp_size=4, block=256, interleave=64)

    def test_chunk_offsets_use_global_cp_block_width(self):
        self.require_implementation()
        ids = list(range(100))
        blocks, start = self.cp.chunk_blocks(ids, 16384, 32768, False, 128, 16)
        self.assertEqual((blocks, start), (ids[8:16], 8))
        blocks, start = self.cp.chunk_blocks(ids, 32768, 33001, True, 128, 16)
        self.assertEqual((blocks, start), (ids[16:17], 16))
        blocks, start = self.cp.chunk_blocks(ids, 0, 127, False, 128, 16)
        self.assertEqual((blocks, start), ([], 0))

    def test_chunk_destination_offset_and_tail(self):
        self.require_implementation()
        rows = self.cp.reconstruct_rows(
            [9], 1, list(range(18)), source_block_tokens=128, destination_block_tokens=128,
            cp_size=16, cp_rank=1, interleave_tokens=128, replicated=False, token_limit=2179,
        )
        self.assertEqual(rows, [(9, 0, 17, 0, 3)])

    def test_reject_invalid_rank_and_incomplete_destination(self):
        self.require_implementation()
        kw = dict(source_block_tokens=128, destination_block_tokens=128, cp_size=16,
                  cp_rank=0, interleave_tokens=128, replicated=False, token_limit=4096)
        with self.assertRaises(ValueError):
            self.cp.reconstruct_rows([1, 2], 0, [1], **kw)
        with self.assertRaises(ValueError):
            self.cp.reconstruct_rows([1], 0, list(range(16)), **{**kw, "cp_rank": 16})
        with self.assertRaises(ValueError):
            self.cp.chunk_blocks([1], 0, 4096, True, 128, 16)


if __name__ == "__main__":
    unittest.main()
