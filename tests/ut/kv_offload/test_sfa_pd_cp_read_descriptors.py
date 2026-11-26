"""Execute the production read-descriptor methods against real CPU buffers."""

import ast
import ctypes
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
import __future__

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend/distributed/kv_transfer/kv_p2p/sfa_pd_rd2h"


def production_reader():
    spec = importlib.util.spec_from_file_location("cp_transfer_actual", SOURCE / "cp_transfer.py")
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    tree = ast.parse((SOURCE / "read_thread.py").read_text(encoding="utf-8"))
    read_class = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "MembPullReadThread")
    names = {"_resolve_read_layer", "_main_components", "_validate_transfer_block_ids", "_build_req_descriptors",
             "_build_cp_req_descriptors"}
    functions = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in
                 ("_tp_block_range", "_coalesce_desc")]
    methods = [x for x in read_class.body if isinstance(x, ast.FunctionDef) and x.name in names]
    cls = ast.ClassDef(name="ActualReader", bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[*functions, cls], type_ignores=[]))
    scope = {"np": np, "math": __import__("math"), "reconstruct_rows": cp.reconstruct_rows,
             "logger": SimpleNamespace(debug=lambda *a: None, warning=lambda *a: None)}
    exec(compile(module, str(SOURCE / "read_thread.py"), "exec",
                 flags=__future__.annotations.compiler_flag), scope)
    return scope["ActualReader"]


def allocate(size):
    data = ctypes.create_string_buffer(size)
    return data, ctypes.addressof(data)


class ProductionDescriptorTests(unittest.TestCase):
    def test_metadata_keeps_source_replication_out_of_destination_stride(self):
        Reader = production_reader()
        reader = Reader()
        tensor = SimpleNamespace(element_size=lambda: 1, shape=(64, 128, 1), data_ptr=lambda: 30000)
        scale = SimpleNamespace(element_size=lambda: 2, shape=(64, 128, 1), data_ptr=lambda: 40000)
        reader._state = SimpleNamespace(
            main_name_to_idx={"layer": 0}, get_offload_layer_id=lambda name: 0,
            main_cache_dims_by_layer={}, main_cache_dims=(), main_cache_format="bf16_pair",
            main_gva_bases=[(10000, 20000)], main_block_lens=[(256, 128)], block_size=128,
            indexer_tensors=[tensor], indexer_scale_tensors=[scale], num_blocks=64,
        )
        meta = dict(
            base_addrs=[100000, 200000, 300000, 400000], block_len=[256, 128, 128, 256],
            block_size_scale=[1, 1, 16, 16], main_tensor_count=2, has_indexer=True,
            component_capacity_bytes=[7 * size for size in (256, 128, 2048, 4096)],
            source_cp_size=16, source_cp_rank=0, cp_interleave_tokens=128,
            source_block_tokens=[128] * 4,
        )
        layer = reader._resolve_read_layer("layer", {"layer": meta})
        self.assertEqual(layer["indexer"]["block_len"], 128)
        self.assertEqual(layer["indexer"]["source_block_len"], 2048)
        self.assertEqual(layer["scale"]["block_len"], 256)
        self.assertEqual(layer["scale"]["source_block_len"], 4096)
        self.assertEqual(layer["source_block_capacities"], (7,) * 4)

    def test_all_cp_sources_fill_shared_main_and_each_tp_indexer_once(self):
        Reader = production_reader()
        tokens, block, cp_size, tp = 4096 + 73, 128, 16, 4
        source_ids = [2, 4, 6]
        destination_ids = [1 + i for i in range((tokens + block - 1) // block)]
        main_widths = (2, 1)
        main = [allocate(64 * block * width) for width in main_widths]
        indexer = [allocate(64 * block) for _ in range(tp)]
        scales = [allocate(64 * block * 4) for _ in range(tp)]
        expected_main = [
            bytes((t * width + b) % 251 for t in range(tokens) for b in range(width))
            for width in main_widths
        ]
        expected_indexer = bytes(t % 251 for t in range(tokens))
        expected_scale = b"".join((t + 7).to_bytes(4, "little") for t in range(tokens))
        main_coverage = [0] * tokens
        idx_coverage = [[0] * tokens for _ in range(tp)]
        for rank in range(cp_size):
            d_rank, member = divmod(rank, 4)
            source_main = [allocate(7 * block * width) for width in main_widths]
            source_idx = allocate(7 * block * cp_size)
            source_scale = allocate(7 * block * cp_size * 4)
            for t in range(tokens):
                local = t // (block * cp_size) * block + t % block
                physical = source_ids[local // block] * block + local % block
                if t // block % cp_size == rank:
                    for c, width in enumerate(main_widths):
                        ctypes.memmove(source_main[c][1] + physical * width,
                                       expected_main[c][t * width:(t + 1) * width], width)
                p_global = source_ids[t // (block * cp_size)] * block * cp_size + t % (block * cp_size)
                ctypes.memmove(source_idx[1] + p_global, expected_indexer[t:t + 1], 1)
                ctypes.memmove(source_scale[1] + p_global * 4, expected_scale[t * 4:(t + 1) * 4], 4)
            layer = dict(
                layer_name="model.layers.37.self_attn.attn", pool_idx=0,
                source_cp_size=cp_size, source_cp_rank=rank, cp_interleave_tokens=block,
                source_block_tokens=[block] * 4, source_block_capacities=(7,) * 4,
                main_tensor_count=2,
                main_components=tuple((source_main[c][1], main[c][1], block * width)
                                      for c, width in enumerate(main_widths)),
                indexer=dict(p_dsa_base=source_idx[1], source_block_len=block * cp_size,
                             d_base=indexer[d_rank][1], block_len=block),
                scale=dict(p_scale_base=source_scale[1], source_block_len=block * cp_size * 4,
                           d_scale_base=scales[d_rank][1], block_len=block * 4),
            )
            reader = Reader()
            reader.tp_rank = d_rank
            reader._state = SimpleNamespace(tp_size=tp, num_blocks=64, block_size=block,
                                            copy_sfa_tail_by_req={})
            reader._wait_for_dest_blocks = lambda *args: (destination_ids, destination_ids)
            dest, peer, lengths, info = reader._build_req_descriptors(
                layer, "request", source_ids, source_ids, True, 0, 0, member, 4, tokens)
            self.assertIsNotNone(info)
            for dst, src, length in zip(dest, peer, lengths, strict=True):
                ctypes.memmove(dst, src, length)
            for t in range(tokens):
                if t // block % cp_size == rank:
                    main_coverage[t] += 1
            # Indexer ownership is independently partitioned among each four-source group.
            rows = info["d_indexer_ids"]
            for dest_block in rows:
                start = destination_ids.index(dest_block) * block
                for t in range(start, min(tokens, start + block)):
                    idx_coverage[d_rank][t] += 1
        for c, width in enumerate(main_widths):
            actual = b"".join(ctypes.string_at(main[c][1] + (destination_ids[t // block] * block + t % block)
                                             * width, width) for t in range(tokens))
            self.assertEqual(actual, expected_main[c])
        for rank in range(tp):
            actual_idx = b"".join(ctypes.string_at(indexer[rank][1] + destination_ids[t // block] * block
                                                 + t % block, 1) for t in range(tokens))
            actual_scale = b"".join(ctypes.string_at(scales[rank][1] +
                                                   (destination_ids[t // block] * block + t % block) * 4, 4)
                                    for t in range(tokens))
            self.assertEqual(actual_idx, expected_indexer)
            self.assertEqual(actual_scale, expected_scale)
            self.assertEqual(idx_coverage[rank], [1] * tokens)
        self.assertEqual(main_coverage, [1] * tokens)

    def test_reject_wrong_contributor_before_any_dma(self):
        Reader = production_reader()
        reader = Reader()
        reader.tp_rank = 0
        reader._state = SimpleNamespace(tp_size=4)
        with self.assertRaisesRegex(ValueError, "manifest"):
            reader._build_cp_req_descriptors(
                dict(source_cp_size=16, source_cp_rank=7), "req", [], [], False, 0, 0, 0, 4, 1)


if __name__ == "__main__":
    unittest.main()
