# SPDX-License-Identifier: Apache-2.0
"""Execute packed PD descriptors against real CPU buffers, without CANN.

Production definitions are AST-loaded to avoid initializing vLLM/torch_npu.
The transfer engine boundary is CPU memcpy; NPU registration and streams are
not covered by these tests.
"""

import ast
import ctypes
import importlib.util
import logging
import math
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

torch = pytest.importorskip("torch")
REPO = Path(__file__).resolve().parents[3]
TRANSFER = REPO / "vllm_ascend/distributed/kv_transfer"


@pytest.fixture
def packed():
    path = TRANSFER / "sparse_kv_offload/packed_c8.py"
    spec = importlib.util.spec_from_file_location("_packed_pd_cpu", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_definitions(path, names, extra=None):
    module = ModuleType("_packed_pd_ast_" + path.stem)
    sys.modules[module.__name__] = module
    module.__dict__.update(
        torch=torch, np=np, math=math, logging=logging, threading=threading,
        time=time, dataclass=dataclass, field=field, logger=logging.getLogger("pd_cpu"),
        READ_THREAD_POLL_TIMEOUT_MS=100, THREAD_SHUTDOWN_TIMEOUT_SECONDS=5.0,
        DEST_BLOCK_WAIT_TIMEOUT=2.0, DEST_BLOCK_WAIT_INTERVAL=0.001,
    )
    module.__dict__.update(extra or {})
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    code = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(code), str(path), "exec"), module.__dict__)
    return module


def aligned_pages(packed):
    size = 4 * 128 * 656
    raw = torch.empty(size + packed.PACKED_C8_HOST_ALIGNMENT, dtype=torch.int8)
    offset = (-raw.data_ptr()) % packed.PACKED_C8_HOST_ALIGNMENT
    return raw[offset:offset + size].view(4, 128, 1, 656)


def test_shared_gva_restore_reinterprets_raw_int16_without_conversion_or_allocation(packed):
    owner = aligned_pages(packed)
    owner.copy_(torch.arange(owner.numel(), dtype=torch.int32).to(torch.int8).view_as(owner))
    calls = []

    def restore(ptr, shape):
        calls.append((ptr, shape))
        return owner.view(-1).view(torch.int16).view(shape)

    view = packed.restore_packed_c8_pages(
        owner.data_ptr(), tuple(owner.shape), packed.PackedC8Layout(512, 64), restore,
    )
    assert calls == [(owner.data_ptr(), [owner.numel() // 2])]
    assert view.dtype == torch.int8 and view.shape == owner.shape
    assert view.data_ptr() == owner.data_ptr()
    assert torch.equal(view, owner)
    view[2, 17, 0, 650] = 23
    assert owner[2, 17, 0, 650].item() == 23


@pytest.mark.parametrize("bad", ["null", "misaligned", "overflow", "shape", "width", "block", "head"])
def test_shared_gva_restore_rejects_invalid_input_before_calling_from_blob(packed, bad):
    owner = aligned_pages(packed)
    ptr, shape = owner.data_ptr(), tuple(owner.shape)
    if bad == "null":
        ptr = 0
    elif bad == "misaligned":
        ptr += 1
    elif bad == "overflow":
        ptr = (1 << 63) - packed.PACKED_C8_HOST_ALIGNMENT
        shape = (10**9, 128, 1, 656)
    elif bad == "shape":
        shape = (0, 128, 1, 656)
    elif bad == "width":
        shape = (4, 128, 1, 655)
    elif bad == "block":
        shape = (4, 64, 1, 656)
    elif bad == "head":
        shape = (4, 128, 2, 656)
    restore = MagicMock()
    with pytest.raises(ValueError):
        packed.restore_packed_c8_pages(ptr, shape, packed.PackedC8Layout(512, 64), restore)
    restore.assert_not_called()


@pytest.mark.parametrize("bad", ["dtype", "shape", "pointer", "contiguous", "device"])
def test_shared_gva_restore_rejects_incompatible_operator_result(packed, bad):
    owner = aligned_pages(packed)

    def restore(ptr, shape):
        raw = owner.view(-1).view(torch.int16)
        if bad == "dtype":
            return raw.view(torch.bfloat16)
        if bad == "shape":
            return raw.view(2, -1)
        if bad == "pointer":
            return raw.clone()
        if bad == "contiguous":
            return raw[::2]
        return SimpleNamespace(
            dtype=torch.int16, shape=shape, device=torch.device("meta"),
            data_ptr=lambda: ptr, is_contiguous=lambda: True,
        )

    with pytest.raises(RuntimeError):
        packed.restore_packed_c8_pages(
            owner.data_ptr(), tuple(owner.shape), packed.PackedC8Layout(512, 64), restore,
        )


@pytest.fixture
def pd(packed):
    module = load_definitions(
        TRANSFER / "kv_p2p/sfa_pd_rd2h/read_thread.py",
        {"ConsumerReadState", "MembPullReadThread", "_coalesce_desc", "_tp_block_range"},
        {"PackedC8Layout": packed.PackedC8Layout},
    )
    main_bytes = torch.arange(4 * 128 * 656, dtype=torch.int32).view(4, 128, 1, 656)
    p_main = (main_bytes + torch.arange(4).view(4, 1, 1, 1) * 17).to(torch.int8)
    d_main = torch.full_like(p_main, 19)
    indexer_bytes = torch.arange(4 * 128 * 128, dtype=torch.int32).view(4, 128, 1, 128)
    p_indexer = (indexer_bytes + torch.arange(4).view(4, 1, 1, 1) * 23).to(torch.int8)
    d_indexer = torch.full_like(p_indexer, 13)
    p_scale = torch.linspace(0.125, 2, 4 * 128).view(4, 128, 1)
    d_scale = torch.full_like(p_scale, -11)
    hot = torch.full((8, 512, 1, 656), 37, dtype=torch.int8)
    name = "model.layers.0.self_attn"
    state = module.ConsumerReadState(
        num_blocks=4, tp_size=1, layer_metadata={}, main_name_to_idx={name: 0},
        cpu_pools=[(d_main,)], main_gva_bases=[(d_main.data_ptr(),)],
        main_block_lens=[(128 * 656,)], indexer_tensors=[d_indexer],
        indexer_scale_tensors=[d_scale], dest_blocks_by_req={"req": ([2, 3], [3])},
        get_offload_layer_id=lambda _: 0,
    )
    # Assigning fields also lets the test expose the old two-component rejection.
    state.main_cache_format = "sfa_c8_v1"
    state.main_cache_dims = (512, 64, 128)
    state.topk_main_bases = [(hot.data_ptr(),)]
    state.topk_row_tokens, state.topk_hot_tokens = 512, 256
    state.topk_num_rows = 8
    p_meta = {
        name: dict(
            base_addrs=[p_main.data_ptr(), p_indexer.data_ptr(), p_scale.data_ptr()],
            block_len=[128 * 656, 128 * 128, 128 * 4], block_size_scale=[1, 1, 1],
            main_tensor_count=1, has_indexer=True,
            main_cache_format="sfa_c8_v1", main_cache_dims=[512, 64, 128],
            component_capacity_bytes=[p_main.numel(), p_indexer.numel(), p_scale.numel() * p_scale.element_size()],
        )
    }
    allocations = (p_main, d_main, p_indexer, d_indexer, p_scale, d_scale, hot)
    calls = []

    def transfer(session, dests, sources, lengths):
        assert session == "producer"
        # Every descriptor must lie entirely in a live backing allocation.
        for source, dest, size in zip(sources, dests, lengths):
            for ptr in (source, dest):
                assert any(t.data_ptr() <= ptr and ptr + size <= t.data_ptr() + t.numel() * t.element_size()
                           for t in allocations)
            ctypes.memmove(dest, source, size)
        calls.append((dests, sources, lengths))
        return 0

    reader = module.MembPullReadThread.__new__(module.MembPullReadThread)
    reader._state, reader.tp_rank = state, 0
    reader.engine = SimpleNamespace(batch_transfer_sync_read=transfer)
    return SimpleNamespace(
        reader=reader, state=state, name=name, meta=p_meta, calls=calls, hot=hot,
        p_main=p_main, d_main=d_main, p_indexer=p_indexer, d_indexer=d_indexer,
        p_scale=p_scale, d_scale=d_scale,
    )


def test_packed_pd_transfers_one_main_component_and_independent_indexer_scales(pd):
    pd.reader._do_read_batch(pd.name, [("req", [1, 2], [1], 0, 0)], "producer", pd.meta)
    assert len(pd.calls) == 1
    assert len(pd.calls[0][0]) == 3  # One coalesced packed main, indexer, scale.
    assert torch.equal(pd.d_main[2:4], pd.p_main[1:3])
    assert torch.equal(pd.d_indexer[3], pd.p_indexer[1])
    assert torch.equal(pd.d_scale[3], pd.p_scale[1])
    assert pd.d_main[0].eq(19).all()


def test_packed_pd_dense_and_incomplete_tail_preserve_latent_rope_scale_bytes(pd):
    pd.state.copy_sfa_tail_by_req["req"] = SimpleNamespace(
        pool_slot=1, tail_tokens=2, tail_block_index=1, dense=True, kv_tokens=130,
    )
    pd.reader._do_read_batch(pd.name, [("req", [1, 2], [1], 0, 0)], "producer", pd.meta)
    expected = torch.cat((pd.p_main[1, :, 0], pd.p_main[2, :2, 0]), dim=0)
    assert torch.equal(pd.hot[1, :130, 0], expected)
    assert torch.equal(pd.hot[1, 384:386, 0], pd.p_main[2, :2, 0])
    assert pd.hot[1, 130:256].eq(37).all()
    assert pd.hot[0].eq(37).all()


@pytest.mark.parametrize("fault", ["count", "format", "dims", "stride", "scale_missing", "extra", "truncated"])
def test_packed_pd_rejects_incompatible_peer_layout_before_any_transfer(pd, fault):
    meta = pd.meta[pd.name]
    if fault == "count":
        meta["main_tensor_count"] = 2
    elif fault == "format":
        meta["main_cache_format"] = "bf16_pair"
    elif fault == "dims":
        meta["main_cache_dims"] = [512, 128, 128]
    elif fault == "stride":
        meta["block_len"][0] -= 1
    elif fault == "scale_missing":
        for key in ("base_addrs", "block_len", "block_size_scale"):
            meta[key].pop()
    elif fault == "extra":
        for key in ("base_addrs", "block_len", "block_size_scale"):
            meta[key].append(meta[key][-1])
    else:
        meta["block_len"].pop()
    with pytest.raises(RuntimeError):
        pd.reader._do_read_batch(pd.name, [("req", [1, 2], [1], 0, 0)], "producer", pd.meta)
    assert pd.calls == []


def test_packed_pd_nonowner_contributor_only_reads_its_indexer_slice(pd):
    pd.reader._do_read_batch(
        pd.name, [("req", [1, 2], [1], 0, 0)], "producer", pd.meta,
        group_member_idx=1, ratio=2,
    )
    # This tiny indexer chunk belongs to group member 0, so member 1 is a no-op.
    assert pd.calls == []
    assert pd.d_main.eq(19).all()


@pytest.mark.parametrize("fault", [
    "source_main_negative", "source_main_overflow", "source_main_bool",
    "source_indexer_negative", "source_indexer_overflow",
    "dest_main_negative", "dest_main_overflow", "dest_indexer_overflow",
    "main_offset_negative", "indexer_offset_negative",
])
def test_packed_pd_rejects_bad_blocks_before_memfabric_submission(pd, fault):
    main_ids, indexer_ids, main_offset, indexer_offset = [1, 2], [1], 0, 0
    d_main, d_indexer = [2, 3], [3]
    if fault == "source_main_negative":
        main_ids[0] = -1
    elif fault == "source_main_overflow":
        main_ids[0] = 4
    elif fault == "source_main_bool":
        main_ids[0] = True
    elif fault == "source_indexer_negative":
        indexer_ids[0] = -1
    elif fault == "source_indexer_overflow":
        indexer_ids[0] = 4
    elif fault == "dest_main_negative":
        d_main[0] = -1
    elif fault == "dest_main_overflow":
        d_main[0] = 4
    elif fault == "dest_indexer_overflow":
        d_indexer[0] = 4
    elif fault == "main_offset_negative":
        main_offset = -1
    else:
        indexer_offset = -1
    pd.state.dest_blocks_by_req["req"] = (d_main, d_indexer)
    submission = MagicMock(return_value=0)
    pd.reader.engine.batch_transfer_sync_read = submission
    with pytest.raises(RuntimeError, match="block|offset"):
        pd.reader._do_read_batch(
            pd.name, [("req", main_ids, indexer_ids, main_offset, indexer_offset)], "producer", pd.meta,
        )
    submission.assert_not_called()
    assert pd.d_main.eq(19).all() and pd.d_indexer.eq(13).all()


@pytest.mark.parametrize("fault", ["missing", "short", "zero", "fractional", "pointer_overflow"])
def test_packed_pd_requires_exact_component_capacity_before_transfer(pd, fault):
    meta = pd.meta[pd.name]
    if fault == "missing":
        del meta["component_capacity_bytes"]
    elif fault == "short":
        meta["component_capacity_bytes"].pop()
    elif fault == "zero":
        meta["component_capacity_bytes"][0] = 0
    elif fault == "fractional":
        meta["component_capacity_bytes"][0] -= 1
    else:
        meta["base_addrs"][0] = (1 << 63) - 1
    submission = MagicMock(return_value=0)
    pd.reader.engine.batch_transfer_sync_read = submission
    with pytest.raises(RuntimeError, match="capacity|address"):
        pd.reader._do_read_batch(pd.name, [("req", [1, 2], [1], 0, 0)], "producer", pd.meta)
    submission.assert_not_called()


def test_packed_pd_indexer_capacity_is_independent_of_main(pd):
    pd.meta[pd.name]["component_capacity_bytes"][1] = 128 * 128
    submission = MagicMock(return_value=0)
    pd.reader.engine.batch_transfer_sync_read = submission
    with pytest.raises(RuntimeError, match="block"):
        pd.reader._do_read_batch(pd.name, [("req", [1, 2], [1], 0, 0)], "producer", pd.meta)
    submission.assert_not_called()


@pytest.mark.parametrize("slot,tail_tokens", [(-1, 2), (8, 2), (1, 129)])
def test_packed_pd_rejects_out_of_range_hot_destinations(pd, slot, tail_tokens):
    pd.state.copy_sfa_tail_by_req["req"] = SimpleNamespace(
        pool_slot=slot, tail_tokens=tail_tokens, tail_block_index=1, dense=False, kv_tokens=130,
    )
    with pytest.raises(RuntimeError):
        pd.reader._do_read_batch(pd.name, [("req", [1, 2], [1], 0, 0)], "producer", pd.meta)
    assert pd.calls == []


def test_legacy_bf16_pd_still_transfers_both_main_fields_and_indexer_scales(pd):
    p_k = torch.randn(4, 128, 1, 512, dtype=torch.bfloat16)
    p_v = torch.randn(4, 128, 1, 64, dtype=torch.bfloat16)
    d_k, d_v = torch.zeros_like(p_k), torch.zeros_like(p_v)
    pd.state.main_cache_format, pd.state.main_cache_dims = "bf16_pair", ()
    pd.state.main_gva_bases = [(d_k.data_ptr(), d_v.data_ptr())]
    pd.state.main_block_lens = [(128 * 512 * 2, 128 * 64 * 2)]
    # A legacy peer omits the new optional format fields.
    pd.meta[pd.name] = dict(
        base_addrs=[p_k.data_ptr(), p_v.data_ptr(), pd.p_indexer.data_ptr(), pd.p_scale.data_ptr()],
        block_len=[128 * 512 * 2, 128 * 64 * 2, 128 * 128, 128 * 4],
        block_size_scale=[1, 1, 1, 1], main_tensor_count=2, has_indexer=True,
    )
    pd.reader.engine.batch_transfer_sync_read = lambda _, dests, sources, lengths: (
        [ctypes.memmove(d, s, size) for d, s, size in zip(dests, sources, lengths)] and 0
    )
    pd.reader._do_read_batch(pd.name, [("req", [1, 2], [1], 0, 0)], "producer", pd.meta)
    assert torch.equal(d_k[2:4], p_k[1:3])
    assert torch.equal(d_v[2:4], p_v[1:3])
    assert torch.equal(pd.d_scale[3], pd.p_scale[1])


@pytest.fixture
def manager(packed):
    extra = dict(packed.__dict__)
    faults = load_definitions(
        TRANSFER / "sparse_kv_offload/packed_c8_faults.py", {"PackedC8FaultState", "PackedC8FaultReceipt"}
    )
    extra.update(
        PackedC8FaultState=faults.PackedC8FaultState,
        UniformTypeKVCacheSpecs=type("UniformTypeKVCacheSpecs", (), {}),
        OFFLOAD_KV_CACHE_TUPLE_LEN=6,
        logger=MagicMock(), copy_sfa_pool_capacity=lambda maximum: maximum + 2,
    )
    module = load_definitions(
        TRANSFER / "sparse_kv_offload/sparse_kv_offload_manager.py",
        {"SparseKVOffloadManager"}, extra,
    )
    result = module.SparseKVOffloadManager.__new__(module.SparseKVOffloadManager)
    result.kv_cache_config = SimpleNamespace(
        num_blocks=4,
        kv_cache_groups=[SimpleNamespace(
            layer_names=["rope", "nope"], kv_cache_spec=SimpleNamespace(store_on_host=True),
        )],
    )
    result.num_target_layers, result.tp_rank = 2, 0
    result.max_num_reqs, result.max_num_tokens = 2, 4
    result.block_size, result.topk_buffer_size = 128, 256
    result.use_fused_overlap, result.use_fused_copy_sfa = False, True
    result.sparse_kv_offload_config = SimpleNamespace(keep_device_kv_cache=False)
    result.tp_group = MagicMock()
    return result


def handle(packed, rope_dim):
    layout = packed.PackedC8Layout(512, rope_dim)
    size = 4 * 128 * layout.row_bytes
    raw = torch.empty(size + packed.PACKED_C8_HOST_ALIGNMENT, dtype=torch.int8)
    offset = (-raw.data_ptr()) % packed.PACKED_C8_HOST_ALIGNMENT
    host = raw[offset:offset + size].view(4, 128, 1, layout.row_bytes)
    return packed.PackedC8CacheBuffers(
        device_pages=None, host_pages=host,
        hot=torch.zeros(8, 512, 1, layout.row_bytes, dtype=torch.int8), layout=layout,
    )


def test_manager_registers_one_component_per_layer_with_distinct_rope_geometry(manager, packed):
    caches = {"rope": handle(packed, 64), "nope": handle(packed, 0)}
    manager.register_kv_caches(caches)
    pools = manager.get_pd_main_cache_components()
    assert len(pools) == 2 and all(len(components) == 1 for components in pools)
    assert pools[0][0].data_ptr() == caches["rope"].host_pages.data_ptr()
    assert pools[1][0].data_ptr() == caches["nope"].host_pages.data_ptr()
    assert manager.get_pd_main_cache_format("rope") == ("sfa_c8_v1", (512, 64, 128))
    assert manager.get_pd_main_cache_format("nope") == ("sfa_c8_v1", (512, 0, 128))
    assert not getattr(manager, "k_caches_cpu", []), "packed cache must not masquerade as a BF16 K/V tuple"
    assert len(manager.packed_writeback_workspaces) == 2
    assert manager.packed_writeback_workspaces[0] is not manager.packed_writeback_workspaces[1]


def test_manager_restores_peer_packed_gvas_and_keeps_owner_handles_alive(manager, packed):
    caches = {"rope": handle(packed, 64), "nope": handle(packed, 0)}
    published = []
    manager.tp_group.broadcast.side_effect = lambda tensor, src: published.append(tensor.clone())
    manager.register_kv_caches(caches)
    peer = type(manager).__new__(type(manager))
    peer.__dict__.update(manager.__dict__)
    peer.tp_rank = 1
    peer.tp_group = MagicMock()
    peer.tp_group.broadcast.side_effect = lambda tensor, src: tensor.copy_(published.pop(0))
    originals = {h.host_pages.data_ptr(): h.host_pages for h in caches.values()}
    peer._restore_int16_tensor = lambda ptr, shape: originals[ptr].view(-1).view(torch.int16).view(shape)
    peer_caches = {
        name: packed.PackedC8CacheBuffers(None, None, h.hot.clone(), h.layout) for name, h in caches.items()
    }
    peer.register_kv_caches(peer_caches)
    for i, original in enumerate(caches.values()):
        restored = peer.get_pd_main_cache_components()[i][0]
        assert restored.data_ptr() == original.host_pages.data_ptr()
        restored[2, 0, 0, 0] = 31
        assert original.host_pages[2, 0, 0, 0].item() == 31
    assert manager.packed_cache_handles["rope"] is caches["rope"]


@pytest.mark.parametrize("fault", ["hot_dtype", "host_geometry", "no_owner", "hot_capacity", "mixed"])
def test_manager_rejects_invalid_packed_registration_before_broadcast(manager, packed, fault):
    good = handle(packed, 64)
    caches = {"rope": good, "nope": handle(packed, 0)}
    if fault == "hot_dtype":
        caches["rope"] = packed.PackedC8CacheBuffers(None, good.host_pages, good.hot.to(torch.bfloat16), good.layout)
    elif fault == "host_geometry":
        caches["rope"] = packed.PackedC8CacheBuffers(None, good.host_pages[:3], good.hot, good.layout)
    elif fault == "no_owner":
        caches["rope"] = packed.PackedC8CacheBuffers(None, None, good.hot, good.layout)
    elif fault == "hot_capacity":
        caches["rope"] = packed.PackedC8CacheBuffers(None, good.host_pages, good.hot[:2], good.layout)
    else:
        caches["nope"] = (torch.zeros(1),) * 6
    with pytest.raises(ValueError):
        manager.register_kv_caches(caches)
    manager.tp_group.broadcast.assert_not_called()


def test_packed_pd_uses_per_layer_dims_for_no_rope_layer(pd):
    # A global GLM RoPE dimension must not be imposed on every sparse layer.
    pd.state.main_cache_dims = ()
    pd.state.main_cache_dims_by_layer = {pd.name: (512, 64, 128)}
    pd.reader._do_read_batch(pd.name, [("req", [1, 2], [1], 0, 0)], "producer", pd.meta)
    assert torch.equal(pd.d_main[2:4], pd.p_main[1:3])


def test_producer_classifies_native_packed_cache_from_actual_layer_layout(packed):
    module = load_definitions(
        TRANSFER / "kv_p2p/sfa_pd_rd2h/worker.py", {"_main_cache_format"},
        {"PackedC8Layout": packed.PackedC8Layout, "SFA_C8_CACHE_BLOCK_SIZE": 128},
    )
    layout = packed.PackedC8Layout(512, 0)
    cache = torch.zeros(4, 128, 1, 528, dtype=torch.int8)
    layer = SimpleNamespace(impl=SimpleNamespace(sfa_c8_cache_layout=layout))
    assert module._main_cache_format((cache,), layer) == ("sfa_c8_v1", (512, 0, 128))
    with pytest.raises(ValueError):
        module._main_cache_format((cache,), SimpleNamespace(impl=SimpleNamespace(sfa_c8_cache_layout=None)))
    with pytest.raises(ValueError):
        module._main_cache_format((cache[..., :527],), layer)


def test_consumer_worker_binds_packed_manager_pools_and_hot_destinations(manager, packed):
    caches = {
        "model.layers.0.self_attn": handle(packed, 64),
        "model.layers.1.self_attn": handle(packed, 0),
    }
    manager.kv_cache_config.kv_cache_groups[0].layer_names = list(caches)
    manager.register_kv_caches(caches)
    metadata = load_definitions(
        TRANSFER / "kv_p2p/sfa_pd_rd2h/protocol.py", {"LayerMetadata"},
    )
    read = load_definitions(
        TRANSFER / "kv_p2p/sfa_pd_rd2h/read_thread.py", {"ConsumerReadState"},
    )
    ready_thread = MagicMock()
    ready_thread.ready_event.wait.return_value = True
    ready_thread.startup_error = None
    module = load_definitions(
        TRANSFER / "kv_p2p/sfa_pd_rd2h/worker.py", {"SFAPDRD2HConsumerWorker"},
        dict(
            LayerMetadata=metadata.LayerMetadata, ConsumerReadState=read.ConsumerReadState,
            MembPullReadThread=MagicMock(return_value=ready_thread),
            infer_sfa_component_group_ids=lambda config: (0, 1),
            _layer_idx=lambda name: int(name.split(".")[2]),
            CONNECTOR_THREAD_STARTUP_TIMEOUT_SECONDS=10, logger=MagicMock(),
            PACKED_C8_TAIL_BLOCKS=2,
        ),
    )
    worker = module.SFAPDRD2HConsumerWorker.__new__(module.SFAPDRD2HConsumerWorker)
    worker.offload_manager, worker.kv_cache_config = manager, manager.kv_cache_config
    worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=1))
    worker.dspark_draft_layer_names, worker.dspark_draft_kv_metadata = (), {}
    worker.layer_metadata, worker._dest_blocks_by_req, worker._copy_sfa_tail_by_req = {}, {}, {}
    worker._dspark_draft_blocks_by_req = {}
    worker._copy_sfa_block_size, worker.tp_rank, worker.side_channel_port = 128, 0, 1234
    worker.engine = object()
    worker._ensure_engine = lambda: None
    worker._register_memfabric_pull(caches)
    state = module.MembPullReadThread.call_args.kwargs["state"]
    assert state.main_cache_format == "sfa_c8_v1"
    assert state.main_cache_dims_by_layer == {
        "model.layers.0.self_attn": (512, 64, 128), "model.layers.1.self_attn": (512, 0, 128),
    }
    assert state.main_block_lens == [(128 * 656,), (128 * 528,)]
    assert state.topk_main_bases == [(h.hot.data_ptr(),) for h in caches.values()]
    assert state.topk_num_rows == 8
    for name, h in caches.items():
        assert worker.layer_metadata[name].main_tensor_count == 1
        assert worker.layer_metadata[name].kv_caches_base_addr == [h.host_pages.data_ptr()]
        assert worker.layer_metadata[name].main_cache_dims == (
            h.layout.latent_dim, h.layout.rope_dim, h.layout.tile_size,
        )


def test_sender_publishes_packed_format_and_layer_dims_in_wire_metadata(packed):
    metadata = load_definitions(TRANSFER / "kv_p2p/sfa_pd_rd2h/protocol.py", {"LayerMetadata"})
    cache_meta = metadata.LayerMetadata(
        [0], [1000], [128 * 528], [1], main_tensor_count=1,
        main_cache_format="sfa_c8_v1", main_cache_dims=(512, 0, 128),
    )
    cache_meta.component_capacity_bytes = [4 * 128 * 528]
    module = load_definitions(
        TRANSFER / "kv_p2p/sfa_pd_rd2h/send_thread.py", {"MembPullSendingThread"},
        dict(MF_META=b"mf_meta", SFAPD_PROTOCOL_VERSION=1, MF_META_ACK=b"mf_meta_ack", logger=MagicMock()),
    )
    sender = module.MembPullSendingThread.__new__(module.MembPullSendingThread)
    sender._state = SimpleNamespace(
        layer_metadata={"nope": cache_meta}, p_session="producer", producer_pp_rank=0, producer_pp_size=1,
    )
    sender._mf_meta_sent_paths = set()
    sender.timeout = 1
    dealer = MagicMock()
    dealer.recv_multipart.return_value = [b"ACK"]
    encoded = []

    def encode(value):
        encoded.append(value)
        return b"encoded"

    sender._send_mf_meta("tcp://consumer", dealer, SimpleNamespace(encode=encode))
    assert encoded[0]["nope"]["main_cache_format"] == "sfa_c8_v1"
    assert encoded[0]["nope"]["main_cache_dims"] == [512, 0, 128]
    assert encoded[0]["nope"]["component_capacity_bytes"] == [4 * 128 * 528]


def load_producer_component_appender():
    path = TRANSFER / "kv_p2p/sfa_pd_rd2h/worker.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_append_cache_tensors"
    )
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), function],
        type_ignores=[],
    )
    namespace = dict(num_blocks=4, math=math)
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace["_append_cache_tensors"]


@pytest.mark.parametrize("row_bytes", [528, 656])
def test_producer_component_capacity_uses_registered_view_span(row_bytes):
    metadata = load_definitions(TRANSFER / "kv_p2p/sfa_pd_rd2h/protocol.py", {"LayerMetadata"})
    cache_meta = metadata.LayerMetadata([], [], [], [])
    owner = torch.zeros((5, 128, 1, row_bytes), dtype=torch.int8)
    registered = owner[1:]
    load_producer_component_appender()(cache_meta, registered, 0)
    assert cache_meta.kv_caches_base_addr == [registered.data_ptr()]
    assert cache_meta.component_capacity_bytes == [registered.numel()]
    assert cache_meta.component_capacity_bytes[0] < owner.numel()
    assert cache_meta.block_len[0] * cache_meta.block_size_scale[0] * 4 == registered.numel()


def test_producer_rejects_strided_component_before_publishing_addresses():
    metadata = load_definitions(TRANSFER / "kv_p2p/sfa_pd_rd2h/protocol.py", {"LayerMetadata"})
    cache_meta = metadata.LayerMetadata([], [], [], [])
    strided = torch.zeros((4, 128, 1, 656), dtype=torch.int8).transpose(1, 3)
    assert not strided.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        load_producer_component_appender()(cache_meta, strided, 0)
    assert cache_meta.kv_caches_base_addr == []


def test_packed_main_only_pd_partitions_three_blocks_over_four_tp_ranks_once(pd):
    pd.state.tp_size = 4
    pd.state.dest_blocks_by_req["req"] = ([1, 2, 3], [])
    pd.state.indexer_tensors = [None]
    pd.state.indexer_scale_tensors = [None]
    meta = pd.meta[pd.name]
    meta["has_indexer"] = False
    for key in ("base_addrs", "block_len", "block_size_scale", "component_capacity_bytes"):
        meta[key] = meta[key][:1]
    for rank in range(4):
        pd.reader.tp_rank = rank
        pd.reader._do_read_batch(pd.name, [("req", [1, 2, 3], [], 0, 0)], "producer", pd.meta)
    assert len(pd.calls) == 3
    assert sum(sum(call[2]) for call in pd.calls) == 3 * 128 * 656
    assert torch.equal(pd.d_main[1:4], pd.p_main[1:4])
    assert pd.d_main[0].eq(19).all()


def test_unequal_tp_contributors_copy_packed_main_once_and_partition_indexer_scale_together(pd):
    pd.state.dest_blocks_by_req["req"] = ([2, 3], [2, 3])
    for contributor in range(2):
        pd.reader._do_read_batch(
            pd.name, [("req", [1, 2], [1, 2], 0, 0)], "producer", pd.meta,
            group_member_idx=contributor, ratio=2,
        )
    assert len(pd.calls) == 2
    assert [len(call[0]) for call in pd.calls] == [3, 2]
    assert torch.equal(pd.d_main[2:4], pd.p_main[1:3])
    assert torch.equal(pd.d_indexer[2:4], pd.p_indexer[1:3])
    assert torch.equal(pd.d_scale[2:4], pd.p_scale[1:3])


LEGACY_CASES = [
    "test_read_descriptors_use_independent_main_and_indexer_block_ids",
    "test_non_tp0_read_descriptors_still_transfer_indexer",
    "test_non_tp0_resolves_broadcast_main_gva_without_cpu_tensor",
    "test_non_tp0_main_only_layer_acknowledges_without_memfabric_read",
    "test_tp_rank_without_blocks_in_small_chunk_acknowledges_without_read",
    "test_tp_ranks_split_main_blocks_into_disjoint_contiguous_ranges",
    "test_small_chunks_rotate_across_tp_ranks",
    "test_owned_component_without_descriptors_still_fails",
    "test_copy_sfa_tail_d2d_appends_to_every_decode_rank",
    "test_copy_sfa_tail_d2d_skips_when_last_block_is_not_in_chunk",
    "test_copy_sfa_dense_d2d_copies_all_prompt_blocks_into_row",
    "test_copy_sfa_dense_d2d_skips_chunk_outside_prompt_blocks",
]


@pytest.fixture
def legacy(pd):
    protocol = load_definitions(TRANSFER / "kv_p2p/sfa_pd_rd2h/protocol.py", {"CopySfaTailDest"})
    return load_definitions(
        Path(__file__).with_name("test_sfa_pd_rd2h_connector.py"),
        {*LEGACY_CASES, "_make_read_thread", "_make_layer", "_make_tail_read_thread", "_make_dense_read_thread",
         "test_resolve_read_layer_rejects_asymmetric_indexer_scale_presence"},
        dict(
            pytest=pytest, MagicMock=MagicMock, MembPullReadThread=type(pd.reader),
            ConsumerReadState=type(pd.state), CopySfaTailDest=protocol.CopySfaTailDest,
            SimpleNamespace=SimpleNamespace,
        ),
    )


@pytest.mark.parametrize("case", LEGACY_CASES)
def test_existing_bf16_pd_descriptor_regressions_run_unchanged_on_cpu(legacy, case):
    getattr(legacy, case)()


@pytest.mark.parametrize("p_has_scale,d_has_scale", [(True, False), (False, True)])
def test_existing_bf16_pd_scale_presence_error_is_preserved(legacy, p_has_scale, d_has_scale):
    legacy.test_resolve_read_layer_rejects_asymmetric_indexer_scale_presence(p_has_scale, d_has_scale)


def test_target_only_scheduler_cancel_keeps_hot_slot_until_receive_terminal():
    module = load_definitions(
        TRANSFER / "kv_p2p/sfa_pd_rd2h/scheduler.py", {"SFAPDRD2HScheduler"},
    )
    scheduler = module.SFAPDRD2HScheduler.__new__(module.SFAPDRD2HScheduler)
    scheduler._target_pending_recv = {"cancel"}
    scheduler._dspark_pending_recv = set()
    scheduler._deferred_finished_req_ids = set()
    scheduler._request_trackers = {"cancel": ([1, 2], [3, 4])}
    scheduler._reqs_need_recv = {"cancel"}
    scheduler._copy_sfa_bindings = {"cancel": (0, 2, 1, 130, False)}
    released = []
    scheduler._copy_sfa_slot_allocator = SimpleNamespace(release=released.append)
    scheduler._metaserver_lock = threading.Lock()
    scheduler._cancelled_metaserver_requests = set()
    scheduler._metaserver_futures, scheduler._metaserver_retry_timers = {}, {}
    result = scheduler.request_finished_all_groups(SimpleNamespace(request_id="cancel"), ([1, 2], [3, 4]))
    assert result == (True, None), "Canceled target read released its destination before terminal receipt"
    assert released == [] and scheduler._request_trackers["cancel"] == ([1, 2], [3, 4])
    assert scheduler._reqs_need_recv == {"cancel"}, "Cancellation removed the undispatched receive seed"
    scheduler.update_connector_output(SimpleNamespace(finished_recving={"cancel"}))
    assert released == ["cancel"]
    assert not scheduler._request_trackers and not scheduler._target_pending_recv
    assert not scheduler._deferred_finished_req_ids


@pytest.mark.parametrize("failed", [False, True])
def test_target_only_worker_cancel_keeps_mapping_until_all_tp_terminal(failed):
    module = load_definitions(
        TRANSFER / "kv_p2p/sfa_pd_rd2h/worker.py", {"SFAPDRD2HConsumerWorker"},
        dict(get_external_request_id=lambda req: req),
    )
    worker = module.SFAPDRD2HConsumerWorker.__new__(module.SFAPDRD2HConsumerWorker)
    worker._target_pending_recv = {"cancel"}
    worker._dspark_pending_recv = set()
    worker._deferred_finished_req_ids = set()
    worker._dspark_context_receiver = None
    worker.request_map = {"cancel": "cancel"}
    worker._dest_blocks_by_req = {"cancel": ([1, 2], [3, 4])}
    worker._cpu_blocks_by_req = {"cancel": 2}
    worker.copy_sfa_slots_by_req = {"cancel": 0}
    worker._copy_sfa_tail_by_req = {"cancel": object()}
    worker._pending_done, worker._terminal_ext_ids, worker._invalid_block_ids = set(), set(), set()
    local_done, local_failed, peer_terminal = set(), set(), set()
    discarded = []
    worker._mf_read_thread = SimpleNamespace(
        get_and_clear_done=lambda: set(local_done),
        get_and_clear_failed=lambda: set(local_failed),
        discard_requests=discarded.append,
    )
    worker._gather_tp_read_status = lambda terminal, errors: [
        (set(terminal), set(errors)), (set(peer_terminal), set()),
    ]
    assert worker.get_finished({"cancel"}) == (set(), set())
    assert worker.request_map == {"cancel": "cancel"}, "Cancellation erased an in-flight target request"
    assert worker._dest_blocks_by_req["cancel"] == ([1, 2], [3, 4])
    (local_failed if failed else local_done).add("cancel")
    assert worker.get_finished(set()) == (set(), set()), "Only local TP terminal released the destination"
    assert worker.request_map == {"cancel": "cancel"} and discarded == []
    peer_terminal.add("cancel")
    assert worker.get_finished(set()) == (set(), {"cancel"})
    assert not worker.request_map and not worker._dest_blocks_by_req and not worker._target_pending_recv
    assert not worker._deferred_finished_req_ids and discarded == [{"cancel"}]
    assert worker.get_block_ids_with_load_errors() == ({1, 2, 3, 4} if failed else set())
