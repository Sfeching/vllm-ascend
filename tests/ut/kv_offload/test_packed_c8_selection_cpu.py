# SPDX-License-Identifier: Apache-2.0
"""CPU checks of original-token causality and LIM packed row routing.

These execute production routing and real byte copies, not the NPU kernels.
"""

import ast
import ctypes
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload"


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def routing(monkeypatch):
    path = DATA / "packed_c8_selection.py"
    if not path.is_file():
        pytest.skip("routing implementation is missing")
    packed = load_file(DATA / "packed_c8.py", "_selection_packed_cpu")
    monkeypatch.setitem(sys.modules, "vllm_ascend.distributed.kv_transfer.sparse_kv_offload.packed_c8", packed)
    module = load_file(path, "_selection_cpu")
    module.packed = packed
    return module


def test_original_token_routing_is_implemented():
    assert (DATA / "packed_c8_selection.py").is_file(), "packed C8 original-token selection routing is missing"


def long_inputs():
    return dict(
        source_ids=torch.tensor([[[300, 2, 400, -1]], [[300, 400, 2, -1]]], dtype=torch.int32),
        hot_ids=torch.tensor([[[0, 130, 1, -1]], [[0, 1, 130, -1]]], dtype=torch.int32),
        query_ends=torch.tensor([2], dtype=torch.int32),
        seq_lens=torch.tensor([514], dtype=torch.int32),
        prefix_lens=torch.tensor([512], dtype=torch.int32),
        cache_tokens=torch.tensor([256], dtype=torch.int32),
        logical_lens=torch.tensor([258], dtype=torch.int32),
        source_block_table=torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int32),
        hot_block_table=torch.tensor([[4, 5, 6, 7]], dtype=torch.int32),
        num_source_blocks=8,
        num_hot_blocks=16,
    )


def test_recycled_hot_slots_use_original_causality_and_append_visible_tail(routing):
    inputs = long_inputs()
    plan = routing.build_packed_c8_selection(**inputs)
    # Original tokens 300/2/400 have arbitrary recycled hot slots.
    assert plan.attention_indices.shape == (2, 1, 4 + 256)
    assert plan.attention_indices[0, 0, :7].tolist() == [0, 130, 1, 256, -1, -1, -1]
    assert plan.attention_indices[1, 0, :7].tolist() == [0, 1, 130, 256, 257, -1, -1]
    assert plan.physical_hot_rows[0, :7].tolist() == [512, 642, 513, 768, -1, -1, -1]
    assert not plan.faults.any()


def test_short_sequence_masks_future_token_before_hot_slot_translation(routing):
    inputs = long_inputs()
    inputs.update(
        source_ids=torch.tensor([[[3, 0, 2, -1]], [[3, 0, 2, -1]]], dtype=torch.int32),
        hot_ids=torch.tensor([[[3, 0, 2, -1]], [[3, 0, 2, -1]]], dtype=torch.int32),
        seq_lens=torch.tensor([4], dtype=torch.int32),
        prefix_lens=torch.tensor([0], dtype=torch.int32),
        cache_tokens=torch.tensor([0], dtype=torch.int32),
        logical_lens=torch.tensor([4], dtype=torch.int32),
    )
    plan = routing.build_packed_c8_selection(**inputs)
    assert plan.attention_indices[:, 0, :4].tolist() == [[0, 2, -1, -1], [3, 0, 2, -1]]
    assert (plan.attention_indices[:, :, 4:] == -1).all()
    assert not plan.faults.any()


@pytest.mark.parametrize("long", [False, True])
def test_quant_indices_pack_every_valid_selection_before_padding(routing, long):
    inputs = long_inputs()
    if not long:
        inputs.update(
            source_ids=torch.tensor([[[3, -1, 0, 2]], [[3, -1, 0, 2]]], dtype=torch.int32),
            hot_ids=torch.tensor([[[3, -1, 0, 2]], [[3, -1, 0, 2]]], dtype=torch.int32),
            seq_lens=torch.tensor([4], dtype=torch.int32),
            prefix_lens=torch.tensor([0], dtype=torch.int32),
            cache_tokens=torch.tensor([0], dtype=torch.int32),
            logical_lens=torch.tensor([4], dtype=torch.int32),
        )
    plan = routing.build_packed_c8_selection(**inputs)
    expected = [[0, 130, 1, 256], [0, 1, 130, 256, 257]] if long else [[0, 2], [3, 0, 2]]
    for row, selected in enumerate(expected):
        indices = plan.attention_indices[row, 0]
        assert indices[: len(selected)].tolist() == selected, (
            "Quant SFA truncates sparse work at KV length; interleaved -1 padding loses valid tokens"
        )
        assert (indices[len(selected) :] == -1).all()
    assert not plan.faults.any()


@pytest.mark.parametrize("short", [False, True])
def test_mtp_reuse_retains_saved_extent_and_does_not_append_new_current_tokens(routing, short):
    inputs = long_inputs()
    inputs.update(
        source_ids=inputs["source_ids"][:1],
        hot_ids=inputs["hot_ids"][:1],
        query_ends=torch.tensor([1], dtype=torch.int32),
        logical_lens=torch.tensor([256], dtype=torch.int32),
    )
    if short:
        inputs.update(
            source_ids=torch.tensor([[[0, 2, 3, -1]]], dtype=torch.int32),
            hot_ids=torch.tensor([[[0, 2, 3, -1]]], dtype=torch.int32),
            seq_lens=torch.tensor([4], dtype=torch.int32),
            prefix_lens=torch.tensor([0], dtype=torch.int32),
            cache_tokens=torch.tensor([0], dtype=torch.int32),
            logical_lens=torch.tensor([3], dtype=torch.int32),
        )
    plan = routing.build_packed_c8_selection(**inputs)
    assert (plan.attention_indices[:, :, 4:] == -1).all()
    assert plan.attention_indices[0, 0, :4].tolist() == ([0, 2, -1, -1] if short else [0, 130, 1, -1])
    assert not plan.faults.any()


@pytest.mark.parametrize("accepted", [1, 2, 3, 4])
def test_short_mtp_reuse_keeps_selected_query_extent_after_rejection(routing, accepted):
    """The first PD step includes three placeholder MTP tokens to reject."""
    source = torch.full((4, 1, 32), -1, dtype=torch.int32)
    for row in range(4):
        source[row, 0, :23 + row] = torch.arange(23 + row)
    owner = SimpleNamespace(
        lim_reuse_request_count=1,
        lim_topk_src=source.clone(),
        lim_topk_dst=source.clone(),
        copy_sfa_reuse_logical_lens=torch.tensor([26], dtype=torch.int32),
        copy_sfa_reuse_cache_tokens=torch.tensor([0], dtype=torch.int32),
        copy_sfa_reuse_query_ends=torch.tensor([4], dtype=torch.int32),
    )
    compact = production_attention_method("compact_lim_topk_metadata", {})
    compact(owner, torch.tensor([accepted - 1], dtype=torch.int64))
    expected_extent = 22 + accepted
    assert owner.copy_sfa_reuse_logical_lens.tolist() == [expected_extent], (
        "Rejected MTP rows must not remain in the reused short KV extent"
    )
    plan = routing.build_packed_c8_selection(
        source_ids=owner.lim_topk_src[:1], hot_ids=owner.lim_topk_dst[:1],
        query_ends=torch.tensor([1], dtype=torch.int32),
        seq_lens=torch.tensor([expected_extent + 1], dtype=torch.int32),
        prefix_lens=torch.tensor([0], dtype=torch.int32),
        cache_tokens=owner.copy_sfa_reuse_cache_tokens,
        logical_lens=owner.copy_sfa_reuse_logical_lens,
        source_block_table=torch.tensor([[1]], dtype=torch.int32),
        hot_block_table=torch.tensor([[0]], dtype=torch.int32),
        num_source_blocks=2, num_hot_blocks=1,
    )
    assert not plan.faults.any(), "Valid rejection recovery must not trip the packed C8 guard"
    assert plan.attention_indices[0, 0, :expected_extent].tolist() == list(range(expected_extent))
    assert (plan.attention_indices[0, 0, expected_extent:] == -1).all()


@pytest.mark.parametrize("fault", ["host_page", "hot_page", "hot_slot", "source_range", "tail_overflow", "query_width"])
def test_mapping_errors_are_surfaced_instead_of_reporting_empty_attention_success(routing, fault):
    inputs = long_inputs()
    if fault == "host_page":
        inputs["source_block_table"][0, 2] = 0
    elif fault == "hot_page":
        inputs["hot_block_table"][0, 0] = 16
    elif fault == "hot_slot":
        inputs["hot_ids"][0, 0, 0] = 256
    elif fault == "source_range":
        inputs["source_ids"][0, 0, 0] = 512
    elif fault == "tail_overflow":
        inputs["logical_lens"][0] = 513
    elif fault == "query_width":
        inputs["query_ends"][0] = 3
    plan = routing.build_packed_c8_selection(**inputs)
    assert plan.faults.tolist() == [True]
    with pytest.raises(RuntimeError, match="packed C8"):
        routing.require_packed_c8_valid_mapping(plan.faults)


def test_miss_rows_use_only_lim_count_and_copy_original_packed_bytes(routing):
    layout = routing.packed.PackedC8Layout(512, 64)
    host = torch.arange(8 * 128 * 656, dtype=torch.int32).to(torch.int8).view(8, 128, 1, 656)
    hot = torch.full((16, 128, 1, 656), 27, dtype=torch.int8)
    src, dst, faults = routing.build_packed_c8_miss_rows(
        miss_source_ids=torch.tensor([[300, 400, 2**30]], dtype=torch.int32),
        miss_hot_ids=torch.tensor([[0, 1, 2**30]], dtype=torch.int32),
        miss_counts=torch.tensor([2], dtype=torch.int32),
        prefix_lens=torch.tensor([512], dtype=torch.int32),
        cache_tokens=torch.tensor([256], dtype=torch.int32),
        source_block_table=torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int32),
        hot_block_table=torch.tensor([[4, 5, 6, 7]], dtype=torch.int32),
        num_source_blocks=8,
        num_hot_blocks=16,
    )
    assert src.tolist() == [428, 528, -1] and dst.tolist() == [512, 513, -1]
    assert not faults.any()
    copies = routing.packed.PackedC8CopyWorkspace(3, torch.device("cpu"))
    copies.prepare_rows(host, hot, src, dst, layout)

    def memcpy(sources, destinations, lengths, count, device):
        for source, destination, length in zip(sources.tolist(), destinations.tolist(), lengths.tolist()):
            if length:
                ctypes.memmove(destination, source, length)

    copies.submit(memcpy)
    assert torch.equal(hot.view(-1, 656)[[512, 513]], host.view(-1, 656)[[428, 528]])
    assert (hot.view(-1, 656)[514] == 27).all()


def test_reuse_ignores_stale_miss_descriptors(routing):
    src, dst, faults = routing.build_packed_c8_miss_rows(
        miss_source_ids=torch.full((1, 3), 2**30, dtype=torch.int32),
        miss_hot_ids=torch.full((1, 3), 2**30, dtype=torch.int32),
        miss_counts=torch.tensor([2**30], dtype=torch.int32),
        prefix_lens=torch.tensor([512], dtype=torch.int32),
        cache_tokens=torch.tensor([256], dtype=torch.int32),
        source_block_table=torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int32),
        hot_block_table=torch.tensor([[4, 5, 6, 7]], dtype=torch.int32),
        num_source_blocks=8,
        num_hot_blocks=16,
        reuse=True,
    )
    assert (src == -1).all() and (dst == -1).all() and not faults.any()


def production_attention_method(name, globals_):
    path = REPO / "vllm_ascend/attention/sfa_kv_offload.py"
    cls = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef) and node.name == "AscendSFAKVOffloadImpl"
    )
    method = next((node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name), None)
    assert method is not None, f"packed C8 attention method {name} is missing"
    namespace = dict(torch=torch, **globals_)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def test_native_store_does_not_scatter_host_slot_ids_into_the_hot_arena(routing):
    layout = routing.packed.PackedC8Layout(512, 64)
    stores = []
    manager = SimpleNamespace(
        store_packed_c8_current=lambda *args, **kwargs: stores.append((args, kwargs)),
    )
    method = production_attention_method(
        "_store_parallel_kv",
        {
            "get_sparse_kv_offload_manager": lambda: manager,
            "torch_npu": SimpleNamespace(npu=SimpleNamespace(current_stream=lambda: "compute")),
        },
    )
    attention = SimpleNamespace(
        uses_packed_sfa_main_cache=True,
        sfa_c8_cache_layout=layout,
        _offload_layer_name=lambda: "layer0",
    )
    nope = torch.full((2, 1, 1, 512), 13, dtype=torch.int8)
    rope = torch.zeros((2, 1, 1, 128), dtype=torch.int8)
    scale = torch.ones((2, 1, 1, 16), dtype=torch.int8)
    slots = torch.tensor([50000, -1], dtype=torch.int64)
    metadata = SimpleNamespace(fused_copy_sfa_enabled=True, copy_sfa_device_slots=torch.tensor([1, 2]))
    result = method(attention, rope, nope, scale, None, [], (), slots, metadata, False)
    assert len(stores) == 1 and result == (rope, nope)
    assert torch.equal(stores[0][0][1], layout.pack_byte_components(nope, rope, scale))
    assert stores[0][0][2] is slots
    assert stores[0][0][3] is metadata.copy_sfa_device_slots


def test_packed_copy_attention_dispatch_never_calls_bf16_fused_kernel(routing):
    sentinel = object()
    method = production_attention_method("_copy_sfa_attention", {})
    attention = SimpleNamespace(
        uses_packed_sfa_main_cache=True,
        _packed_c8_attention=lambda *args: sentinel,
    )
    assert method(attention, None, None, None, SimpleNamespace(), None, "layer0") is sentinel


def manager_method(name, routing):
    path = DATA / "sparse_kv_offload_manager.py"
    cls = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef) and node.name == "SparseKVOffloadManager"
    )
    method = next((node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name), None)
    assert method is not None, f"packed manager method {name} is missing"
    namespace = dict(
        torch=torch,
        np=SimpleNamespace(ndarray=object),
        torch_npu=SimpleNamespace(npu=SimpleNamespace(current_stream=lambda: None)),
        offload=SimpleNamespace(sparse_copy=cpu_memcpy),
        SFA_C8_CACHE_BLOCK_SIZE=128,
        PACKED_C8_TAIL_BLOCKS=2,
        require_packed_c8_valid_mapping=routing.require_packed_c8_valid_mapping,
        build_packed_c8_miss_rows=routing.build_packed_c8_miss_rows,
        translate_paged_rows=routing.packed.translate_paged_rows,
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def cpu_memcpy(sources, destinations, lengths, count, device):
    assert device.type == "cpu"
    for source, destination, length in zip(sources[: count.item()].tolist(), destinations.tolist(), lengths.tolist()):
        if length:
            ctypes.memmove(destination, source, length)
    return 0


def manager_state(routing, rank=0, rope_dim=64):
    layout = routing.packed.PackedC8Layout(512, rope_dim)
    host = torch.zeros((8, 128, 1, layout.row_bytes), dtype=torch.int8)
    hot = torch.full((4, 512, 1, layout.row_bytes), 27, dtype=torch.int8)
    handle = routing.packed.PackedC8CacheBuffers(None, host if rank == 0 else None, hot, layout)
    return SimpleNamespace(
        tp_rank=rank,
        topk_buffer_size=256,
        packed_cache_handles={"layer0": handle},
        offload_layer_names=["layer0"],
        packed_caches_cpu=[host],
        packed_hot_caches=[hot],
        packed_fault_state=None,
        packed_writeback_workspaces=[routing.packed.PackedC8CopyWorkspace(4, torch.device("cpu"))],
        packed_copy_workspaces=[routing.packed.PackedC8CopyWorkspace(256, torch.device("cpu"))],
        _get_offload_layer_id=lambda _: 0,
    )


@pytest.mark.parametrize("rank", [0, 1])
def test_manager_current_store_writes_private_hot_rows_and_only_tp0_shared_host(routing, rank):
    state = manager_state(routing, rank)
    current = torch.arange(3 * 656, dtype=torch.int32).to(torch.int8).view(3, 656)
    method = manager_method("store_packed_c8_current", routing)
    method(state, "layer0", current, torch.tensor([130, 131, -1]), torch.tensor([3, 4, 5]), stream=None)
    assert torch.equal(state.packed_hot_caches[0].view(-1, 656)[[3, 4, 5]], current)
    assert torch.equal(
        state.packed_caches_cpu[0].view(-1, 656)[[130, 131]],
        current[:2] if rank == 0 else torch.zeros_like(current[:2]),
    )
    assert (state.packed_caches_cpu[0].view(-1, 656)[0] == 0).all()


@pytest.mark.parametrize("slot", [0, 127, 1024])
def test_manager_rejects_poisoned_host_mapping_before_any_copy(routing, slot):
    state = manager_state(routing)
    current = torch.ones((1, 656), dtype=torch.int8)
    method = manager_method("store_packed_c8_current", routing)
    with pytest.raises(RuntimeError, match="packed C8"):
        method(state, "layer0", current, torch.tensor([slot]), torch.tensor([3]), stream=None)
    assert (state.packed_hot_caches[0] == 27).all()
    assert (state.packed_caches_cpu[0] == 0).all()


@pytest.mark.parametrize("slot", [0, 127, 1024])
def test_deferred_fault_does_not_write_reserved_or_invalid_current_rows(routing, slot):
    faults = load_file(DATA / "packed_c8_faults.py", "_copy_faults_cpu")
    state = manager_state(routing)
    state.packed_fault_state = faults.PackedC8FaultState(torch.device("cpu"))
    state.packed_fault_state.begin_step()
    current = torch.full((2, 656), 11, dtype=torch.int8)
    manager_method("store_packed_c8_current", routing)(
        state, "layer0", current, torch.tensor([slot, 130]), torch.tensor([3, 4]), stream=None
    )
    host = state.packed_caches_cpu[0].view(-1, 656)
    assert (host[0:128] == 0).all(), "Delayed fault handling wrote the reserved source block"
    assert (host[130] == 11).all()
    assert (state.packed_hot_caches[0].view(-1, 656)[3] == 27).all(), "Faulted row changed hot cache"
    with pytest.raises(RuntimeError, match="packed C8"):
        state.packed_fault_state.snapshot().check()


def test_deferred_fault_does_not_restore_reserved_source_tail(routing):
    faults = load_file(DATA / "packed_c8_faults.py", "_tail_faults_cpu")
    state = manager_state(routing)
    state.packed_fault_state = faults.PackedC8FaultState(torch.device("cpu"))
    state.packed_fault_state.begin_step()
    state.packed_caches_cpu[0].fill_(11)
    metadata = SimpleNamespace(
        copy_sfa_tail_src=torch.tensor([[127, 130]]),
        copy_sfa_tail_dst=torch.tensor([[3, 4]]),
        copy_sfa_tail_lengths=torch.tensor([[1, 1]]),
    )
    manager_method("_restore_packed_c8_tails", routing)(state, metadata, stream=None)
    hot = state.packed_hot_caches[0].view(-1, 656)
    assert (hot[3] == 27).all(), "Faulted tail restoration consumed the reserved source block"
    assert (hot[4] == 11).all()
    with pytest.raises(RuntimeError, match="packed C8"):
        state.packed_fault_state.snapshot().check()


def test_manager_copies_lim_misses_for_each_layer_without_replacing_hits(routing):
    state = manager_state(routing)
    host = state.packed_caches_cpu[0].view(-1, 656)
    host[428].fill_(11)
    host[528].fill_(19)
    inputs = long_inputs()
    metadata = SimpleNamespace(
        copy_sfa_pool_entries=torch.tensor([0]),
        copy_sfa_prefix_lens=inputs["prefix_lens"],
        copy_sfa_source_block_table=inputs["source_block_table"],
        copy_sfa_hbm_block_table=inputs["hot_block_table"],
    )
    owner = SimpleNamespace(
        lim_miss_src=torch.tensor([[300, 400, -999]], dtype=torch.int32),
        lim_miss_dst=torch.tensor([[0, 1, -999]], dtype=torch.int32),
        lim_misses=torch.tensor([2], dtype=torch.int32),
    )
    manager_method("copy_packed_c8_misses", routing)(
        state,
        "layer0",
        metadata,
        owner,
        inputs["cache_tokens"],
        reuse=False,
        stream=None,
    )
    hot = state.packed_hot_caches[0].view(-1, 656)
    assert (hot[512] == 11).all() and (hot[513] == 19).all()
    assert (hot[642] == 27).all()  # a LIM hit has not been copied


def test_packed_attention_uses_native_quant_consumer_with_explicit_mask(routing):
    state = manager_state(routing)
    inputs = long_inputs()
    copies, calls = [], []
    state.copy_packed_c8_misses = lambda *args, **kwargs: copies.append((args, kwargs))
    native = SimpleNamespace(
        execute_sparse_flash_attention_process=lambda *args, **kwargs: calls.append((args, kwargs))
    )
    method = production_attention_method(
        "_packed_c8_attention",
        {
            "LIM_CACHE_BLOCK_SIZE": 128,
            "build_packed_c8_selection": routing.build_packed_c8_selection,
            "require_packed_c8_valid_mapping": routing.require_packed_c8_valid_mapping,
            "DeviceOperator": native,
            "torch_npu": SimpleNamespace(npu=SimpleNamespace(current_stream=lambda: "compute")),
        },
    )
    owner = SimpleNamespace(lim_topk_src=inputs["source_ids"], lim_topk_dst=inputs["hot_ids"])
    attention = SimpleNamespace(lim_indexer_owner=owner, skip_topk=False)
    metadata = SimpleNamespace(
        num_decode_tokens=2,
        copy_sfa_pool_entries=torch.tensor([0]),
        copy_sfa_query_ends=inputs["query_ends"],
        copy_sfa_seq_lens=inputs["seq_lens"],
        copy_sfa_prefix_lens=inputs["prefix_lens"],
        copy_sfa_cache_tokens=inputs["cache_tokens"],
        copy_sfa_logical_lens=inputs["logical_lens"],
        copy_sfa_source_block_table=inputs["source_block_table"],
        copy_sfa_hbm_block_table=inputs["hot_block_table"],
    )
    method(attention, torch.ones(2, 4, 512), torch.ones(2, 4, 64), inputs["source_ids"], metadata, state, "layer0")
    assert len(copies) == len(calls) == 1
    assert copies[0][1]["stream"] == "compute"
    args, kwargs = calls[0]
    assert kwargs["sparse_mode"] == 0
    assert args[3][0].dtype == torch.int8 and args[3][0].data_ptr() == state.packed_hot_caches[0].data_ptr()
    assert args[4][0, 0, :7].tolist() == [0, 130, 1, 256, -1, -1, -1]
    assert torch.equal(args[6], inputs["query_ends"])
    assert torch.equal(args[7], inputs["logical_lens"])
    assert torch.equal(kwargs["block_table"], inputs["hot_block_table"])


@pytest.mark.parametrize(
    "fault",
    ["query_overflow", "query_negative", "query_reverse", "key_negative", "key_overflow", "hot_page", "inactive"],
)
def test_deferred_fault_native_attention_receives_only_bounded_metadata(routing, fault):
    inputs = long_inputs()
    if fault == "query_overflow":
        inputs["query_ends"][0] = 2**30
    elif fault == "query_negative":
        inputs["query_ends"][0] = -1
    elif fault == "query_reverse":
        for name in ("query_ends", "seq_lens", "prefix_lens", "cache_tokens", "logical_lens"):
            inputs[name] = inputs[name].repeat(2)
        for name in ("source_block_table", "hot_block_table"):
            inputs[name] = inputs[name].repeat(2, 1)
        inputs["query_ends"] = torch.tensor([2, 1], dtype=torch.int32)
    elif fault == "key_negative":
        inputs["logical_lens"][0] = -1
    elif fault == "key_overflow":
        inputs["logical_lens"][0] = 2**30
    elif fault == "hot_page":
        inputs["hot_block_table"][0, 0] = -123
    else:
        inputs["logical_lens"][0] = 0
        inputs["hot_block_table"].fill_(2**30)
    state = manager_state(routing)
    faults = load_file(DATA / "packed_c8_faults.py", "_attention_faults_cpu")
    state.packed_fault_state = faults.PackedC8FaultState(torch.device("cpu"))
    state.packed_fault_state.begin_step()
    state.copy_packed_c8_misses = lambda *args, **kwargs: None
    calls = []

    def native(*args, **kwargs):
        ends, lengths, table = args[6], args[7], kwargs["block_table"]
        starts = torch.cat((ends.new_zeros(1), ends[:-1]))
        assert ((ends >= starts) & (ends <= 2)).all(), "Unsafe native query boundaries"
        assert ends[-1] == 2, "Native query boundaries do not cover the output"
        assert ((lengths >= 0) & (lengths <= table.shape[1] * 128)).all(), "Unsafe native KV lengths"
        assert ((table >= 0) & (table < state.packed_hot_caches[0].numel() // (128 * 656))).all(), (
            "Unsafe native page addresses"
        )
        assert (args[4] == -1).all(), "Rejected or inactive attention still consumes KV"
        calls.append(True)

    method = production_attention_method(
        "_packed_c8_attention",
        {
            "LIM_CACHE_BLOCK_SIZE": 128,
            "build_packed_c8_selection": routing.build_packed_c8_selection,
            "require_packed_c8_valid_mapping": routing.require_packed_c8_valid_mapping,
            "DeviceOperator": SimpleNamespace(execute_sparse_flash_attention_process=native),
            "torch_npu": SimpleNamespace(npu=SimpleNamespace(current_stream=lambda: "compute")),
        },
    )
    owner = SimpleNamespace(lim_topk_src=inputs["source_ids"], lim_topk_dst=inputs["hot_ids"])
    attention = SimpleNamespace(lim_indexer_owner=owner, skip_topk=False)
    metadata = SimpleNamespace(num_decode_tokens=2, copy_sfa_pool_entries=inputs["query_ends"])
    for name in ("query_ends", "seq_lens", "prefix_lens", "cache_tokens", "logical_lens", "source_block_table"):
        setattr(metadata, "copy_sfa_" + name, inputs[name])
    metadata.copy_sfa_hbm_block_table = inputs["hot_block_table"]
    method(attention, torch.ones(2, 4, 512), torch.ones(2, 4, 64), inputs["source_ids"], metadata, state, "layer0")
    assert calls == [True]
    if fault != "inactive":
        with pytest.raises(RuntimeError, match="packed C8"):
            state.packed_fault_state.snapshot().check()


@pytest.mark.parametrize("rope_dim", [0, 64])
def test_original_and_recycled_packed_rows_give_identical_causal_attention(routing, rope_dim):
    layout = routing.packed.PackedC8Layout(512, rope_dim)
    generator = torch.Generator().manual_seed(938)
    latent = torch.randint(-127, 128, (1024, 512), dtype=torch.int8, generator=generator)
    rope = torch.randn(1024, rope_dim, generator=generator).to(torch.bfloat16)
    scales = torch.rand(1024, 4, generator=generator) / 128
    host = layout.pack(latent, rope, scales).view(8, 128, 1, layout.row_bytes)
    hot = torch.zeros(16, 128, 1, layout.row_bytes, dtype=torch.int8)
    # First three pairs are LIM miss/hit residency, followed by tail tokens.
    source = torch.tensor([428, 130, 528, 640, 641])
    destination = torch.tensor([512, 642, 513, 768, 769])
    copies = routing.packed.PackedC8CopyWorkspace(5, torch.device("cpu"))
    copies.prepare_rows(host, hot, source, destination, layout)
    copies.submit(cpu_memcpy)
    plan = routing.build_packed_c8_selection(**long_inputs())
    routing.require_packed_c8_valid_mapping(plan.faults)
    q = torch.randn(2, 3, 512 + rope_dim, generator=generator)

    def attend(cache, ids, query):
        fields = layout.components(cache.view(-1, layout.row_bytes).index_select(0, ids))
        nope = fields[0].float() * fields[2].repeat_interleave(128, dim=-1)
        key = torch.cat((nope, fields[1].float()), dim=-1)
        probabilities = torch.softmax((query @ key.T) * (512 + rope_dim) ** -0.5, dim=-1)
        return probabilities @ nope

    # Token 513 is deliberately absent for query0, present for query1.
    for row, reference_ids in enumerate(([428, 130, 528, 640], [428, 528, 130, 640, 641])):
        actual_ids = plan.physical_hot_rows[row]
        actual_ids = actual_ids[actual_ids >= 0]
        expected = attend(host, torch.tensor(reference_ids), q[row])
        actual = attend(hot, actual_ids, q[row])
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_packed_cache_binding_does_not_access_bf16_address_arrays(routing):
    state = manager_state(routing)
    attention = SimpleNamespace(
        uses_packed_sfa_main_cache=True,
        sfa_c8_cache_layout=state.packed_cache_handles["layer0"].layout,
    )
    production_attention_method("bind_copy_sfa_kv_cache", {})(
        attention,
        state,
        "layer0",
    )
    assert attention.packed_c8_bound_handle is state.packed_cache_handles["layer0"]


def test_packed_dense_rollback_restores_partial_host_pages(routing):
    state = manager_state(routing)
    host = state.packed_caches_cpu[0].view(-1, 656)
    host[256:384].fill_(11)
    host[512:514].fill_(19)
    method = manager_method("_dense_fill_packed_c8_rows", routing)
    method(state, {2: (0, 130)}, block_size=128, block_table=torch.tensor([[2, 4]]))
    hot = state.packed_hot_caches[0].view(-1, 656)
    assert (hot[1024:1152] == 11).all()
    assert (hot[1152:1154] == 19).all()
    assert (hot[1154] == 27).all()


@pytest.mark.parametrize("rope_dim", [0, 64])
def test_packed_tail_rollback_uses_per_layer_byte_width_and_bounded_lengths(routing, rope_dim):
    state = manager_state(routing, rope_dim=rope_dim)
    row_bytes = state.packed_cache_handles["layer0"].layout.row_bytes
    host = state.packed_caches_cpu[0].view(-1, row_bytes)
    host[640:643].fill_(11)
    host[768:770].fill_(19)
    metadata = SimpleNamespace(
        copy_sfa_tail_src=torch.tensor([[640, 768]]),
        copy_sfa_tail_dst=torch.tensor([[1280, 1408]]),
        copy_sfa_tail_lengths=torch.tensor([[3, 2]], dtype=torch.int32),
    )
    manager_method("_restore_packed_c8_tails", routing)(state, metadata, stream=None)
    hot = state.packed_hot_caches[0].view(-1, row_bytes)
    assert (hot[1280:1283] == 11).all() and (hot[1408:1410] == 19).all()
    assert (hot[1283] == 27).all() and (hot[1410] == 27).all()


@pytest.mark.parametrize("fault", ["reserved", "length", "destination"])
def test_packed_tail_rollback_rejects_invalid_descriptors_before_copy(routing, fault):
    state = manager_state(routing)
    metadata = SimpleNamespace(
        copy_sfa_tail_src=torch.tensor([[640, 768]]),
        copy_sfa_tail_dst=torch.tensor([[1280, 1408]]),
        copy_sfa_tail_lengths=torch.tensor([[3, 2]], dtype=torch.int32),
    )
    if fault == "reserved":
        metadata.copy_sfa_tail_src[0, 0] = 0
    elif fault == "length":
        metadata.copy_sfa_tail_lengths[0, 0] = 129
    else:
        metadata.copy_sfa_tail_dst[0, 0] = 2047
    with pytest.raises(RuntimeError, match="packed C8"):
        manager_method("_restore_packed_c8_tails", routing)(state, metadata, stream=None)
    assert (state.packed_hot_caches[0] == 27).all()


def test_existing_rollback_entry_points_dispatch_packed_without_bf16_arrays(routing):
    state = manager_state(routing)
    calls = []
    state._dense_fill_packed_c8_rows = lambda *args, **kwargs: calls.append("dense")
    state._restore_packed_c8_tails = lambda *args, **kwargs: calls.append("tail")
    # Neither state nor metadata exposes BF16 base arrays/byte offsets.
    manager_method("dense_fill_copy_sfa_rows", routing)(
        state,
        {1: (0, 1)},
        block_size=128,
        block_table=torch.tensor([[2]]),
    )
    manager_method("restore_copy_sfa_tails", routing)(state, SimpleNamespace())
    assert calls == ["dense", "tail"]


def test_variable_request_widths_and_inactive_padding_do_not_share_routing(routing):
    inputs = long_inputs()
    inputs.update(
        source_ids=torch.cat((inputs["source_ids"], torch.tensor([[[0, 3, 1, -1]], [[9999, 9, 8, 7]]]))),
        hot_ids=torch.cat((inputs["hot_ids"], torch.tensor([[[0, 3, 1, -1]], [[9999, 9, 8, 7]]]))),
        query_ends=torch.tensor([2, 3, 4]),
        seq_lens=torch.tensor([514, 4, 1]),
        prefix_lens=torch.tensor([512, 0, 0]),
        cache_tokens=torch.tensor([256, 0, 2048]),
        logical_lens=torch.tensor([258, 4, 0]),
        source_block_table=torch.tensor([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [0, 0, 0, 0, 0]]),
        hot_block_table=torch.tensor([[4, 5, 6, 7], [8, 9, 10, 11], [999, 999, 999, 999]]),
    )
    plan = routing.build_packed_c8_selection(**inputs)
    assert not plan.faults.any()
    assert plan.physical_hot_rows[2, :4].tolist() == [1024, 1027, 1025, -1]
    assert (plan.attention_indices[3] == -1).all() and (plan.physical_hot_rows[3] == -1).all()


def test_circular_tail_uses_the_current_block_table_ring_rotation(routing):
    inputs = long_inputs()
    inputs.update(
        seq_lens=torch.tensor([642]),
        prefix_lens=torch.tensor([640]),
        source_block_table=torch.tensor([[1, 2, 3, 4, 5, 6]]),
        hot_block_table=torch.tensor([[4, 5, 7, 6]]),
    )
    plan = routing.build_packed_c8_selection(**inputs)
    assert not plan.faults.any()
    assert plan.physical_hot_rows[0, 3:5].tolist() == [896, -1]
    assert plan.physical_hot_rows[1, 3:5].tolist() == [896, 897]
