# SPDX-License-Identifier: Apache-2.0
"""CPU tensor tests for the v0.26 FSA framework port.

Load production definitions without importing torch_npu or provisioning CANN.
Device streams, MemFabric and compiled planners are simulated boundaries; real
CPU tensors verify descriptors and capture scope. This is not NPU validation.
"""

import ast
import importlib.util
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

torch = pytest.importorskip("torch")
REPO = Path(__file__).resolve().parents[3]
MANAGER_PATH = REPO / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py"


@pytest.fixture
def production():
    events = []
    stream = MagicMock(npu_stream=0)
    stream.wait_stream.side_effect = lambda other: events.append(other)
    npu_boundary = SimpleNamespace(
        npu=SimpleNamespace(current_stream=lambda: stream, stream=lambda _: nullcontext()),
        npu_scatter_nd_update_=lambda *args: events.append("native"),
    )
    namespace = {
        "torch": torch,
        "torch_npu": npu_boundary,
        "get_forward_context": lambda: SimpleNamespace(ascend_graph_capture_token=None),
        "offload": SimpleNamespace(sparse_copy=MagicMock(return_value=0)),
        "logger": MagicMock(),
        "_sparse_kv_ops": MagicMock(return_value=MagicMock()),
    }
    tree = ast.parse(MANAGER_PATH.read_text(encoding="utf-8"))
    constants = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and all(isinstance(target, ast.Name) and target.id.startswith("FSA_") for target in node.targets)
    ]
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SparseKVOffloadManager")
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *constants, cls],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(MANAGER_PATH), "exec"), namespace)
    manager = namespace["SparseKVOffloadManager"].__new__(namespace["SparseKVOffloadManager"])
    manager.use_fused_overlap = True
    manager.tp_rank = 0
    manager.tp_size = 1
    manager.fused_async_plan = False
    manager.fused_plan_stream = MagicMock(name="planner-stream")
    manager.current_kv_save_stream = MagicMock(name="writer-stream")
    manager.tp_group = MagicMock()
    manager.tp_group.broadcast.side_effect = lambda *args, **kwargs: events.append("publish")
    manager.current_kv_by_layer = {}
    manager.layer_name_to_offload_id = {"layer.0": 0, "layer.1": 1}
    manager.fused_overlap_plan_owner_layer_id = 0
    manager.fused_overlap_plan_membership_map = None
    manager.fused_plan_status_npu = torch.zeros(1, dtype=torch.int32)
    manager.fused_writeback_capture_token = None
    manager.fused_writeback_layouts = {}
    manager.fused_reuse_writeback_layout = True
    manager.max_num_tokens = 4
    manager.max_num_topk_rows = 4
    manager.token_size_bytes_k = 16
    manager.token_size_bytes_v = 4
    manager.d2h_token_indices_npu = torch.arange(4, dtype=torch.int64)
    manager.d2h_src_ptrs_npu = torch.empty(8, dtype=torch.int64)
    manager.d2h_dst_ptrs_npu = torch.empty(8, dtype=torch.int64)
    manager.d2h_lengths_npu = torch.empty(8, dtype=torch.int32)
    manager.d2h_size_npu = torch.empty(1, dtype=torch.int32)
    manager.sparse_kv_offload_config = SimpleNamespace(keep_device_kv_cache=False)
    return manager, namespace, events, stream


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("paired", [None, False, True])
def test_capture_joins_writer_and_publishes_reused_layer_before_scatter(production, rank, layer, paired):
    manager, _, events, _ = production
    manager.tp_rank, manager.tp_size = rank, 2
    manager.current_kv_by_layer[layer] = (torch.ones(4, 8), torch.ones(4, 2))
    manager.fused_plan_current_linear_slots_npu = torch.arange(4, dtype=torch.int32)
    if paired is not None:
        def scatter(*args):
            events.append("paired")
            return paired

        manager.fused_current_scatter = scatter
    manager.inject_current_kv_into_selection(
        f"layer.{layer}", 4, torch.empty(4, 8), torch.empty(4, 2), capturing=True
    )
    expected = [manager.fused_plan_stream]
    if rank == 0:
        expected.append(manager.current_kv_save_stream)
    if layer != 0:
        expected.append("publish")
    if paired is not None:
        expected.append("paired")
    if paired is not True:
        expected.extend(["native", "native"])
    assert events == expected


def test_eager_async_selection_waits_for_planner(production):
    manager, _, events, _ = production
    manager.fused_async_plan = True
    manager.current_kv_by_layer[0] = (torch.ones(4, 8), torch.ones(4, 2))
    manager.fused_plan_current_linear_slots_npu = torch.arange(4, dtype=torch.int32)
    manager.inject_current_kv_into_selection("layer.0", 4, torch.empty(4, 8), torch.empty(4, 2))
    assert events == [manager.fused_plan_stream, "native", "native"]


def _writeback(production, token, slots, key_pool, rope_pool, stream_id=0, capturing=True, layer="layer.0"):
    manager, namespace, _, stream = production
    stream.npu_stream = stream_id
    namespace["get_forward_context"] = lambda: SimpleNamespace(ascend_graph_capture_token=token)
    manager.offload_new_kv(
        layer, slots, key_pool, rope_pool, None, None,
        torch.ones(4, 8, dtype=torch.bfloat16), torch.ones(4, 2, dtype=torch.bfloat16),
        capturing=capturing,
    )
    capacity = key_pool.numel() // 8
    for row, slot in enumerate(slots.tolist()):
        valid = 0 <= slot < capacity
        assert manager.d2h_lengths_npu[row].item() == (16 if valid else 0)
        assert manager.d2h_lengths_npu[row + 4].item() == (4 if valid else 0)
        if valid:
            assert manager.d2h_dst_ptrs_npu[row].item() == key_pool[slot].data_ptr()
            assert manager.d2h_dst_ptrs_npu[row + 4].item() == rope_pool[slot].data_ptr()
    assert manager.d2h_size_npu.item() == 8


def test_layout_reuse_keeps_layer_specific_destinations(production):
    manager, _, _, _ = production
    token = object()
    slots = torch.tensor([0, 2, -1, 8], dtype=torch.int64)
    for layer in ["layer.0", "layer.1"]:
        _writeback(
            production, token, slots,
            torch.empty(8, 8, dtype=torch.bfloat16), torch.empty(8, 2, dtype=torch.bfloat16),
            layer=layer,
        )
    assert len(manager.fused_writeback_layouts) == 1


@pytest.mark.parametrize("token", [None, object()])
def test_new_capture_or_no_scope_recomputes_changed_slots(production, token):
    manager, _, _, _ = production
    slots = torch.tensor([0, 2, 4, 6], dtype=torch.int64)
    pools = (torch.empty(8, 8, dtype=torch.bfloat16), torch.empty(8, 2, dtype=torch.bfloat16))
    _writeback(production, object(), slots, *pools)
    slots.copy_(torch.tensor([1, 3, -1, 8]))
    _writeback(production, token, slots, *pools)
    assert len(manager.fused_writeback_layouts) == (0 if token is None else 1)


def test_layout_scope_separates_stream_and_capacity(production):
    manager, _, _, _ = production
    token = object()
    slots = torch.tensor([0, 2, 7, 15], dtype=torch.int64)
    for stream_id, capacity in [(0, 16), (0, 8), (1, 8)]:
        _writeback(
            production, token, slots,
            torch.empty(capacity, 8, dtype=torch.bfloat16), torch.empty(capacity, 2, dtype=torch.bfloat16),
            stream_id=stream_id,
        )
    assert len(manager.fused_writeback_layouts) == 3


def test_eager_writeback_does_not_reuse_capture_offsets(production):
    manager, _, _, _ = production
    token = object()
    slots = torch.tensor([0, 2, 4, 6], dtype=torch.int64)
    pools = (torch.empty(8, 8, dtype=torch.bfloat16), torch.empty(8, 2, dtype=torch.bfloat16))
    _writeback(production, token, slots, *pools)
    slots.copy_(torch.tensor([1, 3, -1, 8]))
    _writeback(production, token, slots, *pools, capturing=False)
    assert len(manager.fused_writeback_layouts) == 1


@pytest.mark.parametrize("enabled,rank,rows", [(False, 0, 4), (True, 0, 4), (True, 1, 4), (True, 0, 0)])
def test_descriptor_initialization_warms_before_binding(production, enabled, rank, rows):
    manager, namespace, _, _ = production
    manager.tp_rank, manager.max_num_tokens = rank, rows
    helper_name = "vllm_ascend.distributed.kv_transfer.sparse_kv_offload.writeback_descriptors"
    helper = SimpleNamespace(build_writeback_descriptors=MagicMock(), warmup_writeback_descriptors=MagicMock())
    namespace["envs"] = SimpleNamespace(VLLM_ASCEND_FSA_FUSED_WRITEBACK_DESCRIPTORS=enabled)
    with patch.dict("sys.modules", {helper_name: helper}):
        manager._initialize_fused_writeback_descriptors()
    expected = enabled and rank == 0 and rows > 0
    assert helper.warmup_writeback_descriptors.called == expected
    assert (manager.fused_writeback_descriptor_builder is helper.build_writeback_descriptors) == expected
    assert manager.fused_reuse_writeback_layout is (not expected)


@pytest.mark.parametrize(
    "rows,dtype,expected", [(4, torch.bfloat16, True), (4, torch.float16, False), (0, torch.bfloat16, False)]
)
def test_descriptor_dispatch_keeps_memfabric_copy(production, rows, dtype, expected):
    manager, namespace, _, _ = production
    manager.fused_writeback_descriptor_builder = MagicMock()
    slots = torch.tensor([0, 2, -1, 8], dtype=torch.int64)[:rows]
    manager._offload_new_kv_on_current_stream(
        slots, torch.empty(8, 8, dtype=dtype), torch.empty(8, 2, dtype=dtype), None, None,
        torch.ones(rows, 8, dtype=dtype), torch.ones(rows, 2, dtype=dtype),
    )
    assert manager.fused_writeback_descriptor_builder.called == expected
    namespace["offload"].sparse_copy.assert_called_once()


def test_bad_row_count_does_not_enqueue_copy(production):
    manager, namespace, _, _ = production
    manager.fused_writeback_descriptor_builder = MagicMock()
    with pytest.raises(ValueError, match="row counts"):
        manager._offload_new_kv_on_current_stream(
            torch.arange(4, dtype=torch.int64),
            torch.empty(8, 8, dtype=torch.bfloat16), torch.empty(8, 2, dtype=torch.bfloat16),
            None, None, torch.ones(3, 8, dtype=torch.bfloat16), torch.ones(4, 2, dtype=torch.bfloat16),
        )
    namespace["offload"].sparse_copy.assert_not_called()
    manager.fused_writeback_descriptor_builder.assert_not_called()


def test_memfabric_failure_remains_an_error(production):
    manager, namespace, _, _ = production
    manager.fused_writeback_descriptor_builder = MagicMock()
    namespace["offload"].sparse_copy.return_value = -1
    with pytest.raises(RuntimeError, match="sparse_copy failed"):
        manager._offload_new_kv_on_current_stream(
            torch.arange(4, dtype=torch.int64),
            torch.empty(8, 8, dtype=torch.bfloat16), torch.empty(8, 2, dtype=torch.bfloat16),
            None, None, torch.ones(4, 8, dtype=torch.bfloat16), torch.ones(4, 2, dtype=torch.bfloat16),
        )


def test_framework_environment_values_are_strict_binary(monkeypatch):
    path = REPO / "vllm_ascend/envs.py"
    spec = importlib.util.spec_from_file_location("fsa_port_envs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    defaults = {
        "VLLM_ASCEND_FSA_ASYNC_PLAN": True,
        "VLLM_ASCEND_FSA_REUSE_WRITEBACK_LAYOUT": True,
        "VLLM_ASCEND_FSA_FUSED_WRITEBACK_DESCRIPTORS": True,
        "VLLM_ASCEND_FSA_PAIRED_CURRENT_SCATTER": True,
        "VLLM_ASCEND_FSA_VALIDATE_DEVICE_METADATA": True,
    }
    for name, default in defaults.items():
        monkeypatch.delenv(name, raising=False)
        assert getattr(module, name) is default
        for value, expected in [("0", False), ("1", True)]:
            monkeypatch.setenv(name, value)
            assert getattr(module, name) is expected
        monkeypatch.setenv(name, "2")
        with pytest.raises(ValueError, match="must be either"):
            getattr(module, name)


@pytest.mark.parametrize("shared_storage,capturing", [(False, False), (True, False), (False, True)])
def test_reused_async_owner_plan_is_ready_before_membership_read(production, shared_storage, capturing):
    manager, namespace, events, _ = production
    manager.fused_async_plan = True
    manager.topk = 4
    manager.fused_overlap_plan_topk = 4
    manager.fused_overlap_plan_num_tokens = 2
    owner = torch.zeros((4, namespace["FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT"]), dtype=torch.int16)
    manager.fused_overlap_plan_membership_map = owner
    target = owner if shared_storage else torch.zeros_like(owner)

    def finish_plan():
        events.append("synchronize")
        owner.fill_(7)

    manager.fused_plan_stream.synchronize.side_effect = finish_plan
    manager.prepare_fused_overlap_external_plan(
        "layer.1", 2, torch.zeros((2, 4), dtype=torch.int32),
        torch.arange(2, dtype=torch.int64), torch.ones(2, dtype=torch.int32),
        torch.ones(2, dtype=torch.int32), target, capturing=capturing, skip_topk=True,
    )
    if shared_storage:
        assert events == []
    elif capturing:
        assert events == [manager.fused_plan_stream]
    else:
        assert events == ["synchronize"]
        start = namespace["FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT"] - 4
        end = namespace["FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS"]
        assert (target[:2, start:end] == 7).all()


@pytest.mark.parametrize("async_plan,capturing", [(False, False), (True, False), (False, True)])
def test_external_plan_copies_inputs_with_lifetime_and_writer_dependencies(production, async_plan, capturing):
    manager, namespace, events, _ = production
    manager.fused_async_plan = async_plan
    manager.tp_size = 2
    manager.topk, manager.topk_buffer_size, manager.max_model_len = 4, 8, 64
    manager.lru_workspace_threads = 2
    manager.lru_topk_indices_cpu = torch.zeros((4, 4), dtype=torch.int32)
    manager.lru_req_ids_cpu = torch.zeros(4, dtype=torch.int64)
    manager.lru_stable_prefix_lens_cpu = torch.zeros(4, dtype=torch.int32)
    manager.lru_visible_seq_lens_cpu = torch.zeros(4, dtype=torch.int32)
    manager.lru_physical_row_workspace = torch.zeros(12, dtype=torch.int32)
    manager.fused_plan_current_linear_slots_npu = torch.zeros(4, dtype=torch.int32)
    manager.fused_plan_metadata_npu = torch.zeros(5, dtype=torch.int32)
    for name in [
        "lru_req_ids_ptr", "lru_topk_indices_ptr", "lru_stable_prefix_lens_ptr",
        "lru_current_slots_ptr", "lru_token_mark_workspace_ptr", "lru_token_pos_workspace_ptr",
        "lru_slot_workspace_ptr", "lru_miss_position_workspace_ptr", "lru_epochs_ptr",
        "lru_physical_row_workspace_ptr", "lru_visible_seq_lens_ptr",
    ]:
        setattr(manager, name, 100)
    for name in [
        "lru_last_req_ids_ptrs", "lru_slot_to_token_ptrs", "lru_slots_ptrs",
        "lru_miss_count_ptrs", "lru_miss_tokens_ptrs", "lru_miss_slots_ptrs",
    ]:
        setattr(manager, name, [200, 201])
    membership = torch.zeros((4, namespace["FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT"]), dtype=torch.int16)
    topk = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=torch.int32)
    req_ids = torch.tensor([101, 202], dtype=torch.int64)
    prefix = torch.tensor([10, 20], dtype=torch.int32)
    visible = prefix + 1
    with patch.object(torch.Tensor, "record_stream") as lifetime:
        manager.prepare_fused_overlap_external_plan(
            "layer.0", 2, topk, req_ids, prefix, visible, membership, capturing=capturing
        )
    for actual, expected in [
        (manager.lru_topk_indices_cpu[:2], topk),
        (manager.lru_req_ids_cpu[:2], req_ids),
        (manager.lru_stable_prefix_lens_cpu[:2], prefix),
        (manager.lru_visible_seq_lens_cpu[:2], visible),
    ]:
        torch.testing.assert_close(actual, expected)
    ops = namespace["_sparse_kv_ops"].return_value
    queued = async_plan or capturing
    assert ops.sparse_kv_enqueue_lru_resident_compact_with_plan_stable_rows.call_count == int(queued)
    assert ops.sparse_kv_lru_resident_compact_with_plan_stable_rows.call_count == int(not queued)
    assert lifetime.call_count == (4 if async_plan and not capturing else 0)
    assert manager.fused_plan_stream.wait_stream.call_count == int(capturing)
    if capturing:
        manager.fused_plan_stream.wait_stream.assert_called_once_with(manager.current_kv_save_stream)
    assert events[-1] == "publish"
    assert manager.fused_overlap_plan_owner_layer_id == 0


@pytest.mark.parametrize("previous_token", [None, object()])
@pytest.mark.parametrize("failure", [False, True])
def test_capture_token_restores_previous_context_on_success_or_error(previous_token, failure):
    from contextlib import ExitStack

    path = REPO / "vllm_ascend/compilation/acl_graph.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    capture_gate = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.If) and isinstance(node.test, ast.Attribute)
        and node.test.attr == "VLLM_ASCEND_FSA_REUSE_WRITEBACK_LAYOUT"
    )
    code = compile(ast.Module(body=[capture_gate], type_ignores=[]), str(path), "exec")
    context = SimpleNamespace()
    if previous_token is not None:
        context.ascend_graph_capture_token = previous_token
    expected_exception = pytest.raises(RuntimeError, match="capture failed") if failure else nullcontext()
    with expected_exception, ExitStack() as stack:
        exec(code, {
            "stack": stack, "patch": patch, "forward_context": context,
            "ascend_envs": SimpleNamespace(VLLM_ASCEND_FSA_REUSE_WRITEBACK_LAYOUT=True),
        })
        assert context.ascend_graph_capture_token is not previous_token
        if failure:
            raise RuntimeError("capture failed")
    if previous_token is None:
        assert not hasattr(context, "ascend_graph_capture_token")
    else:
        assert context.ascend_graph_capture_token is previous_token
