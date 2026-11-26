# SPDX-License-Identifier: Apache-2.0
"""Fault retirement contract; real CPU tensors, no NPU initialization."""

import ast
import importlib.util
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
FAULTS = REPO / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/packed_c8_faults.py"
RUNNER = REPO / "vllm_ascend/worker/model_runner_v1.py"


def load_faults():
    assert FAULTS.is_file(), "Graph-safe packed C8 fault retirement is missing"
    spec = importlib.util.spec_from_file_location("_packed_faults_cpu", FAULTS)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_target_and_mtp_faults_accumulate_until_output():
    faults = load_faults()
    state = faults.PackedC8FaultState(torch.device("cpu"))
    address = state.device_fault.data_ptr()
    state.begin_step()
    state.accumulate(torch.tensor([False, True]))
    state.accumulate(torch.tensor([False]))
    receipt = state.snapshot()
    assert state.device_fault.data_ptr() == address
    with pytest.raises(RuntimeError, match="packed C8"):
        receipt.check()


def test_next_step_reset_cannot_erase_previous_failed_output():
    faults = load_faults()
    state = faults.PackedC8FaultState(torch.device("cpu"))
    state.begin_step()
    state.accumulate(torch.tensor([True]))
    previous = state.snapshot()
    state.begin_step()
    state.accumulate(torch.tensor([False]))
    current = state.snapshot()
    current.check()
    with pytest.raises(RuntimeError, match="packed C8"):
        previous.check()


def test_previous_success_cannot_be_poisoned_by_next_step():
    faults = load_faults()
    state = faults.PackedC8FaultState(torch.device("cpu"))
    state.begin_step()
    previous = state.snapshot()
    state.begin_step()
    state.accumulate(torch.tensor([True]))
    current = state.snapshot()
    previous.check()
    with pytest.raises(RuntimeError, match="packed C8"):
        current.check()


def test_tp_peer_fault_is_reduced_before_retirement():
    faults = load_faults()
    state = faults.PackedC8FaultState(torch.device("cpu"))
    state.begin_step()
    inputs = []

    def all_reduce(value):
        inputs.append(value.clone())
        return value + torch.tensor([1], dtype=torch.int32)

    receipt = state.snapshot(tp_group=SimpleNamespace(world_size=4, all_reduce=all_reduce))
    assert len(inputs) == 1 and inputs[0].tolist() == [0]
    with pytest.raises(RuntimeError, match="packed C8"):
        receipt.check()


def test_active_step_cannot_be_reset_or_snapshotted_twice():
    faults = load_faults()
    state = faults.PackedC8FaultState(torch.device("cpu"))
    with pytest.raises(RuntimeError, match="step"):
        state.snapshot()
    state.begin_step()
    with pytest.raises(RuntimeError, match="step"):
        state.begin_step()
    state.snapshot().check()
    with pytest.raises(RuntimeError, match="step"):
        state.snapshot()


def test_graph_warmup_fault_does_not_poison_first_live_step():
    faults = load_faults()
    state = faults.PackedC8FaultState(torch.device("cpu"))
    # Capture/dummy forwards need no serving output; first real step resets it.
    state.accumulate(torch.tensor([True]))
    state.begin_step()
    state.snapshot().check()


def test_receipt_waits_and_keeps_host_lease_until_copy_is_done():
    faults = load_faults()
    events = []

    class Owner:
        pass

    owner = Owner()
    reference = weakref.ref(owner)
    cpu_fault = torch.tensor([0], dtype=torch.int32)

    def complete_copy():
        assert reference() is not None
        cpu_fault.fill_(1)
        events.append("copy_complete")

    receipt = faults.PackedC8FaultReceipt(
        torch.tensor([1], dtype=torch.int32),
        owners=(owner,),
        host_fault=cpu_fault,
        ready_event=SimpleNamespace(synchronize=complete_copy),
    )
    del owner
    assert reference() is not None
    with pytest.raises(RuntimeError, match="packed C8"):
        receipt.check()
    assert events == ["copy_complete"] and reference() is None
    with pytest.raises(RuntimeError, match="packed C8"):
        receipt.check()
    assert events == ["copy_complete"], "A checked receipt must not reuse its DMA event"


def load_checked_output():
    cls = next(
        (
            node
            for node in ast.parse(RUNNER.read_text(encoding="utf-8")).body
            if isinstance(node, ast.ClassDef) and node.name == "PackedC8CheckedModelRunnerOutput"
        ),
        None,
    )
    assert cls is not None, "Async output is not fenced by the packed C8 fault receipt"
    namespace = dict(AsyncModelRunnerOutput=object)
    tree = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(tree), str(RUNNER), "exec"), namespace)
    return namespace[cls.name]


@pytest.mark.parametrize("has_fault", [False, True])
def test_async_output_rejects_before_publishing_tokens(has_fault):
    faults = load_faults()
    events = []
    output = SimpleNamespace(
        async_copy_ready_event=SimpleNamespace(synchronize=lambda: None),
        get_output=lambda: events.append("published") or "tokens",
    )
    receipt = faults.PackedC8FaultReceipt(torch.tensor([int(has_fault)], dtype=torch.int32))
    wrapped = load_checked_output()(output, receipt)
    if has_fault:
        with pytest.raises(RuntimeError, match="packed C8"):
            wrapped.get_output()
        assert events == []
    else:
        assert wrapped.get_output() == "tokens"
        assert events == ["published"]


@pytest.mark.parametrize("copy_failure", [False, True])
def test_rejected_async_output_retires_token_dma_without_parsing(copy_failure):
    faults = load_faults()
    events = []
    token_owner = torch.tensor([17])
    token_reference = weakref.ref(token_owner)

    def retire_tokens():
        assert token_reference() is not None, "Token storage released before DMA completion"
        events.append("token_dma_complete")

    def check_copy():
        events.append("fault_copy_wait")
        raise RuntimeError("fault DMA failure")

    receipt = faults.PackedC8FaultReceipt(
        torch.tensor([1], dtype=torch.int32),
        ready_event=SimpleNamespace(synchronize=check_copy) if copy_failure else None,
    )
    output = SimpleNamespace(
        _sampled_token_ids=token_owner,
        async_copy_ready_event=SimpleNamespace(synchronize=retire_tokens),
        get_output=lambda: events.append("parsed") or "tokens",
    )
    wrapped = load_checked_output()(output, receipt)
    del token_owner, output
    with pytest.raises(RuntimeError, match="fault DMA failure" if copy_failure else "packed C8"):
        wrapped.get_output()
    expected = ["fault_copy_wait", "token_dma_complete"] if copy_failure else ["token_dma_complete"]
    assert events == expected
    del wrapped
    assert token_reference() is None


@pytest.mark.parametrize("fault_copy_failure", [False, True])
def test_rejected_receipt_retires_separate_draft_dma_before_releasing_lease(fault_copy_failure):
    faults = load_faults()
    events = []

    class DraftOwner:
        pass

    owner = DraftOwner()
    reference = weakref.ref(owner)

    def finish_draft():
        assert reference() is not None, "Draft source storage released before its copy completed"
        events.append("draft_complete")

    def finish_fault():
        events.append("fault_wait")
        if fault_copy_failure:
            raise RuntimeError("fault copy failed")

    receipt = faults.PackedC8FaultReceipt(
        torch.tensor([1], dtype=torch.int32),
        owners=(owner,),
        ready_event=SimpleNamespace(synchronize=finish_fault),
    )
    # Set the contract explicitly so the old implementation fails by behavior.
    receipt.rejection_ready_events = (SimpleNamespace(synchronize=finish_draft),)
    del owner
    with pytest.raises(RuntimeError, match="fault copy failed" if fault_copy_failure else "packed C8"):
        receipt.check()
    assert events == ["fault_wait", "draft_complete"]
    if not fault_copy_failure:
        assert reference() is None
        with pytest.raises(RuntimeError, match="packed C8"):
            receipt.check()
        assert events == ["fault_wait", "draft_complete"], "Draft DMA event must retire only once"


def test_accepted_receipt_does_not_block_on_draft_dma():
    faults = load_faults()
    receipt = faults.PackedC8FaultReceipt(torch.tensor([0], dtype=torch.int32))
    receipt.rejection_ready_events = (
        SimpleNamespace(synchronize=lambda: pytest.fail("Successful output unnecessarily waited on draft DMA")),
    )
    receipt.check()


def test_runner_snapshot_binds_independent_draft_event_and_storage():
    faults = load_faults()
    cls = next(node for node in ast.parse(RUNNER.read_text(encoding="utf-8")).body
               if isinstance(node, ast.ClassDef) and node.name == "NPUModelRunner")
    method = next(node for node in cls.body
                  if isinstance(node, ast.FunctionDef) and node.name == "_snapshot_packed_c8_faults")
    tree = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method,
    ], type_ignores=[])
    namespace = {}
    exec(compile(ast.fix_missing_locations(tree), str(RUNNER), "exec"), namespace)
    state = faults.PackedC8FaultState(torch.device("cpu"))
    state.begin_step()
    state.accumulate(torch.tensor([True]))
    draft = torch.tensor([[13, 14, 15]])
    events = []
    draft_event = SimpleNamespace(synchronize=lambda: events.append("draft_complete"))
    manager = SimpleNamespace(
        packed_fault_state=state, tp_group=None, packed_cache_handles={}, packed_caches_cpu=[],
    )
    runner = SimpleNamespace(
        sparse_kv_offload_manager=manager, use_async_scheduling=False,
        _draft_token_ids=draft, draft_token_ids_cpu=torch.empty_like(draft),
        _packed_c8_draft_copy_event=draft_event,
    )
    receipt = namespace[method.name](runner)
    assert any(owner is draft for owner in receipt.owners)
    assert receipt.rejection_ready_events == (draft_event,)
    assert runner._packed_c8_draft_copy_event is None
    runner._packed_c8_draft_copy_event = SimpleNamespace(
        synchronize=lambda: pytest.fail("Previous output waited on the next step's draft event"),
    )
    with pytest.raises(RuntimeError, match="packed C8"):
        receipt.check()
    assert events == ["draft_complete"]


def test_runner_begins_before_metadata_and_snapshots_after_draft():
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NPUModelRunner")
    methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}

    def calls(name, attr):
        return [
            node.lineno
            for node in ast.walk(methods[name])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == attr
        ]

    begin = calls("execute_model", "begin_step")
    prepare = calls("execute_model", "_prepare_inputs")
    assert begin and begin[0] < prepare[0], "Tail restore faults need the live step before metadata preparation"
    finish = calls("sample_tokens", "_snapshot_packed_c8_faults")
    draft = calls("sample_tokens", "propose_draft_token_ids")
    assert finish and finish[0] > max(draft), "MTP faults must be included before publishing either token output"
    assert calls("take_draft_token_ids", "_check_packed_c8_draft_faults"), "Draft tokens can bypass the output fence"
