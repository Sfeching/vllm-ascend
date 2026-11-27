# SPDX-License-Identifier: Apache-2.0
"""Regression for a passive pool consumer alongside the sparse PD connector.

Load the real registration method without importing the NPU runtime; poison
objects prove no cache pointer, metadata or transfer thread is touched.
"""

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(
    os.environ.get(
        "ASCENDSTORE_WORKER_SOURCE",
        Path(__file__).resolve().parents[3] / "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py",
    )
)


def method(name):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KVPoolWorker")
    target = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), target],
        type_ignores=[],
    )

    def reject_state_allocation():
        raise AssertionError("unsupported direct transfer reached runtime initialization")

    scope = {
        "logger": SimpleNamespace(info=lambda *args: None, debug=lambda *args: None),
        "threading": SimpleNamespace(Event=reject_state_allocation),
    }
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), scope)
    return scope[name]


class PoisonCaches(dict):
    def items(self):
        raise AssertionError("passive consumer must not inspect raw offload buffers")


@pytest.mark.parametrize("tp_rank", range(4))
def test_passive_consumer_does_not_register_offload_or_topk_buffers(tp_rank):
    worker = SimpleNamespace(
        kv_role="kv_consumer", consumer_is_to_put=False, _extra_config={}, tp_rank=tp_rank, use_layerwise=False
    )
    method("register_kv_caches")(worker, PoisonCaches())


@pytest.mark.parametrize(
    "role,extra,put",
    [
        ("kv_producer", {}, False),
        ("kv_both", {}, False),
        ("kv_consumer", {"consumer_is_to_load": True}, False),
        ("kv_consumer", {}, True),
    ],
)
def test_transfer_enabled_roles_still_enter_real_registration(role, extra, put):
    worker = SimpleNamespace(kv_role=role, consumer_is_to_put=put, _extra_config=extra, tp_rank=0, use_layerwise=False)
    with pytest.raises(AssertionError, match="must not inspect"):
        method("register_kv_caches")(worker, PoisonCaches())


@pytest.mark.parametrize(
    "extra",
    [
        {"consumer_is_to_load": True},
        {"consumer_is_to_put": True},
        {"consumer_is_to_load": True, "consumer_is_to_put": True},
    ],
)
def test_active_sparse_consumer_rejected_before_backend_initialization(extra):
    worker = SimpleNamespace()
    config = SimpleNamespace(
        additional_config={"sparse_kv_offload_config": {"enabled": True}},
        kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"),
    )
    with pytest.raises(ValueError, match="Sparse KV offload.*direct AscendStore"):
        method("_init_kv_transfer_config")(worker, config, extra, False, None)


def test_passive_consumer_step_and_completion_need_no_registered_buffers():
    worker = SimpleNamespace(
        kv_role="kv_consumer",
        consumer_is_to_put=False,
        _extra_config={},
        tp_rank=0,
        use_layerwise=False,
        use_block_key_layerwise=False,
        kv_send_thread=None,
        kv_recv_thread=None,
    )
    method("register_kv_caches")(worker, PoisonCaches())
    metadata = SimpleNamespace(
        requests=[SimpleNamespace(req_id="pd-owned", load_spec=None)],
        preempted_req_ids=set(),
        loading_req_ids=set(),
    )
    method("start_load_kv")(worker, metadata)
    assert method("get_finished")(worker, {"pd-owned"}, metadata) == (set(), set())


def test_layerwise_consumer_retains_registration_for_layer_hooks():
    worker = SimpleNamespace(
        kv_role="kv_consumer",
        consumer_is_to_put=False,
        _extra_config={},
        tp_rank=0,
        use_layerwise=True,
    )
    with pytest.raises(AssertionError, match="must not inspect"):
        method("register_kv_caches")(worker, PoisonCaches())
