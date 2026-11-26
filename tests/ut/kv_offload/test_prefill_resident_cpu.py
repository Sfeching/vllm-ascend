# SPDX-License-Identifier: Apache-2.0
"""Resident P ownership tests; execute production methods without CANN."""

import ast
import importlib.util
import logging
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]
PD = REPO / "vllm_ascend/distributed/kv_transfer/kv_p2p/sfa_pd_rd2h"


@pytest.fixture
def modes():
    path = PD / "cache_mode.py"
    assert path.exists(), "Explicit resident producer mode is missing"
    spec = importlib.util.spec_from_file_location("resident_modes", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def production_class(filename, classname, methods, **namespace):
    path = PD / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == classname)
    selected = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    assert {n.name for n in selected} == set(methods), "Required production lifecycle method is missing"
    minimal = ast.ClassDef(name=classname, bases=[], keywords=[], body=selected, decorator_list=[])
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), minimal],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[classname]


def test_mode_is_explicit_and_legacy_default_is_preserved(modes):
    for role in ("kv_producer", "kv_consumer"):
        assert modes.resolve_producer_kv_cache_mode(role, {}) == "auto"
        assert modes.resolve_producer_kv_cache_mode(role, None) == "auto"
    assert modes.resolve_producer_kv_cache_mode("kv_producer", {"producer_kv_cache_mode": "resident"}) == "resident"


@pytest.mark.parametrize("role,value", [("kv_consumer", "resident"), ("kv_both", "resident"),
                                      ("kv_producer", "resdient"), ("kv_producer", None)])
def test_invalid_or_consumer_resident_mode_fails(modes, role, value):
    with pytest.raises(ValueError):
        modes.resolve_producer_kv_cache_mode(role, {"producer_kv_cache_mode": value})


def test_disjoint_views_with_adjacent_boundaries_are_resident(modes):
    modes.validate_resident_kv_regions([("layer1.k", 300, 100), ("layer0.k", 100, 100),
                                       ("layer0.v", 200, 100), ("layer1.indexer", 400, 8)])


@pytest.mark.parametrize("regions", [
    [("layer0.k", 100, 100), ("layer1.k", 100, 100)],
    [("layer0.k", 100, 100), ("layer1.indexer", 199, 1)],
    [("layer0.k", 100, 100), ("layer0.v", 120, 10)],
    [("bad", 0, 10)], [("bad", 100, 0)], [],
])
def test_aliases_and_invalid_regions_fail_closed(modes, regions):
    with pytest.raises(ValueError):
        modes.validate_resident_kv_regions(regions)


class Sender:
    def __init__(self, count):
        self.events = [threading.Event() for _ in range(count)]
        self.errors = {}
        self.alive = True
        self.startup_error = None
        self.entered_wait = threading.Event()

    def get_storage_send_event(self, slot):
        self.entered_wait.set()
        return self.events[slot]

    def get_storage_error(self, slot):
        return self.errors.get(slot)

    def is_alive(self):
        return self.alive


def worker(mode="resident", start=0):
    cls = production_class("worker.py", "SFAPDRD2HProducerWorker",
                           ("wait_for_save", "wait_for_layer_send", "_wait_for_pd_read_completion"),
                           logger=logging.getLogger(__name__), PD_READ_WAIT_LOG_INTERVAL_SECONDS=0.01)
    result = cls()
    result.producer_kv_cache_mode = mode
    result.layer_storage_slots = {start: (0, 1), start + 1: (2,)}
    result.kv_send_layer_thread = Sender(3)
    return result


@pytest.mark.parametrize("stage_start", [0, 42])
def test_both_pp_stages_hold_source_until_all_pd_components_complete(stage_start):
    instance = worker(start=stage_start)
    sender = instance.kv_send_layer_thread
    finished = threading.Event()
    errors = []

    def wait():
        try:
            instance.wait_for_save()
        except Exception as error:
            errors.append(error)
        finally:
            finished.set()

    thread = threading.Thread(target=wait, daemon=True)
    thread.start()
    try:
        assert sender.entered_wait.wait(1)
        assert not finished.wait(0.03), "P released KV before READ_DONE"
        sender.events[0].set()
        sender.events[1].set()
        assert not finished.wait(0.03), "P released KV while another layer was still being read"
        sender.events[2].set()
        assert finished.wait(1)
        assert not errors
    finally:
        for event in sender.events:
            event.set()
        thread.join(timeout=1)


def test_read_failed_is_propagated_instead_of_releasing_source():
    instance = worker()
    instance.kv_send_layer_thread.errors[0] = "READ_FAILED: SDMA failure"
    instance.kv_send_layer_thread.events[0].set()
    with pytest.raises(RuntimeError, match="READ_FAILED"):
        instance.wait_for_save()


def test_sender_death_is_not_an_infinite_wait():
    instance = worker()
    instance.kv_send_layer_thread.alive = False
    with pytest.raises(RuntimeError, match="send thread stopped"):
        instance.wait_for_save()


def test_legacy_store_mode_keeps_its_existing_completion_path():
    instance = worker(mode="auto")
    instance.wait_for_save()
    assert not instance.kv_send_layer_thread.entered_wait.is_set()


def test_profile_before_registration_has_no_source_to_wait_for():
    instance = worker()
    instance.layer_storage_slots = {}
    instance.kv_send_layer_thread = None
    instance.wait_for_save()


def test_registered_resident_source_requires_a_sender():
    instance = worker()
    instance.kv_send_layer_thread = None
    with pytest.raises(RuntimeError, match="send thread"):
        instance.wait_for_save()


@pytest.mark.parametrize("consumer,mode,expected", [
    (True, "auto", 1), (False, "resident", 1), (False, "auto", 0),
])
def test_connector_dispatches_resident_completion(consumer, mode, expected):
    cls = production_class("connector.py", "SfaRemoteD2HConnector", ("wait_for_save",))
    instance = cls()
    instance.is_consumer = consumer
    instance.producer_kv_cache_mode = mode
    calls = []
    instance.connector_worker = SimpleNamespace(wait_for_save=lambda: calls.append(True))
    instance.wait_for_save()
    assert len(calls) == expected


@pytest.mark.parametrize("aliased", [False, True])
def test_worker_registration_validates_real_component_views_before_memfabric(modes, aliased):
    torch = pytest.importorskip("torch")

    class ValidationReached(Exception):
        pass

    class ConfigBoundary:
        @property
        def kv_cache_groups(self):
            raise ValidationReached

    cls = production_class(
        "worker.py", "SFAPDRD2HProducerWorker", ("register_kv_caches",),
        BACKEND_MEMFABRIC="memfabric", validate_resident_kv_regions=modes.validate_resident_kv_regions,
    )
    instance = cls()
    instance._backend = "memfabric"
    instance.producer_kv_cache_mode = "resident"
    instance.kv_cache_config = ConfigBoundary()
    backing = torch.zeros(64, dtype=torch.bfloat16)
    caches = {"model.layers.0": (backing[:16], backing[16:32]),
              "model.layers.1": (backing[8:24] if aliased else backing[32:48], backing[48:])}
    with pytest.raises(ValueError if aliased else ValidationReached):
        instance.register_kv_caches(caches)


def test_decode_completion_requires_both_pp_stages_and_all_four_tp_contributors():
    cls = production_class(
        "read_thread.py", "MembPullReadThread", ("_record_chunk_done",),
        logger=logging.getLogger(__name__),
    )
    reader = cls()
    reader._done_requests = set()
    reader._failed_requests = set()
    reader._done_contributors = {}
    reader._expected_ratio = {}
    reader._lock = threading.Lock()
    # TP16 / TP4 = four P contributors per D rank, across two PP stages.
    for contributor in range(7):
        reader._record_chunk_done(["request"], contributor, 8)
        assert not reader._done_requests
    reader._record_chunk_done(["request"], 6, 8)
    assert not reader._done_requests
    reader._record_chunk_done(["request"], 7, 8)
    assert reader._done_requests == {"request"}
