"""Run actual producer chunks and completion barriers for CP1 and CP16."""

import ast
import __future__
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import threading
import unittest

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/distributed/kv_transfer/kv_p2p/sfa_pd_rd2h"


def sender_class():
    spec = importlib.util.spec_from_file_location("cp_send_actual", SOURCE / "cp_transfer.py")
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    tree = ast.parse((SOURCE / "send_thread.py").read_text())
    original = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "MembPullSendingThread")
    names = {"_process_send_task", "mark_layer_pending", "_complete_peer_read", "_signal_layer_done",
             "_record_layer_error"}
    cls = ast.ClassDef(name="ActualSender", bases=[], keywords=[],
                      body=[x for x in original.body if isinstance(x, ast.FunctionDef) and x.name in names],
                      decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    scope = {"chunk_blocks": cp.chunk_blocks, "get_external_request_id": lambda x: x,
             "make_zmq_path": lambda protocol, host, port: f"{protocol}://{host}:{port}",
             "READ_READY_BATCH": "READY",
             "logger": SimpleNamespace(debug=lambda *a: None)}
    exec(compile(module, str(SOURCE / "send_thread.py"), "exec",
                 flags=__future__.annotations.compiler_flag), scope)
    return scope["ActualSender"]


def setup(cp):
    sender = sender_class()()
    messages = {}
    paths = {f"tcp://d:{port}" for port in (1, 2)}
    sender._state = SimpleNamespace(
        producer_cp_size=cp, block_sizes=[128, 128], main_group_idx=0, indexer_group_idx=1,
        layer_metadata={"layer": SimpleNamespace(has_indexer=True)}, layer_storage_slots={77: (0,)},
    )
    sender.last_layer_idx = 77
    sender._p_save_events = {}
    sender._pending_reads_by_layer = {}
    sender._pending_read_paths_by_layer = {}
    sender._storage_read_errors = {}
    sender.storage_send_done_events = [threading.Event()]
    sender.storage_send_done_events[0].set()
    sender._mf_meta_sent_paths = paths
    sender._ensure_peer_dealer = lambda path, engine: SimpleNamespace(
        send=lambda value: messages.setdefault(path, []).append(value))
    return sender, messages


def request(cp, port=1):
    return SimpleNamespace(
        local_block_ids=[list(range(10, 17)), list(range(20, 27))],
        remote_cache_tokens=128 * cp, local_transed_tokens=128 * cp,
        local_computed_tokens=128 * cp * 3 + 73, chunk_finish=True,
        remote_host="d", remote_port=port, remote_engine_id="engine", group_member_idx=0, tp_ratio=4,
    )


class SenderLifecycleTests(unittest.TestCase):
    def test_cp1_and_cp16_chunk_keep_prefix_and_tail_and_wait_for_every_peer(self):
        for cp in (1, 16):
            with self.subTest(cp=cp):
                sender, messages = setup(cp)
                task = SimpleNamespace(layer_idx=77, layer_name="layer", wait_event=None,
                                       send_request={"a": request(cp), "b": request(cp, 2)})
                sender._process_send_task(task, SimpleNamespace(encode=lambda x: x))
                self.assertFalse(sender.storage_send_done_events[0].is_set())
                for path, batches in messages.items():
                    row = batches[0][3][0]
                    self.assertEqual(row[1:5], ([11, 12, 13], [21, 22, 23], 1, 1))
                    self.assertEqual(row[5], 128 * cp * 3 + 73)
                    self.assertEqual(batches[0][4], [row[0]])
                sender._complete_peer_read("tcp://d:1", 77)
                self.assertFalse(sender.storage_send_done_events[0].is_set())
                sender._complete_peer_read("tcp://d:1", 77)  # duplicate cannot release peer 2
                self.assertFalse(sender.storage_send_done_events[0].is_set())
                sender._complete_peer_read("tcp://d:2", 77)
                self.assertTrue(sender.storage_send_done_events[0].is_set())

    def test_read_failure_retains_error_after_storage_release(self):
        sender, messages = setup(16)
        task = SimpleNamespace(layer_idx=77, layer_name="layer", wait_event=None,
                               send_request={"a": request(16)})
        sender._process_send_task(task, SimpleNamespace(encode=lambda x: x))
        sender._complete_peer_read("tcp://d:1", 77, "SDMA failure")
        self.assertTrue(sender.storage_send_done_events[0].is_set())
        self.assertEqual(sender._storage_read_errors, {0: "SDMA failure"})

    def test_overallocated_chunk_is_rejected_before_notification(self):
        sender, messages = setup(16)
        rm = request(16)
        rm.local_computed_tokens = 128 * 16 * 8
        task = SimpleNamespace(layer_idx=77, layer_name="layer", wait_event=None, send_request={"a": rm})
        with self.assertRaises(ValueError):
            sender._process_send_task(task, SimpleNamespace(encode=lambda x: x))
        self.assertEqual(messages, {})


if __name__ == "__main__":
    unittest.main()
