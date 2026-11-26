# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of the real config and planner initialization bodies.

Extract only the relevant definitions to avoid importing the NPU worker package.
Keep the production config decorator and Pydantic validators intact. Device
allocation is intercepted after the planner thread budget has been initialized.
These tests do not exercise the compiled planner or attention kernels.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
from pydantic import field_validator, model_validator

REPO = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO / "vllm_ascend/ascend_config.py"
MANAGER_PATH = REPO / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py"


def _definition(path, class_name, method_name=None):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    if method_name is not None:
        definition = next(
            node for node in definition.body if isinstance(node, ast.FunctionDef) and node.name == method_name
        )
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), definition],
        type_ignores=[],
    )
    return compile(ast.fix_missing_locations(module), str(path), "exec")


@pytest.fixture
def offload_config():
    spec = importlib.util.spec_from_file_location("lru_test_config_utils", REPO / "vllm_ascend/config_utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    namespace = {
        "dataclasses": dataclasses,
        "Any": Any,
        "config": module.config,
        "field_validator": field_validator,
        "model_validator": model_validator,
        "is_950": lambda: False,
        "logger": Mock(),
    }
    exec(_definition(CONFIG_PATH, "SparseKVOffloadConfig"), namespace)
    return namespace["SparseKVOffloadConfig"]


def test_default_thread_budget_keeps_legacy_eight(offload_config):
    assert offload_config().lru_max_threads == 8


@pytest.mark.parametrize("threads", [1, 2, 8, 32])
def test_configured_budget_reaches_config(offload_config, threads):
    assert offload_config(lru_max_threads=threads).lru_max_threads == threads


@pytest.mark.parametrize("invalid", [0, -1, True, False, 1.5, 2.0, "2", None])
def test_thread_budget_requires_strict_positive_integer(offload_config, invalid):
    with pytest.raises(ValueError, match="lru_max_threads must be a positive integer"):
        offload_config(lru_max_threads=invalid)


def test_additional_config_factory_preserves_budget_and_mtp_capacity(offload_config):
    vllm_config = SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=3))
    config = offload_config.from_additional_config(vllm_config, {"lru_max_threads": 2})
    assert config.lru_max_threads == 2
    assert config.topk_buffer_size == 8192


class _DeviceAllocationReached(Exception):
    pass


@pytest.mark.parametrize(
    "configured,affinity,cpu_count,expected",
    [
        (8, set(range(16)), 64, 8),
        (2, set(range(16)), 64, 2),
        (32, set(range(4)), 64, 4),
        (32, set(range(16)), 64, 16),
        (8, OSError("affinity unavailable"), 3, 3),
        (8, AttributeError("no affinity API"), 2, 2),
        (8, OSError("affinity unavailable"), None, 1),
        (8, set(), 64, 1),
    ],
)
def test_planner_budget_is_bounded_by_cpu_affinity(configured, affinity, cpu_count, expected):
    allocations = Mock(side_effect=_DeviceAllocationReached)
    namespace = {
        "os": os,
        "logger": Mock(),
        "torch": SimpleNamespace(empty=allocations, int32=object()),
    }
    exec(_definition(MANAGER_PATH, "SparseKVOffloadManager", "_init_fused_overlap_planner"), namespace)
    manager = SimpleNamespace(
        sparse_kv_offload_config=SimpleNamespace(lru_max_threads=configured),
        max_num_topk_rows=4,
        max_num_reqs=1,  # MTP can need more work rows than request rows.
        topk=2048,
    )
    observed = []
    manager._warmup_external_lru_planner_threads = lambda: observed.append(manager.lru_workspace_threads)
    affinity_mock = Mock(side_effect=affinity) if isinstance(affinity, Exception) else Mock(return_value=affinity)
    with (
        patch.object(os, "sched_getaffinity", affinity_mock, create=True),
        patch.object(os, "cpu_count", return_value=cpu_count),
        pytest.raises(_DeviceAllocationReached),
    ):
        namespace["_init_fused_overlap_planner"](manager)
    assert manager.lru_workspace_threads == expected
    assert observed == [expected]
    allocations.assert_called_once()
