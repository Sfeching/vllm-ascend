# SPDX-License-Identifier: Apache-2.0
"""Check the descriptor kernel's arithmetic with a CPU interpreter of its DSL.

This executes the production kernel body, not a second copy of its formula.
It checks addresses, bounds, masked stores and wrapper validation. It does not
compile Triton, validate NPU execution, or establish numerical SFA correctness.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
HELPER = (
    Path(__file__).resolve().parents[3]
    / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/writeback_descriptors.py"
)


class _Pointer:
    def __init__(self, tensor, indices=0):
        self.tensor = tensor
        self.indices = torch.as_tensor(indices, dtype=torch.int64)

    def __add__(self, offsets):
        return _Pointer(self.tensor, self.indices + offsets)

    def to(self, dtype):
        return torch.tensor(self.tensor.data_ptr(), dtype=dtype)


def _load(pointer, mask=True, other=0):
    mask = torch.broadcast_to(torch.as_tensor(mask), pointer.indices.shape)
    result = torch.full(pointer.indices.shape, other, dtype=pointer.tensor.dtype)
    result[mask] = pointer.tensor[pointer.indices[mask]]
    return result


def _store(pointer, values, mask=True):
    mask = torch.broadcast_to(torch.as_tensor(mask), pointer.indices.shape)
    values = torch.broadcast_to(torch.as_tensor(values), pointer.indices.shape)
    pointer.tensor[pointer.indices[mask]] = values[mask].to(pointer.tensor.dtype)


@pytest.fixture
def build():
    source = ast.parse(HELPER.read_text(encoding="utf-8"))
    functions = {
        node.name: node for node in source.body if isinstance(node, ast.FunctionDef)
    }
    kernel = functions["descriptor_kernel"]
    kernel.decorator_list = []
    tl = SimpleNamespace(
        constexpr=int,
        int64=torch.int64,
        program_id=lambda _: 0,
        arange=lambda start, stop: torch.arange(start, stop),
        load=_load,
        store=_store,
        minimum=lambda a, b: torch.minimum(torch.as_tensor(a), torch.as_tensor(b)),
        maximum=lambda a, b: torch.maximum(torch.as_tensor(a), torch.as_tensor(b)),
        where=torch.where,
    )
    namespace = {"torch": torch, "tl": tl, "_DESCRIPTOR_BLOCK_SIZE": 32, "_MAX_TOKEN_CAPACITY": 1 << 31}
    exec(compile(ast.Module(body=[kernel], type_ignores=[]), str(HELPER), "exec"), namespace)
    execute_kernel = namespace["descriptor_kernel"]

    class Launch:
        def __getitem__(self, grid):
            def execute(*args, **kwargs):
                tensors = [_Pointer(tensor) for tensor in args[:7]]
                rows, capacity, key_base, rope_base = args[7:]
                for program_id in range(grid[0]):
                    tl.program_id = lambda _, index=program_id: index
                    execute_kernel(
                        *tensors, rows, capacity,
                        torch.tensor(key_base, dtype=torch.int64), torch.tensor(rope_base, dtype=torch.int64),
                        **kwargs,
                    )
            return execute

    namespace["descriptor_kernel"] = Launch()
    namespace["triton"] = SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b)
    exec(
        compile(ast.Module(body=[functions["build_writeback_descriptors"]], type_ignores=[]), str(HELPER), "exec"),
        namespace,
    )
    return namespace["build_writeback_descriptors"]


@pytest.mark.parametrize("rows", [1, 31, 32, 33, 48])
def test_descriptor_addresses_and_masking_across_tile_boundary(build, rows):
    capacity = 200000000
    slots = torch.arange(rows, dtype=torch.int64) + 150000000
    if rows >= 2:
        slots[0], slots[1] = -1, capacity
    keys = torch.empty((rows, 8), dtype=torch.bfloat16)
    ropes = torch.empty((rows, 2), dtype=torch.bfloat16)
    sources = torch.full((2 * rows + 4,), -99, dtype=torch.int64)
    destinations = torch.full_like(sources, -99)
    lengths = torch.full((2 * rows + 4,), -99, dtype=torch.int32)
    count = torch.zeros(1, dtype=torch.int32)
    key_base, rope_base = 1 << 40, 1 << 42
    build(
        slots, keys, ropes, sources, destinations, lengths, count,
        capacity, key_base, rope_base, 16, 4,
    )
    for row, slot in enumerate(slots.tolist()):
        safe = max(0, min(slot, capacity - 1))
        valid = 0 <= slot < capacity
        assert sources[row].item() == keys.data_ptr() + row * 16
        assert sources[row + rows].item() == ropes.data_ptr() + row * 4
        assert destinations[row].item() == key_base + safe * 16
        assert destinations[row + rows].item() == rope_base + safe * 4
        assert lengths[row].item() == (16 if valid else 0)
        assert lengths[row + rows].item() == (4 if valid else 0)
    assert count.item() == 2 * rows
    assert (sources[2 * rows:] == -99).all()
    assert (destinations[2 * rows:] == -99).all()
    assert (lengths[2 * rows:] == -99).all()


@pytest.mark.parametrize("invalid", [
    "short_sources", "short_destinations", "short_lengths", "bad_count",
    "wrong_byte_stride", "wrong_slot_dtype", "wrong_keys_dtype",
    "wrong_length_dtype", "noncontiguous_keys", "wrong_rows", "capacity_overflow",
])
def test_unsupported_layout_is_rejected_before_descriptors_are_written(build, invalid):
    slots = torch.arange(4, dtype=torch.int64)
    keys = torch.empty((4, 8), dtype=torch.bfloat16)
    ropes = torch.empty((4, 2), dtype=torch.bfloat16)
    sources = torch.full((8,), -99, dtype=torch.int64)
    destinations = torch.full_like(sources, -99)
    lengths = torch.full((8,), -99, dtype=torch.int32)
    count = torch.zeros(1, dtype=torch.int32)
    capacity, key_bytes = 8, 16
    if invalid == "short_sources":
        sources = sources[:7]
    elif invalid == "short_destinations":
        destinations = destinations[:7]
    elif invalid == "short_lengths":
        lengths = lengths[:7]
    elif invalid == "bad_count":
        count = torch.zeros(2, dtype=torch.int32)
    elif invalid == "wrong_byte_stride":
        key_bytes = 8
    elif invalid == "wrong_slot_dtype":
        slots = slots.to(torch.int32)
    elif invalid == "wrong_keys_dtype":
        keys = keys.to(torch.int8)
    elif invalid == "wrong_length_dtype":
        lengths = lengths.to(torch.int64)
    elif invalid == "noncontiguous_keys":
        keys = torch.empty((4, 16), dtype=torch.bfloat16)[:, ::2]
    elif invalid == "wrong_rows":
        keys = keys[:3]
    elif invalid == "capacity_overflow":
        capacity = 1 << 31
    with pytest.raises(ValueError):
        build(slots, keys, ropes, sources, destinations, lengths, count, capacity, 1000, 2000, key_bytes, 4)
    assert (sources == -99).all()
    assert (destinations == -99).all()
    assert (lengths == -99).all()
    assert (count == 0).all()
