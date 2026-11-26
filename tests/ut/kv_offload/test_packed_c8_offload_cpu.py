# SPDX-License-Identifier: Apache-2.0
"""Byte-exact CPU tests for the packed C8 offload data plane.

No torch_npu/vLLM imports. CPU memcpy exercises production copy descriptors,
not a simulated attention kernel. These tests do not validate NPU execution.
"""

import ast
import ctypes
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
PATH = (
    Path(__file__).resolve().parents[3]
    / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/packed_c8.py"
)


def production():
    assert PATH.is_file(), "packed C8 offload data plane is not implemented"
    spec = importlib.util.spec_from_file_location("_packed_c8_cpu", PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def components(rows=4, rope_dim=64):
    nope = torch.arange(rows * 512, dtype=torch.int32).reshape(rows, 512).to(torch.int8)
    rope = torch.linspace(-2, 2, rows * rope_dim).to(torch.bfloat16).reshape(rows, rope_dim)
    scale = torch.linspace(0.125, 2, rows * 4).reshape(rows, 4)
    return nope, rope, scale


def cpu_memcpy(src, dst, lengths, count, device):
    assert device == torch.device("cpu")
    for s, d, length in zip(src[: count.item()].tolist(), dst.tolist(), lengths.tolist()):
        if length:
            ctypes.memmove(d, s, length)
    return 0


def workspace(module, capacity=8):
    return module.PackedC8CopyWorkspace(capacity, torch.device("cpu"))


def test_packed_components_have_native_quant_kernel_byte_order():
    module = production()
    layout = module.PackedC8Layout(512, 64)
    nope, rope, scale = components()
    packed = layout.pack(nope, rope, scale)
    assert layout.row_bytes == 656
    assert packed.dtype == torch.int8 and packed.is_contiguous()
    assert packed.shape == (4, 656)
    torch.testing.assert_close(packed[:, :512], nope, rtol=0, atol=0)
    torch.testing.assert_close(packed[:, 512:640], rope.view(torch.int8), rtol=0, atol=0)
    torch.testing.assert_close(packed[:, 640:], scale.view(torch.int8), rtol=0, atol=0)


@pytest.mark.parametrize("rope_dim", [0, 64, 128])
def test_pack_unpack_preserves_all_field_bits_including_scale_nan_and_signed_zero(rope_dim):
    module = production()
    layout = module.PackedC8Layout(512, rope_dim)
    nope, rope, scale = components(rope_dim=rope_dim)
    # Inspect bit patterns rather than float equality: NaN and -0 must survive.
    scale.view(torch.int32)[0] = torch.tensor([0, -(1 << 31), 0x7FC01234, 0x7F800000])
    packed = layout.pack(nope, rope, scale)
    unpacked = layout.components(packed)
    for actual, expected in zip(unpacked, (nope, rope, scale)):
        assert torch.equal(actual.contiguous().view(torch.int8), expected.view(torch.int8))
    # Field views must refer to the packed backing, not new allocations.
    unpacked[0][2, 10] = 77
    assert packed[2, 10].item() == 77


@pytest.mark.parametrize(
    "dims", [(0, 64, 128), (511, 64, 128), (512, -1, 128), (512, 3, 128), (512, 64, 0),
             (True, 64, 128), (512.0, 64, 128)]
)
def test_invalid_or_unaligned_layout_is_rejected(dims):
    module = production()
    with pytest.raises(ValueError):
        module.PackedC8Layout(*dims)


@pytest.mark.parametrize("field", [0, 1, 2])
def test_pack_rejects_wrong_field_dtype(field):
    module = production()
    fields = list(components())
    fields[field] = fields[field].to(torch.float16)
    with pytest.raises(ValueError, match="dtype"):
        module.PackedC8Layout(512, 64).pack(*fields)


def test_pack_accepts_native_four_dimensional_components_and_byte_views():
    module = production()
    layout = module.PackedC8Layout(512, 64)
    fields = components()
    native = [field.reshape(4, 1, 1, -1) for field in fields]
    native_bytes = [field.contiguous().view(torch.int8) for field in native]
    packed = layout.pack_byte_components(*native_bytes)
    assert torch.equal(packed, layout.pack(*fields))


def test_pack_rejects_mismatched_token_rows():
    module = production()
    nope, rope, scale = components()
    with pytest.raises(ValueError, match="row"):
        module.PackedC8Layout(512, 64).pack(nope, rope[:3], scale)


def test_packed_page_view_cannot_reinterpret_bf16_or_truncated_bytes():
    module = production()
    layout = module.PackedC8Layout(512, 64)
    for raw in [torch.empty(128 * 656, dtype=torch.bfloat16), torch.empty(128 * 656 - 1, dtype=torch.int8)]:
        with pytest.raises(ValueError):
            layout.page_view(raw, 1, 128)


def test_packed_page_and_hot_arena_views_share_raw_storage():
    module = production()
    layout = module.PackedC8Layout(512, 64)
    raw = torch.empty(2 * 128 * 656, dtype=torch.int8)
    pages = layout.page_view(raw, 2, 128)
    assert pages.shape == (2, 128, 1, 656)
    assert pages.data_ptr() == raw.data_ptr()
    assert pages[1, 3, 0].data_ptr() - raw.data_ptr() == (128 + 3) * 656


def test_current_token_writeback_and_selected_hot_rows_are_byte_exact():
    module = production()
    layout = module.PackedC8Layout(512, 64)
    current = layout.pack(*components())
    host = torch.full((2, 128, 1, 656), 21, dtype=torch.int8)
    hot = torch.full((1, 256, 1, 656), 35, dtype=torch.int8)
    copies = workspace(module)
    host_rows, hot_rows = host.view(-1, 656), hot.view(-1, 656)
    copies.prepare_writeback(current, torch.tensor([3, 127, 128, 255]), host, layout)
    copies.submit(cpu_memcpy)
    copies.prepare_rows(host, hot, torch.tensor([255, 3, 128, 127]), torch.tensor([5, 0, 200, 128]), layout)
    copies.submit(cpu_memcpy)
    assert torch.equal(host_rows[[3, 127, 128, 255]], current)
    assert torch.equal(hot_rows[[5, 0, 200, 128]], current[[3, 0, 2, 1]])
    assert torch.equal(host_rows[2], torch.full((656,), 21, dtype=torch.int8))
    assert torch.equal(hot_rows[1], torch.full((656,), 35, dtype=torch.int8))


@pytest.mark.parametrize("invalid_src,invalid_dst", [(-1, 0), (3, 0), (0, -1), (0, 2), (2**62, 0)])
def test_invalid_slots_emit_safe_addresses_and_zero_lengths(invalid_src, invalid_dst):
    module = production()
    layout = module.PackedC8Layout(512, 64)
    source = layout.pack(*components(3))
    dest = torch.zeros(2, 656, dtype=torch.int8)
    copies = workspace(module)
    copies.prepare_rows(
        source, dest, torch.tensor([invalid_src, 1]), torch.tensor([invalid_dst, 1]), layout
    )
    assert copies.lengths[0].item() == 0
    assert source.data_ptr() <= copies.sources[0].item() < source.data_ptr() + source.numel()
    assert dest.data_ptr() <= copies.destinations[0].item() < dest.data_ptr() + dest.numel()
    copies.submit(cpu_memcpy)
    assert torch.equal(dest[0], torch.zeros(656, dtype=torch.int8))
    assert torch.equal(dest[1], source[1])


def test_descriptor_buffers_remain_at_same_addresses_for_replay_and_shorter_batch():
    module = production()
    layout = module.PackedC8Layout(512, 64)
    current, host = layout.pack(*components()), torch.zeros(8, 656, dtype=torch.int8)
    copies = workspace(module)
    addresses = [tensor.data_ptr() for tensor in (copies.sources, copies.destinations, copies.lengths, copies.count)]
    for slots in [torch.tensor([0, 1, -1, 6]), torch.tensor([7, 2]), torch.tensor([], dtype=torch.int64)]:
        copies.prepare_writeback(current[: slots.numel()], slots, host, layout)
        copies.submit(cpu_memcpy)
        assert addresses == [
            tensor.data_ptr() for tensor in (copies.sources, copies.destinations, copies.lengths, copies.count)
        ]
        assert copies.count.item() == slots.numel()
        assert copies.lengths[slots.numel():].eq(0).all().item()


@pytest.mark.parametrize("bad_ids", [torch.tensor([0.0, 1.0]), torch.tensor([True, False])])
def test_row_ids_do_not_silently_cast_invalid_types(bad_ids):
    module = production()
    layout = module.PackedC8Layout(512, 64)
    copies = workspace(module)
    current = layout.pack(*components(2))
    with pytest.raises(ValueError, match="int32 or int64"):
        copies.prepare_writeback(current, bad_ids, torch.zeros(8, 656, dtype=torch.int8), layout)


def test_capacity_and_row_count_are_checked_before_copy():
    module = production()
    layout = module.PackedC8Layout(512, 64)
    copies = workspace(module, capacity=2)
    current = layout.pack(*components())
    dest = torch.zeros(8, 656, dtype=torch.int8)
    with pytest.raises(ValueError, match="capacity"):
        copies.prepare_writeback(current, torch.arange(4), dest, layout)
    with pytest.raises(ValueError, match="row"):
        copies.prepare_writeback(current[:2], torch.arange(1), dest, layout)


def test_noncontiguous_packed_storage_is_rejected_before_address_arithmetic():
    module = production()
    layout = module.PackedC8Layout(512, 64)
    copies = workspace(module)
    source = torch.empty(4, 1312, dtype=torch.int8)[:, ::2]
    with pytest.raises(ValueError, match="contiguous"):
        copies.prepare_writeback(source, torch.arange(4), torch.zeros(8, 656, dtype=torch.int8), layout)


def test_failed_prepare_disarms_old_descriptors_and_failed_copy_propagates():
    module = production()
    layout = module.PackedC8Layout(512, 64)
    copies = workspace(module)
    source, dest = layout.pack(*components()), torch.zeros(8, 656, dtype=torch.int8)
    copies.prepare_writeback(source, torch.arange(4), dest, layout)
    with pytest.raises(ValueError):
        copies.prepare_writeback(source, torch.arange(3), dest, layout)
    with pytest.raises(RuntimeError, match="prepared"):
        copies.submit(cpu_memcpy)
    copies.prepare_writeback(source, torch.arange(4), dest, layout)
    with pytest.raises(RuntimeError, match="17"):
        copies.submit(lambda *args: 17)
    with pytest.raises(RuntimeError, match="prepared"):
        copies.submit(cpu_memcpy)


def test_source_and_destination_owners_are_retained_until_submission():
    module = production()
    layout = module.PackedC8Layout(512, 64)
    copies = workspace(module)
    source, dest = layout.pack(*components()), torch.zeros(8, 656, dtype=torch.int8)
    slots = torch.arange(4)
    copies.prepare_writeback(source, slots, dest, layout)
    assert any(owner is source for owner in copies.owners)
    assert any(owner is dest for owner in copies.owners)
    assert any(owner is slots for owner in copies.owners)
    copies.submit(cpu_memcpy)
    assert torch.equal(dest[:4], source)


def translate(module, *args, **kwargs):
    assert hasattr(module, "translate_paged_rows"), "packed C8 page translation is not implemented"
    return module.translate_paged_rows(*args, **kwargs)


def test_page_translation_handles_partial_prefix_padding_and_null_block_fault():
    module = production()
    table = torch.tensor([[2, 1, 3], [4, 0, 5]], dtype=torch.int32)
    logical = torch.tensor([[0, 127, 128, 255, 256, 384, -1], [0, 127, 128, 129, -1, 0, -1]])
    rows, faults = translate(module, logical, table, torch.tensor([257, 129]), 128, 6)
    assert rows.tolist() == [[256, 383, 128, 255, 384, -1, -1], [512, 639, -1, -1, -1, 512, -1]]
    assert faults.tolist() == [[False] * 7, [False, False, True, False, False, False, False]]


@pytest.mark.parametrize("bad_block", [-1, 6, 2**62])
def test_poisoned_page_ids_are_reported_without_emitting_overflowed_token_address(bad_block):
    module = production()
    rows, faults = translate(
        module, torch.tensor([[127]]), torch.tensor([[bad_block]]), torch.tensor([128]), 128, 6
    )
    assert rows.item() == -1 and faults.item()


@pytest.mark.parametrize("bad_limit", [-1, 129, 2**62])
def test_invalid_prefix_capacity_is_reported_before_copy(bad_limit):
    module = production()
    rows, faults = translate(
        module, torch.tensor([[0]]), torch.tensor([[1]]), torch.tensor([bad_limit]), 128, 3
    )
    assert rows.item() == -1 and faults.item()


def test_hot_page_zero_is_valid_only_when_explicitly_allowed():
    module = production()
    args = (torch.tensor([[0, 127]]), torch.tensor([[0]]), torch.tensor([128]), 128, 3)
    rows, faults = translate(module, *args, allow_block_zero=True)
    assert rows.tolist() == [[0, 127]] and not faults.any().item()
    _, faults = translate(module, *args)
    assert faults.all().item()


def test_mutated_page_table_and_lengths_are_read_on_each_execution():
    module = production()
    table, logical, lengths = torch.tensor([[1, 2]]), torch.tensor([[127, 128]]), torch.tensor([129])
    first, _ = translate(module, logical, table, lengths, 128, 4)
    table[0] = torch.tensor([3, 1])
    lengths[0] = 128
    replay, faults = translate(module, logical, table, lengths, 128, 4)
    assert first.tolist() == [[255, 256]]
    assert replay.tolist() == [[511, -1]] and not faults.any().item()


@pytest.mark.parametrize("bad_input", ["float_ids", "float_table", "float_lengths", "wrong_rows", "zero_columns"])
def test_page_translation_checks_metadata_type_and_geometry(bad_input):
    module = production()
    ids, table, lens = torch.tensor([[0, 1]]), torch.tensor([[1]]), torch.tensor([2])
    if bad_input == "float_ids":
        ids = ids.float()
    elif bad_input == "float_table":
        table = table.float()
    elif bad_input == "float_lengths":
        lens = lens.float()
    elif bad_input == "wrong_rows":
        table = table.expand(2, 1)
    else:
        table = torch.empty(1, 0, dtype=torch.int32)
    assert hasattr(module, "translate_paged_rows"), "packed C8 page translation is not implemented"
    with pytest.raises(ValueError):
        module.translate_paged_rows(ids, table, lens, 128, 3)


def _cpu_attention(layout, cache, physical_ids, query, query_rope):
    nope, rope, scale = layout.components(cache)
    latent = nope[physical_ids].float().reshape(-1, 4, 128) * scale[physical_ids, :, None]
    latent = latent.reshape(-1, 512)
    logits = (latent @ query + rope[physical_ids].float() @ query_rope) / (576**0.5)
    return logits.softmax(0) @ latent


def test_paged_to_hot_copy_preserves_c8_attention_reference_with_duplicate_selection_and_partial_block():
    module = production()
    layout = module.PackedC8Layout(512, 64)
    host = torch.zeros(4, 128, 1, 656, dtype=torch.int8)
    # Physical pages differ from the logical page order.
    history = layout.pack(*components(129))
    host.view(-1, 656)[256:384] = history[:128]
    host.view(-1, 656)[128] = history[128]
    logical = torch.tensor([[128, 0, 127, 128, 64, -1, 129]])
    physical, faults = translate(
        module, logical, torch.tensor([[2, 1]]), torch.tensor([129]), 128, 4
    )
    assert not faults.any().item()
    hot = torch.full((1, 128, 1, 656), 91, dtype=torch.int8)
    dst = torch.tensor([5, 8, 9, 5, 3, -1, -1])
    copies = workspace(module)
    copies.prepare_rows(host, hot, physical.flatten(), dst, layout)
    copies.submit(cpu_memcpy)
    generator = torch.Generator().manual_seed(203)
    query, query_rope = torch.randn(512, generator=generator), torch.randn(64, generator=generator)
    keep = physical.flatten() >= 0
    resident_output = _cpu_attention(layout, host, physical.flatten()[keep], query, query_rope)
    hot_output = _cpu_attention(layout, hot, dst[keep], query, query_rope)
    torch.testing.assert_close(hot_output, resident_output, rtol=0, atol=0)


@pytest.mark.parametrize("rope_dim", [0, 64, 128])
def test_resident_sfa_writer_uses_same_validated_packed_c8_layout(rope_dim):
    module = production()
    layout = module.PackedC8Layout(512, rope_dim)
    sfa_path = PATH.parents[3] / "attention/sfa_v1.py"
    tree = ast.parse(sfa_path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendSFAImpl")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_store_parallel_kv")
    namespace = {
        "torch": torch, "PackedC8Layout": module.PackedC8Layout,
        # A real scatter into CPU tensors, while loading only the writer body.
        "DeviceOperator": SimpleNamespace(
            scatter_cache=lambda cache, slots, values: cache.index_copy_(0, slots[:, 0], values)
        ),
    }
    code = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(code), str(sfa_path), "exec"), namespace)
    recorder = SimpleNamespace(calls=0)

    class RecordingLayout:
        def pack_byte_components(self, *args):
            recorder.calls += 1
            return layout.pack_byte_components(*args)

    impl = SimpleNamespace(
        uses_packed_sfa_main_cache=True, enable_sparse_sfa_c8=True, kv_lora_rank=512, qk_rope_head_dim=rope_dim,
        sfa_qsfa_tile_size=128, sfa_qsfa_packed_kv_head_dim=layout.row_bytes, sfa_c8_cache_layout=RecordingLayout(),
    )
    nope, rope, scales = components(rope_dim=rope_dim)
    cache = torch.zeros(8, layout.row_bytes, dtype=torch.int8)
    namespace["_store_parallel_kv"](
        impl, rope.view(torch.int8), nope, scales.view(torch.int8), None, [],
        (cache,), torch.tensor([1, 3, 5, 7]), None, False,
    )
    assert recorder.calls == 1, "resident SFA still packs C8 independently of the offload byte contract"
    assert torch.equal(cache[[1, 3, 5, 7]], layout.pack(nope, rope, scales))


def allocate(module, **kwargs):
    assert hasattr(module, "allocate_packed_c8_buffers"), "packed C8 host/hot allocation is not implemented"
    host_calls, device_calls = [], []

    def host_allocator(size):
        host_calls.append(size)
        alignment = 2 * 1024 * 1024
        raw = torch.empty(size + alignment, dtype=torch.int8)
        offset = (-raw.data_ptr()) % alignment
        return raw[offset: offset + size]

    def device_allocator(size):
        device_calls.append(size)
        return torch.full((size,), 67, dtype=torch.int8)

    config = dict(
        layout=module.PackedC8Layout(512, 64), num_blocks=3, block_size=128,
        max_num_seqs=2, hot_tokens=256, tp_rank=0, host_allocator=host_allocator,
        device_allocator=device_allocator, keep_device_kv_cache=False,
    )
    config.update(kwargs)
    return module.allocate_packed_c8_buffers(**config), host_calls, device_calls


@pytest.mark.parametrize("rank,keep_device", [(0, False), (1, False), (0, True), (1, True)])
def test_allocation_reserves_one_packed_host_pool_and_private_graph_hot_rows(rank, keep_device):
    module = production()
    buffers, host_calls, device_calls = allocate(module, tp_rank=rank, keep_device_kv_cache=keep_device)
    row_bytes = 656
    assert buffers.hot.shape == (8, 512, 1, row_bytes)  # 2 * (max_num_seqs + 2), hot + two tail blocks
    assert buffers.hot.dtype == torch.int8 and buffers.hot.is_contiguous()
    assert buffers.hot.eq(0).all().item()
    host_bytes, hot_bytes = 3 * 128 * row_bytes, 8 * 512 * row_bytes
    assert host_calls == ([host_bytes] if rank == 0 else [])
    assert device_calls == ([host_bytes, hot_bytes] if keep_device else [hot_bytes])
    assert (buffers.host_pages is not None) == (rank == 0)
    assert (buffers.device_pages is not None) == keep_device
    if rank == 0:
        assert buffers.host_pages.shape == (3, 128, 1, row_bytes)
        assert buffers.host_pages.data_ptr() % (2 * 1024 * 1024) == 0
    if keep_device:
        assert buffers.device_pages.shape == (3, 128, 1, row_bytes)


@pytest.mark.parametrize(
    "bad_config",
    [dict(num_blocks=0), dict(block_size=64), dict(max_num_seqs=0), dict(max_num_seqs=True),
     dict(hot_tokens=255), dict(hot_tokens=128), dict(tp_rank=-1), dict(keep_device_kv_cache=1)],
)
def test_invalid_allocation_geometry_is_rejected_without_calling_allocators(bad_config):
    module = production()
    assert hasattr(module, "allocate_packed_c8_buffers"), "packed C8 host/hot allocation is not implemented"
    calls = []
    config = dict(
        layout=module.PackedC8Layout(512, 64), num_blocks=3, block_size=128,
        max_num_seqs=2, hot_tokens=256, tp_rank=0, keep_device_kv_cache=False,
        host_allocator=lambda size: calls.append(size), device_allocator=lambda size: calls.append(size),
    )
    config.update(bad_config)
    with pytest.raises(ValueError):
        module.allocate_packed_c8_buffers(**config)
    assert calls == []


def test_bad_host_alignment_cannot_be_registered_as_shared_packed_pool():
    module = production()
    assert hasattr(module, "allocate_packed_c8_buffers"), "packed C8 host/hot allocation is not implemented"
    device_calls = []
    raw = torch.empty(3 * 128 * 656 + 1, dtype=torch.int8)
    with pytest.raises(ValueError, match="align"):
        module.allocate_packed_c8_buffers(
            module.PackedC8Layout(512, 64), 3, 128, 2, 256, 0,
            lambda size: raw[1:], lambda size: device_calls.append(size), False,
        )
    assert device_calls == []


def test_allocated_packed_host_and_hot_buffers_run_real_copy_roundtrip():
    module = production()
    layout = module.PackedC8Layout(512, 64)
    buffers, _, _ = allocate(module)
    current = layout.pack(*components())
    copies = workspace(module)
    copies.prepare_writeback(current, torch.tensor([3, 127, 128, 383]), buffers.host_pages, layout)
    copies.submit(cpu_memcpy)
    copies.prepare_rows(
        buffers.host_pages, buffers.hot, torch.tensor([383, 3, 128, 127]), torch.tensor([0, 513, 1026, 1539]), layout
    )
    copies.submit(cpu_memcpy)
    assert torch.equal(buffers.hot.view(-1, 656)[[0, 513, 1026, 1539]], current[[3, 0, 2, 1]])


def test_overlapping_storage_cannot_corrupt_later_descriptor_sources():
    module = production()
    layout = module.PackedC8Layout(512, 64)
    copies = workspace(module)
    same_cache = layout.pack(*components())
    with pytest.raises(ValueError, match="overlap"):
        copies.prepare_rows(same_cache, same_cache[1:], torch.tensor([0, 1]), torch.tensor([0, 1]), layout)
    assert copies.count.item() == 0 and not copies.lengths.any().item()
