# SPDX-License-Identifier: Apache-2.0
"""Execute runner allocation, reshape and composition without NPU imports.

The production Python method bodies are AST-loaded. CPU tensors stand in for
device allocations; registration, kernels, graph replay and serving are not
validated by this suite.
"""

import ast
import importlib.util
import math
import sys
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

torch = pytest.importorskip("torch")
REPO = Path(__file__).resolve().parents[3]
PACKED = REPO / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/packed_c8.py"
MANAGER = PACKED.with_name("sparse_kv_offload_manager.py")
RUNNER = REPO / "vllm_ascend/worker/model_runner_v1.py"
SFA = REPO / "vllm_ascend/attention/sfa_v1.py"


class AttentionSpec:
    pass


class MainSpec(AttentionSpec):
    def __init__(self, rope=64):
        self.block_size = 128
        self.num_kv_heads = 1
        self.head_size = 512 + 2 * rope + 16
        self.dtype = torch.int8
        self.scale_dim = 0
        self.page_size_bytes = 128 * self.head_size
        self.store_on_host = True
        self.cache_sparse_sfa_c8 = True
        self.cache_sparse_sfa_turboquant = False

    def max_memory_usage_bytes(self, config):
        return math.ceil(config.model_config.max_model_len / self.block_size) * self.page_size_bytes


class IndexerSpec(AttentionSpec):
    def __init__(self):
        self.block_size = 128
        self.num_kv_heads = 1
        self.head_size = 128
        self.dtype = torch.int8
        self.scale_dim = 1
        self.scale_dtype = torch.float32
        self.page_size_bytes = 128 * (128 + 4)
        self.sfa_dcp_replicated_indexer_size = 1
        self.cache_sparse_li_c4 = False
        self.store_on_host = False

    def max_memory_usage_bytes(self, config):
        return math.ceil(config.model_config.max_model_len / self.block_size) * self.page_size_bytes


class OtherSpec:
    pass


class Logger:
    info_once = staticmethod(lambda *a: None)
    warning_once = staticmethod(lambda *a: None)


def load(path, names, extra=None, methods=None):
    module = ModuleType("_packed_runner_" + path.stem)
    sys.modules[module.__name__] = module
    module.__dict__.update(
        torch=torch, np=np, math=math, dataclass=dataclass, logger=Logger(),
        cdiv=lambda n, d: (n + d - 1) // d,
    )
    module.__dict__.update(extra or {})
    nodes = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if getattr(node, "name", None) not in names:
            continue
        if methods is not None and isinstance(node, ast.ClassDef):
            node.body = [method for method in node.body if getattr(method, "name", None) in methods]
        nodes.append(node)
    tree = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), module.__dict__)
    return module


@pytest.fixture
def packed():
    spec = importlib.util.spec_from_file_location("_packed_runner_layout", PACKED)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def configuration(width=3, max_seqs=2, hot_tokens=8192):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=width),
        scheduler_config=SimpleNamespace(max_num_seqs=max_seqs, max_num_batched_tokens=8),
        model_config=SimpleNamespace(
            max_model_len=524288,
            hf_text_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64, model_type="glm_moe_dsa"),
        ),
        cache_config=SimpleNamespace(block_size=128, cache_dtype="int8"),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, prefill_context_parallel_size=1, pipeline_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
        kv_transfer_config=SimpleNamespace(),
    )
    cfg = SimpleNamespace(
        enabled=True, keep_device_kv_cache=False,
        use_fused_copy_sfa=True, use_fused_overlap=False, topk_buffer_size=hot_tokens,
    )
    return config, cfg


@pytest.fixture
def manager(packed):
    # Execute real aligned host allocator with a CPU stand-in for offload.empty.
    allocations = []

    def host_empty(shape, dtype, pin_memory):
        allocations.append((math.prod(shape), dtype, pin_memory))
        return torch.empty(shape, dtype=dtype)

    names = {
        "allocate_kv_offload_topk_profile_buffers", "allocate_kv_offload_topk_buffer_pair",
        "empty_aligned_int8_cpu_tensors", "allocate_packed_kv_cache_for_sparse_kv_offload",
        "reshape_packed_kv_cache_for_sparse_kv_offload", "_split_host_device_kv_specs",
        "plan_sparse_kv_offload_memory", "SparseKVOffloadMemoryBudget",
    }
    module = load(MANAGER, names, {
        "offload": SimpleNamespace(empty=host_empty),
        "PackedC8CacheBuffers": packed.PackedC8CacheBuffers,
        "PackedC8Layout": packed.PackedC8Layout,
        "allocate_packed_c8_buffers": packed.allocate_packed_c8_buffers,
        "get_packed_c8_offload_layout": getattr(packed, "get_packed_c8_offload_layout", None),
        "packed_c8_hot_shape": getattr(packed, "packed_c8_hot_shape", None),
        "kv_cache_spec_uses_packed_sfa_main_cache": lambda spec: getattr(spec, "cache_sparse_sfa_c8", False),
        "copy_sfa_pool_capacity": lambda n: n + 2,
        "PACKED_C8_HOST_ALIGNMENT": packed.PACKED_C8_HOST_ALIGNMENT,
        "SFA_C8_CACHE_BLOCK_SIZE": packed.SFA_C8_CACHE_BLOCK_SIZE,
        "_CPU_CACHE_ALIGNMENT": packed.PACKED_C8_HOST_ALIGNMENT,
        "_CPU_CACHE_MAX_ALIGNMENT_OVERHEAD_PER_LAYER": 3 * packed.PACKED_C8_HOST_ALIGNMENT,
        "_VLLM_NULL_BLOCK_COUNT": 1,
    })
    module.host_allocations = allocations
    return module


def impl(packed, rope=64):
    return SimpleNamespace(
        sfa_c8_cache_layout=packed.PackedC8Layout(512, rope),
        uses_packed_sfa_main_cache=True, kv_lora_rank=512, qk_rope_head_dim=rope,
        layer_name="model.layers.0.self_attn.attn", runtime_has_indexer=True,
        indexer=SimpleNamespace(num_cache_tensors=2, k_cache=SimpleNamespace(kv_cache=None)),
    )


def backend():
    return SimpleNamespace(get_kv_cache_shape=lambda n, b, h, d: (n, b, h, d))


def make_runner(packed, manager, tp_rank=0, width=3, keep=False, specs=None):
    config, cfg = configuration(width=width)
    cfg.keep_device_kv_cache = keep
    name = "model.layers.0.self_attn.attn"
    indexer = "model.layers.0.self_attn.indexer.k_cache"
    specs = specs or {name: MainSpec(), indexer: IndexerSpec()}
    for layer, spec in specs.items():
        if isinstance(spec, MainSpec):
            rope = (spec.head_size - 528) // 2
            config.compilation_config.static_forward_context[layer] = SimpleNamespace(impl=impl(packed, rope))
    globals_ = {
        "AttentionSpec": AttentionSpec, "AscendMLAAttentionSpec": MainSpec,
        "AscendSFAIndexerCacheSpec": IndexerSpec, "MambaSpec": OtherSpec,
        "AscendIndexerKPoolTailSpec": OtherSpec, "AscendSlidingWindowMLASpec": OtherSpec,
        "is_deepseek_v41_cache": lambda _: False, "is_glm5_next_cache_spec": lambda _: False,
        "requires_padded_page_layout": lambda _: False, "is_hidden_state_cache_spec": lambda _: False,
        "get_kv_cache_tensor_layers": lambda descriptor: descriptor.layers,
        "get_layerwise_reuse_config": lambda _: None,
        "kv_cache_spec_uses_packed_sfa_main_cache": lambda spec: isinstance(spec, MainSpec),
        "kv_cache_spec_uses_sparse_sfa_c8": lambda spec: isinstance(spec, MainSpec),
        "PackedC8CacheBuffers": packed.PackedC8CacheBuffers,
        "allocate_packed_kv_cache_for_sparse_kv_offload":
            getattr(manager, "allocate_packed_kv_cache_for_sparse_kv_offload", None),
        "reshape_packed_kv_cache_for_sparse_kv_offload":
            getattr(manager, "reshape_packed_kv_cache_for_sparse_kv_offload", None),
        "get_dtype_size": lambda dtype: dtype.itemsize, "GPUModelRunner": object,
    }
    module = load(RUNNER, {"NPUModelRunner"}, globals_, methods={
        "_allocate_kv_cache_tensors", "_reshape_kv_cache_tensors", "_allocate_packed_c8_offload_layer",
    })
    runner = module.NPUModelRunner()
    runner.vllm_config, runner.sparse_kv_offload_config = config, cfg
    runner.ascend_config = SimpleNamespace(
        kvpp_config=SimpleNamespace(size=1), xlite_graph_config=SimpleNamespace(enabled=False),
    )
    runner.model_config, runner.compilation_config = config.model_config, config.compilation_config
    runner.sparse_kv_offload_enabled, runner.use_sparse = True, True
    runner.use_dcp, runner.use_compress, runner.tp_rank = False, False, tp_rank
    runner.device, runner.runner_only_attn_layers, runner.kernel_block_sizes = torch.device("cpu"), set(), [128, 128]
    runner._get_layer_kv_cache_specs = lambda _: specs
    runner._uses_single_raw_mla_cache = lambda *args: False
    runner._uses_page_strided_kv_layout = lambda _: False
    runner._is_c8_mxfp_kv_cache = lambda _: False
    device_sizes = []

    def allocate(size, alignment):
        device_sizes.append(size)
        return torch.empty(size, dtype=torch.int8)

    runner._allocate_int8_cache_tensor = allocate
    runner._allocate_sparse_c8_indexer_tensors = lambda **kw: (
        allocate(kw["dsa_k_tensor_size"], kw["alignment"]),
        allocate(kw["dsa_k_scale_tensor_size"], kw["alignment"]),
    )
    groups = [
        SimpleNamespace(kv_cache_group_id=i, backend=backend(), kv_cache_spec=spec, layer_names=[layer])
        for i, (layer, spec) in enumerate(specs.items())
    ]
    runner._kv_cache_spec_attn_group_iterator = lambda: iter(groups)
    cache_config = SimpleNamespace(
        num_blocks=3, kv_cache_groups=groups,
        # One shared descriptor tests vLLM's multi-layer allocation case.
        kv_cache_tensors=[SimpleNamespace(layers=list(specs), layer_stride=1, size=123)],
    )
    return runner, cache_config, device_sizes


@pytest.mark.parametrize("rope", [0, 64, 128])
def test_packed_spec_uses_actual_layer_layout_not_global_rope(packed, rope):
    attention = impl(packed, rope)
    layout = packed.get_packed_c8_offload_layout(MainSpec(rope), attention)
    assert layout is attention.sfa_c8_cache_layout
    assert layout.row_bytes == 528 + 2 * rope


def test_runner_builds_c8_specs_from_actual_layer_dimensions(packed, monkeypatch):
    config, _ = configuration()

    class MLA:
        def __init__(self, rope):
            self.impl = impl(packed, rope)
            self.impl.enable_sparse_sfa_c8 = True

    layers = {"rope.attn": MLA(64), "nope.attn": MLA(0)}
    upstream = ModuleType("vllm.model_executor.models.deepseek_v2")
    upstream.DeepseekV32IndexerCache = OtherSpec
    monkeypatch.setitem(sys.modules, upstream.__name__, upstream)
    module = load(RUNNER, {"NPUModelRunner"}, {
        "GPUModelRunner": object, "has_ec_transfer": lambda: False,
        "get_layers_from_vllm_config": lambda *args: layers,
        "AttentionLayerBase": object, "Attention": OtherSpec, "v41_cache_layer_type": OtherSpec,
        "MLAAttention": MLA, "MambaBase": OtherSpec, "CacheOnlyAttentionLayer": OtherSpec,
        "AscendMLAAttentionSpec": lambda **fields: SimpleNamespace(**fields),
        "get_sfa_qsfa_packed_head_dim": lambda latent, rope: latent + 2 * rope + 4 * (latent // 128),
    }, methods={"get_kv_cache_spec"})
    runner = module.NPUModelRunner()
    runner.vllm_config, runner.model_config = config, config.model_config
    runner.use_compress, runner.use_sparse, runner.sparse_kv_offload_enabled = False, True, True
    runner.block_size, runner.c8_cache_dtype, runner.shared_kv_cache_layers = 128, torch.int8, {}
    specs = runner.get_kv_cache_spec()
    assert [specs[name].head_size for name in layers] == [656, 528]
    assert all(spec.dtype == torch.int8 and spec.store_on_host for spec in specs.values())


@pytest.mark.parametrize("bad", [
    "dtype", "head_size", "page_size_bytes", "block_size", "num_kv_heads",
    "scale_dim", "store_on_host", "cache_sparse_sfa_c8", "cache_sparse_sfa_turboquant", "impl",
])
def test_invalid_packed_spec_rejects_before_allocating(packed, manager, bad):
    config, cfg = configuration()
    spec, attention = MainSpec(), impl(packed)
    changes = dict(
        dtype=torch.bfloat16, head_size=655, page_size_bytes=128 * 656 + 16,
        block_size=64, num_kv_heads=2, scale_dim=1, store_on_host=False,
        cache_sparse_sfa_c8=False, cache_sparse_sfa_turboquant=True,
    )
    if bad == "impl":
        attention.sfa_c8_cache_layout = None
    else:
        setattr(spec, bad, changes[bad])
    device_allocate = MagicMock()
    with pytest.raises(ValueError):
        manager.allocate_packed_kv_cache_for_sparse_kv_offload(
            spec, attention, 3, 0, config, cfg, device_allocate,
        )
    assert manager.host_allocations == []
    device_allocate.assert_not_called()


@pytest.mark.parametrize("bad", [
    "dcp", "pcp", "pp", "block", "disabled", "bf16_fused_overlap", "unfused",
])
def test_invalid_packed_offload_mode_rejects_before_allocating(packed, manager, bad):
    config, cfg = configuration()
    if bad in ("dcp", "pcp", "pp"):
        field = dict(
            dcp="decode_context_parallel_size", pcp="prefill_context_parallel_size", pp="pipeline_parallel_size",
        )[bad]
        setattr(config.parallel_config, field, 2)
    elif bad == "block":
        config.cache_config.block_size = 64
    elif bad == "disabled":
        cfg.enabled = False
    elif bad == "bf16_fused_overlap":
        cfg.use_fused_overlap = True
    else:
        cfg.use_fused_copy_sfa = False
    device_allocate = MagicMock()
    with pytest.raises(ValueError):
        manager.allocate_packed_kv_cache_for_sparse_kv_offload(
            MainSpec(), impl(packed), 3, 0, config, cfg, device_allocate,
        )
    assert manager.host_allocations == []
    device_allocate.assert_not_called()


@pytest.mark.parametrize("tp_rank,keep", [(0, False), (1, False), (0, True), (1, True)])
def test_runner_allocates_distinct_packed_handle_and_independent_indexer(packed, manager, tp_rank, keep):
    runner, config, sizes = make_runner(packed, manager, tp_rank, keep=keep)
    raw = runner._allocate_kv_cache_tensors(config)
    main = raw["model.layers.0.self_attn.attn"]
    assert isinstance(main, packed.PackedC8CacheBuffers)
    assert (main.host_pages is not None) == (tp_rank == 0)
    assert (main.device_pages is not None) == keep
    assert main.hot.shape == (8, 8448, 1, 656) and main.hot.dtype == torch.int8
    assert not torch.count_nonzero(main.hot).item()
    assert sizes.count(main.hot.numel()) == 1
    assert sizes.count(3 * 128 * 656) == int(keep)
    indexer = raw["model.layers.0.self_attn.indexer.k_cache"]
    assert tuple(t.numel() for t in indexer) == (3 * 128 * 128, 3 * 128 * 4)
    assert len(manager.host_allocations) == int(tp_rank == 0)
    if tp_rank == 0:
        assert main.host_pages.data_ptr() % packed.PACKED_C8_HOST_ALIGNMENT == 0


def test_runner_multi_layer_descriptor_allocates_each_actual_layout_once(packed, manager):
    specs = {
        "model.layers.0.self_attn.attn": MainSpec(64),
        "model.layers.1.self_attn.attn": MainSpec(0),
        "model.layers.1.self_attn.indexer.k_cache": IndexerSpec(),
    }
    runner, config, sizes = make_runner(packed, manager, specs=specs)
    raw = runner._allocate_kv_cache_tensors(config)
    handles = [raw[name] for name in list(specs)[:2]]
    assert [h.layout.row_bytes for h in handles] == [656, 528]
    assert [h.host_pages.numel() for h in handles] == [3 * 128 * 656, 3 * 128 * 528]
    assert sizes.count(handles[0].hot.numel()) == sizes.count(handles[1].hot.numel()) == 1
    assert handles[0].hot.data_ptr() != handles[1].hot.data_ptr()


def test_reshape_preserves_packed_handle_storage_and_separate_scale_view(packed, manager):
    runner, config, _ = make_runner(packed, manager)
    raw = runner._allocate_kv_cache_tensors(config)
    reshaped = runner._reshape_kv_cache_tensors(config, raw, [128, 128])
    main = "model.layers.0.self_attn.attn"
    indexer = "model.layers.0.self_attn.indexer.k_cache"
    assert reshaped[main] is raw[main]
    k, scale = reshaped[indexer]
    assert k.shape == (3, 128, 1, 128) and k.dtype == torch.int8
    assert scale.shape == (3, 128, 1, 1) and scale.dtype == torch.float32
    assert k.data_ptr() == raw[indexer][0].data_ptr()
    assert scale.data_ptr() == raw[indexer][1].data_ptr()


@pytest.mark.parametrize("bad", ["layout", "blocks", "hot", "owner", "debug", "backend"])
def test_reshape_rejects_mismatched_handle_or_backend_before_binding(packed, manager, bad):
    runner, config, _ = make_runner(packed, manager)
    raw = runner._allocate_kv_cache_tensors(config)
    name = "model.layers.0.self_attn.attn"
    h = raw[name]
    if bad == "layout":
        h = packed.PackedC8CacheBuffers(h.device_pages, h.host_pages, h.hot, packed.PackedC8Layout(512, 0))
    elif bad == "blocks":
        h = packed.PackedC8CacheBuffers(h.device_pages, h.host_pages[:2], h.hot, h.layout)
    elif bad == "hot":
        h = packed.PackedC8CacheBuffers(h.device_pages, h.host_pages, h.hot[:7], h.layout)
    elif bad == "owner":
        h = packed.PackedC8CacheBuffers(h.device_pages, None, h.hot, h.layout)
    elif bad == "debug":
        h = packed.PackedC8CacheBuffers(h.host_pages, h.host_pages, h.hot, h.layout)
    else:
        groups = list(runner._kv_cache_spec_attn_group_iterator())
        groups[0].backend.get_kv_cache_shape = lambda *args: (3, 64, 1, 656)
        runner._kv_cache_spec_attn_group_iterator = lambda: iter(groups)
    raw[name] = h
    with pytest.raises(ValueError):
        runner._reshape_kv_cache_tensors(config, raw, [128, 128])


def test_profile_reserves_packed_bytes_per_layer_with_no_speculative_width_multiplier(packed, manager, monkeypatch):
    config, cfg = configuration(width=3)
    specs = {"rope": MainSpec(64), "nope": MainSpec(0), "indexer": IndexerSpec()}
    config.compilation_config.static_forward_context = {
        name: SimpleNamespace(impl=impl(packed, rope))
        for name, rope in [("rope", 64), ("nope", 0)]
    }
    actual_torch = manager.torch
    cpu_torch = SimpleNamespace(
        int8=torch.int8, bfloat16=torch.bfloat16,
        empty=lambda shape, dtype, device: actual_torch.empty(shape, dtype=dtype),
    )
    manager.torch = cpu_torch
    tail_module = ModuleType("vllm_ascend.attention.sfa_kv_offload")
    tail_module.COPY_SFA_TAIL_BLOCKS = 2
    monkeypatch.setitem(sys.modules, tail_module.__name__, tail_module)
    buffers = manager.allocate_kv_offload_topk_profile_buffers(specs, config, cfg)
    assert len(buffers) == 2 and all(isinstance(buffer, tuple) and len(buffer) == 1 for buffer in buffers)
    assert [buffer[0].dtype for buffer in buffers] == [torch.int8, torch.int8]
    assert [tuple(buffer[0].shape) for buffer in buffers] == [(8, 8448, 1, 656), (8, 8448, 1, 528)]
    assert sum(buffer[0].numel() for buffer in buffers) == 8 * 8448 * (656 + 528)


@pytest.mark.parametrize("raises", [False, True])
def test_runner_holds_profile_reservation_until_profile_finishes_or_raises(raises):
    refs = []

    def allocate(*args):
        tensor = torch.empty(32)
        refs.append(weakref.ref(tensor))
        return [(tensor,)]

    class Base:
        def profile_run(self):
            assert refs and refs[0]() is not None, "profile hot buffers were released before measurement"
            if raises:
                raise RuntimeError("profile failed")

    module = load(RUNNER, {"NPUModelRunner"}, {
        "GPUModelRunner": Base, "allocate_kv_offload_topk_profile_buffers": allocate,
        "get_mc2_tokens_capacity": lambda: 100,
    }, methods={"profile_run"})
    runner = module.NPUModelRunner()
    runner.eplb_warmup = lambda: None
    runner.sparse_kv_offload_enabled = True
    runner.kv_cache_spec, runner.vllm_config, runner.sparse_kv_offload_config = {"main": None}, None, None
    runner.max_num_tokens = 8
    if raises:
        with pytest.raises(RuntimeError, match="profile failed"):
            runner.profile_run()
    else:
        runner.profile_run()
    assert refs[0]() is None, "profile scratch buffers must be released after profiling"


@pytest.mark.parametrize("rope,keep", [(64, False), (0, False), (64, True), (0, True)])
def test_composition_uses_packed_hot_or_debug_with_actual_indexer(packed, rope, keep):
    attention = impl(packed, rope)
    layout = attention.sfa_c8_cache_layout
    hot = torch.empty((8, 512, 1, layout.row_bytes), dtype=torch.int8)
    debug = torch.empty((3, 128, 1, layout.row_bytes), dtype=torch.int8) if keep else None
    handle = packed.PackedC8CacheBuffers(debug, None, hot, layout)
    indexer = (torch.empty((3, 128, 1, 128), dtype=torch.int8), torch.empty((3, 128, 1, 1)))
    attention.indexer.k_cache.kv_cache = indexer
    module = load(SFA, {"AscendSFAImpl"}, {
        "MLAAttentionImpl": object,
        "PackedC8CacheBuffers": packed.PackedC8CacheBuffers,
        "OFFLOAD_KV_CACHE_TUPLE_LEN": 6, "OFFLOAD_K_CACHE_NPU_INDEX": 0, "OFFLOAD_V_CACHE_NPU_INDEX": 1,
    }, methods={"_compose_sfa_kv_cache"})
    result = module.AscendSFAImpl._compose_sfa_kv_cache(attention, handle)
    # NoPE attention owns no runtime LightningIndexer operand.
    expected = (debug if keep else hot,)
    if rope:
        expected += indexer
    assert len(result) == len(expected) and all(a is b for a, b in zip(result, expected))


def test_composition_rejects_wrong_layer_packed_layout(packed):
    attention = impl(packed, 64)
    layout = packed.PackedC8Layout(512, 0)
    handle = packed.PackedC8CacheBuffers(None, None, torch.empty((1, 128, 1, 528), dtype=torch.int8), layout)
    module = load(SFA, {"AscendSFAImpl"}, {
        "MLAAttentionImpl": object,
        "PackedC8CacheBuffers": packed.PackedC8CacheBuffers,
    }, methods={"_compose_sfa_kv_cache"})
    with pytest.raises(RuntimeError, match="layout"):
        module.AscendSFAImpl._compose_sfa_kv_cache(attention, handle)


@pytest.mark.parametrize("indexer_components", [1, 2])
def test_existing_bf16_six_tuple_composition_is_preserved(indexer_components):
    main = (torch.empty(3, 128, 1, 512), torch.empty(3, 128, 1, 64))
    six = (*main, torch.empty_like(main[0]), torch.empty_like(main[1]),
           torch.empty_like(main[0]), torch.empty_like(main[1]))
    indexer = (torch.empty(3, 128, 1, 128), torch.empty(3, 128, 1, 1))[:indexer_components]
    attention = SimpleNamespace(
        qk_rope_head_dim=64, uses_packed_sfa_main_cache=False, runtime_has_indexer=True, layer_name="bf16",
        indexer=SimpleNamespace(num_cache_tensors=indexer_components, k_cache=SimpleNamespace(kv_cache=indexer)),
    )
    module = load(SFA, {"AscendSFAImpl"}, {
        "MLAAttentionImpl": object, "PackedC8CacheBuffers": type("PackedC8CacheBuffers", (), {}),
        "OFFLOAD_KV_CACHE_TUPLE_LEN": 6, "OFFLOAD_K_CACHE_NPU_INDEX": 0, "OFFLOAD_V_CACHE_NPU_INDEX": 1,
    }, methods={"_compose_sfa_kv_cache"})
    result = module.AscendSFAImpl._compose_sfa_kv_cache(attention, six)
    assert len(result) == 2 + indexer_components
    assert all(a is b for a, b in zip(result, (*main, *indexer)))


@pytest.mark.parametrize("keep", [False, True])
def test_memory_planner_uses_packed_host_page_bytes_and_separate_indexer(manager, keep):
    config, _ = configuration()
    host = MainSpec(64).page_size_bytes + MainSpec(0).page_size_bytes
    device = IndexerSpec().page_size_bytes
    reserve = 2 * 3 * 2 * 1024 * 1024
    budget = manager.plan_sparse_kv_offload_memory(
        {"rope": MainSpec(64), "nope": MainSpec(0), "indexer": IndexerSpec()},
        config, 10 * (host + device if keep else device), reserve + 5 * host, keep,
    )
    assert budget.final_num_blocks == 5 and budget.limiting_factor == "dram"
    assert budget.planned_host_bytes == 5 * host
    assert budget.planned_device_bytes == 5 * (host + device if keep else device)
    assert budget.final_planner_bytes == 5 * (host + device)
    assert budget.host_alignment_reserve_bytes == reserve


def test_existing_bf16_profile_allocation_still_dispatches_to_pair(manager):
    config, cfg = configuration()
    spec = SimpleNamespace(store_on_host=True)
    pair = (torch.empty(2), torch.empty(3))
    allocate = MagicMock(return_value=pair)
    manager.allocate_kv_offload_topk_buffer_pair = allocate
    assert manager.allocate_kv_offload_topk_profile_buffers({"bf16": spec}, config, cfg) == [pair]
    allocate.assert_called_once_with(config, cfg)


@pytest.mark.parametrize("enabled,c8,tq,overlap", [
    (True, True, False, False), (True, True, False, True),
    (True, False, True, False), (True, True, True, False),
    (True, False, False, False), (False, True, False, False),
])
def test_config_only_enables_packed_c8_copy_path(enabled, c8, tq, overlap):
    path = REPO / "vllm_ascend/ascend_config.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(node for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef)
                    and node.name == "_validate_sparse_packed_kv_offload_compatibility")
    module = ModuleType("_packed_runner_config_guard")
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), module.__dict__)
    config = SimpleNamespace(
        sparse_kv_offload_config=SimpleNamespace(
            enabled=enabled, use_fused_copy_sfa=enabled and not overlap,
        ),
        uses_packed_sfa_main_cache=c8 or tq,
        enable_sparse_sfa_c8=c8, enable_sparse_sfa_turboquant=tq,
    )
    if enabled and (c8 or tq) and (tq or overlap):
        with pytest.raises(NotImplementedError, match="packed SFA main"):
            module._validate_sparse_packed_kv_offload_compatibility(config)
    else:
        module._validate_sparse_packed_kv_offload_compatibility(config)


@pytest.mark.parametrize("c8,tq,overlap,cp", [
    (True, False, False, False), (True, False, True, False),
    (False, True, False, False), (True, True, False, False),
    (True, False, False, True),
])
def test_backend_only_enables_packed_c8_copy_path(c8, tq, overlap, cp):
    runtime = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=128),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=48),
        model_config=SimpleNamespace(max_model_len=8192),
        parallel_config=SimpleNamespace(tensor_parallel_size=4),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    offload = SimpleNamespace(
        use_fused_copy_sfa=not overlap, use_fused_overlap=overlap, topk_buffer_size=8192, topk=2048,
    )

    class Base:
        def __init__(self, *args, **kwargs):
            self.uses_packed_sfa_main_cache = c8 or tq
            self.enable_sparse_sfa_c8 = c8
            self.enable_sparse_sfa_turboquant = tq
            self.vllm_config = runtime
            self.skip_topk = False

    module = load(REPO / "vllm_ascend/attention/sfa_kv_offload.py", {"AscendSFAKVOffloadImpl"}, {
        "AscendSFAImpl": Base, "enable_dsa_cp": lambda: cp,
        "get_ascend_config": lambda: SimpleNamespace(sparse_kv_offload_config=offload),
        "get_current_vllm_config": lambda: runtime,
        "_validate_fused_copy_sfa_config": lambda *args: None,
        "LIM_CACHE_BLOCK_SIZE": 128, "LIM_TOPK": 2048,
    }, methods={"__init__"})
    # Only allocation placement is replaced. Execute the entire real constructor,
    # including LIM workspace geometry after the serving guard.
    module.torch = SimpleNamespace(
        device=lambda _: torch.device("cpu"), full=torch.full, empty=torch.empty,
        zeros=torch.zeros, zeros_like=torch.zeros_like, empty_like=torch.empty_like,
        int32=torch.int32, int64=torch.int64, Tensor=torch.Tensor,
    )
    if cp or tq or overlap:
        message = "context parallelism" if cp else "packed SFA main"
        with pytest.raises(NotImplementedError, match=message):
            module.AscendSFAKVOffloadImpl(32, 656, 0.1, 1, None, None, "int8", None, "decoder", None)
    else:
        impl = module.AscendSFAKVOffloadImpl(32, 656, 0.1, 1, None, None, "int8", None, "decoder", None)
        assert impl.use_fused_copy_sfa and not impl.use_fused_overlap
        assert impl.lim_slot_map.shape == (20, 8192)
        assert impl.max_num_topk_rows == 32
