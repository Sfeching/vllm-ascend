# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.compilation import compiler_interface, static_kernel
from vllm_ascend.patch.worker import patch_v2_static_kernel as patch


@pytest.mark.parametrize(
    ("world", "pp", "draft_tp", "expected"), [(8, 1, 2, [8, 4]), (1, 1, 2, []), (8, 2, 2, []), (8, 1, 1, [])]
)
def test_static_compilation_only_in_full_world_warmup(monkeypatch, world, pp, draft_tp, expected):
    cfg = SimpleNamespace(enable_static_kernel=True, enable_npugraph_ex=True)
    monkeypatch.setattr(patch, "get_ascend_config", lambda: SimpleNamespace(ascend_compilation_config=cfg))
    manager = Mock(spec=patch.AscendGraphManagerMixin)
    manager.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            world_size_across_dp=world, pipeline_parallel_size=pp, tensor_parallel_size=2, use_ubatching=False
        ),
        is_mm_encoder_only=False,
        speculative_config=SimpleNamespace(
            enforce_eager=False, draft_parallel_config=SimpleNamespace(tensor_parallel_size=draft_tp)
        ),
    )
    compiled, forwarded = [], []

    def collect(forward, config):
        compiled.append(forward(CUDAGraphMode.NONE))

    monkeypatch.setattr(patch, "prepare_static_kernels", collect)

    def capture(_, factory):
        for size in (8, 4):
            warm = factory(size, warmup=True)
            warm(CUDAGraphMode.NONE)
            # Legacy PIECEWISE capture reuses the warmup closure; FULL creates a fresh one.
            warm(CUDAGraphMode.PIECEWISE)
            factory(size, warmup=False)(CUDAGraphMode.NONE)

    def factory(size, warmup):
        def forward(mode):
            forwarded.append((size, warmup, mode))
            return size

        return forward

    patch._wrap_capture(capture)(manager, factory)
    assert compiled == expected
    assert len(forwarded) == 6


def test_distributed_artifacts_do_not_reuse_the_old_lazy_compile_key(monkeypatch):
    config = SimpleNamespace(enable_static_kernel=True, enable_super_kernel=False, enable_npugraph_ex=True)
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(world_size_across_dp=8, pipeline_parallel_size=1, use_ubatching=False),
        speculative_config=None,
        is_mm_encoder_only=False,
    )
    monkeypatch.setattr(
        compiler_interface, "get_ascend_config", lambda: SimpleNamespace(ascend_compilation_config=config)
    )
    compiler = compiler_interface.AscendCompiler()
    first = compiler.compile_factors(cfg)
    assert first["enable_static_kernel"] and first["static_kernel_mode"] == "WARMUP"
    cfg.parallel_config.world_size_across_dp = 1
    assert compiler.compile_factors(cfg)["static_kernel_mode"] == "FX"
    # A rank-local config must never re-enable lazy compilation in a larger default group.
    monkeypatch.setattr(static_kernel.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(static_kernel.torch.distributed, "get_world_size", lambda: 8)
    assert compiler.compile_factors(cfg)["static_kernel_mode"] == "DISABLED"


@pytest.mark.parametrize("capturing", [True, False])
def test_collect_respects_vendor_capture(monkeypatch, capturing):
    import sys
    from types import ModuleType

    key = "npugraph_ex._acl_concrete_graph.static_kernel"
    vendor = ModuleType(key)
    vendor.compile_static_kernel = lambda forward, config: forward()
    monkeypatch.setitem(sys.modules, key, vendor)
    monkeypatch.setattr(static_kernel.torch.npu, "is_current_stream_capturing", lambda: capturing)
    sync = Mock()
    monkeypatch.setattr(static_kernel.torch.npu, "synchronize", sync)
    forward = Mock()
    static_kernel.prepare_static_kernels(forward, SimpleNamespace(enable_super_kernel=False))
    forward.assert_called_once_with(CUDAGraphMode.NONE)
    assert sync.call_count == (0 if capturing else 1)
