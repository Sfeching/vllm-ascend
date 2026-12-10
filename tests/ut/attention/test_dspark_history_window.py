# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact draft-block history selection; CPU reference also checks normalization."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture
def select():
    path = Path(__file__).parents[3] / "vllm_ascend/attention/dspark_history_window.py"
    spec = importlib.util.spec_from_file_location("dspark_history_window", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.restrict_draft_history


@pytest.mark.parametrize("history", [0, 1, 127, 128, 2047, 2048, 2049, 2175, 2176, 8193, 131072, 131179])
def test_exact_history_and_entire_current_block(select, history):
    bs, q = 128, 7
    n = history + q
    table = torch.arange((n + bs - 1) // bs, dtype=torch.int32).flip(0).unsqueeze(0)
    original = table.clone()
    kwargs = dict(
        block_table=table,
        block_size=bs,
        actual_seq_kvlen=[n],
        actual_seq_qlen=[q],
        input_layout="TND_NTD",
        sparse_mode=0,
        atten_mask=None,
    )
    actual = select(kwargs, 2048)
    first = max(0, history - 2048)
    assert torch.equal(table, original)
    for j in range(q):
        length = actual["actual_seq_kvlen"][0]
        mask = actual["atten_mask"]
        visible = torch.ones(length, dtype=torch.bool) if mask is None else ~mask[0, 0, j, :length]
        rows = actual["block_table"][0].long().repeat_interleave(bs) * bs
        rows += torch.arange(rows.numel()) % bs
        expected = table[0].long().repeat_interleave(bs) * bs + torch.arange(table.numel() * bs) % bs
        assert torch.equal(rows[:length][visible], expected[first:n])
        assert visible.sum().item() == min(history, 2048) + q
    assert actual["sparse_mode"] == 0


def test_mixed_lengths_exclude_poison_and_renormalize(select):
    lengths, q, bs = [2175 + 7, 31 + 7], 7, 128
    table = torch.arange(36, dtype=torch.int32).view(2, 18).flip(1)
    kwargs = dict(
        block_table=table,
        block_size=bs,
        actual_seq_kvlen=lengths,
        actual_seq_qlen=[7, 14],
        input_layout="TND_NTD",
        sparse_mode=0,
        atten_mask=None,
    )
    actual = select(kwargs, 2048)
    for i, n in enumerate(lengths):
        start = max(0, n - q - 2048)
        page_start = start // bs * bs
        values = torch.arange(n, dtype=torch.float64)
        values[:start] = 1e9
        scores = torch.zeros(q, n - page_start, dtype=torch.float64)
        mask = actual["atten_mask"][i, 0, :, : n - page_start]
        scores.masked_fill_(mask, float("-inf"))
        probability = scores.softmax(-1)
        assert torch.allclose(probability.sum(-1), torch.ones(q, dtype=torch.float64))
        output = probability @ values[page_start:]
        assert torch.allclose(output, values[start:].mean().expand(q))


def test_disabled_is_identity(select):
    kwargs = {"arbitrary": object()}
    assert select(kwargs, 0) is kwargs


def test_inactive_padded_request_keeps_zero_length(select):
    table = torch.arange(70, dtype=torch.int32).reshape(2, 35)
    kwargs = dict(
        block_table=table,
        block_size=128,
        actual_seq_kvlen=[0, 4206],
        actual_seq_qlen=[7, 14],
        input_layout="TND_NTD",
        sparse_mode=0,
        atten_mask=None,
    )
    actual = select(kwargs, 2048)
    assert actual["actual_seq_kvlen"][0] == 0
    assert torch.count_nonzero(actual["block_table"][0]) == 0
    assert not actual["atten_mask"][0].any()


@pytest.mark.parametrize(
    "change",
    [
        {"actual_seq_qlen": [8, 14]},
        {"actual_seq_kvlen": [3, 519]},
        {"input_layout": "BNSD"},
        {"sparse_mode": 3},
    ],
)
def test_rejects_wrong_attention_contract(select, change):
    kwargs = dict(
        block_table=torch.zeros(2, 20, dtype=torch.int32),
        block_size=128,
        actual_seq_kvlen=[2182, 519],
        actual_seq_qlen=[7, 14],
        input_layout="TND_NTD",
        sparse_mode=0,
        atten_mask=None,
    )
    with pytest.raises(ValueError):
        select({**kwargs, **change}, 2048)
