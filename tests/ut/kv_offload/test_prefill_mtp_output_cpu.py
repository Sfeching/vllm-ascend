# SPDX-License-Identifier: Apache-2.0
"""Execute the production MTP/runner boundaries without initializing an NPU."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
PROPOSER = REPO / "vllm_ascend/spec_decode/llm_base_proposer.py"
RUNNER = REPO / "vllm_ascend/worker/model_runner_v1.py"


class SamplingReached(Exception):
    pass


def load_proposer(events, role=True, speculative_tokens=1):
    tree = ast.parse(PROPOSER.read_text(encoding="utf-8"))
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendSpecDecodeBaseProposer"
    )
    methods = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in ("_run_merged_draft", "_is_prefill_only_mtp")
    ]
    minimal = ast.ClassDef(name="ProductionProposer", bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            minimal,
        ],
        type_ignores=[],
    )
    namespace = {
        "torch": torch,
        "_split_draft_outputs": lambda outputs: (outputs, outputs),
        "lmhead_tp_enable": lambda: False,
    }
    exec(compile(ast.fix_missing_locations(module), str(PROPOSER), "exec"), namespace)
    proposer = namespace["ProductionProposer"]()
    proposer.method = "mtp"
    proposer.num_speculative_tokens = speculative_tokens
    proposer.runner = SimpleNamespace(
        _is_pd_prefill_worker=lambda: role,
        input_batch=SimpleNamespace(sampling_metadata=object()),
    )
    proposer.input_ids = torch.arange(8)
    proposer.positions = torch.arange(8)
    proposer.hidden_states = torch.ones((8, 4))
    proposer.pass_hidden_states_to_model = True
    proposer._get_positions = lambda n: proposer.positions[:n]
    proposer._share_mtp_indices = True

    class Model:
        def __init__(self):
            self.model = SimpleNamespace(set_skip_topk=lambda value: events.append(("skip_topk", value)))

        def __call__(self, **kwargs):
            events.append(("draft_kv_forward", kwargs["input_ids"].clone()))
            return kwargs["hidden_states"].clone()

        def compute_logits(self, hidden_states):
            events.append(("unused_sampling", hidden_states.clone()))
            raise SamplingReached

    proposer.model = Model()
    return proposer


def run_first_step(proposer):
    return proposer._run_merged_draft(
        num_input_tokens=8,
        batch_size=2,
        token_indices_to_sample=torch.tensor([3, 7]),
        target_positions=torch.arange(8),
        inputs_embeds=None,
        multi_steps_attn_metadata=[None],
        num_tokens=8,
    )


def test_prefill_mtp_keeps_kv_forward_and_skips_unused_sampling():
    events = []
    proposer = load_proposer(events)
    try:
        result = run_first_step(proposer)
    except SamplingReached:
        pytest.fail("Pure PD prefill MTP1 still samples unused draft tokens after populating draft KV")
    assert result.shape == (2, 0)
    assert result.dtype == torch.int64
    assert result.device == proposer.hidden_states.device
    assert [event[0] for event in events] == ["skip_topk", "draft_kv_forward", "skip_topk"]
    assert events[0][1] is False and events[-1][1] is True
    assert proposer._last_draft_probs is None


@pytest.mark.parametrize("role,speculative_tokens", [(False, 1), (True, 3)])
def test_decode_or_mtp3_retains_sampling(role, speculative_tokens):
    events = []
    proposer = load_proposer(events, role, speculative_tokens)
    with pytest.raises(SamplingReached):
        run_first_step(proposer)
    assert events[-1][0] == "unused_sampling"


@pytest.mark.parametrize(
    "method,tokens,role,expected",
    [
        ("mtp", 1, True, True),
        ("mtp", 3, True, False),
        ("mtp", 1, False, False),
        ("eagle3", 1, True, False),
    ],
)
def test_only_pure_pd_prefill_mtp1_qualifies(method, tokens, role, expected):
    proposer = load_proposer([], role, tokens)
    proposer.method = method
    assert hasattr(proposer, "_is_prefill_only_mtp"), "Pure prefill MTP classification is missing"
    assert proposer._is_prefill_only_mtp() is expected


@pytest.mark.parametrize(
    "draft,copy_expected",
    [
        (torch.empty((2, 0), dtype=torch.int64), False),
        (None, False),
        (torch.tensor([[1], [2]]), True),
    ],
)
def test_runner_does_not_copy_empty_or_absent_draft_tokens(draft, copy_expected):
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    node = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "propose_draft_token_ids"
        and any(
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr == "_copy_draft_token_ids_to_cpu"
            for child in ast.walk(node)
        )
    )
    copied = []
    scheduler_output = SimpleNamespace(total_num_scheduled_tokens=8)
    runner = SimpleNamespace(
        propose_draft_token_ids=lambda *args: draft,
        input_batch=SimpleNamespace(sampling_metadata=None),
        _copy_draft_token_ids_to_cpu=lambda value: copied.append(value),
    )
    namespace = dict(
        torch=torch,
        self=runner,
        scheduler_output=scheduler_output,
        input_fits_in_drafter=True,
        use_padded_batch=False,
        spec_decode_common_attn_metadata=object(),
        spec_decode_metadata=None,
        positions=None,
        hidden_states=None,
        aux_hidden_states=None,
        sample_hidden_states=None,
        batch_desc=None,
    )
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(RUNNER), "exec"), namespace)
    namespace["propose_draft_token_ids"](None)
    assert bool(copied) is copy_expected
    if copy_expected:
        assert copied == [scheduler_output]
        assert runner._draft_token_ids is draft
    else:
        assert runner._draft_token_ids is None
