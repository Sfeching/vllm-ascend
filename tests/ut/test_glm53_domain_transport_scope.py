# SPDX-License-Identifier: Apache-2.0
"""用真实配置判断式核验混合分域通信的 PP1、PCP1 边界。"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def validate_scope():
    source = Path(__file__).parents[2] / "vllm_ascend/ascend_config.py"
    tree = ast.parse(source.read_text(encoding="utf8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendConfig")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "derive_and_validate")
    guard = next(
        node
        for node in method.body
        if isinstance(node, ast.If) and "self.enable_glm53_ep16_transport" in ast.unparse(node.test)
    )
    code = compile(ast.fix_missing_locations(ast.Module(body=[guard], type_ignores=[])), str(source), "exec")

    def validate(pp=1, pcp=1, tp=4, enabled=True):
        config = SimpleNamespace(
            model_config=SimpleNamespace(architecture="GlmMoeDsaForCausalLM"),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=pp,
                prefill_context_parallel_size=pcp,
                tensor_parallel_size=tp,
                enable_expert_parallel=True,
                expert_placement_strategy="linear",
            ),
            lora_config=None,
        )
        ascend_config = SimpleNamespace(
            enable_glm53_ep16_transport=enabled,
            enable_fused_mc2=0,
            get_mc2_comm_alg=lambda: "flat",
            moe_comm_method="auto",
        )
        exec(code, {"self": ascend_config, "vc": config, "is_950": lambda: True})

    return validate


@pytest.mark.parametrize("tp", [4, 8, 16])
def test_domain_transport_accepts_pp1_pcp1(validate_scope, tp):
    validate_scope(tp=tp)


@pytest.mark.parametrize("pp,pcp", [(2, 1), (4, 1), (1, 2), (1, 4), (2, 4)])
def test_domain_transport_rejects_pp_or_pcp(validate_scope, pp, pcp):
    with pytest.raises(ValueError, match="PP1, PCP1"):
        validate_scope(pp=pp, pcp=pcp)


def test_disabled_domain_transport_keeps_existing_pp_pcp(validate_scope):
    validate_scope(pp=2, pcp=4, enabled=False)
