from __future__ import annotations

import re

import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from sage.paths import CONFIG_PATH
from sage.schemas.problem import MathProblem
from sage.schemas.state import State

FORMALIZE_PRESETS = [
    "sage",
    "sage_paper",
    "sage_wop",
    "ablation_monolithic_wp",
    "ablation_monolithic_wop",
    "ablation_monolithic_syntax_wp",
    "ablation_monolithic_syntax_wop",
    "ablation_monolithic_dual_wp",
    "ablation_monolithic_dual_wop",
    "ablation_decompose_wp",
    "ablation_decompose_wop",
    "ablation_decompose_syntax_wp",
    "ablation_decompose_syntax_wop",
]
EVAL_PRESETS = [
    "eval_judge",
    "eval_witness",
    "eval_pairwise",
]
LLM_MODELS = ["q3_32b", "q36_27b", "q38_27b"]


@pytest.mark.parametrize("config_name", FORMALIZE_PRESETS)
def test_formalize_presets_compose(config_name: str) -> None:
    with initialize_config_dir(config_dir=str(CONFIG_PATH), version_base=None):
        cfg = compose(config_name=config_name, return_hydra_config=True)
        assert cfg.hydra.run.dir == "."
        assert cfg.hydra.output_subdir is None
        cfg = compose(config_name=config_name)
        OmegaConf.resolve(cfg)
        assert cfg.agents.statement_formalizer.prompts.version
        assert cfg.agents.statement_rater.prompts.version
        assert cfg.llm.formalizer.abbreviation == "q36_27b"


def test_sage_vs_sage_paper_rater_versions() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_PATH), version_base=None):
        latest = compose(config_name="sage")
        paper = compose(config_name="sage_paper")
        assert latest.agents.statement_rater.prompts.version == "rater_v16_sage"
        assert paper.agents.statement_rater.prompts.version == "rater_v10"


@pytest.mark.parametrize(
    "rater_prompt",
    ["rater_v10", "rater_v16_sage", "rater_v16_metric", "rater_v16_generate"],
)
def test_all_rater_variants_compose(rater_prompt: str) -> None:
    with initialize_config_dir(config_dir=str(CONFIG_PATH), version_base=None):
        cfg = compose(
            config_name="sage",
            overrides=[f"prompts@agents.statement_rater.prompts={rater_prompt}"],
        )
        OmegaConf.resolve(cfg)
        assert cfg.agents.statement_rater.prompts.version == rater_prompt


@pytest.mark.parametrize(
    ("name", "mono", "wop", "loop_on", "sem_on"),
    [
        ("ablation_monolithic_wp", True, False, False, True),
        ("ablation_monolithic_wop", True, True, False, True),
        ("ablation_monolithic_syntax_wp", True, False, True, False),
        ("ablation_monolithic_syntax_wop", True, True, True, False),
        ("ablation_monolithic_dual_wp", True, False, True, True),
        ("ablation_monolithic_dual_wop", True, True, True, True),
        ("ablation_decompose_wp", False, False, False, True),
        ("ablation_decompose_wop", False, True, False, True),
        ("ablation_decompose_syntax_wp", False, False, True, False),
        ("ablation_decompose_syntax_wop", False, True, True, False),
    ],
)
def test_ablation_matrix_semantics(
    name: str, mono: bool, wop: bool, loop_on: bool, sem_on: bool
) -> None:
    with initialize_config_dir(config_dir=str(CONFIG_PATH), version_base=None):
        cfg = compose(config_name=name)
        assert cfg.agents.proof_distiller.instantiate.skip is mono
        assert cfg.agents.statement_preprocessor.instantiate.skip is mono
        assert cfg.agents.statement_formatter.instantiate.skip is False
        assert cfg.runtime.statement_correction_loop.enabled is loop_on
        assert cfg.runtime.statement_correction_loop.include_semantic_review is sem_on

        expected_form = (
            ("formalize_monolithic_wop_v2" if wop else "formalize_monolithic_wp_v2")
            if mono
            else ("formalize_wop_v2" if wop else "formalize_wp_v2")
        )
        assert cfg.agents.statement_formalizer.prompts.version == expected_form
        if loop_on:
            expected_corr = "correct_v5" if sem_on else "correct_syntax_v4"
            assert cfg.agents.statement_corrector.prompts.version == expected_corr


@pytest.mark.parametrize("model_name", LLM_MODELS)
def test_qwen_llm_overrides_compose(model_name: str) -> None:
    with initialize_config_dir(config_dir=str(CONFIG_PATH), version_base=None):
        cfg = compose(
            config_name="sage",
            overrides=[
                f"llm@llm.formalizer={model_name}",
                f"llm@llm.rater={model_name}",
            ],
        )
        OmegaConf.resolve(cfg)
        assert cfg.llm.formalizer.abbreviation == model_name
        assert cfg.llm.rater.abbreviation == model_name


@pytest.mark.parametrize("config_name", EVAL_PRESETS)
def test_eval_presets_compose(config_name: str) -> None:
    with initialize_config_dir(config_dir=str(CONFIG_PATH), version_base=None):
        overrides = (
            ["eval.run_a=/tmp/a", "eval.run_b=/tmp/b"]
            if config_name == "eval_pairwise"
            else ["eval.run_dir=/tmp/run"]
        )
        hydra_cfg = compose(config_name=config_name, overrides=overrides, return_hydra_config=True)
        assert hydra_cfg.hydra.run.dir == "."
        assert hydra_cfg.hydra.output_subdir is None
        cfg = compose(config_name=config_name, overrides=overrides)
        OmegaConf.resolve(cfg)
        assert cfg.eval.mode in {"judge", "witness", "pairwise"}


def test_all_prompt_placeholders_are_satisfied() -> None:
    state = State.from_problem(
        MathProblem(id=0, informal_statement="stmt", informal_proof="proof", name="demo")
    )
    available = set(state.to_dict().keys()) | {
        "correction_context",
        "formalization_a",
        "formalization_b",
    }
    prompt_dir = CONFIG_PATH / "prompts"
    for yaml_path in sorted(prompt_dir.glob("*.yaml")):
        raw = OmegaConf.load(yaml_path)
        template = str(raw.get("user_template") or "")
        cleaned = template.replace("{{", "").replace("}}", "")
        used = set(re.findall(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", cleaned))
        missing = used - available
        assert not missing, f"{yaml_path.name} references unknown placeholders: {missing}"


@pytest.mark.parametrize(
    ("dataset_name", "expected_len", "has_formal"),
    [
        ("omni_math_300", 300, False),
        ("imo_formalized", 223, True),
        ("imo_unformalized", 175, False),
        ("consistency_check", 859, True),
        ("proofnet_verif", 3752, True),
    ],
)
def test_dataset_configs_instantiate(
    dataset_name: str, expected_len: int, has_formal: bool
) -> None:
    with initialize_config_dir(config_dir=str(CONFIG_PATH), version_base=None):
        cfg = compose(config_name="sage", overrides=[f"dataset={dataset_name}"])
        dataset = instantiate(cfg.dataset)
        assert len(dataset) == expected_len
        first = dataset[0]
        assert first.informal_statement.strip()
        if has_formal:
            assert first.formal_statement.strip()

