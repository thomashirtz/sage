from __future__ import annotations

import pytest

from sage.agents.pairwise_judge import aggregate_pairwise, smooth_position_swap_preference
from sage.lean.placeholders import count_proof_placeholders
from sage.llm.parse import extract_all_code_blocks, extract_thoughts
from sage.llm.schema import LLMResponse
from sage.llm.validators import analyzer_schema, requires_import_mathlib
from sage.utils.json_extract import extract_json
from sage.utils.judge import build_judge_summary, parse_judge


def test_placeholder_counter_ignores_comments_and_strings() -> None:
    code = """
    import Mathlib
    -- sorry inside line comment
    /- nested /- sorry -/ comment -/
    def msg : String := "sorry admit"
    axiom custom_ax : Prop
    theorem foo : True := by
      sorry
    """
    assert count_proof_placeholders(code) == 1


def test_extract_json_handles_latex_backslashes_and_fences() -> None:
    raw = 'Reasoning...\n```json\n{"semantic_match": {"score": 4, "reason": "$\\alpha + \\frac{1}{2} \\neq 0$"}, "notes": "ok"}\n```'
    parsed = extract_json(raw)
    assert isinstance(parsed, dict)
    assert parsed["semantic_match"]["score"] == 4


def test_extract_thoughts_and_code_blocks() -> None:
    raw = "<think>\nchecking types\n</think>\n```lean\nimport Mathlib\ntheorem t : True := by sorry\n```"
    thought, content = extract_thoughts(raw)
    assert "checking types" in thought
    blocks = extract_all_code_blocks(content)
    assert len(blocks) == 1
    assert blocks[0][0] == "lean"
    assert "import Mathlib" in blocks[0][1]


def test_validators() -> None:
    import_validator = requires_import_mathlib()
    import_validator(LLMResponse(content="", code="-- comment\nimport Mathlib\ntheorem t : True := by sorry"))
    with pytest.raises(ValueError):
        import_validator(LLMResponse(content="", code="theorem t : True := by sorry"))

    rater_validator = analyzer_schema(min_nested=1, min_flat=1)
    rater_validator(
        LLMResponse(
            content="",
            json_data={"semantic_match": {"score": 4, "reason": "ok"}, "notes": ""},
        )
    )
    with pytest.raises(ValueError):
        rater_validator(LLMResponse(content="", json_data={"score": 4, "reason": "fragment"}))


def test_judge_consensus_and_pairwise_smoothing() -> None:
    parsed = parse_judge('{"thought": "matches", "judgement": "Appropriate"}')
    assert parsed is not None and parsed.judgement == "Appropriate"

    summary = build_judge_summary(
        compiles=True,
        judgements=["Appropriate", "Appropriate", "Appropriate", "Appropriate"],
        num_calls=4,
    )
    assert summary["pass"] is True
    assert summary["tier"] == "pass"

    assert smooth_position_swap_preference("much_better", "much_worse") == "much_better"
    assert smooth_position_swap_preference("better", "better") == "similar"

    agg = aggregate_pairwise(
        [
            {"winner": "run_a", "preference": "much_better"},
            {"winner": "tie", "preference": "similar"},
        ]
    )
    assert agg["run_a_wins"] == 1
    assert agg["ties"] == 1
    assert agg["mean_margin"] == 1.0
