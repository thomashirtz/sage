from __future__ import annotations

from sage.lean.schema import VerificationSummary
from sage.schemas.acceptance import StatementAcceptance
from sage.schemas.problem import MathProblem
from sage.schemas.state import State
from sage.utils.correction_context import CorrectionContext
from sage.utils.ratings_gate import load_ratings_gate


def _sample_state() -> State:
    prob = MathProblem(
        id=7,
        name="even_sum",
        informal_statement="Prove that the sum of two even integers is even.",
        informal_proof="Write a = 2k and b = 2m.",
    )
    return State.from_problem(prob, sample_id=1)


def test_state_serialization_roundtrip() -> None:
    state = _sample_state()
    state.formal_statement = "import Mathlib\ntheorem t : True := by sorry"
    state.statement_verification = VerificationSummary(
        outcome="incomplete", compiles=True, is_complete=False, report="ok"
    )
    state.statement_acceptance = StatementAcceptance(
        control_syntax=True, control_semantic=True, syntax_ok=True, semantic_ok=True, status="passed"
    )

    rebuilt = State.from_dict(state.to_dict())
    assert rebuilt.human_id == "p007_s01"
    assert rebuilt.problem_slug == "007_even_sum"
    assert rebuilt.statement_verification.compiles is True
    assert rebuilt.statement_acceptance.status == "passed"

    slim = state.to_checkpoint_dict(slim=True)
    assert slim["formal_statement"] == state.formal_statement
    assert "traces" not in slim


def test_ratings_gate_v10_and_v16_compatibility() -> None:
    gate = load_ratings_gate()
    state = _sample_state()

    # rater_v10 payload (no form_integrity field)
    state.statement_rating = {
        "semantic_match": {"score": 4, "reason": "exact"},
        "missing": {"score": 0, "reason": "none"},
        "extra": {"score": 0, "reason": "none"},
        "wrong": {"score": 0, "reason": "none"},
        "exactness": {"score": 3, "reason": "exact"},
        "naturality": {"score": 4, "reason": "clean"},
        "descriptive_precision": {"score": 4, "reason": "clean"},
    }
    assert gate.passes(state) is True

    # rater_v16 fails when form_integrity == 0 (e.g. multiple sorries)
    state.statement_rating["form_integrity"] = {"score": 0, "reason": "two sorries"}
    assert gate.passes(state) is False
    assert any("form_integrity" in line for line in gate.failures(state))

    state.statement_rating["form_integrity"] = {"score": 1, "reason": "single sorry"}
    assert gate.passes(state) is True

    # rater_v16_generate fails when injection == 1 (Path I answer injection)
    state.statement_rating["injection"] = {"score": 1, "reason": "answer injected"}
    assert gate.passes(state) is False
    assert any("injection" in line for line in gate.failures(state))

    state.statement_rating["injection"] = {"score": 0, "reason": "open-ended"}
    assert gate.passes(state) is True


def test_correction_context_dual_and_syntax_modes() -> None:
    state = _sample_state()
    state.formal_statement = "import Mathlib\ntheorem bad : False := by sorry"
    state.statement_verification = VerificationSummary(
        outcome="error", compiles=False, is_complete=False, report="## Verification\nerror"
    )
    state.statement_rating = {
        "semantic_match": {"score": 2, "reason": "wrong conclusion", "suggestion": "fix goal"},
        "correction": "import Mathlib\ntheorem good : True := by sorry",
    }

    ctx = CorrectionContext([{"key": "semantic_match", "max": 4}])
    dual = ctx.build(state, include_semantic_review=True)
    assert "## Semantic review" in dual
    assert "wrong conclusion" in dual
    assert "Rater suggested fix" in dual

    syntax_only = ctx.build(state, include_semantic_review=False)
    assert "## Semantic review" not in syntax_only
    assert "## Code verification" in syntax_only
