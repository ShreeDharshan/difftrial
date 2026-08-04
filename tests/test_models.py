from dataclasses import FrozenInstanceError

import pytest

from difftrial import (
    BaselineEvaluation,
    BaselineExpectation,
    BaselineResult,
    CandidateResult,
    MismatchCode,
    MismatchIssue,
    ObservedOutcome,
    OverallVerdict,
    PytestPhase,
    RegressionResult,
    StructuredObservation,
)


def make_expectation(**overrides: object) -> BaselineExpectation:
    values: dict[str, object] = {
        "test_id": "tests/test_example.py::test_value",
        "phase": PytestPhase.CALL,
        "outcome": ObservedOutcome.FAILED,
    }
    values.update(overrides)
    return BaselineExpectation(**values)


def test_models_are_public_and_result_enums_are_complete() -> None:
    assert BaselineResult.BASELINE_INFRA_ERROR.value == "BASELINE_INFRA_ERROR"
    assert CandidateResult.CANDIDATE_PASS.value == "CANDIDATE_PASS"
    assert RegressionResult.REGRESSION_INCONCLUSIVE.value == "REGRESSION_INCONCLUSIVE"
    assert OverallVerdict.VERIFIED_TRANSITION.value == "VERIFIED_TRANSITION"
    assert MismatchCode.TEST_ID_MISMATCH.value == "test_id_mismatch"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("test_id", ""),
        ("test_id", "   "),
        ("required_output_fragments", ("",)),
        ("required_output_fragments", ("   ",)),
        ("forbidden_output_fragments", ("",)),
        ("forbidden_output_fragments", ("\t",)),
        ("required_output_fragments", ("same", "same")),
        ("forbidden_output_fragments", ("same", "same")),
    ],
)
def test_expectation_rejects_empty_or_duplicate_values(
    field: str, value: object
) -> None:
    with pytest.raises(ValueError):
        make_expectation(**{field: value})


def test_expectation_rejects_required_forbidden_overlap() -> None:
    with pytest.raises(ValueError, match="both required and forbidden"):
        make_expectation(
            required_output_fragments=("same",),
            forbidden_output_fragments=("same",),
        )


def test_expectation_rejects_unordered_fragment_inputs() -> None:
    with pytest.raises(TypeError, match="list or tuple"):
        make_expectation(required_output_fragments={"first", "second"})


@pytest.mark.parametrize(
    "outcome", [ObservedOutcome.PASSED, ObservedOutcome.SKIPPED]
)
def test_expectation_requires_a_red_outcome(outcome: ObservedOutcome) -> None:
    with pytest.raises(ValueError, match="failed or error"):
        make_expectation(outcome=outcome)


def test_baseline_evaluation_rejects_inconsistent_issue_sets() -> None:
    issue = MismatchIssue(
        MismatchCode.OUTCOME_MISMATCH,
        expected=ObservedOutcome.FAILED.value,
        observed=ObservedOutcome.PASSED.value,
    )

    with pytest.raises(ValueError, match="cannot contain"):
        BaselineEvaluation(BaselineResult.BASELINE_MATCH, (issue,))
    with pytest.raises(ValueError, match="at least one"):
        BaselineEvaluation(BaselineResult.BASELINE_MISMATCH)


def test_models_are_frozen_and_fragment_inputs_are_copied() -> None:
    required = ["needle"]
    expectation = make_expectation(required_output_fragments=required)
    required.append("later")

    assert expectation.required_output_fragments == ("needle",)
    with pytest.raises(FrozenInstanceError):
        expectation.test_id = "other"  # type: ignore[misc]

    observation = StructuredObservation(
        test_id=expectation.test_id,
        phase=expectation.phase,
        outcome=expectation.outcome,
    )
    with pytest.raises(FrozenInstanceError):
        observation.output = "changed"  # type: ignore[misc]
