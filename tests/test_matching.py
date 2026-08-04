import pytest

from difftrial import (
    BaselineExpectation,
    BaselineResult,
    MismatchCode,
    ObservedOutcome,
    PytestPhase,
    StructuredObservation,
    match_baseline,
)


TEST_ID = "tests/test_example.py::test_value"


def make_expectation(**overrides: object) -> BaselineExpectation:
    values: dict[str, object] = {
        "test_id": TEST_ID,
        "phase": PytestPhase.CALL,
        "outcome": ObservedOutcome.FAILED,
    }
    values.update(overrides)
    return BaselineExpectation(**values)


def make_observation(**overrides: object) -> StructuredObservation:
    values: dict[str, object] = {
        "test_id": TEST_ID,
        "phase": PytestPhase.CALL,
        "outcome": ObservedOutcome.FAILED,
    }
    values.update(overrides)
    return StructuredObservation(**values)


def test_complete_baseline_match() -> None:
    expectation = make_expectation(
        exception_category="AssertionError",
        assertion_signature="left == right",
        required_output_fragments=("expected fragment", "another fragment"),
        forbidden_output_fragments=("forbidden fragment",),
    )
    result = match_baseline(
        expectation,
        make_observation(
            exception_category="AssertionError",
            assertion_signature="left == right",
            output="expected fragment and another fragment",
        ),
    )

    assert result.result is BaselineResult.BASELINE_MATCH
    assert result.issues == ()


def test_minimal_baseline_match() -> None:
    result = match_baseline(make_expectation(), make_observation())

    assert result.result is BaselineResult.BASELINE_MATCH
    assert result.issues == ()


def test_unexpected_baseline_pass_is_distinct_from_mismatch() -> None:
    result = match_baseline(
        make_expectation(), make_observation(outcome=ObservedOutcome.PASSED)
    )

    assert result.result is BaselineResult.BASELINE_PASS
    assert [issue.code for issue in result.issues] == [MismatchCode.OUTCOME_MISMATCH]


def test_pass_in_a_different_phase_is_a_mismatch_not_a_test_pass() -> None:
    result = match_baseline(
        make_expectation(),
        make_observation(phase=PytestPhase.SETUP, outcome=ObservedOutcome.PASSED),
    )

    assert result.result is BaselineResult.BASELINE_MISMATCH
    assert [issue.code for issue in result.issues] == [
        MismatchCode.PHASE_MISMATCH,
        MismatchCode.OUTCOME_MISMATCH,
    ]


@pytest.mark.parametrize(
    ("observation_overrides", "expected_code"),
    [
        ({"test_id": "tests/test_other.py::test_value"}, MismatchCode.TEST_ID_MISMATCH),
        ({"phase": PytestPhase.SETUP}, MismatchCode.PHASE_MISMATCH),
        ({"outcome": ObservedOutcome.ERROR}, MismatchCode.OUTCOME_MISMATCH),
        (
            {"exception_category": "TypeError"},
            MismatchCode.EXCEPTION_CATEGORY_MISMATCH,
        ),
        (
            {"assertion_signature": "right == left"},
            MismatchCode.ASSERTION_SIGNATURE_MISMATCH,
        ),
        ({"output": ""}, MismatchCode.REQUIRED_FRAGMENT_MISSING),
        ({"output": "needle secret"}, MismatchCode.FORBIDDEN_FRAGMENT_PRESENT),
    ],
)
def test_each_mismatch_category_is_reported(
    observation_overrides: dict[str, object], expected_code: MismatchCode
) -> None:
    expectation = make_expectation(
        exception_category="AssertionError",
        assertion_signature="left == right",
        required_output_fragments=("needle",),
        forbidden_output_fragments=("secret",),
    )
    observation_values: dict[str, object] = {
        "exception_category": "AssertionError",
        "assertion_signature": "left == right",
        "output": "needle",
    }
    observation_values.update(observation_overrides)
    observation = make_observation(**observation_values)
    result = match_baseline(expectation, observation)

    assert result.result is BaselineResult.BASELINE_MISMATCH
    assert [issue.code for issue in result.issues] == [expected_code]


def test_multiple_mismatches_are_accumulated_in_stable_order() -> None:
    expectation = make_expectation(
        exception_category="AssertionError",
        assertion_signature="left == right",
        required_output_fragments=("needle",),
        forbidden_output_fragments=("secret",),
    )
    result = match_baseline(
        expectation,
        make_observation(
            test_id="tests/test_other.py::test_value",
            phase=PytestPhase.SETUP,
            outcome=ObservedOutcome.ERROR,
            exception_category="TypeError",
            assertion_signature="right == left",
            output="secret",
        ),
    )

    assert result.result is BaselineResult.BASELINE_MISMATCH
    assert [issue.code for issue in result.issues] == [
        MismatchCode.TEST_ID_MISMATCH,
        MismatchCode.PHASE_MISMATCH,
        MismatchCode.OUTCOME_MISMATCH,
        MismatchCode.EXCEPTION_CATEGORY_MISMATCH,
        MismatchCode.ASSERTION_SIGNATURE_MISMATCH,
        MismatchCode.REQUIRED_FRAGMENT_MISSING,
        MismatchCode.FORBIDDEN_FRAGMENT_PRESENT,
    ]


def test_fragments_are_exact_and_case_sensitive() -> None:
    expectation = make_expectation(
        required_output_fragments=("Needle",),
        forbidden_output_fragments=("Secret",),
    )
    result = match_baseline(expectation, make_observation(output="needle secret"))

    assert result.result is BaselineResult.BASELINE_MISMATCH
    assert [issue.code for issue in result.issues] == [
        MismatchCode.REQUIRED_FRAGMENT_MISSING
    ]
