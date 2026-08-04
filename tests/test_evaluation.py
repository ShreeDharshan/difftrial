from dataclasses import FrozenInstanceError

import pytest

import difftrial.evaluation as evaluation_module
from difftrial import (
    BaselineExpectation,
    BaselineResult,
    CandidateResult,
    ObservedOutcome,
    OverallVerdict,
    PytestExecutionResult,
    PytestExecutionStatus,
    PytestPhase,
    RegressionResult,
    StructuredObservation,
    TransitionEvaluation,
    evaluate_transition,
)


TEST_ID = "tests/test_example.py::test_value"
OTHER_ID = "tests/test_other.py::test_other"


def make_expectation(**overrides: object) -> BaselineExpectation:
    values: dict[str, object] = {
        "test_id": TEST_ID,
        "phase": PytestPhase.CALL,
        "outcome": ObservedOutcome.FAILED,
        "exception_category": "AssertionError",
        "assertion_signature": "assert value",
        "required_output_fragments": ("needle",),
    }
    values.update(overrides)
    return BaselineExpectation(**values)


def observation(
    test_id: str = TEST_ID,
    phase: PytestPhase = PytestPhase.CALL,
    outcome: ObservedOutcome = ObservedOutcome.PASSED,
    *,
    exception_category: str | None = None,
    assertion_signature: str | None = None,
    output: str = "",
) -> StructuredObservation:
    return StructuredObservation(
        test_id,
        phase,
        outcome,
        exception_category,
        assertion_signature,
        output,
    )


_RETURNCODES = {
    PytestExecutionStatus.SUCCESS: 0,
    PytestExecutionStatus.TEST_FAILURE: 1,
    PytestExecutionStatus.COLLECTION_FAILURE: 2,
    PytestExecutionStatus.PYTEST_INTERNAL_FAILURE: 3,
    PytestExecutionStatus.PYTEST_USAGE_FAILURE: 4,
    PytestExecutionStatus.NO_TESTS_COLLECTED: 5,
    PytestExecutionStatus.INTERRUPTED: 2,
}


def execution(
    *observations: StructuredObservation,
    status: PytestExecutionStatus = PytestExecutionStatus.SUCCESS,
    collection_completed: bool = True,
    execution_completed: bool = True,
) -> PytestExecutionResult:
    return PytestExecutionResult(
        status=status,
        observations=observations,
        collection_completed=collection_completed,
        execution_completed=execution_completed,
        returncode=_RETURNCODES[status],
    )


def targeted_failure(*extra: StructuredObservation) -> PytestExecutionResult:
    return execution(
        observation(phase=PytestPhase.SETUP),
        observation(
            outcome=ObservedOutcome.FAILED,
            exception_category="AssertionError",
            assertion_signature="assert value",
            output="needle",
        ),
        observation(phase=PytestPhase.TEARDOWN),
        *extra,
        status=PytestExecutionStatus.TEST_FAILURE,
    )


def targeted_pass(*extra: StructuredObservation) -> PytestExecutionResult:
    return execution(
        observation(phase=PytestPhase.SETUP),
        observation(phase=PytestPhase.CALL),
        observation(phase=PytestPhase.TEARDOWN),
        *extra,
    )


def regression_pass(*test_ids: str) -> PytestExecutionResult:
    ids = test_ids or (TEST_ID,)
    return execution(
        *(
            observation(test_id=test_id, phase=phase)
            for test_id in ids
            for phase in (
                PytestPhase.SETUP,
                PytestPhase.CALL,
                PytestPhase.TEARDOWN,
            )
        )
    )


def verified_inputs() -> tuple[
    BaselineExpectation,
    PytestExecutionResult,
    PytestExecutionResult,
    PytestExecutionResult,
    PytestExecutionResult,
]:
    return (
        make_expectation(),
        targeted_failure(),
        targeted_pass(),
        regression_pass(),
        regression_pass(),
    )


def test_complete_verified_transition() -> None:
    result = evaluate_transition(*verified_inputs())

    assert result.baseline.result is BaselineResult.BASELINE_MATCH
    assert result.candidate is CandidateResult.CANDIDATE_PASS
    assert result.regression.result is RegressionResult.REGRESSION_PASS
    assert result.verdict is OverallVerdict.VERIFIED_TRANSITION


def test_baseline_mismatch_and_unexpected_pass_are_not_verified() -> None:
    expectation, base, candidate, base_regression, candidate_regression = (
        verified_inputs()
    )
    mismatch_observations = list(base.observations)
    mismatch_observations[1] = observation(
        outcome=ObservedOutcome.FAILED,
        exception_category="TypeError",
        assertion_signature="assert value",
        output="needle",
    )
    mismatch = execution(
        *mismatch_observations,
        status=PytestExecutionStatus.TEST_FAILURE,
    )
    mismatch_result = evaluate_transition(
        expectation, mismatch, candidate, base_regression, candidate_regression
    )
    assert mismatch_result.baseline.result is BaselineResult.BASELINE_MISMATCH
    assert mismatch_result.verdict is OverallVerdict.NOT_VERIFIED

    pass_result = evaluate_transition(
        expectation,
        targeted_pass(),
        candidate,
        base_regression,
        candidate_regression,
    )
    assert pass_result.baseline.result is BaselineResult.BASELINE_PASS
    assert pass_result.verdict is OverallVerdict.NOT_VERIFIED


@pytest.mark.parametrize(
    "status",
    [
        PytestExecutionStatus.COLLECTION_FAILURE,
        PytestExecutionStatus.INTERRUPTED,
        PytestExecutionStatus.PYTEST_INTERNAL_FAILURE,
        PytestExecutionStatus.PYTEST_USAGE_FAILURE,
        PytestExecutionStatus.NO_TESTS_COLLECTED,
    ],
)
def test_baseline_infrastructure_statuses_fail_closed(
    status: PytestExecutionStatus,
) -> None:
    expectation, _base, candidate, base_regression, candidate_regression = (
        verified_inputs()
    )
    incomplete = status is not PytestExecutionStatus.NO_TESTS_COLLECTED
    result = evaluate_transition(
        expectation,
        execution(
            status=status,
            collection_completed=not incomplete,
            execution_completed=not incomplete,
        ),
        candidate,
        base_regression,
        candidate_regression,
    )

    assert result.baseline.result is BaselineResult.BASELINE_INFRA_ERROR
    assert result.verdict is OverallVerdict.NOT_VERIFIED


def test_incomplete_baseline_fails_closed() -> None:
    expectation, _base, candidate, base_regression, candidate_regression = (
        verified_inputs()
    )
    result = evaluate_transition(
        expectation,
        execution(
            observation(outcome=ObservedOutcome.FAILED),
            status=PytestExecutionStatus.TEST_FAILURE,
            execution_completed=False,
        ),
        candidate,
        base_regression,
        candidate_regression,
    )

    assert result.baseline.result is BaselineResult.BASELINE_INFRA_ERROR


def test_targeted_status_and_lifecycle_must_agree() -> None:
    expectation, base, candidate, base_regression, candidate_regression = (
        verified_inputs()
    )
    successful_status_with_failure = execution(
        *base.observations,
        status=PytestExecutionStatus.SUCCESS,
    )
    failed_status_with_pass = execution(
        *candidate.observations,
        status=PytestExecutionStatus.TEST_FAILURE,
    )
    missing_teardown = execution(
        observation(phase=PytestPhase.SETUP),
        observation(phase=PytestPhase.CALL),
    )

    contradictory = evaluate_transition(
        expectation,
        successful_status_with_failure,
        failed_status_with_pass,
        base_regression,
        candidate_regression,
    )
    incomplete = evaluate_transition(
        expectation,
        base,
        missing_teardown,
        base_regression,
        candidate_regression,
    )

    assert contradictory.baseline.result is BaselineResult.BASELINE_INFRA_ERROR
    assert contradictory.candidate is CandidateResult.CANDIDATE_INFRA_ERROR
    assert incomplete.candidate is CandidateResult.CANDIDATE_INFRA_ERROR


@pytest.mark.parametrize(
    ("candidate_execution", "expected"),
    [
        (targeted_pass(), CandidateResult.CANDIDATE_PASS),
        (
            targeted_failure(),
            CandidateResult.CANDIDATE_FAIL,
        ),
        (
            execution(
                observation(phase=PytestPhase.SETUP),
                observation(outcome=ObservedOutcome.SKIPPED),
                observation(phase=PytestPhase.TEARDOWN),
            ),
            CandidateResult.CANDIDATE_FAIL,
        ),
        (
            execution(status=PytestExecutionStatus.NO_TESTS_COLLECTED),
            CandidateResult.CANDIDATE_INFRA_ERROR,
        ),
    ],
)
def test_candidate_result_rules(
    candidate_execution: PytestExecutionResult,
    expected: CandidateResult,
) -> None:
    expectation, base, _candidate, base_regression, candidate_regression = (
        verified_inputs()
    )
    result = evaluate_transition(
        expectation,
        base,
        candidate_execution,
        base_regression,
        candidate_regression,
    )

    assert result.candidate is expected
    if expected is not CandidateResult.CANDIDATE_PASS:
        assert result.verdict is OverallVerdict.NOT_VERIFIED


def test_targeted_runtime_ids_ignore_collection_only_ids() -> None:
    expectation, _base, _candidate, base_regression, candidate_regression = (
        verified_inputs()
    )
    collection_only = observation(
        OTHER_ID,
        PytestPhase.COLLECTION,
        ObservedOutcome.PASSED,
    )
    result = evaluate_transition(
        expectation,
        targeted_failure(collection_only),
        targeted_pass(collection_only),
        base_regression,
        candidate_regression,
    )

    assert result.baseline.result is BaselineResult.BASELINE_MATCH
    assert result.candidate is CandidateResult.CANDIDATE_PASS


@pytest.mark.parametrize("extra_id", [None, OTHER_ID])
def test_missing_or_extra_targeted_ids_are_infrastructure(
    extra_id: str | None,
) -> None:
    expectation, base, candidate, base_regression, candidate_regression = (
        verified_inputs()
    )
    if extra_id is None:
        base = execution(status=PytestExecutionStatus.SUCCESS)
        candidate = execution(status=PytestExecutionStatus.SUCCESS)
    else:
        base = targeted_failure(observation(test_id=extra_id))
        candidate = targeted_pass(observation(test_id=extra_id))

    result = evaluate_transition(
        expectation, base, candidate, base_regression, candidate_regression
    )
    assert result.baseline.result is BaselineResult.BASELINE_INFRA_ERROR
    assert result.candidate is CandidateResult.CANDIDATE_INFRA_ERROR


def test_ambiguous_targeted_lifecycle_fails_closed() -> None:
    expectation, _base, candidate, base_regression, candidate_regression = (
        verified_inputs()
    )
    ambiguous = execution(
        observation(phase=PytestPhase.SETUP, outcome=ObservedOutcome.ERROR),
        observation(outcome=ObservedOutcome.FAILED),
        status=PytestExecutionStatus.TEST_FAILURE,
    )
    result = evaluate_transition(
        expectation, ambiguous, candidate, base_regression, candidate_regression
    )

    assert result.baseline.result is BaselineResult.BASELINE_INFRA_ERROR


def test_regression_pass_introduction_and_inconclusive_results() -> None:
    expectation, base, candidate, _base_regression, _candidate_regression = (
        verified_inputs()
    )
    introduced = execution(
        observation(outcome=ObservedOutcome.FAILED),
        status=PytestExecutionStatus.TEST_FAILURE,
    )
    introduced_result = evaluate_transition(
        expectation,
        base,
        candidate,
        regression_pass(),
        introduced,
    )
    assert introduced_result.regression.result is RegressionResult.REGRESSION_INTRODUCED
    assert introduced_result.verdict is OverallVerdict.NOT_VERIFIED

    incomplete = execution(
        observation(),
        status=PytestExecutionStatus.TEST_FAILURE,
        execution_completed=False,
    )
    inconclusive_result = evaluate_transition(
        expectation,
        base,
        candidate,
        incomplete,
        regression_pass(),
    )
    assert (
        inconclusive_result.regression.result
        is RegressionResult.REGRESSION_INCONCLUSIVE
    )


def test_ambiguous_regression_conversion_uses_empty_incomplete_run() -> None:
    expectation, base, candidate, _base_regression, _candidate_regression = (
        verified_inputs()
    )
    ambiguous = execution(
        observation(phase=PytestPhase.SETUP, outcome=ObservedOutcome.ERROR),
        observation(outcome=ObservedOutcome.FAILED),
        status=PytestExecutionStatus.TEST_FAILURE,
    )
    result = evaluate_transition(
        expectation,
        base,
        candidate,
        ambiguous,
        regression_pass(),
    )

    assert result.regression.result is RegressionResult.REGRESSION_INCONCLUSIVE
    assert result.regression.inconclusive_reasons


def test_regression_status_must_agree_with_observations() -> None:
    expectation, base, candidate, _base_regression, candidate_regression = (
        verified_inputs()
    )
    unexplained_failure_status = execution(
        observation(),
        status=PytestExecutionStatus.TEST_FAILURE,
    )

    result = evaluate_transition(
        expectation,
        base,
        candidate,
        unexplained_failure_status,
        candidate_regression,
    )

    assert result.regression.result is RegressionResult.REGRESSION_INCONCLUSIVE
    assert result.verdict is OverallVerdict.NOT_VERIFIED

    incomplete_lifecycle = execution(observation())
    lifecycle_result = evaluate_transition(
        expectation,
        base,
        candidate,
        incomplete_lifecycle,
        candidate_regression,
    )
    assert (
        lifecycle_result.regression.result
        is RegressionResult.REGRESSION_INCONCLUSIVE
    )


def test_unexpected_internal_errors_are_not_hidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_selection(
        _execution: PytestExecutionResult,
        _test_id: str,
    ) -> StructuredObservation:
        raise RuntimeError("unexpected evaluator defect")

    monkeypatch.setattr(evaluation_module, "select_observation", fail_selection)

    with pytest.raises(RuntimeError, match="unexpected evaluator defect"):
        evaluate_transition(*verified_inputs())


def test_collection_only_regression_ids_are_excluded() -> None:
    expectation, base, candidate, _base_regression, _candidate_regression = (
        verified_inputs()
    )
    base_regression = execution(
        *regression_pass().observations,
        observation(OTHER_ID, PytestPhase.COLLECTION, ObservedOutcome.PASSED),
    )
    candidate_regression = execution(
        *regression_pass().observations,
        observation(OTHER_ID, PytestPhase.COLLECTION, ObservedOutcome.PASSED),
    )
    result = evaluate_transition(
        expectation,
        base,
        candidate,
        base_regression,
        candidate_regression,
    )

    assert result.regression.result is RegressionResult.REGRESSION_PASS
    assert result.regression.shared_transitions[0].test_id == TEST_ID
    assert result.regression.added_test_ids == ()
    assert result.regression.removed_test_ids == ()


def test_collection_error_cannot_hide_behind_ordinary_status() -> None:
    expectation, base, candidate, _base_regression, candidate_regression = (
        verified_inputs()
    )
    contradictory = execution(
        observation(),
        observation(OTHER_ID, PytestPhase.COLLECTION, ObservedOutcome.ERROR),
    )

    result = evaluate_transition(
        expectation,
        base,
        candidate,
        contradictory,
        candidate_regression,
    )

    assert result.regression.result is RegressionResult.REGRESSION_INCONCLUSIVE


@pytest.mark.parametrize(
    "component",
    [
        "baseline_mismatch",
        "baseline_pass",
        "baseline_infra",
        "candidate_fail",
        "candidate_infra",
        "regression_introduced",
        "regression_inconclusive",
    ],
)
def test_every_nonideal_component_blocks_verified_verdict(component: str) -> None:
    expectation, base, candidate, base_regression, candidate_regression = (
        verified_inputs()
    )
    if component == "baseline_mismatch":
        changed = list(base.observations)
        changed[1] = observation(
            outcome=ObservedOutcome.FAILED,
            exception_category="TypeError",
            assertion_signature="assert value",
            output="needle",
        )
        base = execution(*changed, status=PytestExecutionStatus.TEST_FAILURE)
    elif component == "baseline_pass":
        base = targeted_pass()
    elif component == "baseline_infra":
        base = execution(status=PytestExecutionStatus.NO_TESTS_COLLECTED)
    elif component == "candidate_fail":
        candidate = execution(
            observation(outcome=ObservedOutcome.FAILED),
            status=PytestExecutionStatus.TEST_FAILURE,
        )
    elif component == "candidate_infra":
        candidate = execution(status=PytestExecutionStatus.NO_TESTS_COLLECTED)
    elif component == "regression_introduced":
        candidate_regression = execution(
            observation(outcome=ObservedOutcome.FAILED),
            status=PytestExecutionStatus.TEST_FAILURE,
        )
    elif component == "regression_inconclusive":
        base_regression = execution(
            observation(),
            status=PytestExecutionStatus.TEST_FAILURE,
            execution_completed=False,
        )

    result = evaluate_transition(
        expectation, base, candidate, base_regression, candidate_regression
    )
    assert result.verdict is OverallVerdict.NOT_VERIFIED


def test_transition_model_enforces_verdict_and_is_immutable() -> None:
    result = evaluate_transition(*verified_inputs())
    with pytest.raises(ValueError, match="verdict"):
        TransitionEvaluation(
            result.baseline,
            result.candidate,
            result.regression,
            OverallVerdict.NOT_VERIFIED,
        )
    with pytest.raises(FrozenInstanceError):
        result.verdict = OverallVerdict.NOT_VERIFIED  # type: ignore[misc]


def test_results_are_deterministically_ordered() -> None:
    expectation, base, candidate, _base_regression, _candidate_regression = (
        verified_inputs()
    )
    base_regression = regression_pass(OTHER_ID, TEST_ID)
    candidate_regression = regression_pass(TEST_ID, OTHER_ID)
    first = evaluate_transition(
        expectation,
        base,
        candidate,
        base_regression,
        candidate_regression,
    )
    second = evaluate_transition(
        expectation,
        base,
        candidate,
        candidate_regression,
        base_regression,
    )

    assert first == second
    assert [
        transition.test_id for transition in first.regression.shared_transitions
    ] == [TEST_ID, OTHER_ID]
