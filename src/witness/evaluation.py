"""Deterministic, fail-closed evaluation of one bounded transition."""

from __future__ import annotations

from dataclasses import dataclass

from .matching import match_baseline
from .models import (
    BaselineEvaluation,
    BaselineExpectation,
    BaselineResult,
    CandidateResult,
    ObservedOutcome,
    OverallVerdict,
    PytestPhase,
    RegressionResult,
    StructuredObservation,
)
from .pytest_execution import (
    PytestExecutionError,
    PytestExecutionResult,
    PytestExecutionStatus,
    regression_run_from_execution,
    select_observation,
)
from .regression import (
    RegressionComparison,
    RegressionRun,
    compare_regression,
)


_ORDINARY_STATUSES = frozenset(
    {PytestExecutionStatus.SUCCESS, PytestExecutionStatus.TEST_FAILURE}
)
_RUNTIME_PHASES = frozenset(
    {PytestPhase.SETUP, PytestPhase.CALL, PytestPhase.TEARDOWN}
)


@dataclass(frozen=True, slots=True)
class TransitionEvaluation:
    """All component results and the bounded overall verification verdict."""

    baseline: BaselineEvaluation
    candidate: CandidateResult
    regression: RegressionComparison
    verdict: OverallVerdict

    def __post_init__(self) -> None:
        if not isinstance(self.baseline, BaselineEvaluation):
            raise TypeError("baseline must be a BaselineEvaluation")
        if not isinstance(self.candidate, CandidateResult):
            raise TypeError("candidate must be a CandidateResult")
        if not isinstance(self.regression, RegressionComparison):
            raise TypeError("regression must be a RegressionComparison")
        if not isinstance(self.verdict, OverallVerdict):
            raise TypeError("verdict must be an OverallVerdict")

        expected_verdict = (
            OverallVerdict.VERIFIED_TRANSITION
            if (
                self.baseline.result is BaselineResult.BASELINE_MATCH
                and self.candidate is CandidateResult.CANDIDATE_PASS
                and self.regression.result is RegressionResult.REGRESSION_PASS
            )
            else OverallVerdict.NOT_VERIFIED
        )
        if self.verdict is not expected_verdict:
            raise ValueError("verdict does not agree with transition components")


def _incomplete_empty_run() -> RegressionRun:
    return RegressionRun(
        observations=(),
        collection_completed=False,
        execution_completed=False,
    )


def _runtime_ids(execution: PytestExecutionResult) -> frozenset[str]:
    return frozenset(
        observation.test_id
        for observation in execution.observations
        if observation.phase in _RUNTIME_PHASES
    )


def _status_matches_observations(execution: PytestExecutionResult) -> bool:
    if execution.status not in _ORDINARY_STATUSES:
        return False
    if any(
        observation.phase is PytestPhase.COLLECTION
        and observation.outcome in {ObservedOutcome.FAILED, ObservedOutcome.ERROR}
        for observation in execution.observations
    ):
        return False
    has_runtime_failure = any(
        observation.phase in _RUNTIME_PHASES
        and observation.outcome in {ObservedOutcome.FAILED, ObservedOutcome.ERROR}
        for observation in execution.observations
    )
    return has_runtime_failure == (
        execution.status is PytestExecutionStatus.TEST_FAILURE
    )


def _runtime_lifecycles_complete(execution: PytestExecutionResult) -> bool:
    for test_id in _runtime_ids(execution):
        phases = {
            observation.phase
            for observation in execution.observations
            if observation.test_id == test_id
            and observation.phase in _RUNTIME_PHASES
        }
        if not {PytestPhase.SETUP, PytestPhase.TEARDOWN} <= phases:
            return False
    return True


def _targeted_observation(
    expectation: BaselineExpectation,
    execution: PytestExecutionResult,
) -> StructuredObservation | None:
    if not _status_matches_observations(execution):
        return None
    if not execution.collection_completed or not execution.execution_completed:
        return None
    if _runtime_ids(execution) != frozenset({expectation.test_id}):
        return None
    if not _runtime_lifecycles_complete(execution):
        return None
    try:
        return select_observation(execution, expectation.test_id)
    except PytestExecutionError:
        return None


def _evaluate_baseline(
    expectation: BaselineExpectation,
    execution: PytestExecutionResult,
) -> BaselineEvaluation:
    observation = _targeted_observation(expectation, execution)
    if observation is None:
        return BaselineEvaluation(BaselineResult.BASELINE_INFRA_ERROR)
    return match_baseline(expectation, observation)


def _evaluate_candidate(
    expectation: BaselineExpectation,
    execution: PytestExecutionResult,
) -> CandidateResult:
    observation = _targeted_observation(expectation, execution)
    if observation is None:
        return CandidateResult.CANDIDATE_INFRA_ERROR
    if observation.outcome is not ObservedOutcome.PASSED:
        return CandidateResult.CANDIDATE_FAIL
    if (
        execution.status is PytestExecutionStatus.SUCCESS
        and observation.phase is PytestPhase.CALL
    ):
        return CandidateResult.CANDIDATE_PASS
    return CandidateResult.CANDIDATE_INFRA_ERROR


def _regression_run_or_incomplete(
    execution: PytestExecutionResult,
) -> RegressionRun:
    try:
        regression_run = regression_run_from_execution(execution)
    except PytestExecutionError:
        return _incomplete_empty_run()

    if (
        not _status_matches_observations(execution)
        or not _runtime_lifecycles_complete(execution)
    ):
        return RegressionRun(
            observations=regression_run.observations,
            collection_completed=False,
            execution_completed=False,
        )
    return regression_run


def evaluate_transition(
    expectation: BaselineExpectation,
    base_targeted_execution: PytestExecutionResult,
    candidate_targeted_execution: PytestExecutionResult,
    base_regression_execution: PytestExecutionResult,
    candidate_regression_execution: PytestExecutionResult,
) -> TransitionEvaluation:
    """Evaluate one structured base/candidate transition without execution."""

    if not isinstance(expectation, BaselineExpectation):
        raise TypeError("expectation must be a BaselineExpectation")
    executions = (
        base_targeted_execution,
        candidate_targeted_execution,
        base_regression_execution,
        candidate_regression_execution,
    )
    if any(not isinstance(execution, PytestExecutionResult) for execution in executions):
        raise TypeError("all executions must be PytestExecutionResult values")

    baseline = _evaluate_baseline(expectation, base_targeted_execution)
    candidate = _evaluate_candidate(expectation, candidate_targeted_execution)
    regression = compare_regression(
        _regression_run_or_incomplete(base_regression_execution),
        _regression_run_or_incomplete(candidate_regression_execution),
    )
    verdict = (
        OverallVerdict.VERIFIED_TRANSITION
        if (
            baseline.result is BaselineResult.BASELINE_MATCH
            and candidate is CandidateResult.CANDIDATE_PASS
            and regression.result is RegressionResult.REGRESSION_PASS
        )
        else OverallVerdict.NOT_VERIFIED
    )
    return TransitionEvaluation(
        baseline=baseline,
        candidate=candidate,
        regression=regression,
        verdict=verdict,
    )


__all__ = ["TransitionEvaluation", "evaluate_transition"]
