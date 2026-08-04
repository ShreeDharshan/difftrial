"""Deterministic matching of structured baseline observations."""

from enum import Enum

from .models import (
    BaselineEvaluation,
    BaselineExpectation,
    BaselineResult,
    MismatchCode,
    MismatchIssue,
    ObservedOutcome,
    StructuredObservation,
)


def _stable_value(value: object | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, Enum):
        return str(value.value)
    return str(value)


def match_baseline(
    expectation: BaselineExpectation,
    observation: StructuredObservation,
) -> BaselineEvaluation:
    """Compare one structured observation against one exact baseline contract.

    The function performs only exact, case-sensitive comparisons. It never
    creates an infrastructure result; that result belongs to a future
    execution layer.
    """

    issues: list[MismatchIssue] = []

    if observation.test_id != expectation.test_id:
        issues.append(
            MismatchIssue(
                MismatchCode.TEST_ID_MISMATCH,
                expected=expectation.test_id,
                observed=observation.test_id,
            )
        )
    if observation.phase != expectation.phase:
        issues.append(
            MismatchIssue(
                MismatchCode.PHASE_MISMATCH,
                expected=_stable_value(expectation.phase),
                observed=_stable_value(observation.phase),
            )
        )
    if observation.outcome != expectation.outcome:
        issues.append(
            MismatchIssue(
                MismatchCode.OUTCOME_MISMATCH,
                expected=_stable_value(expectation.outcome),
                observed=_stable_value(observation.outcome),
            )
        )
    if expectation.exception_category is not None and (
        observation.exception_category != expectation.exception_category
    ):
        issues.append(
            MismatchIssue(
                MismatchCode.EXCEPTION_CATEGORY_MISMATCH,
                expected=expectation.exception_category,
                observed=observation.exception_category,
            )
        )
    if expectation.assertion_signature is not None and (
        observation.assertion_signature != expectation.assertion_signature
    ):
        issues.append(
            MismatchIssue(
                MismatchCode.ASSERTION_SIGNATURE_MISMATCH,
                expected=expectation.assertion_signature,
                observed=observation.assertion_signature,
            )
        )

    for fragment in expectation.required_output_fragments:
        if fragment not in observation.output:
            issues.append(
                MismatchIssue(
                    MismatchCode.REQUIRED_FRAGMENT_MISSING,
                    expected="present",
                    observed="absent",
                    fragment=fragment,
                )
            )
    for fragment in expectation.forbidden_output_fragments:
        if fragment in observation.output:
            issues.append(
                MismatchIssue(
                    MismatchCode.FORBIDDEN_FRAGMENT_PRESENT,
                    expected="absent",
                    observed="present",
                    fragment=fragment,
                )
            )

    # A pass from the selected test is always a distinct baseline result. The
    # expectation model prevents a passing baseline from being configured as
    # a successful match, while this branch preserves that invariant at the
    # matching boundary.
    if (
        observation.test_id == expectation.test_id
        and observation.phase == expectation.phase
        and observation.outcome == ObservedOutcome.PASSED
    ):
        result = BaselineResult.BASELINE_PASS
    elif issues:
        result = BaselineResult.BASELINE_MISMATCH
    else:
        result = BaselineResult.BASELINE_MATCH

    return BaselineEvaluation(result=result, issues=tuple(issues))


__all__ = ["match_baseline"]
