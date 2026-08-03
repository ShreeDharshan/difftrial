"""Immutable models and deterministic comparison for regression outcomes."""

from dataclasses import dataclass
from enum import Enum

from .models import ObservedOutcome, RegressionResult


class RegressionInconclusiveReason(str, Enum):
    """Stable codes explaining why a comparison cannot be a pass."""

    INCOMPLETE_RUN = "incomplete_run"
    NO_SHARED_TESTS = "no_shared_tests"
    BASE_TEST_REMOVED = "base_test_removed"
    ADDED_TEST_NONPASSING = "added_test_nonpassing"


def _require_enum(value: object, expected_type: type[Enum], field_name: str) -> None:
    if not isinstance(value, expected_type):
        raise TypeError(f"{field_name} must be a {expected_type.__name__}")


def _require_test_id(value: object, field_name: str = "test_id") -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty")
    return value


def _ordered_values(value: object, field_name: str) -> tuple[object, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{field_name} must be an ordered list or tuple")
    return tuple(value)


def _unique_ids(ids: tuple[str, ...], field_name: str) -> None:
    if len(set(ids)) != len(ids):
        raise ValueError(f"{field_name} must not contain duplicate test IDs")


@dataclass(frozen=True, slots=True)
class RegressionTestOutcome:
    """The final observed outcome for one regression test ID."""

    test_id: str
    outcome: ObservedOutcome

    def __post_init__(self) -> None:
        _require_test_id(self.test_id)
        _require_enum(self.outcome, ObservedOutcome, "outcome")


@dataclass(frozen=True, slots=True)
class RegressionRun:
    """An ordered, duplicate-free set of outcomes from one regression run."""

    observations: tuple[RegressionTestOutcome, ...]
    collection_completed: bool
    execution_completed: bool

    def __post_init__(self) -> None:
        observations = _ordered_values(self.observations, "observations")
        if not isinstance(self.collection_completed, bool):
            raise TypeError("collection_completed must be a bool")
        if not isinstance(self.execution_completed, bool):
            raise TypeError("execution_completed must be a bool")
        if any(
            not isinstance(observation, RegressionTestOutcome)
            for observation in observations
        ):
            raise TypeError("observations must contain RegressionTestOutcome values")
        ids = tuple(observation.test_id for observation in observations)
        _unique_ids(ids, "observations")
        object.__setattr__(self, "observations", observations)


@dataclass(frozen=True, slots=True)
class SharedTestTransition:
    """The base and candidate outcomes for one shared test ID."""

    test_id: str
    base_outcome: ObservedOutcome
    candidate_outcome: ObservedOutcome

    def __post_init__(self) -> None:
        _require_test_id(self.test_id)
        _require_enum(self.base_outcome, ObservedOutcome, "base_outcome")
        _require_enum(self.candidate_outcome, ObservedOutcome, "candidate_outcome")


@dataclass(frozen=True, slots=True)
class RegressionComparison:
    """The deterministic comparison result and its supporting evidence."""

    result: RegressionResult
    shared_transitions: tuple[SharedTestTransition, ...]
    added_test_ids: tuple[str, ...]
    removed_test_ids: tuple[str, ...]
    inconclusive_reasons: tuple[RegressionInconclusiveReason, ...]

    def __post_init__(self) -> None:
        _require_enum(self.result, RegressionResult, "result")

        transitions = _ordered_values(
            self.shared_transitions, "shared_transitions"
        )
        if any(
            not isinstance(transition, SharedTestTransition)
            for transition in transitions
        ):
            raise TypeError(
                "shared_transitions must contain SharedTestTransition values"
            )
        transition_ids = tuple(transition.test_id for transition in transitions)
        _unique_ids(transition_ids, "shared_transitions")

        added = tuple(
            _require_test_id(test_id, "added_test_ids")
            for test_id in _ordered_values(self.added_test_ids, "added_test_ids")
        )
        removed = tuple(
            _require_test_id(test_id, "removed_test_ids")
            for test_id in _ordered_values(self.removed_test_ids, "removed_test_ids")
        )
        _unique_ids(added, "added_test_ids")
        _unique_ids(removed, "removed_test_ids")

        reasons = _ordered_values(
            self.inconclusive_reasons, "inconclusive_reasons"
        )
        if any(
            not isinstance(reason, RegressionInconclusiveReason)
            for reason in reasons
        ):
            raise TypeError(
                "inconclusive_reasons must contain RegressionInconclusiveReason values"
            )
        reasons = tuple(reasons)
        if len(set(reasons)) != len(reasons):
            raise ValueError("inconclusive_reasons must not contain duplicates")

        if self.result == RegressionResult.REGRESSION_INCONCLUSIVE and not reasons:
            raise ValueError(
                "REGRESSION_INCONCLUSIVE must contain at least one reason"
            )
        if self.result == RegressionResult.REGRESSION_PASS and reasons:
            raise ValueError("REGRESSION_PASS cannot contain inconclusive reasons")

        object.__setattr__(self, "shared_transitions", transitions)
        object.__setattr__(self, "added_test_ids", added)
        object.__setattr__(self, "removed_test_ids", removed)
        object.__setattr__(self, "inconclusive_reasons", reasons)


def compare_regression(
    base_run: RegressionRun, candidate_run: RegressionRun
) -> RegressionComparison:
    """Compare two completed or incomplete regression runs by exact test ID."""

    base_by_id = {observation.test_id: observation for observation in base_run.observations}
    candidate_by_id = {
        observation.test_id: observation for observation in candidate_run.observations
    }

    base_ids = set(base_by_id)
    candidate_ids = set(candidate_by_id)
    shared_ids = sorted(base_ids & candidate_ids)
    added_ids = tuple(sorted(candidate_ids - base_ids))
    removed_ids = tuple(sorted(base_ids - candidate_ids))
    transitions = tuple(
        SharedTestTransition(
            test_id=test_id,
            base_outcome=base_by_id[test_id].outcome,
            candidate_outcome=candidate_by_id[test_id].outcome,
        )
        for test_id in shared_ids
    )

    introduced = any(
        transition.base_outcome == ObservedOutcome.PASSED
        and transition.candidate_outcome
        in {
            ObservedOutcome.FAILED,
            ObservedOutcome.ERROR,
            ObservedOutcome.SKIPPED,
        }
        for transition in transitions
    )

    reasons: list[RegressionInconclusiveReason] = []
    if not (
        base_run.collection_completed
        and base_run.execution_completed
        and candidate_run.collection_completed
        and candidate_run.execution_completed
    ):
        reasons.append(RegressionInconclusiveReason.INCOMPLETE_RUN)
    if not transitions:
        reasons.append(RegressionInconclusiveReason.NO_SHARED_TESTS)
    if removed_ids:
        reasons.append(RegressionInconclusiveReason.BASE_TEST_REMOVED)
    if any(
        candidate_by_id[test_id].outcome != ObservedOutcome.PASSED
        for test_id in added_ids
    ):
        reasons.append(RegressionInconclusiveReason.ADDED_TEST_NONPASSING)

    if introduced:
        result = RegressionResult.REGRESSION_INTRODUCED
    elif reasons:
        result = RegressionResult.REGRESSION_INCONCLUSIVE
    else:
        result = RegressionResult.REGRESSION_PASS

    return RegressionComparison(
        result=result,
        shared_transitions=transitions,
        added_test_ids=added_ids,
        removed_test_ids=removed_ids,
        inconclusive_reasons=tuple(reasons),
    )


__all__ = [
    "RegressionComparison",
    "RegressionInconclusiveReason",
    "RegressionRun",
    "RegressionTestOutcome",
    "SharedTestTransition",
    "compare_regression",
]
