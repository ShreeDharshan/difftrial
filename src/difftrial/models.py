"""Immutable domain models for the bounded regression transition."""

from dataclasses import dataclass
from enum import Enum
from typing import TypeVar


class PytestPhase(str, Enum):
    """The pytest phase represented by an observation."""

    COLLECTION = "collection"
    SETUP = "setup"
    CALL = "call"
    TEARDOWN = "teardown"


class ObservedOutcome(str, Enum):
    """An outcome already structured by the execution layer."""

    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    SKIPPED = "skipped"


class BaselineResult(str, Enum):
    """Possible results for checking the baseline contract."""

    BASELINE_MATCH = "BASELINE_MATCH"
    BASELINE_MISMATCH = "BASELINE_MISMATCH"
    BASELINE_PASS = "BASELINE_PASS"
    BASELINE_INFRA_ERROR = "BASELINE_INFRA_ERROR"


class CandidateResult(str, Enum):
    """Reserved results for the candidate execution layer."""

    CANDIDATE_PASS = "CANDIDATE_PASS"
    CANDIDATE_FAIL = "CANDIDATE_FAIL"
    CANDIDATE_INFRA_ERROR = "CANDIDATE_INFRA_ERROR"


class RegressionResult(str, Enum):
    """Reserved results for shared regression comparison."""

    REGRESSION_PASS = "REGRESSION_PASS"
    REGRESSION_INTRODUCED = "REGRESSION_INTRODUCED"
    REGRESSION_INCONCLUSIVE = "REGRESSION_INCONCLUSIVE"


class OverallVerdict(str, Enum):
    """The eventual bounded verification verdict."""

    VERIFIED_TRANSITION = "VERIFIED_TRANSITION"
    NOT_VERIFIED = "NOT_VERIFIED"


class MismatchCode(str, Enum):
    """Stable codes for deterministic baseline-contract mismatches."""

    TEST_ID_MISMATCH = "test_id_mismatch"
    PHASE_MISMATCH = "phase_mismatch"
    OUTCOME_MISMATCH = "outcome_mismatch"
    EXCEPTION_CATEGORY_MISMATCH = "exception_category_mismatch"
    ASSERTION_SIGNATURE_MISMATCH = "assertion_signature_mismatch"
    REQUIRED_FRAGMENT_MISSING = "required_fragment_missing"
    FORBIDDEN_FRAGMENT_PRESENT = "forbidden_fragment_present"


_EnumT = TypeVar("_EnumT", bound=Enum)


def _require_enum(value: object, expected_type: type[_EnumT], field_name: str) -> _EnumT:
    if not isinstance(value, expected_type):
        raise TypeError(f"{field_name} must be a {expected_type.__name__}")
    return value


def _require_non_empty_string(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty")
    return value


def _optional_non_empty_string(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_non_empty_string(value, field_name)


def _normalise_fragments(value: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{field_name} must be a list or tuple of strings")
    fragments = tuple(value)

    for fragment in fragments:
        if not isinstance(fragment, str):
            raise TypeError(f"{field_name} must contain only strings")
        if not fragment.strip():
            raise ValueError(f"{field_name} must not contain empty fragments")
    if len(set(fragments)) != len(fragments):
        raise ValueError(f"{field_name} must not contain duplicate fragments")
    return fragments


@dataclass(frozen=True, slots=True)
class BaselineExpectation:
    """The exact failure contract expected from one selected test."""

    test_id: str
    phase: PytestPhase
    outcome: ObservedOutcome
    exception_category: str | None = None
    assertion_signature: str | None = None
    required_output_fragments: tuple[str, ...] = ()
    forbidden_output_fragments: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty_string(self.test_id, "test_id")
        _require_enum(self.phase, PytestPhase, "phase")
        _require_enum(self.outcome, ObservedOutcome, "outcome")

        exception_category = _optional_non_empty_string(
            self.exception_category, "exception_category"
        )
        assertion_signature = _optional_non_empty_string(
            self.assertion_signature, "assertion_signature"
        )
        required = _normalise_fragments(
            self.required_output_fragments, "required_output_fragments"
        )
        forbidden = _normalise_fragments(
            self.forbidden_output_fragments, "forbidden_output_fragments"
        )
        overlap = set(required) & set(forbidden)
        if overlap:
            raise ValueError("a fragment cannot be both required and forbidden")
        if self.outcome in (ObservedOutcome.PASSED, ObservedOutcome.SKIPPED):
            raise ValueError(
                "a baseline expectation must describe a failed or error outcome"
            )

        object.__setattr__(self, "exception_category", exception_category)
        object.__setattr__(self, "assertion_signature", assertion_signature)
        object.__setattr__(self, "required_output_fragments", required)
        object.__setattr__(self, "forbidden_output_fragments", forbidden)


@dataclass(frozen=True, slots=True)
class StructuredObservation:
    """Structured pytest information supplied to the deterministic matcher."""

    test_id: str
    phase: PytestPhase
    outcome: ObservedOutcome
    exception_category: str | None = None
    assertion_signature: str | None = None
    output: str = ""

    def __post_init__(self) -> None:
        _require_non_empty_string(self.test_id, "test_id")
        _require_enum(self.phase, PytestPhase, "phase")
        _require_enum(self.outcome, ObservedOutcome, "outcome")
        exception_category = _optional_non_empty_string(
            self.exception_category, "exception_category"
        )
        assertion_signature = _optional_non_empty_string(
            self.assertion_signature, "assertion_signature"
        )
        if not isinstance(self.output, str):
            raise TypeError("output must be a string")

        object.__setattr__(self, "exception_category", exception_category)
        object.__setattr__(self, "assertion_signature", assertion_signature)


@dataclass(frozen=True, slots=True)
class MismatchIssue:
    """One deterministic mismatch found while checking an expectation."""

    code: MismatchCode
    expected: str | None = None
    observed: str | None = None
    fragment: str | None = None

    def __post_init__(self) -> None:
        _require_enum(self.code, MismatchCode, "code")
        if self.expected is not None and not isinstance(self.expected, str):
            raise TypeError("expected must be a string or None")
        if self.observed is not None and not isinstance(self.observed, str):
            raise TypeError("observed must be a string or None")
        if self.fragment is not None and not isinstance(self.fragment, str):
            raise TypeError("fragment must be a string or None")


@dataclass(frozen=True, slots=True)
class BaselineEvaluation:
    """The baseline result and all issues found by the matcher."""

    result: BaselineResult
    issues: tuple[MismatchIssue, ...] = ()

    def __post_init__(self) -> None:
        _require_enum(self.result, BaselineResult, "result")
        issues = tuple(self.issues)
        if any(not isinstance(issue, MismatchIssue) for issue in issues):
            raise TypeError("issues must contain only MismatchIssue values")
        if self.result == BaselineResult.BASELINE_MATCH and issues:
            raise ValueError("BASELINE_MATCH cannot contain mismatch issues")
        if self.result == BaselineResult.BASELINE_MISMATCH and not issues:
            raise ValueError("BASELINE_MISMATCH must contain at least one issue")
        object.__setattr__(self, "issues", issues)


# The longer name is the primary API; this alias makes the return model easy to
# discover for callers looking for the baseline-match operation.
BaselineMatchResult = BaselineEvaluation


BaselineObservation = StructuredObservation


__all__ = [
    "BaselineEvaluation",
    "BaselineExpectation",
    "BaselineMatchResult",
    "BaselineObservation",
    "BaselineResult",
    "CandidateResult",
    "MismatchCode",
    "MismatchIssue",
    "ObservedOutcome",
    "OverallVerdict",
    "PytestPhase",
    "RegressionResult",
    "StructuredObservation",
]
