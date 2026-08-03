"""Provisional domain models for bounded regression-transition evidence."""

from .matching import match_baseline
from .models import (
    BaselineEvaluation,
    BaselineExpectation,
    BaselineMatchResult,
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
from .regression import (
    RegressionComparison,
    RegressionInconclusiveReason,
    RegressionRun,
    RegressionTestOutcome,
    SharedTestTransition,
    compare_regression,
)

__all__ = [
    "BaselineEvaluation",
    "BaselineExpectation",
    "BaselineMatchResult",
    "BaselineResult",
    "CandidateResult",
    "MismatchCode",
    "MismatchIssue",
    "ObservedOutcome",
    "OverallVerdict",
    "PytestPhase",
    "RegressionResult",
    "RegressionComparison",
    "RegressionInconclusiveReason",
    "RegressionRun",
    "RegressionTestOutcome",
    "SharedTestTransition",
    "StructuredObservation",
    "compare_regression",
    "match_baseline",
]
