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
    "StructuredObservation",
    "match_baseline",
]
