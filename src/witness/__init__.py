"""Provisional domain models for bounded regression-transition evidence."""

from .matching import match_baseline
from .git_inspection import (
    GitErrorCode,
    GitInspectionError,
    RevisionSelection,
    inspect_revisions,
)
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
from .worktrees import (
    PreparedWorktrees,
    WorktreeError,
    WorktreeErrorCode,
    prepare_worktrees,
)

__all__ = [
    "BaselineEvaluation",
    "BaselineExpectation",
    "BaselineMatchResult",
    "BaselineResult",
    "CandidateResult",
    "GitErrorCode",
    "GitInspectionError",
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
    "RevisionSelection",
    "compare_regression",
    "inspect_revisions",
    "match_baseline",
    "PreparedWorktrees",
    "WorktreeError",
    "WorktreeErrorCode",
    "prepare_worktrees",
]
