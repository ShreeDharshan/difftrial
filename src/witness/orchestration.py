"""Operational orchestration for one bounded trusted-local verification run."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import os
from pathlib import Path
import shutil
import unicodedata
from typing import Sequence

from .evaluation import TransitionEvaluation, evaluate_transition
from .evidence import (
    DEFAULT_EVIDENCE_SIZE_LIMIT_BYTES,
    EvidenceOverlay,
    apply_evidence_overlay,
    verify_evidence_overlay,
)
from .git_inspection import RevisionSelection, inspect_revisions
from .models import BaselineExpectation
from .pytest_execution import (
    DEFAULT_PYTEST_OUTPUT_LIMIT_BYTES,
    DEFAULT_PYTEST_TIMEOUT_SECONDS,
    PytestExecutionError,
    PytestExecutionResult,
    run_pytest,
)
from .worktrees import (
    PreparedWorktrees,
    prepare_worktrees,
    verify_prepared_worktrees,
)


class VerificationExecutionStage(str, Enum):
    """The four ordered pytest executions in one verification run."""

    BASE_TARGETED = "base_targeted"
    CANDIDATE_TARGETED = "candidate_targeted"
    BASE_REGRESSION = "base_regression"
    CANDIDATE_REGRESSION = "candidate_regression"


class VerificationExecutionError(RuntimeError):
    """A bounded pytest execution error annotated with its exact stage."""

    def __init__(
        self,
        stage: VerificationExecutionStage,
        cause: PytestExecutionError,
    ) -> None:
        if not isinstance(stage, VerificationExecutionStage):
            raise TypeError("stage must be a VerificationExecutionStage")
        if not isinstance(cause, PytestExecutionError):
            raise TypeError("cause must be a PytestExecutionError")
        self.stage = stage
        self.code = cause.code
        self.detail = cause.detail
        self.returncode = cause.returncode
        self.cause = cause
        message = f"{stage.value}: {self.code.value}"
        if self.detail:
            message = f"{message}: {self.detail}"
        super().__init__(message)


def _ordered_tokens(value: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{field_name} must be an ordered list or tuple")
    tokens = tuple(value)
    for token in tokens:
        if not isinstance(token, str):
            raise TypeError(f"{field_name} must contain only strings")
        if not token:
            raise ValueError(f"{field_name} must not contain empty arguments")
        if any(unicodedata.category(character) == "Cc" for character in token):
            raise ValueError(f"{field_name} must not contain control characters")
    return tokens


def _python_executable(value: object) -> str:
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError("python_executable must be one executable token")
    executable = os.fspath(value)
    if not isinstance(executable, str) or not executable:
        raise ValueError("python_executable must not be empty")
    if any(unicodedata.category(character) == "Cc" for character in executable):
        raise ValueError("python_executable must not contain control characters")
    if os.path.dirname(executable):
        return os.path.abspath(executable)
    located = shutil.which(executable)
    return os.path.abspath(located if located is not None else executable)


def _timeout(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timeout must be a finite positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("timeout must be a finite positive number")
    return result


def _positive_integer(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class VerificationRun:
    """Immutable provenance and results for one bounded verification run."""

    selection: RevisionSelection
    expectation: BaselineExpectation
    overlay: EvidenceOverlay
    python_executable: str
    targeted_pytest_args: tuple[str, ...]
    regression_pytest_args: tuple[str, ...]
    timeout: float
    output_limit: int
    evidence_size_limit: int
    base_targeted_execution: PytestExecutionResult
    candidate_targeted_execution: PytestExecutionResult
    base_regression_execution: PytestExecutionResult
    candidate_regression_execution: PytestExecutionResult
    evaluation: TransitionEvaluation

    def __post_init__(self) -> None:
        if not isinstance(self.selection, RevisionSelection):
            raise TypeError("selection must be a RevisionSelection")
        if not isinstance(self.expectation, BaselineExpectation):
            raise TypeError("expectation must be a BaselineExpectation")
        if not isinstance(self.overlay, EvidenceOverlay):
            raise TypeError("overlay must be an EvidenceOverlay")
        executable = _python_executable(self.python_executable)
        targeted_args = _ordered_tokens(
            self.targeted_pytest_args,
            "targeted_pytest_args",
        )
        regression_args = _ordered_tokens(
            self.regression_pytest_args,
            "regression_pytest_args",
        )
        timeout = _timeout(self.timeout)
        output_limit = _positive_integer(self.output_limit, "output_limit")
        evidence_limit = _positive_integer(
            self.evidence_size_limit,
            "evidence_size_limit",
        )
        executions = (
            self.base_targeted_execution,
            self.candidate_targeted_execution,
            self.base_regression_execution,
            self.candidate_regression_execution,
        )
        if any(not isinstance(item, PytestExecutionResult) for item in executions):
            raise TypeError(
                "all execution fields must be PytestExecutionResult values"
            )
        if not isinstance(self.evaluation, TransitionEvaluation):
            raise TypeError("evaluation must be a TransitionEvaluation")

        expected_evaluation = evaluate_transition(
            self.expectation,
            self.base_targeted_execution,
            self.candidate_targeted_execution,
            self.base_regression_execution,
            self.candidate_regression_execution,
        )
        if self.evaluation != expected_evaluation:
            raise ValueError("evaluation does not agree with execution results")

        if self.overlay.size_limit_bytes != evidence_limit:
            raise ValueError(
                "overlay size limit does not agree with evidence_size_limit"
            )
        object.__setattr__(self, "python_executable", executable)
        object.__setattr__(self, "targeted_pytest_args", targeted_args)
        object.__setattr__(self, "regression_pytest_args", regression_args)
        object.__setattr__(self, "timeout", timeout)


def _execute_stage(
    stage: VerificationExecutionStage,
    worktree_path: Path,
    python_executable: str,
    pytest_args: tuple[str, ...],
    *,
    timeout: float,
    output_limit: int,
) -> PytestExecutionResult:
    try:
        return run_pytest(
            worktree_path,
            python_executable,
            pytest_args,
            timeout=timeout,
            output_limit=output_limit,
        )
    except PytestExecutionError as exc:
        raise VerificationExecutionError(stage, exc) from exc


def _verify_targeted_boundary(
    worktrees: PreparedWorktrees,
    overlay: EvidenceOverlay,
    *,
    evidence_size_limit: int,
) -> None:
    verify_prepared_worktrees(worktrees)
    verify_evidence_overlay(
        worktrees,
        overlay,
        max_size_bytes=evidence_size_limit,
    )


def _verify_regression_boundary(worktrees: PreparedWorktrees) -> None:
    verify_prepared_worktrees(worktrees)


def run_verification(
    repository: str | os.PathLike[str],
    base_ref: str,
    evidence_path: str | os.PathLike[str],
    expectation: BaselineExpectation,
    python_executable: str | os.PathLike[str],
    targeted_pytest_args: Sequence[str] = (),
    regression_pytest_args: Sequence[str] = (),
    *,
    timeout: float = DEFAULT_PYTEST_TIMEOUT_SECONDS,
    output_limit: int = DEFAULT_PYTEST_OUTPUT_LIMIT_BYTES,
    evidence_size_limit: int = DEFAULT_EVIDENCE_SIZE_LIMIT_BYTES,
) -> VerificationRun:
    """Run the four bounded executions for one selected evidence transition."""

    if not isinstance(expectation, BaselineExpectation):
        raise TypeError("expectation must be a BaselineExpectation")
    executable = _python_executable(python_executable)
    targeted_args = _ordered_tokens(targeted_pytest_args, "targeted_pytest_args")
    regression_args = _ordered_tokens(
        regression_pytest_args,
        "regression_pytest_args",
    )
    checked_timeout = _timeout(timeout)
    checked_output_limit = _positive_integer(output_limit, "output_limit")
    checked_evidence_limit = _positive_integer(
        evidence_size_limit,
        "evidence_size_limit",
    )

    selection = inspect_revisions(repository, base_ref)

    with prepare_worktrees(selection) as targeted_worktrees:
        verify_prepared_worktrees(targeted_worktrees)
        overlay = apply_evidence_overlay(
            targeted_worktrees,
            evidence_path,
            max_size_bytes=checked_evidence_limit,
        )
        _verify_targeted_boundary(
            targeted_worktrees,
            overlay,
            evidence_size_limit=checked_evidence_limit,
        )

        base_targeted = _execute_stage(
            VerificationExecutionStage.BASE_TARGETED,
            targeted_worktrees.base_path,
            executable,
            targeted_args,
            timeout=checked_timeout,
            output_limit=checked_output_limit,
        )
        _verify_targeted_boundary(
            targeted_worktrees,
            overlay,
            evidence_size_limit=checked_evidence_limit,
        )

        candidate_targeted = _execute_stage(
            VerificationExecutionStage.CANDIDATE_TARGETED,
            targeted_worktrees.candidate_path,
            executable,
            targeted_args,
            timeout=checked_timeout,
            output_limit=checked_output_limit,
        )
        _verify_targeted_boundary(
            targeted_worktrees,
            overlay,
            evidence_size_limit=checked_evidence_limit,
        )

    with prepare_worktrees(selection) as regression_worktrees:
        _verify_regression_boundary(regression_worktrees)
        base_regression = _execute_stage(
            VerificationExecutionStage.BASE_REGRESSION,
            regression_worktrees.base_path,
            executable,
            regression_args,
            timeout=checked_timeout,
            output_limit=checked_output_limit,
        )
        _verify_regression_boundary(regression_worktrees)

        candidate_regression = _execute_stage(
            VerificationExecutionStage.CANDIDATE_REGRESSION,
            regression_worktrees.candidate_path,
            executable,
            regression_args,
            timeout=checked_timeout,
            output_limit=checked_output_limit,
        )
        _verify_regression_boundary(regression_worktrees)

    evaluation = evaluate_transition(
        expectation,
        base_targeted,
        candidate_targeted,
        base_regression,
        candidate_regression,
    )
    return VerificationRun(
        selection=selection,
        expectation=expectation,
        overlay=overlay,
        python_executable=executable,
        targeted_pytest_args=targeted_args,
        regression_pytest_args=regression_args,
        timeout=checked_timeout,
        output_limit=checked_output_limit,
        evidence_size_limit=checked_evidence_limit,
        base_targeted_execution=base_targeted,
        candidate_targeted_execution=candidate_targeted,
        base_regression_execution=base_regression,
        candidate_regression_execution=candidate_regression,
        evaluation=evaluation,
    )


__all__ = [
    "VerificationExecutionError",
    "VerificationExecutionStage",
    "VerificationRun",
    "run_verification",
]
