from dataclasses import FrozenInstanceError, replace
import os
from pathlib import Path
import subprocess
import sys

import pytest

import difftrial.orchestration as orchestration_module
from difftrial import (
    BaselineExpectation,
    BaselineResult,
    CandidateResult,
    EvidenceOverlayError,
    EvidenceOverlayErrorCode,
    ObservedOutcome,
    OverallVerdict,
    PytestExecutionError,
    PytestExecutionErrorCode,
    PytestExecutionStatus,
    PytestPhase,
    RegressionResult,
    VerificationExecutionError,
    VerificationExecutionStage,
    WorktreeError,
    WorktreeErrorCode,
    run_verification,
)


def git(repo: Path, *args: str) -> str:
    environment = os.environ.copy()
    environment.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "LC_ALL": "C",
            "LANG": "C",
        }
    )
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(f"git command failed: {result.stderr}")
    return result.stdout.strip()


def verification_project(
    tmp_path: Path,
    *,
    base_value: int = 1,
    expected_value: int = 2,
    candidate_value: int = 2,
    regression_candidate_fails: bool = False,
    collection_failure: bool = False,
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "symbolic-ref", "HEAD", "refs/heads/main")
    git(repo, "config", "user.name", "DiffTrial Test")
    git(repo, "config", "user.email", "difftrial@example.invalid")

    (repo / "app.py").write_text(
        f"def value():\n    return {base_value}\n",
        encoding="utf-8",
    )
    tests = repo / "tests"
    tests.mkdir()
    (tests / "test_regression.py").write_text(
        "from pathlib import Path\n\n"
        "def test_regression_tree_is_fresh():\n"
        "    assert not Path('target-marker').exists()\n",
        encoding="utf-8",
    )
    if collection_failure:
        (tests / "test_bad.py").write_text(
            "def test_bad(:\n    pass\n",
            encoding="utf-8",
        )
    git(repo, "add", "--all")
    git(repo, "commit", "-q", "-m", "base")
    git(repo, "branch", "base")

    (repo / "app.py").write_text(
        f"def value():\n    return {candidate_value}\n",
        encoding="utf-8",
    )
    (tests / "test_selected.py").write_text(
        "from pathlib import Path\n"
        "from app import value\n\n"
        "def test_value():\n"
        "    Path('target-marker').write_text('target')\n"
        f"    assert value() == {expected_value}\n",
        encoding="utf-8",
    )
    if regression_candidate_fails:
        (tests / "test_regression.py").write_text(
            "def test_regression_tree_is_fresh():\n"
            "    assert False\n",
            encoding="utf-8",
        )
    git(repo, "add", "--all")
    git(repo, "commit", "-q", "-m", "candidate")
    return repo


def expectation() -> BaselineExpectation:
    return BaselineExpectation(
        test_id="tests/test_selected.py::test_value",
        phase=PytestPhase.CALL,
        outcome=ObservedOutcome.FAILED,
    )


def run_one(
    repo: Path,
    *,
    expected: BaselineExpectation | None = None,
    regression_args: tuple[str, ...] = ("-q", "tests/test_regression.py"),
    **kwargs: object,
):
    return run_verification(
        repo,
        "base",
        "tests/test_selected.py",
        expected or expectation(),
        sys.executable,
        ("-q", "tests/test_selected.py"),
        regression_args,
        timeout=20.0,
        output_limit=256 * 1024,
        evidence_size_limit=1024 * 1024,
        **kwargs,
    )


def test_run_verification_produces_verified_provenance_and_fresh_regression(
    tmp_path: Path,
) -> None:
    repo = verification_project(tmp_path)
    result = run_one(repo)

    assert result.evaluation.baseline.result is BaselineResult.BASELINE_MATCH
    assert result.evaluation.candidate is CandidateResult.CANDIDATE_PASS
    assert result.evaluation.regression.result is RegressionResult.REGRESSION_PASS
    assert result.evaluation.verdict is OverallVerdict.VERIFIED_TRANSITION
    assert result.selection.repository_root == repo.resolve()
    assert result.overlay.relative_path == "tests/test_selected.py"
    assert result.python_executable == sys.executable
    assert result.targeted_pytest_args == ("-q", "tests/test_selected.py")
    assert result.regression_pytest_args == ("-q", "tests/test_regression.py")
    assert result.base_targeted_execution.status is PytestExecutionStatus.TEST_FAILURE
    assert result.candidate_targeted_execution.status is PytestExecutionStatus.SUCCESS
    assert result.base_regression_execution.status is PytestExecutionStatus.SUCCESS
    assert result.candidate_regression_execution.status is PytestExecutionStatus.SUCCESS
    assert git(repo, "status", "--porcelain=v1", "--untracked-files=all") == ""
    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


def test_baseline_mismatch_and_unexpected_pass_remain_not_verified(
    tmp_path: Path,
) -> None:
    mismatch_repo = verification_project(tmp_path / "mismatch")
    mismatch_expectation = BaselineExpectation(
        test_id="tests/test_selected.py::test_value",
        phase=PytestPhase.CALL,
        outcome=ObservedOutcome.FAILED,
        exception_category="TypeError",
    )
    mismatch = run_one(mismatch_repo, expected=mismatch_expectation)
    assert mismatch.evaluation.baseline.result is BaselineResult.BASELINE_MISMATCH
    assert mismatch.evaluation.verdict is OverallVerdict.NOT_VERIFIED

    pass_repo = verification_project(tmp_path / "pass", base_value=2)
    baseline_pass = run_one(pass_repo)
    assert baseline_pass.evaluation.baseline.result is BaselineResult.BASELINE_PASS
    assert baseline_pass.evaluation.verdict is OverallVerdict.NOT_VERIFIED


def test_normal_pytest_failure_does_not_skip_later_stages(tmp_path: Path) -> None:
    repo = verification_project(
        tmp_path,
        expected_value=3,
        candidate_value=2,
    )
    result = run_one(repo)

    assert result.evaluation.baseline.result is BaselineResult.BASELINE_MATCH
    assert result.evaluation.candidate is CandidateResult.CANDIDATE_FAIL
    assert result.base_regression_execution.status is PytestExecutionStatus.SUCCESS
    assert result.candidate_regression_execution.status is PytestExecutionStatus.SUCCESS
    assert result.evaluation.verdict is OverallVerdict.NOT_VERIFIED


def test_introduced_shared_regression_remains_not_verified(tmp_path: Path) -> None:
    repo = verification_project(tmp_path, regression_candidate_fails=True)
    result = run_one(repo)

    assert result.evaluation.regression.result is RegressionResult.REGRESSION_INTRODUCED
    assert result.evaluation.verdict is OverallVerdict.NOT_VERIFIED


def test_collection_failure_is_structured_but_not_verified(tmp_path: Path) -> None:
    repo = verification_project(tmp_path, collection_failure=True)
    result = run_one(repo, regression_args=("-q", "tests/test_bad.py"))

    assert (
        result.base_regression_execution.status
        is PytestExecutionStatus.COLLECTION_FAILURE
    )
    assert (
        result.candidate_regression_execution.status
        is PytestExecutionStatus.COLLECTION_FAILURE
    )
    assert result.evaluation.verdict is OverallVerdict.NOT_VERIFIED


def test_pytest_error_is_wrapped_with_exact_stage_and_cause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = verification_project(tmp_path)
    cause = PytestExecutionError(
        PytestExecutionErrorCode.TIMEOUT,
        "bounded timeout",
    )

    def fail(*_args: object, **_kwargs: object) -> object:
        raise cause

    monkeypatch.setattr(orchestration_module, "run_pytest", fail)

    with pytest.raises(VerificationExecutionError) as error:
        run_one(repo)

    assert error.value.stage is VerificationExecutionStage.BASE_TARGETED
    assert error.value.code is PytestExecutionErrorCode.TIMEOUT
    assert error.value.cause is cause
    assert error.value.__cause__ is cause
    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


def test_candidate_pytest_error_is_not_mistaken_for_candidate_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = verification_project(tmp_path)
    real_run = orchestration_module.run_pytest
    candidate_cause = PytestExecutionError(
        PytestExecutionErrorCode.OUTPUT_LIMIT,
        "bounded output",
    )
    calls = 0

    def fail_candidate(*args: object, **kwargs: object):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise candidate_cause
        return real_run(*args, **kwargs)

    monkeypatch.setattr(orchestration_module, "run_pytest", fail_candidate)

    with pytest.raises(VerificationExecutionError) as error:
        run_one(repo)

    assert error.value.stage is VerificationExecutionStage.CANDIDATE_TARGETED
    assert error.value.cause is candidate_cause


def test_targeted_evidence_tampering_aborts_before_candidate_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = verification_project(tmp_path)
    real_run = orchestration_module.run_pytest

    def tamper_candidate(worktree_path: Path, *args: object, **kwargs: object):
        candidate_file = (
            Path(worktree_path).parent / "candidate" / "tests" / "test_selected.py"
        )
        candidate_file.write_text("tampered\n", encoding="utf-8")
        return real_run(worktree_path, *args, **kwargs)

    monkeypatch.setattr(orchestration_module, "run_pytest", tamper_candidate)

    with pytest.raises(EvidenceOverlayError) as error:
        run_one(repo)

    assert error.value.code is EvidenceOverlayErrorCode.CANDIDATE_MODIFIED
    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


def test_candidate_targeted_evidence_tampering_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = verification_project(tmp_path)
    real_run = orchestration_module.run_pytest

    def tamper_after_candidate(
        worktree_path: Path,
        *args: object,
        **kwargs: object,
    ):
        result = real_run(worktree_path, *args, **kwargs)
        if Path(worktree_path).name == "candidate":
            evidence = Path(worktree_path) / "tests" / "test_selected.py"
            evidence.write_text("# changed after execution\n", encoding="utf-8")
        return result

    monkeypatch.setattr(orchestration_module, "run_pytest", tamper_after_candidate)

    with pytest.raises(EvidenceOverlayError) as error:
        run_one(repo)

    assert error.value.code is EvidenceOverlayErrorCode.CANDIDATE_MODIFIED


def test_regression_head_repoint_is_rejected_without_execution_wrapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = verification_project(tmp_path)
    real_run = orchestration_module.run_pytest

    def repoint_after_base_regression(
        worktree_path: Path,
        *args: object,
        **kwargs: object,
    ):
        result = real_run(worktree_path, *args, **kwargs)
        if (
            Path(worktree_path).name == "base"
            and len(args) >= 2
            and isinstance(args[1], tuple)
            and "tests/test_regression.py" in args[1]
        ):
            candidate_path = Path(worktree_path).parent / "candidate"
            candidate_sha = git(candidate_path, "rev-parse", "HEAD")
            git(worktree_path, "reset", "--hard", candidate_sha)
        return result

    monkeypatch.setattr(
        orchestration_module,
        "run_pytest",
        repoint_after_base_regression,
    )

    with pytest.raises(WorktreeError) as error:
        run_one(repo)

    assert error.value.code is WorktreeErrorCode.VALIDATION_FAILED


def test_verification_run_recomputes_evaluation_and_is_immutable(tmp_path: Path) -> None:
    repo = verification_project(tmp_path)
    result = run_one(repo)
    with pytest.raises(FrozenInstanceError):
        result.evaluation = result.evaluation  # type: ignore[misc]

    contradictory = replace(
        result.evaluation,
        candidate=CandidateResult.CANDIDATE_FAIL,
        verdict=OverallVerdict.NOT_VERIFIED,
    )
    with pytest.raises(ValueError, match="evaluation does not agree"):
        replace(result, evaluation=contradictory)


def test_unordered_or_invalid_execution_inputs_are_rejected(tmp_path: Path) -> None:
    repo = verification_project(tmp_path)
    with pytest.raises(TypeError, match="ordered"):
        run_verification(
            repo,
            "base",
            "tests/test_selected.py",
            expectation(),
            sys.executable,
            {"-q"},  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="positive"):
        run_verification(
            repo,
            "base",
            "tests/test_selected.py",
            expectation(),
            sys.executable,
            timeout=0,
        )


def test_python_executable_is_stabilized_before_worktree_execution() -> None:
    relative_executable = os.path.relpath(sys.executable, Path.cwd())

    normalized = orchestration_module._python_executable(relative_executable)

    assert Path(normalized).is_absolute()
    assert os.path.samefile(normalized, sys.executable)
