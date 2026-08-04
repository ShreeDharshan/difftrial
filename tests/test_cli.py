import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
from types import SimpleNamespace

import pytest

import difftrial.cli as cli
from difftrial import (
    EvidenceOverlayError,
    EvidenceOverlayErrorCode,
    GitErrorCode,
    GitInspectionError,
    OverallVerdict,
    PytestExecutionError,
    PytestExecutionErrorCode,
    VerificationExecutionError,
    VerificationExecutionStage,
    WorktreeError,
    WorktreeErrorCode,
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
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def verification_project(
    tmp_path: Path,
    *,
    expected_value: int = 2,
    candidate_value: int = 2,
    regression_candidate_fails: bool = False,
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "symbolic-ref", "HEAD", "refs/heads/main")
    git(repo, "config", "user.name", "DiffTrial CLI Test")
    git(repo, "config", "user.email", "difftrial-cli@example.invalid")
    (repo / "app.py").write_text("def value():\n    return 1\n", encoding="utf-8")
    tests = repo / "tests"
    tests.mkdir()
    (tests / "test_regression.py").write_text(
        "def test_regression_tree_is_fresh():\n"
        "    assert True\n",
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
        "from app import value\n\n"
        "def test_value():\n"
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


def cli_args() -> list[str]:
    return [
        "verify",
        "--base=base",
        "--evidence=tests/test_selected.py",
        "--test-id=tests/test_selected.py::test_value",
        "--regression=tests/test_regression.py",
        "--targeted-pytest-arg=-q",
        "--regression-pytest-arg=-q",
    ]


def _package_process_environment() -> dict[str, str]:
    """Use source locally and the explicitly selected installed CI package."""

    environment = os.environ.copy()
    project_root = Path(__file__).parents[1].resolve()
    source_root = project_root / "src"
    use_installed_package = (
        environment.pop("DIFFTRIAL_TEST_INSTALLED_PACKAGE", None) == "1"
    )
    if use_installed_package:
        environment.pop("PYTHONPATH", None)
    else:
        environment["PYTHONPATH"] = str(source_root)
    environment.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "LC_ALL": "C",
            "LANG": "C",
        }
    )
    return environment


def _run_module(cwd: Path, arguments: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "difftrial", *arguments],
        cwd=cwd,
        env=_package_process_environment(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=30,
    )


def test_package_process_environment_uses_only_explicit_installed_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = str((Path(__file__).parents[1] / "src").resolve())
    monkeypatch.setenv("PYTHONPATH", "unrelated")
    monkeypatch.delenv("DIFFTRIAL_TEST_INSTALLED_PACKAGE", raising=False)

    source_environment = _package_process_environment()
    assert source_environment["PYTHONPATH"] == source_root

    monkeypatch.setenv("DIFFTRIAL_TEST_INSTALLED_PACKAGE", "1")
    installed_environment = _package_process_environment()
    assert "PYTHONPATH" not in installed_environment
    assert "DIFFTRIAL_TEST_INSTALLED_PACKAGE" not in installed_environment


def test_python_module_process_verifies_real_transition_and_cleans_worktrees(
    tmp_path: Path,
) -> None:
    repo = verification_project(tmp_path)
    result = _run_module(
        repo,
        [
            "verify",
            "--base=base",
            "--evidence=tests/test_selected.py",
            "--test-id=tests/test_selected.py::test_value",
            "--regression=tests/test_regression.py",
            "--targeted-pytest-arg=-q",
            "--regression-pytest-arg=-q",
        ],
    )

    assert result.returncode == 0
    assert result.stdout.startswith("# DiffTrial verification report\n")
    assert "VERIFIED_TRANSITION" in result.stdout
    assert result.stderr == ""
    assert git(repo, "status", "--porcelain=v1", "--untracked-files=all") == ""
    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


def test_python_module_process_usage_error_is_bounded_without_traceback(
    tmp_path: Path,
) -> None:
    result = _run_module(tmp_path, ["verify"])

    assert result.returncode == 2
    assert result.stdout == ""
    assert "usage:" in result.stderr
    assert "Traceback" not in result.stderr


def test_python_module_process_expected_git_failure_returns_three_and_cleans_repo(
    tmp_path: Path,
) -> None:
    repo = verification_project(tmp_path)
    result = _run_module(
        repo,
        [
            "verify",
            "--base=missing-ref",
            "--evidence=tests/test_selected.py",
            "--test-id=tests/test_selected.py::test_value",
            "--regression=tests/test_regression.py",
        ],
    )

    assert result.returncode == 3
    assert result.stdout == ""
    assert "git:base_ref_not_found" in result.stderr
    assert "Traceback" not in result.stderr
    assert git(repo, "status", "--porcelain=v1", "--untracked-files=all") == ""
    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


def test_verified_real_run_returns_zero_markdown_and_leaves_source_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = verification_project(tmp_path)
    monkeypatch.chdir(repo)

    before = git(repo, "status", "--porcelain=v1", "--untracked-files=all")
    assert cli.main(cli_args()) == 0
    captured = capsys.readouterr()

    assert captured.err == ""
    assert captured.out.startswith("# DiffTrial verification report\n")
    assert "VERIFIED_TRANSITION" in captured.out
    assert git(repo, "status", "--porcelain=v1", "--untracked-files=all") == before
    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


@pytest.mark.parametrize(
    ("project_kwargs", "extra"),
    [
        ({}, ["--exception-category=TypeError"]),
        ({"expected_value": 3}, []),
        ({"regression_candidate_fails": True}, []),
    ],
    ids=["baseline-mismatch", "candidate-failure", "regression-introduced"],
)
def test_completed_nonverified_runs_return_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project_kwargs: dict[str, object],
    extra: list[str],
) -> None:
    repo = verification_project(tmp_path, **project_kwargs)
    monkeypatch.chdir(repo)

    assert cli.main(cli_args() + extra) == 1
    captured = capsys.readouterr()
    assert captured.out.startswith("# DiffTrial verification report\n")
    assert captured.err == ""
    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


def test_json_and_markdown_file_outputs_are_deterministic_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = verification_project(tmp_path / "project")
    output_directory = tmp_path / "outputs"
    output_directory.mkdir()
    markdown = output_directory / "report.md"
    json_path = output_directory / "report.json"
    monkeypatch.chdir(repo)

    result = cli.main(
        cli_args()
        + [
            f"--markdown-output={markdown}",
            f"--json-output={json_path}",
        ]
    )
    captured = capsys.readouterr()

    assert result == 0
    assert captured.out == ""
    assert captured.err == ""
    assert markdown.read_text(encoding="utf-8").startswith(
        "# DiffTrial verification report\n"
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "difftrial.report.experimental.v1"
    assert payload["stability"] == "experimental"
    assert payload["overall"]["verdict"] == "VERIFIED_TRANSITION"


def test_cli_preserves_exact_argument_order_defaults_and_repeatable_expectations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured_call: dict[str, object] = {}
    fake_result = SimpleNamespace(
        evaluation=SimpleNamespace(verdict=OverallVerdict.VERIFIED_TRANSITION)
    )

    def fake_run(*args: object, **kwargs: object) -> object:
        captured_call["args"] = args
        captured_call["kwargs"] = kwargs
        return fake_result

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "run_verification", fake_run)
    monkeypatch.setattr(cli, "render_markdown_report", lambda _run: "markdown\n")

    result = cli.main(
        cli_args()[:5]
        + [
            "--phase=setup",
            "--outcome=error",
            "--exception-category=RuntimeError",
            "--assertion-signature=signature",
            "--require-output-fragment=first",
            "--require-output-fragment=second",
            "--forbid-output-fragment=never",
            "--targeted-pytest-arg=-q",
            "--targeted-pytest-arg=--maxfail=1",
            "--regression-pytest-arg=-k",
            "--regression-pytest-arg=selected",
            "--regression=tests/first.py",
            "--regression=tests/second.py",
        ]
    )
    captured = capsys.readouterr()

    assert result == 0
    assert captured.out == "markdown\n"
    assert captured.err == ""
    args = captured_call["args"]
    assert args[0:3] == (".", "base", "tests/test_selected.py")
    expectation = args[3]
    assert expectation.phase.value == "setup"
    assert expectation.outcome.value == "error"
    assert expectation.required_output_fragments == ("first", "second")
    assert expectation.forbidden_output_fragments == ("never",)
    assert args[5] == ("-q", "--maxfail=1", "tests/test_selected.py::test_value")
    assert args[6] == (
        "-k",
        "selected",
        "tests/test_regression.py",
        "tests/first.py",
        "tests/second.py",
    )
    assert args[4] == sys.executable
    assert captured_call["kwargs"] == {
        "timeout": 60.0,
        "output_limit": 1024 * 1024,
        "evidence_size_limit": 1024 * 1024,
    }


def test_invalid_expectation_and_phase_are_usage_errors_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls = 0

    def unexpected(*_args: object, **_kwargs: object) -> object:
        nonlocal calls
        calls += 1
        raise AssertionError("verification must not start")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "run_verification", unexpected)
    assert cli.main(cli_args() + ["--require-output-fragment=same", "--forbid-output-fragment=same"]) == 2
    assert calls == 0
    assert "invalid_expectation" in capsys.readouterr().err

    with pytest.raises(SystemExit) as error:
        cli.main(cli_args() + ["--phase=collection"])
    assert error.value.code == 2
    assert calls == 0

    assert cli.main(cli_args() + ["--test-id=\x1bunsafe"]) == 2
    with pytest.raises(SystemExit) as error:
        cli.main(cli_args() + ["--timeout=0"])
    assert error.value.code == 2
    with pytest.raises(SystemExit) as error:
        cli.main(cli_args() + ["--outcome=passed"])
    assert error.value.code == 2
    assert calls == 0


def test_missing_regression_and_both_stdout_outputs_are_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    called = False

    def unexpected(*_args: object, **_kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("verification must not start")

    monkeypatch.setattr(cli, "run_verification", unexpected)
    with pytest.raises(SystemExit) as error:
        cli.main(
            [
                "verify",
                "--base=base",
                "--evidence=tests/test_selected.py",
                "--test-id=tests/test_selected.py::test_value",
            ]
        )
    assert error.value.code == 2
    assert cli.main(cli_args() + ["--json-output=-"]) == 2
    assert called is False
    assert "both_outputs_stdout" in capsys.readouterr().err


@pytest.mark.parametrize(
    "destination_kind",
    ["directory", "symlink", "noncanonical", "dot", "missing"],
)
def test_invalid_output_destinations_are_rejected_before_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    destination_kind: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    output_directory = tmp_path / "out"
    output_directory.mkdir()
    if destination_kind == "directory":
        destination = output_directory
    elif destination_kind == "symlink":
        destination = tmp_path / "link.md"
        destination.symlink_to(output_directory / "real.md")
    elif destination_kind == "noncanonical":
        destination = output_directory / ".." / "report.md"
    elif destination_kind == "dot":
        destination = "out/./report.md"
    else:
        destination = tmp_path / "missing" / "report.md"

    called = False

    def unexpected(*_args: object, **_kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("verification must not start")

    monkeypatch.setattr(cli, "run_verification", unexpected)
    assert cli.main(cli_args() + [f"--markdown-output={destination}"]) == 2
    assert called is False
    assert "difftrial:" in capsys.readouterr().err


def test_duplicate_resolved_destinations_are_rejected_before_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    destination = (tmp_path / "same.md").resolve()
    called = False

    def unexpected(*_args: object, **_kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("verification must not start")

    monkeypatch.setattr(cli, "run_verification", unexpected)
    assert cli.main(
        cli_args()
        + [
            f"--markdown-output={destination}",
            f"--json-output={destination}",
        ]
    ) == 2
    assert called is False
    assert "duplicate_output_destination" in capsys.readouterr().err


def test_atomic_output_overwrite_and_failure_remove_temporary_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "report.md"
    destination.write_text("old\n", encoding="utf-8")
    target = cli._canonical_output_target(str(destination), "Markdown output")
    cli._write_file_output(target, "new\n")
    assert destination.read_text(encoding="utf-8") == "new\n"
    target = cli._canonical_output_target(str(destination), "Markdown output")

    def fail_replace(*_args: object, **_kwargs: object) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(cli.os, "replace", fail_replace)
    with pytest.raises(cli._CliOperationalError):
        cli._write_file_output(target, "failed\n")
    assert tuple(tmp_path.glob(".*.difftrial-*")) == ()
    assert destination.read_text(encoding="utf-8") == "new\n"


def test_output_identity_changes_after_validation_are_rejected(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "report.md"
    destination.write_text("original\n", encoding="utf-8")
    target = cli._canonical_output_target(str(destination), "Markdown output")
    replacement = tmp_path / "replacement.md"
    replacement.write_text("replacement\n", encoding="utf-8")
    os.replace(replacement, destination)

    with pytest.raises(cli._CliOperationalError, match="changed"):
        cli._write_file_output(target, "new\n")

    assert destination.read_text(encoding="utf-8") == "replacement\n"
    assert tuple(tmp_path.glob(".*.difftrial-*")) == ()


def test_output_parent_changes_after_validation_are_rejected(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "output"
    parent.mkdir()
    destination = parent / "report.md"
    target = cli._canonical_output_target(str(destination), "Markdown output")
    parent.rename(tmp_path / "moved-output")
    parent.mkdir()

    with pytest.raises(cli._CliOperationalError, match="parent changed"):
        cli._write_file_output(target, "new\n")

    assert not destination.exists()
    assert tuple(parent.glob(".*.difftrial-*")) == ()


def test_whitespace_only_pytest_tokens_are_usage_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    called = False

    def unexpected(*_args: object, **_kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("verification must not start")

    monkeypatch.setattr(cli, "run_verification", unexpected)

    assert cli.main(cli_args() + ["--targeted-pytest-arg=   "]) == 2
    assert called is False


def test_package_declares_pytest_for_the_default_interpreter() -> None:
    configuration = tomllib.loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    )

    assert configuration["project"]["dependencies"] == ["pytest>=7.4"]


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda: GitInspectionError(GitErrorCode.COMMAND_FAILED, "bad\x1b[31m" + "x" * 4000),
        lambda: WorktreeError(WorktreeErrorCode.CREATION_FAILED, "worktree detail"),
        lambda: EvidenceOverlayError(EvidenceOverlayErrorCode.WRITE_FAILED, "overlay detail"),
        lambda: VerificationExecutionError(
            VerificationExecutionStage.BASE_TARGETED,
            PytestExecutionError(PytestExecutionErrorCode.TIMEOUT, "timed out"),
        ),
    ],
    ids=["git", "worktree", "evidence", "pytest-stage"],
)
def test_expected_operational_errors_return_three_without_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error_factory: object,
) -> None:
    monkeypatch.chdir(tmp_path)
    error = error_factory()

    def fail(*_args: object, **_kwargs: object) -> object:
        raise error

    monkeypatch.setattr(cli, "run_verification", fail)
    assert cli.main(cli_args()) == 3
    stderr = capsys.readouterr().err
    assert "Traceback" not in stderr
    assert "\x1b" not in stderr
    assert len(stderr) < 2300


def test_unexpected_programming_errors_are_not_hidden(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    def fail(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("programming defect")

    monkeypatch.setattr(cli, "run_verification", fail)
    with pytest.raises(RuntimeError, match="programming defect"):
        cli.main(cli_args())


def test_python_module_help_is_available() -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).parents[1] / "src")
    result = subprocess.run(
        [sys.executable, "-m", "difftrial", "--help"],
        cwd=Path(__file__).parents[1],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "verify" in result.stdout
    assert result.stderr == ""
