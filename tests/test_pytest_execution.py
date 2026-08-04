from dataclasses import FrozenInstanceError
import os
from pathlib import Path
import subprocess
import sys

import pytest

import difftrial.pytest_execution as execution_module
from difftrial import (
    ObservedOutcome,
    PytestExecutionError,
    PytestExecutionErrorCode,
    PytestExecutionResult,
    PytestExecutionStatus,
    PytestPhase,
    RegressionTestOutcome,
    inspect_revisions,
    prepare_worktrees,
    regression_run_from_execution,
    run_pytest,
    select_observation,
)
from difftrial.pytest_execution import _ParsedCapture, _status_for
from difftrial.models import StructuredObservation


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


def project(tmp_path: Path, files: dict[str, str]) -> Path:
    repo = tmp_path / "project"
    repo.parent.mkdir(parents=True, exist_ok=True)
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "symbolic-ref", "HEAD", "refs/heads/main")
    git(repo, "config", "user.name", "DiffTrial Test")
    git(repo, "config", "user.email", "difftrial@example.invalid")
    for relative_path, content in files.items():
        path = repo.joinpath(*relative_path.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    git(repo, "add", "--all")
    git(repo, "commit", "-q", "-m", "project")
    return repo


def execute(
    tmp_path: Path,
    files: dict[str, str],
    args: tuple[str, ...] = ("-q",),
    *,
    timeout: float = 10.0,
    output_limit: int = 64 * 1024,
) -> PytestExecutionResult:
    repo = project(tmp_path, files)
    selection = inspect_revisions(repo, "HEAD")
    with prepare_worktrees(selection) as worktrees:
        return run_pytest(
            worktrees.candidate_path,
            sys.executable,
            args,
            timeout=timeout,
            output_limit=output_limit,
        )


def call_observation(
    result: PytestExecutionResult, test_id: str
) -> StructuredObservation:
    return next(
        observation
        for observation in result.observations
        if observation.test_id == test_id and observation.phase is PytestPhase.CALL
    )


def test_passing_call_is_captured_and_converted(tmp_path: Path) -> None:
    result = execute(
        tmp_path,
        {"test_sample.py": "def test_pass():\n    assert 2 + 2 == 4\n"},
    )

    assert result.status is PytestExecutionStatus.SUCCESS
    assert result.collection_completed is True
    assert result.execution_completed is True
    observation = call_observation(result, "test_sample.py::test_pass")
    assert observation.outcome is ObservedOutcome.PASSED
    regression_run = regression_run_from_execution(result)
    assert regression_run.observations == (
        RegressionTestOutcome("test_sample.py::test_pass", ObservedOutcome.PASSED),
    )
    assert regression_run.collection_completed is True
    assert regression_run.execution_completed is True


def test_assertion_failure_captures_category_and_signature(tmp_path: Path) -> None:
    result = execute(
        tmp_path,
        {"test_sample.py": "def test_fail():\n    assert 1 == 2\n"},
    )

    assert result.status is PytestExecutionStatus.TEST_FAILURE
    observation = call_observation(result, "test_sample.py::test_fail")
    assert observation.outcome is ObservedOutcome.FAILED
    assert observation.exception_category == "AssertionError"
    assert observation.assertion_signature == "assert 1 == 2"
    assert "assert 1 == 2" in observation.output


def test_setup_failure_maps_to_error(tmp_path: Path) -> None:
    result = execute(
        tmp_path,
        {
            "test_sample.py": (
                "import pytest\n\n"
                "@pytest.fixture\n"
                "def broken():\n"
                "    raise ValueError('setup boom')\n\n"
                "def test_setup(broken):\n"
                "    assert False\n"
            )
        },
    )

    observation = select_observation(result, "test_sample.py::test_setup")
    assert observation.phase is PytestPhase.SETUP
    assert observation.outcome is ObservedOutcome.ERROR
    assert observation.exception_category == "ValueError"
    assert regression_run_from_execution(result).observations[0].outcome is (
        ObservedOutcome.ERROR
    )


def test_teardown_failure_wins_over_successful_call(tmp_path: Path) -> None:
    result = execute(
        tmp_path,
        {
            "test_sample.py": (
                "import pytest\n\n"
                "@pytest.fixture\n"
                "def broken():\n"
                "    yield\n"
                "    raise RuntimeError('teardown boom')\n\n"
                "def test_teardown(broken):\n"
                "    assert True\n"
            )
        },
    )

    observation = select_observation(result, "test_sample.py::test_teardown")
    assert observation.phase is PytestPhase.TEARDOWN
    assert observation.outcome is ObservedOutcome.ERROR
    assert observation.exception_category == "RuntimeError"
    assert regression_run_from_execution(result).observations[0].outcome is (
        ObservedOutcome.ERROR
    )


def test_skip_is_a_skipped_call_observation(tmp_path: Path) -> None:
    result = execute(
        tmp_path,
        {"test_sample.py": "import pytest\n\ndef test_skip():\n    pytest.skip('later')\n"},
    )

    observation = select_observation(result, "test_sample.py::test_skip")
    assert observation.phase is PytestPhase.CALL
    assert observation.outcome is ObservedOutcome.SKIPPED
    assert regression_run_from_execution(result).observations[0].outcome is (
        ObservedOutcome.SKIPPED
    )


def test_collection_failure_is_distinct_and_incomplete(tmp_path: Path) -> None:
    result = execute(tmp_path, {"test_bad.py": "def test_bad(:\n    pass\n"})

    assert result.status is PytestExecutionStatus.COLLECTION_FAILURE
    assert result.collection_completed is False
    assert result.execution_completed is False
    assert result.observations
    assert all(item.phase is PytestPhase.COLLECTION for item in result.observations)
    assert all(item.outcome is ObservedOutcome.ERROR for item in result.observations)
    assert regression_run_from_execution(result).observations == ()


def test_maxfail_marks_execution_incomplete(tmp_path: Path) -> None:
    result = execute(
        tmp_path,
        {
            "test_sample.py": (
                "def test_first():\n"
                "    assert False\n\n"
                "def test_second():\n"
                "    assert True\n"
            )
        },
        args=("-q", "--maxfail=1"),
    )

    assert result.status is PytestExecutionStatus.TEST_FAILURE
    assert result.collection_completed is True
    assert result.execution_completed is False
    assert {
        observation.test_id
        for observation in result.observations
        if observation.phase is PytestPhase.CALL
    } == {"test_sample.py::test_first"}


def test_installed_pytest_plugins_are_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plugin_root = tmp_path / "plugin-site"
    plugin_root.mkdir()
    (plugin_root / "difftrial_test_plugin.py").write_text(
        "import pytest\n\n"
        "@pytest.fixture\n"
        "def difftrial_plugin_value():\n"
        "    return 'loaded'\n",
        encoding="utf-8",
    )
    distribution = plugin_root / "difftrial_test_plugin-1.0.dist-info"
    distribution.mkdir()
    (distribution / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: difftrial-test-plugin\nVersion: 1.0\n",
        encoding="utf-8",
    )
    (distribution / "entry_points.txt").write_text(
        "[pytest11]\ndifftrial-test-plugin = difftrial_test_plugin\n",
        encoding="utf-8",
    )
    existing_pythonpath = os.environ.get("PYTHONPATH")
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(
            part for part in (str(plugin_root), existing_pythonpath) if part
        ),
    )
    monkeypatch.delenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", raising=False)

    result = execute(
        tmp_path / "run",
        {
            "test_sample.py": (
                "def test_plugin(difftrial_plugin_value):\n"
                "    assert difftrial_plugin_value == 'loaded'\n"
            )
        },
    )

    assert result.status is PytestExecutionStatus.SUCCESS


def test_parametrized_ids_are_exact_and_ordered(tmp_path: Path) -> None:
    result = execute(
        tmp_path,
        {
            "test_sample.py": (
                "import pytest\n\n"
                "@pytest.mark.parametrize('value', [1, 2], ids=['one', 'two'])\n"
                "def test_value(value):\n"
                "    assert value > 0\n"
            )
        },
    )

    ids = sorted(
        {
            observation.test_id
            for observation in result.observations
            if observation.phase is PytestPhase.CALL
        }
    )
    assert ids == [
        "test_sample.py::test_value[one]",
        "test_sample.py::test_value[two]",
    ]
    with pytest.raises(PytestExecutionError) as exc_info:
        select_observation(result, "test_sample.py::test_value[on]")
    assert exc_info.value.code is PytestExecutionErrorCode.TEST_NOT_FOUND


def test_multiple_tests_have_stable_lexical_phase_order(tmp_path: Path) -> None:
    result = execute(
        tmp_path,
        {
            "test_sample.py": (
                "def test_z():\n    pass\n\n"
                "def test_a():\n    pass\n"
            )
        },
    )

    assert [
        (item.test_id, item.phase)
        for item in result.observations
    ] == [
        ("test_sample.py::test_a", PytestPhase.SETUP),
        ("test_sample.py::test_a", PytestPhase.CALL),
        ("test_sample.py::test_a", PytestPhase.TEARDOWN),
        ("test_sample.py::test_z", PytestPhase.SETUP),
        ("test_sample.py::test_z", PytestPhase.CALL),
        ("test_sample.py::test_z", PytestPhase.TEARDOWN),
    ]


def test_default_limit_handles_a_medium_regression_selection(tmp_path: Path) -> None:
    result = execute(
        tmp_path,
        {
            "test_sample.py": (
                "import pytest\n\n"
                "@pytest.mark.parametrize('value', range(200))\n"
                "def test_value(value):\n"
                "    assert value >= 0\n"
            )
        },
        output_limit=execution_module.DEFAULT_PYTEST_OUTPUT_LIMIT_BYTES,
    )

    regression_run = regression_run_from_execution(result)
    assert result.status is PytestExecutionStatus.SUCCESS
    assert result.execution_completed is True
    assert len(regression_run.observations) == 200


def test_no_tests_collected_is_not_successful_evidence(tmp_path: Path) -> None:
    result = execute(tmp_path, {"not_a_test.txt": "nothing\n"})

    assert result.status is PytestExecutionStatus.NO_TESTS_COLLECTED
    assert result.collection_completed is True
    assert result.execution_completed is True
    regression_run = regression_run_from_execution(result)
    assert regression_run.observations == ()


def test_timeout_terminates_the_process_group(tmp_path: Path) -> None:
    with pytest.raises(PytestExecutionError) as exc_info:
        execute(
            tmp_path,
            {"test_sample.py": "import time\n\ndef test_wait():\n    time.sleep(2)\n"},
            timeout=0.25,
        )

    assert exc_info.value.code is PytestExecutionErrorCode.TIMEOUT


def test_combined_stdout_and_stderr_limit_is_enforced(tmp_path: Path) -> None:
    with pytest.raises(PytestExecutionError) as exc_info:
        execute(
            tmp_path,
            {
                "test_sample.py": (
                    "import sys\n\n"
                    "def test_output():\n"
                    "    sys.stdout.write('o' * 5000)\n"
                    "    sys.stderr.write('e' * 5000)\n"
                )
            },
            args=("-q", "-s"),
            output_limit=1024,
        )

    assert exc_info.value.code is PytestExecutionErrorCode.OUTPUT_LIMIT


def test_malformed_and_missing_capture_are_infrastructure_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(execution_module, "_CAPTURE_PLUGIN_SOURCE", "import pytest\n")
    with pytest.raises(PytestExecutionError) as missing:
        execute(tmp_path / "missing", {"test_sample.py": "def test_ok(): pass\n"})
    assert missing.value.code is PytestExecutionErrorCode.MISSING_CAPTURE

    malformed_source = (
        "import os\n"
        "import pytest\n"
        "def pytest_sessionfinish(session, exitstatus):\n"
        "    with open(os.environ['DIFFTRIAL_CAPTURE_PATH'], 'w') as stream:\n"
        "        stream.write('not json')\n"
    )
    monkeypatch.setattr(execution_module, "_CAPTURE_PLUGIN_SOURCE", malformed_source)
    with pytest.raises(PytestExecutionError) as malformed:
        execute(tmp_path / "malformed", {"test_sample.py": "def test_ok(): pass\n"})
    assert malformed.value.code is PytestExecutionErrorCode.MALFORMED_CAPTURE


@pytest.mark.parametrize(
    ("files", "args", "expected"),
    [
        (
            {"test_sample.py": "def test_fail():\n    assert False\n"},
            ("-q",),
            PytestExecutionStatus.TEST_FAILURE,
        ),
        (
            {"test_sample.py": "def test_ok():\n    pass\n"},
            ("--definitely-not-a-pytest-option",),
            PytestExecutionStatus.PYTEST_USAGE_FAILURE,
        ),
    ],
)
def test_ordinary_test_failure_is_not_pytest_usage_failure(
    tmp_path: Path,
    files: dict[str, str],
    args: tuple[str, ...],
    expected: PytestExecutionStatus,
) -> None:
    result = execute(tmp_path, files, args=args)
    assert result.status is expected


def test_pytest_internal_failure_has_its_own_status(tmp_path: Path) -> None:
    result = execute(
        tmp_path,
        {
            "conftest.py": (
                "def pytest_sessionstart(session):\n"
                "    raise RuntimeError('internal hook failure')\n"
            ),
            "test_sample.py": "def test_ok():\n    pass\n",
        },
    )

    assert result.status is PytestExecutionStatus.PYTEST_INTERNAL_FAILURE
    assert result.returncode == 3


def test_selection_requires_exact_id_and_rejects_ambiguous_failures() -> None:
    test_id = "test_sample.py::test_value"
    result = PytestExecutionResult(
        status=PytestExecutionStatus.TEST_FAILURE,
        observations=(
            StructuredObservation(test_id, PytestPhase.TEARDOWN, ObservedOutcome.PASSED),
            StructuredObservation(test_id, PytestPhase.CALL, ObservedOutcome.PASSED),
        ),
        collection_completed=True,
        execution_completed=True,
        returncode=1,
    )
    assert select_observation(result, test_id).phase is PytestPhase.CALL

    ambiguous = PytestExecutionResult(
        status=PytestExecutionStatus.TEST_FAILURE,
        observations=(
            StructuredObservation(test_id, PytestPhase.SETUP, ObservedOutcome.ERROR),
            StructuredObservation(test_id, PytestPhase.CALL, ObservedOutcome.FAILED),
        ),
        collection_completed=True,
        execution_completed=True,
        returncode=1,
    )
    with pytest.raises(PytestExecutionError) as exc_info:
        select_observation(ambiguous, test_id)
    assert exc_info.value.code is PytestExecutionErrorCode.AMBIGUOUS_OBSERVATION
    with pytest.raises(PytestExecutionError) as missing:
        select_observation(result, test_id + "[extra]")
    assert missing.value.code is PytestExecutionErrorCode.TEST_NOT_FOUND


def test_execution_result_rejects_inconsistent_state() -> None:
    with pytest.raises(ValueError, match="status and returncode"):
        PytestExecutionResult(
            status=PytestExecutionStatus.SUCCESS,
            observations=(),
            collection_completed=True,
            execution_completed=True,
            returncode=1,
        )
    with pytest.raises(ValueError, match="collection is incomplete"):
        PytestExecutionResult(
            status=PytestExecutionStatus.INTERRUPTED,
            observations=(),
            collection_completed=False,
            execution_completed=True,
            returncode=2,
        )


def test_invalid_arguments_limits_and_result_construction_are_rejected(
    tmp_path: Path,
) -> None:
    repo = project(tmp_path, {"test_sample.py": "def test_ok(): pass\n"})
    selection = inspect_revisions(repo, "HEAD")
    with prepare_worktrees(selection) as worktrees:
        with pytest.raises(PytestExecutionError) as empty_argument:
            run_pytest(worktrees.candidate_path, sys.executable, ("",))
        assert empty_argument.value.code is PytestExecutionErrorCode.INVALID_PYTEST_ARGUMENTS
        with pytest.raises(PytestExecutionError) as unordered:
            run_pytest(worktrees.candidate_path, sys.executable, {"-q"})
        assert unordered.value.code is PytestExecutionErrorCode.INVALID_PYTEST_ARGUMENTS
        with pytest.raises(PytestExecutionError) as invalid_limit:
            run_pytest(
                worktrees.candidate_path,
                sys.executable,
                (),
                timeout=0,
            )
        assert invalid_limit.value.code is PytestExecutionErrorCode.INVALID_LIMIT

    duplicate = StructuredObservation(
        "test", PytestPhase.CALL, ObservedOutcome.PASSED
    )
    with pytest.raises(ValueError, match="duplicate test phases"):
        PytestExecutionResult(
            status=PytestExecutionStatus.SUCCESS,
            observations=(duplicate, duplicate),
            collection_completed=True,
            execution_completed=True,
            returncode=0,
        )


def test_execution_models_are_immutable_and_worktree_has_no_tool_artifacts(
    tmp_path: Path,
) -> None:
    repo = project(
        tmp_path,
        {
            "test_sample.py": (
                "def test_ok(cache):\n"
                "    cache.set('difftrial/value', 1)\n"
                "    assert cache.get('difftrial/value', None) == 1\n"
            )
        },
    )
    selection = inspect_revisions(repo, "HEAD")
    with prepare_worktrees(selection) as worktrees:
        before = sorted(
            path.relative_to(worktrees.candidate_path)
            for path in worktrees.candidate_path.rglob("*")
            if path.is_file()
        )
        result = run_pytest(
            worktrees.candidate_path,
            sys.executable,
            ("-q",),
            timeout=10,
        )
        after = sorted(
            path.relative_to(worktrees.candidate_path)
            for path in worktrees.candidate_path.rglob("*")
            if path.is_file()
        )
        assert after == before

    with pytest.raises(FrozenInstanceError):
        result.status = PytestExecutionStatus.TEST_FAILURE  # type: ignore[misc]


def test_status_mapping_is_explicit() -> None:
    capture = _ParsedCapture((), True, True, False)
    assert _status_for(0, capture) is PytestExecutionStatus.SUCCESS
    assert _status_for(1, capture) is PytestExecutionStatus.TEST_FAILURE
    assert _status_for(3, capture) is PytestExecutionStatus.PYTEST_INTERNAL_FAILURE
    assert _status_for(4, capture) is PytestExecutionStatus.PYTEST_USAGE_FAILURE
    assert _status_for(5, capture) is PytestExecutionStatus.NO_TESTS_COLLECTED
    collection_capture = _ParsedCapture((), False, False, True)
    assert _status_for(2, collection_capture) is (
        PytestExecutionStatus.COLLECTION_FAILURE
    )
    assert _status_for(3, collection_capture) is (
        PytestExecutionStatus.PYTEST_INTERNAL_FAILURE
    )
