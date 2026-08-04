"""Bounded, structured execution of one trusted-local pytest run."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import math
import os
from pathlib import Path
import selectors
import subprocess
import tempfile
import time
import unicodedata
import uuid
from typing import Sequence

from .git_inspection import _bounded_diagnostic, _stop_process
from .models import ObservedOutcome, PytestPhase, StructuredObservation
from .regression import RegressionRun, RegressionTestOutcome


PYTEST_CAPTURE_SCHEMA_VERSION = "difftrial.pytest.capture.v1"
DEFAULT_PYTEST_TIMEOUT_SECONDS = 60.0
DEFAULT_PYTEST_OUTPUT_LIMIT_BYTES = 1024 * 1024

_READ_CHUNK_SIZE = 8192
_PHASE_ORDER = {
    PytestPhase.COLLECTION: 0,
    PytestPhase.SETUP: 1,
    PytestPhase.CALL: 2,
    PytestPhase.TEARDOWN: 3,
}


class PytestExecutionErrorCode(str, Enum):
    """Stable codes for execution, capture, and observation-selection failures."""

    INVALID_WORKTREE_PATH = "invalid_worktree_path"
    INVALID_PYTHON_EXECUTABLE = "invalid_python_executable"
    INVALID_PYTEST_ARGUMENTS = "invalid_pytest_arguments"
    INVALID_LIMIT = "invalid_execution_limit"
    CAPTURE_SETUP_FAILED = "capture_setup_failed"
    LAUNCH_FAILED = "pytest_launch_failed"
    TIMEOUT = "pytest_timeout"
    OUTPUT_LIMIT = "pytest_output_limit"
    MISSING_CAPTURE = "missing_structured_capture"
    MALFORMED_CAPTURE = "malformed_structured_capture"
    CAPTURE_TRUNCATED = "truncated_structured_capture"
    CAPTURE_CLEANUP_FAILED = "capture_cleanup_failed"
    TEST_NOT_FOUND = "test_id_not_found"
    AMBIGUOUS_OBSERVATION = "ambiguous_test_observation"
    NO_MEANINGFUL_OBSERVATION = "no_meaningful_test_observation"
    UNSAFE_RESULT = "unsafe_execution_result"


class PytestExecutionError(RuntimeError):
    """A bounded, machine-readable pytest execution failure."""

    def __init__(
        self,
        code: PytestExecutionErrorCode,
        detail: str = "",
        *,
        returncode: int | None = None,
    ) -> None:
        if not isinstance(code, PytestExecutionErrorCode):
            raise TypeError("code must be a PytestExecutionErrorCode")
        self.code = code
        self.detail = _bounded_diagnostic(detail)
        self.returncode = returncode
        message = code.value
        if self.detail:
            message = f"{message}: {self.detail}"
        super().__init__(message)


class PytestExecutionStatus(str, Enum):
    """The deterministic status of a pytest process whose capture was valid."""

    SUCCESS = "success"
    TEST_FAILURE = "test_failure"
    COLLECTION_FAILURE = "collection_failure"
    PYTEST_INTERNAL_FAILURE = "pytest_internal_failure"
    PYTEST_USAGE_FAILURE = "pytest_usage_failure"
    NO_TESTS_COLLECTED = "no_tests_collected"
    INTERRUPTED = "interrupted"


def _ordered_observations(value: object) -> tuple[StructuredObservation, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError("observations must be an ordered list or tuple")
    observations = tuple(value)
    if any(
        not isinstance(observation, StructuredObservation)
        for observation in observations
    ):
        raise TypeError("observations must contain StructuredObservation values")
    keys = tuple((item.test_id, item.phase) for item in observations)
    if len(set(keys)) != len(keys):
        raise ValueError("observations must not contain duplicate test phases")
    return tuple(
        sorted(
            observations,
            key=lambda item: (item.test_id, _PHASE_ORDER[item.phase]),
        )
    )


@dataclass(frozen=True, slots=True)
class PytestExecutionResult:
    """Structured output from one bounded pytest process."""

    status: PytestExecutionStatus
    observations: tuple[StructuredObservation, ...]
    collection_completed: bool
    execution_completed: bool
    returncode: int
    stdout: str = ""
    stderr: str = ""
    capture_schema_version: str = PYTEST_CAPTURE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.status, PytestExecutionStatus):
            raise TypeError("status must be a PytestExecutionStatus")
        observations = _ordered_observations(self.observations)
        if not isinstance(self.collection_completed, bool):
            raise TypeError("collection_completed must be a bool")
        if not isinstance(self.execution_completed, bool):
            raise TypeError("execution_completed must be a bool")
        if not isinstance(self.returncode, int) or isinstance(self.returncode, bool):
            raise TypeError("returncode must be an integer")
        for field_name in ("stdout", "stderr"):
            if not isinstance(getattr(self, field_name), str):
                raise TypeError(f"{field_name} must be a string")
        if self.capture_schema_version != PYTEST_CAPTURE_SCHEMA_VERSION:
            raise ValueError("unsupported structured capture schema version")
        expected_returncodes: dict[PytestExecutionStatus, set[int]] = {
            PytestExecutionStatus.SUCCESS: {0},
            PytestExecutionStatus.TEST_FAILURE: {1},
            PytestExecutionStatus.COLLECTION_FAILURE: {1, 2},
            PytestExecutionStatus.PYTEST_USAGE_FAILURE: {4},
            PytestExecutionStatus.NO_TESTS_COLLECTED: {5},
            PytestExecutionStatus.INTERRUPTED: {2},
        }
        allowed_returncodes = expected_returncodes.get(self.status)
        if (
            allowed_returncodes is not None
            and self.returncode not in allowed_returncodes
        ):
            raise ValueError("status and returncode are inconsistent")
        if self.status is PytestExecutionStatus.PYTEST_INTERNAL_FAILURE and (
            self.returncode in {0, 1, 2, 4, 5}
        ):
            raise ValueError("status and returncode are inconsistent")
        if self.execution_completed and not self.collection_completed:
            raise ValueError("execution cannot complete when collection is incomplete")
        if (
            self.status is PytestExecutionStatus.COLLECTION_FAILURE
            and self.collection_completed
        ):
            raise ValueError("a collection failure cannot have completed collection")
        object.__setattr__(self, "observations", observations)


def _validate_worktree_path(value: object) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise PytestExecutionError(
            PytestExecutionErrorCode.INVALID_WORKTREE_PATH,
            "worktree_path must be a path",
        )
    try:
        raw_value = os.fspath(value)
        if not isinstance(raw_value, str):
            raise TypeError("worktree_path must use a text path")
        if any(unicodedata.category(character) == "Cc" for character in raw_value):
            raise ValueError("worktree_path must not contain control characters")
        path = Path(value)
        if not path.is_absolute():
            raise ValueError("worktree_path must be absolute")
        if path.is_symlink():
            raise ValueError("worktree_path must not be a symlink")
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise PytestExecutionError(
            PytestExecutionErrorCode.INVALID_WORKTREE_PATH,
            str(exc),
        ) from exc
    if path != resolved:
        raise PytestExecutionError(
            PytestExecutionErrorCode.INVALID_WORKTREE_PATH,
            "worktree_path must already be canonical",
        )
    if not resolved.is_dir():
        raise PytestExecutionError(
            PytestExecutionErrorCode.INVALID_WORKTREE_PATH,
            "worktree_path must be a directory",
        )
    return resolved


def _validate_python_executable(value: object) -> str:
    if not isinstance(value, (str, os.PathLike)):
        raise PytestExecutionError(
            PytestExecutionErrorCode.INVALID_PYTHON_EXECUTABLE,
            "python_executable must be one executable token",
        )
    try:
        executable = os.fspath(value)
    except TypeError as exc:
        raise PytestExecutionError(
            PytestExecutionErrorCode.INVALID_PYTHON_EXECUTABLE,
            "python_executable must be one executable token",
        ) from exc
    if not isinstance(executable, str) or not executable:
        raise PytestExecutionError(
            PytestExecutionErrorCode.INVALID_PYTHON_EXECUTABLE,
            "python_executable must not be empty",
        )
    if any(unicodedata.category(character) == "Cc" for character in executable):
        raise PytestExecutionError(
            PytestExecutionErrorCode.INVALID_PYTHON_EXECUTABLE,
            "python_executable must not contain control characters",
        )
    return executable


def _validate_pytest_arguments(value: object) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise PytestExecutionError(
            PytestExecutionErrorCode.INVALID_PYTEST_ARGUMENTS,
            "pytest_args must be an ordered list or tuple of tokens",
        )
    arguments = tuple(value)
    for argument in arguments:
        if not isinstance(argument, str):
            raise PytestExecutionError(
                PytestExecutionErrorCode.INVALID_PYTEST_ARGUMENTS,
                "pytest_args must contain only strings",
            )
        if not argument:
            raise PytestExecutionError(
                PytestExecutionErrorCode.INVALID_PYTEST_ARGUMENTS,
                "pytest_args must not contain empty arguments",
            )
        if any(unicodedata.category(character) == "Cc" for character in argument):
            raise PytestExecutionError(
                PytestExecutionErrorCode.INVALID_PYTEST_ARGUMENTS,
                "pytest_args must not contain control characters",
            )
    return arguments


def _validate_timeout(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PytestExecutionError(
            PytestExecutionErrorCode.INVALID_LIMIT,
            "timeout must be a finite positive number",
        )
    timeout = float(value)
    if not math.isfinite(timeout) or timeout <= 0:
        raise PytestExecutionError(
            PytestExecutionErrorCode.INVALID_LIMIT,
            "timeout must be a finite positive number",
        )
    return timeout


def _validate_output_limit(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise PytestExecutionError(
            PytestExecutionErrorCode.INVALID_LIMIT,
            "output_limit must be a positive integer",
        )
    return value


def _safe_process_text(value: bytes) -> str:
    text = value.decode("utf-8", errors="replace")
    rendered: list[str] = []
    for character in text:
        if character in "\n\r\t" or (
            character.isprintable() and unicodedata.category(character) != "Cc"
        ):
            rendered.append(character)
        else:
            rendered.append(f"\\u{ord(character):04x}")
    return "".join(rendered)


def _run_bounded_process(
    command: Sequence[str],
    *,
    cwd: Path,
    environment: dict[str, str],
    timeout: float,
    output_limit: int,
) -> tuple[int, bytes, bytes]:
    try:
        process = subprocess.Popen(
            list(command),
            cwd=str(cwd),
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            close_fds=True,
            start_new_session=True,
        )
    except OSError as exc:
        raise PytestExecutionError(
            PytestExecutionErrorCode.LAUNCH_FAILED,
            str(exc),
        ) from exc

    assert process.stdout is not None
    assert process.stderr is not None
    streams = {
        process.stdout.fileno(): ("stdout", process.stdout),
        process.stderr.fileno(): ("stderr", process.stderr),
    }
    buffers = {name: bytearray() for name, _stream in streams.values()}
    selector = selectors.DefaultSelector()
    for file_descriptor in streams:
        os.set_blocking(file_descriptor, False)
        selector.register(file_descriptor, selectors.EVENT_READ)

    deadline = time.monotonic() + timeout
    try:
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _stop_process(process)
                raise PytestExecutionError(
                    PytestExecutionErrorCode.TIMEOUT,
                    f"pytest exceeded {timeout:g} seconds",
                )
            events = selector.select(remaining)
            if not events:
                _stop_process(process)
                raise PytestExecutionError(
                    PytestExecutionErrorCode.TIMEOUT,
                    f"pytest exceeded {timeout:g} seconds",
                )
            for key, _mask in events:
                file_descriptor = int(key.fileobj)
                stream_name, _stream = streams[file_descriptor]
                try:
                    chunk = os.read(file_descriptor, _READ_CHUNK_SIZE)
                except BlockingIOError:
                    continue
                if not chunk:
                    selector.unregister(file_descriptor)
                    continue
                captured = sum(len(buffer) for buffer in buffers.values())
                if captured + len(chunk) > output_limit:
                    _stop_process(process)
                    raise PytestExecutionError(
                        PytestExecutionErrorCode.OUTPUT_LIMIT,
                        f"combined pytest output exceeded {output_limit} bytes",
                    )
                buffers[stream_name].extend(chunk)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _stop_process(process)
            raise PytestExecutionError(
                PytestExecutionErrorCode.TIMEOUT,
                f"pytest exceeded {timeout:g} seconds",
            )
        try:
            returncode = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired as exc:
            _stop_process(process)
            raise PytestExecutionError(
                PytestExecutionErrorCode.TIMEOUT,
                f"pytest exceeded {timeout:g} seconds",
            ) from exc
        return returncode, bytes(buffers["stdout"]), bytes(buffers["stderr"])
    finally:
        selector.close()
        if process.poll() is None:
            _stop_process(process)
        process.stdout.close()
        process.stderr.close()


_CAPTURE_PLUGIN_SOURCE = r'''
import json
import os
import tempfile

import pytest


_SCHEMA_VERSION = "difftrial.pytest.capture.v1"
_PHASE_ORDER = {"collection": 0, "setup": 1, "call": 2, "teardown": 3}


class _Capture:
    def __init__(self):
        self.path = os.environ["DIFFTRIAL_CAPTURE_PATH"]
        self.marker_path = os.environ["DIFFTRIAL_CAPTURE_MARKER_PATH"]
        self.limit = int(os.environ["DIFFTRIAL_CAPTURE_LIMIT"])
        self.observations = []
        self.collection_completed = False
        self.execution_completed = False
        self.collection_failed = False
        self.truncated = False
        self.report_categories = {}
        self.collected_test_ids = set()
        self.finished_test_ids = set()
        self.mark_loaded()

    def mark_loaded(self):
        temporary_path = None
        descriptor = None
        try:
            parent = os.path.dirname(self.marker_path) or "."
            descriptor, temporary_path = tempfile.mkstemp(
                prefix=".difftrial-plugin-", dir=parent
            )
            os.close(descriptor)
            descriptor = None
            os.replace(temporary_path, self.marker_path)
            temporary_path = None
        except BaseException:
            if descriptor is not None:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
        finally:
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except OSError:
                    pass

    def bounded(self, value):
        if not isinstance(value, str):
            return ""
        encoded = value.encode("utf-8", "replace")
        if len(encoded) <= self.limit:
            return value
        self.truncated = True
        return encoded[: self.limit].decode("utf-8", "ignore")

    def exception_category(self, report):
        category = self.report_categories.get(id(report))
        if isinstance(category, str) and category:
            return category
        longrepr = getattr(report, "longrepr", None)
        for info in (
            getattr(report, "excinfo", None),
            getattr(longrepr, "excinfo", None),
        ):
            exception_type = getattr(info, "type", None)
            name = getattr(exception_type, "__name__", None)
            if isinstance(name, str) and name:
                return name
        traceback = getattr(longrepr, "reprtraceback", None)
        entries = getattr(traceback, "reprentries", ())
        for entry in reversed(entries):
            file_location = getattr(entry, "reprfileloc", None)
            message = getattr(file_location, "message", None)
            if isinstance(message, str) and ":" in message:
                category, _separator, _detail = message.partition(":")
                if category.strip():
                    return category.strip()
        return None

    def assertion_signature(self, report):
        if self.exception_category(report) != "AssertionError":
            return None
        longrepr = getattr(report, "longrepr", None)
        crash = getattr(longrepr, "reprcrash", None)
        message = getattr(crash, "message", None)
        if isinstance(message, str) and message.strip():
            return " ".join(message.split())
        return None

    def longrepr_text(self, report):
        longrepr = getattr(report, "longrepr", None)
        crash = getattr(longrepr, "reprcrash", None)
        message = getattr(crash, "message", None)
        if isinstance(message, str) and message:
            return message
        if isinstance(longrepr, tuple):
            values = [
                str(value)
                for value in longrepr
                if isinstance(value, (str, int))
            ]
            return " ".join(values)
        return ""

    def output(self, report):
        parts = []
        for name in ("capstdout", "capstderr", "caplog"):
            value = getattr(report, name, "")
            if isinstance(value, str) and value:
                parts.append(self.bounded(value))
        longrepr = self.longrepr_text(report)
        if longrepr:
            parts.append(self.bounded(longrepr))
        return self.bounded("\n".join(parts))

    def add(self, report, phase, outcome):
        nodeid = getattr(report, "nodeid", None)
        if not isinstance(nodeid, str) or not nodeid.strip():
            self.truncated = True
            return
        self.observations.append(
            {
                "test_id": nodeid,
                "phase": phase,
                "outcome": outcome,
                "exception_category": self.exception_category(report),
                "assertion_signature": self.assertion_signature(report),
                "output": self.output(report),
            }
        )


_capture = _Capture()


@pytest.hookimpl
def pytest_collection_finish(session):
    _capture.collected_test_ids = {
        item.nodeid
        for item in session.items
        if isinstance(getattr(item, "nodeid", None), str)
    }
    _capture.collection_completed = not _capture.collection_failed


@pytest.hookimpl
def pytest_collectreport(report):
    if report.outcome == "passed":
        return
    if report.outcome == "failed":
        _capture.collection_failed = True
        outcome = "error"
    elif report.outcome == "skipped":
        outcome = "skipped"
    else:
        outcome = "error"
    _capture.add(report, "collection", outcome)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    exception_info = getattr(call, "excinfo", None)
    exception_type = getattr(exception_info, "type", None)
    category = getattr(exception_type, "__name__", None)
    if isinstance(category, str) and category:
        _capture.report_categories[id(report)] = category


@pytest.hookimpl
def pytest_runtest_logreport(report):
    if report.when not in ("setup", "call", "teardown"):
        return
    if report.outcome == "passed":
        outcome = "passed"
    elif report.outcome == "skipped":
        outcome = "skipped"
    elif report.when in ("setup", "teardown"):
        outcome = "error"
    else:
        outcome = "failed"
    _capture.add(report, report.when, outcome)
    if report.when == "teardown" and isinstance(report.nodeid, str):
        _capture.finished_test_ids.add(report.nodeid)


def _write_capture(session, exitstatus):
    _capture.collection_completed = (
        _capture.collection_completed and not _capture.collection_failed
    )
    _capture.execution_completed = (
        _capture.collection_completed
        and not getattr(session.config.option, "collectonly", False)
        and exitstatus in (0, 1, 5)
        and _capture.finished_test_ids == _capture.collected_test_ids
    )
    observations = sorted(
        _capture.observations,
        key=lambda item: (
            item["test_id"],
            _PHASE_ORDER.get(item["phase"], 99),
        ),
    )
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "collection_completed": _capture.collection_completed,
        "execution_completed": _capture.execution_completed,
        "collection_failed": _capture.collection_failed,
        "truncated": _capture.truncated,
        "observations": observations,
    }
    parent = os.path.dirname(_capture.path) or "."
    temporary_path = None
    descriptor = None
    try:
        descriptor, temporary_path = tempfile.mkstemp(
            prefix=".difftrial-capture-", dir=parent
        )
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            descriptor = None
            json.dump(
                payload,
                stream,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, _capture.path)
        temporary_path = None
    except BaseException:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
    finally:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass


@pytest.hookimpl
def pytest_sessionfinish(session, exitstatus):
    _write_capture(session, exitstatus)
'''


@dataclass(frozen=True, slots=True)
class _ParsedCapture:
    observations: tuple[StructuredObservation, ...]
    collection_completed: bool
    execution_completed: bool
    collection_failed: bool


def _capture_error(
    code: PytestExecutionErrorCode,
    detail: str,
    *,
    returncode: int | None = None,
) -> PytestExecutionError:
    return PytestExecutionError(code, detail, returncode=returncode)


def _read_capture(path: Path, output_limit: int) -> _ParsedCapture:
    try:
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_symlink() or not path.is_file():
            raise OSError("structured capture is not a regular file")
        with path.open("rb") as stream:
            data = stream.read(output_limit + 1)
    except FileNotFoundError as exc:
        raise _capture_error(
            PytestExecutionErrorCode.MISSING_CAPTURE,
            "pytest did not create the structured capture",
        ) from exc
    except OSError as exc:
        raise _capture_error(
            PytestExecutionErrorCode.MALFORMED_CAPTURE,
            str(exc),
        ) from exc
    if len(data) > output_limit:
        raise _capture_error(
            PytestExecutionErrorCode.OUTPUT_LIMIT,
            f"structured capture exceeded {output_limit} bytes",
        )
    try:
        payload = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _capture_error(
            PytestExecutionErrorCode.MALFORMED_CAPTURE,
            "structured capture is not valid JSON",
        ) from exc
    if not isinstance(payload, dict):
        raise _capture_error(
            PytestExecutionErrorCode.MALFORMED_CAPTURE,
            "structured capture root must be an object",
        )
    expected_keys = {
        "schema_version",
        "collection_completed",
        "execution_completed",
        "collection_failed",
        "truncated",
        "observations",
    }
    if set(payload) != expected_keys:
        raise _capture_error(
            PytestExecutionErrorCode.MALFORMED_CAPTURE,
            "structured capture has an unexpected schema",
        )
    if payload["schema_version"] != PYTEST_CAPTURE_SCHEMA_VERSION:
        raise _capture_error(
            PytestExecutionErrorCode.MALFORMED_CAPTURE,
            "structured capture schema version is unsupported",
        )
    for field_name in (
        "collection_completed",
        "execution_completed",
        "collection_failed",
        "truncated",
    ):
        if not isinstance(payload[field_name], bool):
            raise _capture_error(
                PytestExecutionErrorCode.MALFORMED_CAPTURE,
                f"structured capture field {field_name!r} must be a boolean",
            )
    if payload["truncated"]:
        raise _capture_error(
            PytestExecutionErrorCode.CAPTURE_TRUNCATED,
            "pytest truncated structured observation data",
        )
    raw_observations = payload["observations"]
    if not isinstance(raw_observations, list):
        raise _capture_error(
            PytestExecutionErrorCode.MALFORMED_CAPTURE,
            "structured capture observations must be a list",
        )

    observations: list[StructuredObservation] = []
    expected_observation_keys = {
        "test_id",
        "phase",
        "outcome",
        "exception_category",
        "assertion_signature",
        "output",
    }
    for raw_observation in raw_observations:
        if (
            not isinstance(raw_observation, dict)
            or set(raw_observation) != expected_observation_keys
        ):
            raise _capture_error(
                PytestExecutionErrorCode.MALFORMED_CAPTURE,
                "structured capture contains an invalid observation",
            )
        for field_name in ("test_id", "phase", "outcome", "output"):
            if not isinstance(raw_observation[field_name], str):
                raise _capture_error(
                    PytestExecutionErrorCode.MALFORMED_CAPTURE,
                    f"observation field {field_name!r} must be a string",
                )
        for field_name in ("exception_category", "assertion_signature"):
            value = raw_observation[field_name]
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise _capture_error(
                    PytestExecutionErrorCode.MALFORMED_CAPTURE,
                    f"observation field {field_name!r} must be a nonempty string or null",
                )
        if len(raw_observation["output"].encode("utf-8")) > output_limit:
            raise _capture_error(
                PytestExecutionErrorCode.CAPTURE_TRUNCATED,
                "an observation exceeded the configured output limit",
            )
        try:
            phase = PytestPhase(raw_observation["phase"])
            outcome = ObservedOutcome(raw_observation["outcome"])
            observations.append(
                StructuredObservation(
                    test_id=raw_observation["test_id"],
                    phase=phase,
                    outcome=outcome,
                    exception_category=raw_observation["exception_category"],
                    assertion_signature=raw_observation["assertion_signature"],
                    output=raw_observation["output"],
                )
            )
        except (TypeError, ValueError) as exc:
            raise _capture_error(
                PytestExecutionErrorCode.MALFORMED_CAPTURE,
                str(exc),
            ) from exc
    try:
        normalised = _ordered_observations(observations)
    except (TypeError, ValueError) as exc:
        raise _capture_error(
            PytestExecutionErrorCode.MALFORMED_CAPTURE,
            str(exc),
        ) from exc
    return _ParsedCapture(
        observations=normalised,
        collection_completed=payload["collection_completed"],
        execution_completed=payload["execution_completed"],
        collection_failed=payload["collection_failed"],
    )


def _status_for(returncode: int, capture: _ParsedCapture) -> PytestExecutionStatus:
    if returncode == 3:
        return PytestExecutionStatus.PYTEST_INTERNAL_FAILURE
    if returncode == 4:
        return PytestExecutionStatus.PYTEST_USAGE_FAILURE
    if capture.collection_failed:
        return PytestExecutionStatus.COLLECTION_FAILURE
    if returncode == 0:
        return PytestExecutionStatus.SUCCESS
    if returncode == 1:
        return PytestExecutionStatus.TEST_FAILURE
    if returncode == 2:
        return PytestExecutionStatus.INTERRUPTED
    if returncode == 5:
        return PytestExecutionStatus.NO_TESTS_COLLECTED
    return PytestExecutionStatus.PYTEST_INTERNAL_FAILURE


def _capture_root() -> tuple[Path, str, Path, Path, Path]:
    root: Path | None = None
    try:
        root = Path(tempfile.mkdtemp(prefix="difftrial-pytest-")).resolve(strict=True)
        module_name = f"_difftrial_capture_{uuid.uuid4().hex}"
        module_path = root / f"{module_name}.py"
        capture_path = root / "capture.json"
        marker_path = root / "plugin-loaded"
        module_path.write_text(_CAPTURE_PLUGIN_SOURCE, encoding="utf-8")
    except (OSError, RuntimeError, ValueError) as exc:
        if root is not None:
            try:
                _cleanup_capture_root(root)
            except BaseException as cleanup:
                raise BaseExceptionGroup(
                    "pytest capture setup and cleanup failed",
                    [exc, cleanup],
                ) from exc
        raise PytestExecutionError(
            PytestExecutionErrorCode.CAPTURE_SETUP_FAILED,
            str(exc),
        ) from exc
    return root, module_name, module_path, capture_path, marker_path


def _cleanup_capture_root(root: Path) -> None:
    try:
        if root.is_symlink():
            raise ValueError("capture root must not be a symlink")
        resolved = root.resolve(strict=False)
        if resolved != root:
            raise ValueError("capture root changed while pytest was running")
        if root.exists():
            if not root.is_dir():
                raise ValueError("capture root is no longer a directory")
            import shutil

            shutil.rmtree(root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise PytestExecutionError(
            PytestExecutionErrorCode.CAPTURE_CLEANUP_FAILED,
            str(exc),
        ) from exc


def run_pytest(
    worktree_path: str | os.PathLike[str],
    python_executable: str | os.PathLike[str],
    pytest_args: Sequence[str] = (),
    *,
    timeout: float = DEFAULT_PYTEST_TIMEOUT_SECONDS,
    output_limit: int = DEFAULT_PYTEST_OUTPUT_LIMIT_BYTES,
) -> PytestExecutionResult:
    """Run ``python -m pytest`` with bounded structured capture.

    The path and executable are individual process arguments.  No shell command
    string is accepted, and all capture artifacts are kept outside the worktree.
    """

    working_directory = _validate_worktree_path(worktree_path)
    executable = _validate_python_executable(python_executable)
    arguments = _validate_pytest_arguments(pytest_args)
    checked_timeout = _validate_timeout(timeout)
    checked_output_limit = _validate_output_limit(output_limit)

    root, module_name, _module_path, capture_path, marker_path = _capture_root()
    environment = dict(os.environ)
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(root), existing_pythonpath) if part
    )
    environment["DIFFTRIAL_CAPTURE_PATH"] = str(capture_path)
    environment["DIFFTRIAL_CAPTURE_MARKER_PATH"] = str(marker_path)
    environment["DIFFTRIAL_CAPTURE_LIMIT"] = str(checked_output_limit)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment.pop("PYTEST_ADDOPTS", None)
    environment.pop("PYTEST_PLUGINS", None)

    command = [
        executable,
        "-m",
        "pytest",
        "-p",
        module_name,
        "-o",
        f"cache_dir={root / 'pytest-cache'}",
        *arguments,
    ]
    try:
        try:
            returncode, stdout, stderr = _run_bounded_process(
                command,
                cwd=working_directory,
                environment=environment,
                timeout=checked_timeout,
                output_limit=checked_output_limit,
            )
            try:
                capture = _read_capture(capture_path, checked_output_limit)
            except PytestExecutionError as exc:
                # Pytest can terminate during argument parsing or session
                # startup, before any session hook can atomically write the
                # capture.  The exit code still gives those two built-in
                # process-level failure classes a deterministic meaning; all
                # ordinary runs still require a valid capture.
                if (
                    exc.code is not PytestExecutionErrorCode.MISSING_CAPTURE
                    or returncode not in (3, 4)
                    or not marker_path.is_file()
                ):
                    raise
                capture = _ParsedCapture((), False, False, False)
            result = PytestExecutionResult(
                status=_status_for(returncode, capture),
                observations=capture.observations,
                collection_completed=capture.collection_completed,
                execution_completed=capture.execution_completed,
                returncode=returncode,
                stdout=_safe_process_text(stdout),
                stderr=_safe_process_text(stderr),
            )
        except PytestExecutionError:
            raise
        except (TypeError, ValueError) as exc:
            raise PytestExecutionError(
                PytestExecutionErrorCode.UNSAFE_RESULT,
                str(exc),
            ) from exc
    except BaseException as original:
        try:
            _cleanup_capture_root(root)
        except BaseException as cleanup:
            raise BaseExceptionGroup(
                "pytest execution and capture cleanup failed",
                [original, cleanup],
            ) from original
        raise
    else:
        _cleanup_capture_root(root)
        return result


def _require_test_id(test_id: object) -> str:
    if not isinstance(test_id, str):
        raise PytestExecutionError(
            PytestExecutionErrorCode.TEST_NOT_FOUND,
            "test_id must be a string",
        )
    if not test_id.strip():
        raise PytestExecutionError(
            PytestExecutionErrorCode.TEST_NOT_FOUND,
            "test_id must not be empty",
        )
    return test_id


def select_observation(
    execution: PytestExecutionResult,
    test_id: str,
) -> StructuredObservation:
    """Select one exact test's meaningful lifecycle observation."""

    if not isinstance(execution, PytestExecutionResult):
        raise TypeError("execution must be a PytestExecutionResult")
    exact_id = _require_test_id(test_id)
    matching = tuple(
        observation
        for observation in execution.observations
        if observation.test_id == exact_id
    )
    if not matching:
        raise PytestExecutionError(
            PytestExecutionErrorCode.TEST_NOT_FOUND,
            f"no observation for exact test ID {exact_id!r}",
        )
    nonpassing = tuple(
        observation
        for observation in matching
        if observation.outcome is not ObservedOutcome.PASSED
    )
    if len(nonpassing) > 1:
        raise PytestExecutionError(
            PytestExecutionErrorCode.AMBIGUOUS_OBSERVATION,
            f"multiple non-passing phases for exact test ID {exact_id!r}",
        )
    if nonpassing:
        return nonpassing[0]
    for observation in matching:
        if observation.phase is PytestPhase.CALL:
            return observation
    raise PytestExecutionError(
        PytestExecutionErrorCode.NO_MEANINGFUL_OBSERVATION,
        f"no successful call phase for exact test ID {exact_id!r}",
    )


def regression_run_from_execution(execution: PytestExecutionResult) -> RegressionRun:
    """Convert structured lifecycle observations to final test outcomes."""

    if not isinstance(execution, PytestExecutionResult):
        raise TypeError("execution must be a PytestExecutionResult")
    test_ids = sorted(
        {
            observation.test_id
            for observation in execution.observations
            if observation.phase is not PytestPhase.COLLECTION
        }
    )
    final_outcomes: list[RegressionTestOutcome] = []
    for test_id in test_ids:
        observation = select_observation(execution, test_id)
        final_outcomes.append(
            RegressionTestOutcome(test_id=test_id, outcome=observation.outcome)
        )
    return RegressionRun(
        observations=tuple(final_outcomes),
        collection_completed=execution.collection_completed,
        execution_completed=execution.execution_completed,
    )


__all__ = [
    "DEFAULT_PYTEST_OUTPUT_LIMIT_BYTES",
    "DEFAULT_PYTEST_TIMEOUT_SECONDS",
    "PYTEST_CAPTURE_SCHEMA_VERSION",
    "PytestExecutionError",
    "PytestExecutionErrorCode",
    "PytestExecutionResult",
    "PytestExecutionStatus",
    "regression_run_from_execution",
    "run_pytest",
    "select_observation",
]
