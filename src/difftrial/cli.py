"""The provisional command-line adapter for one bounded verification run."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import stat
import sys
import tempfile
import unicodedata
from typing import Sequence

from .evidence import DEFAULT_EVIDENCE_SIZE_LIMIT_BYTES, EvidenceOverlayError
from .git_inspection import GitInspectionError, _bounded_diagnostic
from .models import (
    BaselineExpectation,
    ObservedOutcome,
    OverallVerdict,
    PytestPhase,
)
from .orchestration import (
    VerificationExecutionError,
    run_verification,
)
from .pytest_execution import (
    DEFAULT_PYTEST_OUTPUT_LIMIT_BYTES,
    DEFAULT_PYTEST_TIMEOUT_SECONDS,
)
from .reporting import render_json_report, render_markdown_report
from .worktrees import WorktreeError


class _CliIssue(RuntimeError):
    """A bounded CLI error that is safe to present on stderr."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = _bounded_diagnostic(detail)
        message = code
        if self.detail:
            message = f"{message}: {self.detail}"
        super().__init__(message)


class _CliValidationError(_CliIssue):
    pass


class _CliOperationalError(_CliIssue):
    pass


class _ArgumentParser(argparse.ArgumentParser):
    """Argparse with bounded diagnostics for untrusted option values."""

    def error(self, message: str) -> None:
        safe_message = _bounded_diagnostic(message)
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: error: {safe_message}\n")


@dataclass(frozen=True, slots=True)
class _OutputTarget:
    """A prevalidated output destination; ``None`` means stdout."""

    label: str
    path: Path | None
    parent_device: int | None = None
    parent_inode: int | None = None
    destination_device: int | None = None
    destination_inode: int | None = None


_CONTROL_CATEGORIES = {"Cc", "Cf", "Cs", "Zl", "Zp"}


def _contains_control(value: str) -> bool:
    return any(
        unicodedata.category(character) in _CONTROL_CATEGORIES
        for character in value
    )


def _require_text(
    value: object,
    field_name: str,
) -> str:
    if not isinstance(value, str):
        raise _CliValidationError("invalid_value", f"{field_name} must be text")
    if not value or not value.strip():
        raise _CliValidationError("empty_value", f"{field_name} must not be empty")
    if _contains_control(value):
        raise _CliValidationError(
            "control_character",
            f"{field_name} must not contain control characters",
        )
    return value


def _require_token(value: object, field_name: str) -> str:
    return _require_text(value, field_name)


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a finite positive number") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return parsed


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value, 10)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        prog="difftrial",
        description="Verify one bounded base-to-candidate transition.",
        epilog=(
            "Values beginning with '-' must use an equals form, for example "
            "--targeted-pytest-arg=-q."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser(
        "verify",
        help="run one bounded trusted-local verification",
        description="Run one bounded trusted-local verification.",
        epilog=(
            "Values beginning with '-' must use an equals form, for example "
            "--targeted-pytest-arg=-q."
        ),
    )
    verify.add_argument("--base", required=True, help="base Git ref")
    verify.add_argument(
        "--evidence",
        required=True,
        help="one repository-relative candidate evidence path",
    )
    verify.add_argument("--test-id", required=True, help="exact pytest node ID")
    verify.add_argument(
        "--regression",
        action="append",
        required=True,
        help="pytest regression selection; repeat in the desired order",
    )
    verify.add_argument(
        "--repository",
        default=".",
        help="repository root or path inside it (default: current directory)",
    )
    verify.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable (default: current interpreter)",
    )
    verify.add_argument(
        "--phase",
        choices=("setup", "call", "teardown"),
        default="call",
        help="expected baseline phase (default: call)",
    )
    verify.add_argument(
        "--outcome",
        choices=("failed", "error"),
        default="failed",
        help="expected baseline outcome (default: failed)",
    )
    verify.add_argument("--exception-category")
    verify.add_argument("--assertion-signature")
    verify.add_argument(
        "--require-output-fragment",
        action="append",
        default=[],
        help="require this exact output fragment; repeatable",
    )
    verify.add_argument(
        "--forbid-output-fragment",
        action="append",
        default=[],
        help="forbid this exact output fragment; repeatable",
    )
    verify.add_argument(
        "--targeted-pytest-arg",
        action="append",
        default=[],
        help="one targeted pytest token; repeatable",
    )
    verify.add_argument(
        "--regression-pytest-arg",
        action="append",
        default=[],
        help="one regression pytest token; repeatable",
    )
    verify.add_argument(
        "--timeout",
        type=_positive_float,
        default=DEFAULT_PYTEST_TIMEOUT_SECONDS,
        help="positive pytest timeout in seconds",
    )
    verify.add_argument(
        "--output-limit",
        type=_positive_integer,
        default=DEFAULT_PYTEST_OUTPUT_LIMIT_BYTES,
        help="positive combined stdout/stderr byte limit",
    )
    verify.add_argument(
        "--evidence-size-limit",
        type=_positive_integer,
        default=DEFAULT_EVIDENCE_SIZE_LIMIT_BYTES,
        help="positive evidence byte limit",
    )
    verify.add_argument(
        "--markdown-output",
        default="-",
        help="Markdown file path or '-' for stdout (default: '-')",
    )
    verify.add_argument(
        "--json-output",
        default=None,
        help="optional JSON file path or '-' for stdout",
    )
    return parser


def _validate_cli_arguments(args: argparse.Namespace) -> None:
    _require_text(args.base, "base ref")
    if args.base.startswith("-"):
        raise _CliValidationError(
            "unsafe_base_ref",
            "base ref must not begin with '-'",
        )
    _require_text(args.evidence, "evidence path")
    _require_text(args.test_id, "test ID")
    _require_text(args.repository, "repository path")
    _require_text(args.python, "Python executable")

    regressions = tuple(args.regression or ())
    if not regressions:
        raise _CliValidationError(
            "missing_regression_selection",
            "at least one regression selection is required",
        )
    for index, value in enumerate(regressions):
        _require_token(value, f"regression selection {index + 1}")

    for field_name in (
        "exception_category",
        "assertion_signature",
    ):
        value = getattr(args, field_name)
        if value is not None:
            _require_text(value, field_name)

    for field_name in (
        "require_output_fragment",
        "forbid_output_fragment",
        "targeted_pytest_arg",
        "regression_pytest_arg",
    ):
        values = tuple(getattr(args, field_name) or ())
        for index, value in enumerate(values):
            _require_token(value, f"{field_name} {index + 1}")

    # The parser validates the numeric types and positivity.  These checks keep
    # direct Namespace construction deterministic for tests and future callers.
    if (
        isinstance(args.timeout, bool)
        or not isinstance(args.timeout, (int, float))
        or not math.isfinite(float(args.timeout))
        or float(args.timeout) <= 0
    ):
        raise _CliValidationError("invalid_timeout", "timeout must be positive")
    for field_name in ("output_limit", "evidence_size_limit"):
        value = getattr(args, field_name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise _CliValidationError(
                "invalid_limit",
                f"{field_name.replace('_', ' ')} must be a positive integer",
            )


def _canonical_output_target(raw_value: object, label: str) -> _OutputTarget:
    if raw_value == "-":
        return _OutputTarget(label, None)
    value = _require_text(raw_value, label)
    try:
        raw_path = Path(value)
    except (TypeError, ValueError, OSError) as exc:
        raise _CliValidationError(
            "invalid_output_destination",
            f"{label} is not a valid path: {exc}",
        ) from exc
    lexical_value = value.replace(os.altsep, os.sep) if os.altsep else value
    if any(part in {".", ".."} for part in lexical_value.split(os.sep)):
        raise _CliValidationError(
            "noncanonical_output_destination",
            f"{label} must not contain '.' or '..' path components",
        )

    try:
        current_directory = Path.cwd().resolve(strict=True)
        candidate = raw_path if raw_path.is_absolute() else current_directory / raw_path
        parent = candidate.parent
        canonical_parent = parent.resolve(strict=True)
        parent_stat = os.lstat(parent)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise _CliValidationError(
            "missing_output_parent",
            f"{label} parent directory does not exist",
        ) from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise _CliValidationError(
            "invalid_output_destination",
            f"could not inspect {label} parent directory: {exc}",
        ) from exc

    if (
        canonical_parent != parent
        or not stat.S_ISDIR(parent_stat.st_mode)
        or stat.S_ISLNK(parent_stat.st_mode)
    ):
        raise _CliValidationError(
            "noncanonical_output_destination",
            f"{label} must have a canonical, non-symlink directory parent",
        )
    destination = canonical_parent / candidate.name
    try:
        destination_stat = os.lstat(destination)
    except FileNotFoundError:
        destination_stat = None
    except OSError as exc:
        raise _CliValidationError(
            "invalid_output_destination",
            f"could not inspect {label}: {exc}",
        ) from exc
    if destination_stat is not None:
        if stat.S_ISLNK(destination_stat.st_mode):
            raise _CliValidationError(
                "symlink_output_destination",
                f"{label} must not be a symlink",
            )
        if stat.S_ISDIR(destination_stat.st_mode):
            raise _CliValidationError(
                "directory_output_destination",
                f"{label} must be a file path",
            )
        if not stat.S_ISREG(destination_stat.st_mode):
            raise _CliValidationError(
                "invalid_output_destination",
                f"{label} must name a regular file",
            )
    return _OutputTarget(
        label,
        destination,
        parent_device=parent_stat.st_dev,
        parent_inode=parent_stat.st_ino,
        destination_device=(
            None if destination_stat is None else destination_stat.st_dev
        ),
        destination_inode=(
            None if destination_stat is None else destination_stat.st_ino
        ),
    )


def _validate_output_targets(
    markdown_value: object,
    json_value: object | None,
) -> tuple[_OutputTarget, _OutputTarget | None]:
    markdown = _canonical_output_target(markdown_value, "Markdown output")
    json_target = (
        None
        if json_value is None
        else _canonical_output_target(json_value, "JSON output")
    )
    if markdown.path is None and json_target is not None and json_target.path is None:
        raise _CliValidationError(
            "both_outputs_stdout",
            "Markdown and JSON outputs cannot both target stdout",
        )
    if (
        markdown.path is not None
        and json_target is not None
        and json_target.path is not None
        and markdown.path == json_target.path
    ):
        raise _CliValidationError(
            "duplicate_output_destination",
            "Markdown and JSON outputs must use distinct destinations",
        )
    return markdown, json_target


def _build_expectation(args: argparse.Namespace) -> BaselineExpectation:
    try:
        return BaselineExpectation(
            test_id=args.test_id,
            phase=PytestPhase(args.phase),
            outcome=ObservedOutcome(args.outcome),
            exception_category=args.exception_category,
            assertion_signature=args.assertion_signature,
            required_output_fragments=tuple(args.require_output_fragment or ()),
            forbidden_output_fragments=tuple(args.forbid_output_fragment or ()),
        )
    except (TypeError, ValueError) as exc:
        raise _CliValidationError("invalid_expectation", str(exc)) from exc


def _cleanup_temp_file(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise _CliOperationalError(
            "output_cleanup_failed",
            f"could not remove temporary output: {exc}",
        ) from exc


def _raise_write_failure(
    temporary_path: str | None,
    error: _CliIssue,
) -> None:
    if temporary_path is None:
        raise error
    try:
        _cleanup_temp_file(temporary_path)
    except _CliOperationalError as cleanup_error:
        raise BaseExceptionGroup(
            "output write and cleanup failed",
            [error, cleanup_error],
        ) from error
    raise error


def _check_destination_before_replace(target: _OutputTarget) -> None:
    assert target.path is not None
    destination = target.path
    parent = destination.parent
    try:
        parent_stat = os.lstat(parent)
        resolved_parent = parent.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise _CliOperationalError(
            "output_parent_changed",
            f"could not recheck output parent: {exc}",
        ) from exc
    if (
        resolved_parent != parent
        or stat.S_ISLNK(parent_stat.st_mode)
        or not stat.S_ISDIR(parent_stat.st_mode)
        or parent_stat.st_dev != target.parent_device
        or parent_stat.st_ino != target.parent_inode
    ):
        raise _CliOperationalError(
            "output_parent_changed",
            "output parent changed after validation",
        )

    try:
        current = os.lstat(destination)
    except FileNotFoundError:
        if target.destination_device is None and target.destination_inode is None:
            return
        raise _CliOperationalError(
            "output_destination_changed",
            "output destination disappeared after validation",
        )
    except OSError as exc:
        raise _CliOperationalError(
            "output_validation_failed",
            f"could not recheck output destination: {exc}",
        ) from exc
    if target.destination_device is None or target.destination_inode is None:
        raise _CliOperationalError(
            "output_destination_changed",
            "output destination appeared after validation",
        )
    if (
        stat.S_ISLNK(current.st_mode)
        or not stat.S_ISREG(current.st_mode)
        or current.st_dev != target.destination_device
        or current.st_ino != target.destination_inode
    ):
        raise _CliOperationalError(
            "output_destination_changed",
            "output destination changed after validation",
        )


def _write_file_output(target: _OutputTarget, content: str) -> None:
    assert target.path is not None
    destination = target.path
    temporary_path: str | None = None
    try:
        _check_destination_before_replace(target)
        try:
            encoded = content.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise _CliOperationalError(
                "output_not_utf8",
                f"{target.label} could not be encoded as UTF-8",
            ) from exc
        descriptor, temporary_path = tempfile.mkstemp(
            prefix=f".{destination.name}.difftrial-",
            dir=str(destination.parent),
        )
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        _check_destination_before_replace(target)
        os.replace(temporary_path, destination)
        temporary_path = None
    except _CliIssue as exc:
        _raise_write_failure(temporary_path, exc)
    except (OSError, UnicodeEncodeError) as exc:
        _raise_write_failure(
            temporary_path,
            _CliOperationalError(
                "output_write_failed",
                f"could not write {target.label}: {exc}",
            ),
        )


def _write_stdout_output(label: str, content: str) -> None:
    try:
        sys.stdout.write(content)
        sys.stdout.flush()
    except (OSError, UnicodeEncodeError) as exc:
        raise _CliOperationalError(
            "stdout_write_failed",
            f"could not write {label} to stdout: {exc}",
        ) from exc


def _write_outputs(
    markdown: _OutputTarget,
    markdown_content: str,
    json_target: _OutputTarget | None,
    json_content: str | None,
) -> None:
    # Complete file writes before emitting stdout, so an output-path failure
    # does not leave a successful-looking report in a pipe.
    if markdown.path is not None:
        _write_file_output(markdown, markdown_content)
    if (
        json_target is not None
        and json_target.path is not None
        and json_content is not None
    ):
        _write_file_output(json_target, json_content)
    if markdown.path is None:
        _write_stdout_output(markdown.label, markdown_content)
    if (
        json_target is not None
        and json_target.path is None
        and json_content is not None
    ):
        _write_stdout_output(json_target.label, json_content)


def _run_verify(args: argparse.Namespace) -> int:
    _validate_cli_arguments(args)
    markdown_target, json_target = _validate_output_targets(
        args.markdown_output,
        args.json_output,
    )
    expectation = _build_expectation(args)
    targeted_args = tuple(args.targeted_pytest_arg or ()) + (args.test_id,)
    regression_args = tuple(args.regression_pytest_arg or ()) + tuple(args.regression)
    result = run_verification(
        args.repository,
        args.base,
        args.evidence,
        expectation,
        args.python,
        targeted_args,
        regression_args,
        timeout=args.timeout,
        output_limit=args.output_limit,
        evidence_size_limit=args.evidence_size_limit,
    )
    markdown_content = render_markdown_report(result)
    json_content = (
        render_json_report(result)
        if json_target is not None
        else None
    )
    _write_outputs(
        markdown_target,
        markdown_content,
        json_target,
        json_content,
    )
    if result.evaluation.verdict is OverallVerdict.VERIFIED_TRANSITION:
        return 0
    return 1


def _expected_error_diagnostic(error: BaseException) -> str:
    if isinstance(error, _CliIssue):
        return f"{error.code}: {error.detail}".rstrip(": ")
    if isinstance(error, GitInspectionError):
        return f"git:{error.code.value}"
    if isinstance(error, WorktreeError):
        return f"worktree:{error.code.value}"
    if isinstance(error, EvidenceOverlayError):
        return f"evidence:{error.code.value}"
    if isinstance(error, VerificationExecutionError):
        return f"pytest:{error.stage.value}:{error.code.value}"
    if isinstance(error, BaseExceptionGroup):
        details = "; ".join(
            _expected_error_diagnostic(leaf)
            for leaf in _expected_error_leaves(error)
        )
        return _bounded_diagnostic(details)
    return _bounded_diagnostic(str(error))


def _expected_error_leaves(error: BaseExceptionGroup) -> tuple[BaseException, ...]:
    leaves: list[BaseException] = []
    for child in error.exceptions:
        if isinstance(child, BaseExceptionGroup):
            leaves.extend(_expected_error_leaves(child))
        else:
            leaves.append(child)
    return tuple(leaves)


_EXPECTED_OPERATIONAL_ERRORS = (
    _CliOperationalError,
    GitInspectionError,
    WorktreeError,
    EvidenceOverlayError,
    VerificationExecutionError,
)


def _is_expected_operational_group(error: BaseExceptionGroup) -> bool:
    leaves = _expected_error_leaves(error)
    return bool(leaves) and all(
        isinstance(leaf, _EXPECTED_OPERATIONAL_ERRORS) for leaf in leaves
    )


def _write_error(error: BaseException) -> None:
    diagnostic = _bounded_diagnostic(_expected_error_diagnostic(error))
    sys.stderr.write(f"difftrial: {diagnostic}\n")
    sys.stderr.flush()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its stable process exit code."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command != "verify":
        # ``required=True`` makes this unreachable for argparse callers, while
        # retaining a deterministic branch for a directly constructed Namespace.
        raise _CliValidationError("unknown_command", "a command is required")
    try:
        return _run_verify(args)
    except _CliValidationError as exc:
        _write_error(exc)
        return 2
    except (
        _CliOperationalError,
        GitInspectionError,
        WorktreeError,
        EvidenceOverlayError,
        VerificationExecutionError,
    ) as exc:
        _write_error(exc)
        return 3
    except BaseExceptionGroup as exc:
        if not _is_expected_operational_group(exc):
            raise
        _write_error(exc)
        return 3


__all__ = ["main"]
