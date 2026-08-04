"""Read-only Git inspection and deterministic revision selection."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import re
import selectors
import signal
import subprocess
import time
import unicodedata
from typing import Sequence


DEFAULT_GIT_TIMEOUT_SECONDS = 10.0
DEFAULT_OUTPUT_LIMIT_BYTES = 64 * 1024
_DIAGNOSTIC_LIMIT = 2048
_READ_CHUNK_SIZE = 8192
_SHA_PATTERN = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")


class GitErrorCode(str, Enum):
    """Stable error codes for expected inspection and command failures."""

    PATH_NOT_FOUND = "path_not_found"
    NOT_A_REPOSITORY = "not_a_repository"
    BARE_REPOSITORY = "bare_repository"
    DIRTY_WORKTREE = "dirty_worktree"
    INVALID_BASE_REF = "invalid_base_ref"
    BASE_REF_NOT_FOUND = "base_ref_not_found"
    MISSING_HEAD = "missing_head"
    NO_MERGE_BASE = "no_merge_base"
    AMBIGUOUS_MERGE_BASE = "ambiguous_merge_base"
    INVALID_COMMAND = "invalid_git_command"
    COMMAND_FAILED = "git_command_failed"
    COMMAND_TIMEOUT = "git_command_timeout"
    OUTPUT_LIMIT = "git_output_limit"


class GitInspectionError(RuntimeError):
    """A bounded, machine-readable failure from Git inspection."""

    def __init__(
        self,
        code: GitErrorCode,
        detail: str = "",
        *,
        returncode: int | None = None,
    ) -> None:
        self.code = code
        self.detail = _bounded_diagnostic(detail)
        self.returncode = returncode
        message = code.value
        if self.detail:
            message = f"{message}: {self.detail}"
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class GitCommandResult:
    """Bounded output from one Git command."""

    returncode: int
    stdout: bytes
    stderr: bytes


@dataclass(frozen=True, slots=True)
class RevisionSelection:
    """The committed revisions selected from one clean candidate repository."""

    repository_root: Path
    requested_base_ref: str
    base_tip_sha: str
    merge_base_sha: str
    candidate_head_sha: str

    def __post_init__(self) -> None:
        if not isinstance(self.repository_root, Path):
            raise TypeError("repository_root must be a Path")
        if not self.repository_root.is_absolute():
            raise ValueError("repository_root must be absolute")
        if not isinstance(self.requested_base_ref, str):
            raise TypeError("requested_base_ref must be a string")
        if not self.requested_base_ref.strip():
            raise ValueError("requested_base_ref must not be empty")
        for field_name in ("base_tip_sha", "merge_base_sha", "candidate_head_sha"):
            value = getattr(self, field_name)
            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string")
            if not _SHA_PATTERN.fullmatch(value):
                raise ValueError(f"{field_name} must be a commit SHA")


def _bounded_diagnostic(value: bytes | str) -> str:
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = value

    rendered: list[str] = []
    for character in text:
        if character == "\n":
            rendered.append(r"\n")
        elif character == "\r":
            rendered.append(r"\r")
        elif character == "\t":
            rendered.append(r"\t")
        elif character.isprintable() and unicodedata.category(character) != "Cc":
            rendered.append(character)
        else:
            rendered.append(f"\\u{ord(character):04x}")
        if sum(len(part) for part in rendered) >= _DIAGNOSTIC_LIMIT:
            break
    return "".join(rendered)[:_DIAGNOSTIC_LIMIT].strip()


def _git_environment() -> dict[str, str]:
    # Inherited Git variables can redirect repository discovery, the worktree,
    # the index, object storage, or configuration. Preserve the ordinary
    # process environment while rebuilding the Git-specific portion from a
    # small deterministic set.
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith("GIT_")
    }
    environment.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            "GIT_TERMINAL_PROMPT": "0",
            "LC_ALL": "C",
            "LANG": "C",
        }
    )
    return environment


def _stop_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        try:
            if hasattr(os, "killpg"):
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except (PermissionError, ProcessLookupError):
            pass
    try:
        process.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        process.wait()


def _run_git_command(
    args: Sequence[str],
    *,
    cwd: str | os.PathLike[str],
    timeout: float = DEFAULT_GIT_TIMEOUT_SECONDS,
    output_limit: int = DEFAULT_OUTPUT_LIMIT_BYTES,
) -> GitCommandResult:
    """Run one bounded, argument-array Git command without shell evaluation."""

    if not isinstance(args, (list, tuple)) or not all(
        isinstance(argument, str) for argument in args
    ):
        raise GitInspectionError(
            GitErrorCode.INVALID_COMMAND,
            "args must be a list or tuple of strings",
        )
    if any("\x00" in argument for argument in args):
        raise GitInspectionError(
            GitErrorCode.INVALID_COMMAND,
            "args must not contain NUL characters",
        )
    if not math.isfinite(timeout) or timeout <= 0:
        raise GitInspectionError(
            GitErrorCode.INVALID_COMMAND,
            "timeout must be finite and greater than zero",
        )
    if not isinstance(output_limit, int) or output_limit <= 0:
        raise GitInspectionError(
            GitErrorCode.INVALID_COMMAND,
            "output_limit must be a positive integer",
        )

    try:
        working_directory = Path(cwd).resolve(strict=True)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise GitInspectionError(
            GitErrorCode.PATH_NOT_FOUND,
            str(exc),
        ) from exc
    if not working_directory.is_dir():
        raise GitInspectionError(
            GitErrorCode.PATH_NOT_FOUND,
            "Git command cwd is not a directory",
        )

    try:
        process = subprocess.Popen(
            ["git", *args],
            cwd=str(working_directory),
            env=_git_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            close_fds=True,
            start_new_session=True,
        )
    except OSError as exc:
        raise GitInspectionError(
            GitErrorCode.COMMAND_FAILED,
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
                raise GitInspectionError(
                    GitErrorCode.COMMAND_TIMEOUT,
                    f"Git command exceeded {timeout:g} seconds",
                )

            events = selector.select(remaining)
            if not events:
                _stop_process(process)
                raise GitInspectionError(
                    GitErrorCode.COMMAND_TIMEOUT,
                    f"Git command exceeded {timeout:g} seconds",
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
                if len(buffers[stream_name]) + len(chunk) > output_limit:
                    _stop_process(process)
                    raise GitInspectionError(
                        GitErrorCode.OUTPUT_LIMIT,
                        f"{stream_name} exceeded {output_limit} bytes",
                    )
                buffers[stream_name].extend(chunk)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _stop_process(process)
            raise GitInspectionError(
                GitErrorCode.COMMAND_TIMEOUT,
                f"Git command exceeded {timeout:g} seconds",
            )
        try:
            returncode = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired as exc:
            _stop_process(process)
            raise GitInspectionError(
                GitErrorCode.COMMAND_TIMEOUT,
                f"Git command exceeded {timeout:g} seconds",
            ) from exc
        return GitCommandResult(
            returncode=returncode,
            stdout=bytes(buffers["stdout"]),
            stderr=bytes(buffers["stderr"]),
        )
    finally:
        selector.close()
        if process.poll() is None:
            _stop_process(process)
        process.stdout.close()
        process.stderr.close()


def _command_detail(result: GitCommandResult) -> str:
    return _bounded_diagnostic(result.stderr or result.stdout)


def _validate_base_ref(base_ref: object) -> str:
    if not isinstance(base_ref, str):
        raise GitInspectionError(
            GitErrorCode.INVALID_BASE_REF,
            "base_ref must be a string",
        )
    if not base_ref.strip():
        raise GitInspectionError(
            GitErrorCode.INVALID_BASE_REF,
            "base_ref must not be empty",
        )
    if base_ref.startswith("-"):
        raise GitInspectionError(
            GitErrorCode.INVALID_BASE_REF,
            "base_ref must not begin with '-'",
        )
    if any(unicodedata.category(character) == "Cc" for character in base_ref):
        raise GitInspectionError(
            GitErrorCode.INVALID_BASE_REF,
            "base_ref must not contain control characters",
        )
    return base_ref


def _starting_directory(repository: object) -> Path:
    try:
        path = Path(repository).resolve(strict=True)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise GitInspectionError(GitErrorCode.PATH_NOT_FOUND, str(exc)) from exc
    if path.is_file():
        path = path.parent
    if not path.is_dir():
        raise GitInspectionError(
            GitErrorCode.PATH_NOT_FOUND,
            "repository path is not a directory",
        )
    return path


def _single_line(output: bytes, code: GitErrorCode, label: str) -> str:
    try:
        text = output.decode("utf-8", errors="strict").strip()
    except UnicodeDecodeError as exc:
        raise GitInspectionError(code, f"Git returned invalid {label}") from exc
    if not text or len(text.splitlines()) != 1:
        raise GitInspectionError(code, f"Git returned invalid {label}")
    return text


def _commit_sha(output: bytes, code: GitErrorCode, label: str) -> str:
    value = _single_line(output, code, label)
    if not _SHA_PATTERN.fullmatch(value):
        raise GitInspectionError(code, f"Git returned invalid {label}")
    return value


def inspect_revisions(
    repository: str | os.PathLike[str], base_ref: str
) -> RevisionSelection:
    """Inspect a clean repository and select its base and candidate commits."""

    requested_base_ref = _validate_base_ref(base_ref)
    start = _starting_directory(repository)

    bare_result = _run_git_command(["rev-parse", "--is-bare-repository"], cwd=start)
    if bare_result.returncode == 0 and bare_result.stdout.strip() == b"true":
        raise GitInspectionError(
            GitErrorCode.BARE_REPOSITORY,
            "bare repositories do not have a candidate working tree",
        )
    if bare_result.returncode != 0:
        raise GitInspectionError(
            GitErrorCode.NOT_A_REPOSITORY,
            _command_detail(bare_result),
            returncode=bare_result.returncode,
        )

    top_level_result = _run_git_command(["rev-parse", "--show-toplevel"], cwd=start)
    if top_level_result.returncode != 0:
        raise GitInspectionError(
            GitErrorCode.NOT_A_REPOSITORY,
            _command_detail(top_level_result),
            returncode=top_level_result.returncode,
        )
    try:
        repository_root = Path(
            _single_line(
                top_level_result.stdout,
                GitErrorCode.NOT_A_REPOSITORY,
                "repository root",
            )
        ).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise GitInspectionError(
            GitErrorCode.NOT_A_REPOSITORY,
            str(exc),
        ) from exc
    if not repository_root.is_dir():
        raise GitInspectionError(
            GitErrorCode.NOT_A_REPOSITORY,
            "Git top-level path is not a directory",
        )

    candidate_result = _run_git_command(
        ["rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
        cwd=repository_root,
    )
    if candidate_result.returncode != 0:
        raise GitInspectionError(
            GitErrorCode.MISSING_HEAD,
            _command_detail(candidate_result),
            returncode=candidate_result.returncode,
        )
    candidate_head_sha = _commit_sha(
        candidate_result.stdout,
        GitErrorCode.MISSING_HEAD,
        "candidate HEAD SHA",
    )

    status_result = _run_git_command(
        ["status", "--porcelain=v1", "--untracked-files=all"],
        cwd=repository_root,
    )
    if status_result.returncode != 0:
        raise GitInspectionError(
            GitErrorCode.COMMAND_FAILED,
            _command_detail(status_result),
            returncode=status_result.returncode,
        )
    if status_result.stdout:
        raise GitInspectionError(
            GitErrorCode.DIRTY_WORKTREE,
            _bounded_diagnostic(status_result.stdout),
        )

    base_result = _run_git_command(
        [
            "rev-parse",
            "--verify",
            "--quiet",
            "--end-of-options",
            f"{requested_base_ref}^{{commit}}",
        ],
        cwd=repository_root,
    )
    if base_result.returncode != 0:
        raise GitInspectionError(
            GitErrorCode.BASE_REF_NOT_FOUND,
            _command_detail(base_result),
            returncode=base_result.returncode,
        )
    base_tip_sha = _commit_sha(
        base_result.stdout,
        GitErrorCode.BASE_REF_NOT_FOUND,
        "base tip SHA",
    )

    merge_base_result = _run_git_command(
        ["merge-base", "--all", base_tip_sha, candidate_head_sha],
        cwd=repository_root,
    )
    if merge_base_result.returncode not in (0, 1):
        raise GitInspectionError(
            GitErrorCode.COMMAND_FAILED,
            _command_detail(merge_base_result),
            returncode=merge_base_result.returncode,
        )
    merge_base_lines = [
        line.strip()
        for line in merge_base_result.stdout.decode("ascii", errors="replace").splitlines()
        if line.strip()
    ]
    if merge_base_result.returncode == 1 or not merge_base_lines:
        raise GitInspectionError(
            GitErrorCode.NO_MERGE_BASE,
            "the selected revisions have no merge base",
            returncode=merge_base_result.returncode,
        )
    if len(merge_base_lines) > 1:
        raise GitInspectionError(
            GitErrorCode.AMBIGUOUS_MERGE_BASE,
            f"Git returned {len(merge_base_lines)} merge bases",
        )
    merge_base_sha = _commit_sha(
        merge_base_lines[0].encode("ascii", errors="replace"),
        GitErrorCode.COMMAND_FAILED,
        "merge-base SHA",
    )

    return RevisionSelection(
        repository_root=repository_root,
        requested_base_ref=requested_base_ref,
        base_tip_sha=base_tip_sha,
        merge_base_sha=merge_base_sha,
        candidate_head_sha=candidate_head_sha,
    )


__all__ = [
    "DEFAULT_GIT_TIMEOUT_SECONDS",
    "DEFAULT_OUTPUT_LIMIT_BYTES",
    "GitCommandResult",
    "GitErrorCode",
    "GitInspectionError",
    "RevisionSelection",
    "inspect_revisions",
]
