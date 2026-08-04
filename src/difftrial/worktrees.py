"""Temporary detached worktrees for an inspected revision selection."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import os
from pathlib import Path
import shutil
import stat
import tempfile
from typing import Iterator, Sequence

from .git_inspection import (
    GitCommandResult,
    GitErrorCode,
    GitInspectionError,
    RevisionSelection,
    _bounded_diagnostic,
    _command_detail,
    _commit_sha,
    _run_git_command,
    _SHA_PATTERN,
    _validate_base_ref,
)


class WorktreeErrorCode(str, Enum):
    """Stable codes for expected temporary-worktree failures."""

    STALE_SELECTION = "stale_selection"
    CREATION_FAILED = "worktree_creation_failed"
    VALIDATION_FAILED = "worktree_validation_failed"
    UNSAFE_CLEANUP_TARGET = "unsafe_cleanup_target"
    CLEANUP_FAILED = "worktree_cleanup_failed"


class WorktreeError(RuntimeError):
    """A bounded, machine-readable temporary-worktree failure."""

    def __init__(
        self,
        code: WorktreeErrorCode,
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
class PreparedWorktrees:
    """Immutable paths and selected commits yielded by ``prepare_worktrees``."""

    base_path: Path
    candidate_path: Path
    base_sha: str
    candidate_sha: str

    def __post_init__(self) -> None:
        for field_name in ("base_path", "candidate_path"):
            value = getattr(self, field_name)
            if not isinstance(value, Path):
                raise TypeError(f"{field_name} must be a Path")
            if not value.is_absolute():
                raise ValueError(f"{field_name} must be absolute")
        if self.base_path == self.candidate_path:
            raise ValueError("base_path and candidate_path must be distinct")
        for field_name in ("base_sha", "candidate_sha"):
            value = getattr(self, field_name)
            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string")
            if not _SHA_PATTERN.fullmatch(value):
                raise ValueError(f"{field_name} must be a commit SHA")


def _worktree_detail(result: GitCommandResult) -> str:
    detail = _command_detail(result)
    if detail:
        return detail
    return f"Git returned status {result.returncode}"


def _run_worktree_command(
    args: Sequence[str],
    *,
    cwd: Path,
    error_code: WorktreeErrorCode,
    label: str,
) -> GitCommandResult:
    try:
        return _run_git_command(args, cwd=cwd)
    except GitInspectionError as exc:
        detail = exc.detail or exc.code.value
        raise WorktreeError(error_code, f"{label}: {detail}") from exc


def _require_success(
    result: GitCommandResult,
    *,
    error_code: WorktreeErrorCode,
    label: str,
) -> None:
    if result.returncode != 0:
        raise WorktreeError(
            error_code,
            f"{label}: {_worktree_detail(result)}",
            returncode=result.returncode,
        )


def _stale(detail: str, *, returncode: int | None = None) -> WorktreeError:
    return WorktreeError(WorktreeErrorCode.STALE_SELECTION, detail, returncode=returncode)


def _selection_root(selection: RevisionSelection) -> Path:
    if not isinstance(selection, RevisionSelection):
        raise TypeError("selection must be a RevisionSelection")
    try:
        root = selection.repository_root.resolve(strict=True)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise _stale(f"repository root is unavailable: {exc}") from exc
    if not root.is_dir():
        raise _stale("repository root is not a directory")
    return root


def _commit_from_result(
    result: GitCommandResult,
    *,
    label: str,
    error_code: WorktreeErrorCode,
) -> str:
    if result.returncode != 0:
        raise WorktreeError(
            error_code,
            f"{label} could not be resolved: {_worktree_detail(result)}",
            returncode=result.returncode,
        )
    try:
        return _commit_sha(result.stdout, GitErrorCode.COMMAND_FAILED, label)
    except GitInspectionError as exc:
        raise WorktreeError(
            error_code,
            f"{label} was invalid: {exc.detail or exc.code.value}",
        ) from exc


def _selection_commit(result: GitCommandResult, *, label: str) -> str:
    return _commit_from_result(
        result,
        label=label,
        error_code=WorktreeErrorCode.STALE_SELECTION,
    )


def _current_merge_base(root: Path, base_sha: str, candidate_sha: str) -> str:
    result = _run_worktree_command(
        ["merge-base", "--all", base_sha, candidate_sha],
        cwd=root,
        error_code=WorktreeErrorCode.STALE_SELECTION,
        label="merge-base check",
    )
    if result.returncode not in (0, 1):
        raise _stale(
            f"merge-base check failed: {_worktree_detail(result)}",
            returncode=result.returncode,
        )
    lines = [
        line.strip()
        for line in result.stdout.decode("ascii", errors="replace").splitlines()
        if line.strip()
    ]
    if result.returncode == 1 or not lines:
        raise _stale("the selected revisions no longer have a merge base")
    if len(lines) != 1:
        raise _stale(f"the selected revisions now have {len(lines)} merge bases")
    try:
        return _commit_sha(
            lines[0].encode("ascii", errors="replace"),
            GitErrorCode.COMMAND_FAILED,
            "merge-base SHA",
        )
    except GitInspectionError as exc:
        raise _stale(
            f"merge-base check returned an invalid SHA: {exc.detail or exc.code.value}"
        ) from exc


def _confirm_selection_current(selection: RevisionSelection) -> Path:
    root = _selection_root(selection)
    try:
        _validate_base_ref(selection.requested_base_ref)
    except GitInspectionError as exc:
        raise _stale(
            f"requested base ref is invalid: {exc.detail or exc.code.value}"
        ) from exc

    status_result = _run_worktree_command(
        ["status", "--porcelain=v1", "--untracked-files=all"],
        cwd=root,
        error_code=WorktreeErrorCode.STALE_SELECTION,
        label="source status check",
    )
    if status_result.returncode != 0:
        raise _stale(
            f"source status could not be checked: {_worktree_detail(status_result)}",
            returncode=status_result.returncode,
        )
    if status_result.stdout:
        raise _stale(
            f"source repository is dirty: {_bounded_diagnostic(status_result.stdout)}"
        )

    candidate_result = _run_worktree_command(
        ["rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
        cwd=root,
        error_code=WorktreeErrorCode.STALE_SELECTION,
        label="candidate HEAD check",
    )
    candidate_sha = _selection_commit(candidate_result, label="candidate HEAD SHA")
    if candidate_sha != selection.candidate_head_sha:
        raise _stale(
            "candidate HEAD no longer matches the selected commit "
            f"({candidate_sha} != {selection.candidate_head_sha})"
        )

    base_result = _run_worktree_command(
        [
            "rev-parse",
            "--verify",
            "--quiet",
            "--end-of-options",
            f"{selection.requested_base_ref}^{{commit}}",
        ],
        cwd=root,
        error_code=WorktreeErrorCode.STALE_SELECTION,
        label="base tip check",
    )
    base_sha = _selection_commit(base_result, label="base tip SHA")
    if base_sha != selection.base_tip_sha:
        raise _stale(
            "requested base ref no longer resolves to the selected commit "
            f"({base_sha} != {selection.base_tip_sha})"
        )

    merge_base_sha = _current_merge_base(root, base_sha, candidate_sha)
    if merge_base_sha != selection.merge_base_sha:
        raise _stale(
            "merge base no longer matches the selected commit "
            f"({merge_base_sha} != {selection.merge_base_sha})"
        )
    return root


def _validate_prepared_worktree_path(path: Path, *, label: str) -> Path:
    try:
        path_stat = os.lstat(path)
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise WorktreeError(
            WorktreeErrorCode.VALIDATION_FAILED,
            f"{label} worktree is unavailable: {exc}",
        ) from exc
    if (
        not path.is_absolute()
        or stat.S_ISLNK(path_stat.st_mode)
        or not stat.S_ISDIR(path_stat.st_mode)
        or resolved != path
    ):
        raise WorktreeError(
            WorktreeErrorCode.VALIDATION_FAILED,
            f"{label} worktree must be a canonical directory",
        )
    return path


def verify_prepared_worktrees(worktrees: PreparedWorktrees) -> None:
    """Revalidate paths, detached state, and exact revisions without mutation."""

    if not isinstance(worktrees, PreparedWorktrees):
        raise TypeError("worktrees must be a PreparedWorktrees value")
    base_path = _validate_prepared_worktree_path(worktrees.base_path, label="base")
    candidate_path = _validate_prepared_worktree_path(
        worktrees.candidate_path,
        label="candidate",
    )
    if base_path == candidate_path:
        raise WorktreeError(
            WorktreeErrorCode.VALIDATION_FAILED,
            "base and candidate worktrees must be distinct",
        )

    for label, path, expected_sha in (
        ("base", base_path, worktrees.base_sha),
        ("candidate", candidate_path, worktrees.candidate_sha),
    ):
        head_result = _run_worktree_command(
            ["rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
            cwd=path,
            error_code=WorktreeErrorCode.VALIDATION_FAILED,
            label=f"{label} worktree HEAD validation",
        )
        actual_sha = _commit_from_result(
            head_result,
            label=f"{label} worktree HEAD SHA",
            error_code=WorktreeErrorCode.VALIDATION_FAILED,
        )
        if actual_sha != expected_sha:
            raise WorktreeError(
                WorktreeErrorCode.VALIDATION_FAILED,
                f"{label} worktree HEAD does not match the prepared commit",
            )

        symbolic_result = _run_worktree_command(
            ["symbolic-ref", "--quiet", "HEAD"],
            cwd=path,
            error_code=WorktreeErrorCode.VALIDATION_FAILED,
            label=f"{label} detached HEAD validation",
        )
        if symbolic_result.returncode == 0:
            raise WorktreeError(
                WorktreeErrorCode.VALIDATION_FAILED,
                f"{label} worktree HEAD is attached to a branch",
            )
        if symbolic_result.returncode != 1:
            raise WorktreeError(
                WorktreeErrorCode.VALIDATION_FAILED,
                f"{label} detached HEAD validation failed: "
                f"{_worktree_detail(symbolic_result)}",
                returncode=symbolic_result.returncode,
            )


def _validate_cleanup_target(temporary_root: Path, target: Path) -> Path:
    try:
        if temporary_root.is_symlink():
            raise WorktreeError(
                WorktreeErrorCode.UNSAFE_CLEANUP_TARGET,
                "tool-owned temporary root must not be a symlink",
            )
        root = temporary_root.resolve(strict=True)
        if target.is_symlink():
            raise WorktreeError(
                WorktreeErrorCode.UNSAFE_CLEANUP_TARGET,
                "cleanup target must not be a symlink",
            )
        resolved_target = target.resolve(strict=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise WorktreeError(
            WorktreeErrorCode.UNSAFE_CLEANUP_TARGET,
            f"could not validate cleanup target: {exc}",
        ) from exc
    if not root.is_dir() or resolved_target == root or not resolved_target.is_relative_to(root):
        raise WorktreeError(
            WorktreeErrorCode.UNSAFE_CLEANUP_TARGET,
            "cleanup target must be beneath the tool-owned temporary root",
        )
    return resolved_target


def _git_common_dir(repository_root: Path) -> Path:
    result = _run_worktree_command(
        ["rev-parse", "--git-common-dir"],
        cwd=repository_root,
        error_code=WorktreeErrorCode.CLEANUP_FAILED,
        label="Git common-directory lookup",
    )
    _require_success(
        result,
        error_code=WorktreeErrorCode.CLEANUP_FAILED,
        label="Git common-directory lookup",
    )
    try:
        text = result.stdout.decode("utf-8", errors="strict").strip()
    except UnicodeDecodeError as exc:
        raise WorktreeError(
            WorktreeErrorCode.CLEANUP_FAILED,
            "Git common-directory output was not valid UTF-8",
        ) from exc
    if not text or len(text.splitlines()) != 1:
        raise WorktreeError(
            WorktreeErrorCode.CLEANUP_FAILED,
            "Git returned an invalid common-directory path",
        )
    common_dir = Path(text)
    if not common_dir.is_absolute():
        common_dir = repository_root / common_dir
    try:
        common_dir = common_dir.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise WorktreeError(
            WorktreeErrorCode.CLEANUP_FAILED,
            f"Git common directory is unavailable: {exc}",
        ) from exc
    if not common_dir.is_dir():
        raise WorktreeError(
            WorktreeErrorCode.CLEANUP_FAILED,
            "Git common directory is not a directory",
        )
    return common_dir


def _registration_for_target(
    repository_root: Path,
    target: Path,
) -> Path | None:
    common_dir = _git_common_dir(repository_root)
    admin_root = common_dir / "worktrees"
    if not admin_root.is_dir():
        return None
    expected_gitdir = (target / ".git").resolve(strict=False)
    matches: list[Path] = []
    try:
        children = tuple(admin_root.iterdir())
    except OSError as exc:
        raise WorktreeError(
            WorktreeErrorCode.CLEANUP_FAILED,
            f"could not inspect Git worktree registrations: {exc}",
        ) from exc
    for child in children:
        if child.is_symlink() or not child.is_dir():
            continue
        gitdir_file = child / "gitdir"
        if not gitdir_file.is_file() or gitdir_file.is_symlink():
            continue
        try:
            with gitdir_file.open("rb") as stream:
                content = stream.read(4097)
        except OSError as exc:
            raise WorktreeError(
                WorktreeErrorCode.CLEANUP_FAILED,
                f"could not read Git worktree registration: {exc}",
            ) from exc
        if len(content) > 4096:
            raise WorktreeError(
                WorktreeErrorCode.CLEANUP_FAILED,
                "Git worktree registration is too large",
            )
        try:
            gitdir = content.decode("utf-8", errors="strict").strip()
        except UnicodeDecodeError as exc:
            raise WorktreeError(
                WorktreeErrorCode.CLEANUP_FAILED,
                "Git worktree registration was not valid UTF-8",
            ) from exc
        if not gitdir:
            continue
        gitdir_path = Path(gitdir)
        if not gitdir_path.is_absolute():
            gitdir_path = child / gitdir_path
        try:
            if gitdir_path.resolve(strict=False) == expected_gitdir:
                matches.append(child)
        except (OSError, RuntimeError, ValueError) as exc:
            raise WorktreeError(
                WorktreeErrorCode.CLEANUP_FAILED,
                f"invalid Git worktree registration: {exc}",
            ) from exc
    if len(matches) > 1:
        raise WorktreeError(
            WorktreeErrorCode.CLEANUP_FAILED,
            "multiple Git worktree registrations match one cleanup target",
        )
    return matches[0] if matches else None


def _remove_owned_target(target: Path) -> None:
    try:
        if target.is_symlink():
            raise WorktreeError(
                WorktreeErrorCode.UNSAFE_CLEANUP_TARGET,
                "cleanup target must not be a symlink",
            )
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    except WorktreeError:
        raise
    except OSError as exc:
        raise WorktreeError(
            WorktreeErrorCode.CLEANUP_FAILED,
            f"could not remove temporary worktree files: {exc}",
        ) from exc


def _remove_registration(registration: Path) -> None:
    if registration.is_symlink():
        raise WorktreeError(
            WorktreeErrorCode.UNSAFE_CLEANUP_TARGET,
            "Git worktree registration must not be a symlink",
        )
    if not registration.is_dir():
        raise WorktreeError(
            WorktreeErrorCode.CLEANUP_FAILED,
            "Git worktree registration is not a directory",
        )
    try:
        shutil.rmtree(registration)
    except OSError as exc:
        raise WorktreeError(
            WorktreeErrorCode.CLEANUP_FAILED,
            f"could not remove Git worktree registration: {exc}",
        ) from exc


def _legacy_remove_worktree(target: Path, registration: Path) -> None:
    _remove_owned_target(target)
    _remove_registration(registration)


def _remove_command_is_unsupported(result: GitCommandResult) -> bool:
    return result.returncode == 129 and "usage: git worktree add" in _worktree_detail(result)


def _cleanup_worktree(
    repository_root: Path,
    temporary_root: Path,
    target: Path,
) -> None:
    resolved_target = _validate_cleanup_target(temporary_root, target)
    registration = _registration_for_target(repository_root, resolved_target)
    if registration is None and not resolved_target.exists():
        return
    if registration is None:
        raise WorktreeError(
            WorktreeErrorCode.CLEANUP_FAILED,
            "cleanup target exists but is not a registered worktree",
        )
    result = _run_worktree_command(
        ["worktree", "remove", "--force", str(resolved_target)],
        cwd=repository_root,
        error_code=WorktreeErrorCode.CLEANUP_FAILED,
        label="worktree removal",
    )
    if result.returncode != 0 and _remove_command_is_unsupported(result):
        _legacy_remove_worktree(resolved_target, registration)
    else:
        _require_success(
            result,
            error_code=WorktreeErrorCode.CLEANUP_FAILED,
            label="worktree removal",
        )
    if resolved_target.exists():
        raise WorktreeError(
            WorktreeErrorCode.CLEANUP_FAILED,
            "Git reported worktree removal success but the path remains",
        )
    if _registration_for_target(repository_root, resolved_target) is not None:
        raise WorktreeError(
            WorktreeErrorCode.CLEANUP_FAILED,
            "worktree registration remains after cleanup",
        )


def _remove_temporary_root(temporary_root: Path) -> None:
    try:
        if temporary_root.is_symlink():
            raise WorktreeError(
                WorktreeErrorCode.UNSAFE_CLEANUP_TARGET,
                "tool-owned temporary root was replaced by a symlink",
            )
        if temporary_root.exists():
            if not temporary_root.is_dir():
                raise WorktreeError(
                    WorktreeErrorCode.CLEANUP_FAILED,
                    "tool-owned temporary root is not a directory",
                )
            temporary_root.rmdir()
    except WorktreeError:
        raise
    except OSError as exc:
        raise WorktreeError(
            WorktreeErrorCode.CLEANUP_FAILED,
            f"could not remove tool-owned temporary root: {exc}",
        ) from exc


def _cleanup_all(
    repository_root: Path,
    temporary_root: Path,
    targets: Sequence[Path],
) -> None:
    failures: list[BaseException] = []
    for target in reversed(tuple(targets)):
        try:
            _cleanup_worktree(repository_root, temporary_root, target)
        except BaseException as exc:
            failures.append(exc)

    try:
        for target in targets:
            resolved_target = target.resolve(strict=False)
            if _registration_for_target(repository_root, resolved_target) is not None:
                failures.append(
                    WorktreeError(
                        WorktreeErrorCode.CLEANUP_FAILED,
                        "worktree registration remains after cleanup",
                    )
                )
    except BaseException as exc:
        failures.append(exc)

    try:
        _remove_temporary_root(temporary_root)
    except BaseException as exc:
        failures.append(exc)

    if failures:
        if len(failures) == 1:
            raise failures[0]
        raise BaseExceptionGroup("worktree cleanup failed", failures)


def _combine_context_failures(
    original: BaseException,
    cleanup: BaseException,
) -> BaseExceptionGroup:
    return BaseExceptionGroup(
        "worktree preparation and cleanup failed",
        [original, cleanup],
    )


@contextmanager
def prepare_worktrees(selection: RevisionSelection) -> Iterator[PreparedWorktrees]:
    """Prepare detached base and candidate worktrees for a current selection."""

    repository_root = _confirm_selection_current(selection)
    try:
        temporary_root = Path(tempfile.mkdtemp(prefix="difftrial-worktrees-")).resolve(
            strict=True
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise WorktreeError(
            WorktreeErrorCode.CREATION_FAILED,
            f"could not create tool-owned temporary root: {exc}",
        ) from exc

    base_path = temporary_root / "base"
    candidate_path = temporary_root / "candidate"
    targets = (base_path, candidate_path)
    created_targets: list[Path] = []

    try:
        for target, commit_sha in (
            (base_path, selection.merge_base_sha),
            (candidate_path, selection.candidate_head_sha),
        ):
            _validate_cleanup_target(temporary_root, target)
            created_targets.append(target)
            result = _run_worktree_command(
                [
                    "-c",
                    f"core.hooksPath={os.devnull}",
                    "worktree",
                    "add",
                    "--detach",
                    str(target),
                    commit_sha,
                ],
                cwd=repository_root,
                error_code=WorktreeErrorCode.CREATION_FAILED,
                label="worktree creation",
            )
            _require_success(
                result,
                error_code=WorktreeErrorCode.CREATION_FAILED,
                label="worktree creation",
            )

            resolved_target = _validate_cleanup_target(temporary_root, target)
            if not resolved_target.is_dir():
                raise WorktreeError(
                    WorktreeErrorCode.VALIDATION_FAILED,
                    "Git reported worktree creation success but the path is not a directory",
                )
            head_result = _run_worktree_command(
                ["rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
                cwd=resolved_target,
                error_code=WorktreeErrorCode.VALIDATION_FAILED,
                label="worktree HEAD validation",
            )
            actual_sha = _commit_from_result(
                head_result,
                label="worktree HEAD SHA",
                error_code=WorktreeErrorCode.VALIDATION_FAILED,
            )
            if actual_sha != commit_sha:
                raise WorktreeError(
                    WorktreeErrorCode.VALIDATION_FAILED,
                    "worktree HEAD does not match the requested commit",
                )
            symbolic_result = _run_worktree_command(
                ["symbolic-ref", "--quiet", "HEAD"],
                cwd=resolved_target,
                error_code=WorktreeErrorCode.VALIDATION_FAILED,
                label="detached HEAD validation",
            )
            if symbolic_result.returncode == 0:
                raise WorktreeError(
                    WorktreeErrorCode.VALIDATION_FAILED,
                    "worktree HEAD is attached to a branch",
                )
            if symbolic_result.returncode != 1:
                raise WorktreeError(
                    WorktreeErrorCode.VALIDATION_FAILED,
                    "detached HEAD validation failed: "
                    f"{_worktree_detail(symbolic_result)}",
                    returncode=symbolic_result.returncode,
                )

        yield PreparedWorktrees(
            base_path=base_path.resolve(strict=True),
            candidate_path=candidate_path.resolve(strict=True),
            base_sha=selection.merge_base_sha,
            candidate_sha=selection.candidate_head_sha,
        )
    except BaseException as original:
        try:
            _cleanup_all(repository_root, temporary_root, created_targets)
        except BaseException as cleanup:
            raise _combine_context_failures(original, cleanup) from original
        raise
    else:
        _cleanup_all(repository_root, temporary_root, targets)


__all__ = [
    "PreparedWorktrees",
    "WorktreeError",
    "WorktreeErrorCode",
    "prepare_worktrees",
    "verify_prepared_worktrees",
]
