"""Safe application and verification of one candidate evidence file."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import errno
import hashlib
import os
from pathlib import Path
import stat
import tempfile
import unicodedata
import re

from .git_inspection import (
    GitCommandResult,
    GitInspectionError,
    _bounded_diagnostic,
    _command_detail,
    _run_git_command,
)
from .worktrees import PreparedWorktrees


DEFAULT_EVIDENCE_SIZE_LIMIT_BYTES = 1024 * 1024
_READ_CHUNK_SIZE = 64 * 1024
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


class EvidenceOverlayErrorCode(str, Enum):
    """Stable codes for evidence overlay failures."""

    INVALID_PATH = "invalid_path"
    INVALID_SIZE_LIMIT = "invalid_size_limit"
    GIT_CHECK_FAILED = "git_check_failed"
    CANDIDATE_NOT_TRACKED = "candidate_not_tracked"
    CANDIDATE_MISSING = "candidate_missing"
    CANDIDATE_MODIFIED = "candidate_modified"
    WORKTREE_REVISION_MISMATCH = "worktree_revision_mismatch"
    UNSAFE_PATH = "unsafe_path"
    INVALID_FILE_TYPE = "invalid_file_type"
    FILE_TOO_LARGE = "file_too_large"
    WRITE_FAILED = "write_failed"
    VERIFICATION_FAILED = "verification_failed"
    OVERLAY_MISMATCH = "overlay_mismatch"


class EvidenceOverlayError(RuntimeError):
    """A bounded, machine-readable evidence overlay failure."""

    def __init__(
        self,
        code: EvidenceOverlayErrorCode,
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


def _validate_relative_path(value: object) -> tuple[str, ...]:
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str):
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.INVALID_PATH,
            "evidence path must be a string",
        )
    if not value:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.INVALID_PATH,
            "evidence path must not be empty",
        )
    if value.startswith("/"):
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.INVALID_PATH,
            "evidence path must be repository-relative",
        )
    if re.match(r"[A-Za-z]:/", value):
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.INVALID_PATH,
            "evidence path must be repository-relative",
        )
    if "\\" in value:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.INVALID_PATH,
            "evidence path must use forward slashes only",
        )
    if any(unicodedata.category(character) == "Cc" for character in value):
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.INVALID_PATH,
            "evidence path must not contain control characters",
        )

    components = tuple(value.split("/"))
    if any(not component or component in {".", ".."} for component in components):
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.INVALID_PATH,
            "evidence path must be canonical and must not traverse directories",
        )
    if "/".join(components) != value:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.INVALID_PATH,
            "evidence path must be canonical",
        )
    if any(component.casefold() == ".git" for component in components):
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.INVALID_PATH,
            "evidence path must not address .git",
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.INVALID_PATH,
            "evidence path must be UTF-8 encodable",
        ) from exc
    return components


def _validate_size_limit(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.INVALID_SIZE_LIMIT,
            "size limit must be a positive integer",
        )
    return value


@dataclass(frozen=True, slots=True)
class EvidenceOverlay:
    """Immutable metadata for one applied evidence file."""

    relative_path: str
    sha256: str
    byte_size: int
    base_existed: bool
    candidate_executable: bool
    size_limit_bytes: int = DEFAULT_EVIDENCE_SIZE_LIMIT_BYTES

    def __post_init__(self) -> None:
        components = _validate_relative_path(self.relative_path)
        if not isinstance(self.sha256, str) or not _SHA256_PATTERN.fullmatch(self.sha256):
            raise ValueError("sha256 must be a lowercase SHA-256 digest")
        if isinstance(self.byte_size, bool) or not isinstance(self.byte_size, int):
            raise TypeError("byte_size must be an integer")
        if self.byte_size < 0:
            raise ValueError("byte_size must not be negative")
        limit = _validate_size_limit(self.size_limit_bytes)
        if self.byte_size > limit:
            raise ValueError("byte_size must not exceed size_limit_bytes")
        if not isinstance(self.base_existed, bool):
            raise TypeError("base_existed must be a bool")
        if not isinstance(self.candidate_executable, bool):
            raise TypeError("candidate_executable must be a bool")
        object.__setattr__(self, "relative_path", "/".join(components))


@dataclass(frozen=True, slots=True)
class _TreeEntry:
    mode: int
    object_id: str

    @property
    def executable(self) -> bool:
        return bool(self.mode & 0o111)


@dataclass(frozen=True, slots=True)
class _FileSnapshot:
    data: bytes
    sha256: str
    byte_size: int
    mode: int

    @property
    def executable(self) -> bool:
        return bool(self.mode & 0o111)


def _worktree_roots(worktrees: object) -> tuple[Path, Path]:
    if not isinstance(worktrees, PreparedWorktrees):
        raise TypeError("worktrees must be a PreparedWorktrees value")
    roots: list[Path] = []
    for label, root in (
        ("base", worktrees.base_path),
        ("candidate", worktrees.candidate_path),
    ):
        try:
            canonical = root.resolve(strict=True)
            root_stat = os.lstat(root)
        except (OSError, RuntimeError, ValueError) as exc:
            raise EvidenceOverlayError(
                EvidenceOverlayErrorCode.UNSAFE_PATH,
                f"{label} worktree is unavailable: {exc}",
            ) from exc
        if not stat.S_ISDIR(root_stat.st_mode) or stat.S_ISLNK(root_stat.st_mode) or canonical != root:
            raise EvidenceOverlayError(
                EvidenceOverlayErrorCode.UNSAFE_PATH,
                f"{label} worktree must be a canonical directory",
            )
        roots.append(root)
    if roots[0] == roots[1]:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.UNSAFE_PATH,
            "base and candidate worktrees must be distinct",
        )
    return roots[0], roots[1]


def _path_for(root: Path, components: tuple[str, ...]) -> Path:
    return root.joinpath(*components)


def _check_parents(
    root: Path,
    components: tuple[str, ...],
    *,
    create: bool,
    missing_code: EvidenceOverlayErrorCode,
) -> tuple[Path, tuple[Path, ...]]:
    current = root
    created: list[Path] = []
    for component in components[:-1]:
        current /= component
        try:
            current_stat = os.lstat(current)
        except FileNotFoundError:
            if not create:
                raise EvidenceOverlayError(
                    missing_code,
                    "evidence parent directory is missing",
                )
            try:
                os.mkdir(current, 0o755)
            except FileExistsError:
                pass
            except OSError as exc:
                raise EvidenceOverlayError(
                    EvidenceOverlayErrorCode.WRITE_FAILED,
                    f"could not create evidence parent directory: {exc}",
                ) from exc
            try:
                current_stat = os.lstat(current)
            except OSError as exc:
                raise EvidenceOverlayError(
                    EvidenceOverlayErrorCode.WRITE_FAILED,
                    f"could not inspect evidence parent directory: {exc}",
                ) from exc
            if not stat.S_ISDIR(current_stat.st_mode) or stat.S_ISLNK(current_stat.st_mode):
                raise EvidenceOverlayError(
                    EvidenceOverlayErrorCode.UNSAFE_PATH,
                    "created evidence parent is not a directory",
                )
            created.append(current)
            continue
        except OSError as exc:
            raise EvidenceOverlayError(
                EvidenceOverlayErrorCode.UNSAFE_PATH,
                f"could not inspect evidence parent directory: {exc}",
            ) from exc
        if stat.S_ISLNK(current_stat.st_mode):
            raise EvidenceOverlayError(
                EvidenceOverlayErrorCode.UNSAFE_PATH,
                "evidence path has a symlinked parent",
            )
        if not stat.S_ISDIR(current_stat.st_mode):
            raise EvidenceOverlayError(
                EvidenceOverlayErrorCode.UNSAFE_PATH,
                "evidence path has a non-directory parent",
            )
    return current, tuple(created)


def _final_stat(
    parent: Path,
    name: str,
    *,
    missing_code: EvidenceOverlayErrorCode,
) -> tuple[Path, os.stat_result | None]:
    target = parent / name
    try:
        target_stat = os.lstat(target)
    except FileNotFoundError:
        return target, None
    except OSError as exc:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.UNSAFE_PATH,
            f"could not inspect evidence file: {exc}",
        ) from exc
    if stat.S_ISLNK(target_stat.st_mode):
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.UNSAFE_PATH,
            "evidence path must not end in a symlink",
        )
    if not stat.S_ISREG(target_stat.st_mode):
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.INVALID_FILE_TYPE,
            "evidence path must address a regular file",
        )
    return target, target_stat


def _git_overlay_command(
    args: list[str],
    *,
    cwd: Path,
    label: str,
) -> GitCommandResult:
    try:
        return _run_git_command(args, cwd=cwd)
    except GitInspectionError as exc:
        detail = exc.detail or exc.code.value
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.GIT_CHECK_FAILED,
            f"{label}: {detail}",
        ) from exc


def _command_failure(
    result: GitCommandResult,
    *,
    label: str,
) -> EvidenceOverlayError:
    detail = _command_detail(result) or f"Git returned status {result.returncode}"
    return EvidenceOverlayError(
        EvidenceOverlayErrorCode.GIT_CHECK_FAILED,
        f"{label}: {detail}",
        returncode=result.returncode,
    )


def _candidate_tree_entry(
    candidate_root: Path,
    candidate_sha: str,
    relative_path: str,
) -> _TreeEntry:
    result = _git_overlay_command(
        [
            "--literal-pathspecs",
            "ls-tree",
            "-z",
            "--full-tree",
            candidate_sha,
            "--",
            relative_path,
        ],
        cwd=candidate_root,
        label="candidate tree check",
    )
    if result.returncode != 0:
        raise _command_failure(result, label="candidate tree check")
    records = [record for record in result.stdout.split(b"\0") if record]
    if not records:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.CANDIDATE_NOT_TRACKED,
            "candidate evidence is not tracked at HEAD",
        )
    if len(records) != 1:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.GIT_CHECK_FAILED,
            "candidate tree check returned multiple entries",
        )
    header, separator, entry_path = records[0].partition(b"\t")
    fields = header.split()
    try:
        mode = int(fields[0], 8)
    except (IndexError, ValueError) as exc:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.GIT_CHECK_FAILED,
            "candidate tree check returned an invalid entry",
        ) from exc
    expected_path = relative_path.encode("utf-8")
    if (
        separator != b"\t"
        or len(fields) != 3
        or entry_path != expected_path
        or fields[1] != b"blob"
        or not re.fullmatch(rb"[0-9a-f]{40}|[0-9a-f]{64}", fields[2])
        or mode not in {0o100644, 0o100755}
    ):
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.INVALID_FILE_TYPE,
            "candidate evidence must be a tracked regular file",
        )
    return _TreeEntry(mode=mode & 0o777, object_id=fields[2].decode("ascii"))


def _candidate_is_unchanged(
    candidate_root: Path,
    candidate_sha: str,
    relative_path: str,
    tree_entry: _TreeEntry,
) -> None:
    result = _git_overlay_command(
        [
            "--literal-pathspecs",
            "diff",
            "--quiet",
            candidate_sha,
            "--",
            relative_path,
        ],
        cwd=candidate_root,
        label="candidate evidence modification check",
    )
    if result.returncode == 1:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.CANDIDATE_MODIFIED,
            "candidate evidence changed after worktree preparation",
        )
    if result.returncode != 0:
        raise _command_failure(
            result,
            label="candidate evidence modification check",
        )
    hash_result = _git_overlay_command(
        [
            "--literal-pathspecs",
            "hash-object",
            f"--path={relative_path}",
            "--",
            relative_path,
        ],
        cwd=candidate_root,
        label="candidate evidence content check",
    )
    if hash_result.returncode != 0:
        raise _command_failure(hash_result, label="candidate evidence content check")
    object_id = hash_result.stdout.strip()
    if object_id != tree_entry.object_id.encode("ascii"):
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.CANDIDATE_MODIFIED,
            "candidate evidence bytes differ from the selected commit",
        )


def _confirm_worktree_revisions(
    worktrees: PreparedWorktrees,
    base_root: Path,
    candidate_root: Path,
) -> None:
    for label, root, expected_sha in (
        ("base", base_root, worktrees.base_sha),
        ("candidate", candidate_root, worktrees.candidate_sha),
    ):
        result = _git_overlay_command(
            ["rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
            cwd=root,
            label=f"{label} worktree revision check",
        )
        if result.returncode != 0:
            raise _command_failure(result, label=f"{label} worktree revision check")
        if result.stdout.strip() != expected_sha.encode("ascii"):
            raise EvidenceOverlayError(
                EvidenceOverlayErrorCode.WORKTREE_REVISION_MISMATCH,
                f"{label} worktree no longer addresses the selected commit",
            )


def _read_snapshot(
    path: Path,
    *,
    limit: int,
    missing_code: EvidenceOverlayErrorCode,
    label: str,
) -> _FileSnapshot:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        file_descriptor = os.open(path, flags)
    except FileNotFoundError as exc:
        raise EvidenceOverlayError(missing_code, f"{label} is missing") from exc
    except OSError as exc:
        code = (
            EvidenceOverlayErrorCode.UNSAFE_PATH
            if exc.errno == errno.ELOOP
            else EvidenceOverlayErrorCode.VERIFICATION_FAILED
        )
        raise EvidenceOverlayError(code, f"could not open {label}: {exc}") from exc

    try:
        initial = os.fstat(file_descriptor)
        if not stat.S_ISREG(initial.st_mode):
            raise EvidenceOverlayError(
                EvidenceOverlayErrorCode.INVALID_FILE_TYPE,
                f"{label} is not a regular file",
            )
        if initial.st_size > limit:
            raise EvidenceOverlayError(
                EvidenceOverlayErrorCode.FILE_TOO_LARGE,
                f"{label} exceeds the {limit}-byte limit",
            )
        data = bytearray()
        while True:
            remaining = limit + 1 - len(data)
            chunk = os.read(file_descriptor, min(_READ_CHUNK_SIZE, remaining))
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > limit:
                raise EvidenceOverlayError(
                    EvidenceOverlayErrorCode.FILE_TOO_LARGE,
                    f"{label} exceeds the {limit}-byte limit",
                )
        final = os.fstat(file_descriptor)
        if (
            final.st_size != len(data)
            or final.st_dev != initial.st_dev
            or final.st_ino != initial.st_ino
        ):
            raise EvidenceOverlayError(
                EvidenceOverlayErrorCode.CANDIDATE_MODIFIED,
                f"{label} changed while it was being read",
            )
        digest = hashlib.sha256(data).hexdigest()
        return _FileSnapshot(
            data=bytes(data),
            sha256=digest,
            byte_size=len(data),
            mode=stat.S_IMODE(final.st_mode),
        )
    except EvidenceOverlayError:
        raise
    except OSError as exc:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.VERIFICATION_FAILED,
            f"could not read {label}: {exc}",
        ) from exc
    finally:
        os.close(file_descriptor)


def _base_target(
    base_root: Path,
    components: tuple[str, ...],
) -> tuple[Path, os.stat_result | None, tuple[Path, ...]]:
    parent, created = _check_parents(
        base_root,
        components,
        create=True,
        missing_code=EvidenceOverlayErrorCode.UNSAFE_PATH,
    )
    target, target_stat = _final_stat(
        parent,
        components[-1],
        missing_code=EvidenceOverlayErrorCode.VERIFICATION_FAILED,
    )
    return target, target_stat, created


def _candidate_target(
    candidate_root: Path,
    components: tuple[str, ...],
) -> tuple[Path, os.stat_result]:
    parent, _ = _check_parents(
        candidate_root,
        components,
        create=False,
        missing_code=EvidenceOverlayErrorCode.CANDIDATE_MISSING,
    )
    target, target_stat = _final_stat(
        parent,
        components[-1],
        missing_code=EvidenceOverlayErrorCode.CANDIDATE_MISSING,
    )
    if target_stat is None:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.CANDIDATE_MISSING,
            "candidate evidence is missing",
        )
    return target, target_stat


def _discard_temporary_file(path: Path | None, original: BaseException) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError as cleanup_error:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.WRITE_FAILED,
            f"could not clean temporary evidence file: {cleanup_error}",
        ) from original


def _atomic_write(
    target: Path,
    data: bytes,
    *,
    executable: bool,
    base_stat: os.stat_result | None,
    base_root: Path,
    components: tuple[str, ...],
) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            prefix=f".{target.name}.difftrial-",
            dir=target.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            base_mode = stat.S_IMODE(base_stat.st_mode) if base_stat else 0o644
            mode = (base_mode & ~0o111) | (0o111 if executable else 0)
            os.fchmod(temporary_file.fileno(), mode)
            temporary_file.write(data)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        _check_parents(
            base_root,
            components,
            create=False,
            missing_code=EvidenceOverlayErrorCode.WRITE_FAILED,
        )
        try:
            current_stat = os.lstat(target)
        except FileNotFoundError:
            current_stat = None
        if current_stat is not None:
            if stat.S_ISLNK(current_stat.st_mode) or not stat.S_ISREG(current_stat.st_mode):
                raise EvidenceOverlayError(
                    EvidenceOverlayErrorCode.UNSAFE_PATH,
                    "base evidence target changed to an unsafe file type",
                )
            if base_stat is None or (
                current_stat.st_dev != base_stat.st_dev
                or current_stat.st_ino != base_stat.st_ino
            ):
                raise EvidenceOverlayError(
                    EvidenceOverlayErrorCode.WRITE_FAILED,
                    "base evidence target changed during overlay",
                )
        elif base_stat is not None:
            raise EvidenceOverlayError(
                EvidenceOverlayErrorCode.WRITE_FAILED,
                "base evidence target disappeared during overlay",
            )
        os.replace(temporary_path, target)
        temporary_path = None
    except EvidenceOverlayError as exc:
        _discard_temporary_file(temporary_path, exc)
        raise
    except OSError as exc:
        _discard_temporary_file(temporary_path, exc)
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.WRITE_FAILED,
            f"could not atomically write base evidence: {exc}",
        ) from exc


def _remove_created_directories(created: tuple[Path, ...]) -> None:
    for directory in reversed(created):
        try:
            directory.rmdir()
        except OSError:
            pass


def _verify_snapshots(
    overlay: EvidenceOverlay,
    candidate: _FileSnapshot,
    base: _FileSnapshot,
) -> None:
    if candidate.byte_size != overlay.byte_size or base.byte_size != overlay.byte_size:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.VERIFICATION_FAILED,
            "overlay file size differs from recorded metadata",
        )
    if candidate.sha256 != overlay.sha256 or base.sha256 != overlay.sha256:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.VERIFICATION_FAILED,
            "overlay file hash differs from recorded metadata",
        )
    if candidate.data != base.data:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.OVERLAY_MISMATCH,
            "base and candidate evidence bytes differ",
        )
    if (
        candidate.executable != overlay.candidate_executable
        or base.executable != overlay.candidate_executable
    ):
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.VERIFICATION_FAILED,
            "overlay executable-bit state differs from recorded metadata",
        )


def apply_evidence_overlay(
    worktrees: PreparedWorktrees,
    evidence_path: str | os.PathLike[str],
    *,
    max_size_bytes: int = DEFAULT_EVIDENCE_SIZE_LIMIT_BYTES,
) -> EvidenceOverlay:
    """Copy one unchanged candidate evidence file atomically onto the base."""

    limit = _validate_size_limit(max_size_bytes)
    base_root, candidate_root = _worktree_roots(worktrees)
    _confirm_worktree_revisions(worktrees, base_root, candidate_root)
    components = _validate_relative_path(evidence_path)
    relative_path = "/".join(components)

    tree_entry = _candidate_tree_entry(
        candidate_root,
        worktrees.candidate_sha,
        relative_path,
    )
    candidate_target, _ = _candidate_target(candidate_root, components)
    _candidate_is_unchanged(
        candidate_root,
        worktrees.candidate_sha,
        relative_path,
        tree_entry,
    )
    candidate_snapshot = _read_snapshot(
        candidate_target,
        limit=limit,
        missing_code=EvidenceOverlayErrorCode.CANDIDATE_MISSING,
        label="candidate evidence",
    )
    if candidate_snapshot.mode != tree_entry.mode:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.CANDIDATE_MODIFIED,
            "candidate evidence executable-bit state changed after preparation",
        )
    _candidate_is_unchanged(
        candidate_root,
        worktrees.candidate_sha,
        relative_path,
        tree_entry,
    )

    base_target, base_stat, created = _base_target(base_root, components)
    try:
        _atomic_write(
            base_target,
            candidate_snapshot.data,
            executable=candidate_snapshot.executable,
            base_stat=base_stat,
            base_root=base_root,
            components=components,
        )
        candidate_after = _read_snapshot(
            candidate_target,
            limit=limit,
            missing_code=EvidenceOverlayErrorCode.CANDIDATE_MISSING,
            label="candidate evidence",
        )
        _candidate_is_unchanged(
            candidate_root,
            worktrees.candidate_sha,
            relative_path,
            tree_entry,
        )
        base_after = _read_snapshot(
            base_target,
            limit=limit,
            missing_code=EvidenceOverlayErrorCode.VERIFICATION_FAILED,
            label="base evidence",
        )
        if candidate_after.data != candidate_snapshot.data:
            raise EvidenceOverlayError(
                EvidenceOverlayErrorCode.CANDIDATE_MODIFIED,
                "candidate evidence changed while the overlay was applied",
            )
        if candidate_after.mode != tree_entry.mode:
            raise EvidenceOverlayError(
                EvidenceOverlayErrorCode.CANDIDATE_MODIFIED,
                "candidate evidence executable-bit state changed while overlay was applied",
            )
        if (
            candidate_after.sha256 != base_after.sha256
            or candidate_after.byte_size != base_after.byte_size
            or candidate_after.data != base_after.data
        ):
            raise EvidenceOverlayError(
                EvidenceOverlayErrorCode.OVERLAY_MISMATCH,
                "base and candidate evidence differ after overlay",
            )
        _confirm_worktree_revisions(worktrees, base_root, candidate_root)
        return EvidenceOverlay(
            relative_path=relative_path,
            sha256=candidate_after.sha256,
            byte_size=candidate_after.byte_size,
            base_existed=base_stat is not None,
            candidate_executable=candidate_after.executable,
            size_limit_bytes=limit,
        )
    except EvidenceOverlayError:
        _remove_created_directories(created)
        raise


def verify_evidence_overlay(
    worktrees: PreparedWorktrees,
    overlay: EvidenceOverlay,
    *,
    max_size_bytes: int | None = None,
) -> None:
    """Reread and verify both files against one recorded overlay."""

    if not isinstance(overlay, EvidenceOverlay):
        raise TypeError("overlay must be an EvidenceOverlay value")
    configured_limit = (
        overlay.size_limit_bytes
        if max_size_bytes is None
        else _validate_size_limit(max_size_bytes)
    )
    limit = _validate_size_limit(configured_limit)
    if overlay.byte_size > limit:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.FILE_TOO_LARGE,
            "recorded evidence exceeds the configured size limit",
        )
    base_root, candidate_root = _worktree_roots(worktrees)
    _confirm_worktree_revisions(worktrees, base_root, candidate_root)
    components = _validate_relative_path(overlay.relative_path)
    relative_path = "/".join(components)
    tree_entry = _candidate_tree_entry(
        candidate_root,
        worktrees.candidate_sha,
        relative_path,
    )
    candidate_target, _ = _candidate_target(candidate_root, components)
    _candidate_is_unchanged(
        candidate_root,
        worktrees.candidate_sha,
        relative_path,
        tree_entry,
    )
    candidate_snapshot = _read_snapshot(
        candidate_target,
        limit=limit,
        missing_code=EvidenceOverlayErrorCode.VERIFICATION_FAILED,
        label="candidate evidence",
    )
    _candidate_is_unchanged(
        candidate_root,
        worktrees.candidate_sha,
        relative_path,
        tree_entry,
    )
    if candidate_snapshot.mode != tree_entry.mode:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.CANDIDATE_MODIFIED,
            "candidate evidence executable-bit state changed",
        )
    parent, _ = _check_parents(
        base_root,
        components,
        create=False,
        missing_code=EvidenceOverlayErrorCode.VERIFICATION_FAILED,
    )
    base_target, base_stat = _final_stat(
        parent,
        components[-1],
        missing_code=EvidenceOverlayErrorCode.VERIFICATION_FAILED,
    )
    if base_stat is None:
        raise EvidenceOverlayError(
            EvidenceOverlayErrorCode.VERIFICATION_FAILED,
            "base evidence is missing",
        )
    base_snapshot = _read_snapshot(
        base_target,
        limit=limit,
        missing_code=EvidenceOverlayErrorCode.VERIFICATION_FAILED,
        label="base evidence",
    )
    _verify_snapshots(overlay, candidate_snapshot, base_snapshot)
    _confirm_worktree_revisions(worktrees, base_root, candidate_root)


__all__ = [
    "DEFAULT_EVIDENCE_SIZE_LIMIT_BYTES",
    "EvidenceOverlay",
    "EvidenceOverlayError",
    "EvidenceOverlayErrorCode",
    "apply_evidence_overlay",
    "verify_evidence_overlay",
]
