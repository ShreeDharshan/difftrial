from dataclasses import FrozenInstanceError
import hashlib
import os
from pathlib import Path
import stat
import subprocess

import pytest

import difftrial.evidence as evidence_module
from difftrial import (
    DEFAULT_EVIDENCE_SIZE_LIMIT_BYTES,
    EvidenceOverlay,
    EvidenceOverlayError,
    EvidenceOverlayErrorCode,
    apply_evidence_overlay,
    inspect_revisions,
    prepare_worktrees,
    verify_evidence_overlay,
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
        raise AssertionError(
            f"git command failed ({result.returncode}): {result.stderr}"
        )
    return result.stdout.strip()


def init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "symbolic-ref", "HEAD", "refs/heads/main")
    git(repo, "config", "user.name", "DiffTrial Test")
    git(repo, "config", "user.email", "difftrial@example.invalid")
    return repo


def commit_bytes(
    repo: Path,
    relative_path: str,
    data: bytes,
    message: str,
    *,
    mode: int = 0o644,
) -> str:
    path = repo.joinpath(*relative_path.split("/"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.chmod(path, mode)
    git(repo, "add", relative_path)
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def evidence_repo(
    tmp_path: Path,
    *,
    evidence_path: str = "evidence.txt",
    candidate_data: bytes = b"candidate evidence\n",
    candidate_mode: int = 0o644,
    base_data: bytes | None = None,
    base_mode: int = 0o644,
) -> tuple[Path, object]:
    repo = init_repo(tmp_path)
    root_sha = commit_bytes(repo, "root.txt", b"root\n", "root")
    if base_data is not None:
        root_sha = commit_bytes(
            repo,
            evidence_path,
            base_data,
            "base evidence",
            mode=base_mode,
        )
    git(repo, "branch", "base")
    git(repo, "checkout", "-q", "base")
    git(repo, "checkout", "-q", "main")
    commit_bytes(
        repo,
        evidence_path,
        candidate_data,
        "candidate evidence",
        mode=candidate_mode,
    )
    return repo, inspect_revisions(repo, "base")


def test_new_candidate_evidence_is_copied_and_verified(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        candidate_before = (worktrees.candidate_path / "evidence.txt").read_bytes()
        overlay = apply_evidence_overlay(worktrees, "evidence.txt")

        assert overlay.relative_path == "evidence.txt"
        assert overlay.base_existed is False
        assert overlay.byte_size == len(candidate_before)
        assert overlay.sha256 == hashlib.sha256(candidate_before).hexdigest()
        assert (worktrees.base_path / "evidence.txt").read_bytes() == candidate_before
        verify_evidence_overlay(worktrees, overlay)


def test_existing_base_evidence_is_replaced(tmp_path: Path) -> None:
    repo, selection = evidence_repo(
        tmp_path,
        candidate_data=b"new\n",
        base_data=b"old\n",
        base_mode=0o600,
    )

    with prepare_worktrees(selection) as worktrees:
        overlay = apply_evidence_overlay(worktrees, "evidence.txt")
        base_file = worktrees.base_path / "evidence.txt"
        candidate_file = worktrees.candidate_path / "evidence.txt"

        assert overlay.base_existed is True
        assert base_file.read_bytes() == candidate_file.read_bytes() == b"new\n"
        assert stat.S_IMODE(base_file.stat().st_mode) & 0o111 == stat.S_IMODE(
            candidate_file.stat().st_mode
        ) & 0o111


def test_nested_missing_base_directories_are_created(tmp_path: Path) -> None:
    repo, selection = evidence_repo(
        tmp_path,
        evidence_path="nested/deep/evidence.bin",
        candidate_data=b"nested\0bytes",
    )

    with prepare_worktrees(selection) as worktrees:
        apply_evidence_overlay(worktrees, "nested/deep/evidence.bin")
        target = worktrees.base_path / "nested" / "deep" / "evidence.bin"
        assert target.read_bytes() == b"nested\0bytes"
        assert target.parent.is_dir()


def test_executable_state_hash_size_and_bytes_match(tmp_path: Path) -> None:
    repo, selection = evidence_repo(
        tmp_path,
        candidate_data=b"#!/bin/sh\nexit 0\n",
        candidate_mode=0o755,
    )

    with prepare_worktrees(selection) as worktrees:
        overlay = apply_evidence_overlay(worktrees, "evidence.txt")
        candidate = worktrees.candidate_path / "evidence.txt"
        base = worktrees.base_path / "evidence.txt"

        assert overlay.candidate_executable is True
        assert overlay.byte_size == candidate.stat().st_size
        assert overlay.sha256 == hashlib.sha256(candidate.read_bytes()).hexdigest()
        assert base.read_bytes() == candidate.read_bytes()
        assert stat.S_IMODE(base.stat().st_mode) & 0o111
        assert stat.S_IMODE(base.stat().st_mode) & 0o111 == stat.S_IMODE(
            candidate.stat().st_mode
        ) & 0o111


def test_candidate_file_is_not_modified_by_apply(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        candidate = worktrees.candidate_path / "evidence.txt"
        before = (candidate.read_bytes(), stat.S_IMODE(candidate.stat().st_mode))
        apply_evidence_overlay(worktrees, "evidence.txt")
        after = (candidate.read_bytes(), stat.S_IMODE(candidate.stat().st_mode))

        assert after == before


@pytest.mark.parametrize(
    "invalid_path",
    [
        "",
        "/evidence.txt",
        "C:/evidence.txt",
        "../evidence.txt",
        "a/../evidence.txt",
        "./evidence.txt",
        "a//evidence.txt",
        "evidence.txt/",
        "a\\b",
        "a\x01b",
        ".git",
        ".GIT/config",
        "nested/.git/file",
    ],
)
def test_invalid_evidence_paths_are_rejected(
    tmp_path: Path, invalid_path: str
) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        with pytest.raises(EvidenceOverlayError) as error:
            apply_evidence_overlay(worktrees, invalid_path)

    assert error.value.code is EvidenceOverlayErrorCode.INVALID_PATH


def test_untracked_candidate_evidence_is_rejected(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        (worktrees.candidate_path / "untracked.txt").write_text(
            "untracked\n", encoding="utf-8"
        )
        with pytest.raises(EvidenceOverlayError) as error:
            apply_evidence_overlay(worktrees, "untracked.txt")

    assert error.value.code is EvidenceOverlayErrorCode.CANDIDATE_NOT_TRACKED


def test_modified_candidate_evidence_is_rejected(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        (worktrees.candidate_path / "evidence.txt").write_text(
            "modified\n", encoding="utf-8"
        )
        with pytest.raises(EvidenceOverlayError) as error:
            apply_evidence_overlay(worktrees, "evidence.txt")

    assert error.value.code is EvidenceOverlayErrorCode.CANDIDATE_MODIFIED


def test_assume_unchanged_cannot_hide_modified_candidate_evidence(
    tmp_path: Path,
) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        git(
            worktrees.candidate_path,
            "update-index",
            "--assume-unchanged",
            "--",
            "evidence.txt",
        )
        (worktrees.candidate_path / "evidence.txt").write_text(
            "concealed modification\n",
            encoding="utf-8",
        )
        with pytest.raises(EvidenceOverlayError) as error:
            apply_evidence_overlay(worktrees, "evidence.txt")

    assert error.value.code is EvidenceOverlayErrorCode.CANDIDATE_MODIFIED


@pytest.mark.parametrize("worktree_name", ["base", "candidate"])
def test_repointed_worktree_is_rejected(
    tmp_path: Path,
    worktree_name: str,
) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        if worktree_name == "base":
            path = worktrees.base_path
            new_sha = worktrees.candidate_sha
        else:
            path = worktrees.candidate_path
            new_sha = worktrees.base_sha
        git(path, "checkout", "-q", "--detach", new_sha)
        with pytest.raises(EvidenceOverlayError) as error:
            apply_evidence_overlay(worktrees, "evidence.txt")

    assert (
        error.value.code
        is EvidenceOverlayErrorCode.WORKTREE_REVISION_MISMATCH
    )


def test_candidate_directory_is_rejected(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        target = worktrees.candidate_path / "evidence.txt"
        target.unlink()
        target.mkdir()
        with pytest.raises(EvidenceOverlayError) as error:
            apply_evidence_overlay(worktrees, "evidence.txt")

    assert error.value.code is EvidenceOverlayErrorCode.INVALID_FILE_TYPE


def test_candidate_symlink_is_rejected(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        target = worktrees.candidate_path / "evidence.txt"
        target.unlink()
        target.symlink_to("other.txt")
        with pytest.raises(EvidenceOverlayError) as error:
            apply_evidence_overlay(worktrees, "evidence.txt")

    assert error.value.code is EvidenceOverlayErrorCode.UNSAFE_PATH


def test_candidate_unsupported_file_type_is_rejected(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        target = worktrees.candidate_path / "evidence.txt"
        target.unlink()
        os.mkfifo(target)
        with pytest.raises(EvidenceOverlayError) as error:
            apply_evidence_overlay(worktrees, "evidence.txt")

    assert error.value.code is EvidenceOverlayErrorCode.INVALID_FILE_TYPE


def test_candidate_submodule_entry_is_rejected(tmp_path: Path) -> None:
    repo, _selection = evidence_repo(tmp_path)
    tree_sha = git(repo, "rev-parse", "HEAD^{tree}")
    submodule_commit = git(repo, "commit-tree", tree_sha, "-m", "submodule")
    git(
        repo,
        "update-index",
        "--add",
        "--cacheinfo",
        f"160000,{submodule_commit},submodule",
    )
    git(repo, "commit", "-q", "-m", "submodule evidence")
    git(repo, "update-index", "--skip-worktree", "--", "submodule")
    selection = inspect_revisions(repo, "base")

    with prepare_worktrees(selection) as worktrees:
        with pytest.raises(EvidenceOverlayError) as error:
            apply_evidence_overlay(worktrees, "submodule")

    assert error.value.code is EvidenceOverlayErrorCode.INVALID_FILE_TYPE


def test_oversized_candidate_is_rejected(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path, candidate_data=b"12345")

    with prepare_worktrees(selection) as worktrees:
        with pytest.raises(EvidenceOverlayError) as error:
            apply_evidence_overlay(worktrees, "evidence.txt", max_size_bytes=4)

    assert error.value.code is EvidenceOverlayErrorCode.FILE_TOO_LARGE


def test_base_final_symlink_is_rejected(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        target = worktrees.base_path / "evidence.txt"
        target.symlink_to(tmp_path / "outside.txt")
        with pytest.raises(EvidenceOverlayError) as error:
            apply_evidence_overlay(worktrees, "evidence.txt")

    assert error.value.code is EvidenceOverlayErrorCode.UNSAFE_PATH


def test_base_symlinked_parent_is_rejected(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path, evidence_path="nested/evidence.txt")

    with prepare_worktrees(selection) as worktrees:
        (worktrees.base_path / "nested").symlink_to(tmp_path, target_is_directory=True)
        with pytest.raises(EvidenceOverlayError) as error:
            apply_evidence_overlay(worktrees, "nested/evidence.txt")

    assert error.value.code is EvidenceOverlayErrorCode.UNSAFE_PATH


def test_base_directory_at_target_is_rejected(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        (worktrees.base_path / "evidence.txt").mkdir()
        with pytest.raises(EvidenceOverlayError) as error:
            apply_evidence_overlay(worktrees, "evidence.txt")

    assert error.value.code is EvidenceOverlayErrorCode.INVALID_FILE_TYPE


def test_tampered_base_fails_verification(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        overlay = apply_evidence_overlay(worktrees, "evidence.txt")
        (worktrees.base_path / "evidence.txt").write_text("tampered\n", encoding="utf-8")
        with pytest.raises(EvidenceOverlayError) as error:
            verify_evidence_overlay(worktrees, overlay)

    assert error.value.code is EvidenceOverlayErrorCode.VERIFICATION_FAILED


def test_tampered_candidate_fails_verification(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        overlay = apply_evidence_overlay(worktrees, "evidence.txt")
        (worktrees.candidate_path / "evidence.txt").write_text(
            "tampered\n", encoding="utf-8"
        )
        with pytest.raises(EvidenceOverlayError) as error:
            verify_evidence_overlay(worktrees, overlay)

    assert error.value.code is EvidenceOverlayErrorCode.CANDIDATE_MODIFIED


def test_missing_base_file_fails_verification(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        overlay = apply_evidence_overlay(worktrees, "evidence.txt")
        (worktrees.base_path / "evidence.txt").unlink()
        with pytest.raises(EvidenceOverlayError) as error:
            verify_evidence_overlay(worktrees, overlay)

    assert error.value.code is EvidenceOverlayErrorCode.VERIFICATION_FAILED


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_size_limits_are_rejected(tmp_path: Path, limit: object) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        with pytest.raises(EvidenceOverlayError) as error:
            apply_evidence_overlay(worktrees, "evidence.txt", max_size_bytes=limit)  # type: ignore[arg-type]

    assert error.value.code is EvidenceOverlayErrorCode.INVALID_SIZE_LIMIT


def test_invalid_verification_size_limit_is_rejected(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        overlay = apply_evidence_overlay(worktrees, "evidence.txt")
        with pytest.raises(EvidenceOverlayError) as error:
            verify_evidence_overlay(worktrees, overlay, max_size_bytes=0)

    assert error.value.code is EvidenceOverlayErrorCode.INVALID_SIZE_LIMIT


def test_atomic_write_failure_cleans_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, selection = evidence_repo(tmp_path)

    def fail_replace(
        _source: str | os.PathLike[str], _target: str | os.PathLike[str]
    ) -> None:
        raise OSError("simulated atomic replacement failure")

    monkeypatch.setattr(evidence_module.os, "replace", fail_replace)
    with prepare_worktrees(selection) as worktrees:
        with pytest.raises(EvidenceOverlayError) as error:
            apply_evidence_overlay(worktrees, "evidence.txt")
        assert not list(worktrees.base_path.glob(".evidence.txt.difftrial-*"))

    assert error.value.code is EvidenceOverlayErrorCode.WRITE_FAILED


def test_overlay_does_not_leave_worktrees_registered(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        overlay = apply_evidence_overlay(worktrees, "evidence.txt")
        verify_evidence_overlay(worktrees, overlay)

    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


def test_overlay_metadata_is_immutable(tmp_path: Path) -> None:
    repo, selection = evidence_repo(tmp_path)

    with prepare_worktrees(selection) as worktrees:
        overlay = apply_evidence_overlay(worktrees, "evidence.txt")
        with pytest.raises(FrozenInstanceError):
            overlay.sha256 = "0" * 64  # type: ignore[misc]


def test_default_size_limit_is_conservative() -> None:
    assert DEFAULT_EVIDENCE_SIZE_LIMIT_BYTES == 1024 * 1024
    overlay = EvidenceOverlay(
        relative_path="evidence.txt",
        sha256="0" * 64,
        byte_size=0,
        base_existed=False,
        candidate_executable=False,
    )
    assert overlay.size_limit_bytes == DEFAULT_EVIDENCE_SIZE_LIMIT_BYTES
