from dataclasses import FrozenInstanceError
import os
from pathlib import Path
import subprocess

import pytest

import difftrial.worktrees as worktree_module
from difftrial import (
    PreparedWorktrees,
    RevisionSelection,
    WorktreeError,
    WorktreeErrorCode,
    inspect_revisions,
    prepare_worktrees,
    verify_prepared_worktrees,
)
from difftrial.git_inspection import (
    DEFAULT_GIT_TIMEOUT_SECONDS,
    DEFAULT_OUTPUT_LIMIT_BYTES,
    GitCommandResult,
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


def commit_file(repo: Path, name: str, content: str, message: str) -> str:
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def divergent_repo(tmp_path: Path) -> tuple[Path, str, str, str]:
    repo = init_repo(tmp_path)
    root_sha = commit_file(repo, "root.txt", "root\n", "root")
    git(repo, "branch", "base")
    candidate_sha = commit_file(repo, "candidate.txt", "candidate\n", "candidate")
    git(repo, "checkout", "-q", "base")
    base_tip_sha = commit_file(repo, "base.txt", "base\n", "base")
    git(repo, "checkout", "-q", "main")
    assert git(repo, "rev-parse", "HEAD") == candidate_sha
    return repo, root_sha, base_tip_sha, candidate_sha


def selection_for(repo: Path) -> RevisionSelection:
    return inspect_revisions(repo, "base")


def worktree_list(repo: Path) -> str:
    return git(repo, "worktree", "list", "--porcelain")


def assert_no_prepared_worktrees(repo: Path) -> None:
    listing = worktree_list(repo)
    assert listing.count("worktree ") == 1


def test_prepares_distinct_detached_worktrees_and_preserves_source(tmp_path: Path) -> None:
    repo, root_sha, _base_tip_sha, candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)
    before_head = git(repo, "rev-parse", "HEAD")
    before_status = git(repo, "status", "--porcelain=v1", "--untracked-files=all")

    with prepare_worktrees(selection) as worktrees:
        assert worktrees.base_path.is_absolute()
        assert worktrees.candidate_path.is_absolute()
        assert worktrees.base_path != worktrees.candidate_path
        assert worktrees.base_path.is_dir()
        assert worktrees.candidate_path.is_dir()
        assert worktrees.base_sha == root_sha
        assert worktrees.candidate_sha == candidate_sha
        assert git(worktrees.base_path, "rev-parse", "HEAD") == root_sha
        assert git(worktrees.candidate_path, "rev-parse", "HEAD") == candidate_sha
        assert (
            subprocess.run(
                ["git", "symbolic-ref", "--quiet", "HEAD"],
                cwd=worktrees.base_path,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ).returncode
            != 0
        )
        assert (
            subprocess.run(
                ["git", "symbolic-ref", "--quiet", "HEAD"],
                cwd=worktrees.candidate_path,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ).returncode
            != 0
        )
        base_path = worktrees.base_path
        candidate_path = worktrees.candidate_path
        temporary_root = worktrees.base_path.parent

    assert not base_path.exists()
    assert not candidate_path.exists()
    assert not temporary_root.exists()
    assert git(repo, "rev-parse", "HEAD") == before_head
    assert git(repo, "status", "--porcelain=v1", "--untracked-files=all") == before_status
    assert_no_prepared_worktrees(repo)


def test_revalidates_prepared_worktrees_without_mutation(tmp_path: Path) -> None:
    repo, _root_sha, _base_tip_sha, _candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)

    with prepare_worktrees(selection) as worktrees:
        verify_prepared_worktrees(worktrees)
        assert git(repo, "status", "--porcelain=v1", "--untracked-files=all") == ""


def test_revalidation_rejects_repointed_or_attached_worktrees(
    tmp_path: Path,
) -> None:
    repo, _root_sha, _base_tip_sha, candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)

    with prepare_worktrees(selection) as worktrees:
        (worktrees.base_path / "file.txt").write_text("not relevant\n", encoding="utf-8")
        git(worktrees.base_path, "reset", "--hard", candidate_sha)
        with pytest.raises(WorktreeError) as error:
            verify_prepared_worktrees(worktrees)
        assert error.value.code is WorktreeErrorCode.VALIDATION_FAILED

    with prepare_worktrees(selection) as worktrees:
        git(worktrees.base_path, "symbolic-ref", "HEAD", "refs/heads/base")
        with pytest.raises(WorktreeError) as error:
            verify_prepared_worktrees(worktrees)
        assert error.value.code is WorktreeErrorCode.VALIDATION_FAILED


def test_revalidation_rejects_noncanonical_and_swapped_paths(
    tmp_path: Path,
) -> None:
    repo, _root_sha, _base_tip_sha, _candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)

    with prepare_worktrees(selection) as worktrees:
        noncanonical = PreparedWorktrees(
            base_path=worktrees.base_path.parent
            / "base"
            / ".."
            / "base",
            candidate_path=worktrees.candidate_path,
            base_sha=worktrees.base_sha,
            candidate_sha=worktrees.candidate_sha,
        )
        with pytest.raises(WorktreeError) as error:
            verify_prepared_worktrees(noncanonical)
        assert error.value.code is WorktreeErrorCode.VALIDATION_FAILED

        swapped = PreparedWorktrees(
            base_path=worktrees.candidate_path,
            candidate_path=worktrees.base_path,
            base_sha=worktrees.base_sha,
            candidate_sha=worktrees.candidate_sha,
        )
        with pytest.raises(WorktreeError) as error:
            verify_prepared_worktrees(swapped)
        assert error.value.code is WorktreeErrorCode.VALIDATION_FAILED


def test_revalidation_rejects_moved_or_missing_worktree_path(
    tmp_path: Path,
) -> None:
    repo, _root_sha, _base_tip_sha, _candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)

    with prepare_worktrees(selection) as worktrees:
        original = worktrees.base_path
        moved = original.parent / "moved-base"
        original.rename(moved)
        try:
            with pytest.raises(WorktreeError) as error:
                verify_prepared_worktrees(worktrees)
            assert error.value.code is WorktreeErrorCode.VALIDATION_FAILED
        finally:
            moved.rename(original)

        original.rename(moved)
        try:
            with pytest.raises(WorktreeError) as error:
                verify_prepared_worktrees(worktrees)
            assert error.value.code is WorktreeErrorCode.VALIDATION_FAILED
        finally:
            moved.rename(original)


def test_identical_revision_shas_use_two_worktrees(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    head_sha = commit_file(repo, "file.txt", "content\n", "initial")
    selection = inspect_revisions(repo, "HEAD")

    assert selection.merge_base_sha == head_sha
    with prepare_worktrees(selection) as worktrees:
        assert git(worktrees.base_path, "rev-parse", "HEAD") == head_sha
        assert git(worktrees.candidate_path, "rev-parse", "HEAD") == head_sha
        assert worktrees.base_path != worktrees.candidate_path

    assert_no_prepared_worktrees(repo)


def test_cleanup_runs_after_body_exception(tmp_path: Path) -> None:
    repo, _root_sha, _base_tip_sha, _candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)

    with pytest.raises(RuntimeError, match="body failed"):
        with prepare_worktrees(selection):
            raise RuntimeError("body failed")

    assert_no_prepared_worktrees(repo)


def test_cleanup_removes_modified_worktree_files(tmp_path: Path) -> None:
    repo, _root_sha, _base_tip_sha, _candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)

    with prepare_worktrees(selection) as worktrees:
        (worktrees.base_path / "created-by-body.txt").write_text(
            "modified\n", encoding="utf-8"
        )
        (worktrees.candidate_path / "candidate.txt").write_text(
            "changed\n", encoding="utf-8"
        )

    assert_no_prepared_worktrees(repo)


def test_partial_creation_cleans_first_worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _root_sha, _base_tip_sha, _candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)
    real_runner = worktree_module._run_git_command

    def fail_candidate(
        args: list[str] | tuple[str, ...],
        *,
        cwd: Path,
        timeout: float = DEFAULT_GIT_TIMEOUT_SECONDS,
        output_limit: int = DEFAULT_OUTPUT_LIMIT_BYTES,
    ) -> GitCommandResult:
        if (
            len(args) >= 6
            and args[0] == "-c"
            and args[2] == "worktree"
            and Path(args[-2]).name == "candidate"
        ):
            return GitCommandResult(1, b"", b"simulated candidate failure")
        return real_runner(args, cwd=cwd, timeout=timeout, output_limit=output_limit)

    monkeypatch.setattr(worktree_module, "_run_git_command", fail_candidate)

    with pytest.raises(WorktreeError) as error:
        with prepare_worktrees(selection):
            pytest.fail("worktree creation should fail")

    assert error.value.code is WorktreeErrorCode.CREATION_FAILED
    assert_no_prepared_worktrees(repo)


def test_created_worktree_head_mismatch_is_validation_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _root_sha, _base_tip_sha, _candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)
    real_runner = worktree_module._run_git_command

    def return_wrong_base_head(
        args: list[str] | tuple[str, ...],
        *,
        cwd: Path,
        timeout: float = DEFAULT_GIT_TIMEOUT_SECONDS,
        output_limit: int = DEFAULT_OUTPUT_LIMIT_BYTES,
    ) -> GitCommandResult:
        if (
            Path(cwd).name == "base"
            and list(args) == ["rev-parse", "--verify", "--quiet", "HEAD^{commit}"]
        ):
            return GitCommandResult(0, ("0" * 40 + "\n").encode(), b"")
        return real_runner(args, cwd=cwd, timeout=timeout, output_limit=output_limit)

    monkeypatch.setattr(worktree_module, "_run_git_command", return_wrong_base_head)

    with pytest.raises(WorktreeError) as error:
        with prepare_worktrees(selection):
            pytest.fail("worktree validation should fail")

    assert error.value.code is WorktreeErrorCode.VALIDATION_FAILED
    assert_no_prepared_worktrees(repo)


def test_symbolic_ref_error_is_not_treated_as_detached_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _root_sha, _base_tip_sha, _candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)
    real_runner = worktree_module._run_git_command

    def fail_symbolic_ref(
        args: list[str] | tuple[str, ...],
        *,
        cwd: Path,
        timeout: float = DEFAULT_GIT_TIMEOUT_SECONDS,
        output_limit: int = DEFAULT_OUTPUT_LIMIT_BYTES,
    ) -> GitCommandResult:
        if list(args) == ["symbolic-ref", "--quiet", "HEAD"]:
            return GitCommandResult(128, b"", b"simulated symbolic-ref failure")
        return real_runner(args, cwd=cwd, timeout=timeout, output_limit=output_limit)

    monkeypatch.setattr(worktree_module, "_run_git_command", fail_symbolic_ref)

    with pytest.raises(WorktreeError) as error:
        with prepare_worktrees(selection):
            pytest.fail("worktree validation should fail")

    assert error.value.code is WorktreeErrorCode.VALIDATION_FAILED
    assert error.value.returncode == 128
    assert_no_prepared_worktrees(repo)


def test_stale_selection_after_candidate_head_changes(tmp_path: Path) -> None:
    repo, _root_sha, _base_tip_sha, _candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)
    commit_file(repo, "new-candidate.txt", "new\n", "new candidate")

    with pytest.raises(WorktreeError) as error:
        with prepare_worktrees(selection):
            pytest.fail("stale selection should be rejected")

    assert error.value.code is WorktreeErrorCode.STALE_SELECTION
    assert_no_prepared_worktrees(repo)


def test_stale_selection_after_base_ref_changes(tmp_path: Path) -> None:
    repo, _root_sha, _base_tip_sha, _candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)
    git(repo, "checkout", "-q", "base")
    commit_file(repo, "new-base.txt", "new\n", "new base")
    git(repo, "checkout", "-q", "main")

    with pytest.raises(WorktreeError) as error:
        with prepare_worktrees(selection):
            pytest.fail("stale selection should be rejected")

    assert error.value.code is WorktreeErrorCode.STALE_SELECTION
    assert_no_prepared_worktrees(repo)


def test_dirty_source_rejects_stale_selection_before_mutation(tmp_path: Path) -> None:
    repo, _root_sha, _base_tip_sha, _candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)
    (repo / "candidate.txt").write_text("dirty\n", encoding="utf-8")

    with pytest.raises(WorktreeError) as error:
        with prepare_worktrees(selection):
            pytest.fail("dirty source should be rejected")

    assert error.value.code is WorktreeErrorCode.STALE_SELECTION
    assert_no_prepared_worktrees(repo)


def test_prepared_worktrees_are_immutable(tmp_path: Path) -> None:
    repo, _root_sha, _base_tip_sha, _candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)

    with prepare_worktrees(selection) as worktrees:
        with pytest.raises(FrozenInstanceError):
            worktrees.base_path = Path("/changed")  # type: ignore[misc]


def test_unsafe_cleanup_target_is_rejected(tmp_path: Path) -> None:
    temporary_root = tmp_path / "tool-owned"
    temporary_root.mkdir()
    caller_path = tmp_path / "caller-owned"

    with pytest.raises(WorktreeError) as error:
        worktree_module._validate_cleanup_target(temporary_root, caller_path)

    assert error.value.code is WorktreeErrorCode.UNSAFE_CLEANUP_TARGET


def test_cleanup_failure_is_propagated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _root_sha, _base_tip_sha, _candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)
    real_cleanup = worktree_module._cleanup_worktree

    def fail_candidate_cleanup(
        repository_root: Path, temporary_root: Path, target: Path
    ) -> None:
        if target.name == "candidate":
            raise WorktreeError(
                WorktreeErrorCode.CLEANUP_FAILED,
                "simulated cleanup failure",
            )
        real_cleanup(repository_root, temporary_root, target)

    monkeypatch.setattr(worktree_module, "_cleanup_worktree", fail_candidate_cleanup)

    prepared: PreparedWorktrees | None = None
    try:
        with pytest.raises(BaseExceptionGroup) as error:
            with prepare_worktrees(selection) as worktrees:
                prepared = worktrees

        assert any(
            isinstance(child, WorktreeError)
            and child.code is WorktreeErrorCode.CLEANUP_FAILED
            for child in error.value.exceptions
        )
    finally:
        if prepared is not None:
            temporary_root = prepared.base_path.parent
            for target in (prepared.candidate_path, prepared.base_path):
                real_cleanup(repo, temporary_root, target)
            worktree_module._remove_temporary_root(temporary_root)

    assert_no_prepared_worktrees(repo)


def test_body_and_cleanup_failures_are_both_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _root_sha, _base_tip_sha, _candidate_sha = divergent_repo(tmp_path)
    selection = selection_for(repo)
    real_cleanup = worktree_module._cleanup_worktree

    def fail_cleanup(
        _repository_root: Path, _temporary_root: Path, _target: Path
    ) -> None:
        raise WorktreeError(WorktreeErrorCode.CLEANUP_FAILED, "cleanup failed")

    monkeypatch.setattr(worktree_module, "_cleanup_worktree", fail_cleanup)

    prepared: PreparedWorktrees | None = None
    try:
        with pytest.raises(BaseExceptionGroup) as error:
            with prepare_worktrees(selection) as worktrees:
                prepared = worktrees
                raise ValueError("body failed")

        assert isinstance(error.value.exceptions[0], ValueError)
        assert any(
            isinstance(child, WorktreeError)
            or (
                isinstance(child, BaseExceptionGroup)
                and any(
                    isinstance(nested, WorktreeError)
                    for nested in child.exceptions
                )
            )
            for child in error.value.exceptions[1:]
        )
    finally:
        if prepared is not None:
            temporary_root = prepared.base_path.parent
            for target in (prepared.candidate_path, prepared.base_path):
                real_cleanup(repo, temporary_root, target)
            worktree_module._remove_temporary_root(temporary_root)

    assert_no_prepared_worktrees(repo)


def test_worktree_error_model_is_typed_and_bounded() -> None:
    error = WorktreeError(WorktreeErrorCode.CLEANUP_FAILED, "x" * 10_000)

    assert error.code is WorktreeErrorCode.CLEANUP_FAILED
    assert len(error.detail) <= 2048
    assert error.returncode is None
