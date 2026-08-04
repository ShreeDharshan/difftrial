from dataclasses import FrozenInstanceError
import os
from pathlib import Path
import subprocess

import pytest

from difftrial import (
    GitErrorCode,
    GitInspectionError,
    RevisionSelection,
    inspect_revisions,
)
from difftrial.git_inspection import _run_git_command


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


def test_clean_selection_from_nested_directory_and_no_mutation(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path)
    initial_sha = commit_file(repo, "initial.txt", "initial\n", "initial")
    git(repo, "branch", "base")
    candidate_sha = commit_file(repo, "candidate.txt", "candidate\n", "candidate")
    git(repo, "checkout", "-q", "base")
    base_tip_sha = commit_file(repo, "base.txt", "base\n", "base")
    git(repo, "checkout", "-q", "main")

    nested = repo / "nested" / "directory"
    nested.mkdir(parents=True)
    before_head = git(repo, "rev-parse", "HEAD")
    before_status = git(repo, "status", "--porcelain=v1", "--untracked-files=all")

    selection = inspect_revisions(nested, "base")

    assert selection == RevisionSelection(
        repository_root=repo.resolve(),
        requested_base_ref="base",
        base_tip_sha=base_tip_sha,
        merge_base_sha=initial_sha,
        candidate_head_sha=candidate_sha,
    )
    assert selection.base_tip_sha != selection.merge_base_sha
    assert git(repo, "rev-parse", "HEAD") == before_head
    assert git(repo, "status", "--porcelain=v1", "--untracked-files=all") == before_status


@pytest.mark.parametrize("change", ["tracked", "staged", "untracked"])
def test_tracked_staged_and_untracked_changes_are_dirty(
    tmp_path: Path, change: str
) -> None:
    repo = init_repo(tmp_path)
    commit_file(repo, "tracked.txt", "clean\n", "initial")

    if change == "tracked":
        (repo / "tracked.txt").write_text("dirty\n", encoding="utf-8")
    elif change == "staged":
        (repo / "tracked.txt").write_text("staged\n", encoding="utf-8")
        git(repo, "add", "tracked.txt")
    else:
        (repo / "untracked.txt").write_text("untracked\n", encoding="utf-8")

    with pytest.raises(GitInspectionError) as error:
        inspect_revisions(repo, "HEAD")

    assert error.value.code is GitErrorCode.DIRTY_WORKTREE


def test_ignored_file_does_not_make_repository_dirty(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    commit_file(repo, ".gitignore", "ignored.txt\n", "ignore")
    (repo / "ignored.txt").write_text("ignored\n", encoding="utf-8")
    head = git(repo, "rev-parse", "HEAD")

    selection = inspect_revisions(repo, "HEAD")

    assert selection.candidate_head_sha == head


def test_invalid_base_ref_is_reported(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    commit_file(repo, "file.txt", "content\n", "initial")

    with pytest.raises(GitInspectionError) as error:
        inspect_revisions(repo, "does-not-exist")

    assert error.value.code is GitErrorCode.BASE_REF_NOT_FOUND


def test_unborn_repository_has_no_candidate_head_even_when_dirty(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path)
    (repo / "untracked.txt").write_text("untracked\n", encoding="utf-8")

    with pytest.raises(GitInspectionError) as error:
        inspect_revisions(repo, "HEAD")

    assert error.value.code is GitErrorCode.MISSING_HEAD


def test_inherited_git_environment_cannot_redirect_inspection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inspected_root = tmp_path / "inspected-root"
    inspected_root.mkdir()
    inspected = init_repo(inspected_root)
    inspected_sha = commit_file(
        inspected, "inspected.txt", "inspected\n", "inspected"
    )
    other_root = tmp_path / "other-root"
    other_root.mkdir()
    other = init_repo(other_root)
    commit_file(other, "other.txt", "other\n", "other")

    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git" / "index"))

    selection = inspect_revisions(inspected, "HEAD")

    assert selection.repository_root == inspected.resolve()
    assert selection.candidate_head_sha == inspected_sha


def test_nonrepository_path_is_rejected(tmp_path: Path) -> None:
    nonrepository = tmp_path / "not-a-repository"
    nonrepository.mkdir()

    with pytest.raises(GitInspectionError) as error:
        inspect_revisions(nonrepository, "HEAD")

    assert error.value.code is GitErrorCode.NOT_A_REPOSITORY


def test_nonexistent_path_is_rejected(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"

    with pytest.raises(GitInspectionError) as error:
        inspect_revisions(missing, "HEAD")

    assert error.value.code is GitErrorCode.PATH_NOT_FOUND


def test_bare_repository_is_rejected(tmp_path: Path) -> None:
    repository = tmp_path / "bare.git"
    repository.mkdir()
    git(repository, "init", "--bare", "-q")

    with pytest.raises(GitInspectionError) as error:
        inspect_revisions(repository, "HEAD")

    assert error.value.code is GitErrorCode.BARE_REPOSITORY


def test_unrelated_histories_have_no_merge_base(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    commit_file(repo, "main.txt", "main\n", "main")
    git(repo, "checkout", "-q", "--orphan", "unrelated")
    git(repo, "rm", "-q", "-rf", ".")
    commit_file(repo, "unrelated.txt", "unrelated\n", "unrelated")
    git(repo, "checkout", "-q", "unrelated")

    with pytest.raises(GitInspectionError) as error:
        inspect_revisions(repo, "main")

    assert error.value.code is GitErrorCode.NO_MERGE_BASE


def test_multiple_merge_bases_are_ambiguous(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    root_sha = commit_file(repo, "root.txt", "root\n", "root")
    tree_sha = git(repo, "rev-parse", f"{root_sha}^{{tree}}")
    left_one = git(repo, "commit-tree", tree_sha, "-p", root_sha, "-m", "left one")
    right_one = git(repo, "commit-tree", tree_sha, "-p", root_sha, "-m", "right one")
    left_two = git(
        repo,
        "commit-tree",
        tree_sha,
        "-p",
        left_one,
        "-p",
        right_one,
        "-m",
        "left two",
    )
    right_two = git(
        repo,
        "commit-tree",
        tree_sha,
        "-p",
        right_one,
        "-p",
        left_one,
        "-m",
        "right two",
    )
    git(repo, "update-ref", "refs/heads/base", left_two)
    git(repo, "update-ref", "refs/heads/candidate", right_two)
    git(repo, "checkout", "-q", "--detach", "candidate")

    with pytest.raises(GitInspectionError) as error:
        inspect_revisions(repo, "base")

    assert error.value.code is GitErrorCode.AMBIGUOUS_MERGE_BASE


@pytest.mark.parametrize(
    "unsafe_ref",
    ["", "   ", "-bad", "--end-of-options", "bad\nref", "bad\x00ref", "bad\x01ref"],
)
def test_unsafe_base_ref_inputs_are_rejected_before_git(
    tmp_path: Path, unsafe_ref: str
) -> None:
    repo = init_repo(tmp_path)
    commit_file(repo, "file.txt", "content\n", "initial")

    with pytest.raises(GitInspectionError) as error:
        inspect_revisions(repo, unsafe_ref)

    assert error.value.code is GitErrorCode.INVALID_BASE_REF


def test_command_timeout_is_explicit(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)

    with pytest.raises(GitInspectionError) as error:
        _run_git_command(
            ["-c", "alias.pause=!sleep 1", "pause"],
            cwd=repo,
            timeout=0.05,
        )

    assert error.value.code is GitErrorCode.COMMAND_TIMEOUT


def test_command_output_limit_is_explicit(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    commit_file(repo, "large.txt", "x" * 100_000, "large")

    with pytest.raises(GitInspectionError) as error:
        _run_git_command(
            ["show", "HEAD:large.txt"],
            cwd=repo,
            output_limit=32,
        )

    assert error.value.code is GitErrorCode.OUTPUT_LIMIT


def test_revision_selection_is_immutable(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    commit_file(repo, "file.txt", "content\n", "initial")
    selection = inspect_revisions(repo, "HEAD")

    with pytest.raises(FrozenInstanceError):
        selection.candidate_head_sha = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    "field_name", ["base_tip_sha", "merge_base_sha", "candidate_head_sha"]
)
def test_revision_selection_rejects_invalid_commit_shas(field_name: str) -> None:
    values: dict[str, object] = {
        "repository_root": Path("/absolute/repository"),
        "requested_base_ref": "main",
        "base_tip_sha": "a" * 40,
        "merge_base_sha": "b" * 40,
        "candidate_head_sha": "c" * 40,
    }
    values[field_name] = "not-a-sha"

    with pytest.raises(ValueError, match="commit SHA"):
        RevisionSelection(**values)
