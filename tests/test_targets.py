"""Behavioral tests for ``resolve_target``: a directory runs in place, a ref resolves to a commit.

Real-subprocess tests are parallel-safe: the ``repo`` fixture gives every test
its own temp git repository. The worktree lifecycle a ref target goes through is
tested beside its source in ``tests/sampling/test_worktree_run.py``.
"""

import errno
import os
from pathlib import Path

import pytest

from gymrat.errors import GymratError
from gymrat.targets import InPlaceTarget, RefTarget, resolve_target
from tests._git import commit_all, head_of
from tests._git import run_git as _run_git
from tests._platform import needs_symlinks

# ---------------------------------------------------------------------------
# resolve_target
# ---------------------------------------------------------------------------


def test_resolve_target_when_input_is_existing_directory_does_return_absolute_in_place_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "bench").mkdir()
    # A repo directory with no ``bench`` inside: a relative spelling resolves
    # against the cwd, never against the repository.
    elsewhere = tmp_path / "repo"
    elsewhere.mkdir()
    monkeypatch.chdir(tmp_path)

    result = resolve_target("bench", str(elsewhere))

    assert result == InPlaceTarget(dir=os.path.realpath(tmp_path / "bench"))


def test_resolve_target_when_input_is_valid_git_ref_does_return_ref_target(repo: str):
    sha = head_of(repo)

    result = resolve_target(sha, repo)

    assert result == RefTarget(ref=sha, resolved_sha=sha)


def test_resolve_target_when_input_is_existing_dir_matching_a_ref_does_prefer_directory(
    repo: str,
):
    _run_git(["branch", "shared-name"], repo)
    shared_dir = Path(repo) / "shared-name"
    shared_dir.mkdir()

    result = resolve_target("shared-name", repo)

    assert result == InPlaceTarget(dir=os.path.realpath(shared_dir))


@pytest.mark.parametrize(
    "ref",
    [
        pytest.param("myfile", id="file-itself"),
        pytest.param("myfile/typo", id="path-under-file"),
    ],
)
def test_resolve_target_when_input_names_a_file_or_a_path_under_one_does_resolve_it_as_a_ref(
    repo: str, ref: str
):
    # The input names an existing regular file relative to the process cwd (the
    # repo), or a path underneath one; neither is a directory, so both must fall
    # through to ref resolution, not resolve in place and not raise.
    sha = head_of(repo)
    _run_git(["branch", ref], repo)
    (Path(repo) / "myfile").write_text("not a directory\n")

    result = resolve_target(ref, repo)

    assert result == RefTarget(ref=ref, resolved_sha=sha)


def test_resolve_target_when_input_is_a_commit_message_search_does_return_the_matching_commit(
    repo: str,
):
    matching_sha = commit_all(repo, "speed up parser", file="parser.txt")
    commit_all(repo, "unrelated", file="other.txt")

    result = resolve_target(":/speed up", repo)

    assert result == RefTarget(ref=":/speed up", resolved_sha=matching_sha)


def test_resolve_target_when_input_is_an_annotated_tag_does_return_the_tagged_commit(repo: str):
    _run_git(["tag", "--annotate", "v1", "--message", "first"], repo)

    result = resolve_target("v1", repo)

    assert result == RefTarget(ref="v1", resolved_sha=head_of(repo))


def test_resolve_target_when_ref_is_spelled_like_a_git_option_does_resolve_the_ref(repo: str):
    _run_git(["update-ref", "refs/heads/--symbolic", "HEAD"], repo)

    result = resolve_target("--symbolic", repo)

    assert result == RefTarget(ref="--symbolic", resolved_sha=head_of(repo))


def test_resolve_target_when_input_is_not_a_commit_does_raise_naming_it(repo: str):
    tree = _run_git(["rev-parse", "HEAD^{tree}"], repo)

    with pytest.raises(GymratError) as exc_info:
        resolve_target(tree, repo)

    assert tree in str(exc_info.value)


@pytest.fixture
def unresolvable_target_hint(repo: str) -> str | None:
    """The hint carried by the error for a target that names nothing in ``repo``."""
    with pytest.raises(GymratError) as exc_info:
        resolve_target("banana", repo)
    return exc_info.value.hint


def test_resolve_target_when_input_is_a_negated_revision_does_raise_like_an_unresolvable_target(
    repo: str, unresolvable_target_hint: str | None
):
    with pytest.raises(GymratError) as exc_info:
        resolve_target("^HEAD", repo)

    assert "'^HEAD'" in str(exc_info.value)
    assert unresolvable_target_hint is not None
    assert exc_info.value.hint == unresolvable_target_hint


@pytest.mark.parametrize(
    "ref",
    [
        pytest.param("HEAD^", id="parent-suffix"),
        pytest.param(":/^speed", id="anchored-message-search"),
    ],
)
def test_resolve_target_when_a_caret_does_not_negate_the_input_does_return_the_commit(
    repo: str, ref: str
):
    sha = commit_all(repo, "speed up parser", file="parser.txt")
    commit_all(repo, "unrelated", file="other.txt")

    result = resolve_target(ref, repo)

    assert result == RefTarget(ref=ref, resolved_sha=sha)


@pytest.fixture
def stat_failing_target(tmp_path: Path) -> Path:
    """A path whose stat fails with an errno other than ENOENT or ENOTDIR: a symlink loop."""
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    return loop


@needs_symlinks
def test_resolve_target_when_path_stat_fails_does_raise_naming_the_os_error(
    repo: str, stat_failing_target: Path
):
    with pytest.raises(GymratError) as exc_info:
        resolve_target(str(stat_failing_target), repo)

    message = str(exc_info.value)
    cause = exc_info.value.__cause__
    assert isinstance(cause, OSError)
    assert str(stat_failing_target) in message
    assert str(cause.strerror) in message


# ---------------------------------------------------------------------------
# resolve_target: Windows stat errors
# ---------------------------------------------------------------------------

_DATED_REF = "main@{12:00}"
"""A valid revision whose colon Windows forbids in a file name."""

_ERROR_INVALID_NAME = 123
"""The Windows error for a name holding a forbidden character; CPython maps it to ``EINVAL``."""

_ERROR_INVALID_PARAMETER = 87
"""A Windows error CPython also maps to ``EINVAL``, for a cause other than the name."""


class _WindowsOSError(OSError):
    """An ``OSError`` carrying the Windows error code that non-Windows stubs omit."""

    def __init__(self, winerror: int) -> None:
        super().__init__(errno.EINVAL, os.strerror(errno.EINVAL))
        self.winerror = winerror


def _fail_stat_of_dated_ref(monkeypatch: pytest.MonkeyPatch, error: OSError) -> None:
    real_stat = os.stat

    def stat_failing_for_the_ref(
        path: int | str | os.PathLike[str],
        *,
        dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> os.stat_result:
        if str(path).endswith(_DATED_REF):
            raise error
        return real_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    monkeypatch.setattr("os.stat", stat_failing_for_the_ref)


def test_resolve_target_when_windows_forbids_the_input_as_a_file_name_does_resolve_it_as_a_ref(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    sha = head_of(repo)
    _fail_stat_of_dated_ref(monkeypatch, _WindowsOSError(_ERROR_INVALID_NAME))

    result = resolve_target(_DATED_REF, repo)

    assert result == RefTarget(ref=_DATED_REF, resolved_sha=sha)


def test_resolve_target_when_windows_stat_fails_for_another_cause_does_raise_from_the_os_error(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    error = _WindowsOSError(_ERROR_INVALID_PARAMETER)
    _fail_stat_of_dated_ref(monkeypatch, error)

    with pytest.raises(GymratError) as exc_info:
        resolve_target(_DATED_REF, repo)

    assert exc_info.value.__cause__ is error
