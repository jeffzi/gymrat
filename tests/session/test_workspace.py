"""Behavioral tests for the session git-workspace orchestration.

Every test runs real git against a throwaway repository from the shared
``create_scratch_repo`` factory, so the suite is order-independent and safe
under ``pytest-xdist`` / ``pytest-randomly``. No git call is mocked: the module
under test is pure git orchestration, and only real worktrees reveal the
pruning, unwind, and detachment behavior these tests pin.
"""

import shutil
import signal
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from gymrat.errors import GymratError
from gymrat.session.paths import baseline_worktree_dir, experiment_worktree_dir
from gymrat.session.workspace import (
    BaselineRef,
    WorkspaceResult,
    advance_baseline,
    changed_file_count,
    commit_workspace,
    create_workspace,
    dirty_file_count,
    ensure_git_exclude,
    recreate_workspace,
    remove_worktrees,
    revert_workspace,
    unwind_workspace,
    worktree_fingerprint,
    worktree_head,
)
from tests._git import (
    checked_out_ref,
    commit_all,
    git_exclude_path,
    head_of,
    install_git_hook,
    kill_git_during_worktree_add,
    list_worktree_dirs,
    refuse_session_branch_deletion,
    register_absent_worktree,
    session_branches,
)
from tests._git import run_git as _git
from tests._mode_bits import needs_mode_bits
from tests._platform import needs_posix_kill, needs_posix_signals
from tests.cli._signalled_cli import SETTLE_TIMEOUT_S, spawned_gymrat
from tests.session.records._fixtures import (
    SESSION_ID,
    worktrees_at,
)

BRANCH = f"gymrat/{SESSION_ID}"
BASELINE_REF = "main"

# The id the session after SESSION_ID opens on, for a workspace built over an
# earlier one's leftovers.
NEXT_SESSION_ID = "20260808-152045-b7c1"


def _edit_worktree(worktree: str, edit: str | None) -> None:
    """Write agent-edit content to ``edit`` in ``worktree``, or leave it clean when ``None``."""
    if edit is not None:
        (Path(worktree) / edit).write_text("# edited by the agent\n", encoding="utf-8")


@pytest.fixture
def baseline(repo_head: str) -> BaselineRef:
    """A ``BaselineRef`` pointing at the scratch repo's initial commit on ``main``."""
    return BaselineRef(ref=BASELINE_REF, sha=repo_head)


# The directory a hooked checkout leaves in a worktree, closed to deletion.
PINNED_DIR = "pinned"


# ---------------------------------------------------------------------------
# create_workspace
# ---------------------------------------------------------------------------


def test_create_workspace_when_no_session_workspace_does_build_the_session_workspace(
    repo: str, repo_head: str, baseline: BaselineRef
):
    result = create_workspace(repo, SESSION_ID, baseline)

    exp = experiment_worktree_dir(repo)
    bl = baseline_worktree_dir(repo)
    assert checked_out_ref(exp) == BRANCH
    assert head_of(bl) == repo_head
    assert result == WorkspaceResult(branch=BRANCH, worktrees=worktrees_at(repo))


def test_create_workspace_when_branch_already_exists_does_raise_naming_the_branch(
    repo: str, baseline: BaselineRef
):
    create_workspace(repo, SESSION_ID, baseline)

    with pytest.raises(GymratError) as excinfo:
        create_workspace(repo, SESSION_ID, baseline)

    assert BRANCH in (excinfo.value.hint or "")


@needs_posix_kill
def test_create_workspace_when_worktree_add_dies_does_raise_naming_that_step_leaving_nothing_behind(
    repo: str,
    baseline: BaselineRef,
):
    # Installed after the scratch repo's own commit so only the worktree
    # checkouts under test die.
    kill_git_during_worktree_add(repo)

    with pytest.raises(GymratError) as excinfo:
        create_workspace(repo, SESSION_ID, baseline)

    # The unwind's own git steps never speak for it.
    assert experiment_worktree_dir(repo) in str(excinfo.value)
    assert session_branches(repo) == []
    assert list_worktree_dirs(repo, include_main=False) == []


@needs_posix_kill
def test_create_workspace_when_unwind_cannot_delete_the_branch_does_warn_naming_the_branch(
    repo: str, baseline: BaselineRef, capsys: pytest.CaptureFixture[str]
):
    kill_git_during_worktree_add(repo)
    refuse_session_branch_deletion(repo)

    with pytest.raises(GymratError):
        create_workspace(repo, SESSION_ID, baseline)

    assert BRANCH in capsys.readouterr().err


def test_create_workspace_when_registry_entries_are_stale_does_check_out_over_its_own_entries_only(
    repo: str, baseline: BaselineRef
):
    create_workspace(repo, SESSION_ID, baseline)
    shutil.rmtree(experiment_worktree_dir(repo))
    shutil.rmtree(baseline_worktree_dir(repo))
    absent = register_absent_worktree(repo)

    create_workspace(repo, NEXT_SESSION_ID, baseline)

    assert absent in list_worktree_dirs(repo, include_main=False)


def _no_earlier_workspace(_repo: str) -> None:
    """Leave the session worktree paths never registered with git."""


def _stale_earlier_workspace(repo: str) -> None:
    """Leave an earlier session's worktree entries registered with their directories gone."""
    create_workspace(repo, SESSION_ID, BaselineRef(ref=BASELINE_REF, sha=head_of(repo)))
    shutil.rmtree(experiment_worktree_dir(repo))
    shutil.rmtree(baseline_worktree_dir(repo))


@pytest.mark.parametrize(
    "arrange",
    [
        pytest.param(_no_earlier_workspace, id="never-registered"),
        pytest.param(_stale_earlier_workspace, id="stale-entries-pruned"),
    ],
)
def test_create_workspace_when_prune_has_nothing_to_refuse_does_warn_nothing(
    repo: str, baseline: BaselineRef, arrange: Callable[[str], None]
):
    arrange(repo)
    warnings: list[str] = []

    create_workspace(repo, NEXT_SESSION_ID, baseline, warn=warnings.append)

    assert warnings == []


def test_create_workspace_when_pruning_a_stale_worktree_fails_does_warn_with_gits_error(
    repo: str, baseline: BaselineRef
):
    create_workspace(repo, SESSION_ID, baseline)
    experiment = experiment_worktree_dir(repo)
    # git refuses a single --force on a locked worktree, and echoes the lock reason.
    _git(["worktree", "lock", "--reason", "banana", experiment], repo)
    shutil.rmtree(experiment)
    warnings: list[str] = []

    with pytest.raises(GymratError):
        create_workspace(repo, NEXT_SESSION_ID, baseline, warn=warnings.append)

    assert any("banana" in warning for warning in warnings), warnings


def test_create_workspace_when_earlier_worktree_still_on_disk_does_refuse_naming_the_path_with_its_work_intact(
    repo: str, baseline: BaselineRef
):
    # The earlier session's log is gone, so nothing told this run the workspace
    # was already there; its worktree still holds uncommitted work.
    create_workspace(repo, SESSION_ID, baseline)
    stranded = Path(experiment_worktree_dir(repo)) / "README.md"
    stranded.write_text("# work from the earlier session\n", encoding="utf-8")

    with pytest.raises(GymratError):
        create_workspace(repo, NEXT_SESSION_ID, baseline)

    assert stranded.read_text(encoding="utf-8") == "# work from the earlier session\n"


# ---------------------------------------------------------------------------
# create_workspace interrupted by a signal
# ---------------------------------------------------------------------------


def _run_start_in_own_process_group(repo: str) -> tuple[int, str]:
    """Run ``start`` in a new session and wait for it to exit.

    The new session keeps a group-wide signal sent by a git hook from reaching the
    test runner.

    Args:
        repo: The scratch repository the session starts in.

    Returns:
        The exit code of ``start`` and what it wrote to stderr.
    """
    with spawned_gymrat(
        ["start", "--baseline", BASELINE_REF, "--bench", "true"], repo, start_new_session=True
    ) as proc:
        _, stderr = proc.communicate(timeout=SETTLE_TIMEOUT_S)
    return proc.returncode, stderr


def _start_signalled_mid_checkout(repo: str, signal_number: int) -> tuple[int, str]:
    """Run ``start`` in its own process group and signal the whole group once a worktree is on disk.

    The post-checkout hook sends the signal the way a Ctrl-C at the terminal
    reaches every process in the foreground group: gymrat, the ``git worktree
    add`` it is waiting on, and the hook itself.

    Args:
        repo: The scratch repository the session starts in.
        signal_number: The signal the hook sends.

    Returns:
        The exit code of ``start`` and what it wrote to stderr.
    """
    install_git_hook(repo, "post-checkout", f"kill -{signal_number} 0\n")
    return _run_start_in_own_process_group(repo)


@needs_posix_signals
@pytest.mark.parametrize(
    "signal_number",
    [signal.SIGINT, signal.SIGTERM],
    ids=lambda number: signal.Signals(number).name,
)
def test_create_workspace_when_signal_arrives_mid_checkout_does_exit_128_plus_the_signal_leaving_nothing_behind(
    repo: str, signal_number: int
):
    code, stderr = _start_signalled_mid_checkout(repo, signal_number)

    assert code == 128 + signal_number, stderr
    assert session_branches(repo) == []
    assert list_worktree_dirs(repo, include_main=False) == []


@needs_posix_signals
def test_create_workspace_when_signalled_unwind_cannot_delete_the_branch_does_still_exit_128_plus_the_signal_naming_the_branch(
    repo: str,
):
    refuse_session_branch_deletion(repo)

    code, stderr = _start_signalled_mid_checkout(repo, signal.SIGTERM)

    assert code == 128 + signal.SIGTERM, stderr
    assert session_branches(repo)[0] in stderr


def _start_signalled_once_branch_created(repo: str, signal_number: int) -> tuple[int, str]:
    """Run ``start`` in its own process group and signal the whole group once the session branch exists.

    The reference-transaction hook fires inside ``git branch`` after the new
    ``gymrat/…`` ref is committed, and only for its creation (an all-zero old
    value), so the unwind's own delete of that branch runs undisturbed.

    Args:
        repo: The scratch repository the session starts in.
        signal_number: The signal the hook sends.

    Returns:
        The exit code of ``start`` and what it wrote to stderr.
    """
    install_git_hook(
        repo,
        "reference-transaction",
        '[ "$1" = committed ] || exit 0\n'
        "while read -r old _new ref; do\n"
        '    if [ "${ref#refs/heads/gymrat/}" != "$ref" ] && [ -z "$(printf %s "$old" | tr -d 0)" ]; then\n'
        f"        kill -{signal_number} 0\n"
        "    fi\n"
        "done\n"
        "exit 0\n",
    )
    return _run_start_in_own_process_group(repo)


@needs_posix_signals
@pytest.mark.parametrize(
    "signal_number",
    [signal.SIGINT, signal.SIGTERM],
    ids=lambda number: signal.Signals(number).name,
)
def test_create_workspace_when_signal_arrives_mid_branch_creation_does_exit_128_plus_the_signal_leaving_no_branch(
    repo: str, signal_number: int
):
    code, stderr = _start_signalled_once_branch_created(repo, signal_number)

    assert code == 128 + signal_number, stderr
    assert session_branches(repo) == []


# ---------------------------------------------------------------------------
# unwind_workspace
# ---------------------------------------------------------------------------


@pytest.fixture
def pin_worktree() -> Iterator[Callable[[str], None]]:
    """Leave a directory nothing can empty in each worktree handed to it, opened again at teardown."""
    pinned: list[Path] = []

    def pin(worktree: str) -> None:
        directory = Path(worktree) / PINNED_DIR
        directory.mkdir()
        (directory / "file").write_text("", encoding="utf-8")
        directory.chmod(0o500)
        pinned.append(directory)

    yield pin

    for directory in pinned:
        directory.chmod(0o700)


@needs_mode_bits
def test_unwind_workspace_when_git_cannot_remove_a_worktree_does_warn_naming_it(
    repo: str, baseline: BaselineRef, pin_worktree: Callable[[str], None]
):
    workspace = create_workspace(repo, SESSION_ID, baseline)
    worktree = baseline_worktree_dir(repo)
    pin_worktree(worktree)

    warnings = unwind_workspace(repo, workspace)

    assert len(warnings) == 1, warnings
    assert worktree in warnings[0]


def test_unwind_workspace_when_git_cannot_delete_the_branch_does_warn_once_naming_it(
    repo: str, baseline: BaselineRef
):
    workspace = create_workspace(repo, SESSION_ID, baseline)
    refuse_session_branch_deletion(repo)

    warnings = unwind_workspace(repo, workspace)

    assert len(warnings) == 1, warnings
    assert BRANCH in warnings[0]


# ---------------------------------------------------------------------------
# ensure_git_exclude
# ---------------------------------------------------------------------------


def _seed_exclude(repo: str, content: bytes | None) -> Path:
    """Leave the repo's exclude file holding *content*, or absent when it is ``None``."""
    path = git_exclude_path(repo)
    path.unlink(missing_ok=True)
    if content is not None:
        path.write_bytes(content)
    return path


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(
            b"node_modules/\n.gymrat/\n", b"node_modules/\n.gymrat/\n", id="already-listed"
        ),
        pytest.param(None, b".gymrat/\n", id="file-missing"),
        pytest.param(b"build/\n# \xe9\n", b"build/\n# \xe9\n.gymrat/\n", id="non-utf8-bytes"),
        pytest.param(b"build/", b"build/\n.gymrat/\n", id="last-line-unterminated"),
    ],
)
def test_ensure_git_exclude_when_called_does_list_the_session_dir_once_keeping_other_bytes(
    repo: str, before: bytes | None, after: bytes
):
    path = _seed_exclude(repo, before)

    ensure_git_exclude(repo)

    assert path.read_bytes() == after


def test_ensure_git_exclude_when_file_cannot_be_read_does_raise_naming_the_file(repo: str):
    path = git_exclude_path(repo)
    path.unlink(missing_ok=True)
    path.mkdir()

    with pytest.raises(GymratError) as excinfo:
        ensure_git_exclude(repo)

    cause = excinfo.value.__cause__
    assert isinstance(cause, OSError)
    assert str(path) in str(excinfo.value)
    assert str(cause.strerror) in str(excinfo.value)


# ---------------------------------------------------------------------------
# remove_worktrees
# ---------------------------------------------------------------------------


def _nothing_gone(_repo: str) -> None:
    """Leave both worktrees on disk."""


def _experiment_gone(repo: str) -> None:
    """Delete the experiment worktree's directory, leaving its registration."""
    shutil.rmtree(experiment_worktree_dir(repo))


@pytest.mark.parametrize(
    "arrange",
    [
        pytest.param(_nothing_gone, id="both-on-disk"),
        pytest.param(_experiment_gone, id="one-directory-already-gone"),
    ],
)
def test_remove_worktrees_when_called_does_remove_only_its_own_two_without_warning(
    repo: str, baseline: BaselineRef, arrange: Callable[[str], None]
):
    create_workspace(repo, SESSION_ID, baseline)
    # The user's own worktree, absent only for the moment.
    absent = register_absent_worktree(repo)
    arrange(repo)

    warnings = remove_worktrees(repo, worktrees_at(repo))

    assert warnings == []
    assert list_worktree_dirs(repo, include_main=False) == [absent]


def test_remove_worktrees_when_git_refuses_one_does_still_remove_the_other_with_a_warning(
    repo: str, baseline: BaselineRef
):
    create_workspace(repo, SESSION_ID, baseline)
    # git declines a locked worktree unless --force is passed twice.
    _git(["worktree", "lock", experiment_worktree_dir(repo)], repo)

    warnings = remove_worktrees(repo, worktrees_at(repo))

    assert len(warnings) == 1
    assert experiment_worktree_dir(repo) in warnings[0]
    assert not Path(baseline_worktree_dir(repo)).exists()


# ---------------------------------------------------------------------------
# dirty_file_count
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        pytest.param(None, 0, id="nothing-touched"),
        pytest.param("README.md", 1, id="tracked-file-edited"),
    ],
)
def test_dirty_file_count_when_worktree_edited_does_return_entry_count(
    repo: str, baseline: BaselineRef, edit: str | None, expected: int
):
    create_workspace(repo, SESSION_ID, baseline)
    worktree = experiment_worktree_dir(repo)
    _edit_worktree(worktree, edit)

    count = dirty_file_count(worktree)

    assert count == expected


def test_dirty_file_count_when_directory_missing_does_return_zero(repo: str):
    count = dirty_file_count(experiment_worktree_dir(repo))

    assert count == 0


def test_changed_file_count_when_directory_missing_does_return_zero(repo: str, repo_head: str):
    count = changed_file_count(experiment_worktree_dir(repo), repo_head)

    assert count == 0


# ---------------------------------------------------------------------------
# recreate_workspace
# ---------------------------------------------------------------------------


def test_recreate_workspace_when_experiment_gone_does_put_it_back_on_the_branch(
    repo: str, repo_head: str, baseline: BaselineRef
):
    create_workspace(repo, SESSION_ID, baseline)
    shutil.rmtree(experiment_worktree_dir(repo))

    recreate_workspace(repo, BRANCH, repo_head)

    assert checked_out_ref(experiment_worktree_dir(repo)) == BRANCH


def test_recreate_workspace_when_baseline_gone_does_put_it_back_detached_at_sha(
    repo: str, repo_head: str, baseline: BaselineRef
):
    create_workspace(repo, SESSION_ID, baseline)
    shutil.rmtree(baseline_worktree_dir(repo))

    recreate_workspace(repo, BRANCH, repo_head)

    assert head_of(baseline_worktree_dir(repo)) == repo_head


# ---------------------------------------------------------------------------
# commit_workspace / revert_workspace / worktree_head / advance_baseline
# ---------------------------------------------------------------------------


def test_revert_workspace_when_target_sha_given_does_reset_head_to_that_commit(
    repo: str, baseline: BaselineRef
):
    create_workspace(repo, SESSION_ID, baseline)
    experiment = experiment_worktree_dir(repo)
    original = head_of(experiment)
    commit_all(experiment, "agent step", file="step.txt", content="agent change\n")

    revert_workspace(experiment, target=original)

    assert head_of(experiment) == original


def test_worktree_head_when_directory_is_not_a_repository_does_raise_naming_the_directory(
    tmp_path: Path,
):
    with pytest.raises(GymratError) as excinfo:
        worktree_head(str(tmp_path))

    assert str(tmp_path) in str(excinfo.value)


def test_advance_baseline_when_target_sha_given_does_land_the_baseline_detached_at_it(
    repo: str, baseline: BaselineRef
):
    create_workspace(repo, SESSION_ID, baseline)
    experiment = experiment_worktree_dir(repo)
    (Path(experiment) / "new-file.txt").write_text("advance\n", encoding="utf-8")
    target = commit_workspace(experiment, "advance the branch")
    baseline_dir = baseline_worktree_dir(repo)

    advance_baseline(baseline_dir, target)

    assert head_of(baseline_dir) == target


_UNKNOWN_COMMIT = "0" * 40


def test_advance_baseline_when_commit_unknown_does_raise_naming_the_commit(
    repo: str, baseline: BaselineRef
):
    create_workspace(repo, SESSION_ID, baseline)

    with pytest.raises(GymratError) as excinfo:
        advance_baseline(baseline_worktree_dir(repo), _UNKNOWN_COMMIT)

    assert _UNKNOWN_COMMIT in (excinfo.value.hint or "")


# ---------------------------------------------------------------------------
# worktree_fingerprint
# ---------------------------------------------------------------------------


def test_worktree_fingerprint_when_content_edited_does_hash_apart(repo: str, baseline: BaselineRef):
    create_workspace(repo, SESSION_ID, baseline)
    experiment = Path(experiment_worktree_dir(repo))
    before = worktree_fingerprint(str(experiment))
    (experiment / "README.md").write_text("# changed\n", encoding="utf-8")

    after = worktree_fingerprint(str(experiment))

    assert after is not None
    assert after != before


def test_worktree_fingerprint_when_called_does_leave_index_untouched(
    repo: str, baseline: BaselineRef
):
    create_workspace(repo, SESSION_ID, baseline)
    experiment = experiment_worktree_dir(repo)
    (Path(experiment) / "staged.txt").write_text("staged content\n", encoding="utf-8")
    _git(["add", "staged.txt"], experiment)
    (Path(experiment) / "unstaged.txt").write_text("unstaged content\n", encoding="utf-8")
    index_path = Path(_git(["rev-parse", "--git-path", "index"], experiment))
    index_before = index_path.read_bytes()

    worktree_fingerprint(experiment)

    index_after = index_path.read_bytes()
    assert index_before == index_after


def test_worktree_fingerprint_when_git_fails_does_return_none(tmp_path: Path):
    result = worktree_fingerprint(str(tmp_path))

    assert result is None


def test_worktree_fingerprint_when_scratch_directory_cannot_be_created_does_return_none(
    repo: str, baseline: BaselineRef, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    create_workspace(repo, SESSION_ID, baseline)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "missing"))

    result = worktree_fingerprint(experiment_worktree_dir(repo))

    assert result is None
