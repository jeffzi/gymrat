"""Git orchestration for a session's branch and worktrees.

A session edits on its own ``gymrat/<id>`` branch inside an *experiment*
worktree and measures against a *baseline* worktree detached at the commit the
session pinned. This module owns the git plumbing that creates, resumes, and
tears those down; it holds no session records and reads no JSON.
"""

import shutil
import subprocess
import tempfile
from collections.abc import Collection
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from gymrat.errors import GymratError
from gymrat.git import run_git, run_git_step, try_git
from gymrat.session.paths import (
    SESSION_DIR_NAME,
    baseline_worktree_dir,
    experiment_worktree_dir,
    git_common_dir,
)
from gymrat.signals import (
    deferring_termination_signals,
    install_termination_cleanup,
    write_on_exit,
)
from gymrat.utils import SHORT_SHA_LENGTH, WarnSink, os_error_reason, warn_to_stderr

# create_workspace names every session branch ``<prefix><session_id>``, so
# changing this renames the branch of every new session.
BRANCH_PREFIX = "gymrat/"

# Hint repeated by every git step whose failure leaves the worktree worth
# inspecting as-is.
INSPECT_STATUS_HINT = "Inspect what is standing there with: git status"


# Every session-log record's model config, the header's sub-objects below
# included: a key the reader does not know is refused, never dropped.
RECORD_CONFIG = ConfigDict(
    strict=True,
    extra="forbid",
    frozen=True,
    validate_by_name=True,
    serialize_by_alias=True,
)


class BaselineRef(BaseModel):
    """A git ref together with the commit it resolved to when the session started."""

    model_config = RECORD_CONFIG

    ref: Annotated[str, Field(description="Git ref name the baseline was taken from.")]
    sha: Annotated[str, Field(description="Commit SHA the ref resolved to at session start.")]


class Worktrees(BaseModel):
    """The two worktree directories a session runs in."""

    model_config = RECORD_CONFIG

    experiment: Annotated[str, Field(description="Path to the experiment worktree.")]
    baseline: Annotated[str, Field(description="Path to the baseline worktree.")]


@dataclass(frozen=True, slots=True)
class WorkspaceResult:
    """A session's git state: the branch it edits on and its worktrees."""

    branch: str
    worktrees: Worktrees


# ---------------------------------------------------------------------------
# Workspace lifecycle
# ---------------------------------------------------------------------------


def create_workspace(
    root: str, session_id: str, baseline: BaselineRef, *, warn: WarnSink = warn_to_stderr
) -> WorkspaceResult:
    """Create the branch and both worktrees a session runs in.

    The experiment worktree is checked out *on* ``gymrat/<session_id>`` so edits
    and commits land on the session's own branch; the baseline worktree is
    detached at ``baseline.sha`` so it keeps measuring the same commit no matter
    what the ref it came from does afterwards.

    Either all of the branch and both worktrees exist afterwards, or nothing this
    call made does: a worktree git refuses takes the branch and whatever this
    attempt had already checked out down with it, so a retry starts from the
    state it found instead of tripping over its own leftovers. A worktree
    directory that was already standing survives — see :func:`unwind_workspace`.
    Each leftover the unwind cannot take back is warned about; the git step that
    broke the attempt is still the error raised.

    A termination signal that lands while the branch is being created or the
    worktrees checked out unwinds the same way before the process exits with
    ``128 + signal_number``; the leftovers it cannot take back are written to
    stderr on the way out.

    Args:
        root: Repository root to create the branch and worktrees in.
        session_id: Unique session identifier used to name the branch.
        baseline: The ref and commit sha to detach the baseline worktree at.
        warn: Where a stale worktree entry git would not prune, and each
            leftover the unwind cannot take back, are reported.

    Returns:
        The branch name and worktree paths.

    Raises:
        GymratError: When ``root`` is not a git repository, or when git refuses
            to create the branch or either worktree.
    """
    branch = f"{BRANCH_PREFIX}{session_id}"

    ensure_git_exclude(root)
    _prune_stale_worktrees(root, warn)

    experiment, baseline_dir = _session_worktrees(root)
    # Read before the first add, so the unwind can tell a directory this attempt
    # checked out from one that was already there.
    standing = [d for d in (experiment, baseline_dir) if Path(d).is_dir()]

    workspace = WorkspaceResult(
        branch=branch, worktrees=Worktrees(experiment=experiment, baseline=baseline_dir)
    )
    # The signal handler exits without unwinding the stack, so the except below
    # never sees a signal: the handler has to take the leftovers back itself.
    # A signal that lands during `git branch` is held until this block exits, so
    # it replays with the cleanup registered when the branch exists, and with
    # none when git refused it: a branch this call did not create is never deleted.
    with deferring_termination_signals():
        run_git_step(
            ["branch", branch, baseline.sha],
            root,
            f"Cannot create the session branch '{branch}'",
            f"A crashed session may have left it behind. Delete it with: git branch -D {branch}",
        )
        uninstall = install_termination_cleanup(
            partial(_unwind_on_signal, root, workspace, standing)
        )
    try:
        _add_experiment_worktree(root, branch)
        _add_baseline_worktree(root, baseline.sha)
    except GymratError:
        for warning in unwind_workspace(root, workspace, standing):
            warn(warning)
        raise
    finally:
        uninstall()

    return workspace


def _unwind_on_signal(root: str, workspace: WorkspaceResult, standing: Collection[str]) -> None:
    for warning in unwind_workspace(root, workspace, standing):
        write_on_exit(f"{warning}\n")


def ensure_git_exclude(root: str) -> None:
    """Keep git from reporting the session directory as untracked.

    The line goes in ``.git/info/exclude`` rather than ``.gitignore`` because it
    is this checkout's business, not the project's: nothing gymrat writes should
    show up in a commit the agent under test prepares.

    The file is read and appended as bytes: git gives it no encoding, so
    whatever it already holds stays byte-for-byte as it was.

    Args:
        root: Repository root whose git exclude file gets the session
            directory line.

    Raises:
        GymratError: When ``root`` is not a git repository, or when the exclude
            file exists but cannot be read.
    """
    exclude_file = Path(git_common_dir(root)) / "info" / "exclude"
    line = f"{SESSION_DIR_NAME}/".encode()
    try:
        existing = exclude_file.read_bytes()
    except FileNotFoundError:
        existing = b""
    except OSError as error:
        message = f"Cannot read the git exclude file {exclude_file}: {os_error_reason(error)}"
        hint = "Make it a readable file, or remove it, then run the command again."
        raise GymratError(message, hint=hint) from error

    if any(entry.strip() == line for entry in existing.split(b"\n")):
        return

    exclude_file.parent.mkdir(parents=True, exist_ok=True)
    separator = b"" if existing == b"" or existing.endswith(b"\n") else b"\n"
    with exclude_file.open("ab") as handle:
        handle.write(separator + line + b"\n")


def recreate_workspace(
    root: str, branch: str, baseline_sha: str, *, warn: WarnSink = warn_to_stderr
) -> None:
    """Put back whichever of a session's worktrees is no longer on disk.

    Resuming has to survive a worktree the user deleted, so this is a no-op when
    both are present — an experiment worktree carrying uncommitted work is never
    re-checked-out.

    Args:
        root: Repository root the worktrees live under.
        branch: The session's branch name to reattach the experiment
            worktree to.
        baseline_sha: The commit sha to reattach the baseline worktree to.
        warn: Where a stale worktree entry git would not prune is reported.

    Raises:
        GymratError: When git refuses to add a worktree.
    """
    experiment, baseline = _session_worktrees(root)
    needs_experiment = not Path(experiment).is_dir()
    needs_baseline = not Path(baseline).is_dir()

    if not needs_experiment and not needs_baseline:
        return

    _prune_stale_worktrees(root, warn)

    if needs_experiment:
        _add_experiment_worktree(root, branch)
    if needs_baseline:
        _add_baseline_worktree(root, baseline_sha)


def missing_commit_hint(sha: str) -> str:
    """The hint for a git step that failed on a commit the repository may not have.

    Args:
        sha: The commit the step was given.

    Returns:
        The hint naming the command that checks for the commit.
    """
    return f"Check that {sha} is a commit this repository has: git cat-file -t {sha}"


def _session_worktrees(root: str) -> tuple[str, str]:
    """The session's ``(experiment, baseline)`` worktree directories under ``root``."""
    return experiment_worktree_dir(root), baseline_worktree_dir(root)


# What git answers when asked to remove a path it never registered as a worktree.
# The prune runs on every new session, so this refusal is the usual case, not a failure.
_NOT_A_WORKTREE = "is not a working tree"


def _prune_stale_worktrees(root: str, warn: WarnSink) -> None:
    """Remove the session's own worktree entries whose directories are gone.

    Only the session's experiment and baseline paths are touched; a user's
    temporarily-absent worktree stays registered. Best-effort: an entry git
    refuses to drop is warned about, and the checkout that follows reports
    what it blocks.

    Args:
        root: The repository root.
        warn: Where an entry git refuses to drop is reported, with git's error.
    """
    for directory in _session_worktrees(root):
        if Path(directory).is_dir():
            continue
        error = try_git(["worktree", "remove", "--force", directory], root)
        if error is not None and _NOT_A_WORKTREE not in error:
            warn(
                f"warning: could not prune the stale worktree entry at {directory}: {error}\n"
                "  inspect it with: git worktree list"
            )


def _add_experiment_worktree(root: str, branch: str) -> None:
    directory = experiment_worktree_dir(root)
    run_git_step(
        ["worktree", "add", directory, branch],
        root,
        f"Cannot create the experiment worktree at {directory}",
        f"Check whether {branch} is already checked out elsewhere: git worktree list",
        allow_interrupt=True,
    )


def _add_baseline_worktree(root: str, sha: str) -> None:
    directory = baseline_worktree_dir(root)
    run_git_step(
        ["worktree", "add", "--detach", directory, sha],
        root,
        f"Cannot create the baseline worktree at {directory}",
        missing_commit_hint(sha),
        allow_interrupt=True,
    )


def unwind_workspace(
    root: str, workspace: WorkspaceResult, standing: Collection[str] = ()
) -> list[str]:
    """Take back the branch and worktrees a failed attempt had made.

    A standing directory is what a session whose log was lost leaves behind, so it
    stays, uncommitted work and all, and is never warned about. The error the
    caller is about to raise names the path, which is the only notice the user
    gets that something is in the way.

    The worktrees go before the branch: git refuses to delete a branch one of
    them still has checked out. Every step is best-effort — the caller is about
    to surface what broke the session, and a cleanup that cannot finish must not
    speak in its place, so each leftover comes back as a warning instead.

    Args:
        root: The repository root.
        workspace: The branch and worktrees the attempt was building.
        standing: The worktree directories that existed before the attempt began.

    Returns:
        One warning per worktree or branch git left behind, each naming the
        command that removes it by hand; empty when everything went.
    """
    worktrees = workspace.worktrees
    warnings = [
        warning
        for directory in (worktrees.experiment, worktrees.baseline)
        if directory not in standing and (warning := _remove_worktree(root, directory)) is not None
    ]
    error = try_git(["branch", "-D", workspace.branch], root)
    if error is not None:
        warnings.append(
            f"warning: could not delete the session branch '{workspace.branch}': {error}\n"
            f"  delete it by hand with: git branch -D {workspace.branch}"
        )
    return warnings


# ---------------------------------------------------------------------------
# Experiment tree
# ---------------------------------------------------------------------------


def commit_workspace(experiment_dir: str, message: str) -> str:
    """Commit everything standing in the experiment worktree, and report the commit.

    Staging is ``add -A`` so the commit holds what the agent produced whether it
    tracked its new files or not — the worktree belongs to the session, and a
    keep that left half an edit behind would put the next iteration's baseline
    out of step with the code that earned it.

    Args:
        experiment_dir: Path to the experiment worktree to stage and commit.
        message: The commit message.

    Returns:
        The full SHA of the newly created commit.

    Raises:
        GymratError: When git refuses to stage or to commit — a worktree with
            nothing to commit included — or to read the HEAD afterwards.
    """
    run_git_step(
        ["add", "-A"],
        experiment_dir,
        f"Cannot stage the experiment worktree at {experiment_dir}",
        INSPECT_STATUS_HINT,
        allow_interrupt=True,
    )
    run_git_step(
        ["commit", "-m", message],
        experiment_dir,
        f"Cannot commit the experiment worktree at {experiment_dir}",
        INSPECT_STATUS_HINT,
        allow_interrupt=True,
    )
    return worktree_head(experiment_dir)


def revert_workspace(experiment_dir: str, *, target: str) -> None:
    """Reset the experiment worktree to ``target`` and drop untracked files.

    Destructive by contract, and safe because the directory is one gymrat owns:
    the reset covers tracked edits — staged or not — and moves the branch when
    ``target`` names a commit behind HEAD, and the clean covers the files the
    agent added, which a reset alone would leave behind to be picked up by the
    next keep.

    Args:
        experiment_dir: Path to the experiment worktree to reset and clean.
        target: Commit to reset to.

    Raises:
        GymratError: When git refuses to reset or to clean.
    """
    run_git_step(
        ["reset", "--hard", target],
        experiment_dir,
        f"Cannot revert the experiment worktree at {experiment_dir}",
        INSPECT_STATUS_HINT,
        allow_interrupt=True,
    )
    run_git_step(
        ["clean", "-fd"],
        experiment_dir,
        f"Cannot remove the untracked files in {experiment_dir}",
        "Inspect what is standing there with: git status --ignored",
        allow_interrupt=True,
    )


# ---------------------------------------------------------------------------
# Worktree queries
# ---------------------------------------------------------------------------


def worktree_fingerprint(directory: str) -> str | None:
    """A tree hash identifying the exact content of a worktree.

    Stages everything into a disposable copy of the worktree's index and runs
    ``git write-tree`` against it, so the real index is never touched: a
    partially staged worktree has byte-identical staged files before and after.

    Args:
        directory: The worktree to fingerprint.

    Returns:
        A hex tree-hash string covering the content and mode of every
        non-ignored file, exactly as ``git write-tree`` sees them: changes
        to ignored files never move the hash, and a mode-only change moves
        it without any content change. ``None`` when the underlying git
        invocation fails (missing repo, bad permissions, …).
    """
    try:
        real_index = run_git(
            ["rev-parse", "--git-path", "index"], directory, allow_interrupt=True
        ).strip()
        # Resolve relative paths git may print against the worktree root.
        real_index_path = Path(directory, real_index)

        with tempfile.TemporaryDirectory(
            prefix="gymrat-idx-", ignore_cleanup_errors=True
        ) as tmp_dir:
            tmp_index = str(Path(tmp_dir) / "index")
            shutil.copy2(real_index_path, tmp_index)

            env = {"GIT_INDEX_FILE": tmp_index}
            run_git(["add", "-A"], directory, env=env, allow_interrupt=True)
            return run_git(["write-tree"], directory, env=env, allow_interrupt=True).strip()
    except (subprocess.SubprocessError, OSError):
        return None


def worktree_head(directory: str) -> str:
    """The commit ``directory`` currently has checked out, as a full hex SHA.

    Args:
        directory: The worktree whose HEAD to read.

    Returns:
        The full hex SHA of HEAD.

    Raises:
        GymratError: When git refuses to read the HEAD.
    """
    return run_git_step(
        ["rev-parse", "HEAD"],
        directory,
        f"Cannot read the HEAD of the worktree at {directory}",
        "Inspect what is standing there with: git log -1",
        allow_interrupt=True,
    ).strip()


def dirty_file_count(directory: str) -> int:
    """Count the working-tree entries git reports, expanding untracked directories.

    ``--untracked-files=all`` lists each file inside an untracked directory
    rather than the directory alone, so a new folder of three files counts as
    three.  A worktree the user deleted carries no uncommitted work anyone can
    still act on, and refusing to finalize over a directory that cannot be
    inspected would strand the session.

    Args:
        directory: The worktree to count dirty entries in.

    Returns:
        The number of dirty entries, or 0 when the directory is absent.

    Raises:
        GymratError: When git refuses to report the worktree's status.
    """
    if not Path(directory).is_dir():
        return 0
    return len(
        _git_lines(
            ["status", "--porcelain", "--untracked-files=all"],
            directory,
            f"Cannot read the status of the worktree at {directory}",
            INSPECT_STATUS_HINT,
        )
    )


def changed_file_count(directory: str, target: str) -> int:
    """Count every file in ``directory`` that differs from what ``target`` has.

    This includes tracked files whose content changed between ``target`` and
    the current working tree (committed or not) and untracked files that exist
    in the working tree but not in ``target``.

    Args:
        directory: The worktree to compare against ``target``.
        target: The git ref or commit to diff against.

    Returns:
        The number of changed or untracked files, or 0 when the directory is
        absent.

    Raises:
        GymratError: When git refuses to diff the worktree or to list its
            untracked files.
    """
    if not Path(directory).is_dir():
        return 0

    tracked = _git_lines(
        ["diff", "--name-only", target],
        directory,
        f"Cannot diff the worktree at {directory} against {target[:SHORT_SHA_LENGTH]}",
        INSPECT_STATUS_HINT,
    )

    untracked = _git_lines(
        ["ls-files", "--others", "--exclude-standard"],
        directory,
        f"Cannot list untracked files in {directory}",
        INSPECT_STATUS_HINT,
    )

    return len(set(tracked) | set(untracked))


def _git_lines(args: list[str], cwd: str, message: str, hint: str) -> list[str]:
    """Run a git step and split its stdout into non-empty lines."""
    output = run_git_step(args, cwd, message, hint, allow_interrupt=True).strip()
    return output.split("\n") if output else []


# ---------------------------------------------------------------------------
# Baseline advance and worktree removal
# ---------------------------------------------------------------------------


def advance_baseline(baseline_dir: str, sha: str) -> None:
    """Move the baseline worktree onto ``sha``, detached as it was created.

    Detached is not incidental: ``sha`` is a commit on the session branch, which
    the experiment worktree has checked out, and git refuses to check the same
    branch out twice.

    Args:
        baseline_dir: Path to the baseline worktree to move.
        sha: The commit to detach the baseline worktree at.

    Raises:
        GymratError: When git refuses the checkout.
    """
    run_git_step(
        ["checkout", "--detach", sha],
        baseline_dir,
        f"Cannot move the baseline worktree at {baseline_dir} to {sha}",
        missing_commit_hint(sha),
    )


def remove_worktrees(root: str, worktrees: Worktrees) -> list[str]:
    """Take both of a session's worktrees off disk and out of git's bookkeeping.

    Each worktree is named by path rather than swept for, because git clears the
    entry of a directory that vanished behind its back when it is asked for that
    path — which leaves a worktree of the user's own that is only temporarily
    absent registered. A refusal over a directory that is already gone stays
    quiet: nothing is standing there for the user to clear by hand.

    Removal failures are returned instead of raised because this runs after the
    finalize record is written — the session is closed either way, and the
    caller's job is to tell the user which directory to clear by hand.

    Args:
        root: Repository root the worktrees belong to.
        worktrees: The experiment and baseline worktree paths to remove.

    Returns:
        One warning per worktree git left standing, empty when both went.
    """
    return [
        warning
        for directory in (worktrees.experiment, worktrees.baseline)
        if (warning := _remove_worktree(root, directory)) is not None
    ]


def _remove_worktree(root: str, directory: str) -> str | None:
    """Force-remove one worktree, returning the warning when git leaves it standing."""
    error = try_git(["worktree", "remove", "--force", directory], root)
    if error is None or not Path(directory).is_dir():
        return None
    return (
        f"warning: could not remove the worktree at {directory}: {error}\n"
        f"  remove it by hand with: git worktree remove --force {directory}"
    )
