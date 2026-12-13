"""Benchmark targets: the two things a run can compare against.

A target names *what* to benchmark. Either the working tree as it stands, or a
committed ref materialized into its own worktree. The class is the
discriminant: ``isinstance`` checks distinguish them, so no separate tag field is
carried.
"""

import stat
from dataclasses import dataclass
from pathlib import Path

from gymrat.errors import GymratError
from gymrat.git import run_git_step
from gymrat.utils import is_invalid_name_error, os_error_reason

# Hint attached to every unresolvable target, naming the two readings gymrat
# accepts for the input.
_RESOLVE_TARGET_HINT = "Pass an existing directory, or a git ref that resolves to a commit."


@dataclass(frozen=True, slots=True)
class InPlaceTarget:
    """The working tree exactly as it is on disk.

    Attributes:
        dir: The directory the benchmark runs in.
    """

    dir: str


@dataclass(frozen=True, slots=True)
class RefTarget:
    """A committed ref, benchmarked from a worktree checked out at its commit.

    Attributes:
        ref: The ref the user named (branch, tag, or revision expression).
        resolved_sha: The commit the ref resolved to when the run began.
    """

    ref: str
    resolved_sha: str


type Target = InPlaceTarget | RefTarget
"""Either the working tree in place or a committed ref in its own worktree."""


def _try_resolve_directory(target_input: str) -> InPlaceTarget | None:
    """Attempt directory resolution before the input is tried as a ref.

    A symlink loop or an unsearchable parent says nothing about whether the
    input is a ref, so it is reported rather than silently retried as one.

    Args:
        target_input: The target as the user typed it.

    Returns:
        An :class:`InPlaceTarget` when the input names an existing directory,
        ``None`` otherwise so the caller falls through to ref resolution.

    Raises:
        GymratError: When the probe fails for a reason other than an absent
            path or a name Windows forbids.
    """
    path = Path(target_input)
    try:
        stats = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        # NotADirectoryError is a ref name carrying a slash that resolves
        # underneath one of its own components (``fix/typo`` with a file named
        # ``fix`` present). Like a missing path, it leaves ref resolution as the
        # input's only remaining reading; any other error is reported instead.
        return None
    except OSError as error:
        # A revision such as ``main@{12:00}`` holds a character Windows forbids
        # in file names, so no directory can carry that name.
        if is_invalid_name_error(error):
            return None
        # The reason alone: the error names the path as ``Path`` respells it, so
        # ``./loop`` would be quoted a second time as ``loop``.
        message = f"Cannot resolve target '{target_input}': {os_error_reason(error)}"
        raise GymratError(message, hint=_RESOLVE_TARGET_HINT) from error

    if not stat.S_ISDIR(stats.st_mode):
        return None
    # realpath collapses symlinks so a symlinked target and its destination
    # compare as the same place.
    return InPlaceTarget(dir=str(path.resolve()))


def resolve_target(target_input: str, repo_dir: str) -> Target:
    """Interpret a user-supplied target as either a directory or a git ref.

    An existing directory wins over a git ref of the same name, so a branch
    named after a sibling directory resolves to the directory.

    Args:
        target_input: The directory path or git ref the user named.
        repo_dir: The repository ref resolution runs against.

    Returns:
        An :class:`InPlaceTarget` for an existing directory, otherwise a
        :class:`RefTarget` for a ref git can verify.

    Raises:
        GymratError: When the input is neither an existing directory nor a ref
            git can verify, when git reads it as a negated revision such as
            ``^HEAD``, when git cannot be started, and when the directory probe
            itself fails.
    """
    directory = _try_resolve_directory(target_input)
    if directory is not None:
        return directory

    # ``^{commit}`` peels the ref, so a tag resolves to the commit it points at, a
    # tree or blob sha fails instead of yielding a sha no worktree can check out,
    # and an abbreviated sha shared with other objects still names the commit. A
    # ``:/text`` search finds only commits and runs to the end of the argument, so
    # the suffix would become part of the searched text.
    is_message_search = target_input.startswith(":/")
    revision = target_input if is_message_search else f"{target_input}^{{commit}}"
    # ``--end-of-options`` stops a leading-dash input being parsed as a git option.
    resolved_sha = run_git_step(
        ["rev-parse", "--verify", "--end-of-options", revision],
        repo_dir,
        f"Cannot resolve target '{target_input}'",
        _RESOLVE_TARGET_HINT,
        allow_interrupt=True,
    ).strip()
    # ``--verify`` accepts a negated revision and prints ``^<sha>``. The output is
    # tested, not the input, so git alone decides what a caret in the input means.
    if resolved_sha.startswith("^"):
        message = f"Cannot resolve target '{target_input}': a negated revision names no commit"
        raise GymratError(message, hint=_RESOLVE_TARGET_HINT)

    return RefTarget(ref=target_input, resolved_sha=resolved_sha)
