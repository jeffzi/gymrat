"""Sync uncommitted changes from the main working tree to the experiment worktree.

The sync copies tracked modifications and untracked files from the repository's
main working tree into the experiment worktree, excluding the ``.gymrat/``
session directory. When the experiment worktree already has uncommitted changes
that would be overwritten, the sync refuses — no partial application.
"""

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    from collections.abc import Iterator

from gymrat.errors import GymratError
from gymrat.git import run_git_step
from gymrat.session.paths import SESSION_DIR_NAME
from gymrat.session.store import require_open_session
from gymrat.utils import pluralize

# ``git status -z`` prefixes each entry with two status characters and a space
# (``XY<space>``), then the NUL-delimited path. Rename/copy entries carry a
# second NUL-delimited field: ``XY<space>new\0old\0``. The code sits in X for a
# staged rename and in Y for a working-tree rename whose new path is marked
# intent-to-add, so both columns are checked.
_STATUS_PREFIX_LEN = 3

# Status codes that carry a second path field (the original name). Only a
# rename removes that original: a copy leaves it in place.
_RENAME_COPY_CODES = frozenset("RC")
_RENAME_CODE = "R"


def _raise_file_vs_dir_error(name: str) -> NoReturn:
    """Shared by every sync failure site so the message wording and submodule hint stay alike."""
    msg = f"Cannot sync '{name}': expected a file but found a directory"
    raise GymratError(msg, hint="If this is a submodule, commit or remove it before syncing.")


@dataclass(frozen=True, slots=True)
class SyncResult:
    """Outcome of syncing changes from the main tree to the experiment worktree.

    Attributes:
        files: Each synced main-tree path, sorted.
    """

    files: tuple[str, ...]

    @property
    def report(self) -> str:
        """The human-readable summary: the synced paths under a count, or that nothing synced."""
        if not self.files:
            return "nothing to sync"
        header = f"Synced {pluralize(len(self.files), 'file')} to experiment worktree:"
        return "\n".join([header, *(f"  {path}" for path in self.files)])


@dataclass(frozen=True, slots=True)
class _DirtyEntry:
    """A single dirty-file entry parsed from ``git status -z``.

    Attributes:
        path: The dirty path in the worktree.
        renamed_from: The path a rename moved ``path`` from, which the sync
            removes; ``None`` for every other entry, copies included.
    """

    path: str
    renamed_from: str | None


def _dirty_entries(directory: str, error_message: str, hint: str) -> list[_DirtyEntry]:
    """Parse ``git status -z`` into structured entries.

    NUL-delimited output avoids the C-quoting that ``--porcelain`` applies to
    non-ASCII and whitespace-containing paths, so every path is the literal
    filesystem name.

    Args:
        directory: The worktree to run ``git status`` in.
        error_message: What the error says failed when git cannot read the status.
        hint: What the error tells the user to do then.

    Returns:
        The list of dirty entries parsed from git status output.

    Raises:
        GymratError: When git cannot read the status of ``directory``.
    """
    raw = run_git_step(
        ["status", "-z", "--untracked-files=all"],
        directory,
        error_message,
        hint,
        allow_interrupt=True,
    )
    entries: list[_DirtyEntry] = []
    fields: Iterator[str] = iter(raw.split("\0"))
    for field in fields:
        if len(field) < _STATUS_PREFIX_LEN:
            continue
        codes = set(field[: _STATUS_PREFIX_LEN - 1])
        path = field[_STATUS_PREFIX_LEN:]
        renamed_from: str | None = None
        if codes & _RENAME_COPY_CODES:
            original = next(fields, None)
            if _RENAME_CODE in codes:
                renamed_from = original
        entries.append(_DirtyEntry(path=path, renamed_from=renamed_from))
    return entries


def _exclude_session_dir(entries: list[_DirtyEntry]) -> list[_DirtyEntry]:
    """Drop any entry rooted under the session directory."""
    prefix = f"{SESSION_DIR_NAME}/"
    return [e for e in entries if not e.path.startswith(prefix) and e.path != SESSION_DIR_NAME]


def _refuse_escaping_entries(entries: list[_DirtyEntry]) -> None:
    """Refuse the whole sync when any entry names a path outside the worktree.

    Git reports paths relative to the worktree root, so an absolute path or a
    ``..`` component means the status output cannot be trusted; joining it onto
    the experiment worktree would write or remove a file elsewhere on disk.

    Args:
        entries: The dirty main-tree entries about to be synced.

    Raises:
        GymratError: When an entry's path, or the path a rename moved it from,
            is rooted, names a drive, or holds a ``..`` component.
    """
    touched_paths = (
        touched
        for entry in entries
        for touched in (entry.path, entry.renamed_from)
        if touched is not None
    )
    for touched in touched_paths:
        candidate = Path(touched)
        # A root or a drive alone escapes the join: on Windows ``/x`` keeps the
        # worktree's drive and lands at its root, and ``D:x`` changes drive.
        if candidate.root or candidate.drive or ".." in candidate.parts:
            message = f"Cannot sync '{touched}': the path is outside the worktree"
            hint = "Check that the repository is not corrupt."
            raise GymratError(message, hint=hint)


def _is_real_directory(path: Path) -> bool:
    return path.is_dir() and not path.is_symlink()


def _blocks_descent(path: Path) -> bool:
    # Any symlink blocks, dangling or not, even one to a directory: writing or
    # removing through it would touch files outside the experiment worktree.
    return path.is_symlink() or (path.exists() and not path.is_dir())


def _refuse_directory_entries(root: str, experiment: str, entries: list[_DirtyEntry]) -> None:
    """Refuse the whole sync when any entry cannot be applied as a file.

    Runs before the first write: an entry that fails halfway through would
    leave the files copied ahead of it as uncommitted experiment changes, which
    every later sync then refuses as conflicts.

    Args:
        root: The repository root the entries are read from.
        experiment: The experiment worktree the entries are applied to.
        entries: The dirty main-tree entries about to be synced.

    Raises:
        GymratError: When an entry is a directory in the main tree, when a path
            the sync writes or removes is a directory in the experiment
            worktree, or when an ancestor of such a path exists there as a file
            or as a symlink, even one that points at a directory.
    """
    for entry in entries:
        src = Path(root) / entry.path
        if src.exists() and not (src.is_file() or src.is_symlink()):
            _raise_file_vs_dir_error(entry.path)
        for touched in (entry.path, entry.renamed_from):
            if touched is None:
                continue
            if _is_real_directory(Path(experiment) / touched):
                _raise_file_vs_dir_error(touched)
            for ancestor in Path(touched).parents:
                if _blocks_descent(Path(experiment) / ancestor):
                    message = (
                        f"Cannot sync '{touched}': '{ancestor.as_posix()}' is not a directory "
                        "in the experiment worktree"
                    )
                    hint = "Settle or revert the experiment worktree first."
                    raise GymratError(message, hint=hint)


def _copy_entry(src: Path, dst: Path) -> None:
    """Copy a single file preserving symlinks and file-mode bits.

    A symlink already at ``dst`` is replaced, never written through, so its target
    (possibly outside the experiment worktree) stays untouched.

    Args:
        src: The main-tree entry to copy.
        dst: Where the entry lands in the experiment worktree.

    Raises:
        GymratError: When ``src`` is neither a file nor a symlink.
    """
    if src.is_symlink():
        link_target = src.readlink()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.unlink(missing_ok=True)
        dst.symlink_to(link_target)
    elif src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink():
            dst.unlink()
        shutil.copy2(src, dst)
    else:
        _raise_file_vs_dir_error(src.name)


def sync_to_experiment(root: str) -> SyncResult:
    """Apply uncommitted changes from the main tree onto the experiment worktree.

    Args:
        root: The repository root containing the session.

    Returns:
        The sync result listing each dirty main-tree path that was copied or
        deleted; the source path of a rename is removed but not listed, and
        the source path of a copy is left untouched.

    Raises:
        GymratError: When no session is open, when the experiment worktree has
            uncommitted changes that overlap with the files to sync or with the
            source path of a rename, when an entry is a directory on either
            side, when a file or a symlink in the experiment worktree sits
            where an entry needs a directory, when the experiment worktree is
            missing, when git reports a path outside the worktree, or when git
            itself fails. Nothing is written in any of these cases.
    """
    required = require_open_session(root, "syncing changes")

    experiment = required.session.worktrees.experiment

    main_entries = _exclude_session_dir(
        _dirty_entries(root, "Cannot read dirty files", "Check that the repository is not corrupt.")
    )
    if not main_entries:
        return SyncResult(files=())
    _refuse_escaping_entries(main_entries)

    main_paths = {e.path for e in main_entries}

    experiment_entries = _dirty_entries(
        experiment,
        "Cannot read experiment worktree",
        "The experiment worktree may have been deleted. Run gymrat start to begin a new session.",
    )
    # An uncommitted experiment rename dirties its source too: syncing a main
    # edit there would write the source back beside the rename's destination.
    experiment_paths = {
        touched
        for e in experiment_entries
        for touched in (e.path, e.renamed_from)
        if touched is not None
    }
    # A rename removes its source path from the experiment, so an uncommitted
    # experiment edit there is overwritten just as one at the destination is.
    removed_paths = {e.renamed_from for e in main_entries if e.renamed_from is not None}
    conflicts = (main_paths | removed_paths) & experiment_paths
    if conflicts:
        listed = ", ".join(sorted(conflicts))
        message = f"Cannot sync — the experiment worktree has uncommitted changes in: {listed}"
        raise GymratError(
            message, hint="Settle or revert the experiment worktree first.", reason="dirty-worktree"
        )

    _refuse_directory_entries(root, experiment, main_entries)

    for entry in main_entries:
        src = Path(root) / entry.path
        dst = Path(experiment) / entry.path
        try:
            if src.exists() or src.is_symlink():
                _copy_entry(src, dst)
            else:
                dst.unlink(missing_ok=True)
        except IsADirectoryError:
            _raise_file_vs_dir_error(entry.path)

        if entry.renamed_from is not None:
            (Path(experiment) / entry.renamed_from).unlink(missing_ok=True)

    return SyncResult(files=tuple(sorted(main_paths)))
