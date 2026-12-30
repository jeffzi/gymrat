"""Write the gymrat config, runbook stub, and both copies of the skill file for ``init``.

The config is serialized as hand-written TOML. Validation and the bundled-skill
read run before any file is written, so a broken install leaves nothing behind.

The scaffold is re-runnable: an existing ``gymrat.toml`` or runbook is left
byte-identical and reported as ``exists``, while whatever is missing is still
filled in. ``bench`` is therefore only required when the config has to be
written. A copy of the skill file belongs to gymrat rather than to the user, so
one that differs from the packaged text is replaced and reported as ``updated``.

Every artifact is written atomically, and a config or runbook that appears
mid-run is kept. If a write fails, each artifact this run created is removed and
each skill copy it replaced gets its previous bytes back, so no partial scaffold
is left; a file that could not be removed or restored is named in a warning. The
directories this run created go too, unless something else has put a file in one
since: a directory that is no longer empty is left, along with its ancestors.
"""

import contextlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from gymrat.bundled_skill import read_bundled_skill
from gymrat.config import CONFIG_FILENAME, validate_config_dict
from gymrat.errors import GymratError
from gymrat.utils import (
    create_text_atomic,
    is_regular_file,
    os_error_reason,
    toml_basic_string,
    warn_to_stderr,
    write_bytes_atomic,
    write_text_atomic,
)

CLAUDE_SKILL_PATH = ".claude/skills/gymrat/SKILL.md"
"""Path, relative to the project root, of the skill copy Claude Code loads."""

SKILL_RELATIVE_PATHS = (".agents/skills/gymrat/SKILL.md", CLAUDE_SKILL_PATH)
"""Paths, relative to the project root, of every copy of the skill file, in write order.

Each copy is a real file, because Claude Code does not load ``.agents/skills``.
"""

DEFAULT_RUNBOOK_PATH = "gymrat-runbook.md"
"""Path, relative to the project root, where init writes the runbook stub.

The config names the runbook by this path.
"""

type ArtifactStatus = Literal["created", "updated", "exists", "declined"]
"""How init reports each artifact.

``created`` when it wrote a file that was missing, ``updated`` when it replaced a skill copy that
differed from the packaged text, ``exists`` when a file already occupied the path and was left
untouched, and ``declined`` when the request opted out of it.
"""

_RUNBOOK_STUB = """# Optimization Runbook

## Goal

<!-- Describe the optimization goal here. -->

## Gating metrics

<!-- List the metrics that must not regress. -->

## Constraints

<!-- List any constraints on the optimization. -->

## Approaches to try

<!-- List strategies for the agent to explore. -->

`gymrat supervise` injects this file into the agent's instructions.
"""


@dataclass(frozen=True, slots=True)
class ScaffoldRequest:
    """User choices that drive the scaffold.

    Attributes:
        bench: The bench command written into the config; required only when
            the config must be written.
        runbook: Whether to write the runbook stub and name it in the config.
        install_skill: Whether to install both copies of the skill file.
    """

    bench: str | None = None
    runbook: bool = True
    install_skill: bool = True


@dataclass(frozen=True, slots=True)
class ScaffoldArtifact:
    """The outcome of one scaffold artifact: its path and whether it was written."""

    path: str
    status: ArtifactStatus


@dataclass(frozen=True, slots=True)
class ScaffoldResult:
    """One entry per artifact :func:`scaffold` may write.

    Attributes:
        config: The ``gymrat.toml``.
        runbook: The runbook stub.
        skills: The copies of the skill file, in :data:`SKILL_RELATIVE_PATHS` order.
    """

    config: ScaffoldArtifact
    runbook: ScaffoldArtifact
    skills: tuple[ScaffoldArtifact, ...]


def _make_directories(directory: Path, base_dir: Path, created: list[Path]) -> None:
    """Create ``directory`` and its missing ancestors below ``base_dir``, recording each one made.

    ``base_dir`` itself is never created: a project root that does not exist is
    a mistyped path, so the write under it fails instead. A directory is
    recorded the moment it is made, so a failure part-way through still leaves
    ``created`` naming everything there is to roll back.

    Args:
        directory: The directory that must exist afterwards.
        base_dir: The project root, which must already exist.
        created: Extended with each directory this call created, an ancestor
            before its descendants.

    Raises:
        OSError: When a directory cannot be created, ``base_dir`` included
            when it is missing.
    """
    current = base_dir
    for part in directory.relative_to(base_dir).parts:
        current /= part
        try:
            current.mkdir()
        except OSError:
            # A directory that is already there belongs to whoever made it, even
            # when it appeared after this run started.
            if not current.is_dir():
                raise
        else:
            created.append(current)


def _write_artifact(
    base_dir: Path, relative: str, content: str, created_directories: list[Path]
) -> ScaffoldArtifact:
    """Write ``content`` to ``relative`` unless a file is already there.

    The write is atomic, so a failure never leaves a truncated file that a
    later run would take for an existing artifact, and it never replaces a
    file that appears after the existence check.

    Args:
        base_dir: The project root the artifact is written into.
        relative: The artifact's path, relative to ``base_dir``.
        content: The text to write.
        created_directories: Extended with each directory created to hold the
            artifact, an ancestor before its descendants, including when the
            write then fails.

    Returns:
        The artifact, reported as ``exists`` when a file already occupied the
        path and as ``created`` otherwise.

    Raises:
        GymratError: When the file cannot be written.
    """
    full_path = base_dir / relative
    try:
        if full_path.is_file():
            return ScaffoldArtifact(path=relative, status="exists")
        _make_directories(full_path.parent, base_dir, created_directories)
        # Only this call's FileExistsError means the artifact is there: the one
        # above reports a file standing where a directory belongs.
        try:
            create_text_atomic(full_path, content)
        except FileExistsError:
            return ScaffoldArtifact(path=relative, status="exists")
    except OSError as exc:
        msg = f"Cannot write {full_path}"
        raise GymratError(msg, hint=os_error_reason(exc)) from exc
    return ScaffoldArtifact(path=relative, status="created")


def skill_copy_matches(path: Path, packaged: str) -> bool:
    """Whether the copy of the skill file at ``path`` holds the packaged text.

    Line endings never count as a difference, so a copy checked out with CRLF
    matches. A copy that is not valid UTF-8 does not match.

    Args:
        path: The copy to compare.
        packaged: The packaged text, as
            :func:`~gymrat.bundled_skill.read_bundled_skill` returns it.

    Returns:
        ``True`` when the copy needs no replacement.

    Raises:
        FileNotFoundError: When there is no copy at ``path``.
        OSError: When the copy cannot be read.
    """
    try:
        return path.read_text(encoding="utf-8") == packaged
    except UnicodeDecodeError:
        return False


def _install_skill_copy(
    base_dir: Path,
    relative: str,
    packaged: str,
    created_directories: list[Path],
    replaced: dict[Path, bytes],
) -> ScaffoldArtifact:
    """Leave the packaged skill text at ``relative``, replacing a copy that differs.

    Args:
        base_dir: The project root the copy is written into.
        relative: The copy's path, relative to ``base_dir``.
        packaged: The packaged skill text.
        created_directories: Extended with each directory created to hold the
            copy, an ancestor before its descendants.
        replaced: Given the previous bytes of a copy that differs, keyed by its
            full path, before the copy is replaced.

    Returns:
        The copy, reported as ``created``, ``updated``, or ``exists``.

    Raises:
        GymratError: When the copy cannot be read or written.
    """
    artifact = _write_artifact(base_dir, relative, packaged, created_directories)
    if artifact.status == "created":
        return artifact
    full_path = base_dir / relative
    try:
        if skill_copy_matches(full_path, packaged):
            return artifact
        # Recorded ahead of the write, so an interrupt right after it still restores the copy.
        replaced[full_path] = full_path.read_bytes()
    except OSError as exc:
        msg = f"Cannot read {full_path}"
        raise GymratError(msg, hint=os_error_reason(exc)) from exc
    try:
        write_text_atomic(full_path, packaged)
    except OSError as exc:
        msg = f"Cannot write {full_path}"
        raise GymratError(msg, hint=os_error_reason(exc)) from exc
    return ScaffoldArtifact(path=relative, status="updated")


def _prepare_config(request: ScaffoldRequest) -> str:
    """Validate the scaffold config and serialize it as hand-written TOML.

    One key per line, each value a TOML basic string.

    Args:
        request: The user choices; ``bench`` goes into the config and
            ``runbook`` decides whether the runbook path does.

    Returns:
        The TOML string with a trailing newline.

    Raises:
        GymratError: When the request has no bench command, or the config fails
            validation.
    """
    if request.bench is None:
        msg = "Missing --bench flag."
        raise GymratError(msg)
    values = {"bench": request.bench}
    if request.runbook:
        values["runbook"] = DEFAULT_RUNBOOK_PATH
    validate_config_dict({**values})
    return "".join(f"{key} = {toml_basic_string(value)}\n" for key, value in values.items())


def _blocking_path(base_dir: Path, relative: str, *, follow_symlink: bool) -> str | None:
    full = base_dir / relative
    if full.is_symlink() and not (follow_symlink and is_regular_file(full) is True):
        return relative
    if full.exists() and not full.is_file():
        return relative
    # A file or dangling symlink where a directory of the path belongs leaves
    # nowhere to write; ``is_file`` reports such a path as missing, not blocked.
    # The entry to name is that directory, since it is the one the user removes.
    # The last of a relative path's parents is ``.``, the base directory itself.
    for parent in reversed(Path(relative).parents[:-1]):
        ancestor = base_dir / parent
        if ancestor.exists(follow_symlinks=False) and not ancestor.is_dir():
            return parent.as_posix()
    return None


def _blocked_paths(base_dir: Path, relatives: Iterable[str]) -> list[str]:
    """The entries that occupy or cut off one of the artifact paths ``relatives``.

    Symlinks (including dangling ones) are blocked — writing through a symlink
    would place the content at a location the user did not choose. The
    exception is a config or runbook symlink that leads to a regular file: an
    existing config or runbook is never written, so nothing goes through the link.
    Directories are blocked because they cannot be opened as regular files. A
    path is also blocked when one of its directories below ``base_dir`` is a
    file or a symlink that does not lead to a directory.

    Args:
        base_dir: The base directory the artifact paths are resolved against.
        relatives: The artifact paths to check, relative to ``base_dir``.

    Returns:
        In the order of ``relatives``, each path holding a symlink, directory,
        or other non-regular file, and, for a path lying under a non-directory,
        that non-directory instead.

    Raises:
        GymratError: When a path cannot be checked, such as a permission error
            raised by Python before 3.14.
    """
    blocked: list[str] = []
    for relative in relatives:
        try:
            blocking = _blocking_path(
                base_dir,
                relative,
                follow_symlink=relative in (CONFIG_FILENAME, DEFAULT_RUNBOOK_PATH),
            )
        except OSError as error:
            msg = f"Cannot access {base_dir / relative}: {os_error_reason(error)}"
            raise GymratError(msg, hint="Check directory permissions.") from error
        if blocking is not None:
            blocked.append(blocking)
    return blocked


def blocked_init_paths(base_dir: Path) -> list[str]:
    """The entries that make init refuse to write the config, runbook, or skill copies.

    Args:
        base_dir: The project root the artifacts belong to.

    Returns:
        Relative to ``base_dir``, each artifact path that holds something other
        than a regular file, or the non-directory standing where one of its
        directories belongs. A symlink counts too, except a ``gymrat.toml`` or
        runbook that leads to a regular file. A path that cannot be checked
        adds nothing and does not hide what blocks the others.
    """
    blocked: list[str] = []
    for relative in (CONFIG_FILENAME, DEFAULT_RUNBOOK_PATH, *SKILL_RELATIVE_PATHS):
        with contextlib.suppress(GymratError):
            blocked.extend(_blocked_paths(base_dir, [relative]))
    return blocked


def _holds(path: Path, content: bytes) -> bool:
    try:
        return path.read_bytes() == content
    except OSError:
        return False


def _roll_back(
    base_dir: Path,
    artifacts: list[ScaffoldArtifact],
    created_directories: list[Path],
    replaced: dict[Path, bytes],
) -> None:
    """Undo what this run wrote, and nothing else.

    A step that fails never raises, so the error that triggered the rollback is
    the one that propagates. A file left in the wrong state is named in a
    warning on stderr. A directory that cannot be removed is left without one:
    that is what keeps a directory someone else has since put a file in.

    Args:
        base_dir: The project root the artifact paths are relative to.
        artifacts: The artifacts handled so far; only those with status
            ``created`` are removed.
        created_directories: The directories this run created, an ancestor
            before its descendants.
        replaced: The previous bytes of each skill copy to put back, keyed by
            its full path.
    """
    for path, previous in replaced.items():
        try:
            write_bytes_atomic(path, previous)
        except OSError as error:
            # A copy whose replacement never landed still holds its previous bytes.
            if not _holds(path, previous):
                warn_to_stderr(
                    f"warning: could not restore the previous content of {path}: "
                    f"{os_error_reason(error)}"
                )
    for artifact in artifacts:
        if artifact.status == "created":
            path = base_dir / artifact.path
            try:
                path.unlink(missing_ok=True)
            except OSError as error:
                warn_to_stderr(f"warning: could not remove {path}: {os_error_reason(error)}")
    for directory in reversed(created_directories):
        with contextlib.suppress(OSError):
            directory.rmdir()


def scaffold(base_dir: str | Path, request: ScaffoldRequest) -> ScaffoldResult:
    """Write the config, runbook stub, and both copies of the skill file for ``base_dir``.

    An existing ``gymrat.toml`` or runbook is reported as ``exists`` and left
    byte-identical; the remaining artifacts are still created, which makes a
    re-run the way to restore a deleted runbook or skill. It is also the way to
    refresh the skill after an upgrade: a copy that differs from the packaged
    text is replaced and reported as ``updated``. A failure leaves no partial
    scaffold behind: the files and the directories this run created are removed,
    except a directory that is no longer empty, and a replaced copy gets its
    previous bytes back. A file this could not be done for is named in a
    warning on stderr.

    Args:
        base_dir: The project root to scaffold into.
        request: Which artifacts to create and the bench command to embed in
            the config.

    Returns:
        A :class:`ScaffoldResult` describing each artifact.

    Raises:
        GymratError: When no config exists and ``request.bench`` is None, the
            config fails validation, the bundled skill cannot be read, a
            directory or a symlink occupies an artifact path (a config or
            runbook symlink that leads to a regular file is accepted), a file
            or dangling symlink stands where one of its directories belongs, an
            artifact path cannot be checked, or a filesystem error prevents
            reading a skill copy or writing an artifact.
    """
    base_dir = Path(base_dir)
    config_path = base_dir / CONFIG_FILENAME
    try:
        config_exists = config_path.exists()
    except OSError as error:
        msg = f"Cannot access {config_path}: {os_error_reason(error)}"
        raise GymratError(msg, hint="Check directory permissions.") from error

    requested = [CONFIG_FILENAME]
    if request.runbook:
        requested.append(DEFAULT_RUNBOOK_PATH)
    if request.install_skill:
        requested.extend(SKILL_RELATIVE_PATHS)
    blocked = _blocked_paths(base_dir, requested)
    if blocked:
        paths = ", ".join(blocked)
        msg = f"Blocked path: {paths}"
        raise GymratError(msg, hint="Remove or rename the blocking entry and re-run.")

    # An existing config is kept as-is, so its bench command stands in for the flag.
    config_content = None if config_exists else _prepare_config(request)
    skill_content = read_bundled_skill() if request.install_skill else None

    artifacts: list[ScaffoldArtifact] = []
    created_directories: list[Path] = []
    replaced: dict[Path, bytes] = {}
    try:
        artifacts.append(
            ScaffoldArtifact(path=CONFIG_FILENAME, status="exists")
            if config_content is None
            else _write_artifact(base_dir, CONFIG_FILENAME, config_content, created_directories)
        )
        artifacts.append(
            _write_artifact(base_dir, DEFAULT_RUNBOOK_PATH, _RUNBOOK_STUB, created_directories)
            if request.runbook
            else ScaffoldArtifact(path=DEFAULT_RUNBOOK_PATH, status="declined")
        )
        for relative in SKILL_RELATIVE_PATHS:
            skill_copy = (
                ScaffoldArtifact(path=relative, status="declined")
                if skill_content is None
                else _install_skill_copy(
                    base_dir, relative, skill_content, created_directories, replaced
                )
            )
            # Recorded one by one: when the next copy fails, the rollback must know this one.
            artifacts.append(skill_copy)
    except BaseException:
        _roll_back(base_dir, artifacts, created_directories, replaced)
        raise

    config, runbook, *skills = artifacts
    return ScaffoldResult(config=config, runbook=runbook, skills=tuple(skills))
