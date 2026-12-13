"""Atomic progress sidecar for dashboard polling.

The sidecar is a single JSON file written atomically on every progress event
so that a concurrent reader (the dashboard or supervisor) never sees a partial
write.  A file's age says nothing about whether its run is alive, since one pass
may take arbitrarily long, so reading applies no age limit.  A snapshot read back
carries the time its file was written instead: a file written before the running
``iterate`` call started was left behind by a killed run, and the dashboard
ignores it.  ``iterate`` also clears a leftover file before it measures.
"""

from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from gymrat.progress_events import PassFinished, PassStarted, ProgressEvent
from gymrat.session.paths import progress_path
from gymrat.utils import (
    NS_PER_MS,
    read_sidecar,
    remove_sidecar,
    warn_to_stderr,
    write_text_atomic,
)


@dataclass(frozen=True, slots=True)
class ProgressSnapshot:
    """Point-in-time progress state carried by the sidecar.

    The dashboard computes ETAs from ``passes_completed`` / ``passes_total``
    and ``last_pass_duration_ms``; this snapshot carries no ETA itself.

    Attributes:
        passes_completed: How many passes have finished in the current phase.
        passes_total: Total passes expected across all variants and rounds.
        last_pass_duration_ms: Wall-clock time of the most recently finished
            pass, in milliseconds.
        written_at_ms: The sidecar's modification time, in milliseconds since
            the Unix epoch, or ``None`` for a snapshot that was not read from a
            file. It is not part of the file's content, and equality ignores it.
    """

    passes_completed: int
    passes_total: int
    last_pass_duration_ms: float
    written_at_ms: int | None = field(default=None, compare=False)


class _SidecarDocument(BaseModel):
    """The sidecar's JSON object on disk.

    Reading is strict: a count must be a JSON integer, never a boolean or a
    float, and an unknown key rejects the whole file.
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    passes_completed: int
    passes_total: int
    last_pass_duration_ms: float


def write_progress(root: str, snapshot: ProgressSnapshot) -> None:
    """Atomically write *snapshot* to the progress sidecar under *root*.

    A concurrent reader sees either the previous snapshot or the new one,
    never a half-written file.

    Args:
        root: Repository root under which the progress sidecar lives.
        snapshot: The progress state to write; its ``written_at_ms`` is not stored.
    """
    document = _SidecarDocument(
        **{name: getattr(snapshot, name) for name in _SidecarDocument.model_fields}
    )
    write_text_atomic(Path(progress_path(root)), document.model_dump_json())


def read_progress(root: str) -> ProgressSnapshot | None:
    """Read and parse the progress sidecar.

    Args:
        root: Repository root under which the progress sidecar lives.

    Returns:
        The snapshot with the time its file was written, or ``None`` when the
        file is absent or unreadable, contains invalid JSON, or is not an object
        with exactly the expected keys and field types.
    """
    path = Path(progress_path(root))
    # Take the time before the content: a write landing between the two then pairs new
    # progress with an old time, never a leftover's progress with a new one.
    try:
        written_at_ms = path.stat().st_mtime_ns // NS_PER_MS
    except OSError:
        return None
    document = read_sidecar(path, _SidecarDocument)
    if document is None:
        return None
    return ProgressSnapshot(**document.model_dump(), written_at_ms=written_at_ms)


def clear_progress(root: str) -> None:
    """Remove the progress sidecar, best-effort.

    Call it only while holding the repository lock: without it, the sidecar may
    belong to another process's running iteration.

    A missing sidecar is a silent success. A removal the OS refuses is warned on
    stderr and never raised, since an error here would replace the iteration's
    own outcome. On win32 a reader holding the sidecar open makes the removal
    fail with a sharing violation. A sidecar left behind stays on disk until the
    next iteration clears or overwrites it; the dashboard ignores it meanwhile,
    since it was written before that iteration started.

    Args:
        root: Repository root under which the progress sidecar lives.
    """
    remove_sidecar(Path(progress_path(root)), "progress sidecar", warn_to_stderr)


@dataclass(slots=True)
class SidecarWriter:
    """A progress callback that writes a sidecar snapshot on each pass event.

    It accumulates state from ``PassStarted`` and ``PassFinished`` events and
    writes a ``ProgressSnapshot`` under ``root`` on each; other event types are
    ignored, with no write. A phase change resets ``passes_completed`` so each
    phase's progress is counted from zero.

    Attributes:
        root: Repository root under which the sidecar is written.
        passes_completed: Passes finished in ``current_phase``.
        last_start_ms: The ``at_ms`` of the latest ``PassStarted``.
        last_pass_duration_ms: Wall-clock time of the latest finished pass.
        current_phase: The phase whose passes are being counted.
    """

    root: str
    passes_completed: int = 0
    last_start_ms: float = 0.0
    last_pass_duration_ms: float = 0.0
    current_phase: str = ""

    def __call__(self, event: ProgressEvent) -> None:
        """Fold ``event`` into the pass state and write a snapshot for a pass event.

        Args:
            event: The progress event the sampling engine emitted.
        """
        if isinstance(event, PassStarted):
            self._enter_phase(event.phase)
            self.last_start_ms = event.at_ms
        elif isinstance(event, PassFinished):
            self._enter_phase(event.phase)
            self.passes_completed += 1
            self.last_pass_duration_ms = event.at_ms - self.last_start_ms
        else:
            return

        write_progress(
            self.root,
            ProgressSnapshot(
                passes_completed=self.passes_completed,
                passes_total=event.total_passes,
                last_pass_duration_ms=self.last_pass_duration_ms,
            ),
        )

    def _enter_phase(self, phase: str) -> None:
        if phase != self.current_phase:
            self.passes_completed = 0
            self.current_phase = phase
